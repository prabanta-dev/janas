/* SPDX-License-Identifier: GPL-3.0-or-later
   Copyright (C) 2026 Maurizio Cammalleri */
/*
 * model_attn.c - the attention layers of the forward pass: norms, q/k/v,
 * RoPE, the KV cache, the output projection (see model.h).
 */
#define _GNU_SOURCE
#include "model.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

#include "bf16.h"
#include "attention.h"
#include "common/pool.h"
#include "common/sysinfo.h"
#include "deltanet.h"
#include "tuner.h"
#include "gpu.h"
#include "kv_format.h"
#include "kv_sim.h"
#include "matvec.h"
#include "quant.h"
#include "vmath.h"

#include "model_impl.h"

/* NeoX rotation of the first n dimensions of a head, pairs (i, i + n/2),
   with per-token tables; the other dimensions are left as they are. */
static void rope_neox(float *v, uint32_t n, const float *cs, const float *sn)
{
    uint32_t half = n / 2;
    for (uint32_t i = 0; i < half; i++) {
        float a = v[i], b = v[i + half];
        v[i] = a * cs[i] - b * sn[i];
        v[i + half] = a * sn[i] + b * cs[i];
    }
}

/* The same turn on adjacent pairs (2i, 2i + 1): llama.cpp's "norm" RoPE,
   Muse-Glimmer's. */
static void rope_adj(float *v, uint32_t n, const float *cs, const float *sn)
{
    for (uint32_t i = 0; i < n / 2; i++) {
        float a = v[2 * i], b = v[2 * i + 1];
        v[2 * i] = a * cs[i] - b * sn[i];
        v[2 * i + 1] = a * sn[i] + b * cs[i];
    }
}

/* a head's first n dimensions turned as the architecture pairs them */
static void rope_turn(const struct janas_llm_model *m, float *v, uint32_t n,
                      const float *cs, const float *sn)
{
    if (m->a->rope_adj)
        rope_adj(v, n, cs, sn);
    else
        rope_neox(v, n, cs, sn);
}

/* rms norm of x into xn, then xn to Q8_K in xq, tokens first .. n - 1 */
static void norm_quant_tok(struct janas_llm_model *m, const float *w,
                           uint32_t j)
{
    uint32_t dm = m->d_model;
    JANAS_LAYER_NORM(m, m->xn + (size_t)j * dm, m->x + (size_t)j * dm, w);
    if (m->hd.block && !m->hd_off) /* rotated: xn stays (beta, alpha) */
        janas_hadamard_quantize(&m->hd, m->xn + (size_t)j * dm,
                                m->xq + j * (JANAS_QKN(dm)), dm, 0, 0);
    else
        janas_q8k_quantize(m->xn + (size_t)j * dm, m->xq + j * (JANAS_QKN(dm)),
                           dm);
}

static void norm_quant_worker(void *arg, int tid, int n_threads)
{
    struct tok_job *t = arg;
    for (uint32_t j = t->first + (uint32_t)tid; j < t->n;
         j += (uint32_t)n_threads)
        norm_quant_tok(t->m, t->w, j);
}

struct hdq_job {
    struct janas_llm_model *m;
    float *x;
    size_t xs;
    const float *gate;
    size_t gs;
    struct janas_block_q8k *y;
    size_t ys;
    uint32_t n, nvec;
    int perm, det;
};

static void hdq_worker(void *arg, int tid, int n_threads)
{
    struct hdq_job *q = arg;
    uint32_t b = q->m->hd.block, nb = q->n / b, total = q->nvec * nb;
    for (uint32_t k = (uint32_t)tid; k < total; k += (uint32_t)n_threads) {
        uint32_t j = k / nb, o = k % nb * b;
        float *x = q->x + (size_t)j * q->xs;
        if (q->gate) {
            const float *g = q->gate + (size_t)j * q->gs;
            for (uint32_t i = o; i < o + b; i++)
                x[i] = janas_gate_det(x[i], g[i]);
        }
        janas_hadamard_quantize_part(&q->m->hd, x, q->y + (size_t)j * q->ys,
                                     q->n, q->perm, q->det, o, o + b);
    }
}

/*
 * A token's activations rotated before a product were the caller's alone,
 * the other threads waiting: on Ternary-Bonsai-2-27B 39-127 us before each
 * product of a reply's token (the attention's output gate, 6144 sigmoids,
 * the longest), now a block of the rotation a thread.
 */
void janas_m_hd_quantize(struct janas_llm_model *m, float *x, size_t xs,
                         const float *gate, size_t gs,
                         struct janas_block_q8k *y, size_t ys, uint32_t n,
                         uint32_t nvec, int perm, int det)
{
    struct hdq_job q = {.m = m,
                        .x = x,
                        .xs = xs,
                        .gate = gate,
                        .gs = gs,
                        .y = y,
                        .ys = ys,
                        .n = n,
                        .nvec = nvec,
                        .perm = perm,
                        .det = det};
    if (n / m->hd.block * nvec < 2)
        hdq_worker(&q, 0, 1);
    else
        janas_pool_run(m->compute, hdq_worker, &q);
}

void janas_m_norm_quant(struct janas_llm_model *m, const float *w,
                        uint32_t first, uint32_t n)
{
    uint32_t dm = m->d_model;
    if (n - first < 2 && m->hd.block && !m->hd_off) {
        /* rotated: the norm alone, then the blocks on the threads */
        for (uint32_t j = first; j < n; j++)
            JANAS_LAYER_NORM(m, m->xn + (size_t)j * dm, m->x + (size_t)j * dm,
                             w);
        if (n > first)
            janas_m_hd_quantize(m, m->xn + (size_t)first * dm, dm, NULL, 0,
                                m->xq + first * (JANAS_QKN(dm)), JANAS_QKN(dm),
                                dm, n - first, 0, 0);
        return;
    }
    if (n - first < 2) {
        for (uint32_t j = first; j < n; j++)
            norm_quant_tok(m, w, j);
        return;
    }
    struct tok_job t = {.m = m, .w = w, .first = first, .n = n};
    janas_pool_run(m->compute, norm_quant_worker, &t);
}

/* Between two loops of a looped model: the output norm on the residual
   itself, every row of the block. */
struct loop_job {
    struct janas_llm_model *m;
    uint32_t n;
};

static void loop_norm_worker(void *arg, int tid, int n_threads)
{
    struct loop_job *t = arg;
    struct janas_llm_model *m = t->m;
    uint32_t dm = m->d_model;
    const float *w = f32(m, m->out_norm);
    for (size_t j = (size_t)tid; j < t->n; j += (size_t)n_threads)
        rms_norm(m->x + j * dm, m->x + j * dm, w, dm, m->eps);
}

void janas_m_loop_norm(struct janas_llm_model *m, uint32_t n)
{
    struct loop_job t = {.m = m, .n = n};
    if (n < 2)
        loop_norm_worker(&t, 0, 1);
    else
        janas_pool_run(m->compute, loop_norm_worker, &t);
}

/* a head's bias added (Qwen2) */
static void add_bias(float *v, const float *b, uint32_t n)
{
    for (uint32_t i = 0; i < n; i++)
        v[i] += b[i];
}

/*
 * After the q, k, v products, item (token j, head h): the heads of q are
 * normalized and turned (qwen3next: split from their output gate first),
 * those of k normalized, turned and put in the cache at eight bits with v.
 */
static void qkv_item(const struct tok_job *t, uint32_t j, uint32_t h)
{
    struct janas_llm_model *m = t->m;
    const struct layer *ly = t->ly;
    uint32_t hd = ly->hd, half = ly->n_rot / 2;
    uint32_t qd = m->n_head * hd, kvd = ly->n_kv * hd;
    const float *cs =
        (ly->swa ? m->rope_cos_swa : m->rope_cos) + (size_t)j * half;
    const float *sn =
        (ly->swa ? m->rope_sin_swa : m->rope_sin) + (size_t)j * half;
    if (h < m->n_head) {
        float *v = m->q + (size_t)j * qd + (size_t)h * hd;
        if (m->a->attn_gate) {
            const float *src = m->big + (size_t)j * 2 * qd + 2 * h * hd;
            memcpy(v, src, hd * sizeof(float));
            memcpy(m->qgate + (size_t)j * qd + (size_t)h * hd, src + hd,
                   hd * sizeof(float));
        }
        if (ly->q_bias)
            add_bias(v, f32(m, ly->q_bias) + (size_t)h * hd, hd);
        /* (Hunyuan: the rotation first, then the norm) */
        if (ly->q_norm && !m->a->qk_post_rope)
            rms_norm(v, v, f32(m, ly->q_norm), hd, m->eps);
        rope_turn(m, v, ly->n_rot, cs, sn);
        if (ly->q_norm && m->a->qk_post_rope)
            rms_norm(v, v, f32(m, ly->q_norm), hd, m->eps);
        return;
    }
    h -= m->n_head;
    float *kv = m->kk + (size_t)j * kvd + (size_t)h * hd;
    if (ly->k_bias) {
        add_bias(kv, f32(m, ly->k_bias) + (size_t)h * hd, hd);
        add_bias(m->vv + (size_t)j * kvd + (size_t)h * hd,
                 f32(m, ly->v_bias) + (size_t)h * hd, hd);
    }
    if (ly->k_norm && !m->a->qk_post_rope)
        rms_norm(kv, kv, f32(m, ly->k_norm), hd, m->eps);
    rope_turn(m, kv, ly->n_rot, cs, sn);
    if (ly->k_norm && m->a->qk_post_rope)
        rms_norm(kv, kv, f32(m, ly->k_norm), hd, m->eps);
    uint32_t p = t->pos0 + (j - t->first), row = t->ring ? p % t->cap : p;
    size_t as = (size_t)h * t->cap + row;
    float *vr = m->vv + (size_t)j * kvd + (size_t)h * hd;
    if (m->a->swa && !m->a->swa_same) { /* Gemma 4: V normalized, without
                                           weights */
        float sc = janas_rms_scale(vr, hd, m->eps);
        for (uint32_t i = 0; i < hd; i++)
            vr[i] *= sc;
    }
    if (janas_kv_sim_on()) { /* fewer bits, simulated (kv_sim.h) */
        janas_kv_sim_row(kv, hd, 0);
        janas_kv_sim_row(vr, hd, 1);
    }
    /* in the cache's formats (kv_format.h): eight bits by default, the
       largest of the head's numbers becoming 127, so the error is under
       half a step of a range the numbers themselves set */
    int held = 0;
    t->kc_scale[as] = janas_kv_put(
        m->kt, kv, hd, t->kc + as * janas_kv_row_bytes(m->kt, hd), &held);
    t->vc_scale[as] = janas_kv_put(
        m->vt, vr, hd, t->vc + as * janas_kv_row_bytes(m->vt, hd), &held);
    if (held && !__atomic_exchange_n(&m->kv_held_said, 1, __ATOMIC_RELAXED))
        fprintf(stderr, "janas: a key or value past 65504 held there in the "
                        "half-float KV cache (fp16): bf16 or 16 keep it\n");
}

static void qkv_worker(void *arg, int tid, int n_threads)
{
    struct tok_job *t = arg;
    /* a layer without keys and values of its own: its queries alone */
    uint32_t nh = t->m->n_head + (t->ly->wk ? t->ly->n_kv : 0);
    uint32_t rows = t->n - t->first;
    for (uint32_t i = (uint32_t)tid; i < rows * nh; i += (uint32_t)n_threads)
        qkv_item(t, t->first + i / nh, i % nh);
}

/* The output gates of a block: beside the queries (qwen3next, qwen3.5), or
   Muse-Glimmer's own product, in big; NULL where the model has none. */
static const float *gates_of(const struct janas_llm_model *m)
{
    return m->a->gate_own ? m->big : m->a->attn_gate ? m->qgate : NULL;
}

#if defined(__x86_64__)
/* a = a gated by g, 8 lanes at a time; returns how many were done */
__attribute__((target("avx2,fma"))) static uint32_t
gate_avx2(float *a, const float *g, uint32_t n)
{
    uint32_t i = 0;
    for (; i + 8 <= n; i += 8)
        _mm256_storeu_ps(a + i, janas_gate_det8(_mm256_loadu_ps(a + i),
                                                _mm256_loadu_ps(g + i)));
    return i;
}
#endif

/* the attention output of token j gated (qwen3next) and put in Q8_K */
static void att_out_tok(struct janas_llm_model *m, const struct layer *ly,
                        uint32_t j)
{
    uint32_t qd = m->n_head * ly->hd;
    float *a = m->att + (size_t)j * qd;
    if (m->a->head_gate) { /* Spark-X: a gate a head, n_head a token */
        const float *g = gates_of(m) + (size_t)j * m->n_head;
        for (uint32_t i = 0; i < qd; i++)
            a[i] = janas_gate_det(a[i], g[i / ly->hd]);
    } else if (m->a->gate_soft) { /* K2-Horizon: log2(1 + 2^g) */
        const float *g = gates_of(m) + (size_t)j * qd;
        for (uint32_t i = 0; i < qd; i++)
            a[i] = janas_gate_soft(a[i], g[i]);
    } else if (m->a->attn_gate || m->a->gate_own) {
        const float *g = gates_of(m) + (size_t)j * qd;
        uint32_t i = 0;
#if defined(__x86_64__)
        if (m->avx2)
            i = gate_avx2(a, g, qd);
#endif
        for (; i < qd; i++)
            a[i] = janas_gate_det(a[i], g[i]);
    }
    if (m->hd.block && !m->hd_off)
        janas_hadamard_quantize(&m->hd, a, m->attq + j * (JANAS_QKN(qd)), qd, 0,
                                0);
    else
        janas_q8k_quantize(a, m->attq + j * (JANAS_QKN(qd)), qd);
}

static void att_out_worker(void *arg, int tid, int n_threads)
{
    struct tok_job *t = arg;
    for (uint32_t j = (uint32_t)tid; j < t->n; j += (uint32_t)n_threads)
        att_out_tok(t->m, t->ly, j);
}

/* xn = rms_norm(xn) * w in place, token by token (sandwich norms) */
static void post_norm_worker(void *arg, int tid, int n_threads)
{
    struct tok_job *t = arg;
    uint32_t dm = t->m->d_model;
    for (uint32_t j = (uint32_t)tid; j < t->n; j += (uint32_t)n_threads) {
        float *v = t->m->xn + (size_t)j * dm;
        rms_norm(v, v, t->w, dm, t->m->post_eps);
    }
}

void janas_m_post_norm(struct janas_llm_model *m, const float *w, uint32_t n)
{
    struct tok_job t = {.m = m, .w = w, .n = n};
    if (n < 2)
        post_norm_worker(&t, 0, 1);
    else
        janas_pool_run(m->compute, post_norm_worker, &t);
}

/* x += xn, token by token */
static void residual_worker(void *arg, int tid, int n_threads)
{
    struct tok_job *t = arg;
    uint32_t dm = t->m->d_model;
    for (uint32_t j = (uint32_t)tid; j < t->n; j += (uint32_t)n_threads) {
        float *x = t->m->x + (size_t)j * dm;
        const float *y = t->m->xn + (size_t)j * dm, *g = t->m->res_gate;
        if (g) { /* Dory 2.0: the output times the loop's gate */
            for (uint32_t i = 0; i < dm; i++)
                x[i] += y[i] * g[i];
            continue;
        }
        for (uint32_t i = 0; i < dm; i++)
            x[i] += y[i];
    }
}

void janas_m_residual(struct janas_llm_model *m, uint32_t n)
{
    if (n < 2 && !m->res_gate) {
        for (uint32_t i = 0; i < n * m->d_model; i++)
            m->x[i] += m->xn[i];
        return;
    }
    if (n < 2) {
        struct tok_job one = {.m = m, .n = n};
        residual_worker(&one, 0, 1);
        return;
    }
    struct tok_job t = {.m = m, .n = n};
    janas_pool_run(m->compute, residual_worker, &t);
}

static void attn_core(struct janas_llm_model *m, const struct layer *ly,
                      uint32_t n, uint32_t pos0, double ta, uint32_t dense);

/*
 * Spark-X's output gates of n tokens into m->big, n_head a token: row h of
 * the gate's matrix (BF16, n_head x d_model) times the token's normalized
 * input as floats (m->xn) - bf16.h's product, which the GPU's whole pass
 * makes with the same bits (dense_lanes.comp's kind 1). Sixteen rows a
 * token: not worth the pool.
 */
static void head_gates(struct janas_llm_model *m, const struct layer *ly,
                       uint32_t n)
{
    uint32_t dm = m->d_model, nh = m->n_head;
    const uint16_t *w = data(m, ly->wgate);
    for (uint32_t j = 0; j < n; j++)
        for (uint32_t h = 0; h < nh; h++)
            m->big[(size_t)j * nh + h] =
                janas_bf16_dot(w + (size_t)h * dm, m->xn + (size_t)j * dm, dm);
}

/* Attention layer on the normalized block in xn / xq; output added to x. */
void janas_m_attn_layer(struct janas_llm_model *m, const struct layer *ly,
                        uint32_t n, uint32_t pos0)
{
    uint32_t dm = m->d_model, hd = ly->hd;
    uint32_t qd = m->n_head * hd, kvd = ly->n_kv * hd;
    if (ly->mla) { /* Ling 3.0's, from a latent (model_mla.c) */
        janas_m_mla_layer(m, ly, n, pos0);
        return;
    }
    double ta = now();
    /* qwen3next: each query head is followed by its output gate */
    float *qout = m->a->attn_gate ? m->big : m->q;
    /* ZAYA's mask rows, after the block's own: through the products and the
       output with them, their attention apart (model_zaya.c) */
    uint32_t nx = m->a->zaya ? janas_m_zaya_masks(m) : 0, na = n + nx;
    /* no k: the keys and values of an earlier layer, already cached */
    int nt = !ly->wk ? 1 : ly->wv ? 3 : 2;
    /* an EAGLE-3 head's layer reads its input twice as wide, from catq */
    const void *in = ly->wide_in ? (const void *)m->catq : (const void *)m->xq;
    uint32_t cin = ly->wide_in ? 2 * dm : dm;
    struct janas_matvec_task t[4] = {{.type = (int)ly->wq->type,
                                      .w = data(m, ly->wq),
                                      .x = in,
                                      .y = qout,
                                      .rows = m->a->attn_gate ? 2 * qd : qd,
                                      .cols = cin,
                                      .n_vec = na},
                                     {.type = ly->wk ? (int)ly->wk->type : 0,
                                      .w = ly->wk ? data(m, ly->wk) : NULL,
                                      .x = in,
                                      .y = m->kk,
                                      .rows = kvd,
                                      .cols = cin,
                                      .n_vec = na},
                                     {.type = ly->wv ? (int)ly->wv->type : 0,
                                      .w = ly->wv ? data(m, ly->wv) : NULL,
                                      .x = in,
                                      .y = m->vv,
                                      .rows = kvd,
                                      .cols = cin,
                                      .n_vec = na}};
    /* Spark-X's gates, a head's each, from a matrix kept in BF16: computed
       apart from the floats (head_gates), not among these products */
    int gates_f = m->a->head_gate && ly->wgate && ly->wgate->type == 30;
    if (ly->wgate && !gates_f) /* Muse-Glimmer: the output gates from the
                                  same input */
        t[nt++] =
            (struct janas_matvec_task){.type = (int)ly->wgate->type,
                                       .w = data(m, ly->wgate),
                                       .x = in,
                                       .y = m->big,
                                       .rows = m->a->head_gate ? m->n_head : qd,
                                       .cols = cin,
                                       .n_vec = n};
    /* K2-Horizon's mixtures: the values' router here, the values after */
    if (ly->v_exps)
        t[nt++] = janas_m_mova_router(m, ly, in, cin, n);
    janas_m_products(m, janas_m_gpu(m, 0), t, (size_t)nt);
    if (gates_f)
        head_gates(m, ly, n);
    if (ly->v_exps)
        janas_m_mova_values(m, ly, in, cin, n);
    else if (ly->wk && !ly->wv) /* Gemma 4's full layers: V is K, before K's
                                   norm */
        memcpy(m->vv, m->kk, (size_t)n * kvd * sizeof(float));
    /* qwen4exp: past its budget, the sparse attention - not in its MTP
       block, whose indexer is left unused: dense, as llama.cpp's. The
       dense attention only for the tokens within the budget, the position
       (keep + 1) * r - 2 the last (janas_m_qsa): until 6 Dec 2026 every
       token's was computed over all its positions, then written over */
    uint32_t dense = n;
    if (m->ix_heads && ly->ix_q) {
        uint64_t lim =
            (uint64_t)(m->ix_top / m->ix_ratio + 1) * m->ix_ratio - 1;
        dense = pos0 >= lim ? 0 : lim - pos0 < n ? (uint32_t)(lim - pos0) : n;
    }
    if (m->a->zaya) /* its convolutions, shortcuts and delayed value */
        janas_m_zaya_cca(m, ly, n, pos0);
    attn_core(m, ly, n, pos0, ta, dense);
    if (nx) /* the mask rows': the text up to their anchor, and themselves */
        janas_m_zaya_mask_attn(m, ly, n);
    if (m->ix_heads && ly->ix_q)
        janas_m_qsa(m, ly, n, pos0);
    if (m->npu) /* the NPU's calibration (JANAS_NPU_A8=1) */
        janas_m_npu_calib(m, 0, m->ana_layer, m->att, n, qd, qd);
    double tc = now();
    /* the output gate (qwen3next) goes with the quantization now */
    struct tok_job tj = {.m = m, .ly = ly, .n = na};
    if (na < 2 && m->hd.block && !m->hd_off)
        janas_m_hd_quantize(m, m->att, qd, gates_of(m), qd, m->attq,
                            JANAS_QKN(qd), qd, n, 0, 0);
    else if (na < 2)
        for (uint32_t j = 0; j < na; j++)
            att_out_tok(m, ly, j);
    else
        janas_pool_run(m->compute, att_out_worker, &tj);
    struct janas_matvec_task to = {.type = (int)ly->wo->type,
                                   .w = data(m, ly->wo),
                                   .x = m->attq,
                                   .y = m->xn,
                                   .rows = dm,
                                   .cols = qd,
                                   .n_vec = na};
    janas_m_products(m, janas_m_gpu(m, 0), &to, 1);
    if (ly->o_bias) /* gpt-oss: the output's bias */
        for (uint32_t j = 0; j < na; j++)
            add_bias(m->xn + (size_t)j * dm, ly->o_bias, dm);
    if (ly->post_attn)
        janas_m_post_norm(m, f32(m, ly->post_attn), n);
    if (m->a->zaya) /* its own: scaled by vectors */
        janas_m_zaya_attn_residual(m, ly, n);
    else
        janas_m_residual(m, n);
    m->phase[JANAS_PH_WO] += now() - tc;
}

/* The attention of a block whose q, k and v are in m->q, m->kk and m->vv
   (products done): q's and k's norms, RoPE, the keys and values into the
   cache, the attention into m->att. ta: when the layer began (its q, k and
   v counted with it). */
/* dense: the tokens of the block whose dense attention is wanted, from the
   first (all of them but where the sparse attention follows: past its
   budget a token's output is the sparse one, written over it whole) */
static void attn_core(struct janas_llm_model *m, const struct layer *ly,
                      uint32_t n, uint32_t pos0, double ta, uint32_t dense)
{
    uint32_t hd = ly->hd, qd = m->n_head * hd, kvd = ly->n_kv * hd;
    /* the pieces of the pass, each on its own sequence's keys and values
       (janas_llm_model_forward_parts); one on m->cur otherwise - the MTP
       block's calls among them, outside a pass */
    int many = !janas_m_on_cur(m);
    struct janas_llm_part one = {.seq = m->cur, .n = n, .pos0 = pos0};
    uint32_t np = many ? m->n_parts : 1;
    for (uint32_t i = 0; i < np; i++) {
        const struct janas_llm_part *pt = many ? &m->parts[i] : &one;
        uint32_t r0 = many ? m->part_row0[i] : 0;
        struct janas_seq *sq = pt->seq;
        struct tok_job tj = {.m = m,
                             .ly = ly,
                             .first = r0,
                             .n = r0 + pt->n,
                             .pos0 = pt->pos0,
                             .kc_scale = sq->kscale + m->ks_off[ly->slot],
                             .vc_scale = sq->vscale + m->ks_off[ly->slot],
                             .kc = sq->kcache + m->kv_off[ly->slot],
                             .vc = sq->vcache + m->vv_off[ly->slot],
                             .cap = m->kv_cap[ly->slot],
                             .ring = m->kv_ring[ly->slot]};
        janas_pool_run(m->compute, qkv_worker, &tj);
    }
    /* the last token's last head of each, as llama.cpp's graph names them */
    trace_row(m, "Qcur_pos", m->q + (size_t)(n - 1) * qd + (m->n_head - 1) * hd,
              hd);
    trace_row(m, "Kcur_pos",
              m->kk + (size_t)(n - 1) * kvd + (ly->n_kv - 1) * hd, hd);
    trace_row(m, "Vcur", m->vv + (size_t)(n - 1) * kvd + (ly->n_kv - 1) * hd,
              hd);
    double tb = now();
    m->phase[JANAS_PH_QKV] += tb - ta;
    /* attention takes JANAS_LLM_MAX_BLOCK tokens a call; the keys and values
       of the whole block are in the cache already, and each piece sees the
       positions up to its own end, as the block would */
    /* a picture whose tokens see one another: each sees to its end (one
       piece alone: a sequence with pictures is not taken in several) */
    int both = !many && m->cur->n_media && janas_m_media_both(m, pos0, n);
    if (both)
        janas_m_media_last(m, pos0, n, m->att_last);
    for (uint32_t i = 0; i < np; i++) {
        const struct janas_llm_part *pt = many ? &m->parts[i] : &one;
        uint32_t r0 = many ? m->part_row0[i] : 0;
        struct janas_seq *sq = pt->seq;
        int8_t *kc = sq->kcache + m->kv_off[ly->slot];
        int8_t *vc = sq->vcache + m->vv_off[ly->slot];
        float *kcs = sq->kscale + m->ks_off[ly->slot];
        float *vcs = sq->vscale + m->ks_off[ly->slot];
        uint32_t nd = !many && dense < pt->n ? dense : pt->n;
        for (uint32_t s = 0; s < nd; s += JANAS_LLM_MAX_BLOCK) {
            uint32_t len =
                nd - s < JANAS_LLM_MAX_BLOCK ? nd - s : JANAS_LLM_MAX_BLOCK;
            if (both)
                janas_attn_set_last(ly->swa ? m->attn_swa : m->attn,
                                    m->att_last + s);
            /* (Flint: the layer's sink a head; NULL elsewhere) */
            janas_attn_set_sinks(ly->swa ? m->attn_swa : m->attn, ly->sinks);
            janas_attn_run(ly->swa ? m->attn_swa : m->attn, m->compute,
                           m->q + (size_t)(r0 + s) * qd, kc, kcs, vc, vcs, len,
                           pt->pos0 + s, m->att + (size_t)(r0 + s) * qd);
        }
    }
    m->phase[JANAS_PH_ATTN] += now() - tb;
    trace_row(m, "kqv_out", m->att + (size_t)(n - 1) * qd, qd);
}

void janas_m_attn_span(struct janas_llm_model *m, const struct layer *ly,
                       uint32_t row0, uint32_t n, uint32_t pos0)
{
    uint32_t hd = ly->hd, qd = m->n_head * hd, nkv = ly->n_kv;
    uint32_t cap = m->kv_cap[ly->slot];
    struct janas_seq *sq = m->cur;
    int8_t *kc = sq->kcache + m->kv_off[ly->slot];
    int8_t *vc = sq->vcache + m->vv_off[ly->slot];
    float *kcs = sq->kscale + m->ks_off[ly->slot];
    float *vcs = sq->vscale + m->ks_off[ly->slot];
    size_t kb = janas_kv_row_bytes(m->kt, hd),
           vb = janas_kv_row_bytes(m->vt, hd);
    /* what the cache holds at the span's positions, kept aside */
    size_t per = (size_t)n * (kb + vb + 2 * sizeof(float));
    uint8_t *keep = malloc(nkv * per);
    uint32_t last[JANAS_ATTN_MAX_BLOCK];
    if (!keep || n > JANAS_ATTN_MAX_BLOCK || pos0 + n > cap ||
        m->kv_ring[ly->slot]) {
        /* no room: rows that say nothing, which nothing reads as drafts
           (janas_m_zaya_canvas asks for the room before) */
        memset(m->att + (size_t)row0 * qd, 0, (size_t)n * qd * sizeof(float));
        free(keep);
        return;
    }
    for (int back = 0; back < 2; back++) {
        for (uint32_t h = 0; h < nkv; h++) {
            size_t at = (size_t)h * cap + pos0;
            uint8_t *b = keep + h * per;
            void *part[4] = {kc + at * kb, vc + at * vb, kcs + at, vcs + at};
            size_t len[4] = {n * kb, n * vb, n * sizeof(float),
                             n * sizeof(float)};
            for (int i = 0; i < 4; b += len[i], i++) {
                if (back)
                    memcpy(part[i], b, len[i]);
                else
                    memcpy(b, part[i], len[i]);
            }
        }
        if (back)
            break;
        struct tok_job tj = {.m = m,
                             .ly = ly,
                             .first = row0,
                             .n = row0 + n,
                             .pos0 = pos0,
                             .kc_scale = kcs,
                             .vc_scale = vcs,
                             .kc = kc,
                             .vc = vc,
                             .cap = cap,
                             .ring = 0};
        janas_pool_run(m->compute, qkv_worker, &tj);
        for (uint32_t j = 0; j < n; j++)
            last[j] = pos0 + n - 1;
        janas_attn_set_last(m->attn, last);
        janas_attn_run(m->attn, m->compute, m->q + (size_t)row0 * qd, kc, kcs,
                       vc, vcs, n, pos0, m->att + (size_t)row0 * qd);
    }
    free(keep);
}

void janas_m_attn_core(struct janas_llm_model *m, const struct layer *ly,
                       uint32_t n, uint32_t pos0, double ta)
{
    attn_core(m, ly, n, pos0, ta, n);
}

void janas_m_attn_core_qsa(struct janas_llm_model *m, const struct layer *ly,
                           uint32_t n, uint32_t pos0, double ta)
{
    uint32_t dense = n;
    if (m->ix_heads && ly->ix_q) {
        uint64_t lim =
            (uint64_t)(m->ix_top / m->ix_ratio + 1) * m->ix_ratio - 1;
        dense = pos0 >= lim ? 0 : lim - pos0 < n ? (uint32_t)(lim - pos0) : n;
    }
    attn_core(m, ly, n, pos0, ta, dense);
    if (m->ix_heads && ly->ix_q)
        janas_m_qsa(m, ly, n, pos0);
}
