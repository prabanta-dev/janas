/* SPDX-License-Identifier: GPL-3.0-or-later
   Copyright (C) 2026 Maurizio Cammalleri */
/*
 * model_gdp.c - the recurrent layers of NemoChonk (model_nc.c), "gated
 * delta product", as llama.cpp's nemochonk.cpp build_gdp computes them.
 *
 * Group g (of n_kh) keeps a state of ssm_hd value rows over ds key
 * numbers, DeltaNet's (deltanet.h) with fewer rows than columns. A token
 * makes GDP_STEPS updates of it, each with a key, a value and a beta of
 * its own, and one read:
 *
 *   q, k_s, v_s      a causal conv of d_conv taps over the channels
 *                    q (n_kh ds) | k (steps, n_kh, ds) | v (steps, n_kh,
 *                    ssm_hd), then SiLU; q and each k L2-normalized
 *   beta_s           sigmoid(ssm_beta x)            (steps, n_kh)
 *   decay            exp(softplus(ssm_alpha x + dt) A), the log-decay held
 *                    above decay_min if the file gives one: on the first
 *                    step only, the others leave the state as it is
 *   out              the state read by q after the last step
 *
 * then out times SiLU(attn_gate x), an RMS norm over each group's ssm_hd
 * numbers times ssm_norm, and attn_output.
 *
 * NVIDIA's Dory 2.0 (model_dory.c) has the same layer with a group's rows
 * in several value heads (m->gdp_vpg of them, each with a decay and betas
 * of its own on the group's keys and query: as many states as value heads,
 * laid one after the other in the group's) and the conv's channels in
 * another order (v | k | q: m->gdp_qo, gdp_ko, gdp_vo say where each
 * begins).
 *
 * The state is in float in ssm_buf (two uint16 units a number), with the
 * two buffers, the replay of logged tokens and the log of DeltaNet's
 * layers (model_rec.c): log_mixed holds the conv's inputs, log_beta the
 * betas (n_vh = steps x n_kh a token) and log_decay the decays (the first
 * n_kh of n_vh).
 */
#define _GNU_SOURCE
#include <math.h>
#include <stdlib.h>
#include <string.h>

#include "deltanet.h"
#include "matvec.h"
#include "vmath.h"

#include "model_impl.h"

#define GDP_STEPS 3

struct gdp_job {
    struct janas_llm_model *m;
    const struct layer *ly;
    uint32_t n;
};

/* ggml's softplus: x past 20 as it is */
static inline float softplus(float x)
{
    return x > 20.0f ? x : log1pf(expf(x));
}

/* x / sqrt(sum x^2 + eps), in place: llama.cpp's build_gdn_l2_norm */
static void l2_norm(float *x, uint32_t n, float eps)
{
    float ss = 0.0f;
    for (uint32_t i = 0; i < n; i++)
        ss += x[i] * x[i];
    float inv = 1.0f / sqrtf(ss + eps);
    for (uint32_t i = 0; i < n; i++)
        x[i] *= inv;
}

/* 1. The conv, item = 8 channels across all the rows (the replayed ones,
      then the call's), as Mamba-2's without a bias. */
static void conv_worker(void *arg, int tid, int n_threads)
{
    struct gdp_job *a = arg;
    struct janas_llm_model *m = a->m;
    uint32_t cc = m->conv_ch, dc = m->d_conv, rp = m->cur->replay;
    size_t sz = (size_t)m->n_rec * (dc - 1) * cc;
    float *src = m->cur->conv_buf +
                 (size_t)(m->rec_cont ? 1 - m->cur->src : m->cur->src) * sz +
                 (size_t)a->ly->slot * (dc - 1) * cc;
    float *dst = m->cur->conv_buf + (size_t)(1 - m->cur->src) * sz +
                 (size_t)a->ly->slot * (dc - 1) * cc;
    const float *wt = a->ly->conv_t;
    for (uint32_t c0 = (uint32_t)tid * 8; c0 < cc;
         c0 += (uint32_t)n_threads * 8)
        for (uint32_t c = c0; c < c0 + 8 && c < cc; c++) {
            float win[MAX_CONV];
            for (uint32_t i = 0; i + 1 < dc; i++)
                win[i] = src[(size_t)i * cc + c];
            for (uint32_t t = 0; t < rp + a->n; t++) {
                if (t == rp && rp > 0)
                    for (uint32_t i = 0; i + 1 < dc; i++)
                        src[(size_t)i * cc + c] = win[i];
                win[dc - 1] = m->mixed[(size_t)t * cc + c];
                float s = 0.0f;
                for (uint32_t i = 0; i < dc; i++)
                    s += win[i] * wt[(size_t)i * cc + c];
                m->conv_out[(size_t)t * cc + c] = s / (1.0f + expf(-s));
                for (uint32_t i = 0; i + 1 < dc; i++)
                    win[i] = win[i + 1];
            }
            for (uint32_t i = 0; i + 1 < dc; i++)
                dst[(size_t)i * cc + c] = win[i];
        }
}

/* 2. The recurrence, item = a group: its state stays in one core's cache
      for all the rows of the call. Each row's q and keys are normalized
      here, in place (a group's are this thread's alone). */
static void scan_worker(void *arg, int tid, int n_threads)
{
    struct gdp_job *a = arg;
    struct janas_llm_model *m = a->m;
    uint32_t ng = m->n_kh, hd = m->ssm_hd, ds = m->ds, cc = m->conv_ch;
    uint32_t nv = m->n_vh, di = m->d_inner, rp = m->cur->replay;
    uint32_t qo = m->gdp_qo, ko = m->gdp_ko, vo = m->gdp_vo;
    /* a group's value heads, each sv rows of its state */
    uint32_t vpg = m->gdp_vpg ? m->gdp_vpg : 1, sv = hd / vpg, nh = ng * vpg;
    size_t per = (size_t)ng * hd * ds; /* floats a layer */
    size_t sz = (size_t)m->n_rec * per;
    float *base = (float *)(void *)m->cur->ssm_buf;
    float scale = 1.0f / sqrtf((float)ds), junk[MAX_SSM_DIM];
    for (uint32_t g = (uint32_t)tid; g < ng; g += (uint32_t)n_threads) {
        size_t off = (size_t)a->ly->slot * per + (size_t)g * hd * ds;
        float *M = base +
                   (size_t)(m->rec_cont ? 1 - m->cur->src : m->cur->src) * sz +
                   off;
        float *D = base + (size_t)(1 - m->cur->src) * sz + off;
        for (uint32_t t = 0; t < rp + a->n; t++) {
            if (t == rp) {
                if (M != D)
                    memcpy(D, M, (size_t)hd * ds * sizeof(float));
                M = D;
            }
            float *co = m->conv_out + (size_t)t * cc;
            float *q = co + qo + (size_t)g * ds;
            l2_norm(q, ds, 1e-6f);
            for (uint32_t s = 0; s < GDP_STEPS; s++) {
                float *k = co + ko + ((size_t)s * ng + g) * ds;
                const float *v = co + vo + ((size_t)s * ng + g) * hd;
                l2_norm(k, ds, 1e-6f);
                /* the state decays on the first step, is read on the last */
                int last = s == GDP_STEPS - 1 && t >= rp;
                for (uint32_t r = 0; r < vpg; r++) {
                    uint32_t h = g * vpg + r;
                    janas_gdn_step(M + (size_t)r * sv * ds, q, k,
                                   v + (size_t)r * sv,
                                   s ? 1.0f : m->decay[(size_t)t * nv + h],
                                   m->beta[(size_t)t * nv + s * nh + h], scale,
                                   last ? m->att + (size_t)(t - rp) * di +
                                              (size_t)g * hd + (size_t)r * sv
                                        : junk,
                                   ds, sv);
                }
            }
        }
    }
}

/* 3. out times SiLU(gate), then the RMS norm of each group, item = (token,
      group). */
static void gate_worker(void *arg, int tid, int n_threads)
{
    struct gdp_job *a = arg;
    struct janas_llm_model *m = a->m;
    uint32_t ng = m->n_kh, hd = m->ssm_hd;
    const float *w = f32(m, a->ly->ssm_norm);
    for (uint32_t it = (uint32_t)tid; it < a->n * ng;
         it += (uint32_t)n_threads) {
        uint32_t j = it / ng, g = it % ng;
        float *o = m->att + (size_t)j * m->d_inner + (size_t)g * hd;
        const float *z =
            m->big + (size_t)j * m->qkvz_dim + m->conv_ch + (size_t)g * hd;
        for (uint32_t i = 0; i < hd; i++)
            o[i] *= z[i] / (1.0f + expf(-z[i]));
        rms_norm(o, o, w + (size_t)g * hd, hd, m->eps);
    }
}

/* The middle of a layer, on the block's rows 0 .. n - 1 of big (q | k | v,
   then the gate), ba (the betas, then the alphas) and att (its output) and
   on m->cur's state: the replayed rows and the call's, the conv, the
   recurrence, the gate, the log. */
static void gdp_core(struct janas_llm_model *m, const struct layer *ly,
                     uint32_t n, double ta)
{
    uint32_t ng = m->n_kh * (m->gdp_vpg ? m->gdp_vpg : 1); /* value heads */
    uint32_t nv = m->n_vh, cc = m->conv_ch;
    uint32_t di = m->d_inner, qz = m->qkvz_dim, rp = m->cur->replay;
    size_t L = JANAS_LLM_MAX_BLOCK;
    float *lm = m->cur->log_mixed + (size_t)ly->slot * L * cc;
    float *lb = m->cur->log_beta + (size_t)ly->slot * L * nv;
    float *ld = m->cur->log_decay + (size_t)ly->slot * L * nv;
    /* rows 0 .. rp - 1: the logged tokens to replay, then this call's */
    memcpy(m->mixed, lm, (size_t)rp * cc * sizeof(float));
    memcpy(m->beta, lb, (size_t)rp * nv * sizeof(float));
    memcpy(m->decay, ld, (size_t)rp * nv * sizeof(float));
    const float *dtb = f32(m, ly->dt_bias), *A = f32(m, ly->ssm_a);
    for (uint32_t j = 0; j < n; j++) {
        const float *b = m->ba + (size_t)j * 2 * nv;
        float *be = m->beta + (size_t)(rp + j) * nv;
        float *de = m->decay + (size_t)(rp + j) * nv;
        memcpy(m->mixed + (size_t)(rp + j) * cc, m->big + (size_t)j * qz,
               cc * sizeof(float));
        for (uint32_t i = 0; i < nv; i++) {
            be[i] = 1.0f / (1.0f + expf(-b[i]));
            de[i] = 1.0f; /* past the groups: not read */
        }
        for (uint32_t g = 0; g < ng; g++) {
            float lg = softplus(b[nv + g] + dtb[g]) * A[g];
            if (m->decay_min < 0.0f)
                lg = fminf(fmaxf(lg, m->decay_min), 0.0f);
            de[g] = expf(lg);
        }
    }
    double tb = now();
    m->phase[JANAS_PH_QKV] += tb - ta;
    trace_row(m, "qkv", m->mixed + (size_t)(rp + n - 1) * cc, cc);
    struct gdp_job gj = {m, ly, n};
    janas_pool_run(m->compute, conv_worker, &gj);
    trace_row(m, "conv_out", m->conv_out + (size_t)(rp + n - 1) * cc, cc);
    janas_pool_run(m->compute, scan_worker, &gj);
    trace_row(m, "gdp_raw", m->att + (size_t)(n - 1) * di, di);
    janas_pool_run(m->compute, gate_worker, &gj);
    trace_row(m, "gdp_gated", m->att + (size_t)(n - 1) * di, di);
    /* logged for a call that may be taken back; a longer one is not */
    if (n <= JANAS_LLM_MAX_BLOCK) {
        memcpy(lm, m->mixed + (size_t)rp * cc, (size_t)n * cc * sizeof(float));
        memcpy(lb, m->beta + (size_t)rp * nv, (size_t)n * nv * sizeof(float));
        memcpy(ld, m->decay + (size_t)rp * nv, (size_t)n * nv * sizeof(float));
    }
    m->phase[JANAS_PH_SSM] += now() - tb;
}

/* One of the layer's products on the normalized block, rows wide, into y
   (stride floats from a token's to the next's). */
static struct janas_matvec_task product(struct janas_llm_model *m,
                                        const struct janas_jns_tensor *t,
                                        float *y, uint32_t rows,
                                        uint32_t stride, uint32_t n)
{
    return (struct janas_matvec_task){.type = (int)t->type,
                                      .w = data(m, t),
                                      .x = m->xq,
                                      .y = y,
                                      .rows = rows,
                                      .cols = m->d_model,
                                      .n_vec = n,
                                      .y_stride = stride};
}

void janas_m_gdp_layer(struct janas_llm_model *m, const struct layer *ly,
                       uint32_t n)
{
    uint32_t dm = m->d_model, ng = m->n_kh, ds = m->ds, hd = m->ssm_hd;
    uint32_t nv = m->n_vh, di = m->d_inner, qz = m->qkvz_dim;
    uint32_t qo = m->gdp_qo, ko = m->gdp_ko, vo = m->gdp_vo;
    uint32_t nh = ng * (m->gdp_vpg ? m->gdp_vpg : 1); /* value heads */
    size_t nbi = di / JANAS_QK;
    double ta = now();
    /* q | k | v in the conv's channel order, the gate after them; the
       betas, then the alphas, a token's side by side */
    struct janas_matvec_task t[6] = {
        product(m, ly->wq, m->big + qo, ng * ds, qz, n),
        product(m, ly->wk, m->big + ko, GDP_STEPS * ng * ds, qz, n),
        product(m, ly->wv, m->big + vo, GDP_STEPS * ng * hd, qz, n),
        product(m, ly->wgate, m->big + m->conv_ch, di, qz, n),
        product(m, ly->nc_beta, m->ba, nv, 2 * nv, n),
        product(m, ly->nc_alpha, m->ba + nv, nh, 2 * nv, n)};
    if (m->a->dory) {
        /* Dory 2.0's: each from the layer's floats (model_dory.c) */
        const struct janas_jns_tensor *w[6] = {
            ly->wq, ly->wk, ly->wv, ly->wgate, ly->nc_beta, ly->nc_alpha};
        for (int i = 0; i < 6; i++)
            janas_m_dory_product(m, w[i], m->xn, t[i].y, (uint32_t)t[i].rows,
                                 dm, n, (uint32_t)t[i].y_stride);
    } else {
        janas_m_products(m, janas_m_gpu(m, 0), t, 3);
        janas_m_products(m, janas_m_gpu(m, 0), t + 3, 3);
    }
    if (janas_m_on_cur(m)) {
        gdp_core(m, ly, n, ta);
    } else {
        /* several pieces (janas_llm_model_forward_parts): each on its own
           sequence's state, the core shown its rows alone */
        float *big = m->big, *ba = m->ba, *att = m->att;
        struct janas_seq *cur = m->cur;
        for (uint32_t i = 0; i < m->n_parts; i++) {
            uint32_t r0 = m->part_row0[i];
            m->big = big + (size_t)r0 * qz;
            m->ba = ba + (size_t)r0 * 2 * nv;
            m->att = att + (size_t)r0 * di;
            m->cur = m->parts[i].seq;
            gdp_core(m, ly, m->parts[i].n, ta);
        }
        m->big = big;
        m->ba = ba;
        m->att = att;
        m->cur = cur;
    }
    double tc = now();
    if (m->a->dory) {
        janas_m_dory_product(m, ly->wo, m->att, m->xn, dm, di, n, 0);
    } else {
        for (uint32_t j = 0; j < n; j++)
            janas_q8k_quantize(m->att + (size_t)j * di, m->attq + j * nbi, di);
        struct janas_matvec_task to = {.type = (int)ly->wo->type,
                                       .w = data(m, ly->wo),
                                       .x = m->attq,
                                       .y = m->xn,
                                       .rows = dm,
                                       .cols = di,
                                       .n_vec = n};
        janas_m_products(m, janas_m_gpu(m, 0), &to, 1);
    }
    trace_row(m, "gdp_out", m->xn + (size_t)(n - 1) * dm, dm);
    janas_m_residual(m, n);
    m->phase[JANAS_PH_WO] += now() - tc;
}

void janas_m_gdp_core(struct janas_llm_model *m, const struct layer *ly,
                      uint32_t n, double ta)
{
    gdp_core(m, ly, n, ta);
}
