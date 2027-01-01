/* SPDX-License-Identifier: GPL-3.0-or-later
   Copyright (C) 2026 Maurizio Cammalleri */
/*
 * model_mla.c - the attention of Ant Group's Ling 3.0 (bailingmoe3), whose
 * keys and values come from one latent vector a position, as llama.cpp's
 * graph computes it (src/models/bailingmoe3.cpp).
 *
 * The layer's normalized input goes through three products: the query's
 * first half (attn_q_a, then a norm, then attn_q_b: n_head heads, each
 * nope numbers without positions and n_rot with), the latent and the key's
 * positional part (attn_kv_a_mqa: rank numbers, normalized, and n_rot, one
 * for all the heads) and a gate a head (attn_gate). A head's key is the
 * latent through that head's matrix (attn_k_b) beside the positional part;
 * its value the latent through another (attn_v_b).
 *
 * llama.cpp keeps the latent in the cache and folds attn_k_b into the
 * queries, a key rank + n_rot wide for every head; here the keys and the
 * values are a head's own, nope + n_rot and vd wide, which is the same
 * sum - q_nope . (K_b^T latent) = (K_b q_nope) . latent - and the plain
 * attention of every other family: its cache, its kernels, its devices. A
 * head is laid positional part first, so that the rotation turns the
 * first n_rot numbers as everywhere, and the values are filled with zeros
 * to the key's width.
 *
 * attn_k_b is read across its rows (the latent's index runs along a
 * quantized row), which no product of the engine does: it is unpacked to
 * floats once, transposed (kbt), and a key is n_head * nope dot products
 * of rank floats.
 */
#include <math.h>
#include <stdlib.h>
#include <string.h>

#include "gpu_token.h"
#include "matvec.h"

#include "model_impl.h"

struct mla_layer {
    const struct janas_jns_tensor *q_a, *q_b, *kv_a, *v_b, *gate, *qn_t, *kn_t;
    const float *q_a_norm, *kv_a_norm;
    float *kbt; /* [head][nope][rank]: attn_k_b transposed */
};

static const struct janas_jns_tensor *
mla_need(const struct janas_jns *j, uint32_t l, const char *suffix, int f32,
         uint64_t d0, uint64_t d1, uint64_t d2, char *err, size_t err_len)
{
    char name[64];
    snprintf(name, sizeof(name), "blk.%u.%s", l, suffix);
    const struct janas_jns_tensor *t = janas_jns_tensor(j, name);
    int ok = t && t->dims[0] == d0 && (!d1 || t->dims[1] == d1) &&
             (!d2 || (t->n_dims == 3 && t->dims[2] == d2)) &&
             (f32 ? t->type == 0
                  : janas_qtype_block_size((int)t->type) != 0 &&
                        (d0 % JANAS_QK == 0 ||
                         janas_qtype_row_bytes((int)t->type, d0) != 0));
    if (!ok) {
        snprintf(err, err_len, "tensor %s missing or unexpected", name);
        return NULL;
    }
    return t;
}

int janas_m_mla_load(struct janas_llm_model *m, const struct janas_jns *j,
                     uint32_t l, struct layer *ly, char *err, size_t err_len)
{
    uint32_t dm = m->d_model, nh = m->n_head, r = m->mla_rank;
    uint32_t qr = m->mla_qrank, np = m->mla_nope, rot = ly->n_rot;
    struct mla_layer *a = calloc(1, sizeof(*a));
    if (!a) {
        snprintf(err, err_len, "out of memory");
        return -1;
    }
    ly->mla = a;
    const struct janas_jns_tensor *qn, *kn, *kb;
#define MLA(var, suffix, f, d0, d1, d2)                                        \
    if (!(var = mla_need(j, l, suffix, f, d0, d1, d2, err, err_len)))          \
        return -1;
    MLA(a->q_a, "attn_q_a.weight", 0, dm, qr, 0)
    MLA(qn, "attn_q_a_norm.weight", 1, qr, 0, 0)
    MLA(a->q_b, "attn_q_b.weight", 0, qr, (uint64_t)nh * (np + rot), 0)
    MLA(a->kv_a, "attn_kv_a_mqa.weight", 0, dm, r + rot, 0)
    MLA(kn, "attn_kv_a_norm.weight", 1, r, 0, 0)
    MLA(kb, "attn_k_b.weight", 0, np, r, nh)
    MLA(a->v_b, "attn_v_b.weight", 0, r, m->mla_vd, nh)
    /* a gate a head: Ling 3.0's; DeepSeek-V2's layers have none */
    char gname[64];
    snprintf(gname, sizeof(gname), "blk.%u.attn_gate.weight", l);
    if (janas_jns_tensor(j, gname)) {
        MLA(a->gate, "attn_gate.weight", 0, dm, nh, 0)
    }
    MLA(ly->wo, "attn_output.weight", 0, (uint64_t)nh * m->mla_vd, dm, 0)
#undef MLA
    a->q_a_norm = f32(m, qn);
    a->kv_a_norm = f32(m, kn);
    a->qn_t = qn;
    a->kn_t = kn;
    /* the layer has keys and values of its own (the attention's core asks
       by wk); no product reads this matrix as the keys' */
    ly->wk = a->kv_a;
    /* the file: head h, row i of rank, column j of nope at
       (h * rank + i) * nope + j */
    size_t per = (size_t)r * np, all = (size_t)nh * per;
    float *w = malloc(all * sizeof(float));
    a->kbt = malloc(all * sizeof(float));
    if (!w || !a->kbt) {
        free(w);
        snprintf(err, err_len, "out of memory");
        return -1;
    }
    janas_dequantize((int)kb->type, data(m, kb), w, all);
    for (uint32_t h = 0; h < nh; h++)
        for (uint32_t i = 0; i < r; i++)
            for (uint32_t c = 0; c < np; c++)
                a->kbt[(size_t)h * per + (size_t)c * r + i] =
                    w[(size_t)h * per + (size_t)i * np + c];
    free(w);
    return 0;
}

/* a token's scratch, in floats: the query's half, the latent and the
   positional part, the gates */
static size_t mla_row(const struct janas_llm_model *m)
{
    return (size_t)m->mla_qrank + m->mla_rank + m->n_rot + m->n_head;
}

int janas_m_mla_alloc(struct janas_llm_model *m, size_t block)
{
    m->mla_f = malloc(block * mla_row(m) * sizeof(float));
    m->mla_q = malloc(block * JANAS_QKN(m->mla_qrank + m->mla_rank) *
                      sizeof(*m->mla_q));
    return m->mla_f && m->mla_q ? 0 : -1;
}

void janas_m_mla_free(struct janas_llm_model *m)
{
    for (uint32_t l = 0; m->layers && l < m->n_layer; l++)
        if (m->layers[l].mla) {
            free(m->layers[l].mla->kbt);
            free(m->layers[l].mla);
        }
    free(m->mla_f);
    free(m->mla_q);
}

struct mla_job {
    struct janas_llm_model *m;
    const struct layer *ly;
    uint32_t n;
    const float *lat, *kpe;
    size_t ls, ks;
};

/* Item (token, head): the head's query turned round where it is -
   positional part first - and its key, the positional part then the
   latent through the head's matrix */
static void heads_worker(void *arg, int tid, int n_threads)
{
    struct mla_job *b = arg;
    struct janas_llm_model *m = b->m;
    const struct mla_layer *a = b->ly->mla;
    uint32_t nh = m->n_head, r = m->mla_rank, np = m->mla_nope;
    uint32_t rot = b->ly->n_rot, hd = b->ly->hd;
    size_t qd = (size_t)nh * hd;
    for (uint32_t it = (uint32_t)tid; it < b->n * nh;
         it += (uint32_t)n_threads) {
        uint32_t j = it / nh, h = it % nh;
        const float *lat = b->lat + (size_t)j * b->ls;
        float *q = m->q + (size_t)j * qd + (size_t)h * hd;
        float *k = m->kk + (size_t)j * qd + (size_t)h * hd;
        float pe[1024]; /* n_rot < head_dim <= 1024, checked at load */
        memcpy(pe, q + np, rot * sizeof(float));
        memmove(q + rot, q, np * sizeof(float));
        memcpy(q, pe, rot * sizeof(float));
        memcpy(k, b->kpe + (size_t)j * b->ks, rot * sizeof(float));
        const float *kb = a->kbt + (size_t)h * np * r;
        for (uint32_t c = 0; c < np; c++)
            k[rot + c] = janas_dot_f32(kb + (size_t)c * r, lat, r);
    }
}

/*
 * The middle of a layer, for n tokens from pos0. In m->q the queries as
 * attn_q_b gives them (n_head heads of nope + n_rot a token), in m->vv the
 * values as attn_v_b does (n_head x vd a token, no gaps); lat: the
 * normalized latents, ls floats apart; kpe: the keys' positional parts, ks
 * apart; gt: n_head gates a token, or NULL (no gates). Leaves in m->att each
 * token's n_head x vd outputs, gated, a token after the other with no gaps.
 */
void janas_m_mla_core(struct janas_llm_model *m, const struct layer *ly,
                      uint32_t n, uint32_t pos0, const float *lat, size_t ls,
                      const float *kpe, size_t ks, const float *gt, double ta)
{
    uint32_t nh = m->n_head, hd = ly->hd, vd = m->mla_vd;
    size_t qd = (size_t)nh * hd, od = (size_t)nh * vd;
    /* the values a head wide, filled with zeros: from the last, each row
       lands at or past where it was */
    for (uint32_t j = n; j-- > 0;)
        for (uint32_t h = nh; h-- > 0;) {
            float *dst = m->vv + (size_t)j * qd + (size_t)h * hd;
            memmove(dst, m->vv + (size_t)j * od + (size_t)h * vd,
                    vd * sizeof(float));
            memset(dst + vd, 0, (hd - vd) * sizeof(float));
        }
    struct mla_job jb = {m, ly, n, lat, kpe, ls, ks};
    janas_pool_run(m->compute, heads_worker, &jb);
    /* the rotation, the cache and the attention, as every family's */
    janas_m_attn_core(m, ly, n, pos0, ta);
    /* a head's first vd numbers, times its gate: from the first, each row
       lands at or before where it was */
    for (uint32_t j = 0; j < n; j++)
        for (uint32_t h = 0; h < nh; h++) {
            const float *s = m->att + (size_t)j * qd + (size_t)h * hd;
            float *o = m->att + (size_t)j * od + (size_t)h * vd;
            float g = gt ? sigmoid(gt[(size_t)j * nh + h]) : 1.0f;
            for (uint32_t i = 0; i < vd; i++)
                o[i] = s[i] * g;
        }
}

void janas_m_mla_layer(struct janas_llm_model *m, const struct layer *ly,
                       uint32_t n, uint32_t pos0)
{
    const struct mla_layer *a = ly->mla;
    uint32_t dm = m->d_model, nh = m->n_head, r = m->mla_rank;
    uint32_t qr = m->mla_qrank, rot = ly->n_rot, hd = ly->hd, vd = m->mla_vd;
    uint32_t qd = nh * hd, od = nh * vd;
    double ta = now();
    /* the scratch's parts, each n rows */
    float *qa = m->mla_f, *lat = qa + (size_t)n * qr;
    float *gt = lat + (size_t)n * (r + rot);
    struct janas_block_q8k *qaq = m->mla_q,
                           *lq = qaq + (size_t)n * JANAS_QKN(qr);
    struct janas_matvec_task t[3] = {{.type = (int)a->q_a->type,
                                      .w = data(m, a->q_a),
                                      .x = m->xq,
                                      .y = qa,
                                      .rows = qr,
                                      .cols = dm,
                                      .n_vec = n},
                                     {.type = (int)a->kv_a->type,
                                      .w = data(m, a->kv_a),
                                      .x = m->xq,
                                      .y = lat,
                                      .rows = r + rot,
                                      .cols = dm,
                                      .n_vec = n},
                                     {.type = a->gate ? (int)a->gate->type : 0,
                                      .w = a->gate ? data(m, a->gate) : NULL,
                                      .x = m->xq,
                                      .y = gt,
                                      .rows = nh,
                                      .cols = dm,
                                      .n_vec = n}};
    janas_m_products(m, janas_m_gpu(m, 0), t, a->gate ? 3 : 2);
    if (!a->gate) /* DeepSeek-V2's: the heads as they are */
        gt = NULL;
    for (uint32_t j = 0; j < n; j++) {
        float *q = qa + (size_t)j * qr, *l = lat + (size_t)j * (r + rot);
        rms_norm(q, q, a->q_a_norm, qr, m->eps);
        rms_norm(l, l, a->kv_a_norm, r, m->eps);
        janas_q8k_quantize(q, qaq + (size_t)j * JANAS_QKN(qr), qr);
        janas_q8k_quantize(l, lq + (size_t)j * JANAS_QKN(r), r);
    }
    trace_row(m, "q_a_norm", qa + (size_t)(n - 1) * qr, qr);
    trace_row(m, "kv_norm", lat + (size_t)(n - 1) * (r + rot), r);
    struct janas_matvec_task u[2] = {{.type = (int)a->q_b->type,
                                      .w = data(m, a->q_b),
                                      .x = qaq,
                                      .y = m->q,
                                      .rows = qd,
                                      .cols = qr,
                                      .n_vec = n},
                                     {.type = (int)a->v_b->type,
                                      .w = data(m, a->v_b),
                                      .x = lq,
                                      .y = m->vv,
                                      .rows = od,
                                      .cols = r,
                                      .n_vec = n}};
    janas_m_products(m, janas_m_gpu(m, 0), u, 2);
    janas_m_mla_core(m, ly, n, pos0, lat, r + rot, lat + r, r + rot, gt, ta);
    double tc = now();
    for (uint32_t j = 0; j < n; j++)
        janas_q8k_quantize(m->att + (size_t)j * od,
                           m->attq + (size_t)j * JANAS_QKN(od), od);
    trace_row(m, "mla_gated", m->att + (size_t)(n - 1) * od, od);
    struct janas_matvec_task to = {.type = (int)ly->wo->type,
                                   .w = data(m, ly->wo),
                                   .x = m->attq,
                                   .y = m->xn,
                                   .rows = dm,
                                   .cols = od,
                                   .n_vec = n};
    janas_m_products(m, janas_m_gpu(m, 0), &to, 1);
    trace_row(m, "mla_out", m->xn + (size_t)(n - 1) * dm, dm);
    janas_m_residual(m, n);
    m->phase[JANAS_PH_WO] += now() - tc;
}

/* The layer for the GPU's whole pass (gpu_token_mla.c): its products as
   tasks, the norms and attn_k_b transposed where they are. */
void janas_m_mla_gpu_layer(const struct janas_llm_model *m,
                           const struct layer *ly,
                           struct janas_gpu_tok_layer *g)
{
    const struct mla_layer *a = ly->mla;
    uint32_t dm = m->d_model, nh = m->n_head, r = m->mla_rank;
    uint32_t qd = nh * ly->hd, od = nh * m->mla_vd;
#define TASK(t, rw, cl)                                                        \
    (struct janas_matvec_task)                                                 \
    {                                                                          \
        .type = (int)(t)->type, .w = data(m, t), .rows = (rw), .cols = (cl)    \
    }
    g->mla_qa = TASK(a->q_a, m->mla_qrank, dm);
    g->mla_qb = TASK(a->q_b, qd, m->mla_qrank);
    g->mla_kva = TASK(a->kv_a, r + ly->n_rot, dm);
    g->mla_vb = TASK(a->v_b, od, r);
    if (a->gate)
        g->agate = TASK(a->gate, nh, dm);
    g->wo = TASK(ly->wo, dm, od);
#undef TASK
    /* the attention's shaders ask whether the layer has queries, keys and
       values of its own by these: it has, made by its own products */
    g->wq = g->mla_qb;
    g->wk = g->mla_kva;
    g->wv = g->mla_vb;
    g->mla_qn = a->q_a_norm;
    g->mla_kn = a->kv_a_norm;
    g->mla_kbt = a->kbt;
}

const struct janas_jns_tensor *janas_m_mla_tensor(const struct layer *ly,
                                                  int which)
{
    const struct mla_layer *a = ly->mla;
    const struct janas_jns_tensor *t[7] = {a->q_a,  a->qn_t, a->q_b, a->kv_a,
                                           a->kn_t, a->v_b,  a->gate};
    return which >= 0 && which < 7 ? t[which] : NULL;
}
