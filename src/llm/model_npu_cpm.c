/* SPDX-License-Identifier: GPL-3.0-or-later
   Copyright (C) 2026 Maurizio Cammalleri */
/*
 * model_npu_cpm.c - a mixture's layers on the NPU (model_npu_impl.h; arch.h
 * npu_pair: MiniCPM5's, Mellum 2's), in the shape of ZAYA's
 * (model_npu_zaya.c): what of a layer is the same work for every token in
 * two graphs a layer, and between them, on the CPU, what is not.
 *
 *   graph 1 of layer l   the residual with the feed-forward of the layer
 *                        before added (the block's embeddings for the
 *                        first), its norm, q, k, v and the output gates
 *                        where the model has them (MiniCPM5); in a layer
 *                        of K2-Horizon's with routed values, the norm
 *                        itself in v's place, and the CPU makes the
 *                        values from it (model_mova.c); in a layer of
 *                        LFM2's that is a short convolution, the input's
 *                        product alone (b, c and x), the convolution on
 *                        the CPU (model_sconv.c) and its output product
 *                        in graph 2; in a recurrent layer of Ling 3.0's, q,
 *                        k, v, the decays' and the output gates'
 *                        products and the norm itself (the betas are
 *                        the CPU's), the recurrence on the CPU
 *                        (model_rec.c); in an attention of Ling 3.0's,
 *                        from a latent (model_mla.c), the whole chain -
 *                        the query's half, its norm, the queries; the
 *                        latent, its norm, the values; the key's
 *                        positional part; the gates - and the CPU lays
 *                        the heads
 *   the CPU              the attention (a window layer's too, with its
 *                        own rotation), its output gated
 *   graph 2              the output product, the residual, the
 *                        feed-forward's norm
 *   the CPU              the router and the experts with the shared one
 *                        (a leading layer's dense feed-forward the same
 *                        way), from that norm
 *
 * The block goes in two halves that take turns, as the other whole layers.
 * The graphs' matrices are the model's at eight bits with a scale a row and
 * their sums at half precision: the numbers are near the CPU's, not its
 * bits. Keys and values are written at the block's own positions, so a
 * pass that fails goes again on the CPU from the embeddings.
 */
#define _GNU_SOURCE
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "model_npu_impl.h"
#include "quant.h"
#include "vmath.h"

struct npu_cpm {
    int hb;                         /* rows a half */
    struct janas_npu_mm **g1, **g2; /* a layer's two graphs */
    /* a half's buffers (janas_npu_alloc, floats): the residual a layer
       starts from, the one after its attention, the feed-forward's
       normalized input, its output, the attention's output and inputs,
       the output gates */
    float *x[2], *x1[2], *hf[2], *acc[2], *att[2], *q[2], *k[2], *v[2];
    float *gt[2];
    float *hn[2];  /* K2-Horizon: the attention's normalized input */
    float *bcx[2]; /* LFM2: a short convolution's b, c and x; Ling 3.0: a
                      recurrent layer's q, k, v, decays' and gates'
                      products */
    float *lat[2], *kpe[2]; /* Ling 3.0's attention: the latent, the key's
                               positional part */
    int failed;             /* could not be made: the CPU's path from then on */
    uint64_t passes;
    double t_wait, t_cpu, make_s;
};

/* W h as f32, W the tensor t at eight bits; nm: the weights', the
   product's and the result's names */
static int product(struct npu_ir *ir, struct janas_llm_model *m,
                   const struct janas_jns_tensor *t, const char *const nm[3],
                   int h16, int *ok)
{
    size_t rows, cols;
    float *f = janas_npu_deq(m, t, &rows, &cols, 0);
    if (!f) {
        *ok = 0;
        return -1;
    }
    return npu_ir_convert(
        ir, nm[2],
        npu_ir_matmul_tb(ir, nm[1], h16,
                         janas_npu_weights(ir, nm[0], f, rows, cols, ok), NULL),
        "f32");
}

/* the same of a matrix already in floats (f, freed) */
static int product_f(struct npu_ir *ir, float *f, size_t rows, size_t cols,
                     const char *const nm[3], int h16, int *ok)
{
    if (!f) {
        *ok = 0;
        return -1;
    }
    return npu_ir_convert(
        ir, nm[2],
        npu_ir_matmul_tb(ir, nm[1], h16,
                         janas_npu_weights(ir, nm[0], f, rows, cols, ok), NULL),
        "f32");
}

/* rows r0 .. r0 + n of the matrix f (cols wide) on their own (malloc'd) */
static float *rows_of(const float *f, size_t r0, size_t n, size_t cols)
{
    float *p = f ? malloc(n * cols * sizeof(float)) : NULL;
    if (p)
        memcpy(p, f + r0 * cols, n * cols * sizeof(float));
    return p;
}

/* Ling 3.0's recurrent layer: its five products as one, d_inner rows each
   - q, k, v, the decays', the output gates' - as model_rec.c lays them */
static float *kda_weights(struct janas_llm_model *m, const struct layer *ly)
{
    const struct janas_jns_tensor *t[5] = {ly->kda_q, ly->kda_k, ly->kda_v,
                                           ly->ssm_f, ly->ssm_z};
    size_t di = m->d_inner, d = m->d_model;
    float *f = malloc(5 * di * d * sizeof(float));
    for (int p = 0; f && p < 5; p++) {
        float *one =
            janas_npu_deq_matrix(m, (int)t[p]->type, data(m, t[p]), di, d);
        if (!one) {
            free(f);
            return NULL;
        }
        memcpy(f + (size_t)p * di * d, one, di * d * sizeof(float));
        free(one);
    }
    return f;
}

/* graph 1's part of an attention of Ling 3.0's, from the layer's norm hn
   (h16 at half precision): the results the queries, the normalized
   latent, the key's positional part, the values, the gates */
static void mla_chain(struct npu_ir *ir, struct janas_llm_model *m,
                      const struct layer *ly, int h16, int *ok)
{
    static const char *const nm[6][3] = {
        {"wqa", "qa", "qa32"},    {"wqb", "qf", "qf32"},
        {"wlat", "lat", "lat32"}, {"wkpe", "kpe", "kpe32"},
        {"wvb", "vf", "vf32"},    {"wg", "g", "g32"}};
    const struct janas_jns_tensor *qa = janas_m_mla_tensor(ly, 0),
                                  *qn = janas_m_mla_tensor(ly, 1),
                                  *qb = janas_m_mla_tensor(ly, 2),
                                  *kva = janas_m_mla_tensor(ly, 3),
                                  *kn = janas_m_mla_tensor(ly, 4),
                                  *vb = janas_m_mla_tensor(ly, 5),
                                  *gt = janas_m_mla_tensor(ly, 6);
    size_t d = m->d_model, r = m->mla_rank, qr = m->mla_qrank;
    size_t rot = ly->n_rot, qd = (size_t)m->n_head * ly->hd,
           od = (size_t)m->n_head * m->mla_vd;
    int a = product_f(
        ir, janas_npu_deq_matrix(m, (int)qa->type, data(m, qa), qr, d), qr, d,
        nm[0], h16, ok);
    if (!*ok)
        return;
    int an = npu_ir_rms_norm_g(ir, "qan", a, f32(m, qn), (int)qr, m->eps, 1);
    int qf = product_f(
        ir, janas_npu_deq_matrix(m, (int)qb->type, data(m, qb), qd, qr), qd, qr,
        nm[1], npu_ir_convert(ir, "qan16", an, "f16"), ok);
    float *kv =
        janas_npu_deq_matrix(m, (int)kva->type, data(m, kva), r + rot, d);
    int lat = product_f(ir, rows_of(kv, 0, r, d), r, d, nm[2], h16, ok);
    int kpe = product_f(ir, rows_of(kv, r, rot, d), rot, d, nm[3], h16, ok);
    free(kv);
    if (!*ok)
        return;
    int ln = npu_ir_rms_norm_g(ir, "latn", lat, f32(m, kn), (int)r, m->eps, 1);
    int vf = product_f(
        ir, janas_npu_deq_matrix(m, (int)vb->type, data(m, vb), od, r), od, r,
        nm[4], npu_ir_convert(ir, "latn16", ln, "f16"), ok);
    /* the gate a head is Ling 3.0's; DeepSeek-V2's layers have none */
    int g = gt ? product_f(ir,
                           janas_npu_deq_matrix(m, (int)gt->type, data(m, gt),
                                                m->n_head, d),
                           m->n_head, d, nm[5], h16, ok)
               : -1;
    if (!*ok)
        return;
    npu_ir_result(ir, qf);
    npu_ir_result(ir, ln);
    npu_ir_result(ir, kpe);
    npu_ir_result(ir, vf);
    if (gt)
        npu_ir_result(ir, g);
}

static struct janas_npu_mm *made(struct janas_m_npu *n, struct npu_ir *ir,
                                 int na, float *args[2][8], int *rows,
                                 int *cols, uint32_t l, char *err, size_t len)
{
    struct janas_npu_mm *g =
        janas_npu_graph_create(n->u, ir, na, args[0], rows, cols, err, len);
    if (g && janas_npu_mm_bind_alt(g, na, args[1])) {
        snprintf(err, len, "layer %u: no second binding", l);
        janas_npu_mm_destroy(g);
        return NULL;
    }
    return g;
}

/* graph 1 of layer l: the residual it starts from (the first layer's is
   given), its norm, q, k, v and the output gates */
static struct janas_npu_mm *graph1(struct janas_llm_model *m,
                                   struct janas_m_npu *n, uint32_t l, char *err,
                                   size_t len)
{
    struct npu_cpm *z = n->cpm;
    const struct layer *ly = &m->layers[l];
    int B = z->hb, d = (int)m->d_model, ok = 1, xd[2] = {B, d};
    struct npu_ir ir;
    npu_ir_begin(&ir, "janas_cpm1");
    int x;
    if (l == 0) {
        x = npu_ir_param(&ir, "x", "f32", 2, xd);
    } else {
        int x1 = npu_ir_param(&ir, "x1", "f32", 2, xd);
        int ac = npu_ir_param(&ir, "acc", "f32", 2, xd);
        x = npu_ir_add(&ir, "x", x1, ac);
        npu_ir_result(&ir, x);
    }
    int hn = npu_ir_rms_norm_g(&ir, "hn", x, f32(m, ly->attn_norm), d, m->eps,
                               (int)m->norm_groups);
    int h16 = npu_ir_convert(&ir, "hn16", hn, "f16");
    int kda = m->a->rec == JANAS_REC_KDA;
    if (ly->rec && kda) { /* Ling 3.0's: five products, and the norm */
        static const char *const kn[3] = {"wkda", "kda", "kda32"};
        int di5 = 5 * (int)m->d_inner;
        int r = product_f(&ir, kda_weights(m, ly), (size_t)di5, (size_t)d, kn,
                          h16, &ok);
        if (!ok) {
            npu_ir_end(&ir);
            npu_ir_free(&ir);
            snprintf(err, len, "layer %u: a type the NPU does not take", l);
            return NULL;
        }
        npu_ir_result(&ir, r);
        npu_ir_result(&ir, hn);
        float *ra[2][8];
        int rr[8], rc[8], rn = 0;
        for (int s = 0; s < 2; s++) {
            rn = 0;
            if (l) {
                ra[s][rn] = z->x1[s], rr[rn] = B, rc[rn++] = d;
                ra[s][rn] = z->acc[s], rr[rn] = B, rc[rn++] = d;
            }
            ra[s][rn] = z->x[s], rr[rn] = B, rc[rn++] = d;
            ra[s][rn] = z->bcx[s], rr[rn] = B, rc[rn++] = di5;
            ra[s][rn] = z->hn[s], rr[rn] = B, rc[rn++] = d;
        }
        return made(n, &ir, rn, ra, rr, rc, l, err, len);
    }
    if (ly->mla) { /* Ling 3.0's attention from a latent */
        mla_chain(&ir, m, ly, h16, &ok);
        if (!ok) {
            npu_ir_end(&ir);
            npu_ir_free(&ir);
            snprintf(err, len, "layer %u: a type the NPU does not take", l);
            return NULL;
        }
        float *ra[2][8];
        int rr[8], rc[8], rn = 0;
        for (int s = 0; s < 2; s++) {
            rn = 0;
            if (l) {
                ra[s][rn] = z->x1[s], rr[rn] = B, rc[rn++] = d;
                ra[s][rn] = z->acc[s], rr[rn] = B, rc[rn++] = d;
            }
            ra[s][rn] = z->x[s], rr[rn] = B, rc[rn++] = d;
            ra[s][rn] = z->q[s], rr[rn] = B,
            rc[rn++] = (int)(m->n_head * ly->hd);
            ra[s][rn] = z->lat[s], rr[rn] = B, rc[rn++] = (int)m->mla_rank;
            ra[s][rn] = z->kpe[s], rr[rn] = B, rc[rn++] = (int)ly->n_rot;
            ra[s][rn] = z->v[s], rr[rn] = B,
            rc[rn++] = (int)(m->n_head * m->mla_vd);
            if (janas_m_mla_tensor(ly, 6)) /* its gates, if it has them */
                ra[s][rn] = z->gt[s], rr[rn] = B, rc[rn++] = (int)m->n_head;
        }
        return made(n, &ir, rn, ra, rr, rc, l, err, len);
    }
    if (ly->rec) { /* LFM2's short convolution: b, c and x */
        static const char *const bn[3] = {"wbcx", "bcx", "bcx32"};
        int r = product(&ir, m, ly->sc_in, bn, h16, &ok);
        if (!ok) {
            npu_ir_end(&ir);
            npu_ir_free(&ir);
            snprintf(err, len, "layer %u: a type the NPU does not take", l);
            return NULL;
        }
        npu_ir_result(&ir, r);
        float *ra[2][8];
        int rr[8], rc[8], rn = 0;
        for (int s = 0; s < 2; s++) {
            rn = 0;
            if (l) {
                ra[s][rn] = z->x1[s], rr[rn] = B, rc[rn++] = d;
                ra[s][rn] = z->acc[s], rr[rn] = B, rc[rn++] = d;
            }
            ra[s][rn] = z->x[s], rr[rn] = B, rc[rn++] = d;
            ra[s][rn] = z->bcx[s], rr[rn] = B, rc[rn++] = 3 * d;
        }
        return made(n, &ir, rn, ra, rr, rc, l, err, len);
    }
    static const char *const pn[4][3] = {{"wq", "q", "q32"},
                                         {"wk", "k", "k32"},
                                         {"wv", "v", "v32"},
                                         {"wg", "g", "g32"}};
    const struct janas_jns_tensor *t[4] = {ly->wq, ly->wk, ly->wv, ly->wgate};
    for (int i = 0; i < (ly->wgate ? 4 : 3) && ok; i++) {
        /* routed values: the norm in their place, for the CPU */
        int r =
            i == 2 && ly->v_exps ? hn : product(&ir, m, t[i], pn[i], h16, &ok);
        if (ok)
            npu_ir_result(&ir, r);
    }
    if (!ok) {
        npu_ir_end(&ir);
        npu_ir_free(&ir);
        snprintf(err, len, "layer %u: a type the NPU does not take", l);
        return NULL;
    }
    int qd = (int)(m->n_head * ly->hd), kv = (int)(ly->n_kv * ly->hd);
    float *args[2][8];
    int rows[8], cols[8], na = 0;
    for (int s = 0; s < 2; s++) {
        na = 0;
        if (l) {
            args[s][na] = z->x1[s], rows[na] = B, cols[na++] = d;
            args[s][na] = z->acc[s], rows[na] = B, cols[na++] = d;
        }
        args[s][na] = z->x[s], rows[na] = B, cols[na++] = d;
        args[s][na] = z->q[s], rows[na] = B, cols[na++] = qd;
        args[s][na] = z->k[s], rows[na] = B, cols[na++] = kv;
        if (ly->v_exps)
            args[s][na] = z->hn[s], rows[na] = B, cols[na++] = d;
        else
            args[s][na] = z->v[s], rows[na] = B, cols[na++] = kv;
        if (ly->wgate)
            args[s][na] = z->gt[s], rows[na] = B, cols[na++] = qd;
    }
    return made(n, &ir, na, args, rows, cols, l, err, len);
}

/* graph 2 of layer l: the attention's output product, the residual, the
   feed-forward's norm */
static struct janas_npu_mm *graph2(struct janas_llm_model *m,
                                   struct janas_m_npu *n, uint32_t l, char *err,
                                   size_t len)
{
    struct npu_cpm *z = n->cpm;
    const struct layer *ly = &m->layers[l];
    /* (a short convolution's output is as wide as the model; Ling 3.0's
       recurrent layer's d_inner, its attention's n_head x the values'
       width) */
    int kda = m->a->rec == JANAS_REC_KDA;
    int B = z->hb, d = (int)m->d_model,
        qd = ly->rec && kda ? (int)m->d_inner
             : ly->rec      ? d
             : ly->mla      ? (int)(m->n_head * m->mla_vd)
                            : (int)(m->n_head * ly->hd),
        ok = 1;
    int ad[2] = {B, qd}, xd[2] = {B, d};
    struct npu_ir ir;
    npu_ir_begin(&ir, "janas_cpm2");
    int la = npu_ir_param(&ir, "att", "f32", 2, ad);
    int lx = npu_ir_param(&ir, "x", "f32", 2, xd);
    static const char *const on[3] = {"wo", "o", "o32"};
    int o = product(&ir, m,
                    ly->rec && kda ? ly->ssm_out
                    : ly->rec      ? ly->sc_out
                                   : ly->wo,
                    on, npu_ir_convert(&ir, "a16", la, "f16"), &ok);
    if (!ok) {
        npu_ir_end(&ir);
        npu_ir_free(&ir);
        snprintf(err, len, "layer %u: a type the NPU does not take", l);
        return NULL;
    }
    if (ly->o_bias) { /* gpt-oss: the output's bias */
        int bd[2] = {1, d};
        o = npu_ir_add(&ir, "ob", o,
                       npu_ir_const(&ir, "wob", "f32", 2, bd, ly->o_bias,
                                    (size_t)d * sizeof(float)));
    }
    int x1 = npu_ir_add(&ir, "x1", lx, o);
    npu_ir_result(&ir, x1);
    npu_ir_result(&ir, npu_ir_rms_norm_g(&ir, "hf", x1, f32(m, ly->ffn_norm), d,
                                         m->eps, (int)m->norm_groups));
    float *args[2][8];
    int rows[8], cols[8], na = 0;
    for (int s = 0; s < 2; s++) {
        na = 0;
        args[s][na] = z->att[s], rows[na] = B, cols[na++] = qd;
        args[s][na] = z->x[s], rows[na] = B, cols[na++] = d;
        args[s][na] = z->x1[s], rows[na] = B, cols[na++] = d;
        args[s][na] = z->hf[s], rows[na] = B, cols[na++] = d;
    }
    return made(n, &ir, na, args, rows, cols, l, err, len);
}

void janas_npu_cpm_free(struct janas_m_npu *n)
{
    struct npu_cpm *z = n ? n->cpm : NULL;
    if (!z)
        return;
    if (getenv("JANAS_NPU_STATS") && z->passes)
        fprintf(stderr,
                "janas: NPU mixture whole layers: %llu blocks, %.2f s "
                "waiting for the NPU, %.2f s of the CPU's parts, %.1f s to "
                "make\n",
                (unsigned long long)z->passes, z->t_wait, z->t_cpu, z->make_s);
    /* the lists end with (void *)-1 */
    for (size_t l = 0; z->g1 && z->g1[l] != (void *)-1; l++)
        janas_npu_mm_destroy(z->g1[l]);
    for (size_t l = 0; z->g2 && z->g2[l] != (void *)-1; l++)
        janas_npu_mm_destroy(z->g2[l]);
    free(z->g1), free(z->g2);
    for (int s = 0; s < 2; s++) {
        float *b[] = {z->x[s],   z->x1[s],  z->hf[s], z->acc[s], z->att[s],
                      z->q[s],   z->k[s],   z->v[s],  z->gt[s],  z->hn[s],
                      z->bcx[s], z->lat[s], z->kpe[s]};
        for (size_t i = 0; i < sizeof b / sizeof *b; i++)
            if (b[i])
                janas_npu_free(n->u, b[i]);
    }
    free(z);
    n->cpm = NULL;
}

static float *nalloc(struct janas_m_npu *n, size_t floats, int *ok)
{
    float *p = janas_npu_alloc(n->u, sizeof(float) * floats);
    if (!p)
        *ok = 0;
    else
        memset(p, 0, sizeof(float) * floats);
    return p;
}

/* the model's layers as the graphs take them: one geometry, every part */
static int fits(const struct janas_llm_model *m)
{
    if (!m->a->npu_pair || !m->cache || m->pred_fn)
        return 0;
    for (uint32_t l = 0; l < m->n_layer; l++) {
        const struct layer *ly = &m->layers[l];
        if (ly->rec && m->a->rec == JANAS_REC_KDA) { /* Ling 3.0's */
            if (!ly->kda_q || !ly->kda_k || !ly->kda_v || !ly->ssm_f ||
                !ly->ssm_z || !ly->ssm_out || !ly->ssm_beta || !ly->attn_norm ||
                !ly->ffn_norm)
                return 0;
            continue;
        }
        if (ly->rec) { /* else only LFM2's short convolutions */
            if (m->a->rec != JANAS_REC_SCONV || !ly->sc_in || !ly->sc_out ||
                !ly->attn_norm || !ly->ffn_norm)
                return 0;
            continue;
        }
        if (ly->mla) { /* its tensors checked at load */
            if (!ly->wo || !ly->attn_norm || !ly->ffn_norm ||
                ly->hd != m->head_dim)
                return 0;
            continue;
        }
        if (!ly->wq || !ly->wk || (!ly->wv && !ly->v_exps) || !ly->wo ||
            (m->a->gate_own && !ly->wgate) || !ly->attn_norm || !ly->ffn_norm ||
            ly->hd != m->head_dim)
            return 0;
    }
    return 1;
}

static int make(struct janas_llm_model *m, struct janas_m_npu *n)
{
    double t0 = now();
    if (!fits(m))
        return -1;
    struct npu_cpm *z = calloc(1, sizeof(*z));
    if (!z)
        return -1;
    n->cpm = z;
    uint32_t L = m->n_layer;
    z->g1 = calloc(L + 1, sizeof(*z->g1));
    z->g2 = calloc(L + 1, sizeof(*z->g2));
    if (!z->g1 || !z->g2) {
        free(z->g1), free(z->g2);
        z->g1 = z->g2 = NULL;
        janas_npu_cpm_free(n);
        return -1;
    }
    z->g1[L] = z->g2[L] = (void *)-1;
    z->hb = n->block / 2;
    size_t B = (size_t)z->hb, d = m->d_model, qd = m->n_head * m->head_dim,
           kv = m->n_head_kv * m->head_dim;
    int ok = 1;
    for (int s = 0; s < 2; s++) {
        z->x[s] = nalloc(n, B * d, &ok);
        z->x1[s] = nalloc(n, B * d, &ok);
        z->hf[s] = nalloc(n, B * d, &ok);
        z->acc[s] = nalloc(n, B * d, &ok);
        z->att[s] = nalloc(n, B * qd, &ok);
        z->q[s] = nalloc(n, B * qd, &ok);
        z->k[s] = nalloc(n, B * kv, &ok);
        z->v[s] = nalloc(n, B * kv, &ok);
        z->gt[s] = nalloc(n, B * qd, &ok);
        if (m->n_vexp || m->a->rec == JANAS_REC_KDA)
            z->hn[s] = nalloc(n, B * d, &ok);
        if (m->a->rec == JANAS_REC_SCONV)
            z->bcx[s] = nalloc(n, B * 3 * d, &ok);
        if (m->a->rec == JANAS_REC_KDA)
            z->bcx[s] = nalloc(n, B * 5 * m->d_inner, &ok);
        if (m->a->mla) {
            z->lat[s] = nalloc(n, B * m->mla_rank, &ok);
            z->kpe[s] = nalloc(n, B * m->n_rot, &ok);
        }
    }
    char err[256] = "no memory";
    janas_npu_prep_begin(n, 2 * (int)L);
    for (uint32_t l = 0; ok && l < L; l++) {
        if (!(z->g1[l] = graph1(m, n, l, err, sizeof err)))
            ok = 0;
        janas_npu_prep_step(n);
        if (ok && !(z->g2[l] = graph2(m, n, l, err, sizeof err)))
            ok = 0;
        janas_npu_prep_step(n);
    }
    janas_npu_prep_end(n);
    z->make_s = now() - t0;
    n->setup_s += z->make_s;
    if (!ok) {
        fprintf(stderr, "janas: NPU: the mixture's layers stay apart: %s\n",
                err);
        janas_npu_cpm_free(n);
        n->cpm = calloc(1, sizeof(*n->cpm));
        if (n->cpm)
            n->cpm->failed = 1;
        return -1;
    }
    /* the products' graphs are not used beside these */
    janas_npu_drop_products(n);
    if (getenv("JANAS_NPU_STATS"))
        fprintf(stderr,
                "janas: NPU: the mixture's %u layers whole, %.1f s to make\n",
                L, z->make_s);
    return 0;
}

static int wait_g(struct npu_cpm *z, struct janas_npu_mm *g, int s)
{
    double t0 = now();
    int r = janas_npu_mm_finish_v(g, s);
    z->t_wait += now() - t0;
    return r;
}

/* the attention's output gated, as the CPU's path does before wo */
struct gate_job {
    float *att;
    const float *gates;
    uint32_t qd, n;
    int soft; /* K2-Horizon's gate, log2(1 + 2^g) */
};

static void gate_worker(void *arg, int tid, int n_threads)
{
    struct gate_job *g = arg;
    for (uint32_t j = (uint32_t)tid; j < g->n; j += (uint32_t)n_threads) {
        float *a = g->att + (size_t)j * g->qd;
        const float *q = g->gates + (size_t)j * g->qd;
        for (uint32_t i = 0; i < g->qd; i++)
            a[i] = g->soft ? janas_gate_soft(a[i], q[i])
                           : janas_gate_det(a[i], q[i]);
    }
}

/* K2-Horizon's routed values of half s, rows tokens, from the norm the
   graph gave (z->hn), into m->vv: the router and the experts on the CPU */
static void routed_values(struct janas_llm_model *m, struct npu_cpm *z,
                          const struct layer *ly, int s, uint32_t rows)
{
    uint32_t d = m->d_model;
    for (uint32_t j = 0; j < rows; j++)
        janas_q8k_quantize(z->hn[s] + (size_t)j * d, m->xq + j * JANAS_QKN(d),
                           d);
    struct janas_matvec_task r = janas_m_mova_router(m, ly, m->xq, d, rows);
    janas_m_products(m, janas_m_gpu(m, 0), &r, 1);
    janas_m_mova_values(m, ly, m->xq, d, rows);
}

/* the feed-forward of half s from its norm (z->hf), into z->acc: the
   router and the experts with the shared one, or a leading layer's dense
   one. The block's residual is lent as the place of the sum. */
static int feed_forward(struct janas_llm_model *m, struct npu_cpm *z,
                        const struct layer *ly, uint32_t l, int s,
                        uint32_t rows)
{
    uint32_t d = m->d_model;
    float *sx = m->x;
    m->xn = z->hf[s];
    for (uint32_t j = 0; j < rows; j++)
        janas_q8k_quantize(z->hf[s] + (size_t)j * d, m->xq + j * JANAS_QKN(d),
                           d);
    memset(z->acc[s], 0, sizeof(float) * rows * d);
    m->x = z->acc[s];
    int bad = janas_m_moe_block(m, ly, m->cache, &m->j.layers[l], l, rows,
                                ly->dense ? MOE_SHARED : MOE_ALL) != 0;
    m->x = sx;
    return bad ? -1 : 0;
}

int janas_m_npu_cpm(struct janas_llm_model *m, uint32_t nt, uint32_t pos0)
{
    struct janas_m_npu *n = m->npu;
    static int asked = -1;
    if (asked < 0) {
        const char *e = getenv("JANAS_NPU_LAYERS");
        asked = !(e && atoi(e) <= 0);
    }
    if (!asked || !n || !janas_m_npu_takes(m, nt) || (int)nt > n->block ||
        !janas_m_on_cur(m) || m->cur->n_media || (n->cpm && n->cpm->failed))
        return -1;
    if (!n->cpm && make(m, n) != 0)
        return -1;
    struct npu_cpm *z = n->cpm;
    uint32_t L = m->n_layer, d = m->d_model, hb = (uint32_t)z->hb;
    uint32_t c[2] = {nt < hb ? nt : hb, nt > hb ? nt - hb : 0};
    int NH = c[1] ? 2 : 1;
    for (int s = 0; s < NH; s++)
        memcpy(z->x[s], m->x + (size_t)s * hb * d, sizeof(float) * c[s] * d);
    float *sxn = m->xn, *sq = m->q, *sk = m->kk, *sv = m->vv, *sa = m->att;
    int npu_use = m->npu_use;
    m->npu_use = 0; /* no products of the NPU's beside these graphs */
    int rc = 0;
    for (int s = 0; s < NH && rc == 0; s++)
        rc = janas_npu_mm_begin_v(z->g1[0], s);
    for (uint32_t l = 0; l < L && rc == 0; l++) {
        const struct layer *ly = &m->layers[l];
        uint32_t qd = m->n_head * ly->hd;
        m->ana_layer = l;
        /* the attention, half by half, while the NPU runs the other's */
        for (int s = 0; s < NH && rc == 0; s++) {
            if (wait_g(z, z->g1[l], s)) {
                rc = -1;
                break;
            }
            double ta = now();
            uint32_t p0 = pos0 + (uint32_t)s * hb;
            if (ly->rec && m->a->rec == JANAS_REC_KDA) {
                /* Ling 3.0's recurrence on the CPU, from the graph's
                   products and the betas of its norm; the second half
                   goes on from the state the first left */
                float *sbig = m->big;
                uint32_t rp = m->cur->replay;
                m->big = z->bcx[s], m->att = z->att[s];
                janas_m_rec_ba(m, ly, z->hn[s], c[s]);
                if (s)
                    m->cur->replay = 0, m->rec_cont = 1;
                janas_m_rec_core(m, ly, c[s], ta);
                m->cur->replay = rp, m->rec_cont = 0;
                m->big = sbig;
                z->t_cpu += now() - ta;
                rc = janas_npu_mm_begin_v(z->g2[l], s);
                continue;
            }
            if (ly->rec) {
                /* LFM2's short convolution on the CPU: the second half
                   goes on from the state the first left, the tokens to
                   replay (if any) already in it */
                float *sbig = m->big;
                uint32_t rp = m->cur->replay;
                m->big = z->bcx[s], m->att = z->att[s];
                if (s)
                    m->cur->replay = 0, m->rec_cont = 1;
                janas_m_sconv_core(m, ly, c[s]);
                m->cur->replay = rp, m->rec_cont = 0;
                m->big = sbig;
                z->t_cpu += now() - ta;
                rc = janas_npu_mm_begin_v(z->g2[l], s);
                continue;
            }
            m->q = z->q[s], m->kk = z->k[s], m->vv = z->v[s];
            m->att = z->att[s];
            /* the rotation's tables are the block's, row j its token j:
               the second half starts hb rows in (a window layer's apart) */
            size_t ro = (size_t)s * hb * (ly->n_rot / 2);
            float **rc_ = ly->swa ? &m->rope_cos_swa : &m->rope_cos,
                  **rs_ = ly->swa ? &m->rope_sin_swa : &m->rope_sin;
            *rc_ += ro, *rs_ += ro;
            if (ly->v_exps)
                routed_values(m, z, ly, s, c[s]);
            if (ly->mla) /* the heads laid, the attention, its gates */
                janas_m_mla_core(
                    m, ly, c[s], p0, z->lat[s], m->mla_rank, z->kpe[s],
                    ly->n_rot, janas_m_mla_tensor(ly, 6) ? z->gt[s] : NULL, ta);
            else
                janas_m_attn_core(m, ly, c[s], p0, ta);
            *rc_ -= ro, *rs_ -= ro;
            if (ly->wgate) {
                struct gate_job gj = {z->att[s], z->gt[s], qd, c[s],
                                      m->a->gate_soft};
                janas_pool_run(m->compute, gate_worker, &gj);
            }
            z->t_cpu += now() - ta;
            rc = janas_npu_mm_begin_v(z->g2[l], s);
        }
        /* the feed-forward, from its norm */
        for (int s = 0; s < NH && rc == 0; s++) {
            if (wait_g(z, z->g2[l], s)) {
                rc = -1;
                break;
            }
            double ta = now();
            if (feed_forward(m, z, ly, l, s, c[s]) != 0) {
                rc = -1;
                break;
            }
            z->t_cpu += now() - ta;
            if (l + 1 < L)
                rc = janas_npu_mm_begin_v(z->g1[l + 1], s);
        }
    }
    /* anything in flight */
    for (int s = 0; s < NH; s++)
        for (uint32_t l = 0; l < L; l++) {
            janas_npu_mm_finish_v(z->g1[l], s);
            janas_npu_mm_finish_v(z->g2[l], s);
        }
    m->xn = sxn, m->q = sq, m->kk = sk, m->vv = sv, m->att = sa;
    m->npu_use = npu_use;
    if (rc) {
        /* the block's embeddings are untouched, and what was written is
           at the block's own positions: the CPU makes the pass again */
        fprintf(stderr, "janas: NPU failed in the middle of a block: the "
                        "CPU's\n");
        z->failed = 1;
        return -1;
    }
    /* the last layer's residual with its feed-forward */
    for (int s = 0; s < NH; s++) {
        float *out = m->x + (size_t)s * hb * d;
        for (size_t i = 0; i < (size_t)c[s] * d; i++)
            out[i] = z->x1[s][i] + z->acc[s][i];
    }
    z->passes++;
    return 0;
}
