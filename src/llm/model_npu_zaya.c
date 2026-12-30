/* SPDX-License-Identifier: GPL-3.0-or-later
   Copyright (C) 2026 Maurizio Cammalleri */
/*
 * model_npu_zaya.c - ZAYA's layers on the NPU (model_npu_impl.h): what of
 * a layer is the same work for every token - the norms, the attention's
 * four products, the residuals scaled by vectors - in two graphs a layer,
 * and between them, on the CPU, what is not: the convolutions and the
 * attention (model_zaya.c, attention.c), then the router and the one
 * expert a token (model_ffn.c), which a graph of fixed weights cannot
 * choose.
 *
 *   graph 1 of layer l   the residual after the mixture of the layer before
 *                        (the block's embeddings for the first), its norm,
 *                        q, k and v
 *   the CPU              the convolutions on q and k, the attention
 *   graph 2              the output product, the residual, the mixture's
 *                        norm
 *   the CPU              the router and the experts, from that norm
 *
 * As the other whole layers (model_npu.c), the block goes in two halves
 * that take turns: while the NPU runs a graph on one, the CPU does its part
 * of the other. The first half's convolutions and attention come before the
 * second's in every layer, which reads the positions the first kept. The
 * graphs' matrices are the model's at eight bits with a scale a row and
 * their sums at half precision, as the NPU's other graphs: the numbers are
 * near the CPU's, not its bits (and where the router sits between two
 * experts it may take the other).
 *
 * Nothing the pass writes is past mending: the keys, the values and the
 * kept positions are written at the block's own positions, so a pass that
 * fails goes again on the CPU from the embeddings.
 */
#define _GNU_SOURCE
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "model_npu_impl.h"
#include "quant.h"

struct npu_zy {
    int hb;                         /* rows a half */
    struct janas_npu_mm **g1, **g2; /* a layer's two graphs */
    /* a half's buffers (janas_npu_alloc, floats): the residual a layer
       starts from, the one after its attention, the mixture's normalized
       input, the experts' sum, the attention's output and its inputs; the
       router's state (the CPU's alone) */
    float *x[2], *x1[2], *hf[2], *acc[2], *att[2], *q[2], *k[2], *v[2];
    float *st[2];
    int failed; /* could not be made: the CPU's path from then on */
    uint64_t passes;
    double t_wait, t_cpu, make_s;
};

/* out * v[0] + (x * v[1] + v[2]), the three vectors of d: ZAYA's residual
   (model_zaya.c). nm: the names of its five nodes. */
static int residual(struct npu_ir *ir, const char *const nm[7], int out, int x,
                    const float *const v[3], int d)
{
    int c[3];
    for (int i = 0; i < 3; i++)
        c[i] = npu_ir_const(ir, nm[i], "f32", 1, &d, v[i], sizeof(float) * d);
    int a = npu_ir_multiply(ir, nm[3], out, c[0]);
    int b = npu_ir_add(ir, nm[5], npu_ir_multiply(ir, nm[4], x, c[1]), c[2]);
    return npu_ir_add(ir, nm[6], a, b);
}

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
   given), its norm, q, k and v */
static struct janas_npu_mm *graph1(struct janas_llm_model *m,
                                   struct janas_m_npu *n, uint32_t l, char *err,
                                   size_t len)
{
    struct npu_zy *z = n->zy;
    const struct layer *ly = &m->layers[l];
    int B = z->hb, d = (int)m->d_model, ok = 1, xd[2] = {B, d};
    struct npu_ir ir;
    npu_ir_begin(&ir, "janas_zy1");
    int x, x1 = -1, ac = -1;
    if (l == 0) {
        x = npu_ir_param(&ir, "x", "f32", 2, xd);
    } else {
        static const char *const rn[7] = {"fo", "fr",  "fb", "acs",
                                          "xs", "xsb", "x"};
        const float *v[3];
        janas_m_zaya_res(m, l - 1, 1, v);
        x1 = npu_ir_param(&ir, "x1", "f32", 2, xd);
        ac = npu_ir_param(&ir, "acc", "f32", 2, xd);
        x = residual(&ir, rn, ac, x1, v, d);
        npu_ir_result(&ir, x);
    }
    int h16 = npu_ir_convert(
        &ir, "hn16",
        npu_ir_rms_norm(&ir, "hn", x, f32(m, ly->attn_norm), d, m->eps), "f16");
    static const char *const pn[3][3] = {
        {"wq", "q", "q32"}, {"wk", "k", "k32"}, {"wv", "v", "v32"}};
    const struct janas_jns_tensor *t[3] = {ly->wq, ly->wk, ly->wv};
    for (int i = 0; i < 3 && ok; i++) {
        int r = product(&ir, m, t[i], pn[i], h16, &ok);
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
        args[s][na] = z->v[s], rows[na] = B, cols[na++] = kv;
    }
    return made(n, &ir, na, args, rows, cols, l, err, len);
}

/* graph 2 of layer l: the attention's output product, the residual, the
   mixture's norm */
static struct janas_npu_mm *graph2(struct janas_llm_model *m,
                                   struct janas_m_npu *n, uint32_t l, char *err,
                                   size_t len)
{
    struct npu_zy *z = n->zy;
    const struct layer *ly = &m->layers[l];
    int B = z->hb, d = (int)m->d_model, qd = (int)(m->n_head * ly->hd), ok = 1;
    int ad[2] = {B, qd}, xd[2] = {B, d};
    struct npu_ir ir;
    npu_ir_begin(&ir, "janas_zy2");
    int la = npu_ir_param(&ir, "att", "f32", 2, ad);
    int lx = npu_ir_param(&ir, "x", "f32", 2, xd);
    static const char *const on[3] = {"wo", "o", "o32"};
    int o =
        product(&ir, m, ly->wo, on, npu_ir_convert(&ir, "a16", la, "f16"), &ok);
    if (!ok) {
        npu_ir_end(&ir);
        npu_ir_free(&ir);
        snprintf(err, len, "layer %u: a type the NPU does not take", l);
        return NULL;
    }
    static const char *const rn[7] = {"ao", "ar",  "ab", "os",
                                      "xs", "xsb", "x1"};
    const float *v[3];
    janas_m_zaya_res(m, l, 0, v);
    int x1 = residual(&ir, rn, o, lx, v, d);
    npu_ir_result(&ir, x1);
    npu_ir_result(
        &ir, npu_ir_rms_norm(&ir, "hf", x1, f32(m, ly->ffn_norm), d, m->eps));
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

void janas_npu_zaya_free(struct janas_m_npu *n)
{
    struct npu_zy *z = n ? n->zy : NULL;
    if (!z)
        return;
    if (getenv("JANAS_NPU_STATS") && z->passes)
        fprintf(stderr,
                "janas: NPU ZAYA whole layers: %llu blocks, %.2f s waiting "
                "for the NPU, %.2f s of the CPU's parts, %.1f s to make\n",
                (unsigned long long)z->passes, z->t_wait, z->t_cpu, z->make_s);
    /* the lists end with (void *)-1 */
    for (size_t l = 0; z->g1 && z->g1[l] != (void *)-1; l++)
        janas_npu_mm_destroy(z->g1[l]);
    for (size_t l = 0; z->g2 && z->g2[l] != (void *)-1; l++)
        janas_npu_mm_destroy(z->g2[l]);
    free(z->g1), free(z->g2);
    for (int s = 0; s < 2; s++) {
        float *b[] = {z->x[s],   z->x1[s], z->hf[s], z->acc[s],
                      z->att[s], z->q[s],  z->k[s],  z->v[s]};
        for (size_t i = 0; i < sizeof b / sizeof *b; i++)
            if (b[i])
                janas_npu_free(n->u, b[i]);
        free(z->st[s]);
    }
    free(z);
    n->zy = NULL;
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

/* the model's layers as the graphs take them: every matrix of a type the
   NPU reads, one geometry */
static int fits(const struct janas_llm_model *m)
{
    if (!m->a->zaya || !m->cache || m->pred_fn)
        return 0;
    for (uint32_t l = 0; l < m->n_layer; l++) {
        const struct layer *ly = &m->layers[l];
        if (!ly->wq || !ly->wk || !ly->wv || !ly->wo || !ly->attn_norm ||
            !ly->ffn_norm || ly->hd != m->head_dim)
            return 0;
    }
    return 1;
}

static int make(struct janas_llm_model *m, struct janas_m_npu *n)
{
    double t0 = now();
    if (!fits(m))
        return -1;
    struct npu_zy *z = calloc(1, sizeof(*z));
    if (!z)
        return -1;
    n->zy = z;
    uint32_t L = m->n_layer;
    z->g1 = calloc(L + 1, sizeof(*z->g1));
    z->g2 = calloc(L + 1, sizeof(*z->g2));
    if (!z->g1 || !z->g2) {
        free(z->g1), free(z->g2);
        z->g1 = z->g2 = NULL;
        janas_npu_zaya_free(n);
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
        z->st[s] = calloc(B * janas_m_zaya_rw(m), sizeof(float));
        ok &= z->st[s] != NULL;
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
        fprintf(stderr, "janas: NPU: ZAYA's layers stay apart: %s\n", err);
        janas_npu_zaya_free(n);
        n->zy = calloc(1, sizeof(*n->zy));
        if (n->zy)
            n->zy->failed = 1;
        return -1;
    }
    /* the products' graphs are not used beside these */
    janas_npu_drop_products(n);
    if (getenv("JANAS_NPU_STATS"))
        fprintf(stderr, "janas: NPU: ZAYA's %u layers whole, %.1f s to make\n",
                L, z->make_s);
    return 0;
}

static int wait_g(struct npu_zy *z, struct janas_npu_mm *g, int s)
{
    double t0 = now();
    int r = janas_npu_mm_finish_v(g, s);
    z->t_wait += now() - t0;
    return r;
}

/* the last layer's residual, on the CPU: rows of x1 and acc into out */
static void last_residual(const struct janas_llm_model *m, const float *x1,
                          const float *acc, uint32_t rows, float *out)
{
    const float *v[3];
    janas_m_zaya_res(m, m->n_layer - 1, 1, v);
    size_t d = m->d_model;
    for (uint32_t j = 0; j < rows; j++)
        for (size_t i = 0; i < d; i++)
            out[j * d + i] =
                acc[j * d + i] * v[0][i] + (x1[j * d + i] * v[1][i] + v[2][i]);
}

int janas_m_npu_zaya(struct janas_llm_model *m, uint32_t nt, uint32_t pos0)
{
    struct janas_m_npu *n = m->npu;
    static int asked = -1;
    if (asked < 0) {
        const char *e = getenv("JANAS_NPU_LAYERS");
        asked = !(e && atoi(e) <= 0);
    }
    if (!asked || !n || !janas_m_npu_takes(m, nt) || (int)nt > n->block ||
        !janas_m_on_cur(m) || m->cur->n_media || (n->zy && n->zy->failed))
        return -1;
    if (!n->zy && make(m, n) != 0)
        return -1;
    struct npu_zy *z = n->zy;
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
        m->ana_layer = l;
        janas_m_zaya_at_layer(m, l);
        /* the convolutions and the attention, half by half, while the NPU
           runs the other's graph */
        for (int s = 0; s < NH && rc == 0; s++) {
            if (wait_g(z, z->g1[l], s)) {
                rc = -1;
                break;
            }
            double ta = now();
            uint32_t p0 = pos0 + (uint32_t)s * hb;
            m->q = z->q[s], m->kk = z->k[s], m->vv = z->v[s];
            m->att = z->att[s];
            size_t ro = (size_t)s * hb * (ly->n_rot / 2);
            m->rope_cos += ro, m->rope_sin += ro;
            janas_m_zaya_cca(m, ly, c[s], p0);
            janas_m_attn_core(m, ly, c[s], p0, ta);
            m->rope_cos -= ro, m->rope_sin -= ro;
            z->t_cpu += now() - ta;
            rc = janas_npu_mm_begin_v(z->g2[l], s);
        }
        /* the router and the experts, from the mixture's norm */
        for (int s = 0; s < NH && rc == 0; s++) {
            if (wait_g(z, z->g2[l], s)) {
                rc = -1;
                break;
            }
            double ta = now();
            m->xn = z->hf[s];
            for (uint32_t j = 0; j < c[s]; j++)
                janas_q8k_quantize(z->hf[s] + (size_t)j * d,
                                   m->xq + j * JANAS_QKN(d), d);
            float *st = z->st[s], *acc = z->acc[s];
            janas_m_zaya_bufs(m, &st, &acc); /* this half's, for the call */
            int bad = janas_m_moe_block(m, ly, m->cache, &m->j.layers[l], l,
                                        c[s], MOE_ROUTED) != 0;
            janas_m_zaya_bufs(m, &st, &acc);
            if (bad) {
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
    for (int s = 0; s < NH; s++)
        last_residual(m, z->x1[s], z->acc[s], c[s], m->x + (size_t)s * hb * d);
    z->passes++;
    return 0;
}
