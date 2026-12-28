/* SPDX-License-Identifier: GPL-3.0-or-later
   Copyright (C) 2026 Maurizio Cammalleri */
/*
 * model_npu_hc.c - qwen4exp's layers on the NPU, whole (JANAS_NPU_HC=0 to
 * leave them apart):
 * the model's dense work in two graphs a layer, the CPU's between them.
 *
 *   graph 1  the streams plus the last FFN's output (times 2 sigmoid of
 *            its inject / hc_n); the mix before the token mixer - each
 *            stream normalized, the gate's two products of low rank, the
 *            mean of the streams times sigmoid of their gates - and its
 *            inject; the mixer's input products (q|k|v and z of a
 *            recurrent layer, q with its gates, k, v of an attention one)
 *   CPU      the recurrence (betas and alphas, the state) or the attention
 *            (with the sparse attention past its budget), output gated
 *   graph 2  the mixer's output product, added to the streams likewise; the
 *            mix before the FFN and its inject; the shared expert, times
 *            the sigmoid of its gate
 *   CPU      the router and the routed experts, added to the shared one's
 *
 * as model_hc.c computes them, in FP16 on the NPU (INT8 weights with a
 * scale a row, the mixes' FP16): close to the CPU's, not the same bits. The
 * block goes in two halves: while the NPU runs a graph on one, the CPU
 * does its part of the other. The layer with the n-gram embeddings has its
 * sum and the n-grams on the CPU, before its graph 1.
 *
 * Where the tuner gives the prompt's blocks to the NPU. Qwen4-35B-A3B's
 * Q4_K_M on a Core Ultra 9 185H, a 510-token prompt: 139.6 tokens/s
 * against 101.0 with the products' rows split between the NPU and the CPU
 * and 90 on the CPU alone, the reply's tokens at 20.3 as before; against
 * llama.cpp's Q8_0 in blocks of 256, the first token at par with the CPU's
 * (244 and 212 of 256 on two texts, the CPU 239 and 213; 12 Dec 2026).
 * The graphs take 31 s to make the first time, 12 s from the cache.
 */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "lamq.h"
#include "model_npu_impl.h"
#include "quant.h"
#include "vmath.h"

struct npu_hc {
    int hb;                         /* rows a half */
    struct janas_npu_mm **g1, **g2; /* a layer's two graphs */
    /* a half's buffers (janas_npu_alloc, floats): the streams by turns
       (graph 1 reads 0 and writes 1, graph 2 back), the FFN's output (the
       shared expert's, then the routed ones added), the two injects, the
       mixes' outputs, the mixer's output, its inputs */
    float *res[2][2], *xo[2], *inja[2], *injf[2], *xn[2], *xnf[2], *att[2];
    float *big[2], *q[2], *k[2], *v[2];
    int failed; /* could not be made: the CPU's path from then on */
    uint64_t passes;
    double t_wait, t_cpu, make_s;
};

static float sigmoidf(float x)
{
    return 1.0f / (1.0f + expf(-x));
}

/* ---- the graphs ---- */

/* a mix's matrix as floats (malloc'd): bf16 (the trunk's) as it is, the
   others as model_npu.c reads them */
static float *deq_mix(const struct janas_llm_model *m,
                      const struct janas_jns_tensor *t, size_t *rows,
                      size_t *cols)
{
    if (t->type != 30)
        return janas_npu_deq(m, t, rows, cols, 0);
    *cols = t->dims[0], *rows = t->dims[1];
    size_t ne = *rows * *cols;
    float *f = malloc(sizeof(float) * ne);
    const uint16_t *w = data(m, t);
    for (size_t i = 0; f && i < ne; i++) {
        uint32_t u = (uint32_t)w[i] << 16;
        memcpy(&f[i], &u, 4);
    }
    return f;
}

/* a constant f32 number, broadcast against anything */
static int sc32(struct npu_ir *ir, const char *name, float v)
{
    int one = 1;
    return npu_ir_const(ir, name, "f32", 1, &one, &v, sizeof v);
}

/* f (freed) as FP16 weights, rows x cols */
static int weights16(struct npu_ir *ir, const char *name, float *f, size_t rows,
                     size_t cols, int *ok)
{
    uint16_t *h = f ? malloc(2 * rows * cols) : NULL;
    if (!h) {
        free(f);
        *ok = 0;
        return -1;
    }
    for (size_t i = 0; i < rows * cols; i++)
        h[i] = janas_fp32_to_fp16(f[i]);
    int dims[2] = {(int)rows, (int)cols};
    int l = npu_ir_const(ir, name, "f16", 2, dims, h, 2 * rows * cols);
    free(h), free(f);
    return l;
}

static int reshape3(struct npu_ir *ir, const char *name, int a, int d0, int d1,
                    int d2)
{
    int dims[3] = {d0, d1, d2};
    return npu_ir_reshape(ir, name, a, 3, dims);
}

static int reshape2(struct npu_ir *ir, const char *name, int a, int d0, int d1)
{
    int dims[2] = {d0, d1};
    return npu_ir_reshape(ir, name, a, 2, dims);
}

/* r3 (B x H x d, f32) plus o (B x d, f32) times 2 sigmoid(inj / H), inj
   B x H f32: combine_worker's sum */
static int combine(struct npu_ir *ir, const char *p, int r3, int o, int inj,
                   int B, int H, int d)
{
    char nm[8][32];
    static const char *part[8] = {"ih", "ihs", "sg", "two",
                                  "w",  "w3",  "o3", "ow"};
    for (int i = 0; i < 8; i++)
        snprintf(nm[i], sizeof nm[i], "%s_%s", p, part[i]);
    int w = npu_ir_binary(ir, nm[1], "Multiply", inj,
                          sc32(ir, nm[0], 1.0f / (float)H));
    w = npu_ir_unary(ir, nm[2], "Sigmoid", w);
    w = npu_ir_binary(ir, nm[4], "Multiply", w, sc32(ir, nm[3], 2.0f));
    int w3 = reshape3(ir, nm[5], w, B, H, 1);
    int o3 = reshape3(ir, nm[6], o, B, 1, d);
    int add = npu_ir_binary(ir, nm[7], "Multiply", o3, w3);
    char an[32];
    snprintf(an, sizeof an, "%s_sum", p);
    return npu_ir_binary(ir, an, "Add", r3, add);
}

/* hc_mix of r3 (B x H x d, f32) with mix k's weights: the input of the
   sublayer (B x d) in *x16 (FP16) and *x32 (f32), its inject (B x H,
   f32) in *inj */
static void mix(struct npu_ir *ir, struct janas_llm_model *m,
                const struct layer *ly, int k, int r3, int B, int *ok, int *x16,
                int *x32, int *inj)
{
    int H = (int)m->hc_n, d = (int)m->d_model, R = (int)m->hc_rank;
    const char *p = k ? "f" : "a";
    char nm[24][32];
    static const char *part[24] = {"sq",  "ms",  "eps", "rt",  "xh", "nw",
                                   "xw",  "h16", "x2",  "wd",  "lo", "ih",
                                   "los", "lsg", "lsi", "wu",  "g",  "g3",
                                   "gs",  "p",   "s",   "ih2", "sm", "xn"};
    for (int i = 0; i < 24; i++)
        snprintf(nm[i], sizeof nm[i], "%s_%s", p, part[i]);
    /* each stream normalized with its own weights (rms_norm, in f32) */
    int sq = npu_ir_binary(ir, nm[0], "Multiply", r3, r3);
    int ms = npu_ir_reduce_mean(ir, nm[1], sq, 2);
    int rt = npu_ir_unary(
        ir, nm[3], "Sqrt",
        npu_ir_binary(ir, nm[2], "Add", ms, sc32(ir, "eps", m->eps)));
    int xh = npu_ir_binary(ir, nm[4], "Divide", r3, rt);
    int wd2[2] = {H, d};
    int nw = npu_ir_const(ir, nm[5], "f32", 2, wd2, f32(m, ly->hc_norm[k]),
                          sizeof(float) * (size_t)H * d);
    int xw = npu_ir_binary(ir, nm[6], "Multiply", xh, nw);
    int h16 = npu_ir_convert(ir, nm[7], xw, "f16");
    int x2 = reshape2(ir, nm[8], h16, B, H * d);
    /* the gate: silu(down x / H), up */
    size_t r, c;
    float *fd = deq_mix(m, ly->hc_down[k], &r, &c);
    if (fd && (r != (size_t)R || c != (size_t)H * d))
        free(fd), fd = NULL;
    int lo = npu_ir_matmul_tb(ir, nm[10], x2,
                              weights16(ir, nm[9], fd, r, c, ok), NULL);
    lo = npu_ir_multiply(ir, nm[12], lo,
                         npu_ir_scalar(ir, nm[11], 1.0f / (float)H));
    lo = npu_ir_multiply(ir, nm[14], lo,
                         npu_ir_unary(ir, nm[13], "Sigmoid", lo));
    float *fu = deq_mix(m, ly->hc_up[k], &r, &c);
    if (fu && (r != (size_t)H * d || c != (size_t)R))
        free(fu), fu = NULL;
    int g = npu_ir_matmul_tb(ir, nm[16], lo,
                             weights16(ir, nm[15], fu, r, c, ok), NULL);
    int g3 = reshape3(ir, nm[17], g, B, H, d);
    int pr = npu_ir_multiply(ir, nm[19], h16,
                             npu_ir_unary(ir, nm[18], "Sigmoid", g3));
    int s = npu_ir_reduce(ir, nm[20], "ReduceSum", pr, 1);
    s = npu_ir_multiply(ir, nm[22], s,
                        npu_ir_scalar(ir, nm[21], 1.0f / (float)H));
    *x16 = reshape2(ir, nm[23], s, B, d);
    char cn[32];
    snprintf(cn, sizeof cn, "%s_x32", p);
    *x32 = npu_ir_convert(ir, cn, *x16, "f32");
    /* the inject, from the normalized streams */
    float *fi = deq_mix(m, ly->hc_inject[k], &r, &c);
    if (fi && (r != (size_t)H || c != (size_t)H * d))
        free(fi), fi = NULL;
    char wn[32], in[32], i32[32];
    snprintf(wn, sizeof wn, "%s_wi", p);
    snprintf(in, sizeof in, "%s_inj", p);
    snprintf(i32, sizeof i32, "%s_inj32", p);
    *inj = npu_ir_convert(
        ir, i32,
        npu_ir_matmul_tb(ir, in, x2, weights16(ir, wn, fi, r, c, ok), NULL),
        "f32");
}

/* a product of x16 (B x cols) by tensor t, INT8 weights; NULL t: -1 */
static int prod(struct npu_ir *ir, struct janas_llm_model *m,
                const struct janas_jns_tensor *t, const char *name, int x16,
                int perm, int *ok)
{
    size_t r, c;
    float *f = janas_npu_deq(m, t, &r, &c, perm);
    char wn[32];
    snprintf(wn, sizeof wn, "%s_w", name);
    return npu_ir_matmul_tb(ir, name, x16,
                            janas_npu_weights(ir, wn, f, r, c, ok), NULL);
}

/* the widths of layer l's mixer: its input products' outputs, as m->big
   (q|k|v and z) or q (with its gates), k, v hold them */
static int q_width(const struct janas_llm_model *m, const struct layer *ly)
{
    return 2 * (int)(m->n_head * ly->hd); /* attn_gate: q and its gates */
}

static int kv_width(const struct layer *ly)
{
    return (int)(ly->n_kv * ly->hd);
}

static int att_width(const struct janas_llm_model *m, const struct layer *ly)
{
    return ly->rec ? (int)m->d_inner : (int)(m->n_head * ly->hd);
}

/* graph 1 of layer l: comb with the last FFN's sum */
static struct janas_npu_mm *graph1(struct janas_llm_model *m,
                                   struct janas_m_npu *n, uint32_t l, int comb,
                                   char *err, size_t err_len)
{
    struct npu_hc *h = n->hc;
    const struct layer *ly = &m->layers[l];
    int B = h->hb, H = (int)m->hc_n, d = (int)m->d_model, ok = 1;
    struct npu_ir ir;
    npu_ir_begin(&ir, "janas_hc1");
    int rd[2] = {B, H * d}, od[2] = {B, d}, id[2] = {B, H};
    int lr = npu_ir_param(&ir, "res", "f32", 2, rd);
    int lo = comb ? npu_ir_param(&ir, "xo", "f32", 2, od) : -1;
    int li = comb ? npu_ir_param(&ir, "inj", "f32", 2, id) : -1;
    int r3 = reshape3(&ir, "r3", lr, B, H, d);
    if (comb)
        r3 = combine(&ir, "c", r3, lo, li, B, H, d);
    npu_ir_result(&ir, reshape2(&ir, "res_out", r3, B, H * d));
    int x16, x32, inj;
    mix(&ir, m, ly, 0, r3, B, &ok, &x16, &x32, &inj);
    npu_ir_result(&ir, x32);
    npu_ir_result(&ir, inj);
    int na = 0;
    float *args[2][10];
    int rows[10], cols[10];
    if (ly->rec) {
        /* q|k|v and z in one product, as m->big holds them */
        size_t r1, c1, r2, c2;
        float *f1 = janas_npu_deq(m, ly->ssm_qkv, &r1, &c1, 0),
              *f2 = janas_npu_deq(m, ly->ssm_z, &r2, &c2, 0);
        float *f = f1 && f2 && c1 == (size_t)d && c2 == (size_t)d &&
                           r1 + r2 == (size_t)m->qkvz_dim
                       ? realloc(f1, sizeof(float) * (r1 + r2) * (size_t)d)
                       : NULL;
        if (f) {
            memcpy(f + r1 * (size_t)d, f2, sizeof(float) * r2 * (size_t)d);
        } else {
            free(f1);
            ok = 0;
        }
        free(f2);
        npu_ir_result(
            &ir, npu_ir_convert(&ir, "qkvz32",
                                npu_ir_matmul_tb(
                                    &ir, "qkvz", x16,
                                    janas_npu_weights(&ir, "wqkvz", f, r1 + r2,
                                                      (size_t)d, &ok),
                                    NULL),
                                "f32"));
    } else {
        npu_ir_result(
            &ir, npu_ir_convert(&ir, "q32",
                                prod(&ir, m, ly->wq, "q", x16, 0, &ok), "f32"));
        npu_ir_result(
            &ir, npu_ir_convert(&ir, "k32",
                                prod(&ir, m, ly->wk, "k", x16, 0, &ok), "f32"));
        npu_ir_result(
            &ir, npu_ir_convert(&ir, "v32",
                                prod(&ir, m, ly->wv, "v", x16, 0, &ok), "f32"));
    }
    if (!ok) {
        npu_ir_end(&ir);
        npu_ir_free(&ir);
        snprintf(err, err_len, "layer %u: a type the NPU does not take", l);
        return NULL;
    }
    for (int s = 0; s < 2; s++) {
        na = 0;
        args[s][na] = h->res[s][0], rows[na] = B, cols[na++] = H * d;
        if (comb) {
            args[s][na] = h->xo[s], rows[na] = B, cols[na++] = d;
            args[s][na] = h->injf[s], rows[na] = B, cols[na++] = H;
        }
        args[s][na] = h->res[s][1], rows[na] = B, cols[na++] = H * d;
        args[s][na] = h->xn[s], rows[na] = B, cols[na++] = d;
        args[s][na] = h->inja[s], rows[na] = B, cols[na++] = H;
        if (ly->rec) {
            args[s][na] = h->big[s], rows[na] = B;
            cols[na++] = (int)m->qkvz_dim;
        } else {
            args[s][na] = h->q[s], rows[na] = B, cols[na++] = q_width(m, ly);
            args[s][na] = h->k[s], rows[na] = B, cols[na++] = kv_width(ly);
            args[s][na] = h->v[s], rows[na] = B, cols[na++] = kv_width(ly);
        }
    }
    struct janas_npu_mm *g = janas_npu_graph_create(n->u, &ir, na, args[0],
                                                    rows, cols, err, err_len);
    if (g && janas_npu_mm_bind_alt(g, na, args[1])) {
        snprintf(err, err_len, "layer %u: no second binding", l);
        janas_npu_mm_destroy(g);
        return NULL;
    }
    return g;
}

/* graph 2 of layer l */
static struct janas_npu_mm *graph2(struct janas_llm_model *m,
                                   struct janas_m_npu *n, uint32_t l, char *err,
                                   size_t err_len)
{
    struct npu_hc *h = n->hc;
    const struct layer *ly = &m->layers[l];
    int B = h->hb, H = (int)m->hc_n, d = (int)m->d_model, ok = 1,
        aw = att_width(m, ly);
    struct npu_ir ir;
    npu_ir_begin(&ir, "janas_hc2");
    int ad[2] = {B, aw}, rd[2] = {B, H * d}, id[2] = {B, H};
    int la = npu_ir_param(&ir, "att", "f32", 2, ad);
    int lr = npu_ir_param(&ir, "res", "f32", 2, rd);
    int li = npu_ir_param(&ir, "inj", "f32", 2, id);
    int a16 = npu_ir_convert(&ir, "a16", la, "f16");
    int o = npu_ir_convert(
        &ir, "o32",
        prod(&ir, m, ly->rec ? ly->ssm_out : ly->wo, "o", a16, ly->rec, &ok),
        "f32");
    int r3 =
        combine(&ir, "c", reshape3(&ir, "r3", lr, B, H, d), o, li, B, H, d);
    npu_ir_result(&ir, reshape2(&ir, "res_out", r3, B, H * d));
    int x16, x32, inj;
    mix(&ir, m, ly, 1, r3, B, &ok, &x16, &x32, &inj);
    npu_ir_result(&ir, x32);
    npu_ir_result(&ir, inj);
    /* the shared expert, times sigmoid(its gate . x) */
    int w[3];
    static const char *wn[3] = {"sg_w", "su_w", "sd_w"};
    for (int k = 0; k < 3; k++) {
        const struct janas_jns_matrix *mx = &ly->sh_mx[k];
        float *f = janas_npu_deq_matrix(m, (int)mx->type, ly->sh_w[k], mx->rows,
                                        mx->cols);
        w[k] = janas_npu_weights(&ir, wn[k], f, mx->rows, mx->cols, &ok);
    }
    int sg = npu_ir_matmul_tb(&ir, "sg", x16, w[0], NULL);
    int su = npu_ir_matmul_tb(&ir, "su", x16, w[1], NULL);
    int act = npu_ir_multiply(&ir, "ssilu", sg,
                              npu_ir_unary(&ir, "ssig", "Sigmoid", sg));
    int sh = npu_ir_matmul_tb(&ir, "sd", npu_ir_multiply(&ir, "sh", act, su),
                              w[2], NULL);
    float *gw = malloc(sizeof(float) * (size_t)d);
    if (gw)
        memcpy(gw, ly->sh_gate, sizeof(float) * (size_t)d);
    int gl = npu_ir_convert(
        &ir, "sgl32",
        npu_ir_matmul_tb(&ir, "sgl", x16,
                         weights16(&ir, "sgw", gw, 1, (size_t)d, &ok), NULL),
        "f32");
    npu_ir_result(&ir, npu_ir_binary(&ir, "shg", "Multiply",
                                     npu_ir_convert(&ir, "sh32", sh, "f32"),
                                     npu_ir_unary(&ir, "sgs", "Sigmoid", gl)));
    if (!ok) {
        npu_ir_end(&ir);
        npu_ir_free(&ir);
        snprintf(err, err_len, "layer %u: a type the NPU does not take", l);
        return NULL;
    }
    float *args[2][8];
    int rows[8], cols[8], na = 0;
    for (int s = 0; s < 2; s++) {
        na = 0;
        args[s][na] = h->att[s], rows[na] = B, cols[na++] = aw;
        args[s][na] = h->res[s][1], rows[na] = B, cols[na++] = H * d;
        args[s][na] = h->inja[s], rows[na] = B, cols[na++] = H;
        args[s][na] = h->res[s][0], rows[na] = B, cols[na++] = H * d;
        args[s][na] = h->xnf[s], rows[na] = B, cols[na++] = d;
        args[s][na] = h->injf[s], rows[na] = B, cols[na++] = H;
        args[s][na] = h->xo[s], rows[na] = B, cols[na++] = d;
    }
    struct janas_npu_mm *g = janas_npu_graph_create(n->u, &ir, na, args[0],
                                                    rows, cols, err, err_len);
    if (g && janas_npu_mm_bind_alt(g, na, args[1])) {
        snprintf(err, err_len, "layer %u: no second binding", l);
        janas_npu_mm_destroy(g);
        return NULL;
    }
    return g;
}

/* ---- making them ---- */

/* whether this model's layers can go whole: qwen4exp's, every tensor of a
   type the NPU takes (LookAtMyQuant's blobs not: their output's heads are
   regrouped on the CPU) */
static int hc_fit(const struct janas_llm_model *m)
{
    if (!m->hc_n || !m->a->hc || !m->a->attn_gate ||
        m->a->rec != JANAS_REC_Q35 || !m->cache)
        return 0;
    for (uint32_t l = 0; l < m->n_layer; l++) {
        const struct layer *ly = &m->layers[l];
        for (int k = 0; k < 2; k++)
            if (!ly->hc_norm[k] || !ly->hc_down[k] || !ly->hc_up[k] ||
                !ly->hc_inject[k])
                return 0;
        if (!ly->sh_w[0] || !ly->sh_w[1] || !ly->sh_w[2] || !ly->sh_gate)
            return 0;
        const struct janas_jns_tensor *t[4] = {
            ly->rec ? ly->ssm_qkv : ly->wq, ly->rec ? ly->ssm_z : ly->wk,
            ly->rec ? ly->ssm_out : ly->wv, ly->rec ? ly->ssm_out : ly->wo};
        for (int i = 0; i < 4; i++)
            if (!t[i] || t[i]->type == JANAS_LAMQ)
                return 0;
    }
    return 1;
}

/* the INT8 (and FP16) bytes of the graphs, against JANAS_NPU_LAYERS_MB */
static size_t hc_bytes(const struct janas_llm_model *m)
{
    size_t b = 0, d = m->d_model, hd = (size_t)m->hc_n * d;
    for (uint32_t l = 0; l < m->n_layer; l++) {
        const struct layer *ly = &m->layers[l];
        b += 2 * 2 * (2 * hd * m->hc_rank + hd * m->hc_n); /* mixes, FP16 */
        if (ly->rec)
            b += (size_t)m->qkvz_dim * d + (size_t)m->d_inner * d;
        else
            b += ((size_t)q_width(m, ly) + 2 * (size_t)kv_width(ly) +
                  (size_t)m->n_head * ly->hd) *
                 d;
        for (int k = 0; k < 3; k++)
            b += (size_t)ly->sh_mx[k].rows * ly->sh_mx[k].cols;
    }
    return b;
}

void janas_npu_hc_free(struct janas_m_npu *n)
{
    struct npu_hc *h = n ? n->hc : NULL;
    if (!h)
        return;
    if (getenv("JANAS_NPU_STATS") && h->passes)
        fprintf(stderr,
                "janas: NPU qwen4exp whole layers: %llu blocks, %.2f s "
                "waiting for the NPU, %.2f s of the CPU's parts, %.1f s to "
                "make\n",
                (unsigned long long)h->passes, h->t_wait, h->t_cpu, h->make_s);
    for (size_t l = 0; h->g1 && h->g1[l] != (void *)-1; l++)
        janas_npu_mm_destroy(h->g1[l]);
    for (size_t l = 0; h->g2 && h->g2[l] != (void *)-1; l++)
        janas_npu_mm_destroy(h->g2[l]);
    free(h->g1), free(h->g2);
    for (int s = 0; s < 2; s++) {
        float *b[] = {h->res[s][0], h->res[s][1], h->xo[s],  h->inja[s],
                      h->injf[s],   h->xn[s],     h->xnf[s], h->att[s],
                      h->big[s],    h->q[s],      h->k[s],   h->v[s]};
        for (size_t i = 0; i < sizeof b / sizeof *b; i++)
            if (b[i])
                janas_npu_free(n->u, b[i]);
    }
    free(h);
    n->hc = NULL;
}

static float *nalloc(struct janas_m_npu *n, size_t floats, int *ok)
{
    float *p = floats ? janas_npu_alloc(n->u, sizeof(float) * floats) : NULL;
    if (floats && !p)
        *ok = 0;
    if (p)
        memset(p, 0, sizeof(float) * floats);
    return p;
}

static int hc_make(struct janas_llm_model *m, struct janas_m_npu *n)
{
    double t0 = now();
    const char *e = getenv("JANAS_NPU_LAYERS_MB");
    size_t budget = (size_t)(e && atol(e) > 0 ? atol(e) : 3700) << 20;
    if (!hc_fit(m) || hc_bytes(m) > budget)
        return -1;
    struct npu_hc *h = calloc(1, sizeof(*h));
    if (!h)
        return -1;
    n->hc = h;
    uint32_t L = m->n_layer;
    /* the lists end with (void *)-1, for janas_npu_hc_free */
    h->g1 = calloc(L + 1, sizeof(*h->g1));
    h->g2 = calloc(L + 1, sizeof(*h->g2));
    if (!h->g1 || !h->g2) {
        /* neither list has its end mark yet: not walked by the free
           (review of 15 Dec 2026, M17) */
        free(h->g1), free(h->g2);
        h->g1 = h->g2 = NULL;
        janas_npu_hc_free(n);
        return -1;
    }
    h->g1[L] = h->g2[L] = (void *)-1;
    h->hb = n->block / 2;
    size_t B = (size_t)h->hb, d = m->d_model, H = m->hc_n;
    int qw = 0, kw = 0, aw = 0, ok = 1;
    for (uint32_t l = 0; l < L; l++) {
        const struct layer *ly = &m->layers[l];
        if (!ly->rec) {
            qw = q_width(m, ly) > qw ? q_width(m, ly) : qw;
            kw = kv_width(ly) > kw ? kv_width(ly) : kw;
        }
        aw = att_width(m, ly) > aw ? att_width(m, ly) : aw;
    }
    for (int s = 0; s < 2; s++) {
        h->res[s][0] = nalloc(n, B * H * d, &ok);
        h->res[s][1] = nalloc(n, B * H * d, &ok);
        h->xo[s] = nalloc(n, B * d, &ok);
        h->inja[s] = nalloc(n, B * H, &ok);
        h->injf[s] = nalloc(n, B * H, &ok);
        h->xn[s] = nalloc(n, B * d, &ok);
        h->xnf[s] = nalloc(n, B * d, &ok);
        h->att[s] = nalloc(n, B * (size_t)aw, &ok);
        h->big[s] = nalloc(n, B * m->qkvz_dim, &ok);
        h->q[s] = nalloc(n, B * (size_t)qw, &ok);
        h->k[s] = nalloc(n, B * (size_t)kw, &ok);
        h->v[s] = nalloc(n, B * (size_t)kw, &ok);
    }
    char err[256] = "no memory";
    janas_npu_prep_begin(n, 2 * (int)L);
    for (uint32_t l = 0; ok && l < L; l++) {
        int comb = l > 0 && l != m->ng_layer;
        if (!(h->g1[l] = graph1(m, n, l, comb, err, sizeof err)))
            ok = 0;
        janas_npu_prep_step(n);
        if (ok && !(h->g2[l] = graph2(m, n, l, err, sizeof err)))
            ok = 0;
        janas_npu_prep_step(n);
    }
    janas_npu_prep_end(n);
    h->make_s = now() - t0;
    n->setup_s += h->make_s;
    if (!ok) {
        fprintf(stderr, "janas: NPU: qwen4exp's layers stay apart: %s\n", err);
        janas_npu_hc_free(n);
        n->hc = calloc(1, sizeof(*n->hc));
        if (n->hc)
            n->hc->failed = 1;
        return -1;
    }
    /* the products' graphs are not used beside these */
    janas_npu_drop_products(n);
    if (getenv("JANAS_NPU_STATS"))
        fprintf(stderr,
                "janas: NPU: qwen4exp's %u layers whole, %.0f MB of weights, "
                "%.1f s to make\n",
                L, (double)hc_bytes(m) / 1e6, h->make_s);
    return 0;
}

/* ---- a block ---- */

/* the attention's output gated, as att_out_tok does before wo */
struct gate_job {
    struct janas_llm_model *m;
    float *att;
    uint32_t qd, n;
};

static void gate_worker(void *arg, int tid, int n_threads)
{
    struct gate_job *g = arg;
    for (uint32_t j = (uint32_t)tid; j < g->n; j += (uint32_t)n_threads) {
        float *a = g->att + (size_t)j * g->qd;
        const float *q = g->m->qgate + (size_t)j * g->qd;
        for (uint32_t i = 0; i < g->qd; i++)
            a[i] = janas_gate_det(a[i], q[i]);
    }
}

/* res (rows of H d) plus xo times 2 sigmoid(inj / H), on the CPU */
static void cpu_combine(const struct janas_llm_model *m, float *res,
                        const float *xo, const float *inj, uint32_t rows)
{
    size_t d = m->d_model, H = m->hc_n;
    for (uint32_t j = 0; j < rows; j++)
        for (size_t c = 0; c < H; c++) {
            float w = 2.0f * sigmoidf(inj[j * H + c] / (float)H);
            float *s = res + (j * H + c) * d;
            const float *b = xo + j * d;
            for (size_t i = 0; i < d; i++)
                s[i] += b[i] * w;
        }
}

static int wait_g(struct npu_hc *h, struct janas_npu_mm *g, int s)
{
    double t0 = now();
    int r = janas_npu_mm_finish_v(g, s);
    h->t_wait += now() - t0;
    return r;
}

int janas_m_npu_hc(struct janas_llm_model *m, const int32_t *tokens,
                   uint32_t nt, uint32_t pos0)
{
    struct janas_m_npu *n = m->npu;
    static int asked = -1;
    if (asked < 0) {
        const char *e = getenv("JANAS_NPU_HC");
        asked = !(e && atoi(e) <= 0);
    }
    if (!asked || !n || !janas_m_npu_takes(m, nt) || (int)nt > n->block ||
        !janas_m_on_cur(m) || (n->hc && n->hc->failed))
        return -1;
    if (!n->hc && hc_make(m, n) != 0)
        return -1;
    struct npu_hc *h = n->hc;
    uint32_t L = m->n_layer, d = m->d_model, H = m->hc_n, hb = (uint32_t)h->hb;
    size_t hd = (size_t)H * d;
    uint32_t c[2] = {nt < hb ? nt : hb, nt > hb ? nt - hb : 0};
    int NH = c[1] ? 2 : 1;
    /* every stream starts as the embedding */
    for (int s = 0; s < NH; s++)
        for (uint32_t j = 0; j < c[s]; j++)
            for (uint32_t ch = 0; ch < H; ch++)
                memcpy(h->res[s][0] + j * hd + (size_t)ch * d,
                       m->x + ((size_t)s * hb + j) * d, sizeof(float) * d);
    float *sx = m->x, *sxn = m->xn, *sq = m->q, *sk = m->kk, *sv = m->vv,
          *sa = m->att, *sb = m->big, *sres = m->hc_res;
    int npu_use = m->npu_use;
    m->npu_use = 0; /* no products of the NPU's beside these graphs */
    /* the pool's workers left spinning (not janas_npu_quiet): the CPU
       works most of the pass here (8.0 s of its parts against 0.9 s
       waiting, 510 tokens), and with them put to sleep the reply's tokens
       after the prompt ran at half speed - 10.2 tokens/s against 20.3,
       the prompt 140 against 137 (Qwen4-35B-A3B Q4_K_M, 12 Dec 2026; why
       the slowness outlives the spin's restoring is not known yet;
       JANAS_NPU_HC_SLEEP=1, a probe for it, puts them to sleep) */
    const char *slp = getenv("JANAS_NPU_HC_SLEEP");
    int sleep_on = slp && atoi(slp) > 0;
    int spin = sleep_on ? janas_npu_quiet(m) : 0;
    int rc = 0;
    for (uint32_t l = 0; l < L && rc == 0; l++) {
        const struct layer *ly = &m->layers[l];
        m->ana_layer = l;
        /* the n-gram layer: its sum and the n-grams here, then its graph
           1 without the sum (the second half after the first: the conv
           reads the first's positions) */
        if (l == m->ng_layer) {
            for (int s = 0; s < NH && rc == 0; s++) {
                if (l > 0)
                    cpu_combine(m, h->res[s][0], h->xo[s], h->injf[s], c[s]);
                m->hc_res = h->res[s][0];
                rc = janas_m_hc_ng(m, ly, tokens + (size_t)s * hb, c[s],
                                   pos0 + (uint32_t)s * hb);
            }
            m->hc_res = sres;
        }
        if (l == 0 || l == m->ng_layer)
            for (int s = 0; s < NH && rc == 0; s++)
                rc = janas_npu_mm_begin_v(h->g1[l], s);
        /* the mixer, half by half, while the NPU runs the other's graph */
        for (int s = 0; s < NH && rc == 0; s++) {
            if (wait_g(h, h->g1[l], s)) {
                rc = -1;
                break;
            }
            double ta = now();
            m->att = h->att[s];
            m->xn = h->xn[s];
            uint32_t p0 = pos0 + (uint32_t)s * hb;
            if (ly->rec) {
                m->big = h->big[s];
                janas_m_rec_ba(m, ly, h->xn[s], c[s]);
                uint32_t rp = m->cur->replay;
                if (s)
                    m->cur->replay = 0, m->rec_cont = 1;
                janas_m_rec_core(m, ly, c[s], ta);
                m->cur->replay = rp, m->rec_cont = 0;
            } else {
                m->big = h->q[s]; /* q and its gates, as m->big holds them */
                m->kk = h->k[s], m->vv = h->v[s];
                size_t ro = (size_t)s * hb * (ly->n_rot / 2);
                m->rope_cos += ro, m->rope_sin += ro;
                janas_m_attn_core_qsa(m, ly, c[s], p0, ta);
                m->rope_cos -= ro, m->rope_sin -= ro;
                struct gate_job g = {m, h->att[s], m->n_head * ly->hd, c[s]};
                janas_pool_run(m->compute, gate_worker, &g);
            }
            h->t_cpu += now() - ta;
            rc = janas_npu_mm_begin_v(h->g2[l], s);
        }
        /* the routed experts, added to the shared one's */
        for (int s = 0; s < NH && rc == 0; s++) {
            if (wait_g(h, h->g2[l], s)) {
                rc = -1;
                break;
            }
            double ta = now();
            m->xn = h->xnf[s];
            for (uint32_t j = 0; j < c[s]; j++)
                janas_q8k_quantize(h->xnf[s] + (size_t)j * d,
                                   m->xq + j * (d / JANAS_QK), d);
            m->x = h->xo[s];
            if (janas_m_moe_block(m, ly, m->cache, &m->j.layers[l], l, c[s],
                                  MOE_ROUTED) != 0) {
                rc = -1;
                break;
            }
            h->t_cpu += now() - ta;
            if (l + 1 < L && l + 1 != m->ng_layer)
                rc = janas_npu_mm_begin_v(h->g1[l + 1], s);
        }
    }
    /* anything in flight, then the last FFN's sum here */
    for (int s = 0; s < NH; s++)
        for (uint32_t l = 0; l < L; l++) {
            janas_npu_mm_finish_v(h->g1[l], s);
            janas_npu_mm_finish_v(h->g2[l], s);
        }
    m->x = sx, m->xn = sxn, m->q = sq, m->kk = sk, m->vv = sv, m->att = sa,
    m->big = sb, m->hc_res = sres;
    if (sleep_on)
        janas_npu_loud(m, spin);
    m->npu_use = npu_use;
    if (rc) {
        fprintf(stderr, "janas: NPU failed in the middle of a block\n");
        return -2;
    }
    for (int s = 0; s < NH; s++) {
        cpu_combine(m, h->res[s][0], h->xo[s], h->injf[s], c[s]);
        memcpy(m->hc_res + (size_t)s * hb * hd, h->res[s][0],
               sizeof(float) * c[s] * hd);
    }
    h->passes++;
    return 0;
}

/*
 * A prompt's group layer by layer (issue #93; janas_llm_model_forward_group):
 * the same graphs on K halves of hb tokens instead of a block's two, each
 * layer over all of them before the next, so that the routed experts the
 * CPU computes are read about once for the group rather than once a block
 * where they do not all fit. The NPU's two bindings by turns: what a half
 * carries from a layer to the next (its streams, the FFN's output, the
 * inject) kept in R, XO and IF and copied into the binding before its
 * graph 1, back after its experts; the rest made and used within a layer.
 * Each half computed as in janas_m_npu_hc, in the same order.
 */
struct hc_grp {
    struct janas_llm_model *m;
    struct npu_hc *h;
    const int32_t *tokens;
    float *R, *XO, *IF;
    uint32_t nt, pos0, K;
};

static uint32_t grp_len(const struct hc_grp *q, uint32_t k)
{
    uint32_t hb = (uint32_t)q->h->hb, r0 = k * hb;
    return q->nt - r0 < hb ? q->nt - r0 : hb;
}

/* item i (layer i / K, half i % K) into binding i % 2, its graph 1 begun */
static int grp_load(struct hc_grp *q, uint32_t i)
{
    struct janas_llm_model *m = q->m;
    struct npu_hc *h = q->h;
    uint32_t l = i / q->K, k = i % q->K, c = grp_len(q, k), d = m->d_model,
             H = m->hc_n, hb = (uint32_t)h->hb;
    int v = (int)(i % 2);
    size_t hd = (size_t)H * d, r0 = (size_t)k * hb;
    float *R = q->R + r0 * hd, *XO = q->XO + r0 * d, *IF = q->IF + r0 * H;
    if (l == m->ng_layer) {
        /* the n-gram layer: its sum and the n-grams on the CPU first */
        if (l > 0)
            cpu_combine(m, R, XO, IF, c);
        float *sres = m->hc_res;
        m->hc_res = R;
        int r = janas_m_hc_ng(m, &m->layers[l], q->tokens + r0, c,
                              q->pos0 + (uint32_t)r0);
        m->hc_res = sres;
        if (r != 0)
            return -1;
    }
    memcpy(h->res[v][0], R, sizeof(float) * c * hd);
    if (l > 0 && l != m->ng_layer) {
        memcpy(h->xo[v], XO, sizeof(float) * c * d);
        memcpy(h->injf[v], IF, sizeof(float) * c * H);
    }
    return janas_npu_mm_begin_v(h->g1[l], v);
}

/* item i's mixer on the CPU, then its graph 2 */
static int grp_mixer(struct hc_grp *q, uint32_t i)
{
    struct janas_llm_model *m = q->m;
    struct npu_hc *h = q->h;
    uint32_t l = i / q->K, k = i % q->K, c = grp_len(q, k);
    const struct layer *ly = &m->layers[l];
    int v = (int)(i % 2);
    if (wait_g(h, h->g1[l], v))
        return -1;
    double ta = now();
    m->ana_layer = l;
    m->att = h->att[v];
    m->xn = h->xn[v];
    uint32_t p0 = q->pos0 + k * (uint32_t)h->hb;
    if (ly->rec) {
        m->big = h->big[v];
        janas_m_rec_ba(m, ly, h->xn[v], c);
        uint32_t rp = m->cur->replay;
        if (k)
            m->cur->replay = 0, m->rec_cont = 1;
        janas_m_rec_core(m, ly, c, ta);
        m->cur->replay = rp, m->rec_cont = 0;
    } else {
        m->big = h->q[v];
        m->kk = h->k[v], m->vv = h->v[v];
        size_t ro = (size_t)k * h->hb * (ly->n_rot / 2);
        m->rope_cos += ro, m->rope_sin += ro;
        janas_m_attn_core_qsa(m, ly, c, p0, ta);
        m->rope_cos -= ro, m->rope_sin -= ro;
        struct gate_job g = {m, h->att[v], m->n_head * ly->hd, c};
        janas_pool_run(m->compute, gate_worker, &g);
    }
    h->t_cpu += now() - ta;
    return janas_npu_mm_begin_v(h->g2[l], v);
}

/* item i's routed experts, then what it carries back */
static int grp_experts(struct hc_grp *q, uint32_t i)
{
    struct janas_llm_model *m = q->m;
    struct npu_hc *h = q->h;
    uint32_t l = i / q->K, k = i % q->K, c = grp_len(q, k), d = m->d_model,
             H = m->hc_n;
    int v = (int)(i % 2);
    if (wait_g(h, h->g2[l], v))
        return -1;
    double ta = now();
    m->xn = h->xnf[v];
    for (uint32_t j = 0; j < c; j++)
        janas_q8k_quantize(h->xnf[v] + (size_t)j * d,
                           m->xq + j * (d / JANAS_QK), d);
    m->x = h->xo[v];
    if (janas_m_moe_block(m, &m->layers[l], m->cache, &m->j.layers[l], l, c,
                          MOE_ROUTED) != 0)
        return -1;
    size_t hd = (size_t)H * d, r0 = (size_t)k * h->hb;
    memcpy(q->R + r0 * hd, h->res[v][0], sizeof(float) * c * hd);
    memcpy(q->XO + r0 * d, h->xo[v], sizeof(float) * c * d);
    memcpy(q->IF + r0 * H, h->injf[v], sizeof(float) * c * H);
    h->t_cpu += now() - ta;
    return 0;
}

int janas_m_npu_hc_group(struct janas_llm_model *m, const int32_t *tokens,
                         uint32_t nt, uint32_t pos0, const float *X, float *R)
{
    struct janas_m_npu *n = m->npu;
    const char *e = getenv("JANAS_NPU_HC");
    if ((e && atoi(e) <= 0) || !n ||
        !janas_m_npu_takes(m, (uint32_t)n->block) || !janas_m_on_cur(m) ||
        (n->hc && n->hc->failed))
        return -1;
    if (!n->hc && hc_make(m, n) != 0)
        return -1;
    struct npu_hc *h = n->hc;
    uint32_t L = m->n_layer, d = m->d_model, H = m->hc_n, hb = (uint32_t)h->hb;
    size_t hd = (size_t)H * d;
    struct hc_grp q = {.m = m,
                       .h = h,
                       .tokens = tokens,
                       .R = R,
                       .XO = calloc((size_t)nt * d, sizeof(float)),
                       .IF = calloc((size_t)nt * H, sizeof(float)),
                       .nt = nt,
                       .pos0 = pos0,
                       .K = (nt + hb - 1) / hb};
    if (!q.XO || !q.IF || q.K < 2) {
        free(q.XO);
        free(q.IF);
        return -1;
    }
    /* every stream starts as the embedding */
    for (uint32_t j = 0; j < nt; j++)
        for (uint32_t ch = 0; ch < H; ch++)
            memcpy(R + j * hd + (size_t)ch * d, X + (size_t)j * d,
                   sizeof(float) * d);
    float *sx = m->x, *sxn = m->xn, *sq = m->q, *sk = m->kk, *sv = m->vv,
          *sa = m->att, *sb = m->big, *sres = m->hc_res;
    int npu_use = m->npu_use;
    m->npu_use = 0; /* no products of the NPU's beside these graphs */
    const char *slp = getenv("JANAS_NPU_HC_SLEEP");
    int sleep_on = slp && atoi(slp) > 0;
    int spin = sleep_on ? janas_npu_quiet(m) : 0;
    /* by items, layer-major, two at a time as janas_m_npu_hc takes a
       block's halves: both mixers, then each one's experts and the next
       graph 1 of its binding, so that the NPU stays a step ahead of the
       CPU (graph 1 of the next item begun just before it was wanted left
       the CPU waiting for the NPU: 21.6 s of a 2,047-token prompt against
       9.5 block by block) */
    uint32_t I = L * q.K;
    int rc = grp_load(&q, 0) || grp_load(&q, 1) ? -1 : 0;
    for (uint32_t i = 0; i < I && rc == 0; i += 2) {
        int two = i + 1 < I;
        rc = grp_mixer(&q, i);
        if (rc == 0 && two)
            rc = grp_mixer(&q, i + 1);
        for (uint32_t t = i; rc == 0 && t < i + (two ? 2 : 1); t++) {
            rc = grp_experts(&q, t);
            if (rc == 0 && t + 2 < I)
                rc = grp_load(&q, t + 2);
        }
    }
    for (int v = 0; v < 2; v++)
        for (uint32_t l = 0; l < L; l++) {
            janas_npu_mm_finish_v(h->g1[l], v);
            janas_npu_mm_finish_v(h->g2[l], v);
        }
    m->x = sx, m->xn = sxn, m->q = sq, m->kk = sk, m->vv = sv, m->att = sa,
    m->big = sb, m->hc_res = sres;
    if (sleep_on)
        janas_npu_loud(m, spin);
    m->npu_use = npu_use;
    if (rc == 0)
        for (uint32_t k = 0; k < q.K; k++) {
            size_t r0 = (size_t)k * hb;
            cpu_combine(m, R + r0 * hd, q.XO + r0 * d, q.IF + r0 * H,
                        grp_len(&q, k));
        }
    free(q.XO);
    free(q.IF);
    if (rc) {
        fprintf(stderr, "janas: NPU failed in the middle of a group\n");
        return -2;
    }
    h->passes += q.K;
    return 0;
}
