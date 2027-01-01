/* SPDX-License-Identifier: GPL-3.0-or-later
   Copyright (C) 2027 Maurizio Cammalleri */
/*
 * model_npu_dory.c - NVIDIA's Dory 2.0's layers on the NPU
 * (model_npu_impl.h), on the pattern of the mixtures' (model_npu_cpm.c):
 * what of a layer is the same work for every token in graphs, and between
 * them, on the CPU, what is not. A layer is one part (model_dory.c):
 *
 *   graph 1 of a layer   the residual's norm, the loop's condition on it
 *                        (scale, shift and the adapter: the loop's
 *                        vectors are the graph's inputs, so a layer of the
 *                        block has one graph for all its loops), then the
 *                        part's products - a gated delta product's values,
 *                        keys, query, output gate, betas and alphas as one
 *                        matrix; an attention's queries, keys and values;
 *                        a feed-forward whole (up, relu^2, down)
 *   the CPU              the convolution, the recurrence and the gate
 *                        (model_gdp.c), or the attention (model_attn.c)
 *   graph 2              the part's output product
 *   the CPU              the output times the loop's gate, the residual;
 *                        between the loops, the state (model_dory.c)
 *
 * The graphs' matrices are the file's at half precision and so are their
 * sums: the numbers are near the CPU's, not its bits. A graph that cannot
 * be made or run leaves its layer, and those after it, to the CPU: each
 * layer starts from the residual, so nothing is lost.
 */
#define _GNU_SOURCE
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "model_npu_impl.h"
#include "quant.h"

#define DY_STEPS 3

struct npu_dory {
    int B;                          /* rows a run */
    uint32_t n_file;                /* the file's layers */
    uint32_t rw;                    /* the widest result of a graph 1 */
    struct janas_npu_mm **g1, **g2; /* a file layer's graphs */
    /* the graphs' memory (janas_npu_alloc): the residual, the condition's
       scale, shift and adapter gate (a row a token), graph 1's result, a
       part's output, graph 2's input */
    float *x, *sc, *be, *ag, *r, *y, *att;
    int failed; /* could not be made or run: the CPU from then on */
    uint64_t runs;
    double t_wait, make_s;
};

static double now_s(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

/* the tensor's rows x cols weights as floats at f */
static int deq_into(const struct janas_llm_model *m,
                    const struct janas_jns_tensor *t, float *f, size_t rows,
                    size_t cols)
{
    if (!t || !f)
        return -1;
    janas_dequantize_rows((int)t->type, data(m, t), rows, cols, f);
    return 0;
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

/* W x as f32: x at f32, W the matrices of t one under the other (their
   rows in rows[], cols wide each) */
static int product(struct npu_ir *ir, const struct janas_llm_model *m,
                   const char *name, int x,
                   const struct janas_jns_tensor *const *t, const size_t *rows,
                   int nt, size_t cols, int *ok)
{
    size_t all = 0;
    for (int i = 0; i < nt; i++)
        all += rows[i];
    float *f = malloc(all * cols * sizeof(float));
    size_t at = 0;
    for (int i = 0; f && i < nt; i++) {
        if (deq_into(m, t[i], f + at * cols, rows[i], cols) != 0) {
            free(f);
            f = NULL;
        }
        at += rows[i];
    }
    if (!f) {
        *ok = 0;
        return -1;
    }
    char nm[4][48];
    static const char *const part[4] = {"_w", "_x16", "_p", "_f"};
    for (int i = 0; i < 4; i++)
        snprintf(nm[i], sizeof nm[i], "%s%s", name, part[i]);
    int w = weights16(ir, nm[0], f, all, cols, ok);
    if (!*ok)
        return -1;
    return npu_ir_convert(ir, nm[3],
                          npu_ir_matmul_tb(ir, nm[2],
                                           npu_ir_convert(ir, nm[1], x, "f16"),
                                           w, NULL),
                          "f32");
}

/* the widths of graph 1's result for a layer of kind k */
static uint32_t result_width(const struct janas_llm_model *m, int kind)
{
    uint32_t vh = m->n_kh * m->gdp_vpg;
    if (kind == JANAS_NH_MAMBA)
        return m->qkvz_dim + m->n_vh + vh;
    if (kind == JANAS_NH_ATTN)
        return (m->n_head + 2 * m->n_head_kv) * m->head_dim;
    return m->d_model;
}

static struct janas_npu_mm *graph1(struct janas_llm_model *m,
                                   struct janas_m_npu *n, uint32_t l, char *err,
                                   size_t len)
{
    struct npu_dory *z = n->dory;
    const struct layer *ly = &m->layers[l];
    int B = z->B, d = (int)m->d_model, rk = (int)m->dy_rank, ok = 1;
    int xd[2] = {B, d}, ad[2] = {B, rk};
    size_t dm = m->d_model;
    struct npu_ir ir;
    npu_ir_begin(&ir, "janas_dory1");
    int x = npu_ir_param(&ir, "x", "f32", 2, xd);
    int cond = ly->dy_vec != NULL, sc = -1, be = -1, ag = -1;
    if (cond) {
        sc = npu_ir_param(&ir, "sc", "f32", 2, xd);
        be = npu_ir_param(&ir, "be", "f32", 2, xd);
        ag = npu_ir_param(&ir, "ag", "f32", 2, ad);
    }
    int hn =
        npu_ir_rms_norm_g(&ir, "hn", x, f32(m, ly->attn_norm), d, m->eps, 0);
    if (cond) {
        hn = npu_ir_add(&ir, "hb", npu_ir_multiply(&ir, "hs", hn, sc), be);
        size_t r1 = (size_t)rk;
        int a = product(&ir, m, "ad", hn, &ly->dy_down, &r1, 1, dm, &ok);
        a = ok ? npu_ir_multiply(&ir, "adg", a, ag) : a;
        int u =
            ok ? product(&ir, m, "au", a, &ly->dy_up, &dm, 1, (size_t)rk, &ok)
               : -1;
        if (ok)
            hn = npu_ir_add(&ir, "ha", hn, u);
    }
    int res = -1;
    if (ok && ly->nh_kind == JANAS_NH_MAMBA) {
        /* v | k | q as the convolution takes them, the output's gate, the
           betas, the alphas */
        const struct janas_jns_tensor *t[6] = {
            ly->wv, ly->wk, ly->wq, ly->wgate, ly->nc_beta, ly->nc_alpha};
        size_t kd = (size_t)m->n_kh * m->ds;
        size_t rows[6] = {(size_t)DY_STEPS * m->d_inner,
                          DY_STEPS * kd,
                          kd,
                          m->d_inner,
                          m->n_vh,
                          (size_t)m->n_kh * m->gdp_vpg};
        res = product(&ir, m, "gdp", hn, t, rows, 6, dm, &ok);
    } else if (ok && ly->nh_kind == JANAS_NH_ATTN) {
        const struct janas_jns_tensor *t[3] = {ly->wq, ly->wk, ly->wv};
        size_t rows[3] = {(size_t)m->n_head * ly->hd, (size_t)ly->n_kv * ly->hd,
                          (size_t)ly->n_kv * ly->hd};
        res = product(&ir, m, "qkv", hn, t, rows, 3, dm, &ok);
    } else if (ok) {
        size_t sf = m->sh_ff;
        int h = product(&ir, m, "up", hn, &ly->sh_up, &sf, 1, dm, &ok);
        if (ok) {
            h = npu_ir_unary(&ir, "relu", "ReLU", h);
            h = npu_ir_multiply(&ir, "sq", h, h);
            res = product(&ir, m, "dn", h, &ly->sh_down, &dm, 1, sf, &ok);
        }
    }
    if (!ok) {
        npu_ir_end(&ir);
        npu_ir_free(&ir);
        snprintf(err, len, "layer %u: a graph the NPU's writer cannot make", l);
        return NULL;
    }
    npu_ir_result(&ir, res);
    float *args[5];
    int rows[5], cols[5], na = 0;
    args[na] = z->x, rows[na] = B, cols[na++] = d;
    if (cond) {
        args[na] = z->sc, rows[na] = B, cols[na++] = d;
        args[na] = z->be, rows[na] = B, cols[na++] = d;
        args[na] = z->ag, rows[na] = B, cols[na++] = rk;
    }
    int fw = ly->nh_kind == JANAS_NH_FFN;
    args[na] = fw ? z->y : z->r, rows[na] = B;
    cols[na++] = (int)result_width(m, ly->nh_kind);
    return janas_npu_graph_create(n->u, &ir, na, args, rows, cols, err, len);
}

/* graph 2 of a layer with a part on the CPU: the output's product */
static struct janas_npu_mm *graph2(struct janas_llm_model *m,
                                   struct janas_m_npu *n, uint32_t l, char *err,
                                   size_t len)
{
    struct npu_dory *z = n->dory;
    const struct layer *ly = &m->layers[l];
    int B = z->B, d = (int)m->d_model, ok = 1;
    size_t w =
        ly->nh_kind == JANAS_NH_MAMBA ? m->d_inner : (size_t)m->n_head * ly->hd;
    size_t dm = m->d_model;
    int ad[2] = {B, (int)w};
    struct npu_ir ir;
    npu_ir_begin(&ir, "janas_dory2");
    int a = npu_ir_param(&ir, "att", "f32", 2, ad);
    int o = product(&ir, m, "o", a, &ly->wo, &dm, 1, w, &ok);
    if (!ok) {
        npu_ir_end(&ir);
        npu_ir_free(&ir);
        snprintf(err, len, "layer %u: a graph the NPU's writer cannot make", l);
        return NULL;
    }
    npu_ir_result(&ir, o);
    float *args[2] = {z->att, z->y};
    int rows[2] = {B, B}, cols[2] = {(int)w, d};
    return janas_npu_graph_create(n->u, &ir, 2, args, rows, cols, err, len);
}

void janas_npu_dory_free(struct janas_m_npu *n)
{
    struct npu_dory *z = n ? n->dory : NULL;
    if (!z)
        return;
    if (getenv("JANAS_NPU_STATS") && z->runs)
        fprintf(stderr,
                "janas: NPU Dory whole layers: %llu graphs run, %.2f s "
                "waiting for the NPU, %.1f s to make\n",
                (unsigned long long)z->runs, z->t_wait, z->make_s);
    for (uint32_t p = 0; p < z->n_file; p++) {
        if (z->g1 && z->g1[p])
            janas_npu_mm_destroy(z->g1[p]);
        if (z->g2 && z->g2[p])
            janas_npu_mm_destroy(z->g2[p]);
    }
    free(z->g1), free(z->g2);
    float *b[] = {z->x, z->sc, z->be, z->ag, z->r, z->y, z->att};
    for (size_t i = 0; i < sizeof b / sizeof *b; i++)
        if (b[i])
            janas_npu_free(n->u, b[i]);
    free(z);
    n->dory = NULL;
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

/* The graphs of every file layer, made once: 0, or -1 (failed set). */
static int make(struct janas_llm_model *m, struct janas_m_npu *n)
{
    struct npu_dory *z = calloc(1, sizeof(*z));
    if (!z)
        return -1;
    n->dory = z;
    uint32_t d = m->d_model, nf = m->dy_in + m->dy_rec + m->dy_out;
    size_t B = (size_t)n->block;
    int ok = 1;
    z->B = n->block;
    z->n_file = nf;
    z->rw = result_width(m, JANAS_NH_MAMBA);
    if (result_width(m, JANAS_NH_ATTN) > z->rw)
        z->rw = result_width(m, JANAS_NH_ATTN);
    size_t aw = m->d_inner > m->n_head * m->head_dim
                    ? m->d_inner
                    : (size_t)m->n_head * m->head_dim;
    z->g1 = calloc(nf, sizeof(*z->g1));
    z->g2 = calloc(nf, sizeof(*z->g2));
    z->x = nalloc(n, B * d, &ok);
    z->sc = nalloc(n, B * d, &ok);
    z->be = nalloc(n, B * d, &ok);
    z->ag = nalloc(n, B * m->dy_rank, &ok);
    z->r = nalloc(n, B * z->rw, &ok);
    z->y = nalloc(n, B * d, &ok);
    z->att = nalloc(n, B * aw, &ok);
    if (!z->g1 || !z->g2 || !ok) {
        z->failed = 1;
        return -1;
    }
    double t0 = now_s();
    char err[256] = "";
    int two = 0;
    for (uint32_t p = 0; p < nf; p++)
        two += m->dy_pattern[p] != '-';
    janas_npu_prep_begin(n, (int)nf + two);
    /* a file layer's graphs from the first shown layer that is it */
    for (uint32_t l = 0; l < m->n_layer && !z->failed; l++) {
        uint32_t p = janas_jns_file_layer(&m->j, l);
        if (z->g1[p])
            continue;
        if (!(z->g1[p] = graph1(m, n, l, err, sizeof err)))
            z->failed = 1;
        janas_npu_prep_step(n);
        if (!z->failed && m->layers[l].nh_kind != JANAS_NH_FFN) {
            if (!(z->g2[p] = graph2(m, n, l, err, sizeof err)))
                z->failed = 1;
            janas_npu_prep_step(n);
        }
    }
    janas_npu_prep_end(n);
    z->make_s = now_s() - t0;
    n->setup_s += z->make_s;
    if (z->failed) {
        fprintf(stderr,
                "janas: NPU: Dory's layers not whole on it (%s): its "
                "products as before\n",
                err);
        return -1;
    }
    if (getenv("JANAS_NPU_STATS"))
        fprintf(stderr, "janas: NPU: Dory's %u layers whole, %.1f s to make\n",
                nf, z->make_s);
    return 0;
}

int janas_m_npu_dory_ready(struct janas_llm_model *m, uint32_t nt)
{
    struct janas_m_npu *n = m->npu;
    static int asked = -1;
    if (asked < 0) {
        const char *e = getenv("JANAS_NPU_LAYERS");
        asked = !(e && atoi(e) <= 0);
    }
    if (!asked || !n || !janas_m_npu_takes(m, nt) || (int)nt > n->block ||
        !janas_m_on_cur(m) || m->trace || m->n_obs ||
        (n->dory && n->dory->failed))
        return 0;
    if (!n->dory && make(m, n) != 0)
        return 0;
    return 1;
}

static int run(struct npu_dory *z, struct janas_npu_mm *g)
{
    double t0 = now_s();
    int rc = janas_npu_mm_run(g);
    z->t_wait += now_s() - t0;
    z->runs++;
    if (rc != 0)
        z->failed = 1;
    return rc;
}

int janas_m_npu_dory_layer(struct janas_llm_model *m, uint32_t l, uint32_t nt,
                           uint32_t pos0)
{
    struct npu_dory *z = m->npu ? m->npu->dory : NULL;
    if (!z || z->failed)
        return -1;
    const struct layer *ly = &m->layers[l];
    uint32_t p = janas_jns_file_layer(&m->j, l);
    uint32_t d = m->d_model, rk = m->dy_rank, rw = result_width(m, ly->nh_kind);
    double ta = now_s();
    memcpy(z->x, m->x, (size_t)nt * d * sizeof(float));
    if (ly->dy_vec)
        for (uint32_t j = 0; j < nt; j++) {
            memcpy(z->sc + (size_t)j * d, ly->dy_vec, d * sizeof(float));
            memcpy(z->be + (size_t)j * d, ly->dy_vec + d, d * sizeof(float));
            memcpy(z->ag + (size_t)j * rk, ly->dy_vec + 3 * (size_t)d,
                   rk * sizeof(float));
        }
    if (run(z, z->g1[p]) != 0)
        return -1;
    if (ly->nh_kind == JANAS_NH_MAMBA) {
        uint32_t qz = m->qkvz_dim, nv = m->n_vh, vh = m->n_kh * m->gdp_vpg;
        for (uint32_t j = 0; j < nt; j++) {
            const float *r = z->r + (size_t)j * rw;
            memcpy(m->big + (size_t)j * qz, r, qz * sizeof(float));
            memcpy(m->ba + (size_t)j * 2 * nv, r + qz, nv * sizeof(float));
            memcpy(m->ba + (size_t)j * 2 * nv + nv, r + qz + nv,
                   vh * sizeof(float));
        }
        janas_m_gdp_core(m, ly, nt, ta);
        memcpy(z->att, m->att, (size_t)nt * m->d_inner * sizeof(float));
    } else if (ly->nh_kind == JANAS_NH_ATTN) {
        uint32_t qd = m->n_head * ly->hd, kvd = ly->n_kv * ly->hd;
        for (uint32_t j = 0; j < nt; j++) {
            const float *r = z->r + (size_t)j * rw;
            memcpy(m->q + (size_t)j * qd, r, qd * sizeof(float));
            memcpy(m->kk + (size_t)j * kvd, r + qd, kvd * sizeof(float));
            memcpy(m->vv + (size_t)j * kvd, r + qd + kvd, kvd * sizeof(float));
        }
        janas_m_attn_core(m, ly, nt, pos0, ta);
        memcpy(z->att, m->att, (size_t)nt * qd * sizeof(float));
    }
    if (ly->nh_kind != JANAS_NH_FFN && run(z, z->g2[p]) != 0)
        return -2; /* the state moved: the caller cannot do the layer again */
    memcpy(m->xn, z->y, (size_t)nt * d * sizeof(float));
    m->res_gate = ly->dy_vec ? ly->dy_vec + 2 * (size_t)d : NULL;
    janas_m_residual(m, nt);
    m->res_gate = NULL;
    return 0;
}
