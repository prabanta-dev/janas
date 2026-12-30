/* SPDX-License-Identifier: GPL-3.0-or-later
   Copyright (C) 2026 Maurizio Cammalleri */
/*
 * model_qsa_nc.c - NemoChonk's indexer for its sparse attention, on
 * model_qsa.c's machinery (the choice of the positions, a query's row over
 * them): past top_k positions a token attends to the top_k its indexer
 * scores highest.
 *
 * In each attention layer, from the layer's normalized input x:
 *
 *   key(p)  = layer_norm(indexer.attn_k x)           ix_dim numbers, kept
 *                                                    for every position
 *   q_h     = indexer.attn_q_b layer_norm(x), head h ix_heads of ix_dim
 *   w_h     = (indexer.proj x)_h / sqrt(ix_heads ix_dim)
 *   score(p) = sum_h relu(q_h . key(p)) w_h
 *
 * the layer norms with weights and bias (x less its mean, over the root of
 * its variance plus attention.layer_norm_epsilon). No RoPE, no pooling: for
 * model_qsa.c a block is one position (ix_ratio 1) and its pooled key the
 * position's own (ix_plain).
 *
 * What is computed is llama.cpp's nemochonk.cpp build_indexer_top_k and
 * ggml's lightning_indexer. Its top_k keeps, among equal scores, whichever
 * its partial sort leaves first; here the earliest positions (model_qsa.c
 * choose).
 */
#define _GNU_SOURCE
#include <math.h>
#include <stdlib.h>
#include <string.h>

#include "matvec.h"
#include "vmath.h"

#include "model_impl.h"

/* A tensor of the layer's indexer: f32 of d0 numbers (quant 0), or a
   matrix the products read, d0 columns by d1 rows. */
static const struct janas_jns_tensor *need(const struct janas_jns *j,
                                           uint32_t l, const char *suffix,
                                           int quant, uint64_t d0, uint64_t d1,
                                           char *err, size_t err_len)
{
    char name[96];
    snprintf(name, sizeof(name), "blk.%u.indexer.%s", l, suffix);
    const struct janas_jns_tensor *t = janas_jns_tensor(j, name);
    int ok = t && t->dims[0] == d0 && (d1 ? t->dims[1] == d1 : 1) &&
             (quant ? janas_qtype_block_size((int)t->type) != 0 : t->type == 0);
    if (!ok)
        snprintf(err, err_len, "tensor %s missing or unexpected", name);
    return ok ? t : NULL;
}

/* The indexer's heads, their size and the positions kept, from the
   model's metadata: 0, or -1 with why. */
static int sizes(struct janas_llm_model *m, uint32_t *heads, uint32_t *dim,
                 uint32_t *top, char *err, size_t err_len)
{
    char key[128];
    *heads = *dim = *top = 0;
    snprintf(key, sizeof(key), "%.32s.attention.indexer.head_count",
             m->j.h.arch);
    janas_jns_meta_u32(&m->j, key, heads);
    snprintf(key, sizeof(key), "%.32s.attention.indexer.key_length",
             m->j.h.arch);
    janas_jns_meta_u32(&m->j, key, dim);
    snprintf(key, sizeof(key), "%.32s.attention.indexer.top_k", m->j.h.arch);
    janas_jns_meta_u32(&m->j, key, top);
    if (*heads == 0 || *heads > 64 || *dim == 0 || *dim % 8 || *top == 0 ||
        *top + 1 > JANAS_QSA_MAX || (*heads * *dim) % 8) {
        snprintf(err, err_len, "sparse attention: inconsistent sizes");
        return -1;
    }
    return 0;
}

int janas_m_qsa_nc_layer(struct janas_llm_model *m, const struct janas_jns *j,
                         uint32_t l, struct layer *ly, char *err,
                         size_t err_len)
{
    uint32_t heads, dim, top, dm = m->d_model;
    if (sizes(m, &heads, &dim, &top, err, err_len) != 0)
        return -1;
    if (!ly->n_kv || m->n_head / ly->n_kv > 64 || ly->hd > 512 ||
        ly->hd > m->head_dim) {
        snprintf(err, err_len, "sparse attention: too many query heads");
        return -1;
    }
    if (!(ly->ix_q = need(j, l, "attn_q_b.weight", 1, dm, heads * dim, err,
                          err_len)) ||
        !(ly->ix_k = need(j, l, "attn_k.weight", 1, dm, dim, err, err_len)) ||
        !(ly->ix_qn = need(j, l, "q_norm.weight", 0, dm, 0, err, err_len)) ||
        !(ly->ix_qnb = need(j, l, "q_norm.bias", 0, dm, 0, err, err_len)) ||
        !(ly->ix_kn = need(j, l, "k_norm.weight", 0, dim, 0, err, err_len)) ||
        !(ly->ix_knb = need(j, l, "k_norm.bias", 0, dim, 0, err, err_len)) ||
        !(ly->ix_proj = need(j, l, "proj.weight", 0, dm, heads, err, err_len)))
        return -1;
    return 0;
}

int janas_m_qsa_nc_load(struct janas_llm_model *m, char *err, size_t err_len)
{
    char key[128];
    uint32_t heads, dim, top;
    if (sizes(m, &heads, &dim, &top, err, err_len) != 0)
        return -1;
    m->ix_eps = 1e-6f;
    snprintf(key, sizeof(key), "%.32s.attention.layer_norm_epsilon",
             m->j.h.arch);
    janas_jns_meta_f32(&m->j, key, &m->ix_eps);
    for (uint32_t l = 0; l < m->n_layer; l++)
        if (!m->layers[l].rec &&
            janas_m_qsa_nc_layer(m, &m->j, l, &m->layers[l], err, err_len) != 0)
            return -1;
    m->ix_heads = heads;
    m->ix_dim = dim;
    m->ix_top = top;
    m->ix_ratio = 1;
    m->ix_plain = 1;
    return janas_m_qsa_alloc(m, err, err_len);
}

/* out = (x - mean) / sqrt(variance + eps) * w + b over n numbers: ggml's
   norm, then llama.cpp's weights and bias */
static void layer_norm(float *out, const float *x, const float *w,
                       const float *b, uint32_t n, float eps)
{
    double sum = 0.0;
    for (uint32_t i = 0; i < n; i++)
        sum += x[i];
    float mean = (float)(sum / n);
    double ss = 0.0;
    for (uint32_t i = 0; i < n; i++) {
        float v = x[i] - mean;
        ss += (double)v * v;
    }
    float scale = 1.0f / sqrtf((float)(ss / n) + eps);
    for (uint32_t i = 0; i < n; i++)
        out[i] = (x[i] - mean) * scale * w[i] + b[i];
}

struct prep_job {
    struct janas_llm_model *m;
    const struct layer *ly;
    uint32_t n;
};

/* a token's normalized input for its queries, quantized for the product,
   and its heads' weights */
static void prep_worker(void *arg, int tid, int n_threads)
{
    struct prep_job *a = arg;
    struct janas_llm_model *m = a->m;
    const struct layer *ly = a->ly;
    uint32_t dm = m->d_model, nh = m->ix_heads;
    size_t nb = dm / JANAS_QK;
    float ws = 1.0f / sqrtf((float)(nh * m->ix_dim));
    const float *proj = f32(m, ly->ix_proj);
    for (uint32_t j = (uint32_t)tid; j < a->n; j += (uint32_t)n_threads) {
        const float *x = m->xn + (size_t)j * dm;
        float *xb = m->ix_xb + (size_t)j * dm;
        layer_norm(xb, x, f32(m, ly->ix_qn), f32(m, ly->ix_qnb), dm, m->ix_eps);
        janas_q8k_quantize(xb, m->nc_xq + j * nb, dm);
        for (uint32_t h = 0; h < nh; h++)
            m->ix_w[(size_t)j * nh + h] =
                janas_dot_f32(proj + (size_t)h * dm, x, dm) * ws;
    }
}

void janas_m_qsa_nc_prep(struct janas_llm_model *m, const struct layer *ly,
                         uint32_t n)
{
    uint32_t dm = m->d_model, d = m->ix_dim, nh = m->ix_heads;
    struct prep_job pj = {m, ly, n};
    if (n < 2)
        prep_worker(&pj, 0, 1);
    else
        janas_pool_run(m->compute, prep_worker, &pj);
    /* the keys from the input as it is, the queries from its layer norm
       (nc_xq is free here: the feed-forward's, after the mixer) */
    struct janas_matvec_task t[2] = {{.type = (int)ly->ix_k->type,
                                      .w = data(m, ly->ix_k),
                                      .x = m->xq,
                                      .y = m->ix_kb,
                                      .rows = d,
                                      .cols = dm,
                                      .n_vec = n},
                                     {.type = (int)ly->ix_q->type,
                                      .w = data(m, ly->ix_q),
                                      .x = m->nc_xq,
                                      .y = m->ix_qs,
                                      .rows = nh * d,
                                      .cols = dm,
                                      .n_vec = n}};
    janas_m_products(m, janas_m_gpu(m, 0), t, 2);
    const float *kw = f32(m, ly->ix_kn), *kb = f32(m, ly->ix_knb);
    for (uint32_t j = 0; j < n; j++) {
        float *k = m->ix_kb + (size_t)j * d;
        layer_norm(k, k, kw, kb, d, m->ix_eps);
    }
}
