/* SPDX-License-Identifier: GPL-3.0-or-later
   Copyright (C) 2026 Maurizio Cammalleri */
/*
 * model_mova.c - K2-Horizon's routed values (MoVA, a mixture of value
 * experts): in its layers with experts the attention has no value matrix.
 * A router - a product of n_vexp rows on the layer's normalized input, as
 * the queries' and the keys' - gives each token a score an expert, the
 * sigmoid of its logit; the k_vexp best by score plus the layer's bias are
 * taken, their scores normalized to one and times the model's scale: the
 * feed-forward's routing (route.h janas_route_sigmoid), with the same
 * numbers. The token's values are then
 *
 *     V = sum over the experts taken, in the order taken, of
 *         w_k SiLU(W_k x)
 *
 * W_k the expert's matrix, as many rows as a layer's keys and values have
 * numbers. The experts of a layer are one tensor, n_vexp matrices one
 * after the other; they stay in memory with the attention's matrices.
 * Reference: llama.cpp's src/models/k2-horizon.cpp (build_routed_value).
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "model_impl.h"
#include "quant.h"
#include "route.h"
#include "vmath.h"

int janas_m_mova_load(struct janas_llm_model *m, const struct janas_jns *j,
                      uint32_t l, struct layer *ly, uint32_t kvd, char *err,
                      size_t err_len)
{
    char name[64];
    uint32_t dm = m->d_model, ne = m->n_vexp;
    snprintf(name, sizeof(name), "blk.%u.attn_v_exps.weight", l);
    const struct janas_jns_tensor *e = janas_jns_tensor(j, name);
    if (!e)
        return 0; /* a leading layer: its own value matrix */
    size_t bs = janas_qtype_block_size((int)e->type);
    if (!ne || e->n_dims != 3 || e->dims[0] != dm || e->dims[1] != kvd ||
        e->dims[2] != ne || !bs || dm % JANAS_QK ||
        e->bytes != (uint64_t)ne * kvd * (dm / JANAS_QK) * bs) {
        snprintf(err, err_len, "tensor %s missing or unexpected", name);
        return -1;
    }
    snprintf(name, sizeof(name), "blk.%u.attn_v_gate.weight", l);
    const struct janas_jns_tensor *g = janas_jns_tensor(j, name);
    if (!g || g->n_dims != 2 || g->dims[0] != dm || g->dims[1] != ne ||
        !janas_qtype_block_size((int)g->type)) {
        snprintf(err, err_len, "tensor %s missing or unexpected", name);
        return -1;
    }
    snprintf(name, sizeof(name), "blk.%u.attn_v_gate.bias", l);
    const struct janas_jns_tensor *b = janas_jns_tensor(j, name);
    if (b && (b->type != 0 || b->dims[0] != ne)) {
        snprintf(err, err_len, "tensor %s unexpected", name);
        return -1;
    }
    ly->v_exps = e;
    ly->v_gate = g;
    ly->ve_bias = b ? f32(m, b) : NULL; /* none: zeros (janas_m_mova_alloc) */
    return 1;
}

int janas_m_mova_alloc(struct janas_llm_model *m, size_t B, uint32_t kvd)
{
    if (!m->n_vexp)
        return 0;
    size_t k = m->k_vexp;
    m->mova_r = malloc(B * m->n_vexp * sizeof(float));
    m->mova_w = malloc(B * k * sizeof(float));
    m->mova_e = malloc(B * k * sizeof(uint32_t));
    m->mova_y = malloc(B * k * kvd * sizeof(float));
    m->mova_t = calloc(B * k, sizeof(*m->mova_t));
    m->mova_zero = calloc(m->n_vexp, sizeof(float));
    return m->mova_r && m->mova_w && m->mova_e && m->mova_y && m->mova_t &&
                   m->mova_zero
               ? 0
               : -1;
}

void janas_m_mova_free(struct janas_llm_model *m)
{
    free(m->mova_r);
    free(m->mova_w);
    free(m->mova_e);
    free(m->mova_y);
    free(m->mova_t);
    free(m->mova_zero);
    m->mova_r = m->mova_w = m->mova_y = m->mova_zero = NULL;
    m->mova_e = NULL;
    m->mova_t = NULL;
}

struct janas_matvec_task janas_m_mova_router(struct janas_llm_model *m,
                                             const struct layer *ly,
                                             const void *in, uint32_t cin,
                                             uint32_t n)
{
    return (struct janas_matvec_task){.type = (int)ly->v_gate->type,
                                      .w = data(m, ly->v_gate),
                                      .x = in,
                                      .y = m->mova_r,
                                      .rows = m->n_vexp,
                                      .cols = cin,
                                      .n_vec = n};
}

/* each token's experts and weights from the router's logits */
static void choose(struct janas_llm_model *m, const struct layer *ly,
                   uint32_t n)
{
    uint32_t ne = m->n_vexp, k = m->k_vexp;
    const float *bias = ly->ve_bias ? ly->ve_bias : m->mova_zero;
    for (uint32_t j = 0; j < n; j++)
        janas_route_sigmoid(m->mova_r + (size_t)j * ne, bias, ne, k,
                            m->route_scale, m->mova_e + (size_t)j * k,
                            m->mova_w + (size_t)j * k);
}

struct sum_job {
    struct janas_llm_model *m;
    uint32_t n, kvd;
};

/* token j's values: its experts' products through SiLU, times their
   weights, added in the order the experts were taken */
static void sum_worker(void *arg, int tid, int n_threads)
{
    struct sum_job *s = arg;
    struct janas_llm_model *m = s->m;
    uint32_t k = m->k_vexp, kvd = s->kvd;
    for (uint32_t j = (uint32_t)tid; j < s->n; j += (uint32_t)n_threads) {
        float *v = m->vv + (size_t)j * kvd;
        for (uint32_t i = 0; i < k; i++) {
            const float *y = m->mova_y + ((size_t)j * k + i) * kvd;
            float w = m->mova_w[(size_t)j * k + i];
            for (uint32_t r = 0; r < kvd; r++) {
                float t = janas_silu_mul_det(y[r], w);
                v[r] = i ? v[r] + t : t;
            }
        }
    }
}

void janas_m_mova_values(struct janas_llm_model *m, const struct layer *ly,
                         const void *in, uint32_t cin, uint32_t n)
{
    uint32_t k = m->k_vexp, kvd = (uint32_t)ly->v_exps->dims[1];
    /* an expert's bytes, and the blocks of a token's input in Q8_K */
    size_t eb = (size_t)(ly->v_exps->bytes / m->n_vexp), xb = JANAS_QKN(cin);
    const struct janas_block_q8k *x = in;
    choose(m, ly, n);
    for (uint32_t j = 0; j < n; j++)
        for (uint32_t i = 0; i < k; i++) {
            size_t p = (size_t)j * k + i;
            m->mova_t[p] = (struct janas_matvec_task){
                .type = (int)ly->v_exps->type,
                .w = (const uint8_t *)data(m, ly->v_exps) + m->mova_e[p] * eb,
                .x = x + (size_t)j * xb,
                .y = m->mova_y + p * kvd,
                .rows = kvd,
                .cols = cin,
                .n_vec = 1};
        }
    janas_m_products(m, janas_m_gpu(m, 0), m->mova_t, (size_t)n * k);
    struct sum_job s = {m, n, kvd};
    if (n < 2)
        sum_worker(&s, 0, 1);
    else
        janas_pool_run(m->compute, sum_worker, &s);
}
