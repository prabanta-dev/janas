/* SPDX-License-Identifier: GPL-3.0-or-later
   Copyright (C) 2026 Maurizio Cammalleri */
/*
 * model_eagle.c - an EAGLE-3 draft head (tools/hf2jns_eagle3) in place of
 * an MTP block, behind the same calls (janas_llm_mtp_forward and _draft):
 * generate.c drafts with it as it does with a block.
 *
 * The main model's pass keeps the inputs of three of its layers, every
 * token's (janas_m_eagle_keep, from std_layer), and at its end fuses them,
 * fc: 3 d -> d, into the rows janas_llm_model_hidden gives (janas_m_eagle_fc):
 * the head's "hidden state" of a token is then d wide, as a block's, and the
 * head's own state of a draft (before its output norm) stands in for it when
 * drafts are chained, as llama.cpp and the reference take it. Row j of a
 * call: token j's embedding and the fused state of the token before it,
 *
 *   x = fused_j
 *   x += attention(q, k, v of [norm(embedding); norm(fused)])
 *   x += mlp(norm(x))          (SwiGLU)
 *   hidden_j = x;  logits = lm_head(norm(x)) over the draft vocabulary
 *
 * its keys and values in the KV slot after the main model's, as a block's.
 * The draft vocabulary's ids map to the model's by d2t.
 *
 * The CPU's layer loop keeps the inputs: a pass done whole on a GPU, the
 * NPU's layers, a prompt read layer by layer (janas_llm_model_forward_group)
 * are left to the other paths while a head is loaded.
 */
#include "model.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "common/aligned.h"
#include "quant.h"
#include "vmath.h"

#include "model_impl.h"

struct janas_eagle {
    uint32_t ids[3]; /* the layers whose input is kept */
    uint32_t dv, ff; /* draft vocabulary, feed-forward width */
    int32_t *d2t;    /* draft id -> model id */
    const struct janas_jns_tensor *fc, *hnorm, *norm, *head;
    uint8_t *mlp;                 /* the feed-forward's slot, read at load */
    struct janas_jns_matrix m[3]; /* gate, up, down within it */
    float *feat;                  /* blk x 3 d: the layers' inputs */
    struct janas_block_q8k *featq;
    float *gu;                    /* blk x 2 ff: gate, then up */
    struct janas_block_q8k *actq; /* blk x ff */
    float *logits;                /* dv: a draft's */
};

static const struct janas_jns_tensor *tensor(const struct janas_jns *j,
                                             const char *name, uint32_t d0,
                                             uint32_t d1, int f32only,
                                             char *err, size_t len)
{
    const struct janas_jns_tensor *t = janas_jns_tensor(j, name);
    if (!t || t->dims[0] != d0 || (d1 && t->dims[1] != d1) ||
        (f32only ? t->type != 0
                 : t->type == 0 || t->type == 1 || d0 % JANAS_QK)) {
        snprintf(err, len, "EAGLE-3 head: tensor %s missing or unexpected",
                 name);
        return NULL;
    }
    return t;
}

int janas_m_eagle_is(const struct janas_jns *j)
{
    return janas_jns_tensor(j, "eagle3.fc.weight") != NULL;
}

int janas_m_eagle_load(struct janas_llm_model *m, char *err, size_t len)
{
    const struct janas_jns *j = &m->mtp_j;
    uint32_t dm = m->d_model;
    if (j->h.n_layer != 1 || j->h.n_expert != 1 || j->h.d_model != dm) {
        snprintf(err, len, "EAGLE-3 head: not one for a model of width %u", dm);
        return -1;
    }
    struct janas_eagle *e = calloc(1, sizeof(*e));
    if (!e)
        return -1;
    m->eg = e;
    const struct janas_jns_tensor *ids = tensor(j, "eagle3.layers", 3, 0, 1,
                                                err, len),
                                  *d2t = janas_jns_tensor(j, "eagle3.d2t");
    if (!ids || !d2t || d2t->type != 0 || d2t->n_dims != 1)
        return ids ? (snprintf(err, len, "EAGLE-3 head: no d2t"), -1) : -1;
    e->dv = (uint32_t)d2t->dims[0];
    if (!(e->fc = tensor(j, "eagle3.fc.weight", 3 * dm, dm, 0, err, len)) ||
        !(e->hnorm =
              tensor(j, "eagle3.hidden_norm.weight", dm, 0, 1, err, len)) ||
        !(e->norm = tensor(j, "eagle3.norm.weight", dm, 0, 1, err, len)) ||
        !(e->head = tensor(j, "eagle3.lm_head.weight", dm, e->dv, 0, err, len)))
        return -1;
    const float *fi = f32(m, ids), *fd = f32(m, d2t);
    for (int i = 0; i < 3; i++) {
        /* in range before the cast: a NaN or one past 2^32 converted was
           undefined (A9) */
        if (!(fi[i] >= 0 && fi[i] < (float)m->n_layer)) {
            snprintf(err, len, "EAGLE-3 head: a layer %.0f to read of %u",
                     fi[i], m->n_layer);
            return -1;
        }
        e->ids[i] = (uint32_t)fi[i];
    }
    /* JANAS_EAGLE_LAYERS=a,b,c: other layers' inputs, for probing */
    const char *el = getenv("JANAS_EAGLE_LAYERS");
    if (el && sscanf(el, "%u,%u,%u", &e->ids[0], &e->ids[1], &e->ids[2]) == 3)
        fprintf(stderr, "janas: EAGLE-3 reads the inputs of layers %u %u %u\n",
                e->ids[0], e->ids[1], e->ids[2]);
    e->d2t = malloc(e->dv * sizeof(int32_t));
    if (!e->d2t)
        return -1;
    for (uint32_t i = 0; i < e->dv; i++) {
        if (!(fd[i] >= 0 && fd[i] < (float)m->n_vocab)) {
            snprintf(err, len,
                     "EAGLE-3 head: a draft id outside the model's "
                     "vocabulary");
            return -1;
        }
        e->d2t[i] = (int32_t)fd[i];
    }
    /* its layer: a Llama layer whose q, k and v read 2 d, on the model's
       own attention (heads, RoPE) */
    struct layer *ly = &m->mtp_layer;
    uint32_t qd = m->n_head * m->head_dim, kvd = m->n_head_kv * m->head_dim;
    if (!(ly->attn_norm =
              tensor(j, "blk.0.attn_norm.weight", dm, 0, 1, err, len)) ||
        !(ly->wq = tensor(j, "blk.0.attn_q.weight", 2 * dm, qd, 0, err, len)) ||
        !(ly->wk =
              tensor(j, "blk.0.attn_k.weight", 2 * dm, kvd, 0, err, len)) ||
        !(ly->wv =
              tensor(j, "blk.0.attn_v.weight", 2 * dm, kvd, 0, err, len)) ||
        !(ly->wo =
              tensor(j, "blk.0.attn_output.weight", qd, dm, 0, err, len)) ||
        !(ly->ffn_norm =
              tensor(j, "blk.0.ffn_norm.weight", dm, 0, 1, err, len)))
        return -1;
    ly->rec = 0;
    ly->slot = m->n_attn;
    ly->hd = m->head_dim;
    ly->n_kv = m->n_head_kv;
    ly->n_rot = m->n_rot;
    ly->wide_in = 1;
    /* the feed-forward: the file's one slot, in memory */
    const struct janas_jns_layer *jl = &j->layers[0];
    e->ff = jl->m[0].rows;
    for (int p = 0; p < 3; p++)
        e->m[p] = jl->m[p];
    if (e->m[0].cols != dm || e->m[1].rows != e->ff || e->m[2].rows != dm ||
        e->m[2].cols != e->ff || e->ff % JANAS_QK) {
        snprintf(err, len, "EAGLE-3 head: its feed-forward's shape");
        return -1;
    }
    uint64_t sb = j->layers[0].slot_bytes;
    e->mlp = janas_aligned_alloc(4096, (sb + 4095) / 4096 * 4096);
    if (!e->mlp ||
        janas_jns_pread(j, e->mlp, sb, janas_jns_expert_offset(j, 0, 0)) != 0) {
        snprintf(err, len, "EAGLE-3 head: cannot read its feed-forward");
        return -1;
    }
    return 0;
}

int janas_m_eagle_buffers(struct janas_llm_model *m)
{
    struct janas_eagle *e = m->eg;
    size_t B = m->blk, dm = m->d_model;
    e->feat = malloc(B * 3 * dm * sizeof(float));
    e->featq = malloc(B * 3 * dm / JANAS_QK * sizeof(*e->featq));
    e->gu = malloc(B * 2 * e->ff * sizeof(float));
    e->actq = malloc(B * e->ff / JANAS_QK * sizeof(*e->actq));
    e->logits = malloc((size_t)e->dv * sizeof(float));
    return e->feat && e->featq && e->gu && e->actq && e->logits ? 0 : -1;
}

void janas_m_eagle_free(struct janas_llm_model *m)
{
    struct janas_eagle *e = m->eg;
    if (!e)
        return;
    free(e->d2t);
    janas_aligned_free(e->mlp);
    free(e->feat);
    free(e->featq);
    free(e->gu);
    free(e->actq);
    free(e->logits);
    free(e);
    m->eg = NULL;
}

void janas_m_eagle_keep(struct janas_llm_model *m, uint32_t l, uint32_t n)
{
    struct janas_eagle *e = m->eg;
    uint32_t dm = m->d_model;
    for (int k = 0; k < 3; k++)
        if (e->ids[k] == l)
            for (uint32_t j = 0; j < n; j++)
                memcpy(e->feat + ((size_t)j * 3 + k) * dm,
                       m->x + (size_t)j * dm, dm * sizeof(float));
}

void janas_m_eagle_fc(struct janas_llm_model *m, uint32_t n)
{
    struct janas_eagle *e = m->eg;
    uint32_t dm = m->d_model;
    size_t nb = 3 * dm / JANAS_QK;
    for (uint32_t j = 0; j < n; j++)
        janas_q8k_quantize(e->feat + (size_t)j * 3 * dm, e->featq + j * nb,
                           3 * dm);
    struct janas_matvec_task t = {.type = (int)e->fc->type,
                                  .w = data(m, e->fc),
                                  .x = e->featq,
                                  .y = m->hid,
                                  .rows = dm,
                                  .cols = 3 * dm,
                                  .n_vec = n};
    janas_m_products(m, janas_m_gpu(m, 0), &t, 1);
}

/* The head on n rows; its states before the output norm into mtp_hid,
   the last row's normed and quantized at xq (row n - 1) for its head */
static int eagle_layer(struct janas_llm_model *m, const int32_t *tokens,
                       const float *hidden, uint32_t n, uint32_t pos0)
{
    struct janas_eagle *e = m->eg;
    const struct layer *ly = &m->mtp_layer;
    uint32_t dm = m->d_model, ff = e->ff;
    size_t nbd = dm / JANAS_QK, nbc = 2 * dm / JANAS_QK, nbf = ff / JANAS_QK;
    for (uint32_t j = 0; j < n; j++) {
        float *c = m->cat + (size_t)j * 2 * dm, *x = m->x + (size_t)j * dm;
        janas_m_embed(m, tokens[j], x);
        rms_norm(c, x, f32(m, ly->attn_norm), dm, m->eps);
        rms_norm(c + dm, hidden + (size_t)j * dm, f32(m, e->hnorm), dm, m->eps);
        janas_q8k_quantize(c, m->catq + j * nbc, 2 * dm);
        /* the residual: the fused state as it is */
        memcpy(x, hidden + (size_t)j * dm, dm * sizeof(float));
    }
    janas_m_set_rope(m, n, pos0);
    m->hd_off = 1; /* its weights are its own, never rotated */
    janas_m_attn_layer(m, ly, n, pos0);
    for (uint32_t j = 0; j < n; j++) {
        rms_norm(m->xn + (size_t)j * dm, m->x + (size_t)j * dm,
                 f32(m, ly->ffn_norm), dm, m->eps);
        janas_q8k_quantize(m->xn + (size_t)j * dm, m->xq + j * nbd, dm);
    }
    struct janas_matvec_task t[2];
    for (int p = 0; p < 2; p++)
        t[p] = (struct janas_matvec_task){.type = (int)e->m[p].type,
                                          .w = e->mlp + e->m[p].offset,
                                          .x = m->xq,
                                          .y = e->gu + (size_t)p * n * ff,
                                          .rows = ff,
                                          .cols = dm,
                                          .n_vec = n};
    janas_m_products(m, janas_m_gpu(m, 0), t, 2);
    for (uint32_t j = 0; j < n; j++) {
        float *g = e->gu + (size_t)j * ff;
        const float *u = e->gu + (size_t)n * ff + (size_t)j * ff;
        for (uint32_t i = 0; i < ff; i++)
            g[i] = janas_silu_mul_det(g[i], u[i]);
        janas_q8k_quantize(g, e->actq + j * nbf, ff);
    }
    struct janas_matvec_task td = {.type = (int)e->m[2].type,
                                   .w = e->mlp + e->m[2].offset,
                                   .x = e->actq,
                                   .y = m->xn,
                                   .rows = dm,
                                   .cols = ff,
                                   .n_vec = n};
    janas_m_products(m, janas_m_gpu(m, 0), &td, 1);
    m->hd_off = 0;
    for (size_t i = 0; i < (size_t)n * dm; i++)
        m->x[i] += m->xn[i];
    memcpy(m->mtp_hid, m->x, (size_t)n * dm * sizeof(float));
    for (uint32_t j = 0; j < n; j++) {
        rms_norm(m->xn + (size_t)j * dm, m->x + (size_t)j * dm, f32(m, e->norm),
                 dm, m->eps);
        janas_q8k_quantize(m->xn + (size_t)j * dm, m->xq + j * nbd, dm);
    }
    return 0;
}

/* The draft head's logits of row j (quantized at xq) into e->logits */
static void eagle_head(struct janas_llm_model *m, uint32_t j)
{
    struct janas_eagle *e = m->eg;
    struct janas_matvec_task t = {.type = (int)e->head->type,
                                  .w = data(m, e->head),
                                  .x = m->xq +
                                       (size_t)j * (m->d_model / JANAS_QK),
                                  .y = e->logits,
                                  .rows = e->dv,
                                  .cols = m->d_model,
                                  .n_vec = 1};
    janas_m_products(m, janas_m_gpu(m, 0), &t, 1);
}

int janas_m_eagle_forward(struct janas_llm_model *m, const int32_t *tokens,
                          const float *hidden, uint32_t n, uint32_t pos0,
                          float *logits, int all_logits)
{
    struct janas_eagle *e = m->eg;
    double ta = now();
    if (eagle_layer(m, tokens, hidden, n, pos0) != 0)
        return -1;
    m->phase[JANAS_PH_QKV] += now() - ta;
    if (!logits)
        return 0;
    /* the model's vocabulary: the draft's ids in place, the rest -inf */
    double td = now();
    uint32_t first = all_logits ? 0 : n - 1;
    for (uint32_t j = first; j < n; j++) {
        float *l = logits + (size_t)(j - first) * m->n_vocab;
        for (uint32_t i = 0; i < m->n_vocab; i++)
            l[i] = -INFINITY;
        eagle_head(m, j);
        for (uint32_t i = 0; i < e->dv; i++)
            l[e->d2t[i]] = e->logits[i];
    }
    m->phase[JANAS_PH_OUTPUT] += now() - td;
    return 0;
}

int janas_m_eagle_draft(struct janas_llm_model *m, const int32_t *tokens,
                        const float *hidden, uint32_t n, uint32_t pos0,
                        int32_t *token, float *conf)
{
    struct janas_eagle *e = m->eg;
    if (eagle_layer(m, tokens, hidden, n, pos0) != 0)
        return -1;
    double td = now();
    eagle_head(m, n - 1);
    const float *l = e->logits;
    float mx = l[0];
    uint32_t best = 0;
    for (uint32_t i = 1; i < e->dv; i++)
        if (l[i] > mx) {
            mx = l[i];
            best = i;
        }
    double sum = 0;
    for (uint32_t i = 0; i < e->dv; i++)
        sum += janas_exp_det(l[i] - mx);
    *token = e->d2t[best];
    *conf = (float)(1.0 / sum);
    m->phase[JANAS_PH_OUTPUT] += now() - td;
    return 0;
}
