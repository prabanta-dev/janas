/* SPDX-License-Identifier: GPL-3.0-or-later
   Copyright (C) 2026 Maurizio Cammalleri */
/*
 * model_zaya.c - Zyphra's ZAYA1 and ZAYA1.5 (zaya1): what its layers have
 * of their own, around the engine's attention and experts.
 *
 * The embedding goes in as (row + bias) * scale. Every layer is an
 * attention and a mixture, each with a residual of its own shape:
 * x = out * s_out + x * s_res + bias, three vectors a sublayer.
 *
 * The attention is "compressed convolutional" (CCA): the queries (n_head
 * heads) and the keys (n_kv heads) of a token, side by side, go through
 * two causal convolutions of two taps over the positions - one by channel,
 * then one that mixes a head's numbers - and are added to a shortcut: a
 * query to half the sum of itself and its group's key, a key to the mean
 * of its group's queries so made. Each head is then brought to length
 * sqrt(head), the keys times a temperature by head, and turned (RoPE).
 * The values are two heads: the token's own, and the one the token before
 * it made for its second head (the first position reads zeros).
 *
 * The mixture's router is a small network: the normalized input brought
 * down to its width, plus the router's state of the layer before times a
 * vector (the state is that sum, before the norm), an RMS norm, two layers
 * with GELU, and as many scores as experts plus one, softmax. One expert
 * is taken - the best of score plus bias - weighed by its score; where the
 * last score plus its bias is higher than the best expert's, none is.
 *
 * What a pass needs of the positions before it is small: the queries and
 * keys as their products gave them for the two positions before, and the
 * second value head of the one before. A sequence keeps them for the
 * positions of its last pass, so that a pass may start anywhere in it: a
 * ring of positions a layer, which a pass writes at its own positions and
 * nowhere else - so a pass that fails half way (the GPU's) may be made
 * again, and the GPU's shaders (zaya_log.comp, zaya_cca.comp) read and
 * write the same memory.
 *
 * What is computed is llama.cpp's src/models/zaya1.cpp, the reference the
 * logits are compared against.
 */
#define _GNU_SOURCE
#include <math.h>
#include <stdlib.h>
#include <string.h>

#include "common/aligned.h"
#include "gpu_token.h"
#include "vmath.h"

#include "model_impl.h"

/* a layer's own weights, all f32 in the file */
struct zaya_layer {
    const float *dw, *dw_b;   /* the conv by channel: 2 taps x n_qk, n_qk */
    const float *grp, *grp_b; /* the conv by head: hd x hd x groups x 2 */
    const float *temp;        /* n_kv */
    const float *a_out, *a_res, *a_bias;    /* the attention's residual */
    const float *f_out, *f_res, *f_bias;    /* the mixture's */
    const float *r_in, *r_in_b;             /* router: rw x d_model, rw */
    const float *r_eda;                     /* rw, NULL in the first layer */
    const float *r_norm;                    /* rw */
    const float *fc1, *fc1_b, *fc2, *fc2_b; /* rw x rw, rw */
    const float *r_out;                     /* (n_expert + 1) x rw */
    const float *r_bias;                    /* n_expert + 1 */
};

struct janas_zaya {
    uint32_t n_qk;  /* (n_head + n_kv) x head */
    uint32_t rw;    /* the router's width */
    uint32_t entry; /* floats a position keeps: n_qk + head */
    uint32_t cap;   /* positions a sequence's log holds a layer */
    const float *in_scale, *in_bias;
    struct zaya_layer *L;
    float *state;   /* the router's state of the block: blk x rw */
    float *acc;     /* the experts' weighted outputs: blk x d_model */
    float *work;    /* a thread's scratch: 3 x n_qk each */
    uint32_t layer; /* the layer the pass is in */
    /* mask rows riding the pass after its own n (model_zaya_draft.c; 0:
       none), the position of the token they are anchored on - the pass's
       first - and what their products gave, entry floats a row */
    uint32_t n_mask, anchor;
    float *mraw;
};

/* What a sequence keeps: for each layer a ring of cap positions, entry
   floats each - the queries and keys as their products gave them, then
   the second value head. Position p is in slot (p + 2 + off) mod cap; off
   moves when the positions are called by other numbers (a context that
   shifts), so that nothing is copied. The positions kept are those from
   two before the sequence's base_pos to its last pass's end. */
struct janas_zaya_seq {
    float *log; /* page-aligned: the GPU imports it */
    uint32_t off;
};

static const float *vec(struct janas_llm_model *m, const char *name,
                        uint64_t d0, uint64_t d1, uint64_t d2, uint64_t d3,
                        char *err, size_t err_len)
{
    const struct janas_jns_tensor *t = janas_jns_tensor(&m->j, name);
    if (!t || t->type != 0 || t->dims[0] != d0 ||
        (d1 ? t->dims[1] != d1 : t->dims[1] > 1) ||
        (d2 ? t->dims[2] != d2 : t->dims[2] > 1) ||
        (d3 ? t->dims[3] != d3 : t->dims[3] > 1)) {
        snprintf(err, err_len, "tensor %s missing or unexpected", name);
        return NULL;
    }
    return f32(m, t);
}

static int meta_u32(struct janas_llm_model *m, const char *suffix, uint32_t *v)
{
    char key[128];
    snprintf(key, sizeof(key), "%.32s.%s", m->j.h.arch, suffix);
    return janas_jns_meta_u32(&m->j, key, v);
}

/* The model's own numbers and tensors; the layers follow one by one. */
static int zaya_open(struct janas_llm_model *m, char *err, size_t err_len)
{
    struct janas_zaya *z = calloc(1, sizeof(*z));
    if (!z)
        return -1;
    m->zaya = z;
    uint32_t kernel = 0;
    if (meta_u32(m, "ssm.conv_kernel", &kernel) != 0 || kernel != 2 ||
        meta_u32(m, "router_hidden_size", &z->rw) != 0 || z->rw == 0 ||
        z->rw > 4096 || m->k != 1 || m->n_head_kv != 2 ||
        m->n_expert + 1 > 4096) {
        snprintf(err, err_len,
                 "a ZAYA of another shape: two-tap convolutions, two KV "
                 "heads and one expert a token are read");
        return -1;
    }
    z->n_qk = (m->n_head + m->n_head_kv) * m->head_dim;
    z->entry = z->n_qk + m->head_dim;
    z->L = calloc(m->n_layer, sizeof(*z->L));
    z->in_scale =
        vec(m, "res_scale_in.weight", m->d_model, 0, 0, 0, err, err_len);
    z->in_bias = z->in_scale ? vec(m, "res_scale_in.bias", m->d_model, 0, 0, 0,
                                   err, err_len)
                             : NULL;
    return z->L && z->in_scale && z->in_bias ? 0 : -1;
}

int janas_m_zaya_layer_load(struct janas_llm_model *m, uint32_t l,
                            struct layer *ly, char *err, size_t err_len)
{
    if (!m->zaya && zaya_open(m, err, err_len) != 0) {
        if (!err[0])
            snprintf(err, err_len, "out of memory");
        return -1;
    }
    struct janas_zaya *z = m->zaya;
    struct zaya_layer *Z = &z->L[l];
    uint32_t dm = m->d_model, hd = m->head_dim, rw = z->rw;
    uint32_t qd = m->n_head * hd, kvd = m->n_head_kv * hd;
    uint32_t ng = m->n_head + m->n_head_kv, ne1 = m->n_expert + 1;
    char name[96];
#define NAME(suffix) (snprintf(name, sizeof(name), "blk.%u." suffix, l), name)
#define VEC(var, suffix, d0, d1, d2, d3)                                       \
    if (!(var = vec(m, NAME(suffix), d0, d1, d2, d3, err, err_len)))           \
        return -1;
#define MAT(var, suffix, cols, rows)                                           \
    do {                                                                       \
        const struct janas_jns_tensor *t =                                     \
            janas_jns_tensor(&m->j, NAME(suffix));                             \
        if (!t || t->dims[0] != (cols) || t->dims[1] != (rows) ||              \
            !janas_qtype_row_bytes((int)t->type, cols)) {                      \
            snprintf(err, err_len, "tensor %s missing or unexpected", name);   \
            return -1;                                                         \
        }                                                                      \
        var = t;                                                               \
    } while (0)
    const float *an, *fn;
    VEC(an, "attn_norm.weight", dm, 0, 0, 0)
    VEC(fn, "ffn_norm.weight", dm, 0, 0, 0)
    ly->attn_norm = janas_jns_tensor(&m->j, NAME("attn_norm.weight"));
    ly->ffn_norm = janas_jns_tensor(&m->j, NAME("ffn_norm.weight"));
    (void)an;
    (void)fn;
    MAT(ly->wq, "attn_q.weight", dm, qd);
    MAT(ly->wk, "attn_k.weight", dm, kvd);
    MAT(ly->wv, "attn_v.weight", dm, kvd);
    MAT(ly->wo, "attn_output.weight", qd, dm);
    VEC(Z->dw, "ssm_conv1d.weight", 2, z->n_qk, 0, 0)
    VEC(Z->dw_b, "ssm_conv1d.bias", z->n_qk, 0, 0, 0)
    VEC(Z->grp, "cca_conv_grp.weight", hd, hd, ng, 2)
    VEC(Z->grp_b, "cca_conv_grp.bias", z->n_qk, 0, 0, 0)
    VEC(Z->temp, "cca_temp.weight", m->n_head_kv, 0, 0, 0)
    VEC(Z->a_out, "attn_res_scale_hs.weight", dm, 0, 0, 0)
    VEC(Z->a_res, "attn_resid_scale.weight", dm, 0, 0, 0)
    VEC(Z->a_bias, "attn_resid_scale.bias", dm, 0, 0, 0)
    VEC(Z->f_out, "ffn_res_scale_hs.weight", dm, 0, 0, 0)
    VEC(Z->f_res, "ffn_resid_scale.weight", dm, 0, 0, 0)
    VEC(Z->f_bias, "ffn_resid_scale.bias", dm, 0, 0, 0)
    VEC(Z->r_in, "ffn_gate_inp.weight", dm, rw, 0, 0)
    VEC(Z->r_in_b, "ffn_gate_inp.bias", rw, 0, 0, 0)
    if (l) /* the first layer has no state before it */
        VEC(Z->r_eda, "ffn_router_eda.weight", rw, 0, 0, 0)
    VEC(Z->r_norm, "ffn_router_norm.weight", rw, 0, 0, 0)
    VEC(Z->fc1, "ffn_router_fc1.weight", rw, rw, 0, 0)
    VEC(Z->fc1_b, "ffn_router_fc1.bias", rw, 0, 0, 0)
    VEC(Z->fc2, "ffn_router_fc2.weight", rw, rw, 0, 0)
    VEC(Z->fc2_b, "ffn_router_fc2.bias", rw, 0, 0, 0)
    VEC(Z->r_out, "ffn_router_out.weight", rw, ne1, 0, 0)
    VEC(Z->r_bias, "exp_probs_b.bias", ne1, 0, 0, 0)
#undef NAME
#undef VEC
#undef MAT
    /* the experts: every one in the file, gate and up of the model's
       width, as the engine's SwiGLU reads them */
    const struct janas_jns_layer *jl = &m->j.layers[l];
    const struct janas_jns_matrix *gt = &jl->m[JANAS_JNS_GATE],
                                  *up = &jl->m[JANAS_JNS_UP],
                                  *dn = &jl->m[JANAS_JNS_DOWN];
    int absent = 0;
    for (uint32_t e = 0; e < m->n_expert; e++)
        absent |= janas_jns_expert_offset(&m->j, l, e) == 0;
    if (!jl->slot_bytes || absent || !gt->type || !up->type || !dn->type ||
        gt->cols != dm || up->cols != dm || gt->rows != up->rows ||
        dn->rows != dm || dn->cols != gt->rows || gt->rows % JANAS_QK ||
        gt->rows > m->d_ff || !janas_qtype_row_bytes((int)gt->type, gt->cols) ||
        !janas_qtype_row_bytes((int)up->type, up->cols) ||
        !janas_qtype_row_bytes((int)dn->type, dn->cols)) {
        snprintf(err, err_len, "layer %u: unexpected experts", l);
        return -1;
    }
    ly->zyl = Z;
    return 0;
}

int janas_m_zaya_alloc(struct janas_llm_model *m)
{
    struct janas_zaya *z = m->zaya;
    size_t B = m->blk;
    z->cap = m->blk + 2;
    z->state = malloc(B * z->rw * sizeof(float));
    z->acc = malloc(B * m->d_model * sizeof(float));
    return z->state && z->acc ? 0 : -1;
}

void janas_m_zaya_free(struct janas_llm_model *m)
{
    if (!m->zaya)
        return;
    janas_m_zaya_seq_free(m, &m->seq0);
    free(m->zaya->L);
    free(m->zaya->state);
    free(m->zaya->acc);
    free(m->zaya->work);
    free(m->zaya->mraw);
    free(m->zaya);
    m->zaya = NULL;
}

void janas_m_zaya_seq_free(struct janas_llm_model *m, struct janas_seq *s)
{
    (void)m;
    if (!s->zy)
        return;
    janas_aligned_free(s->zy->log);
    free(s->zy);
    s->zy = NULL;
}

size_t janas_m_zaya_seq_bytes(const struct janas_llm_model *m)
{
    const struct janas_zaya *z = m->zaya;
    return (size_t)m->n_layer * z->cap * z->entry * sizeof(float);
}

/* the log's bytes, in whole pages */
static size_t log_bytes(const struct janas_llm_model *m)
{
    return (janas_m_zaya_seq_bytes(m) + 4095) & ~(size_t)4095;
}

/* the slot of position p2 - 2 (p2 = 0: two before the sequence's start) */
static uint32_t slot_of(const struct janas_llm_model *m,
                        const struct janas_seq *s, uint64_t p2)
{
    return (uint32_t)((p2 + s->zy->off) % m->zaya->cap);
}

/* layer l's kept floats of position p2 - 2 */
static float *entry_of(const struct janas_llm_model *m,
                       const struct janas_seq *s, uint32_t l, uint64_t p2)
{
    const struct janas_zaya *z = m->zaya;
    return s->zy->log + ((size_t)l * z->cap + slot_of(m, s, p2)) * z->entry;
}

int janas_m_zaya_check(const struct janas_seq *s, uint32_t pos0)
{
    return pos0 == 0 || (s->zy && s->base_pos != UINT32_MAX &&
                         pos0 >= s->base_pos && pos0 <= s->base_pos + s->log_n)
               ? 0
               : -1;
}

/* The sequence's log, made if it is not. */
static int log_make(struct janas_llm_model *m, struct janas_seq *s)
{
    if (s->zy)
        return 0;
    if (!(s->zy = calloc(1, sizeof(*s->zy))))
        return -1;
    s->zy->log = janas_aligned_alloc(4096, log_bytes(m));
    if (!s->zy->log)
        return -1;
    memset(s->zy->log, 0, log_bytes(m));
    return 0;
}

int janas_m_zaya_begin(struct janas_llm_model *m, struct janas_seq *s,
                       uint32_t pos0)
{
    struct janas_zaya *z = m->zaya;
    /* the threads' scratch, made at the first pass: the pool is the
       caller's, set after the model is loaded */
    if (!z->work &&
        !(z->work = malloc(((size_t)janas_pool_size(m->compute) + 1) * 3 *
                           z->n_qk * sizeof(float))))
        return -1;
    if (log_make(m, s) != 0)
        return -1;
    /* from the start: the two positions before the first read as zeros.
       Elsewhere nothing is written here - the pass writes its own
       positions, and the two before it are in the ring */
    if (pos0 == 0) {
        s->zy->off = 0;
        for (uint32_t l = 0; l < m->n_layer; l++) {
            memset(entry_of(m, s, l, 0), 0, z->entry * sizeof(float));
            memset(entry_of(m, s, l, 1), 0, z->entry * sizeof(float));
        }
    }
    s->base_pos = UINT32_MAX; /* invalid until the pass completes */
    return 0;
}

void janas_m_zaya_end(struct janas_seq *s, uint32_t pos0, uint32_t n)
{
    s->base_pos = pos0;
    s->log_n = n;
}

void janas_m_zaya_stand(struct janas_llm_model *m, struct janas_seq *s,
                        uint32_t pos, uint32_t now_called)
{
    if (!s->zy || s->base_pos == UINT32_MAX)
        return;
    janas_m_zaya_renumber(m, s, pos, now_called);
    s->base_pos = now_called;
    s->log_n = 0;
}

void janas_m_zaya_renumber(struct janas_llm_model *m, struct janas_seq *s,
                           uint32_t pos, uint32_t now_called)
{
    if (!s->zy)
        return;
    /* the slot position pos had is now_called's from here on */
    uint32_t cap = m->zaya->cap;
    s->zy->off =
        (uint32_t)(((uint64_t)s->zy->off + pos + cap - now_called % cap) % cap);
}

float *janas_m_zaya_log(const struct janas_llm_model *m,
                        const struct janas_seq *s, size_t *bytes)
{
    *bytes = log_bytes(m);
    return s->zy ? s->zy->log : NULL;
}

uint32_t janas_m_zaya_slot(const struct janas_llm_model *m,
                           const struct janas_seq *s, uint32_t pos)
{
    return slot_of(m, s, (uint64_t)pos + 2);
}

void janas_m_zaya_gpu_layer(const struct janas_llm_model *m,
                            const struct janas_seq *s, uint32_t l,
                            struct janas_gpu_tok_zaya *out)
{
    const struct janas_zaya *z = m->zaya;
    const struct zaya_layer *Z = &z->L[l];
    *out = (struct janas_gpu_tok_zaya){.dw = Z->dw,
                                       .dw_b = Z->dw_b,
                                       .grp = Z->grp,
                                       .grp_b = Z->grp_b,
                                       .temp = Z->temp,
                                       .a_res = {Z->a_out, Z->a_res, Z->a_bias},
                                       .f_res = {Z->f_out, Z->f_res, Z->f_bias},
                                       .r_in = Z->r_in,
                                       .r_in_b = Z->r_in_b,
                                       .r_eda = Z->r_eda,
                                       .r_norm = Z->r_norm,
                                       .fc1 = Z->fc1,
                                       .fc1_b = Z->fc1_b,
                                       .fc2 = Z->fc2,
                                       .fc2_b = Z->fc2_b,
                                       .r_out = Z->r_out,
                                       .r_bias = Z->r_bias,
                                       .log = s->zy->log +
                                              (size_t)l * z->cap * z->entry};
}

void janas_m_zaya_gpu_model(const struct janas_llm_model *m,
                            struct janas_gpu_tok_model *md)
{
    md->zaya_rw = m->zaya->rw;
    md->zaya_entry = m->zaya->entry;
    md->zaya_cap = m->zaya->cap;
}

size_t janas_m_zaya_state_floats(const struct janas_llm_model *m)
{
    return (size_t)m->n_layer * 2 * m->zaya->entry;
}

int janas_m_zaya_state_get(const struct janas_llm_model *m,
                           const struct janas_seq *s, uint32_t n, float *out)
{
    const struct janas_zaya *z = m->zaya;
    if (n == 0 || janas_m_zaya_check(s, n) != 0)
        return -1;
    size_t per = (size_t)2 * z->entry;
    for (uint32_t l = 0; l < m->n_layer; l++) { /* positions n - 2, n - 1 */
        memcpy(out + l * per, entry_of(m, s, l, n), z->entry * sizeof(float));
        memcpy(out + l * per + z->entry, entry_of(m, s, l, (uint64_t)n + 1),
               z->entry * sizeof(float));
    }
    return 0;
}

int janas_m_zaya_state_put(struct janas_llm_model *m, struct janas_seq *s,
                           uint32_t n, const float *in)
{
    const struct janas_zaya *z = m->zaya;
    if (log_make(m, s) != 0)
        return -1;
    size_t per = (size_t)2 * z->entry;
    s->zy->off = 0;
    for (uint32_t l = 0; l < m->n_layer; l++) { /* positions n - 2, n - 1 */
        memcpy(entry_of(m, s, l, n), in + l * per, z->entry * sizeof(float));
        memcpy(entry_of(m, s, l, (uint64_t)n + 1), in + l * per + z->entry,
               z->entry * sizeof(float));
    }
    s->base_pos = n;
    s->log_n = 0;
    return 0;
}

void janas_m_zaya_embed(const struct janas_llm_model *m, float *x)
{
    const struct janas_zaya *z = m->zaya;
    for (uint32_t i = 0; i < m->d_model; i++)
        x[i] = (x[i] + z->in_bias[i]) * z->in_scale[i];
}

/* a head brought to length sqrt(hd) times t (llama.cpp's l2 norm: the
   length no less than 1e-6) */
static void head_norm(float *v, uint32_t hd, float t)
{
    float ss = 0.0f;
    for (uint32_t i = 0; i < hd; i++)
        ss += v[i] * v[i];
    float len = sqrtf(ss);
    float sc = sqrtf((float)hd) / (len > 1e-6f ? len : 1e-6f) * t;
    for (uint32_t i = 0; i < hd; i++)
        v[i] *= sc;
}

struct cca_job {
    struct janas_llm_model *m;
    const struct layer *ly;
    struct janas_seq *s;
    uint32_t l, r0, n; /* the piece's rows r0 .. r0 + n - 1 of the block */
    uint32_t pos0;     /* its first token's position */
};

/* Head g of row j of the block - a query head, or from n_head on a key
   head - from what the products gave for the row (e0) and for the two rows
   before it (e1 the nearer, e2): the two convolutions, the shortcut, the
   length. With the first key head, the row's second value head: the one
   e1 kept. work: 3 x head floats. A head needs nothing of the others' but
   what the products gave, so the heads of a block go to the threads one by
   one - a single token's too, which one thread took 4 ms of a pass of 28
   to make (30 Dec 2026). */
static void cca_head(struct janas_llm_model *m, const struct zaya_layer *Z,
                     const float *e2, const float *e1, const float *e0,
                     uint32_t j, uint32_t g, float *work)
{
    const struct janas_zaya *z = m->zaya;
    uint32_t hd = m->head_dim, nh = m->n_head, nkv = m->n_head_kv;
    uint32_t qd = nh * hd, kvd = nkv * hd, rep = nh / nkv, ng = nh + nkv;
    float *a = work, *b = work + hd, *y = work + 2 * hd;
    /* the conv by channel, of the position before and of this one */
    for (uint32_t t = 0; t < hd; t++) {
        uint32_t c = g * hd + t;
        a[t] = e2[c] * Z->dw[2 * c] + e1[c] * Z->dw[2 * c + 1] + Z->dw_b[c];
        b[t] = e1[c] * Z->dw[2 * c] + e0[c] * Z->dw[2 * c + 1] + Z->dw_b[c];
    }
    /* the conv by head: out = W_prev a + W_cur b + bias */
    const float *wp = Z->grp + (size_t)g * hd * hd,
                *wc = Z->grp + ((size_t)ng + g) * hd * hd;
    for (uint32_t o = 0; o < hd; o++)
        y[o] = janas_dot_f32(wp + (size_t)o * hd, a, hd) +
               janas_dot_f32(wc + (size_t)o * hd, b, hd) + Z->grp_b[g * hd + o];
    /* the shortcut, from the products' own queries and keys */
    if (g < nh) { /* a query: half the sum of itself and its group's key */
        const float *qr = e0 + g * hd, *kr = e0 + qd + (g / rep) * hd;
        float *qo = m->q + (size_t)j * qd + g * hd;
        for (uint32_t t = 0; t < hd; t++)
            qo[t] = y[t] + (qr[t] + kr[t]) * 0.5f;
        head_norm(qo, hd, 1.0f);
        return;
    }
    uint32_t kg = g - nh; /* a key: the mean of its group's queries so made */
    const float *kr = e0 + qd + kg * hd;
    float *ko = m->kk + (size_t)j * kvd + kg * hd;
    for (uint32_t t = 0; t < hd; t++) {
        float sum = 0.0f;
        for (uint32_t r = 0; r < rep; r++)
            sum += (e0[(kg * rep + r) * hd + t] + kr[t]) * 0.5f;
        ko[t] = y[t] + sum * (1.0f / (float)rep);
    }
    head_norm(ko, hd, Z->temp[kg]);
    if (kg == 0)
        memcpy(m->vv + (size_t)j * kvd + hd, e1 + z->n_qk, hd * sizeof(float));
}

/* The heads of a piece's tokens (row r0 + i at position pos0 + i), each
   from the kept ones of its position and the two before. */
static void cca_worker(void *arg, int tid, int n_threads)
{
    struct cca_job *c = arg;
    struct janas_llm_model *m = c->m;
    uint32_t ng = m->n_head + m->n_head_kv;
    float *work = m->zaya->work + (size_t)tid * 3 * m->zaya->n_qk;
    for (uint32_t it = (uint32_t)tid; it < c->n * ng;
         it += (uint32_t)n_threads) {
        uint32_t i = it / ng;
        uint64_t p2 = (uint64_t)c->pos0 + i + 2;
        cca_head(m, c->ly->zyl, entry_of(m, c->s, c->l, p2 - 2),
                 entry_of(m, c->s, c->l, p2 - 1), entry_of(m, c->s, c->l, p2),
                 c->r0 + i, it % ng, work);
    }
}

void janas_m_zaya_cca(struct janas_llm_model *m, const struct layer *ly,
                      uint32_t n, uint32_t pos0)
{
    const struct janas_zaya *z = m->zaya;
    uint32_t hd = m->head_dim, qd = m->n_head * hd, kvd = m->n_head_kv * hd;
    int many = !janas_m_on_cur(m);
    struct janas_llm_part one = {.seq = m->cur, .n = n, .pos0 = pos0};
    uint32_t np = many ? m->n_parts : 1;
    for (uint32_t p = 0; p < np; p++) {
        const struct janas_llm_part *pt = many ? &m->parts[p] : &one;
        uint32_t r0 = many ? m->part_row0[p] : 0;
        /* what the products gave, kept: the convolutions and the shortcuts
           read it, the positions after this pass too */
        for (uint32_t i = 0; i < pt->n; i++) {
            float *e =
                entry_of(m, pt->seq, z->layer, (uint64_t)pt->pos0 + i + 2);
            memcpy(e, m->q + (size_t)(r0 + i) * qd, qd * sizeof(float));
            memcpy(e + qd, m->kk + (size_t)(r0 + i) * kvd, kvd * sizeof(float));
            memcpy(e + z->n_qk, m->vv + (size_t)(r0 + i) * kvd + hd,
                   hd * sizeof(float));
        }
        struct cca_job c = {.m = m,
                            .ly = ly,
                            .s = pt->seq,
                            .l = z->layer,
                            .r0 = r0,
                            .n = pt->n,
                            .pos0 = pt->pos0};
        janas_pool_run(m->compute, cca_worker, &c);
    }
}

void janas_m_zaya_at_layer(struct janas_llm_model *m, uint32_t l)
{
    m->zaya->layer = l;
}

void janas_m_zaya_bufs(struct janas_llm_model *m, float **state, float **acc)
{
    struct janas_zaya *z = m->zaya;
    float *s = z->state, *a = z->acc;
    z->state = *state, z->acc = *acc;
    *state = s, *acc = a;
}

void janas_m_zaya_res(const struct janas_llm_model *m, uint32_t l, int ffn,
                      const float *v[3])
{
    const struct zaya_layer *Z = &m->zaya->L[l];
    v[0] = ffn ? Z->f_out : Z->a_out;
    v[1] = ffn ? Z->f_res : Z->a_res;
    v[2] = ffn ? Z->f_bias : Z->a_bias;
}

uint32_t janas_m_zaya_rw(const struct janas_llm_model *m)
{
    return m->zaya->rw;
}

uint32_t janas_m_zaya_masks(const struct janas_llm_model *m)
{
    return m->zaya->n_mask;
}

uint32_t janas_m_zaya_canvas_rows(const struct janas_llm_model *m, uint32_t n,
                                  uint32_t pos0, int all_logits, uint32_t *mask)
{
    uint32_t tok = 0, nm = janas_m_zaya_draft_rows(m, &tok);
    /* a pass that checks drafts, on one sequence alone, with room in the
       block and in the context for the rows */
    if (!nm || !all_logits || !janas_m_on_cur(m) || m->cur->n_media ||
        n + nm > m->blk || n + nm > JANAS_ZAYA_MAX_ROWS ||
        nm > JANAS_ATTN_MAX_BLOCK || (uint64_t)pos0 + 1 + nm > m->n_ctx)
        return 0;
    if (mask)
        *mask = tok;
    return nm;
}

uint32_t janas_m_zaya_canvas(struct janas_llm_model *m, uint32_t n,
                             uint32_t pos0, int all_logits, uint32_t *mask)
{
    struct janas_zaya *z = m->zaya;
    z->n_mask = 0;
    janas_m_zaya_draft_none(m);
    uint32_t nm = janas_m_zaya_canvas_rows(m, n, pos0, all_logits, mask);
    if (!nm || (!z->mraw &&
                !(z->mraw = malloc((size_t)nm * z->entry * sizeof(float)))))
        return 0;
    z->n_mask = nm;
    z->anchor = pos0;
    return nm;
}

struct mask_job {
    struct janas_llm_model *m;
    const struct layer *ly;
    uint32_t row0; /* the first mask row of the block */
};

/* The heads of the mask rows. Row c's row before is the mask row before
   it, or the anchor; the one before that the same way. */
static void mask_worker(void *arg, int tid, int n_threads)
{
    struct mask_job *k = arg;
    struct janas_llm_model *m = k->m;
    const struct janas_zaya *z = m->zaya;
    uint32_t ng = m->n_head + m->n_head_kv;
    float *work = z->work + (size_t)tid * 3 * z->n_qk;
    uint64_t a2 = (uint64_t)z->anchor + 2; /* the anchor's place in the ring */
    for (uint32_t it = (uint32_t)tid; it < z->n_mask * ng;
         it += (uint32_t)n_threads) {
        uint32_t c = it / ng;
        const float *e0 = z->mraw + (size_t)c * z->entry;
        const float *e1 =
            c >= 1 ? e0 - z->entry : entry_of(m, m->cur, z->layer, a2);
        const float *e2 = c >= 2   ? e0 - 2 * z->entry
                          : c == 1 ? entry_of(m, m->cur, z->layer, a2)
                                   : entry_of(m, m->cur, z->layer, a2 - 1);
        cca_head(m, k->ly->zyl, e2, e1, e0, k->row0 + c, it % ng, work);
    }
}

void janas_m_zaya_mask_attn(struct janas_llm_model *m, const struct layer *ly,
                            uint32_t n)
{
    struct janas_zaya *z = m->zaya;
    uint32_t hd = m->head_dim, qd = m->n_head * hd, kvd = m->n_head_kv * hd;
    /* what the products gave for the mask rows, kept for one another: the
       ring is the text's alone */
    for (uint32_t c = 0; c < z->n_mask; c++) {
        float *e = z->mraw + (size_t)c * z->entry;
        memcpy(e, m->q + (size_t)(n + c) * qd, qd * sizeof(float));
        memcpy(e + qd, m->kk + (size_t)(n + c) * kvd, kvd * sizeof(float));
        memcpy(e + z->n_qk, m->vv + (size_t)(n + c) * kvd + hd,
               hd * sizeof(float));
    }
    struct mask_job k = {.m = m, .ly = ly, .row0 = n};
    janas_pool_run(m->compute, mask_worker, &k);
    /* they see the text up to the anchor and one another, both ways */
    janas_m_attn_span(m, ly, n, z->n_mask, z->anchor + 1);
}

/* x = y * s_out + x * s_res + bias, the block's n tokens */
static void residual(struct janas_llm_model *m, const float *y,
                     const float *s_out, const float *s_res, const float *bias,
                     uint32_t n)
{
    uint32_t dm = m->d_model;
    for (uint32_t j = 0; j < n; j++) {
        float *x = m->x + (size_t)j * dm;
        const float *o = y + (size_t)j * dm;
        for (uint32_t i = 0; i < dm; i++)
            x[i] = o[i] * s_out[i] + (x[i] * s_res[i] + bias[i]);
    }
}

void janas_m_zaya_attn_residual(struct janas_llm_model *m,
                                const struct layer *ly, uint32_t n)
{
    const struct zaya_layer *Z = ly->zyl;
    trace_row(m, "attn_out", m->xn + (size_t)(n - 1) * m->d_model, m->d_model);
    residual(m, m->xn, Z->a_out, Z->a_res, Z->a_bias, n + m->zaya->n_mask);
}

float *janas_m_zaya_acc(struct janas_llm_model *m, uint32_t n)
{
    memset(m->zaya->acc, 0, (size_t)n * m->d_model * sizeof(float));
    return m->zaya->acc;
}

/* y = gelu(W x + b), W rw x rw; the GELU and the softmax below by the
   deterministic functions (vmath.h): the same on every C library, and what
   a GPU can reproduce */
static void dense_gelu(const float *w, const float *b, const float *x, float *y,
                       uint32_t rw)
{
    for (uint32_t r = 0; r < rw; r++)
        y[r] =
            janas_gelu_erf_det(janas_dot_f32(w + (size_t)r * rw, x, rw) + b[r]);
}

struct route_job {
    struct janas_llm_model *m;
    const struct zaya_layer *Z;
    uint32_t n;
    int32_t *expert; /* a token's expert, -1: none */
    float *weight;
};

/* The router's state of the block: the normalized input brought down to
   its width - number i of token j an item - plus the state the layer
   before left times a vector. The tokens' numbers go to the threads one by
   one: a single token's 256 products of 2048 were one thread's, 4.8 ms of
   a pass of 28 (30 Dec 2026). */
static void state_worker(void *arg, int tid, int n_threads)
{
    struct route_job *r = arg;
    struct janas_llm_model *m = r->m;
    const struct janas_zaya *z = m->zaya;
    const struct zaya_layer *Z = r->Z;
    uint32_t rw = z->rw, dm = m->d_model;
    for (uint32_t it = (uint32_t)tid; it < r->n * rw;
         it += (uint32_t)n_threads) {
        uint32_t j = it / rw, i = it % rw;
        float *st = z->state + (size_t)j * rw;
        float v = janas_dot_f32(Z->r_in + (size_t)i * dm,
                                m->xn + (size_t)j * dm, dm) +
                  Z->r_in_b[i];
        if (Z->r_eda)
            v += st[i] * Z->r_eda[i];
        st[i] = v; /* the next layer's: before the norm */
    }
}

/* Token j's expert from its state: the norm, the two layers, the scores. */
static void route_token(const struct route_job *r, uint32_t j)
{
    struct janas_llm_model *m = r->m;
    const struct janas_zaya *z = m->zaya;
    const struct zaya_layer *Z = r->Z;
    uint32_t rw = z->rw, ne = m->n_expert;
    const float *st = z->state + (size_t)j * rw;
    float a[4096], b[4096], sc[4097];
    rms_norm(a, st, Z->r_norm, rw, m->eps);
    dense_gelu(Z->fc1, Z->fc1_b, a, b, rw);
    dense_gelu(Z->fc2, Z->fc2_b, b, a, rw);
    float mx = -INFINITY, sum = 0.0f;
    for (uint32_t e = 0; e <= ne; e++) {
        sc[e] = janas_dot_f32(Z->r_out + (size_t)e * rw, a, rw);
        if (sc[e] > mx)
            mx = sc[e];
    }
    for (uint32_t e = 0; e <= ne; e++) {
        sc[e] = janas_exp_det(sc[e] - mx); /* not the library's */
        sum += sc[e];
    }
    uint32_t best = 0;
    float bv = -INFINITY;
    for (uint32_t e = 0; e < ne; e++) {
        float v = sc[e] / sum + Z->r_bias[e];
        if (v > bv) {
            bv = v;
            best = e;
        }
    }
    float skip = sc[ne] / sum + Z->r_bias[ne];
    /* none: said as -1 - best, the best kept for an observer */
    r->expert[j] = skip > bv ? -1 - (int32_t)best : (int32_t)best;
    r->weight[j] = sc[best] / sum;
}

static void route_worker(void *arg, int tid, int n_threads)
{
    struct route_job *r = arg;
    for (uint32_t j = (uint32_t)tid; j < r->n; j += (uint32_t)n_threads)
        route_token(r, j);
}

uint32_t janas_m_zaya_route(struct janas_llm_model *m, const struct layer *ly,
                            uint32_t l, uint32_t n, int observed)
{
    int32_t expert[JANAS_ZAYA_MAX_ROWS];
    float weight[JANAS_ZAYA_MAX_ROWS];
    int32_t *ex = n <= JANAS_ZAYA_MAX_ROWS ? expert : malloc(n * sizeof(*ex));
    float *wt = n <= JANAS_ZAYA_MAX_ROWS ? weight : malloc(n * sizeof(*wt));
    if (!ex || !wt) { /* no memory: no experts, said by the count */
        if (ex != expert)
            free(ex);
        if (wt != weight)
            free(wt);
        return UINT32_MAX;
    }
    struct route_job r = {
        .m = m, .Z = ly->zyl, .n = n, .expert = ex, .weight = wt};
    janas_pool_run(m->compute, state_worker, &r);
    if (n < 2)
        route_token(&r, 0);
    else
        janas_pool_run(m->compute, route_worker, &r);
    if (m->trace) /* the last token's, as the layers' rows */
        fprintf(stderr, "  route-%-3u expert %d weight %.4f%s\n", l,
                ex[n - 1] < 0 ? -1 - ex[n - 1] : ex[n - 1], wt[n - 1],
                ex[n - 1] < 0 ? " (none taken)" : "");
    if (observed && m->route_fn) { /* every token's best, taken or not:
                                      the text's rows, not the mask rows */
        uint32_t shown = n - m->zaya->n_mask;
        for (uint32_t j = 0; j < shown; j++)
            m->pair_exp[j] = (uint32_t)(ex[j] < 0 ? -1 - ex[j] : ex[j]);
        m->route_fn(m->route_ctx, l, shown, 1, m->pair_exp);
    }
    /* the pairs of the tokens that take an expert, token after token */
    uint32_t np = 0;
    for (uint32_t j = 0; j < n; j++) {
        if (ex[j] < 0)
            continue;
        m->pair_tok[np] = j;
        m->pair_exp[np] = (uint32_t)ex[j];
        m->pair_w[np] = wt[j];
        np++;
    }
    if (ex != expert)
        free(ex);
    if (wt != weight)
        free(wt);
    return np;
}

int janas_m_zaya_layers(struct janas_llm_model *m, uint32_t n, uint32_t pos0)
{
    struct janas_zaya *z = m->zaya;
    uint32_t dm = m->d_model, l;
    /* the layers on the NPU, where the pass has it (model_npu_zaya.c): a
       pass without mask rows that nobody watches layer by layer */
    if (!z->n_mask && !m->trace && !m->n_obs &&
        janas_m_npu_zaya(m, n, pos0) == 0)
        return 0;
    /* with the mask rows after the pass's own (janas_m_zaya_canvas) */
    uint32_t na = n + z->n_mask;
    for (l = 0; l < m->n_layer; l++) {
        const struct layer *ly = &m->layers[l];
        const struct zaya_layer *Z = ly->zyl;
        z->layer = l;
        janas_m_norm_quant(m, f32(m, ly->attn_norm), 0, na);
        trace_row(m, "attn_norm", m->xn + (size_t)(n - 1) * dm, dm);
        janas_m_attn_layer(m, ly, n, pos0);
        janas_m_norm_quant(m, f32(m, ly->ffn_norm), 0, na);
        trace_row(m, "ffn_norm", m->xn + (size_t)(n - 1) * dm, dm);
        if (janas_m_moe_block(m, ly, m->cache, &m->j.layers[l], l, na,
                              MOE_ROUTED) != 0) {
            z->n_mask = 0;
            return -1;
        }
        trace_row(m, "ffn_moe_out", z->acc + (size_t)(n - 1) * dm, dm);
        residual(m, z->acc, Z->f_out, Z->f_res, Z->f_bias, na);
        if (m->trace) {
            const float *v = m->x + (size_t)(n - 1) * dm;
            double nn = 0;
            for (uint32_t i = 0; i < dm; i++)
                nn += (double)v[i] * v[i];
            fprintf(stderr, "l_out-%-3u norm %10.4f  %9.4f %9.4f %9.4f %9.4f\n",
                    l, sqrt(nn), v[0], v[1], v[2], v[3]);
        }
        if (m->n_obs && janas_m_obs_layer_out(m, l, m->x, n, dm))
            break; /* an observer stops the forward here */
    }
    /* the mask rows' final states, for the drafts; the rows gone for
       what follows the layers */
    if (z->n_mask && l == m->n_layer)
        janas_m_zaya_draft_keep(m, m->x + (size_t)n * dm, z->anchor);
    z->n_mask = 0;
    return 0;
}
