/* SPDX-License-Identifier: GPL-3.0-or-later
   Copyright (C) 2026 Maurizio Cammalleri */
/*
 * model_dflash.c - a DFlash-2 drafter: a small model of the main one's
 * width that proposes a block of tokens in one pass (Muse-Glimmer's
 * "dflash-" file, architecture "dflash" with a selector), behind the MTP
 * block's calls (janas_llm_mtp_forward and _draft): generate.c drafts with
 * it as it does with a block.
 *
 * What it reads of the main model. The main model's pass keeps the inputs
 * of some of its layers, every token's (janas_m_dflash_keep, from
 * std_layer), and at its end fuses them, fc: taps x d -> d, then a norm,
 * into the rows janas_llm_model_hidden gives (janas_m_dflash_fc). A row is
 * the context at its position: each of the drafter's layers makes a key and
 * a value of it (its k and v matrices, the key normalized and turned), kept
 * in the drafter's own caches (inject).
 *
 * A draft. After the last token of the text, at position p, the drafter
 * runs one block: that token and block - 1 mask tokens, at p .. p + block
 * - 1, embedded with the main model's table. Each layer:
 *
 *   h  = conv_in(norm(x))            (a short convolution along the block)
 *   x += conv_out(attention(q, k, v of h))
 *   h  = conv_in(norm(x))
 *   x += conv_out(mlp(h))            (SwiGLU)
 *
 * The attention is not causal inside the block - every row sees the whole
 * block - and reads the context's keys and values before it, within the
 * sliding window. The convolutions' weights are a base plus what a
 * projection of the row gives, a group of channels at a time, one set for
 * the way in and one for the way out.
 *
 * The selector. The main model's head on the block's final rows gives each
 * masked position its top_k candidates. The token for position i is then
 * chosen among them knowing the one chosen before it:
 *
 *   score_k = next[candidate_k] . (prev[token before] * gate_i) + logit_k
 *
 * gate_i a projection of the row to the selector's rank. The draft is the
 * walk from the first masked position to the last, each step's probability
 * the softmax of its scores.
 *
 * As the EAGLE-3 head, it needs the CPU's layer loop: a prompt read layer
 * by layer, the NPU's layers and a pass done whole on a GPU are left to the
 * other paths while one is loaded.
 */
#define _GNU_SOURCE
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "common/aligned.h"
#include "attention.h"
#include "bf16.h"
#include "dflash_parts.h"
#include "jmath.h"
#include "kv_format.h"
#include "matvec.h"
#include "quant.h"
#include "vmath.h"

#include "model_impl.h"

#define DFL_MAX_LAYERS 16
#define DFL_MAX_TAPS 16
#define DFL_MAX_BLOCK 32
#define DFL_MAX_TOPK 64
#define DFL_MAX_RANK 1024
#define DFL_BF16 30     /* ggml's type number */
#define DFL_MAX_TRIES 8 /* thread counts a block is timed on */

struct dfl_layer {
    const struct janas_jns_tensor *attn_norm, *wq, *wk, *wv, *wo, *q_norm,
        *k_norm, *ffn_norm;
    /* the convolutions around the attention (a) and the feed-forward (f):
       base weights, d x kernel x 2, and the projection of a row to its own,
       d -> 2 x kernel x groups */
    const struct janas_jns_tensor *a_base, *a_proj, *f_base, *f_proj;
    const uint8_t *ffn[3]; /* gate, up, down: in the slot as read */
    struct janas_jns_matrix mx[3];
    /* the layer's keys and values, n_kv x cap rows, and their scales */
    int8_t *kc, *vc;
    float *ks, *vs;
};

struct janas_dflash {
    struct janas_jns j;
    int open;
    uint8_t *res, *slots;
    uint32_t n_layer, n_head, n_kv, hd, ff;
    uint32_t block, top_k, rank, kernel, group, n_group, proj;
    struct janas_dfl_conv_shape cv_shape; /* the same, for the convolutions */
    uint32_t window, cap; /* the caches' positions; ring: a ring of them */
    int ring;
    uint32_t n_tap, tap[DFL_MAX_TAPS]; /* the main model's layers read */
    int32_t mask;                      /* the mask token */
    float eps, rope_base;
    const struct janas_jns_tensor *fc, *enc_norm, *out_norm, *sel_hidden,
        *sel_prev, *sel_next;
    struct dfl_layer L[DFL_MAX_LAYERS];
    struct janas_attn *attn;
    /* the main model's pass: blk rows of n_tap x d, the layers' inputs */
    float *feat;
    /* an injection's rows (blk) and a block's (block): a product's input
       in Q8_K (the widest one's), keys and values */
    struct janas_block_q8k *inq;
    float *kk, *vv;
    /* a block's scratch */
    float *x, *xn, *cv, *dyn, *q, *att, *y, *g, *u, *e, *logits, *gate;
    float *cs, *sn; /* RoPE tables: rows x hd / 2 */
    /* the draft made by the last block: tokens and each one's probability
       given those before it; next: the one a chained call gives */
    int32_t draft[DFL_MAX_BLOCK];
    float conf[DFL_MAX_BLOCK];
    /* a drawn draft's candidates and their probabilities (prop_n 0: it
       was the likeliest, not drawn) */
    int32_t prop_id[DFL_MAX_BLOCK][DFL_MAX_TOPK];
    float prop_p[DFL_MAX_BLOCK][DFL_MAX_TOPK];
    uint32_t prop_n[DFL_MAX_BLOCK];
    uint32_t n_draft, next;
    /* the threads a block runs on, measured on the first blocks: the
       tuner's candidates of the CPU alone, one for each thread count
       (try_cand), each one's best time (try_s) over try_n rounds; chosen:
       the fastest once all are timed, -1 before */
    int try_cand[DFL_MAX_TRIES], n_try, chosen;
    double try_s[DFL_MAX_TRIES];
    uint32_t try_n;
};

static const void *ddata(const struct janas_dflash *f,
                         const struct janas_jns_tensor *t)
{
    return f->res + (t->offset - f->j.h.resident_offset);
}

static int dmeta_u32(const struct janas_dflash *f, const char *suffix,
                     uint32_t *v)
{
    char key[128];
    snprintf(key, sizeof(key), "dflash.%s", suffix);
    return janas_jns_meta_u32(&f->j, key, v);
}

static int dmeta_f32(const struct janas_dflash *f, const char *suffix, float *v)
{
    char key[128];
    snprintf(key, sizeof(key), "dflash.%s", suffix);
    return janas_jns_meta_f32(&f->j, key, v);
}

/* A tensor of the drafter's file of the expected shape (d1 0: any). kind:
   'f' f32, 'm' a matrix the products below take (a quantized type or
   bf16). */
static const struct janas_jns_tensor *dneed(const struct janas_dflash *f,
                                            const char *name, char kind,
                                            uint64_t d0, uint64_t d1)
{
    const struct janas_jns_tensor *t = janas_jns_tensor(&f->j, name);
    if (!t || t->dims[0] != d0 || (d1 && t->dims[1] != d1))
        return NULL;
    int quant = t->type != 0 && t->type != 1 && t->type != DFL_BF16 &&
                janas_qtype_block_size((int)t->type) != 0;
    if (kind == 'f' ? t->type != 0
                    : !(t->type == DFL_BF16 || (quant && d0 % JANAS_QK == 0)))
        return NULL;
    return t;
}

int janas_m_dflash_is(const char *path)
{
    struct janas_jns j;
    char err[256];
    if (janas_jns_open(path, &j, err, sizeof(err)) != 0)
        return 0;
    int is = strncmp(j.h.arch, "dflash", sizeof(j.h.arch)) == 0;
    janas_jns_close(&j);
    return is;
}

void janas_m_dflash_free(struct janas_llm_model *m)
{
    struct janas_dflash *f = m->dfl;
    if (!f)
        return;
    if (f->open)
        janas_jns_close(&f->j);
    janas_attn_destroy(f->attn);
    janas_aligned_free(f->res);
    janas_aligned_free(f->slots);
    for (uint32_t l = 0; l < DFL_MAX_LAYERS; l++) {
        free(f->L[l].kc);
        free(f->L[l].vc);
        free(f->L[l].ks);
        free(f->L[l].vs);
    }
    void *bufs[] = {f->feat, f->inq, f->kk, f->vv,  f->x,    f->xn,
                    f->cv,   f->dyn, f->q,  f->att, f->y,    f->g,
                    f->u,    f->e,   f->cs, f->sn,  f->gate, f->logits};
    for (size_t i = 0; i < sizeof(bufs) / sizeof(bufs[0]); i++)
        free(bufs[i]);
    free(f);
    m->dfl = NULL;
}

uint32_t janas_m_dflash_drafts(const struct janas_llm_model *m)
{
    return m->dfl->block - 1;
}

static int fail(char *err, size_t err_len, const char *path, const char *why)
{
    snprintf(err, err_len, "drafter %s: %s", path, why);
    return -1;
}

/* The drafter's numbers from its file's metadata, checked against the main
   model's: 0, or -1. */
static int load_params(struct janas_llm_model *m, struct janas_dflash *f)
{
    const struct janas_jns_header *h = &f->j.h;
    uint32_t kl = 0;
    uint64_t nt = 0, np = 0;
    const int32_t *taps = NULL;
    const uint8_t *pat = NULL;
    f->n_layer = h->n_layer;
    if (h->d_model != m->d_model || f->n_layer == 0 ||
        f->n_layer > DFL_MAX_LAYERS ||
        dmeta_u32(f, "attention.head_count", &f->n_head) ||
        dmeta_u32(f, "attention.head_count_kv", &f->n_kv) ||
        dmeta_u32(f, "attention.key_length", &kl) ||
        dmeta_f32(f, "attention.layer_norm_rms_epsilon", &f->eps) ||
        dmeta_f32(f, "rope.freq_base", &f->rope_base) ||
        dmeta_u32(f, "block_size", &f->block) ||
        dmeta_u32(f, "conv_kernel_size", &f->kernel) ||
        dmeta_u32(f, "conv_group_size", &f->group) ||
        dmeta_u32(f, "selector_rank", &f->rank) ||
        dmeta_u32(f, "selector_top_k", &f->top_k) ||
        janas_jns_meta_ints(&f->j, "dflash.target_layers", &nt, &taps) ||
        janas_jns_meta_u32(&f->j, "tokenizer.ggml.mask_token_id",
                           (uint32_t *)&f->mask))
        return -1;
    f->hd = kl;
    if (f->n_head == 0 || f->n_kv == 0 || f->n_head % f->n_kv || kl == 0 ||
        kl % 16 || kl > 512 || (f->n_head * kl) % JANAS_QK || f->block < 2 ||
        f->block > DFL_MAX_BLOCK || f->block > JANAS_ATTN_MAX_BLOCK ||
        f->block > m->blk || f->kernel == 0 || f->kernel > f->block ||
        f->group == 0 || m->d_model % f->group || f->rank == 0 ||
        f->rank > DFL_MAX_RANK || f->top_k == 0 || f->top_k > DFL_MAX_TOPK ||
        f->top_k > m->n_vocab || nt == 0 || nt > DFL_MAX_TAPS || f->mask < 0 ||
        (uint32_t)f->mask >= m->n_vocab)
        return -1;
    f->n_group = m->d_model / f->group;
    f->proj = 2 * f->kernel * f->n_group;
    f->cv_shape = (struct janas_dfl_conv_shape){
        .width = m->d_model, .kernel = f->kernel, .group = f->group};
    f->n_tap = (uint32_t)nt;
    for (uint32_t i = 0; i < f->n_tap; i++) {
        int32_t t;
        memcpy(&t, taps + i, sizeof t);
        if (t < 0 || (uint32_t)t >= m->n_layer)
            return -1;
        f->tap[i] = (uint32_t)t;
    }
    /* its window: every layer's, or none */
    f->window = 0;
    if (dmeta_u32(f, "attention.sliding_window", &f->window) == 0 &&
        f->window) {
        if (janas_jns_meta_bytes(
                &f->j, "dflash.attention.sliding_window_pattern", &np, &pat) ||
            np < f->n_layer)
            return -1;
        for (uint32_t l = 0; l < f->n_layer; l++)
            if (!pat[l])
                return -1; /* a mix of windows and none: not met yet */
    }
    return 0;
}

/* The file's resident tensors and each layer's feed-forward into memory. */
static int load_weights(struct janas_dflash *f)
{
    const struct janas_jns_header *h = &f->j.h;
    uint64_t sb = 0;
    for (uint32_t l = 0; l < f->n_layer; l++)
        if (f->j.layers[l].slot_bytes > sb)
            sb = f->j.layers[l].slot_bytes;
    f->res = janas_aligned_alloc(4096, h->resident_bytes);
    f->slots = janas_aligned_alloc(4096, sb * f->n_layer);
    if (!f->res || !f->slots)
        return -1;
    if (janas_jns_pread(&f->j, f->res, (size_t)h->resident_bytes,
                        h->resident_offset) != 0)
        return -2;
    for (uint32_t l = 0; l < f->n_layer; l++) {
        uint8_t *dst = f->slots + (size_t)l * sb;
        if (janas_jns_pread(&f->j, dst, (size_t)f->j.layers[l].slot_bytes,
                            janas_jns_expert_offset(&f->j, l, 0)) != 0)
            return -2;
        for (int p = 0; p < 3; p++) {
            f->L[l].mx[p] = f->j.layers[l].m[p];
            f->L[l].ffn[p] = dst + f->L[l].mx[p].offset;
        }
    }
    return 0;
}

/* The tensors by name, each of its shape: 0, or -1. */
static int load_tensors(struct janas_llm_model *m, struct janas_dflash *f)
{
    uint32_t dm = m->d_model, qd = f->n_head * f->hd, kvd = f->n_kv * f->hd;
    if (!(f->fc = dneed(f, "fc.weight", 'm', (uint64_t)f->n_tap * dm, dm)) ||
        !(f->enc_norm = dneed(f, "enc.output_norm.weight", 'f', dm, 0)) ||
        !(f->out_norm = dneed(f, "output_norm.weight", 'f', dm, 0)) ||
        !(f->sel_hidden =
              dneed(f, "selector_hidden.weight", 'm', dm, f->rank)) ||
        !(f->sel_prev =
              janas_jns_tensor(&f->j, "selector_predecessor.weight")) ||
        !(f->sel_next = janas_jns_tensor(&f->j, "selector_successor.weight")))
        return -1;
    const struct janas_jns_tensor *sel[2] = {f->sel_prev, f->sel_next};
    for (int i = 0; i < 2; i++)
        if (sel[i]->dims[0] != f->rank || sel[i]->dims[1] != m->n_vocab ||
            (sel[i]->type != DFL_BF16 && sel[i]->type != 0))
            return -1;
    f->ff = f->j.layers[0].m[JANAS_JNS_GATE].rows;
    if (f->ff == 0 || f->ff % JANAS_QK)
        return -1;
    for (uint32_t l = 0; l < f->n_layer; l++) {
        struct dfl_layer *L = &f->L[l];
        char name[64];
#define T(field, suffix, kind, d0, d1)                                         \
    snprintf(name, sizeof(name), "blk.%u." suffix, l);                         \
    if (!(L->field = dneed(f, name, kind, d0, d1)))                            \
        return -1;
        T(attn_norm, "attn_norm.weight", 'f', dm, 0)
        T(wq, "attn_q.weight", 'm', dm, qd)
        T(wk, "attn_k.weight", 'm', dm, kvd)
        T(wv, "attn_v.weight", 'm', dm, kvd)
        T(wo, "attn_output.weight", 'm', qd, dm)
        T(q_norm, "attn_q_norm.weight", 'f', f->hd, 0)
        T(k_norm, "attn_k_norm.weight", 'f', f->hd, 0)
        T(ffn_norm, "ffn_norm.weight", 'f', dm, 0)
        T(a_base, "attn_conv_base", 'f', dm, f->kernel)
        T(a_proj, "attn_conv_proj.weight", 'm', dm, f->proj)
        T(f_base, "ffn_conv_base", 'f', dm, f->kernel)
        T(f_proj, "ffn_conv_proj.weight", 'm', dm, f->proj)
#undef T
        if (L->mx[JANAS_JNS_GATE].rows != f->ff ||
            L->mx[JANAS_JNS_GATE].cols != dm ||
            L->mx[JANAS_JNS_UP].rows != f->ff ||
            L->mx[JANAS_JNS_DOWN].rows != dm ||
            L->mx[JANAS_JNS_DOWN].cols != f->ff)
            return -1;
    }
    return 0;
}

/* The caches (eight-bit rows) and the scratch: 0, or -1. */
static int load_buffers(struct janas_llm_model *m, struct janas_dflash *f,
                        int attn_scores)
{
    size_t B = m->blk, dm = m->d_model, R = f->block;
    size_t qd = (size_t)f->n_head * f->hd, kvd = (size_t)f->n_kv * f->hd;
    uint32_t most = (uint32_t)(B > R ? B : R);
    f->cap = f->window ? janas_attn_ring_positions(f->window, most) : 0;
    f->ring = f->cap && f->cap < m->n_ctx;
    if (!f->ring)
        f->cap = m->n_ctx;
    f->attn = janas_attn_create(f->n_head, f->n_kv, f->hd, f->cap,
                                janas_pool_size(m->compute), attn_scores);
    if (!f->attn)
        return -1;
    janas_attn_set_ring(f->attn, f->ring);
    if (f->window)
        janas_attn_set_window(f->attn, f->window);
    size_t rows = (size_t)f->n_kv * f->cap;
    for (uint32_t l = 0; l < f->n_layer; l++) {
        struct dfl_layer *L = &f->L[l];
        L->kc = calloc(rows, janas_kv_row_bytes(JANAS_KVT_I8, f->hd));
        L->vc = calloc(rows, janas_kv_row_bytes(JANAS_KVT_I8, f->hd));
        L->ks = calloc(rows, sizeof(float));
        L->vs = calloc(rows, sizeof(float));
        if (!L->kc || !L->vc || !L->ks || !L->vs)
            return -1;
    }
    /* the widest product's input: the layers' inputs side by side, or the
       feed-forward's width */
    size_t taps = (size_t)f->n_tap * dm, widest = taps > f->ff ? taps : f->ff;
    f->feat = malloc(B * taps * sizeof(float));
    f->inq = malloc(most * widest / JANAS_QK * sizeof(*f->inq));
    f->kk = malloc(most * kvd * sizeof(float));
    f->vv = malloc(most * kvd * sizeof(float));
    f->x = malloc(R * dm * sizeof(float));
    f->xn = malloc(R * dm * sizeof(float));
    f->cv = malloc(R * dm * sizeof(float));
    f->y = malloc(R * dm * sizeof(float));
    f->e = malloc(R * dm * sizeof(float));
    f->dyn = malloc(R * f->proj * sizeof(float));
    f->q = malloc(R * qd * sizeof(float));
    f->att = malloc(R * qd * sizeof(float));
    f->g = malloc(R * f->ff * sizeof(float));
    f->u = malloc(R * f->ff * sizeof(float));
    f->gate = malloc(R * f->rank * sizeof(float));
    f->logits = malloc(R * (size_t)m->n_vocab * sizeof(float));
    f->cs = malloc(most * f->hd / 2 * sizeof(float));
    f->sn = malloc(most * f->hd / 2 * sizeof(float));
    if (!m->hid)
        m->hid = malloc(B * dm * sizeof(float));
    if (!m->mtp_hid)
        m->mtp_hid = calloc(B * dm, sizeof(float));
    return f->feat && f->inq && f->kk && f->vv && f->x && f->xn && f->cv &&
                   f->y && f->e && f->dyn && f->q && f->att && f->g && f->u &&
                   f->gate && f->logits && f->cs && f->sn && m->hid &&
                   m->mtp_hid
               ? 0
               : -1;
}

int janas_m_dflash_load(struct janas_llm_model *m, const char *path,
                        int attn_scores, char *err, size_t err_len)
{
    struct janas_dflash *f = calloc(1, sizeof(*f));
    if (!f)
        return fail(err, err_len, path, "out of memory");
    m->dfl = f;
    char why[256];
    if (janas_jns_open(path, &f->j, why, sizeof(why)) != 0)
        return fail(err, err_len, path, why);
    f->open = 1;
    if (load_params(m, f) != 0)
        return fail(err, err_len, path, "not a drafter of this model");
    int rc = load_weights(f);
    if (rc != 0)
        return fail(err, err_len, path,
                    rc == -1 ? "out of memory" : "cannot read it");
    if (load_tensors(m, f) != 0)
        return fail(err, err_len, path, "tensors missing or unexpected");
    if (load_buffers(m, f, attn_scores) != 0)
        return fail(err, err_len, path, "out of memory");
    f->chosen = -1; /* its threads: once the tuner has its candidates */
    return 0;
}

/* ---- products ---- */

struct bf_job {
    const uint16_t *w;
    const float *x;
    float *y;
    uint32_t rows, cols, n;
};

/* y[j][r] = W[r] . x[j] for bf16 weights, the rows dealt to the threads;
   four of x at a time where there are four, a row read once for them */
static void bf_worker(void *arg, int tid, int n_threads)
{
    const struct bf_job *b = arg;
    for (uint32_t r = (uint32_t)tid; r < b->rows; r += (uint32_t)n_threads) {
        const uint16_t *w = b->w + (size_t)r * b->cols;
        uint32_t j = 0;
        for (; j + 4 <= b->n; j += 4) {
            const float *x4[4];
            float y4[4];
            for (int k = 0; k < 4; k++)
                x4[k] = b->x + (size_t)(j + (uint32_t)k) * b->cols;
            janas_bf16_dot4(w, x4, b->cols, y4);
            for (int k = 0; k < 4; k++)
                b->y[(size_t)(j + (uint32_t)k) * b->rows + r] = y4[k];
        }
        for (; j < b->n; j++)
            b->y[(size_t)j * b->rows + r] =
                janas_bf16_dot(w, b->x + (size_t)j * b->cols, b->cols);
    }
}

struct act_job {
    float *g;
    const float *u;
    size_t count;
};

/* g = silu(g) x u, the numbers dealt to the threads in runs */
static void act_worker(void *arg, int tid, int n_threads)
{
    const struct act_job *a = arg;
    size_t per = (a->count + (size_t)n_threads - 1) / (size_t)n_threads;
    size_t i0 = (size_t)tid * per,
           i1 = i0 + per < a->count ? i0 + per : a->count;
    for (size_t i = i0; i < i1; i++)
        a->g[i] = janas_silu_mul_det(a->g[i], a->u[i]);
}

/* y = W x for n rows of x (cols floats each) into n rows of y: a quantized
   matrix through Q8_K inputs, as the main model's products; a bf16 one on
   the floats. */
static void product(struct janas_llm_model *m, int type, const void *w,
                    const float *x, uint32_t rows, uint32_t cols, uint32_t n,
                    float *y)
{
    struct janas_dflash *f = m->dfl;
    if (type == DFL_BF16) {
        struct bf_job b = {
            .w = w, .x = x, .y = y, .rows = rows, .cols = cols, .n = n};
        janas_pool_run(m->compute, bf_worker, &b);
        return;
    }
    struct janas_block_q8k *xq = f->inq;
    size_t nb = cols / JANAS_QK;
    for (uint32_t j = 0; j < n; j++)
        janas_q8k_quantize(x + (size_t)j * cols, xq + j * nb, cols);
    struct janas_matvec_task t = {.type = type,
                                  .w = w,
                                  .x = xq,
                                  .y = y,
                                  .rows = rows,
                                  .cols = cols,
                                  .n_vec = n};
    janas_gpu_matvec_group(NULL, m->compute, &t, 1);
}

/* a resident tensor's product: W of dims[0] inputs and dims[1] outputs */
static void product_t(struct janas_llm_model *m,
                      const struct janas_jns_tensor *t, const float *x,
                      uint32_t n, float *y)
{
    product(m, (int)t->type, ddata(m->dfl, t), x, (uint32_t)t->dims[1],
            (uint32_t)t->dims[0], n, y);
}

/* ---- the main model's side ---- */

void janas_m_dflash_keep(struct janas_llm_model *m, uint32_t l, uint32_t n)
{
    struct janas_dflash *f = m->dfl;
    uint32_t dm = m->d_model;
    for (uint32_t k = 0; k < f->n_tap; k++)
        if (f->tap[k] == l)
            for (uint32_t j = 0; j < n; j++)
                memcpy(f->feat + ((size_t)j * f->n_tap + k) * dm,
                       m->x + (size_t)j * dm, dm * sizeof(float));
}

void janas_m_dflash_fc(struct janas_llm_model *m, uint32_t n)
{
    struct janas_dflash *f = m->dfl;
    uint32_t dm = m->d_model;
    product_t(m, f->fc, f->feat, n, m->hid);
    for (uint32_t j = 0; j < n; j++) {
        float *g = m->hid + (size_t)j * dm;
        rms_norm(g, g, ddata(f, f->enc_norm), dm, f->eps);
    }
}

/* ---- keys and values ---- */

/* RoPE angles of n positions from pos0, hd / 2 a row */
static void rope_rows(struct janas_dflash *f, uint32_t pos0, uint32_t n)
{
    uint32_t half = f->hd / 2;
    for (uint32_t j = 0; j < n; j++)
        for (uint32_t i = 0; i < half; i++) {
            float theta =
                (float)(pos0 + j) *
                janas_powf(f->rope_base, -2.0f * (float)i / (float)f->hd);
            janas_sincosf(theta, &f->sn[(size_t)j * half + i],
                          &f->cs[(size_t)j * half + i]);
        }
}

/* NeoX rotation of a head, pairs (i, i + hd / 2) */
static void rope_neox(float *v, uint32_t n, const float *cs, const float *sn)
{
    uint32_t half = n / 2;
    for (uint32_t i = 0; i < half; i++) {
        float a = v[i], b = v[i + half];
        v[i] = a * cs[i] - b * sn[i];
        v[i + half] = a * sn[i] + b * cs[i];
    }
}

/* The keys (normalized, turned) and values of n rows, in kk and vv, into
   layer L's cache at positions pos0 .. pos0 + n - 1; rope_rows(pos0, n)
   done. */
static void store_kv(struct janas_dflash *f, struct dfl_layer *L, uint32_t pos0,
                     uint32_t n)
{
    uint32_t hd = f->hd, half = hd / 2;
    size_t kvd = (size_t)f->n_kv * hd;
    size_t rb = janas_kv_row_bytes(JANAS_KVT_I8, hd);
    for (uint32_t j = 0; j < n; j++) {
        uint32_t p = pos0 + j, row = f->ring ? p % f->cap : p;
        for (uint32_t h = 0; h < f->n_kv; h++) {
            float *k = f->kk + (size_t)j * kvd + (size_t)h * hd;
            const float *v = f->vv + (size_t)j * kvd + (size_t)h * hd;
            rms_norm(k, k, ddata(f, L->k_norm), hd, f->eps);
            rope_neox(k, hd, f->cs + (size_t)j * half,
                      f->sn + (size_t)j * half);
            size_t at = (size_t)h * f->cap + row;
            L->ks[at] =
                janas_kv_put(JANAS_KVT_I8, k, hd, L->kc + at * rb, NULL);
            L->vs[at] =
                janas_kv_put(JANAS_KVT_I8, v, hd, L->vc + at * rb, NULL);
        }
    }
}

/* The context rows g (n of d floats) at positions pos0 .. pos0 + n - 1
   into every layer's cache. */
static int inject(struct janas_llm_model *m, const float *g, uint32_t n,
                  uint32_t pos0)
{
    struct janas_dflash *f = m->dfl;
    if (n < 1 || n > m->blk || pos0 + n > m->n_ctx)
        return -1;
    rope_rows(f, pos0, n);
    for (uint32_t l = 0; l < f->n_layer; l++) {
        struct dfl_layer *L = &f->L[l];
        product_t(m, L->wk, g, n, f->kk);
        product_t(m, L->wv, g, n, f->vv);
        store_kv(f, L, pos0, n);
    }
    return 0;
}

int janas_m_dflash_forward(struct janas_llm_model *m, const float *hidden,
                           uint32_t n, uint32_t pos0)
{
    m->dfl->n_draft = m->dfl->next = 0; /* the draft was for the old text */
    return inject(m, hidden, n, pos0);
}

/* ---- a block ---- */

/* x += y over n rows of d floats */
static void add_rows(float *x, const float *y, size_t count)
{
    for (size_t i = 0; i < count; i++)
        x[i] += y[i];
}

/* The attention sublayer of layer L on the block's rows in x (n of them,
   at pos0): x += conv_out(attention(conv_in(norm(x)))). */
static void block_attention(struct janas_llm_model *m, struct dfl_layer *L,
                            uint32_t n, uint32_t pos0)
{
    struct janas_dflash *f = m->dfl;
    uint32_t dm = m->d_model, hd = f->hd, half = hd / 2;
    size_t qd = (size_t)f->n_head * hd;
    for (uint32_t j = 0; j < n; j++)
        rms_norm(f->xn + (size_t)j * dm, f->x + (size_t)j * dm,
                 ddata(f, L->attn_norm), dm, f->eps);
    product_t(m, L->a_proj, f->xn, n, f->dyn);
    janas_dfl_conv(&f->cv_shape, f->xn, f->dyn, ddata(f, L->a_base), 0, n,
                   f->cv);
    product_t(m, L->wq, f->cv, n, f->q);
    product_t(m, L->wk, f->cv, n, f->kk);
    product_t(m, L->wv, f->cv, n, f->vv);
    for (uint32_t j = 0; j < n; j++)
        for (uint32_t h = 0; h < f->n_head; h++) {
            float *q = f->q + (size_t)j * qd + (size_t)h * hd;
            rms_norm(q, q, ddata(f, L->q_norm), hd, f->eps);
            rope_neox(q, hd, f->cs + (size_t)j * half,
                      f->sn + (size_t)j * half);
        }
    store_kv(f, L, pos0, n);
    /* not causal: every row sees the block to its end */
    uint32_t last[DFL_MAX_BLOCK];
    for (uint32_t j = 0; j < n; j++)
        last[j] = pos0 + n - 1;
    janas_attn_set_last(f->attn, last);
    janas_attn_run(f->attn, m->compute, f->q, L->kc, L->ks, L->vc, L->vs, n,
                   pos0, f->att);
    product_t(m, L->wo, f->att, n, f->y);
    janas_dfl_conv(&f->cv_shape, f->y, f->dyn, ddata(f, L->a_base), 1, n,
                   f->cv);
    add_rows(f->x, f->cv, (size_t)n * dm);
}

/* The feed-forward sublayer: x += conv_out(mlp(conv_in(norm(x)))). */
static void block_ffn(struct janas_llm_model *m, const struct dfl_layer *L,
                      uint32_t n)
{
    struct janas_dflash *f = m->dfl;
    uint32_t dm = m->d_model;
    for (uint32_t j = 0; j < n; j++)
        rms_norm(f->xn + (size_t)j * dm, f->x + (size_t)j * dm,
                 ddata(f, L->ffn_norm), dm, f->eps);
    product_t(m, L->f_proj, f->xn, n, f->dyn);
    janas_dfl_conv(&f->cv_shape, f->xn, f->dyn, ddata(f, L->f_base), 0, n,
                   f->cv);
    product(m, (int)L->mx[JANAS_JNS_GATE].type, L->ffn[JANAS_JNS_GATE], f->cv,
            f->ff, dm, n, f->g);
    product(m, (int)L->mx[JANAS_JNS_UP].type, L->ffn[JANAS_JNS_UP], f->cv,
            f->ff, dm, n, f->u);
    struct act_job act = {.g = f->g, .u = f->u, .count = (size_t)n * f->ff};
    janas_pool_run(m->compute, act_worker, &act);
    product(m, (int)L->mx[JANAS_JNS_DOWN].type, L->ffn[JANAS_JNS_DOWN], f->g,
            dm, f->ff, n, f->y);
    janas_dfl_conv(&f->cv_shape, f->y, f->dyn, ddata(f, L->f_base), 1, n,
                   f->cv);
    add_rows(f->x, f->cv, (size_t)n * dm);
}

/* The block after token anchor, which stands at pos0: its final rows,
   normalized, in e. */
static void block_run(struct janas_llm_model *m, int32_t anchor, uint32_t pos0)
{
    struct janas_dflash *f = m->dfl;
    uint32_t dm = m->d_model, n = f->block;
    for (uint32_t j = 0; j < n; j++)
        janas_m_embed_raw(m, j ? f->mask : anchor, f->x + (size_t)j * dm);
    rope_rows(f, pos0, n);
    for (uint32_t l = 0; l < f->n_layer; l++) {
        block_attention(m, &f->L[l], n, pos0);
        block_ffn(m, &f->L[l], n);
    }
    for (uint32_t j = 0; j < n; j++)
        rms_norm(f->e + (size_t)j * dm, f->x + (size_t)j * dm,
                 ddata(f, f->out_norm), dm, f->eps);
}

/* ---- the selector ---- */

/* row t of a selector table (rank floats): bf16, or f32 */
static void sel_row(const struct janas_dflash *f,
                    const struct janas_jns_tensor *t, uint32_t token,
                    float *out)
{
    size_t at = (size_t)token * f->rank;
    if (t->type == 0) {
        memcpy(out, (const float *)ddata(f, t) + at, f->rank * sizeof(float));
        return;
    }
    const uint16_t *w = (const uint16_t *)ddata(f, t) + at;
    for (uint32_t i = 0; i < f->rank; i++)
        out[i] = janas_u2f((uint32_t)w[i] << 16);
}

/* a logit as the main model gives it: scaled, then soft-capped */
static float head_logit(const struct janas_llm_model *m, float l)
{
    l *= m->logit_scale;
    return m->softcap > 0.0f ? m->softcap * janas_tanhf(l / m->softcap) : l;
}

/*
 * The walk over the block's rows 1 .. block - 1: at each, the candidates of
 * the main model's head, scored knowing the token chosen before (the anchor
 * at first); the best is the draft, its probability the softmax's.
 */
static void select_draft(struct janas_llm_model *m, int32_t anchor)
{
    struct janas_dflash *f = m->dfl;
    uint32_t dm = m->d_model, nv = m->n_vocab, K = f->top_k, R = f->rank;
    uint32_t n = f->block - 1;
    /* the head on rows 1 .. block - 1, and each row's gate */
    size_t nb = dm / JANAS_QK;
    for (uint32_t j = 0; j < n; j++)
        janas_q8k_quantize(f->e + (size_t)(j + 1) * dm, f->inq + j * nb, dm);
    struct janas_matvec_task t = {.type = (int)m->output->type,
                                  .w = data(m, m->output),
                                  .x = f->inq,
                                  .y = f->logits,
                                  .rows = nv,
                                  .cols = dm,
                                  .n_vec = n};
    janas_gpu_matvec_group(NULL, m->compute, &t, 1);
    product_t(m, f->sel_hidden, f->e + dm, n, f->gate);
    float prev[DFL_MAX_RANK], next[DFL_MAX_RANK], score[DFL_MAX_TOPK];
    uint32_t cand[DFL_MAX_TOPK];
    int32_t before = anchor;
    uint64_t rng = m->draft_seed;
    f->n_draft = f->next = 0;
    for (uint32_t j = 0; j < n; j++) {
        const float *lg = f->logits + (size_t)j * nv;
        const float *gate = f->gate + (size_t)j * R;
        janas_dfl_top(lg, nv, K, cand);
        sel_row(f, f->sel_prev, (uint32_t)before, prev);
        for (uint32_t i = 0; i < R; i++)
            prev[i] *= gate[i];
        uint32_t best = 0;
        for (uint32_t k = 0; k < K; k++) {
            sel_row(f, f->sel_next, cand[k], next);
            float s = 0.0f;
            for (uint32_t i = 0; i < R; i++)
                s += next[i] * prev[i];
            score[k] = s + head_logit(m, lg[cand[k]]);
            if (score[k] > score[best])
                best = k;
        }
        /* a sampled reply's draft is drawn as the reply will be, so the
           sampler can take it whenever the two agree; its chance stays the
           likeliest candidate's */
        uint32_t pick = best;
        f->prop_n[j] = 0;
        if (m->draft_seed && m->draft_temp > 0) {
            pick = janas_dfl_draw(score, K, m->draft_temp, &rng, f->prop_p[j]);
            for (uint32_t k = 0; k < K; k++)
                f->prop_id[j][k] = (int32_t)cand[k];
            f->prop_n[j] = K;
        }
        f->draft[j] = before = (int32_t)cand[pick];
        f->conf[j] = janas_dfl_chance(score, K, best, m->draft_temp);
        f->n_draft = j + 1;
    }
}

/*
 * A block's threads. Its products are over a block's rows at once, bound
 * by arithmetic and not by memory as a single token's are, so the thread
 * count that is best for the model's passes of that size need not be its
 * best: Muse-Glimmer's feed-forward on 16 rows took 8.2 ms on 6 threads,
 * 4.8 on 12 and 3.7 on 20, where the model's passes of 2 to 16 tokens had
 * settled on 6 (bench_gemm, 29 Dec 2026). The candidates of the CPU alone,
 * one for each thread count the tuner knows.
 */
static void threads_init(struct janas_llm_model *m)
{
    struct janas_dflash *f = m->dfl;
    const struct janas_tuner *t = &m->tuner;
    f->n_try = 0;
    f->chosen = -1;
    for (int c = 0; c < t->n_cand && f->n_try < DFL_MAX_TRIES; c++) {
        if (t->cand[c].gpu || t->cand[c].npu || t->cand[c].alone)
            continue;
        int seen = 0;
        for (int i = 0; i < f->n_try; i++)
            seen |= t->cand[f->try_cand[i]].threads == t->cand[c].threads;
        if (!seen) {
            f->try_s[f->n_try] = 0.0;
            f->try_cand[f->n_try++] = c;
        }
    }
}

/* The candidate this block runs on: each in turn for two rounds (the
   first of a thread count may be cold), then the fastest for good. */
static int threads_pick(struct janas_dflash *f)
{
    if (f->chosen >= 0 || f->n_try == 0)
        return f->chosen;
    return f->try_cand[f->try_n % (uint32_t)f->n_try];
}

/* a block on the candidate threads_pick gave took s seconds */
static void threads_note(struct janas_dflash *f, double s)
{
    if (f->chosen >= 0 || f->n_try == 0)
        return;
    int i = (int)(f->try_n % (uint32_t)f->n_try);
    if (f->try_s[i] == 0.0 || s < f->try_s[i])
        f->try_s[i] = s;
    if (++f->try_n < 2 * (uint32_t)f->n_try)
        return;
    int best = 0;
    for (int k = 1; k < f->n_try; k++)
        if (f->try_s[k] < f->try_s[best])
            best = k;
    f->chosen = f->try_cand[best];
}

uint32_t janas_m_dflash_proposal(const struct janas_llm_model *m, uint32_t i,
                                 const int32_t **ids, const float **probs)
{
    const struct janas_dflash *f = m->dfl;
    if (i >= f->n_draft || !f->prop_n[i])
        return 0;
    *ids = f->prop_id[i];
    *probs = f->prop_p[i];
    return f->prop_n[i];
}

int janas_m_dflash_draft(struct janas_llm_model *m, const int32_t *tokens,
                         const float *hidden, uint32_t n, uint32_t pos0,
                         int32_t *token, float *conf)
{
    struct janas_dflash *f = m->dfl;
    /* a chained draft: the next of the block already made */
    if (hidden != m->hid) {
        if (n != 1 || f->next == 0 || f->next >= f->n_draft ||
            tokens[0] != f->draft[f->next - 1])
            return -1;
        *token = f->draft[f->next];
        *conf = f->conf[f->next++];
        return 0;
    }
    f->n_draft = f->next = 0;
    if (inject(m, hidden, n, pos0) != 0)
        return -1;
    /* the block: the last token at pos0 + n, the masks after it */
    uint32_t at = pos0 + n;
    int32_t anchor = tokens[n - 1];
    if (at + f->block > m->n_ctx || anchor < 0 ||
        (uint32_t)anchor >= m->n_vocab)
        return -1;
    if (f->n_try == 0 && f->chosen < 0)
        threads_init(m);
    int cand = threads_pick(f);
    if (cand >= 0)
        janas_m_apply_candidate(m, cand, f->block);
    double t0 = now();
    block_run(m, anchor, at);
    select_draft(m, anchor);
    m->phase[JANAS_PH_OUTPUT] += now() - t0;
    threads_note(f, now() - t0);
    if (f->n_draft == 0)
        return -1;
    *token = f->draft[0];
    *conf = f->conf[0];
    f->next = 1;
    return 0;
}
