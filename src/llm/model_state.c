/* SPDX-License-Identifier: GPL-3.0-or-later
   Copyright (C) 2026 Maurizio Cammalleri */
/*
 * model_state.c - what a model has computed of a sequence, copied out and
 * put back (see janas_llm_model_state_save in model.h).
 *
 * An attention layer's part is its keys and values for positions 0 .. n - 1:
 * per KV head a run of n rows, since a head's positions are contiguous in
 * the cache. The recurrent part (Gated DeltaNet) is kept in its short form,
 * the one buffer that holds the state after position n - 1, when the model
 * stands exactly there; otherwise - a draft was partly rejected, and the
 * model reaches position n by replaying the accepted tokens of its log -
 * both buffers and the log are kept as they are.
 *
 * qwen4exp adds what its n-gram embeddings read back (the conv's inputs and
 * the tokens of the positions its history reaches, out of their rings) and
 * its sparse attention's raw keys for positions 0 .. n - 1; the blocks'
 * pooled keys are made again from them.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "model_impl.h"

#include "expert_cache.h"
#include "kv_format.h"

struct janas_llm_state {
    uint32_t n;       /* positions 0 .. n - 1 */
    uint32_t n_slots; /* KV slots (attention layers, the MTP block's) */
    /* what else decided the numbers: a state computed with fewer experts,
       or fewer bits of them, is not the one this model would compute */
    uint32_t k_use;
    int exp_level;
    int8_t *k, *v;  /* per slot: its KV heads x n x its head_dim */
    float *ks, *vs; /* per slot: its KV heads x n */
    /* recurrent state: nbuf buffers (1: the state after n - 1, 2: base and
       tip as the model had them, with the log) */
    int nbuf;
    uint16_t *ssm;
    float *conv;
    float *log_mixed, *log_beta, *log_decay;
    int base;
    uint32_t base_pos, log_n;
    /* qwen4exp: the n-gram rings' last ng_n positions before n, and the
       indexer's raw keys (n_attn x n x ix_dim, f16) */
    uint32_t ng_n;
    int32_t *ng_tok;
    float *ng_hist;
    uint16_t *ix;
    size_t bytes;
    /* a checkpoint (janas_llm_model_checkpoint): of the attention layers
       only the rings, the others' rows being where they are */
    int rings_only;
};

/* qwen4exp: the bytes of a position's conv inputs, and of a slot's raw
   keys for n positions */
static size_t ng_row(const struct janas_llm_model *m)
{
    return (size_t)m->hc_n * m->d_model * sizeof(float);
}

static size_t ix_len(const struct janas_llm_model *m, size_t n)
{
    return (size_t)janas_m_ix_slots(m) * n * m->ix_dim * sizeof(uint16_t);
}

/* the positions of the n-gram history a state of n needs */
static uint32_t ng_keep(const struct janas_llm_model *m, uint32_t n)
{
    if (!m->hc_n || m->ng_layer >= m->n_layer)
        return 0;
    uint32_t hist = (m->ng_kernel - 1) * m->ng_len;
    return n < hist ? n : hist;
}

/* the n-gram history and the raw keys of a state of n, out of the model
   (out) or into it; -1 if the rings no longer hold that history */
static int copy_hc(struct janas_llm_model *m, struct janas_llm_state *st,
                   int out)
{
    struct janas_seq *sq = m->cur;
    uint32_t n = st->n, from = n - st->ng_n;
    if (st->ng_n) {
        if (out && (sq->ng_hi < n ||
                    (sq->ng_hi > m->ng_cap && from < sq->ng_hi - m->ng_cap)))
            return -1;
        for (uint32_t i = 0; i < st->ng_n; i++) {
            uint32_t r = (from + i) % m->ng_cap;
            float *h = sq->ng_hist + (size_t)r * ng_row(m) / sizeof(float);
            if (out) {
                st->ng_tok[i] = sq->ng_tok[r];
                memcpy(st->ng_hist + (size_t)i * ng_row(m) / sizeof(float), h,
                       ng_row(m));
            } else {
                sq->ng_tok[r] = st->ng_tok[i];
                memcpy(h, st->ng_hist + (size_t)i * ng_row(m) / sizeof(float),
                       ng_row(m));
            }
        }
        if (!out)
            sq->ng_hi = n;
    }
    if (st->ix) {
        size_t row = (size_t)n * m->ix_dim;
        for (uint32_t sl = 0; sl < janas_m_ix_slots(m); sl++) {
            uint16_t *c = sq->ix_raw + (size_t)sl * m->n_ctx * m->ix_dim;
            if (out)
                memcpy(st->ix + sl * row, c, row * sizeof(uint16_t));
            else
                memcpy(c, st->ix + sl * row, row * sizeof(uint16_t));
        }
        if (!out)
            janas_m_qsa_restore(m, n);
    }
    return 0;
}

static size_t ssm_len(const struct janas_llm_model *m)
{
    return (size_t)m->n_rec * m->ssm_per;
}

/* the convolutions' inputs kept: the recurrent layers', or ZAYA's two
   positions before the state's end (model_zaya.c) */
static size_t conv_len(const struct janas_llm_model *m)
{
    if (m->a->zaya)
        return janas_m_zaya_state_floats(m);
    return (size_t)m->n_rec * m->conv_ch * (m->d_conv - 1);
}

/* a model whose state is more than keys and values */
static int has_state(const struct janas_llm_model *m)
{
    return m->a->rec != 0 || m->a->zaya;
}

void janas_llm_state_free(struct janas_llm_state *st)
{
    if (!st)
        return;
    free(st->k);
    free(st->v);
    free(st->ks);
    free(st->vs);
    free(st->ssm);
    free(st->conv);
    free(st->log_mixed);
    free(st->log_beta);
    free(st->log_decay);
    free(st->ng_tok);
    free(st->ng_hist);
    free(st->ix);
    free(st);
}

uint32_t janas_llm_state_length(const struct janas_llm_state *st)
{
    return st->n;
}

size_t janas_llm_state_bytes(const struct janas_llm_state *st)
{
    return st->bytes;
}

/* The positions a slot keeps of a state of n: all, or for a ring the last
   window of them - all that the next token can see. */
static size_t slot_rows(const struct janas_llm_model *m, uint32_t sl, size_t n)
{
    return m->kv_ring[sl] && n > m->window ? m->window : n;
}

/* The bytes of keys and of values and the number of scales of n
   positions of the first n_slots slots. */
static void kv_lengths(const struct janas_llm_model *m, uint32_t n_slots,
                       int rings_only, size_t n, size_t *kb, size_t *vb,
                       size_t *rows)
{
    *kb = *vb = *rows = 0;
    for (uint32_t sl = 0; sl < n_slots; sl++) {
        if (rings_only && !m->kv_ring[sl])
            continue;
        size_t r = (size_t)m->kv_heads[sl] * slot_rows(m, sl, n);
        *rows += r;
        *kb += r * janas_kv_row_bytes(m->kt, m->kv_hd[sl]);
        *vb += r * janas_kv_row_bytes(m->vt, m->kv_hd[sl]);
    }
}

/* the KV rows of positions 0 .. n - 1, out of the cache (out) or into it */
static void copy_kv(struct janas_llm_model *m, struct janas_llm_state *st,
                    int out)
{
    size_t sb = 0, vb = 0, ss = 0;
    for (uint32_t sl = 0; sl < st->n_slots; sl++) {
        size_t n = slot_rows(m, sl, st->n), cap = m->kv_cap[sl];
        /* the bytes of a key row and of a value row */
        size_t hd = janas_kv_row_bytes(m->kt, m->kv_hd[sl]),
               vd = janas_kv_row_bytes(m->vt, m->kv_hd[sl]);
        if (m->kv_ring[sl]) {
            /* into the cache, the ring cleared first: attention reads it
               from the start of an aligned piece, past the window, with a
               weight of zero - a zero, not whatever a sequence's memory
               held before, which may not be a number (0 x NaN is NaN) */
            if (!out) {
                size_t rows = (size_t)m->kv_heads[sl] * cap;
                memset(m->cur->kcache + m->kv_off[sl], 0, rows * hd);
                memset(m->cur->vcache + m->vv_off[sl], 0, rows * vd);
                memset(m->cur->kscale + m->ks_off[sl], 0, rows * sizeof(float));
                memset(m->cur->vscale + m->ks_off[sl], 0, rows * sizeof(float));
            }
            /* the last n positions, wherever the ring has them */
            for (uint32_t h = 0; h < m->kv_heads[sl]; h++)
                for (size_t p = st->n - n; p < st->n;
                     p++, sb += hd, vb += vd, ss++) {
                    size_t r = (size_t)h * cap + p % cap;
                    size_t cb = m->kv_off[sl] + r * hd;
                    size_t cv = m->vv_off[sl] + r * vd;
                    size_t cs = m->ks_off[sl] + r;
                    if (out) {
                        memcpy(st->k + sb, m->cur->kcache + cb, hd);
                        memcpy(st->v + vb, m->cur->vcache + cv, vd);
                        st->ks[ss] = m->cur->kscale[cs];
                        st->vs[ss] = m->cur->vscale[cs];
                    } else {
                        memcpy(m->cur->kcache + cb, st->k + sb, hd);
                        memcpy(m->cur->vcache + cv, st->v + vb, vd);
                        m->cur->kscale[cs] = st->ks[ss];
                        m->cur->vscale[cs] = st->vs[ss];
                    }
                }
            continue;
        }
        if (st->rings_only)
            continue;
        for (uint32_t h = 0; h < m->kv_heads[sl];
             h++, sb += n * hd, vb += n * vd, ss += n) {
            size_t cb = m->kv_off[sl] + h * cap * hd;
            size_t cv = m->vv_off[sl] + h * cap * vd;
            size_t cs = m->ks_off[sl] + h * cap;
            if (out) {
                memcpy(st->k + sb, m->cur->kcache + cb, n * hd);
                memcpy(st->v + vb, m->cur->vcache + cv, n * vd);
                memcpy(st->ks + ss, m->cur->kscale + cs, n * sizeof(float));
                memcpy(st->vs + ss, m->cur->vscale + cs, n * sizeof(float));
            } else {
                memcpy(m->cur->kcache + cb, st->k + sb, n * hd);
                memcpy(m->cur->vcache + cv, st->v + vb, n * vd);
                memcpy(m->cur->kscale + cs, st->ks + ss, n * sizeof(float));
                memcpy(m->cur->vscale + cs, st->vs + ss, n * sizeof(float));
            }
        }
    }
}

static void *dup_mem(const void *p, size_t len)
{
    void *d = malloc(len ? len : 1);
    if (d && len)
        memcpy(d, p, len);
    return d;
}

static struct janas_llm_state *save(struct janas_llm_model *m, uint32_t n,
                                    int ck)
{
    /* DeepSeek-V4's state (model_ds4.c) is not saved yet */
    if (n > m->n_ctx || m->a->ds4 || m->a->ink)
        return NULL;
    /* what the GPU made newer, read here: none saved without it */
    if (janas_m_gtok_host(m, 0) != 0 || !janas_llm_model_rewind_ok(m, n))
        return NULL;
    int nbuf = 0;
    if (m->a->rec) {
        /* the state must stand at n, or be able to get there by replay */
        if (n == 0 || m->cur->base_pos == UINT32_MAX || n < m->cur->base_pos ||
            n > m->cur->base_pos + m->cur->log_n)
            return NULL;
        nbuf = n == m->cur->base_pos + m->cur->log_n ? 1 : 2;
    } else if (m->a->zaya) {
        /* the two positions before n, where the sequence holds them */
        if (n == 0 || janas_m_zaya_check(m->cur, n) != 0)
            return NULL;
        nbuf = 1;
    }
    struct janas_llm_state *st = calloc(1, sizeof(*st));
    if (!st)
        return NULL;
    st->n = n;
    st->k_use = m->k_use;
    st->exp_level = m->exp_level;
    st->n_slots = m->n_attn + (m->mtp ? 1u : 0u);
    st->nbuf = nbuf;
    st->rings_only = ck;
    size_t rows, kb, vb;
    kv_lengths(m, st->n_slots, ck, n, &kb, &vb, &rows);
    st->k = malloc(kb ? kb : 1);
    st->v = malloc(vb ? vb : 1);
    st->ks = malloc((rows ? rows : 1) * sizeof(float));
    st->vs = malloc((rows ? rows : 1) * sizeof(float));
    int bad = !st->k || !st->v || !st->ks || !st->vs;
    st->bytes = kb + vb + 2 * rows * sizeof(float);
    if (!bad)
        copy_kv(m, st, 1);
    if (nbuf == 1 && m->a->zaya) {
        st->conv = malloc(conv_len(m) * sizeof(float));
        bad |= !st->conv || janas_m_zaya_state_get(m, m->cur, n, st->conv) != 0;
        st->bytes += conv_len(m) * sizeof(float);
    } else if (nbuf == 1) {
        /* the buffer holding the state after n - 1: the tip, or the base
           when the last call has been taken back to its start */
        int b = m->cur->log_n > 0 ? 1 - m->cur->base : m->cur->base;
        st->ssm = dup_mem(m->cur->ssm_buf + b * ssm_len(m),
                          ssm_len(m) * sizeof(uint16_t));
        st->conv = dup_mem(m->cur->conv_buf + b * conv_len(m),
                           conv_len(m) * sizeof(float));
        bad |= !st->ssm || !st->conv;
        st->bytes +=
            ssm_len(m) * sizeof(uint16_t) + conv_len(m) * sizeof(float);
    } else if (nbuf == 2) {
        size_t B = JANAS_LLM_MAX_BLOCK;
        size_t lm = (size_t)m->n_rec * B * m->conv_ch * sizeof(float);
        size_t lb = (size_t)m->n_rec * B * m->n_vh * sizeof(float);
        st->ssm = dup_mem(m->cur->ssm_buf, 2 * ssm_len(m) * sizeof(uint16_t));
        st->conv = dup_mem(m->cur->conv_buf, 2 * conv_len(m) * sizeof(float));
        st->log_mixed = dup_mem(m->cur->log_mixed, lm);
        st->log_beta = dup_mem(m->cur->log_beta, lb);
        st->log_decay = dup_mem(m->cur->log_decay, lb);
        bad |= !st->ssm || !st->conv || !st->log_mixed || !st->log_beta ||
               !st->log_decay;
        st->base = m->cur->base;
        st->base_pos = m->cur->base_pos;
        st->log_n = m->cur->log_n;
        st->bytes += 2 * ssm_len(m) * sizeof(uint16_t) +
                     2 * conv_len(m) * sizeof(float) + lm + 2 * lb;
    }
    /* qwen4exp's n-gram history and raw keys */
    st->ng_n = ng_keep(m, n);
    if (st->ng_n) {
        st->ng_tok = malloc(st->ng_n * sizeof(int32_t));
        st->ng_hist = malloc(st->ng_n * ng_row(m));
        bad |= !st->ng_tok || !st->ng_hist;
        st->bytes += st->ng_n * (sizeof(int32_t) + ng_row(m));
    }
    if (m->ix_heads && !ck) {
        st->ix = malloc(ix_len(m, n) ? ix_len(m, n) : 1);
        bad |= !st->ix;
        st->bytes += ix_len(m, n);
    }
    if (bad || copy_hc(m, st, 1) != 0) {
        janas_llm_state_free(st);
        return NULL;
    }
    return st;
}

struct janas_llm_state *janas_llm_model_state_save(struct janas_llm_model *m,
                                                   uint32_t n)
{
    return save(m, n, 0);
}

struct janas_llm_state *janas_llm_model_checkpoint(struct janas_llm_model *m,
                                                   uint32_t n)
{
    return save(m, n, 1);
}

int janas_llm_model_state_load(struct janas_llm_model *m,
                               const struct janas_llm_state *st)
{
    (void)janas_m_gtok_host(m, 1); /* the state written here, all of it */
    /* the rows copied do not depend on the context opened, only on its
       being long enough */
    if (st->n > m->n_ctx || st->n_slots != m->n_attn + (m->mtp ? 1u : 0u) ||
        st->k_use != m->k_use || st->exp_level != m->exp_level ||
        has_state(m) != (st->nbuf != 0) || st->ng_n != ng_keep(m, st->n) ||
        (!st->rings_only && (m->ix_heads != 0) != (st->ix != 0)))
        return -1;
    copy_kv(m, (struct janas_llm_state *)st, 0);
    m->cur->ring_hi = st->n;
    /* the rings got the last window alone: a rewind whose window reaches
       below it was taken, and read zero rows as positions (review of 15
       Dec 2026) */
    m->cur->ring_lo = st->n > m->window ? st->n - m->window : 0;
    if (st->nbuf == 1 && m->a->zaya) {
        if (janas_m_zaya_state_put(m, m->cur, st->n, st->conv) != 0)
            return -1;
    } else if (st->nbuf == 1) {
        /* into the base, standing at n with nothing logged: the next call
           starts from it */
        m->cur->base = 0;
        memcpy(m->cur->ssm_buf, st->ssm, ssm_len(m) * sizeof(uint16_t));
        memcpy(m->cur->conv_buf, st->conv, conv_len(m) * sizeof(float));
        m->cur->base_pos = st->n;
        m->cur->log_n = 0;
    } else if (st->nbuf == 2) {
        size_t B = JANAS_LLM_MAX_BLOCK;
        memcpy(m->cur->ssm_buf, st->ssm, 2 * ssm_len(m) * sizeof(uint16_t));
        memcpy(m->cur->conv_buf, st->conv, 2 * conv_len(m) * sizeof(float));
        memcpy(m->cur->log_mixed, st->log_mixed,
               (size_t)m->n_rec * B * m->conv_ch * sizeof(float));
        memcpy(m->cur->log_beta, st->log_beta,
               (size_t)m->n_rec * B * m->n_vh * sizeof(float));
        memcpy(m->cur->log_decay, st->log_decay,
               (size_t)m->n_rec * B * m->n_vh * sizeof(float));
        m->cur->base = st->base;
        m->cur->base_pos = st->base_pos;
        m->cur->log_n = st->log_n;
    }
    copy_hc(m, (struct janas_llm_state *)st, 0);
    if (st->rings_only && m->ix_heads)
        janas_m_qsa_restore(m, st->n); /* its raw keys are where they were */
    return 0;
}

/*
 * On disk: a header of 32-bit numbers - a mark, the version, and the shape
 * of the model the state came from - then the arrays as they are in
 * memory. Read back only into a model of the same shape: the file's name
 * already says which model (the caller's business), and this says the
 * numbers fit.
 */
#define STATE_MARK 0x54534b4au /* "JKST" */
#define STATE_VERSION 1u
enum {
    H_MARK,
    H_VERSION,
    H_N,
    H_SLOTS,
    H_HEADS,
    H_HD,
    H_NBUF,
    H_REC,
    H_VH,
    H_DS,
    H_CONV_CH,
    H_D_CONV,
    H_BASE,
    H_BASE_POS,
    H_LOG_N,
    H_K_USE,
    H_LEVEL,
    H_COUNT
};

static void shape(const struct janas_llm_model *m, uint32_t *h)
{
    h[H_MARK] = STATE_MARK;
    h[H_VERSION] = STATE_VERSION;
    h[H_SLOTS] = m->n_attn + (m->mtp ? 1u : 0u);
    h[H_HEADS] = m->n_head_kv;
    /* the bytes of a row (eight bits, sixteen), or the cache's mode in the
       high byte for the others: a state kept in one format does not load
       into a cache of another (JANAS_KV, kv_mode) */
    h[H_HD] = m->kv_mode == JANAS_KV_8 ? m->head_dim
              : m->kv_mode == JANAS_KV_16
                  ? m->head_dim << 1
                  : m->head_dim | (uint32_t)m->kv_mode << 24;
    h[H_REC] = m->n_rec;
    h[H_VH] = m->n_vh;
    h[H_DS] = m->ds;
    h[H_CONV_CH] = m->conv_ch;
    h[H_D_CONV] = m->d_conv;
    if (m->a->zaya) { /* what a position keeps, two of them a layer */
        h[H_CONV_CH] = (uint32_t)(conv_len(m) / m->n_layer / 2);
        h[H_D_CONV] = 3;
    }
}

static int put(FILE *f, const void *p, size_t len)
{
    return len == 0 || fwrite(p, 1, len, f) == len ? 0 : -1;
}

static int get(FILE *f, void *p, size_t len)
{
    return len == 0 || fread(p, 1, len, f) == len ? 0 : -1;
}

/* the lengths of the arrays, from the model's shape */
static void lengths(const struct janas_llm_model *m, const uint32_t *h,
                    size_t *kb, size_t *vb, size_t *rows, size_t *ssm,
                    size_t *conv, size_t *lm, size_t *lb)
{
    size_t B = JANAS_LLM_MAX_BLOCK, nb = h[H_NBUF];
    kv_lengths(m, h[H_SLOTS], 0, h[H_N], kb, vb, rows);
    *ssm = nb ? nb * ssm_len(m) * sizeof(uint16_t) : 0;
    *conv = nb ? nb * conv_len(m) * sizeof(float) : 0;
    *lm = nb == 2 ? (size_t)m->n_rec * B * m->conv_ch * sizeof(float) : 0;
    *lb = nb == 2 ? (size_t)m->n_rec * B * m->n_vh * sizeof(float) : 0;
}

int janas_llm_state_write(const struct janas_llm_model *m,
                          const struct janas_llm_state *st, FILE *f)
{
    uint32_t h[H_COUNT] = {0};
    shape(m, h);
    if (h[H_SLOTS] != st->n_slots || st->rings_only)
        return -1; /* a checkpoint is of the cache it was taken from */
    h[H_N] = st->n;
    h[H_NBUF] = (uint32_t)st->nbuf;
    h[H_BASE] = (uint32_t)st->base;
    h[H_BASE_POS] = st->base_pos;
    h[H_LOG_N] = st->log_n;
    h[H_K_USE] = st->k_use;
    h[H_LEVEL] = (uint32_t)st->exp_level;
    size_t kb, vb, rows, ssm, conv, lm, lb;
    lengths(m, h, &kb, &vb, &rows, &ssm, &conv, &lm, &lb);
    /* qwen4exp's part last, its sizes the model's (ng_keep, ix_len) */
    return put(f, h, sizeof(h)) || put(f, st->k, kb) || put(f, st->v, vb) ||
                   put(f, st->ks, rows * sizeof(float)) ||
                   put(f, st->vs, rows * sizeof(float)) ||
                   put(f, st->ssm, ssm) || put(f, st->conv, conv) ||
                   put(f, st->log_mixed, lm) || put(f, st->log_beta, lb) ||
                   put(f, st->log_decay, lb) ||
                   put(f, st->ng_tok, st->ng_n * sizeof(int32_t)) ||
                   put(f, st->ng_hist, st->ng_n * ng_row(m)) ||
                   (st->ix && put(f, st->ix, ix_len(m, st->n)))
               ? -1
               : 0;
}

struct janas_llm_state *janas_llm_state_read(const struct janas_llm_model *m,
                                             FILE *f)
{
    uint32_t h[H_COUNT], want[H_COUNT] = {0};
    shape(m, want);
    if (get(f, h, sizeof(h)) != 0)
        return NULL;
    static const int same[] = {H_MARK, H_VERSION, H_SLOTS, H_HEADS,   H_HD,
                               H_REC,  H_VH,      H_DS,    H_CONV_CH, H_D_CONV};
    for (size_t i = 0; i < sizeof(same) / sizeof(same[0]); i++)
        if (h[same[i]] != want[same[i]])
            return NULL;
    /* the recurrent log within its buffers, the base within the text */
    if (h[H_N] > m->n_ctx || h[H_NBUF] > 2 ||
        (h[H_NBUF] != 0) != has_state(m) || (m->a->zaya && h[H_NBUF] != 1) ||
        (h[H_NBUF] == 2 &&
         (h[H_LOG_N] > JANAS_LLM_MAX_BLOCK || h[H_BASE_POS] > h[H_N] ||
          h[H_N] > (uint64_t)h[H_BASE_POS] + h[H_LOG_N])))
        return NULL;
    struct janas_llm_state *st = calloc(1, sizeof(*st));
    if (!st)
        return NULL;
    st->n = h[H_N];
    st->n_slots = h[H_SLOTS];
    st->nbuf = (int)h[H_NBUF];
    st->base = (int)h[H_BASE];
    st->base_pos = h[H_BASE_POS];
    st->log_n = h[H_LOG_N];
    st->k_use = h[H_K_USE];
    st->exp_level = (int)h[H_LEVEL];
    size_t kb, vb, rows, ssm, conv, lm, lb;
    lengths(m, h, &kb, &vb, &rows, &ssm, &conv, &lm, &lb);
    st->k = malloc(kb ? kb : 1);
    st->v = malloc(vb ? vb : 1);
    st->ks = malloc((rows ? rows : 1) * sizeof(float));
    st->vs = malloc((rows ? rows : 1) * sizeof(float));
    if (ssm || conv) { /* ZAYA's: no recurrent state, the inputs alone */
        st->ssm = malloc(ssm ? ssm : 1);
        st->conv = malloc(conv ? conv : 1);
    }
    if (lm) {
        st->log_mixed = malloc(lm);
        st->log_beta = malloc(lb);
        st->log_decay = malloc(lb);
    }
    st->bytes = kb + vb + 2 * rows * sizeof(float) + ssm + conv + lm + 2 * lb;
    int bad = !st->k || !st->v || !st->ks || !st->vs ||
              ((ssm || conv) && (!st->ssm || !st->conv)) ||
              (lm && (!st->log_mixed || !st->log_beta || !st->log_decay));
    bad = bad || get(f, st->k, kb) || get(f, st->v, vb) ||
          get(f, st->ks, rows * sizeof(float)) ||
          get(f, st->vs, rows * sizeof(float)) || get(f, st->ssm, ssm) ||
          get(f, st->conv, conv) || get(f, st->log_mixed, lm) ||
          get(f, st->log_beta, lb) || get(f, st->log_decay, lb);
    if (!bad && (st->ng_n = ng_keep(m, st->n)) != 0) {
        st->ng_tok = malloc(st->ng_n * sizeof(int32_t));
        st->ng_hist = malloc(st->ng_n * ng_row(m));
        bad = !st->ng_tok || !st->ng_hist ||
              get(f, st->ng_tok, st->ng_n * sizeof(int32_t)) ||
              get(f, st->ng_hist, st->ng_n * ng_row(m));
        st->bytes += st->ng_n * (sizeof(int32_t) + ng_row(m));
    }
    if (!bad && m->ix_heads) {
        st->ix = malloc(ix_len(m, st->n) ? ix_len(m, st->n) : 1);
        bad = !st->ix || get(f, st->ix, ix_len(m, st->n));
        st->bytes += ix_len(m, st->n);
    }
    if (bad || (st->nbuf == 2 && (st->base < 0 || st->base > 1))) {
        janas_llm_state_free(st);
        return NULL;
    }
    return st;
}

void janas_llm_model_memory(const struct janas_llm_model *m, uint64_t *resident,
                            uint64_t *cache, uint64_t *kv)
{
    uint64_t r = m->j.h.resident_bytes;
    if (m->ple_tok && !m->ple_ram &&
        m->ple_tok->offset >= m->j.h.resident_offset && m->ple_tok->bytes < r)
        r -= m->ple_tok->bytes;
    uint64_t c = 0;
    if (m->cache)
        janas_expert_cache_arena(m->cache, &c);
    *resident = r;
    *cache = c;
    *kv = (uint64_t)m->kv_bytes + m->vv_bytes + 2 * (uint64_t)m->ks_bytes;
}
