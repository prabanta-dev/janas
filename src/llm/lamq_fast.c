/* SPDX-License-Identifier: GPL-3.0-or-later
   Copyright (C) 2026 Maurizio Cammalleri */
/*
 * lamq_fast.c - LookAtMyQuant's dense matrices (lamq.h) made fast: decoded
 * once, when the model opens, into Q8_0 rows in their own rotated basis,
 * so that a product is the input's rotation and Janas's integer product
 * of Q8_0 (VNNI where there is), several times the table lookups of the
 * formats themselves. Q8_0 on values already at eight bits or fewer adds
 * an error of some 0.3% of a block's largest. The experts keep their own
 * formats: their few bits are the point of LookAtMyQuant, and they are
 * read from the expert cache, not kept twice.
 *
 * The copies are found by their blob's address in a table filled while
 * the model opens and only read afterwards.
 */
#include "lamq.h"

#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include "common/aligned.h"
#include "common/pool.h"
#include "lamq_impl.h"
#include "matvec.h"
#include "quant.h"

struct fast {
    const struct janas_lamq_hdr *b;
    struct janas_block_q8_0 *q;
};

static struct fast *tab;
static size_t cap, used;

static size_t slot_of(const void *b)
{
    uintptr_t h = (uintptr_t)b;
    h ^= h >> 17;
    h *= 0x9e3779b97f4a7c15ull;
    return (size_t)(h >> 7) & (cap - 1);
}

const struct janas_block_q8_0 *
janas_lamq_fast_of(const struct janas_lamq_hdr *b)
{
    if (!cap)
        return NULL;
    for (size_t i = slot_of(b);; i = (i + 1) & (cap - 1)) {
        if (!tab[i].b)
            return NULL;
        if (tab[i].b == b)
            return tab[i].q;
    }
}

static int put(const struct janas_lamq_hdr *b, struct janas_block_q8_0 *q)
{
    if (2 * (used + 1) > cap) {
        size_t nc = cap ? 2 * cap : 1024;
        struct fast *nt = calloc(nc, sizeof(*nt));
        if (!nt)
            return -1;
        struct fast *old = tab;
        size_t oc = cap;
        tab = nt, cap = nc;
        for (size_t i = 0; i < oc; i++)
            if (old[i].b) {
                size_t j = slot_of(old[i].b);
                while (tab[j].b)
                    j = (j + 1) & (cap - 1);
                tab[j] = old[i];
            }
        free(old);
    }
    size_t j = slot_of(b);
    while (tab[j].b)
        j = (j + 1) & (cap - 1);
    tab[j].b = b, tab[j].q = q;
    used++;
    return 0;
}

struct dec_job {
    const struct janas_lamq_hdr *b;
    struct janas_block_q8_0 *q;
};

static void dec_worker(void *arg, int tid, int n_threads)
{
    const struct dec_job *j = arg;
    const struct janas_lamq_hdr *b = j->b;
    uint32_t n = b->cols, nb = n / 32;
    float *row = malloc(n * sizeof(float));
    if (!row)
        abort();
    const uint8_t *rows = (const uint8_t *)b + b->rows_off;
    for (uint32_t i = (uint32_t)tid; i < b->rows; i += (uint32_t)n_threads) {
        const uint8_t *r = rows + (size_t)i * b->row_bytes;
        janas_lamq_decode(b->fmt, r, n, 0, n, row);
        float s = janas_lamq_row_scale(b->fmt, r, n, 1.0f);
        for (uint32_t c = 0; c < n; c++)
            row[c] *= s;
        janas_q8_0_quantize(row, j->q + (size_t)i * nb, n);
    }
    free(row);
}

int janas_lamq_fast_add(const struct janas_lamq_hdr *b, struct janas_pool *pool)
{
    /* the table formats, rotated on their input alone, in whole groups */
    int lm_rtr = b->fmt == LAMQ_LM4 || b->fmt == LAMQ_LM5 ||
                 b->fmt == LAMQ_LM6 || b->fmt == LAMQ_LM8 ||
                 b->fmt == LAMQ_RTR2 || b->fmt == LAMQ_RTR3 ||
                 b->fmt == LAMQ_RTR4;
    if (!lm_rtr || (b->flags & LAMQ_S_OUT) || b->cols % 256 ||
        janas_lamq_fast_of(b))
        return 0;
    size_t bytes =
        (size_t)b->rows * (b->cols / 32) * sizeof(struct janas_block_q8_0);
    struct janas_block_q8_0 *q =
        janas_aligned_alloc(64, (bytes + 63) / 64 * 64);
    if (!q)
        return -1;
    struct dec_job j = {.b = b, .q = q};
    if (pool)
        janas_pool_run(pool, dec_worker, &j);
    else
        dec_worker(&j, 0, 1);
    if (put(b, q) != 0) {
        janas_aligned_free(q);
        return -1;
    }
    return 1;
}

void janas_lamq_fast_matvec(const struct janas_lamq_hdr *b,
                            const struct janas_block_q8_0 *q,
                            struct janas_pool *pool, const float *x, float *y,
                            uint32_t n_vec)
{
    uint32_t n = b->cols, nb = n / JANAS_QK;
    float *xr = janas_aligned_alloc(
        64, ((size_t)n_vec * n * sizeof(float) + 63) / 64 * 64);
    struct janas_block_q8k *xq = janas_aligned_alloc(
        64, ((size_t)n_vec * nb * sizeof(*xq) + 63) / 64 * 64);
    if (!xr || !xq)
        abort();
    janas_lamq_prepare(b, x, xr, n_vec);
    for (uint32_t v = 0; v < n_vec; v++)
        janas_q8k_quantize(xr + (size_t)v * n, xq + (size_t)v * nb, n);
    struct janas_matvec_task t = {.type = JANAS_Q8_0,
                                  .w = q,
                                  .x = xq,
                                  .y = y,
                                  .rows = b->rows,
                                  .cols = n,
                                  .n_vec = n_vec,
                                  .x_stride = nb};
    janas_matvec_q4k_group(pool, &t, 1);
    janas_aligned_free(xr);
    janas_aligned_free(xq);
}

void janas_lamq_fast_drop(const void *lo, const void *hi)
{
    /* the copies of blobs in [lo, hi): taken out, the table rebuilt */
    struct fast *old = tab;
    size_t oc = cap;
    tab = NULL, cap = used = 0;
    for (size_t i = 0; i < oc; i++) {
        if (!old[i].b)
            continue;
        if ((const void *)old[i].b >= lo && (const void *)old[i].b < hi)
            janas_aligned_free(old[i].q);
        else if (put(old[i].b, old[i].q) != 0)
            abort();
    }
    free(old);
}
