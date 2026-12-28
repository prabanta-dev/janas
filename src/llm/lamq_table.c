/* SPDX-License-Identifier: GPL-3.0-or-later
   Copyright (C) 2026 Maurizio Cammalleri */
/*
 * lamq_table.c - LookAtMyQuant's bucketed tables (lamq.h): the embedding
 * and the head, split by the tokens' frequency into matrices of their own
 * formats, and the n-gram table of qwen4exp, read a row at a time from
 * the file.
 */
#include <errno.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "common/io_chunk.h"
#include "lamq_impl.h"

/* a part of the table: inside total, after the header */
static int in_table(uint64_t off, uint64_t len, uint64_t total)
{
    return off >= sizeof(struct janas_lamq_table) && off <= total &&
           len <= total - off;
}

static const struct janas_lamq_hdr *bucket(const struct janas_lamq_table *t,
                                           uint32_t k)
{
    return (const void *)((const uint8_t *)t + t->bucket_off[k]);
}

static const int32_t *rows_of(const struct janas_lamq_table *t, uint32_t k)
{
    return (const void *)((const uint8_t *)t + t->rows_off[k]);
}

/* Every bucket a sound matrix of the table's width, every row in exactly
   one bucket: bucket[r] and local[r] the inverse of the rows lists. */
const struct janas_lamq_table *janas_lamq_table_check(const void *p,
                                                      uint64_t bytes)
{
    const struct janas_lamq_table *t = p;
    if (!p || (uintptr_t)p % 8 || bytes < sizeof(*t) ||
        t->magic != LAMQ_MAGIC || !t->n_rows || !t->width || !t->n_buckets ||
        t->n_buckets > LAMQ_TABLE_MAX || t->total_bytes > bytes)
        return NULL;
    uint64_t total = t->total_bytes, sum = 0;
    if (!in_table(t->bucket_of_off, t->n_rows, total) ||
        !in_table(t->local_off, (uint64_t)t->n_rows * 4, total) ||
        t->local_off % 4)
        return NULL;
    for (uint32_t k = 0; k < t->n_buckets; k++) {
        uint32_t m = t->bucket_rows[k];
        if (!m || !in_table(t->rows_off[k], (uint64_t)m * 4, total) ||
            t->rows_off[k] % 4 || t->bucket_off[k] % 64 ||
            !in_table(t->bucket_off[k], 0, total))
            return NULL;
        const struct janas_lamq_hdr *b =
            janas_lamq_check(bucket(t, k), total - t->bucket_off[k]);
        if (!b || b->rows != m || b->cols != t->width)
            return NULL;
        sum += m;
    }
    if (sum != t->n_rows)
        return NULL;
    const uint8_t *of = (const uint8_t *)p + t->bucket_of_off;
    const int32_t *local = (const void *)((const uint8_t *)p + t->local_off);
    for (uint32_t r = 0; r < t->n_rows; r++) {
        uint32_t k = of[r];
        if (k >= t->n_buckets || local[r] < 0 ||
            (uint32_t)local[r] >= t->bucket_rows[k] ||
            rows_of(t, k)[local[r]] != (int32_t)r)
            return NULL;
    }
    return t;
}

/* row i of the matrix blob b in the input's basis */
static void blob_row(const struct janas_lamq_hdr *b, uint32_t i, float *out)
{
    const uint8_t *row =
        (const uint8_t *)b + b->rows_off + (size_t)i * b->row_bytes;
    uint8_t blk[2] = {0, 0};
    float outer = 1.0f;
    if (b->fmt == LAMQ_NVFP4R)
        janas_lamq_nvfp4r_aux(b, blk, &outer);
    const uint8_t *s_in =
        b->flags & LAMQ_S_IN ? (const uint8_t *)b + b->s_in_off : NULL;
    janas_lamq_unrotate_row(b->fmt, row, b->cols, s_in, blk, outer, out);
}

void janas_lamq_table_row(const struct janas_lamq_table *t, uint32_t r,
                          float *out)
{
    const uint8_t *of = (const uint8_t *)t + t->bucket_of_off;
    const int32_t *local = (const void *)((const uint8_t *)t + t->local_off);
    blob_row(bucket(t, of[r]), (uint32_t)local[r], out);
}

/* Each bucket's product on the pool, its outputs then scattered to the
   bucket's rows. */
void janas_lamq_table_head(const struct janas_lamq_table *t,
                           struct janas_pool *pool, const float *x,
                           float *logits, uint32_t n_vec)
{
    uint32_t most = 0;
    for (uint32_t k = 0; k < t->n_buckets; k++)
        if (t->bucket_rows[k] > most)
            most = t->bucket_rows[k];
    float *y = malloc((size_t)most * n_vec * sizeof(float));
    if (!y)
        abort();
    for (uint32_t k = 0; k < t->n_buckets; k++) {
        const struct janas_lamq_hdr *b = bucket(t, k);
        const int32_t *rows = rows_of(t, k);
        janas_lamq_matvec(b, pool, x, y, n_vec);
        for (uint32_t v = 0; v < n_vec; v++) {
            float *lv = logits + (size_t)v * t->n_rows;
            const float *yv = y + (size_t)v * b->rows;
            for (uint32_t i = 0; i < b->rows; i++)
                lv[rows[i]] = yv[i];
        }
    }
    free(y);
}

/* all of n bytes at off, or -1 */
static int read_all(int fd, void *buf, size_t n, uint64_t off)
{
    uint8_t *p = buf;
    while (n) {
        ssize_t got = pread(fd, p, janas_io_len(n), (off_t)off);
        if (got < 0 && errno == EINTR)
            continue;
        if (got <= 0)
            return -1;
        p += got;
        n -= (size_t)got;
        off += (uint64_t)got;
    }
    return 0;
}

/* Row r's place in its bucket from the block's count and the rows of the
   same bucket before it in the block; then its bytes, decoded and rotated
   back with the bucket's signs. */
int janas_lamq_ple_row(const struct janas_lamq_ple *p, const uint8_t *bucket_id,
                       const uint32_t *prefix, const uint8_t *s_in, int fd,
                       uint64_t base, uint32_t r, float *out)
{
    if (r >= p->n_rows || !p->block_rows || !p->width || p->width % 8 ||
        p->n_buckets > LAMQ_PLE_MAX)
        return -1;
    uint32_t k = bucket_id[r];
    int fmt = k < p->n_buckets ? p->fmt[k] : 0;
    uint32_t rb = janas_lamq_row_bytes(fmt, p->width);
    if (!rb || rb != p->row_bytes[k] || fmt == LAMQ_NVFP4R ||
        (fmt != LAMQ_BF16 && (p->width & (p->width - 1))))
        return -1;
    uint32_t blk = r / p->block_rows, first = blk * p->block_rows;
    uint64_t loc = prefix[(size_t)blk * p->n_buckets + k];
    for (uint32_t q = first; q < r; q++)
        loc += bucket_id[q] == k;
    uint64_t at = p->data_off + p->byte_off[k] + loc * rb;
    /* the table in memory (fd < 0): base its first byte */
    if (fd < 0) {
        if (at + rb > p->total_bytes)
            return -1;
        janas_lamq_unrotate_row(fmt, (const uint8_t *)(uintptr_t)base + at,
                                p->width, s_in + (size_t)k * (p->width / 8),
                                NULL, 1.0f, out);
        return 0;
    }
    /* within the table, as the branch in memory asks: another part of the
       file was read (D) */
    if (at + rb > p->total_bytes)
        return -1;
    uint8_t stack[1024], *row = rb <= sizeof(stack) ? stack : malloc(rb);
    if (!row)
        return -1;
    int rc = read_all(fd, row, rb, base + at);
    if (rc == 0)
        janas_lamq_unrotate_row(fmt, row, p->width,
                                s_in + (size_t)k * (p->width / 8), NULL, 1.0f,
                                out);
    if (row != stack)
        free(row);
    return rc;
}
