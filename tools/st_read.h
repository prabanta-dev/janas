/* SPDX-License-Identifier: GPL-3.0-or-later
   Copyright (C) 2026 Maurizio Cammalleri */
/*
 * st_read.h - bf16 tensors of safetensors checkpoints, read as floats and
 * written as the resident tensors of a one-layer JNS block (mtp_block.h's
 * outs): norms as floats, small tensors in half precision, matrices in Q4_K
 * with Janas's own quantizer. Shared by hf2jns_mtp and hf2jns_eagle3.
 * Include after mtp_block.h, with die() defined.
 */
#ifndef JANAS_TOOLS_ST_READ_H
#define JANAS_TOOLS_ST_READ_H

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "common/pool.h"
#include "llm/quant.h"

/* ---- safetensors: an 8-byte header length, a JSON header, the data ---- */

struct st_file {
    FILE *f;
    char *json;
    uint64_t data_start, size; /* size: of the file */
};

struct st_tensor {
    int dims;
    uint64_t shape[4];
    uint64_t begin, end; /* data offsets */
};

static void st_open(struct st_file *s, const char *path)
{
    s->f = fopen(path, "rb");
    uint64_t n;
    if (!s->f || fread(&n, 8, 1, s->f) != 1 || n > (1u << 30))
        die("cannot read", path);
    s->json = malloc(n + 1);
    if (!s->json || fread(s->json, 1, n, s->f) != n)
        die("cannot read the header of", path);
    s->json[n] = 0;
    s->data_start = 8 + n;
    if (fseeko(s->f, 0, SEEK_END) != 0 || ftello(s->f) < (off_t)s->data_start)
        die("cannot read", path);
    s->size = (uint64_t)ftello(s->f);
}

/* Parses the entry of one tensor: {"dtype":"BF16","shape":[..],
   "data_offsets":[b,e]}, of the type named (its elements of esize bytes). */
static int st_find_type(const struct st_file *s, const char *name,
                        const char *dtype, uint64_t esize, struct st_tensor *t)
{
    char want[32];
    snprintf(want, sizeof(want), "\"%s\"", dtype);
    char key[256];
    snprintf(key, sizeof(key), "\"%s\"", name);
    const char *p = strstr(s->json, key);
    if (!p)
        return -1;
    const char *obj = strchr(p + strlen(key), '{');
    const char *end = obj ? strchr(obj, '}') : NULL;
    if (!obj || !end)
        return -1;
    const char *dt = strstr(obj, "\"dtype\"");
    const char *sh = strstr(obj, "\"shape\"");
    const char *of = strstr(obj, "\"data_offsets\"");
    if (!dt || !sh || !of || dt > end || sh > end || of > end ||
        !strstr(dt, want) || strstr(dt, want) > end)
        return -1;
    /* what the file says is input: every field inside the entry, a shape
       of one to four numbers, the data inside the file */
    sh = strchr(sh, '[');
    of = strchr(of, '[');
    if (!sh || !of || sh > end || of > end)
        return -1;
    t->dims = 0;
    const char *q = sh + 1;
    while (*q == ' ')
        q++;
    while (*q >= '0' && *q <= '9' && t->dims < 4) {
        t->shape[t->dims++] = strtoull(q, (char **)&q, 10);
        while (*q == ',' || *q == ' ')
            q++;
    }
    if (*q != ']' || t->dims == 0)
        return -1;
    char *r;
    t->begin = strtoull(of + 1, &r, 10);
    while (*r == ',' || *r == ' ')
        r++;
    t->end = strtoull(r, NULL, 10);
    uint64_t count = 1;
    for (int i = 0; i < t->dims; i++)
        if (t->shape[i] == 0 ||
            __builtin_mul_overflow(count, t->shape[i], &count))
            return -1;
    if (count > UINT64_MAX / esize || t->end < t->begin ||
        t->end > s->size - s->data_start)
        return -1;
    return t->end - t->begin == esize * count ? 0 : -1;
}

/* the same for bf16, the only type of the weights */
static int st_find(const struct st_file *s, const char *name,
                   struct st_tensor *t)
{
    return st_find_type(s, name, "BF16", 2, t);
}

/* The shards given; a tensor is looked for in each. */
static struct st_file shards[64];
static int n_shards;

/* The tensor as float32 (malloc'd), with its element count. */
static float *st_load(const char *name, uint64_t *n, struct st_tensor *t)
{
    const struct st_file *s = NULL;
    for (int i = 0; i < n_shards && !s; i++)
        if (st_find(&shards[i], name, t) == 0)
            s = &shards[i];
    if (!s)
        die("tensor missing or not bf16", name);
    *n = (t->end - t->begin) / 2;
    uint16_t *raw = malloc(*n * 2);
    float *x = malloc(*n * sizeof(float));
    if (!raw || !x || fseeko(s->f, (off_t)(s->data_start + t->begin), 0) ||
        fread(raw, 2, *n, s->f) != *n)
        die("cannot read", name);
    for (uint64_t i = 0; i < *n; i++) {
        uint32_t u = (uint32_t)raw[i] << 16;
        memcpy(&x[i], &u, 4);
    }
    free(raw);
    return x;
}

/* ---- tensors of the output ---- */

enum { T_F32 = 0, T_F16 = 1, T_Q4K = JANAS_Q4_K, T_Q8 = JANAS_Q8_0 };

/* Rows x cols matrix to Q4_K, rows split over the pool. */
struct quant_job {
    const float *x;
    struct janas_block_q4k *y;
    uint64_t rows, cols;
};

static void quant_worker(void *arg, int tid, int n_threads)
{
    struct quant_job *q = arg;
    for (uint64_t r = (uint64_t)tid; r < q->rows; r += (uint64_t)n_threads)
        janas_q4k_quantize(q->x + r * q->cols, q->y + r * (q->cols / JANAS_QK),
                           q->cols);
}

/* n numbers to Q8_0 (blocks of 32 with a half scale) */
static uint8_t *to_q8(const float *x, uint64_t n, uint64_t *bytes)
{
    if (n % 32)
        die("not a multiple of 32 numbers", NULL);
    *bytes = n / 32 * sizeof(struct janas_block_q8_0);
    struct janas_block_q8_0 *y = malloc(*bytes);
    if (!y)
        die("out of memory", NULL);
    janas_q8_0_quantize(x, y, n);
    return (uint8_t *)y;
}

static uint8_t *to_q4k(struct janas_pool *pool, const float *x, uint64_t rows,
                       uint64_t cols, uint64_t *bytes)
{
    if (cols % JANAS_QK)
        die("row length not a multiple of 256", NULL);
    *bytes = rows * (cols / JANAS_QK) * sizeof(struct janas_block_q4k);
    struct janas_block_q4k *y = malloc(*bytes);
    if (!y)
        die("out of memory", NULL);
    struct quant_job q = {x, y, rows, cols};
    janas_pool_run(pool, quant_worker, &q);
    return (uint8_t *)y;
}

/* Adds a resident tensor from the checkpoint. kind: T_F32 (norms get
   +1 when norm is set), T_F16 or T_Q4K. Dims in ggml order. */
static void add(struct janas_pool *pool, const char *src, const char *dst,
                uint32_t kind, int norm)
{
    struct st_tensor t;
    uint64_t n;
    float *x = st_load(src, &n, &t);
    if (t.dims > 2)
        die("a tensor of more than two dimensions", src);
    if (n_outs == (int)(sizeof(outs) / sizeof(outs[0])))
        die("too many tensors in the block", src);
    struct out_tensor *o = &outs[n_outs++];
    snprintf(o->name, sizeof(o->name), "%s", dst);
    o->type = kind;
    /* checkpoint shape [rows, cols] -> ggml dims {cols, rows} */
    o->n_dims = t.dims == 2 && t.shape[0] > 1 ? 2 : 1;
    o->dims[0] = t.shape[t.dims - 1];
    o->dims[1] = o->n_dims == 2 ? t.shape[0] : 1;
    o->dims[2] = o->dims[3] = 1;
    if (kind == T_Q4K) {
        o->data = to_q4k(pool, x, o->dims[1], o->dims[0], &o->bytes);
    } else if (kind == T_Q8) {
        o->data = to_q8(x, o->dims[1] * o->dims[0], &o->bytes);
    } else if (kind == T_F16) {
        uint16_t *h = malloc(n * 2);
        if (!h)
            die("out of memory", NULL);
        for (uint64_t i = 0; i < n; i++)
            h[i] = janas_fp32_to_fp16(x[i]);
        o->data = (uint8_t *)h;
        o->bytes = n * 2;
    } else {
        if (norm)
            for (uint64_t i = 0; i < n; i++)
                x[i] += 1.0f;
        o->data = malloc(n * 4);
        if (!o->data)
            die("out of memory", NULL);
        memcpy(o->data, x, n * 4);
        o->bytes = n * 4;
    }
    free(x);
    printf("  %-34s <- %s\n", dst, src);
}

#endif
