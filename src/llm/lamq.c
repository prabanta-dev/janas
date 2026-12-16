/* SPDX-License-Identifier: GPL-3.0-or-later
   Copyright (C) 2026 Maurizio Cammalleri */
/*
 * lamq.c - LookAtMyQuant's matrices (lamq.h): the blob's check, the
 * rotations, the portable decoders and products, and the choice of the
 * AVX2 kernels (lamq_avx2.c) where the processor has them, of the NEON
 * ones (lamq_neon.c) on 64-bit ARM.
 *
 * The portable code is the reference: plain loops written from the
 * format's definition, one column at a time. The AVX2 and NEON FWHTs give
 * the same bits as the portable one; their products add in another order,
 * so they agree with the portable ones to float's rounding.
 */
#include <math.h>
#include <stdlib.h>
#include <string.h>

#include "common/aligned.h"
#include "common/pool.h"
#include "lamq_impl.h"
#include "lamq_tables.h"
#include "quant.h"

const float janas_lamq_e2m1[16] = {0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,
                                   4.0f,  6.0f,  -0.0f, -0.5f, -1.0f, -1.5f,
                                   -2.0f, -3.0f, -4.0f, -6.0f};
float janas_lamq_e4m3[256];

#if defined(__x86_64__)
int janas_lamq_has_avx2;
#endif
/* the kernels in use: 1 AVX2 (NEON on 64-bit ARM, which always has it), 0
   the portable ones */
#if defined(__aarch64__)
static int use_simd = 1;
#else
static int use_simd;
#endif

/* E4M3 (bias 7, subnormals, no infinities, 0x7f and 0xff read as 0) and
   the kernels' choice, before main: nothing races on them */
__attribute__((constructor)) static void lamq_init(void)
{
    for (int b = 0; b < 256; b++) {
        int e = b >> 3 & 15, f = b & 7;
        float v = (b & 0x7f) == 0x7f ? 0.0f
                  : e == 0           ? ldexpf((float)f / 8, -6)
                                     : ldexpf(1 + (float)f / 8, e - 7);
        janas_lamq_e4m3[b] = b & 0x80 ? -v : v;
    }
#if defined(__x86_64__)
    __builtin_cpu_init();
    janas_lamq_has_avx2 = __builtin_cpu_supports("avx2") &&
                          __builtin_cpu_supports("fma") &&
                          __builtin_cpu_supports("f16c");
    use_simd = janas_lamq_has_avx2;
#endif
}

int janas_lamq_simd(int on)
{
    int was = use_simd;
#if defined(__x86_64__)
    if (on >= 0)
        use_simd = on && janas_lamq_has_avx2;
#elif defined(__aarch64__)
    if (on >= 0)
        use_simd = on != 0;
#else
    (void)on;
#endif
    return was;
}

/* ---- formats ---- */

static int is_lm(int fmt)
{
    return fmt == LAMQ_LM4 || fmt == LAMQ_LM5 || fmt == LAMQ_LM6 ||
           fmt == LAMQ_LM8;
}

static int is_rtr(int fmt)
{
    return fmt == LAMQ_RTR2 || fmt == LAMQ_RTR3 || fmt == LAMQ_RTR4;
}

static int is_pow2(uint32_t n)
{
    return n && !(n & (n - 1));
}

const float *janas_lamq_table(int fmt)
{
    switch (fmt) {
    case LAMQ_LM4:
        return lamq_lm4;
    case LAMQ_LM5:
        return lamq_lm5;
    case LAMQ_LM6:
        return lamq_lm6;
    case LAMQ_LM8:
        return lamq_lm8;
    case LAMQ_RTR2:
        return lamq_rtr2;
    case LAMQ_RTR3:
        return lamq_rtr3;
    case LAMQ_RTR4:
        return lamq_rtr4;
    }
    return NULL;
}

/* The pack's own limits: lm6 packs 4 columns in 3 bytes, lm5 and the
   trellis fill whole u32 words, NVFP4 has blocks of 16. */
uint32_t janas_lamq_row_bytes(int fmt, uint32_t n)
{
    uint64_t b;
    switch (fmt) {
    case LAMQ_LM4:
        b = n % 2 ? 0 : (uint64_t)n / 2 + 2;
        break;
    case LAMQ_LM5:
        b = n % 32 ? 0 : (uint64_t)n * 5 / 8 + 2;
        break;
    case LAMQ_LM6:
        b = n % 4 ? 0 : (uint64_t)n * 3 / 4 + 2;
        break;
    case LAMQ_LM8:
        b = (uint64_t)n + 2;
        break;
    case LAMQ_RTR2:
    case LAMQ_RTR3:
    case LAMQ_RTR4: {
        uint64_t bits = (uint64_t)n * (fmt & 0xf);
        b = bits % 32 ? 0 : bits / 8 + 2;
        break;
    }
    case LAMQ_NVFP4R:
        b = n % 16 ? 0 : (uint64_t)n / 2 + n / 16;
        break;
    case LAMQ_BF16:
        b = (uint64_t)n * 2;
        break;
    default:
        return 0;
    }
    return n == 0 || b > UINT32_MAX ? 0 : (uint32_t)b;
}

/* ---- the blob ---- */

/* a part of the blob: aligned to 64, after the header, inside total */
static int part_ok(uint64_t off, uint64_t len, uint64_t total)
{
    return off % 64 == 0 && off >= sizeof(struct janas_lamq_hdr) &&
           off <= total && len <= total - off;
}

const struct janas_lamq_hdr *janas_lamq_check(const void *p, uint64_t bytes)
{
    const struct janas_lamq_hdr *h = janas_lamq_check_head(p, bytes);
    if (!h)
        return NULL;
    if (h->fmt == LAMQ_NVFP4R) {
        const uint8_t *a = (const uint8_t *)p + h->aux_off;
        float outer;
        memcpy(&outer, a, 4);
        if (!isfinite(outer))
            return NULL;
        for (int c = 0; c < 16; c++)
            if ((int8_t)a[4 + c] != 1 && (int8_t)a[4 + c] != -1)
                return NULL;
    }
    return h;
}

const struct janas_lamq_hdr *janas_lamq_check_head(const void *p,
                                                   uint64_t bytes)
{
    const struct janas_lamq_hdr *h = p;
    if (!p || (uintptr_t)p % 8 || bytes < sizeof(*h) ||
        h->magic != LAMQ_MAGIC || !h->rows || !h->cols ||
        h->total_bytes > bytes || h->flags & ~(LAMQ_S_IN | LAMQ_S_OUT))
        return NULL;
    uint32_t rb = janas_lamq_row_bytes(h->fmt, h->cols);
    if (!rb || rb != h->row_bytes)
        return NULL;
    uint64_t total = h->total_bytes;
    if (is_lm(h->fmt) || is_rtr(h->fmt)) {
        /* s_in always, its FWHT on a power of two; s_out likewise */
        if (!(h->flags & LAMQ_S_IN) || !is_pow2(h->cols) ||
            !part_ok(h->s_in_off, (h->cols + 7) / 8, total))
            return NULL;
        if (h->flags & LAMQ_S_OUT &&
            (!is_pow2(h->rows) ||
             !part_ok(h->s_out_off, (h->rows + 7) / 8, total)))
            return NULL;
    } else if (h->flags) {
        return NULL; /* nvfp4r and bf16 are never rotated so */
    }
    if (h->fmt == LAMQ_NVFP4R && !part_ok(h->aux_off, 4 + 16, total))
        return NULL;
    if (!part_ok(h->rows_off, (uint64_t)h->rows * rb, total))
        return NULL;
    return h;
}

void janas_lamq_nvfp4r_aux(const struct janas_lamq_hdr *b, uint8_t bits[2],
                           float *outer)
{
    const uint8_t *a = (const uint8_t *)b + b->aux_off;
    memcpy(outer, a, 4);
    bits[0] = bits[1] = 0;
    for (int c = 0; c < 16; c++)
        if ((int8_t)a[4 + c] > 0)
            bits[c >> 3] |= (uint8_t)(1u << (c & 7));
}

/* ---- rotations ---- */

static void fwht_ref(float *v, uint32_t n)
{
    for (uint32_t h = 1; h < n; h *= 2)
        for (uint32_t i = 0; i < n; i += 2 * h)
            for (uint32_t t = i; t < i + h; t++) {
                float a = v[t], b = v[t + h];
                v[t] = a + b;
                v[t + h] = a - b;
            }
}

static void fwht(float *v, uint32_t n)
{
#if defined(__x86_64__)
    if (use_simd && n >= 8) {
        janas_lamq_fwht_avx2(v, n);
        return;
    }
#elif defined(__aarch64__)
    if (use_simd && n >= 4) {
        janas_lamq_fwht_neon(v, n);
        return;
    }
#endif
    fwht_ref(v, n);
}

/* 1 / sqrt(n), the same float wherever it is used */
static float inv_sqrt(uint32_t n)
{
    return (float)(1.0 / sqrt((double)n));
}

/* a sign bit of s: 1 = +1, 0 = -1, all +1 without s */
static int plus(const uint8_t *s, uint32_t j)
{
    return !s || s[j >> 3] >> (j & 7) & 1;
}

void janas_lamq_rot_in(float *v, uint32_t n, const uint8_t *s)
{
    if (s)
        for (uint32_t j = 0; j < n; j++)
            v[j] = plus(s, j) ? v[j] : -v[j];
    fwht(v, n);
    float k = inv_sqrt(n);
    for (uint32_t j = 0; j < n; j++)
        v[j] *= k;
}

void janas_lamq_rot_out(float *v, uint32_t n, const uint8_t *s)
{
    fwht(v, n);
    float k = inv_sqrt(n);
    /* times -k is minus (v times k): the same bits as the sign after */
    for (uint32_t j = 0; j < n; j++)
        v[j] *= plus(s, j) ? k : -k;
}

/* ---- decoders ---- */

/* width bits of a little-endian bit stream of nbytes bytes from bit
   position bit, the bits past the stream read as 0 (width <= 24) */
static uint32_t stream_bits(const uint8_t *c, size_t nbytes, uint64_t bit,
                            int width)
{
    uint32_t v = 0;
    size_t by = (size_t)(bit >> 3);
    for (int k = 0; k < 4; k++)
        if (by + k < nbytes)
            v |= (uint32_t)c[by + k] << 8 * k;
    return v >> (bit & 7) & ((1u << width) - 1);
}

void janas_lamq_decode(int fmt, const uint8_t *row, uint32_t n, uint32_t j0,
                       uint32_t cnt, float *q)
{
    const float *tab = janas_lamq_table(fmt);
    size_t cb = janas_lamq_row_bytes(fmt, n) - 2; /* lm, rtr */
    int k = fmt & 0xf;                            /* rtr's bits */
    for (uint32_t t = 0; t < cnt; t++) {
        uint32_t j = j0 + t;
        switch (fmt) {
        case LAMQ_LM8:
            q[t] = tab[row[j]];
            break;
        case LAMQ_LM6:
            q[t] = tab[stream_bits(row, cb, (uint64_t)6 * j, 6)];
            break;
        case LAMQ_LM5:
            q[t] = tab[stream_bits(row, cb, (uint64_t)5 * j, 5)];
            break;
        case LAMQ_LM4:
            q[t] = tab[row[j >> 1] >> 4 * (j & 1) & 15];
            break;
        case LAMQ_RTR2:
        case LAMQ_RTR3:
        case LAMQ_RTR4: /* column j's 12-bit state at bit (n - 1 - j) k */
            q[t] = tab[stream_bits(row, cb, (uint64_t)(n - 1 - j) * k, 12)];
            break;
        case LAMQ_NVFP4R:
            q[t] = janas_lamq_e2m1[row[j >> 1] >> 4 * (j & 1) & 15] *
                   janas_lamq_e4m3[row[n / 2 + j / 16]];
            break;
        default: { /* LAMQ_BF16 */
            uint32_t u = (uint32_t)(row[2 * j] | row[2 * j + 1] << 8) << 16;
            memcpy(&q[t], &u, 4);
            break;
        }
        }
    }
}

float janas_lamq_row_scale(int fmt, const uint8_t *row, uint32_t n, float outer)
{
    if (fmt == LAMQ_NVFP4R)
        return outer;
    if (fmt == LAMQ_BF16)
        return 1.0f;
    uint16_t h;
    memcpy(&h, row + janas_lamq_row_bytes(fmt, n) - 2, 2);
    return janas_fp16_to_fp32(h);
}

void janas_lamq_unrotate_row(int fmt, const uint8_t *row, uint32_t n,
                             const uint8_t *s_in, const uint8_t *s_blk,
                             float outer, float *out)
{
    janas_lamq_decode(fmt, row, n, 0, n, out);
    if (fmt == LAMQ_BF16)
        return;
    float s = janas_lamq_row_scale(fmt, row, n, outer);
    for (uint32_t j = 0; j < n; j++)
        out[j] *= s;
    if (fmt == LAMQ_NVFP4R)
        for (uint32_t b = 0; b < n; b += 16)
            janas_lamq_rot_out(out + b, 16, s_blk);
    else
        janas_lamq_rot_out(out, n, s_in);
}

/* ---- products ---- */

/* The portable rows: 64 columns decoded at a time, then each vector. */
static void rows_ref(const struct janas_lamq_hdr *b, const uint8_t *rows,
                     float outer, const float *x, uint32_t nv, uint32_t r0,
                     uint32_t r1, float *y)
{
    uint32_t n = b->cols;
    for (uint32_t i = r0; i < r1; i++) {
        const uint8_t *c = rows + (size_t)i * b->row_bytes;
        float acc[8] = {0}, q[64];
        for (uint32_t j0 = 0; j0 < n; j0 += 64) {
            uint32_t cnt = n - j0 < 64 ? n - j0 : 64;
            janas_lamq_decode(b->fmt, c, n, j0, cnt, q);
            for (uint32_t v = 0; v < nv; v++) {
                const float *xv = x + (size_t)v * n + j0;
                float s = acc[v];
                for (uint32_t j = 0; j < cnt; j++)
                    s += q[j] * xv[j];
                acc[v] = s;
            }
        }
        float s = janas_lamq_row_scale(b->fmt, c, n, outer);
        for (uint32_t v = 0; v < nv; v++)
            y[(size_t)v * b->rows + i] = s * acc[v];
    }
}

void janas_lamq_rows(const struct janas_lamq_hdr *b, const float *xr, float *y,
                     uint32_t r0, uint32_t r1, uint32_t n_vec)
{
    const uint8_t *rows = (const uint8_t *)b + b->rows_off;
    float outer = 1.0f;
    if (b->fmt == LAMQ_NVFP4R) {
        uint8_t bits[2];
        janas_lamq_nvfp4r_aux(b, bits, &outer);
    }
    for (uint32_t v0 = 0; v0 < n_vec; v0 += 8) {
        uint32_t nv = n_vec - v0 < 8 ? n_vec - v0 : 8;
        const float *x = xr + (size_t)v0 * b->cols;
        float *yv = y + (size_t)v0 * b->rows;
#if defined(__x86_64__)
        if (use_simd && b->cols % 8 == 0) {
            const float *tab = b->fmt == LAMQ_NVFP4R ? janas_lamq_e2m1
                                                     : janas_lamq_table(b->fmt);
            janas_lamq_rows_avx2(b->fmt, rows, b->row_bytes, b->cols, tab,
                                 outer, x, b->cols, nv, r0, r1, yv, b->rows);
            continue;
        }
#elif defined(__aarch64__)
        if (use_simd && b->cols % 8 == 0) {
            const float *tab = b->fmt == LAMQ_NVFP4R ? janas_lamq_e2m1
                                                     : janas_lamq_table(b->fmt);
            janas_lamq_rows_neon(b->fmt, rows, b->row_bytes, b->cols, tab,
                                 outer, x, b->cols, nv, r0, r1, yv, b->rows);
            continue;
        }
#endif
        rows_ref(b, rows, outer, x, nv, r0, r1, yv);
    }
}

void janas_lamq_prepare(const struct janas_lamq_hdr *b, const float *x,
                        float *xr, uint32_t n_vec)
{
    uint32_t n = b->cols;
    memcpy(xr, x, (size_t)n_vec * n * sizeof(float));
    if (b->fmt == LAMQ_BF16)
        return;
    if (b->fmt == LAMQ_NVFP4R) {
        uint8_t bits[2];
        float outer;
        janas_lamq_nvfp4r_aux(b, bits, &outer);
        for (size_t j = 0; j < (size_t)n_vec * n; j += 16)
            janas_lamq_rot_in(xr + j, 16, bits);
        return;
    }
    const uint8_t *s = (const uint8_t *)b + b->s_in_off;
    for (uint32_t v = 0; v < n_vec; v++)
        janas_lamq_rot_in(xr + (size_t)v * n, n, s);
}

void janas_lamq_finish(const struct janas_lamq_hdr *b, float *y, uint32_t n_vec)
{
    if (!(b->flags & LAMQ_S_OUT))
        return;
    const uint8_t *s = (const uint8_t *)b + b->s_out_off;
    for (uint32_t v = 0; v < n_vec; v++)
        janas_lamq_rot_out(y + (size_t)v * b->rows, b->rows, s);
}

/* the rows handed out in chunks through a shared counter: a slower core
   takes fewer of them */
struct mv_job {
    const struct janas_lamq_hdr *b;
    const float *xr;
    float *y;
    uint32_t n_vec, chunk, next;
};

static void mv_run(void *arg, int tid, int n_threads)
{
    struct mv_job *j = arg;
    (void)tid;
    (void)n_threads;
    for (;;) {
        uint32_t r0 = __atomic_fetch_add(&j->next, j->chunk, __ATOMIC_RELAXED);
        if (r0 >= j->b->rows)
            break;
        uint32_t r1 = j->b->rows - r0 < j->chunk ? j->b->rows : r0 + j->chunk;
        janas_lamq_rows(j->b, j->xr, j->y, r0, r1, j->n_vec);
    }
}

void janas_lamq_matvec(const struct janas_lamq_hdr *b, struct janas_pool *pool,
                       const float *x, float *y, uint32_t n_vec)
{
    /* a dense matrix decoded into Q8_0 when the model opened (lamq_fast.c) */
    const struct janas_block_q8_0 *q = pool ? janas_lamq_fast_of(b) : NULL;
    if (q) {
        janas_lamq_fast_matvec(b, q, pool, x, y, n_vec);
        return;
    }
    size_t bytes = ((size_t)n_vec * b->cols * sizeof(float) + 63) / 64 * 64;
    float *xr = janas_aligned_alloc(64, bytes);
    if (!xr)
        abort();
    janas_lamq_prepare(b, x, xr, n_vec);
    int nt = pool ? janas_pool_active(pool) : 1;
    if (nt <= 1 || b->rows < 16) {
        janas_lamq_rows(b, xr, y, 0, b->rows, n_vec);
    } else {
        /* about 8 chunks a thread, whole groups of 8 rows */
        uint32_t chunk = (b->rows / ((uint32_t)nt * 8) + 7) / 8 * 8;
        struct mv_job job = {.b = b,
                             .xr = xr,
                             .y = y,
                             .n_vec = n_vec,
                             .chunk = chunk ? chunk : 8,
                             .next = 0};
        janas_pool_run(pool, mv_run, &job);
    }
    janas_lamq_finish(b, y, n_vec);
    janas_aligned_free(xr);
}

int janas_lamq_dense(const struct janas_lamq_hdr *b, float *w)
{
    uint32_t m = b->rows, n = b->cols;
    const uint8_t *base = (const uint8_t *)b;
    const uint8_t *s_in = b->flags & LAMQ_S_IN ? base + b->s_in_off : NULL;
    /* a dense matrix decoded into Q8_0 (lamq_fast.c), whose codes may have
       been given back: from its copy, turned back row by row */
    const struct janas_block_q8_0 *q = janas_lamq_fast_of(b);
    if (q && !(b->flags & LAMQ_S_OUT)) {
        size_t nb = n / 32;
        for (uint32_t i = 0; i < m; i++) {
            janas_dequantize(JANAS_Q8_0, q + (size_t)i * nb, w + (size_t)i * n,
                             n);
            janas_lamq_rot_out(w + (size_t)i * n, n, s_in);
        }
        return 0;
    }
    uint8_t blk[2] = {0, 0};
    float outer = 1.0f;
    if (b->fmt == LAMQ_NVFP4R)
        janas_lamq_nvfp4r_aux(b, blk, &outer);
    for (uint32_t i = 0; i < m; i++)
        janas_lamq_unrotate_row(
            b->fmt, base + b->rows_off + (size_t)i * b->row_bytes, n, s_in,
            b->fmt == LAMQ_NVFP4R ? blk : NULL, outer, w + (size_t)i * n);
    if (!(b->flags & LAMQ_S_OUT))
        return 0;
    /* out_rot: each column turned back over the rows */
    float *col = malloc(m * sizeof(float));
    if (!col)
        return -1;
    for (uint32_t j = 0; j < n; j++) {
        for (uint32_t i = 0; i < m; i++)
            col[i] = w[(size_t)i * n + j];
        janas_lamq_rot_out(col, m, base + b->s_out_off);
        for (uint32_t i = 0; i < m; i++)
            w[(size_t)i * n + j] = col[i];
    }
    free(col);
    return 0;
}
