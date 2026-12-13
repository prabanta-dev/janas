/* SPDX-License-Identifier: GPL-3.0-or-later
   Copyright (C) 2026 Maurizio Cammalleri */
/*
 * test_lamq.c - LookAtMyQuant's formats (src/llm/lamq.h): matrix blobs of
 * every format built here with random codes, scales and signs, at Qwen4's
 * widths, with and without the output's rotation, and checked:
 *  - the SIMD kernels (AVX2, NEON) against the portable ones, 1 to 8
 *    vectors (and 11: groups of 8), the rotated input to the bit;
 *  - the products against a reference in double built from the format's
 *    definition alone: each weight decoded by its own code here, the
 *    trellis's states read the other way (k bits at a time from the low
 *    end of the row, for j = n - 1 down to 0), the rotations as dense
 *    Hadamard matrices;
 *  - each weight on its own (a product with unit vectors), to the bit;
 *  - rot_out after rot_in, the identity; the FWHT against the dense one;
 *  - the checks refusing short or inconsistent blobs;
 *  - a table of three buckets (BF16, lm8, rtr3): rows and head;
 *  - the n-gram table's rows, read from a file in $TMPDIR.
 */
#include <fcntl.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "common/aligned.h"
#include "common/pool.h"
#include "llm/lamq.h"
#include "llm/lamq_tables.h"
#include "llm/quant.h"

static int failures;
#define CHECK(c, ...)                                                          \
    do {                                                                       \
        if (!(c)) {                                                            \
            fprintf(stderr, "test_lamq: FAIL: " __VA_ARGS__);                  \
            fprintf(stderr, "\n");                                             \
            failures++;                                                        \
        }                                                                      \
    } while (0)

static uint64_t rng = 0x9e3779b97f4a7c15ull;
static uint32_t rnd(void)
{
    rng ^= rng >> 12;
    rng ^= rng << 25;
    rng ^= rng >> 27;
    return (uint32_t)((rng * 0x2545f4914f6cdd1dull) >> 32);
}
/* in [-1, 1) */
static double urand(void)
{
    return rnd() / 2147483648.0 - 1.0;
}

static uint64_t up64(uint64_t n)
{
    return (n + 63) / 64 * 64;
}

static int is_rot(int fmt)
{
    return fmt != LAMQ_NVFP4R && fmt != LAMQ_BF16;
}

static const char *fmt_name(int fmt)
{
    switch (fmt) {
    case LAMQ_LM4:
        return "lm4";
    case LAMQ_LM5:
        return "lm5";
    case LAMQ_LM6:
        return "lm6";
    case LAMQ_LM8:
        return "lm8";
    case LAMQ_RTR2:
        return "rtr2";
    case LAMQ_RTR3:
        return "rtr3";
    case LAMQ_RTR4:
        return "rtr4";
    case LAMQ_NVFP4R:
        return "nvfp4r";
    }
    return "bf16";
}

static const int FMTS[] = {LAMQ_LM4,  LAMQ_LM5,    LAMQ_LM6,
                           LAMQ_LM8,  LAMQ_RTR2,   LAMQ_RTR3,
                           LAMQ_RTR4, LAMQ_NVFP4R, LAMQ_BF16};
#define N_FMTS (int)(sizeof FMTS / sizeof *FMTS)

/* ---- the format, written again from its definition ---- */

static double half(uint16_t h)
{
    int e = h >> 10 & 31, f = h & 1023;
    double v = e == 0 ? ldexp(f, -24) : ldexp(1024 + f, e - 25);
    return h & 0x8000 ? -v : v;
}

static double e4m3(uint8_t b)
{
    int e = b >> 3 & 15, f = b & 7;
    double v = (b & 0x7f) == 0x7f ? 0
               : e == 0           ? f / 8.0 / 64
                                  : (1 + f / 8.0) * ldexp(1, e - 7);
    return b & 0x80 ? -v : v;
}

static double e2m1(int c)
{
    static const double v[8] = {0, 0.5, 1, 1.5, 2, 3, 4, 6};
    return c & 8 ? -v[c & 7] : v[c & 7];
}

static int hsign(uint32_t r, uint32_t c)
{
    return __builtin_popcount(r & c) & 1 ? -1 : 1;
}

static int sbit(const uint8_t *s, uint32_t j)
{
    return s[j >> 3] >> (j & 7) & 1 ? 1 : -1;
}

/* The trellis's states as the format's own test reads them: the row one
   big integer, k bits taken from its low end for j = n - 1 down to 0, then
   the states forward from state 0. */
static void rtr_states(const uint8_t *row, uint32_t n, int k, uint32_t *st)
{
    uint32_t *sym = malloc(n * sizeof(uint32_t));
    uint64_t bit = 0;
    for (uint32_t j = n; j-- > 0;) {
        uint32_t s = 0;
        for (int b = 0; b < k; b++, bit++)
            s |= (uint32_t)(row[bit >> 3] >> (bit & 7) & 1) << b;
        sym[j] = s;
    }
    uint32_t s = 0;
    for (uint32_t j = 0; j < n; j++) {
        s = ((s << k) | sym[j]) & 4095;
        st[j] = s;
    }
    free(sym);
}

/* the table's value of each column (E2M1 times E4M3 for nvfp4r, the value
   for bf16), before the row's scale */
static void ref_codes(int fmt, const uint8_t *row, uint32_t n, double *q)
{
    uint32_t *st = malloc(n * sizeof(uint32_t));
    if (fmt >= LAMQ_RTR2 && fmt <= LAMQ_RTR4)
        rtr_states(row, n, fmt & 0xf, st);
    for (uint32_t j = 0; j < n; j++) {
        switch (fmt) {
        case LAMQ_LM8:
            q[j] = lamq_lm8[row[j]];
            break;
        case LAMQ_LM6: {
            const uint8_t *b = row + 3 * (j / 4);
            uint32_t v = b[0] | b[1] << 8 | b[2] << 16;
            q[j] = lamq_lm6[v >> 6 * (j % 4) & 63];
            break;
        }
        case LAMQ_LM5: { /* u32 words, one zero word after them */
            uint32_t bp = 5 * j, w0, w1 = 0;
            memcpy(&w0, row + 4 * (bp >> 5), 4);
            if ((bp >> 5) + 1 < 5 * n / 32)
                memcpy(&w1, row + 4 * ((bp >> 5) + 1), 4);
            uint64_t pair = w0 | (uint64_t)w1 << 32;
            q[j] = lamq_lm5[pair >> (bp & 31) & 31];
            break;
        }
        case LAMQ_LM4:
            q[j] = lamq_lm4[j % 2 ? row[j / 2] >> 4 : row[j / 2] & 15];
            break;
        case LAMQ_RTR2:
            q[j] = lamq_rtr2[st[j]];
            break;
        case LAMQ_RTR3:
            q[j] = lamq_rtr3[st[j]];
            break;
        case LAMQ_RTR4:
            q[j] = lamq_rtr4[st[j]];
            break;
        case LAMQ_NVFP4R:
            q[j] = e2m1(j % 2 ? row[j / 2] >> 4 : row[j / 2] & 15) *
                   e4m3(row[n / 2 + j / 16]);
            break;
        default: {
            uint32_t u = (uint32_t)(row[2 * j] | row[2 * j + 1] << 8) << 16;
            float f;
            memcpy(&f, &u, 4);
            q[j] = f;
        }
        }
    }
    free(st);
}

static double ref_scale(const struct janas_lamq_hdr *h, const uint8_t *row)
{
    if (h->fmt == LAMQ_NVFP4R) {
        float outer;
        memcpy(&outer, (const uint8_t *)h + h->aux_off, 4);
        return outer;
    }
    if (h->fmt == LAMQ_BF16)
        return 1;
    uint16_t s;
    memcpy(&s, row + h->row_bytes - 2, 2);
    return half(s);
}

/* row i of the blob, scaled, in the rotated basis */
static void ref_row(const struct janas_lamq_hdr *h, uint32_t i, double *q)
{
    const uint8_t *row =
        (const uint8_t *)h + h->rows_off + (size_t)i * h->row_bytes;
    ref_codes(h->fmt, row, h->cols, q);
    double s = ref_scale(h, row);
    for (uint32_t j = 0; j < h->cols; j++)
        q[j] *= s;
}

/* xr of x: the dense rotation of the format */
static void ref_rotate(const struct janas_lamq_hdr *h, const float *x,
                       double *xr)
{
    uint32_t n = h->cols;
    const uint8_t *b = (const uint8_t *)h;
    if (h->fmt == LAMQ_BF16) {
        for (uint32_t j = 0; j < n; j++)
            xr[j] = x[j];
    } else if (h->fmt == LAMQ_NVFP4R) {
        const int8_t *sb = (const int8_t *)(b + h->aux_off + 4);
        for (uint32_t o = 0; o < n; o += 16)
            for (uint32_t r = 0; r < 16; r++) {
                double s = 0;
                for (uint32_t c = 0; c < 16; c++)
                    s += hsign(r, c) * sb[c] * (double)x[o + c];
                xr[o + r] = s / 4;
            }
    } else {
        const uint8_t *s = b + h->s_in_off;
        for (uint32_t r = 0; r < n; r++) {
            double a = 0;
            for (uint32_t c = 0; c < n; c++)
                a += hsign(r, c) * sbit(s, c) * (double)x[c];
            xr[r] = a / sqrt(n);
        }
    }
}

/* y = W x for nv vectors, in double; *frob the Frobenius norm of W */
static void ref_matvec(const struct janas_lamq_hdr *h, const float *x,
                       uint32_t nv, double *y, double *frob)
{
    uint32_t m = h->rows, n = h->cols;
    double *wq = malloc((size_t)m * n * sizeof(double));
    double *xr = malloc((size_t)nv * n * sizeof(double));
    double *yp = malloc(m * sizeof(double));
    double f = 0;
    for (uint32_t i = 0; i < m; i++) {
        ref_row(h, i, wq + (size_t)i * n);
        for (uint32_t j = 0; j < n; j++)
            f += wq[(size_t)i * n + j] * wq[(size_t)i * n + j];
    }
    *frob = sqrt(f);
    for (uint32_t v = 0; v < nv; v++)
        ref_rotate(h, x + (size_t)v * n, xr + (size_t)v * n);
    for (uint32_t v = 0; v < nv; v++) {
        for (uint32_t i = 0; i < m; i++) {
            double s = 0;
            for (uint32_t j = 0; j < n; j++)
                s += wq[(size_t)i * n + j] * xr[(size_t)v * n + j];
            yp[i] = s;
        }
        for (uint32_t i = 0; i < m; i++) {
            if (!(h->flags & LAMQ_S_OUT)) {
                y[(size_t)v * m + i] = yp[i];
                continue;
            }
            const uint8_t *so = (const uint8_t *)h + h->s_out_off;
            double s = 0;
            for (uint32_t k = 0; k < m; k++)
                s += hsign(i, k) * yp[k];
            y[(size_t)v * m + i] = sbit(so, i) * s / sqrt(m);
        }
    }
    free(wq);
    free(xr);
    free(yp);
}

/* row i in the input's basis: what a table's lookup gives */
static void ref_unrot(const struct janas_lamq_hdr *h, uint32_t i, double *out)
{
    uint32_t n = h->cols;
    double *q = malloc(n * sizeof(double));
    ref_row(h, i, q);
    const uint8_t *b = (const uint8_t *)h;
    for (uint32_t c = 0; c < n; c++) {
        double s = 0;
        if (h->fmt == LAMQ_BF16) {
            s = q[c];
        } else if (h->fmt == LAMQ_NVFP4R) {
            const int8_t *sb = (const int8_t *)(b + h->aux_off + 4);
            uint32_t o = c / 16 * 16;
            for (uint32_t r = 0; r < 16; r++)
                s += hsign(r, c % 16) * q[o + r];
            s = s * sb[c % 16] / 4;
        } else {
            for (uint32_t r = 0; r < n; r++)
                s += hsign(r, c) * q[r];
            s = s * sbit(b + h->s_in_off, c) / sqrt(n);
        }
        out[c] = s;
    }
    free(q);
}

/* ---- blobs ---- */

/* m rows of n columns of fmt, random; out_rot only for lm and rtr */
static uint8_t *make_blob(int fmt, uint32_t m, uint32_t n, int out_rot,
                          uint64_t *size)
{
    uint32_t rb = janas_lamq_row_bytes(fmt, n);
    struct janas_lamq_hdr h = {.magic = LAMQ_MAGIC,
                               .fmt = (uint8_t)fmt,
                               .rows = m,
                               .cols = n,
                               .row_bytes = rb};
    uint64_t off = 64;
    if (is_rot(fmt)) {
        h.flags = LAMQ_S_IN;
        h.s_in_off = off;
        off += up64((n + 7) / 8);
        if (out_rot) {
            h.flags |= LAMQ_S_OUT;
            h.s_out_off = off;
            off += up64((m + 7) / 8);
        }
    }
    if (fmt == LAMQ_NVFP4R) {
        h.aux_off = off;
        off += 64;
    }
    h.rows_off = off;
    h.total_bytes = off + (uint64_t)m * rb;
    uint8_t *b = janas_aligned_alloc(64, up64(h.total_bytes));
    memset(b, 0, up64(h.total_bytes));
    memcpy(b, &h, sizeof(h));
    if (h.flags & LAMQ_S_IN)
        for (uint32_t i = 0; i < (n + 7) / 8; i++)
            b[h.s_in_off + i] = (uint8_t)rnd();
    if (h.flags & LAMQ_S_OUT)
        for (uint32_t i = 0; i < (m + 7) / 8; i++)
            b[h.s_out_off + i] = (uint8_t)rnd();
    if (fmt == LAMQ_NVFP4R) {
        float outer = (float)(0.001 + 0.01 * fabs(urand()));
        memcpy(b + h.aux_off, &outer, 4);
        for (int c = 0; c < 16; c++)
            b[h.aux_off + 4 + c] = (uint8_t)(rnd() & 1 ? 1 : -1);
    }
    for (uint32_t i = 0; i < m; i++) {
        uint8_t *row = b + off + (size_t)i * rb;
        if (fmt == LAMQ_BF16) {
            for (uint32_t j = 0; j < n; j++) {
                float f = (float)urand();
                uint32_t u;
                memcpy(&u, &f, 4);
                row[2 * j] = (uint8_t)(u >> 16);
                row[2 * j + 1] = (uint8_t)(u >> 24);
            }
            continue;
        }
        for (uint32_t j = 0; j < rb; j++)
            row[j] = (uint8_t)rnd();
        if (fmt == LAMQ_NVFP4R) { /* scales from 2^-6 to 2^3, signed */
            for (uint32_t k = 0; k < n / 16; k++)
                row[n / 2 + k] =
                    (uint8_t)(0x08 + rnd() % 0x48) | (rnd() & 0x80);
        } else {
            uint16_t s = janas_fp32_to_fp16((float)(0.02 + 0.1 * urand()));
            memcpy(row + rb - 2, &s, 2);
        }
    }
    *size = h.total_bytes;
    return b;
}

static double norm2(const float *x, uint32_t n)
{
    double s = 0;
    for (uint32_t j = 0; j < n; j++)
        s += (double)x[j] * x[j];
    return sqrt(s);
}

/* ---- matrices ---- */

static double worst_ref, worst_simd; /* error / tolerance, reported */

static void one_matrix(int fmt, uint32_t m, uint32_t n, int out_rot,
                       struct janas_pool *pool, int simd)
{
    const char *f = fmt_name(fmt);
    uint64_t size;
    uint8_t *blob = make_blob(fmt, m, n, out_rot, &size);
    const struct janas_lamq_hdr *h = janas_lamq_check(blob, size);
    CHECK(h, "%s %ux%u: blob refused", f, m, n);
    if (!h) {
        janas_aligned_free(blob);
        return;
    }
    enum { NV = 11 };
    float *x = malloc((size_t)NV * n * sizeof(float));
    float *xs = malloc((size_t)NV * n * sizeof(float));
    float *xv = malloc((size_t)NV * n * sizeof(float));
    float *ya = malloc((size_t)NV * m * sizeof(float));
    float *yb = malloc((size_t)NV * m * sizeof(float));
    double *ref = malloc((size_t)8 * m * sizeof(double));
    double *q = malloc(n * sizeof(double));
    double *rown = malloc(m * sizeof(double));
    for (size_t j = 0; j < (size_t)NV * n; j++)
        x[j] = (float)urand();
    for (uint32_t i = 0; i < m; i++) {
        ref_row(h, i, q);
        double s = 0;
        for (uint32_t j = 0; j < n; j++)
            s += q[j] * q[j];
        rown[i] = sqrt(s);
    }

    /* the portable path against the reference, the whole product */
    double frob;
    ref_matvec(h, x, 8, ref, &frob);
    for (int path = 0; path <= simd; path++) {
        janas_lamq_simd(path);
        for (uint32_t nv = 1; nv <= 8; nv++) {
            janas_lamq_matvec(h, NULL, x, ya, nv);
            for (uint32_t v = 0; v < nv; v++) {
                double tol = 1e-5 * norm2(x + (size_t)v * n, n) * frob, e = 0;
                for (uint32_t i = 0; i < m; i++) {
                    double d =
                        fabs(ya[(size_t)v * m + i] - ref[(size_t)v * m + i]);
                    e = d > e ? d : e;
                }
                CHECK(e <= tol,
                      "%s %ux%u rot %d %s nv %u v %u: %g from the "
                      "reference (tolerance %g)",
                      f, m, n, out_rot, path ? "simd" : "portable", nv, v, e,
                      tol);
                if (e / tol > worst_ref)
                    worst_ref = e / tol;
            }
        }
        /* on a pool: the same bits as on the caller alone */
        janas_lamq_matvec(h, NULL, x, ya, 8);
        janas_lamq_matvec(h, pool, x, yb, 8);
        CHECK(!memcmp(ya, yb, (size_t)8 * m * sizeof(float)),
              "%s %ux%u: the pool's product differs", f, m, n);
    }

    if (simd) {
        /* the rotated input: the same bits on both paths */
        janas_lamq_simd(0);
        janas_lamq_prepare(h, x, xs, NV);
        janas_lamq_simd(1);
        janas_lamq_prepare(h, x, xv, NV);
        CHECK(!memcmp(xs, xv, (size_t)NV * n * sizeof(float)),
              "%s %ux%u: prepare differs between the paths", f, m, n);
        for (uint32_t nv = 1; nv <= 8; nv++) {
            janas_lamq_simd(0);
            janas_lamq_rows(h, xs, ya, 0, m, nv);
            janas_lamq_simd(1);
            janas_lamq_rows(h, xs, yb, 0, m, nv);
            for (uint32_t v = 0; v < nv; v++) {
                double xn = norm2(xs + (size_t)v * n, n);
                for (uint32_t i = 0; i < m; i++) {
                    double d =
                        fabs(ya[(size_t)v * m + i] - yb[(size_t)v * m + i]);
                    double tol = 1e-5 * rown[i] * xn;
                    CHECK(d <= tol,
                          "%s %ux%u nv %u: row %u simd %g portable "
                          "%g",
                          f, m, n, nv, i, yb[(size_t)v * m + i],
                          ya[(size_t)v * m + i]);
                    if (tol > 0 && d / tol > worst_simd)
                        worst_simd = d / tol;
                }
            }
        }
    }
    /* 11 vectors: a group of 8 and one of 3, each as on its own; a range
       of rows as in the whole */
    janas_lamq_simd(simd);
    janas_lamq_prepare(h, x, xs, NV);
    janas_lamq_rows(h, xs, ya, 0, m, NV);
    janas_lamq_rows(h, xs, yb, 0, m, 8);
    CHECK(!memcmp(ya, yb, (size_t)8 * m * sizeof(float)),
          "%s: 11 vectors, the first 8", f);
    janas_lamq_rows(h, xs + (size_t)8 * n, yb, 0, m, 3);
    CHECK(!memcmp(ya + (size_t)8 * m, yb, (size_t)3 * m * sizeof(float)),
          "%s: 11 vectors, the last 3", f);
    janas_lamq_rows(h, xs, ya, 0, m, 2);
    for (size_t i = 0; i < (size_t)NV * m; i++)
        yb[i] = -1.0f;
    janas_lamq_rows(h, xs, yb, 3, m - 5, 2);
    int same = 1;
    for (uint32_t v = 0; v < 2; v++)
        for (uint32_t i = 0; i < m; i++) {
            float want = i >= 3 && i < m - 5 ? ya[(size_t)v * m + i] : -1.0f;
            same &= !memcmp(&yb[(size_t)v * m + i], &want, 4);
        }
    CHECK(same, "%s: rows 3 .. m - 5 alone", f);

    /* every weight on its own: unit vectors in the rotated basis give
       scale times the table's value, exactly (small widths: each column
       is a product) */
    if (n <= 512)
        for (int path = 0; path <= simd; path++) {
            janas_lamq_simd(path);
            int bad = 0;
            memset(xs, 0, (size_t)8 * n * sizeof(float));
            for (uint32_t j = 0; j < n && !bad; j += 8) {
                uint32_t nv = n - j < 8 ? n - j : 8;
                for (uint32_t v = 0; v < nv; v++)
                    xs[(size_t)v * n + j + v] = 1.0f;
                janas_lamq_rows(h, xs, ya, 0, m, nv);
                for (uint32_t v = 0; v < nv; v++)
                    xs[(size_t)v * n + j + v] = 0.0f;
                for (uint32_t i = 0; i < m && !bad; i++) {
                    const uint8_t *row = (const uint8_t *)h + h->rows_off +
                                         (size_t)i * h->row_bytes;
                    ref_codes(fmt, row, n, q);
                    float s = (float)ref_scale(h, row);
                    for (uint32_t v = 0; v < nv; v++) {
                        /* == : a code of -0 sums to +0 */
                        float want = s * (float)q[j + v];
                        if (ya[(size_t)v * m + i] != want) {
                            CHECK(0, "%s %ux%u %s: weight (%u, %u) %g, not %g",
                                  f, m, n, path ? "simd" : "portable", i, j + v,
                                  ya[(size_t)v * m + i], want);
                            bad = 1;
                        }
                    }
                }
            }
        }
    janas_lamq_simd(simd);
    free(x);
    free(xs);
    free(xv);
    free(ya);
    free(yb);
    free(ref);
    free(q);
    free(rown);
    janas_aligned_free(blob);
}

/* ---- rotations ---- */

static void rotations(int simd)
{
    for (uint32_t n = 16; n <= 8192; n *= 2) {
        float *x = malloc(n * sizeof(float)), *a = malloc(n * sizeof(float));
        float *b = malloc(n * sizeof(float));
        uint8_t *s = malloc(n / 8);
        for (uint32_t j = 0; j < n; j++)
            x[j] = (float)urand();
        for (uint32_t j = 0; j < n / 8; j++)
            s[j] = (uint8_t)rnd();
        double xn = norm2(x, n);
        for (int path = 0; path <= simd; path++) {
            janas_lamq_simd(path);
            memcpy(a, x, n * sizeof(float));
            janas_lamq_rot_in(a, n, s);
            if (path) {
                memcpy(b, x, n * sizeof(float));
                janas_lamq_simd(0);
                janas_lamq_rot_in(b, n, s);
                janas_lamq_simd(1);
                CHECK(!memcmp(a, b, n * sizeof(float)),
                      "rot_in %u: simd and portable differ", n);
                memcpy(b, x, n * sizeof(float));
                janas_lamq_rot_out(b, n, s);
                float *c = malloc(n * sizeof(float));
                memcpy(c, x, n * sizeof(float));
                janas_lamq_simd(0);
                janas_lamq_rot_out(c, n, s);
                janas_lamq_simd(1);
                CHECK(!memcmp(b, c, n * sizeof(float)),
                      "rot_out %u: simd and portable differ", n);
                free(c);
            }
            if (n <= 2048) { /* the dense one */
                double e = 0;
                for (uint32_t r = 0; r < n; r++) {
                    double t = 0;
                    for (uint32_t c = 0; c < n; c++)
                        t += hsign(r, c) * sbit(s, c) * (double)x[c];
                    t /= sqrt(n);
                    e = fmax(e, fabs(t - a[r]));
                }
                CHECK(e <= 1e-5 * xn, "rot_in %u: %g from the dense one", n, e);
            }
            janas_lamq_rot_out(a, n, s);
            double e = 0;
            for (uint32_t j = 0; j < n; j++)
                e = fmax(e, fabs((double)a[j] - x[j]));
            CHECK(e <= 1e-5 * xn, "rot_out(rot_in) %u: %g from x", n, e);
        }
        free(x);
        free(a);
        free(b);
        free(s);
    }
}

/* ---- the checks ---- */

static void refusals(void)
{
    uint64_t size;
    uint8_t *b = make_blob(LAMQ_RTR3, 64, 512, 1, &size);
    struct janas_lamq_hdr *h = (struct janas_lamq_hdr *)b, save = *h;
    CHECK(janas_lamq_check(b, size), "a sound blob refused");
    CHECK(!janas_lamq_check(b, size - 1), "a short blob taken");
    CHECK(!janas_lamq_check(b, 63), "a header cut short taken");
    CHECK(!janas_lamq_check(b + 8, size - 8), "a blob out of place taken");
#define BAD(what, change)                                                      \
    do {                                                                       \
        change;                                                                \
        CHECK(!janas_lamq_check(b, size), "taken: " what);                     \
        *h = save;                                                             \
    } while (0)
    BAD("another magic", h->magic++);
    BAD("an unknown format", h->fmt = 7);
    BAD("another row size", h->row_bytes++);
    BAD("the wrong format's rows", h->fmt = LAMQ_RTR4);
    BAD("no rows", h->rows = 0);
    BAD("a row too many", h->rows++);
    BAD("rows past the end", h->rows_off += 64);
    BAD("rows not aligned", h->rows_off += 4);
    BAD("s_in not aligned", h->s_in_off += 1);
    BAD("s_in in the header", h->s_in_off = 0);
    BAD("s_out past the end", h->s_out_off = size);
    BAD("no s_in", h->flags = LAMQ_S_OUT);
    BAD("an unknown flag", h->flags |= 4);
    BAD("total past the bytes", h->total_bytes = size + 64);
    BAD("s_out on 48 rows", h->rows = 48);
    janas_aligned_free(b);

    b = make_blob(LAMQ_LM6, 8, 100, 0, &size); /* not a power of two */
    CHECK(!janas_lamq_check(b, size), "lm6 of 100 columns taken");
    janas_aligned_free(b);
    CHECK(janas_lamq_row_bytes(LAMQ_LM5, 48) == 0, "lm5 of 48 columns");
    CHECK(janas_lamq_row_bytes(LAMQ_RTR3, 16) == 0, "rtr3 of 16 columns");
    CHECK(janas_lamq_row_bytes(LAMQ_RTR2, 16) == 4 + 2, "rtr2 of 16");
    CHECK(janas_lamq_row_bytes(LAMQ_NVFP4R, 24) == 0, "nvfp4r of 24");
    CHECK(janas_lamq_row_bytes(0x40, 128) == 0, "an unknown format's rows");
    CHECK(janas_lamq_row_bytes(LAMQ_LM4, 128) == 66, "the PLE's lm4 row");
    CHECK(janas_lamq_row_bytes(LAMQ_LM6, 128) == 98, "the PLE's lm6 row");
    CHECK(janas_lamq_row_bytes(LAMQ_RTR3, 128) == 50, "the PLE's rtr3 row");
    CHECK(janas_lamq_row_bytes(LAMQ_RTR2, 128) == 34, "the PLE's rtr2 row");

    b = make_blob(LAMQ_NVFP4R, 8, 256, 0, &size);
    h = (struct janas_lamq_hdr *)b;
    CHECK(janas_lamq_check(b, size), "a sound nvfp4r refused");
    b[h->aux_off + 4 + 5] = 2;
    CHECK(!janas_lamq_check(b, size), "an s_blk of 2 taken");
    b[h->aux_off + 4 + 5] = 1;
    h->flags = LAMQ_S_IN;
    CHECK(!janas_lamq_check(b, size), "an nvfp4r with s_in taken");
    janas_aligned_free(b);
}

/* ---- tables ---- */

static void table(struct janas_pool *pool)
{
    enum { W = 256, NB = 3, NR = 22, NVH = 3 };
    static const int fmt[NB] = {LAMQ_BF16, LAMQ_LM8, LAMQ_RTR3};
    static const uint32_t cnt[NB] = {5, 7, 10};
    uint32_t perm[NR];
    for (uint32_t r = 0; r < NR; r++)
        perm[r] = r;
    for (uint32_t r = NR - 1; r > 0; r--) {
        uint32_t k = rnd() % (r + 1), t = perm[r];
        perm[r] = perm[k];
        perm[k] = t;
    }
    uint8_t *blob[NB];
    uint64_t bsize[NB];
    struct janas_lamq_table t = {
        .magic = LAMQ_MAGIC, .n_rows = NR, .width = W, .n_buckets = NB};
    uint64_t off = up64(sizeof(t));
    t.bucket_of_off = off;
    off += up64(NR);
    t.local_off = off;
    off += up64(NR * 4);
    for (int k = 0; k < NB; k++) {
        blob[k] = make_blob(fmt[k], cnt[k], W, 0, &bsize[k]);
        t.bucket_rows[k] = cnt[k];
        t.rows_off[k] = off;
        off += up64(cnt[k] * 4);
        t.bucket_off[k] = off;
        off += up64(bsize[k]);
    }
    t.total_bytes = off;
    uint8_t *p = janas_aligned_alloc(64, off);
    memset(p, 0, off);
    memcpy(p, &t, sizeof(t));
    int32_t *local = (int32_t *)(p + t.local_off);
    for (uint32_t k = 0, at = 0; k < NB; k++) {
        int32_t *rows = (int32_t *)(p + t.rows_off[k]);
        for (uint32_t i = 0; i < cnt[k]; i++, at++) {
            rows[i] = (int32_t)perm[at];
            p[t.bucket_of_off + perm[at]] = (uint8_t)k;
            local[perm[at]] = (int32_t)i;
        }
        memcpy(p + t.bucket_off[k], blob[k], bsize[k]);
    }
    const struct janas_lamq_table *tt = janas_lamq_table_check(p, off);
    CHECK(tt, "the table refused");
    if (tt) {
        double ref[W], y[NVH * 10], frob;
        float out[W], x[NVH * W], logits[NVH * NR];
        for (uint32_t r = 0; r < NR; r++) {
            uint32_t k = p[t.bucket_of_off + r];
            const struct janas_lamq_hdr *b =
                (const void *)(p + t.bucket_off[k]);
            ref_unrot(b, (uint32_t)local[r], ref);
            janas_lamq_table_row(tt, r, out);
            double e = 0, nr = 0;
            for (int j = 0; j < W; j++) {
                e = fmax(e, fabs(out[j] - ref[j]));
                nr += ref[j] * ref[j];
            }
            CHECK(e <= 1e-5 * sqrt(nr), "table row %u (%s): %g off", r,
                  fmt_name(fmt[k]), e);
        }
        for (int j = 0; j < NVH * W; j++)
            x[j] = (float)urand();
        janas_lamq_table_head(tt, pool, x, logits, NVH);
        for (uint32_t k = 0; k < NB; k++) {
            const struct janas_lamq_hdr *b =
                (const void *)(p + t.bucket_off[k]);
            const int32_t *rows = (const int32_t *)(p + t.rows_off[k]);
            ref_matvec(b, x, NVH, y, &frob);
            for (uint32_t v = 0; v < NVH; v++)
                for (uint32_t i = 0; i < cnt[k]; i++) {
                    double d =
                        fabs(logits[v * NR + rows[i]] - y[v * cnt[k] + i]);
                    CHECK(d <= 1e-5 * frob * norm2(x + v * W, W),
                          "head: logit %d of vector %u %g off", rows[i], v, d);
                }
        }
    }
    /* a row in two buckets, a bucket of the wrong width */
    local[perm[0]] = 1;
    CHECK(!janas_lamq_table_check(p, off), "a table with a bad local taken");
    local[perm[0]] = 0;
    CHECK(janas_lamq_table_check(p, off), "the table refused after repair");
    CHECK(!janas_lamq_table_check(p, off - 1), "a short table taken");
    ((struct janas_lamq_table *)p)->width = 128;
    CHECK(!janas_lamq_table_check(p, off), "a table of another width taken");
    janas_aligned_free(p);
    for (int k = 0; k < NB; k++)
        janas_aligned_free(blob[k]);
}

/* ---- the n-gram table ---- */

static void ple(void)
{
    enum { W = 128, NB = 4, NR = 10000, BLK = 4096, BASE = 100 };
    static const int fmt[NB] = {LAMQ_LM4, LAMQ_RTR2, LAMQ_LM6, LAMQ_RTR3};
    const uint32_t nblk = (NR + BLK - 1) / BLK;
    struct janas_lamq_ple p = {.magic = LAMQ_MAGIC,
                               .n_rows = NR,
                               .width = W,
                               .n_buckets = NB,
                               .block_rows = BLK,
                               .n_blk = nblk};
    uint8_t *id = malloc(NR);
    uint32_t count[NB] = {0};
    for (uint32_t r = 0; r < NR; r++) {
        id[r] = (uint8_t)(rnd() % NB);
        count[id[r]]++;
    }
    uint64_t data = 0;
    for (int k = 0; k < NB; k++) {
        p.fmt[k] = (uint8_t)fmt[k];
        p.row_bytes[k] = janas_lamq_row_bytes(fmt[k], W);
        p.byte_off[k] = data;
        data += (uint64_t)count[k] * p.row_bytes[k];
    }
    uint64_t off = up64(sizeof(p));
    p.s_in_off = off;
    off += up64(NB * W / 8);
    p.bucket_id_off = off;
    off += up64(NR);
    p.prefix_off = off;
    off += up64((uint64_t)nblk * NB * 4);
    p.data_off = off;
    p.total_bytes = off + data;
    uint8_t *f = calloc(1, p.total_bytes);
    memcpy(f, &p, sizeof(p));
    for (int j = 0; j < NB * W / 8; j++)
        f[p.s_in_off + j] = (uint8_t)rnd();
    memcpy(f + p.bucket_id_off, id, NR);
    uint32_t *prefix = (uint32_t *)(f + p.prefix_off), seen[NB] = {0};
    for (uint32_t r = 0; r < NR; r++) {
        if (r % BLK == 0)
            memcpy(prefix + (size_t)(r / BLK) * NB, seen, sizeof(seen));
        seen[id[r]]++;
    }
    /* the rows: random codes, a half scale */
    for (int k = 0; k < NB; k++)
        for (uint32_t i = 0; i < count[k]; i++) {
            uint8_t *row =
                f + p.data_off + p.byte_off[k] + (uint64_t)i * p.row_bytes[k];
            for (uint32_t j = 0; j < p.row_bytes[k] - 2; j++)
                row[j] = (uint8_t)rnd();
            uint16_t s = janas_fp32_to_fp16((float)(0.5 + urand() * 0.4));
            memcpy(row + p.row_bytes[k] - 2, &s, 2);
        }

    const char *dir = getenv("TMPDIR");
    if (!dir || !*dir)
        dir = getenv("TEMP");
    char path[512];
    snprintf(path, sizeof(path), "%s/janas_test_lamq_%d.bin",
             dir && *dir ? dir : ".", (int)getpid());
    int fd = open(path, O_RDWR | O_CREAT | O_TRUNC, 0600);
    CHECK(fd >= 0, "cannot write %s: set TMPDIR", path);
    if (fd < 0) {
        free(f);
        free(id);
        return;
    }
    uint8_t junk[BASE];
    memset(junk, 0x5a, BASE);
    CHECK(write(fd, junk, BASE) == BASE &&
              write(fd, f, p.total_bytes) == (ssize_t)p.total_bytes,
          "writing %s", path);
    const struct janas_lamq_ple *hp = (const void *)f;
    float out[W];
    double ref[W], q[W];
    int bad = 0;
    for (uint32_t r = 0; r < NR && bad<5; r += r % BLK> BLK - 20 ? 1 : 3) {
        uint32_t k = id[r], loc = 0;
        for (uint32_t s = 0; s < r; s++) /* its place, counted from 0 */
            loc += id[s] == k;
        const uint8_t *row =
            f + p.data_off + p.byte_off[k] + (uint64_t)loc * p.row_bytes[k];
        ref_codes(fmt[k], row, W, q);
        uint16_t sh;
        memcpy(&sh, row + p.row_bytes[k] - 2, 2);
        const uint8_t *s = f + p.s_in_off + k * W / 8;
        double nr = 0;
        for (int c = 0; c < W; c++) {
            double a = 0;
            for (int j = 0; j < W; j++)
                a += hsign(j, c) * q[j] * half(sh);
            ref[c] = a * sbit(s, c) / sqrt(W);
            nr += ref[c] * ref[c];
        }
        int rc = janas_lamq_ple_row(hp, f + p.bucket_id_off, prefix,
                                    f + p.s_in_off, fd, BASE, r, out);
        double e = 0;
        for (int c = 0; c < W; c++)
            e = fmax(e, fabs(out[c] - ref[c]));
        if (rc != 0 || e > 1e-5 * sqrt(nr)) {
            CHECK(0, "PLE row %u (%s): rc %d, %g off", r, fmt_name(fmt[k]), rc,
                  e);
            bad++;
        }
        /* the same row from the table in memory (fd < 0): the same bits */
        float mem[W];
        int rm =
            janas_lamq_ple_row(hp, f + p.bucket_id_off, prefix, f + p.s_in_off,
                               -1, (uint64_t)(uintptr_t)f, r, mem);
        if (rm != 0 || memcmp(mem, out, sizeof(mem)) != 0) {
            CHECK(0, "PLE row %u from memory: rc %d, other bits", r, rm);
            bad++;
        }
    }
    CHECK(janas_lamq_ple_row(hp, f + p.bucket_id_off, prefix, f + p.s_in_off,
                             fd, BASE, NR, out) != 0,
          "a PLE row past the end read");
    CHECK(janas_lamq_ple_row(hp, f + p.bucket_id_off, prefix, f + p.s_in_off,
                             fd, (uint64_t)1 << 40, 0, out) != 0,
          "a PLE row past the file read");
    close(fd);
    unlink(path);
    free(f);
    free(id);
}

int main(void)
{
    int simd = janas_lamq_simd(-1);
    printf("test_lamq: kernels %s\n", simd ? "SIMD (AVX2 or NEON) and portable"
                                           : "portable (no SIMD here)");
    struct janas_pool *pool = janas_pool_create(3, NULL);
    CHECK(pool, "no pool");
    static const uint32_t ns[] = {128, 512, 2048, 4096};
    for (int f = 0; f < N_FMTS; f++)
        for (int k = 0; k < 4; k++) {
            one_matrix(FMTS[f], 48, ns[k], 0, pool, simd);
            if (is_rot(FMTS[f]))
                one_matrix(FMTS[f], 64, ns[k], 1, pool, simd);
        }
    /* the smallest widths each format takes */
    one_matrix(LAMQ_LM6, 8, 4, 0, pool, simd);
    one_matrix(LAMQ_LM4, 8, 2, 0, pool, simd);
    one_matrix(LAMQ_RTR2, 8, 16, 1, pool, simd);
    one_matrix(LAMQ_NVFP4R, 8, 16, 0, pool, simd);
    one_matrix(LAMQ_BF16, 8, 3, 0, pool, simd);
    printf("test_lamq: worst error / tolerance: %.3f against the reference, "
           "%.3f simd against portable\n",
           worst_ref, worst_simd);
    rotations(simd);
    refusals();
    table(pool);
    ple();
    janas_pool_destroy(pool);
    if (failures) {
        printf("test_lamq: %d FAILED\n", failures);
        return 1;
    }
    printf("test_lamq: ok\n");
    return 0;
}
