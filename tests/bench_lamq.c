/* SPDX-License-Identifier: GPL-3.0-or-later
   Copyright (C) 2026 Maurizio Cammalleri */
/*
 * bench_lamq.c - the products of LookAtMyQuant's formats (src/llm/lamq.h)
 * on Qwen4's shapes, 2048 x 2048 and 512 x 2048 (rows x columns), 1 and 8
 * vectors, on one thread and on many: billions of weights a second and
 * GB/s of the rows' bytes read, beside Q4_K's product on the same shape
 * (janas_matvec_q4k_group). A lamq product is the whole of it - the
 * input's rotation, the rows, the output's - and Q4_K's starts from an
 * input already in Q8_K, as the engine's does.
 *
 * Usage: bench_lamq [threads [seconds]]: 8 threads (the caller's among
 * them) and 0.2 s a measure by default. BENCH_PORTABLE=1 measures the
 * portable kernels instead of AVX2's.
 */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "common/aligned.h"
#include "common/pool.h"
#include "llm/lamq.h"
#include "llm/matvec.h"
#include "llm/quant.h"

static double now(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}

static const struct {
    const char *name;
    int fmt;
} FMTS[] = {{"lm4", LAMQ_LM4},   {"lm5", LAMQ_LM5},       {"lm6", LAMQ_LM6},
            {"lm8", LAMQ_LM8},   {"rtr2", LAMQ_RTR2},     {"rtr3", LAMQ_RTR3},
            {"rtr4", LAMQ_RTR4}, {"nvfp4r", LAMQ_NVFP4R}, {"bf16", LAMQ_BF16}};

static double secs = 0.2;

/* A blob of random codes: s_in for lm and rtr, s_out never (the dense
   projections have none), the scales normal numbers. */
static uint8_t *make_blob(int fmt, uint32_t m, uint32_t n)
{
    uint32_t rb = janas_lamq_row_bytes(fmt, n);
    int rot = fmt != LAMQ_NVFP4R && fmt != LAMQ_BF16;
    struct janas_lamq_hdr h = {.magic = LAMQ_MAGIC,
                               .fmt = (uint8_t)fmt,
                               .flags = rot ? LAMQ_S_IN : 0,
                               .rows = m,
                               .cols = n,
                               .row_bytes = rb,
                               .s_in_off = rot ? 64 : 0,
                               .aux_off = rot ? 0 : 64};
    h.rows_off = 64 + (n / 8 + 63) / 64 * 64;
    h.total_bytes = h.rows_off + (uint64_t)m * rb;
    uint8_t *b = janas_aligned_alloc(64, (h.total_bytes + 63) / 64 * 64);
    if (!b)
        return NULL;
    for (uint64_t i = 0; i < h.total_bytes; i++)
        b[i] = (uint8_t)rand();
    memcpy(b, &h, sizeof(h));
    if (fmt == LAMQ_NVFP4R) {
        float outer = 0.001f;
        memcpy(b + 64, &outer, 4);
        for (int c = 0; c < 16; c++)
            b[64 + 4 + c] = (uint8_t)(rand() & 1 ? 1 : -1);
    }
    for (uint32_t i = 0; i < m; i++) {
        uint8_t *row = b + h.rows_off + (size_t)i * rb;
        if (fmt == LAMQ_NVFP4R)
            for (uint32_t k = 0; k < n / 16; k++)
                row[n / 2 + k] = (uint8_t)(0x30 + rand() % 0x10);
        else if (fmt == LAMQ_BF16)
            for (uint32_t j = 0; j < n; j++)
                row[2 * j + 1] = (uint8_t)(0x3c + rand() % 4);
        else {
            uint16_t s = janas_fp32_to_fp16(0.05f);
            memcpy(row + rb - 2, &s, 2);
        }
    }
    return b;
}

/* seconds per product, the best of passes run for secs */
static double timed_lamq(const struct janas_lamq_hdr *h,
                         struct janas_pool *pool, const float *x, float *y,
                         uint32_t nv)
{
    double best = 1e9, start = now();
    int runs = 0;
    while (runs < 3 || now() - start < secs) {
        double t0 = now();
        janas_lamq_matvec(h, pool, x, y, nv);
        double dt = now() - t0;
        best = dt < best ? dt : best;
        runs++;
    }
    return best;
}

static double timed_q4k(struct janas_pool *pool, struct janas_matvec_task *t)
{
    double best = 1e9, start = now();
    int runs = 0;
    while (runs < 3 || now() - start < secs) {
        double t0 = now();
        janas_matvec_q4k_group(pool, t, 1);
        double dt = now() - t0;
        best = dt < best ? dt : best;
        runs++;
    }
    return best;
}

static void line(const char *name, uint32_t m, uint32_t n, double bytes,
                 const double s[4])
{
    printf("%-7s %4ux%-4u %6.2f", name, m, n, bytes / m / n * 8);
    for (int k = 0; k < 4; k++)
        printf("  %6.2f %6.1f", (double)m * n / s[k] / 1e9, bytes / s[k] / 1e9);
    printf("\n");
    fflush(stdout);
}

int main(int argc, char **argv)
{
    int nt = argc > 1 ? atoi(argv[1]) : 8;
    if (argc > 2)
        secs = atof(argv[2]);
    if (nt < 1 || nt > 256 || secs <= 0) {
        fprintf(stderr, "usage: bench_lamq [threads [seconds]]\n");
        return 2;
    }
    const char *bp = getenv("BENCH_PORTABLE");
    if (bp && atoi(bp))
        janas_lamq_simd(0);
    struct janas_pool *many = janas_pool_create(nt, NULL);
    struct janas_pool *one = janas_pool_create(1, NULL);
    if (!many || !one) {
        fprintf(stderr, "bench_lamq: no thread pool\n");
        return 1;
    }
    enum { NV = 8, N = 2048 };
    static const uint32_t ms[2] = {2048, 512};
    static const uint32_t nvs[2] = {1, 8};
    float *x = malloc((size_t)NV * N * sizeof(float));
    float *y = malloc((size_t)NV * 2048 * sizeof(float));
    srand(1);
    for (size_t i = 0; i < (size_t)NV * N; i++)
        x[i] = (float)rand() / RAND_MAX - 0.5f;
    printf("kernels %s; per column pair: G weights/s and GB/s of rows read\n",
           janas_lamq_simd(-1) ? "AVX2" : "portable");
    printf("%-7s %-9s %6s  %13s  %13s  %13s  %13s\n", "format", "shape", "bits",
           "1 thr x1", "1 thr x8", "N thr x1", "N thr x8");
    for (int s = 0; s < 2; s++) {
        uint32_t m = ms[s];
        for (size_t f = 0; f < sizeof FMTS / sizeof *FMTS; f++) {
            uint8_t *b = make_blob(FMTS[f].fmt, m, N);
            const struct janas_lamq_hdr *h =
                b ? janas_lamq_check(
                        b, ((const struct janas_lamq_hdr *)b)->total_bytes)
                  : NULL;
            if (!h) {
                fprintf(stderr, "bench_lamq: no blob for %s\n", FMTS[f].name);
                return 1;
            }
            double t[4];
            for (int k = 0; k < 4; k++)
                t[k] = timed_lamq(h, k < 2 ? one : many, x, y, nvs[k % 2]);
            line(FMTS[f].name, m, N, (double)m * h->row_bytes, t);
            janas_aligned_free(b);
        }
        /* Q4_K on the same shape */
        size_t nb = N / JANAS_QK, bs = janas_qtype_block_size(JANAS_Q4_K);
        size_t bytes = m * nb * bs;
        unsigned char *w = malloc(bytes);
        struct janas_block_q8k *xq = calloc(NV * nb, sizeof(*xq));
        for (size_t i = 0; i < bytes; i++)
            w[i] = (unsigned char)(rand() % 0x7c);
        for (int v = 0; v < NV; v++)
            janas_q8k_quantize(x + (size_t)v * N, xq + v * nb, N);
        double t[4];
        for (int k = 0; k < 4; k++) {
            struct janas_matvec_task task = {.type = JANAS_Q4_K,
                                             .w = w,
                                             .x = xq,
                                             .y = y,
                                             .rows = m,
                                             .cols = N,
                                             .n_vec = nvs[k % 2],
                                             .x_stride = nb,
                                             .y_stride = m};
            t[k] = timed_q4k(k < 2 ? one : many, &task);
        }
        line("Q4_K", m, N, (double)bytes, t);
        free(w);
        free(xq);
    }
    free(x);
    free(y);
    janas_pool_destroy(one);
    janas_pool_destroy(many);
    return 0;
}
