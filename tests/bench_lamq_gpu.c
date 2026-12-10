/* SPDX-License-Identifier: GPL-3.0-or-later
   Copyright (C) 2026 Maurizio Cammalleri */
/*
 * bench_lamq_gpu.c - LookAtMyQuant's products (src/llm/lamq.h) on the CPU
 * and on the GPU (gpu_lamq.c), as the engine asks for them: a layer's
 * eight experts at once, their gate and up (1024 x 2048, out_rot) and
 * their down (2048 x 512), and a dense 8192 x 2048 alone; 1 vector each
 * (a reply's token) and 8. A product is the whole of it either way: the
 * input from Q8_K, its rotation, the rows, the output's rotation back. The
 * CPU's is janas_matvec_q4k_group on the pool, the GPU's
 * janas_gpu_matvec_group (JANAS_GPU_LAMQ_SHARE=1: every row on the GPU,
 * the CPU only rotating; unset: the rows shared at the share it learns).
 * Billions of weights a second, the best of runs for the given time.
 *
 * Usage: bench_lamq_gpu [threads [seconds]]: 8 threads and 0.2 s a
 * measure by default.
 */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "common/aligned.h"
#include "common/pool.h"
#include "llm/gpu.h"
#include "llm/lamq.h"
#include "llm/matvec.h"
#include "llm/quant.h"

static const struct {
    const char *name;
    int fmt;
} FMTS[] = {{"lm4", LAMQ_LM4},   {"lm5", LAMQ_LM5},       {"lm6", LAMQ_LM6},
            {"lm8", LAMQ_LM8},   {"rtr2", LAMQ_RTR2},     {"rtr3", LAMQ_RTR3},
            {"rtr4", LAMQ_RTR4}, {"nvfp4r", LAMQ_NVFP4R}, {"bf16", LAMQ_BF16}};

static const struct {
    const char *name;
    uint32_t m, n, count;
    int out_rot;
} SHAPES[] = {{"8 gate-up", 1024, 2048, 8, 1},
              {"8 down", 2048, 512, 8, 0},
              {"dense", 8192, 2048, 1, 0}};

static double secs = 0.2;

static uint32_t seed = 777;
static uint32_t rnd(void)
{
    seed = seed * 1664525u + 1013904223u;
    return seed >> 8;
}

static double now(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

/* a blob of random codes in whole pages, as gpu_lamq_check's, taken from
   the arena at *arena */
static uint8_t *make_blob(int fmt, uint32_t m, uint32_t n, int out_rot,
                          uint8_t **arena)
{
    uint32_t rb = janas_lamq_row_bytes(fmt, n);
    int rot = fmt != LAMQ_NVFP4R && fmt != LAMQ_BF16;
    out_rot = out_rot && rot;
    struct janas_lamq_hdr h = {.magic = LAMQ_MAGIC,
                               .fmt = (uint8_t)fmt,
                               .flags = rot ? LAMQ_S_IN : 0,
                               .rows = m,
                               .cols = n,
                               .row_bytes = rb};
    uint64_t at = 64;
    if (rot) {
        h.s_in_off = at;
        at += (n / 8 + 63) / 64 * 64;
    }
    if (out_rot) {
        h.flags |= LAMQ_S_OUT;
        h.s_out_off = at;
        at += (m / 8 + 63) / 64 * 64;
    }
    if (!rot) {
        h.aux_off = at;
        at += 64;
    }
    h.rows_off = at;
    h.total_bytes = h.rows_off + (uint64_t)m * rb;
    size_t alloc = (h.total_bytes + 4095) / 4096 * 4096;
    uint8_t *b = *arena;
    *arena += alloc;
    for (size_t i = 0; i < alloc; i++)
        b[i] = (uint8_t)rnd();
    memcpy(b, &h, sizeof(h));
    if (fmt == LAMQ_NVFP4R) {
        float outer = 0.001f;
        memcpy(b + h.aux_off, &outer, 4);
        for (int c = 0; c < 16; c++)
            b[h.aux_off + 4 + c] = (uint8_t)(rnd() & 1 ? 1 : -1);
    }
    for (uint32_t i = 0; i < m; i++) {
        uint8_t *row = b + h.rows_off + (size_t)i * rb;
        if (fmt == LAMQ_NVFP4R) {
            for (uint32_t k = 0; k < n / 16; k++)
                row[n / 2 + k] = (uint8_t)(0x30 + rnd() % 0x10);
        } else if (fmt == LAMQ_BF16) {
            for (uint32_t j = 0; j < n; j++)
                row[2 * j + 1] = (uint8_t)(0x3c + rnd() % 4);
        } else {
            uint16_t s = janas_fp32_to_fp16(0.02f);
            memcpy(row + rb - 2, &s, 2);
        }
    }
    return b;
}

/* seconds per group, the best of runs for secs; g NULL: the CPU */
static double timed(struct janas_gpu *g, struct janas_pool *pool,
                    const struct janas_matvec_task *t, size_t n)
{
    double best = 1e9, start = now();
    int runs = 0;
    while (runs < 3 || now() - start < secs) {
        double t0 = now();
        if (g)
            janas_gpu_matvec_group(g, pool, t, n);
        else
            janas_matvec_q4k_group(pool, t, n);
        double dt = now() - t0;
        best = dt < best ? dt : best;
        runs++;
    }
    return best;
}

int main(int argc, char **argv)
{
    int nt = argc > 1 ? atoi(argv[1]) : 8;
    if (argc > 2)
        secs = atof(argv[2]);
    if (nt < 1 || nt > 256 || secs <= 0) {
        fprintf(stderr, "usage: bench_lamq_gpu [threads [seconds]]\n");
        return 2;
    }
    char err[256] = "";
    struct janas_gpu *g = janas_gpu_create(err, sizeof(err));
    if (!g) {
        printf("no GPU: %s\n", err);
        return 2;
    }
    struct janas_pool *pool = janas_pool_create(nt, NULL);
    /* the GPU kept out of its sleep states, as the engine keeps it in the
       passes that use it (BENCH_ASLEEP=1: not) */
    const char *asleep = getenv("BENCH_ASLEEP");
    janas_gpu_keep_awake(g, !(asleep && atoi(asleep) > 0));
    if (!pool)
        return 1;
    const char *sh = getenv("JANAS_GPU_LAMQ_SHARE");
    printf("%s, %d threads; GPU %s; billions of weights a second\n",
           janas_gpu_name(g), nt,
           sh ? "with JANAS_GPU_LAMQ_SHARE set" : "sharing rows with the CPU");
    printf("%-7s %-10s %10s %10s %10s %10s\n", "format", "shape", "CPU 1v",
           "GPU 1v", "CPU 8v", "GPU 8v");
    uint32_t maxn = 2048, maxm = 8192;
    size_t nb = maxn / JANAS_QK;
    struct janas_block_q8k *x = malloc((size_t)8 * 8 * nb * sizeof(*x));
    float *xf = malloc(maxn * sizeof(float));
    float *y = malloc((size_t)8 * 8 * maxm * sizeof(float));
    if (!x || !xf || !y)
        return 1;
    for (int v = 0; v < 64; v++) {
        for (uint32_t i = 0; i < maxn; i++)
            xf[i] = (float)((int)(rnd() % 2001) - 1000) / 500.0f;
        janas_q8k_quantize(xf, x + (size_t)v * nb, maxn);
    }
    /* a format's blobs in one arena, imported once (the GPU's regions are
       few), all kept until the GPU is gone */
    const size_t ARENA = (size_t)96 << 20;
    uint8_t *keep[16];
    int n_keep = 0;
    for (size_t f = 0; f < sizeof(FMTS) / sizeof(*FMTS); f++) {
        uint8_t *arena = janas_aligned_alloc(4096, ARENA);
        if (!arena || janas_gpu_import(g, arena, ARENA) != 0)
            return 1;
        keep[n_keep++] = arena;
        for (size_t s = 0; s < sizeof(SHAPES) / sizeof(*SHAPES); s++) {
            uint32_t m = SHAPES[s].m, n = SHAPES[s].n, c = SHAPES[s].count;
            struct janas_matvec_task t[8];
            for (uint32_t e = 0; e < c; e++) {
                uint8_t *b =
                    make_blob(FMTS[f].fmt, m, n, SHAPES[s].out_rot, &arena);
                t[e] = (struct janas_matvec_task){.type = JANAS_LAMQ,
                                                  .w = b,
                                                  .x = x + (size_t)e * 8 * nb,
                                                  .y = y + (size_t)e * 8 * m,
                                                  .rows = m,
                                                  .cols = n,
                                                  .x_stride = nb,
                                                  .y_stride = m};
            }
            double r[4];
            for (int k = 0; k < 4; k++) {
                uint32_t nv = k < 2 ? 1 : 8;
                for (uint32_t e = 0; e < c; e++)
                    t[e].n_vec = nv;
                double sec = timed(k % 2 ? g : NULL, pool, t, c);
                r[k] = (double)c * m * n * nv / sec / 1e9;
            }
            printf("%-7s %-10s %10.1f %10.1f %10.1f %10.1f\n", FMTS[f].name,
                   SHAPES[s].name, r[0], r[1], r[2], r[3]);
            fflush(stdout);
        }
    }
    janas_pool_destroy(pool);
    janas_gpu_destroy(g);
    for (int i = 0; i < n_keep; i++)
        janas_aligned_free(keep[i]);
    free(x);
    free(xf);
    free(y);
    return 0;
}
