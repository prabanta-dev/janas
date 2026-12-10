/* SPDX-License-Identifier: GPL-3.0-or-later
   Copyright (C) 2026 Maurizio Cammalleri */
/*
 * gpu_lamq_check.c - LookAtMyQuant's products (src/llm/lamq.h) on the GPU
 * (gpu_lamq.c) against the CPU's: every format, on Qwen4's shapes (1024 x
 * 2048 with out_rot, a gate and up of an expert; 2048 x 512, its down;
 * 8192 x 2048 without), 1 to 8 vectors and a block of 37, each product
 * through janas_gpu_matvec_group as the engine calls it. The GPU's rows
 * must be the AVX2 kernel's bit for bit (lamq_avx2.c), and within 1e-5 of
 * the largest output of the portable kernel's (lamq.c, the reference: it
 * adds in another order). The rows the GPU computed are counted, so that
 * a product left to the CPU is told, not passed.
 *
 * Usage: gpu_lamq_check [threads]. JANAS_GPU_LAMQ_SHARE=1 gives every row
 * to the GPU, 0.5 half of them (unset: the share adapts); JANAS_GPU_COPY=1
 * takes the integrated GPU as a card with memory of its own. A short run:
 * some seconds. Exit 0 if every product agrees, 1 if one does not, 2
 * without a GPU.
 */
#include <math.h>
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
    uint32_t m, n;
    int out_rot;
} SHAPES[] = {{1024, 2048, 1}, {2048, 512, 0}, {8192, 2048, 0}};

static const uint32_t NVS[] = {1, 2, 3, 4, 5, 6, 7, 8, 37};
#define MAXV 37

static uint32_t seed = 12345;
static uint32_t rnd(void)
{
    seed = seed * 1664525u + 1013904223u;
    return seed >> 8;
}

/* A blob of random codes in memory the GPU imports (whole pages): s_in
   for lm and rtr, s_out where asked, normal scales, its rows starting on
   a word (the rows of an odd-sized format then start on half words). */
static uint8_t *make_blob(int fmt, uint32_t m, uint32_t n, int out_rot,
                          size_t *alloc)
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
    *alloc = (h.total_bytes + 4095) / 4096 * 4096;
    uint8_t *b = janas_aligned_alloc(4096, *alloc);
    if (!b)
        return NULL;
    for (size_t i = 0; i < *alloc; i++)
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
            uint16_t s =
                janas_fp32_to_fp16(0.01f + (float)(rnd() % 100) / 2000.0f);
            memcpy(row + rb - 2, &s, 2);
        }
    }
    if (!janas_lamq_check(b, h.total_bytes)) {
        janas_aligned_free(b);
        return NULL;
    }
    return b;
}

static double now(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

int main(int argc, char **argv)
{
    int nt = argc > 1 ? atoi(argv[1]) : 8;
    if (nt < 1 || nt > 256) {
        fprintf(stderr, "usage: gpu_lamq_check [threads]\n");
        return 2;
    }
    char err[256] = "";
    struct janas_gpu *g = janas_gpu_create(err, sizeof(err));
    if (!g) {
        printf("no GPU: %s\n", err);
        return 2;
    }
    printf("GPU: %s, subgroup %u%s\n", janas_gpu_name(g), janas_gpu_subgroup(g),
           janas_gpu_shares_host(g) ? "" : ", a card's own memory");
    struct janas_pool *pool = janas_pool_create(nt, NULL);
    if (!pool)
        return 1;
    /* the inputs: MAXV vectors of the widest row, in Q8_K */
    uint32_t maxn = 2048, maxm = 8192;
    size_t nb = maxn / JANAS_QK;
    struct janas_block_q8k *x = malloc((size_t)MAXV * nb * sizeof(*x));
    float *xf = malloc(maxn * sizeof(float));
    float *y_gpu = malloc((size_t)MAXV * maxm * sizeof(float));
    float *y_avx = malloc((size_t)MAXV * maxm * sizeof(float));
    float *y_ref = malloc((size_t)MAXV * maxm * sizeof(float));
    if (!x || !xf || !y_gpu || !y_avx || !y_ref)
        return 1;
    for (int v = 0; v < MAXV; v++) {
        for (uint32_t i = 0; i < maxn; i++)
            xf[i] = (float)((int)(rnd() % 2001) - 1000) / 500.0f;
        janas_q8k_quantize(xf, x + (size_t)v * nb, maxn);
    }
    /* every blob kept until the GPU is gone: memory freed and allocated
       again would be read through its old import */
    uint8_t *blobs[64];
    int bad = 0, checked = 0, n_blobs = 0;
    double t_start = now();
    for (size_t s = 0; s < sizeof(SHAPES) / sizeof(*SHAPES); s++)
        for (size_t f = 0; f < sizeof(FMTS) / sizeof(*FMTS); f++) {
            uint32_t m = SHAPES[s].m, n = SHAPES[s].n;
            size_t bytes;
            uint8_t *b =
                make_blob(FMTS[f].fmt, m, n, SHAPES[s].out_rot, &bytes);
            if (!b) {
                printf("%-6s %ux%u: blob not made\n", FMTS[f].name, m, n);
                bad++;
                continue;
            }
            if (janas_gpu_import(g, b, bytes) != 0) {
                printf("%-6s %ux%u: not imported\n", FMTS[f].name, m, n);
                bad++;
                blobs[n_blobs++] = b;
                continue;
            }
            double worst = 0;
            int exact = 1, on_gpu = 1;
            for (size_t k = 0; k < sizeof(NVS) / sizeof(*NVS); k++) {
                uint32_t nv = NVS[k];
                struct janas_matvec_task t = {.type = JANAS_LAMQ,
                                              .w = b,
                                              .x = x,
                                              .y = NULL,
                                              .rows = m,
                                              .cols = n,
                                              .n_vec = nv,
                                              .x_stride = nb,
                                              .y_stride = m};
                memset(y_gpu, 0xff, (size_t)nv * m * sizeof(float));
                t.y = y_gpu;
                uint64_t r0 = janas_gpu_lamq_rows(g);
                janas_gpu_matvec_group(g, pool, &t, 1);
                if (janas_gpu_lamq_rows(g) == r0)
                    on_gpu = 0;
                t.y = y_avx;
                janas_lamq_simd(1);
                janas_matvec_q4k_group(pool, &t, 1);
                t.y = y_ref;
                janas_lamq_simd(0);
                janas_matvec_q4k_group(pool, &t, 1);
                janas_lamq_simd(1);
                for (uint32_t v = 0; v < nv; v++) {
                    double big = 0, d = 0;
                    for (uint32_t i = 0; i < m; i++) {
                        size_t o = (size_t)v * m + i;
                        if (memcmp(&y_gpu[o], &y_avx[o], 4))
                            exact = 0;
                        double e = fabs((double)y_gpu[o] - y_ref[o]);
                        d = e > d || isnan(e) ? e : d;
                        big = fabs(y_ref[o]) > big ? fabs(y_ref[o]) : big;
                    }
                    double rel = big > 0 ? d / big : d;
                    worst = rel > worst || isnan(rel) ? rel : worst;
                }
                checked++;
            }
            int ok = exact && on_gpu && worst <= 1e-5;
            printf("%-6s %4ux%-4u%s: %s, AVX2 %s, portable within %.2e%s\n",
                   FMTS[f].name, m, n, SHAPES[s].out_rot ? " out_rot" : "",
                   ok ? "ok" : "WRONG", exact ? "bit for bit" : "DIFFERS",
                   worst, on_gpu ? "" : ", a product NOT on the GPU");
            fflush(stdout);
            bad += !ok;
            blobs[n_blobs++] = b; /* imported: freed after the GPU */
        }
    printf("%d products checked in %.1f s, %d shapes wrong\n", checked,
           now() - t_start, bad);
    free(x);
    free(xf);
    free(y_gpu);
    free(y_avx);
    free(y_ref);
    janas_pool_destroy(pool);
    janas_gpu_destroy(g);
    for (int i = 0; i < n_blobs; i++)
        janas_aligned_free(blobs[i]);
    return bad ? 1 : 0;
}
