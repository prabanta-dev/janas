/* SPDX-License-Identifier: GPL-3.0-or-later
   Copyright (C) 2026 Maurizio Cammalleri */
/*
 * gpu_dense.c - the shape of dense_tile.comp's tiles, a prompt's dense
 * products (f32, bf16, Q8_0) in the CPU's order, chosen on the GPU itself.
 * Each output is summed in eight lanes, so an invocation that takes more
 * outputs holds eight times their sums: more of them read the staged
 * columns fewer times, until the registers run out and the compiler spills
 * them. Where that happens is the GPU's: on the Arc GPU of Meteor Lake
 * (SIMD8, 128 registers) 64 sums an invocation spilled and 32 did not;
 * another GPU may want 64. So the cells (rows by vectors an invocation, 4
 * or 8 each) are measured once per device, driver and version of Janas on
 * a product of each kind, the fastest kept in ~/.cache/janas/gpu_dense.
 * Every shape gives the same bits: only the speed is chosen.
 * JANAS_GPU_DENSE=<tm>x<tn> sets the cell for every kind (no measure);
 * JANAS_GPU_DENSE=0 keeps the default; JANAS_GPU_VERBOSE prints the times.
 */
#include "gpu.h"

#if defined(JANAS_GPU_SPV) && __has_include(<vulkan/vulkan.h>)
#include "gpu_impl.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "tuner.h" /* janas_cache_dir */

#ifndef JANAS_VERSION
#define JANAS_VERSION "dev"
#endif

/* the cells measured: rows by vectors an invocation */
static const uint32_t shapes[][2] = {{4, 4}, {8, 4}, {4, 8}, {8, 8}};
#define N_SHAPES (sizeof shapes / sizeof shapes[0])

/* the product each kind is measured on: a prompt's block of 256 on a
   matrix of 2048 rows by 1536 (a few milliseconds) */
enum { T_ROWS = 2048, T_COLS = 1536, T_N = 256, T_RUNS = 5 };

void janas_g_dense_default(uint32_t kind, uint32_t *tm, uint32_t *tn)
{
    /* 32 sums an invocation: kind 0 keeps two an output */
    *tm = kind == 0 ? 4 : 8;
    *tn = 4;
}

void janas_g_dense_dispatch(struct janas_gpu *g, VkCommandBuffer cb,
                            uint32_t kind, uint32_t rows, uint32_t n)
{
    /* dense_tile.comp: 8 cells down the rows, 4 along the vectors */
    uint32_t bm = 8 * g->dense_tm[kind], bn = 4 * g->dense_tn[kind];
    g->vkCmdDispatch(cb, (n + bn - 1) / bn, (rows + bm - 1) / bm, 1);
}

/* the cache's key: the device, its driver, the subgroup, Janas's version */
static void dense_key(const struct janas_gpu *g, char *key, size_t len)
{
    snprintf(key, len, "%04x:%04x:%08x:sg%u:%s", g->vendor_id, g->device_id,
             g->driver_version, g->sg, JANAS_VERSION);
}

/* the cells saved for key, kind by kind: 1 found */
static int dense_load(const char *key, uint32_t tm[DENSE_KINDS],
                      uint32_t tn[DENSE_KINDS])
{
    char path[512];
    if (janas_cache_dir(path, sizeof(path) - 32, 0) != 0)
        return 0;
    strcat(path, "/gpu_dense");
    FILE *f = fopen(path, "r");
    if (!f)
        return 0;
    char line[256];
    int found = 0;
    while (fgets(line, sizeof line, f)) {
        char k[160];
        unsigned m[DENSE_KINDS], v[DENSE_KINDS];
        if (sscanf(line, "%159s %ux%u %ux%u %ux%u %ux%u", k, &m[0], &v[0],
                   &m[1], &v[1], &m[2], &v[2], &m[3],
                   &v[3]) != 1 + 2 * DENSE_KINDS ||
            strcmp(k, key) != 0)
            continue;
        int ok = 1;
        for (int i = 0; i < DENSE_KINDS; i++)
            ok &= (m[i] == 4 || m[i] == 8) && (v[i] == 4 || v[i] == 8);
        if (!ok)
            continue;
        /* the last line of the key counts */
        for (int i = 0; i < DENSE_KINDS; i++) {
            tm[i] = m[i];
            tn[i] = v[i];
        }
        found = 1;
    }
    fclose(f);
    return found;
}

static void dense_save(const char *key, const uint32_t tm[DENSE_KINDS],
                       const uint32_t tn[DENSE_KINDS])
{
    char path[512];
    if (janas_cache_dir(path, sizeof(path) - 32, 1) != 0)
        return;
    strcat(path, "/gpu_dense");
    FILE *f = fopen(path, "a");
    if (!f)
        return;
    fprintf(f, "%s %ux%u %ux%u %ux%u %ux%u\n", key, tm[0], tn[0], tm[1], tn[1],
            tm[2], tn[2], tm[3], tn[3]);
    fclose(f);
}

/* p and its module destroyed, and dropped from the list of made shaders */
static void drop(struct janas_gpu *g, VkPipeline p, VkShaderModule sm)
{
    for (int i = 0; i < g->n_made; i++)
        if (g->made[i].p == p) {
            g->made[i] = g->made[--g->n_made];
            break;
        }
    if (p)
        g->vkDestroyPipeline(g->dev, p, NULL);
    if (sm)
        g->vkDestroyShaderModule(g->dev, sm, NULL);
}

int janas_g_dense_set(struct janas_gpu *g, uint32_t kind, uint32_t tm,
                      uint32_t tn)
{
    if (kind >= DENSE_KINDS || !g->pipe_dm[kind])
        return -1;
    VkShaderModule sm = VK_NULL_HANDLE;
    VkPipeline p = VK_NULL_HANDLE;
    if (janas_g_make_dense_tile(g, kind, tm, tn, &sm, &p) != VK_SUCCESS) {
        drop(g, p, sm);
        return -1;
    }
    drop(g, g->pipe_dm[kind], g->sm_dm[kind]);
    g->pipe_dm[kind] = p;
    g->sm_dm[kind] = sm;
    g->dense_tm[kind] = tm;
    g->dense_tn[kind] = tn;
    return 0;
}

static double now_s(void)
{
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (double)t.tv_sec + (double)t.tv_nsec * 1e-9;
}

/* runs of pipeline p (cell tm x tn) on the product of kind in w, x, y:
   the fastest one's seconds, or a negative number if the GPU failed */
static double time_cell(struct janas_gpu *g, VkPipeline p, uint32_t kind,
                        uint32_t tm, uint32_t tn, const struct stage *w,
                        const struct stage *x, const struct stage *y)
{
    struct {
        uint32_t w[2], x[2], y[2];
        uint32_t rows, cols, nv, ys;
        float scale;
    } pc = {
        .rows = T_ROWS, .cols = T_COLS, .nv = T_N, .ys = T_ROWS, .scale = 1.0f};
    janas_g_push_addr(pc.w, w->addr);
    janas_g_push_addr(pc.x, x->addr);
    janas_g_push_addr(pc.y, y->addr);
    uint32_t was_tm = g->dense_tm[kind], was_tn = g->dense_tn[kind];
    g->dense_tm[kind] = tm;
    g->dense_tn[kind] = tn;
    double best = -1.0;
    /* the first run warms up, the others are timed */
    for (int run = 0; run <= T_RUNS; run++) {
        VkCommandBufferBeginInfo bb = {
            .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
            .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT};
        if (g->vkResetCommandBuffer(g->cb, 0) != VK_SUCCESS ||
            g->vkBeginCommandBuffer(g->cb, &bb) != VK_SUCCESS) {
            best = -1.0;
            break;
        }
        g->vkCmdBindPipeline(g->cb, VK_PIPELINE_BIND_POINT_COMPUTE, p);
        g->vkCmdPushConstants(g->cb, g->pl, VK_SHADER_STAGE_COMPUTE_BIT, 0,
                              sizeof(pc), &pc);
        janas_g_dense_dispatch(g, g->cb, kind, T_ROWS, T_N);
        if (g->vkEndCommandBuffer(g->cb) != VK_SUCCESS) {
            best = -1.0;
            break;
        }
        VkSubmitInfo sub = {.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
                            .commandBufferCount = 1,
                            .pCommandBuffers = &g->cb};
        double t0 = now_s();
        pthread_mutex_lock(&g->qlock);
        VkResult sr = g->vkQueueSubmit(g->queue, 1, &sub, g->fence);
        pthread_mutex_unlock(&g->qlock);
        if (sr != VK_SUCCESS) {
            g->broken = 1;
            best = -1.0;
            break;
        }
        g->n_pend = 0;
        g->y_used = 0;
        g->busy = 1;
        int waited;
        if (janas_gpu_finish(g, &waited) != 0) {
            best = -1.0;
            break;
        }
        double t = now_s() - t0;
        if (run > 0 && (best < 0 || t < best))
            best = t;
    }
    g->dense_tm[kind] = was_tm;
    g->dense_tn[kind] = was_tn;
    return best;
}

/* the cell of kind measured: each shape made and timed, the fastest kept in
   pipe_dm (the default where none ran) */
static void tune_kind(struct janas_gpu *g, uint32_t kind, const struct stage *w,
                      const struct stage *x, const struct stage *y)
{
    double best = -1.0;
    uint32_t btm = g->dense_tm[kind], btn = g->dense_tn[kind];
    for (size_t s = 0; s < N_SHAPES; s++) {
        uint32_t tm = shapes[s][0], tn = shapes[s][1];
        VkShaderModule sm = VK_NULL_HANDLE;
        VkPipeline p = VK_NULL_HANDLE;
        double t = -1.0;
        if (janas_g_make_dense_tile(g, kind, tm, tn, &sm, &p) == VK_SUCCESS)
            t = time_cell(g, p, kind, tm, tn, w, x, y);
        drop(g, p, sm);
        if (g->verbose)
            fprintf(stderr, "gpu: dense tiles, kind %u, cell %ux%u: %.3f ms\n",
                    kind, tm, tn, t * 1e3);
        if (t > 0 && (best < 0 || t < best)) {
            best = t;
            btm = tm;
            btn = tn;
        }
        if (g->broken || g->hung)
            return;
    }
    if (btm != g->dense_tm[kind] || btn != g->dense_tn[kind])
        janas_g_dense_set(g, kind, btm, btn);
}

/* the product of kind's weights: small values, Q8_0's scales in range */
static void fill_weights(uint8_t *w, uint32_t kind)
{
    size_t n = (size_t)T_ROWS * T_COLS;
    if (kind == 0 || kind == 3)
        for (size_t i = 0; i < n; i++)
            ((float *)w)[i] = (float)(i % 97) * 0.01f;
    else if (kind == 1)
        for (size_t i = 0; i < n; i++)
            ((uint16_t *)w)[i] = (uint16_t)(0x3c00 + i % 97);
    else
        for (size_t b = 0; b < n / 32; b++) {
            w[b * 34] = 0x00;
            w[b * 34 + 1] = 0x1c; /* 2^-8 */
            for (int k = 0; k < 32; k++)
                w[b * 34 + 2 + k] = (uint8_t)(b + k);
        }
}

void janas_g_dense_tune(struct janas_gpu *g)
{
    if (g->cuda || g->broken || g->hung || !g->pipe_dm[0])
        return;
    const char *e = getenv("JANAS_GPU_DENSE");
    unsigned m, v;
    if (e && strcmp(e, "0") == 0)
        return;
    if (e && sscanf(e, "%ux%u", &m, &v) == 2 && (m == 4 || m == 8) &&
        (v == 4 || v == 8)) {
        for (uint32_t k = 0; k < DENSE_KINDS; k++)
            janas_g_dense_set(g, k, m, v);
        return;
    }
    char key[160];
    dense_key(g, key, sizeof key);
    uint32_t tm[DENSE_KINDS], tn[DENSE_KINDS];
    if (dense_load(key, tm, tn)) {
        for (uint32_t k = 0; k < DENSE_KINDS; k++)
            if (tm[k] != g->dense_tm[k] || tn[k] != g->dense_tn[k])
                janas_g_dense_set(g, k, tm[k], tn[k]);
        return;
    }
    struct stage w, x, y;
    memset(&w, 0, sizeof w);
    memset(&x, 0, sizeof x);
    memset(&y, 0, sizeof y);
    size_t wb = (size_t)T_ROWS * T_COLS * 4; /* f32's, the largest */
    if (janas_g_make_stage(g, &w, wb, 0) == 0 &&
        janas_g_make_stage(g, &x, (size_t)T_N * T_COLS * 4, 0) == 0 &&
        janas_g_make_stage(g, &y, (size_t)T_N * T_ROWS * 4, 0) == 0) {
        for (size_t i = 0; i < (size_t)T_N * T_COLS; i++)
            ((float *)x.map)[i] = (float)(i % 13) * 0.1f;
        for (uint32_t k = 0; k < DENSE_KINDS && !g->broken && !g->hung; k++) {
            if (!g->pipe_dm[k])
                continue;
            fill_weights(w.map, k);
            tune_kind(g, k, &w, &x, &y);
        }
        if (!g->broken && !g->hung) {
            for (uint32_t k = 0; k < DENSE_KINDS; k++) {
                tm[k] = g->dense_tm[k];
                tn[k] = g->dense_tn[k];
            }
            dense_save(key, tm, tn);
        }
    }
    janas_g_free_stage(g, &w);
    janas_g_free_stage(g, &x);
    janas_g_free_stage(g, &y);
}

#endif
