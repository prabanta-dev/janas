/* SPDX-License-Identifier: GPL-3.0-or-later
   Copyright (C) 2026 Maurizio Cammalleri */
/*
 * test_gpu_dense.c - the GPU's dense products (janas_gt_rec_dense: f32,
 * bf16 and Q8_0 weights on float vectors - the routers, DeltaNet's betas
 * and decays, Gemma 4's per-layer branch, qwen4exp's mixes) against the
 * CPU's janas_dot_f32, janas_bf16_dot and janas_q8w_dot, bit for bit:
 * rows whose length is a multiple of sixteen and not, and blocks of 1, 8,
 * 9, 64 and 200 vectors, so that a token gives the same numbers whatever
 * block it is in. Skipped without a GPU.
 */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "llm/bf16.h"
#include "llm/gpu.h"
#include "llm/quant.h"

#if defined(JANAS_GPU_SPV) && __has_include(<vulkan/vulkan.h>)
#include "llm/gpu_impl.h"
#include "llm/gpu_token_impl.h"

static int failures;
static uint64_t rng = 0x452821e638d01377ull;

static float unit(void)
{
    rng ^= rng << 13;
    rng ^= rng >> 7;
    rng ^= rng << 17;
    return (float)(rng % 2000000) / 1e6f - 1.0f;
}

/* the CPU's dot product of row r of kind with x */
static float cpu_dot(int kind, const void *w, uint32_t r, uint32_t cols,
                     const float *x)
{
    if (kind == 0)
        return janas_dot_f32((const float *)w + (size_t)r * cols, x, cols);
    if (kind == 1)
        return janas_bf16_dot((const uint16_t *)w + (size_t)r * cols, x, cols);
    if (kind == 3)
        return janas_f32w_dot((const float *)w + (size_t)r * cols, x, cols);
    return janas_q8w_dot((const uint8_t *)w + (size_t)r * (cols / 32) * 34, x,
                         cols);
}

static void one(struct janas_gpu *g, int kind, uint32_t rows, uint32_t cols,
                uint32_t n)
{
    size_t wb = kind == 0 || kind == 3 ? (size_t)rows * cols * 4
                : kind == 1            ? (size_t)rows * cols * 2
                                       : (size_t)rows * (cols / 32) * 34;
    uint8_t *w = malloc((wb + 3) / 4 * 4);
    float *x = malloc((size_t)n * cols * 4),
          *ref = malloc((size_t)n * rows * 4);
    const float scale = 0.75f;
    if (kind == 0 || kind == 3)
        for (size_t i = 0; i < (size_t)rows * cols; i++)
            ((float *)w)[i] = 0.2f * unit();
    else if (kind == 1)
        for (size_t i = 0; i < (size_t)rows * cols; i++) {
            float f = 0.2f * unit();
            uint32_t u;
            memcpy(&u, &f, 4);
            ((uint16_t *)w)[i] = (uint16_t)(u >> 16);
        }
    else
        for (size_t b = 0; b < (size_t)rows * (cols / 32); b++) {
            uint16_t h = janas_fp32_to_fp16(0.002f + 0.01f * (unit() + 1.0f));
            memcpy(w + b * 34, &h, 2);
            for (int k = 0; k < 32; k++)
                w[b * 34 + 2 + k] = (uint8_t)(int8_t)(127.0f * unit());
        }
    for (size_t i = 0; i < (size_t)n * cols; i++)
        x[i] = 2.0f * unit();
    for (uint32_t v = 0; v < n; v++)
        for (uint32_t r = 0; r < rows; r++)
            ref[(size_t)v * rows + r] =
                cpu_dot(kind, w, r, cols, x + (size_t)v * cols) * scale;
    struct stage sw, sx, sy;
    memset(&sw, 0, sizeof sw);
    memset(&sx, 0, sizeof sx);
    memset(&sy, 0, sizeof sy);
    int ok = janas_g_make_stage(g, &sw, (wb + 3) / 4 * 4, 0) == 0 &&
             janas_g_make_stage(g, &sx, (size_t)n * cols * 4, 0) == 0 &&
             janas_g_make_stage(g, &sy, (size_t)n * rows * 4, 0) == 0;
    if (ok) {
        memcpy(sw.map, w, wb);
        memcpy(sx.map, x, (size_t)n * cols * 4);
        VkCommandBufferBeginInfo bb = {
            .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
            .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT};
        VkPipeline bound = VK_NULL_HANDLE;
        ok = g->vkResetCommandBuffer(g->cb, 0) == VK_SUCCESS &&
             g->vkBeginCommandBuffer(g->cb, &bb) == VK_SUCCESS;
        if (ok) {
            janas_gt_rec_dense(g, &bound, kind, sw.addr, sx.addr, sy.addr, rows,
                               cols, rows, n, scale);
            VkMemoryBarrier mb = {.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
                                  .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT,
                                  .dstAccessMask = VK_ACCESS_HOST_READ_BIT};
            g->vkCmdPipelineBarrier(g->cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                    VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &mb, 0,
                                    NULL, 0, NULL);
            ok = g->vkEndCommandBuffer(g->cb) == VK_SUCCESS &&
                 janas_gt_submit_list(g, &g->cb, 1, 1) == 0;
        }
    }
    if (!ok) {
        printf("FAIL: kind %d, %u x %u, %u vectors: the GPU's run failed\n",
               kind, rows, cols, n);
        failures++;
    } else {
        const float *y = (const float *)sy.map;
        size_t diff = 0, first = 0;
        for (size_t i = 0; i < (size_t)n * rows; i++)
            if (memcmp(&y[i], &ref[i], 4) != 0 && !diff++)
                first = i;
        static const char *const kn[] = {"f32", "bf16", "Q8_0", "f32w"};
        printf("%s: %s, %u rows x %u, %u vectors: %zu of %zu differ",
               diff ? "FAIL" : "ok", kn[kind], rows, cols, n, diff,
               (size_t)n * rows);
        if (diff)
            printf(" (first %zu: GPU %a CPU %a)", first, y[first], ref[first]);
        printf("\n");
        failures += diff != 0;
    }
    janas_g_free_stage(g, &sw);
    janas_g_free_stage(g, &sx);
    janas_g_free_stage(g, &sy);
    free(w);
    free(x);
    free(ref);
}

int main(void)
{
    char err[300];
    struct janas_gpu *g = janas_gpu_create(err, sizeof err);
    if (!g) {
        printf("test_gpu_dense: no GPU (%s), skipped\n", err);
        return 0;
    }
    if (!g->pipe_dm[0] || !g->pipe_dm[1] || !g->pipe_dm[2] || !g->pipe_dm[3]) {
        printf("test_gpu_dense: no dense products on this GPU, skipped\n");
        janas_gpu_destroy(g);
        return 0;
    }
    static const uint32_t ns[] = {1, 8, 9, 64, 200};
    /* every cell the GPU may choose for the tiles (gpu_dense.c): the same
       bits */
    static const uint32_t cells[][2] = {{4, 4}, {8, 4}, {4, 8}, {8, 8}};
    for (int ci = 0; ci < 4; ci++)
        for (int kind = 0; kind < DENSE_KINDS; kind++) {
            if (janas_g_dense_set(g, (uint32_t)kind, cells[ci][0],
                                  cells[ci][1])) {
                printf("FAIL: kind %d, cell %ux%u not made\n", kind,
                       cells[ci][0], cells[ci][1]);
                failures++;
                continue;
            }
            printf("cell %ux%u\n", cells[ci][0], cells[ci][1]);
            /* lengths: a multiple of 16, 8 past one, 13 past one (Q8_0's are
               whole blocks of 32) */
            uint32_t cs[3] = {256, 264, 269};
            if (kind == 2) {
                cs[1] = 288;
                cs[2] = 2048;
            }
            /* rows: a tile of 32 and part of another, or part of one of 64;
               and over several */
            for (int c = 0; c < 3; c++)
                for (size_t i = 0; i < sizeof ns / sizeof ns[0]; i++) {
                    one(g, kind, 37, cs[c], ns[i]);
                    if (ns[i] > 8)
                        one(g, kind, 100, cs[c], ns[i]);
                }
        }
    janas_gpu_destroy(g);
    if (failures) {
        printf("test_gpu_dense: %d FAILED\n", failures);
        return 1;
    }
    printf("test_gpu_dense: all passed\n");
    return 0;
}
#else
int main(void)
{
    printf("test_gpu_dense: built without Vulkan, skipped\n");
    return 0;
}
#endif
