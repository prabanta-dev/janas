/* SPDX-License-Identifier: GPL-3.0-or-later
   Copyright (C) 2026 Maurizio Cammalleri */
/*
 * test_gpu_hcquant.c - the inputs of qwen4exp's quantized mixes on the GPU
 * (gpu_token_hc.c hc_quant_in: norm_quant.comp with no weights) against
 * the CPU's janas_q8k_quantize, which model_hc.c's product uses for a mix
 * quantized in the file (ggml-org's Q4_K_M has its attention's mixes in
 * Q8_0): every scale, quant and sum of both the blocks of 256 and the
 * blocks of 32, bit for bit. Widths of a stream (2048) and of the four
 * streams together (8192); random vectors and vectors with one large value
 * among small ones. The products after them are gpu_check's. Skipped
 * without a GPU.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "llm/gpu.h"
#include "llm/quant.h"

#if defined(JANAS_GPU_SPV) && __has_include(<vulkan/vulkan.h>)
#include "llm/gpu_impl.h"
#include "llm/gpu_token_impl.h"

#define janas_spv_norm_quant size_norm_quant
#include "norm_quant.h"
#undef janas_spv_norm_quant
extern const uint32_t janas_spv_norm_quant[];

/* a block on the GPU: 80 words - 64 of quants, 8 of sums of 16, then the
   scale (blocks of 256) or the eight scales (blocks of 32) */
#define GPU_BLOCK_WORDS 80u

static int failures;
static uint64_t rng = 0x13198a2e03707344ull;

static float unit(void)
{
    rng ^= rng << 13;
    rng ^= rng >> 7;
    rng ^= rng << 17;
    return (float)(rng % 2000000) / 1e6f - 1.0f;
}

/* n numbers at a scale of their own; with spike, one in 97 a hundred times
   larger (the small ones beside it are what the blocks of 32 keep) */
static void fill(float *x, uint32_t n, int spike)
{
    float s = 0.01f + 3.0f * (unit() + 1.0f);
    for (uint32_t i = 0; i < n; i++)
        x[i] = s * unit() * (spike && i % 97 == 0 ? 100.0f : 1.0f);
}

static int submit(struct janas_gpu *g, VkPipeline pl, const void *push,
                  size_t bytes, uint32_t gx, uint32_t gy)
{
    VkCommandBufferBeginInfo bb = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
        .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT};
    VkPipeline bound = VK_NULL_HANDLE;
    if (g->vkResetCommandBuffer(g->cb, 0) != VK_SUCCESS ||
        g->vkBeginCommandBuffer(g->cb, &bb) != VK_SUCCESS)
        return -1;
    janas_gt_bind(g, &bound, pl);
    janas_gt_push(g, push, bytes);
    g->vkCmdDispatch(g->cb, gx, gy, 1);
    VkMemoryBarrier mb = {.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
                          .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT,
                          .dstAccessMask = VK_ACCESS_HOST_READ_BIT};
    g->vkCmdPipelineBarrier(g->cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                            VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &mb, 0, NULL, 0,
                            NULL);
    if (g->vkEndCommandBuffer(g->cb) != VK_SUCCESS)
        return -1;
    return janas_gt_submit_list(g, &g->cb, 1, 1);
}

/* how many of a block's fields differ between the GPU's words (q256, q32)
   and the CPU's block c */
static int block_diff(const uint32_t *q256, const uint32_t *q32,
                      const struct janas_block_q8k *c)
{
    int diff = 0;
    diff += memcmp(q256, c->qs, JANAS_QK) != 0;
    diff += memcmp(q256 + 64, c->bsums, sizeof c->bsums) != 0;
    diff += memcmp(q256 + 72, &c->d, 4) != 0;
    diff += memcmp(q32, c->qs32, JANAS_QK) != 0;
    diff += memcmp(q32 + 64, c->bsums32, sizeof c->bsums32) != 0;
    diff += memcmp(q32 + 72, c->d32, sizeof c->d32) != 0;
    return diff;
}

/* nv vectors of d numbers quantized on both sides */
static void one(struct janas_gpu *g, VkPipeline pl, uint32_t d, uint32_t nv,
                int spike)
{
    size_t n = (size_t)d * nv, nb = n / JANAS_QK;
    float *x = malloc(n * 4);
    struct janas_block_q8k *ref = malloc(nb * sizeof *ref);
    for (uint32_t v = 0; v < nv; v++) {
        fill(x + (size_t)v * d, d, spike);
        janas_q8k_quantize(x + (size_t)v * d, ref + (size_t)v * (d / JANAS_QK),
                           d);
    }
    struct stage sx, sq, s32;
    memset(&sx, 0, sizeof sx);
    memset(&sq, 0, sizeof sq);
    memset(&s32, 0, sizeof s32);
    if (janas_g_make_stage(g, &sx, n * 4, 0) != 0 ||
        janas_g_make_stage(g, &sq, nb * GPU_BLOCK_WORDS * 4, 0) != 0 ||
        janas_g_make_stage(g, &s32, nb * GPU_BLOCK_WORDS * 4, 0) != 0) {
        printf("FAIL: GPU buffers not made\n");
        failures++;
    } else {
        memcpy(sx.map, x, n * 4);
        /* no weights: the numbers themselves quantized, as hc_quant_in */
        struct push_nq pc = {.d = d};
        janas_g_push_addr(pc.x, sx.addr);
        janas_g_push_addr(pc.q256, sq.addr);
        janas_g_push_addr(pc.q32, s32.addr);
        if (submit(g, pl, &pc, sizeof pc, d / JANAS_QK, nv) != 0) {
            printf("FAIL: the GPU's commands failed\n");
            failures++;
        } else {
            size_t diff = 0, first = 0;
            for (size_t b = 0; b < nb; b++)
                if (block_diff((const uint32_t *)sq.map + b * GPU_BLOCK_WORDS,
                               (const uint32_t *)s32.map + b * GPU_BLOCK_WORDS,
                               ref + b) &&
                    !diff++)
                    first = b;
            printf("%s: %u numbers x %u%s: %zu of %zu blocks differ",
                   diff ? "FAIL" : "ok", d, nv, spike ? ", spiked" : "", diff,
                   nb);
            if (diff)
                printf(" (first: block %zu)", first);
            printf("\n");
            failures += diff != 0;
        }
    }
    janas_g_free_stage(g, &sx);
    janas_g_free_stage(g, &sq);
    janas_g_free_stage(g, &s32);
    free(x);
    free(ref);
}

int main(void)
{
    char err[300];
    struct janas_gpu *g = janas_gpu_create(err, sizeof err);
    if (!g) {
        printf("test_gpu_hcquant: no GPU (%s), skipped\n", err);
        return 0;
    }
    VkShaderModule m = VK_NULL_HANDLE;
    VkPipeline p = VK_NULL_HANDLE;
    if (janas_g_make_pipeline(g, janas_spv_norm_quant, sizeof(size_norm_quant),
                              &m, &p, 0) != VK_SUCCESS) {
        printf("FAIL: shader not made\n");
        failures++;
    } else {
        /* a stream's width, the gates' rank, and the four streams' */
        static const uint32_t ds[] = {256, 2048, 8192};
        for (size_t i = 0; i < sizeof ds / sizeof ds[0]; i++) {
            one(g, p, ds[i], 1, 0);
            one(g, p, ds[i], 9, 0);
            one(g, p, ds[i], 9, 1);
        }
    }
    if (p)
        g->vkDestroyPipeline(g->dev, p, NULL);
    if (m)
        g->vkDestroyShaderModule(g->dev, m, NULL);
    janas_gpu_destroy(g);
    if (failures) {
        printf("test_gpu_hcquant: %d FAILED\n", failures);
        return 1;
    }
    printf("test_gpu_hcquant: all passed\n");
    return 0;
}
#else
int main(void)
{
    printf("test_gpu_hcquant: built without Vulkan, skipped\n");
    return 0;
}
#endif
