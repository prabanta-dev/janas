/* SPDX-License-Identifier: GPL-3.0-or-later
   Copyright (C) 2026 Maurizio Cammalleri */
/*
 * test_gpu_act.c - silu_mul.comp, the activation of a dense layer's
 * feed-forward on the GPU, against the CPU's janas_silu_mul_det and
 * janas_gelu_mul_det (vmath.h), bit for bit: gates near zero, in the
 * usual range, and past the clamps of e^x. Skipped without a GPU.
 */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "llm/gpu.h"
#include "llm/vmath.h"

#if defined(JANAS_GPU_SPV) && __has_include(<vulkan/vulkan.h>)
#include "llm/gpu_impl.h"
#include "llm/gpu_token_impl.h"

/* the library's shader (janas_g_spv finds its _xfma variant by address),
   its size from a copy of the header under another name */
#define janas_spv_silu_mul size_silu_mul
#include "silu_mul.h"
#undef janas_spv_silu_mul
extern const uint32_t janas_spv_silu_mul[];

enum { N = 8192 };

static uint64_t rng = 0x9e3779b97f4a7c15ull;

static float unit(void)
{
    rng ^= rng << 13;
    rng ^= rng >> 7;
    rng ^= rng << 17;
    return (float)(rng % 2000000) / 1e6f - 1.0f;
}

/* The shader on g and u, gelu or not: the outputs that differ from the
   CPU's, or -1 if the GPU could not run it */
static long run(struct janas_gpu *g, VkPipeline pl, struct stage *sg,
                struct stage *su, struct stage *sh, const float *gv,
                const float *uv, int gelu)
{
    struct push_sm pm = {.n = N, .gelu = (uint32_t)gelu};
    janas_g_push_addr(pm.g, sg->addr);
    janas_g_push_addr(pm.u, su->addr);
    janas_g_push_addr(pm.h, sh->addr);
    VkCommandBufferBeginInfo bb = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
        .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT};
    VkPipeline bound = VK_NULL_HANDLE;
    if (g->vkResetCommandBuffer(g->cb, 0) != VK_SUCCESS ||
        g->vkBeginCommandBuffer(g->cb, &bb) != VK_SUCCESS)
        return -1;
    janas_gt_bind(g, &bound, pl);
    janas_gt_push(g, &pm, sizeof(pm));
    g->vkCmdDispatch(g->cb, N / 256, 1, 1);
    VkMemoryBarrier mb = {.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
                          .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT,
                          .dstAccessMask = VK_ACCESS_HOST_READ_BIT};
    g->vkCmdPipelineBarrier(g->cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                            VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &mb, 0, NULL, 0,
                            NULL);
    if (g->vkEndCommandBuffer(g->cb) != VK_SUCCESS ||
        janas_gt_submit_list(g, &g->cb, 1, 1) != 0)
        return -1;
    const float *h = (const float *)sh->map;
    long diff = 0;
    for (int i = 0; i < N; i++) {
        float c = gelu ? janas_gelu_mul_det(gv[i], uv[i])
                       : janas_silu_mul_det(gv[i], uv[i]);
        if (memcmp(&c, &h[i], 4) != 0) {
            if (!diff)
                printf("  first at %d: g %a u %a: GPU %a CPU %a\n", i, gv[i],
                       uv[i], h[i], c);
            diff++;
        }
    }
    return diff;
}

int main(void)
{
    char err[300];
    struct janas_gpu *g = janas_gpu_create(err, sizeof err);
    if (!g) {
        printf("test_gpu_act: no GPU (%s), skipped\n", err);
        return 0;
    }
    float *gv = malloc(N * sizeof(float)), *uv = malloc(N * sizeof(float));
    for (int i = 0; i < N; i++) {
        /* near zero, the usual range, past e^30 and e^-88 */
        float r = i % 7 == 0 ? 1e-3f : i % 7 == 1 ? 120.0f : 8.0f;
        gv[i] = r * unit();
        uv[i] = 4.0f * unit();
    }
    struct stage sg, su, sh;
    VkShaderModule sm = VK_NULL_HANDLE;
    VkPipeline pl = VK_NULL_HANDLE;
    int failures = 0;
    memset(&sg, 0, sizeof sg);
    memset(&su, 0, sizeof su);
    memset(&sh, 0, sizeof sh);
    if (janas_g_make_stage(g, &sg, N * 4, 0) != 0 ||
        janas_g_make_stage(g, &su, N * 4, 0) != 0 ||
        janas_g_make_stage(g, &sh, N * 4, 0) != 0 ||
        janas_g_make_pipeline(g, janas_spv_silu_mul, sizeof(size_silu_mul), &sm,
                              &pl, 0) != VK_SUCCESS) {
        printf("FAIL: GPU buffers or shader not made\n");
        failures++;
    } else {
        memcpy(sg.map, gv, N * 4);
        memcpy(su.map, uv, N * 4);
        for (int gelu = 0; gelu <= 1; gelu++) {
            long d = run(g, pl, &sg, &su, &sh, gv, uv, gelu);
            printf("%s: %s, %ld of %d outputs differ\n", d ? "FAIL" : "ok",
                   gelu ? "GELU" : "SiLU", d, N);
            failures += d != 0;
        }
    }
    if (pl)
        g->vkDestroyPipeline(g->dev, pl, NULL);
    if (sm)
        g->vkDestroyShaderModule(g->dev, sm, NULL);
    janas_g_free_stage(g, &sg);
    janas_g_free_stage(g, &su);
    janas_g_free_stage(g, &sh);
    janas_gpu_destroy(g);
    free(gv);
    free(uv);
    if (failures) {
        printf("test_gpu_act: %d FAILED\n", failures);
        return 1;
    }
    printf("test_gpu_act: all passed\n");
    return 0;
}
#else
int main(void)
{
    printf("test_gpu_act: built without Vulkan, skipped\n");
    return 0;
}
#endif
