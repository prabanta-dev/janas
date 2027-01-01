/* SPDX-License-Identifier: GPL-3.0-or-later
   Copyright (C) 2026 Maurizio Cammalleri */
/*
 * test_gpu_router.c - a mixture's routing on the GPU (moe_topk.comp)
 * against the CPU's (route.c janas_route_topk, then Gemma 4's expert
 * scales, and the shared expert's gate by janas_sigmoid_det), bit for bit:
 * the experts chosen, their weights and the gate, on random logits, on
 * logits with exact ties and on logits one ulp apart; and MiniCPM5's
 * routing by sigmoids with a bias for the choice (janas_route_sigmoid),
 * the same way. Skipped without a GPU.
 */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "llm/gpu.h"
#include "llm/route.h"
#include "llm/vmath.h"

#if defined(JANAS_GPU_SPV) && __has_include(<vulkan/vulkan.h>)
#include "llm/gpu_impl.h"
#include "llm/gpu_token_impl.h"

#define janas_spv_moe_topk size_moe_topk
#include "moe_topk.h"
#undef janas_spv_moe_topk
extern const uint32_t janas_spv_moe_topk[];

static int failures;
static uint64_t rng = 0xbe5466cf34e90c6cull;

static float unit(void)
{
    rng ^= rng << 13;
    rng ^= rng >> 7;
    rng ^= rng << 17;
    return (float)(rng % 2000000) / 1e6f - 1.0f;
}

/* n tokens of ne experts, k a token; kind 0 random, 1 a few values
   repeated (ties), 2 neighbours one ulp apart; es: Gemma 4's scales, or
   2: MiniCPM5's routing by sigmoids, the scales its bias of the choice; 3:
   the same among the experts of 4 of 8 groups (Ling 3.0) */
static void one(struct janas_gpu *g, VkPipeline pl, uint32_t ne, uint32_t k,
                uint32_t n, int kind, int es)
{
    const float scale = 3.66f;
    uint32_t groups = es == 3 ? 8 : 0, gused = es == 3 ? 4 : 0;
    int sg = es >= 2;
    if (sg)
        es = 0;
    uint32_t rs = ne + 1;
    float *r = malloc((size_t)n * rs * 4), *sc = malloc(ne * 4);
    for (uint32_t j = 0; j < n; j++)
        for (uint32_t e = 0; e < rs; e++) {
            float v = 4.0f * unit();
            if (kind == 1)
                v = (float)((int)(4.0f * unit())) * 0.5f;
            if (kind == 2)
                v = e % 3 == 0   ? 1.0f
                    : e % 3 == 1 ? nextafterf(1.0f, 2.0f)
                                 : nextafterf(1.0f, 0.0f);
            r[(size_t)j * rs + e] = v;
        }
    for (uint32_t e = 0; e < ne; e++)
        sc[e] = sg ? 0.25f * unit() : 0.5f + (unit() + 1.0f);
    struct stage sr, se, spe, spw, ssh;
    struct stage *all[] = {&sr, &se, &spe, &spw, &ssh};
    for (int i = 0; i < 5; i++)
        memset(all[i], 0, sizeof(struct stage));
    int ok = janas_g_make_stage(g, &sr, (size_t)n * rs * 4, 0) == 0 &&
             janas_g_make_stage(g, &se, ne * 4, 0) == 0 &&
             janas_g_make_stage(g, &spe, (size_t)n * k * 4, 0) == 0 &&
             janas_g_make_stage(g, &spw, (size_t)n * k * 4, 0) == 0 &&
             janas_g_make_stage(g, &ssh, (size_t)n * 4, 0) == 0;
    if (ok) {
        memcpy(sr.map, r, (size_t)n * rs * 4);
        memcpy(se.map, sc, ne * 4);
        struct push_tk pk = {.ne = ne,
                             .rs = rs,
                             .k = k,
                             .n = n,
                             .sh = !sg,
                             .scale = scale,
                             .groups = groups,
                             .gused = gused};
        janas_g_push_addr(pk.eb, sg ? se.addr : 0);
        janas_g_push_addr(pk.r, sr.addr);
        janas_g_push_addr(pk.es, es ? se.addr : 0);
        janas_g_push_addr(pk.pe, spe.addr);
        janas_g_push_addr(pk.pw, spw.addr);
        janas_g_push_addr(pk.shw, ssh.addr);
        VkCommandBufferBeginInfo bb = {
            .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
            .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT};
        VkPipeline bound = VK_NULL_HANDLE;
        ok = g->vkResetCommandBuffer(g->cb, 0) == VK_SUCCESS &&
             g->vkBeginCommandBuffer(g->cb, &bb) == VK_SUCCESS;
        if (ok) {
            janas_gt_bind(g, &bound, pl);
            janas_gt_push(g, &pk, sizeof pk);
            g->vkCmdDispatch(g->cb, n, 1, 1);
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
        printf("FAIL: %u experts, k %u: the GPU's run failed\n", ne, k);
        failures++;
    } else {
        const uint32_t *ge = (const uint32_t *)spe.map;
        const float *gw = (const float *)spw.map, *gs = (const float *)ssh.map;
        size_t bad = 0;
        uint32_t ids[16];
        float w[16];
        for (uint32_t j = 0; j < n; j++) {
            if (sg)
                janas_route_sigmoid_groups(r + (size_t)j * rs, sc, ne, k, scale,
                                           groups ? groups : 1, gused, ids, w);
            else
                janas_route_topk(r + (size_t)j * rs, ne, k, ids, w);
            for (uint32_t i = 0; i < k; i++) {
                float wi = es ? w[i] * sc[ids[i]] : w[i];
                if (ge[j * k + i] != ids[i] || memcmp(&gw[j * k + i], &wi, 4))
                    bad++;
            }
            float sh = sg ? 1.0f : janas_sigmoid_det(r[(size_t)j * rs + ne]);
            if (memcmp(&gs[j], &sh, 4))
                bad++;
        }
        static const char *const kn[] = {"random", "ties", "one ulp apart"};
        printf("%s: %u experts, k %u, %u tokens, %s%s: %zu of %u differ\n",
               bad ? "FAIL" : "ok", ne, k, n, kn[kind],
               groups ? ", by sigmoids with a bias, 4 of 8 groups"
               : sg   ? ", by sigmoids with a bias"
               : es   ? ", expert scales"
                      : "",
               bad, n * (k + 1));
        failures += bad != 0;
    }
    for (int i = 0; i < 5; i++)
        janas_g_free_stage(g, all[i]);
    free(r);
    free(sc);
}

int main(void)
{
    char err[300];
    struct janas_gpu *g = janas_gpu_create(err, sizeof err);
    if (!g) {
        printf("test_gpu_router: no GPU (%s), skipped\n", err);
        return 0;
    }
    VkShaderModule sm = VK_NULL_HANDLE;
    VkPipeline pl = VK_NULL_HANDLE;
    if (janas_g_make_pipeline(g, janas_spv_moe_topk, sizeof(size_moe_topk), &sm,
                              &pl, 0) != VK_SUCCESS) {
        printf("FAIL: shader not made\n");
        failures++;
    } else {
        for (int kind = 0; kind < 3; kind++) {
            one(g, pl, 128, 8, 64, kind, 0);
            one(g, pl, 512, 10, 32, kind, 0);
            one(g, pl, 128, 8, 16, kind, 1);
            one(g, pl, 160, 16, 64, kind, 2);
            one(g, pl, 128, 8, 64, kind, 3);
            one(g, pl, 512, 16, 32, kind, 3);
        }
    }
    if (pl)
        g->vkDestroyPipeline(g->dev, pl, NULL);
    if (sm)
        g->vkDestroyShaderModule(g->dev, sm, NULL);
    janas_gpu_destroy(g);
    if (failures) {
        printf("test_gpu_router: %d FAILED\n", failures);
        return 1;
    }
    printf("test_gpu_router: all passed\n");
    return 0;
}
#else
int main(void)
{
    printf("test_gpu_router: built without Vulkan, skipped\n");
    return 0;
}
#endif
