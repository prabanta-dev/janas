/* SPDX-License-Identifier: GPL-3.0-or-later
   Copyright (C) 2026 Maurizio Cammalleri */
/*
 * test_gpu_mova.c - K2-Horizon's routed values on the GPU
 * (gpu_token_mova.c: mova_table.comp, q4k_matvec.comp with its table, a
 * vector an entry, mova_sum.comp) against the CPU's (model_mova.c: the
 * Q4_K kernel's products, janas_silu_mul_det, the sum in the order the
 * experts were taken), bit for bit: random experts, activations, choices
 * and weights, a count of rows that is no multiple of the workgroups' 64
 * and values written a stride apart with nothing written between them.
 * Skipped without a GPU.
 */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "llm/gpu.h"
#include "llm/quant.h"
#include "llm/vmath.h"

#if defined(JANAS_GPU_SPV) && __has_include(<vulkan/vulkan.h>)
#include "llm/gpu_impl.h"
#include "llm/gpu_token_impl.h"

#define janas_spv_mova_table size_mova_table
#define janas_spv_mova_sum size_mova_sum
#include "mova_sum.h"
#include "mova_table.h"
#undef janas_spv_mova_table
#undef janas_spv_mova_sum
extern const uint32_t janas_spv_mova_table[], janas_spv_mova_sum[];

static int failures;
static uint64_t rng = 0x9e3779b97f4a7c15ull;

static float unit(void)
{
    rng ^= rng << 13;
    rng ^= rng >> 7;
    rng ^= rng << 17;
    return (float)(rng % 2000000) / 1e6f - 1.0f;
}

/* one dispatch of gx by gy by gz workgroups, waited for */
static int submit(struct janas_gpu *g, VkPipeline pl, const void *push,
                  size_t bytes, uint32_t gx, uint32_t gy, uint32_t gz)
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
    g->vkCmdDispatch(g->cb, gx, gy, gz);
    VkMemoryBarrier mb = {.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
                          .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT,
                          .dstAccessMask = VK_ACCESS_HOST_READ_BIT |
                                           VK_ACCESS_SHADER_READ_BIT};
    g->vkCmdPipelineBarrier(g->cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                            VK_PIPELINE_STAGE_HOST_BIT |
                                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                            0, 1, &mb, 0, NULL, 0, NULL);
    if (g->vkEndCommandBuffer(g->cb) != VK_SUCCESS)
        return -1;
    return janas_gt_submit_list(g, &g->cb, 1, 1);
}

/* ne experts of kvd rows on dm numbers, n tokens taking k each, their
   values vs floats apart */
static void one(struct janas_gpu *g, VkPipeline p_tab, VkPipeline p_dot,
                VkPipeline p_sum, uint32_t ne, uint32_t kvd, uint32_t dm,
                uint32_t n, uint32_t k, uint32_t vs)
{
    enum { MARK = 0x5a };
    uint32_t nb = dm / JANAS_QK, np = n * k;
    size_t eb = (size_t)kvd * nb * sizeof(struct janas_block_q4k),
           wb = (size_t)ne * eb, xb = (size_t)nb * 320;
    struct janas_block_q4k *w = malloc(wb);
    struct janas_block_q8k *xq = malloc((size_t)n * nb * sizeof *xq);
    float *row = malloc(dm * sizeof(float)), *ref = malloc((size_t)n * kvd * 4);
    uint32_t *pe = malloc(np * 4);
    float *pw = malloc(np * 4);
    for (size_t r = 0; r < (size_t)ne * kvd; r++) {
        for (uint32_t i = 0; i < dm; i++)
            row[i] = unit();
        janas_q4k_quantize(row, w + r * nb, dm);
    }
    for (uint32_t j = 0; j < n; j++) {
        for (uint32_t i = 0; i < dm; i++)
            row[i] = 3.0f * unit();
        janas_q8k_quantize(row, xq + (size_t)j * nb, dm);
        /* k experts, none twice, in no order; weights of both signs */
        for (uint32_t i = 0; i < k; i++) {
            uint32_t e, seen;
            do {
                e = (uint32_t)(rng >> 33) % ne;
                rng = rng * 6364136223846793005ull + 1442695040888963407ull;
                seen = 0;
                for (uint32_t q = 0; q < i; q++)
                    seen |= pe[j * k + q] == e;
            } while (seen);
            pe[j * k + i] = e;
            pw[j * k + i] = 2.5f * unit();
        }
    }
    /* the CPU's values (model_mova.c sum_worker) */
    for (uint32_t j = 0; j < n; j++)
        for (uint32_t r = 0; r < kvd; r++) {
            float v = 0.0f;
            for (uint32_t i = 0; i < k; i++) {
                const struct janas_block_q4k *wr =
                    w + ((size_t)pe[j * k + i] * kvd + r) * nb;
                float y = janas_q4k_dot(wr, xq + (size_t)j * nb, nb);
                float t = janas_silu_mul_det(y, pw[j * k + i]);
                v = i ? v + t : t;
            }
            ref[(size_t)j * kvd + r] = v;
        }
    struct stage sw, sx, se, sp, st, sy, sv;
    struct stage *all[7] = {&sw, &sx, &se, &sp, &st, &sy, &sv};
    size_t bytes[7] = {wb,
                       (size_t)n * xb,
                       np * 4,
                       np * 4,
                       (size_t)np * 64,
                       (size_t)np * kvd * 4,
                       (size_t)n * vs * 4};
    int made = 1;
    for (int i = 0; i < 7; i++)
        memset(all[i], 0, sizeof *all[i]);
    for (int i = 0; i < 7 && made; i++)
        made = janas_g_make_stage(g, all[i], bytes[i], 0) == 0;
    if (!made) {
        printf("FAIL: GPU buffers not made\n");
        failures++;
    } else {
        memcpy(sw.map, w, wb);
        /* the activations as the shaders read them: 256 quants, the 16
           sums, the scale, 320 bytes a block */
        memset(sx.map, 0, bytes[1]);
        for (size_t b = 0; b < (size_t)n * nb; b++) {
            uint8_t *d = sx.map + b * 320;
            memcpy(d, xq[b].qs, 256);
            memcpy(d + 256, xq[b].bsums, 32);
            memcpy(d + 288, &xq[b].d, 4);
        }
        memcpy(se.map, pe, np * 4);
        memcpy(sp.map, pw, np * 4);
        memset(sv.map, MARK, bytes[6]);
        struct push_vt pt = {.np = np,
                             .k = k,
                             .eb = (uint32_t)eb,
                             .xb = (uint32_t)xb,
                             .yb = kvd * 4,
                             .ys = kvd};
        janas_g_push_addr(pt.w, sw.addr);
        janas_g_push_addr(pt.x, sx.addr);
        janas_g_push_addr(pt.y, sy.addr);
        janas_g_push_addr(pt.pe, se.addr);
        janas_g_push_addr(pt.tab, st.addr);
        struct push pm = {.rows = kvd, .nb = nb, .nv = 3 * np};
        janas_g_push_addr(pm.w, st.addr);
        struct push_vs ps = {.kvd = kvd, .k = k, .vs = vs};
        janas_g_push_addr(ps.y, sy.addr);
        janas_g_push_addr(ps.pw, sp.addr);
        janas_g_push_addr(ps.v, sv.addr);
        if (submit(g, p_tab, &pt, sizeof pt, (np + 63) / 64, 1, 1) != 0 ||
            submit(g, p_dot, &pm, sizeof pm, 1, (kvd + 63) / 64, np) != 0 ||
            submit(g, p_sum, &ps, sizeof ps, (kvd + 63) / 64, n, 1) != 0) {
            printf("FAIL: the GPU's commands failed\n");
            failures++;
        } else {
            size_t diff = 0, touched = 0;
            const uint8_t *v = sv.map;
            for (uint32_t j = 0; j < n; j++) {
                diff += memcmp(v + (size_t)j * vs * 4, ref + (size_t)j * kvd,
                               (size_t)kvd * 4) != 0;
                for (size_t i = (size_t)kvd * 4; i < (size_t)vs * 4; i++)
                    touched += v[(size_t)j * vs * 4 + i] != MARK;
            }
            printf("%s: %u experts of %u rows on %u, %u tokens taking %u: "
                   "%zu of %u tokens' values differ, %zu bytes written "
                   "between them\n",
                   diff || touched ? "FAIL" : "ok", ne, kvd, dm, n, k, diff, n,
                   touched);
            failures += diff != 0 || touched != 0;
        }
    }
    for (int i = 0; i < 7; i++)
        janas_g_free_stage(g, all[i]);
    free(w);
    free(xq);
    free(row);
    free(ref);
    free(pe);
    free(pw);
}

int main(void)
{
    char err[300];
    struct janas_gpu *g = janas_gpu_create(err, sizeof err);
    if (!g) {
        printf("test_gpu_mova: no GPU (%s), skipped\n", err);
        return 0;
    }
    VkShaderModule m[3] = {VK_NULL_HANDLE, VK_NULL_HANDLE, VK_NULL_HANDLE};
    VkPipeline p[3] = {VK_NULL_HANDLE, VK_NULL_HANDLE, VK_NULL_HANDLE};
    if (janas_g_make_pipeline(g, janas_spv_mova_table, sizeof(size_mova_table),
                              &m[0], &p[0], 0) != VK_SUCCESS ||
        janas_g_make_q4k_id(g, &m[1], &p[1], 1) != VK_SUCCESS ||
        janas_g_make_pipeline(g, janas_spv_mova_sum, sizeof(size_mova_sum),
                              &m[2], &p[2], 0) != VK_SUCCESS) {
        printf("FAIL: shaders not made\n");
        failures++;
    } else {
        /* K2-Horizon-MoVA's shape, smaller; rows that end inside a
           workgroup; one expert a token; a single token */
        one(g, p[0], p[1], p[2], 16, 256, 512, 9, 4, 256 + 40);
        one(g, p[0], p[1], p[2], 5, 100, 256, 7, 3, 133);
        one(g, p[0], p[1], p[2], 3, 64, 768, 130, 1, 64);
        one(g, p[0], p[1], p[2], 64, 128, 256, 1, 4, 128);
    }
    for (int i = 0; i < 3; i++) {
        if (p[i])
            g->vkDestroyPipeline(g->dev, p[i], NULL);
        if (m[i])
            g->vkDestroyShaderModule(g->dev, m[i], NULL);
    }
    janas_gpu_destroy(g);
    if (failures) {
        printf("test_gpu_mova: %d FAILED\n", failures);
        return 1;
    }
    printf("test_gpu_mova: all passed\n");
    return 0;
}
#else
int main(void)
{
    printf("test_gpu_mova: built without Vulkan, skipped\n");
    return 0;
}
#endif
