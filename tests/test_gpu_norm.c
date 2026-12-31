/* SPDX-License-Identifier: GPL-3.0-or-later
   Copyright (C) 2026 Maurizio Cammalleri */
/*
 * test_gpu_norm.c - the GPU's RMS norms against the CPU's rms_norm
 * (janas_rms_scale, then x times the scale times the weight), bit for bit:
 * norm_quant.comp on whole vectors of 256 to 4096 numbers and on their
 * slices (K2-Horizon's norms by groups), and
 * qk_rope.comp on heads of 128, 256 and 512 (q normalized, left in float).
 * Random vectors, and a vector made so that the exact mean of its squares
 * sits just past the midpoint between two floats: the earlier CPU's sum in
 * a double kept the excess and rounded up, the two floats of the GPU's
 * lanes lose it and round to even - one ulp of the scale apart. Skipped
 * without a GPU.
 */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "llm/gpu.h"
#include "llm/quant.h"

#if defined(JANAS_GPU_SPV) && __has_include(<vulkan/vulkan.h>)
#include "llm/gpu_impl.h"
#include "llm/gpu_token_impl.h"

#define janas_spv_norm_quant size_norm_quant
#define janas_spv_qk_rope size_qk_rope
#include "norm_quant.h"
#include "qk_rope.h"
#undef janas_spv_norm_quant
#undef janas_spv_qk_rope
extern const uint32_t janas_spv_norm_quant[], janas_spv_qk_rope[];

static int failures;
static uint64_t rng = 0x243f6a8885a308d3ull;

static float unit(void)
{
    rng ^= rng << 13;
    rng ^= rng >> 7;
    rng ^= rng << 17;
    return (float)(rng % 2000000) / 1e6f - 1.0f;
}

/* n numbers: random at a scale of its own, or (made) 1024, 1/4 and 2^-15
   then zeros - squares 2^20, 2^-4 and 2^-30, whose mean for n a power of
   two lies 2^-30 / n past a midpoint */
static void fill(float *x, uint32_t n, int made)
{
    float s = 0.01f + 3.0f * (unit() + 1.0f);
    for (uint32_t i = 0; i < n; i++)
        x[i] = made ? 0.0f : s * unit();
    if (made) {
        x[0] = 1024.0f;
        x[1] = 0.25f;
        x[2] = ldexpf(1.0f, -15);
    }
}

/* the CPU's rms_norm (model_impl.h) */
static void cpu_norm(float *out, const float *x, const float *w, uint32_t n,
                     float eps)
{
    float scale = janas_rms_scale(x, n, eps);
    for (uint32_t i = 0; i < n; i++)
        out[i] = x[i] * scale * w[i];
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

static void report(const char *what, uint32_t n, uint32_t nv, int made,
                   const float *gpu, const float *cpu, size_t count)
{
    size_t diff = 0, first = 0;
    for (size_t i = 0; i < count; i++)
        if (memcmp(&gpu[i], &cpu[i], 4) != 0 && !diff++)
            first = i;
    printf("%s: %s, %u numbers x %u%s: %zu of %zu differ", diff ? "FAIL" : "ok",
           what, n, nv, made ? ", made" : "", diff, count);
    if (diff)
        printf(" (first %zu: GPU %a CPU %a)", first, gpu[first], cpu[first]);
    printf("\n");
    failures += diff != 0;
}

/* the GPU's quantized blocks (320 bytes each: 256 quants, 16 sums of 16,
   the scale) against janas_q8k_quantize of the CPU's normalized vectors */
static void quants(uint32_t d, uint32_t nv, const uint8_t *gpu,
                   const float *ref)
{
    size_t nb = JANAS_QKN(d), diff = 0;
    struct janas_block_q8k *q = malloc(nb * sizeof *q);
    for (uint32_t v = 0; v < nv; v++) {
        janas_q8k_quantize(ref + (size_t)v * d, q, d);
        for (size_t b = 0; b < nb; b++) {
            const uint8_t *gb = gpu + ((size_t)v * nb + b) * 320;
            diff += memcmp(gb, q[b].qs, 256) != 0 ||
                    memcmp(gb + 256, q[b].bsums, 32) != 0 ||
                    memcmp(gb + 288, &q[b].d, 4) != 0;
        }
    }
    printf("%s: norm_quant's blocks, %u numbers x %u: %zu of %zu differ\n",
           diff ? "FAIL" : "ok", d, nv, diff, nb * nv);
    failures += diff != 0;
    free(q);
}

/* norm_quant.comp: nv vectors of d numbers, weights w, into xn; gs not 0:
   each slice of gs numbers by its own root mean square (K2-Horizon's
   norms by groups), the made vector's excess in every slice */
static void whole(struct janas_gpu *g, VkPipeline pl, uint32_t d, uint32_t nv,
                  int made, float eps, uint32_t gs)
{
    /* a width that is no multiple of 256 (896, 320): a last group padded
       with zeros, nothing read or written past the vector */
    enum { GUARD = 1024 };
    size_t n = (size_t)d * nv, nb = JANAS_QKN(d);
    float *x = malloc(n * 4), *w = malloc(d * 4), *ref = malloc(n * 4);
    uint32_t sl = gs ? gs : d; /* a slice: the whole vector without groups */
    for (uint32_t v = 0; v < nv; v++)
        for (uint32_t o = 0; o < d; o += sl)
            fill(x + (size_t)v * d + o, sl, made && v == 0);
    for (uint32_t i = 0; i < d; i++)
        w[i] = made ? 1.0f : 1.0f + 0.5f * unit();
    for (uint32_t v = 0; v < nv; v++)
        for (uint32_t o = 0; o < d; o += sl)
            cpu_norm(ref + (size_t)v * d + o, x + (size_t)v * d + o, w + o, sl,
                     eps);
    struct stage sx, sw, sq, sn;
    memset(&sx, 0, sizeof sx);
    memset(&sw, 0, sizeof sw);
    memset(&sq, 0, sizeof sq);
    memset(&sn, 0, sizeof sn);
    if (janas_g_make_stage(g, &sx, n * 4, 0) != 0 ||
        janas_g_make_stage(g, &sw, d * 4, 0) != 0 ||
        janas_g_make_stage(g, &sq, (size_t)nv * nb * 320, 0) != 0 ||
        janas_g_make_stage(g, &sn, n * 4 + GUARD, 0) != 0) {
        printf("FAIL: norm_quant: GPU buffers not made\n");
        failures++;
    } else {
        memcpy(sx.map, x, n * 4);
        memcpy(sw.map, w, d * 4);
        memset((uint8_t *)sn.map + n * 4, 0x5a, GUARD);
        struct push_nq pc = {.d = d, .eps = eps, .gs = gs};
        janas_g_push_addr(pc.x, sx.addr);
        janas_g_push_addr(pc.w, sw.addr);
        janas_g_push_addr(pc.q256, sq.addr);
        janas_g_push_addr(pc.xn, sn.addr);
        if (gs)
            printf("groups of %u: ", gs);
        if (submit(g, pl, &pc, sizeof pc, (uint32_t)nb, nv) != 0) {
            printf("FAIL: norm_quant: the GPU's commands failed\n");
            failures++;
        } else {
            report("norm_quant", d, nv, made, (const float *)sn.map, ref, n);
            quants(d, nv, (const uint8_t *)sq.map, ref);
            const uint8_t *past = (const uint8_t *)sn.map + n * 4;
            size_t touched = 0;
            for (size_t i = 0; i < GUARD; i++)
                touched += past[i] != 0x5a;
            if (touched) {
                printf("FAIL: norm_quant, %u numbers: %zu bytes written past "
                       "the vectors\n",
                       d, touched);
                failures++;
            }
        }
    }
    janas_g_free_stage(g, &sx);
    janas_g_free_stage(g, &sw);
    janas_g_free_stage(g, &sq);
    janas_g_free_stage(g, &sn);
    free(x);
    free(w);
    free(ref);
}

/* qk_rope.comp: nh query heads of hd numbers on one token, normalized with
   the weights qn, no rotation, left in float (flags: k's heads not
   normalized, keys and values at sixteen bits) */
/* (post: the heads turned first - pairs (i, i + hd / 2), an angle a pair -
   and normalized after, Hunyuan's order; the CPU's model_attn.c qkv_item) */
static void heads(struct janas_gpu *g, VkPipeline pl, uint32_t hd, uint32_t nh,
                  int made, float eps, int post)
{
    size_t n = (size_t)hd * nh;
    uint32_t half = hd / 2;
    float *q = malloc(n * 4), *w = malloc(hd * 4), *ref = malloc(n * 4),
          *cs = malloc(hd * 4), *tr = malloc(hd * 4);
    for (uint32_t h = 0; h < nh; h++)
        fill(q + (size_t)h * hd, hd, made && h == 0);
    for (uint32_t i = 0; i < hd; i++)
        w[i] = made ? 1.0f : 1.0f + 0.5f * unit();
    for (uint32_t i = 0; i < half; i++) {
        float a = 3.0f * unit();
        cs[i] = cosf(a), cs[half + i] = sinf(a);
    }
    for (uint32_t h = 0; h < nh; h++) {
        const float *x = q + (size_t)h * hd;
        if (post) {
            for (uint32_t i = 0; i < half; i++) {
                float a = x[i], b = x[i + half];
                tr[i] = a * cs[i] - b * cs[half + i];
                tr[i + half] = a * cs[half + i] + b * cs[i];
            }
            x = tr;
        }
        cpu_norm(ref + (size_t)h * hd, x, w, hd, eps);
    }
    struct stage sq, sw, sr;
    memset(&sq, 0, sizeof sq);
    memset(&sw, 0, sizeof sw);
    memset(&sr, 0, sizeof sr);
    if (janas_g_make_stage(g, &sq, n * 4, 0) != 0 ||
        janas_g_make_stage(g, &sw, hd * 4, 0) != 0 ||
        janas_g_make_stage(g, &sr, hd * 4 + 64, 0) != 0) {
        printf("FAIL: qk_rope: GPU buffers not made\n");
        failures++;
    } else {
        memcpy(sq.map, q, n * 4);
        memcpy(sw.map, w, hd * 4);
        memcpy(sr.map, cs, hd * 4);
        struct push_qk pq = {.n_head = nh,
                             .n_kv = 1,
                             .hd = hd,
                             .n_rot = post ? hd : 0,
                             .cap = 256,
                             .qs = (uint32_t)n,
                             .eps = eps,
                             .flags = 2u | 8u | (post ? 4096u : 0u)};
        janas_g_push_addr(pq.qkv, sq.addr);
        janas_g_push_addr(pq.qn, sw.addr);
        janas_g_push_addr(pq.rope, sr.addr);
        if (submit(g, pl, &pq, sizeof pq, nh, 1) != 0) {
            printf("FAIL: qk_rope: the GPU's commands failed\n");
            failures++;
        } else
            report(post ? "qk_rope heads, turned then normalized"
                        : "qk_rope heads",
                   hd, nh, made, (const float *)sq.map, ref, n);
    }
    janas_g_free_stage(g, &sq);
    janas_g_free_stage(g, &sw);
    janas_g_free_stage(g, &sr);
    free(q);
    free(w);
    free(ref);
    free(cs);
    free(tr);
}

int main(void)
{
    char err[300];
    struct janas_gpu *g = janas_gpu_create(err, sizeof err);
    if (!g) {
        printf("test_gpu_norm: no GPU (%s), skipped\n", err);
        return 0;
    }
    VkShaderModule m1 = VK_NULL_HANDLE, m2 = VK_NULL_HANDLE;
    VkPipeline p1 = VK_NULL_HANDLE, p2 = VK_NULL_HANDLE;
    if (janas_g_make_pipeline(g, janas_spv_norm_quant, sizeof(size_norm_quant),
                              &m1, &p1, 0) != VK_SUCCESS ||
        janas_g_make_pipeline(g, janas_spv_qk_rope, sizeof(size_qk_rope), &m2,
                              &p2, 0) != VK_SUCCESS) {
        printf("FAIL: shaders not made\n");
        failures++;
    } else {
        static const uint32_t ds[] = {256, 2048, 4096, 896, 320};
        for (size_t i = 0; i < 5; i++) {
            whole(g, p1, ds[i], 1, 1, 0.0f, 0);
            whole(g, p1, ds[i], 16, 0, 1e-6f, 0);
        }
        /* norms by groups: K2-Horizon's two of 1280 and of 2048, and
           slices of one block */
        static const uint32_t gd[][2] = {
            {2560, 1280}, {4096, 2048}, {1024, 256}};
        for (size_t i = 0; i < 3; i++) {
            whole(g, p1, gd[i][0], 1, 1, 0.0f, gd[i][1]);
            whole(g, p1, gd[i][0], 16, 0, 1e-6f, gd[i][1]);
        }
        static const uint32_t hds[] = {128, 256, 512};
        for (size_t i = 0; i < 3; i++) {
            heads(g, p2, hds[i], 1, 1, 0.0f, 0);
            heads(g, p2, hds[i], 16, 0, 1e-6f, 0);
            /* Hunyuan's order: the rotation, then the norm */
            heads(g, p2, hds[i], 16, 0, 1e-5f, 1);
        }
    }
    if (p1)
        g->vkDestroyPipeline(g->dev, p1, NULL);
    if (p2)
        g->vkDestroyPipeline(g->dev, p2, NULL);
    if (m1)
        g->vkDestroyShaderModule(g->dev, m1, NULL);
    if (m2)
        g->vkDestroyShaderModule(g->dev, m2, NULL);
    janas_gpu_destroy(g);
    if (failures) {
        printf("test_gpu_norm: %d FAILED\n", failures);
        return 1;
    }
    printf("test_gpu_norm: all passed\n");
    return 0;
}
#else
int main(void)
{
    printf("test_gpu_norm: built without Vulkan, skipped\n");
    return 0;
}
#endif
