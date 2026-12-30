/* SPDX-License-Identifier: GPL-3.0-or-later
   Copyright (C) 2026 Maurizio Cammalleri */
/*
 * test_gpu_attn.c - the GPU's attention over an eight-bit cache against the
 * CPU's, bit for bit: the query at sixteen bits (qk_rope.comp, no norm nor
 * RoPE), the runs (attn_decode.comp, or attn_tile.comp where it takes the
 * geometry: a block's tokens in tiles) and their merge (attn_merge.comp, its
 * float outputs) against janas_attn_run's sixteen-bit way on the same
 * floats and cache. Several geometries (2, 4, 8 and 1 query heads a KV
 * head, heads of 64, 128 and 256), single tokens and blocks crossing a
 * chunk's boundary, a sliding window, and a query aligned with a key so
 * that the score's integer sum passes 2^24; the query turned by
 * qk_rope.comp's RoPE, both pairings (NeoX's, and Muse-Glimmer's adjacent
 * pairs with its 16 query heads a KV head, window and gate), against the
 * same turn made here as model_attn.c makes it. Caches of sixteen bits too
 * (Gemma 4's I16, F16, BF16): the query in float, the scores and values in
 * the order of the CPU's AVX2 kernels; and four-bit values (k8v4), turned
 * back after the merge. Skipped without a GPU.
 */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "common/pool.h"
#include "llm/attention.h"
#include "llm/gpu.h"
#include "llm/kv_format.h"
#include "llm/vmath.h"

#if defined(JANAS_GPU_SPV) && __has_include(<vulkan/vulkan.h>)
#include "llm/gpu_impl.h"
#include "llm/gpu_token_impl.h"

/* the library's shaders (janas_g_spv finds their _xfma variants by
   address), their sizes from copies of the headers under other names */
#define janas_spv_attn_decode size_attn_decode
#define janas_spv_attn_tile size_attn_tile
#define janas_spv_attn_merge size_attn_merge
#define janas_spv_qk_rope size_qk_rope
#include "attn_decode.h"
#include "attn_tile.h"
#include "attn_merge.h"
#include "qk_rope.h"
#undef janas_spv_attn_decode
#undef janas_spv_attn_tile
#undef janas_spv_attn_merge
#undef janas_spv_qk_rope
extern const uint32_t janas_spv_attn_decode[], janas_spv_attn_tile[],
    janas_spv_attn_merge[], janas_spv_qk_rope[];

static int failures;

static uint64_t rng = 0x2545f4914f6cdd1dull;

static uint32_t rnd(void)
{
    rng ^= rng << 13;
    rng ^= rng >> 7;
    rng ^= rng << 17;
    return (uint32_t)rng;
}

/* uniform in [-1, 1) */
static float unit(void)
{
    return (float)(rnd() % 2000000) / 1e6f - 1.0f;
}

struct geo {
    uint32_t n_head, n_kv, hd, pos0, n, window;
    int big; /* token 0, head 0's query aligned with a key at full scale */
    int rot; /* the query turned first (RoPE over the whole head): 1 the
                pairs (i, i + hd / 2), 2 the pairs (2i, 2i + 1) */
};

/* RoPE on a head of hd numbers as model_attn.c's rope_neox and rope_adj:
   pair i by cs[i], sn[i] */
static void turn_head(float *v, uint32_t hd, const float *cs, const float *sn,
                      int adj)
{
    for (uint32_t i = 0; i < hd / 2; i++) {
        uint32_t ia = adj ? 2 * i : i, ib = adj ? 2 * i + 1 : i + hd / 2;
        float a = v[ia], b = v[ib];
        v[ia] = a * cs[i] - b * sn[i];
        v[ib] = a * sn[i] + b * cs[i];
    }
}

struct gpu_kit {
    struct janas_gpu *g;
    VkShaderModule sm_qk, sm_at, sm_am;
    VkPipeline p_qk, p_at, p_am;
};

static int stage(struct janas_gpu *g, struct stage *s, size_t bytes)
{
    memset(s, 0, sizeof(*s));
    if (janas_g_make_stage(g, s, bytes, 0) != 0)
        return -1;
    memset(s->map, 0, bytes);
    return 0;
}

static void drop(struct gpu_kit *k)
{
    struct janas_gpu *g = k->g;
    VkPipeline p[3] = {k->p_qk, k->p_at, k->p_am};
    VkShaderModule m[3] = {k->sm_qk, k->sm_at, k->sm_am};
    for (int i = 0; i < 3; i++) {
        if (p[i])
            g->vkDestroyPipeline(g->dev, p[i], NULL);
        if (m[i])
            g->vkDestroyShaderModule(g->dev, m[i], NULL);
    }
    memset(&k->sm_qk, 0, sizeof(*k) - sizeof(k->g));
}

/* Rows of a format of kv_format.h (I16, F16, BF16 or Q4R) from random
   floats, as janas_kv_put stores them, each with its scale */
static void put_rows(int kt, size_t rows, uint32_t hd, uint8_t *dst,
                     float *scale, float range)
{
    float x[512];
    size_t rb = janas_kv_row_bytes(kt, hd);
    for (size_t r = 0; r < rows; r++) {
        for (uint32_t i = 0; i < hd; i++)
            x[i] = range * unit();
        scale[r] = janas_kv_put(kt, x, hd, dst + r * rb, NULL);
    }
}

/* One geometry: the CPU's outputs and the GPU's, compared. With gate
   set, each output times sigmoid of a gate (qwen3.5's attention): the
   CPU's janas_gate_det, as model_attn.c applies it, against
   attn_merge.comp's. kt, vt: the cache's keys and values, eight bits (I8)
   or sixteen (I16, F16, BF16: Gemma 4's, keys and values alike, the query
   in float, no qk_rope.comp), or eight-bit keys and four-bit values
   (Q4R: k8v4) */
static void one(struct janas_gpu *g, struct janas_pool *pool,
                const struct geo *e, int tile, int gate, int kt, int vt)
{
    uint32_t nh = e->n_head, nkv = e->n_kv, hd = e->hd, n = e->n;
    uint32_t cap = (e->pos0 + n + ATT_RUN - 1) / ATT_RUN * ATT_RUN;
    uint32_t qd = nh * hd, gt = nh / nkv;
    size_t rows = (size_t)nkv * cap;
    int wide = janas_kv_wide(kt);
    size_t rb = janas_kv_row_bytes(kt, hd), vb = janas_kv_row_bytes(vt, hd);
    float *q = malloc(sizeof(float) * n * qd);
    float *out = malloc(sizeof(float) * n * qd);
    float *gv = malloc(sizeof(float) * n * qd);
    int8_t *k = malloc(rows * rb), *v = malloc(rows * vb);
    float *ks = malloc(sizeof(float) * rows),
          *vs = malloc(sizeof(float) * rows);
    for (size_t i = 0; i < rows * hd; i++) {
        k[i] = (int8_t)((int)(rnd() % 255) - 127);
        int8_t x = (int8_t)((int)(rnd() % 255) - 127);
        if (i < rows * vb) /* four-bit rows are shorter */
            v[i] = x;
    }
    for (size_t i = 0; i < rows; i++) {
        ks[i] = 0.002f + (rnd() % 1000) * 2e-5f;
        vs[i] = 0.001f + (rnd() % 1000) * 1e-5f;
    }
    if (wide)
        put_rows(kt, rows, hd, (uint8_t *)k, ks, 1.5f);
    if (vt != JANAS_KVT_I8)
        put_rows(vt, rows, hd, (uint8_t *)v, vs, 1.0f);
    for (size_t i = 0; i < (size_t)n * qd; i++)
        q[i] = 3.0f * unit();
    /* gates over the whole range: near 0, the tails, past the clamps */
    for (size_t i = 0; i < (size_t)n * qd; i++)
        gv[i] = i % 5 == 0 ? 120.0f * unit() : 8.0f * unit();
    if (e->big && !wide) {
        /* the key at position pos0 / 2 of KV head 0 the query's signs at
           127: q.k about 32639 x 127 x hd / 2, past 2^24 */
        size_t r = e->pos0 / 2;
        for (uint32_t i = 0; i < hd; i++) {
            q[i] = i % 3 ? 2.5f : -2.5f;
            k[r * hd + i] = q[i] > 0 ? 127 : -127;
        }
    }
    /* the turn: a token's cos then sin, hd / 2 each, as gpu_token.c lays
       them out; the CPU's query turned here, the GPU's by qk_rope.comp */
    float *rope = calloc((size_t)n * hd + 16, sizeof(float));
    float *qc = malloc(sizeof(float) * n * qd);
    memcpy(qc, q, sizeof(float) * n * qd);
    for (uint32_t j = 0; e->rot && j < n; j++) {
        float *cs = rope + (size_t)j * hd, *sn = cs + hd / 2;
        for (uint32_t i = 0; i < hd / 2; i++) {
            float th = (float)(e->pos0 + j) *
                       powf(10000.0f, -2.0f * (float)i / (float)hd);
            cs[i] = cosf(th);
            sn[i] = sinf(th);
        }
        for (uint32_t h = 0; h < nh; h++)
            turn_head(qc + (size_t)j * qd + (size_t)h * hd, hd, cs, sn,
                      e->rot == 2);
    }
    /* the CPU */
    struct janas_attn *a =
        janas_attn_create(nh, nkv, hd, cap, 4, JANAS_ATTN_INT16);
    if (!a) {
        printf("FAIL: attention not created\n");
        failures++;
        return;
    }
    janas_attn_set_window(a, e->window);
    janas_attn_set_kv(a, kt, vt);
    janas_attn_run(a, pool, qc, k, ks, v, vs, n, e->pos0, out);
    janas_attn_destroy(a);
    if (gate)
        for (size_t i = 0; i < (size_t)n * qd; i++)
            out[i] = janas_gate_det(out[i], gv[i]);

    /* the GPU */
    struct gpu_kit kit = {.g = g};
    uint32_t ga = janas_gt_att_g(gt, hd), hg = ga ? gt / ga : 0;
    /* eight-bit keys of heads past 256: q at eight bits on the GPU, not
       the CPU's bits - only close (the turn of four-bit values checked) */
    int exact = wide || janas_gt_q16_on(hd);
    uint32_t nch = cap / ATT_RUN;
    size_t ps = (size_t)nh * nch * (hd + 2);
    struct stage sq, sk, sv, sks, svs, spart, sq256, sxf, spos, srope, sg;
    int ok =
        ga && stage(g, &sq, sizeof(float) * n * qd) == 0 &&
        stage(g, &sk, rows * rb) == 0 && stage(g, &sv, rows * vb) == 0 &&
        stage(g, &sks, sizeof(float) * rows) == 0 &&
        stage(g, &svs, sizeof(float) * rows) == 0 &&
        stage(g, &spart, sizeof(float) * n * ps) == 0 &&
        stage(g, &sq256, (size_t)n * qd / 256 * 320) == 0 &&
        stage(g, &sxf, sizeof(float) * n * qd) == 0 &&
        stage(g, &spos, 64) == 0 &&
        stage(g, &srope, sizeof(float) * ((size_t)n * hd + 16)) == 0 &&
        stage(g, &sg, sizeof(float) * n * qd) == 0 &&
        janas_g_make_pipeline(g, janas_spv_qk_rope, sizeof(size_qk_rope),
                              &kit.sm_qk, &kit.p_qk, 0) == VK_SUCCESS &&
        (tile ? janas_g_make_pipeline_sg(g, janas_spv_attn_tile,
                                         sizeof(size_attn_tile), &kit.sm_at,
                                         &kit.p_at, ga, 8) >= 8
              : janas_g_make_pipeline_sg(
                    g, janas_spv_attn_decode, sizeof(size_attn_decode),
                    &kit.sm_at, &kit.p_at, janas_gt_att_kind(ga, hd, kt, vt),
                    g->sg) != 0) &&
        janas_g_make_pipeline(g, janas_spv_attn_merge, sizeof(size_attn_merge),
                              &kit.sm_am, &kit.p_am, 0) == VK_SUCCESS;
    if (!ok) {
        printf("FAIL: %u/%u/%u: GPU buffers or shaders not made\n", nh, nkv,
               hd);
        failures++;
        drop(&kit);
        return;
    }
    memcpy(sq.map, q, sizeof(float) * n * qd);
    memcpy(sk.map, k, rows * rb);
    memcpy(sv.map, v, rows * vb);
    memcpy(sks.map, ks, sizeof(float) * rows);
    memcpy(svs.map, vs, sizeof(float) * rows);
    memcpy(spos.map, &e->pos0, 4);
    memcpy(sg.map, gv, sizeof(float) * n * qd);
    memcpy(srope.map, rope, sizeof(float) * (size_t)n * hd);

    struct push_qk pq = {.n_head = nh,
                         .n_kv = nkv,
                         .hd = hd,
                         .n_rot = e->rot ? hd : 0,
                         .cap = cap,
                         .qs = qd,
                         .eps = 1e-6f,
                         .flags = (exact ? 1u | 2u | 4u : 1u | 2u) |
                                  (e->rot == 2 ? 1024u : 0u)};
    janas_g_push_addr(pq.qkv, sq.addr);
    janas_g_push_addr(pq.rope, srope.addr);
    janas_g_push_addr(pq.kc, sk.addr);
    janas_g_push_addr(pq.vc, sv.addr);
    janas_g_push_addr(pq.ks, sks.addr);
    janas_g_push_addr(pq.vs, svs.addr);
    janas_g_push_addr(pq.pos, spos.addr);
    struct push_at pa = {.n_head = nh,
                         .n_kv = nkv,
                         .hd = hd,
                         .cap = cap,
                         .nch = nch,
                         .scale = 1.0f / sqrtf((float)hd),
                         .qs = qd,
                         .ps = (uint32_t)ps,
                         .flags = wide ? 2u : 1u,
                         .hg = hg,
                         .window = e->window};
    janas_g_push_addr(pa.q, sq.addr);
    janas_g_push_addr(pa.kc, sk.addr);
    janas_g_push_addr(pa.vc, sv.addr);
    janas_g_push_addr(pa.ks, sks.addr);
    janas_g_push_addr(pa.vs, svs.addr);
    janas_g_push_addr(pa.part, spart.addr);
    janas_g_push_addr(pa.pos, spos.addr);
    struct push_am pm = {.hd = hd,
                         .nch = nch,
                         .ps = (uint32_t)ps,
                         .gs = qd,
                         .window = e->window,
                         .turn = vt == JANAS_KVT_Q4R};
    janas_g_push_addr(pm.part, spart.addr);
    janas_g_push_addr(pm.q256, sq256.addr);
    janas_g_push_addr(pm.pos, spos.addr);
    janas_g_push_addr(pm.xf, sxf.addr);
    if (gate)
        janas_g_push_addr(pm.gate, sg.addr);

    VkCommandBufferBeginInfo bb = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
        .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT};
    VkPipeline bound = VK_NULL_HANDLE;
    ok = g->vkResetCommandBuffer(g->cb, 0) == VK_SUCCESS &&
         g->vkBeginCommandBuffer(g->cb, &bb) == VK_SUCCESS;
    if (ok) {
        if (!wide) { /* the query to sixteen bits */
            janas_gt_bind(g, &bound, kit.p_qk);
            janas_gt_push(g, &pq, sizeof(pq));
            g->vkCmdDispatch(g->cb, nh, n, 1);
            janas_g_compute_barrier(g);
        }
        janas_gt_bind(g, &bound, kit.p_at);
        if (tile) {
            /* 16 / G tokens a tile, as gpu_token_rec.c */
            uint32_t tt = 16 / ga;
            pa.nt = n;
            janas_gt_push(g, &pa, sizeof(pa));
            g->vkCmdDispatch(g->cb, nkv * nch, (n + tt - 1) / tt, 1);
        } else {
            janas_gt_push(g, &pa, sizeof(pa));
            g->vkCmdDispatch(g->cb, nkv * hg * nch, n, 1);
        }
        janas_g_compute_barrier(g);
        janas_gt_bind(g, &bound, kit.p_am);
        janas_gt_push(g, &pm, sizeof(pm));
        g->vkCmdDispatch(g->cb, qd / 256, n, 1);
        /* the writes made visible to the host once the fence signals */
        VkMemoryBarrier mb = {.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
                              .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT,
                              .dstAccessMask = VK_ACCESS_HOST_READ_BIT};
        g->vkCmdPipelineBarrier(g->cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &mb, 0, NULL,
                                0, NULL);
        ok = g->vkEndCommandBuffer(g->cb) == VK_SUCCESS &&
             janas_gt_submit_list(g, &g->cb, 1, 1) == 0;
    }
    if (!ok) {
        printf("FAIL: %u/%u/%u: the GPU's commands failed\n", nh, nkv, hd);
        failures++;
    } else {
        const float *gx = (const float *)sxf.map;
        size_t diff = 0, first = 0;
        float worst = 0.0f, err = 0.0f, top = 0.0f;
        for (size_t i = 0; i < (size_t)n * qd; i++) {
            err = fmaxf(err, fabsf(gx[i] - out[i]));
            top = fmaxf(top, fabsf(out[i]));
        }
        int bad = exact ? 0 : !(err <= 2e-2f * top);
        for (size_t i = 0; exact && i < (size_t)n * qd; i++)
            if (memcmp(&gx[i], &out[i], 4) != 0) {
                if (!diff)
                    first = i;
                if (getenv("TEST_GPU_ATTN_DUMP"))
                    printf("  %zu: GPU %a CPU %a\n", i, gx[i], out[i]);
                diff++;
                float r = fabsf(gx[i] - out[i]) / (fabsf(out[i]) + 1e-30f);
                if (r > worst)
                    worst = r;
            }
        printf("%s: %s%s, heads %u/%u, hd %u, pos %u, %u token(s), window "
               "%u%s%s%s: %zu of %zu outputs differ",
               diff || bad ? "FAIL" : "ok", tile ? "tile" : "decode",
               vt == JANAS_KVT_Q4R    ? ", k8v4"
               : kt == JANAS_KVT_I16  ? ", I16"
               : kt == JANAS_KVT_F16  ? ", F16"
               : kt == JANAS_KVT_BF16 ? ", BF16"
                                      : "",
               nh, nkv, hd, e->pos0, n, e->window,
               e->big ? ", sum past 2^24" : "",
               e->rot == 2 ? ", turned (adjacent)"
               : e->rot    ? ", turned"
                           : "",
               gate ? ", gated" : "", diff, (size_t)n * qd);
        if (diff)
            printf(" (first %zu: GPU %.9g CPU %.9g, worst relative %.3g)",
                   first, gx[first], out[first], worst);
        if (!exact)
            printf(" - not compared bit for bit (q at eight bits): error "
                   "%.3g of the largest output",
                   err / top);
        printf("\n");
        failures += diff != 0 || bad;
    }
    struct stage *all[] = {&sq,    &sk,  &sv,   &sks,   &svs, &spart,
                           &sq256, &sxf, &spos, &srope, &sg};
    for (size_t i = 0; i < sizeof(all) / sizeof(all[0]); i++)
        janas_g_free_stage(g, all[i]);
    drop(&kit);
    free(q);
    free(qc);
    free(rope);
    free(out);
    free(gv);
    free(k);
    free(v);
    free(ks);
    free(vs);
}

int main(void)
{
    char err[300];
    struct janas_gpu *g = janas_gpu_create(err, sizeof err);
    if (!g) {
        printf("test_gpu_attn: no GPU (%s), skipped\n", err);
        return 0;
    }
    struct janas_pool *pool = janas_pool_create(4, NULL);
    static const struct geo geos[] = {
        {32, 8, 128, 700, 1, 0, 1, 0},   /* 4 heads a KV head, three runs */
        {32, 8, 128, 1020, 5, 0, 0, 0},  /* a block across 1024 */
        {16, 2, 128, 300, 3, 0, 1, 0},   /* 8 heads a KV head */
        {16, 8, 128, 900, 4, 300, 0, 0}, /* 2 heads, a window */
        {16, 2, 256, 600, 2, 0, 1, 0},   /* heads of 256 */
        {8, 8, 64, 255, 1, 0, 0, 0},     /* one head, one whole run */
        {8, 8, 64, 255, 2, 0, 0, 0},     /* ... and across it */
        {32, 8, 128, 4000, 1, 0, 0, 0},  /* sixteen runs */
        {32, 8, 128, 1500, 37, 0, 1,
         0}, /* a block of 37: tiles, the last part */
        {16, 1, 128, 200, 64, 0, 0, 0}, /* 16 heads a KV head: a token a tile */
        {16, 8, 256, 2000, 20, 700, 0,
         0}, /* heads of 256, a window, in tiles */
    };
    for (size_t i = 0; i < sizeof(geos) / sizeof(geos[0]); i++) {
        /* every third geometry gated too */
        for (int gate = 0; gate <= (i % 3 == 1); gate++) {
            one(g, pool, &geos[i], 0, gate, JANAS_KVT_I8, JANAS_KVT_I8);
            /* the tile where gpu_token.c would make it: G divides 16 */
            uint32_t gt = geos[i].n_head / geos[i].n_kv;
            if (16 % gt == 0 && janas_gt_att_g(gt, geos[i].hd) == gt)
                one(g, pool, &geos[i], 1, gate, JANAS_KVT_I8, JANAS_KVT_I8);
        }
    }
    /* the query turned by qk_rope.comp: NeoX's pairs; Muse-Glimmer's
       adjacent ones with its geometry - 32 heads on 2 KV heads, a window of
       2,048 passed, gated - a token a tile and by attn_decode.comp */
    static const struct geo turned[] = {
        {32, 8, 128, 700, 3, 0, 0, 1},
        {16, 2, 256, 600, 2, 0, 0, 2},
        {32, 2, 128, 2300, 70, 2048, 0, 2},
    };
    for (size_t i = 0; i < sizeof(turned) / sizeof(turned[0]); i++)
        for (int tile = 0; tile <= (i == 2); tile++)
            one(g, pool, &turned[i], tile, i == 2, JANAS_KVT_I8, JANAS_KVT_I8);
    /* caches of sixteen bits (Gemma 4's I16, and F16, BF16): heads of 256
       and 512, 2 and 8 query heads a KV head (8 of 512 split among
       workgroups), blocks across a chunk, a window */
    static const struct geo g16[] = {
        {16, 8, 256, 600, 3, 0, 0, 0},    /* 2 heads a KV head */
        {16, 2, 256, 1020, 5, 512, 0, 0}, /* 8 heads, a window, across 1024 */
        {16, 2, 512, 300, 2, 0, 0, 0},    /* heads of 512 */
        {32, 8, 128, 4000, 1, 0, 0, 0},   /* sixteen runs */
    };
    static const int k16[] = {JANAS_KVT_I16, JANAS_KVT_F16, JANAS_KVT_BF16};
    for (size_t i = 0; i < sizeof(g16) / sizeof(g16[0]); i++)
        for (size_t k = 0; k < sizeof(k16) / sizeof(k16[0]); k++)
            one(g, pool, &g16[i], 0, i == 1, k16[k], k16[k]);
    /* eight-bit keys, four-bit values (k8v4): the sums turned back once
       the runs are joined, heads of 512 across two workgroups */
    for (size_t i = 0; i < sizeof(g16) / sizeof(g16[0]); i++)
        one(g, pool, &g16[i], 0, i == 1, JANAS_KVT_I8, JANAS_KVT_Q4R);
    /* the heads of 512 at eight bits too: the error of q at eight bits
       alone, against the four-bit values' above */
    one(g, pool, &g16[2], 0, 0, JANAS_KVT_I8, JANAS_KVT_I8);
    janas_pool_destroy(pool);
    janas_gpu_destroy(g);
    if (failures) {
        printf("test_gpu_attn: %d FAILED\n", failures);
        return 1;
    }
    printf("test_gpu_attn: all passed\n");
    return 0;
}
#else
int main(void)
{
    printf("test_gpu_attn: built without Vulkan, skipped\n");
    return 0;
}
#endif
