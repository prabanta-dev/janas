/* SPDX-License-Identifier: GPL-3.0-or-later
   Copyright (C) 2026 Maurizio Cammalleri */
/*
 * gpu_token_mova.c - K2-Horizon's routed values in the whole token on the
 * GPU (gpu_token_impl.h), as model_mova.c computes them on the CPU, with
 * no turn of the CPU between the router and the experts:
 *
 *   the router's product      the layer's normalized input, as q's and k's
 *   moe_topk.comp             each token's experts and weights (route.c
 *                             janas_route_sigmoid, bit for bit)
 *   mova_table.comp           a table entry for each of a token's experts
 *   q4k_matvec.comp with ID   the experts' products, a vector an entry
 *                             (the CPU's kernels' bits)
 *   mova_sum.comp             SiLU, the weights, the sum: the values, where
 *                             a value matrix's product would put them
 *
 * The experts are Q4_K (the type of the only files there are); a layer of
 * another type leaves the pass to the CPU (janas_gt_mova_fits).
 */
#include "gpu_token_impl.h"

#include <string.h>

#include "quant.h"

#if defined(JANAS_GPU_SPV) && __has_include(<vulkan/vulkan.h>)

#include "mova_sum.h"   /* janas_spv_mova_sum */
#include "mova_table.h" /* janas_spv_mova_table */

/* a layer's experts as the GPU reaches them, all of them: 0 none */
static VkDeviceAddress experts_addr(const struct janas_gpu *g,
                                    const struct janas_gpu_tok_model *md,
                                    const struct janas_gpu_tok_layer *ly)
{
    return janas_gt_addr_of(g, ly->vexps, (size_t)md->n_vexp * ly->vexp_bytes);
}

const char *janas_gt_mova_fits(const struct janas_gpu *g,
                               const struct janas_gpu_tok_model *md,
                               const struct janas_gpu_tok_layer *ly)
{
    if (!ly->vexps)
        return NULL;
    /* moe_topk.comp's bounds, Q4_K's rows of whole groups of 256, an
       expert's offset in 32 bits */
    if (md->n_vexp > 512 || md->k_vexp > 16 || md->k_vexp == 0 ||
        ly->vexp_type != JANAS_Q4_K || md->dm % JANAS_QK ||
        (uintptr_t)ly->vexps % 16 || ly->vexp_bytes % 16 ||
        (uint64_t)md->n_vexp * ly->vexp_bytes >= ((uint64_t)1 << 32))
        return "value experts of a shape the shaders do not take";
    if (!ly->vbias || !janas_gt_addr_of(g, ly->vbias, md->n_vexp * 4) ||
        !experts_addr(g, md, ly) || !janas_gpu_can(g, &ly->vgate))
        return "value experts out of the GPU's reach";
    return NULL;
}

int janas_gt_mova_create(struct janas_gpu *g, struct janas_gpu_tok *t)
{
    if (janas_g_make_pipeline(g, janas_spv_mova_table,
                              sizeof(janas_spv_mova_table), &t->sm_vt, &t->p_vt,
                              0) != VK_SUCCESS ||
        janas_g_make_pipeline(g, janas_spv_mova_sum, sizeof(janas_spv_mova_sum),
                              &t->sm_vs, &t->p_vs, 0) != VK_SUCCESS ||
        janas_g_make_q4k_id(g, &t->sm_vq, &t->p_vq, 1) != VK_SUCCESS)
        return -1;
    return 0;
}

void janas_gt_mova_destroy(struct janas_gpu *g, struct janas_gpu_tok *t)
{
    VkPipeline p[3] = {t->p_vt, t->p_vs, t->p_vq};
    VkShaderModule s[3] = {t->sm_vt, t->sm_vs, t->sm_vq};
    for (int i = 0; i < 3; i++) {
        if (p[i])
            g->vkDestroyPipeline(g->dev, p[i], NULL);
        if (s[i])
            g->vkDestroyShaderModule(g->dev, s[i], NULL);
    }
    t->p_vt = t->p_vs = t->p_vq = VK_NULL_HANDLE;
    t->sm_vt = t->sm_vs = t->sm_vq = VK_NULL_HANDLE;
}

int janas_gt_rec_mova(struct janas_gpu *g, struct janas_gpu_tok *t,
                      const struct janas_gpu_tok_model *md,
                      const struct janas_gpu_tok_layer *ly, VkPipeline *bound,
                      VkDeviceAddress v, uint32_t vs, uint32_t n)
{
    VkDeviceAddress B = t->buf.addr;
    uint32_t ne = md->n_vexp, k = md->k_vexp, np = n * k,
             kvd = ly->n_kv * ly->hd, nbd = md->dm / JANAS_QK;
    /* the router's logits, ne a token */
    if (janas_gt_rec_product(g, t, bound, &ly->vgate, 0, B + t->o_vr, n, ne) !=
        0)
        return -1;
    janas_g_compute_barrier(g);
    struct push_tk pk = {
        .ne = ne, .rs = ne, .k = k, .n = n, .scale = md->route_scale};
    janas_g_push_addr(pk.eb, janas_gt_addr_of(g, ly->vbias, ne * 4));
    janas_g_push_addr(pk.r, B + t->o_vr);
    janas_g_push_addr(pk.pe, B + t->o_vpe);
    janas_g_push_addr(pk.pw, B + t->o_vpw);
    janas_g_push_addr(pk.shw, B + t->o_vshw); /* 1 a token, not read */
    janas_gt_bind(g, bound, t->p_tk);
    janas_gt_push(g, &pk, sizeof(pk));
    g->vkCmdDispatch(g->cb, n, 1, 1);
    janas_g_compute_barrier(g);
    /* an entry for each of a token's experts */
    struct push_vt pt = {.np = np,
                         .k = k,
                         .eb = (uint32_t)ly->vexp_bytes,
                         .xb = nbd * 320,
                         .yb = kvd * 4,
                         .ys = kvd};
    janas_g_push_addr(pt.w, experts_addr(g, md, ly));
    janas_g_push_addr(pt.x, B + t->o_q256);
    janas_g_push_addr(pt.y, B + t->o_vy);
    janas_g_push_addr(pt.pe, B + t->o_vpe);
    janas_g_push_addr(pt.tab, B + t->o_vtab);
    janas_gt_bind(g, bound, t->p_vt);
    janas_gt_push(g, &pt, sizeof(pt));
    g->vkCmdDispatch(g->cb, (np + 63) / 64, 1, 1);
    janas_g_compute_barrier(g);
    /* their products: a workgroup's z an entry, its y 64 rows */
    struct push pm = {.rows = kvd, .nb = nbd, .nv = 3 * np};
    janas_g_push_addr(pm.w, B + t->o_vtab);
    janas_gt_bind(g, bound, t->p_vq);
    janas_gt_push(g, &pm, sizeof(pm));
    g->vkCmdDispatch(g->cb, 1, (kvd + 63) / 64, np);
    janas_g_compute_barrier(g);
    struct push_vs ps = {.kvd = kvd, .k = k, .vs = vs};
    janas_g_push_addr(ps.y, B + t->o_vy);
    janas_g_push_addr(ps.pw, B + t->o_vpw);
    janas_g_push_addr(ps.v, v);
    janas_gt_bind(g, bound, t->p_vs);
    janas_gt_push(g, &ps, sizeof(ps));
    g->vkCmdDispatch(g->cb, (kvd + 63) / 64, n, 1);
    return 0;
}

#endif
