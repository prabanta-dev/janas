/* SPDX-License-Identifier: GPL-3.0-or-later
   Copyright (C) 2026 Maurizio Cammalleri */
/*
 * gpu_token_zaya.c - ZAYA's own in the whole token on the GPU
 * (gpu_token_impl.h), as model_zaya.c computes it on the CPU and with its
 * bits: what a layer's q, k and v products gave kept in the layer's ring
 * of positions (zaya_log.comp), the queries, keys and delayed value head
 * the attention reads made of it (zaya_cca.comp), and the router - a small
 * network on the layer's normalized input and on the router's state of the
 * layer before - up to its choice of one expert a token, or of none
 * (zaya_router.comp between dense_lanes.comp's products and
 * norm_quant.comp's norm). The residuals, scaled by vectors, are
 * norm_quant.comp's (gpu_token.c).
 */
#include "gpu_token_impl.h"

#include <math.h>
#include <string.h>

#include "quant.h"

#if defined(JANAS_GPU_SPV) && __has_include(<vulkan/vulkan.h>)

#include "zaya_cca.h"    /* janas_spv_zaya_cca */
#include "zaya_log.h"    /* janas_spv_zaya_log */
#include "zaya_router.h" /* janas_spv_zaya_router */

/* the experts of a layer zaya_router.comp chooses among at most (MAXE) */
#define ZAYA_MAX_EXPERTS 64

static uint32_t n_qk(const struct janas_gpu_tok_model *md)
{
    return (md->n_head + md->n_kv) * md->hd;
}

const char *janas_gt_zaya_check(const struct janas_gpu *g,
                                const struct janas_gpu_tok_model *md)
{
    uint32_t dm = md->dm, rw = md->zaya_rw, hd = md->hd, ne = md->n_expert;
    uint32_t nqk = n_qk(md), ng = md->n_head + md->n_kv;
    if (!ne || ne > ZAYA_MAX_EXPERTS || md->k != 1 || hd > 256 ||
        md->zaya_entry != nqk + hd || md->zaya_cap < 3 || md->n_rec || md->hc ||
        md->gated_q || md->n_rot_swa || md->ple_dim || md->hd_block ||
        !g->pipe_dv[0] || !g->pipe_dm[0])
        return "a ZAYA of a shape the token's shaders do not take";
    size_t ring = (size_t)md->zaya_cap * md->zaya_entry * 4;
    for (uint32_t l = 0; l < md->n_layer; l++) {
        const struct janas_gpu_tok_layer *ly = &md->layers[l];
        const struct janas_gpu_tok_zaya *z = ly->zaya;
        if (!z || ly->rec || ly->hd != hd || ly->n_kv != md->n_kv)
            return "a ZAYA layer of another shape";
        const struct {
            const float *p;
            size_t floats;
        } all[] = {{z->dw, (size_t)2 * nqk},
                   {z->dw_b, nqk},
                   {z->grp, (size_t)2 * ng * hd * hd},
                   {z->grp_b, nqk},
                   {z->temp, md->n_kv},
                   {z->r_in, (size_t)rw * dm},
                   {z->r_in_b, rw},
                   {z->r_norm, rw},
                   {z->fc1, (size_t)rw * rw},
                   {z->fc1_b, rw},
                   {z->fc2, (size_t)rw * rw},
                   {z->fc2_b, rw},
                   {z->r_out, (size_t)(ne + 1) * rw},
                   {z->r_bias, ne + 1}};
        for (size_t i = 0; i < sizeof(all) / sizeof(*all); i++)
            if (!janas_gt_addr_of(g, all[i].p, all[i].floats * 4))
                return "ZAYA's weights out of the GPU's reach";
        if ((l && !janas_gt_addr_of(g, z->r_eda, (size_t)rw * 4)) ||
            !janas_gt_addr_of(g, z->log, ring))
            return "ZAYA's router or kept positions out of the GPU's reach";
        for (int i = 0; i < 3; i++)
            if (!z->a_res[i] || !z->f_res[i])
                return "a ZAYA layer without its residual's vectors";
    }
    return NULL;
}

int janas_gt_zaya_create(struct janas_gpu *g, struct janas_gpu_tok *t,
                         const struct janas_gpu_tok_model *md)
{
    if (janas_g_make_pipeline(g, janas_spv_zaya_log, sizeof(janas_spv_zaya_log),
                              &t->sm_zl, &t->p_zl, 0) != VK_SUCCESS ||
        janas_g_make_pipeline(g, janas_spv_zaya_cca, sizeof(janas_spv_zaya_cca),
                              &t->sm_zc, &t->p_zc, 0) != VK_SUCCESS ||
        janas_g_make_pipeline(g, janas_spv_zaya_router,
                              sizeof(janas_spv_zaya_router), &t->sm_zr,
                              &t->p_zr, 0) != VK_SUCCESS)
        return -1;
    /* the residuals' vectors side by side, copied once */
    size_t vb = (size_t)md->dm * 4;
    for (uint32_t l = 0; l < md->n_layer; l++) {
        const struct janas_gpu_tok_zaya *z = md->layers[l].zaya;
        const size_t *pr = t->par + (size_t)l * PAR_N;
        for (int i = 0; i < 3; i++) {
            memcpy(t->buf.map + pr[PAR_ZA] + i * vb, z->a_res[i], vb);
            memcpy(t->buf.map + pr[PAR_ZF] + i * vb, z->f_res[i], vb);
        }
        janas_gt_sync_range(g, t, pr[PAR_ZA], 3 * vb, 1);
        janas_gt_sync_range(g, t, pr[PAR_ZF], 3 * vb, 1);
    }
    return g->broken ? -1 : 0;
}

void janas_gt_zaya_destroy(struct janas_gpu *g, struct janas_gpu_tok *t)
{
    VkPipeline p[3] = {t->p_zl, t->p_zc, t->p_zr};
    VkShaderModule s[3] = {t->sm_zl, t->sm_zc, t->sm_zr};
    for (int i = 0; i < 3; i++) {
        if (p[i])
            g->vkDestroyPipeline(g->dev, p[i], NULL);
        if (s[i])
            g->vkDestroyShaderModule(g->dev, s[i], NULL);
    }
}

void janas_gt_rec_zaya_cca(struct janas_gpu *g, struct janas_gpu_tok *t,
                           const struct janas_gpu_tok_model *md,
                           const struct janas_gpu_tok_layer *ly,
                           VkPipeline *bound, uint32_t n)
{
    const struct janas_gpu_tok_zaya *z = ly->zaya;
    uint32_t hd = md->hd, nh = md->n_head, nkv = md->n_kv, ng = nh + nkv;
    uint32_t nqk = n_qk(md), qs = nqk + nkv * hd;
    VkDeviceAddress B = t->buf.addr, QKV = B + t->o_qkv, POS = B + t->o_pos,
                    RING = janas_gt_addr_of(
                        g, z->log, (size_t)md->zaya_cap * md->zaya_entry * 4);
    /* what the products gave, kept: the tokens after read it too */
    struct push_zl pl = {.n_qk = nqk,
                         .entry = md->zaya_entry,
                         .cap = md->zaya_cap,
                         .qs = qs,
                         .v2 = nqk + hd};
    janas_g_push_addr(pl.qkv, QKV);
    janas_g_push_addr(pl.ring, RING);
    janas_g_push_addr(pl.pos, POS);
    janas_gt_bind(g, bound, t->p_zl);
    janas_gt_push(g, &pl, sizeof(pl));
    g->vkCmdDispatch(g->cb, (md->zaya_entry + 255) / 256, n, 1);
    janas_g_compute_barrier(g);
    /* the queries and keys of each head, the delayed value head */
    struct push_zc pc = {.n_head = nh,
                         .n_kv = nkv,
                         .hd = hd,
                         .entry = md->zaya_entry,
                         .cap = md->zaya_cap,
                         .qs = qs,
                         .sq = sqrtf((float)hd),
                         .inv_rep = 1.0f / (float)(nh / nkv)};
    janas_g_push_addr(pc.qkv, QKV);
    janas_g_push_addr(pc.ring, RING);
    janas_g_push_addr(pc.pos, POS);
    janas_g_push_addr(pc.dw, janas_gt_addr_of(g, z->dw, (size_t)2 * nqk * 4));
    janas_g_push_addr(pc.dwb, janas_gt_addr_of(g, z->dw_b, (size_t)nqk * 4));
    janas_g_push_addr(
        pc.grp, janas_gt_addr_of(g, z->grp, (size_t)2 * ng * hd * hd * 4));
    janas_g_push_addr(pc.grpb, janas_gt_addr_of(g, z->grp_b, (size_t)nqk * 4));
    janas_g_push_addr(pc.temp, janas_gt_addr_of(g, z->temp, (size_t)nkv * 4));
    janas_gt_bind(g, bound, t->p_zc);
    janas_gt_push(g, &pc, sizeof(pc));
    g->vkCmdDispatch(g->cb, ng, n, 1);
    janas_g_compute_barrier(g);
}

/* One of zaya_router.comp's steps on n tokens: mode 0 the state (a the
   input product, b its bias, c the vector on the state before or 0), 1 a
   layer's bias and GELU in place (a, b), 2 the choice (a the scores, b
   their biases). */
static void rec_step(struct janas_gpu *g, struct janas_gpu_tok *t,
                     const struct janas_gpu_tok_model *md, VkPipeline *bound,
                     uint32_t mode, VkDeviceAddress a, VkDeviceAddress b,
                     VkDeviceAddress c, uint32_t n)
{
    VkDeviceAddress B = t->buf.addr;
    struct push_zr pr = {.rw = md->zaya_rw, .ne = md->n_expert, .mode = mode};
    janas_g_push_addr(pr.a, a);
    janas_g_push_addr(pr.b, b);
    janas_g_push_addr(pr.c, c);
    janas_g_push_addr(pr.st, B + t->o_zst);
    janas_g_push_addr(pr.pe, B + t->o_pe);
    janas_g_push_addr(pr.pw, B + t->o_pw);
    janas_gt_bind(g, bound, t->p_zr);
    janas_gt_push(g, &pr, sizeof(pr));
    if (mode == 2)
        g->vkCmdDispatch(g->cb, n, 1, 1);
    else
        g->vkCmdDispatch(g->cb, (md->zaya_rw + 255) / 256, n, 1);
    janas_g_compute_barrier(g);
}

void janas_gt_rec_zaya_router(struct janas_gpu *g, struct janas_gpu_tok *t,
                              const struct janas_gpu_tok_model *md,
                              const struct janas_gpu_tok_layer *ly,
                              VkPipeline *bound, uint32_t n)
{
    const struct janas_gpu_tok_zaya *z = ly->zaya;
    uint32_t rw = md->zaya_rw, dm = md->dm, ne1 = md->n_expert + 1;
    VkDeviceAddress B = t->buf.addr, ZR = B + t->o_zr, ZA = B + t->o_za,
                    ZB = B + t->o_zb;
#define AT(p, floats) janas_gt_addr_of(g, p, (size_t)(floats) * 4)
    /* the normalized input brought down to the router's width, plus the
       state of the layer before: this layer's state */
    janas_gt_rec_dense(g, bound, 0, AT(z->r_in, (size_t)rw * dm), B + t->o_xnf,
                       ZR, rw, dm, rw, n, 1.0f);
    janas_g_compute_barrier(g);
    rec_step(g, t, md, bound, 0, ZR, AT(z->r_in_b, rw),
             z->r_eda ? AT(z->r_eda, rw) : 0, n);
    /* its norm: the CPU's rms_norm (the quantized block beside it is not
       read) */
    struct push_nq pn = {.d = rw, .eps = md->eps};
    janas_g_push_addr(pn.x, B + t->o_zst);
    janas_g_push_addr(pn.w, AT(z->r_norm, rw));
    janas_g_push_addr(pn.xn, ZA);
    janas_g_push_addr(pn.q256, B + t->o_zq);
    janas_gt_bind(g, bound, t->p_nq);
    janas_gt_push(g, &pn, sizeof(pn));
    g->vkCmdDispatch(g->cb, JANAS_QKN(rw), n, 1);
    janas_g_compute_barrier(g);
    /* two layers with GELU */
    janas_gt_rec_dense(g, bound, 0, AT(z->fc1, (size_t)rw * rw), ZA, ZB, rw, rw,
                       rw, n, 1.0f);
    janas_g_compute_barrier(g);
    rec_step(g, t, md, bound, 1, ZB, AT(z->fc1_b, rw), 0, n);
    janas_gt_rec_dense(g, bound, 0, AT(z->fc2, (size_t)rw * rw), ZB, ZA, rw, rw,
                       rw, n, 1.0f);
    janas_g_compute_barrier(g);
    rec_step(g, t, md, bound, 1, ZA, AT(z->fc2_b, rw), 0, n);
    /* the scores, an expert each and one for none; the choice */
    janas_gt_rec_dense(g, bound, 0, AT(z->r_out, (size_t)ne1 * rw), ZA,
                       B + t->o_r, ne1, rw, ne1, n, 1.0f);
    janas_g_compute_barrier(g);
    rec_step(g, t, md, bound, 2, B + t->o_r, AT(z->r_bias, ne1), 0, n);
#undef AT
    janas_gt_stamp(g, t, PH_ROUTER);
}

#endif
