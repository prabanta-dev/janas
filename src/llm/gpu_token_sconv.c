/* SPDX-License-Identifier: GPL-3.0-or-later
   Copyright (C) 2026 Maurizio Cammalleri */
/*
 * gpu_token_sconv.c - LFM3's short convolution in the whole token on the
 * GPU (gpu_token_impl.h), as model_sconv.c computes it on the CPU, with the
 * state, the replay and the log of the other recurrent layers
 * (gpu_token_rec.c janas_gt_rec_gdn):
 *
 *   the input's product     b, c and x of each token, side by side
 *   sconv_mul.comp          b x, the convolution's input
 *   gdn_conv.comp (plain)   the convolution over the state, the rows
 *                           replayed and the block's; gdn_cstate.comp the
 *                           state it leaves and the log
 *   sconv_mul.comp          its output times c
 *   norm_quant.comp         that in Q8_K, as janas_q8k_quantize
 *   the output's product    then the layer's post norm, where it has one
 *
 * Every step the CPU's operations: the same bits.
 */
#include "gpu_token_impl.h"

#include <string.h>

#include "quant.h"

#if defined(JANAS_GPU_SPV) && __has_include(<vulkan/vulkan.h>)

#include "sconv_mul.h" /* janas_spv_sconv_mul */

const char *janas_gt_sconv_fits(const struct janas_gpu *g,
                                const struct janas_gpu_tok_model *md)
{
    if (md->conv_ch != md->dm || md->dm % JANAS_QK || md->d_conv < 2 ||
        md->d_conv > 8 || md->hc || md->hd_block)
        return "short convolutions of a shape the shaders do not take";
    if (!janas_gt_addr_of(g, md->conv_state,
                          2 * (size_t)md->n_rec * (md->d_conv - 1) *
                              md->conv_ch * 4))
        return "the convolutions' state out of the GPU's reach";
    return NULL;
}

int janas_gt_sconv_create(struct janas_gpu *g, struct janas_gpu_tok *t)
{
    return janas_g_make_pipeline(g, janas_spv_sconv_mul,
                                 sizeof(janas_spv_sconv_mul), &t->sm_scm,
                                 &t->p_scm, 0) == VK_SUCCESS
               ? 0
               : -1;
}

void janas_gt_sconv_destroy(struct janas_gpu *g, struct janas_gpu_tok *t)
{
    if (t->p_scm)
        g->vkDestroyPipeline(g->dev, t->p_scm, NULL);
    if (t->sm_scm)
        g->vkDestroyShaderModule(g->dev, t->sm_scm, NULL);
    t->p_scm = VK_NULL_HANDLE;
    t->sm_scm = VK_NULL_HANDLE;
}

/* out = a times b, number by number, for the block's n rows (sconv_mul) */
static void mul(struct janas_gpu *g, struct janas_gpu_tok *t, VkPipeline *bound,
                VkDeviceAddress a, uint32_t as, uint32_t ao, VkDeviceAddress b,
                uint32_t bs, uint32_t bo, VkDeviceAddress out, uint32_t cc,
                uint32_t n, int replayed)
{
    struct push_scm pm = {.cc = cc,
                          .n = n,
                          .as = as,
                          .ao = ao,
                          .bs = bs,
                          .bo = bo,
                          .rp = (uint32_t)replayed};
    janas_g_push_addr(pm.a, a);
    janas_g_push_addr(pm.b, b);
    janas_g_push_addr(pm.out, out);
    janas_g_push_addr(pm.pos, t->buf.addr + t->o_pos);
    janas_gt_bind(g, bound, t->p_scm);
    janas_gt_push(g, &pm, sizeof(pm));
    g->vkCmdDispatch(g->cb, cc / 256, n, 1);
}

int janas_gt_rec_sconv(struct janas_gpu *g, struct janas_gpu_tok *t,
                       const struct janas_gpu_tok_model *md,
                       const struct janas_gpu_tok_layer *ly, uint32_t l,
                       VkPipeline *bound, VkDeviceAddress YWO, uint32_t n)
{
    VkDeviceAddress B = t->buf.addr, BCX = B + t->o_sc3, MIX = B + t->o_mix,
                    CONV = B + t->o_conv, Y = B + t->o_att, POS = B + t->o_pos;
    const size_t *pr = t->par + (size_t)l * PAR_N;
    uint32_t cc = md->conv_ch, rows = n + JANAS_GPU_TOK_MAX_REPLAY;
    size_t lr = (size_t)md->n_rec * md->log_rows;
    VkDeviceAddress LM =
        t->log_ok ? janas_gt_addr_of(g, md->log_mixed, lr * cc * 4) +
                        (VkDeviceAddress)ly->slot * md->log_rows * cc * 4
                  : 0;
    /* b, c and x */
    if (janas_gt_rec_product(g, t, bound, &ly->sc_in, 0, BCX, n, 3 * cc) != 0)
        return -1;
    janas_g_compute_barrier(g);
    janas_gt_stamp(g, t, PH_SSM_PROD);
    mul(g, t, bound, BCX, 3 * cc, 0, BCX, 3 * cc, 2 * cc, MIX, cc, n, 0);
    janas_g_compute_barrier(g);
    /* the convolution, then the state it leaves */
    uint32_t hs = md->n_rec * (md->d_conv - 1) * cc,
             so = ly->slot * (md->d_conv - 1) * cc;
    VkDeviceAddress CS = janas_gt_addr_of(g, md->conv_state, (size_t)hs * 8);
    struct push_gconv pc = {
        .cc = cc, .d = md->d_conv, .hs = hs, .so = so, .n = n, .plain = 1};
    janas_g_push_addr(pc.mixed, MIX);
    janas_g_push_addr(pc.out, CONV);
    janas_g_push_addr(pc.w, B + pr[PAR_CONV]);
    janas_g_push_addr(pc.state, CS);
    janas_g_push_addr(pc.pos, POS);
    janas_g_push_addr(pc.log, LM);
    janas_gt_bind(g, bound, t->p_gc);
    janas_gt_push(g, &pc, sizeof(pc));
    g->vkCmdDispatch(g->cb, cc / 256, rows, 1);
    janas_g_compute_barrier(g);
    struct push_gcst ps = {
        .cc = cc, .d = md->d_conv, .hs = hs, .so = so, .n = n};
    janas_g_push_addr(ps.mixed, MIX);
    janas_g_push_addr(ps.state, CS);
    janas_g_push_addr(ps.pos, POS);
    janas_g_push_addr(ps.log, LM);
    janas_gt_bind(g, bound, t->p_gs);
    janas_gt_push(g, &ps, sizeof(ps));
    g->vkCmdDispatch(g->cb, cc / 256, 1, 1);
    /* its output (after the rows replayed) times c, then in Q8_K */
    mul(g, t, bound, CONV, cc, 0, BCX, 3 * cc, cc, Y, cc, n, 1);
    janas_g_compute_barrier(g);
    janas_gt_stamp(g, t, PH_SSM_CONV);
    janas_gt_rec_norm_quant(g, t, bound, Y, 0, 0, 0, 0, cc, md->eps, n);
    janas_g_compute_barrier(g);
    janas_gt_stamp(g, t, PH_SSM_GATE);
    if (janas_gt_rec_product(g, t, bound, &ly->sc_out, 0, YWO, n, 0) != 0)
        return -1;
    janas_g_compute_barrier(g);
    if (ly->post_attn) /* the layer's output normalized, into o_post */
        janas_gt_rec_post_norm(g, t, bound, YWO, ly->post_attn, md, n);
    janas_gt_stamp(g, t, PH_WO);
    return 0;
}

#endif
