/* SPDX-License-Identifier: GPL-3.0-or-later
   Copyright (C) 2026 Maurizio Cammalleri */
/*
 * gpu_token_mla.c - Ling 3.0's attention from a latent in the whole token
 * on the GPU (gpu_token_impl.h), as model_mla.c computes it on the CPU:
 *
 *   the products of the input   the query's half, the latent, the key's
 *                               positional part, a gate a head
 *   norm_quant.comp             the half normalized, in Q8_K
 *   attn_q_b's product          the queries, nh heads of np + rot
 *   norm_quant.comp             the latent normalized, as floats and Q8_K
 *   attn_v_b's product          the values, vd a head
 *   dense_lanes / dense_tile    the keys without positions, attn_k_b
 *                               transposed (floats) times the latent
 *   mla_heads.comp (mode 0)     the heads laid for the attention
 *   ... the attention's own shaders (gpu_token_rec.c janas_gt_rec_attn) ...
 *   mla_heads.comp (mode 1)     each head's first vd outputs, gated
 *   norm_quant.comp             in Q8_K, then attn_output's product
 */
#include "gpu_token_impl.h"

#include <string.h>

#include "quant.h"

#if defined(JANAS_GPU_SPV) && __has_include(<vulkan/vulkan.h>)

#include "mla_heads.h" /* janas_spv_mla_heads */

/* a token's scratch, in floats, and where each part begins */
enum { M_QA, M_LAT, M_LATN, M_KPE, M_QF, M_VF, M_KN, M_END };

static void parts(const struct janas_gpu_tok_model *md, size_t nb, size_t *o)
{
    size_t w[M_END] = {md->mla_qrank,
                       md->mla_rank,
                       md->mla_rank,
                       md->n_rot,
                       (size_t)md->n_head * md->hd,
                       (size_t)md->n_head * md->mla_vd,
                       (size_t)md->n_head * (md->hd - md->n_rot)};
    o[0] = 0;
    for (int i = 0; i < M_END; i++)
        o[i + 1] = o[i] + nb * w[i] * 4;
}

size_t janas_gt_mla_bytes(const struct janas_gpu_tok_model *md, size_t nb)
{
    size_t o[M_END + 1];
    parts(md, nb, o);
    return o[M_END];
}

const char *janas_gt_mla_fits(const struct janas_gpu_tok_model *md)
{
    if (md->mla_rank % JANAS_QK || md->mla_qrank % JANAS_QK ||
        (md->n_head * md->mla_vd) % JANAS_QK || md->n_rot >= md->hd ||
        md->mla_vd > md->hd || md->n_kv != md->n_head || md->hd_block)
        return "an attention from a latent of a shape the shaders do not take";
    return NULL;
}

int janas_gt_mla_create(struct janas_gpu *g, struct janas_gpu_tok *t)
{
    return janas_g_make_pipeline(g, janas_spv_mla_heads,
                                 sizeof(janas_spv_mla_heads), &t->sm_mh,
                                 &t->p_mh, 0) == VK_SUCCESS
               ? 0
               : -1;
}

void janas_gt_mla_destroy(struct janas_gpu *g, struct janas_gpu_tok *t)
{
    if (t->p_mh)
        g->vkDestroyPipeline(g->dev, t->p_mh, NULL);
    if (t->sm_mh)
        g->vkDestroyShaderModule(g->dev, t->sm_mh, NULL);
    t->p_mh = VK_NULL_HANDLE;
    t->sm_mh = VK_NULL_HANDLE;
}

static void heads(struct janas_gpu *g, struct janas_gpu_tok *t,
                  const struct janas_gpu_tok_model *md,
                  const struct janas_gpu_tok_layer *ly, VkPipeline *bound,
                  const size_t *o, uint32_t n, uint32_t mode)
{
    VkDeviceAddress M = t->buf.addr + t->o_mla;
    uint32_t qd = md->n_head * ly->hd;
    struct push_mh ph = {.nh = md->n_head,
                         .hd = ly->hd,
                         .rot = ly->n_rot,
                         .vd = md->mla_vd,
                         .qs = 3 * qd,
                         .n = n,
                         .mode = mode};
    janas_g_push_addr(ph.qf, M + o[M_QF]);
    janas_g_push_addr(ph.kpe, M + o[M_KPE]);
    janas_g_push_addr(ph.kn, M + o[M_KN]);
    janas_g_push_addr(ph.vf, M + o[M_VF]);
    janas_g_push_addr(ph.qkv, t->buf.addr + t->o_qkv);
    janas_g_push_addr(ph.xf, M + o[M_QF]);
    janas_g_push_addr(ph.o, M + o[M_VF]);
    janas_gt_bind(g, bound, t->p_mh);
    janas_gt_push(g, &ph, sizeof(ph));
    g->vkCmdDispatch(g->cb, md->n_head, n, 1);
    janas_g_compute_barrier(g);
}

int janas_gt_mla_prep(struct janas_gpu *g, struct janas_gpu_tok *t,
                      const struct janas_gpu_tok_model *md,
                      const struct janas_gpu_tok_layer *ly, uint32_t l,
                      VkPipeline *bound, uint32_t n)
{
    VkDeviceAddress B = t->buf.addr, M = B + t->o_mla;
    uint32_t r = md->mla_rank, qr = md->mla_qrank, rot = ly->n_rot;
    uint32_t nh = md->n_head, qd = nh * ly->hd, od = nh * md->mla_vd;
    uint32_t kn = nh * (ly->hd - rot);
    size_t o[M_END + 1];
    parts(md, t->nb, o);
    /* the latent's rows and the positional part's, cut from one matrix */
    size_t rb = janas_qtype_row_bytes(ly->mla_kva.type, md->dm);
    if (!rb)
        return -1;
    struct janas_matvec_task lat = ly->mla_kva, kpe = ly->mla_kva;
    lat.rows = r;
    kpe.rows = rot;
    kpe.w = (const uint8_t *)ly->mla_kva.w + (size_t)r * rb;
    if (janas_gt_rec_product(g, t, bound, &ly->mla_qa, 0, M + o[M_QA], n, qr) !=
            0 ||
        janas_gt_rec_product(g, t, bound, &lat, 0, M + o[M_LAT], n, r) != 0 ||
        janas_gt_rec_product(g, t, bound, &kpe, 0, M + o[M_KPE], n, rot) != 0 ||
        /* (the gate a head is Ling 3.0's; DeepSeek-V2's layers have none) */
        (ly->agate.type && janas_gt_rec_product(g, t, bound, &ly->agate, 0,
                                                B + t->o_gate, n, nh) != 0))
        return -1;
    janas_g_compute_barrier(g);
    /* the query's half normalized and quantized, then the queries */
    janas_gt_rec_norm_quant(g, t, bound, M + o[M_QA], 0,
                            janas_gt_addr_of(g, ly->mla_qn, qr * 4), 0, 0, qr,
                            md->eps, n);
    if (janas_gt_rec_product(g, t, bound, &ly->mla_qb, 0, M + o[M_QF], n, qd) !=
        0)
        return -1;
    janas_g_compute_barrier(g);
    /* the latent normalized: as floats for the keys, in Q8_K for the
       values */
    janas_gt_rec_norm_quant(g, t, bound, M + o[M_LAT], 0,
                            janas_gt_addr_of(g, ly->mla_kn, r * 4), 0,
                            M + o[M_LATN], r, md->eps, n);
    if (janas_gt_rec_product(g, t, bound, &ly->mla_vb, 0, M + o[M_VF], n, od) !=
        0)
        return -1;
    janas_gt_rec_dense(g, bound, 0, B + t->par[(size_t)l * PAR_N + PAR_KBT],
                       M + o[M_LATN], M + o[M_KN], kn, r, kn, n, 1.0f);
    janas_g_compute_barrier(g);
    heads(g, t, md, ly, bound, o, n, 0);
    janas_gt_stamp(g, t, PH_QKV);
    return 0;
}

VkDeviceAddress janas_gt_mla_xf(const struct janas_gpu_tok *t,
                                const struct janas_gpu_tok_model *md)
{
    size_t o[M_END + 1];
    parts(md, t->nb, o);
    return t->buf.addr + t->o_mla + o[M_QF];
}

int janas_gt_mla_out(struct janas_gpu *g, struct janas_gpu_tok *t,
                     const struct janas_gpu_tok_model *md,
                     const struct janas_gpu_tok_layer *ly, VkPipeline *bound,
                     uint32_t n)
{
    size_t o[M_END + 1];
    parts(md, t->nb, o);
    uint32_t od = md->n_head * md->mla_vd;
    heads(g, t, md, ly, bound, o, n, 1);
    janas_gt_rec_norm_quant(g, t, bound, t->buf.addr + t->o_mla + o[M_VF], 0, 0,
                            0, 0, od, md->eps, n);
    return 0;
}

#endif
