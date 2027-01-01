/* SPDX-License-Identifier: GPL-3.0-or-later
   Copyright (C) 2027 Maurizio Cammalleri */
/*
 * gpu_token_dory.c - NVIDIA's Dory 2.0 in the whole token on the GPU
 * (gpu_token_impl.h), as model_dory.c computes it on the CPU: the layers
 * as they are run (input ones, the block's once a loop, output ones), each
 * one part with its norm and residual.
 *
 *   norm_quant.comp            the residual with the layer before added
 *                              (its output times the loop's gate), then
 *                              the norm, as floats
 *   dory_vec.comp              the condition's scale and shift; the
 *                              adapter's gate and sum; an input rounded to
 *                              bf16 for its product; relu^2; the loop's
 *                              entry and the state's update
 *   dense_lanes / dense_tile   every product: BF16 weights on floats, in
 *                              the CPU's lanes
 *   a gated delta product      gdn_act.comp (betas and decays), gdn_conv
 *                              and gdn_cstate (the convolution and its
 *                              state), gdp_l2.comp, gdp_rec.comp (the
 *                              recurrence), gdp_gate.comp
 *   an attention               the attention's own shaders
 *                              (janas_gt_rec_attn), its q, k, v and output
 *                              products from here
 *
 * Only a file whose matrices are all BF16, as NVIDIA's: one quantized by
 * others stays on the CPU with the GPU's products.
 */
#include "gpu_token_impl.h"

#include <math.h>
#include <string.h>

#include "quant.h"

#if defined(JANAS_GPU_SPV) && __has_include(<vulkan/vulkan.h>)

#include "dory_vec.h" /* janas_spv_dory_vec */
#include "gdp_gate.h" /* janas_spv_gdp_gate */
#include "gdp_l2.h"   /* janas_spv_gdp_l2 */
#include "gdp_rec.h"  /* janas_spv_gdp_rec */

struct push_dv { /* dory_vec.comp */
    uint32_t x[2], y[2], a[2], b[2];
    uint32_t d, n, mode;
};
struct push_pl2 { /* gdp_l2.comp */
    uint32_t x[2], pos[2];
    uint32_t cc, off;
    float eps;
    uint32_t n;
};
struct push_prec { /* gdp_rec.comp */
    uint32_t co[2], att[2], state[2], pos[2], lb[2], ld[2], bd[2];
    uint32_t cc, nv, nvh, vpg, n, hs, so, di, ko, qo;
    float scale;
};
struct push_pgate { /* gdp_gate.comp */
    uint32_t att[2], z[2], w[2], out[2], bd[2], lb[2], ld[2], pos[2];
    uint32_t d, nv, gw;
    float eps;
};
_Static_assert(sizeof(struct push_prec) <= JANAS_G_PUSH_BYTES, "push size");
_Static_assert(sizeof(struct push_pgate) <= JANAS_G_PUSH_BYTES, "push size");

enum { MD_ROUND, MD_FILM, MD_ADD, MD_GATE, MD_RELU2, MD_MIX, MD_STATE };

/* Where Dory's own parts of the token's buffer begin, from o_dy: the rows
   of a block (nb tokens each), two constant vectors, a loop's vectors, a
   shown layer's. */
struct dy_lay {
    size_t xb, ad, adb, tmp, h, s, lin, fh, fhb, go, atf, atb; /* rows */
    size_t ones, zeros;                                        /* dm each */
    size_t loop, loop_sz;   /* a loop: bias, alpha, exit; scale, shift; mix */
    size_t layer, layer_sz; /* a layer: gate, ones, zeros; scale, shift;
                               the adapter's gate; conv; dt; A */
    size_t end;
};

static void layout(const struct janas_gpu_tok_model *md, size_t nb,
                   struct dy_lay *o)
{
    size_t dm = md->dm, rk = md->dy_rank, sf = md->dy_sf, di = md->d_inner;
    size_t qd = (size_t)md->n_head * md->hd, at = 0;
#define TAKE(f, n) o->f = at, at += (size_t)(n) * 4
    TAKE(xb, nb * dm);
    TAKE(ad, nb * rk);
    TAKE(adb, nb * rk);
    TAKE(tmp, nb * dm);
    TAKE(h, nb * dm);
    TAKE(s, nb * dm);
    TAKE(lin, nb * dm);
    TAKE(fh, nb * sf);
    TAKE(fhb, nb * sf);
    TAKE(go, nb * di);
    TAKE(atf, nb * qd);
    TAKE(atb, nb * qd);
    TAKE(ones, dm);
    TAKE(zeros, dm);
    o->loop_sz = 6 * dm * 4;
    TAKE(loop, md->dy_loops * 6 * dm);
    o->layer_sz =
        (5 * dm + rk + (size_t)md->d_conv * md->conv_ch + 2 * md->nv) * 4;
    TAKE(layer, md->n_layer * (o->layer_sz / 4));
#undef TAKE
    o->end = at;
}

size_t janas_gt_dory_bytes(const struct janas_gpu_tok_model *md, size_t nb)
{
    struct dy_lay o;
    layout(md, nb, &o);
    return o.end;
}

const char *janas_gt_dory_check(const struct janas_gpu *g,
                                const struct janas_gpu_tok_model *md)
{
    uint32_t dm = md->dm, di = md->d_inner, qd = md->n_head * md->hd;
    if (md->ds != 64 || md->dy_vpg == 0 || md->nkh == 0 ||
        di != md->nkh * md->dy_vpg * 32 || md->nv != 3 * md->nkh * md->dy_vpg ||
        md->conv_ch % 256 || di % 256 || dm % 256 || qd % 256 ||
        md->dy_sf % 256 || md->dy_rank % 256 || md->d_conv < 2 ||
        md->d_conv > 8 || md->dy_qo != md->dy_ko + 3 * md->nkh * 64 ||
        md->conv_ch != md->dy_qo + md->nkh * 64 || md->dy_ko != 3 * di ||
        md->hd_block || md->norm_groups > 1 || !g->pipe_dm[1] || !g->pipe_dv[1])
        return "a Dory of a shape the token's shaders do not take";
    size_t per = (size_t)md->nkh * md->dy_vpg * 32 * 64 * 4;
    if (!janas_gt_addr_of(g, md->ssm_state, 2 * (size_t)md->n_rec * per) ||
        !janas_gt_addr_of(g, md->conv_state,
                          2 * (size_t)md->n_rec * (md->d_conv - 1) *
                              md->conv_ch * 4) ||
        !janas_gt_addr_of(g, md->dy_update, (size_t)dm * dm * 2))
        return "a Dory's state or weights out of the GPU's reach";
    for (uint32_t l = 0; l < md->n_layer; l++) {
        const struct janas_gpu_tok_layer *ly = &md->layers[l];
        static const uint8_t nw[3] = {7, 4, 2};
        uint32_t kvd = ly->n_kv * ly->hd, sf = md->dy_sf, rk = md->dy_rank;
        /* the rows and columns of each product, by the layer's kind */
        const size_t sz[3][7] = {
            {(size_t)md->nkh * 64 * dm, (size_t)3 * md->nkh * 64 * dm,
             (size_t)3 * di * dm, (size_t)di * dm, (size_t)md->nv * dm,
             (size_t)md->nkh * md->dy_vpg * dm, (size_t)dm * di},
            {(size_t)qd * dm, (size_t)kvd * dm, (size_t)kvd * dm,
             (size_t)dm * qd, 0, 0, 0},
            {(size_t)sf * dm, (size_t)dm * sf, 0, 0, 0, 0, 0}};
        if (ly->dy_kind < 0 || ly->dy_kind > 2 ||
            !janas_gt_addr_of(g, ly->attn_norm, dm * 4))
            return "a Dory's layer out of the GPU's reach";
        for (int i = 0; i < nw[ly->dy_kind]; i++)
            if (!janas_gt_addr_of(g, ly->dy_w[i], sz[ly->dy_kind][i] * 2))
                return "a Dory's weights out of the GPU's reach";
        if (ly->dy_vec &&
            (!janas_gt_addr_of(g, ly->dy_down, (size_t)rk * dm * 2) ||
             !janas_gt_addr_of(g, ly->dy_up, (size_t)dm * rk * 2)))
            return "a Dory's adapter out of the GPU's reach";
        if (ly->dy_kind == 1) {
            size_t cache = (size_t)ly->n_kv * ly->cap *
                           janas_kv_row_bytes(md->kt, ly->hd),
                   vcache = (size_t)ly->n_kv * ly->cap *
                            janas_kv_row_bytes(md->vt, ly->hd);
            if (!janas_gt_addr_of(g, ly->kc, cache) ||
                !janas_gt_addr_of(g, ly->vc, vcache) ||
                !janas_gt_addr_of(g, ly->ks, (size_t)ly->n_kv * ly->cap * 4) ||
                !janas_gt_addr_of(g, ly->vs, (size_t)ly->n_kv * ly->cap * 4))
                return "a Dory's KV cache out of the GPU's reach";
        }
    }
    if (!janas_gpu_can(g, &md->output) ||
        !janas_gt_addr_of(g, md->out_norm, dm * 4))
        return "the output head out of the GPU's reach";
    return NULL;
}

int janas_gt_dory_create(struct janas_gpu *g, struct janas_gpu_tok *t,
                         const struct janas_gpu_tok_model *md)
{
    if (janas_g_make_pipeline(g, janas_spv_dory_vec, sizeof(janas_spv_dory_vec),
                              &t->sm_dy[0], &t->p_dy[0], 0) != VK_SUCCESS ||
        janas_g_make_pipeline(g, janas_spv_gdp_l2, sizeof(janas_spv_gdp_l2),
                              &t->sm_dy[1], &t->p_dy[1], 0) != VK_SUCCESS ||
        janas_g_make_pipeline(g, janas_spv_gdp_rec, sizeof(janas_spv_gdp_rec),
                              &t->sm_dy[2], &t->p_dy[2], 0) != VK_SUCCESS ||
        janas_g_make_pipeline(g, janas_spv_gdp_gate, sizeof(janas_spv_gdp_gate),
                              &t->sm_dy[3], &t->p_dy[3], 0) != VK_SUCCESS)
        return -1;
    /* the vectors, copied once where the shaders read them */
    struct dy_lay o;
    layout(md, t->nb, &o);
    uint32_t dm = md->dm, rk = md->dy_rank, nv = md->nv;
    uint32_t nvh = md->nkh * md->dy_vpg;
    float *base = (float *)(void *)(t->buf.map + t->o_dy);
    float *ones = base + o.ones / 4;
    for (uint32_t i = 0; i < dm; i++)
        ones[i] = 1.0f;
    for (uint32_t k = 0; k < md->dy_loops; k++) {
        /* the model's: a loop's entry scale, entry shift, mix, exit */
        const float *v = md->dy_loopv + (size_t)k * 4 * dm;
        float *d = base + (o.loop + k * o.loop_sz) / 4;
        memcpy(d, md->dy_update_b, dm * 4);
        memcpy(d + dm, md->dy_alpha, dm * 4);
        memcpy(d + 2 * dm, v + 3 * dm, dm * 4);
        memcpy(d + 3 * dm, v, dm * 4);
        memcpy(d + 4 * dm, v + dm, dm * 4);
        if (md->dy_mix)
            memcpy(d + 5 * dm, v + 2 * dm, dm * 4);
    }
    for (uint32_t l = 0; l < md->n_layer; l++) {
        const struct janas_gpu_tok_layer *ly = &md->layers[l];
        float *d = base + (o.layer + l * o.layer_sz) / 4;
        for (uint32_t i = 0; i < dm; i++)
            d[dm + i] = 1.0f; /* gate (or ones), ones, zeros */
        if (ly->dy_vec) {
            memcpy(d, ly->dy_vec + 2 * dm, dm * 4);
            memcpy(d + 3 * dm, ly->dy_vec, 2 * dm * 4);
            memcpy(d + 5 * dm, ly->dy_vec + 3 * dm, rk * 4);
        } else {
            for (uint32_t i = 0; i < dm; i++)
                d[i] = 1.0f;
        }
        if (ly->dy_kind == 0) {
            float *c = d + 5 * dm + rk;
            memcpy(c, ly->conv_w, (size_t)md->d_conv * md->conv_ch * 4);
            c += (size_t)md->d_conv * md->conv_ch;
            memcpy(c, ly->dt, nvh * 4); /* the rest zero: decays of 1 */
            memcpy(c + nv, ly->ssm_a, nvh * 4);
        }
    }
    janas_gt_sync_range(g, t, t->o_dy, o.end, 1);
    return 0;
}

void janas_gt_dory_destroy(struct janas_gpu *g, struct janas_gpu_tok *t)
{
    for (int i = 0; i < 4; i++) {
        if (t->p_dy[i])
            g->vkDestroyPipeline(g->dev, t->p_dy[i], NULL);
        if (t->sm_dy[i])
            g->vkDestroyShaderModule(g->dev, t->sm_dy[i], NULL);
        t->p_dy[i] = VK_NULL_HANDLE;
        t->sm_dy[i] = VK_NULL_HANDLE;
    }
}

/* dory_vec.comp on n rows of d floats */
static void vec(struct janas_gpu *g, struct janas_gpu_tok *t, VkPipeline *bound,
                int mode, VkDeviceAddress x, VkDeviceAddress y,
                VkDeviceAddress a, VkDeviceAddress b, uint32_t d, uint32_t n)
{
    struct push_dv p = {.d = d, .n = n, .mode = (uint32_t)mode};
    janas_g_push_addr(p.x, x);
    janas_g_push_addr(p.y, y);
    janas_g_push_addr(p.a, a ? a : x);
    janas_g_push_addr(p.b, b ? b : x);
    janas_gt_bind(g, bound, t->p_dy[0]);
    janas_gt_push(g, &p, sizeof(p));
    g->vkCmdDispatch(g->cb, (n * d + 255) / 256, 1, 1);
    janas_g_compute_barrier(g);
}

/* y (n rows, ys floats apart) = w x: BF16 weights rows x cols on the
   floats at x, already rounded to bf16 */
static void prod(struct janas_gpu *g, VkPipeline *bound, const uint16_t *w,
                 VkDeviceAddress x, VkDeviceAddress y, uint32_t rows,
                 uint32_t cols, uint32_t ys, uint32_t n)
{
    janas_gt_rec_dense(g, bound, 1,
                       janas_gt_addr_of(g, w, (size_t)rows * cols * 2), x, y,
                       rows, cols, ys, n, 1.0f);
}

/* The gated delta product of layer l on the rounded input at XB, its
   output (before the residual) at YWO. */
static void rec_gdp(struct janas_gpu *g, struct janas_gpu_tok *t,
                    const struct janas_gpu_tok_model *md,
                    const struct janas_gpu_tok_layer *ly, uint32_t l,
                    const struct dy_lay *o, VkPipeline *bound,
                    VkDeviceAddress XB, VkDeviceAddress YWO, uint32_t n)
{
    VkDeviceAddress B = t->buf.addr, D = B + t->o_dy, MIX = B + t->o_mix,
                    Z = B + t->o_z, CONV = B + t->o_conv, BA = B + t->o_ba,
                    ATT = B + t->o_att, BD = B + t->o_bd, POS = B + t->o_pos;
    uint32_t dm = md->dm, cc = md->conv_ch, di = md->d_inner, nv = md->nv;
    uint32_t nkh = md->nkh, nvh = nkh * md->dy_vpg;
    uint32_t rows = n + JANAS_GPU_TOK_MAX_REPLAY;
    VkDeviceAddress PAR = D + o->layer + (VkDeviceAddress)l * o->layer_sz +
                          (VkDeviceAddress)(5 * dm + md->dy_rank) * 4;
    VkDeviceAddress CW = PAR, DT = CW + (VkDeviceAddress)md->d_conv * cc * 4,
                    AA = DT + (VkDeviceAddress)nv * 4;
    size_t lr = (size_t)md->n_rec * md->log_rows;
    VkDeviceAddress LM = t->log_ok
                             ? janas_gt_addr_of(g, md->log_mixed, lr * cc * 4) +
                                   (VkDeviceAddress)ly->slot * md->log_rows *
                                       cc * 4
                             : 0,
                    LB = t->log_ok
                             ? janas_gt_addr_of(g, md->log_beta, lr * nv * 4) +
                                   (VkDeviceAddress)ly->slot * md->log_rows *
                                       nv * 4
                             : 0,
                    LD = t->log_ok
                             ? janas_gt_addr_of(g, md->log_decay, lr * nv * 4) +
                                   (VkDeviceAddress)ly->slot * md->log_rows *
                                       nv * 4
                             : 0;
    /* v | k | q side by side in the convolution's rows, the output's gate,
       the betas then the alphas */
    prod(g, bound, ly->dy_w[0], XB, MIX + (VkDeviceAddress)md->dy_qo * 4,
         nkh * 64, dm, cc, n);
    prod(g, bound, ly->dy_w[1], XB, MIX + (VkDeviceAddress)md->dy_ko * 4,
         3 * nkh * 64, dm, cc, n);
    prod(g, bound, ly->dy_w[2], XB, MIX, 3 * di, dm, cc, n);
    prod(g, bound, ly->dy_w[3], XB, Z, di, dm, di, n);
    prod(g, bound, ly->dy_w[4], XB, BA, nv, dm, 2 * nv, n);
    prod(g, bound, ly->dy_w[5], XB, BA + (VkDeviceAddress)nv * 4, nvh, dm,
         2 * nv, n);
    janas_g_compute_barrier(g);
    janas_gt_stamp(g, t, PH_SSM_PROD);
    struct push_gact px = {.nv = nv, .n = n};
    janas_g_push_addr(px.ba, BA);
    janas_g_push_addr(px.bd, BD);
    janas_g_push_addr(px.dt, DT);
    janas_g_push_addr(px.a, AA);
    janas_gt_bind(g, bound, t->p_gx);
    janas_gt_push(g, &px, sizeof(px));
    g->vkCmdDispatch(g->cb, (n * 2 * nv + 255) / 256, 1, 1);
    janas_g_compute_barrier(g);
    janas_gt_stamp(g, t, PH_SSM_BA);
    /* the convolution, then the state it leaves, the heads' norms */
    uint32_t hs_c = md->n_rec * (md->d_conv - 1) * cc,
             so_c = ly->slot * (md->d_conv - 1) * cc;
    VkDeviceAddress CS = janas_gt_addr_of(g, md->conv_state, (size_t)hs_c * 8);
    struct push_gconv pc = {
        .cc = cc, .d = md->d_conv, .hs = hs_c, .so = so_c, .n = n};
    janas_g_push_addr(pc.mixed, MIX);
    janas_g_push_addr(pc.out, CONV);
    janas_g_push_addr(pc.w, CW);
    janas_g_push_addr(pc.state, CS);
    janas_g_push_addr(pc.pos, POS);
    janas_g_push_addr(pc.log, LM);
    janas_gt_bind(g, bound, t->p_gc);
    janas_gt_push(g, &pc, sizeof(pc));
    g->vkCmdDispatch(g->cb, cc / 256, rows, 1);
    janas_g_compute_barrier(g);
    struct push_gcst ps = {
        .cc = cc, .d = md->d_conv, .hs = hs_c, .so = so_c, .n = n};
    janas_g_push_addr(ps.mixed, MIX);
    janas_g_push_addr(ps.state, CS);
    janas_g_push_addr(ps.pos, POS);
    janas_g_push_addr(ps.log, LM);
    janas_gt_bind(g, bound, t->p_gs);
    janas_gt_push(g, &ps, sizeof(ps));
    g->vkCmdDispatch(g->cb, cc / 256, 1, 1);
    struct push_pl2 pl = {.cc = cc, .off = md->dy_ko, .eps = 1e-6f, .n = n};
    janas_g_push_addr(pl.x, CONV);
    janas_g_push_addr(pl.pos, POS);
    janas_gt_bind(g, bound, t->p_dy[1]);
    janas_gt_push(g, &pl, sizeof(pl));
    g->vkCmdDispatch(g->cb, 4 * nkh, rows, 1);
    janas_g_compute_barrier(g);
    janas_gt_stamp(g, t, PH_SSM_CONV);
    /* the recurrence: the states in floats, 32 rows of 64 a value head */
    uint32_t per = nvh * 32 * 64;
    struct push_prec pg = {.cc = cc,
                           .nv = nv,
                           .nvh = nvh,
                           .vpg = md->dy_vpg,
                           .n = n,
                           .hs = md->n_rec * per,
                           .so = ly->slot * per,
                           .di = di,
                           .ko = md->dy_ko,
                           .qo = md->dy_qo,
                           .scale = 1.0f / sqrtf(64.0f)};
    janas_g_push_addr(pg.co, CONV);
    janas_g_push_addr(pg.att, ATT);
    janas_g_push_addr(
        pg.state,
        janas_gt_addr_of(g, md->ssm_state, 2 * (size_t)md->n_rec * per * 4));
    janas_g_push_addr(pg.pos, POS);
    janas_g_push_addr(pg.lb, LB);
    janas_g_push_addr(pg.ld, LD);
    janas_g_push_addr(pg.bd, BD);
    janas_gt_bind(g, bound, t->p_dy[2]);
    janas_gt_push(g, &pg, sizeof(pg));
    g->vkCmdDispatch(g->cb, nvh, 1, 1);
    janas_g_compute_barrier(g);
    janas_gt_stamp(g, t, PH_SSM_REC);
    struct push_pgate pq = {.d = di, .nv = nv, .gw = di / nkh, .eps = md->eps};
    janas_g_push_addr(pq.att, ATT);
    janas_g_push_addr(pq.z, Z);
    janas_g_push_addr(pq.w, janas_gt_addr_of(g, ly->ssm_norm, di * 4));
    janas_g_push_addr(pq.out, D + o->go);
    janas_g_push_addr(pq.bd, BD);
    janas_g_push_addr(pq.lb, LB);
    janas_g_push_addr(pq.ld, LD);
    janas_g_push_addr(pq.pos, POS);
    janas_gt_bind(g, bound, t->p_dy[3]);
    janas_gt_push(g, &pq, sizeof(pq));
    g->vkCmdDispatch(g->cb, di / 256, n, 1);
    janas_g_compute_barrier(g);
    janas_gt_stamp(g, t, PH_SSM_GATE);
    prod(g, bound, ly->dy_w[6], D + o->go, YWO, dm, di, dm, n);
    janas_g_compute_barrier(g);
    janas_gt_stamp(g, t, PH_WO);
}

/* One shown layer: the residual at *X with the layer before added (its
   output at Y, times the vectors at RS; Y 0: nothing to add), the norm and
   the condition, the part. Leaves the new output at YWO and returns the
   gate's vectors for the next add. */
static int rec_layer(struct janas_gpu *g, struct janas_gpu_tok *t,
                     const struct janas_gpu_tok_model *md,
                     const struct janas_gpu_tok_layer *ly, uint32_t l,
                     const struct dy_lay *o, VkPipeline *bound,
                     VkDeviceAddress *X, VkDeviceAddress *XN, VkDeviceAddress Y,
                     VkDeviceAddress RS, uint32_t n)
{
    VkDeviceAddress B = t->buf.addr, D = B + t->o_dy, XNF = B + t->o_xnf,
                    YWO = B + t->o_ywo, XB = D + o->xb, SW;
    uint32_t dm = md->dm, rk = md->dy_rank, sf = md->dy_sf;
    VkDeviceAddress LV = D + o->layer + (VkDeviceAddress)l * o->layer_sz;
    janas_gt_rec_norm_quant_r(g, t, bound, *X, Y,
                              janas_gt_addr_of(g, ly->attn_norm, dm * 4),
                              Y ? *XN : 0, XNF, dm, md->eps, n, Y ? RS : 0);
    if (Y)
        SW = *X, *X = *XN, *XN = SW;
    janas_gt_stamp(g, t, PH_NORM);
    if (ly->dy_vec) {
        /* the condition: scale and shift, then the adapter */
        vec(g, t, bound, MD_FILM, XNF, XNF, LV + (VkDeviceAddress)3 * dm * 4,
            LV + (VkDeviceAddress)4 * dm * 4, dm, n);
        vec(g, t, bound, MD_ROUND, XNF, XB, 0, 0, dm, n);
        prod(g, bound, ly->dy_down, XB, D + o->ad, rk, dm, rk, n);
        janas_g_compute_barrier(g);
        vec(g, t, bound, MD_GATE, D + o->ad, D + o->ad,
            LV + (VkDeviceAddress)5 * dm * 4, 0, rk, n);
        vec(g, t, bound, MD_ROUND, D + o->ad, D + o->adb, 0, 0, rk, n);
        prod(g, bound, ly->dy_up, D + o->adb, D + o->tmp, dm, rk, dm, n);
        janas_g_compute_barrier(g);
        vec(g, t, bound, MD_ADD, XNF, XNF, D + o->tmp, 0, dm, n);
    }
    vec(g, t, bound, MD_ROUND, XNF, XB, 0, 0, dm, n);
    if (ly->dy_kind == 0) {
        rec_gdp(g, t, md, ly, l, o, bound, XB, YWO, n);
    } else if (ly->dy_kind == 1) {
        uint32_t qd = md->n_head * ly->hd, kvd = ly->n_kv * ly->hd;
        uint32_t qs = qd + 2 * kvd;
        VkDeviceAddress QKV = B + t->o_qkv;
        prod(g, bound, ly->dy_w[0], XB, QKV, qd, dm, qs, n);
        prod(g, bound, ly->dy_w[1], XB, QKV + (VkDeviceAddress)qd * 4, kvd, dm,
             qs, n);
        prod(g, bound, ly->dy_w[2], XB, QKV + (VkDeviceAddress)(qd + kvd) * 4,
             kvd, dm, qs, n);
        janas_g_compute_barrier(g);
        janas_gt_stamp(g, t, PH_QKV);
        /* the attention's own shaders, its outputs as floats at atf */
        if (janas_gt_rec_attn(g, t, md, ly, bound, n) != 0)
            return -1;
        vec(g, t, bound, MD_ROUND, D + o->atf, D + o->atb, 0, 0, qd, n);
        prod(g, bound, ly->dy_w[3], D + o->atb, YWO, dm, qd, dm, n);
        janas_g_compute_barrier(g);
        janas_gt_stamp(g, t, PH_WO);
    } else {
        prod(g, bound, ly->dy_w[0], XB, D + o->fh, sf, dm, sf, n);
        janas_g_compute_barrier(g);
        vec(g, t, bound, MD_RELU2, D + o->fh, D + o->fhb, 0, 0, sf, n);
        prod(g, bound, ly->dy_w[1], D + o->fhb, YWO, dm, sf, dm, n);
        janas_g_compute_barrier(g);
        janas_gt_stamp(g, t, PH_DOWN);
    }
    return 0;
}

VkDeviceAddress janas_gt_dory_attf(const struct janas_gpu_tok *t,
                                   const struct janas_gpu_tok_model *md)
{
    struct dy_lay o;
    layout(md, t->nb, &o);
    return t->buf.addr + t->o_dy + o.atf;
}

int janas_gt_record_dory(struct janas_gpu *g, struct janas_gpu_tok *t,
                         const struct janas_gpu_tok_model *md,
                         const struct janas_gpu_tok_layer *layers,
                         const struct janas_matvec_task *output, uint32_t n,
                         uint32_t first, int hid, VkPipeline *bound)
{
    struct dy_lay o;
    layout(md, t->nb, &o);
    VkDeviceAddress B = t->buf.addr, D = B + t->o_dy, X = B + t->o_x,
                    XN = B + t->o_x1, YWO = B + t->o_ywo, XNF = B + t->o_xnf,
                    H = D + o.h, S = D + o.s, LIN = D + o.lin, SW;
    VkDeviceAddress ONES = D + o.ones, ZEROS = D + o.zeros;
    uint32_t dm = md->dm, l = 0;
    VkDeviceAddress Y = 0, RS = 0;
#define LAYER_RS(l_) (D + o.layer + (VkDeviceAddress)(l_) * o.layer_sz)
    /* the layer before added to the residual where no layer follows to do
       it: X + Y times its gate, into the other buffer */
#define FLUSH()                                                                \
    do {                                                                       \
        if (Y) {                                                               \
            vec(g, t, bound, MD_MIX, X, XN, Y, RS, dm, n);                     \
            SW = X, X = XN, XN = SW;                                           \
            Y = 0;                                                             \
        }                                                                      \
    } while (0)
    for (; l < md->dy_in; l++) {
        if (rec_layer(g, t, md, &layers[l], l, &o, bound, &X, &XN, Y, RS, n))
            return -1;
        Y = YWO, RS = LAYER_RS(l);
    }
    FLUSH();
    /* h and the state: the input layers' output */
    vec(g, t, bound, MD_FILM, X, H, ONES, ZEROS, dm, n);
    vec(g, t, bound, MD_FILM, X, S, ONES, ZEROS, dm, n);
    for (uint32_t k = 0; k < md->dy_loops; k++) {
        VkDeviceAddress LP = D + o.loop + (VkDeviceAddress)k * o.loop_sz;
        vec(g, t, bound, MD_ADD, S, LIN, H, 0, dm, n);
        if (k == 0) {
            vec(g, t, bound, MD_FILM, LIN, X, ONES, ZEROS, dm, n);
        } else {
            /* the entry: the norm, scale and shift, h mixed in */
            janas_gt_rec_norm_quant_r(
                g, t, bound, LIN, 0,
                janas_gt_addr_of(g, md->dy_entry_norm, dm * 4), 0, XNF, dm,
                md->eps, n, 0);
            vec(g, t, bound, MD_FILM, XNF, X, LP + (VkDeviceAddress)3 * dm * 4,
                LP + (VkDeviceAddress)4 * dm * 4, dm, n);
            if (md->dy_mix)
                vec(g, t, bound, MD_MIX, X, X, H,
                    LP + (VkDeviceAddress)5 * dm * 4, dm, n);
        }
        for (uint32_t i = 0; i < md->dy_rec; i++, l++) {
            if (rec_layer(g, t, md, &layers[l], l, &o, bound, &X, &XN, Y, RS,
                          n))
                return -1;
            Y = YWO, RS = LAYER_RS(l);
        }
        FLUSH();
        /* the state's update, from the loop's input */
        vec(g, t, bound, MD_ROUND, LIN, D + o.xb, 0, 0, dm, n);
        prod(g, bound, md->dy_update, D + o.xb, D + o.tmp, dm, dm, dm, n);
        janas_g_compute_barrier(g);
        vec(g, t, bound, MD_STATE, X, S, D + o.tmp, LP, dm, n);
    }
    vec(g, t, bound, MD_FILM, S, X, ONES, ZEROS, dm, n);
    for (; l < md->n_layer; l++) {
        if (rec_layer(g, t, md, &layers[l], l, &o, bound, &X, &XN, Y, RS, n))
            return -1;
        Y = YWO, RS = LAYER_RS(l);
    }
    /* the last layer added, the final norm, the output head for tokens
       first .. n - 1 */
    if (first < n || hid)
        janas_gt_rec_norm_quant_r(g, t, bound, X, Y,
                                  janas_gt_addr_of(g, md->out_norm, dm * 4), 0,
                                  hid ? B + t->o_hid : 0, dm, md->eps, n, RS);
    if (first < n && janas_gt_rec_product(g, t, bound, output,
                                          (size_t)first * JANAS_QKN(dm) * 320,
                                          B + t->o_logits, n - first, 0) != 0)
        return -1;
    janas_gt_stamp(g, t, PH_OUT);
#undef FLUSH
#undef LAYER_RS
    return 0;
}

#endif
