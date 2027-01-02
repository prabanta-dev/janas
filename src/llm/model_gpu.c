/* SPDX-License-Identifier: GPL-3.0-or-later
   Copyright (C) 2026 Maurizio Cammalleri */
/*
 * model_gpu.c - the model's side of the whole token on the GPU
 * (gpu_token.h): which models it takes, their layers described for it, the
 * KV cache shared with it, and the call from the forward pass.
 *
 * For the dense attention models of qwen3's shape, and qwen3.5's (Gated
 * DeltaNet layers between them) for a prompt's blocks only, on a GPU that
 * reads the host's memory in place, with the feed-forward weights (the
 * experts' arena) on it already; their mixtures too (qwen3moe, qwen35moe),
 * a layer a submission, the router's choice sorted and the experts asked
 * of the cache on the CPU between two of them.
 */
#include "model.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "common/aligned.h"
#include "expert_cache.h"
#include "gpu.h"
#include "gpu_token.h"
#include "lamq.h" /* JANAS_LAMQ: a mix on the floats themselves */
#include "quant.h"

#include "model_impl.h"

int janas_m_gpu_whole(void)
{
    static int whole = -1;
    if (whole < 0) {
        const char *w = getenv("JANAS_GPU_WHOLE");
        whole = w ? atoi(w) > 0 : 1;
    }
    return whole;
}

int janas_m_gpu_tier(const struct janas_llm_model *m)
{
    return m->n_expert > 1 && m->gpu && !m->gpu_off &&
           !janas_gpu_shares_host(m->gpu) && janas_m_gpu_whole() &&
           !(getenv("JANAS_GPU_TIER") && atoi(getenv("JANAS_GPU_TIER")) == 0);
}

/* Why a model is not for the token on the GPU, NULL if it is. */
/* How the GPU computes one of qwen4exp's mixes, as the CPU's product in
   model_hc.c does: 1 bf16 on the inputs at bf16; 2 a bf16 matrix
   rewritten as Q8_0 at load (model_hc_quant.c), on them too; 0 quantized
   in the file, on the inputs in Q8_K - its rows a whole number of groups
   of 256, as the GPU quantizes them (no padded last group); -1 none of
   these (LookAtMyQuant's, a missing matrix). */
static int mix_kind(const struct janas_jns_tensor *t)
{
    if (!t)
        return -1;
    if (t->type == 30)
        return 1;
    if (t->type == JANAS_Q8_0 && t->reserved == JANAS_TENSOR_FLOAT_IN)
        return 2;
    if (t->type == JANAS_LAMQ || t->dims[0] % JANAS_QK)
        return -1;
    return 0;
}

int janas_m_gpu_dense_room(uint32_t n_expert, uint32_t n_layer, size_t slots)
{
    return n_expert > 1 || slots >= n_layer;
}

static const char *not_for_gpu(const struct janas_llm_model *m)
{
    if (!m->gpu || m->gpu_off)
        return "no GPU";
    /* weights in a rotated basis: the shaders turn the activations of up to
       four widths (hd_rot.comp) */
    if (m->hd.block && m->hd.n_width > 4)
        return "weights in a rotated basis with more than four widths";
    /* ... and a mixture in a rotated basis: the feed-forward's norm writes
       the experts' input elsewhere (XNF) while the rotation turns HDX, and
       the experts' activation is not turned on that path (review of 15 Dec
       2026, I10): on the CPU until both are done */
    if (m->hd.block && m->n_expert > 1)
        return "a mixture of experts in a rotated basis";
    /* a card with memory of its own: the state copied there and back
       (sync_state), qwen4exp's n-gram ring and indexer's keys with it, and
       between a block's pieces the attention's inputs the GPU kept and the
       keys the CPU made of them (ix_piece) */
    /* qwen3.5: its recurrent layers and gated queries; an MTP block or a
       drafting model gets the final hidden states. qwen3next's are the
       same layers, its q|k|v and z apart as llama.cpp writes them since
       2026 and its betas and alphas split at load (model_load.c
       ba_split) */
    int q35 = (m->a->rec == JANAS_REC_Q35 || m->a->rec == JANAS_REC_NEXT) &&
              m->a->attn_gate;
    /* qwen4exp: qwen3.5's layers inside its streams (model_hc.c), each mix
       as the file has it - bf16 or quantized - or rewritten as Q8_0
       (JANAS_HC_MIX=q8) */
    /* Gemma 4's dense layers (sliding windows, sandwich norms, GELU,
       sixteen-bit keys and values, the soft cap on the CPU after); not yet
       its per-layer embeddings (E2B, E4B) */
    /* Muse-Glimmer's: Gemma 4's with one geometry, its output gates a
       product of their own (attn_merge.comp gates as it does qwen3.5's) */
    /* LFM3's short convolutions (gpu_token_sconv.c) beside its attention */
    int sconv = m->a->rec == JANAS_REC_SCONV;
    /* Ling 3.0's: a decay a key dimension (gdn_kda.comp), an attention
       from a latent (gpu_token_mla.c) */
    int kda = m->a->rec == JANAS_REC_KDA;
    /* NVIDIA's Dory 2.0 (gpu_token_dory.c): a file whose matrices are all
       BF16; it has no feed-forward slots, so nothing of the cache's below */
    if (m->a->dory)
        return janas_m_dory_gpu_why(m);
    if ((m->a->rec && !q35 && !sconv && !kda) || (m->a->attn_gate && !q35))
        return "an architecture the token's shaders do not take yet";
    /* per-layer embeddings: the branch's matrices f32, as E2B's and E4B's */
    for (uint32_t l = 0; m->ple_dim && l < m->n_layer; l++)
        if (m->layers[l].ple_gate->type != 0 ||
            m->layers[l].ple_proj->type != 0)
            return "per-layer embeddings of a type the token's shaders do "
                   "not take";
    if (m->a->hc) {
        /* each mix of its own kind (mix_kind): ggml-org's Q4_K_M has its
           attention's mixes in Q8_0 and its feed-forward's in bf16 */
        for (uint32_t l = 0; l <= m->n_layer; l++)
            for (int k = 0; k < (l < m->n_layer ? 2 : 1); k++) {
                const struct layer *ly = l < m->n_layer ? &m->layers[l] : NULL;
                const struct janas_jns_tensor *t[3] = {
                    ly ? ly->hc_down[k] : m->hco_down,
                    ly ? ly->hc_up[k] : m->hco_up,
                    ly ? ly->hc_inject[k] : NULL};
                for (int i = 0; i < 3; i++)
                    if ((i < 2 || ly) && mix_kind(t[i]) < 0)
                        return "mixes of the streams of a type the GPU does "
                               "not take";
            }
        /* the n-gram values bf16, or quantized as the key (Qwen4's files
           at four bits): gpu_token.c asks whether the GPU takes the type */
    }
    if (!m->cache)
        return "no feed-forward weights";
    if (m->iqt)
        return "experts made over for the CPU (JANAS_IQ_FAST=0: not)";
    if (m->n_expert > 1) {
        /* by itself where the cache holds half the experts or more - the
           memory the machine has: measured against the experts shared with
           the CPU (gpu.c experts_id), a prompt of 1,024 tokens, 10 Oct
           2026: Qwen3-30B-A3B, all in the cache, even (130.6 and 130.0
           tokens/s, three runs each); Qwen3.6-35B-A3B at four bits, 59% of
           them, 85.6 -> 101.9 (the next layer's read ahead: without, 86.6
           -> 87.6). A smaller cache not measured yet. JANAS_GPU_MOE=1 takes any
           mixture, 0 none */
        const char *e = getenv("JANAS_GPU_MOE");
        uint64_t all = (uint64_t)m->n_layer * m->n_expert,
                 held = janas_expert_cache_slots(m->cache);
        if (e && atoi(e) <= 0)
            return "a mixture, JANAS_GPU_MOE=0";
        /* a card with memory of its own: its tier of experts, the CPU
           computing those not in it */
        int tier = janas_m_gpu_tier(m);
        if (!e && !tier && held * 2 < all) {
            static char why[128];
            snprintf(why, sizeof why,
                     "a mixture whose cache holds %.0f%% of its experts, "
                     "under half (JANAS_GPU_MOE=1 takes it)",
                     100.0 * (double)held / (double)all);
            return why;
        }
        /* nor experts whose down matrices are plain Q6_K (q6k_mmid.comp):
           Qwen3-Coder-30B-A3B read a prompt of 1,024 tokens at 116.9
           tokens/s instead of 131.5 (10 Oct 2026) */
        if (!e && !tier && m->j.layers[0].m[JANAS_JNS_DOWN].type == JANAS_Q6_K)
            return "a mixture whose experts' down matrices are plain Q6_K, "
                   "slower whole on the GPU (JANAS_GPU_MOE=1 takes it)";
        /* a mixture: the router's choice whole (no expert left out for
           not being in memory), no scale of its own per expert, a layer's
           experts all in the cache at once */
        if (m->miss_skip > 0)
            return "experts left out when not in memory";
        if (janas_expert_cache_slots(m->cache) < m->n_expert)
            return "an expert cache smaller than a layer's experts";
        for (uint32_t l = 0; l < m->n_layer; l++)
            if ((!m->layers[l].router16 && !m->a->zaya &&
                 !m->layers[l].dense) ||
                (m->layers[l].exp_scale && !m->layers[l].pre_norm2))
                return "a mixture the token's shaders do not take yet";
    }
    /* a dense model's plan holds every layer's feed-forward where the
       cache put it: all of them must stay there at once. (Until 1 Jan 2027
       a cache with fewer slots than layers was planned all the same: the
       later layers took the earlier ones' slots, whose addresses the plan
       kept - Granite 4.2 30B with 14000 MiB, 25 of 300 tokens right) */
    if (!janas_m_gpu_dense_room(m->n_expert, m->n_layer,
                                janas_expert_cache_slots(m->cache)))
        return "a cache smaller than the model's feed-forwards";
    if (!janas_m_gpu_tier(m) && (m->arena_gpu != 1 || m->arena_stale))
        return "the feed-forward weights are not on the GPU";
    for (uint32_t l = 0; l < m->n_layer; l++) {
        const struct layer *ly = &m->layers[l];
        if (ly->rec && m->a->rec == JANAS_REC_SCONV) { /* LFM3's */
            if (!ly->sc_in || !ly->sc_out || !ly->conv_t)
                return "a layer the token's shaders do not take yet";
            continue;
        }
        if (ly->rec && kda) {
            if (!ly->kda_q || !ly->kda_k || !ly->kda_v || !ly->ssm_f ||
                !ly->ssm_z || !ly->ssm_out || !ly->ssm_beta || !ly->conv_t ||
                !ly->ssm_norm)
                return "a layer the token's shaders do not take yet";
            continue;
        }
        if (ly->mla) /* its tensors checked at load */
            continue;
        if (ly->rec) {
            /* qwen3next's fused q|k|v|z is moved apart in build */
            if ((!ly->ssm_qkv && !ly->ssm_in) || (!ly->ssm_z && !ly->ssm_in) ||
                !ly->ssm_out || !ly->ssm_beta || !ly->ssm_alpha ||
                !ly->conv_t || !ly->ssm_norm)
                return "a layer the token's shaders do not take yet";
            continue;
        }
        /* not yet: a layer that reads another's keys and values (Gemma 4's
           E2B, E4B), Gemma 4's mixture */
        int shared = m->n_kv_layers && l >= m->n_kv_layers;
        if ((!ly->wk && !shared) || (ly->pre_norm2 && !m->a->swa) ||
            (!ly->wv && !ly->v_exps && !m->a->swa))
            return "a layer the token's shaders do not take yet";
    }
    return NULL;
}

int janas_llm_model_gpu_whole(const struct janas_llm_model *m)
{
    if (!m->gpu || m->gpu_off || !janas_m_gpu_whole() ||
        janas_gpu_shares_host(m->gpu) || m->lp_cpu || m->gtok_state < 0)
        return 0;
    return m->gtok_state == 1 ? 2 : !not_for_gpu(m);
}

void janas_llm_model_gpu_report(const struct janas_llm_model *m, char *buf,
                                size_t len)
{
    if (!len)
        return;
    buf[0] = 0;
    if (!m->gpu)
        return;
    char card[320];
    janas_gpu_card(m->gpu, card, sizeof(card));
    size_t n = (size_t)snprintf(buf, len, "card:    %s\n", card);
    if (n >= len || janas_gpu_shares_host(m->gpu))
        return;
    /* a card with memory of its own: every pass whole on it, or why not */
    const char *why = !janas_m_gpu_whole() ? "JANAS_GPU_WHOLE=0"
                      : m->gpu_off         ? "the GPU turned off"
                      : m->lp_cpu          ? "the low-power cores' mode"
                                           : not_for_gpu(m);
    if (!why && m->gtok_state < 0)
        why = "it failed on the card (JANAS_GPU_VERBOSE=1 says why)";
    if (why)
        n += (size_t)snprintf(buf + n, len - n,
                              "passes:  shared with the CPU, not whole on "
                              "the card: %s\n",
                              why);
    else
        n += (size_t)snprintf(buf + n, len - n,
                              "passes:  every pass whole on the card%s\n",
                              m->gtok_state == 1 ? "" : " (not run yet)");
    if (n >= len || !m->gtok)
        return;
    janas_gpu_tok_report(m->gtok, buf + n, len - n);
}

void janas_llm_model_tier_counts(const struct janas_llm_model *m,
                                 uint64_t out[5])
{
    janas_gpu_tok_counts(m ? m->gtok : NULL, out);
}

static struct janas_matvec_task task_of(const struct janas_llm_model *m,
                                        const struct janas_jns_tensor *t,
                                        uint32_t rows, uint32_t cols)
{
    return (struct janas_matvec_task){
        .type = (int)t->type, .w = data(m, t), .rows = rows, .cols = cols};
}

/* one of qwen4exp's mixes for the GPU (mix_kind): rows x cols */
static struct janas_gpu_tok_mix mix_of(const struct janas_llm_model *m,
                                       const struct janas_jns_tensor *t,
                                       uint32_t rows, uint32_t cols)
{
    int kind = mix_kind(t);
    struct janas_gpu_tok_mix x = {.w = data(m, t), .kind = kind};
    if (kind == 0)
        x.q = task_of(m, t, rows, cols);
    return x;
}

/* Whether a product goes to the aligned copy: Q6_K, or Q6_K in planes with
   all three (the Q6_K block it came from). */
static int repackable(const struct janas_matvec_task *t, int tiles)
{
    /* Q4_K: rows of 32 blocks and more (the tiles slow the short ones
       down), or all of them with tiles 2 */
    return t->type == JANAS_Q6_K ||
           (t->type == JANAS_Q6_K_P && t->plane[0] && t->plane[1]) ||
           (tiles >= 1 && t->type == JANAS_Q4_K &&
            (tiles >= 2 || t->cols / JANAS_QK >= 32));
}

/* Block b of row r of a copy in tiles (gpu.h JANAS_TILE) or not, its
   size, the rows it takes. */
static size_t tile_at(size_t r, size_t b, size_t nb, int tiles)
{
    return tiles ? ((r / JANAS_TILE) * nb + b) * JANAS_TILE + r % JANAS_TILE
                 : r * nb + b;
}

static size_t copy_bs(const struct janas_matvec_task *t)
{
    return t->type == JANAS_Q4_K ? janas_qtype_block_size(JANAS_Q4_K)
                                 : JANAS_Q6KA_BLOCK;
}

static size_t copy_rows(const struct janas_matvec_task *t, int tiles)
{
    return tiles ? (t->rows + JANAS_TILE - 1) / JANAS_TILE * JANAS_TILE
                 : t->rows;
}

/* Row r of a Q6_K or three-plane Q6_K_P task into dst, 224 bytes a block:
   ql, qh, scales, d at byte 208, the rest zero. */
static void repack_row(const struct janas_matvec_task *t, size_t r,
                       uint8_t *dst)
{
    size_t nb = t->cols / JANAS_QK;
    for (size_t b = 0; b < nb; b++, dst += JANAS_Q6KA_BLOCK) {
        struct janas_block_q6k q;
        size_t k = r * nb + b;
        if (t->type == JANAS_Q6_K)
            q = ((const struct janas_block_q6k *)t->w)[k];
        else
            janas_q6kp_to_q6k(
                (const struct janas_block_q6kp *)t->w + k,
                (const uint8_t *)t->plane[0] + k * JANAS_Q6KP_PLANE,
                (const uint8_t *)t->plane[1] + k * JANAS_Q6KP_PLANE, 1, &q);
        memset(dst, 0, JANAS_Q6KA_BLOCK);
        memcpy(dst, q.ql, sizeof(q.ql));
        memcpy(dst + 128, q.qh, sizeof(q.qh));
        memcpy(dst + 192, q.scales, sizeof(q.scales));
        memcpy(dst + 208, &q.d, sizeof(q.d));
    }
}

/*
 * JANAS_GPU_REPACK=1: the Q6_K products (and the three-plane Q6_K_P ones)
 * copied for the GPU into an aligned form it reads with whole 16-byte
 * loads, in one region of its driver's memory; the tasks pointed at it.
 * tiles (JANAS_GPU_REPACK - 1): 1, those and the Q4_K matrices of long
 * rows in tiles; 2, every Q4_K too (gpu.h JANAS_TILE). The CPU keeps its
 * own; the copy costs that much memory more. 0, or -1 with the tasks
 * unchanged.
 */
static int repack(struct janas_llm_model *m, int tiles)
{
    struct janas_matvec_task *t[8 * 1024];
    size_t n = 0, bytes = 0;
    for (uint32_t l = 0; l < m->n_layer; l++) {
        struct janas_gpu_tok_layer *g = &m->gtok_layers[l];
        struct janas_matvec_task *all[7] = {&g->wq,   &g->wk, &g->wv,  &g->wo,
                                            &g->gate, &g->up, &g->down};
        for (int i = 0; i < 7; i++)
            if (repackable(all[i], tiles) && n < sizeof(t) / sizeof(*t))
                t[n++] = all[i];
    }
    if (repackable(&m->gtok_md.output, tiles) && n < sizeof(t) / sizeof(*t))
        t[n++] = &m->gtok_md.output;
    for (size_t i = 0; i < n; i++)
        bytes +=
            copy_rows(t[i], tiles) * (t[i]->cols / JANAS_QK) * copy_bs(t[i]);
    if (n == 0)
        return 0;
    if (!m->gtok_repack || m->gtok_repack_bytes < bytes) {
        m->gtok_repack = janas_gpu_alloc(m->gpu, bytes);
        m->gtok_repack_bytes = m->gtok_repack ? bytes : 0;
    }
    if (!m->gtok_repack)
        return -1;
    uint8_t *at = m->gtok_repack;
    memset(at, 0, bytes); /* the tiles' padding rows */
    for (size_t i = 0; i < n; i++) {
        size_t nb = t[i]->cols / JANAS_QK, bs = copy_bs(t[i]);
        uint8_t blk[JANAS_Q6KA_BLOCK];
        for (size_t r = 0; r < t[i]->rows; r++)
            for (size_t b = 0; b < nb; b++) {
                uint8_t *dst = at + tile_at(r, b, nb, tiles) * bs;
                if (t[i]->type == JANAS_Q4_K) {
                    memcpy(dst, (const uint8_t *)t[i]->w + (r * nb + b) * bs,
                           bs);
                    continue;
                }
                /* repack_row takes a whole row: one block through blk */
                struct janas_matvec_task one = *t[i];
                one.cols = JANAS_QK;
                one.w =
                    t[i]->type == JANAS_Q6_K
                        ? (const void *)((const struct janas_block_q6k *)t[i]
                                             ->w +
                                         r * nb + b)
                        : (const void *)((const struct janas_block_q6kp *)t[i]
                                             ->w +
                                         r * nb + b);
                if (t[i]->type == JANAS_Q6_K_P) {
                    one.plane[0] = (const uint8_t *)t[i]->plane[0] +
                                   (r * nb + b) * JANAS_Q6KP_PLANE;
                    one.plane[1] = (const uint8_t *)t[i]->plane[1] +
                                   (r * nb + b) * JANAS_Q6KP_PLANE;
                }
                repack_row(&one, 0, blk);
                memcpy(dst, blk, bs);
            }
        size_t used = copy_rows(t[i], tiles) * nb * bs;
        t[i]->type = t[i]->type == JANAS_Q4_K ? JANAS_Q4_K_T
                     : tiles                  ? JANAS_Q6_K_AT
                                              : JANAS_Q6_K_A;
        t[i]->w = at;
        t[i]->plane[0] = t[i]->plane[1] = NULL;
        at += used;
    }
    janas_gpu_flush(m->gpu, m->gtok_repack, bytes);
    return 0;
}

/* A mixture's experts for the GPU (gpu_token.h fetch): read into the cache
   if they are not in it - more than 256 too (a block of 256 tokens of prose
   asked qwen4exp's first layer for 368 of its 512) */
static int gtok_fetch(void *ctx, uint32_t layer, const uint32_t *ids, size_t n,
                      const uint8_t **slots)
{
    struct janas_llm_model *m = ctx;
    return janas_expert_cache_fetch_many(m->cache, layer, ids, n, slots);
}

/* JANAS_GPU_DEMOTE=0: the experts copied into the card's tier keep their
   place in the cache */
static int demote_on(void)
{
    const char *e = getenv("JANAS_GPU_DEMOTE");
    return !(e && atoi(e) == 0);
}

/* ... the experts the card's tier took, the cache's copies first to go */
static void gtok_demote(void *ctx, uint32_t layer, const uint32_t *ids,
                        size_t n)
{
    struct janas_llm_model *m = ctx;
    janas_expert_cache_demote(m->cache, layer, ids, n);
}

/* ... and the router's choice, for those who watch it and for the counts
   that warm the cache, as model_ffn.c gives them (an expert counted once a
   block) */
static void gtok_routed(void *ctx, uint32_t layer, uint32_t n, uint32_t k,
                        const uint32_t *ids)
{
    struct janas_llm_model *m = ctx;
    if (m->route_fn)
        m->route_fn(m->route_ctx, layer, n, k, ids);
    if (m->use_count && !m->calibrating) { /* not the calibration's text */
        uint8_t seen[4096] = {0}; /* n_expert <= 4096, checked at load */
        for (uint32_t p = 0; p < n * k; p++)
            /* ids read back from the card: one past the experts (a device
               lost, a driver's fault) counted nowhere (review, M2) */
            if (ids[p] < m->n_expert && !seen[ids[p]]) {
                seen[ids[p]] = 1;
                m->use_count[(size_t)layer * m->n_expert + ids[p]]++;
            }
    }
}

/* ... and the experts of a layer read ahead, all of them (a prompt's block
   asks for nearly all), where the cache can read ahead */
/* ... the experts not in the card's tier, on the CPU (gpu_token.h
   cpu_rows) ... */
static int gtok_cpu_rows(void *ctx, uint32_t layer, uint32_t n, const float *xn,
                         uint32_t nd, const uint32_t *ids,
                         const uint8_t *const *slots, const uint32_t *ra,
                         const uint32_t *rb, const uint32_t *tok, float *out)
{
    return janas_m_expert_rows(ctx, layer, n, xn, nd, ids, slots, ra, rb, tok,
                               out);
}

/* ... whether someone watches the router's choices */
static int gtok_watched(void *ctx)
{
    const struct janas_llm_model *m = ctx;
    return m->route_fn != NULL;
}

/* ... a single token's next layer, its likeliest experts ranked from this
   layer's normalized input and read ahead, at most pf_max of them, the
   CPU's path's measured bound (model_load.c) */
static int gtok_rank_ahead(void *ctx, uint32_t layer, const float *xn,
                           uint32_t k, uint32_t *ids)
{
    return janas_m_rank_ahead(ctx, layer, xn, k, ids);
}

static void gtok_read_ahead(void *ctx, uint32_t layer, const uint32_t *ids,
                            uint32_t n)
{
    struct janas_llm_model *m = ctx;
    janas_expert_cache_prefetch(m->cache, layer, ids, n, m->pf_max);
}

static void gtok_prefetch(void *ctx, uint32_t layer, const uint32_t *want,
                          uint32_t n)
{
    struct janas_llm_model *m = ctx;
    uint32_t ids[4096]; /* n_expert <= 4096, checked at load */
    if (!want) {
        for (uint32_t e = 0; e < m->n_expert; e++)
            ids[e] = e;
        want = ids, n = m->n_expert;
    }
    janas_expert_cache_prefetch(m->cache, layer, want, n, n);
}

/* qwen4exp's streams for the GPU: the mixes, the n-gram layer (its ring
   imported once), the attention's inputs for the indexer (allocated and
   imported once). 0, or -1. */
static int hc_build(struct janas_llm_model *m, char *err, size_t len)
{
    struct janas_gpu_tok_model *md = &m->gtok_md;
    size_t hd = (size_t)m->hc_n * m->d_model;
    md->hc = m->hc_n;
    md->hc_rank = m->hc_rank;
    md->hco_norm = f32(m, m->hco_norm);
    md->hco_down = mix_of(m, m->hco_down, m->hc_rank, (uint32_t)hd);
    md->hco_up = mix_of(m, m->hco_up, (uint32_t)hd, m->hc_rank);
    md->hc_qin = !md->hco_down.kind || !md->hco_up.kind;
    for (uint32_t l = 0; l < m->n_layer; l++)
        for (int k = 0; k < 2; k++) {
            const struct layer *ly = &m->layers[l];
            md->hc_qin |= mix_kind(ly->hc_down[k]) == 0 ||
                          mix_kind(ly->hc_up[k]) == 0 ||
                          mix_kind(ly->hc_inject[k]) == 0;
        }
    if (m->ng_layer < m->n_layer) {
        size_t hb = ((size_t)m->ng_cap * hd * 4 + 4095) & ~(size_t)4095;
        if (!m->gtok_ng_in) {
            if (janas_gpu_import(m->gpu, m->seq0.ng_hist, hb) != 0) {
                snprintf(err, len, "the n-gram ring cannot be imported");
                return -1;
            }
            m->gtok_ng_in = 1;
        }
        md->ng_layer = m->ng_layer;
        md->ng_kernel = m->ng_kernel;
        md->ng_len = m->ng_len;
        md->ng_cap = m->ng_cap;
        md->ng_hist = m->seq0.ng_hist;
        md->ng_emb = m->ng_emb;
    }
    if (m->ix_heads && m->n_attn) {
        size_t ab =
            ((size_t)m->n_attn * JANAS_GPU_TOK_BLOCK * m->d_model * 4 + 4095) &
            ~(size_t)4095;
        if (!m->gtok_att_in) {
            m->gtok_att_in = janas_aligned_alloc(4096, ab);
            if (!m->gtok_att_in ||
                janas_gpu_import(m->gpu, m->gtok_att_in, ab) != 0) {
                janas_aligned_free(m->gtok_att_in);
                m->gtok_att_in = NULL;
                snprintf(err, len, "no room for the indexer's inputs");
                return -1;
            }
        }
        md->att_in = m->gtok_att_in;
        /* the sparse attention on the GPU: the indexer's keys where it
           reads them, the cos and sin of a piece's positions */
        uint32_t r = m->ix_ratio, d = m->ix_dim;
        size_t nbk = (m->n_ctx + r - 1) / r,
               rb = ((size_t)m->n_attn * m->n_ctx * d * 2 + 4095) &
                    ~(size_t)4095,
               pb = ((size_t)m->n_attn * nbk * d * 4 + 4095) & ~(size_t)4095;
        if (!m->gtok_ix_in) {
            if (janas_gpu_import(m->gpu, m->seq0.ix_raw, rb) != 0 ||
                janas_gpu_import(m->gpu, m->seq0.ix_pool, pb) != 0) {
                snprintf(err, len, "the indexer's keys cannot be imported");
                return -1;
            }
            m->gtok_ix_in = 1;
        }
        if (!m->gtok_ix_rope)
            m->gtok_ix_rope = malloc(
                ((size_t)JANAS_GPU_TOK_BLOCK + JANAS_GPU_TOK_BLOCK / r + 2) *
                m->n_rot * sizeof(float));
        if (!m->gtok_ix_rope) {
            snprintf(err, len, "out of memory");
            return -1;
        }
        md->ix_heads = m->ix_heads;
        md->ix_dim = d;
        md->ix_top = m->ix_top;
        md->ix_ratio = r;
        md->ix_rope = m->gtok_ix_rope;
    }
    return 0;
}

/* The token's state between the host and the GPU's copy (to_device 1:
   there; 0: back): each attention layer's KV rows and scales, the
   recurrent states and their log. 0, or -1. */
static int sync_state(struct janas_llm_model *m, int to_device)
{
    struct janas_gpu *g = m->gpu;
    for (uint32_t l = 0; l < m->n_layer; l++) {
        const struct layer *ly = &m->layers[l];
        /* (a one-part layer that is no attention has no cache: Dory 2.0's
           feed-forwards) */
        if (ly->rec || (m->a->nh && ly->nh_kind != JANAS_NH_ATTN))
            continue;
        uint32_t s = ly->slot;
        size_t kb = m->kv_off[s + 1] - m->kv_off[s],
               vb = m->vv_off[s + 1] - m->vv_off[s],
               sb = (m->ks_off[s + 1] - m->ks_off[s]) * sizeof(float);
        if (janas_gpu_sync(g, m->seq0.kcache + m->kv_off[s], kb, to_device) !=
                0 ||
            janas_gpu_sync(g, m->seq0.vcache + m->vv_off[s], vb, to_device) !=
                0 ||
            janas_gpu_sync(g, m->seq0.kscale + m->ks_off[s], sb, to_device) !=
                0 ||
            janas_gpu_sync(g, m->seq0.vscale + m->ks_off[s], sb, to_device) !=
                0)
            return -1;
    }
    if (m->a->rec) {
        size_t L = JANAS_LLM_MAX_BLOCK,
               sb = 2 * (size_t)m->n_rec * m->ssm_per * sizeof(uint16_t),
               cb = 2 * (size_t)m->n_rec * m->conv_ch * (m->d_conv - 1) *
                    sizeof(float),
               lm = (size_t)m->n_rec * L * m->conv_ch * sizeof(float),
               lb = (size_t)m->n_rec * L * m->n_vh * sizeof(float);
        if (janas_gpu_sync(g, m->seq0.ssm_buf, sb, to_device) != 0 ||
            janas_gpu_sync(g, m->seq0.conv_buf, cb, to_device) != 0 ||
            janas_gpu_sync(g, m->seq0.log_mixed, lm, to_device) != 0 ||
            janas_gpu_sync(g, m->seq0.log_beta, lb, to_device) != 0 ||
            janas_gpu_sync(g, m->seq0.log_decay, lb, to_device) != 0)
            return -1;
    }
    /* qwen4exp: the n-gram ring, written by the passes of both; the
       indexer's raw keys and pooled blocks, written by the CPU only (its
       passes, and ix_piece after the GPU's): sent, never brought back over
       the CPU's newer ones */
    if (m->gtok_ng_in &&
        janas_gpu_sync(g, m->seq0.ng_hist,
                       (size_t)m->ng_cap * m->hc_n * m->d_model * 4,
                       to_device) != 0)
        return -1;
    /* ZAYA's kept positions, written by the passes of both */
    if (m->gtok_zy_in) {
        size_t zb;
        float *zl = janas_m_zaya_log(m, &m->seq0, &zb);
        if (janas_gpu_sync(g, zl, zb, to_device) != 0)
            return -1;
    }
    if (m->gtok_ix_in && to_device) {
        size_t nbk = (m->n_ctx + m->ix_ratio - 1) / m->ix_ratio;
        if (janas_gpu_sync(g, m->seq0.ix_raw,
                           (size_t)m->n_attn * m->n_ctx * m->ix_dim * 2,
                           1) != 0 ||
            janas_gpu_sync(g, m->seq0.ix_pool,
                           (size_t)m->n_attn * nbk * m->ix_dim * 4, 1) != 0)
            return -1;
    }
    return 0;
}

/* qwen4exp on a card with memory of its own, after a piece of k tokens
   from p0 (before 1: the attention's inputs it kept, brought back for the
   indexer's keys; after 0: the keys and the blocks they completed, sent for
   the next piece). 0, or -1. */
static int ix_piece(struct janas_llm_model *m, uint32_t p0, uint32_t k,
                    int before)
{
    if (!m->gtok_dev || !m->gtok_att_in)
        return 0;
    uint32_t d = m->ix_dim, r = m->ix_ratio, dm = m->d_model;
    size_t nbk = (m->n_ctx + r - 1) / r;
    uint32_t b0 = p0 / r, b1 = (p0 + k) / r; /* blocks complete by now */
    for (uint32_t l = 0; l < m->n_layer; l++) {
        const struct layer *ly = &m->layers[l];
        if (ly->rec)
            continue;
        size_t s = ly->slot;
        int rc =
            before
                ? janas_gpu_sync(m->gpu,
                                 m->gtok_att_in + s * JANAS_GPU_TOK_BLOCK * dm,
                                 (size_t)k * dm * sizeof(float), 0)
                : janas_gpu_sync(m->gpu,
                                 m->seq0.ix_raw + (s * m->n_ctx + p0) * d,
                                 (size_t)k * d * 2, 1) |
                      (b1 > b0
                           ? janas_gpu_sync(
                                 m->gpu, m->seq0.ix_pool + (s * nbk + b0) * d,
                                 (size_t)(b1 - b0) * d * 4, 1)
                           : 0);
        if (rc != 0)
            return -1;
    }
    return 0;
}

int janas_m_gtok_host(struct janas_llm_model *m, int write)
{
    /* the card holds the model's own sequence's state alone: another's,
       written by the CPU, leaves it where it is */
    if (!m->gtok_dev || m->cur != &m->seq0)
        return 0;
    int rc = 0;
    if (m->gtok_where == JANAS_GT_DEV) {
        m->gtok_pull++;
        if (sync_state(m, 0) != 0) {
            /* the GPU's copy cannot come back: the CPU's state is not
               this conversation's any more; the GPU left out from here,
               and the pass that wanted it fails (it went on with that
               state, and a save kept it: review of 15 Dec 2026) */
            fprintf(stderr, "janas: the GPU's state could not be read back\n");
            m->gtok_state = -1;
            rc = -1;
        }
        m->gtok_where = JANAS_GT_SAME;
    }
    if (write)
        m->gtok_where = JANAS_GT_HOST;
    return rc;
}

/* A mixture's tier of experts in the card's memory (0: none): the room the
   card has left, less some for the token's buffers made before it;
   JANAS_GPU_TIER_MB=<n> asks for n MiB (on an integrated GPU as a card of
   its own, JANAS_GPU_COPY=1, 1 GiB unless asked) */
static size_t tier_bytes(const struct janas_llm_model *m)
{
    if (!janas_m_gpu_tier(m))
        return 0;
    const char *e = getenv("JANAS_GPU_TIER_MB");
    if (e && atol(e) > 0)
        return (size_t)atol(e) << 20;
    size_t room = janas_gpu_local_room(m->gpu), keep = (size_t)1 << 30;
    if (!room)
        return keep;
    /* where the room is what the driver says is free, the tier takes what
       is free when it is made (janas_gt_tier_create), the token's buffers
       then already out of it: a GiB kept here for them was kept twice -
       a 6 GB RTX 3050 had 1.2 GiB free under a tier of 2480 MiB (issue
       #91) */
    if (janas_gpu_room_live(m->gpu))
        return room;
    return room > keep ? room - keep : 0;
}

/* The layers described for the GPU, the KV cache imported: 0, or -1. */
/* qwen3next's fused ssm_in, per key head g its q (ds rows), k (ds), the
   values (ds rf) and the z gates (ds rf), as qwen35's q|k|v (the
   convolution's channels: every q, every k, every value) and z (by head):
   the same quantized rows moved, nothing recomputed, made the GPU's. The
   CPU keeps the fused matrix. */
static int split_qkvz(struct janas_llm_model *m, char *err, size_t len)
{
    uint32_t ds = m->ds, rf = m->n_vh / m->n_kh, nkh = m->n_kh;
    uint32_t kd = nkh * ds, gsz = 2 * ds + 2 * ds * rf;
    size_t per = 0, rb = 0;
    for (uint32_t l = 0; l < m->n_layer; l++)
        if (m->layers[l].rec && m->layers[l].ssm_in) {
            rb = janas_qtype_row_bytes((int)m->layers[l].ssm_in->type,
                                       m->d_model);
            per += (size_t)m->qkvz_dim * rb;
        }
    if (!per)
        return 0;
    size_t bytes = (per + 4095) & ~(size_t)4095;
    uint8_t *buf = janas_aligned_alloc(4096, bytes);
    if (!buf) {
        snprintf(err, len, "out of memory for qwen3next's q, k, v and z");
        return -1;
    }
    uint8_t *at = buf;
    for (uint32_t l = 0; l < m->n_layer; l++) {
        struct layer *ly = &m->layers[l];
        if (!ly->rec || !ly->ssm_in)
            continue;
        rb = janas_qtype_row_bytes((int)ly->ssm_in->type, m->d_model);
        const uint8_t *src = data(m, ly->ssm_in);
        uint8_t *qkv = at, *z = at + (size_t)m->conv_ch * rb;
        for (uint32_t g = 0; g < nkh; g++) {
            const uint8_t *s = src + (size_t)g * gsz * rb;
            memcpy(qkv + (size_t)g * ds * rb, s, ds * rb);
            memcpy(qkv + (size_t)(kd + g * ds) * rb, s + ds * rb, ds * rb);
            memcpy(qkv + (size_t)(2 * kd + g * ds * rf) * rb, s + 2 * ds * rb,
                   (size_t)ds * rf * rb);
            memcpy(z + (size_t)g * ds * rf * rb, s + (2 * ds + ds * rf) * rb,
                   (size_t)ds * rf * rb);
        }
        ly->qkv_split = qkv;
        ly->z_split = z;
        at += (size_t)m->qkvz_dim * rb;
    }
    if (janas_gpu_import(m->gpu, buf, bytes) != 0) {
        janas_aligned_free(buf);
        for (uint32_t l = 0; l < m->n_layer; l++)
            m->layers[l].qkv_split = m->layers[l].z_split = NULL;
        snprintf(err, len, "qwen3next's q, k, v and z cannot reach the GPU");
        return -1;
    }
    m->qkvz_split = buf;
    return 0;
}

/* Weights in a rotated basis: the signs of each width as floats, +1 or -1,
   where the GPU reads them (m->hd_gsg), into md. */
static int hd_for_gpu(struct janas_llm_model *m, struct janas_gpu_tok_model *md,
                      char *err, size_t len)
{
    size_t tot = 0;
    for (uint32_t w = 0; w < m->hd.n_width; w++)
        tot += m->hd.sign[w] ? m->hd.width[w] : 0;
    if (!m->hd_gsg && tot) {
        size_t bytes = (tot * sizeof(float) + 4095) / 4096 * 4096;
        float *s = janas_aligned_alloc(4096, bytes);
        if (!s) {
            snprintf(err, len, "out of memory");
            return -1;
        }
        size_t at = 0;
        for (uint32_t w = 0; w < m->hd.n_width; w++)
            for (uint32_t i = 0; m->hd.sign[w] && i < m->hd.width[w]; i++)
                s[at++] = m->hd.sign[w][i] < 0 ? -1.0f : 1.0f;
        if (janas_gpu_import(m->gpu, s, bytes) != 0) {
            janas_aligned_free(s);
            snprintf(err, len, "the rotation's signs cannot reach the GPU");
            return -1;
        }
        m->hd_gsg = s;
    }
    md->hd_block = m->hd.block;
    md->hd_scale = m->hd.scale;
    md->hd_phd = m->hd.perm_hd;
    md->hd_pnk = m->hd.perm_nk;
    md->hd_prep = m->hd.perm_hd ? m->hd.perm_rep : 0;
    size_t at = 0;
    for (uint32_t w = 0; w < m->hd.n_width && w < 4; w++) {
        md->hd_w[w] = m->hd.width[w];
        md->hd_sg[w] = m->hd.sign[w] ? m->hd_gsg + at : NULL;
        at += m->hd.sign[w] ? m->hd.width[w] : 0;
    }
    return 0;
}

static int build(struct janas_llm_model *m, char *err, size_t len)
{
    uint32_t dm = m->d_model;
    if (!m->qkvz_split && split_qkvz(m, err, len) != 0)
        return -1;
    if (!m->gtok_kv) {
        if (janas_gpu_import(m->gpu, m->cur->kcache, m->kv_bytes) != 0 ||
            janas_gpu_import(m->gpu, m->cur->vcache, m->vv_bytes) != 0 ||
            janas_gpu_import(m->gpu, m->cur->kscale, m->ks_bytes) != 0 ||
            janas_gpu_import(m->gpu, m->cur->vscale, m->ks_bytes) != 0) {
            snprintf(err, len, "the KV cache cannot be imported");
            return -1;
        }
        m->gtok_kv = 1;
    }
    /* on a card with memory of its own the recurrent states and their log
       too (an integrated GPU was given them with the engine's buffers),
       and the state is the host's until the first pass on the GPU */
    if (!janas_gpu_shares_host(m->gpu) && !m->gtok_dev) {
        if (m->a->rec && !m->gtok_rec_in) {
            size_t L = JANAS_LLM_MAX_BLOCK,
                   sb = 2 * (size_t)m->n_rec * m->ssm_per * sizeof(uint16_t),
                   cb = 2 * (size_t)m->n_rec * m->conv_ch * (m->d_conv - 1) *
                        sizeof(float),
                   lm = (size_t)m->n_rec * L * m->conv_ch * sizeof(float),
                   lb = (size_t)m->n_rec * L * m->n_vh * sizeof(float);
#define PAGES(b) (((b) + 4095) & ~(size_t)4095)
            if (janas_gpu_import(m->gpu, m->cur->ssm_buf, PAGES(sb)) != 0 ||
                janas_gpu_import(m->gpu, m->cur->conv_buf, PAGES(cb)) != 0 ||
                janas_gpu_import(m->gpu, m->cur->log_mixed, PAGES(lm)) != 0 ||
                janas_gpu_import(m->gpu, m->cur->log_beta, PAGES(lb)) != 0 ||
                janas_gpu_import(m->gpu, m->cur->log_decay, PAGES(lb)) != 0) {
                snprintf(err, len,
                         "the recurrent states cannot be copied "
                         "to the GPU");
                return -1;
            }
#undef PAGES
            m->gtok_rec_in = 1;
        }
        m->gtok_dev = 1;
        m->gtok_where = JANAS_GT_HOST;
    }
    free(m->gtok_layers);
    m->gtok_layers = calloc(m->n_layer, sizeof(*m->gtok_layers));
    if (!m->gtok_layers) {
        snprintf(err, len, "out of memory");
        return -1;
    }
    /* ZAYA: its layers' own, the sequence's kept positions imported once */
    if (m->a->zaya) {
        size_t zb;
        float *zl = janas_m_zaya_log(m, &m->seq0, &zb);
        if (!m->gtok_zaya)
            m->gtok_zaya = calloc(m->n_layer, sizeof(*m->gtok_zaya));
        if (!zl || !m->gtok_zaya ||
            (!m->gtok_zy_in && janas_gpu_import(m->gpu, zl, zb) != 0)) {
            snprintf(err, len, "ZAYA's kept positions cannot be imported");
            return -1;
        }
        m->gtok_zy_in = 1;
        for (uint32_t l = 0; l < m->n_layer; l++) {
            janas_m_zaya_gpu_layer(m, &m->seq0, l, &m->gtok_zaya[l]);
            m->gtok_layers[l].zaya = &m->gtok_zaya[l];
        }
    }
    uint32_t ff = 0, eff = 0, ffd = 0, seen = 0;
    int moe = m->n_expert > 1;
    for (uint32_t l = 0; l < m->n_layer; l++) {
        const struct layer *ly = &m->layers[l];
        const struct janas_jns_layer *jl = &m->j.layers[l];
        struct janas_gpu_tok_layer *g = &m->gtok_layers[l];
        uint32_t e0 = 0;
        const uint8_t *slot = NULL;
        if (m->a->dory) { /* one part a layer, its own (model_dory.c) */
            janas_m_dory_gpu_layer(m, l, g);
            continue;
        }
        if (moe) { /* the experts' slots are asked block by block */
        } else if (janas_expert_cache_fetch(m->cache, l, &e0, 1, &slot) != 0) {
            snprintf(err, len, "the feed-forward of layer %u unreadable", l);
            return -1;
        }
        if (!m->a->hc) {
            g->attn_norm = f32(m, ly->attn_norm);
            g->ffn_norm = f32(m, ly->ffn_norm);
        } else {
            for (int k = 0; k < 2; k++) {
                g->hc_norm[k] = f32(m, ly->hc_norm[k]);
                uint32_t hd = m->hc_n * dm;
                g->hc_down[k] = mix_of(m, ly->hc_down[k], m->hc_rank, hd);
                g->hc_up[k] = mix_of(m, ly->hc_up[k], hd, m->hc_rank);
                g->hc_inject[k] = mix_of(m, ly->hc_inject[k], m->hc_n, hd);
            }
            if (l == m->ng_layer) {
                g->ng_key = task_of(m, ly->ng_key, m->hc_n * dm, dm);
                if (ly->ng_value->type == 30)
                    g->ng_value = data(m, ly->ng_value);
                else /* Qwen4's quantized files: like the key's */
                    g->ng_value_q = task_of(m, ly->ng_value, dm, dm);
                g->ng_nk = f32(m, ly->ng_nkey);
                g->ng_nq = f32(m, ly->ng_nquery);
                g->ng_nc = f32(m, ly->ng_nconv);
                g->ng_conv = ly->ng_conv;
            }
        }
        if (ly->rec && m->a->rec == JANAS_REC_SCONV) {
            /* LFM3's short convolution */
            g->rec = 1;
            g->slot = ly->slot;
            g->sc_in = task_of(m, ly->sc_in, 3 * dm, dm);
            g->sc_out = task_of(m, ly->sc_out, dm, dm);
            g->conv_w = ly->conv_t;
            g->post_attn = ly->post_attn ? f32(m, ly->post_attn) : NULL;
            g->post_ffn = ly->post_ffn ? f32(m, ly->post_ffn) : NULL;
            g->out_scale = ly->out_scale;
        } else if (ly->rec && m->a->rec == JANAS_REC_KDA) {
            /* Ling 3.0's: q, k, v and the decays' products, the gates' */
            g->rec = 1;
            g->slot = ly->slot;
            g->kda_q = task_of(m, ly->kda_q, m->d_inner, dm);
            g->kda_k = task_of(m, ly->kda_k, m->d_inner, dm);
            g->kda_v = task_of(m, ly->kda_v, m->d_inner, dm);
            g->kda_f = task_of(m, ly->ssm_f, m->d_inner, dm);
            g->ssm_z = task_of(m, ly->ssm_z, m->d_inner, dm);
            g->ssm_out = task_of(m, ly->ssm_out, dm, m->d_inner);
            g->ssm_beta = ly->ssm_beta;
            g->ssm_alpha = NULL;
            g->conv_w = ly->conv_t;
            g->dt = f32(m, ly->dt_bias);
            g->ssm_a = f32(m, ly->ssm_a);
            g->ssm_norm = f32(m, ly->ssm_norm);
        } else if (ly->rec) {
            g->rec = 1;
            g->slot = ly->slot;
            if (ly->ssm_in) { /* qwen3next's, moved apart (split_qkvz) */
                int ty = (int)ly->ssm_in->type;
                g->ssm_qkv = (struct janas_matvec_task){.type = ty,
                                                        .w = ly->qkv_split,
                                                        .rows = m->conv_ch,
                                                        .cols = dm};
                g->ssm_z = (struct janas_matvec_task){.type = ty,
                                                      .w = ly->z_split,
                                                      .rows = m->d_inner,
                                                      .cols = dm};
            } else {
                g->ssm_qkv = task_of(m, ly->ssm_qkv, m->conv_ch, dm);
                g->ssm_z = task_of(m, ly->ssm_z, m->d_inner, dm);
            }
            g->ssm_out = task_of(m, ly->ssm_out, dm, m->d_inner);
            g->ssm_beta = ly->ssm_beta;
            g->ssm_alpha = ly->ssm_alpha;
            g->conv_w = ly->conv_t;
            g->dt = f32(m, ly->dt_bias);
            g->ssm_a = f32(m, ly->ssm_a);
            g->ssm_norm = f32(m, ly->ssm_norm);
        } else {
            /* the layer's own geometry (Gemma 4's two kinds) */
            uint32_t qd = m->n_head * ly->hd, kvd = ly->n_kv * ly->hd;
            g->hd = ly->hd;
            g->n_kv = ly->n_kv;
            g->n_rot = ly->n_rot;
            g->swa = ly->swa;
            g->cap = m->kv_cap[ly->slot];
            g->ring = m->kv_ring[ly->slot];
            g->window = ly->swa ? m->window : 0;
            g->post_attn = ly->post_attn ? f32(m, ly->post_attn) : NULL;
            g->post_ffn = ly->post_ffn ? f32(m, ly->post_ffn) : NULL;
            g->out_scale = ly->out_scale;
            g->slot = ly->slot;     /* its KV slot: att_in's row (qwen4exp) */
            g->sinks = ly->sinks;   /* Flint's */
            g->o_bias = ly->o_bias; /* gpt-oss's */
            g->q_norm = ly->q_norm ? f32(m, ly->q_norm) : NULL; /* llama */
            g->k_norm = ly->k_norm ? f32(m, ly->k_norm) : NULL;
            g->q_bias = ly->q_bias ? f32(m, ly->q_bias) : NULL;
            g->k_bias = ly->k_bias ? f32(m, ly->k_bias) : NULL;
            g->v_bias = ly->v_bias ? f32(m, ly->v_bias) : NULL;
            if (ly->mla) /* Ling 3.0's, from a latent (model_mla.c) */
                janas_m_mla_gpu_layer(m, ly, g);
            else
                g->wq = task_of(m, ly->wq, m->a->attn_gate ? 2 * qd : qd, dm);
            /* none (type 0): another layer's keys and values (Gemma 4's
               E2B, E4B); V is K (its full layers) */
            if (ly->wk && !ly->mla)
                g->wk = task_of(m, ly->wk, kvd, dm);
            if (ly->wv)
                g->wv = task_of(m, ly->wv, kvd, dm);
            if (ly->v_exps) { /* K2-Horizon's routed values */
                g->vgate = task_of(m, ly->v_gate, m->n_vexp, dm);
                g->vexps = data(m, ly->v_exps);
                g->vexp_bytes = (size_t)(ly->v_exps->bytes / m->n_vexp);
                g->vexp_type = (int)ly->v_exps->type;
                g->vbias = ly->ve_bias;
            }
            if (m->ple_dim) {
                g->ple_gate = f32(m, ly->ple_gate);
                g->ple_proj = f32(m, ly->ple_proj);
                g->ple_post = f32(m, ly->ple_post);
            }
            if (!ly->mla)
                g->wo = task_of(m, ly->wo, dm, qd);
            if (ly->wgate)
                g->agate =
                    task_of(m, ly->wgate, m->a->head_gate ? m->n_head : qd, dm);
            if (m->ix_heads && ly->ix_q) {
                size_t nbk = (m->n_ctx + m->ix_ratio - 1) / m->ix_ratio;
                g->ix_q = data(m, ly->ix_q);
                g->ix_k = data(m, ly->ix_k);
                g->ix_qn = f32(m, ly->ix_qn);
                g->ix_kn = f32(m, ly->ix_kn);
                g->ix_raw =
                    m->seq0.ix_raw + (size_t)ly->slot * m->n_ctx * m->ix_dim;
                g->ix_pool =
                    m->seq0.ix_pool + (size_t)ly->slot * nbk * m->ix_dim;
            }
        }
        for (int p = 0; p < 3; p++) {
            const struct janas_jns_matrix *mx = &jl->m[p];
            /* a mixture's: the type and shape, the weights in each slot at
               offset */
            struct janas_matvec_task t = {.type = (int)mx->type,
                                          .w = moe ? NULL : slot + mx->offset,
                                          .rows = mx->rows,
                                          .cols = mx->cols};
            g->off[p] = mx->offset;
            if (p == 2) /* the down matrix's planes the cache holds */
                for (int q = 0; q < m->exp_level - 1; q++)
                    if (jl->plane[q].type) {
                        if (moe)
                            g->poff[q] = jl->plane[q].offset;
                        else
                            t.plane[q] = slot + jl->plane[q].offset;
                    }
            *(p == 0 ? &g->gate : p == 1 ? &g->up : &g->down) = t;
        }
        if (moe) {
            g->router16 = ly->router16;
            g->sh_gate = ly->sh_gate;
            g->exp_bias = ly->exp_bias;
            g->route_b = ly->route_b; /* gpt-oss's */
            g->eb_gate = ly->eb_gate;
            g->eb_up = ly->eb_up;
            g->eb_down = ly->eb_down;
            g->dense = ly->dense;
            if (ly->sh_w[0]) {
                struct janas_matvec_task *s[3] = {&g->sh_gate_w, &g->sh_up,
                                                  &g->sh_down};
                for (int p = 0; p < 3; p++)
                    *s[p] = (struct janas_matvec_task){
                        .type = (int)ly->sh_mx[p].type,
                        .w = ly->sh_w[p] + ly->sh_mx[p].offset,
                        .rows = ly->sh_mx[p].rows,
                        .cols = ly->sh_mx[p].cols};
            }
            /* Gemma 4's: the shared expert a dense branch of its own,
               normalized, not in the experts' sum */
            /* MiniCPM5's leading layers: the feed-forward itself */
            if (ly->dense) {
                g->dn_gate = g->sh_gate_w;
                g->dn_up = g->sh_up;
                g->dn_down = g->sh_down;
                g->sh_gate_w = g->sh_up = g->sh_down =
                    (struct janas_matvec_task){0};
            }
            if (ly->pre_norm2) {
                g->dn_gate = g->sh_gate_w;
                g->dn_up = g->sh_up;
                g->dn_down = g->sh_down;
                g->sh_gate_w = g->sh_up = g->sh_down =
                    (struct janas_matvec_task){0};
                g->pre_norm2 = f32(m, ly->pre_norm2);
                g->post_norm1 = f32(m, ly->post_norm1);
                g->post_norm2 = f32(m, ly->post_norm2);
                g->rscale = ly->router_scale;
                g->exp_scale = ly->exp_scale;
            }
        }
        /* a mixture: its experts' width, and its shared expert's (the
           feed-forward the token's buffers are made for) */
        uint32_t lff = moe && g->sh_gate_w.type ? g->sh_gate_w.rows
                       : moe && g->dn_gate.type ? g->dn_gate.rows
                                                : g->gate.rows;
        if (g->dense) {
            /* no experts, and a width of its own: the token's buffers
               hold the widest feed-forward (below) */
            if (lff > ffd)
                ffd = lff;
        } else if (!seen++) {
            ff = lff;
            eff = g->gate.rows;
        }
        /* a dense model's widths may differ layer by layer (Gemma 4's
           E2B): the token's buffers for the widest */
        if (g->dense) {
        } else if (!moe && g->up.rows == g->gate.rows &&
                   g->down.cols == g->gate.rows) {
            if (lff > ff)
                ff = eff = lff;
        } else if (lff != ff || g->gate.rows != eff || g->up.rows != eff ||
                   g->down.cols != eff ||
                   (moe && g->sh_gate_w.type &&
                    (g->sh_up.rows != ff || g->sh_down.cols != ff))) {
            snprintf(err, len, "feed-forwards of different widths");
            return -1;
        }
        if (!ly->rec) {
            g->kc = m->cur->kcache + m->kv_off[ly->slot];
            g->vc = m->cur->vcache + m->vv_off[ly->slot];
            g->ks = m->cur->kscale + m->ks_off[ly->slot];
            g->vs = m->cur->vscale + m->ks_off[ly->slot];
        }
    }
    uint32_t a0 = 0; /* the first attention layer: the cache's capacity */
    while (a0 < m->n_layer &&
           (m->layers[a0].rec ||
            (m->a->dory && m->layers[a0].nh_kind != JANAS_NH_ATTN)))
        a0++;
    if (a0 == m->n_layer) {
        snprintf(err, len, "no attention layer");
        return -1;
    }
    /* the token's buffers for the largest of any layer: Gemma 4's full
       layers' heads, its sliding ones' KV heads; the full layers' cache */
    uint32_t hd = m->a->swa ? m->hd_max : m->head_dim, nkv = m->n_head_kv,
             room = 0;
    for (uint32_t l = 0; l < m->n_layer; l++) {
        const struct janas_gpu_tok_layer *g = &m->gtok_layers[l];
        if (g->rec)
            continue;
        if (g->n_kv > nkv)
            nkv = g->n_kv;
        /* a ring holds the window before a block's first token and the
           block */
        if (g->ring && (!room || g->cap - g->window + 1 < room))
            room = g->cap - g->window + 1;
    }
    m->gtok_md = (struct janas_gpu_tok_model){
        .n_layer = m->n_layer,
        .dm = dm,
        .n_head = m->n_head,
        .n_kv = nkv,
        .hd = hd,
        .n_rot = m->n_rot,
        .ff = ff > ffd ? ff : ffd,
        .n_vocab = m->n_vocab,
        .cap = m->a->swa ? m->n_ctx : m->kv_cap[m->layers[a0].slot],
        .eps = m->eps,
        .norm_groups = m->norm_groups,
        .n_vexp = m->n_vexp,
        .k_vexp = m->k_vexp,
        .gate_soft = m->a->gate_soft,
        .qk_post_rope = m->a->qk_post_rope,
        .sconv = m->a->rec == JANAS_REC_SCONV,
        .kda = m->a->rec == JANAS_REC_KDA,
        .kda_lb = m->kda_lb,
        .mla_rank = m->mla_rank,
        .mla_qrank = m->mla_qrank,
        .mla_vd = m->mla_vd,
        /* Gemma 4: the q and k norms scale the scores */
        .attn_scale = m->attn_scale > 0.0f           ? m->attn_scale
                      : m->a->swa && !m->a->swa_same ? 1.0f
                                                     : 1.0f / sqrtf((float)hd),
        .gelu = m->a->oai ? 3 : m->a->gelu,
        .oai = m->a->oai,
        .oai_ff = m->oai_ff,
        .kt = m->kt,
        .vt = m->vt,
        .vnorm = m->a->swa && !m->a->swa_same,
        .rope_adj = m->a->rope_adj,
        .loop_layers = m->loop_layers,
        .loop_norm = m->loop_norm,
        .route_scale = m->route_scale,
        .route_groups = m->route_groups,
        .route_groups_used = m->route_groups_used,
        .post_eps = m->post_eps,
        .n_rot_swa = m->a->swa ? m->n_rot_swa : 0,
        .ring_room = room,
        .ple_dim = m->ple_dim,
        .layers = m->gtok_layers,
        .out_norm = m->a->hc ? NULL : f32(m, m->out_norm),
        .output = task_of(m, m->output, m->n_vocab, dm),
        .gated_q = m->a->attn_gate,
        .n_rec = m->a->rec ? m->n_rec : 0,
        .ds = m->ds,
        .nv = m->n_vh,
        .nkh = m->n_kh,
        .d_conv = m->d_conv,
        .conv_ch = m->conv_ch,
        .d_inner = m->d_inner,
        .vmap_mod = m->vmap_mod,
        .ssm_state = m->cur->ssm_buf,
        .conv_state = m->cur->conv_buf,
        .log_mixed = m->a->rec ? m->cur->log_mixed : NULL,
        .log_beta = m->a->rec ? m->cur->log_beta : NULL,
        .log_decay = m->a->rec ? m->cur->log_decay : NULL,
        .log_rows = JANAS_LLM_MAX_BLOCK,
        .n_expert = moe ? m->n_expert : 0,
        .k = moe ? m->k_use : 0,
        .eff = eff,
        .fetch = moe ? gtok_fetch : NULL,
        .demote = moe && demote_on() ? gtok_demote : NULL,
        .routed = moe ? gtok_routed : NULL,
        /* JANAS_PREFETCH_PREFILL=0 keeps a block's reads ahead off here
           too, as on the CPU's path */
        .prefetch =
            moe && m->pfb_mode && janas_expert_cache_can_prefetch(m->cache)
                ? gtok_prefetch
                : NULL,
        /* JANAS_PREFETCH=0 keeps reads ahead off here too */
        /* (not ZAYA's router, a network: no ranking from the input) */
        .rank_ahead = moe && m->pf_mode && m->pf_rank && !m->a->zaya &&
                              janas_expert_cache_can_prefetch(m->cache)
                          ? gtok_rank_ahead
                          : NULL,
        .read_ahead = moe ? gtok_read_ahead : NULL,
        .ahead_k = m->pf_rank,
        .tier_bytes = tier_bytes(m),
        /* the largest class's (expert_cache.h): the tier's slots take
           any expert, and a copy of that many bytes from any of the
           cache's slots stays in its arena (its largest class last) */
        .slot_bytes = janas_expert_cache_slot_bytes(m->cache),
        .cpu_rows = gtok_cpu_rows,
        .watched = moe ? gtok_watched : NULL,
        .ctx = m,
        .ng_layer = m->n_layer};
    if (m->a->hc && hc_build(m, err, len) != 0)
        return -1;
    if (m->a->dory)
        janas_m_dory_gpu_model(m, &m->gtok_md);
    if (m->a->zaya)
        janas_m_zaya_gpu_model(m, &m->gtok_md);
    if (m->hd.block && hd_for_gpu(m, &m->gtok_md, err, len) != 0)
        return -1;
    free(m->gblk_layers);
    m->gblk_layers = NULL;
    if (!moe && getenv("JANAS_GPU_REPACK") &&
        atoi(getenv("JANAS_GPU_REPACK")) > 0) {
        /* the blocks keep the weights as they are: the copy's shaders take
           a single vector */
        m->gblk_layers = malloc(m->n_layer * sizeof(*m->gblk_layers));
        if (!m->gblk_layers) {
            snprintf(err, len, "out of memory");
            return -1;
        }
        memcpy(m->gblk_layers, m->gtok_layers,
               m->n_layer * sizeof(*m->gblk_layers));
        m->gtok_md.blayers = m->gblk_layers;
        m->gtok_md.boutput = m->gtok_md.output;
        if (repack(m, atoi(getenv("JANAS_GPU_REPACK")) - 1) != 0)
            fprintf(stderr, "janas: no aligned copy for the GPU: out of its "
                            "memory\n");
    }
    janas_gpu_tok_destroy(m->gpu, m->gtok);
    m->gtok = janas_gpu_tok_create(m->gpu, &m->gtok_md, err, len);
    m->gtok_loads = janas_expert_cache_loads(m->cache);
    return m->gtok ? 0 : -1;
}

/* The passes of a few tokens (a chain of drafts) whole on the GPU, asked
   for (JANAS_GPU_SHORT=1): see janas_m_gpu_token. */
static int shorts_on(void)
{
    static int on = -1;
    if (on < 0)
        on = getenv("JANAS_GPU_SHORT") && atoi(getenv("JANAS_GPU_SHORT")) > 0;
    return on;
}

uint32_t janas_llm_model_pass_cap(const struct janas_llm_model *m)
{
    /* where such passes go whole to the GPU: asked for, the tuner's choice
       for them (class 1, 2 to 16 tokens) the GPU, the token's shaders not
       refused, a dense model or a recurrent one (janas_m_gpu_token) */
    if (!shorts_on() || !m->gpu || m->gpu_off || m->gtok_state < 0 ||
        m->n_expert > 1 || m->tuner.n_cand <= 0 ||
        !m->tuner.cand[janas_tuner_best(&m->tuner, 1)].gpu)
        return 0;
    return (uint32_t)janas_gpu_few_max(m->gpu);
}

int janas_m_gpu_token_asked(void)
{
    static int asked = -1;
    if (asked < 0) {
        const char *e = getenv("JANAS_GPU_TOKEN");
        asked = e && atoi(e) > 0;
    }
    return asked;
}

/* JANAS_GPU_VERBOSE: why a pass asked of the GPU whole went elsewhere,
   once for each reason (a forced reply that ran at 5 tokens/s said
   nothing, 6 Dec 2026) */
static int quiet_no(const char *why)
{
    static const char *said[8];
    static int n_said;
    if (!getenv("JANAS_GPU_VERBOSE"))
        return -1;
    for (int i = 0; i < n_said; i++)
        if (said[i] == why)
            return -1;
    if (n_said < 8)
        said[n_said++] = why;
    fprintf(stderr, "janas: pass not whole on the GPU: %s\n", why);
    return -1;
}

/* Whether a pass of n tokens from pos goes whole to the GPU, its commands
   made where they are not yet: 0, or -1 (the products' path). */
static int whole_ready(struct janas_llm_model *m, uint32_t pos, uint32_t n)
{
    /* the GPU's whole pass is the model's own sequence's: its keys, values
       and states imported once (build), for that one alone. Another
       conversation (--parallel's) on it read and wrote this one's, and
       freed, left the GPU writing to its memory (review of 15 Dec 2026) */
    if (m->cur != &m->seq0)
        return quiet_no("another conversation than the model's own");
    if (m->gtok_state < 0)
        return quiet_no("it failed or was refused before");
    if (m->a->ds4 || m->a->ink)
        return -1;
    /* an EAGLE-3 head reads layers' inputs on the CPU's layer loop */
    if (m->eg)
        return quiet_no("an EAGLE-3 head reads its layers on the CPU");
    if (m->dfl)
        return quiet_no("a DFlash-2 drafter reads its layers on the CPU");
    /* LookAtMyQuant's weights: their products on the GPU (gpu_lamq.c),
       the token's shaders do not read them */
    if (m->lamq)
        return quiet_no("LookAtMyQuant's weights: their products only");
    /* a picture whose tokens attend both ways: the CPU's attention */
    if (m->cur->n_media && janas_m_media_both(m, pos, n))
        return -1;
    /* a block the tuner gave the CPU alone */
    if (m->prompt_cpu)
        return quiet_no("the tuner gave the block to the CPU alone");
    /* JANAS_GPU_TOKEN=1: tokens, and blocks with JANAS_GPU_BLOCK=1. With the
       fast prompt a prompt's blocks (from JANAS_GPU_FAST_N tokens) come
       here by themselves, JANAS_GPU_BLOCK=0 aside: the whole block in one
       submission, the CPU idle - Qwen3-4B read a prompt of 1024 tokens at
       163 tokens/s instead of 148 (llama.cpp on the same GPU: 164), top-1
       against the Q8_0 reference 235/256 as on the CPU's path (9 Oct 2026).
       Not the tokens of a reply: one at a time the GPU is slower (20
       tokens/s against 27.6). */
    static int tok = -1, blocks = -1;
    if (tok < 0) {
        const char *e = getenv("JANAS_GPU_TOKEN"),
                   *b = getenv("JANAS_GPU_BLOCK");
        tok = e && atoi(e) > 0;
        blocks = b ? atoi(b) > 0 : -1; /* -1: not said */
    }
    int prompt = janas_gpu_fast_prompt() && !m->prompts_off_gpu && !m->lp_cpu &&
                 n >= JANAS_GPU_FAST_N && blocks != 0;
    /* A short pass (a chain of drafts to verify) where the tuner chose the
       GPU for it: the whole pass in one submission, the CPU idle, rather
       than the products by groups beside the CPU - on the development
       laptop's integrated GPU the CPU's work beside it took the power its
       clock needed (670-840 MHz against ~1050), and Qwen3-4B's passes of
       8 and 16 tokens ran at 12.7 and 10.1 ms a token whole against 27.5
       and 17.5 by groups and 15.5 and 14.5 on the CPU alone (13 Oct 2026).
       Dense models for now (a mixture's layers need the CPU's routing);
       a recurrent model's too, the GPU replaying and logging its state as
       the CPU does.
       Asked for only (JANAS_GPU_SHORT=1): with drafts it lost on Qwen3-4B,
       22-23 tokens/s against 28-32 on the CPU, a pass of 2 tokens costing
       78-92 ms against 46 - some 40 ms a pass besides reading the weights -
       and the text not the same as without drafts (the GPU's norms and
       attention sum in its own order; 13 Oct 2026). */
    int short_pass = shorts_on() && m->gpu_use && n >= 2 &&
                     n <= JANAS_LLM_MAX_BLOCK && m->n_expert <= 1;
    /* a card with memory of its own, the model on it: every pass there,
       tokens, drafts and blocks, the CPU's work and the copies over the
       bus between them gone (an Arc B580 read a prompt at 15.8 tokens/s
       with the products shared with the CPU, issue #43); JANAS_GPU_WHOLE=0
       as on an integrated GPU */
    /* --prompt-on cpu (prompts_off_gpu) keeps a prompt's blocks off it
       too: it kept only the fast prompt off, and a card's whole pass went
       on taking them (issue #50) */
    int whole = janas_m_gpu_whole() && m->gpu &&
                !janas_gpu_shares_host(m->gpu) && !m->lp_cpu &&
                !(n > 1 && m->prompts_off_gpu);
    /* Apple's chips: a reply's token on the GPU where the tuner gave it
       the GPU (gpu_use, single tokens measured there: model_tune.c), whole
       in one submission. By the products beside the CPU it took some 100
       round trips a token through Metal: Qwen3.5-2B replied at 34-41
       tokens/s on an M5 Max's GPU against 60 on its CPU (10 Dec 2026),
       with a memory some 7 times the development laptop's */
#if defined(__APPLE__)
    int apple_tok = n == 1 && m->gpu_use && m->gpu &&
                    janas_gpu_shares_host(m->gpu) && !m->lp_cpu;
#else
    int apple_tok = 0;
#endif
    /* JANAS_GPU_TOKEN=1 takes a reply's short passes too (up to
       JANAS_LLM_MAX_BLOCK tokens: chains of drafts to verify), not only its
       single tokens: a reply's tokens one way and its drafts' passes the
       other summed its norms and attention in two orders, and with drafts
       the reply was not the one without - Qwen3-4B on code, lookup drafts
       on the laptop's Arc, apart from token 67 on (15 Dec 2026) */
    if (!prompt && !short_pass && !whole && !apple_tok &&
        !(tok && (n <= JANAS_LLM_MAX_BLOCK || blocks > 0)))
        return quiet_no("not asked for (JANAS_GPU_TOKEN=1 asks for tokens)");
    /* a recurrent model: the GPU replays first what forward() asks (the
       m->cur->replay tokens of the last call that were kept, at most
       JANAS_GPU_TOK_MAX_REPLAY) and logs a block short enough to be taken
       back, as the CPU's path does, in the same log */
    if (m->a->rec && m->cur->replay > JANAS_GPU_TOK_MAX_REPLAY)
        return quiet_no("more tokens to replay than the GPU logs");
    /* the GPU set aside for one call (forward_parts, a feed-forward's
       measurement): not this pass, the next ones still - it was turned
       off for the rest of the process (review of 15 Dec 2026) */
    if (m->gpu && m->gpu_off)
        return -1;
    const char *why = not_for_gpu(m);
    if (why) {
        /* the arena may reach the GPU later: wait for it, say nothing */
        if (m->gtok_state == 0 && m->arena_gpu == 0 && m->gpu && !m->gpu_off)
            return quiet_no("the weights not on the GPU yet");
        /* asked for, not by itself; or JANAS_GPU_VERBOSE */
        if (m->gtok_state == 0 && (tok || getenv("JANAS_GPU_VERBOSE")))
            fprintf(stderr, "janas: no whole token on the GPU: %s\n", why);
        m->gtok_state = -1;
        return -1;
    }
    /* a dense model's feed-forward is where the cache put it when built;
       a mixture asks for its experts' slots block by block */
    if (m->gtok_state == 0 ||
        (m->n_expert == 1 &&
         janas_expert_cache_loads(m->cache) != m->gtok_loads) ||
        (m->n_expert > 1 && m->gtok_md.k != m->k_use)) {
        char err[160];
        if (build(m, err, sizeof(err)) != 0) {
            if (tok || getenv("JANAS_GPU_VERBOSE"))
                fprintf(stderr, "janas: no whole token on the GPU: %s\n", err);
            m->gtok_state = -1;
            return -1;
        }
        m->gtok_state = 1;
    }
    return 0;
}

/* janas_m_gpu_group's blocks for janas_gpu_tok_group: block b's rows from
   r0[b], len[b] of them */
struct mgrp {
    struct janas_llm_model *m;
    int (*prep)(void *ctx, uint32_t r0, uint32_t c, const float **x);
    void *ctx;
    float *hid;
    const uint32_t *r0, *len;
};

static int mgrp_prep(void *c, uint32_t b, const float **x, const float **cs,
                     const float **sn)
{
    struct mgrp *q = c;
    if (q->prep(q->ctx, q->r0[b], q->len[b], x) != 0)
        return -1;
    *cs = q->m->rope_cos;
    *sn = q->m->rope_sin;
    return 0;
}

static int mgrp_done(void *c, uint32_t b, const float *hidden)
{
    struct mgrp *q = c;
    if (q->hid && hidden)
        memcpy(q->hid + (size_t)q->r0[b] * q->m->d_model, hidden,
               (size_t)q->len[b] * q->m->d_model * sizeof(float));
    return 0;
}

int janas_m_gpu_group(struct janas_llm_model *m, uint32_t n, uint32_t pos0,
                      int (*prep)(void *ctx, uint32_t r0, uint32_t c,
                                  const float **x),
                      void *ctx, float *logits, float *hid)
{
    if (whole_ready(m, pos0, n) != 0)
        return 1;
    /* from here the whole pass takes the prompt: 2 where not as a group */
    if (m->hc_n || m->ple_dim || m->a->swa || m->a->zaya)
        return 2;
    /* the pieces block by block would have: the CPU's blocks of m->blk,
       each in pieces as long as the GPU takes them (janas_m_gpu_token) */
    uint32_t pos[JANAS_GT_GROUP_MAX], len[JANAS_GT_GROUP_MAX],
        r0[JANAS_GT_GROUP_MAX], nbk = 0, rows = m->a->rec ? m->d_conv : 1;
    for (uint32_t c0 = 0; c0 < n; c0 += m->blk) {
        uint32_t c = n - c0 < m->blk ? n - c0 : m->blk;
        for (uint32_t j = 0, k; j < c; j += k) {
            uint32_t nb =
                janas_gpu_tok_block_at(m->gtok, &m->gtok_md, pos0 + c0 + j);
            k = c - j < nb ? c - j : nb;
            if (c - j - k > 0 && c - j - k + 1 < rows)
                k -= rows; /* the last piece long enough */
            if (nbk == JANAS_GT_GROUP_MAX || k < 1)
                return 2;
            r0[nbk] = c0 + j, pos[nbk] = pos0 + c0 + j, len[nbk++] = k;
        }
    }
    if (nbk < 2)
        return 2;
    /* the state the CPU changed last: to the GPU's copy first */
    if (m->gtok_dev && m->gtok_where == JANAS_GT_HOST) {
        if (sync_state(m, 1) != 0)
            return 2;
        m->gtok_push++;
        m->gtok_where = JANAS_GT_SAME;
    }
    struct mgrp q = {
        .m = m, .prep = prep, .ctx = ctx, .hid = hid, .r0 = r0, .len = len};
    int rc = janas_gpu_tok_group(m->gpu, m->gtok, &m->gtok_md, nbk, pos, len,
                                 mgrp_prep, logits, mgrp_done, hid != NULL, &q,
                                 m->cur->src, 1 - m->cur->src, m->cur->replay);
    if (rc == 1)
        return 2;
    if (rc != 0) {
        if (getenv("JANAS_GPU_VERBOSE"))
            fprintf(stderr,
                    "janas: a prompt's group on the GPU failed at "
                    "position %u (%u tokens)\n",
                    pos0, n);
        if (m->gtok_dev)
            m->gtok_where = JANAS_GT_HOST;
        return rc;
    }
    if (m->gtok_dev)
        m->gtok_where = JANAS_GT_DEV;
    m->gtok_runs[2] += nbk;
    return 0;
}

int janas_m_gpu_token(struct janas_llm_model *m, uint32_t pos, uint32_t n,
                      int all, float *logits)
{
    if (whole_ready(m, pos, n) != 0)
        return -1;
    /* a longer block (a prompt, only its last logits wanted) in pieces:
       each piece's keys and values in the cache before the next */
    uint32_t half = m->n_rot / 2;
    if (all && n > janas_gpu_tok_block_at(m->gtok, &m->gtok_md, pos))
        return -1;
    /* the state the CPU changed last: to the GPU's copy first */
    if (m->gtok_dev && m->gtok_where == JANAS_GT_HOST) {
        if (sync_state(m, 1) != 0)
            return -1;
        m->gtok_push++;
        m->gtok_where = JANAS_GT_SAME;
    }
    /* the recurrent state: the first piece from half src to the other,
       the later ones on that one in place; each piece at least the
       convolution's rows of state long. The first replays, every piece of
       a block short enough logs its tokens at its row. With an MTP block
       or a drafting model, every token's final hidden state */
    uint32_t src = m->cur->src, dst = 1 - m->cur->src,
             rows = m->a->rec ? m->d_conv : 1;
    int logged = m->a->rec && n <= JANAS_LLM_MAX_BLOCK;
    float *hid = m->mtp || m->asst || m->dfl ? m->hid : NULL;
    size_t hw = (size_t)(m->hc_n ? m->hc_n : 1) * m->d_model; /* hidden's */
    /* qwen4exp's n-gram embeddings: the block's rows of the table */
    if (m->hc_n && janas_m_hc_ng_begin(m, m->gtok_tokens, n, pos) != 0)
        return -1;
    for (uint32_t j = 0, k; j < n; j += k) {
        uint32_t nb = janas_gpu_tok_block_at(m->gtok, &m->gtok_md, pos + j);
        k = n - j < nb ? n - j : nb;
        if (n - j - k > 0 && n - j - k + 1 < rows)
            k -= rows; /* the last piece long enough */
        m->gtok_md.ng_emb = m->ng_emb + (size_t)j * m->d_model;
        if (m->ple_dim) /* Gemma 4's per-layer inputs */
            m->gtok_md.ple_in = m->ple + (size_t)j * m->n_layer * m->ple_dim;
        if (m->a->swa) { /* Gemma 4's sliding layers' RoPE tables */
            m->gtok_md.cs_swa =
                m->rope_cos_swa + (size_t)j * (m->n_rot_swa / 2);
            m->gtok_md.sn_swa =
                m->rope_sin_swa + (size_t)j * (m->n_rot_swa / 2);
        }
        if (m->gtok_md.ix_heads)
            janas_m_qsa_rope(m, m->gtok_ix_rope, pos + j, k);
        /* JANAS_GPU_TOK_FAIL_AT=p: the piece holding position p fails
           before it runs, as a read of its experts would (the checks of
           the CPU's pass after it, tests/gpu_tok_fail_check.c) */
        const char *fa = getenv("JANAS_GPU_TOK_FAIL_AT");
        long fat = fa ? atol(fa) : -1;
        int rc =
            fat >= (long)(pos + j) && fat < (long)(pos + j + k)
                ? -1
                : janas_gpu_tok_run(
                      m->gpu, m->gtok, &m->gtok_md,
                      m->x + (size_t)j * m->d_model,
                      m->rope_cos + (size_t)j * half,
                      m->rope_sin + (size_t)j * half, pos + j, k,
                      j + k < n ? 2
                      : all     ? 1
                                : 0,
                      logits, hid ? hid + (size_t)j * hw : NULL,
                      /* ZAYA: the piece's first slot in its
                         rings (gpu_token.h) */
                      m->a->zaya ? janas_m_zaya_slot(m, m->cur, pos + j)
                      : j        ? dst
                                 : src,
                      dst, j ? 0 : m->cur->replay, logged ? j : UINT32_MAX);
        /* -2, or any failure after a first piece that replayed: the base
           was updated in place, the CPU cannot replay on it again */
        if (rc != 0) {
            /* a block back to the CPU (its experts not all in the cache at
               once, say): said where asked */
            if (getenv("JANAS_GPU_VERBOSE"))
                fprintf(stderr,
                        "janas: the whole token on the GPU failed at position "
                        "%u (%u tokens), the CPU's\n",
                        pos + j, k);
            /* the GPU's copy is not the host's any more: sent again
               before the next pass there. Where the card held the newest
               (a dedicated one, its tokens not yet read back) it stays
               so, and the CPU's pass reads it back first: marked the
               host's, the CPU computed on a cache that missed every token
               since the last pull (review of 15 Dec 2026) */
            if (m->gtok_dev && m->gtok_where != JANAS_GT_DEV)
                m->gtok_where = JANAS_GT_HOST;
            return rc == -2 || (j && m->cur->replay) ? -2 : -1;
        }
        if (m->gtok_dev)
            m->gtok_where = JANAS_GT_DEV;
        m->gtok_runs[n == 1 ? 0 : n <= 16 ? 1 : 2]++;
        /* qwen4exp: the indexer's keys of the piece's positions, from each
           attention layer's input the GPU kept */
        if (ix_piece(m, pos + j, k, 1) != 0)
            return -2; /* the GPU's state is past the host's */
        for (uint32_t l = 0; m->gtok_att_in && l < m->n_layer; l++)
            if (!m->layers[l].rec)
                janas_m_qsa_keys(m, &m->layers[l],
                                 m->gtok_att_in + (size_t)m->layers[l].slot *
                                                      JANAS_GPU_TOK_BLOCK *
                                                      m->d_model,
                                 k, pos + j);
        if (ix_piece(m, pos + j, k, 0) != 0)
            return -2;
    }
    if (m->hc_n)
        m->seq0.ng_hi = pos + n;
    return 0;
}
