/* SPDX-License-Identifier: GPL-3.0-or-later
   Copyright (C) 2026 Maurizio Cammalleri */
/*
 * model.c - Janas-LLM forward pass (see model.h).
 *
 * What is computed follows the model definitions (llama.cpp's graphs are the
 * reference the logits are compared against); how it is computed is Janas's
 * own: fused single-pass kernels, a KV cache only for the attention layers,
 * the shared expert run as one more expert of the MoE dispatch.
 *
 * Architectures:
 *   qwen3moe   every layer: attention (q/k norms, NeoX RoPE) + routed experts
 *   qwen3next  every full_attention_interval-th layer: gated attention with
 *              partial RoPE; the others: Gated DeltaNet (see deltanet.h)
 *              with a causal convolution; every layer: routed experts plus a
 *              shared expert scaled by a sigmoid gate
 *   qwen35moe  (Qwen3.5, Qwen3.6) the same layers; the DeltaNet projections
 *              come separate (q|k|v, z, alpha and beta in f32) instead of
 *              grouped per key head; the last block of the file is the
 *              multi-token prediction block, not a layer of the model
 *   gemma4     sliding-window layers (a 1024-position window) and every
 *              sixth a full one, each kind with its head size, KV heads
 *              and RoPE; norms after attention and after the FFN too, GELU,
 *              a scale per layer, soft-capped logits
 * What sets them apart is data, in arch.h; a dense model is a mixture with
 * one expert per layer.
 *
 * This file runs the passes (forward, MTP); the layers are in model_attn.c,
 * model_rec.c and model_ffn.c, opening and closing in model_load.c, the
 * threads and the experts' profile in model_tune.c, saved states in
 * model_state.c.
 */
#define _GNU_SOURCE
#include "model.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

#include "attention.h"
#include "common/pool.h"
#include "common/sysinfo.h"
#include "deltanet.h"
#include "tuner.h"
#include "gpu.h"
#include "jmath.h"
#include "kv_format.h"
#include "matvec.h"
#include "quant.h"
#include "vmath.h"

#include "lamq.h"
#include "langfix.h"
#include "model_impl.h"

struct janas_pool *janas_llm_model_compute(struct janas_llm_model *m)
{
    return m->compute;
}

void janas_llm_model_phases(const struct janas_llm_model *m,
                            double out[JANAS_PH_COUNT])
{
    memcpy(out, m->phase, sizeof(m->phase));
    /* la sonda stampa e azzera qui: chi legge le fasi sta separando due
       tratti (prefill e decodifica), e la scomposizione deve separarli
       insieme a lui, altrimenti il prefill sporca la decodifica */
    if (janas_m_exp_tracing())
        janas_m_exp_report();
}

void janas_llm_model_phase_times(const struct janas_llm_model *m,
                                 double out[JANAS_PH_COUNT])
{
    memcpy(out, m->phase, sizeof(m->phase));
}

static void embed_raw(struct janas_llm_model *m, int32_t token, float *x)
{
    uint32_t dm = m->d_model;
    /* LookAtMyQuant's table: the row decoded and turned back (lamq.h) */
    if (m->tok_embd->type == JANAS_LAMQ_TABLE) {
        janas_lamq_table_row(data(m, m->tok_embd), (uint32_t)token, x);
        return;
    }
    size_t row_bytes = janas_qtype_row_bytes((int)m->tok_embd->type, dm);
    const uint8_t *row =
        (const uint8_t *)data(m, m->tok_embd) + (size_t)token * row_bytes;
    janas_dequantize((int)m->tok_embd->type, (const void *)row, x, dm);
    if (m->hd.inverse_embd) /* the table's rows stored rotated */
        janas_hadamard_inverse(&m->hd, x, dm);
}

/* a token's row as the model's input: scaled or normalized as its
   architecture asks */
static void embed(struct janas_llm_model *m, int32_t token, float *x)
{
    uint32_t dm = m->d_model;
    embed_raw(m, token, x);
    if (m->a->embd_norm) { /* Muse-Glimmer: normalized, without weights */
        float s = janas_rms_scale(x, dm, m->eps);
        for (uint32_t i = 0; i < dm; i++)
            x[i] *= s;
    } else if (m->a->sandwich) { /* Gemma: scaled by sqrt(d_model) */
        float s = sqrtf((float)dm);
        for (uint32_t i = 0; i < dm; i++)
            x[i] *= s;
    } else if (m->a->zaya) { /* (row + bias) * scale */
        janas_m_zaya_embed(m, x);
    }
}

/* a picture's row from its encoder: as it is, but normalized where the
   model normalizes every input (Muse-Glimmer) */
static void embed_picture(const struct janas_llm_model *m, const float *pic,
                          float *x)
{
    uint32_t dm = m->d_model;
    memcpy(x, pic, sizeof(float) * dm);
    if (m->a->embd_norm) {
        float s = janas_rms_scale(x, dm, m->eps);
        for (uint32_t i = 0; i < dm; i++)
            x[i] *= s;
    }
}

void janas_m_embed_raw(struct janas_llm_model *m, int32_t token, float *x)
{
    embed_raw(m, token, x);
}

void janas_m_embed(struct janas_llm_model *m, int32_t token, float *x)
{
    embed(m, token, x);
}

/* RoPE angles of positions pos0 .. pos0 + n - 1 for n_rot dimensions, the
   same for every head; ff: a divisor of each pair's angle, or NULL. */
static void rope_table(float *cs, float *sn, uint32_t n, uint32_t pos0,
                       uint32_t n_rot, float base, const float *ff)
{
    uint32_t half = n_rot / 2;
    for (uint32_t j = 0; j < n; j++)
        for (uint32_t i = 0; i < half; i++) {
            float theta = (float)(pos0 + j) *
                          janas_powf(base, -2.0f * (float)i / (float)n_rot);
            if (ff)
                theta /= ff[i];
            janas_sincosf(theta, &sn[(size_t)j * half + i],
                          &cs[(size_t)j * half + i]);
        }
}

/* With pictures in the sequence: each position's three (time, row, column;
   model_media.c), each frequency taking the one the multimodal sections
   give it */
static void rope_media(struct janas_llm_model *m, uint32_t n, uint32_t pos0)
{
    uint32_t half = m->n_rot / 2;
    for (uint32_t j = 0; j < n; j++) {
        float p3[3];
        janas_m_media_pos(m, pos0 + j, p3);
        for (uint32_t i = 0; i < half; i++) {
            int axis = i % 3 == 1 && i < 3 * m->mrope[1]   ? 1
                       : i % 3 == 2 && i < 3 * m->mrope[2] ? 2
                                                           : 0;
            float theta =
                p3[axis] *
                janas_powf(m->rope_base, -2.0f * (float)i / (float)m->n_rot);
            if (m->rope_freqs)
                theta /= m->rope_freqs[i];
            janas_sincosf(theta, &m->rope_sin[(size_t)j * half + i],
                          &m->rope_cos[(size_t)j * half + i]);
        }
    }
}

static void set_rope(struct janas_llm_model *m, uint32_t n, uint32_t pos0);

void janas_m_set_rope(struct janas_llm_model *m, uint32_t n, uint32_t pos0)
{
    set_rope(m, n, pos0);
}

/* YaRN's magnitude on the full layers' tables (rows of pairs) */
static void rope_scale(const struct janas_llm_model *m, float *cs, float *sn,
                       size_t rows)
{
    if (m->rope_mscale == 1.0f || m->rope_mscale == 0.0f)
        return;
    size_t k = rows * (m->n_rot / 2);
    for (size_t i = 0; i < k; i++) {
        cs[i] *= m->rope_mscale;
        sn[i] *= m->rope_mscale;
    }
}

static void set_rope(struct janas_llm_model *m, uint32_t n, uint32_t pos0)
{
    /* Phi: the long factors once the sequence is past the model's original
       context, the short ones until then (model_load.c load_phi_rope) */
    if (m->phi_long) {
        uint32_t end = pos0 + n;
        for (uint32_t i = 0; !janas_m_on_cur(m) && i < m->n_parts; i++)
            if (m->parts[i].pos0 + m->parts[i].n > end)
                end = m->parts[i].pos0 + m->parts[i].n;
        m->rope_freqs = end > m->phi_orig ? m->phi_long : m->phi_short;
    }
    if (janas_m_on_cur(m) && m->cur->n_media &&
        (m->mrope[0] || m->mrope[1] || m->mrope[2]))
        rope_media(m, n, pos0);
    else if (!janas_m_on_cur(m)) /* each piece from its own position */
        for (uint32_t i = 0; i < m->n_parts; i++) {
            size_t r = (size_t)m->part_row0[i] * (m->n_rot / 2);
            rope_table(m->rope_cos + r, m->rope_sin + r, m->parts[i].n,
                       m->parts[i].pos0, m->n_rot, m->rope_base, m->rope_freqs);
            rope_scale(m, m->rope_cos + r, m->rope_sin + r, m->parts[i].n);
        }
    else {
        rope_table(m->rope_cos, m->rope_sin, n, pos0, m->n_rot, m->rope_base,
                   m->rope_freqs);
        rope_scale(m, m->rope_cos, m->rope_sin, n);
    }
    /* gpt-oss: YaRN's factors and magnitude in the window layers too
       (one geometry: n_rot_swa is n_rot) */
    const float *wf = m->a->yarn == 2 ? m->rope_freqs : NULL;
    if (m->a->swa && !janas_m_on_cur(m)) /* the sliding layers' too */
        for (uint32_t i = 0; i < m->n_parts; i++) {
            size_t r = (size_t)m->part_row0[i] * (m->n_rot_swa / 2);
            rope_table(m->rope_cos_swa + r, m->rope_sin_swa + r, m->parts[i].n,
                       m->parts[i].pos0, m->n_rot_swa, m->rope_base_swa, wf);
            if (wf)
                rope_scale(m, m->rope_cos_swa + r, m->rope_sin_swa + r,
                           m->parts[i].n);
        }
    else if (m->a->swa) {
        rope_table(m->rope_cos_swa, m->rope_sin_swa, n, pos0, m->n_rot_swa,
                   m->rope_base_swa, wf);
        if (wf)
            rope_scale(m, m->rope_cos_swa, m->rope_sin_swa, n);
    }
}

/* Gemma 4, after the FFN: x = (xres + rms_norm(x) * post_ffn) * out_scale,
   the FFN's output having been summed into a zeroed x */
static void sandwich_worker(void *arg, int tid, int n_threads)
{
    struct tok_job *t = arg;
    struct janas_llm_model *m = t->m;
    uint32_t dm = m->d_model;
    for (uint32_t j = (uint32_t)tid; j < t->n; j += (uint32_t)n_threads) {
        float *x = m->x + (size_t)j * dm;
        const float *r = m->xres + (size_t)j * dm;
        rms_norm(x, x, t->w, dm, m->post_eps);
        /* with per-layer embeddings the scale comes after their branch */
        float s = m->ple_dim ? 1.0f : t->ly->out_scale;
        for (uint32_t i = 0; i < dm; i++)
            x[i] = (r[i] + x[i]) * s;
    }
}

/* Gemma 4's mixture, token by token: the dense branch's output normalized
   aside (xbr), then the experts' input and the router's from the residual,
   then the experts' output normalized and the two summed */
static void branch1_worker(void *arg, int tid, int n_threads)
{
    struct tok_job *t = arg;
    struct janas_llm_model *m = t->m;
    uint32_t dm = m->d_model;
    for (uint32_t j = (uint32_t)tid; j < t->n; j += (uint32_t)n_threads)
        rms_norm(m->xbr + (size_t)j * dm, m->x + (size_t)j * dm,
                 f32(m, t->ly->post_norm1), dm, m->eps);
}

static void prep2_worker(void *arg, int tid, int n_threads)
{
    struct tok_job *t = arg;
    struct janas_llm_model *m = t->m;
    uint32_t dm = m->d_model;
    const float *rs = t->ly->router_scale;
    float sd = 1.0f / sqrtf((float)dm);
    for (uint32_t j = (uint32_t)tid; j < t->n; j += (uint32_t)n_threads) {
        const float *r = m->xres + (size_t)j * dm;
        float *xn = m->xn + (size_t)j * dm;
        /* the experts' input, to Q8_K through xn */
        rms_norm(xn, r, f32(m, t->ly->pre_norm2), dm, m->eps);
        janas_q8k_quantize(xn, m->xq + j * JANAS_QKN(dm), dm);
        /* the router's: the residual normalized without weights, scaled
           by 1 / sqrt(d_model) and per dimension */
        float sc = janas_rms_scale(r, dm, m->eps);
        for (uint32_t i = 0; i < dm; i++)
            xn[i] = r[i] * sc * sd * rs[i];
    }
}

static void branch2_worker(void *arg, int tid, int n_threads)
{
    struct tok_job *t = arg;
    struct janas_llm_model *m = t->m;
    uint32_t dm = m->d_model;
    for (uint32_t j = (uint32_t)tid; j < t->n; j += (uint32_t)n_threads) {
        float *x = m->x + (size_t)j * dm;
        const float *b = m->xbr + (size_t)j * dm;
        rms_norm(x, x, f32(m, t->ly->post_norm2), dm, m->eps);
        for (uint32_t i = 0; i < dm; i++)
            x[i] += b[i];
    }
}

static void run_tok(struct janas_llm_model *m, const struct layer *ly,
                    uint32_t n, void (*fn)(void *, int, int))
{
    struct tok_job t = {.m = m, .ly = ly, .n = n};
    if (n < 2)
        fn(&t, 0, 1);
    else
        janas_pool_run(m->compute, fn, &t);
}

static int head_of_vocab(struct janas_llm_model *m,
                         const struct janas_block_q8k *x, float *logits,
                         uint32_t n);
static int mask_to_vocab(struct janas_llm_model *m, float *logits, uint32_t n);

/* logits soft-capped: c * tanh(l / c) */
static void softcap_worker(void *arg, int tid, int n_threads)
{
    struct tok_job *t = arg;
    float c = t->m->softcap, *l = t->out, ls = t->m->logit_scale;
    size_t len = (size_t)t->n * t->m->n_vocab;
    size_t per = (len + (size_t)n_threads - 1) / (size_t)n_threads;
    size_t a = (size_t)tid * per, b = a + per < len ? a + per : len;
    if (ls != 1.0f) /* Muse-Glimmer: the logits scaled first */
        for (size_t i = a; i < b; i++)
            l[i] *= ls;
    for (size_t i = a; i < b; i++)
        l[i] = c * janas_tanhf(l[i] / c);
}

/* A key row turned back by the angles in cs, sn (half pairs, NeoX) and put
   in its bits again: a rotation can take a pair past the largest number of
   the row, so the scale is found anew. row: int8 or int16 (wide). */
static void unrotate_row(void *row, float *scale, uint32_t hd, uint32_t half,
                         const float *cs, const float *sn, int type, int adj)
{
    float tmp[512];
    janas_kv_get(type, row, *scale, hd, tmp);
    for (uint32_t i = 0; i < half; i++) {
        /* the pair's two places: (i, i + half), or adjacent (rope_adj) */
        uint32_t ia = adj ? 2 * i : i, ib = adj ? 2 * i + 1 : i + half;
        float a = tmp[ia], b = tmp[ib];
        tmp[ia] = a * cs[i] + b * sn[i];
        tmp[ib] = b * cs[i] - a * sn[i];
    }
    *scale = janas_kv_put(type, tmp, hd, row, NULL);
}

/*
 * Forgets the positions keep .. keep + drop of the attention layers: what
 * follows them moves down and its keys are turned back by drop positions,
 * since the rotation a key carries depends on where it was. The recurrent
 * state is left alone: it is a summary of everything seen, and in a hybrid
 * model that is what carries the older text once the window has passed it.
 * The first `keep` positions stay where they are, which keeps the system
 * message - and the anchor it gives attention - in place. Each slot with its
 * own geometry and RoPE (Gemma 4: sliding-window layers and full ones); a
 * ring (a sliding-window layer's) keeps only its last positions, and those
 * are the ones that move.
 */
int janas_llm_model_shift(struct janas_llm_model *m, uint32_t keep,
                          uint32_t drop, uint32_t n_kv)
{
    /* pictures' positions are not slid (yet): the caller reads the prompt
       again instead */
    /* nor DeepSeek-V4's compressed latents, turned at their positions */
    if (!drop || n_kv > m->n_ctx || keep + drop > n_kv || m->hd_max > 512 ||
        m->cur->n_media || m->a->ds4 || m->a->ink)
        return -1;
    /* a card with memory of its own holds the newest rows: back here
       first, and moved here; the card gets them again before its next
       pass (the card's copy stayed unshifted, and attended the dropped
       text at the kept positions: review of 15 Dec 2026) */
    if (janas_m_gtok_host(m, 1) != 0)
        return -1;
    /* qwen4exp: its n-gram history first (the one part that can refuse) */
    if (m->hc_n && janas_m_hc_shift(m, keep, drop, n_kv) != 0)
        return -1;
    uint32_t move = n_kv - keep - drop, slots = m->n_attn + (m->mtp ? 1u : 0u);
    /* a ring: the window after the shift must be rows it still has - the
       positions moved (from lo on), or kept ones not yet written over. A
       long kept start and a long drop left the dropped text in rows the
       next token read as kept positions (review of 15 Dec 2026): refused,
       the caller reads the prompt again */
    uint32_t new_lo = 0;
    for (uint32_t sl = 0; sl < slots; sl++) {
        if (!m->kv_ring[sl])
            continue;
        uint32_t cap = m->kv_cap[sl], lo = keep + drop;
        if (n_kv > cap && n_kv - cap > lo)
            lo = n_kv - cap;
        uint32_t nn = n_kv - drop, need = nn > m->window ? nn - m->window : 0,
                 first = lo - drop;
        if (need < first && (first > keep || need + cap < n_kv))
            return -1;
        uint32_t v = need < first ? need : first;
        if (v > new_lo)
            new_lo = v;
    }
    float cs[256], sn[256];
    uint8_t *ring_tmp = NULL;
    for (uint32_t sl = 0; sl < slots; sl++) {
        uint32_t hd = m->kv_hd[sl], cap = m->kv_cap[sl];
        int swa = m->kv_swa[sl];
        /* Nemotron-H's attention has no RoPE (its n_rot is the buffers'):
           the keys move, nothing to turn back */
        /* nor Muse-Glimmer's full layers */
        uint32_t n_rot = m->a->nh || (m->a->swa_same && !m->a->swa_rot && !swa)
                             ? 0
                         : swa ? m->n_rot_swa
                               : m->n_rot;
        uint32_t half = n_rot / 2;
        float base = swa ? m->rope_base_swa : m->rope_base;
        const float *ff = swa && m->a->yarn != 2 ? NULL : m->rope_freqs;
        for (uint32_t i = 0; i < half; i++) {
            float theta =
                (float)drop * janas_powf(base, -2.0f * (float)i / (float)n_rot);
            if (ff)
                theta /= ff[i];
            janas_sincosf(theta, &sn[i], &cs[i]);
        }
        size_t row = janas_kv_row_bytes(m->kt, hd),
               vrow = janas_kv_row_bytes(m->vt, hd);
        for (uint32_t h = 0; h < m->kv_heads[sl]; h++) {
            uint8_t *k =
                (uint8_t *)m->cur->kcache + m->kv_off[sl] + h * cap * row;
            uint8_t *v =
                (uint8_t *)m->cur->vcache + m->vv_off[sl] + h * cap * vrow;
            float *kz = m->cur->kscale + m->ks_off[sl] + (size_t)h * cap;
            float *vz = m->cur->vscale + m->ks_off[sl] + (size_t)h * cap;
            if (!m->kv_ring[sl]) {
                if (move) {
                    memmove(k + keep * row, k + (keep + drop) * row,
                            move * row);
                    memmove(v + keep * vrow, v + (keep + drop) * vrow,
                            move * vrow);
                    memmove(kz + keep, kz + keep + drop, move * sizeof(float));
                    memmove(vz + keep, vz + keep + drop, move * sizeof(float));
                }
                for (uint32_t p = keep; p < keep + move && half; p++)
                    unrotate_row(k + p * row, kz + p, hd, half, cs, sn, m->kt,
                                 m->a->rope_adj);
                continue;
            }
            /* a ring: the positions it still has, from a copy of it, each
               to its new row (they cannot land on a kept one: see the
               bound on lo) */
            if (!ring_tmp &&
                !(ring_tmp =
                      malloc((size_t)cap * (row + vrow + 2 * sizeof(float)))))
                return -1;
            uint8_t *tk = ring_tmp, *tv = tk + cap * row;
            float *tkz = (float *)(void *)(tv + cap * vrow), *tvz = tkz + cap;
            memcpy(tk, k, cap * row);
            memcpy(tv, v, cap * vrow);
            memcpy(tkz, kz, cap * sizeof(float));
            memcpy(tvz, vz, cap * sizeof(float));
            uint32_t lo = keep + drop;
            if (n_kv > cap && n_kv - cap > lo)
                lo = n_kv - cap;
            for (uint32_t p = lo; p < n_kv; p++) {
                uint32_t src = p % cap, dst = (p - drop) % cap;
                memcpy(k + dst * row, tk + src * row, row);
                memcpy(v + dst * vrow, tv + src * vrow, vrow);
                kz[dst] = tkz[src];
                vz[dst] = tvz[src];
                if (half)
                    unrotate_row(k + dst * row, kz + dst, hd, half, cs, sn,
                                 m->kt, m->a->rope_adj);
            }
        }
    }
    free(ring_tmp);
    if (m->hc_n) /* and the indexer's keys and blocks */
        janas_m_qsa_shift(m, keep, drop, n_kv);
    if (m->cur->ring_hi > keep + drop)
        m->cur->ring_hi -= drop;
    uint32_t was = m->cur->ring_lo;
    m->cur->ring_lo = was > keep + drop ? was - drop : was > keep ? keep : was;
    if (m->cur->ring_lo < new_lo)
        m->cur->ring_lo = new_lo;
    /* the recurrent state holds what it has seen, dropped tokens included -
       that is what carries the older text - but the position it stands at
       moves with everything else */
    if (m->cur->base_pos != UINT32_MAX) {
        uint32_t b = m->cur->base_pos, t = b + m->cur->log_n;
        if (b >= keep + drop) {
            m->cur->base_pos = b - drop;
            if (m->a->zaya) /* its ring's positions by their new numbers */
                janas_m_zaya_renumber(m, m->cur, b, b - drop);
        } else if (m->a->zaya) {
            /* its kept positions run into what is dropped, or past it: it
               goes on from the last of them, called by its new number */
            janas_m_zaya_stand(m, m->cur, t,
                               t >= keep + drop ? t - drop : keep);
        } else if (m->cur->log_n && t > keep) {
            /* the log runs into what is dropped (or past it): replaying
               it would count the dropped tokens and land short of the
               tip, so the state goes on from the tip, the other buffer */
            m->cur->base = 1 - m->cur->base;
            m->cur->base_pos = t >= keep + drop ? t - drop : keep;
            m->cur->log_n = 0;
        } else if (b > keep)
            m->cur->base_pos = keep;
    }
    return 0;
}

static int forward(struct janas_llm_model *m, const int32_t *tokens, uint32_t n,
                   uint32_t pos0, float *logits, int all_logits);

/*
 * Reading ahead where it pays: it costs a router and the reads' submission
 * on every token (~4 ms on Qwen3-Next-80B), and gains only where the cache
 * misses many experts. Measured on 30 Sep 2026 (that model, every bit): -3%
 * at ~12 misses a token, even at ~40, +4.5% at ~77, +5-7.5% at ~145. So on
 * above PF_ON experts a token the cache would have missed (its misses and
 * those the reads ahead spared it), off below PF_OFF, as it was between
 * them; off, it costs nothing.
 */
#define PF_WINDOW 32
#define PF_ON 60
#define PF_OFF 40

/*
 * Reading ahead in prefill blocks (unless JANAS_PREFETCH_PREFILL=0 or 2):
 * on after a block whose layers would have missed more than PFB_ON experts
 * each, as a rule (the misses and those the reads ahead spared); only for
 * blocks of PFB_MIN_N tokens or more, the passes that verify drafts being
 * decoding. It costs layer l + 1's router once more on every token (1.1
 * ms a token on Qwen3-Next-80B) and spares half the time waited for the
 * disk where the cache is small for the model (6 Oct 2026).
 */
#define PFB_MIN_N 32
#define PFB_ON 32

static void prefetch_block_decide(struct janas_llm_model *m,
                                  const struct janas_expert_cache_stats *a,
                                  const struct janas_expert_cache_stats *b)
{
    uint64_t would =
        (b->misses - a->misses) + (b->prefetch_used - a->prefetch_used);
    m->pfb_on = would > (uint64_t)PFB_ON * m->n_layer;
}

static void prefetch_decide(struct janas_llm_model *m,
                            const struct janas_expert_cache_stats *a,
                            const struct janas_expert_cache_stats *b)
{
    m->pf_would +=
        (b->misses - a->misses) + (b->prefetch_used - a->prefetch_used);
    if (++m->pf_tokens < PF_WINDOW)
        return;
    uint64_t per = m->pf_would / m->pf_tokens;
    if (!m->pf_on && per > PF_ON)
        m->pf_on = 1;
    else if (m->pf_on && per < PF_OFF)
        m->pf_on = 0;
    m->pf_tokens = 0;
    m->pf_would = 0;
}

/*
 * A prompt's blocks read with the GPU's whole pass or without it (the
 * CPU's attention, the products where they go), whichever this machine
 * reads faster at this position: the attention's cost grows with the
 * position, and on the GPU it may grow faster or slower than on the CPU -
 * Qwen3-4B on the development laptop's Arc read 4,096 tokens at 72.6
 * tokens/s with it and 95.9 without, 16,384 at 31.8 and 55.6 (26 Oct
 * 2026), where a card with fast memory of its own may well win. So every
 * LP_BLOCKS of the engine's blocks of positions one block each way,
 * measured in turn (the first of a band alternating: a later block costs
 * more), and the faster for the rest of the band - no threshold, only how
 * often to look again, at most one slower block in LP_BLOCKS.
 * JANAS_GPU_LONG=0: the whole pass always, as before.
 */
#define LP_BLOCKS 8

static int long_prompt_on(const struct janas_llm_model *m, uint32_t n,
                          uint32_t pos0)
{
    static int off = -1;
    if (off < 0) {
        const char *e = getenv("JANAS_GPU_LONG");
        off = e && atoi(e) <= 0;
    }
    (void)pos0;
    /* the whole pass asked for (JANAS_GPU_TOKEN=1): as asked */
    return !off && n >= JANAS_GPU_FAST_N && m->gtok_state == 1 &&
           janas_llm_model_gpu_prompts(m) && !janas_m_gpu_token_asked();
}

/* this block's way: lp_cpu set for the one without the whole pass */
static void long_prompt_begin(struct janas_llm_model *m, uint32_t pos0)
{
    uint32_t band = pos0 / (LP_BLOCKS * m->blk);
    if (band != m->lp.band || m->lp.state == 0) {
        if (band != m->lp.band)
            m->lp.first = (int)(band & 1u);
        m->lp.band = band;
        m->lp.state = 0;
    }
    if (m->lp.state < 2) /* the first way, then the other */
        m->lp_cpu = m->lp.state == 0 ? m->lp.first : !m->lp.first;
    else
        m->lp_cpu = m->lp.cpu < m->lp.gpu;
}

static void long_prompt_end(struct janas_llm_model *m, double sec_per_token,
                            int on_gpu)
{
    int cpu = m->lp_cpu;
    m->lp_cpu = 0;
    if (m->lp.state >= 2 || sec_per_token <= 0 || on_gpu == cpu)
        return; /* chosen already; or not the way meant (none measured) */
    *(cpu ? &m->lp.cpu : &m->lp.gpu) = sec_per_token;
    if (++m->lp.state == 2 && getenv("JANAS_GPU_VERBOSE"))
        fprintf(stderr,
                "janas: a prompt from position %u: %.2f ms a token with the "
                "GPU's whole pass, %.2f without; %s\n",
                m->lp.band * LP_BLOCKS * m->blk, m->lp.gpu * 1e3,
                m->lp.cpu * 1e3, m->lp.cpu < m->lp.gpu ? "without" : "with it");
}

/* A pass wrote the rings' rows of pos0 .. pos0 + n: ring_hi is the highest
   position written over them since a pass from 0, the rows a rewind may
   find taken (janas_llm_model_rewind_ok). Set to the pass's end alone, a
   reply of 1024 tokens followed by a conversation rewound to the 674 they
   shared left Gemma 4 E2B reading its sliding layers' rows of other
   positions: empty replies and <pad>s, MATH 1.4% where it makes 44.3%
   (10 Nov 2026) */
/* A recurrent sequence's state for a pass from pos0: 0 when it can go on
   from there - from the start, from the tip (where the last call ended),
   or replaying the last call's tokens kept on the base - else -1 */
static int rec_check(const struct janas_seq *s, uint32_t pos0)
{
    return pos0 == 0 || (s->base_pos != UINT32_MAX && pos0 >= s->base_pos &&
                         pos0 <= s->base_pos + s->log_n)
               ? 0
               : -1;
}

static void rec_begin(struct janas_llm_model *m, struct janas_seq *s,
                      uint32_t pos0)
{
    if (pos0 == 0) {
        s->src = 0;
        s->replay = 0;
        memset(s->ssm_buf, 0, (size_t)m->n_rec * m->ssm_per * sizeof(uint16_t));
        memset(s->conv_buf, 0,
               (size_t)m->n_rec * m->conv_ch * (m->d_conv - 1) * sizeof(float));
    } else if (pos0 == s->base_pos + s->log_n && s->log_n > 0) {
        s->src = 1 - s->base; /* from the tip */
        s->replay = 0;
    } else {
        s->src = s->base; /* replay the accepted tokens on the base */
        s->replay = pos0 - s->base_pos;
    }
    s->base_pos = UINT32_MAX; /* invalid until this pass completes */
}

/* After the pass: a call short enough is logged, and can be taken back; a
   longer one is not, and the state stands at its end, in the buffer the
   call wrote, with nothing before it to replay */
static void rec_end(struct janas_seq *s, uint32_t pos0, uint32_t n)
{
    if (n <= JANAS_LLM_MAX_BLOCK) {
        s->base = s->src;
        s->base_pos = pos0;
        s->log_n = n;
    } else {
        s->base = 1 - s->src;
        s->base_pos = pos0 + n;
        s->log_n = 0;
    }
}

static void ring_written(struct janas_llm_model *m, uint32_t pos0, uint32_t n)
{
    for (uint32_t i = 0; i < m->n_parts; i++) {
        struct janas_seq *s = m->parts[i].seq;
        pos0 = m->parts[i].pos0;
        n = m->parts[i].n;
        if (pos0 == 0 || pos0 + n > s->ring_hi)
            s->ring_hi = pos0 + n;
        if (pos0 == 0)
            s->ring_lo = 0;
    }
}

/*
 * Whether a pass the tuner measures ran while other programs held the
 * cores: the time its threads waited, ready to run, for a processor,
 * summed over them, is more than BUSY_SHARE of the pass's time (wait0:
 * janas_run_wait_seconds before it, wall its time). Summed, not averaged:
 * the threads meet at the end of every product, so one thread kept
 * waiting holds up all of them. On a free machine they wait for next to
 * nothing - each is pinned to a processor of its own. On the development
 * laptop with other work running (load 11 on 22 processors, 9 Dec 2026)
 * Qwen3.5-2B's single tokens took 23 ms on 6 threads, waiting 6-28% of a
 * pass, and 54-75 ms on 20, waiting 70-170%: the efficiency cores were the
 * ones taken. A calibration on a busy machine saved a single token at 9.4
 * times its cost (issue #84). JANAS_TUNE_TRACE=2: the share of every pass
 * watched, on stderr.
 */
#define BUSY_SHARE 0.20

static int busy_pass(const struct janas_llm_model *m, int cls, int cand,
                     double wait0, double wall)
{
    double w = janas_run_wait_seconds();
    if (w < 0 || wall <= 0)
        return 0;
    double share = (w - wait0) / wall;
    static int trace = -1;
    if (trace < 0)
        trace =
            getenv("JANAS_TUNE_TRACE") ? atoi(getenv("JANAS_TUNE_TRACE")) : 0;
    if (trace >= 2)
        fprintf(
            stderr, "tune class %d: %d threads%s waited %.0f%% of %.2f ms\n",
            cls, m->tuner.cand[cand].threads,
            janas_tune_devices(&m->tuner.cand[cand]), 100 * share, 1e3 * wall);
    return share > BUSY_SHARE;
}

int janas_llm_model_forward(struct janas_llm_model *m, const int32_t *tokens,
                            uint32_t n, uint32_t pos0, float *logits,
                            int all_logits)
{
    m->fwd_pos0 = pos0; /* for the observers (observe.h) */
    int lp = long_prompt_on(m, n, pos0);
    uint64_t runs0 = m->gtok_runs[2];
    if (lp)
        long_prompt_begin(m, pos0);
    /* each pass measured for the tuner: the configuration never changes
       the results */
    /* the rows the pass carries: with a ZAYA's mask rows, a pass of that
       many - its threads and its measure those of such a pass, not of the
       tokens it was asked */
    uint32_t rows =
        n + (m->zdr && logits
                 ? janas_m_zaya_canvas_rows(m, n, pos0, all_logits, NULL)
                 : 0);
    int cls = janas_tune_class(rows), cand = janas_tuner_pick(&m->tuner, cls);
    m->cal_last_cand = cand;
    janas_m_apply_candidate(m, cand, rows);
    /* a token, and a pass of a few (a reply's drafts verified), measured
       without the time spent waiting for experts read from disk: it
       depends on the cache, not on the configuration, and the draft
       planner compares the two - a verification timed with its waits
       against a token timed without looked twice as dear where the cache
       is small, and the planner all but stopped drafting (issue #84:
       Qwen3.6-35B-A3B with an expert cache of 4 GiB, 8 verifications in
       128 tokens instead of 50, 11.4 tokens/s instead of 13.9), while the
       tuner chose the threads of those passes on the disk's noise. Not a
       block: there the side chosen - a card's whole pass or the CPU's - is
       what reads, and how much (gpu_token_moe.c); without its wait the
       whole pass was timed at 0.9 ms a token where it took 3.7, and kept
       a prompt at 245-269 tokens/s on an RTX 5060 Ti that the CPU alone
       read at 385-400 (issue #50, 16 Nov 2026) */
    struct janas_expert_cache_stats c0, c1;
    janas_expert_cache_stats(m->cache, &c0);
    /* while the tuner measures this kind of pass, whether other programs
       held the cores: how long the process's threads waited, ready, for a
       processor (busy_pass) */
    double w0 =
        janas_tuner_measuring(&m->tuner, cls) ? janas_run_wait_seconds() : -1;
    double k0 = janas_llm_model_npu_compile_seconds(m), t0 = now();
    m->one_part = (struct janas_llm_part){
        .seq = m->cur, .tokens = tokens, .n = n, .pos0 = pos0};
    m->parts = &m->one_part;
    m->n_parts = 1;
    m->part_row0[0] = 0;
    m->part_row0[1] = n;
    int r = forward(m, tokens, n, pos0, logits, all_logits);
    m->n_parts = 0;
    double dt = now() - t0;
    int busy = w0 >= 0 && busy_pass(m, cls, cand, w0, dt);
    janas_m_npu_pass_end(m);
    janas_expert_cache_stats(m->cache, &c1);
    if (cls != 2)
        dt -= c1.wait_seconds - c0.wait_seconds;
    /* nor the NPU's first compilation of a matrix: once a session */
    dt -= janas_llm_model_npu_compile_seconds(m) - k0;
    m->last_pass_s = dt > 0 && !m->tuner.trying ? dt : 0;
    /* while the cache is still filling in the background, passes are not
       representative: neither the tuner nor the draft planner may learn
       from them, or a slow start decides the whole session */
    if (lp)
        long_prompt_end(m, r == 0 && dt > 0 ? dt / n : 0,
                        m->gtok_runs[2] > runs0);
    if (r == 0 && dt > 0 && !janas_llm_model_settling(m) &&
        !(busy && janas_tuner_busy(&m->tuner, cls, cand)))
        janas_tuner_record_block(&m->tuner, cls, cand, dt / rows, pos0, rows);
    if (r == 0 && n == 1 && m->pf_mode == 1)
        prefetch_decide(m, &c0, &c1);
    if (r == 0 && n >= PFB_MIN_N && m->pfb_mode == 1)
        prefetch_block_decide(m, &c0, &c1);
    janas_m_arena_to_gpu(m);
    return r;
}

double janas_llm_model_pass_seconds(const struct janas_llm_model *m)
{
    return m->last_pass_s;
}

static int forward_output(struct janas_llm_model *m, uint32_t n, uint32_t pos0,
                          float *logits, int all_logits, int fin);

/* Layer l of the plain loop on the block in m->x (n tokens from pos0),
   prefetch: the next layer's experts read ahead for the block (not where
   the next layer runs other blocks first: janas_llm_model_forward_group).
   0, -1 failed, 1 an observer stopped the forward. */
static int std_layer(struct janas_llm_model *m, uint32_t l, uint32_t n,
                     uint32_t pos0, int prefetch)
{
    uint32_t dm = m->d_model;
    m->ana_layer = l; /* the Ana-Net probe's row */
    const struct layer *ly = &m->layers[l];
    if (m->eg) /* an EAGLE-3 head reads some layers' inputs */
        janas_m_eagle_keep(m, l, n);
    if (m->dfl) /* and so does a DFlash-2 drafter */
        janas_m_dflash_keep(m, l, n);
    janas_m_norm_quant(m, f32(m, ly->attn_norm), 0, n);
    if (m->npu) /* the NPU's calibration (JANAS_NPU_A8=1) */
        janas_m_npu_calib(m, 3, l, m->xn, n, dm, dm);
    trace_row(m, "attn_norm", m->xn + (size_t)(n - 1) * dm, dm);
    if (ly->rec)
        janas_m_rec_layer(m, ly, n);
    else
        janas_m_attn_layer(m, ly, n, pos0);
    /* the early predictor: layer l + 1's router on the state before
       layer l's experts (its norm and router buffers are made again
       just below) */
    if (m->pred_fn && m->pred_early && l + 1 < m->n_layer &&
        janas_m_route_predict(m, l + 1, n) != 0)
        return -1;
    if (m->pf_on && n == 1 && l + 1 < m->n_layer)
        janas_m_prefetch(m, l);
    else if (m->pfb_on && n >= PFB_MIN_N && l + 1 < m->n_layer && prefetch)
        janas_m_prefetch_block(m, l, n);
    janas_m_norm_quant(m, f32(m, ly->ffn_norm), 0, n);
    if (m->npu)
        janas_m_npu_calib(m, 1, l, m->xn, n, dm, dm);
    trace_row(m, "post_norm", m->xn + (size_t)(n - 1) * dm, dm);
    if (ly->post_ffn) {
        /* the FFN's output normalized before the residual: summed
           into a zeroed x, the residual aside */
        memcpy(m->xres, m->x, (size_t)n * dm * sizeof(float));
        memset(m->x, 0, (size_t)n * dm * sizeof(float));
    }
    if (m->n_obs) /* the observers (observe.h) */
        janas_m_obs_ffn_input(m, l, m->xn, n, dm);
    if (ly->pre_norm2) {
        /* Gemma 4's mixture: the dense branch on xn / xq as normed
           above, then the experts' branch */
        size_t bytes = (size_t)n * dm * sizeof(float);
        if (janas_m_moe_block(m, ly, m->cache, &m->j.layers[l], l, n,
                              MOE_SHARED) != 0)
            return -1;
        run_tok(m, ly, n, branch1_worker);
        trace_row(m, "ffn_mlp", m->xbr + (size_t)(n - 1) * dm, dm);
        run_tok(m, ly, n, prep2_worker);
        memset(m->x, 0, bytes);
        if (janas_m_moe_block(m, ly, m->cache, &m->j.layers[l], l, n,
                              MOE_ROUTED) != 0)
            return -1;
        run_tok(m, ly, n, branch2_worker);
        trace_row(m, "ffn_moe_comb", m->x + (size_t)(n - 1) * dm, dm);
    } else if (janas_m_moe_block(m, ly, m->cache, &m->j.layers[l], l, n,
                                 ly->dense ? MOE_SHARED : MOE_ALL) != 0) {
        return -1;
    }
    if (ly->post_ffn) {
        struct tok_job st = {
            .m = m, .ly = ly, .w = f32(m, ly->post_ffn), .n = n};
        if (n < 2)
            sandwich_worker(&st, 0, 1);
        else
            janas_pool_run(m->compute, sandwich_worker, &st);
    }
    if (m->ple_dim)
        janas_m_ple_layer(m, ly, l, n);
    if (m->pred_fn && !m->pred_early && l + 1 < m->n_layer &&
        janas_m_route_predict(m, l + 1, n) != 0)
        return -1;
    if (m->trace) {
        /* JANAS_TRACE=1: the state after each layer, last token of the
           block, to compare with another implementation */
        const float *v = m->x + (size_t)(n - 1) * dm;
        double nn = 0;
        for (uint32_t i = 0; i < dm; i++)
            nn += (double)v[i] * v[i];
        fprintf(stderr, "l_out-%-3u norm %10.4f  %9.4f %9.4f %9.4f %9.4f\n", l,
                sqrt(nn), v[0], v[1], v[2], v[3]);
    }
    if (m->n_obs && janas_m_obs_layer_out(m, l, m->x, n, dm))
        return 1; /* an observer stops the forward here */
    /* a loop's last layer, with another loop to come */
    if (m->loop_norm && (l + 1) % m->loop_layers == 0 && l + 1 < m->n_layer)
        janas_m_loop_norm(m, n);
    return 0;
}

static int forward(struct janas_llm_model *m, const int32_t *tokens, uint32_t n,
                   uint32_t pos0, float *logits, int all_logits)
{
    /* several pieces: each checked against its own context already */
    if (n < 1 || n > m->blk || (m->n_parts == 1 && pos0 + n > m->n_ctx))
        return -1;
    for (uint32_t j = 0; j < n; j++)
        if (tokens[j] < 0 || (uint32_t)tokens[j] >= m->n_vocab)
            return -1;
    uint32_t dm = m->d_model;
    for (uint32_t j = 0; j < n; j++) {
        /* a picture's token: its embedding from the encoder */
        const float *pic = janas_m_on_cur(m) && m->cur->n_media
                               ? janas_m_media_row(m, pos0 + j)
                               : NULL;
        if (pic)
            embed_picture(m, pic, m->x + (size_t)j * dm);
        else
            embed(m, tokens[j], m->x + (size_t)j * dm);
    }
    /* ZAYA's drafts: rows of its mask token after the pass's own, anchored
       on its first token (model_zaya_draft.c) */
    uint32_t mask_tok = 0,
             n_mask =
                 m->a->zaya && logits
                     ? janas_m_zaya_canvas(m, n, pos0, all_logits, &mask_tok)
                     : 0;
    for (uint32_t c = 0; c < n_mask; c++)
        embed(m, (int32_t)mask_tok, m->x + (size_t)(n + c) * dm);
    if (m->trace >= 2) {
        fprintf(stderr, "tokens:");
        for (uint32_t j = 0; j < n; j++)
            fprintf(stderr, " %d", tokens[j]);
        fprintf(stderr, "\n");
        trace_row(m, "embed", m->x + (size_t)(n - 1) * dm, dm);
    }
    /* what can fail before the state is touched: a failure leaves it as
       it was */
    if (m->ple_dim && janas_m_ple_inputs(m, tokens, n, pos0) != 0)
        return -1;
    /* from the start: nothing of the GPU's copy of the state matters, the
       host's (the recurrent states zeroed below) is the one */
    if (m->gtok_dev && pos0 == 0 && m->cur == &m->seq0)
        m->gtok_where = JANAS_GT_HOST;
    if (m->a->rec) {
        /* every piece's state checked before any is touched */
        for (uint32_t i = 0; i < m->n_parts; i++)
            if (rec_check(m->parts[i].seq, m->parts[i].pos0) != 0)
                return -1; /* before the last call: that state is gone */
        for (uint32_t i = 0; i < m->n_parts; i++)
            rec_begin(m, m->parts[i].seq, m->parts[i].pos0);
    }
    if (m->a->zaya) { /* what its convolutions read of the positions before */
        for (uint32_t i = 0; i < m->n_parts; i++)
            if (janas_m_zaya_check(m->parts[i].seq, m->parts[i].pos0) != 0)
                return -1; /* before the last call: not kept */
        for (uint32_t i = 0; i < m->n_parts; i++)
            if (janas_m_zaya_begin(m, m->parts[i].seq, m->parts[i].pos0) != 0)
                return -1;
    }
    set_rope(m, n, pos0);
    if (n_mask) /* the mask rows at the positions after the first token's */
        rope_table(m->rope_cos + (size_t)n * (m->n_rot / 2),
                   m->rope_sin + (size_t)n * (m->n_rot / 2), n_mask, pos0 + 1,
                   m->n_rot, m->rope_base, m->rope_freqs);
    /* a token (or, with JANAS_GPU_BLOCK=1, a block) on the GPU, whole,
       where it can (model_gpu.c) */
    /* not where the NPU takes this pass's products: then the block goes
       product by product, the NPU's to it, the others as before */
    m->gtok_tokens = tokens; /* qwen4exp's n-gram embeddings */
    /* not with the language correction (langfix.h), which needs the
       output norm's rows the GPU's whole pass keeps to itself */
    /* nor with ZAYA's mask rows, which the CPU's layer loop carries */
    int gpu = logits && janas_m_on_cur(m) && !janas_m_npu_takes(m, n) &&
                      !m->lfx && !n_mask
                  ? janas_m_gpu_token(m, pos0, n, all_logits, logits)
                  : -1;
    if (gpu == -2)
        return -1; /* the GPU failed after replaying on the base in place:
                      no state to go on from (base_pos stays invalid) */
    /* the CPU's pass: the state the GPU made newer back */
    if (gpu != 0 && janas_m_gtok_host(m, 1) != 0)
        return -1;
    if (gpu == 0) {
        /* Gemma 4's soft cap, as below */
        if (m->softcap > 0.0f) {
            struct tok_job sc = {
                .m = m, .n = all_logits ? n : 1, .out = logits};
            janas_pool_run(m->compute, softcap_worker, &sc);
        }
        /* its head the whole vocabulary's: the others -inf here */
        if (m->vs_n && mask_to_vocab(m, logits, all_logits ? n : 1) != 0)
            return -1;
        ring_written(m, pos0, n);
        if (m->a->rec) /* replayed and logged by the GPU: as at the end */
            rec_end(m->cur, pos0, n);
        if (m->a->zaya) /* its ring written by the GPU: as at the end */
            janas_m_zaya_end(m->cur, pos0, n);
        return 0;
    }
    /* DeepSeek-V4: its streams and attention (model_ds4.c) */
    if (m->a->ds4) {
        if (janas_m_ds4_layers(m, n, pos0) != 0)
            return -1;
        goto output;
    }
    /* Inkling-2-Mini: its looped layers (model_ink.c) */
    if (m->a->ink) {
        if (janas_m_ink_layers(m, n, pos0) != 0)
            return -1;
        goto output;
    }
    /* ZAYA: its attention and its router (model_zaya.c) */
    if (m->a->zaya) {
        if (janas_m_zaya_layers(m, n, pos0) != 0)
            return -1;
        goto output;
    }
    /* Nemotron-H: one part a layer (model_nh.c) */
    if (m->a->nh) {
        if (janas_m_nh_layers(m, n, pos0) != 0)
            return -1;
        goto output;
    }
    /* qwen4exp: its layers on the streams of the residual (model_hc.c) */
    if (m->hc_n) {
        if (janas_m_hc_layers(m, tokens, n, pos0) != 0)
            return -1;
        goto output;
    }
    /* a dense block's first layers on the NPU, graph by graph, as many as
       it holds (model_npu.c); the others here */
    /* (not with an EAGLE-3 head, which reads layers' inputs here) */
    int npu_layers = janas_m_on_cur(m) && !m->eg && !m->dfl
                         ? janas_m_npu_layers(m, n, pos0)
                         : 0;
    /* MiniCPM5's mixtures: every layer, the experts between its graphs */
    if (npu_layers <= 0 && npu_layers != -2 && m->a->npu_pair && !m->trace &&
        !m->n_obs && !m->eg && !m->dfl && janas_m_npu_cpm(m, n, pos0) == 0)
        npu_layers = (int)m->n_layer;
    if (npu_layers == -2)
        return -1; /* the NPU failed halfway: no state to go on from */
    for (uint32_t l = npu_layers > 0 ? (uint32_t)npu_layers : 0; l < m->n_layer;
         l++) {
        int r = std_layer(m, l, n, pos0, 1);
        if (r < 0)
            return -1;
        if (r > 0)
            break;
    }
    janas_m_ana_frame(m, n); /* the Ana-Net probe's picture */
output:
    return forward_output(m, n, pos0, logits, all_logits, 1);
}

/* A pass's end, the block's layers done (m->x, or qwen4exp's streams):
   the final norm, the hidden states kept for an MTP block, the logits (the
   last token's, or all_logits every token's); fin: the pass done (the
   rings and the recurrent states' logs), not where more of it follows
   (janas_llm_model_forward_group). 0, or -1. */
static int forward_output(struct janas_llm_model *m, uint32_t n, uint32_t pos0,
                          float *logits, int all_logits, int fin)
{
    uint32_t dm = m->d_model;
    size_t nbd = JANAS_QKN(dm);
    if (fin)
        ring_written(m, pos0, n); /* the rings hold up to here */
    double td = now();
    uint32_t first = all_logits ? 0 : n - 1;
    /* several pieces: the last row of each, side by side at the start of
       xq once they are all normed */
    int gather = !all_logits && m->n_parts > 1;
    if (gather)
        first = 0;
    /* with an MTP block, every token's final hidden state is kept for it:
       qwen4exp's is its residual's streams before the last mix, which is
       the output norm (llama.cpp's h_nextn) */
    int keep = m->mtp || m->asst || m->dfl;
    if (m->hc_n && keep)
        memcpy(m->hid, m->hc_res, (size_t)n * m->hc_n * dm * sizeof(float));
    if (m->hc_n) {
        janas_m_hc_head(m, first, n);
        td = now(); /* the mix's time is the mixes' */
    } else
        janas_m_norm_quant(m, f32(m, m->out_norm), keep ? 0 : first, n);
    if (m->eg) /* an EAGLE-3 head's: the layers' inputs, fused */
        janas_m_eagle_fc(m, n);
    else if (m->dfl) /* a DFlash-2 drafter's the same */
        janas_m_dflash_fc(m, n);
    else if (keep && !m->hc_n && !m->a->ds4) /* DeepSeek-V4's: its streams */
        memcpy(m->hid, m->xn, (size_t)n * dm * sizeof(float));
    uint32_t n_out = n - first;
    if (gather) {
        for (uint32_t i = 0; i < m->n_parts; i++)
            memmove(m->xq + (size_t)i * nbd,
                    m->xq + (size_t)(m->part_row0[i + 1] - 1) * nbd,
                    nbd * sizeof(*m->xq));
        n_out = m->n_parts;
    }
    if (logits && m->output->type == JANAS_LAMQ_TABLE) {
        /* LookAtMyQuant's head: its buckets' products, on the floats */
        const float *h = m->xn + (size_t)first * dm;
        float *hg = NULL;
        if (gather) {
            if (!(hg = malloc((size_t)n_out * dm * sizeof(float))))
                return -1;
            for (uint32_t i = 0; i < m->n_parts; i++)
                memcpy(hg + (size_t)i * dm,
                       m->xn + (size_t)(m->part_row0[i + 1] - 1) * dm,
                       dm * sizeof(float));
            h = hg;
        }
        janas_lamq_table_head(data(m, m->output), m->compute, h, logits, n_out);
        free(hg);
    } else if (logits && m->vs_n) { /* a vocabulary of its own: its rows */
        if (head_of_vocab(m, m->xq + first * nbd, logits, n_out) != 0)
            return -1;
    } else if (logits) { /* without: the hidden states alone, an embedding */
        struct janas_matvec_task to = {.type = (int)m->output->type,
                                       .w = data(m, m->output),
                                       .x = m->xq + first * nbd,
                                       .y = logits,
                                       .rows = m->n_vocab,
                                       .cols = dm,
                                       .n_vec = n_out};
        janas_m_products(m, janas_m_gpu(m, 0), &to, 1);
    }
    if (logits && m->softcap > 0.0f && !m->vs_n) {
        struct tok_job sc = {.m = m, .n = n_out, .out = logits};
        janas_pool_run(m->compute, softcap_worker, &sc);
    }
    /* the language correction (issue #88), from the rows the head read:
       the output norm's, in xn (the last of each piece, gathered) */
    if (logits && m->lfx && !m->vs_n) {
        const float *h = m->xn + (size_t)first * dm;
        float *hg = NULL;
        if (gather && (hg = malloc((size_t)n_out * dm * sizeof(float)))) {
            for (uint32_t i = 0; i < m->n_parts; i++)
                memcpy(hg + (size_t)i * dm,
                       m->xn + (size_t)(m->part_row0[i + 1] - 1) * dm,
                       dm * sizeof(float));
            h = hg;
        }
        if (!gather || hg)
            janas_langfix_apply(m->lfx, m->compute, h, logits, n_out,
                                m->n_vocab);
        free(hg);
    }
    m->phase[JANAS_PH_OUTPUT] += now() - td;
    if (fin && m->a->rec)
        for (uint32_t i = 0; i < m->n_parts; i++)
            rec_end(m->parts[i].seq, m->parts[i].pos0, m->parts[i].n);
    if (fin && m->a->zaya)
        for (uint32_t i = 0; i < m->n_parts; i++)
            janas_m_zaya_end(m->parts[i].seq, m->parts[i].pos0, m->parts[i].n);
    return 0;
}

/*
 * A prompt layer by layer (issue #93): where the experts do not all fit
 * in memory, a prompt of many blocks read block by block asks every layer
 * for nearly all its experts once a block, and the cache, smaller than
 * them, reads them again for each block - Qwen4-35B-A3B with a cache of
 * 8 GiB read 59 GB for a prompt of 2,048 tokens in blocks of 256, 26 GB
 * in one block of 2,048, slower to compute (12 Dec 2026). Here each layer
 * runs over all the group's blocks, in order, before the next layer: its
 * experts are read about once for the group, and each block is computed
 * as it would be alone - the same operations on the same data in the same
 * order, so the same bits as block by block. On the CPU, on the NPU's
 * layers (model_npu_hc.c) and on a card's whole pass (gpu_token_moe.c),
 * one sequence, the plain layers and qwen4exp's. Qwen4-35B-A3B Q4_K_M with a
 * cache of 8 GiB, on the CPU, a prompt of 4,096 tokens: 258 GB read and
 * 68.1 tokens/s block by block, 54.4 GB and 79.6 in one group; 2,048
 * tokens: 122 GB and 72.5, 56.4 GB and 81.1 in groups of 8 (12 Dec 2026).
 * The logits the same to the bit. How long a group is: group_tokens.
 */

/* the bytes a token of a group holds besides a block's own buffers: its
   embeddings (X), qwen4exp's streams (R), the NPU's copies of both and of
   its injects, the GPU's hidden states for an MTP block */
static size_t group_token_bytes(const struct janas_llm_model *m)
{
    size_t dm = m->d_model, hd = (size_t)m->hc_n * dm;
    return 4 * (2 * dm + 2 * hd + m->hc_n);
}

#define GROUP_FLOOR 4096u /* tokens: what a group took before 20 Dec */
#define GROUP_CEIL 65536u /* tokens */

/*
 * The most tokens a group from position pos takes (0: none here). Each
 * one costs memory (group_token_bytes: qwen4exp 40 KB, Qwen3-Next 16 KB),
 * so as many as a quarter of the memory free now holds, never fewer than
 * GROUP_FLOOR (the 4,096 groups had, some hundred MB) - a long prompt's
 * experts read once for more of it: groups of 4,096 left the reads of a
 * 9,900-token prompt at 2 to 3 times one group's, where a fast card waits
 * on a slower disk (issue #93, Jeferson-Schmidt's measurements). Where a
 * card's whole pass takes the group, no more than it takes from there
 * (janas_gpu_tok_group_tokens: the room its tier leaves, its pieces),
 * or it would fall back to the CPU's loop. JANAS_PREFILL_GROUP=G: G
 * blocks, as asked (0 or 1: none).
 */
static uint32_t group_tokens(const struct janas_llm_model *m, uint32_t pos)
{
    static int asked = -2; /* -1: not asked, the default */
    if (asked == -2) {
        const char *e = getenv("JANAS_PREFILL_GROUP");
        asked = e ? (atoi(e) < 0 ? 0 : atoi(e)) : -1;
    }
    if (asked == 0 || asked == 1 || !m->cache || m->a->ds4 || m->a->ink ||
        m->a->nh || m->a->swa || m->ple_dim || m->n_obs ||
        m->pred_fn || m->lfx ||
        janas_expert_cache_holds_all(m->cache, NULL, NULL))
        return 0;
    if (asked > 1)
        return (uint32_t)asked * m->blk;
    uint64_t room = janas_mem_available() / 4 / group_token_bytes(m);
    uint64_t n = room < GROUP_FLOOR ? GROUP_FLOOR : room;
    if (n > GROUP_CEIL)
        n = GROUP_CEIL;
    if (m->gtok) {
        uint32_t g =
            janas_gpu_tok_group_tokens(m->gtok, &m->gtok_md, pos, m->blk);
        if (g >= 2 * m->blk && g < n)
            n = g;
    }
    n = n / m->blk * m->blk;
    return n < 2 * m->blk ? 0 : (uint32_t)n;
}

uint32_t janas_llm_model_group_max(const struct janas_llm_model *m,
                                   uint32_t pos)
{
    return group_tokens(m, pos);
}

/* janas_m_gpu_group's rows: the embeddings X's, their RoPE tables made */
struct gpu_rows {
    struct janas_llm_model *m;
    const float *X;
    uint32_t pos0;
};

static int gpu_rows(void *ctx, uint32_t r0, uint32_t c, const float **x)
{
    struct gpu_rows *q = ctx;
    set_rope(q->m, c, q->pos0 + r0);
    *x = q->X + (size_t)r0 * q->m->d_model;
    return 0;
}

/* The group on the GPU whole (janas_llm_model_forward_group): 0 done, the
   rings and the recurrent states' logs written and each block's MTP rows
   (cb) made; 1 the whole pass not for it (the CPU's loop); 2 the whole
   pass's, block by block; -1 failed. */
static int gpu_group(struct janas_llm_model *m, const float *X, uint32_t n,
                     uint32_t pos0, float *logits,
                     int (*cb)(void *ctx, uint32_t row0, uint32_t nb),
                     void *ctx)
{
    uint32_t dm = m->d_model, L = m->blk;
    float *H = NULL;
    if (m->mtp || m->asst) {
        if (!(H = malloc(sizeof(float) * n * dm)))
            return 1;
    }
    struct gpu_rows q = {.m = m, .X = X, .pos0 = pos0};
    int rc = janas_m_gpu_group(m, n, pos0, gpu_rows, &q, logits, H);
    if (rc != 0) {
        free(H);
        return rc > 0 ? rc : -1;
    }
    /* its head the whole vocabulary's: the others -inf here */
    if (m->vs_n && mask_to_vocab(m, logits, 1) != 0)
        rc = -1;
    if (rc == 0) {
        ring_written(m, pos0, n);
        if (m->a->rec)
            rec_end(m->cur, pos0, n);
    }
    /* each block's hidden states, then the caller's rows */
    for (uint32_t r0 = 0; rc == 0 && r0 < n; r0 += L) {
        uint32_t c = n - r0 < L ? n - r0 : L;
        if (H)
            memcpy(m->hid, H + (size_t)r0 * dm, sizeof(float) * c * dm);
        if (cb && cb(ctx, r0, c) != 0)
            rc = -1;
    }
    free(H);
    return rc;
}

/* The group's layers on the NPU (qwen4exp's, janas_m_npu_hc_group), the
   RoPE tables made for all its tokens: the streams into R. 0, -1 not
   taken, -2 failed. */
static int npu_group(struct janas_llm_model *m, const int32_t *tokens,
                     const float *X, float *R, uint32_t n, uint32_t pos0)
{
    size_t h = (size_t)n * (m->n_rot / 2);
    float *cs = malloc(sizeof(float) * h), *sn = malloc(sizeof(float) * h);
    if (!cs || !sn) {
        free(cs);
        free(sn);
        return -1;
    }
    float *scs = m->rope_cos, *ssn = m->rope_sin;
    m->rope_cos = cs, m->rope_sin = sn;
    set_rope(m, n, pos0);
    int r = janas_m_npu_hc_group(m, tokens, n, pos0, X, R);
    m->rope_cos = scs, m->rope_sin = ssn;
    free(cs);
    free(sn);
    return r;
}

int janas_llm_model_forward_group(
    struct janas_llm_model *m, const int32_t *tokens, uint32_t n, uint32_t pos0,
    float *logits, int (*cb)(void *ctx, uint32_t row0, uint32_t nb), void *ctx)
{
    uint32_t B = m->blk, dm = m->d_model;
    /* an EAGLE-3 head keeps layers' inputs of a block's rows: block by
       block */
    if (n <= B || n > group_tokens(m, pos0) || pos0 + n > m->n_ctx ||
        (m->cur && m->cur->n_media) || m->eg || m->dfl || m->a->zaya ||
        (m->a->rec && rec_check(m->cur, pos0)))
        return 1;
    for (uint32_t j = 0; j < n; j++)
        if (tokens[j] < 0 || (uint32_t)tokens[j] >= m->n_vocab)
            return -1;
    /* the configuration the tuner found best for blocks; not measured */
    int cls = janas_tune_class(B);
    janas_m_apply_candidate(m, janas_tuner_best(&m->tuner, cls), B);
    size_t hd = m->hc_n ? (size_t)m->hc_n * dm : 0;
    /* the NPU's layers: qwen4exp's as a group (model_npu_hc.c), a dense
       model's block by block */
    int npu = janas_m_npu_takes(m, B);
    if (npu && !hd)
        return 1;
    float *X = malloc(sizeof(float) * n * dm),
          *R = hd ? malloc(sizeof(float) * n * hd) : NULL;
    if (!X || (hd && !R)) {
        free(X);
        free(R);
        return 1;
    }
    m->fwd_pos0 = pos0;
    m->one_part = (struct janas_llm_part){
        .seq = m->cur, .tokens = tokens, .n = n, .pos0 = pos0};
    m->parts = &m->one_part;
    m->n_parts = 1;
    m->part_row0[0] = 0;
    m->part_row0[1] = n;
    for (uint32_t j = 0; j < n; j++)
        embed(m, tokens[j], X + (size_t)j * dm);
    if (m->gtok_dev && pos0 == 0 && m->cur == &m->seq0)
        m->gtok_where = JANAS_GT_HOST;
    /* where the group is not taken after all, the state as it was: the
       blocks' passes begin it again */
    uint32_t src = m->cur->src, replay = m->cur->replay,
             base_pos = m->cur->base_pos;
    if (m->a->rec)
        rec_begin(m, m->cur, pos0);
    float *sx = m->x, *sr = m->hc_res;
    uint32_t nb = (n + B - 1) / B;
    if (npu && janas_m_gtok_host(m, 1) != 0) { /* the GPU's newer state */
        m->n_parts = 0;
        free(X);
        free(R);
        return -1;
    }
    /* the NPU's or the GPU's whole pass where it takes the prompt: there,
       layer by layer too */
    int rc = npu ? npu_group(m, tokens, X, R, n, pos0)
                 : gpu_group(m, X, n, pos0, logits, cb, ctx);
    if (npu && rc == 0)
        goto ends; /* the layers done: each block's end */
    if (npu && rc == -1)
        rc = 2; /* not taken: block by block */
    if (rc != 1) {
        if (rc == 2)
            m->cur->src = src, m->cur->replay = replay,
            m->cur->base_pos = base_pos;
        m->n_parts = 0;
        free(X);
        free(R);
        return rc < 0 ? -1 : rc == 2 ? 1 : 0;
    }
    rc = 0;
    if (janas_m_gtok_host(m, 1) != 0) { /* a state the GPU made newer */
        m->n_parts = 0;
        free(X);
        free(R);
        return -1;
    }
    if (hd)
        for (uint32_t b = 0; b < nb; b++) {
            m->x = X + (size_t)b * B * dm;
            m->hc_res = R + (size_t)b * B * hd;
            janas_m_hc_start(m, n - b * B < B ? n - b * B : B);
        }
    for (uint32_t l = 0; l < m->n_layer && rc == 0; l++)
        for (uint32_t b = 0; b < nb && rc == 0; b++) {
            uint32_t r0 = b * B, c = n - r0 < B ? n - r0 : B;
            m->x = X + (size_t)r0 * dm;
            if (hd)
                m->hc_res = R + (size_t)r0 * hd;
            m->one_part.tokens = tokens + r0;
            m->one_part.n = c;
            m->one_part.pos0 = pos0 + r0;
            m->part_row0[1] = c;
            set_rope(m, c, pos0 + r0);
            /* a recurrent layer's later blocks go on from the state the
               block before left, nothing to replay */
            uint32_t rp = m->cur->replay;
            if (b)
                m->cur->replay = 0, m->rec_cont = 1;
            rc = hd ? janas_m_hc_layer(m, l, tokens + r0, c, pos0 + r0)
                 : std_layer(m, l, c, pos0 + r0, 0) < 0 ? -1
                                                        : 0;
            m->cur->replay = rp, m->rec_cont = 0;
        }
    /* each block's end: its hidden states (and the last one's logits),
       then the caller's (an MTP block's rows) */
ends:
    for (uint32_t b = 0; b < nb && rc == 0; b++) {
        uint32_t r0 = b * B, c = n - r0 < B ? n - r0 : B;
        m->x = X + (size_t)r0 * dm;
        if (hd)
            m->hc_res = R + (size_t)r0 * hd;
        if (forward_output(m, c, pos0 + r0, b + 1 == nb ? logits : NULL, 0,
                           0) != 0 ||
            (cb && cb(ctx, r0, c) != 0))
            rc = -1;
    }
    m->x = sx, m->hc_res = sr;
    m->one_part.tokens = tokens;
    m->one_part.n = n;
    m->one_part.pos0 = pos0;
    m->part_row0[1] = n;
    if (rc == 0) {
        ring_written(m, pos0, n);
        if (m->a->rec)
            rec_end(m->cur, pos0, n);
    }
    m->n_parts = 0;
    free(X);
    free(R);
    janas_m_arena_to_gpu(m);
    return rc;
}

int janas_llm_model_forward_parts(struct janas_llm_model *m,
                                  const struct janas_llm_part *p, uint32_t np,
                                  float *logits, int all_logits)
{
    if (!np || np > m->blk || !janas_llm_model_parts_ok(m))
        return -1;
    uint32_t n = 0;
    for (uint32_t i = 0; i < np; i++) {
        if (!p[i].seq || !p[i].n || p[i].n > m->blk - n ||
            p[i].pos0 + p[i].n > m->n_ctx || p[i].seq->n_media)
            return -1;
        for (uint32_t k = 0; k < i; k++)
            if (p[k].seq == p[i].seq)
                return -1; /* a sequence's tokens are one piece */
        m->part_row0[i] = n;
        memcpy(m->part_tok + n, p[i].tokens, p[i].n * sizeof(int32_t));
        n += p[i].n;
    }
    m->part_row0[np] = n;
    m->parts = p;
    m->n_parts = np;
    m->fwd_pos0 = p[0].pos0;
    /* the threads the tuner chose for a block of n; on the CPU alone, so
       not measured for it */
    janas_m_apply_candidate(m, janas_tuner_pick(&m->tuner, janas_tune_class(n)),
                            n);
    int gpu_off = m->gpu_off, npu_use = m->npu_use;
    m->gpu_off = 1;
    m->npu_use = 0;
    int r = forward(m, m->part_tok, n, p[0].pos0, logits, all_logits);
    m->gpu_off = gpu_off;
    m->npu_use = npu_use;
    m->n_parts = 0;
    return r;
}

uint32_t janas_llm_model_max_block(const struct janas_llm_model *m)
{
    return m->blk;
}

int janas_llm_model_has_mtp(const struct janas_llm_model *m)
{
    return m->mtp || m->asst || m->dfl || m->zdr;
}

int janas_llm_mtp_canvas(struct janas_llm_model *m, int on)
{
    return janas_m_zaya_draft_want(m, on);
}

void janas_llm_mtp_rest(struct janas_llm_model *m, uint32_t passes)
{
    janas_m_zaya_draft_rest(m, passes);
}

int janas_llm_model_is_eagle(const struct janas_llm_model *m)
{
    return m->eg != NULL;
}

int janas_llm_model_kv_mode(const struct janas_llm_model *m)
{
    return m->kv_mode;
}

int janas_llm_mtp_chain_fixed(const struct janas_llm_model *m)
{
    return m->asst != NULL;
}

uint32_t janas_llm_mtp_block_drafts(const struct janas_llm_model *m)
{
    return m->dfl   ? janas_m_dflash_drafts(m)
           : m->zdr ? janas_m_zaya_draft_count(m)
                    : 0;
}

void janas_llm_mtp_temperature(struct janas_llm_model *m, float temperature)
{
    m->draft_temp = temperature;
}

void janas_llm_mtp_seed(struct janas_llm_model *m, uint64_t seed)
{
    m->draft_seed = seed;
}

uint32_t janas_llm_mtp_proposal(const struct janas_llm_model *m, uint32_t i,
                                const int32_t **ids, const float **probs)
{
    return m->dfl   ? janas_m_dflash_proposal(m, i, ids, probs)
           : m->zdr ? janas_m_zaya_draft_proposal(m, i, ids, probs)
                    : 0;
}

int janas_llm_model_recurrent(const struct janas_llm_model *m)
{
    /* ZAYA too: its convolutions read the positions before a pass */
    return m->a->rec != JANAS_REC_NONE || m->a->zaya;
}

int janas_llm_model_has_rings(const struct janas_llm_model *m)
{
    for (uint32_t sl = 0; sl < m->n_attn; sl++)
        if (m->kv_ring[sl])
            return 1;
    return 0;
}

int janas_llm_model_rewind_ok(const struct janas_llm_model *m, uint32_t n)
{
    /* a ring keeps the window before n only while nothing past n + (its
       capacity - the window) has been written over it */
    for (uint32_t sl = 0; sl < m->n_attn; sl++)
        if (m->kv_ring[sl] &&
            (m->cur->ring_hi > n + m->kv_cap[sl] - m->window ||
             (n > m->window ? n - m->window : 0) < m->cur->ring_lo))
            return 0;
    if (m->a->ink)
        return janas_m_ink_rewind_ok(m, n);
    return !m->a->ds4 || janas_m_ds4_rewind_ok(m, n);
}

const float *janas_llm_model_hidden(const struct janas_llm_model *m)
{
    return m->hid;
}

uint32_t janas_llm_model_hidden_width(const struct janas_llm_model *m)
{
    /* qwen4exp's streams, DeepSeek-V4's four */
    return m->hc_n     ? m->hc_n * m->d_model
           : m->a->ds4 ? 4 * m->d_model
                       : m->d_model;
}

const float *janas_llm_model_normed(const struct janas_llm_model *m)
{
    return m->xn;
}

const float *janas_llm_mtp_hidden(const struct janas_llm_model *m)
{
    return m->mtp_hid;
}

#if defined(__x86_64__)
/* Sum of exp(l[i] - mx) over whole groups of 8; *done: how many summed. */
__attribute__((target("avx2,fma"))) static double
exp_sum_avx2(const float *l, uint32_t n, float mx, uint32_t *done)
{
    __m256 acc = _mm256_setzero_ps(), vm = _mm256_set1_ps(mx);
    uint32_t i = 0;
    for (; i + 8 <= n; i += 8)
        acc = _mm256_add_ps(
            acc, janas_exp8(_mm256_sub_ps(_mm256_loadu_ps(l + i), vm)));
    *done = i;
    return janas_hsum8(acc);
}
#endif

double janas_m_exp_sum(const float *l, uint32_t n, float mx)
{
    double sum = 0;
    uint32_t i = 0;
#if defined(__x86_64__)
    if (__builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma"))
        sum = exp_sum_avx2(l, n, mx, &i);
#endif
    for (; i < n; i++)
        sum += janas_exp_det(l[i] - mx);
    return sum;
}

const void *janas_llm_model_vocab_owner(const struct janas_llm_model *m)
{
    return m->vs_owner;
}

void janas_llm_model_set_vocab_owner(struct janas_llm_model *m,
                                     const void *owner)
{
    m->vs_owner = owner;
}

int janas_llm_model_set_vocab(struct janas_llm_model *m, const int32_t *ids,
                              uint32_t n)
{
    m->vs_n = m->vs_cap = 0;
    if (!n)
        return 0;
    int type = (int)m->output->type;
    if (type == JANAS_Q6_K_P || !janas_qtype_block_size(type))
        return -1;
    int panels = type == JANAS_PTQ1_P; /* rows taken out as PTQ1_0 */
    size_t row = janas_qtype_row_bytes(type, m->d_model);
    uint8_t *w = realloc(m->vs_w, (size_t)n * row);
    if (!w)
        return -1;
    m->vs_w = w;
    int32_t *v = realloc(m->vs_ids, n * sizeof(int32_t));
    if (!v)
        return -1;
    m->vs_ids = v;
    const uint8_t *src = data(m, m->output);
    uint32_t k = 0;
    for (uint32_t i = 0; i < n; i++) {
        if (ids[i] < 0 || (uint32_t)ids[i] >= m->n_vocab)
            continue;
        janas_m_head_row(src, row, panels, m->d_model, (uint32_t)ids[i],
                         m->vs_w + (size_t)k * row);
        m->vs_ids[k++] = ids[i];
    }
    m->vs_n = k;
    return 0;
}

/* The logits of n vectors through the vocabulary's rows alone, the others
   -inf (janas_llm_model_set_vocab). */
static int vocab_room(struct janas_llm_model *m, uint32_t n)
{
    if (n > m->vs_cap) {
        float *y = realloc(m->vs_y, (size_t)n * m->vs_n * sizeof(float));
        if (!y)
            return -1;
        m->vs_y = y;
        m->vs_cap = n;
    }
    return 0;
}

/* The vocabulary's logits of n rows into vs_y, then every row -inf but
   for them. */
static void scatter_vocab(struct janas_llm_model *m, float *logits, uint32_t n)
{
    for (uint32_t j = 0; j < n; j++) {
        float *l = logits + (size_t)j * m->n_vocab;
        for (uint32_t i = 0; i < m->n_vocab; i++)
            l[i] = -INFINITY;
        for (uint32_t i = 0; i < m->vs_n; i++)
            l[m->vs_ids[i]] = m->vs_y[(size_t)j * m->vs_n + i];
    }
}

/* Logits of the whole head (the GPU's whole pass) cut to the vocabulary. */
static int mask_to_vocab(struct janas_llm_model *m, float *logits, uint32_t n)
{
    if (vocab_room(m, n) != 0)
        return -1;
    for (uint32_t j = 0; j < n; j++)
        for (uint32_t i = 0; i < m->vs_n; i++)
            m->vs_y[(size_t)j * m->vs_n + i] =
                logits[(size_t)j * m->n_vocab + m->vs_ids[i]];
    scatter_vocab(m, logits, n);
    return 0;
}

static int head_of_vocab(struct janas_llm_model *m,
                         const struct janas_block_q8k *x, float *logits,
                         uint32_t n)
{
    if (vocab_room(m, n) != 0)
        return -1;
    struct janas_matvec_task t = {.type = m->output->type == JANAS_PTQ1_P
                                              ? JANAS_PTQ1_0
                                              : (int)m->output->type,
                                  .w = m->vs_w,
                                  .x = x,
                                  .y = m->vs_y,
                                  .rows = m->vs_n,
                                  .cols = m->d_model,
                                  .n_vec = n};
    /* on the CPU: the GPU and the NPU know the model's weights, not these */
    janas_matvec_q4k_group(m->compute, &t, 1);
    if (m->softcap > 0.0f) /* as softcap_worker, on the rows computed */
        for (size_t i = 0; i < (size_t)n * m->vs_n; i++)
            m->vs_y[i] = m->softcap *
                         janas_tanhf(m->vs_y[i] * m->logit_scale / m->softcap);
    scatter_vocab(m, logits, n);
    return 0;
}

void janas_llm_mtp_note_tokens(struct janas_llm_model *m, const int32_t *tokens,
                               uint32_t n)
{
    if (m->zdr) /* a ZAYA's draft heads: their rows of these tokens */
        janas_m_zaya_draft_note(m, tokens, n);
    if (!m->dh_w)
        return;
    for (uint32_t j = 0; j < n; j++) {
        int32_t t = tokens[j];
        if (t < 0 || (uint32_t)t >= m->n_vocab || m->dh_in[t] ||
            m->dh_n == m->dh_cap)
            continue;
        janas_m_head_row(m->dh_src, m->dh_row, m->dh_panels, m->d_model,
                         (uint32_t)t, m->dh_w + (size_t)m->dh_n * m->dh_row);
        m->dh_ids[m->dh_n++] = t;
        m->dh_in[t] = 1;
    }
}

int janas_llm_mtp_draft(struct janas_llm_model *m, const int32_t *tokens,
                        const float *hidden, uint32_t n, uint32_t pos0,
                        int32_t *token, float *conf)
{
    if (m->zdr) /* a ZAYA's own drafts, from the mask rows of its last pass */
        return janas_m_zaya_draft(m, tokens, hidden, n, pos0, token, conf);
    if (m->dfl) { /* a DFlash-2 drafter: a block of drafts in one pass */
        if (n < 1 || n > m->blk)
            return -1;
        /* the threads of a pass of the block's size, which is its work */
        /* (its block's threads are its own choice: model_dflash.c) */
        return janas_m_dflash_draft(m, tokens, hidden, n, pos0, token, conf);
    }
    if (m->asst) { /* Gemma 4's assistant: the last row alone */
        uint32_t dm = m->d_model;
        if (n < 1 || n > m->blk)
            return -1;
        return janas_m_assist_draft(
            m, tokens[n - 1], hidden + (size_t)(n - 1) * dm, pos0 + n - 1,
            m->mtp_hid + (size_t)(n - 1) * dm, token, conf);
    }
    if (m->eg) { /* an EAGLE-3 head: its own draft vocabulary */
        if (n < 1 || n > m->blk || pos0 + n > m->n_ctx)
            return -1;
        for (uint32_t j = 0; j < n; j++)
            if (tokens[j] < 0 || (uint32_t)tokens[j] >= m->n_vocab)
                return -1;
        janas_m_apply_candidate(
            m, janas_tuner_best(&m->tuner, janas_tune_class(n)), n);
        return janas_m_eagle_draft(m, tokens, hidden, n, pos0, token, conf);
    }
    if (janas_llm_mtp_forward(m, tokens, hidden, n, pos0, NULL, 0) != 0)
        return -1;
    janas_m_apply_candidate(m, janas_tuner_best(&m->tuner, 0),
                            1); /* one-row head */
    double td = now();
    size_t nbd = JANAS_QKN(m->d_model);
    struct janas_matvec_task t = {.type = m->dh_panels == 2 ? JANAS_Q8_0
                                          : m->dh_panels    ? JANAS_PTQ1_0
                                                         : (int)m->output->type,
                                  .w = m->dh_w,
                                  .x = m->xq + (n - 1) * nbd,
                                  .y = m->dh_logits,
                                  .rows = m->dh_n,
                                  .cols = m->d_model};
    janas_m_products(m, janas_m_gpu(m, 0), &t, 1);
    /* the best row and its softmax probability within the head */
    float *l = m->dh_logits, mx = l[0];
    uint32_t best = 0;
    for (uint32_t i = 1; i < m->dh_n; i++)
        if (l[i] > mx) {
            mx = l[i];
            best = i;
        }
    double sum = 0;
    uint32_t i = 0;
#if defined(__x86_64__)
    if (m->avx2)
        sum = exp_sum_avx2(l, m->dh_n, mx, &i);
#endif
    for (; i < m->dh_n; i++)
        sum += janas_exp_det(l[i] - mx);
    *token = m->dh_ids[best];
    *conf = (float)(1.0 / sum);
    m->phase[JANAS_PH_OUTPUT] += now() - td;
    return 0;
}

int janas_llm_mtp_forward(struct janas_llm_model *m, const int32_t *tokens,
                          const float *hidden, uint32_t n, uint32_t pos0,
                          float *logits, int all_logits)
{
    if (m->asst || m->zdr) /* no keys and values of its own: nothing to fill */
        return logits || n < 1 || n > m->blk ? -1 : 0;
    if (m->dfl) { /* its caches' rows of these positions */
        if (logits || n < 1 || n > m->blk)
            return -1;
        janas_m_apply_candidate(
            m, janas_tuner_best(&m->tuner, janas_tune_class(n)), n);
        return janas_m_dflash_forward(m, hidden, n, pos0);
    }
    if (!m->mtp || n < 1 || n > m->blk || pos0 + n > m->n_ctx)
        return -1;
    for (uint32_t j = 0; j < n; j++)
        if (tokens[j] < 0 || (uint32_t)tokens[j] >= m->n_vocab)
            return -1;
    janas_m_apply_candidate(m, janas_tuner_best(&m->tuner, janas_tune_class(n)),
                            n);
    if (m->eg)
        return janas_m_eagle_forward(m, tokens, hidden, n, pos0, logits,
                                     all_logits);
    uint32_t dm = m->d_model;
    size_t nbd = dm / JANAS_QK, nbc = 2 * dm / JANAS_QK;
    const struct layer *ly = &m->mtp_layer;
    double ta = now();
    if (m->hc_n || m->a->ds4) { /* on the residual's streams */
        uint32_t first = all_logits ? 0 : n - 1;
        for (uint32_t j = 0; j < n; j++)
            embed(m, tokens[j], m->x + (size_t)j * dm);
        if (m->a->ds4) {
            if (janas_m_ds4_mtp(m, hidden, n, pos0, first) != 0)
                return -1;
        } else {
            set_rope(m, n, pos0);
            if (janas_m_hc_mtp(m, hidden, n, pos0, first) != 0)
                return -1;
        }
        m->phase[JANAS_PH_QKV] += now() - ta;
        if (!logits)
            return 0;
        double tl = now();
        if (m->output->type == JANAS_LAMQ_TABLE) { /* lamq.h, on the floats */
            janas_lamq_table_head(data(m, m->output), m->compute,
                                  m->xn + (size_t)first * dm, logits,
                                  n - first);
            m->phase[JANAS_PH_OUTPUT] += now() - tl;
            return 0;
        }
        struct janas_matvec_task to = {.type = (int)m->output->type,
                                       .w = data(m, m->output),
                                       .x = m->xq + first * nbd,
                                       .y = logits,
                                       .rows = m->n_vocab,
                                       .cols = dm,
                                       .n_vec = n - first};
        janas_m_products(m, janas_m_gpu(m, 0), &to, 1);
        m->phase[JANAS_PH_OUTPUT] += now() - tl;
        return 0;
    }
    /*
     * [norm(embedding); norm(hidden)], projected back to d_model. Settled on
     * data (tests/mtp_eval.c, 398 positions of C source): this order, with
     * the hidden state after the main model's final norm, matches the main
     * model's next choice 88.9% of the times; the state before the norm
     * 86.4%; the other order 0%.
     */
    for (uint32_t j = 0; j < n; j++) {
        float *c = m->cat + (size_t)j * 2 * dm;
        embed(m, tokens[j], m->x + (size_t)j * dm);
        rms_norm(c, m->x + (size_t)j * dm, f32(m, m->enorm), dm, m->eps);
        rms_norm(c + dm, hidden + (size_t)j * dm, f32(m, m->hnorm), dm, m->eps);
        janas_q8k_quantize(c, m->catq + j * nbc, 2 * dm);
    }
    struct janas_matvec_task tp = {.type = (int)m->eh_proj->type,
                                   .w = data(m, m->eh_proj),
                                   .x = m->catq,
                                   .y = m->x,
                                   .rows = dm,
                                   .cols = 2 * dm,
                                   .n_vec = n};
    janas_m_products(m, janas_m_gpu(m, 0), &tp, 1);
    m->phase[JANAS_PH_QKV] += now() - ta;
    set_rope(m, n, pos0);
    for (uint32_t j = 0; j < n; j++) {
        rms_norm(m->xn + (size_t)j * dm, m->x + (size_t)j * dm,
                 f32(m, ly->attn_norm), dm, m->eps);
        janas_q8k_quantize(m->xn + (size_t)j * dm, m->xq + j * nbd, dm);
    }
    /* a head grafted on a model with rotated weights (Qwen3.8-27B's on
       PrismML's Bonsai): the block's weights are the head's own */
    m->hd_off = 1;
    if (m->a->nc) /* its experts read x as it is here (model_nc.c) */
        janas_m_nc_mtp_shortcut(m, ly, n);
    janas_m_attn_layer(m, ly, n, pos0);
    for (uint32_t j = 0; j < n; j++) {
        rms_norm(m->xn + (size_t)j * dm, m->x + (size_t)j * dm,
                 f32(m, ly->ffn_norm), dm, m->eps);
        janas_q8k_quantize(m->xn + (size_t)j * dm, m->xq + j * nbd, dm);
    }
    int moe = m->a->nc ? janas_m_nc_mtp_ffn(m, ly, n)
                       : janas_m_moe_block(m, ly, m->mtp_cache, m->mtp_jl,
                                           m->mtp_cl, n, MOE_ALL);
    m->hd_off = 0;
    if (moe != 0)
        return -1;
    double td = now();
    uint32_t first = all_logits ? 0 : n - 1;
    for (uint32_t j = 0; j < n; j++) { /* for the model's own output head */
        rms_norm(m->xn + (size_t)j * dm, m->x + (size_t)j * dm,
                 f32(m, m->mtp_norm), dm, m->eps);
        if (m->hd.block)
            janas_hadamard_quantize(&m->hd, m->xn + (size_t)j * dm,
                                    m->xq + j * nbd, dm, 0, 0);
        else
            janas_q8k_quantize(m->xn + (size_t)j * dm, m->xq + j * nbd, dm);
    }
    memcpy(m->mtp_hid, m->xn, (size_t)n * dm * sizeof(float));
    if (!logits) { /* only the KV cache and the hidden states wanted */
        m->phase[JANAS_PH_OUTPUT] += now() - td;
        return 0;
    }
    struct janas_matvec_task to = {.type = (int)m->output->type,
                                   .w = data(m, m->output),
                                   .x = m->xq + first * nbd,
                                   .y = logits,
                                   .rows = m->n_vocab,
                                   .cols = dm,
                                   .n_vec = n - first};
    janas_m_products(m, janas_m_gpu(m, 0), &to, 1);
    m->phase[JANAS_PH_OUTPUT] += now() - td;
    return 0;
}

int janas_llm_model_decode(struct janas_llm_model *m, int32_t token,
                           uint32_t pos, float *logits)
{
    return janas_llm_model_forward(m, &token, 1, pos, logits, 0);
}
