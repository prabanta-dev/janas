/* SPDX-License-Identifier: GPL-3.0-or-later
   Copyright (C) 2026 Maurizio Cammalleri */
/*
 * model_iqt.c - experts in the types with a grid made over without it
 * where they are used (JANAS_IQ_FAST): IQ1_M as IQ1_T (quant_iq1t.c),
 * IQ2_XXS, IQ2_XS and IQ2_S as IQ2_T (quant_iq2t.c), IQ3_XXS as IQ3_T and
 * IQ3_S as IQ3_TS (quant_iq3t.c). The same weights; the grids' lookups held
 * the CPU's products to 11 (IQ1_M), 19-21 (IQ2) and 24 (IQ3_XXS) GB/s of
 * weights on 12 threads of a Core Ultra 9 185H, against 40, 49 and 72 for
 * the types made over (11 Dec 2026). The file stays as it is: a slot is read as
 * it is in the file and made over in place the first time a request uses
 * it, the slot larger by the difference (jns.h slot_grow): 76 bytes for
 * IQ1_M's 56, 108 for IQ2's 66-82, 136 for IQ3_XXS's 98 and IQ3_S's 110. The
 * products are the same bits.
 *
 * Level 1 makes over IQ1_M alone, 2 the IQ2 types too (their slots grow
 * more: 57% for unsloth's UD-IQ1_M of Qwen4-35B-A3B, whose layers are IQ2
 * but for 8 of 40), 3 IQ3_XXS and IQ3_S too. janas_llm_open asks for the
 * highest level at which the memory holds every expert (each made over once),
 * and never with a card of its own: the GPU's shaders read the types of the
 * file, so its products of these experts stay on the CPU (janas_gpu_can) and
 * the token's whole pass on the GPU is not for such a model (model_gpu.c).
 */
#include "model_impl.h"

#include <stdatomic.h>
#include <stdlib.h>
#include <string.h>

#include "common/pool.h"
#include "expert_cache.h"
#include "gpu.h"
#include "quant.h"

static uint64_t up64(uint64_t x)
{
    return (x + 63) / 64 * 64;
}

static int iq2_type(uint32_t t)
{
    return t == JANAS_IQ2_XXS || t == JANAS_IQ2_XS || t == JANAS_IQ2_S;
}

/* what a matrix of type t becomes at a level: itself where nothing */
static uint32_t made_type(uint32_t t, int level)
{
    if (t == JANAS_IQ1_M && level >= 1)
        return JANAS_IQ1_T;
    if (iq2_type(t) && level >= 2)
        return JANAS_IQ2_T;
    if (t == JANAS_IQ3_XXS && level >= 3)
        return JANAS_IQ3_T;
    if (t == JANAS_IQ3_S && level >= 3)
        return JANAS_IQ3_TS;
    return t;
}

/* A layer's three matrices made over at a level into dst, and the bytes a
   slot then holds; 0 where nothing in it changes, or it is not laid out so
   that it can be made over in place (make_slot): gate first at 0, the three
   one after the other, each of whole groups of 256 where it changes */
static uint64_t layer_plan(const struct janas_jns_layer *ly, int level,
                           struct janas_jns_matrix *dst)
{
    if (ly->plane[0].type || ly->plane[1].type ||
        ly->m[JANAS_JNS_GATE].offset != 0)
        return 0;
    memcpy(dst, ly->m, 3 * sizeof(*ly->m));
    int any = 0;
    uint64_t end = 0, old_end = 0;
    for (int p = 0; p < 3; p++) {
        const struct janas_jns_matrix *s = &ly->m[p];
        if (s->type == 0 || s->offset < old_end)
            return 0;
        old_end = s->offset + s->bytes;
        uint32_t t = made_type(s->type, level);
        if (t != s->type) {
            if (s->cols % JANAS_QK)
                return 0;
            dst[p].type = t;
            dst[p].bytes = (uint64_t)s->rows * s->cols / JANAS_QK *
                           janas_qtype_block_size((int)t);
            any = 1;
        }
        /* no matrix moves down: made over from the last, in place */
        uint64_t at = p ? up64(end) : 0;
        dst[p].offset = at > s->offset ? at : s->offset;
        end = dst[p].offset + dst[p].bytes;
    }
    if (!any)
        return 0;
    return (end + JANAS_JNS_ALIGN - 1) / JANAS_JNS_ALIGN * JANAS_JNS_ALIGN;
}

uint64_t janas_iqt_slot_grow(const struct janas_jns *j, uint32_t n_layer,
                             int level)
{
    uint64_t grow = 0;
    for (uint32_t l = 0; l < n_layer && l < j->h.n_layer; l++) {
        struct janas_jns_matrix dst[3];
        uint64_t hold = layer_plan(&j->layers[l], level, dst);
        if (hold > grow)
            grow = hold;
    }
    return grow;
}

int janas_m_iqt_plan(struct janas_llm_model *m, int level)
{
#if defined(__aarch64__)
    int simd = 1; /* NEON's kernels (quant_neon_tmpl.h) */
#else
    int simd = m->avx2 && m->f16c;
#endif
    if (level <= 0 || m->lamq || m->n_expert < 2 || !simd)
        return 0;
    uint32_t nl = m->n_layer;
    m->iqt_layer = calloc(nl, 1);
    m->iqt_src = malloc((size_t)nl * 3 * sizeof(*m->iqt_src));
    m->iqt_dst = malloc((size_t)nl * 3 * sizeof(*m->iqt_dst));
    if (!m->iqt_layer || !m->iqt_src || !m->iqt_dst)
        goto none;
    uint64_t grow = 0;
    for (uint32_t l = 0; l < nl; l++) {
        uint64_t hold =
            layer_plan(&m->j.layers[l], level, m->iqt_dst + 3 * (size_t)l);
        if (!hold)
            continue;
        memcpy(m->iqt_src + 3 * (size_t)l, m->j.layers[l].m,
               3 * sizeof(*m->iqt_src));
        if (hold > grow)
            grow = hold;
        m->iqt_layer[l] = 1;
    }
    if (!grow)
        goto none;
    m->j.slot_grow = grow;
    m->iqt = level;
    return level;
none:
    janas_m_iqt_free(m);
    m->iqt_layer = NULL;
    m->iqt_src = m->iqt_dst = NULL;
    return 0;
}

void janas_m_iqt_apply(struct janas_llm_model *m)
{
    for (uint32_t l = 0; m->iqt && l < m->n_layer; l++)
        if (m->iqt_layer[l])
            memcpy(m->j.layers[l].m, m->iqt_dst + 3 * (size_t)l,
                   3 * sizeof(*m->iqt_dst));
}

void janas_m_iqt_free(struct janas_llm_model *m)
{
    free(m->iqt_layer);
    free(m->iqt_src);
    free(m->iqt_dst);
}

/* One slot as read (src's layout) into dst's: the matrices from the last,
   each moved up or made over from its last block - a block's new place is
   at or after its old one and the blocks do not shrink, so none is written
   over before it is read (each copied out first) */
static void make_slot(uint8_t *slot, const struct janas_jns_matrix *src,
                      const struct janas_jns_matrix *dst)
{
    for (int p = 2; p >= 0; p--) {
        const struct janas_jns_matrix *s = &src[p], *d = &dst[p];
        if (s->type == d->type) {
            memmove(slot + d->offset, slot + s->offset, s->bytes);
            continue;
        }
        size_t bs = janas_qtype_block_size((int)s->type),
               bd = janas_qtype_block_size((int)d->type), nb = s->bytes / bs;
        for (size_t i = nb; i-- > 0;) {
            union {
                struct janas_block_iq1m m1;
                struct janas_block_iq2s m2;
                struct janas_block_iq3xxs m3;
                struct janas_block_iq3s m3s;
                uint8_t raw[128];
            } in;
            union {
                struct janas_block_iq1t t1;
                struct janas_block_iq2t t2;
                struct janas_block_iq3t t3;
            } out;
            memcpy(&in, slot + s->offset + i * bs, bs);
            if (d->type == JANAS_IQ1_T)
                janas_iq1m_to_iq1t(&in.m1, &out.t1, 1);
            else if (d->type == JANAS_IQ3_T)
                janas_iq3xxs_to_iq3t(&in.m3, &out.t3, 1);
            else if (d->type == JANAS_IQ3_TS)
                janas_iq3s_to_iq3ts(&in.m3s, &out.t3, 1);
            else
                janas_iq2_to_iq2t((int)s->type, &in, &out.t2, 1);
            memcpy(slot + d->offset + i * bd, &out, bd);
        }
    }
}

struct make_job {
    uint8_t **slots;
    size_t n;
    const struct janas_jns_matrix *src, *dst;
    atomic_size_t next;
};

static void make_worker(void *arg, int tid, int n_threads)
{
    (void)tid;
    (void)n_threads;
    struct make_job *j = arg;
    for (;;) {
        size_t i = atomic_fetch_add(&j->next, 1);
        if (i >= j->n)
            return;
        make_slot(j->slots[i], j->src, j->dst);
    }
}

void janas_m_iqt_make(struct janas_llm_model *m,
                      struct janas_expert_cache *cache, uint32_t l,
                      const uint8_t *const *slots, size_t n)
{
    if (!m->iqt || cache != m->cache || l >= m->n_layer || !m->iqt_layer[l])
        return;
    uint8_t *todo[JANAS_EXPERT_CHUNK];
    size_t k = 0;
    for (size_t i = 0; i < n && k < JANAS_EXPERT_CHUNK; i++)
        if (janas_expert_cache_claim(cache, slots[i]) == 1)
            todo[k++] = (uint8_t *)(uintptr_t)slots[i];
    if (!k)
        return;
    struct make_job j = {.slots = todo,
                         .n = k,
                         .src = m->iqt_src + 3 * (size_t)l,
                         .dst = m->iqt_dst + 3 * (size_t)l};
    atomic_init(&j.next, 0);
    if (k == 1)
        make_worker(&j, 0, 1);
    else
        janas_pool_run(m->compute, make_worker, &j);
}

/* An expert the background filling has just read, its slot claimed: made
   over on the filling's thread (expert_cache_warm.c), so that the reply
   that first asks for it does not pay for it (GSQ-RCO's llm_eval, its
   experts made over as asked: 31.4 s against 27.9 at level 0) */
static void made_on_warm(void *ctx, uint32_t l, uint8_t *slot)
{
    struct janas_llm_model *m = ctx;
    if (l < m->n_layer && m->iqt_layer[l])
        make_slot(slot, m->iqt_src + 3 * (size_t)l, m->iqt_dst + 3 * (size_t)l);
}

void janas_m_iqt_on_warm(struct janas_llm_model *m)
{
    if (m->iqt)
        janas_expert_cache_on_warm(m->cache, made_on_warm, m);
}

int janas_llm_model_iqt(const struct janas_llm_model *m)
{
    return m->iqt;
}
