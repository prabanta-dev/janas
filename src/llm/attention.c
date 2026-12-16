/* SPDX-License-Identifier: GPL-3.0-or-later
   Copyright (C) 2026 Maurizio Cammalleri */
/*
 * attention.c - causal grouped-query attention (see attention.h).
 */
#include "attention.h"

#include <math.h>
#include <stdio.h>
#include <stdatomic.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#if defined(__x86_64__)
#include <immintrin.h>
#endif

#include "common/sysinfo.h"
#include "jmath.h"
#include "kv_format.h"
#include "quant.h"
#include "tuner.h"
#include "vmath.h"

#define ATT_CHUNK 256 /* positions per work item */

/*
 * Causal attention of a block by GQA group and chunk of positions: item =
 * (KV head, chunk of ATT_CHUNK positions, subgroup of the group's query
 * heads). Every K and V row is read once for all the query heads and tokens
 * of the item, and a long context is spread over all the threads even with
 * few KV heads. An item leaves, per (token, query head), a partial softmax:
 * its largest score, the sum of exp(score - largest) and the V rows weighted
 * by them; the partials are merged in chunk order. Chunks start at absolute
 * positions, so a token's result does not depend on the block it runs in.
 */
struct janas_attn {
    uint32_t n_head, n_kv, hd, n_ctx, chunks;
    float *part; /* partials: n_kv x chunks x MAX_BLOCK x group x (hd + 2) */
    float *scr;  /* per thread: the scores of the item's slots */
    int16_t *qi; /* q to 16 bits: MAX_BLOCK x n_head x hd */
    float *qs;   /* its scale, one per token and head */
    int n_threads;
    int scores;           /* JANAS_ATTN_FLOAT or JANAS_ATTN_INT16, resolved */
    int scores_auto;      /* 1: the engine chose it */
    float scale;          /* of the scores: 1 / sqrt(head_dim) unless set */
    int kt, vt;           /* the rows' formats (kv_format.h), keys' and
                             values': I8 unless set */
    size_t krow, vrow;    /* and their bytes */
    int ring;             /* position p in row p mod n_ctx (with a window) */
    uint32_t window;      /* a token sees the last window positions; 0: all */
    const uint32_t *last; /* the next call's last position a token sees
                             (janas_attn_set_last); NULL: its own */
    atomic_uint *done;    /* chunks finished, per (KV head, subgroup) */
    /* the engine's choice (scores_auto): the sixteen-bit query from this
       position on, a token's calls [0] and a block's [1] (UINT32_MAX:
       never), measured once before the first call (attn_calibrate) */
    uint32_t from16[2];
    int calibrated;
};

struct attn_job {
    struct janas_attn *A;
    const float *q;
    const int16_t *qi;
    const float *qs;
    const int8_t *k, *v;
    const float *ks, *vs; /* one scale per position and KV head */
    float *out;
    uint32_t n, pos0, n_chunks, split;
    uint32_t c0;          /* the first chunk any token of the call sees */
    const uint32_t *last; /* token j sees up to last[j]; NULL: pos0 + j */
    int fuse;             /* 1: the last chunk of a subgroup merges it */
    atomic_uint next;     /* next item to claim */
};

/* The last position token j of a call sees: its own, or beyond it in a
   span that attends both ways (a picture's tokens) */
static uint32_t last_seen(const struct attn_job *a, uint32_t j)
{
    return a->last ? a->last[j] : a->pos0 + j;
}

/* The partial of chunk c for token j and query head g of KV head kvh:
   largest score, sum of weights, then head_dim weighted values. */
static float *att_partial(const struct janas_attn *A, uint32_t kvh, uint32_t c,
                          uint32_t j, uint32_t g)
{
    uint32_t group = A->n_head / A->n_kv;
    return A->part +
           ((((size_t)kvh * A->chunks + c % A->chunks) * JANAS_ATTN_MAX_BLOCK +
             j) *
                group +
            g) *
               (A->hd + 2);
}

/*
 * Kernels on ns query vectors (slots) at once: the heads of a GQA group, or
 * tokens times heads of a block. Scores: every key row is converted once for
 * all of them. Values: for each 8-wide slice of head_dim the ns accumulators
 * stay in registers over all the positions of the chunk. ns is 8, 4, 2 or 1,
 * a constant in each specialisation, so the slot loops unroll into
 * registers (GCC keeps an array of accumulators in memory otherwise). Each
 * slot's arithmetic is independent of the others: grouping never changes a
 * result.
 */
/* The query as it is: the sum is a floating-point one. */
static void att_scores_f32_ref(const float *const *q, const int8_t *K,
                               const float *ks, uint32_t nt, uint32_t hd,
                               float scale, float *const *sc, int ns)
{
    for (uint32_t t = 0; t < nt; t++)
        for (int s = 0; s < ns; s++) {
            float sum = 0.0f;
            for (uint32_t i = 0; i < hd; i++)
                sum += q[s][i] * (float)K[(size_t)t * hd + i];
            sc[s][t] = sum * scale * ks[t];
        }
}

/* The query to sixteen bits: the sum is an exact integer one. */
static void att_scores_i16_ref(const int16_t *const *q, const int8_t *K,
                               const float *ks, uint32_t nt, uint32_t hd,
                               const float *qsc, float scale, float *const *sc,
                               int ns)
{
    for (uint32_t t = 0; t < nt; t++)
        for (int s = 0; s < ns; s++) {
            int32_t sum = 0;
            for (uint32_t i = 0; i < hd; i++)
                sum += (int32_t)q[s][i] * K[(size_t)t * hd + i];
            sc[s][t] = (float)sum * qsc[s] * scale * ks[t];
        }
}

static void att_values_ref(const float *const *w, const int8_t *V, uint32_t nt,
                           uint32_t hd, float *const *out, int ns)
{
    for (int s = 0; s < ns; s++)
        for (uint32_t i = 0; i < hd; i++) {
            float acc = 0.0f;
            for (uint32_t t = 0; t < nt; t++)
                acc += w[s][t] * (float)V[(size_t)t * hd + i];
            out[s][i] = acc;
        }
}

/*
 * The scores' sixteen-bit path weighs the values with sixteen-bit integers
 * too: a slot's weights (each between 0 and its largest, the value's scale
 * folded in) to 0 .. 32767 with one scale, rounded to nearest as the query
 * is, then packed in place two positions a word at the row's start, an odd
 * last position paired with 0. The scale goes to the row's last float,
 * which the 128 words never reach. The rounding of lrintf and of
 * _mm256_cvtps_epi32 is the same (to nearest, the default mode), so both
 * give the same integers. The error is the query's, a relative 3e-5,
 * against the 4e-3 of the eight-bit values.
 */
static void att_wquant_tail(float *row, uint32_t t, uint32_t nt, float inv)
{
    int32_t *wp = (int32_t *)row;
    for (; t < nt; t += 2) {
        int32_t lo = (int32_t)lrintf(row[t] * inv);
        int32_t hi = t + 1 < nt ? (int32_t)lrintf(row[t + 1] * inv) : 0;
        wp[t / 2] = (int32_t)((uint32_t)lo | (uint32_t)hi << 16);
    }
}

static void att_wquant_ref(float *row, uint32_t nt)
{
    float mx = 0.0f;
    for (uint32_t t = 0; t < nt; t++)
        if (row[t] > mx)
            mx = row[t];
    float inv = mx > 0.0f ? 32767.0f / mx : 0.0f;
    att_wquant_tail(row, 0, nt, inv);
    row[ATT_CHUNK - 1] = mx / 32767.0f;
}

static void att_values_i16_ref(const int32_t *const *wp, const float *wsc,
                               const int8_t *V, uint32_t nt, uint32_t hd,
                               float *const *out, int ns)
{
    for (int s = 0; s < ns; s++)
        for (uint32_t i = 0; i < hd; i++) {
            int32_t acc = 0;
            for (uint32_t t = 0; t < nt; t++) {
                int32_t w = (int16_t)(uint16_t)((uint32_t)wp[s][t / 2] >>
                                                (16 * (t % 2)));
                acc += w * V[(size_t)t * hd + i];
            }
            out[s][i] = (float)acc * wsc[s];
        }
}

/* The same over rows of sixteen bits a number: integers (with the row's
   scale), half floats or bfloat16 (kind, kv_format.h). */
static inline float wide_at(const uint16_t *r, size_t i, int kind)
{
    if (kind == JANAS_KVT_F16)
        return janas_kv_h2f(r[i]);
    if (kind == JANAS_KVT_BF16)
        return janas_kv_bf2f(r[i]);
    return (float)(int16_t)r[i];
}

static void att_scores_f32_ref16(const float *const *q, const uint16_t *K,
                                 const float *ks, uint32_t nt, uint32_t hd,
                                 float scale, float *const *sc, int ns,
                                 int kind)
{
    for (uint32_t t = 0; t < nt; t++)
        for (int s = 0; s < ns; s++) {
            float sum = 0.0f;
            for (uint32_t i = 0; i < hd; i++)
                sum += q[s][i] * wide_at(K, (size_t)t * hd + i, kind);
            sc[s][t] = sum * scale * ks[t];
        }
}

static void att_values_ref16(const float *const *w, const uint16_t *V,
                             uint32_t nt, uint32_t hd, float *const *out,
                             int ns, int kind)
{
    for (int s = 0; s < ns; s++)
        for (uint32_t i = 0; i < hd; i++) {
            float acc = 0.0f;
            for (uint32_t t = 0; t < nt; t++)
                acc += w[s][t] * wide_at(V, (size_t)t * hd + i, kind);
            out[s][i] = acc;
        }
}

/*
 * Values of four bits (Q4R, kv_format.h): each row's groups of 32 at their
 * half-float scales. The rows are left turned: the sum is turned back once,
 * when the partials are merged (merge_one).
 */
static inline float q4_at(const uint8_t *r, uint32_t hd, uint32_t i)
{
    uint32_t g = i / JANAS_KV_Q4_GROUP, k = i % JANAS_KV_Q4_GROUP;
    uint16_t h;
    memcpy(&h, r + hd / 2 + 2 * g, 2);
    uint8_t b = r[g * (JANAS_KV_Q4_GROUP / 2) + k % (JANAS_KV_Q4_GROUP / 2)];
    int q = k < JANAS_KV_Q4_GROUP / 2 ? b & 15 : b >> 4;
    return (float)(q - 8) * janas_kv_h2f(h);
}

static void att_values_ref_q4(const float *const *w, const uint8_t *V,
                              size_t vrow, uint32_t nt, uint32_t hd,
                              float *const *out, int ns)
{
    for (int s = 0; s < ns; s++)
        for (uint32_t i = 0; i < hd; i++) {
            float acc = 0.0f;
            for (uint32_t t = 0; t < nt; t++)
                acc += w[s][t] * q4_at(V + (size_t)t * vrow, hd, i);
            out[s][i] = acc;
        }
}

#if defined(__x86_64__)
#define AVX2 __attribute__((target("avx2,fma,f16c")))

/* Eight rows' sums reduced together, each the same tree as one row alone
   below - the halves, then lanes 0 + 2 and 1 + 3, then the two - and
   scaled: the scores of rows t .. t + 7 of one slot. */
static inline AVX2 __attribute__((always_inline)) void
f32_reduce8(const __m256 *acc, float scale, __m256 ksv, __m256i order,
            float *out)
{
    /* each row's halves added: rows r and r + 1 in one register */
    __m256 h[4];
    _Pragma("GCC unroll 4") for (int r = 0; r < 4; r++) h[r] =
        _mm256_add_ps(_mm256_permute2f128_ps(acc[2 * r], acc[2 * r + 1], 0x20),
                      _mm256_permute2f128_ps(acc[2 * r], acc[2 * r + 1], 0x31));
    /* lanes 0 + 2 and 1 + 3 of each row's four */
    __m256 g01 =
        _mm256_add_ps(_mm256_shuffle_ps(h[0], h[1], _MM_SHUFFLE(1, 0, 1, 0)),
                      _mm256_shuffle_ps(h[0], h[1], _MM_SHUFFLE(3, 2, 3, 2)));
    __m256 g23 =
        _mm256_add_ps(_mm256_shuffle_ps(h[2], h[3], _MM_SHUFFLE(1, 0, 1, 0)),
                      _mm256_shuffle_ps(h[2], h[3], _MM_SHUFFLE(3, 2, 3, 2)));
    /* then the two: rows 0 2 4 6 | 1 3 5 7, put in order */
    __m256 sum =
        _mm256_add_ps(_mm256_shuffle_ps(g01, g23, _MM_SHUFFLE(2, 0, 2, 0)),
                      _mm256_shuffle_ps(g01, g23, _MM_SHUFFLE(3, 1, 3, 1)));
    sum = _mm256_permutevar8x32_ps(sum, order);
    _mm256_storeu_ps(
        out, _mm256_mul_ps(_mm256_mul_ps(sum, _mm256_set1_ps(scale)), ksv));
}

/* The scores over the query as it is: one key row converted for all the
   slots, one FMA per slot and eight weights. */
static inline AVX2 __attribute__((always_inline)) void
f32_body(const float *const *q, const int8_t *K, const float *ks, uint32_t nt,
         uint32_t hd, float scale, float *const *sc, const int8_t *pf,
         const int ns)
{
    uint32_t t = 0;
    /*
     * Eight rows at a time, from four slots on: the rows converted once into
     * a buffer, then for each slot one accumulator a row (two slots and four
     * rows at a time, below) and the eight sums reduced together. The reduction
     * of one row alone below cost as many instructions as its products, on the
     * same ports; done for eight it costs a third of one. Each row's sum is the
     * same tree as below - the halves, then lanes 0 + 2 and 1 + 3, then the two
     * - so the scores are the same to the bit.
     */
    if (ns >= 4 && hd <= 256 && hd % 8 == 0) {
        float kb[8 * 256] __attribute__((aligned(32)));
        const __m256i order = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
        for (; t + 8 <= nt; t += 8) {
            if (pf)
                for (uint32_t r = 0; r < 8; r++)
                    for (uint32_t i = 0; i < hd; i += 32)
                        _mm_prefetch(
                            (const char *)(pf + (size_t)(t + r) * hd + i),
                            _MM_HINT_T1);
            for (uint32_t r = 0; r < 8; r++)
                for (uint32_t i = 0; i < hd; i += 8)
                    _mm256_store_ps(
                        kb + r * hd + i,
                        _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(
                            (const __m128i *)(K + (size_t)(t + r) * hd + i)))));
            const __m256 ksv = _mm256_loadu_ps(ks + t);
            /* two slots at a time, the rows four at a time: one key load
               serves two FMAs, and eight accumulators, two queries and a
               key fit in the sixteen registers (5-7% over one slot and
               eight rows, 7 Oct 2026). Each accumulator sums the same
               products in the same order. */
            _Pragma("GCC unroll 4") for (int s = 0; s < ns; s += 2)
            {
                __m256 a0[8], a1[8];
                _Pragma("GCC unroll 2") for (int h = 0; h < 8; h += 4)
                {
                    __m256 b0[4], b1[4];
                    _Pragma("GCC unroll 4") for (int r = 0; r < 4; r++) b0[r] =
                        b1[r] = _mm256_setzero_ps();
                    for (uint32_t i = 0; i < hd; i += 8) {
                        __m256 q0 = _mm256_loadu_ps(q[s] + i);
                        __m256 q1 = _mm256_loadu_ps(q[s + 1] + i);
                        _Pragma("GCC unroll 4") for (int r = 0; r < 4; r++)
                        {
                            __m256 k = _mm256_load_ps(kb + (h + r) * hd + i);
                            b0[r] = _mm256_fmadd_ps(q0, k, b0[r]);
                            b1[r] = _mm256_fmadd_ps(q1, k, b1[r]);
                        }
                    }
                    _Pragma("GCC unroll 4") for (int r = 0; r < 4; r++)
                    {
                        a0[h + r] = b0[r];
                        a1[h + r] = b1[r];
                    }
                }
                f32_reduce8(a0, scale, ksv, order, sc[s] + t);
                f32_reduce8(a1, scale, ksv, order, sc[s + 1] + t);
            }
        }
    }
    for (; t < nt; t++) {
        const int8_t *k = K + (size_t)t * hd;
        /* the values pass reads V by columns, which the hardware prefetcher
           does not follow: bring its rows into L2 in order, now */
        if (pf)
            for (uint32_t i = 0; i < hd; i += 32)
                _mm_prefetch((const char *)(pf + (size_t)t * hd + i),
                             _MM_HINT_T1);
        __m256 acc[8];
        _Pragma("GCC unroll 8") for (int s = 0; s < ns; s++) acc[s] =
            _mm256_setzero_ps();
        for (uint32_t i = 0; i < hd; i += 8) {
            __m256 kv = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(
                _mm_loadl_epi64((const __m128i *)(k + i))));
            _Pragma("GCC unroll 8") for (int s = 0; s < ns; s++) acc[s] =
                _mm256_fmadd_ps(_mm256_loadu_ps(q[s] + i), kv, acc[s]);
        }
        _Pragma("GCC unroll 8") for (int s = 0; s < ns; s++)
        {
            __m128 r = _mm_add_ps(_mm256_castps256_ps128(acc[s]),
                                  _mm256_extractf128_ps(acc[s], 1));
            r = _mm_add_ps(r, _mm_movehl_ps(r, r));
            r = _mm_add_ss(r, _mm_movehdup_ps(r));
            sc[s][t] = _mm_cvtss_f32(r) * scale * ks[t];
        }
    }
}

static AVX2 void att_scores_f32_avx2(const float *const *q, const int8_t *K,
                                     const float *ks, uint32_t nt, uint32_t hd,
                                     float scale, float *const *sc,
                                     const int8_t *pf, int ns)
{
    switch (ns) {
    case 8:
        f32_body(q, K, ks, nt, hd, scale, sc, pf, 8);
        break;
    case 4:
        f32_body(q, K, ks, nt, hd, scale, sc, pf, 4);
        break;
    case 2:
        f32_body(q, K, ks, nt, hd, scale, sc, pf, 2);
        break;
    default:
        f32_body(q, K, ks, nt, hd, scale, sc, pf, 1);
    }
}

/* The scores over the sixteen-bit query, once for AVX2, once for AVX-VNNI and
   once for AVX-512 VNNI on 256 bits: see attention_scores.h. All sum the
   same integers, so all give the same scores, and the same ones as
   att_scores_i16_ref. */
#define SCORES(name) name##_i16_avx2
#define SCORES_TARGET AVX2
#define SCORES_ACC(acc, a, b) _mm256_add_epi32(acc, _mm256_madd_epi16(a, b))
#include "attention_scores.h"
#undef SCORES
#undef SCORES_TARGET
#undef SCORES_ACC

#define SCORES(name) name##_i16_vnni
#define SCORES_TARGET __attribute__((target("avx2,fma,f16c,avxvnni")))
#define SCORES_ACC(acc, a, b) _mm256_dpwssd_avx_epi32(acc, a, b)
#include "attention_scores.h"
#undef SCORES
#undef SCORES_TARGET
#undef SCORES_ACC

#define SCORES(name) name##_i16_evnni
#define SCORES_TARGET                                                          \
    __attribute__((target("avx2,fma,f16c,avx512vnni,avx512vl")))
#define SCORES_ACC(acc, a, b) _mm256_dpwssd_epi32(acc, a, b)
#include "attention_scores.h"
#undef SCORES
#undef SCORES_TARGET
#undef SCORES_ACC

/* att_wquant_ref sixteen weights a step: the same largest, the same
   products and roundings, the same words. */
static AVX2 void att_wquant_avx2(float *row, uint32_t nt)
{
    __m256 m8 = _mm256_setzero_ps();
    uint32_t t = 0;
    for (; t + 8 <= nt; t += 8)
        m8 = _mm256_max_ps(m8, _mm256_loadu_ps(row + t));
    float m[8], mx = 0.0f;
    _mm256_storeu_ps(m, m8);
    for (int l = 0; l < 8; l++)
        if (m[l] > mx)
            mx = m[l];
    for (; t < nt; t++)
        if (row[t] > mx)
            mx = row[t];
    float inv = mx > 0.0f ? 32767.0f / mx : 0.0f;
    const __m256 iv = _mm256_set1_ps(inv);
    int32_t *wp = (int32_t *)row;
    /* words 8u .. 8u + 7 from floats 16u .. 16u + 15, read before written */
    for (t = 0; t + 16 <= nt; t += 16) {
        __m256i a =
            _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(row + t), iv));
        __m256i b =
            _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(row + t + 8), iv));
        __m256i p = _mm256_permute4x64_epi64(_mm256_packs_epi32(a, b), 0xd8);
        _mm256_storeu_si256((__m256i *)(wp + t / 2), p);
    }
    att_wquant_tail(row, t, nt, inv);
    row[ATT_CHUNK - 1] = mx / 32767.0f;
}

static inline AVX2 __attribute__((always_inline)) void
values_body(const float *const *w, const int8_t *V, uint32_t nt, uint32_t hd,
            float *const *out, const int ns)
{
    for (uint32_t i = 0; i < hd; i += 8) {
        __m256 acc[8];
        _Pragma("GCC unroll 8") for (int s = 0; s < ns; s++) acc[s] =
            _mm256_setzero_ps();
        for (uint32_t t = 0; t < nt; t++) {
            __m256 v = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(
                _mm_loadl_epi64((const __m128i *)(V + (size_t)t * hd + i))));
            _Pragma("GCC unroll 8") for (int s = 0; s < ns; s++) acc[s] =
                _mm256_fmadd_ps(_mm256_broadcast_ss(w[s] + t), v, acc[s]);
        }
        _Pragma("GCC unroll 8") for (int s = 0; s < ns; s++)
            _mm256_storeu_ps(out[s] + i, acc[s]);
    }
}

static AVX2 void att_values_avx2(const float *const *w, const int8_t *V,
                                 uint32_t nt, uint32_t hd, float *const *out,
                                 int ns)
{
    switch (ns) {
    case 8:
        values_body(w, V, nt, hd, out, 8);
        break;
    case 4:
        values_body(w, V, nt, hd, out, 4);
        break;
    case 2:
        values_body(w, V, nt, hd, out, 2);
        break;
    default:
        values_body(w, V, nt, hd, out, 1);
    }
}

/*
 * Keys and values of sixteen bits (Gemma 4, whose unscaled scores feel an
 * eight-bit key: llama.cpp itself, its cache taken from f16 to q8_0, agreed
 * with itself at 169 of 200 most likely tokens). The same kernels, the rows
 * read as int16; the scores always over the float query, since an integer
 * sum of sixteen-bit products would not fit in 32 bits.
 */
/* eight numbers of a sixteen-bit row as floats (kind: kv_format.h) */
static inline AVX2 __attribute__((always_inline)) __m256
wide8(const uint16_t *p, const int kind)
{
    __m128i x = _mm_loadu_si128((const __m128i *)p);
    if (kind == JANAS_KVT_F16)
        return _mm256_cvtph_ps(x);
    if (kind == JANAS_KVT_BF16)
        return _mm256_castsi256_ps(
            _mm256_slli_epi32(_mm256_cvtepu16_epi32(x), 16));
    return _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(x));
}

static inline AVX2 __attribute__((always_inline)) void
f32_body16(const float *const *q, const uint16_t *K, const float *ks,
           uint32_t nt, uint32_t hd, float scale, float *const *sc,
           const uint16_t *pf, const int ns, const int kind)
{
    for (uint32_t t = 0; t < nt; t++) {
        const uint16_t *k = K + (size_t)t * hd;
        if (pf)
            for (uint32_t i = 0; i < hd; i += 32)
                _mm_prefetch((const char *)(pf + (size_t)t * hd + i),
                             _MM_HINT_T1);
        __m256 acc[8];
        _Pragma("GCC unroll 8") for (int s = 0; s < ns; s++) acc[s] =
            _mm256_setzero_ps();
        for (uint32_t i = 0; i < hd; i += 8) {
            __m256 kv = wide8(k + i, kind);
            _Pragma("GCC unroll 8") for (int s = 0; s < ns; s++) acc[s] =
                _mm256_fmadd_ps(_mm256_loadu_ps(q[s] + i), kv, acc[s]);
        }
        _Pragma("GCC unroll 8") for (int s = 0; s < ns; s++)
        {
            __m128 r = _mm_add_ps(_mm256_castps256_ps128(acc[s]),
                                  _mm256_extractf128_ps(acc[s], 1));
            r = _mm_add_ps(r, _mm_movehl_ps(r, r));
            r = _mm_add_ss(r, _mm_movehdup_ps(r));
            sc[s][t] = _mm_cvtss_f32(r) * scale * ks[t];
        }
    }
}

#define BY_NS(call, ...)                                                       \
    switch (ns) {                                                              \
    case 8:                                                                    \
        call(__VA_ARGS__, 8, KIND);                                            \
        break;                                                                 \
    case 4:                                                                    \
        call(__VA_ARGS__, 4, KIND);                                            \
        break;                                                                 \
    case 2:                                                                    \
        call(__VA_ARGS__, 2, KIND);                                            \
        break;                                                                 \
    default:                                                                   \
        call(__VA_ARGS__, 1, KIND);                                            \
    }

static AVX2 void att_scores_f32_avx2_16(const float *const *q,
                                        const uint16_t *K, const float *ks,
                                        uint32_t nt, uint32_t hd, float scale,
                                        float *const *sc, const uint16_t *pf,
                                        int ns, int kind)
{
    if (kind == JANAS_KVT_F16) {
#define KIND JANAS_KVT_F16
        BY_NS(f32_body16, q, K, ks, nt, hd, scale, sc, pf)
#undef KIND
    } else if (kind == JANAS_KVT_BF16) {
#define KIND JANAS_KVT_BF16
        BY_NS(f32_body16, q, K, ks, nt, hd, scale, sc, pf)
#undef KIND
    } else {
#define KIND JANAS_KVT_I16
        BY_NS(f32_body16, q, K, ks, nt, hd, scale, sc, pf)
#undef KIND
    }
}

static inline AVX2 __attribute__((always_inline)) void
values_body16(const float *const *w, const uint16_t *V, uint32_t nt,
              uint32_t hd, float *const *out, const int ns, const int kind)
{
    for (uint32_t i = 0; i < hd; i += 8) {
        __m256 acc[8];
        _Pragma("GCC unroll 8") for (int s = 0; s < ns; s++) acc[s] =
            _mm256_setzero_ps();
        for (uint32_t t = 0; t < nt; t++) {
            __m256 v = wide8(V + (size_t)t * hd + i, kind);
            _Pragma("GCC unroll 8") for (int s = 0; s < ns; s++) acc[s] =
                _mm256_fmadd_ps(_mm256_broadcast_ss(w[s] + t), v, acc[s]);
        }
        _Pragma("GCC unroll 8") for (int s = 0; s < ns; s++)
            _mm256_storeu_ps(out[s] + i, acc[s]);
    }
}

static AVX2 void att_values_avx2_16(const float *const *w, const uint16_t *V,
                                    uint32_t nt, uint32_t hd, float *const *out,
                                    int ns, int kind)
{
    if (kind == JANAS_KVT_F16) {
#define KIND JANAS_KVT_F16
        BY_NS(values_body16, w, V, nt, hd, out)
#undef KIND
    } else if (kind == JANAS_KVT_BF16) {
#define KIND JANAS_KVT_BF16
        BY_NS(values_body16, w, V, nt, hd, out)
#undef KIND
    } else {
#define KIND JANAS_KVT_I16
        BY_NS(values_body16, w, V, nt, hd, out)
#undef KIND
    }
}

/*
 * Values of four bits: for each slice of eight of a row's numbers, its
 * bytes (eight, the low or the high halves: kv_format.h's order) and the
 * group's scale; the slots' weights as the eight-bit way.
 */
static inline AVX2 __attribute__((always_inline)) void
values_body_q4(const float *const *w, const uint8_t *V, size_t vrow,
               uint32_t nt, uint32_t hd, float *const *out, const int ns,
               const int kind)
{
    (void)kind;
    const __m256i lo4 = _mm256_set1_epi32(15), eight = _mm256_set1_epi32(8);
    for (uint32_t i = 0; i < hd; i += 8) {
        uint32_t g = i / JANAS_KV_Q4_GROUP, k = i % JANAS_KV_Q4_GROUP;
        uint32_t bo = g * (JANAS_KV_Q4_GROUP / 2) + k % (JANAS_KV_Q4_GROUP / 2);
        int hi = k >= JANAS_KV_Q4_GROUP / 2;
        const uint8_t *sp = V + hd / 2 + 2 * g;
        __m256 acc[8];
        _Pragma("GCC unroll 8") for (int s = 0; s < ns; s++) acc[s] =
            _mm256_setzero_ps();
        for (uint32_t t = 0; t < nt; t++) {
            const uint8_t *r = V + (size_t)t * vrow;
            __m256i b = _mm256_cvtepu8_epi32(
                _mm_loadl_epi64((const __m128i *)(r + bo)));
            b = hi ? _mm256_srli_epi32(b, 4) : _mm256_and_si256(b, lo4);
            uint16_t h;
            memcpy(&h, sp + (size_t)t * vrow, 2);
            __m256 v =
                _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(b, eight)),
                              _mm256_set1_ps(_cvtsh_ss(h)));
            _Pragma("GCC unroll 8") for (int s = 0; s < ns; s++) acc[s] =
                _mm256_fmadd_ps(_mm256_broadcast_ss(w[s] + t), v, acc[s]);
        }
        _Pragma("GCC unroll 8") for (int s = 0; s < ns; s++)
            _mm256_storeu_ps(out[s] + i, acc[s]);
    }
}

static AVX2 void att_values_avx2_q4(const float *const *w, const uint8_t *V,
                                    size_t vrow, uint32_t nt, uint32_t hd,
                                    float *const *out, int ns)
{
#define KIND 0
    BY_NS(values_body_q4, w, V, vrow, nt, hd, out)
#undef KIND
}
#undef BY_NS
#endif

/*
 * Softmax numerators of one slot's row of nt scores, in place: positions at
 * and after vis (not yet visible to the token) weigh 0, and so does anything
 * below e^-80 of the largest score (skipping exp avoids denormals). Stores
 * the largest visible score in *mx, returns the sum of the weights. A row of
 * the same token in a larger block only has more zeros, which change neither
 * the largest score nor, lane by lane, the sum.
 */
static float att_weights_ref(float *row, uint32_t nt, uint32_t vis, float *mx)
{
    float m = -INFINITY, sum[8] = {0};
    for (uint32_t t = 0; t < vis; t++)
        if (row[t] > m)
            m = row[t];
    for (uint32_t t = 0; t < nt; t++) {
        float d = row[t] - m;
        row[t] = t >= vis || d < -80.0f ? 0.0f : janas_exp_det(d);
        sum[t % 8] += row[t];
    }
    *mx = m;
    return ((sum[0] + sum[4]) + (sum[2] + sum[6])) +
           ((sum[1] + sum[5]) + (sum[3] + sum[7]));
}

#if defined(__x86_64__)
/* The same, eight positions at a time; row has room for a multiple of 8. */
__attribute__((target("avx2,fma"))) static float
att_weights_avx2(float *row, uint32_t nt, uint32_t vis, float *mx)
{
    __m256 vm = _mm256_set1_ps(-INFINITY);
    uint32_t t = 0;
    for (; t + 8 <= vis; t += 8)
        vm = _mm256_max_ps(vm, _mm256_loadu_ps(row + t));
    __m128 h =
        _mm_max_ps(_mm256_castps256_ps128(vm), _mm256_extractf128_ps(vm, 1));
    h = _mm_max_ps(h, _mm_movehl_ps(h, h));
    h = _mm_max_ss(h, _mm_movehdup_ps(h));
    float m = _mm_cvtss_f32(h);
    for (; t < vis; t++)
        if (row[t] > m)
            m = row[t];
    __m256 vmx = _mm256_set1_ps(m), lim = _mm256_set1_ps(-80.0f);
    __m256 acc = _mm256_setzero_ps();
    __m256i idx = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
    __m256i vvis = _mm256_set1_epi32((int)vis);
    for (t = 0; t < nt; t += 8) {
        __m256 d = _mm256_sub_ps(_mm256_loadu_ps(row + t), vmx);
        __m256i ti = _mm256_add_epi32(idx, _mm256_set1_epi32((int)t));
        __m256 keep =
            _mm256_and_ps(_mm256_cmp_ps(d, lim, _CMP_GE_OQ),
                          _mm256_castsi256_ps(_mm256_cmpgt_epi32(vvis, ti)));
        __m256 w = _mm256_and_ps(janas_exp8(d), keep);
        _mm256_storeu_ps(row + t, w);
        acc = _mm256_add_ps(acc, w);
    }
    *mx = m;
    /* the same pairing as att_weights_ref */
    __m128 lo = _mm256_castps256_ps128(acc), hi = _mm256_extractf128_ps(acc, 1);
    __m128 s4 = _mm_add_ps(lo, hi); /* lanes 0+4, 1+5, 2+6, 3+7 */
    __m128 s2 = _mm_add_ps(s4, _mm_movehl_ps(s4, s4)); /* (0+4)+(2+6), ... */
    return _mm_cvtss_f32(_mm_add_ss(s2, _mm_movehdup_ps(s2)));
}
#endif

/* One item: chunk c of KV head kvh for one subgroup of its query heads. */
static void attn_item(struct attn_job *a, uint32_t it, float *sc, int avx,
                      int vnni)
{
    struct janas_attn *A = a->A;
    uint32_t hd = A->hd;
    uint32_t group = A->n_head / A->n_kv, gs = group / a->split;
    uint32_t span = a->n_chunks - a->c0; /* chunks c0 .. n_chunks - 1 */
    float scale = A->scale;
#if !defined(__x86_64__)
    (void)avx;
    (void)vnni;
#endif
    uint32_t sub = it % a->split, c = a->c0 + it / a->split % span;
    uint32_t kvh = it / a->split / span, g0 = sub * gs;
    uint32_t t0 = c * ATT_CHUNK, t1 = t0 + ATT_CHUNK;
    if (t1 > last_seen(a, a->n - 1) + 1)
        t1 = last_seen(a, a->n - 1) + 1;
    uint32_t nt = t1 - t0;
    /* sixteen-bit weights for eight-bit values too (att_wquant_ref) */
    const int fastv = A->scores == JANAS_ATTN_INT16 && A->vt == JANAS_KVT_I8;
    const int wk = janas_kv_wide(A->kt), wv = janas_kv_wide(A->vt);
    /* rows of krow and vrow bytes; in a ring, the chunk's rows are
       contiguous all the same (n_ctx is a multiple of a chunk) */
    size_t r0 = (size_t)kvh * A->n_ctx + (A->ring ? t0 % A->n_ctx : t0);
    const int8_t *K = a->k + r0 * A->krow;
    const int8_t *V = a->v + r0 * A->vrow;
    const float *ks = a->ks + r0;
    const float *vs = a->vs + r0;
    /* token j sees positions up to pos0 + j (or last[j], never less and
       never less than the token before's): tokens before jlo see nothing
       of this chunk */
    uint32_t jlo = t0 > a->pos0 ? t0 - a->pos0 : 0;
    if (a->last)
        for (jlo = 0; jlo < a->n && a->last[jlo] < t0; jlo++)
            ;
    for (uint32_t j = 0; j < jlo && j < a->n; j++)
        for (uint32_t g = g0; g < g0 + gs; g++) {
            float *pm = att_partial(A, kvh, c, j, g);
            pm[0] = -INFINITY;
            pm[1] = 0.0f;
            memset(pm + 2, 0, hd * sizeof(float));
        }
    if (jlo >= a->n)
        return;
    /* slot = (j - jlo) * gs + g, taken 8, 4, 2 or 1 at a time */
    uint32_t ns = (a->n - jlo) * gs, step;
    for (uint32_t s0 = 0; s0 < ns; s0 += step) {
        step = ns - s0 >= 8 ? 8 : ns - s0 >= 4 ? 4 : ns - s0 >= 2 ? 2 : 1;
        const int16_t *qi[8];
        const float *qf[8];
        float qsc[8], *srow[8];
        int fast = A->scores == JANAS_ATTN_INT16 && A->kt == JANAS_KVT_I8;
        for (uint32_t s = 0; s < step; s++) {
            uint32_t sl = s0 + s, j = jlo + sl / gs, g = g0 + sl % gs;
            size_t h = (size_t)j * A->n_head + kvh * group + g;
            if (fast) {
                qi[s] = a->qi + h * hd;
                qsc[s] = a->qs[h];
            } else {
                qf[s] = a->q + h * hd;
            }
            srow[s] = sc + (size_t)sl * ATT_CHUNK;
        }
        /* the values read ahead with the first slots' keys, where the two
           rows are alike (the x86 kernels only) */
        const int8_t *pf = s0 || A->krow != A->vrow ? NULL : V;
        (void)pf;
        if (wk) {
#if defined(__x86_64__)
            if (avx)
                att_scores_f32_avx2_16(
                    qf, (const uint16_t *)(const void *)K, ks, nt, hd, scale,
                    srow, (const uint16_t *)(const void *)pf, (int)step, A->kt);
            else
#endif
                att_scores_f32_ref16(qf, (const uint16_t *)(const void *)K, ks,
                                     nt, hd, scale, srow, (int)step, A->kt);
        } else if (fast) {
#if defined(__x86_64__)
            if (vnni == 2)
                att_scores_i16_evnni(qi, K, ks, nt, hd, qsc, scale, srow, pf,
                                     (int)step);
            else if (vnni)
                att_scores_i16_vnni(qi, K, ks, nt, hd, qsc, scale, srow, pf,
                                    (int)step);
            else if (avx)
                att_scores_i16_avx2(qi, K, ks, nt, hd, qsc, scale, srow, pf,
                                    (int)step);
            else
#endif
                att_scores_i16_ref(qi, K, ks, nt, hd, qsc, scale, srow,
                                   (int)step);
        } else {
#if defined(__x86_64__)
            if (avx)
                att_scores_f32_avx2(qf, K, ks, nt, hd, scale, srow, pf,
                                    (int)step);
            else
#endif
                att_scores_f32_ref(qf, K, ks, nt, hd, scale, srow, (int)step);
        }
    }
    /* per slot: largest visible score, weights and their sum */
    for (uint32_t sl = 0; sl < ns; sl++) {
        uint32_t j = jlo + sl / gs;
        uint32_t vis = last_seen(a, j) + 1 - t0; /* visible positions */
        float *pm = att_partial(A, kvh, c, j, g0 + sl % gs);
        if (A->window && a->pos0 + j + 1 > A->window) {
            /* a sliding window: the positions before its start weigh
               nothing, and a chunk wholly before it nothing at all */
            uint32_t lo = a->pos0 + j + 1 - A->window;
            float *row = sc + (size_t)sl * ATT_CHUNK;
            if (lo >= t1) {
                pm[0] = -INFINITY;
                pm[1] = 0.0f;
                memset(row, 0, nt * sizeof(float));
                continue;
            }
            for (uint32_t t = t0; t < lo; t++)
                row[t - t0] = -INFINITY;
        }
#if defined(__x86_64__)
        if (avx)
            pm[1] = att_weights_avx2(sc + (size_t)sl * ATT_CHUNK, nt,
                                     vis < nt ? vis : nt, pm);
        else
#endif
            pm[1] = att_weights_ref(sc + (size_t)sl * ATT_CHUNK, nt,
                                    vis < nt ? vis : nt, pm);
        /* the scale of a position belongs to its value: folded into the
           weight, it costs one multiply per position instead of one per
           number read. The sum in pm[1] stays what it was. */
        float *row = sc + (size_t)sl * ATT_CHUNK;
        for (uint32_t t = 0; t < nt; t++)
            row[t] *= vs[t];
        if (fastv) {
#if defined(__x86_64__)
            if (avx)
                att_wquant_avx2(row, nt);
            else
#endif
                att_wquant_ref(row, nt);
        }
    }
    for (uint32_t s0 = 0; s0 < ns; s0 += step) {
        step = ns - s0 >= 8 ? 8 : ns - s0 >= 4 ? 4 : ns - s0 >= 2 ? 2 : 1;
        const float *w[8];
        const int32_t *wp[8];
        float *out[8], wsc[8];
        for (uint32_t s = 0; s < step; s++) {
            uint32_t sl = s0 + s;
            w[s] = sc + (size_t)sl * ATT_CHUNK;
            wp[s] = (const int32_t *)w[s];
            wsc[s] = w[s][ATT_CHUNK - 1];
            out[s] = att_partial(A, kvh, c, jlo + sl / gs, g0 + sl % gs) + 2;
        }
        if (fastv) {
#if defined(__x86_64__)
            if (vnni == 2)
                att_values_i16_evnni(wp, wsc, V, nt, hd, out, (int)step);
            else if (vnni)
                att_values_i16_vnni(wp, wsc, V, nt, hd, out, (int)step);
            else if (avx)
                att_values_i16_avx2(wp, wsc, V, nt, hd, out, (int)step);
            else
#endif
                att_values_i16_ref(wp, wsc, V, nt, hd, out, (int)step);
            continue;
        }
        const uint16_t *V16 = (const uint16_t *)(const void *)V;
        const uint8_t *V4 = (const uint8_t *)V;
#if defined(__x86_64__)
        if (avx && A->vt == JANAS_KVT_Q4R)
            att_values_avx2_q4(w, V4, A->vrow, nt, hd, out, (int)step);
        else if (avx && wv)
            att_values_avx2_16(w, V16, nt, hd, out, (int)step, A->vt);
        else if (avx)
            att_values_avx2(w, V, nt, hd, out, (int)step);
        else
#endif
            if (A->vt == JANAS_KVT_Q4R)
            att_values_ref_q4(w, V4, A->vrow, nt, hd, out, (int)step);
        else if (wv)
            att_values_ref16(w, V16, nt, hd, out, (int)step, A->vt);
        else
            att_values_ref(w, V, nt, hd, out, (int)step);
    }
}

/*
 * The query to sixteen bits, one scale per token and head, before the chunks
 * are touched: the scores then rest on an exact integer sum instead of a
 * float one, and the only error left is this quantization - a relative 3e-5,
 * against the 4e-3 the eight-bit keys already carry. A vector's scale comes
 * from that vector alone, so a token gives the same numbers whatever block it
 * runs in, and the integers are the same on every instruction set.
 */
static void quant_worker(void *arg, int tid, int n_threads)
{
    struct attn_job *a = arg;
    struct janas_attn *A = a->A;
    uint32_t hd = A->hd, items = a->n * A->n_head;
    for (uint32_t it = (uint32_t)tid; it < items; it += (uint32_t)n_threads) {
        const float *src = a->q + (size_t)it * hd;
        int16_t *dst = A->qi + (size_t)it * hd;
        float mx = 0.0f;
        for (uint32_t i = 0; i < hd; i++) {
            float v = src[i] < 0.0f ? -src[i] : src[i];
            if (v > mx)
                mx = v;
        }
        A->qs[it] = mx / 32767.0f;
        float inv = mx > 0.0f ? 32767.0f / mx : 0.0f;
        for (uint32_t i = 0; i < hd; i++)
            dst[i] = (int16_t)lrintf(src[i] * inv);
    }
}

int janas_attn_k16(void)
{
#if defined(__x86_64__)
    static int k = -1;
    if (k < 0) {
        int avx = __builtin_cpu_supports("avx2") &&
                  __builtin_cpu_supports("fma") &&
                  __builtin_cpu_supports("f16c");
        k = avx ? 1 + janas_use_vnni() : 0; /* 1 AVX2, 2 VNNI, 3 AVX-512 */
    }
    return k;
#else
    return 0;
#endif
}

void janas_attn_q16(const float *q, uint32_t hd, int16_t *qi, float *qs)
{
    float mx = 0.0f;
    for (uint32_t i = 0; i < hd; i++) {
        float v = q[i] < 0.0f ? -q[i] : q[i];
        if (v > mx)
            mx = v;
    }
    *qs = mx / 32767.0f;
    float inv = mx > 0.0f ? 32767.0f / mx : 0.0f;
    for (uint32_t i = 0; i < hd; i++)
        qi[i] = (int16_t)lrintf(q[i] * inv);
}

void janas_attn_scores16(const int16_t *const *q, const float *qs,
                         const int8_t *K, const float *ks, uint32_t nt,
                         uint32_t hd, float scale, float *const *sc, int ns)
{
#if defined(__x86_64__)
    int k = janas_attn_k16();
    if (k == 3)
        att_scores_i16_evnni(q, K, ks, nt, hd, qs, scale, sc, NULL, ns);
    else if (k == 2)
        att_scores_i16_vnni(q, K, ks, nt, hd, qs, scale, sc, NULL, ns);
    else
        att_scores_i16_avx2(q, K, ks, nt, hd, qs, scale, sc, NULL, ns);
#else
    att_scores_i16_ref(q, K, ks, nt, hd, qs, scale, sc, ns);
#endif
}

void janas_attn_values16(float *const *w, const int8_t *V, uint32_t nt,
                         uint32_t hd, float *const *out, int ns)
{
    const int32_t *wp[8];
    float wsc[8];
    for (int s = 0; s < ns; s++) {
#if defined(__x86_64__)
        att_wquant_avx2(w[s], nt);
#else
        att_wquant_ref(w[s], nt);
#endif
        wp[s] = (const int32_t *)w[s];
        wsc[s] = w[s][ATT_CHUNK - 1];
    }
#if defined(__x86_64__)
    int k = janas_attn_k16();
    if (k == 3)
        att_values_i16_evnni(wp, wsc, V, nt, hd, out, ns);
    else if (k == 2)
        att_values_i16_vnni(wp, wsc, V, nt, hd, out, ns);
    else
        att_values_i16_avx2(wp, wsc, V, nt, hd, out, ns);
#else
    att_values_i16_ref(wp, wsc, V, nt, hd, out, ns);
#endif
}
_Static_assert(ATT_CHUNK == JANAS_ATTN_K16_ROWS, "values16's rows");

/*
 * JANAS_ATTN_SKIPSTAT=1: how many chunks a row could have skipped, had it
 * known in advance which ones weigh nothing - their largest score more
 * than 8, 16 or 32 below the row's (e^-16 is below what a float sum
 * keeps). The ceiling of any way of skipping chunks by a bound on their
 * scores; printed when the program ends, over all rows and over those
 * past 16384 positions. Off, it costs one test per merge item.
 */
static int skip_stat = -1;
static _Atomic uint64_t skip_n[2], skip_k[2][3];

static void skip_report(void)
{
    static const char *what[2] = {"all rows", "rows past 16384"};
    for (int w = 0; w < 2; w++) {
        uint64_t n = atomic_load(&skip_n[w]);
        if (!n)
            continue;
        fprintf(stderr,
                "attention skip ceiling, %s: %llu chunks; below max-8 "
                "%.1f%%, max-16 %.1f%%, max-32 %.1f%%\n",
                what[w], (unsigned long long)n,
                100.0 * atomic_load(&skip_k[w][0]) / n,
                100.0 * atomic_load(&skip_k[w][1]) / n,
                100.0 * atomic_load(&skip_k[w][2]) / n);
    }
}

/* Merge of the partials of token j, query head h. */
static void merge_one(struct attn_job *a, uint32_t j, uint32_t h)
{
    struct janas_attn *A = a->A;
    uint32_t hd = A->hd, qd = A->n_head * hd;
    uint32_t group = A->n_head / A->n_kv;
    uint32_t kvh = h / group, g = h % group;
    uint32_t nc = (last_seen(a, j) + ATT_CHUNK) / ATT_CHUNK;
    float mx = -INFINITY, sum = 0.0f;
    for (uint32_t c = a->c0; c < nc; c++) {
        float v = att_partial(A, kvh, c, j, g)[0];
        if (v > mx)
            mx = v;
    }
    if (skip_stat > 0) {
        uint64_t k[3] = {0};
        for (uint32_t c = a->c0; c < nc; c++) {
            float v = att_partial(A, kvh, c, j, g)[0];
            k[0] += v < mx - 8.0f;
            k[1] += v < mx - 16.0f;
            k[2] += v < mx - 32.0f;
        }
        for (int w = 0; w < 2; w++) {
            if (w == 1 && a->pos0 + j < 16384)
                break;
            atomic_fetch_add(&skip_n[w], nc);
            for (int t = 0; t < 3; t++)
                atomic_fetch_add(&skip_k[w][t], k[t]);
        }
    }
    float *out = a->out + (size_t)j * qd + (size_t)h * hd;
    memset(out, 0, hd * sizeof(float));
    for (uint32_t c = a->c0; c < nc; c++) {
        const float *pm = att_partial(A, kvh, c, j, g);
        float w = janas_expf(pm[0] - mx);
        sum += w * pm[1];
        janas_axpy_f32(out, w, pm + 2, hd);
    }
    float inv = 1.0f / sum;
    for (uint32_t i = 0; i < hd; i++)
        out[i] *= inv;
    /* four-bit values were added turned: the sum turned back */
    if (A->vt == JANAS_KVT_Q4R)
        janas_kv_unturn(out, hd);
}

/* Merge of the partials, item = (token j, query head h). */
static void merge_worker(void *arg, int tid, int n_threads)
{
    struct attn_job *a = arg;
    uint32_t n_head = a->A->n_head, items = a->n * n_head;
    for (uint32_t it = (uint32_t)tid; it < items; it += (uint32_t)n_threads)
        merge_one(a, it / n_head, it % n_head);
}

static void attn_worker(void *arg, int tid, int n_threads)
{
    (void)n_threads;
    struct attn_job *a = arg;
    struct janas_attn *A = a->A;
    uint32_t group = A->n_head / A->n_kv, gs = group / a->split;
    uint32_t span = a->n_chunks - a->c0;
    uint32_t items = A->n_kv * span * a->split;
    float *sc = A->scr + (size_t)tid * JANAS_ATTN_MAX_BLOCK * group * ATT_CHUNK;
    int avx = 0, vnni = 0;
#if defined(__x86_64__)
    avx = __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma") &&
          __builtin_cpu_supports("f16c");
    vnni = avx ? janas_use_vnni() : 0; /* 1 AVX-VNNI, 2 AVX-512 VNNI */
#endif
    for (;;) {
        /* items claimed in order: a thread that finishes early takes more */
        uint32_t it =
            atomic_fetch_add_explicit(&a->next, 1, memory_order_relaxed);
        if (it >= items)
            break;
        attn_item(a, it, sc, avx, vnni);
        if (!a->fuse)
            continue;
        /* the thread that finishes a subgroup's last chunk merges it while
           the others still work, and the pool needs no third round */
        uint32_t sub = it % a->split, kvh = it / a->split / span;
        if (atomic_fetch_add_explicit(&A->done[kvh * a->split + sub], 1,
                                      memory_order_acq_rel) +
                1 <
            span)
            continue;
        for (uint32_t j = 0; j < a->n; j++)
            for (uint32_t g = sub * gs; g < (sub + 1) * gs; g++)
                merge_one(a, j, kvh * group + g);
    }
}

/*
 * Which way the scores go: asked by the caller (or JANAS_ATTN), else the
 * engine's, measured on the calls (attn_tune_pick) - this, the way until
 * the first measures: the sixteen-bit query where the arithmetic for it is
 * there and the context is long.
 */
static int scores_choice(int asked, uint32_t head_dim, uint32_t n_ctx,
                         int *chosen_here)
{
    const char *e = getenv("JANAS_ATTN");
    if (e && !strcmp(e, "float"))
        asked = JANAS_ATTN_FLOAT;
    else if (e && !strcmp(e, "int16"))
        asked = JANAS_ATTN_INT16;
    else if (e && !strcmp(e, "auto"))
        asked = JANAS_ATTN_AUTO;
    *chosen_here = asked == JANAS_ATTN_AUTO;
    /* sixteen keys at a time, so head_dim has to be a multiple of sixteen */
    if (head_dim % 16)
        return JANAS_ATTN_FLOAT;
    if (asked == JANAS_ATTN_FLOAT || asked == JANAS_ATTN_INT16)
        return asked;
    return n_ctx > 16384 ? JANAS_ATTN_INT16 : JANAS_ATTN_FLOAT;
}

size_t janas_attn_part_bytes(uint32_t n_head, uint32_t n_head_kv,
                             uint32_t head_dim, uint32_t n_ctx)
{
    if (n_head_kv == 0)
        return 0;
    size_t chunks = (n_ctx + ATT_CHUNK - 1) / ATT_CHUNK;
    return (size_t)n_head_kv * chunks * JANAS_ATTN_MAX_BLOCK *
           (n_head / n_head_kv) * (head_dim + 2) * sizeof(float);
}

struct janas_attn *janas_attn_create(uint32_t n_head, uint32_t n_head_kv,
                                     uint32_t head_dim, uint32_t n_ctx,
                                     int n_threads, int scores)
{
    if (n_head_kv == 0 || n_head % n_head_kv || head_dim % 8 ||
        head_dim > 512 || n_threads < 1)
        return NULL;
    struct janas_attn *A = calloc(1, sizeof(*A));
    if (!A)
        return NULL;
    uint32_t group = n_head / n_head_kv;
    A->n_head = n_head;
    A->n_kv = n_head_kv;
    A->hd = head_dim;
    A->n_ctx = n_ctx;
    A->chunks = (n_ctx + ATT_CHUNK - 1) / ATT_CHUNK;
    A->n_threads = n_threads;
    A->scores = scores_choice(scores, head_dim, n_ctx, &A->scores_auto);
    A->scale = 1.0f / sqrtf((float)head_dim);
    A->kt = A->vt = JANAS_KVT_I8;
    A->krow = A->vrow = head_dim;
    A->part = malloc(janas_attn_part_bytes(n_head, n_head_kv, head_dim, n_ctx));
    A->scr = malloc((size_t)n_threads * (JANAS_ATTN_MAX_BLOCK * group + 2) *
                    ATT_CHUNK * sizeof(float));
    A->done = malloc(n_head * sizeof(*A->done));
    /* the sixteen-bit query's room wherever it may be used: chosen by the
       engine, it can change from call to call */
    int i16 =
        A->scores == JANAS_ATTN_INT16 || (A->scores_auto && head_dim % 16 == 0);
    if (i16) {
        A->qi = malloc((size_t)JANAS_ATTN_MAX_BLOCK * n_head * head_dim *
                       sizeof(int16_t));
        A->qs = malloc((size_t)JANAS_ATTN_MAX_BLOCK * n_head * sizeof(float));
    }
    if (!A->part || !A->scr || !A->done || (i16 && (!A->qi || !A->qs))) {
        janas_attn_destroy(A);
        return NULL;
    }
    return A;
}

void janas_attn_set_scale(struct janas_attn *a, float scale)
{
    a->scale = scale;
}

void janas_attn_set_last(struct janas_attn *a, const uint32_t *last)
{
    a->last = last;
}

void janas_attn_set_window(struct janas_attn *a, uint32_t window)
{
    a->window = window;
}

uint32_t janas_attn_ring_positions(uint32_t window, uint32_t n)
{
    /* the window before the first token, the tokens, and a chunk more for
       the first one's partial alignment, in whole chunks */
    uint32_t need = window + n + ATT_CHUNK;
    return (need + ATT_CHUNK - 1) / ATT_CHUNK * ATT_CHUNK;
}

void janas_attn_set_ring(struct janas_attn *a, int on)
{
    a->ring = on != 0;
}

void janas_attn_set_kv(struct janas_attn *a, int kt, int vt)
{
    a->kt = kt;
    a->vt = vt;
    a->krow = janas_kv_row_bytes(kt, a->hd);
    a->vrow = janas_kv_row_bytes(vt, a->hd);
    if (kt != JANAS_KVT_I8 && a->scores == JANAS_ATTN_INT16)
        a->scores = JANAS_ATTN_FLOAT; /* the integer path is eight-bit keys' */
}

int janas_attn_int16_at(const struct janas_attn *a, uint32_t pos, uint32_t n)
{
    if (!a || a->kt != JANAS_KVT_I8 || !a->qi)
        return 0;
    if (a->scores_auto && a->calibrated)
        return pos >= a->from16[n > 1];
    return a->scores == JANAS_ATTN_INT16;
}

int janas_attn_scores_mode(const struct janas_attn *a)
{
    return a ? a->scores : JANAS_ATTN_FLOAT;
}

int janas_attn_scores_auto(const struct janas_attn *a)
{
    return a ? a->scores_auto : 0;
}

void janas_attn_destroy(struct janas_attn *A)
{
    if (!A)
        return;
    free(A->part);
    free(A->scr);
    free(A->qi);
    free(A->qs);
    free(A->done);
    free(A);
}

/*
 * The attention's scores: over the query as it is, or over the query at
 * sixteen bits (an integer sum, a relative 3e-5 of error where the eight-bit
 * keys carry 4e-3: the most likely token the same at 2,961 of 3,200
 * positions against llama.cpp as at 2,963 in float, Qwen3 0.6B and 4B,
 * Qwen3.5 0.8B and 2B, two texts each, 26 Oct 2026). Which is faster
 * depends on the processor (AVX-VNNI or not, its cores) and grows with the
 * position. Measured on the calls themselves (until 28 Oct 2026) the way
 * changed between passes, and so did the results; now it is measured once,
 * before the first call, on made-up keys of this attention's geometry at
 * contexts of 1,024 positions and up (a token's calls to 65,536, a block's
 * of 64 to 16,384): the sixteen-bit way from the shortest at which it wins
 * there and at every longer one. The result is kept in ~/.cache/janas
 * (attn.txt) by processor, threads and geometry, so every session uses the
 * same. JANAS_ATTN=float or int16 fixes it.
 */
static double attn_now(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + ts.tv_nsec * 1e-9;
}

static void run_way(struct janas_attn *A, struct janas_pool *pool,
                    const float *q, const int8_t *k, const float *ks,
                    const int8_t *v, const float *vs, uint32_t n, uint32_t pos0,
                    float *out);

static void calib_key(const struct janas_attn *A, char *key, size_t len)
{
    char cpu[128];
    janas_cpu_name(cpu, sizeof(cpu));
    for (char *c = cpu; *c; c++)
        if (*c == ' ' || *c == '\t')
            *c = '_';
    snprintf(key, len, "%s|%d|%u/%u/%u|%u|%u", cpu, A->n_threads, A->n_head,
             A->n_kv, A->hd, A->window, A->n_ctx);
    /* values of another format time otherwise (keys other than eight bits
       have no choice to make) */
    if (A->vt != JANAS_KVT_I8) {
        size_t l = strlen(key);
        snprintf(key + l, len - l, "|v%d", A->vt);
    }
}

static int calib_load(struct janas_attn *A, const char *key)
{
    char path[1024], line[512];
    if (janas_cache_dir(path, sizeof(path), 0) != 0)
        return -1;
    strcat(path, "/attn.txt");
    FILE *f = fopen(path, "r");
    if (!f)
        return -1;
    int found = -1;
    while (fgets(line, sizeof(line), f)) {
        char k[400];
        unsigned a, b;
        if (sscanf(line, "%399s %u %u", k, &a, &b) == 3 && !strcmp(k, key)) {
            A->from16[0] = a;
            A->from16[1] = b;
            found = 0;
        }
    }
    fclose(f);
    return found;
}

static void calib_save(const struct janas_attn *A, const char *key)
{
    char path[1024];
    if (janas_cache_dir(path, sizeof(path), 1) != 0)
        return;
    strcat(path, "/attn.txt");
    FILE *f = fopen(path, "a");
    if (!f)
        return;
    fprintf(f, "%s %u %u\n", key, A->from16[0], A->from16[1]);
    fclose(f);
}

/* seconds of the faster of three calls of this way */
static double time_way(struct janas_attn *A, struct janas_pool *pool, int way,
                       const float *q, const int8_t *k, const float *ks,
                       const int8_t *v, const float *vs, uint32_t n,
                       uint32_t pos0, float *out)
{
    double best = 1e30;
    A->scores = way;
    for (int r = 0; r < 3; r++) {
        double t0 = attn_now();
        run_way(A, pool, q, k, ks, v, vs, n, pos0, out);
        double t = attn_now() - t0;
        if (t < best)
            best = t;
    }
    return best;
}

static void attn_calibrate(struct janas_attn *A, struct janas_pool *pool)
{
    char key[512];
    A->calibrated = 1;
    A->from16[0] = A->from16[1] = UINT32_MAX;
    calib_key(A, key, sizeof(key));
    if (calib_load(A, key) == 0)
        return;
    uint32_t nb = JANAS_ATTN_MAX_BLOCK < 64 ? JANAS_ATTN_MAX_BLOCK : 64;
    /* made-up rows only as far as measured: the layout's stride shortened
       for the while (a ring keeps its own) */
    uint32_t keep_ctx = A->n_ctx, keep_chunks = A->chunks;
    if (!A->ring && A->n_ctx > 65536 + nb) {
        A->n_ctx = 65536 + nb;
        A->chunks = (A->n_ctx + ATT_CHUNK - 1) / ATT_CHUNK;
    }
    uint32_t top = A->n_ctx;
    size_t cells = (size_t)A->n_kv * A->n_ctx;
    int8_t *k = malloc(cells * A->hd), *v = malloc(cells * A->hd);
    float *ks = malloc(cells * sizeof(float)),
          *vs = malloc(cells * sizeof(float));
    size_t qn = (size_t)nb * A->n_head * A->hd;
    float *q = malloc(qn * sizeof(float)), *out = malloc(qn * sizeof(float));
    if (!k || !v || !ks || !vs || !q || !out)
        goto done;
    uint32_t r = 12345;
    for (size_t i = 0; i < cells * A->hd; i++) {
        r = r * 1103515245u + 12345u;
        k[i] = (int8_t)((r >> 16) % 255 - 127);
        v[i] = (int8_t)((r >> 8) % 255 - 127);
    }
    for (size_t i = 0; i < cells; i++)
        ks[i] = vs[i] = 0.01f;
    /* four-bit values: their groups' scales sane numbers */
    if (A->vt == JANAS_KVT_Q4R) {
        uint16_t h = janas_kv_f2h(0.01f);
        for (size_t i = 0; i < cells; i++)
            for (uint32_t g = 0; g < A->hd / JANAS_KV_Q4_GROUP; g++)
                memcpy((uint8_t *)v + i * A->vrow + A->hd / 2 + 2 * g, &h, 2);
    }
    for (size_t i = 0; i < qn; i++) {
        r = r * 1103515245u + 12345u;
        q[i] = (float)((int)(r >> 16) % 2001 - 1000) / 500.0f;
    }
    for (int c = 0; c < 2; c++) {
        uint32_t n = c ? nb : 1, limit = c ? 16384 : 65536;
        uint32_t from = UINT32_MAX;
        for (uint32_t p = 1024; p + n <= top && p <= limit; p *= 2) {
            double tf =
                time_way(A, pool, JANAS_ATTN_FLOAT, q, k, ks, v, vs, n, p, out);
            double ti =
                time_way(A, pool, JANAS_ATTN_INT16, q, k, ks, v, vs, n, p, out);
            if (ti < tf) {
                if (from == UINT32_MAX)
                    from = p;
            } else {
                from = UINT32_MAX; /* it must win at every longer one */
            }
        }
        A->from16[c] = from;
    }
    calib_save(A, key);
done:
    A->n_ctx = keep_ctx;
    A->chunks = keep_chunks;
    free(k);
    free(v);
    free(ks);
    free(vs);
    free(q);
    free(out);
}

void janas_attn_run(struct janas_attn *A, struct janas_pool *pool,
                    const float *q, const int8_t *k, const float *ks,
                    const int8_t *v, const float *vs, uint32_t n, uint32_t pos0,
                    float *out)
{
    /* the engine's choice: measured once (attn_calibrate) */
    if (A->scores_auto && A->qi && A->kt == JANAS_KVT_I8) {
        if (!A->calibrated) {
            /* the caller's last positions (janas_attn_set_last) are this
               call's: the measures on made-up rows took them, and the
               call itself then ran causal (a picture's tokens of Gemma 4
               at the first start, review of 15 Dec 2026) */
            const uint32_t *last = A->last;
            A->last = NULL;
            attn_calibrate(A, pool);
            A->last = last;
        }
        A->scores =
            pos0 >= A->from16[n > 1] ? JANAS_ATTN_INT16 : JANAS_ATTN_FLOAT;
    }
    run_way(A, pool, q, k, ks, v, vs, n, pos0, out);
}

static void run_way(struct janas_attn *A, struct janas_pool *pool,
                    const float *q, const int8_t *k, const float *ks,
                    const int8_t *v, const float *vs, uint32_t n, uint32_t pos0,
                    float *out)
{
    /* the positions seen: up to the last token's, or past it */
    const uint32_t *last = A->last;
    A->last = NULL;
    uint32_t end = last ? last[n - 1] + 1 : pos0 + n;
    /* enough items for every thread: split the query heads of a group */
    uint32_t n_chunks = (end + ATT_CHUNK - 1) / ATT_CHUNK, split = 1;
    uint32_t group = A->n_head / A->n_kv;
    /* with a window, the chunks wholly before the first token's are never
       read: at a long context most of them */
    uint32_t c0 = A->window && pos0 + 1 > A->window
                      ? (pos0 + 1 - A->window) / ATT_CHUNK
                      : 0;
    if (A->ring && n_chunks - c0 > A->chunks) {
        /* the ring is too small for this call: a caller's error */
        fprintf(stderr, "janas_attn_run: %u chunks for a ring of %u\n",
                n_chunks - c0, A->chunks);
        abort();
    }
    while (A->n_kv * (n_chunks - c0) * split < 2 * (uint32_t)A->n_threads &&
           group % (split * 2) == 0)
        split *= 2;
    struct attn_job job = {.A = A,
                           .q = q,
                           .k = k,
                           .v = v,
                           .ks = ks,
                           .vs = vs,
                           .out = out,
                           .n = n,
                           .pos0 = pos0,
                           .n_chunks = n_chunks,
                           .c0 = c0,
                           .last = last,
                           .split = split};
    job.qi = A->qi;
    job.qs = A->qs;
    /* merged inside the attention round when a subgroup's merge is small
       (decoding, a few drafts): a long block keeps its own round, spread
       over all the threads. 30B at 1900 positions: attention 6.9 -> 6.6
       ms a token (7 Oct 2026). JANAS_ATTN_FUSE=0 never, =N up to N
       partials a subgroup */
    static int fuse_max = -1;
    if (fuse_max < 0) {
        const char *e = getenv("JANAS_ATTN_FUSE");
        fuse_max = e ? atoi(e) : 16384;
    }
    job.fuse = n * (group / split) * (n_chunks - c0) <= (uint32_t)fuse_max;
    if (job.fuse)
        for (uint32_t i = 0; i < A->n_kv * split; i++)
            atomic_store_explicit(&A->done[i], 0, memory_order_relaxed);
    atomic_init(&job.next, 0);
    if (skip_stat < 0) {
        const char *e = getenv("JANAS_ATTN_SKIPSTAT");
        skip_stat = e && atoi(e) > 0;
        if (skip_stat)
            atexit(skip_report);
    }
    if (A->scores == JANAS_ATTN_INT16 && A->kt == JANAS_KVT_I8)
        janas_pool_run(pool, quant_worker, &job);
    janas_pool_run(pool, attn_worker, &job);
    if (!job.fuse)
        janas_pool_run(pool, merge_worker, &job);
}
