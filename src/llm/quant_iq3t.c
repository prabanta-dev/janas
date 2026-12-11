/* SPDX-License-Identifier: GPL-3.0-or-later
   Copyright (C) 2026 Maurizio Cammalleri */
/*
 * quant_iq3t.c - IQ3_T, IQ3_XXS without its grid (quant.h): the making
 * over, the floats and the portable product. IQ3_XXS's grid holds four
 * magnitudes an entry, each one of eight (4, 12, ..., 52, 62), signed
 * weight by weight; its kernel looked them up four at a time and read 25
 * GB/s of weights on 12 threads of a Core Ultra 9 185H (11 Dec 2026). In
 * IQ3_T a weight is a nibble, its magnitude's index and its sign, which the
 * kernels (quant_dotn.h iq3t_*) turn into the signed weight with one
 * shuffle: 136 bytes for 98, the same weights, sums and bits. IQ3_TS is
 * IQ3_S so (quant.h): its grid's levels are 1, 3, ..., 15, eight too.
 */
#include "quant.h"
#include "iq3s_grid.h"
#include "iq3xxs_grid.h"

#include <math.h>
#include <string.h>
#if defined(__x86_64__)
#include <immintrin.h>
#elif defined(__aarch64__)
#include <arm_neon.h>
#endif

/* group g's word of an IQ3_XXS block: four sign indices and the scale */
static uint32_t aux_of(const struct janas_block_iq3xxs *w, int g)
{
    uint32_t aux;
    memcpy(&aux, w->qs + 64 + 4 * g, 4);
    return aux;
}

/* weight e of group g, signed (quant.c iq3xxs_value) */
static int value(const struct janas_block_iq3xxs *w, int g, int e)
{
    int k = e / 8, j = e % 8;
    int v =
        (int)(iq3xxs_grid[w->qs[8 * g + 2 * k + j / 4]] >> 8 * (j % 4) & 0xff);
    uint32_t i = aux_of(w, g) >> 7 * k & 127,
             s = i | (uint32_t)__builtin_parity(i) << 7;
    return s >> j & 1 ? -v : v;
}

static const int MAG[8] = {4, 12, 20, 28, 36, 44, 52, 62};

static int index_of(int v)
{
    for (int i = 0; i < 8; i++)
        if (MAG[i] == v)
            return i;
    return 0; /* not in the grid: never */
}

static void to_iq3t_ref(const struct janas_block_iq3xxs *src,
                        struct janas_block_iq3t *dst, size_t n)
{
    for (size_t b = 0; b < n; b++) {
        struct janas_block_iq3t *y = &dst[b];
        memset(y, 0, sizeof(*y));
        for (int g = 0; g < 8; g++) {
            for (int e = 0; e < 32; e++) {
                int v = value(&src[b], g, e);
                int nib = index_of(v < 0 ? -v : v) | (v < 0 ? 8 : 0);
                y->qs[16 * g + e % 16] |= (uint8_t)(nib << (e / 16 ? 4 : 0));
            }
            y->sc[g / 2] |=
                (uint8_t)((aux_of(&src[b], g) >> 28) << (g % 2 ? 4 : 0));
        }
        y->d = src[b].d;
    }
}

#if defined(__x86_64__)
/* the same with AVX2: a group's eight grid entries, a magnitude's index
   its value over 8 (4, 12, ..., 52 -> 0-6, 62 -> 7), its sign from the
   group's four sign bytes, and the two nibbles of a byte joined */
__attribute__((target("avx2"))) static void
to_iq3t_avx2(const struct janas_block_iq3xxs *src, struct janas_block_iq3t *dst,
             size_t n)
{
    const __m256i bit = _mm256_set1_epi64x((long long)0x8040201008040201ull);
    const __m256i sel =
        _mm256_setr_epi8(0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2,
                         2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3);
    for (size_t b = 0; b < n; b++) {
        const struct janas_block_iq3xxs *x = &src[b];
        struct janas_block_iq3t *y = &dst[b];
        memset(y->sc, 0, sizeof(y->sc));
        for (int g = 0; g < 8; g++) {
            uint32_t e[8], aux = aux_of(x, g), sw = 0;
            for (int i = 0; i < 8; i++)
                e[i] = iq3xxs_grid[x->qs[8 * g + i]];
            for (int k = 0; k < 4; k++) {
                uint32_t i = aux >> 7 * k & 127;
                sw |= (i | (uint32_t)__builtin_parity(i) << 7) << (8 * k);
            }
            __m256i v = _mm256_loadu_si256((const __m256i *)e);
            __m256i m = _mm256_shuffle_epi8(_mm256_set1_epi32((int)sw), sel);
            m = _mm256_cmpeq_epi8(_mm256_and_si256(m, bit), bit);
            __m256i nib = _mm256_or_si256(
                _mm256_and_si256(_mm256_srli_epi16(v, 3), _mm256_set1_epi8(7)),
                _mm256_and_si256(m, _mm256_set1_epi8(8)));
            __m128i lo = _mm256_castsi256_si128(nib),
                    hi = _mm256_extracti128_si256(nib, 1);
            _mm_storeu_si128((__m128i *)(y->qs + 16 * g),
                             _mm_or_si128(lo, _mm_slli_epi16(hi, 4)));
            y->sc[g / 2] |= (uint8_t)((aux >> 28) << (g % 2 ? 4 : 0));
        }
        y->d = x->d;
        y->pad = 0;
    }
}
#endif

#if defined(__aarch64__)
/* a group's 32 weights' nibbles with NEON, as the AVX2 versions: the
   magnitudes' indices (the entries shifted right by shift, 7 kept), the
   signs from its four sign bytes, the two halves' nibbles joined */
static const uint8_t neon_bits[16] = {1, 2, 4, 8, 16, 32, 64, 128,
                                      1, 2, 4, 8, 16, 32, 64, 128};

static void group_nibbles(const uint32_t e[8], uint32_t sw, int shift,
                          uint8_t *out)
{
    const uint8x16_t bits = vld1q_u8(neon_bits), m7 = vdupq_n_u8(7),
                     m8 = vdupq_n_u8(8);
    const int8x16_t sh = vdupq_n_s8((int8_t)-shift);
    uint8x16_t n[2];
    for (int p = 0; p < 2; p++) {
        uint8x16_t v = vld1q_u8((const uint8_t *)(e + 4 * p));
        uint8x16_t s = vcombine_u8(vdup_n_u8((uint8_t)(sw >> 16 * p)),
                                   vdup_n_u8((uint8_t)(sw >> (16 * p + 8))));
        n[p] = vorrq_u8(vandq_u8(vshlq_u8(v, sh), m7),
                        vandq_u8(vtstq_u8(s, bits), m8));
    }
    vst1q_u8(out, vorrq_u8(n[0], vshlq_n_u8(n[1], 4)));
}

static void to_iq3t_neon(const struct janas_block_iq3xxs *src,
                         struct janas_block_iq3t *dst, size_t n)
{
    for (size_t b = 0; b < n; b++) {
        const struct janas_block_iq3xxs *x = &src[b];
        struct janas_block_iq3t *y = &dst[b];
        memset(y->sc, 0, sizeof(y->sc));
        for (int g = 0; g < 8; g++) {
            uint32_t e[8], aux = aux_of(x, g), sw = 0;
            for (int i = 0; i < 8; i++)
                e[i] = iq3xxs_grid[x->qs[8 * g + i]];
            for (int k = 0; k < 4; k++) {
                uint32_t i = aux >> 7 * k & 127;
                sw |= (i | (uint32_t)__builtin_parity(i) << 7) << (8 * k);
            }
            group_nibbles(e, sw, 3, y->qs + 16 * g);
            y->sc[g / 2] |= (uint8_t)((aux >> 28) << (g % 2 ? 4 : 0));
        }
        y->d = x->d;
        y->pad = 0;
    }
}
#endif

void janas_iq3xxs_to_iq3t(const struct janas_block_iq3xxs *src,
                          struct janas_block_iq3t *dst, size_t n)
{
#if defined(__x86_64__)
    if (__builtin_cpu_supports("avx2")) {
        to_iq3t_avx2(src, dst, n);
        return;
    }
#elif defined(__aarch64__)
    to_iq3t_neon(src, dst, n);
    return;
#endif
    to_iq3t_ref(src, dst, n);
}

/* group g's eight grid entries of an IQ3_S block, four levels each */
static void iq3s_entries(const struct janas_block_iq3s *w, int g, uint32_t *e)
{
    for (int k = 0; k < 8; k++)
        e[k] = iq3s_grid[w->qs[8 * g + k] | (w->qh[g] >> k & 1) << 8];
}

static void to_iq3ts_ref(const struct janas_block_iq3s *src,
                         struct janas_block_iq3t *dst, size_t n)
{
    for (size_t b = 0; b < n; b++) {
        const struct janas_block_iq3s *x = &src[b];
        struct janas_block_iq3t *y = &dst[b];
        memset(y, 0, sizeof(*y));
        for (int g = 0; g < 8; g++) {
            uint32_t e[8];
            iq3s_entries(x, g, e);
            for (int l = 0; l < 32; l++) {
                int v = (int)(e[l / 4] >> 8 * (l % 4) & 0xff);
                int neg = x->signs[4 * g + l / 8] >> (l % 8) & 1;
                int nib = (v >> 1 & 7) | (neg ? 8 : 0);
                y->qs[16 * g + l % 16] |= (uint8_t)(nib << (l / 16 ? 4 : 0));
            }
        }
        memcpy(y->sc, x->scales, sizeof(y->sc));
        y->d = x->d;
    }
}

#if defined(__x86_64__)
/* the same with AVX2: a level's index its value over 2 (1, 3, ..., 15 ->
   0-7), its sign the group's four sign bytes as they are */
__attribute__((target("avx2"))) static void
to_iq3ts_avx2(const struct janas_block_iq3s *src, struct janas_block_iq3t *dst,
              size_t n)
{
    const __m256i bit = _mm256_set1_epi64x((long long)0x8040201008040201ull);
    const __m256i sel =
        _mm256_setr_epi8(0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2,
                         2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3);
    for (size_t b = 0; b < n; b++) {
        const struct janas_block_iq3s *x = &src[b];
        struct janas_block_iq3t *y = &dst[b];
        for (int g = 0; g < 8; g++) {
            uint32_t e[8], sw;
            iq3s_entries(x, g, e);
            memcpy(&sw, x->signs + 4 * g, 4);
            __m256i v = _mm256_loadu_si256((const __m256i *)e);
            __m256i m = _mm256_shuffle_epi8(_mm256_set1_epi32((int)sw), sel);
            m = _mm256_cmpeq_epi8(_mm256_and_si256(m, bit), bit);
            __m256i nib = _mm256_or_si256(
                _mm256_and_si256(_mm256_srli_epi16(v, 1), _mm256_set1_epi8(7)),
                _mm256_and_si256(m, _mm256_set1_epi8(8)));
            __m128i lo = _mm256_castsi256_si128(nib),
                    hi = _mm256_extracti128_si256(nib, 1);
            _mm_storeu_si128((__m128i *)(y->qs + 16 * g),
                             _mm_or_si128(lo, _mm_slli_epi16(hi, 4)));
        }
        memcpy(y->sc, x->scales, sizeof(y->sc));
        y->d = x->d;
        y->pad = 0;
    }
}
#endif

#if defined(__aarch64__)
static void to_iq3ts_neon(const struct janas_block_iq3s *src,
                          struct janas_block_iq3t *dst, size_t n)
{
    for (size_t b = 0; b < n; b++) {
        const struct janas_block_iq3s *x = &src[b];
        struct janas_block_iq3t *y = &dst[b];
        for (int g = 0; g < 8; g++) {
            uint32_t e[8], sw;
            iq3s_entries(x, g, e);
            memcpy(&sw, x->signs + 4 * g, 4);
            group_nibbles(e, sw, 1, y->qs + 16 * g);
        }
        memcpy(y->sc, x->scales, sizeof(y->sc));
        y->d = x->d;
        y->pad = 0;
    }
}
#endif

void janas_iq3s_to_iq3ts(const struct janas_block_iq3s *src,
                         struct janas_block_iq3t *dst, size_t n)
{
#if defined(__x86_64__)
    if (__builtin_cpu_supports("avx2")) {
        to_iq3ts_avx2(src, dst, n);
        return;
    }
#elif defined(__aarch64__)
    to_iq3ts_neon(src, dst, n);
    return;
#endif
    to_iq3ts_ref(src, dst, n);
}

static const int MAG_S[8] = {1, 3, 5, 7, 9, 11, 13, 15};

/* weight e of group g, signed by its magnitudes mag, and the group's 2 s +
   1 */
static int t_value_of(const struct janas_block_iq3t *w, int g, int e,
                      const int *mag)
{
    int nib = w->qs[16 * g + e % 16] >> (e / 16 ? 4 : 0) & 15;
    return nib & 8 ? -mag[nib & 7] : mag[nib & 7];
}

static int t_value(const struct janas_block_iq3t *w, int g, int e)
{
    return t_value_of(w, g, e, MAG);
}

static int t_scale(const struct janas_block_iq3t *w, int g)
{
    return 2 * (w->sc[g / 2] >> (g % 2 ? 4 : 0) & 15) + 1;
}

void janas_iq3t_dequantize(const struct janas_block_iq3t *x, float *y, size_t n)
{
    for (size_t b = 0; b < n / JANAS_QK; b++) {
        float d = janas_fp16_to_fp32(x[b].d);
        for (int g = 0; g < 8; g++, y += 32) {
            /* as quant.c janas_iq3xxs_dequantize (ggml's) */
            float db = d * (0.5f + (float)((t_scale(&x[b], g) - 1) / 2)) * 0.5f;
            for (int e = 0; e < 32; e++) {
                int v = t_value(&x[b], g, e);
                y[e] = db * (float)(v < 0 ? -v : v) * (v < 0 ? -1.0f : 1.0f);
            }
        }
    }
}

float janas_iq3t_dot_ref(const struct janas_block_iq3t *w,
                         const struct janas_block_q8k *x, size_t nb)
{
    float acc = 0.0f;
    for (size_t b = 0; b < nb; b++) {
        int32_t sumi = 0;
        for (int g = 0; g < 8; g++) {
            int32_t s = 0;
            for (int e = 0; e < 32; e++)
                s += t_value(&w[b], g, e) * x[b].qs[32 * g + e];
            sumi += t_scale(&w[b], g) * s;
        }
        acc =
            fmaf(janas_fp16_to_fp32(w[b].d) * 0.25f * x[b].d, (float)sumi, acc);
    }
    return acc;
}

void janas_iq3ts_dequantize(const struct janas_block_iq3t *x, float *y,
                            size_t n)
{
    for (size_t b = 0; b < n / JANAS_QK; b++) {
        float d = janas_fp16_to_fp32(x[b].d);
        for (int g = 0; g < 8; g++, y += 32) {
            /* as quant.c janas_iq3s_dequantize */
            float db = d * (float)t_scale(&x[b], g);
            for (int e = 0; e < 32; e++)
                y[e] = db * (float)t_value_of(&x[b], g, e, MAG_S);
        }
    }
}

float janas_iq3ts_dot_ref(const struct janas_block_iq3t *w,
                          const struct janas_block_q8k *x, size_t nb)
{
    float acc = 0.0f;
    for (size_t b = 0; b < nb; b++) {
        int32_t sumi = 0;
        for (int g = 0; g < 8; g++) {
            int32_t s = 0;
            for (int e = 0; e < 32; e++)
                s += t_value_of(&w[b], g, e, MAG_S) * x[b].qs[32 * g + e];
            sumi += t_scale(&w[b], g) * s;
        }
        acc = fmaf(janas_fp16_to_fp32(w[b].d) * x[b].d, (float)sumi, acc);
    }
    return acc;
}
