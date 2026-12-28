/* SPDX-License-Identifier: GPL-3.0-or-later
   Copyright (C) 2026 Maurizio Cammalleri */
/*
 * quant_iq2t.c - IQ2_T, IQ2_XXS, IQ2_XS and IQ2_S without their grids
 * (quant.h): the making over, the floats and the portable product. The
 * three grids hold eight magnitudes each of 8, 25 and 43, signed weight by
 * weight; the CPU's kernels looked them up a group of eight at a time and
 * read 19-21 GB/s of weights on 12 threads of a Core Ultra 9 185H, 66-77
 * billion weights a second (11 Dec 2026). IQ2_T keeps a weight's magnitude
 * as a code of two bits and its sign as a bit: 108 bytes for 66, 74 or 82,
 * the same weights, so the kernels (quant_dotn.h iq2t_*) give the same sums
 * and bits.
 */
#include "quant.h"
#include "iq2s_grid.h"
#include "iq2xs_grid.h"
#include "iq2xxs_grid.h"

#include <math.h>
#include <string.h>
#if defined(__x86_64__)
#include <immintrin.h>
#elif defined(__aarch64__)
#include <arm_neon.h>
#endif

/* sub-group l (0-31) of an IQ2 block: its grid entry (eight magnitudes),
   its signs (bit j for weight j), its s (quant.c iq2_sub's, 4 bits) */
static void sub(int type, const void *blk, int l, uint64_t *grid,
                uint32_t *signs, int *s)
{
    int g = l / 4, k = l % 4;
    if (type == JANAS_IQ2_XXS) {
        const struct janas_block_iq2xxs *w = blk;
        uint32_t aux[2];
        memcpy(aux, w->qs + 4 * g, 8);
        *grid = iq2xxs_grid[aux[0] >> 8 * k & 255];
        uint32_t i = aux[1] >> 7 * k & 127;
        *signs = i | (uint32_t)__builtin_parity(i) << 7;
        *s = (int)(aux[1] >> 28);
    } else if (type == JANAS_IQ2_XS) {
        const struct janas_block_iq2xs *w = blk;
        uint32_t q = w->qs[4 * g + k], i = q >> 9;
        *grid = iq2xs_grid[q & 511];
        *signs = i | (uint32_t)__builtin_parity(i) << 7;
        *s = w->scales[g] >> 4 * (k / 2) & 15;
    } else {
        const struct janas_block_iq2s *w = blk;
        *grid = iq2s_grid[w->qs[4 * g + k] |
                          ((uint32_t)w->qh[g] << (8 - 2 * k) & 0x300)];
        *signs = w->qs[32 + 4 * g + k];
        *s = w->scales[g] >> 4 * (k / 2) & 15;
    }
}

static size_t block_size(int type)
{
    return type == JANAS_IQ2_XXS  ? sizeof(struct janas_block_iq2xxs)
           : type == JANAS_IQ2_XS ? sizeof(struct janas_block_iq2xs)
                                  : sizeof(struct janas_block_iq2s);
}

/* a magnitude's code: 8 0, 25 1, 43 2 */
static int code(int v)
{
    return v == 8 ? 0 : v == 25 ? 1 : 2;
}

/* code 3, which no conversion writes, is 0 here as in the vector paths:
   MAG[3] was read one past the array (review of 15 Dec 2026, file 7 #1) */
static const int MAG[4] = {8, 25, 43, 0};

static void to_iq2t_ref(int type, const void *src, struct janas_block_iq2t *dst,
                        size_t n)
{
    const uint8_t *b8 = src;
    for (size_t b = 0; b < n; b++, b8 += block_size(type)) {
        struct janas_block_iq2t *y = &dst[b];
        memset(y, 0, sizeof(*y));
        for (int l = 0; l < 32; l++) {
            uint64_t grid;
            uint32_t signs;
            int s;
            sub(type, b8, l, &grid, &signs, &s);
            y->sg[l] = (uint8_t)signs;
            /* the scale of weights 16 (l / 2) on: the same for both
               sub-groups of eight */
            if (l % 2 == 0)
                y->sc[l / 4] |= (uint8_t)(s << (4 * (l / 2 % 2)));
            for (int j = 0; j < 8; j++) {
                int i = 8 * l + j, h = i / 128, r = i % 128;
                int c = code((int)(grid >> 8 * j & 0xff));
                y->qs[32 * h + r % 32] |= (uint8_t)(c << (2 * (r / 32)));
            }
        }
        memcpy(&y->d, b8, 2);
    }
}

#if defined(__x86_64__)
/* the same with AVX2: a group of 32 weights is its four grid entries, each
   magnitude's code (v > 8) + (v > 25), and a half's 32 bytes the codes of
   weights l, 32 + l, 64 + l and 96 + l shifted together */
__attribute__((target("avx2"))) static void
to_iq2t_avx2(int type, const void *src, struct janas_block_iq2t *dst, size_t n)
{
    const uint8_t *b8 = src;
    const __m256i v8 = _mm256_set1_epi8(8), v25 = _mm256_set1_epi8(25);
    for (size_t b = 0; b < n; b++, b8 += block_size(type)) {
        struct janas_block_iq2t *y = &dst[b];
        memset(y->sc, 0, sizeof(y->sc));
        __m256i c[8];
        for (int g = 0; g < 8; g++) {
            uint64_t e[4];
            for (int k = 0; k < 4; k++) {
                uint32_t signs;
                int s, l = 4 * g + k;
                sub(type, b8, l, &e[k], &signs, &s);
                y->sg[l] = (uint8_t)signs;
                if (k % 2 == 0)
                    y->sc[g] |= (uint8_t)(s << (4 * (k / 2)));
            }
            __m256i v = _mm256_setr_epi64x((long long)e[0], (long long)e[1],
                                           (long long)e[2], (long long)e[3]);
            /* magnitudes below 128: a signed compare is right */
            c[g] = _mm256_sub_epi8(_mm256_setzero_si256(),
                                   _mm256_add_epi8(_mm256_cmpgt_epi8(v, v8),
                                                   _mm256_cmpgt_epi8(v, v25)));
        }
        for (int h = 0; h < 2; h++) {
            __m256i q = _mm256_or_si256(
                _mm256_or_si256(c[4 * h], _mm256_slli_epi16(c[4 * h + 1], 2)),
                _mm256_or_si256(_mm256_slli_epi16(c[4 * h + 2], 4),
                                _mm256_slli_epi16(c[4 * h + 3], 6)));
            _mm256_storeu_si256((__m256i *)(y->qs + 32 * h), q);
        }
        memcpy(&y->d, b8, 2);
        y->pad = 0;
    }
}
#endif

#if defined(__aarch64__)
/* the same with NEON, as the AVX2 version */
static void to_iq2t_neon(int type, const void *src,
                         struct janas_block_iq2t *dst, size_t n)
{
    const uint8_t *b8 = src;
    const uint8x16_t v8 = vdupq_n_u8(8), v25 = vdupq_n_u8(25),
                     zero = vdupq_n_u8(0);
    for (size_t b = 0; b < n; b++, b8 += block_size(type)) {
        struct janas_block_iq2t *y = &dst[b];
        memset(y->sc, 0, sizeof(y->sc));
        uint8x16_t c[8][2];
        for (int g = 0; g < 8; g++) {
            uint64_t e[4];
            for (int k = 0; k < 4; k++) {
                uint32_t signs;
                int s, l = 4 * g + k;
                sub(type, b8, l, &e[k], &signs, &s);
                y->sg[l] = (uint8_t)signs;
                if (k % 2 == 0)
                    y->sc[g] |= (uint8_t)(s << (4 * (k / 2)));
            }
            for (int p = 0; p < 2; p++) {
                uint8x16_t v =
                    vcombine_u8(vcreate_u8(e[2 * p]), vcreate_u8(e[2 * p + 1]));
                c[g][p] =
                    vsubq_u8(zero, vaddq_u8(vcgtq_u8(v, v8), vcgtq_u8(v, v25)));
            }
        }
        for (int h = 0; h < 2; h++)
            for (int p = 0; p < 2; p++) {
                uint8x16_t q = vorrq_u8(
                    vorrq_u8(c[4 * h][p], vshlq_n_u8(c[4 * h + 1][p], 2)),
                    vorrq_u8(vshlq_n_u8(c[4 * h + 2][p], 4),
                             vshlq_n_u8(c[4 * h + 3][p], 6)));
                vst1q_u8(y->qs + 32 * h + 16 * p, q);
            }
        memcpy(&y->d, b8, 2);
        y->pad = 0;
    }
}
#endif

void janas_iq2_to_iq2t(int type, const void *src, struct janas_block_iq2t *dst,
                       size_t n)
{
#if defined(__x86_64__)
    if (__builtin_cpu_supports("avx2")) {
        to_iq2t_avx2(type, src, dst, n);
        return;
    }
#elif defined(__aarch64__)
    to_iq2t_neon(type, src, dst, n);
    return;
#endif
    to_iq2t_ref(type, src, dst, n);
}

/* weight i's magnitude, sign and its group of 16's 2 s + 1 */
static int mag_at(const struct janas_block_iq2t *w, int i)
{
    int h = i / 128, r = i % 128;
    return MAG[w->qs[32 * h + r % 32] >> (2 * (r / 32)) & 3];
}

static int neg_at(const struct janas_block_iq2t *w, int i)
{
    return w->sg[i / 8] >> (i % 8) & 1;
}

static int scale_at(const struct janas_block_iq2t *w, int i)
{
    int k = i / 16;
    return 2 * (w->sc[k / 2] >> (4 * (k % 2)) & 15) + 1;
}

void janas_iq2t_dequantize(const struct janas_block_iq2t *x, float *y, size_t n)
{
    for (size_t b = 0; b < n / JANAS_QK; b++) {
        float d = janas_fp16_to_fp32(x[b].d);
        for (int i = 0; i < JANAS_QK; i++, y++) {
            /* as quant.c janas_iq2_dequantize (ggml's): d (0.5 + s) / 4 */
            float dl =
                d * (0.5f + (float)((scale_at(&x[b], i) - 1) / 2)) * 0.25f;
            *y = dl * (float)mag_at(&x[b], i) *
                 (neg_at(&x[b], i) ? -1.0f : 1.0f);
        }
    }
}

float janas_iq2t_dot_ref(const struct janas_block_iq2t *w,
                         const struct janas_block_q8k *x, size_t nb)
{
    float acc = 0.0f;
    for (size_t b = 0; b < nb; b++) {
        int32_t sumi = 0;
        for (int k = 0; k < JANAS_QK / 16; k++) {
            int s = 0;
            for (int i = 16 * k; i < 16 * k + 16; i++) {
                int v = mag_at(&w[b], i);
                s += (neg_at(&w[b], i) ? -v : v) * x[b].qs[i];
            }
            sumi += scale_at(&w[b], 16 * k) * s;
        }
        acc = fmaf(janas_fp16_to_fp32(w[b].d) * 0.125f * x[b].d, (float)sumi,
                   acc);
    }
    return acc;
}
