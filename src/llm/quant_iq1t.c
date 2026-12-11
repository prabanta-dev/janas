/* SPDX-License-Identifier: GPL-3.0-or-later
   Copyright (C) 2026 Maurizio Cammalleri */
/*
 * quant_iq1t.c - IQ1_T, IQ1_M without its grid (quant.h): the making over,
 * the floats and the portable product. IQ1_M's 2048 grid entries are eight
 * levels each of -1, 0 and 1, so a weight's level fits two bits; IQ1_M
 * keeps eleven bits for eight weights and a table, which the CPU reads a
 * group at a time - on a Core Ultra 9 185H its kernel read 11 GB/s of
 * weights on 12 threads where Q2_K's, two bits a weight, read 49 (11 Dec
 * 2026). IQ1_T is 76 bytes for IQ1_M's 56, the same weights: the kernels
 * (quant_dotn.h iq1t_*) give the same sums, so the same bits.
 */
#include "quant.h"
#include "iq1s_grid.h"

#include <math.h>
#include <string.h>
#if defined(__x86_64__)
#include <immintrin.h>
#elif defined(__aarch64__)
#include <arm_neon.h>
#endif

/* IQ1_M's block's d as fp16, from the top nibbles of its scale words */
static uint16_t scales_d16(const uint8_t *scales)
{
    uint16_t sc[4];
    memcpy(sc, scales, 8);
    return (uint16_t)((sc[0] >> 12) | ((sc[1] >> 8) & 0x00f0) |
                      ((sc[2] >> 4) & 0x0f00) | (sc[3] & 0xf000));
}

/* sub-group l's 2 s + 1 (IQ1_M's and IQ1_T's) */
static int sub_scale(const uint8_t *scales, int l)
{
    int g = l / 4, k = l % 4;
    uint16_t sc;
    memcpy(&sc, scales + 2 * (g / 2), 2);
    return 2 * (sc >> (6 * (g % 2) + 3 * (k / 2)) & 7) + 1;
}

/* weight i's level + 1 (0-2) in an IQ1_T block */
static int code_at(const struct janas_block_iq1t *w, int i)
{
    int h = i / 128, r = i % 128;
    return w->qs[32 * h + r % 32] >> (2 * (r / 32)) & 3;
}

static void to_iq1t_ref(const struct janas_block_iq1m *src,
                        struct janas_block_iq1t *dst, size_t n)
{
    for (size_t b = 0; b < n; b++) {
        const struct janas_block_iq1m *x = &src[b];
        struct janas_block_iq1t *y = &dst[b];
        memset(y->qs, 0, sizeof(y->qs));
        y->neg = 0;
        for (int l = 0; l < 32; l++) {
            int g = l / 4, k = l % 4;
            uint8_t qh = x->qh[2 * g + k / 2];
            uint32_t idx =
                x->qs[4 * g + k] | ((uint32_t)qh << (k % 2 ? 4 : 8) & 0x700);
            uint64_t grid = iq1s_grid[idx];
            if (qh >> (k % 2 ? 7 : 3) & 1)
                y->neg |= 1u << l;
            for (int j = 0; j < 8; j++) {
                int i = 8 * l + j, h = i / 128, r = i % 128;
                int c = (int8_t)(grid >> 8 * j & 0xff) + 1;
                y->qs[32 * h + r % 32] |= (uint8_t)(c << (2 * (r / 32)));
            }
        }
        memcpy(y->scales, x->scales, sizeof(y->scales));
    }
}

#if defined(__x86_64__)
/* the same with AVX2: a group of 32 weights is its four grid entries plus
   one (the codes, a byte each, in order), and a half's 32 bytes the
   codes of weights l, 32 + l, 64 + l and 96 + l shifted together */
__attribute__((target("avx2"))) static void
to_iq1t_avx2(const struct janas_block_iq1m *src, struct janas_block_iq1t *dst,
             size_t n)
{
    const __m256i one = _mm256_set1_epi8(1);
    for (size_t b = 0; b < n; b++) {
        const struct janas_block_iq1m *x = &src[b];
        struct janas_block_iq1t *y = &dst[b];
        uint32_t neg = 0;
        __m256i c[8];
        for (int g = 0; g < 8; g++) {
            uint64_t e[4];
            for (int k = 0; k < 4; k++) {
                uint8_t qh = x->qh[2 * g + k / 2];
                uint32_t idx = x->qs[4 * g + k] |
                               ((uint32_t)qh << (k % 2 ? 4 : 8) & 0x700);
                e[k] = iq1s_grid[idx];
                neg |= (uint32_t)(qh >> (k % 2 ? 7 : 3) & 1) << (4 * g + k);
            }
            c[g] = _mm256_add_epi8(
                _mm256_setr_epi64x((long long)e[0], (long long)e[1],
                                   (long long)e[2], (long long)e[3]),
                one);
        }
        for (int h = 0; h < 2; h++) {
            __m256i q = _mm256_or_si256(
                _mm256_or_si256(c[4 * h], _mm256_slli_epi16(c[4 * h + 1], 2)),
                _mm256_or_si256(_mm256_slli_epi16(c[4 * h + 2], 4),
                                _mm256_slli_epi16(c[4 * h + 3], 6)));
            _mm256_storeu_si256((__m256i *)(y->qs + 32 * h), q);
        }
        y->neg = neg;
        memcpy(y->scales, x->scales, sizeof(y->scales));
    }
}
#endif

#if defined(__aarch64__)
/* the same with NEON, as the AVX2 version: a group's four grid entries
   plus one, two vectors of 16 codes, and a half's codes shifted together */
static void to_iq1t_neon(const struct janas_block_iq1m *src,
                         struct janas_block_iq1t *dst, size_t n)
{
    const uint8x16_t one = vdupq_n_u8(1);
    for (size_t b = 0; b < n; b++) {
        const struct janas_block_iq1m *x = &src[b];
        struct janas_block_iq1t *y = &dst[b];
        uint32_t neg = 0;
        uint8x16_t c[8][2];
        for (int g = 0; g < 8; g++) {
            uint64_t e[4];
            for (int k = 0; k < 4; k++) {
                uint8_t qh = x->qh[2 * g + k / 2];
                uint32_t idx = x->qs[4 * g + k] |
                               ((uint32_t)qh << (k % 2 ? 4 : 8) & 0x700);
                e[k] = iq1s_grid[idx];
                neg |= (uint32_t)(qh >> (k % 2 ? 7 : 3) & 1) << (4 * g + k);
            }
            c[g][0] =
                vaddq_u8(vcombine_u8(vcreate_u8(e[0]), vcreate_u8(e[1])), one);
            c[g][1] =
                vaddq_u8(vcombine_u8(vcreate_u8(e[2]), vcreate_u8(e[3])), one);
        }
        for (int h = 0; h < 2; h++)
            for (int p = 0; p < 2; p++) {
                uint8x16_t q = vorrq_u8(
                    vorrq_u8(c[4 * h][p], vshlq_n_u8(c[4 * h + 1][p], 2)),
                    vorrq_u8(vshlq_n_u8(c[4 * h + 2][p], 4),
                             vshlq_n_u8(c[4 * h + 3][p], 6)));
                vst1q_u8(y->qs + 32 * h + 16 * p, q);
            }
        y->neg = neg;
        memcpy(y->scales, x->scales, sizeof(y->scales));
    }
}
#endif

void janas_iq1m_to_iq1t(const struct janas_block_iq1m *src,
                        struct janas_block_iq1t *dst, size_t n)
{
#if defined(__x86_64__)
    if (__builtin_cpu_supports("avx2")) {
        to_iq1t_avx2(src, dst, n);
        return;
    }
#elif defined(__aarch64__)
    to_iq1t_neon(src, dst, n);
    return;
#endif
    to_iq1t_ref(src, dst, n);
}

void janas_iq1t_dequantize(const struct janas_block_iq1t *x, float *y, size_t n)
{
    for (size_t b = 0; b < n / JANAS_QK; b++) {
        float d = janas_fp16_to_fp32(scales_d16(x[b].scales));
        for (int l = 0; l < 32; l++, y += 8) {
            /* as IQ1_M's (ggml's dequantize_row_iq1_m) */
            float dl = d * (float)sub_scale(x[b].scales, l),
                  delta = x[b].neg >> l & 1 ? -0.125f : 0.125f;
            for (int j = 0; j < 8; j++)
                y[j] = dl * ((float)(code_at(&x[b], 8 * l + j) - 1) + delta);
        }
    }
}

float janas_iq1t_dot_ref(const struct janas_block_iq1t *w,
                         const struct janas_block_q8k *x, size_t nb)
{
    float acc = 0.0f;
    for (size_t b = 0; b < nb; b++) {
        int32_t sumi = 0;
        for (int l = 0; l < 32; l++) {
            int s = 0, sh = w[b].neg >> l & 1 ? -1 : 1;
            for (int j = 0; j < 8; j++)
                s += (8 * (code_at(&w[b], 8 * l + j) - 1) + sh) *
                     x[b].qs[8 * l + j];
            sumi += sub_scale(w[b].scales, l) * s;
        }
        acc =
            fmaf(janas_fp16_to_fp32(scales_d16(w[b].scales)) * 0.125f * x[b].d,
                 (float)sumi, acc);
    }
    return acc;
}
