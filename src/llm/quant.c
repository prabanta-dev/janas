/* SPDX-License-Identifier: GPL-3.0-or-later
   Copyright (C) 2026 Maurizio Cammalleri */
/*
 * quant.c - quantized block formats and dot-product kernels (see quant.h).
 */
#include "quant.h"
#include "common/aligned.h"
#include "sparse_probe.h"
#include "quant_q6kp.h"
#include "vmath.h"
#include "iq3s_grid.h"
#include "iq1s_grid.h"
#include "iq2s_grid.h"
#include "iq2xs_grid.h"
#include "iq2xxs_grid.h"
#include "iq3xxs_grid.h"

#include <stdatomic.h>
#include <math.h>
#include <pthread.h>
#include <stddef.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#if defined(__x86_64__)
#include <immintrin.h>
#endif

float janas_fp16_to_fp32(uint16_t h)
{
    uint32_t sign = (uint32_t)(h & 0x8000) << 16;
    uint32_t exp = (h >> 10) & 0x1f;
    uint32_t mant = h & 0x3ff;
    uint32_t bits;

    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else { /* subnormal: normalise */
            exp = 127 - 15 + 1;
            while (!(mant & 0x400)) {
                mant <<= 1;
                exp--;
            }
            bits = sign | (exp << 23) | ((mant & 0x3ff) << 13);
        }
    } else if (exp == 0x1f) {
        bits = sign | 0x7f800000 | (mant << 13);
    } else {
        bits = sign | ((exp + 127 - 15) << 23) | (mant << 13);
    }
    float f;
    memcpy(&f, &bits, sizeof(f));
    return f;
}

uint16_t janas_fp32_to_fp16(float f)
{
    uint32_t x;
    memcpy(&x, &f, sizeof(x));
    uint32_t sign = (x >> 16) & 0x8000;
    int32_t exp = (int32_t)((x >> 23) & 0xff) - 127 + 15;
    uint32_t mant = x & 0x7fffff;

    if (((x >> 23) & 0xff) == 0xff) /* inf or nan */
        return (uint16_t)(sign | 0x7c00 | (mant ? 0x200 : 0));
    if (exp >= 0x1f)
        return (uint16_t)(sign | 0x7c00);
    if (exp <= 0) {
        if (exp < -10)
            return (uint16_t)sign;
        mant |= 0x800000;
        uint32_t shift = (uint32_t)(14 - exp);
        uint32_t half = mant >> shift;
        uint32_t rem = mant & ((1u << shift) - 1);
        uint32_t mid = 1u << (shift - 1);
        if (rem > mid || (rem == mid && (half & 1)))
            half++;
        return (uint16_t)(sign | half);
    }
    uint32_t half = sign | ((uint32_t)exp << 10) | (mant >> 13);
    uint32_t rem = mant & 0x1fff;
    if (rem > 0x1000 || (rem == 0x1000 && (half & 1)))
        half++; /* may carry into the exponent, which is correct rounding */
    return (uint16_t)half;
}

const int8_t janas_mxfp4_values[16] = {0, 1,  2,  3,  4,  6,  8,  12,
                                       0, -1, -2, -3, -4, -6, -8, -12};

float janas_e8m0_half(uint8_t e)
{
    uint32_t bits = e < 2 ? 0x00200000u << e : (uint32_t)(e - 1) << 23;
    float f;
    memcpy(&f, &bits, sizeof(f));
    return f;
}

static float ue4m3_value(uint8_t x)
{
    if (x == 0 || x == 0x7F)
        return 0.0f;
    int e = (x >> 3) & 15, man = x & 7;
    float raw = e == 0 ? ldexpf((float)man, -9)
                       : ldexpf(1.0f + (float)man / 8.0f, e - 7);
    return raw * 0.5f;
}

/* all 256 bytes' values, made once */
static float ue4m3_tab[256];
static pthread_once_t ue4m3_once = PTHREAD_ONCE_INIT;
static void ue4m3_init(void)
{
    for (int i = 0; i < 256; i++)
        ue4m3_tab[i] = ue4m3_value((uint8_t)i);
}

float janas_ue4m3_half(uint8_t x)
{
    pthread_once(&ue4m3_once, ue4m3_init);
    return ue4m3_tab[x];
}

int janas_mxfp4_to_q8_0(const uint8_t *in, struct janas_block_q8_0 *out,
                        size_t n, size_t *tiny)
{
    const int8_t *kv = janas_mxfp4_values;
    for (size_t b = 0; b < n; b++) {
        const uint8_t *x = in + b * JANAS_MXFP4_BLOCK;
        int p = (int)x[0] - 128; /* the block's power of two */
        if (x[0] == 0xFF || p > 15)
            return -1;
        /* fp16 of 2^p: normal from 2^-14, subnormal down to 2^-24 */
        uint16_t d = p >= -14   ? (uint16_t)((p + 15) << 10)
                     : p >= -24 ? (uint16_t)(1u << (p + 24))
                                : 0;
        if (!d)
            ++*tiny;
        out[b].d = d;
        for (int j = 0; j < 16; j++) {
            out[b].qs[j] = d ? kv[x[1 + j] & 15] : 0;
            out[b].qs[j + 16] = d ? kv[x[1 + j] >> 4] : 0;
        }
    }
    return 0;
}

/* set by float_helpers_init, further down; read by the x86 code alone */
static int use_avx2_fma __attribute__((unused));
static int use_f16c __attribute__((unused));

/* v rounded to the nearest integer and kept within lo..hi, a value with
   no integer (NaN, an infinity, past 2^31) taken to lo - as the x86
   conversion does (INT_MIN, then the clamp): the reference, ARM and x86
   give one result for a block that holds one (review of 15 Dec 2026, #5,
   #6; file 7 #2) */
static inline int sat_round(float v, int lo, int hi)
{
    if (!(v > -2147483648.0f && v < 2147483648.0f))
        return lo;
    long q = lrintf(v);
    return q < lo ? lo : q > hi ? hi : (int)q;
}

/* The eight blocks of 32 (d32, qs32, bsums32) of one block, as the 256
   are made: det, the division-free scale of the _det variant */
static void q8_32_ref(const float *x, struct janas_block_q8k *y, int det)
{
    for (int k = 0; k < 8; k++) {
        const float *xk = x + 32 * k;
        float amax = 0.0f;
        for (int i = 0; i < 32; i++)
            amax = fmaxf(amax, fabsf(xk[i]));
        float d = det ? amax * 0.007874015718698502f : amax / 127.0f;
        float id = d > 0.0f ? (det ? janas_recip_det(d) : 1.0f / d) : 0.0f;
        y->d32[k] = d;
        for (int i = 0; i < 32; i++)
            y->qs32[32 * k + i] = (int8_t)sat_round(xk[i] * id, -127, 127);
    }
    for (int g = 0; g < JANAS_QK / 16; g++) {
        int s = 0;
        for (int i = 0; i < 16; i++)
            s += y->qs32[g * 16 + i];
        y->bsums32[g] = (int16_t)s;
    }
}

static void q8k_quantize_ref(const float *x, struct janas_block_q8k *y,
                             size_t n)
{
    for (size_t b = 0; b < n / JANAS_QK; b++, x += JANAS_QK) {
        float amax = 0.0f;
        for (int i = 0; i < JANAS_QK; i++)
            if (fabsf(x[i]) > amax)
                amax = fabsf(x[i]);
        float d = amax / 127.0f;
        float id = d > 0.0f ? 1.0f / d : 0.0f;
        y[b].d = d;
        for (int i = 0; i < JANAS_QK; i++)
            y[b].qs[i] = (int8_t)sat_round(x[i] * id, -127, 127);
        for (int g = 0; g < JANAS_QK / 16; g++) {
            int s = 0;
            for (int i = 0; i < 16; i++)
                s += y[b].qs[g * 16 + i];
            y[b].bsums[g] = (int16_t)s;
        }
        for (int k = 0; k < JANAS_QK / 32; k++)
            y[b].bsums2[k] =
                (int16_t)(y[b].bsums[2 * k] + y[b].bsums[2 * k + 1]);
        q8_32_ref(x, &y[b], 0);
    }
}

static void q8k_quantize_det_ref(const float *x, struct janas_block_q8k *y,
                                 size_t n)
{
    for (size_t b = 0; b < n / JANAS_QK; b++, x += JANAS_QK) {
        float amax = 0.0f;
        for (int i = 0; i < JANAS_QK; i++)
            amax = fmaxf(amax, fabsf(x[i]));
        /* amax / 127 and its reciprocal without a division */
        float d = amax * 0.007874015718698502f;
        float id = d > 0.0f ? janas_recip_det(d) : 0.0f;
        y[b].d = d;
        for (int i = 0; i < JANAS_QK; i++)
            y[b].qs[i] = (int8_t)sat_round(x[i] * id, -127, 127);
        for (int g = 0; g < JANAS_QK / 16; g++) {
            int s = 0;
            for (int i = 0; i < 16; i++)
                s += y[b].qs[g * 16 + i];
            y[b].bsums[g] = (int16_t)s;
        }
        for (int k = 0; k < JANAS_QK / 32; k++)
            y[b].bsums2[k] =
                (int16_t)(y[b].bsums[2 * k] + y[b].bsums[2 * k + 1]);
        q8_32_ref(x, &y[b], 1);
    }
}

#if defined(__x86_64__)
/*
 * The same, eight lanes at a time, and bit for bit the same answer. The
 * largest absolute value is a maximum, which is exact and does not care in
 * what order it is taken; d and its reciprocal stay the two scalar
 * operations they were; and _mm256_cvtps_epi32 rounds to nearest with ties
 * to even, which is what lrintf and nearbyintf do in the default rounding
 * mode. Worth doing because this runs on one thread while the eleven others
 * wait for it: on an activation of 4096 values it measured 6.83 us, one
 * third of a millisecond a token.
 */
__attribute__((target("avx2,fma"))) static float q8k_amax(const float *x)
{
    const __m256 mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fffffff));
    __m256 a = _mm256_setzero_ps();
    /* the value first: max takes its second operand on a NaN, so a NaN is
       skipped as the reference's comparison skips it (#5) */
    for (int i = 0; i < JANAS_QK; i += 8)
        a = _mm256_max_ps(_mm256_and_ps(_mm256_loadu_ps(x + i), mask), a);
    __m128 m =
        _mm_max_ps(_mm256_castps256_ps128(a), _mm256_extractf128_ps(a, 1));
    m = _mm_max_ps(m, _mm_movehl_ps(m, m));
    m = _mm_max_ss(m, _mm_shuffle_ps(m, m, 1));
    return _mm_cvtss_f32(m);
}

/* groups of 16 values to 8 bits with the reciprocal id of their scale,
   and their sums */
__attribute__((target("avx2,fma"))) static void
q8_groups_avx2(const float *x, int8_t *qs, int16_t *bsums, int groups, float id)
{
    const __m256i lo = _mm256_set1_epi32(-127), hi = _mm256_set1_epi32(127);
    const __m256 vid = _mm256_set1_ps(id);
    for (int g = 0; g < groups; g++) {
        __m256i i0 =
            _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(x + g * 16), vid));
        __m256i i1 = _mm256_cvtps_epi32(
            _mm256_mul_ps(_mm256_loadu_ps(x + g * 16 + 8), vid));
        i0 = _mm256_min_epi32(_mm256_max_epi32(i0, lo), hi);
        i1 = _mm256_min_epi32(_mm256_max_epi32(i1, lo), hi);
        __m256i s = _mm256_add_epi32(i0, i1);
        __m128i h = _mm_add_epi32(_mm256_castsi256_si128(s),
                                  _mm256_extracti128_si256(s, 1));
        h = _mm_add_epi32(h, _mm_shuffle_epi32(h, 0x4e));
        h = _mm_add_epi32(h, _mm_shuffle_epi32(h, 0xb1));
        bsums[g] = (int16_t)_mm_cvtsi128_si32(h);
        /* packs leaves the two halves lane by lane: 0,2,1,3 puts them back */
        __m256i p = _mm256_permute4x64_epi64(_mm256_packs_epi32(i0, i1), 0xd8);
        _mm_storeu_si128((__m128i *)(qs + g * 16),
                         _mm_packs_epi16(_mm256_castsi256_si128(p),
                                         _mm256_extracti128_si256(p, 1)));
    }
}

/* the largest absolute value of 32 */
__attribute__((target("avx2,fma"))) static float q8_amax32(const float *x)
{
    const __m256 mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fffffff));
    __m256 a = _mm256_and_ps(_mm256_loadu_ps(x), mask);
    for (int i = 8; i < 32; i += 8)
        a = _mm256_max_ps(a, _mm256_and_ps(_mm256_loadu_ps(x + i), mask));
    __m128 m =
        _mm_max_ps(_mm256_castps256_ps128(a), _mm256_extractf128_ps(a, 1));
    m = _mm_max_ps(m, _mm_movehl_ps(m, m));
    m = _mm_max_ss(m, _mm_shuffle_ps(m, m, 1));
    return _mm_cvtss_f32(m);
}

/* One block: the 256 with the scale whose reciprocal is id, and the
   eight blocks of 32, as q8_32_ref */
__attribute__((target("avx2,fma"))) static void
q8k_block_avx2(const float *x, struct janas_block_q8k *y, float id, int det)
{
    q8_groups_avx2(x, y->qs, y->bsums, JANAS_QK / 16, id);
    __m128i lo = _mm_loadu_si128((const __m128i *)y->bsums),
            hi = _mm_loadu_si128((const __m128i *)(y->bsums + 8));
    _mm_storeu_si128((__m128i *)y->bsums2, _mm_hadd_epi16(lo, hi));
    for (int k = 0; k < 8; k++) {
        float amax = q8_amax32(x + 32 * k);
        float d = det ? amax * 0.007874015718698502f : amax / 127.0f;
        y->d32[k] = d;
        q8_groups_avx2(x + 32 * k, y->qs32 + 32 * k, y->bsums32 + 2 * k, 2,
                       d > 0.0f ? (det ? janas_recip_det(d) : 1.0f / d) : 0.0f);
    }
}

__attribute__((target("avx2,fma"))) static void
q8k_quantize_avx2(const float *x, struct janas_block_q8k *y, size_t n)
{
    for (size_t b = 0; b < n / JANAS_QK; b++, x += JANAS_QK) {
        float amax = q8k_amax(x);
        float d = amax / 127.0f;
        y[b].d = d;
        q8k_block_avx2(x, &y[b], d > 0.0f ? 1.0f / d : 0.0f, 0);
    }
}

__attribute__((target("avx2,fma"))) static void
q8k_quantize_det_avx2(const float *x, struct janas_block_q8k *y, size_t n)
{
    for (size_t b = 0; b < n / JANAS_QK; b++, x += JANAS_QK) {
        float d = q8k_amax(x) * 0.007874015718698502f;
        y[b].d = d;
        q8k_block_avx2(x, &y[b], d > 0.0f ? janas_recip_det(d) : 0.0f, 1);
    }
}
#endif

static void q8k_quantize_whole(const float *x, struct janas_block_q8k *y,
                               size_t n)
{
#if defined(__x86_64__)
    if (use_avx2_fma) {
        q8k_quantize_avx2(x, y, n);
        return;
    }
#endif
    q8k_quantize_ref(x, y, n);
}

static void q8k_quantize_det_whole(const float *x, struct janas_block_q8k *y,
                                   size_t n)
{
#if defined(__x86_64__)
    if (use_avx2_fma) {
        q8k_quantize_det_avx2(x, y, n);
        return;
    }
#endif
    q8k_quantize_det_ref(x, y, n);
}

/* n values in whole groups, then what is left with zeros after it */
static void q8k_quantize_padded(const float *x, struct janas_block_q8k *y,
                                size_t n, int det)
{
    size_t whole = n / JANAS_QK * JANAS_QK;
    if (whole)
        (det ? q8k_quantize_det_whole : q8k_quantize_whole)(x, y, whole);
    if (whole == n)
        return;
    _Alignas(32) float pad[JANAS_QK] = {0};
    memcpy(pad, x + whole, (n - whole) * sizeof(float));
    (det ? q8k_quantize_det_whole
         : q8k_quantize_whole)(pad, y + whole / JANAS_QK, JANAS_QK);
}

void janas_q8k_quantize(const float *x, struct janas_block_q8k *y, size_t n)
{
    x = janas_sparse_probe(x, n); /* off unless asked: sparse_probe.c */
    q8k_quantize_padded(x, y, n, 0);
}

void janas_q8k_quantize_det(const float *x, struct janas_block_q8k *y, size_t n)
{
    x = janas_sparse_probe(x, n);
    q8k_quantize_padded(x, y, n, 1);
}

/* Unpacks the eight 6-bit scales and eight 6-bit mins of a Q4_K block. */
static inline void unpack_scales(const uint8_t *q, uint8_t *sc, uint8_t *m)
{
    for (int j = 0; j < 4; j++) {
        sc[j] = q[j] & 63;
        m[j] = q[j + 4] & 63;
    }
    for (int j = 4; j < 8; j++) {
        sc[j] = (q[j + 4] & 0xf) | ((q[j - 4] >> 6) << 4);
        m[j] = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
    }
}

void janas_q4k_dequantize(const struct janas_block_q4k *x, float *y, size_t n)
{
    for (size_t b = 0; b < n / JANAS_QK; b++) {
        uint8_t sc[8], m[8];
        unpack_scales(x[b].scales, sc, m);
        float d = janas_fp16_to_fp32(x[b].d);
        float dmin = janas_fp16_to_fp32(x[b].dmin);
        for (int s = 0; s < 8; s++) {
            const uint8_t *q = x[b].qs + (s / 2) * 32;
            int shift = (s & 1) * 4;
            for (int l = 0; l < 32; l++)
                *y++ = d * sc[s] * ((q[l] >> shift) & 0xf) - dmin * m[s];
        }
    }
}

/*
 * Affine fit of one sub-block: x ~ a * q - b with q in 0..15, a >= 0 and
 * b >= 0 (Q4_K stores the offset as a subtracted min). Candidate ranges
 * shrink the data range from either end by 0 to shrink 64ths; for each, q
 * is rounded and (a, b) refit by least squares. Returns the squared error
 * of the best candidate.
 */
static double q4k_fit_sub(const float *x, int n, int shrink, float *a_out,
                          float *b_out)
{
    float lo = 0.0f, hi = x[0];
    for (int i = 0; i < n; i++) {
        if (x[i] < lo)
            lo = x[i];
        if (x[i] > hi)
            hi = x[i];
    }
    if (hi < 0.0f)
        hi = 0.0f;
    *a_out = 0.0f;
    *b_out = -lo;
    if (hi - lo <= 0.0f)
        return 0.0;
    double best = INFINITY;
    float step = (hi - lo) / 64.0f;
    for (int i = 0; i <= shrink; i++)
        for (int j = 0; j <= shrink; j++) {
            float l = lo + i * step, h = hi - j * step;
            if (h <= l)
                continue;
            float inv = 15.0f / (h - l);
            /* least squares of x ~ a q + c over the rounded q, c <= 0 */
            double sq = 0, sqq = 0, sx = 0, sqx = 0;
            int qs[64];
            for (int k = 0; k < n; k++) {
                int q = (int)lrintf((x[k] - l) * inv);
                q = q < 0 ? 0 : (q > 15 ? 15 : q);
                qs[k] = q;
                sq += q;
                sqq += (double)q * q;
                sx += x[k];
                sqx += q * (double)x[k];
            }
            double det = n * sqq - sq * sq, a, c;
            if (det <= 0)
                continue;
            a = (n * sqx - sq * sx) / det;
            c = (sx - a * sq) / n;
            if (c > 0) { /* the offset must not be positive: fit a alone */
                c = 0;
                a = sqq > 0 ? sqx / sqq : 0;
            }
            if (a < 0)
                continue;
            double e = 0;
            for (int k = 0; k < n; k++) {
                double d = a * qs[k] + c - x[k];
                e += d * d;
            }
            if (e < best) {
                best = e;
                *a_out = (float)a;
                *b_out = (float)-c;
            }
        }
    return best;
}

static void q4k_quantize(const float *x, struct janas_block_q4k *y, size_t n,
                         int shrink)
{
    for (size_t b = 0; b < n / JANAS_QK; b++, x += JANAS_QK) {
        float a[8], mn[8], amax = 0.0f, bmax = 0.0f;
        for (int s = 0; s < 8; s++) {
            q4k_fit_sub(x + 32 * s, 32, shrink, &a[s], &mn[s]);
            if (a[s] > amax)
                amax = a[s];
            if (mn[s] > bmax)
                bmax = mn[s];
        }
        /* 6-bit scales and mins under the two block factors */
        float d = janas_fp16_to_fp32(janas_fp32_to_fp16(amax / 63.0f));
        float dmin = janas_fp16_to_fp32(janas_fp32_to_fp16(bmax / 63.0f));
        uint8_t sc[8], m[8], q[JANAS_QK];
        for (int s = 0; s < 8; s++) {
            int v = d > 0 ? (int)lrintf(a[s] / d) : 0;
            sc[s] = (uint8_t)(v < 0 ? 0 : (v > 63 ? 63 : v));
            v = dmin > 0 ? (int)lrintf(mn[s] / dmin) : 0;
            m[s] = (uint8_t)(v < 0 ? 0 : (v > 63 ? 63 : v));
        }
        /* alternately: the values under the factors, then the two factors
           by least squares over the whole block, x ~ d (sc q) - dmin m */
        for (int it = 0; it < 3; it++) {
            for (int s = 0; s < 8; s++) {
                float st = d * sc[s], off = dmin * m[s];
                for (int k = 0; k < 32; k++) {
                    int v =
                        st > 0 ? (int)lrintf((x[32 * s + k] + off) / st) : 0;
                    q[32 * s + k] = (uint8_t)(v < 0 ? 0 : (v > 15 ? 15 : v));
                }
            }
            if (it == 2)
                break;
            double suu = 0, suv = 0, svv = 0, sux = 0, svx = 0;
            for (int s = 0; s < 8; s++)
                for (int k = 0; k < 32; k++) {
                    double u = (double)sc[s] * q[32 * s + k], v = -(double)m[s];
                    double xv = x[32 * s + k];
                    suu += u * u;
                    suv += u * v;
                    svv += v * v;
                    sux += u * xv;
                    svx += v * xv;
                }
            double det = suu * svv - suv * suv;
            if (det > 0) {
                double nd = (sux * svv - svx * suv) / det;
                double nm = (svx * suu - sux * suv) / det;
                if (nd > 0 && nm >= 0) {
                    d = janas_fp16_to_fp32(janas_fp32_to_fp16((float)nd));
                    dmin = janas_fp16_to_fp32(janas_fp32_to_fp16((float)nm));
                }
            } else if (suu > 0 && svv == 0) {
                d = janas_fp16_to_fp32(janas_fp32_to_fp16((float)(sux / suu)));
            }
        }
        y[b].d = janas_fp32_to_fp16(d);
        y[b].dmin = janas_fp32_to_fp16(dmin);
        for (int i = 0; i < 4; i++) {
            y[b].scales[i] = (uint8_t)((sc[i] & 63) | ((sc[i + 4] >> 4) << 6));
            y[b].scales[4 + i] =
                (uint8_t)((m[i] & 63) | ((m[i + 4] >> 4) << 6));
            y[b].scales[8 + i] =
                (uint8_t)((sc[i + 4] & 0xf) | ((m[i + 4] & 0xf) << 4));
        }
        for (int s = 0; s < 8; s++)
            for (int k = 0; k < 32; k++) {
                uint8_t *qb = y[b].qs + (s / 2) * 32 + k;
                if (s & 1)
                    *qb = (uint8_t)((*qb & 0x0f) | (q[32 * s + k] << 4));
                else
                    *qb = q[32 * s + k];
            }
    }
}

void janas_q4k_quantize(const float *x, struct janas_block_q4k *y, size_t n)
{
    q4k_quantize(x, y, n, 6);
}

void janas_q4k_quantize_fast(const float *x, struct janas_block_q4k *y,
                             size_t n)
{
    q4k_quantize(x, y, n, 0);
}

float janas_q4k_dot_ref(const struct janas_block_q4k *w,
                        const struct janas_block_q8k *x, size_t nb)
{
    float acc = 0.0f, accm = 0.0f;
    for (size_t b = 0; b < nb; b++) {
        uint8_t sc[8], m[8];
        unpack_scales(w[b].scales, sc, m);
        int32_t sumi = 0, summ = 0;
        for (int s = 0; s < 8; s++) {
            const uint8_t *q = w[b].qs + (s / 2) * 32;
            const int8_t *a = x[b].qs + s * 32;
            int shift = (s & 1) * 4;
            int32_t dot = 0;
            for (int l = 0; l < 32; l++)
                dot += ((q[l] >> shift) & 0xf) * a[l];
            sumi += sc[s] * dot;
            summ += m[s] * (x[b].bsums[2 * s] + x[b].bsums[2 * s + 1]);
        }
        /* the per-block integer-sum scheme (see quant_dotn.h): every
           implementation performs these float operations exactly */
        acc = fmaf(janas_fp16_to_fp32(w[b].d) * x[b].d, (float)sumi, acc);
        accm = fmaf(janas_fp16_to_fp32(w[b].dmin) * x[b].d, (float)summ, accm);
    }
    return acc - accm;
}

/* Value v (0..255) of a Q6_K block, unsigned 0..63. */
static inline int q6k_value(const struct janas_block_q6k *b, int v)
{
    int n = v / 128, part = (v % 128) / 32, l = v % 32;
    const uint8_t *ql = b->ql + 64 * n + (part & 1) * 32;
    const uint8_t *qh = b->qh + 32 * n;
    int low = part < 2 ? (ql[l] & 0xf) : (ql[l] >> 4);
    return low | (((qh[l] >> (2 * part)) & 3) << 4);
}

void janas_q6k_dequantize(const struct janas_block_q6k *x, float *y, size_t n)
{
    for (size_t b = 0; b < n / JANAS_QK; b++) {
        float d = janas_fp16_to_fp32(x[b].d);
        for (int v = 0; v < JANAS_QK; v++)
            *y++ = d * x[b].scales[v / 16] * (q6k_value(&x[b], v) - 32);
    }
}

float janas_q6k_dot_ref(const struct janas_block_q6k *w,
                        const struct janas_block_q8k *x, size_t nb)
{
    float acc = 0.0f;
    for (size_t b = 0; b < nb; b++) {
        int32_t sumi = 0;
        for (int g = 0; g < JANAS_QK / 16; g++) {
            int32_t dot = 0;
            for (int v = 16 * g; v < 16 * g + 16; v++)
                dot += (q6k_value(&w[b], v) - 32) * x[b].qs[v];
            sumi += w[b].scales[g] * dot;
        }
        /* the per-block integer-sum scheme, as for Q4_K */
        acc = fmaf(janas_fp16_to_fp32(w[b].d) * x[b].d, (float)sumi, acc);
    }
    return acc;
}

void janas_q6k_to_planes(const struct janas_block_q6k *src, size_t nb,
                         struct janas_block_q6kp *base, uint8_t *p1,
                         uint8_t *p0)
{
    for (size_t b = 0; b < nb; b++) {
        uint8_t *a1 = p1 + b * JANAS_Q6KP_PLANE;
        uint8_t *a0 = p0 + b * JANAS_Q6KP_PLANE;
        memset(base[b].q, 0, sizeof base[b].q);
        memset(a1, 0, JANAS_Q6KP_PLANE);
        memset(a0, 0, JANAS_Q6KP_PLANE);
        memcpy(base[b].scales, src[b].scales, sizeof src[b].scales);
        base[b].d = src[b].d;
        for (int v = 0; v < JANAS_QK; v++) {
            int sh, i = q6kp_index(v, &sh);
            int q = q6k_value(&src[b], v);
            base[b].q[i] |= (uint8_t)((q >> 4) << sh);
            a1[i] |= (uint8_t)(((q >> 2) & 3) << sh);
            a0[i] |= (uint8_t)((q & 3) << sh);
        }
    }
}

void janas_q6kp_to_q6k(const struct janas_block_q6kp *base, const uint8_t *p1,
                       const uint8_t *p0, size_t nb,
                       struct janas_block_q6k *dst)
{
    for (size_t b = 0; b < nb; b++) {
        const uint8_t *a1 = p1 + b * JANAS_Q6KP_PLANE;
        const uint8_t *a0 = p0 + b * JANAS_Q6KP_PLANE;
        memset(dst[b].ql, 0, sizeof dst[b].ql);
        memset(dst[b].qh, 0, sizeof dst[b].qh);
        memcpy(dst[b].scales, base[b].scales, sizeof base[b].scales);
        dst[b].d = base[b].d;
        for (int v = 0; v < JANAS_QK; v++) {
            int sh, i = q6kp_index(v, &sh);
            int q = (((base[b].q[i] >> sh) & 3) << 4) |
                    (((a1[i] >> sh) & 3) << 2) | ((a0[i] >> sh) & 3);
            int n = v / 128, part = (v % 128) / 32, l = v % 32;
            dst[b].qh[32 * n + l] |= (uint8_t)((q >> 4) << (2 * part));
            uint8_t *ql = dst[b].ql + 64 * n + (part & 1) * 32;
            ql[l] |= (uint8_t)(part < 2 ? (q & 0xf) : ((q & 0xf) << 4));
        }
    }
}

void janas_q6kp_dequantize(const struct janas_block_q6kp *base,
                           const uint8_t *p1, const uint8_t *p0, float *y,
                           size_t n)
{
    int level = p0 ? 3 : p1 ? 2 : 1;
    for (size_t b = 0; b < n / JANAS_QK; b++) {
        float d = janas_fp16_to_fp32(base[b].d) * 0.5f;
        const uint8_t *a1 = p1 ? p1 + b * JANAS_Q6KP_PLANE : NULL;
        const uint8_t *a0 = p0 ? p0 + b * JANAS_Q6KP_PLANE : NULL;
        for (int v = 0; v < JANAS_QK; v++)
            *y++ = d * base[b].scales[v / 16] *
                   (float)(q6kp_value2(&base[b], a1, a0, v, level) - 64);
    }
}

float janas_q6kp_dot_ref(const struct janas_block_q6kp *w, const uint8_t *p1,
                         const uint8_t *p0, const struct janas_block_q8k *x,
                         size_t nb)
{
    int level = p0 ? 3 : p1 ? 2 : 1;
    int shk = level == 3 ? 1 : level == 2 ? 3 : 5;
    int c = level == 3 ? 64 : level == 2 ? 61 : 49;
    float acc = 0.0f;
    for (size_t b = 0; b < nb; b++) {
        const uint8_t *a1 = p1 ? p1 + b * JANAS_Q6KP_PLANE : NULL;
        const uint8_t *a0 = p0 ? p0 + b * JANAS_Q6KP_PLANE : NULL;
        int32_t sumi = 0, off = 0;
        for (int g = 0; g < JANAS_QK / 16; g++) {
            int32_t dot = 0;
            for (int v = 16 * g; v < 16 * g + 16; v++) {
                int sh, i = q6kp_index(v, &sh);
                int q = (w[b].q[i] >> sh) & 3;
                if (level >= 2)
                    q = (q << 2) | ((a1[i] >> sh) & 3);
                if (level >= 3)
                    q = (q << 2) | ((a0[i] >> sh) & 3);
                dot += q * x[b].qs[v];
            }
            sumi += w[b].scales[g] * dot;
            off += w[b].scales[g] * x[b].bsums[g];
        }
        /* the same scheme doubled: at level 3 the Q6_K value, bit for bit.
           A multiply, not a shift: sumi is signed and often negative, and
           shifting that left is undefined. It cannot overflow - at level 3,
           the widest case, |sumi| <= 16 x 128 x (16 x 63 x 127) and twice
           that is a quarter of what an int32 holds. */
        acc = fmaf(janas_fp16_to_fp32(w[b].d) * 0.5f * x[b].d,
                   (float)(sumi * (1 << shk) - c * off), acc);
    }
    return acc;
}

/* Weight v (0..255) of a Q5_K block, 0..31. */
static inline int q5k_value(const struct janas_block_q5k *b, int v)
{
    int s = v / 32, l = v % 32;
    int low = (b->qs[(s / 2) * 32 + l] >> ((s & 1) * 4)) & 0xf;
    return low | (((b->qh[l] >> s) & 1) << 4);
}

void janas_q5k_dequantize(const struct janas_block_q5k *x, float *y, size_t n)
{
    for (size_t b = 0; b < n / JANAS_QK; b++) {
        uint8_t sc[8], m[8];
        unpack_scales(x[b].scales, sc, m);
        float d = janas_fp16_to_fp32(x[b].d),
              dmin = janas_fp16_to_fp32(x[b].dmin);
        for (int v = 0; v < JANAS_QK; v++)
            *y++ = d * sc[v / 32] * q5k_value(&x[b], v) - dmin * m[v / 32];
    }
}

float janas_q5k_dot_ref(const struct janas_block_q5k *w,
                        const struct janas_block_q8k *x, size_t nb)
{
    float acc = 0.0f, accm = 0.0f;
    for (size_t b = 0; b < nb; b++) {
        uint8_t sc[8], m[8];
        unpack_scales(w[b].scales, sc, m);
        int32_t sumi = 0, summ = 0;
        for (int s = 0; s < 8; s++) {
            int32_t dot = 0;
            for (int l = 0; l < 32; l++)
                dot += q5k_value(&w[b], 32 * s + l) * x[b].qs[32 * s + l];
            sumi += sc[s] * dot;
            summ += m[s] * (x[b].bsums[2 * s] + x[b].bsums[2 * s + 1]);
        }
        /* the per-block integer-sum scheme, as for Q4_K */
        acc = fmaf(janas_fp16_to_fp32(w[b].d) * x[b].d, (float)sumi, acc);
        accm = fmaf(janas_fp16_to_fp32(w[b].dmin) * x[b].d, (float)summ, accm);
    }
    return acc - accm;
}

/* roundf's result - halves away from zero - for |v| < 2^23, without the
   call: x86-64's baseline has no rounding instruction, and roundf and
   fmaxf, called a value at a time, took 60% of the time GSQ-RCO's
   Qwen4-35B-A3B spent opening (its BF16 head made Q8_0). v - i is exact
   there, so the halves are told exactly: the same as roundf for every
   float up to 2^22 (all checked, 10 Dec 2026). */
static inline int32_t round_away(float v)
{
    int32_t i = (int32_t)v;
    float f = v - (float)i;
    return i + (f >= 0.5f) - (f <= -0.5f);
}

#if defined(__SSE2__)
#include <emmintrin.h>

/* the same, four at a time with SSE2, which every x86-64 has: 10.6 times
   the scalar code with libm's calls on 64 M weights, the same bytes (a NaN
   apart, -128 here, garbage either way) */
void janas_q8_0_quantize(const float *x, struct janas_block_q8_0 *y, size_t n)
{
    const __m128 sign = _mm_set1_ps(-0.0f), half = _mm_set1_ps(0.5f),
                 mhalf = _mm_set1_ps(-0.5f);
    for (size_t b = 0; b < n / 32; b++, x += 32) {
        /* maxps keeps its second operand where the first is a NaN, as
           fmaxf skips it */
        __m128 m = _mm_setzero_ps();
        for (int j = 0; j < 32; j += 4)
            m = _mm_max_ps(_mm_andnot_ps(sign, _mm_loadu_ps(x + j)), m);
        m = _mm_max_ps(m, _mm_movehl_ps(m, m));
        m = _mm_max_ss(m, _mm_shuffle_ps(m, m, 1));
        float amax = _mm_cvtss_f32(m);
        float d = amax / 127.0f, id = d != 0.0f ? 1.0f / d : 0.0f;
        y[b].d = janas_fp32_to_fp16(d);
        __m128 vid = _mm_set1_ps(id);
        __m128i q[8];
        for (int j = 0; j < 8; j++) {
            __m128 v = _mm_mul_ps(_mm_loadu_ps(x + 4 * j), vid);
            __m128i i = _mm_cvttps_epi32(v);
            __m128 f = _mm_sub_ps(v, _mm_cvtepi32_ps(i));
            i = _mm_sub_epi32(i, _mm_castps_si128(_mm_cmpge_ps(f, half)));
            q[j] = _mm_add_epi32(i, _mm_castps_si128(_mm_cmple_ps(f, mhalf)));
        }
        __m128i lo = _mm_packs_epi16(_mm_packs_epi32(q[0], q[1]),
                                     _mm_packs_epi32(q[2], q[3]));
        __m128i hi = _mm_packs_epi16(_mm_packs_epi32(q[4], q[5]),
                                     _mm_packs_epi32(q[6], q[7]));
        _mm_storeu_si128((__m128i *)y[b].qs, lo);
        _mm_storeu_si128((__m128i *)(y[b].qs + 16), hi);
    }
}
#else
void janas_q8_0_quantize(const float *x, struct janas_block_q8_0 *y, size_t n)
{
    for (size_t b = 0; b < n / 32; b++, x += 32) {
        /* fmaxf(amax, fabsf(x)) but for a NaN, which fmaxf skips and so
           does this */
        float amax = 0.0f;
        for (int j = 0; j < 32; j++) {
            float a = fabsf(x[j]);
            amax = a > amax ? a : amax;
        }
        float d = amax / 127.0f, id = d != 0.0f ? 1.0f / d : 0.0f;
        y[b].d = janas_fp32_to_fp16(d);
        /* a NaN or an infinity -128 as on x86 (file 7 #2): round_away
           cast it to int32_t, undefined, 0 on AArch64 */
        for (int j = 0; j < 32; j++) {
            float v = x[j] * id;
            y[b].qs[j] = v > -129.0f && v < 128.0f ? (int8_t)round_away(v)
                                                   : (int8_t)-128;
        }
    }
}
#endif

void janas_q8_0_dequantize(const struct janas_block_q8_0 *x, float *y, size_t n)
{
    for (size_t b = 0; b < n / 32; b++) {
        float d = janas_fp16_to_fp32(x[b].d);
        for (int l = 0; l < 32; l++)
            *y++ = d * x[b].qs[l];
    }
}

float janas_q8_0_dot_ref(const struct janas_block_q8_0 *w,
                         const struct janas_block_q8k *x, size_t nb)
{
    float acc[8] = {0};
    for (size_t b = 0; b < nb; b++)
        for (int k = 0; k < 8; k++) {
            const struct janas_block_q8_0 *wk = w + 8 * b + k;
            int32_t dot = 0;
            for (int l = 0; l < 32; l++)
                dot += wk->qs[l] * x[b].qs32[32 * k + l];
            acc[k] = fmaf(janas_fp16_to_fp32(wk->d) * x[b].d32[k], (float)dot,
                          acc[k]);
        }
    return ((acc[0] + acc[4]) + (acc[2] + acc[6])) +
           ((acc[1] + acc[5]) + (acc[3] + acc[7]));
}

const int8_t janas_iq4_values[16] = {-127, -104, -83, -65, -49, -35, -22, -10,
                                     1,    13,   25,  38,  53,  69,  89,  113};

void janas_iq4nl_dequantize(const struct janas_block_iq4nl *x, float *y,
                            size_t n)
{
    for (size_t b = 0; b < n / 32; b++, y += 32) {
        float d = janas_fp16_to_fp32(x[b].d);
        for (int l = 0; l < 16; l++) {
            y[l] = d * janas_iq4_values[x[b].qs[l] & 15];
            y[l + 16] = d * janas_iq4_values[x[b].qs[l] >> 4];
        }
    }
}

const int8_t janas_q4_0_values[16] = {-8, -7, -6, -5, -4, -3, -2, -1,
                                      0,  1,  2,  3,  4,  5,  6,  7};

/* The exact sum of 32 4-bit weights (16 bytes of indices into levels)
   times a. */
static int32_t nib_sum32(const uint8_t *q, const int8_t *a,
                         const int8_t *levels)
{
    int32_t s = 0;
    for (int l = 0; l < 16; l++)
        s += levels[q[l] & 15] * a[l] + levels[q[l] >> 4] * a[l + 16];
    return s;
}

static int32_t iq4_sum32(const uint8_t *q, const int8_t *a)
{
    return nib_sum32(q, a, janas_iq4_values);
}

/* IQ4_NL and Q4_0: one lane per block position, as Q8_0. */
static float nib_dot_ref(const struct janas_block_iq4nl *w,
                         const struct janas_block_q8k *x, size_t nb,
                         const int8_t *levels)
{
    float acc[8] = {0};
    for (size_t b = 0; b < nb; b++)
        for (int k = 0; k < 8; k++) {
            const struct janas_block_iq4nl *wk = w + 8 * b + k;
            int32_t dot = nib_sum32(wk->qs, x[b].qs32 + 32 * k, levels);
            acc[k] = fmaf(janas_fp16_to_fp32(wk->d) * x[b].d32[k], (float)dot,
                          acc[k]);
        }
    return ((acc[0] + acc[4]) + (acc[2] + acc[6])) +
           ((acc[1] + acc[5]) + (acc[3] + acc[7]));
}

float janas_iq4nl_dot_ref(const struct janas_block_iq4nl *w,
                          const struct janas_block_q8k *x, size_t nb)
{
    return nib_dot_ref(w, x, nb, janas_iq4_values);
}

void janas_mxfp4_dequantize(const struct janas_block_mxfp4 *x, float *y,
                            size_t n)
{
    for (size_t b = 0; b < n / 32; b++, y += 32) {
        float d = janas_e8m0_half(x[b].e);
        for (int l = 0; l < 16; l++) {
            y[l] = d * janas_mxfp4_values[x[b].qs[l] & 15];
            y[l + 16] = d * janas_mxfp4_values[x[b].qs[l] >> 4];
        }
    }
}

/* As IQ4_NL: one lane per block position, each block's exact sum times its
   power of two and the activations' scale. */
float janas_mxfp4_dot_ref(const struct janas_block_mxfp4 *w,
                          const struct janas_block_q8k *x, size_t nb)
{
    float acc[8] = {0};
    for (size_t b = 0; b < nb; b++)
        for (int k = 0; k < 8; k++) {
            const struct janas_block_mxfp4 *wk = w + 8 * b + k;
            int32_t dot =
                nib_sum32(wk->qs, x[b].qs32 + 32 * k, janas_mxfp4_values);
            acc[k] =
                fmaf(janas_e8m0_half(wk->e) * x[b].d32[k], (float)dot, acc[k]);
        }
    return ((acc[0] + acc[4]) + (acc[2] + acc[6])) +
           ((acc[1] + acc[5]) + (acc[3] + acc[7]));
}

void janas_nvfp4_dequantize(const struct janas_block_nvfp4 *x, float *y,
                            size_t n)
{
    for (size_t b = 0; b < n / 64; b++)
        for (int k = 0; k < 4; k++, y += 16) {
            float d = janas_ue4m3_half(x[b].d[k]);
            for (int j = 0; j < 8; j++) {
                y[j] = d * janas_mxfp4_values[x[b].qs[8 * k + j] & 15];
                y[j + 8] = d * janas_mxfp4_values[x[b].qs[8 * k + j] >> 4];
            }
        }
}

/* The lane of a block of 32 activations takes its two sub-blocks in turn,
   each its exact sum times the two scales. */
float janas_nvfp4_dot_ref(const struct janas_block_nvfp4 *w,
                          const struct janas_block_q8k *x, size_t nb)
{
    float acc[8] = {0};
    for (size_t b = 0; b < nb; b++)
        for (int k = 0; k < 8; k++) {
            const struct janas_block_nvfp4 *wk = w + 4 * b + k / 2;
            const int8_t *a = x[b].qs32 + 32 * k;
            for (int h = 0; h < 2; h++) {
                int s = 2 * (k % 2) + h;
                const uint8_t *q = wk->qs + 8 * s;
                int32_t dot = 0;
                for (int j = 0; j < 8; j++)
                    dot += janas_mxfp4_values[q[j] & 15] * a[16 * h + j] +
                           janas_mxfp4_values[q[j] >> 4] * a[16 * h + j + 8];
                acc[k] = fmaf(x[b].d32[k] * janas_ue4m3_half(wk->d[s]),
                              (float)dot, acc[k]);
            }
        }
    return ((acc[0] + acc[4]) + (acc[2] + acc[6])) +
           ((acc[1] + acc[5]) + (acc[3] + acc[7]));
}

_Static_assert(sizeof(struct janas_block_q4_0) ==
                       sizeof(struct janas_block_iq4nl) &&
                   offsetof(struct janas_block_q4_0, qs) ==
                       offsetof(struct janas_block_iq4nl, qs),
               "Q4_0 is laid out as IQ4_NL");

void janas_q4_0_dequantize(const struct janas_block_q4_0 *x, float *y, size_t n)
{
    for (size_t b = 0; b < n / 32; b++, y += 32) {
        float d = janas_fp16_to_fp32(x[b].d);
        for (int l = 0; l < 16; l++) {
            y[l] = d * janas_q4_0_values[x[b].qs[l] & 15];
            y[l + 16] = d * janas_q4_0_values[x[b].qs[l] >> 4];
        }
    }
}

float janas_q4_0_dot_ref(const struct janas_block_q4_0 *w,
                         const struct janas_block_q8k *x, size_t nb)
{
    return nib_dot_ref((const struct janas_block_iq4nl *)w, x, nb,
                       janas_q4_0_values);
}

/*
 * Q4_1 and Q5_1, weights d * q + m: a block is d, m (fp16), for Q5_1 the
 * fifth bits (qh, 4 bytes), then the 16 bytes of low nibbles. The code
 * reads both through the byte layout, with the block's size and whether
 * it has qh.
 */
static inline uint16_t dm_u16(const uint8_t *blk, int at)
{
    uint16_t v;
    memcpy(&v, blk + at, 2);
    return v;
}

/* The value of weight l of a Q4_1 (five = 0) or Q5_1 block. */
static inline int dm_value(const uint8_t *blk, int five, int l)
{
    const uint8_t *qs = blk + (five ? 8 : 4);
    int lo = l < 16 ? qs[l] & 15 : qs[l - 16] >> 4;
    if (!five)
        return lo;
    uint32_t qh;
    memcpy(&qh, blk + 4, 4);
    return lo | (int)((qh >> l) & 1) << 4;
}

static void dm_dequantize(const uint8_t *w, size_t size, int five, float *y,
                          size_t n)
{
    for (size_t b = 0; b < n / 32; b++, y += 32, w += size) {
        float d = janas_fp16_to_fp32(dm_u16(w, 0)),
              m = janas_fp16_to_fp32(dm_u16(w, 2));
        for (int l = 0; l < 32; l++)
            y[l] = d * (float)dm_value(w, five, l) + m;
    }
}

/* Per block position a lane for d x the exact weight sum and one for m x
   the activations' sum (two Q8_K block sums); each set of eight added as
   janas_hsum8 does, then the two. */
static float dm_dot_ref(const uint8_t *w, size_t size, int five,
                        const struct janas_block_q8k *x, size_t nb)
{
    float acc[8] = {0}, accm[8] = {0};
    for (size_t b = 0; b < nb; b++)
        for (int k = 0; k < 8; k++) {
            const uint8_t *wk = w + (8 * b + k) * size;
            int32_t dot = 0;
            for (int l = 0; l < 32; l++)
                dot += dm_value(wk, five, l) * x[b].qs32[32 * k + l];
            int32_t asum = x[b].bsums32[2 * k] + x[b].bsums32[2 * k + 1];
            acc[k] = fmaf(janas_fp16_to_fp32(dm_u16(wk, 0)) * x[b].d32[k],
                          (float)dot, acc[k]);
            accm[k] = fmaf(janas_fp16_to_fp32(dm_u16(wk, 2)) * x[b].d32[k],
                           (float)asum, accm[k]);
        }
    return (((acc[0] + acc[4]) + (acc[2] + acc[6])) +
            ((acc[1] + acc[5]) + (acc[3] + acc[7]))) +
           (((accm[0] + accm[4]) + (accm[2] + accm[6])) +
            ((accm[1] + accm[5]) + (accm[3] + accm[7])));
}

void janas_q5_1_dequantize(const struct janas_block_q5_1 *x, float *y, size_t n)
{
    dm_dequantize((const uint8_t *)x, sizeof(*x), 1, y, n);
}

float janas_q5_1_dot_ref(const struct janas_block_q5_1 *w,
                         const struct janas_block_q8k *x, size_t nb)
{
    return dm_dot_ref((const uint8_t *)w, sizeof(*w), 1, x, nb);
}

void janas_q4_1_dequantize(const struct janas_block_q4_1 *x, float *y, size_t n)
{
    dm_dequantize((const uint8_t *)x, sizeof(*x), 0, y, n);
}

float janas_q4_1_dot_ref(const struct janas_block_q4_1 *w,
                         const struct janas_block_q8k *x, size_t nb)
{
    return dm_dot_ref((const uint8_t *)w, sizeof(*w), 0, x, nb);
}

/* The value of weight l of a Q5_0 block, 0-31: the weight is d (q - 16). */
static inline int q5_0_value(const struct janas_block_q5_0 *b, int l)
{
    uint32_t qh;
    memcpy(&qh, b->qh, 4);
    int lo = l < 16 ? b->qs[l] & 15 : b->qs[l - 16] >> 4;
    return lo | (int)((qh >> l) & 1) << 4;
}

void janas_q5_0_dequantize(const struct janas_block_q5_0 *x, float *y, size_t n)
{
    for (size_t b = 0; b < n / 32; b++, y += 32) {
        float d = janas_fp16_to_fp32(x[b].d);
        for (int l = 0; l < 32; l++)
            y[l] = d * (float)(q5_0_value(&x[b], l) - 16);
    }
}

/* One lane per block position, as Q8_0. */
float janas_q5_0_dot_ref(const struct janas_block_q5_0 *w,
                         const struct janas_block_q8k *x, size_t nb)
{
    float acc[8] = {0};
    for (size_t b = 0; b < nb; b++)
        for (int k = 0; k < 8; k++) {
            const struct janas_block_q5_0 *wk = w + 8 * b + k;
            int32_t dot = 0;
            for (int l = 0; l < 32; l++)
                dot += (q5_0_value(wk, l) - 16) * x[b].qs32[32 * k + l];
            acc[k] = fmaf(janas_fp16_to_fp32(wk->d) * x[b].d32[k], (float)dot,
                          acc[k]);
        }
    return ((acc[0] + acc[4]) + (acc[2] + acc[6])) +
           ((acc[1] + acc[5]) + (acc[3] + acc[7]));
}

/* The value of weight i of a Q2_0 block, 0-3: the weight is d (q - 1). */
static inline int q2_0_value(const struct janas_block_q2_0 *b, int i)
{
    return b->qs[i / 4] >> 2 * (i % 4) & 3;
}

void janas_q2_0_dequantize(const struct janas_block_q2_0 *x, float *y, size_t n)
{
    for (size_t b = 0; b < n / 64; b++, y += 64) {
        float d = janas_fp16_to_fp32(x[b].d);
        for (int i = 0; i < 64; i++)
            y[i] = (float)(q2_0_value(&x[b], i) - 1) * d;
    }
}

/* One lane per block of 32 activations, two per Q2_0 block, as Q8_0. */
float janas_q2_0_dot_ref(const struct janas_block_q2_0 *w,
                         const struct janas_block_q8k *x, size_t nb)
{
    float acc[8] = {0};
    for (size_t b = 0; b < nb; b++)
        for (int k = 0; k < 8; k++) {
            const struct janas_block_q2_0 *wk = w + 4 * b + k / 2;
            int32_t dot = 0;
            for (int l = 0; l < 32; l++)
                dot += (q2_0_value(wk, 32 * (k % 2) + l) - 1) *
                       x[b].qs32[32 * k + l];
            acc[k] = fmaf(janas_fp16_to_fp32(wk->d) * x[b].d32[k], (float)dot,
                          acc[k]);
        }
    return ((acc[0] + acc[4]) + (acc[2] + acc[6])) +
           ((acc[1] + acc[5]) + (acc[3] + acc[7]));
}

/* The trit of weight e of a PTQ1_0 block, 0-2: the weight is d (t - 1). */
static inline int ptq1_0_value(const struct janas_block_ptq1_0 *b, int e)
{
    static const uint8_t pow3[5] = {1, 3, 9, 27, 81};
    uint8_t byte;
    int n;
    if (e < 80)
        byte = b->qs[e % 16], n = e / 16;
    else if (e < 120)
        byte = b->qs[16 + (e - 80) % 8], n = (e - 80) / 8;
    else
        byte = b->qh[(e - 120) % 2], n = (e - 120) / 2;
    return ((uint8_t)(byte * pow3[n]) * 3) >> 8;
}

void janas_ptq1_0_dequantize(const struct janas_block_ptq1_0 *x, float *y,
                             size_t n)
{
    for (size_t b = 0; b < n / 128; b++, y += 128) {
        float d = janas_fp16_to_fp32(x[b].d);
        for (int i = 0; i < 128; i++)
            y[i] = (float)(ptq1_0_value(&x[b], i) - 1) * d;
    }
}

/* Q2_0's lanes: a lane per block of 32 activations, as Q8_0 (quant_dotn.h
   reaches the same integers by chunks of eight blocks). */
float janas_ptq1_0_dot_ref(const struct janas_block_ptq1_0 *w,
                           const struct janas_block_q8k *x, size_t nb)
{
    float acc[8] = {0};
    for (size_t b = 0; b < nb; b++)
        for (int k = 0; k < 8; k++) {
            const struct janas_block_ptq1_0 *wk = w + 2 * b + k / 4;
            int32_t dot = 0;
            for (int l = 0; l < 32; l++)
                dot += (ptq1_0_value(wk, 32 * (k % 4) + l) - 1) *
                       x[b].qs32[32 * k + l];
            acc[k] = fmaf(janas_fp16_to_fp32(wk->d) * x[b].d32[k], (float)dot,
                          acc[k]);
        }
    return ((acc[0] + acc[4]) + (acc[2] + acc[6])) +
           ((acc[1] + acc[5]) + (acc[3] + acc[7]));
}

/* A trit pack's byte as PrismML writes it: the five trits t_0 .. t_4 a
   number of base 3 (t_0 the highest), v / 243 rounded up to 256ths -
   ptq1_0_value's inverse */
static uint8_t ptq1_byte(const int t[5])
{
    int v = 0;
    for (int n = 0; n < 5; n++)
        v = 3 * v + t[n];
    return (uint8_t)((v * 256 + 242) / 243);
}

void janas_ptq1_0_to_panels(const void *src, size_t rows, size_t cols,
                            void *dst)
{
    size_t nbl = cols / 128, rb = nbl * sizeof(struct janas_block_ptq1_0);
    const uint8_t *s = src;
    uint8_t *d = dst;
    for (size_t p = 0; p < rows / 8; p++)
        for (size_t bl = 0; bl < nbl; bl++) {
            uint8_t *o = d + p * 8 * rb + bl * 224;
            for (int j = 0; j < 8; j++) {
                const struct janas_block_ptq1_0 *b =
                    (const struct janas_block_ptq1_0 *)(s +
                                                        (p * 8 + (size_t)j) *
                                                            rb) +
                    bl;
                /* register g, row j's byte bb: weights 20 g + 4 n + bb */
                for (int g = 0; g < 6; g++)
                    for (int bb = 0; bb < 4; bb++) {
                        int t[5];
                        for (int n = 0; n < 5; n++)
                            t[n] = ptq1_0_value(b, 20 * g + 4 * n + bb);
                        o[32 * g + 4 * j + bb] = ptq1_byte(t);
                    }
                memcpy(o + 192 + 2 * j, b->qh, 2);
                memcpy(o + 208 + 2 * j, &b->d, 2);
            }
        }
}

void janas_ptq1_p_row(const void *panels, size_t cols, size_t r, void *dst)
{
    size_t nbl = cols / 128, rb = nbl * sizeof(struct janas_block_ptq1_0);
    const uint8_t *s = (const uint8_t *)panels + r / 8 * 8 * rb;
    int j = (int)(r % 8);
    struct janas_block_ptq1_0 *out = dst;
    for (size_t bl = 0; bl < nbl; bl++) {
        const uint8_t *o = s + bl * 224;
        int t[128];
        for (int g = 0; g < 6; g++)
            for (int bb = 0; bb < 4; bb++) {
                uint8_t byte = o[32 * g + 4 * j + bb], p3 = 1;
                for (int n = 0; n < 5; n++, p3 = (uint8_t)(p3 * 3))
                    t[20 * g + 4 * n + bb] = ((uint8_t)(byte * p3) * 3) >> 8;
            }
        struct janas_block_ptq1_0 *b = out + bl;
        for (int k = 0; k < 16; k++) { /* weights k + 16 n */
            int u[5];
            for (int n = 0; n < 5; n++)
                u[n] = t[k + 16 * n];
            b->qs[k] = ptq1_byte(u);
        }
        for (int i = 0; i < 8; i++) { /* weights 80 + i + 8 n */
            int u[5];
            for (int n = 0; n < 5; n++)
                u[n] = t[80 + i + 8 * n];
            b->qs[16 + i] = ptq1_byte(u);
        }
        memcpy(b->qh, o + 192 + 2 * j, 2);
        memcpy(&b->d, o + 208 + 2 * j, 2);
    }
}

/* The two-bit value of weight e of a Q2_K block. */
static inline int q2k_value(const struct janas_block_q2k *w, int e)
{
    int n = e / 128, j = e % 128 / 32, l = e % 32;
    return w->qs[32 * n + l] >> 2 * j & 3;
}

void janas_q2k_dequantize(const struct janas_block_q2k *x, float *y, size_t n)
{
    for (size_t b = 0; b < n / JANAS_QK; b++, y += JANAS_QK) {
        float d = janas_fp16_to_fp32(x[b].d),
              mn = janas_fp16_to_fp32(x[b].dmin);
        for (int e = 0; e < JANAS_QK; e++) {
            /* as ggml's dequantize_row_q2_K */
            uint8_t sc = x[b].scales[e / 16];
            float dl = d * (float)(sc & 15), ml = mn * (float)(sc >> 4);
            y[e] = dl * (float)q2k_value(&x[b], e) - ml;
        }
    }
}

float janas_q2k_dot_ref(const struct janas_block_q2k *w,
                        const struct janas_block_q8k *x, size_t nb)
{
    float acc = 0.0f, accm = 0.0f;
    for (size_t b = 0; b < nb; b++) {
        int32_t sumi = 0, summ = 0;
        for (int g = 0; g < 16; g++) {
            int32_t s = 0;
            for (int e = 16 * g; e < 16 * g + 16; e++)
                s += q2k_value(&w[b], e) * x[b].qs[e];
            sumi += (w[b].scales[g] & 15) * s;
            summ += (w[b].scales[g] >> 4) * x[b].bsums[g];
        }
        acc = fmaf(janas_fp16_to_fp32(w[b].d) * x[b].d, (float)sumi, acc);
        accm = fmaf(janas_fp16_to_fp32(w[b].dmin) * x[b].d, (float)summ, accm);
    }
    return acc - accm;
}

/* The sixteen 6-bit scales of a Q3_K block, less their offset of 32. */
static inline void q3k_scales(const uint8_t *q, int8_t sc[16])
{
    const uint32_t low4 = 0x0f0f0f0f, top2 = 0x03030303;
    uint32_t a[3], o[4];
    memcpy(a, q, 12);
    o[0] = (a[0] & low4) | ((a[2] & top2) << 4);
    o[1] = (a[1] & low4) | (((a[2] >> 2) & top2) << 4);
    o[2] = ((a[0] >> 4) & low4) | (((a[2] >> 4) & top2) << 4);
    o[3] = ((a[1] >> 4) & low4) | (((a[2] >> 6) & top2) << 4);
    memcpy(sc, o, 16);
    for (int i = 0; i < 16; i++)
        sc[i] = (int8_t)(sc[i] - 32);
}

/* The three-bit value of weight e of a Q3_K block, -4 to 3. */
static inline int q3k_value(const struct janas_block_q3k *w, int e)
{
    int n = e / 128, j = e % 128 / 32, h = e % 32 / 16, l = e % 16;
    int q = w->qs[32 * n + 16 * h + l] >> 2 * j & 3;
    int hi = w->hmask[16 * h + l] >> (j + 4 * n) & 1;
    return q - (hi ? 0 : 4);
}

void janas_q3k_dequantize(const struct janas_block_q3k *x, float *y, size_t n)
{
    for (size_t b = 0; b < n / JANAS_QK; b++, y += JANAS_QK) {
        int8_t sc[16];
        q3k_scales(x[b].scales, sc);
        float d = janas_fp16_to_fp32(x[b].d);
        for (int e = 0; e < JANAS_QK; e++)
            y[e] = d * (float)sc[e / 16] * (float)q3k_value(&x[b], e);
    }
}

float janas_q3k_dot_ref(const struct janas_block_q3k *w,
                        const struct janas_block_q8k *x, size_t nb)
{
    float acc = 0.0f;
    for (size_t b = 0; b < nb; b++) {
        int8_t sc[16];
        q3k_scales(w[b].scales, sc);
        int32_t sumi = 0;
        for (int g = 0; g < 16; g++) {
            int32_t s = 0;
            for (int e = 16 * g; e < 16 * g + 16; e++)
                s += q3k_value(&w[b], e) * x[b].qs[e];
            sumi += sc[g] * s;
        }
        acc = fmaf(janas_fp16_to_fp32(w[b].d) * x[b].d, (float)sumi, acc);
    }
    return acc;
}

/* The level of weight e (0-31) of group g of an IQ3_S block, signed. */
static inline int iq3s_value(const struct janas_block_iq3s *w, int g, int e)
{
    int k = e / 4;
    int idx = w->qs[8 * g + k] | ((w->qh[g] >> k) & 1) << 8;
    int v = (int)(iq3s_grid[idx] >> 8 * (e % 4) & 0xff);
    return w->signs[4 * g + e / 8] >> (e % 8) & 1 ? -v : v;
}

static inline int iq3s_scale(const struct janas_block_iq3s *w, int g)
{
    return 1 + 2 * (w->scales[g / 2] >> 4 * (g % 2) & 15);
}

void janas_iq3s_dequantize(const struct janas_block_iq3s *x, float *y, size_t n)
{
    for (size_t b = 0; b < n / JANAS_QK; b++) {
        float d = janas_fp16_to_fp32(x[b].d);
        for (int g = 0; g < 8; g++, y += 32) {
            float db = d * (float)iq3s_scale(&x[b], g);
            for (int e = 0; e < 32; e++)
                y[e] = db * (float)iq3s_value(&x[b], g, e);
        }
    }
}

float janas_iq3s_dot_ref(const struct janas_block_iq3s *w,
                         const struct janas_block_q8k *x, size_t nb)
{
    float acc = 0.0f;
    for (size_t b = 0; b < nb; b++) {
        int32_t sumi = 0;
        for (int g = 0; g < 8; g++) {
            int32_t s = 0;
            for (int e = 0; e < 32; e++)
                s += iq3s_value(&w[b], g, e) * x[b].qs[32 * g + e];
            sumi += iq3s_scale(&w[b], g) * s;
        }
        acc = fmaf(janas_fp16_to_fp32(w[b].d) * x[b].d, (float)sumi, acc);
    }
    return acc;
}

/* The sign byte of an IQ2 and IQ3 7-bit index: the eighth sign makes the
   count of negative weights even (ggml's ksigns_iq2xs) */
static inline uint32_t iq_signs(uint32_t i)
{
    return i | (uint32_t)__builtin_parity(i) << 7;
}

/* Sub-group l (0-31) of an IQ2 block of the type: its grid entry (eight
   magnitudes), its signs (bit j for weight j), its scale 1 + 2 s */
static inline void iq2_sub(int type, const void *blk, int l, uint64_t *grid,
                           uint32_t *signs, int *scale)
{
    int g = l / 4, k = l % 4;
    if (type == JANAS_IQ2_XXS) {
        const struct janas_block_iq2xxs *w = blk;
        uint32_t aux[2];
        memcpy(aux, w->qs + 4 * g, 8);
        *grid = iq2xxs_grid[aux[0] >> 8 * k & 255];
        *signs = iq_signs(aux[1] >> 7 * k & 127);
        *scale = 1 + 2 * (int)(aux[1] >> 28);
    } else if (type == JANAS_IQ2_XS) {
        const struct janas_block_iq2xs *w = blk;
        uint32_t q = w->qs[4 * g + k];
        *grid = iq2xs_grid[q & 511];
        *signs = iq_signs(q >> 9);
        *scale = 1 + 2 * (w->scales[g] >> 4 * (k / 2) & 15);
    } else {
        const struct janas_block_iq2s *w = blk;
        *grid = iq2s_grid[w->qs[4 * g + k] |
                          ((uint32_t)w->qh[g] << (8 - 2 * k) & 0x300)];
        *signs = w->qs[32 + 4 * g + k];
        *scale = 1 + 2 * (w->scales[g] >> 4 * (k / 2) & 15);
    }
}

static size_t iq2_size(int type)
{
    return type == JANAS_IQ2_XXS  ? sizeof(struct janas_block_iq2xxs)
           : type == JANAS_IQ2_XS ? sizeof(struct janas_block_iq2xs)
                                  : sizeof(struct janas_block_iq2s);
}

void janas_iq2_dequantize(int type, const void *x, float *y, size_t n)
{
    const uint8_t *b8 = x;
    for (size_t b = 0; b < n / JANAS_QK; b++, b8 += iq2_size(type)) {
        uint16_t h;
        memcpy(&h, b8, 2);
        float d = janas_fp16_to_fp32(h);
        for (int l = 0; l < 32; l++, y += 8) {
            uint64_t grid;
            uint32_t signs;
            int scale;
            iq2_sub(type, b8, l, &grid, &signs, &scale);
            /* as ggml's dequantize_row_iq2_*: d (0.5 + s) / 4 */
            float dl = d * (0.5f + (float)((scale - 1) / 2)) * 0.25f;
            for (int j = 0; j < 8; j++)
                y[j] = dl * (float)(grid >> 8 * j & 0xff) *
                       (signs >> j & 1 ? -1.0f : 1.0f);
        }
    }
}

float janas_iq2_dot_ref(int type, const void *w,
                        const struct janas_block_q8k *x, size_t nb)
{
    const uint8_t *b8 = w;
    float acc = 0.0f;
    for (size_t b = 0; b < nb; b++, b8 += iq2_size(type)) {
        int32_t sumi = 0;
        for (int l = 0; l < 32; l++) {
            uint64_t grid;
            uint32_t signs;
            int scale, s = 0;
            iq2_sub(type, b8, l, &grid, &signs, &scale);
            for (int j = 0; j < 8; j++) {
                int v = (int)(grid >> 8 * j & 0xff);
                s += (signs >> j & 1 ? -v : v) * x[b].qs[8 * l + j];
            }
            sumi += scale * s;
        }
        uint16_t h;
        memcpy(&h, b8, 2);
        acc = fmaf(janas_fp16_to_fp32(h) * 0.125f * x[b].d, (float)sumi, acc);
    }
    return acc;
}

/* IQ1_M: the block's d as fp16, from the top nibbles of its four scale
   words (the kernels convert it with F16C: a call in their loop costs) */
static inline uint16_t iq1m_d16(const struct janas_block_iq1m *w)
{
    uint16_t sc[4];
    memcpy(sc, w->scales, 8);
    return (uint16_t)((sc[0] >> 12) | ((sc[1] >> 8) & 0x00f0) |
                      ((sc[2] >> 4) & 0x0f00) | (sc[3] & 0xf000));
}

static inline float iq1m_d(const struct janas_block_iq1m *w)
{
    return janas_fp16_to_fp32(iq1m_d16(w));
}

/* sub-group l (0-31) of an IQ1_M block: its grid entry, whether its shift
   is negative, its half's 2 s + 1 */
static inline void iq1m_sub(const struct janas_block_iq1m *w, int l,
                            uint64_t *grid, int *neg, int *scale)
{
    int g = l / 4, k = l % 4;
    uint8_t qh = w->qh[2 * g + k / 2];
    uint32_t idx = w->qs[4 * g + k] | ((uint32_t)qh << (k % 2 ? 4 : 8) & 0x700);
    *grid = iq1s_grid[idx];
    *neg = qh >> (k % 2 ? 7 : 3) & 1;
    uint16_t sc;
    memcpy(&sc, w->scales + 2 * (g / 2), 2);
    *scale = 2 * (sc >> (6 * (g % 2) + 3 * (k / 2)) & 7) + 1;
}

/* the same for IQ1_S: one scale and one shift for the group */
static inline void iq1s_sub(const struct janas_block_iq1s *w, int l,
                            uint64_t *grid, int *neg, int *scale)
{
    int g = l / 4, k = l % 4;
    uint32_t qh = w->qh[g];
    *grid = iq1s_grid[w->qs[4 * g + k] | (qh >> 3 * k & 7) << 8];
    *neg = qh >> 15 & 1;
    *scale = 2 * (int)(qh >> 12 & 7) + 1;
}

void janas_iq1s_dequantize(const struct janas_block_iq1s *x, float *y, size_t n)
{
    for (size_t b = 0; b < n / JANAS_QK; b++) {
        float d = janas_fp16_to_fp32(x[b].d);
        for (int l = 0; l < 32; l++, y += 8) {
            uint64_t grid;
            int neg, scale;
            iq1s_sub(&x[b], l, &grid, &neg, &scale);
            /* as ggml's dequantize_row_iq1_s */
            float dl = d * (float)scale, delta = neg ? -0.125f : 0.125f;
            for (int j = 0; j < 8; j++)
                y[j] = dl * ((float)(int8_t)(grid >> 8 * j & 0xff) + delta);
        }
    }
}

float janas_iq1s_dot_ref(const struct janas_block_iq1s *w,
                         const struct janas_block_q8k *x, size_t nb)
{
    float acc = 0.0f;
    for (size_t b = 0; b < nb; b++) {
        int32_t sumi = 0;
        for (int l = 0; l < 32; l++) {
            uint64_t grid;
            int neg, scale, s = 0;
            iq1s_sub(&w[b], l, &grid, &neg, &scale);
            for (int j = 0; j < 8; j++)
                s += (8 * (int8_t)(grid >> 8 * j & 0xff) + (neg ? -1 : 1)) *
                     x[b].qs[8 * l + j];
            sumi += scale * s;
        }
        acc = fmaf(janas_fp16_to_fp32(w[b].d) * 0.125f * x[b].d, (float)sumi,
                   acc);
    }
    return acc;
}

void janas_iq1m_dequantize(const struct janas_block_iq1m *x, float *y, size_t n)
{
    for (size_t b = 0; b < n / JANAS_QK; b++) {
        float d = iq1m_d(&x[b]);
        for (int l = 0; l < 32; l++, y += 8) {
            uint64_t grid;
            int neg, scale;
            iq1m_sub(&x[b], l, &grid, &neg, &scale);
            /* as ggml's dequantize_row_iq1_m */
            float dl = d * (float)scale, delta = neg ? -0.125f : 0.125f;
            for (int j = 0; j < 8; j++)
                y[j] = dl * ((float)(int8_t)(grid >> 8 * j & 0xff) + delta);
        }
    }
}

float janas_iq1m_dot_ref(const struct janas_block_iq1m *w,
                         const struct janas_block_q8k *x, size_t nb)
{
    float acc = 0.0f;
    for (size_t b = 0; b < nb; b++) {
        int32_t sumi = 0;
        for (int l = 0; l < 32; l++) {
            uint64_t grid;
            int neg, scale, s = 0;
            iq1m_sub(&w[b], l, &grid, &neg, &scale);
            for (int j = 0; j < 8; j++)
                s += (8 * (int8_t)(grid >> 8 * j & 0xff) + (neg ? -1 : 1)) *
                     x[b].qs[8 * l + j];
            sumi += scale * s;
        }
        acc = fmaf(iq1m_d(&w[b]) * 0.125f * x[b].d, (float)sumi, acc);
    }
    return acc;
}

/* group g's word of an IQ3_XXS block: four sign indices and the scale */
static inline uint32_t iq3xxs_aux(const struct janas_block_iq3xxs *w, int g)
{
    uint32_t aux;
    memcpy(&aux, w->qs + 64 + 4 * g, 4);
    return aux;
}

static inline int iq3xxs_value(const struct janas_block_iq3xxs *w, int g, int e)
{
    int k = e / 8, j = e % 8;
    int v =
        (int)(iq3xxs_grid[w->qs[8 * g + 2 * k + j / 4]] >> 8 * (j % 4) & 0xff);
    return iq_signs(iq3xxs_aux(w, g) >> 7 * k & 127) >> j & 1 ? -v : v;
}

void janas_iq3xxs_dequantize(const struct janas_block_iq3xxs *x, float *y,
                             size_t n)
{
    for (size_t b = 0; b < n / JANAS_QK; b++) {
        float d = janas_fp16_to_fp32(x[b].d);
        for (int g = 0; g < 8; g++, y += 32) {
            /* as ggml's dequantize_row_iq3_xxs */
            float db = d * (0.5f + (float)(iq3xxs_aux(&x[b], g) >> 28)) * 0.5f;
            for (int e = 0; e < 32; e++) {
                int v = iq3xxs_value(&x[b], g, e);
                y[e] = db * (float)(v < 0 ? -v : v) * (v < 0 ? -1.0f : 1.0f);
            }
        }
    }
}

float janas_iq3xxs_dot_ref(const struct janas_block_iq3xxs *w,
                           const struct janas_block_q8k *x, size_t nb)
{
    float acc = 0.0f;
    for (size_t b = 0; b < nb; b++) {
        int32_t sumi = 0;
        for (int g = 0; g < 8; g++) {
            int32_t s = 0;
            for (int e = 0; e < 32; e++)
                s += iq3xxs_value(&w[b], g, e) * x[b].qs[32 * g + e];
            sumi += (1 + 2 * (int32_t)(iq3xxs_aux(&w[b], g) >> 28)) * s;
        }
        acc =
            fmaf(janas_fp16_to_fp32(w[b].d) * 0.25f * x[b].d, (float)sumi, acc);
    }
    return acc;
}

/* The 6-bit scale of group g of an IQ4_XS block, less its offset of 32. */
static inline int iq4xs_scale(const struct janas_block_iq4xs *w, int g)
{
    return (((w->scales_l[g / 2] >> 4 * (g % 2)) & 15) |
            (((w->scales_h >> 2 * g) & 3) << 4)) -
           32;
}

void janas_iq4xs_dequantize(const struct janas_block_iq4xs *x, float *y,
                            size_t n)
{
    for (size_t b = 0; b < n / JANAS_QK; b++) {
        float d = janas_fp16_to_fp32(x[b].d);
        for (int g = 0; g < 8; g++, y += 32) {
            float dl = d * (float)iq4xs_scale(&x[b], g);
            const uint8_t *q = x[b].qs + 16 * g;
            for (int l = 0; l < 16; l++) {
                y[l] = dl * janas_iq4_values[q[l] & 15];
                y[l + 16] = dl * janas_iq4_values[q[l] >> 4];
            }
        }
    }
}

float janas_iq4xs_dot_ref(const struct janas_block_iq4xs *w,
                          const struct janas_block_q8k *x, size_t nb)
{
    float acc = 0.0f;
    for (size_t b = 0; b < nb; b++) {
        int32_t sumi = 0; /* at most 8 x 31 x 32 x 127 x 127: fits */
        for (int g = 0; g < 8; g++)
            sumi += iq4xs_scale(&w[b], g) *
                    iq4_sum32(w[b].qs + 16 * g, x[b].qs + 32 * g);
        acc = fmaf(janas_fp16_to_fp32(w[b].d) * x[b].d, (float)sumi, acc);
    }
    return acc;
}

#if defined(__x86_64__)
/*
 * Unpacks the 12 scale bytes into 8 scales (bytes 0-7) and 8 mins (bytes
 * 8-15) with four 32-bit operations instead of sixteen byte extractions.
 */
static inline void unpack_scales_u32(const uint8_t *q, uint32_t out[4])
{
    const uint32_t low6 = 0x3f3f3f3f, low4 = 0x0f0f0f0f, top2 = 0x03030303;
    uint32_t a, b, c;
    memcpy(&a, q, 4);
    memcpy(&b, q + 4, 4);
    memcpy(&c, q + 8, 4);
    out[0] = a & low6;                                     /* scales 0-3 */
    out[1] = (c & low4) | (((a >> 6) & top2) << 4);        /* scales 4-7 */
    out[2] = b & low6;                                     /* mins 0-3 */
    out[3] = ((c >> 4) & low4) | (((b >> 6) & top2) << 4); /* mins 4-7 */
}

/* MXFP4's scales, janas_e8m0_half of every byte, for the kernels: read
   from a table they keep the vector registers the unpacking needs (the
   shifts and the blend held three constants, spilled on every block: 14%
   slower than IQ4_NL on 12 threads). Filled before main. */
static float e8m0_tab[256];

/* The signs of an IQ2 and IQ3 7-bit index (iq_signs) as eight bytes, 1 or
   -1 (0xff): weight j's multiplier in byte j, for the kernels to read four
   at a time (the parity and the bits spread to bytes took some thirty
   instructions a group of 32). */
static uint64_t iq_sign64[128];
/* the same for a byte of eight signs as it is (IQ2_S) */
static uint64_t iq_byte64[256];

/* iq2_sub with the signs as eight bytes of multipliers (iq_sign64) */
static inline void iq2_sub_mask(int type, const void *blk, int l,
                                uint64_t *grid, uint64_t *mask, int *scale)
{
    int g = l / 4, k = l % 4;
    if (type == JANAS_IQ2_XXS) {
        const struct janas_block_iq2xxs *w = blk;
        uint32_t aux[2];
        memcpy(aux, w->qs + 4 * g, 8);
        *grid = iq2xxs_grid[aux[0] >> 8 * k & 255];
        *mask = iq_sign64[aux[1] >> 7 * k & 127];
        *scale = 1 + 2 * (int)(aux[1] >> 28);
    } else if (type == JANAS_IQ2_XS) {
        const struct janas_block_iq2xs *w = blk;
        uint32_t q = w->qs[4 * g + k];
        *grid = iq2xs_grid[q & 511];
        *mask = iq_sign64[q >> 9];
        *scale = 1 + 2 * (w->scales[g] >> 4 * (k / 2) & 15);
    } else { /* IQ2_S: its kernel spreads the sign bytes itself */
        const struct janas_block_iq2s *w = blk;
        *grid = iq2s_grid[w->qs[4 * g + k] |
                          ((uint32_t)w->qh[g] << (8 - 2 * k) & 0x300)];
        *mask = iq_byte64[w->qs[32 + 4 * g + k]];
        *scale = 1 + 2 * (w->scales[g] >> 4 * (k / 2) & 15);
    }
}

/* IQ3_XXS's and IQ3_S's grid read by one vpgatherdd (1) or by eight
   scalar loads (0) in quant_dotn.h's iq3_grid8: the same words, the
   faster way for each thread, measured by the thread itself on its first
   such product (iq_gather_measure) - so while its neighbours compute
   theirs, as they will from then on. On the hybrid Core Ultra 9 185H the
   gather wins on a performance core and loses by 30-45% on efficiency
   cores busy together; on Zen 2 it loses everywhere (issue #102).
   JANAS_IQ_GATHER=0 or 1 (iq_gather_forced) says instead. */
#if defined(__x86_64__)
static int iq_gather_forced = -1;
static _Thread_local int iq_gather_mine = -1;
static int iq_gather_measure(void);
#define janas_iq_gather                                                        \
    (iq_gather_mine >= 0 ? iq_gather_mine : iq_gather_measure())
#endif

/* The kernels proper: quant_dotn.h, once for AVX2, once for AVX-VNNI and
   once for AVX-512 VNNI, the same instructions in their EVEX form on 256
   bits, for the processors that have them but not AVX-VNNI (Zen 4, Intel
   from Ice Lake and Tiger Lake to before Alder Lake and Sapphire Rapids).
   The integers are the same, so the three give the same bits. */
#define DOTN(name) name##_avx2
#define DOTN_TARGET __attribute__((target("avx2,fma,f16c")))
#define DOTN_ACC(acc, p, s) _mm256_add_epi32(acc, _mm256_madd_epi16(p, s))
#define DOTN_US2(u0, s0, u1, s1)                                               \
    _mm256_madd_epi16(_mm256_add_epi16(_mm256_maddubs_epi16(u0, s0),           \
                                       _mm256_maddubs_epi16(u1, s1)),          \
                      _mm256_set1_epi16(1))
#include "quant_dotn.h"
#undef DOTN
#undef DOTN_TARGET
#undef DOTN_ACC
#undef DOTN_US2

#define DOTN_HAS_VNNI
#define DOTN(name) name##_vnni
#define DOTN_TARGET __attribute__((target("avx2,fma,f16c,avxvnni")))
#define DOTN_ACC(acc, p, s) _mm256_dpwssd_avx_epi32(acc, p, s)
#define DOTN_DPBUSD(acc, u, s) _mm256_dpbusd_avx_epi32(acc, u, s)
#define DOTN_US2(u0, s0, u1, s1)                                               \
    DOTN_DPBUSD(DOTN_DPBUSD(_mm256_setzero_si256(), u0, s0), u1, s1)
#include "quant_dotn.h"
#undef DOTN
#undef DOTN_TARGET
#undef DOTN_ACC
#undef DOTN_DPBUSD

#define DOTN(name) name##_evnni
#define DOTN_TARGET __attribute__((target("avx2,fma,f16c,avx512vnni,avx512vl")))
#define DOTN_ACC(acc, p, s) _mm256_dpwssd_epi32(acc, p, s)
#define DOTN_DPBUSD(acc, u, s) _mm256_dpbusd_epi32(acc, u, s)
#include "quant_dotn.h"
#undef DOTN
#undef DOTN_TARGET
#undef DOTN_ACC
#undef DOTN_DPBUSD
#undef DOTN_US2
#undef DOTN_HAS_VNNI
#include "quant_z.h"
#elif defined(__aarch64__)
#include "quant_neon.h" /* 64-bit ARM: the references' sums, with NEON */
#include "common/sysinfo.h"
static int use_sdot; /* the dot product instructions' kernels */
/* the dot product instructions (ARMv8.2's extension): known at build time
   when the target has them, asked of the system otherwise */
static int arm_has_sdot(void)
{
#if defined(__ARM_FEATURE_DOTPROD)
    return 1;
#else
    return janas_arm_feature("dotprod");
#endif
}
#endif

typedef float (*dot_fn)(const struct janas_block_q4k *,
                        const struct janas_block_q8k *, size_t);
typedef float (*dot6_fn)(const struct janas_block_q6k *,
                         const struct janas_block_q8k *, size_t);

static dot_fn dot_impl = janas_q4k_dot_ref;
static dot6_fn dot6_impl = janas_q6k_dot_ref;
typedef float (*dot5_fn)(const struct janas_block_q5k *,
                         const struct janas_block_q8k *, size_t);
typedef float (*dot80_fn)(const struct janas_block_q8_0 *,
                          const struct janas_block_q8k *, size_t);
static dot5_fn dot5_impl = janas_q5k_dot_ref;
static dot80_fn dot80_impl = janas_q8_0_dot_ref;
typedef float (*dotnl_fn)(const struct janas_block_iq4nl *,
                          const struct janas_block_q8k *, size_t);
typedef float (*dotxs_fn)(const struct janas_block_iq4xs *,
                          const struct janas_block_q8k *, size_t);
static dotnl_fn dotnl_impl = janas_iq4nl_dot_ref;
typedef float (*dotmx_fn)(const struct janas_block_mxfp4 *,
                          const struct janas_block_q8k *, size_t);
static dotmx_fn dotmx_impl = janas_mxfp4_dot_ref;
static dotxs_fn dotxs_impl = janas_iq4xs_dot_ref;
typedef float (*dot40_fn)(const struct janas_block_q4_0 *,
                          const struct janas_block_q8k *, size_t);
typedef float (*dot51_fn)(const struct janas_block_q5_1 *,
                          const struct janas_block_q8k *, size_t);
static dot40_fn dot40_impl = janas_q4_0_dot_ref;
static dot51_fn dot51_impl = janas_q5_1_dot_ref;
typedef float (*dot41_fn)(const struct janas_block_q4_1 *,
                          const struct janas_block_q8k *, size_t);
static dot41_fn dot41_impl = janas_q4_1_dot_ref;
typedef float (*dot2k_fn)(const struct janas_block_q2k *,
                          const struct janas_block_q8k *, size_t);
static dot2k_fn dot2k_impl = janas_q2k_dot_ref;
typedef float (*dotx1s_fn)(const struct janas_block_iq1s *,
                           const struct janas_block_q8k *, size_t);
static dotx1s_fn dotx1s_impl = janas_iq1s_dot_ref;
typedef float (*dotx1_fn)(const struct janas_block_iq1m *,
                          const struct janas_block_q8k *, size_t);
static dotx1_fn dotx1_impl = janas_iq1m_dot_ref;
typedef float (*dotx1t_fn)(const struct janas_block_iq1t *,
                           const struct janas_block_q8k *, size_t);
static dotx1t_fn dotx1t_impl = janas_iq1t_dot_ref;
typedef float (*dotx2t_fn)(const struct janas_block_iq2t *,
                           const struct janas_block_q8k *, size_t);
static dotx2t_fn dotx2t_impl = janas_iq2t_dot_ref;
typedef float (*dotx3t_fn)(const struct janas_block_iq3t *,
                           const struct janas_block_q8k *, size_t);
static dotx3t_fn dotx3t_impl = janas_iq3t_dot_ref;
static dotx3t_fn dotx3ts_impl = janas_iq3ts_dot_ref;
typedef float (*dotx2_fn)(int, const void *, const struct janas_block_q8k *,
                          size_t);
static dotx2_fn dotx2_impl = janas_iq2_dot_ref;
typedef float (*dotx3_fn)(const struct janas_block_iq3xxs *,
                          const struct janas_block_q8k *, size_t);
static dotx3_fn dotx3_impl = janas_iq3xxs_dot_ref;
typedef float (*dot50_fn)(const struct janas_block_q5_0 *,
                          const struct janas_block_q8k *, size_t);
static dot50_fn dot50_impl = janas_q5_0_dot_ref;
typedef float (*dot20_fn)(const struct janas_block_q2_0 *,
                          const struct janas_block_q8k *, size_t);
static dot20_fn dot20_impl = janas_q2_0_dot_ref;
typedef float (*dotpt_fn)(const struct janas_block_ptq1_0 *,
                          const struct janas_block_q8k *, size_t);
static dotpt_fn dotpt_impl = janas_ptq1_0_dot_ref;
typedef float (*dot3_fn)(const struct janas_block_q3k *,
                         const struct janas_block_q8k *, size_t);
static dot3_fn dot3_impl = janas_q3k_dot_ref;
typedef float (*dotis_fn)(const struct janas_block_iq3s *,
                          const struct janas_block_q8k *, size_t);
static dotis_fn dotis_impl = janas_iq3s_dot_ref;
typedef void (*dotn6p_fn)(const struct janas_block_q6kp *, const uint8_t *,
                          const uint8_t *, const struct janas_block_q8k *,
                          size_t, int, size_t, float *);
static dotn6p_fn dot6p_impl; /* NULL: the scalar reference */
static const char *dot_name = "ref";
/* the products of bytes and words in one instruction: AVX-VNNI, or
   AVX-512 VNNI (use_evnni too) */
static int use_vnni, use_evnni;
/* the prompt's tiles on 512 bits (quant_z.h), where AVX-512 VNNI is */
static int use_z __attribute__((unused));
#define KPICK_VNNI(name) (use_evnni ? name##_evnni : name##_vnni)
#define KPICK(name) (use_vnni ? KPICK_VNNI(name) : name##_avx2)
/* Q3_K, Q4_K, Q5_K, Q6_K and Q6_K_P on many vectors through the tiles
   (quant_dotn.h q4k_gemm, q5k_gemm, q6k_gemm); JANAS_CPU_TILES=0 the rows'
   products */
static int use_tiles __attribute__((unused)) = 1; /* x86's tiles alone */
/* The vectors from which the tiles pay: their buffer is filled once for
   the vectors of a call, so on few the rows' products win. bench_kernels
   (BENCH_NV, 2048 columns, 12 threads, 25 Oct 2026): Q4_K, Q5_K and Q6_K
   lose at 8 vectors (Q4_K 28.1 against 23.7 GB/s with AVX-VNNI, 21.0
   against 18.8 with AVX2) and win from 12 (17.5 against 19.8, 13.4
   against 14.8); Q3_K, whose filling costs more, wins from 24 (5.8
   against 6.5) and loses at 16 (8.9 against 8.1). */
#define TILES_MIN_NV 12
#define TILES_MIN_NV_Q3K 20
/* the types in blocks of 32 (BENCH_NV, 12 threads): with AVX2 the tiles
   win from 12 vectors (Q8_0 18.3 against 20.9 GB/s), with AVX-VNNI, whose
   rows' products have no reduction tree either, from 24 (Q8_0 19.6
   against 20.4, at 16 29.3 against 27.8) */
#define TILES_MIN_NV_B32 (use_vnni ? 24 : 12)
/* Q2_0, against its rows' products on reordered activations (BENCH_NV,
   12 threads): with AVX-VNNI the tiles win from 24 vectors (4.6 against
   5.3 GB/s, at 64 1.7 against 2.1), with AVX2 never (at 12 8.0 against
   6.6, at 32 and 64 even), its two-bit values unpacked as cheaply */
#define TILES_MIN_NV_Q20 (use_vnni ? (size_t)24 : SIZE_MAX)

/* Q2_K and the IQ types with grids (BENCH_NV, 12 threads): from 12
   vectors, Q2_K even there (8.6 against 8.2 GB/s with AVX-VNNI), the IQ
   types ahead (IQ3_S 8.8 against 6.4); on 64 1.6 to 2.6 times as fast */
#define TILES_MIN_NV_IQK 12

#if defined(__x86_64__)
/* the blocks every thread measures on: random grid indices, scales 1 */
enum { IQ_PROBE_NB = 64, IQ_PROBE_REPS = 16, IQ_PROBE_ROUNDS = 5 };
static struct janas_block_iq3xxs iq_probe_w[IQ_PROBE_NB];
static struct janas_block_q8k iq_probe_x[IQ_PROBE_NB];
static pthread_once_t iq_probe_once = PTHREAD_ONCE_INIT;

static void iq_probe_init(void)
{
    uint32_t r = 12345u;
    for (size_t b = 0; b < IQ_PROBE_NB; b++) {
        iq_probe_w[b].d = 0x3c00; /* 1.0 */
        for (size_t i = 0; i < sizeof(iq_probe_w[b].qs); i++)
            iq_probe_w[b].qs[i] =
                (uint8_t)((r = r * 1664525u + 1013904223u) >> 24);
        iq_probe_x[b].d = 1.0f;
        for (size_t i = 0; i < JANAS_QK; i++)
            iq_probe_x[b].qs[i] =
                (int8_t)((r = r * 1664525u + 1013904223u) >> 25);
    }
}

/* ns of IQ_PROBE_REPS IQ3_XXS products of the probe's blocks, this thread
   reading the grid the given way */
static double iq_gather_time(int gather)
{
    iq_gather_mine = gather;
    volatile float sink = 0.0f;
    struct timespec a, b;
    clock_gettime(CLOCK_MONOTONIC, &a);
    for (int r = 0; r < IQ_PROBE_REPS; r++)
        sink += dotx3_impl(iq_probe_w, iq_probe_x, IQ_PROBE_NB);
    clock_gettime(CLOCK_MONOTONIC, &b);
    (void)sink;
    return (double)(b.tv_sec - a.tv_sec) * 1e9 +
           (double)(b.tv_nsec - a.tv_nsec);
}

/* This thread's way, chosen once, on its first IQ3 product: the gather
   unless the loads are faster by 2% or more, each way's best of five
   short runs alternated (some 0.3 ms). */
static __attribute__((noinline, cold)) int iq_gather_measure(void)
{
    if (iq_gather_forced >= 0)
        return iq_gather_mine = iq_gather_forced;
    pthread_once(&iq_probe_once, iq_probe_init);
    double best[2] = {1e30, 1e30};
    for (int k = 0; k < IQ_PROBE_ROUNDS; k++)
        for (int g = 0; g < 2; g++) {
            double t = iq_gather_time(g);
            best[g] = t < best[g] ? t : best[g];
        }
    return iq_gather_mine = best[0] * 1.02 <= best[1] ? 0 : 1;
}
#endif

/* Resolved before main: the kernels are first called from pool threads. */
__attribute__((constructor)) static void dot_kernels_init(void)
{
    /* NVFP4's scales, before any kernel reads them (not once a row) */
    pthread_once(&ue4m3_once, ue4m3_init);
#if defined(__x86_64__) /* the tables the x86 kernels read */
    for (int e = 0; e < 256; e++)
        e8m0_tab[e] = janas_e8m0_half((uint8_t)e);
    for (uint32_t i = 0; i < 256; i++) {
        uint64_t m = 0;
        for (int j = 0; j < 8; j++)
            m |= (uint64_t)(i >> j & 1 ? 0xff : 0x01) << 8 * j;
        iq_byte64[i] = m;
    }
    for (uint32_t i = 0; i < 128; i++)
        iq_sign64[i] = iq_byte64[iq_signs(i)];
    __builtin_cpu_init();
    if (__builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma") &&
        __builtin_cpu_supports("f16c")) {
        dot_impl = q4k_dot_avx2;
        dot6_impl = q6k_dot_avx2;
        dot5_impl = q5k_dot_avx2;
        dot80_impl = q8_0_dot_avx2;
        dotnl_impl = iq4nl_dot_avx2;
        dotmx_impl = mxfp4_dot_avx2;
        dotxs_impl = iq4xs_dot_avx2;
        dot40_impl = q4_0_dot_avx2;
        dot51_impl = q5_1_dot_avx2;
        dot41_impl = q4_1_dot_avx2;
        dot50_impl = q5_0_dot_avx2;
        dotx3_impl = iq3xxs_dot_avx2;
        dotx2_impl = iq2_dot_avx2;
        dotx1_impl = iq1m_dot_avx2;
        dotx1t_impl = iq1t_dot_avx2;
        dotx2t_impl = iq2t_dot_avx2;
        dotx3t_impl = iq3t_dot_avx2;
        dotx3ts_impl = iq3ts_dot_avx2;
        dotx1s_impl = iq1s_dot_avx2;
        dot2k_impl = q2k_dot_avx2;
        dot20_impl = q2_0_dot_avx2;
        dotpt_impl = ptq1_0_dot_avx2;
        dot3_impl = q3k_dot_avx2;
        dotis_impl = iq3s_dot_avx2;
        dot6p_impl = q6kp_dotn_avx2;
        dot_name = "avx2";
        const char *qg = getenv("JANAS_CPU_TILES");
        use_tiles = !(qg && atoi(qg) == 0);
        const char *k = getenv("JANAS_KERNELS"); /* avx2: no VNNI */
        int plain = k && !strcmp(k, "avx2");
        /* 256: the tiles on 256 bits even where 512 are there */
        int z = !plain && !(k && !strcmp(k, "256")) &&
                __builtin_cpu_supports("avx512f") &&
                __builtin_cpu_supports("avx512bw") &&
                __builtin_cpu_supports("avx512vl") &&
                __builtin_cpu_supports("avx512vnni");
        if (__builtin_cpu_supports("avxvnni") && !plain) {
            use_vnni = 1;
            dot_impl = q4k_dot_vnni;
            dot6_impl = q6k_dot_vnni;
            dot5_impl = q5k_dot_vnni;
            dot80_impl = q8_0_dot_vnni;
            dotnl_impl = iq4nl_dot_vnni;
            dotmx_impl = mxfp4_dot_vnni;
            dotxs_impl = iq4xs_dot_vnni;
            dot40_impl = q4_0_dot_vnni;
            dot51_impl = q5_1_dot_vnni;
            dot41_impl = q4_1_dot_vnni;
            dot50_impl = q5_0_dot_vnni;
            dotx3_impl = iq3xxs_dot_vnni;
            dotx2_impl = iq2_dot_vnni;
            dotx1_impl = iq1m_dot_vnni;
            dotx1t_impl = iq1t_dot_vnni;
            dotx2t_impl = iq2t_dot_vnni;
            dotx3t_impl = iq3t_dot_vnni;
            dotx3ts_impl = iq3ts_dot_vnni;
            dotx1s_impl = iq1s_dot_vnni;
            dot2k_impl = q2k_dot_vnni;
            dot20_impl = q2_0_dot_vnni;
            dotpt_impl = ptq1_0_dot_vnni;
            dot3_impl = q3k_dot_vnni;
            dotis_impl = iq3s_dot_vnni;
            dot6p_impl = q6kp_dotn_vnni;
            dot_name = z ? "avx-vnni (512-bit tiles)" : "avx-vnni";
        } else if (__builtin_cpu_supports("avx512vnni") &&
                   __builtin_cpu_supports("avx512vl") && !plain) {
            use_vnni = use_evnni = 1;
            dot_impl = q4k_dot_evnni;
            dot6_impl = q6k_dot_evnni;
            dot5_impl = q5k_dot_evnni;
            dot80_impl = q8_0_dot_evnni;
            dotnl_impl = iq4nl_dot_evnni;
            dotmx_impl = mxfp4_dot_evnni;
            dotxs_impl = iq4xs_dot_evnni;
            dot40_impl = q4_0_dot_evnni;
            dot51_impl = q5_1_dot_evnni;
            dot41_impl = q4_1_dot_evnni;
            dot50_impl = q5_0_dot_evnni;
            dotx3_impl = iq3xxs_dot_evnni;
            dotx2_impl = iq2_dot_evnni;
            dotx1_impl = iq1m_dot_evnni;
            dotx1t_impl = iq1t_dot_evnni;
            dotx2t_impl = iq2t_dot_evnni;
            dotx3t_impl = iq3t_dot_evnni;
            dotx3ts_impl = iq3ts_dot_evnni;
            dotx1s_impl = iq1s_dot_evnni;
            dot2k_impl = q2k_dot_evnni;
            dot20_impl = q2_0_dot_evnni;
            dotpt_impl = ptq1_0_dot_evnni;
            dot3_impl = q3k_dot_evnni;
            dotis_impl = iq3s_dot_evnni;
            dot6p_impl = q6kp_dotn_evnni;
            dot_name = z ? "avx512-vnni (512-bit tiles)" : "avx512-vnni";
        } else if (plain && (__builtin_cpu_supports("avxvnni") ||
                             (__builtin_cpu_supports("avx512vnni") &&
                              __builtin_cpu_supports("avx512vl")))) {
            dot_name = "avx2 (VNNI left out: JANAS_KERNELS=avx2)";
        }
        use_z = z && use_vnni;
        const char *ig = getenv("JANAS_IQ_GATHER");
        if (ig)
            iq_gather_forced = atoi(ig) != 0;
    }
#elif defined(__aarch64__)
    /* Advanced SIMD is every ARMv8-A processor's: no check needed; the dot
       product instructions where the processor says it has them, unless
       JANAS_KERNELS=neon (the two give the same bits) */
    const char *k = getenv("JANAS_KERNELS");
    int sdot = !(k && strcmp(k, "neon") == 0) && arm_has_sdot();
    dot_impl = sdot ? q4k_dot_sdot : q4k_dot_neon;
    dot6_impl = sdot ? q6k_dot_sdot : q6k_dot_neon;
    dot5_impl = sdot ? q5k_dot_sdot : q5k_dot_neon;
    dot80_impl = sdot ? q8_0_dot_sdot : q8_0_dot_neon;
    dotnl_impl = sdot ? iq4nl_dot_sdot : iq4nl_dot_neon;
    dot40_impl = sdot ? q4_0_dot_sdot : q4_0_dot_neon;
    dotmx_impl = sdot ? mxfp4_dot_sdot : mxfp4_dot_neon;
    dotxs_impl = sdot ? iq4xs_dot_sdot : iq4xs_dot_neon;
    dot50_impl = sdot ? q5_0_dot_sdot : q5_0_dot_neon;
    dot41_impl = sdot ? q4_1_dot_sdot : q4_1_dot_neon;
    dot51_impl = sdot ? q5_1_dot_sdot : q5_1_dot_neon;
    dot2k_impl = sdot ? q2k_dot_sdot : q2k_dot_neon;
    dot3_impl = sdot ? q3k_dot_sdot : q3k_dot_neon;
    dotx2_impl = sdot ? iq2_dot_sdot : iq2_dot_neon;
    dotx1_impl = sdot ? iq1m_dot_sdot : iq1m_dot_neon;
    dotx1s_impl = sdot ? iq1s_dot_sdot : iq1s_dot_neon;
    dotx3_impl = sdot ? iq3xxs_dot_sdot : iq3xxs_dot_neon;
    dotis_impl = sdot ? iq3s_dot_sdot : iq3s_dot_neon;
    dotx1t_impl = sdot ? iq1t_dot_sdot : iq1t_dot_neon;
    dotx2t_impl = sdot ? iq2t_dot_sdot : iq2t_dot_neon;
    dotx3t_impl = sdot ? iq3t_dot_sdot : iq3t_dot_neon;
    dotx3ts_impl = sdot ? iq3ts_dot_sdot : iq3ts_dot_neon;
    use_sdot = sdot;
    dot_name = sdot ? "neon-sdot" : "neon";
#endif
}

int janas_use_vnni(void)
{
    return use_vnni + use_evnni;
}

float janas_q4k_dot(const struct janas_block_q4k *w,
                    const struct janas_block_q8k *x, size_t nb)
{
    return dot_impl(w, x, nb);
}

float janas_q5k_dot(const struct janas_block_q5k *w,
                    const struct janas_block_q8k *x, size_t nb)
{
    return dot5_impl(w, x, nb);
}

float janas_q8_0_dot(const struct janas_block_q8_0 *w,
                     const struct janas_block_q8k *x, size_t nb)
{
    return dot80_impl(w, x, nb);
}

float janas_iq4nl_dot(const struct janas_block_iq4nl *w,
                      const struct janas_block_q8k *x, size_t nb)
{
    return dotnl_impl(w, x, nb);
}

float janas_iq4xs_dot(const struct janas_block_iq4xs *w,
                      const struct janas_block_q8k *x, size_t nb)
{
    return dotxs_impl(w, x, nb);
}

#if defined(__x86_64__)
/* NVFP4 with AVX2: a block of 32 activations at a time, its two
   sub-blocks' codes in their order (low nibbles then high, each sub-block's
   eight bytes) through the table, sign and abs into maddubs; each
   sub-block's exact sum, then the lane's two fmas of the reference, in its
   order: the same bits. */
__attribute__((target("avx2,fma"))) static float
nvfp4_dot_avx2(const struct janas_block_nvfp4 *w,
               const struct janas_block_q8k *x, size_t nb)
{
    const __m128i tbl = _mm_loadu_si128((const __m128i *)janas_mxfp4_values);
    const __m128i m4 = _mm_set1_epi8(15);
    const __m256i one = _mm256_set1_epi16(1);
    __m256 acc = _mm256_setzero_ps(); /* lane k: the reference's acc[k] */
    for (size_t b = 0; b < nb; b++) {
        const struct janas_block_nvfp4 *wb = w + 4 * b;
        __m256i p[8];
        for (int k = 0; k < 8; k++) {
            __m128i q =
                _mm_loadu_si128((const __m128i *)(wb[k / 2].qs + 16 * (k % 2)));
            __m128i lo = _mm_shuffle_epi8(tbl, _mm_and_si128(q, m4));
            __m128i hi =
                _mm_shuffle_epi8(tbl, _mm_and_si128(_mm_srli_epi16(q, 4), m4));
            __m256i wv = _mm256_set_m128i(_mm_unpackhi_epi64(lo, hi),
                                          _mm_unpacklo_epi64(lo, hi));
            __m256i av =
                _mm256_loadu_si256((const __m256i *)(x[b].qs32 + 32 * k));
            p[k] = _mm256_madd_epi16(
                _mm256_maddubs_epi16(_mm256_sign_epi8(wv, wv),
                                     _mm256_sign_epi8(av, wv)),
                one);
        }
        /* each vector's two halves summed: [A0..A3 | B0..B3] for k 0-3,
           A the first sub-block of block k, B the second */
        __m256i h03 = _mm256_hadd_epi32(_mm256_hadd_epi32(p[0], p[1]),
                                        _mm256_hadd_epi32(p[2], p[3]));
        __m256i h47 = _mm256_hadd_epi32(_mm256_hadd_epi32(p[4], p[5]),
                                        _mm256_hadd_epi32(p[6], p[7]));
        __m256 ia =
            _mm256_cvtepi32_ps(_mm256_permute2x128_si256(h03, h47, 0x20));
        __m256 ib =
            _mm256_cvtepi32_ps(_mm256_permute2x128_si256(h03, h47, 0x31));
        __m256 d8 = _mm256_loadu_ps(x[b].d32);
        __m256 sa = _mm256_set_ps(ue4m3_tab[wb[3].d[2]], ue4m3_tab[wb[3].d[0]],
                                  ue4m3_tab[wb[2].d[2]], ue4m3_tab[wb[2].d[0]],
                                  ue4m3_tab[wb[1].d[2]], ue4m3_tab[wb[1].d[0]],
                                  ue4m3_tab[wb[0].d[2]], ue4m3_tab[wb[0].d[0]]);
        __m256 sb = _mm256_set_ps(ue4m3_tab[wb[3].d[3]], ue4m3_tab[wb[3].d[1]],
                                  ue4m3_tab[wb[2].d[3]], ue4m3_tab[wb[2].d[1]],
                                  ue4m3_tab[wb[1].d[3]], ue4m3_tab[wb[1].d[1]],
                                  ue4m3_tab[wb[0].d[3]], ue4m3_tab[wb[0].d[1]]);
        acc = _mm256_fmadd_ps(_mm256_mul_ps(d8, sa), ia, acc);
        acc = _mm256_fmadd_ps(_mm256_mul_ps(d8, sb), ib, acc);
    }
    return janas_hsum8(acc);
}
#endif

#if defined(__x86_64__)
/* The same on g vectors (up to 8) xs blocks apart: the weights decoded
   once a block for all of them, each vector's arithmetic that of
   nvfp4_dot_avx2: the same bits. */
__attribute__((target("avx2,fma"))) static void
nvfp4_dotn_avx2(const struct janas_block_nvfp4 *w,
                const struct janas_block_q8k *x, size_t xs, int g, size_t nb,
                float *r)
{
    const __m128i tbl = _mm_loadu_si128((const __m128i *)janas_mxfp4_values);
    const __m128i m4 = _mm_set1_epi8(15);
    const __m256i one = _mm256_set1_epi16(1);
    __m256 acc[8];
    for (int v = 0; v < g; v++)
        acc[v] = _mm256_setzero_ps();
    for (size_t b = 0; b < nb; b++) {
        const struct janas_block_nvfp4 *wb = w + 4 * b;
        __m256i wv[8], aw[8];
        for (int k = 0; k < 8; k++) {
            __m128i q =
                _mm_loadu_si128((const __m128i *)(wb[k / 2].qs + 16 * (k % 2)));
            __m128i lo = _mm_shuffle_epi8(tbl, _mm_and_si128(q, m4));
            __m128i hi =
                _mm_shuffle_epi8(tbl, _mm_and_si128(_mm_srli_epi16(q, 4), m4));
            wv[k] = _mm256_set_m128i(_mm_unpackhi_epi64(lo, hi),
                                     _mm_unpacklo_epi64(lo, hi));
            aw[k] = _mm256_sign_epi8(wv[k], wv[k]);
        }
        __m256 sa = _mm256_set_ps(ue4m3_tab[wb[3].d[2]], ue4m3_tab[wb[3].d[0]],
                                  ue4m3_tab[wb[2].d[2]], ue4m3_tab[wb[2].d[0]],
                                  ue4m3_tab[wb[1].d[2]], ue4m3_tab[wb[1].d[0]],
                                  ue4m3_tab[wb[0].d[2]], ue4m3_tab[wb[0].d[0]]);
        __m256 sb = _mm256_set_ps(ue4m3_tab[wb[3].d[3]], ue4m3_tab[wb[3].d[1]],
                                  ue4m3_tab[wb[2].d[3]], ue4m3_tab[wb[2].d[1]],
                                  ue4m3_tab[wb[1].d[3]], ue4m3_tab[wb[1].d[1]],
                                  ue4m3_tab[wb[0].d[3]], ue4m3_tab[wb[0].d[1]]);
        for (int v = 0; v < g; v++) {
            const struct janas_block_q8k *xb = x + (size_t)v * xs + b;
            __m256i p[8];
            for (int k = 0; k < 8; k++)
                p[k] = _mm256_madd_epi16(
                    _mm256_maddubs_epi16(
                        aw[k], _mm256_sign_epi8(
                                   _mm256_loadu_si256(
                                       (const __m256i *)(xb->qs32 + 32 * k)),
                                   wv[k])),
                    one);
            __m256i h03 = _mm256_hadd_epi32(_mm256_hadd_epi32(p[0], p[1]),
                                            _mm256_hadd_epi32(p[2], p[3]));
            __m256i h47 = _mm256_hadd_epi32(_mm256_hadd_epi32(p[4], p[5]),
                                            _mm256_hadd_epi32(p[6], p[7]));
            __m256 ia =
                _mm256_cvtepi32_ps(_mm256_permute2x128_si256(h03, h47, 0x20));
            __m256 ib =
                _mm256_cvtepi32_ps(_mm256_permute2x128_si256(h03, h47, 0x31));
            __m256 d8 = _mm256_loadu_ps(xb->d32);
            acc[v] = _mm256_fmadd_ps(_mm256_mul_ps(d8, sa), ia, acc[v]);
            acc[v] = _mm256_fmadd_ps(_mm256_mul_ps(d8, sb), ib, acc[v]);
        }
    }
    for (int v = 0; v < g; v++)
        r[v] = janas_hsum8(acc[v]);
}
#endif

#if defined(__x86_64__)
/* nvfp4_dotn_avx2 with AVX-VNNI: the codes through the table plus 12 (0 to
   24, unsigned) into one dpbusd with the activations as they are, in
   place of the signs, maddubs and madd; each sub-block's sum then less 12
   times its activations' (the Q8_K block's bsums32, a sum of 16 each).
   Integers either way, exact: the same sums, then the same arithmetic,
   the same bits. */
__attribute__((target("avx2,fma,avxvnni"))) static void
nvfp4_dotn_vnni(const struct janas_block_nvfp4 *w,
                const struct janas_block_q8k *x, size_t xs, int g, size_t nb,
                float *r)
{
    const __m128i tbl =
        _mm_add_epi8(_mm_loadu_si128((const __m128i *)janas_mxfp4_values),
                     _mm_set1_epi8(12));
    const __m128i m4 = _mm_set1_epi8(15);
    const __m256i evens = _mm256_set1_epi32(1), twelve = _mm256_set1_epi32(12);
    __m256 acc[8];
    for (int v = 0; v < g; v++)
        acc[v] = _mm256_setzero_ps();
    for (size_t b = 0; b < nb; b++) {
        const struct janas_block_nvfp4 *wb = w + 4 * b;
        __m256i wv[8];
        for (int k = 0; k < 8; k++) {
            __m128i q =
                _mm_loadu_si128((const __m128i *)(wb[k / 2].qs + 16 * (k % 2)));
            __m128i lo = _mm_shuffle_epi8(tbl, _mm_and_si128(q, m4));
            __m128i hi =
                _mm_shuffle_epi8(tbl, _mm_and_si128(_mm_srli_epi16(q, 4), m4));
            wv[k] = _mm256_set_m128i(_mm_unpackhi_epi64(lo, hi),
                                     _mm_unpacklo_epi64(lo, hi));
        }
        __m256 sa = _mm256_set_ps(ue4m3_tab[wb[3].d[2]], ue4m3_tab[wb[3].d[0]],
                                  ue4m3_tab[wb[2].d[2]], ue4m3_tab[wb[2].d[0]],
                                  ue4m3_tab[wb[1].d[2]], ue4m3_tab[wb[1].d[0]],
                                  ue4m3_tab[wb[0].d[2]], ue4m3_tab[wb[0].d[0]]);
        __m256 sb = _mm256_set_ps(ue4m3_tab[wb[3].d[3]], ue4m3_tab[wb[3].d[1]],
                                  ue4m3_tab[wb[2].d[3]], ue4m3_tab[wb[2].d[1]],
                                  ue4m3_tab[wb[1].d[3]], ue4m3_tab[wb[1].d[1]],
                                  ue4m3_tab[wb[0].d[3]], ue4m3_tab[wb[0].d[1]]);
        for (int v = 0; v < g; v++) {
            const struct janas_block_q8k *xb = x + (size_t)v * xs + b;
            __m256i p[8];
            for (int k = 0; k < 8; k++)
                p[k] = _mm256_dpbusd_avx_epi32(
                    _mm256_setzero_si256(), wv[k],
                    _mm256_loadu_si256((const __m256i *)(xb->qs32 + 32 * k)));
            __m256i h03 = _mm256_hadd_epi32(_mm256_hadd_epi32(p[0], p[1]),
                                            _mm256_hadd_epi32(p[2], p[3]));
            __m256i h47 = _mm256_hadd_epi32(_mm256_hadd_epi32(p[4], p[5]),
                                            _mm256_hadd_epi32(p[6], p[7]));
            /* the sub-blocks' activation sums: A the even ones of bsums32,
               B the odd, in the order of k */
            __m256i bs = _mm256_loadu_si256((const __m256i *)xb->bsums32);
            __m256i bsa = _mm256_madd_epi16(bs, evens);
            __m256i bsb = _mm256_madd_epi16(_mm256_srli_epi32(bs, 16), evens);
            __m256i ra =
                _mm256_sub_epi32(_mm256_permute2x128_si256(h03, h47, 0x20),
                                 _mm256_mullo_epi32(bsa, twelve));
            __m256i rb =
                _mm256_sub_epi32(_mm256_permute2x128_si256(h03, h47, 0x31),
                                 _mm256_mullo_epi32(bsb, twelve));
            __m256 ia = _mm256_cvtepi32_ps(ra), ib = _mm256_cvtepi32_ps(rb);
            __m256 d8 = _mm256_loadu_ps(xb->d32);
            acc[v] = _mm256_fmadd_ps(_mm256_mul_ps(d8, sa), ia, acc[v]);
            acc[v] = _mm256_fmadd_ps(_mm256_mul_ps(d8, sb), ib, acc[v]);
        }
    }
    for (int v = 0; v < g; v++)
        r[v] = janas_hsum8(acc[v]);
}
#endif

float janas_nvfp4_dot(const struct janas_block_nvfp4 *w,
                      const struct janas_block_q8k *x, size_t nb)
{
#if defined(__x86_64__)
    if (use_avx2_fma)
        return nvfp4_dot_avx2(w, x, nb);
#elif defined(__aarch64__)
    return use_sdot ? nvfp4_dot_sdot(w, x, nb) : nvfp4_dot_neon(w, x, nb);
#endif
    return janas_nvfp4_dot_ref(w, x, nb);
}

float janas_mxfp4_dot(const struct janas_block_mxfp4 *w,
                      const struct janas_block_q8k *x, size_t nb)
{
    return dotmx_impl(w, x, nb);
}

float janas_q4_0_dot(const struct janas_block_q4_0 *w,
                     const struct janas_block_q8k *x, size_t nb)
{
    return dot40_impl(w, x, nb);
}

float janas_q5_1_dot(const struct janas_block_q5_1 *w,
                     const struct janas_block_q8k *x, size_t nb)
{
    return dot51_impl(w, x, nb);
}

float janas_q4_1_dot(const struct janas_block_q4_1 *w,
                     const struct janas_block_q8k *x, size_t nb)
{
    return dot41_impl(w, x, nb);
}

float janas_q5_0_dot(const struct janas_block_q5_0 *w,
                     const struct janas_block_q8k *x, size_t nb)
{
    return dot50_impl(w, x, nb);
}

float janas_iq3xxs_dot(const struct janas_block_iq3xxs *w,
                       const struct janas_block_q8k *x, size_t nb)
{
    return dotx3_impl(w, x, nb);
}

float janas_iq2_dot(int type, const void *w, const struct janas_block_q8k *x,
                    size_t nb)
{
    return dotx2_impl(type, w, x, nb);
}

float janas_q2k_dot(const struct janas_block_q2k *w,
                    const struct janas_block_q8k *x, size_t nb)
{
    return dot2k_impl(w, x, nb);
}

float janas_iq1s_dot(const struct janas_block_iq1s *w,
                     const struct janas_block_q8k *x, size_t nb)
{
    return dotx1s_impl(w, x, nb);
}

float janas_iq1m_dot(const struct janas_block_iq1m *w,
                     const struct janas_block_q8k *x, size_t nb)
{
    return dotx1_impl(w, x, nb);
}

float janas_iq1t_dot(const struct janas_block_iq1t *w,
                     const struct janas_block_q8k *x, size_t nb)
{
    return dotx1t_impl(w, x, nb);
}

float janas_iq2t_dot(const struct janas_block_iq2t *w,
                     const struct janas_block_q8k *x, size_t nb)
{
    return dotx2t_impl(w, x, nb);
}

float janas_iq3t_dot(const struct janas_block_iq3t *w,
                     const struct janas_block_q8k *x, size_t nb)
{
    return dotx3t_impl(w, x, nb);
}

float janas_iq3ts_dot(const struct janas_block_iq3t *w,
                      const struct janas_block_q8k *x, size_t nb)
{
    return dotx3ts_impl(w, x, nb);
}

float janas_q2_0_dot(const struct janas_block_q2_0 *w,
                     const struct janas_block_q8k *x, size_t nb)
{
    return dot20_impl(w, x, nb);
}

float janas_ptq1_0_dot(const struct janas_block_ptq1_0 *w,
                       const struct janas_block_q8k *x, size_t nb)
{
    return dotpt_impl(w, x, nb);
}

float janas_q3k_dot(const struct janas_block_q3k *w,
                    const struct janas_block_q8k *x, size_t nb)
{
    return dot3_impl(w, x, nb);
}

float janas_iq3s_dot(const struct janas_block_iq3s *w,
                     const struct janas_block_q8k *x, size_t nb)
{
    return dotis_impl(w, x, nb);
}

const char *janas_q4k_kernel_name(void)
{
    return dot_name;
}

float janas_q6k_dot(const struct janas_block_q6k *w,
                    const struct janas_block_q8k *x, size_t nb)
{
    return dot6_impl(w, x, nb);
}

float janas_q6kp_dot(const struct janas_block_q6kp *w, const uint8_t *p1,
                     const uint8_t *p0, const struct janas_block_q8k *x,
                     size_t nb)
{
    if (dot6p_impl) {
        float r;
        dot6p_impl(w, p1, p0, x, 0, 1, nb, &r);
        return r;
    }
    return janas_q6kp_dot_ref(w, p1, p0, x, nb);
}

size_t janas_q6k_tile_rows(int type, const void *w, size_t row_bytes,
                           const uint8_t *p1, const uint8_t *p0, size_t pb,
                           const struct janas_block_q8k *x, size_t x_stride,
                           size_t nv, size_t nb, size_t rows, float *y,
                           size_t y_stride)
{
#if defined(__x86_64__)
    size_t r8 = rows / 8 * 8;
    if (!use_tiles || !dot6p_impl ||
        nv < (type == JANAS_Q3_K ? TILES_MIN_NV_Q3K : TILES_MIN_NV) || !r8 ||
        (type != JANAS_Q6_K && type != JANAS_Q6_K_P && type != JANAS_Q3_K))
        return 0;
    /* q6k_gemm's L: 0 Q6_K, 1-3 Q6_K_P's level, 4 Q3_K */
    int level = type == JANAS_Q6_K   ? 0
                : type == JANAS_Q3_K ? 4
                : p0                 ? 3
                : p1                 ? 2
                                     : 1;
    size_t r16 = use_z ? r8 / 16 * 16 : 0;
    if (r16)
        q6k_gemm_z(w, row_bytes, p1, p0, pb, x, x_stride, nv, nb, r16, y,
                   y_stride, level);
    if (r8 > r16)
        (KPICK(q6k_gemm))((const char *)w + r16 * row_bytes, row_bytes,
                          p1 ? p1 + r16 * pb : NULL, p0 ? p0 + r16 * pb : NULL,
                          pb, x, x_stride, nv, nb, r8 - r16, y + r16, y_stride,
                          level);
    return r8;
#else
    (void)type, (void)w, (void)row_bytes, (void)p1, (void)p0, (void)pb;
    (void)x, (void)x_stride, (void)nv, (void)nb, (void)rows, (void)y;
    (void)y_stride;
    return 0;
#endif
}

void janas_q6kp_dot_multi(const struct janas_block_q6kp *w, const uint8_t *p1,
                          const uint8_t *p0, const struct janas_block_q8k *x,
                          size_t x_stride, size_t nv, size_t nb, float *out,
                          size_t out_stride)
{
    size_t v = 0;
    if (dot6p_impl) {
        float r[8];
        int g = 1;
        for (; v < nv; v += (size_t)g) {
            g = nv - v >= 8 ? 8 : (int)(nv - v);
            dot6p_impl(w, p1, p0, x + v * x_stride, x_stride, g, nb, r);
            for (int i = 0; i < g; i++)
                out[(v + (size_t)i) * out_stride] = r[i];
        }
        return;
    }
    for (; v < nv; v++)
        out[v * out_stride] =
            janas_q6kp_dot_ref(w, p1, p0, x + v * x_stride, nb);
}

size_t janas_qtype_block_size(int type)
{
    switch (type) {
    case JANAS_Q6_K_P:
    case JANAS_Q6_K_PN:
        return sizeof(struct janas_block_q6kp);
    case JANAS_Q4_K:
        return sizeof(struct janas_block_q4k);
    case JANAS_Q6_K:
        return sizeof(struct janas_block_q6k);
    case JANAS_Q5_K:
        return sizeof(struct janas_block_q5k);
    case JANAS_Q8_0:
        return 8 * sizeof(struct janas_block_q8_0);
    case JANAS_BF16:
        return JANAS_QK * sizeof(uint16_t);
    case JANAS_IQ4_NL:
        return 8 * sizeof(struct janas_block_iq4nl);
    case JANAS_MXFP4:
        return 8 * sizeof(struct janas_block_mxfp4);
    case JANAS_NVFP4:
        return 4 * sizeof(struct janas_block_nvfp4);
    case JANAS_Q4_0:
        return 8 * sizeof(struct janas_block_q4_0);
    case JANAS_Q5_1:
        return 8 * sizeof(struct janas_block_q5_1);
    case JANAS_Q4_1:
        return 8 * sizeof(struct janas_block_q4_1);
    case JANAS_Q5_0:
        return 8 * sizeof(struct janas_block_q5_0);
    case JANAS_Q2_0:
        return 4 * sizeof(struct janas_block_q2_0);
    case JANAS_PTQ1_P:
    case JANAS_PTQ1_0:
        return 2 * sizeof(struct janas_block_ptq1_0);
    case JANAS_Q3_K:
        return sizeof(struct janas_block_q3k);
    case JANAS_Q2_K:
        return sizeof(struct janas_block_q2k);
    case JANAS_IQ3_S:
        return sizeof(struct janas_block_iq3s);
    case JANAS_IQ3_XXS:
        return sizeof(struct janas_block_iq3xxs);
    case JANAS_IQ2_XXS:
    case JANAS_IQ2_XS:
    case JANAS_IQ2_S:
        return iq2_size(type);
    case JANAS_IQ1_M:
        return sizeof(struct janas_block_iq1m);
    case JANAS_IQ1_T:
        return sizeof(struct janas_block_iq1t);
    case JANAS_IQ2_T:
        return sizeof(struct janas_block_iq2t);
    case JANAS_IQ3_T:
    case JANAS_IQ3_TS:
        return sizeof(struct janas_block_iq3t);
    case JANAS_IQ1_S:
        return sizeof(struct janas_block_iq1s);
    case JANAS_IQ4_XS:
        return sizeof(struct janas_block_iq4xs);
    default:
        return 0;
    }
}

void janas_dequantize(int type, const void *w, float *y, size_t n)
{
    switch (type) {
    case JANAS_BF16:
        janas_bf16w_dequantize(w, y, n);
        return;
    case JANAS_Q4_K:
        janas_q4k_dequantize(w, y, n);
        return;
    case JANAS_Q6_K:
        janas_q6k_dequantize(w, y, n);
        return;
    case JANAS_Q5_K:
        janas_q5k_dequantize(w, y, n);
        return;
    case JANAS_Q8_0:
        janas_q8_0_dequantize(w, y, n);
        return;
    case JANAS_IQ4_NL:
        janas_iq4nl_dequantize(w, y, n);
        return;
    case JANAS_MXFP4:
        janas_mxfp4_dequantize(w, y, n);
        return;
    case JANAS_NVFP4:
        janas_nvfp4_dequantize(w, y, n);
        return;
    case JANAS_IQ4_XS:
        janas_iq4xs_dequantize(w, y, n);
        return;
    case JANAS_Q4_0:
        janas_q4_0_dequantize(w, y, n);
        return;
    case JANAS_Q5_1:
        janas_q5_1_dequantize(w, y, n);
        return;
    case JANAS_Q4_1:
        janas_q4_1_dequantize(w, y, n);
        return;
    case JANAS_Q5_0:
        janas_q5_0_dequantize(w, y, n);
        return;
    case JANAS_PTQ1_0:
        janas_ptq1_0_dequantize(w, y, n);
        break;
    case JANAS_Q2_0:
        janas_q2_0_dequantize(w, y, n);
        return;
    case JANAS_Q3_K:
        janas_q3k_dequantize(w, y, n);
        return;
    case JANAS_Q2_K:
        janas_q2k_dequantize(w, y, n);
        return;
    case JANAS_IQ3_S:
        janas_iq3s_dequantize(w, y, n);
        return;
    case JANAS_IQ3_XXS:
        janas_iq3xxs_dequantize(w, y, n);
        return;
    case JANAS_IQ2_XXS:
    case JANAS_IQ2_XS:
    case JANAS_IQ2_S:
        janas_iq2_dequantize(type, w, y, n);
        return;
    case JANAS_IQ1_M:
        janas_iq1m_dequantize(w, y, n);
        return;
    case JANAS_IQ1_T:
        janas_iq1t_dequantize(w, y, n);
        return;
    case JANAS_IQ2_T:
        janas_iq2t_dequantize(w, y, n);
        return;
    case JANAS_IQ3_T:
        janas_iq3t_dequantize(w, y, n);
        return;
    case JANAS_IQ3_TS:
        janas_iq3ts_dequantize(w, y, n);
        return;
    case JANAS_IQ1_S:
        janas_iq1s_dequantize(w, y, n);
        return;
    default:
        /* callers check janas_qtype_block_size first: this is a bug */
        abort();
    }
}

void janas_dequantize_rows(int type, const void *w, size_t rows, size_t cols,
                           float *y)
{
    if (type != JANAS_PTQ1_P) {
        janas_dequantize(type, w, y, rows * cols);
        return;
    }
    /* a row at a time out of its panel, as PTQ1_0 (the same trits and d) */
    struct janas_block_ptq1_0 *row =
        malloc(cols / 128 * sizeof(struct janas_block_ptq1_0));
    if (!row)
        abort();
    for (size_t r = 0; r < rows; r++) {
        janas_ptq1_p_row(w, cols, r, row);
        janas_ptq1_0_dequantize(row, y + r * cols, cols);
    }
    free(row);
}

float janas_dot(int type, const void *w, const struct janas_block_q8k *x,
                size_t nb)
{
    switch (type) {
    case JANAS_BF16:
        return janas_bf16w_dot(w, x, nb);
    case JANAS_Q4_K:
        return janas_q4k_dot(w, x, nb);
    case JANAS_Q6_K:
        return janas_q6k_dot(w, x, nb);
    case JANAS_Q5_K:
        return janas_q5k_dot(w, x, nb);
    case JANAS_Q8_0:
        return janas_q8_0_dot(w, x, nb);
    case JANAS_IQ4_NL:
        return janas_iq4nl_dot(w, x, nb);
    case JANAS_MXFP4:
        return janas_mxfp4_dot(w, x, nb);
    case JANAS_NVFP4:
        return janas_nvfp4_dot(w, x, nb);
    case JANAS_IQ4_XS:
        return janas_iq4xs_dot(w, x, nb);
    case JANAS_Q4_0:
        return janas_q4_0_dot(w, x, nb);
    case JANAS_Q5_1:
        return janas_q5_1_dot(w, x, nb);
    case JANAS_Q4_1:
        return janas_q4_1_dot(w, x, nb);
    case JANAS_Q5_0:
        return janas_q5_0_dot(w, x, nb);
    case JANAS_Q2_0:
        return janas_q2_0_dot(w, x, nb);
    case JANAS_PTQ1_0:
        return janas_ptq1_0_dot(w, x, nb);
    case JANAS_Q3_K:
        return janas_q3k_dot(w, x, nb);
    case JANAS_Q2_K:
        return janas_q2k_dot(w, x, nb);
    case JANAS_IQ3_S:
        return janas_iq3s_dot(w, x, nb);
    case JANAS_IQ3_XXS:
        return janas_iq3xxs_dot(w, x, nb);
    case JANAS_IQ2_XXS:
    case JANAS_IQ2_XS:
    case JANAS_IQ2_S:
        return janas_iq2_dot(type, w, x, nb);
    case JANAS_IQ1_M:
        return janas_iq1m_dot(w, x, nb);
    case JANAS_IQ1_T:
        return janas_iq1t_dot(w, x, nb);
    case JANAS_IQ2_T:
        return janas_iq2t_dot(w, x, nb);
    case JANAS_IQ3_T:
        return janas_iq3t_dot(w, x, nb);
    case JANAS_IQ3_TS:
        return janas_iq3ts_dot(w, x, nb);
    case JANAS_IQ1_S:
        return janas_iq1s_dot(w, x, nb);
    case JANAS_Q6_K_P: /* the base plane alone: two bits per weight */
        return janas_q6kp_dot(w, NULL, NULL, x, nb);
    default:
        /* callers check janas_qtype_block_size first: this is a bug */
        abort();
    }
}

/* The AVX2 kernels' computation in portable code, the same bits: element
   i of the whole sixteens in lane i % 8 of accumulator (i / 8) % 2 by
   fused multiply-adds, the two accumulators added lane by lane, the eight
   lanes as janas_hsum8, then the rest multiplied and added one at a time
   (as janas_dot_f16 and the GPU's dense_lanes.comp). */
float janas_dot_f32_ref(const float *a, const float *b, size_t n)
{
    float acc[16] = {0}, l[8];
    size_t i = 0;
    for (; i < n / 16 * 16; i++)
        acc[(i / 8) % 2 * 8 + i % 8] =
            fmaf(a[i], b[i], acc[(i / 8) % 2 * 8 + i % 8]);
    for (int k = 0; k < 8; k++)
        l[k] = acc[k] + acc[8 + k];
    float s = ((l[0] + l[4]) + (l[2] + l[6])) + ((l[1] + l[5]) + (l[3] + l[7]));
    for (; i < n; i++)
        s += a[i] * b[i];
    return s;
}

/* the whole eights fused, the rest multiplied and added: axpy_f32_avx2 */
void janas_axpy_f32_ref(float *y, float a, const float *x, size_t n)
{
    size_t i = 0;
    for (; i < n / 8 * 8; i++)
        y[i] = fmaf(a, x[i], y[i]);
    for (; i < n; i++)
        y[i] += a * x[i];
}

#if defined(__x86_64__)
__attribute__((target("avx2,fma"))) static float
dot_f32_avx2(const float *a, const float *b, size_t n)
{
    __m256 s0 = _mm256_setzero_ps(), s1 = _mm256_setzero_ps();
    size_t i = 0;
    for (; i + 16 <= n; i += 16) {
        s0 =
            _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), s0);
        s1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 8),
                             _mm256_loadu_ps(b + i + 8), s1);
    }
    s0 = _mm256_add_ps(s0, s1);
    __m128 s =
        _mm_add_ps(_mm256_castps256_ps128(s0), _mm256_extractf128_ps(s0, 1));
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    s = _mm_add_ss(s, _mm_movehdup_ps(s));
    float r = _mm_cvtss_f32(s);
    for (; i < n; i++)
        r += a[i] * b[i];
    return r;
}

__attribute__((target("avx2,fma"))) static void
axpy_f32_avx2(float *y, float a, const float *x, size_t n)
{
    __m256 va = _mm256_set1_ps(a);
    size_t i = 0;
    for (; i + 8 <= n; i += 8)
        _mm256_storeu_ps(y + i, _mm256_fmadd_ps(va, _mm256_loadu_ps(x + i),
                                                _mm256_loadu_ps(y + i)));
    for (; i < n; i++)
        y[i] += a * x[i];
}

__attribute__((target("avx2,fma"))) static void
axpy_fma_f32_avx2(float *y, float a, const float *x, size_t n)
{
    __m256 va = _mm256_set1_ps(a);
    size_t i = 0;
    for (; i + 8 <= n; i += 8)
        _mm256_storeu_ps(y + i, _mm256_fmadd_ps(va, _mm256_loadu_ps(x + i),
                                                _mm256_loadu_ps(y + i)));
    for (; i < n; i++)
        y[i] = fmaf(a, x[i], y[i]);
}
#endif

/* Resolved before main, so the float helpers never race on it. */
__attribute__((constructor)) static void float_helpers_init(void)
{
#if defined(__x86_64__)
    __builtin_cpu_init();
    use_avx2_fma =
        __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
    use_f16c = __builtin_cpu_supports("f16c");
#endif
}

float janas_dot_f32(const float *a, const float *b, size_t n)
{
#if defined(__x86_64__)
    if (use_avx2_fma)
        return dot_f32_avx2(a, b, n);
#endif
    return janas_dot_f32_ref(a, b, n);
}

void janas_axpy_f32(float *y, float a, const float *x, size_t n)
{
#if defined(__x86_64__)
    if (use_avx2_fma) {
        axpy_f32_avx2(y, a, x, n);
        return;
    }
#endif
    janas_axpy_f32_ref(y, a, x, n);
}

void janas_axpy_fma_f32(float *y, float a, const float *x, size_t n)
{
#if defined(__x86_64__)
    if (use_avx2_fma) {
        axpy_fma_f32_avx2(y, a, x, n);
        return;
    }
#endif
    for (size_t i = 0; i < n; i++)
        y[i] = fmaf(a, x[i], y[i]);
}

/* hi + lo plus b, the sum's rounding error carried into lo exactly */
static void two_sum(float *hi, float *lo, float b)
{
    float s = *hi + b, bb = s - *hi;
    float e = (*hi - (s - bb)) + (b - bb);
    *hi = s;
    *lo = *lo + e;
}

/* the squares of x[b ..] for the lanes from l, in order, into each lane's
   two floats */
static void rms_lanes(const float *x, uint32_t n, uint32_t b, uint32_t l,
                      float *hi, float *lo)
{
    for (; l < 256 && b + l < n; l++) {
        float v = x[b + l], sq = v * v, se = fmaf(v, v, -sq);
        two_sum(&hi[l], &lo[l], sq);
        lo[l] = lo[l] + se;
    }
}

#if defined(__x86_64__)
/* the whole runs of 256, eight lanes a register: the same operations */
__attribute__((target("avx2,fma"))) static void
rms_lanes_avx2(const float *x, uint32_t full, float *hi, float *lo)
{
    for (uint32_t l = 0; l < 256; l += 8) {
        __m256 h = _mm256_setzero_ps(), o = _mm256_setzero_ps();
        for (uint32_t b = 0; b < full; b += 256) {
            __m256 v = _mm256_loadu_ps(x + b + l), sq = _mm256_mul_ps(v, v);
            __m256 se = _mm256_fmsub_ps(v, v, sq);
            __m256 s = _mm256_add_ps(h, sq), bb = _mm256_sub_ps(s, h);
            __m256 e = _mm256_add_ps(_mm256_sub_ps(h, _mm256_sub_ps(s, bb)),
                                     _mm256_sub_ps(sq, bb));
            h = s;
            o = _mm256_add_ps(_mm256_add_ps(o, e), se);
        }
        _mm256_storeu_ps(hi + l, h);
        _mm256_storeu_ps(lo + l, o);
    }
}
#endif

/* the lanes joined, the mean and the scale (janas_rms_scale) */
static float rms_finish(float *hi, float *lo, uint32_t n, float eps)
{
    for (uint32_t s = 128; s > 0; s >>= 1)
        for (uint32_t t = 0; t < s; t++) {
            float l = lo[t];
            two_sum(&hi[t], &l, hi[t + s]);
            lo[t] = l + lo[t + s];
        }
    float fn = (float)n, q0 = hi[0] / fn;
    float rem = fmaf(-q0, fn, hi[0]) + lo[0];
    return 1.0f / sqrtf((q0 + rem / fn) + eps);
}

float janas_rms_scale_ref(const float *x, uint32_t n, float eps)
{
    float hi[256] = {0}, lo[256] = {0};
    for (uint32_t b = 0; b < n; b += 256)
        rms_lanes(x, n, b, 0, hi, lo);
    return rms_finish(hi, lo, n, eps);
}

float janas_rms_scale(const float *x, uint32_t n, float eps)
{
    float hi[256] = {0}, lo[256] = {0};
    uint32_t b = 0;
#if defined(__x86_64__)
    if (use_avx2_fma) {
        b = n / 256 * 256;
        rms_lanes_avx2(x, b, hi, lo);
    }
#endif
    for (; b < n; b += 256)
        rms_lanes(x, n, b, 0, hi, lo);
    return rms_finish(hi, lo, n, eps);
}

/* Half-float weights on a float vector (the routers' rows): the whole
   sixteens in lane i % 8 of accumulator (i / 8) % 2 by fused
   multiply-adds, the two added lane by lane, the eight as janas_hsum8,
   the rest multiplied and added one at a time. */
float janas_dot_f16_ref(const uint16_t *w, const float *x, size_t n)
{
    float acc[16] = {0}, l[8];
    size_t i = 0;
    for (; i < n / 16 * 16; i++)
        acc[(i / 8) % 2 * 8 + i % 8] =
            fmaf(janas_fp16_to_fp32(w[i]), x[i], acc[(i / 8) % 2 * 8 + i % 8]);
    for (int k = 0; k < 8; k++)
        l[k] = acc[k] + acc[8 + k];
    float s = ((l[0] + l[4]) + (l[2] + l[6])) + ((l[1] + l[5]) + (l[3] + l[7]));
    for (; i < n; i++)
        s += janas_fp16_to_fp32(w[i]) * x[i];
    return s;
}

#if defined(__x86_64__)
__attribute__((target("avx2,fma,f16c"))) static float
dot_f16_avx2(const uint16_t *w, const float *x, size_t n)
{
    __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
    size_t i = 0;
    for (; i + 16 <= n; i += 16) {
        a0 = _mm256_fmadd_ps(
            _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(w + i))),
            _mm256_loadu_ps(x + i), a0);
        a1 = _mm256_fmadd_ps(
            _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(w + i + 8))),
            _mm256_loadu_ps(x + i + 8), a1);
    }
    float s = janas_hsum8(_mm256_add_ps(a0, a1));
    for (; i < n; i++)
        s += janas_fp16_to_fp32(w[i]) * x[i];
    return s;
}
#endif

float janas_dot_f16(const uint16_t *w, const float *x, size_t n)
{
#if defined(__x86_64__)
    if (use_avx2_fma && use_f16c)
        return dot_f16_avx2(w, x, n);
#endif
    return janas_dot_f16_ref(w, x, n);
}

/* PTQ1_P where no kernel of the machine's reads the panels (ARM, macOS, an
   x86 without AVX2): each row taken out of its panel as PTQ1_0 (the same
   trits, qh and d) and computed as one - the same sums, the same bits.
   w is a panel's first row, rows a multiple of eight. */
static void ptq1p_rows_any(const void *w, const struct janas_block_q8k *x,
                           size_t x_stride, size_t nv, size_t nb, size_t rows,
                           float *y, size_t y_stride)
{
    size_t cols = nb * JANAS_QK;
    struct janas_block_ptq1_0 *row =
        malloc(cols / 128 * sizeof(struct janas_block_ptq1_0));
    if (!row)
        abort();
    for (size_t r = 0; r < rows; r++) {
        janas_ptq1_p_row(w, cols, r, row);
        for (size_t v = 0; v < nv; v++)
            y[v * y_stride + r] =
                janas_dot(JANAS_PTQ1_0, row, x + v * x_stride, nb);
    }
    free(row);
}

void janas_dot_rows(int type, const void *w, size_t row_bytes,
                    const struct janas_block_q8k *x, size_t nb, size_t rows,
                    float *y)
{
    if (type == JANAS_BF16) {
        janas_bf16w_rows(w, row_bytes, x, nb, rows, y);
        return;
    }
#if defined(__x86_64__)
    if (use_avx2_fma && __builtin_cpu_supports("f16c")) {
        typedef void (*rows_fn)(const void *, size_t,
                                const struct janas_block_q8k *, size_t, size_t,
                                float *);
        rows_fn f = NULL;
        switch (type) {
        case JANAS_Q4_K:
            f = KPICK(q4k_rows);
            break;
        case JANAS_Q6_K:
            f = KPICK(q6k_rows);
            break;
        case JANAS_Q5_K:
            f = KPICK(q5k_rows);
            break;
        case JANAS_Q8_0:
            f = KPICK(q8_0_rows);
            break;
        case JANAS_IQ4_NL:
            f = KPICK(iq4nl_rows);
            break;
        case JANAS_MXFP4:
            f = KPICK(mxfp4_rows);
            break;
        case JANAS_IQ4_XS:
            f = KPICK(iq4xs_rows);
            break;
        case JANAS_Q4_0:
            f = KPICK(q4_0_rows);
            break;
        case JANAS_Q5_1:
            f = KPICK(q5_1_rows);
            break;
        case JANAS_Q4_1:
            f = KPICK(q4_1_rows);
            break;
        case JANAS_Q5_0:
            f = KPICK(q5_0_rows);
            break;
        case JANAS_Q2_0:
            f = KPICK(q2_0_rows);
            break;
        case JANAS_PTQ1_0:
            f = KPICK(ptq1_0_rows);
            break;
        case JANAS_PTQ1_P:
            f = KPICK(ptq1p_rows);
            break;
        case JANAS_Q3_K:
            f = KPICK(q3k_rows);
            break;
        case JANAS_Q2_K:
            f = KPICK(q2k_rows);
            break;
        case JANAS_IQ3_S:
            f = KPICK(iq3s_rows);
            break;
        case JANAS_IQ3_XXS:
            f = KPICK(iq3xxs_rows);
            break;
        case JANAS_IQ1_M:
            f = KPICK(iq1m_rows);
            break;
        case JANAS_IQ1_T:
            f = KPICK(iq1t_rows);
            break;
        case JANAS_IQ2_T:
            f = KPICK(iq2t_rows);
            break;
        case JANAS_IQ3_T:
            f = KPICK(iq3t_rows);
            break;
        case JANAS_IQ3_TS:
            f = KPICK(iq3ts_rows);
            break;
        case JANAS_IQ1_S:
            f = KPICK(iq1s_rows);
            break;
        }
        if (f) {
            f(w, row_bytes, x, nb, rows, y);
            return;
        }
    }
#endif
    if (type == JANAS_PTQ1_P) {
        ptq1p_rows_any(w, x, 0, 1, nb, rows, y, 0);
        return;
    }
    for (size_t r = 0; r < rows; r++)
        y[r] = janas_dot(type, (const char *)w + r * row_bytes, x, nb);
}

#if defined(__x86_64__) /* the tiles' kernels are x86's alone */
/* the fewest vectors Q2_0 takes in tiles (JANAS_Q20_TILES, a probe) */
static size_t q20_tiles_min(void)
{
    static _Atomic size_t once; /* 0: not yet read; the pool's threads all
                                   ask, and all find the same */
    size_t v = atomic_load_explicit(&once, memory_order_relaxed);
    if (!v) {
        const char *e = getenv("JANAS_Q20_TILES");
        v = e && atoi(e) > 0 ? (size_t)atoi(e) : TILES_MIN_NV_Q20;
        atomic_store_explicit(&once, v, memory_order_relaxed);
    }
    return v;
}

/* the fewest vectors PTQ1_0 takes in tiles: with AVX-VNNI from 3, where
   the tile's trits (made once by planes, ptq1_0_rows8) beat the rows'
   products - 20.6 against 18.4 GB/s on 3 vectors, 12.1 against 8.6 on 8,
   twenty threads of the development laptop (1 Dec 2026); JANAS_PTQ1_TILES=n
   to try others */
static size_t ptq1_tiles_min(void)
{
    static _Atomic size_t once; /* as q20_tiles_min's */
    size_t v = atomic_load_explicit(&once, memory_order_relaxed);
    if (!v) {
        const char *e = getenv("JANAS_PTQ1_TILES");
        v = e && atoi(e) > 0 ? (size_t)atoi(e)
            : use_vnni       ? 3
                             : (size_t)TILES_MIN_NV_B32;
        atomic_store_explicit(&once, v, memory_order_relaxed);
    }
    return v;
}
#endif

void janas_dot_multi_rows(int type, const void *w, size_t row_bytes,
                          const struct janas_block_q8k *x, size_t x_stride,
                          size_t nv, size_t nb, size_t rows, float *y,
                          size_t y_stride)
{
    if (type == JANAS_BF16) {
        janas_bf16w_multi_rows(w, row_bytes, x, x_stride, nv, nb, rows, y,
                               y_stride);
        return;
    }
#if defined(__x86_64__)
    if (type == JANAS_PTQ1_P && use_avx2_fma &&
        __builtin_cpu_supports("f16c")) {
        (KPICK(ptq1p_multi_rows))(w, row_bytes, x, x_stride, nv, nb, rows, y,
                                  y_stride);
        return;
    }
    if (type == JANAS_PTQ1_0 && use_avx2_fma &&
        __builtin_cpu_supports("f16c")) {
        /* a prompt's blocks: tiles of eight rows (b32_gemm), the trits
           unpacked once for all the vectors */
        size_t r8 = use_tiles && nv >= ptq1_tiles_min() ? rows / 8 * 8 : 0;
        if (r8)
            (KPICK(b32_gemm))(type, w, row_bytes, x, x_stride, nv, nb, r8, y,
                              y_stride);
        if (rows > r8)
            (KPICK(ptq1_0_multi_rows))((const char *)w + r8 * row_bytes,
                                       row_bytes, x, x_stride, nv, nb,
                                       rows - r8, y + r8, y_stride);
        return;
    }
    if (type == JANAS_Q2_0 && use_avx2_fma && __builtin_cpu_supports("f16c")) {
        size_t r8 = use_tiles && nv >= q20_tiles_min() ? rows / 8 * 8 : 0;
        size_t r16 = use_z ? r8 / 16 * 16 : 0;
        if (r16)
            b32_gemm_z(type, w, row_bytes, x, x_stride, nv, nb, r16, y,
                       y_stride);
        if (r8 > r16)
            (KPICK(b32_gemm))(type, (const char *)w + r16 * row_bytes,
                              row_bytes, x, x_stride, nv, nb, r8 - r16, y + r16,
                              y_stride);
        if (rows > r8)
            (KPICK(q2_0_multi_rows))((const char *)w + r8 * row_bytes,
                                     row_bytes, x, x_stride, nv, nb, rows - r8,
                                     y + r8, y_stride);
        return;
    }
    if (use_tiles && use_avx2_fma && nv >= (size_t)TILES_MIN_NV_B32 &&
        rows >= 8 && __builtin_cpu_supports("f16c")) {
        size_t r8 = rows / 8 * 8, r16 = use_z ? r8 / 16 * 16 : 0;
        if (r16 && !b32_gemm_z(type, w, row_bytes, x, x_stride, nv, nb, r16, y,
                               y_stride))
            r16 = 0; /* not a type of theirs */
        if (r8 == r16 ||
            (KPICK(b32_gemm))(type, (const char *)w + r16 * row_bytes,
                              row_bytes, x, x_stride, nv, nb, r8 - r16, y + r16,
                              y_stride)) {
            w = (const char *)w + r8 * row_bytes;
            y += r8;
            rows -= r8;
            if (!rows)
                return;
        }
    }
    if (use_vnni && KPICK_VNNI(b32_multi_rows)(type, w, row_bytes, x, x_stride,
                                               nv, nb, rows, y, y_stride))
        return;
    if (type == JANAS_Q4_K && use_avx2_fma && __builtin_cpu_supports("f16c")) {
        size_t r8 = use_tiles && nv >= TILES_MIN_NV ? rows / 8 * 8 : 0;
        size_t r16 = use_z ? r8 / 16 * 16 : 0;
        if (r16)
            q4k_gemm_z(w, row_bytes, x, x_stride, nv, nb, r16, y, y_stride);
        if (r8 > r16)
            (KPICK(q4k_gemm))((const char *)w + r16 * row_bytes, row_bytes, x,
                              x_stride, nv, nb, r8 - r16, y + r16, y_stride);
        if (rows > r8)
            (KPICK(q4k_multi_rows))((const char *)w + r8 * row_bytes, row_bytes,
                                    x, x_stride, nv, nb, rows - r8, y + r8,
                                    y_stride);
        return;
    }
    if (type == JANAS_Q5_K && use_avx2_fma && __builtin_cpu_supports("f16c")) {
        size_t r8 = use_tiles && nv >= TILES_MIN_NV ? rows / 8 * 8 : 0;
        size_t r16 = use_z ? r8 / 16 * 16 : 0;
        if (r16)
            q5k_gemm_z(w, row_bytes, x, x_stride, nv, nb, r16, y, y_stride);
        if (r8 > r16)
            (KPICK(q5k_gemm))((const char *)w + r16 * row_bytes, row_bytes, x,
                              x_stride, nv, nb, r8 - r16, y + r16, y_stride);
        if (rows > r8)
            (KPICK(q5k_multi_rows))((const char *)w + r8 * row_bytes, row_bytes,
                                    x, x_stride, nv, nb, rows - r8, y + r8,
                                    y_stride);
        return;
    }
    if (type == JANAS_IQ4_XS && use_tiles && use_avx2_fma &&
        nv >= TILES_MIN_NV && rows >= 8 && __builtin_cpu_supports("f16c")) {
        size_t r8 = rows / 8 * 8, r16 = use_z ? r8 / 16 * 16 : 0;
        if (r16)
            iq4xs_gemm_z(w, row_bytes, x, x_stride, nv, nb, r16, y, y_stride);
        if (r8 > r16)
            (KPICK(iq4xs_gemm))((const char *)w + r16 * row_bytes, row_bytes, x,
                                x_stride, nv, nb, r8 - r16, y + r16, y_stride);
        w = (const char *)w + r8 * row_bytes;
        y += r8;
        rows -= r8;
    }
    if (use_tiles && use_avx2_fma && nv >= (size_t)TILES_MIN_NV_IQK &&
        rows >= 8 && __builtin_cpu_supports("f16c")) {
        size_t r8 = rows / 8 * 8, r16 = use_z ? r8 / 16 * 16 : 0;
        if (r16 && !iqk_gemm_z(type, w, row_bytes, x, x_stride, nv, nb, r16, y,
                               y_stride))
            r16 = 0; /* not a type of theirs */
        if (r8 == r16 ||
            (KPICK(iqk_gemm))(type, (const char *)w + r16 * row_bytes,
                              row_bytes, x, x_stride, nv, nb, r8 - r16, y + r16,
                              y_stride)) {
            w = (const char *)w + r8 * row_bytes;
            y += r8;
            rows -= r8;
        }
    }
    if (type == JANAS_Q6_K || type == JANAS_Q3_K) {
        size_t r8 = janas_q6k_tile_rows(type, w, row_bytes, NULL, NULL, 0, x,
                                        x_stride, nv, nb, rows, y, y_stride);
        w = (const char *)w + r8 * row_bytes;
        y += r8;
        rows -= r8;
    }
#endif
    if (type == JANAS_PTQ1_P) {
        ptq1p_rows_any(w, x, x_stride, nv, nb, rows, y, y_stride);
        return;
    }
    for (size_t r = 0; r < rows; r++)
        janas_dot_multi(type, (const char *)w + r * row_bytes, x, x_stride, nv,
                        nb, y + r, y_stride);
}

void janas_dot_multi(int type, const void *w, const struct janas_block_q8k *x,
                     size_t x_stride, size_t nv, size_t nb, float *out,
                     size_t out_stride)
{
    size_t v = 0;
    if (type == JANAS_BF16) {
        janas_bf16w_multi_rows(w, nb * janas_qtype_block_size(type), x,
                               x_stride, nv, nb, 1, out, out_stride);
        return;
    }
#if defined(__x86_64__)
    if (type == JANAS_NVFP4 && use_avx2_fma) {
        float r[8];
        for (; v < nv; v += 8) {
            int g = nv - v >= 8 ? 8 : (int)(nv - v);
            /* AVX-VNNI's (not AVX-512's alone: use_evnni) */
            (use_vnni && !use_evnni ? nvfp4_dotn_vnni : nvfp4_dotn_avx2)(
                w, x + v * x_stride, x_stride, g, nb, r);
            for (int i = 0; i < g; i++)
                out[(v + (size_t)i) * out_stride] = r[i];
        }
        return;
    }
    if (use_avx2_fma && __builtin_cpu_supports("f16c") &&
        (type == JANAS_Q4_K || type == JANAS_Q6_K || type == JANAS_Q5_K ||
         type == JANAS_Q8_0 || type == JANAS_IQ4_NL || type == JANAS_IQ4_XS ||
         type == JANAS_Q4_0 || type == JANAS_Q5_1 || type == JANAS_Q4_1 ||
         type == JANAS_Q3_K || type == JANAS_IQ3_S || type == JANAS_MXFP4 ||
         type == JANAS_Q5_0 || type == JANAS_Q2_0 || type == JANAS_PTQ1_0 ||
         type == JANAS_IQ3_XXS || type == JANAS_IQ2_XXS ||
         type == JANAS_IQ2_XS || type == JANAS_IQ2_S || type == JANAS_IQ1_M ||
         type == JANAS_IQ1_S || type == JANAS_IQ1_T || type == JANAS_IQ2_T ||
         type == JANAS_IQ3_T || type == JANAS_IQ3_TS || type == JANAS_Q2_K)) {
        float r[8];
        int g = 1;
        for (; v < nv; v += (size_t)g) {
            /* groups of 8, then the rest in one group */
            g = nv - v >= 8 ? 8 : (int)(nv - v);
            const struct janas_block_q8k *xv = x + v * x_stride;
            switch (type) {
            case JANAS_Q4_K:
                (KPICK(q4k_dotn))(w, xv, x_stride, g, nb, r);
                break;
            case JANAS_Q6_K:
                (KPICK(q6k_dotn))(w, xv, x_stride, g, nb, r);
                break;
            case JANAS_Q5_K:
                (KPICK(q5k_dotn))(w, xv, x_stride, g, nb, r);
                break;
            case JANAS_IQ4_NL:
                (KPICK(iq4nl_dotn))(w, xv, x_stride, g, nb, r);
                break;
            case JANAS_MXFP4:
                (KPICK(mxfp4_dotn))(w, xv, x_stride, g, nb, r);
                break;
            case JANAS_IQ4_XS:
                (KPICK(iq4xs_dotn))(w, xv, x_stride, g, nb, r);
                break;
            case JANAS_Q4_0:
                (KPICK(q4_0_dotn))(w, xv, x_stride, g, nb, r);
                break;
            case JANAS_Q5_1:
                (KPICK(q5_1_dotn))(w, xv, x_stride, g, nb, r);
                break;
            case JANAS_Q4_1:
                (KPICK(q4_1_dotn))(w, xv, x_stride, g, nb, r);
                break;
            case JANAS_Q5_0:
                (KPICK(q5_0_dotn))(w, xv, x_stride, g, nb, r);
                break;
            case JANAS_Q2_0:
                (KPICK(q2_0_dotn))(w, xv, x_stride, g, nb, r);
                break;
            case JANAS_PTQ1_0:
                (KPICK(ptq1_0_dotn))(w, xv, x_stride, g, nb, r);
                break;
            case JANAS_Q3_K:
                (KPICK(q3k_dotn))(w, xv, x_stride, g, nb, r);
                break;
            case JANAS_Q2_K:
                (KPICK(q2k_dotn))(w, xv, x_stride, g, nb, r);
                break;
            case JANAS_IQ3_S:
                (KPICK(iq3s_dotn))(w, xv, x_stride, g, nb, r);
                break;
            case JANAS_IQ3_XXS:
                (KPICK(iq3xxs_dotn))(w, xv, x_stride, g, nb, r);
                break;
            case JANAS_IQ2_XXS:
            case JANAS_IQ2_XS:
            case JANAS_IQ2_S:
                (KPICK(iq2_dotn))(type, w, xv, x_stride, g, nb, r);
                break;
            case JANAS_IQ1_M:
                (KPICK(iq1m_dotn))(w, xv, x_stride, g, nb, r);
                break;
            case JANAS_IQ1_S:
                (KPICK(iq1s_dotn))(w, xv, x_stride, g, nb, r);
                break;
            case JANAS_IQ1_T:
                (KPICK(iq1t_dotn))(w, xv, x_stride, g, nb, r);
                break;
            case JANAS_IQ2_T:
                (KPICK(iq2t_dotn))(w, xv, x_stride, g, nb, r);
                break;
            case JANAS_IQ3_T:
                (KPICK(iq3t_dotn))(w, xv, x_stride, g, nb, r);
                break;
            case JANAS_IQ3_TS:
                (KPICK(iq3ts_dotn))(w, xv, x_stride, g, nb, r);
                break;
            default:
                (KPICK(q8_0_dotn))(w, xv, x_stride, g, nb, r);
            }
            for (int i = 0; i < g; i++)
                out[(v + (size_t)i) * out_stride] = r[i];
        }
        return;
    }
#elif defined(__aarch64__)
    if (type == JANAS_Q4_K || type == JANAS_Q5_K || type == JANAS_Q6_K ||
        type == JANAS_Q8_0 || type == JANAS_NVFP4) {
        float r[8];
        int g = 1;
        for (; v < nv; v += (size_t)g) {
            /* groups of 8, then the rest in one group */
            g = nv - v >= 8 ? 8 : (int)(nv - v);
            const struct janas_block_q8k *xv = x + v * x_stride;
            switch (type) {
            case JANAS_Q4_K:
                (use_sdot ? q4k_dotn_sdot : q4k_dotn_neon)(w, xv, x_stride, g,
                                                           nb, r);
                break;
            case JANAS_Q5_K:
                (use_sdot ? q5k_dotn_sdot : q5k_dotn_neon)(w, xv, x_stride, g,
                                                           nb, r);
                break;
            case JANAS_Q6_K:
                (use_sdot ? q6k_dotn_sdot : q6k_dotn_neon)(w, xv, x_stride, g,
                                                           nb, r);
                break;
            case JANAS_NVFP4:
                (use_sdot ? nvfp4_dotn_sdot : nvfp4_dotn_neon)(w, xv, x_stride,
                                                               g, nb, r);
                break;
            default:
                (use_sdot ? q8_0_dotn_sdot : q8_0_dotn_neon)(w, xv, x_stride, g,
                                                             nb, r);
            }
            for (int i = 0; i < g; i++)
                out[(v + (size_t)i) * out_stride] = r[i];
        }
        return;
    }
#endif
    for (; v < nv; v++)
        out[v * out_stride] = janas_dot(type, w, x + v * x_stride, nb);
}

size_t janas_qtype_row_bytes(int type, size_t n)
{
    size_t sub, bytes; /* the types in blocks of 32 or 64 weights */
    switch (type) {
    case JANAS_Q8_0:
        sub = 32, bytes = sizeof(struct janas_block_q8_0);
        break;
    case JANAS_IQ4_NL:
        sub = 32, bytes = sizeof(struct janas_block_iq4nl);
        break;
    case JANAS_MXFP4:
        sub = 32, bytes = sizeof(struct janas_block_mxfp4);
        break;
    case JANAS_NVFP4:
        sub = 64, bytes = sizeof(struct janas_block_nvfp4);
        break;
    case JANAS_Q4_0:
        sub = 32, bytes = sizeof(struct janas_block_q4_0);
        break;
    case JANAS_Q5_1:
        sub = 32, bytes = sizeof(struct janas_block_q5_1);
        break;
    case JANAS_Q4_1:
        sub = 32, bytes = sizeof(struct janas_block_q4_1);
        break;
    case JANAS_Q5_0:
        sub = 32, bytes = sizeof(struct janas_block_q5_0);
        break;
    case JANAS_Q2_0:
        sub = 64, bytes = sizeof(struct janas_block_q2_0);
        break;
    case JANAS_PTQ1_P:
    case JANAS_PTQ1_0:
        sub = 128, bytes = sizeof(struct janas_block_ptq1_0);
        break;
    default:
        sub = JANAS_QK, bytes = janas_qtype_block_size(type);
    }
    return n % sub == 0 ? n / sub * bytes : 0;
}

/* The largest group of a type in blocks of 32 or 64: Q8_0's. */
#define TAIL_GROUP (8 * sizeof(struct janas_block_q8_0))

/* The tail of a row, its bytes past `full`, into pad padded with zero
   blocks to a whole group. */
static void tail_group(int type, const void *row, size_t full, size_t row_bytes,
                       uint8_t *pad)
{
    /* a shape the type cannot end inside a group with (row_bytes 0, or
       not past the whole groups): the loaders refuse it; a pad of zeros
       here rather than a copy past the row */
    size_t bs = janas_qtype_block_size(type);
    if (row_bytes <= full || row_bytes - full > bs || bs > TAIL_GROUP) {
        memset(pad, 0, TAIL_GROUP);
        return;
    }
    size_t tb = row_bytes - full;
    memcpy(pad, (const uint8_t *)row + full, tb);
    memset(pad + tb, 0, janas_qtype_block_size(type) - tb);
}

float janas_dot_n(int type, const void *w, const struct janas_block_q8k *x,
                  size_t n)
{
    size_t nb = n / JANAS_QK;
    if (n % JANAS_QK == 0)
        return janas_dot(type, w, x, nb);
    _Alignas(64) uint8_t pad[TAIL_GROUP];
    tail_group(type, w, nb * janas_qtype_block_size(type),
               janas_qtype_row_bytes(type, n), pad);
    float s = nb ? janas_dot(type, w, x, nb) : 0.0f;
    return s + janas_dot(type, pad, x + nb, 1);
}

void janas_dot_rows_n(int type, const void *w, size_t row_bytes,
                      const struct janas_block_q8k *x, size_t n, size_t rows,
                      float *y)
{
    size_t nb = n / JANAS_QK;
    if (n % JANAS_QK == 0) {
        janas_dot_rows(type, w, row_bytes, x, nb, rows, y);
        return;
    }
    /* the whole groups row by row, then the tails a few rows at a time */
    enum { CHUNK = 32 };
    size_t gb = janas_qtype_block_size(type), full = nb * gb;
    _Alignas(64) uint8_t pad[CHUNK * TAIL_GROUP];
    float t[CHUNK];
    if (nb)
        janas_dot_rows(type, w, row_bytes, x, nb, rows, y);
    for (size_t r0 = 0; r0 < rows; r0 += CHUNK) {
        size_t c = rows - r0 < CHUNK ? rows - r0 : CHUNK;
        for (size_t i = 0; i < c; i++)
            tail_group(type, (const uint8_t *)w + (r0 + i) * row_bytes, full,
                       row_bytes, pad + i * gb);
        janas_dot_rows(type, pad, gb, x + nb, 1, c, t);
        for (size_t i = 0; i < c; i++)
            y[r0 + i] = (nb ? y[r0 + i] : 0.0f) + t[i];
    }
}

/* the whole groups of all the rows, then the tails CHUNK rows and VEC
   vectors at a time: janas_dot_multi_rows gives them the tiles */
void janas_dot_multi_rows_n(int type, const void *w, size_t row_bytes,
                            const struct janas_block_q8k *x, size_t x_stride,
                            size_t nv, size_t n, size_t rows, float *y,
                            size_t y_stride)
{
    size_t nb = n / JANAS_QK;
    if (n % JANAS_QK == 0) {
        janas_dot_multi_rows(type, w, row_bytes, x, x_stride, nv, nb, rows, y,
                             y_stride);
        return;
    }
    enum { CHUNK = 16, VEC = 64 };
    size_t gb = janas_qtype_block_size(type), full = nb * gb;
    _Alignas(64) uint8_t pad[CHUNK * TAIL_GROUP];
    float t[CHUNK * VEC];
    if (nb)
        janas_dot_multi_rows(type, w, row_bytes, x, x_stride, nv, nb, rows, y,
                             y_stride);
    for (size_t r0 = 0; r0 < rows; r0 += CHUNK) {
        size_t c = rows - r0 < CHUNK ? rows - r0 : CHUNK;
        for (size_t i = 0; i < c; i++)
            tail_group(type, (const uint8_t *)w + (r0 + i) * row_bytes, full,
                       row_bytes, pad + i * gb);
        for (size_t v0 = 0; v0 < nv; v0 += VEC) {
            size_t g = nv - v0 < VEC ? nv - v0 : VEC;
            janas_dot_multi_rows(type, pad, gb, x + v0 * x_stride + nb,
                                 x_stride, g, 1, c, t, c);
            for (size_t v = 0; v < g; v++)
                for (size_t i = 0; i < c; i++) {
                    float *o = y + r0 + i + (v0 + v) * y_stride;
                    *o = (nb ? *o : 0.0f) + t[i + v * c];
                }
        }
    }
}

void janas_dot_multi_n(int type, const void *w, const struct janas_block_q8k *x,
                       size_t x_stride, size_t nv, size_t n, float *out,
                       size_t out_stride)
{
    size_t nb = n / JANAS_QK;
    if (n % JANAS_QK == 0) {
        janas_dot_multi(type, w, x, x_stride, nv, nb, out, out_stride);
        return;
    }
    _Alignas(64) uint8_t pad[TAIL_GROUP];
    tail_group(type, w, nb * janas_qtype_block_size(type),
               janas_qtype_row_bytes(type, n), pad);
    if (nb)
        janas_dot_multi(type, w, x, x_stride, nv, nb, out, out_stride);
    float t[8];
    for (size_t v = 0; v < nv; v += 8) {
        size_t g = nv - v < 8 ? nv - v : 8;
        janas_dot_multi(type, pad, x + v * x_stride + nb, x_stride, g, 1, t, 1);
        for (size_t i = 0; i < g; i++) {
            float *o = out + (v + i) * out_stride;
            *o = (nb ? *o : 0.0f) + t[i];
        }
    }
}
