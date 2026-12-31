/* SPDX-License-Identifier: GPL-3.0-or-later
   Copyright (C) 2026 Maurizio Cammalleri */
/*
 * vmath.h - vector math helpers shared by the kernels (private).
 */
#ifndef JANAS_LLM_VMATH_H
#define JANAS_LLM_VMATH_H

#include <math.h>
#include <stdint.h>
#include <string.h>

/*
 * Deterministic functions: made only of operations that every IEEE-754
 * implementation rounds the same way (add, multiply, fused multiply-add,
 * round to nearest even, bit moves), so that the scalar code, the AVX2 code
 * and the GPU shaders give the same bits. Used where a GPU must reproduce
 * the CPU exactly (the experts' activation). No division (GPUs may round
 * it differently), no library exp.
 */
static inline uint32_t janas_f2u(float f)
{
    uint32_t u;
    memcpy(&u, &f, 4);
    return u;
}

static inline float janas_u2f(uint32_t u)
{
    float f;
    memcpy(&f, &u, 4);
    return f;
}

/* e^x as janas_exp8 below, one lane: x clamped to [-88, 88]. */
static inline float janas_exp_det(float x)
{
    x = fminf(fmaxf(x, -88.0f), 88.0f);
    float n = nearbyintf(x * 1.44269504088896341f);
    float r = fmaf(-n, 0.693359375f, x);
    r = fmaf(-n, -2.12194440e-4f, r);
    float y = 1.9875691500e-4f;
    y = fmaf(y, r, 1.3981999507e-3f);
    y = fmaf(y, r, 8.3334519073e-3f);
    y = fmaf(y, r, 4.1665795894e-2f);
    y = fmaf(y, r, 1.6666665459e-1f);
    y = fmaf(y, r, 5.0000001201e-1f);
    y = fmaf(y, r * r, r);
    y = y + 1.0f;
    return y * janas_u2f((uint32_t)((int32_t)n + 127) << 23);
}

/* 1/d for normal positive d: a bit-level estimate, three Newton steps. */
static inline float janas_recip_det(float d)
{
    float y = janas_u2f(0x7EF311C3u - janas_f2u(d));
    for (int i = 0; i < 3; i++)
        y = fmaf(y, fmaf(-d, y, 1.0f), y);
    return y;
}

/* erfc(x) to a relative 5e-6 for 0 <= x <= 9 - 2e-7 up to 4, then what
   rounding x^2 in single precision leaves - (2 - erfc(-x) below 0), of the
   deterministic operations alone: t e^(-x^2 + poly(t)), t = 1 / (1 + x/2)
   (Numerical Recipes' erfcc, a Chebyshev fit: relative, where a formula
   for erf loses the tail to cancellation), the reciprocal by
   janas_recip_det and the exponential by janas_exp_det. */
static inline float janas_erfc_det(float x)
{
    float z = fminf(fabsf(x), 12.0f); /* e^-144 is zero to a float */
    float t = janas_recip_det(fmaf(0.5f, z, 1.0f));
    float y = 0.17087277f;
    y = fmaf(y, t, -0.82215223f);
    y = fmaf(y, t, 1.48851587f);
    y = fmaf(y, t, -1.13520398f);
    y = fmaf(y, t, 0.27886807f);
    y = fmaf(y, t, -0.18628806f);
    y = fmaf(y, t, 0.09678418f);
    y = fmaf(y, t, 0.37409196f);
    y = fmaf(y, t, 1.00002368f);
    y = fmaf(y, t, -1.26551223f);
    float r = t * janas_exp_det(fmaf(-z, z, y));
    return x >= 0.0f ? r : 2.0f - r;
}

/* GELU in its exact form, 0.5 x (1 + erf(x / sqrt(2))) = 0.5 x erfc(-x /
   sqrt(2)): through erfc, so that the negative tail keeps its digits -
   ZAYA's router reads it (with an erf good to 2e-7 absolute, its logits
   went from llama.cpp's most likely token at 186 positions of 200 to
   110). A GPU can reproduce it, and it does not change with the C
   library. */
static inline float janas_gelu_erf_det(float x)
{
    return 0.5f * x * janas_erfc_det(-x * 0.70710678118654752440f);
}

/* sigmoid(x) = 1 / (1 + e^-x), the attention's output gate (qwen3next,
   qwen3.5): e^-x by janas_exp_det, clamped to e^80 so that the result
   stays a normal number, and the division correctly rounded - what
   attn_merge.comp computes, bit for bit */
static inline float janas_sigmoid_det(float x)
{
    float e = janas_exp_det(fminf(fmaxf(-x, -88.0f), 80.0f));
    return 1.0f / (1.0f + e);
}

/* x times its gate's sigmoid, a result below the normal numbers given as
   a zero of its sign: a GPU may flush it (attn_merge.comp does the same,
   so that both give these bits whether the GPU flushes or not) */
static inline float janas_gate_det(float x, float g)
{
    float y = x * janas_sigmoid_det(g);
    return fabsf(y) < 1.17549435e-38f ? copysignf(0.0f, y) : y;
}

/* SiLU(g) * u = g / (1 + e^-g) * u; e^-g clamped to e^30 so that the
   reciprocal stays a normal number. */
static inline float janas_silu_mul_det(float g, float u)
{
    float e = janas_exp_det(fminf(fmaxf(-g, -88.0f), 30.0f));
    return g * janas_recip_det(1.0f + e) * u;
}

/*
 * GELU(g) * u, the tanh form: 0.5 g (1 + tanh(z)), z = sqrt(2/pi) (g +
 * 0.044715 g^3), which is g / (1 + e^-2z) - SiLU's shape with 2z for g;
 * e^-2z clamped the same way.
 */
static inline float janas_gelu_mul_det(float g, float u)
{
    float z2 = 1.5957691216057308f * fmaf(0.044715f * g, g * g, g);
    float e = janas_exp_det(fminf(fmaxf(-z2, -88.0f), 30.0f));
    return g * janas_recip_det(1.0f + e) * u;
}

/*
 * GELU(g) * u in GELU's exact form (Spark-X's feed-forward): 0.5 g erfc(-g
 * / sqrt(2)) u, erfc as janas_erfc_det computes it, written out so that
 * the eight-lane twin below and the GPU's shaders make the same
 * operations in the same order.
 */
static inline float janas_gelu_erf_mul_det(float g, float u)
{
    float x = g * -0.70710678118654752440f;
    float z = fminf(fabsf(x), 12.0f);
    float t = janas_recip_det(fmaf(0.5f, z, 1.0f));
    float y = 0.17087277f;
    y = fmaf(y, t, -0.82215223f);
    y = fmaf(y, t, 1.48851587f);
    y = fmaf(y, t, -1.13520398f);
    y = fmaf(y, t, 0.27886807f);
    y = fmaf(y, t, -0.18628806f);
    y = fmaf(y, t, 0.09678418f);
    y = fmaf(y, t, 0.37409196f);
    y = fmaf(y, t, 1.00002368f);
    y = fmaf(y, t, -1.26551223f);
    float r = t * janas_exp_det(fmaf(-z, z, y));
    float e = x >= 0.0f ? r : 2.0f - r;
    return 0.5f * g * e * u;
}

#if defined(__x86_64__)
#include <immintrin.h>

/*
 * e^x, x clamped to [-88, 88]: x = n ln2 + r, e^r by a degree-6 polynomial
 * (Cephes coefficients), 2^n put into the exponent; about 1 ulp.
 */
__attribute__((target("avx2,fma"))) static inline __m256 janas_exp8(__m256 x)
{
    x = _mm256_min_ps(_mm256_max_ps(x, _mm256_set1_ps(-88.0f)),
                      _mm256_set1_ps(88.0f));
    __m256 n =
        _mm256_round_ps(_mm256_mul_ps(x, _mm256_set1_ps(1.44269504088896341f)),
                        _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m256 r = _mm256_fnmadd_ps(n, _mm256_set1_ps(0.693359375f), x);
    r = _mm256_fnmadd_ps(n, _mm256_set1_ps(-2.12194440e-4f), r);
    __m256 y = _mm256_set1_ps(1.9875691500e-4f);
    y = _mm256_fmadd_ps(y, r, _mm256_set1_ps(1.3981999507e-3f));
    y = _mm256_fmadd_ps(y, r, _mm256_set1_ps(8.3334519073e-3f));
    y = _mm256_fmadd_ps(y, r, _mm256_set1_ps(4.1665795894e-2f));
    y = _mm256_fmadd_ps(y, r, _mm256_set1_ps(1.6666665459e-1f));
    y = _mm256_fmadd_ps(y, r, _mm256_set1_ps(5.0000001201e-1f));
    y = _mm256_fmadd_ps(y, _mm256_mul_ps(r, r), r);
    y = _mm256_add_ps(y, _mm256_set1_ps(1.0f));
    __m256i e = _mm256_slli_epi32(
        _mm256_add_epi32(_mm256_cvtps_epi32(n), _mm256_set1_epi32(127)), 23);
    return _mm256_mul_ps(y, _mm256_castsi256_ps(e));
}

/* janas_silu_mul_det on 8 lanes: the same operations, the same order. */
__attribute__((target("avx2,fma"))) static inline __m256
janas_silu_mul_det8(__m256 g, __m256 u)
{
    __m256 a =
        _mm256_min_ps(_mm256_max_ps(_mm256_sub_ps(_mm256_setzero_ps(), g),
                                    _mm256_set1_ps(-88.0f)),
                      _mm256_set1_ps(30.0f));
    __m256 d = _mm256_add_ps(_mm256_set1_ps(1.0f), janas_exp8(a));
    __m256 y = _mm256_castsi256_ps(_mm256_sub_epi32(
        _mm256_set1_epi32(0x7EF311C3), _mm256_castps_si256(d)));
    for (int i = 0; i < 3; i++)
        y = _mm256_fmadd_ps(y, _mm256_fnmadd_ps(d, y, _mm256_set1_ps(1.0f)), y);
    return _mm256_mul_ps(_mm256_mul_ps(g, y), u);
}

/* janas_gelu_erf_mul_det on 8 lanes: the same operations, the same order. */
__attribute__((target("avx2,fma"))) static inline __m256
janas_gelu_erf_mul_det8(__m256 g, __m256 u)
{
    static const float c[10] = {
        0.17087277f,  -0.82215223f, 1.48851587f, -1.13520398f, 0.27886807f,
        -0.18628806f, 0.09678418f,  0.37409196f, 1.00002368f,  -1.26551223f};
    __m256 x = _mm256_mul_ps(g, _mm256_set1_ps(-0.70710678118654752440f));
    __m256 z = _mm256_min_ps(_mm256_andnot_ps(_mm256_set1_ps(-0.0f), x),
                             _mm256_set1_ps(12.0f));
    __m256 d = _mm256_fmadd_ps(_mm256_set1_ps(0.5f), z, _mm256_set1_ps(1.0f));
    __m256 t = _mm256_castsi256_ps(_mm256_sub_epi32(
        _mm256_set1_epi32(0x7EF311C3), _mm256_castps_si256(d)));
    for (int i = 0; i < 3; i++)
        t = _mm256_fmadd_ps(t, _mm256_fnmadd_ps(d, t, _mm256_set1_ps(1.0f)), t);
    __m256 y = _mm256_set1_ps(c[0]);
    for (int i = 1; i < 10; i++)
        y = _mm256_fmadd_ps(y, t, _mm256_set1_ps(c[i]));
    __m256 r = _mm256_mul_ps(t, janas_exp8(_mm256_fnmadd_ps(z, z, y)));
    __m256 e =
        _mm256_blendv_ps(_mm256_sub_ps(_mm256_set1_ps(2.0f), r), r,
                         _mm256_cmp_ps(x, _mm256_setzero_ps(), _CMP_GE_OQ));
    return _mm256_mul_ps(
        _mm256_mul_ps(_mm256_mul_ps(_mm256_set1_ps(0.5f), g), e), u);
}

/* janas_gelu_mul_det on 8 lanes: the same operations, the same order. */
__attribute__((target("avx2,fma"))) static inline __m256
janas_gelu_mul_det8(__m256 g, __m256 u)
{
    __m256 z2 = _mm256_mul_ps(
        _mm256_set1_ps(1.5957691216057308f),
        _mm256_fmadd_ps(_mm256_mul_ps(_mm256_set1_ps(0.044715f), g),
                        _mm256_mul_ps(g, g), g));
    __m256 a =
        _mm256_min_ps(_mm256_max_ps(_mm256_sub_ps(_mm256_setzero_ps(), z2),
                                    _mm256_set1_ps(-88.0f)),
                      _mm256_set1_ps(30.0f));
    __m256 d = _mm256_add_ps(_mm256_set1_ps(1.0f), janas_exp8(a));
    __m256 y = _mm256_castsi256_ps(_mm256_sub_epi32(
        _mm256_set1_epi32(0x7EF311C3), _mm256_castps_si256(d)));
    for (int i = 0; i < 3; i++)
        y = _mm256_fmadd_ps(y, _mm256_fnmadd_ps(d, y, _mm256_set1_ps(1.0f)), y);
    return _mm256_mul_ps(_mm256_mul_ps(g, y), u);
}

/* janas_gate_det on 8 lanes: the same operations, the same order (the
   division is IEEE's, rounded as the scalar one). */
__attribute__((target("avx2,fma"))) static inline __m256
janas_gate_det8(__m256 x, __m256 g)
{
    __m256 a =
        _mm256_min_ps(_mm256_max_ps(_mm256_sub_ps(_mm256_setzero_ps(), g),
                                    _mm256_set1_ps(-88.0f)),
                      _mm256_set1_ps(80.0f));
    __m256 s =
        _mm256_div_ps(_mm256_set1_ps(1.0f),
                      _mm256_add_ps(_mm256_set1_ps(1.0f), janas_exp8(a)));
    __m256 y = _mm256_mul_ps(x, s);
    __m256 sign = _mm256_set1_ps(-0.0f);
    __m256 tiny = _mm256_cmp_ps(_mm256_andnot_ps(sign, y),
                                _mm256_set1_ps(1.17549435e-38f), _CMP_LT_OQ);
    return _mm256_blendv_ps(y, _mm256_and_ps(y, sign), tiny);
}

/* x / (1 + e^-x) */
__attribute__((target("avx2,fma"))) static inline __m256 janas_silu8(__m256 x)
{
    __m256 e = janas_exp8(_mm256_sub_ps(_mm256_setzero_ps(), x));
    return _mm256_div_ps(x, _mm256_add_ps(_mm256_set1_ps(1.0f), e));
}

/* Sum of the 8 lanes, in a fixed order. */
__attribute__((target("avx2,fma"))) static inline float janas_hsum8(__m256 a)
{
    __m128 s =
        _mm_add_ps(_mm256_castps256_ps128(a), _mm256_extractf128_ps(a, 1));
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    s = _mm_add_ss(s, _mm_movehdup_ps(s));
    return _mm_cvtss_f32(s);
}
#endif

#endif
