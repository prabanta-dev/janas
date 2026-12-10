/* SPDX-License-Identifier: GPL-3.0-or-later
   Copyright (C) 2026 Maurizio Cammalleri */
/*
 * lamq_avx2.c - the AVX2 kernels of LookAtMyQuant's formats (lamq.h):
 * the FWHT of the activations and the rows' products, 8 columns at a time.
 *
 * Every format comes down to 8 indices in the lanes of a register, then 8
 * values: lm4 and nvfp4r's E2M1 from two permutes of the 16-entry table
 * (bit 3 picks the half), lm5, lm6, lm8 and the trellis states from a
 * gather in the table (at most 16 KB, in L1). The bit streams (lm5, lm6,
 * rtr) are cut into lanes with one byte shuffle and one variable shift:
 * 8 columns are a whole number of bytes (5, 6, or K for rtrK), so the
 * lanes' byte offsets and shifts are the same for every group of 8.
 *
 * Built for AVX2, FMA and F16C by target attributes, chosen at run time
 * (lamq.c): the rest of Janas does not need them.
 */
#if defined(__x86_64__)

#include <immintrin.h>
#include <stddef.h>
#include <string.h>

#include "lamq_impl.h"

#define T __attribute__((target("avx2,fma,f16c")))
#define AI __attribute__((always_inline)) inline

/* the four bytes from b, for a lane of a byte shuffle */
#define WIN4(b) (b), (b) + 1, (b) + 2, (b) + 3
#define WIN8(a, b, c, d, e, f, g, h)                                           \
    _mm256_setr_epi8(WIN4(a), WIN4(b), WIN4(c), WIN4(d), WIN4(e), WIN4(f),     \
                     WIN4(g), WIN4(h))

/* 8 bytes at c + off, those past cb (the row's code bytes) read as 0: the
   last groups of a stream must not read the scale or the next row (or past
   the blob), and a trellis's bits past its stream are 0 */
T static AI uint64_t load8(const uint8_t *c, size_t off, size_t cb)
{
    uint64_t u = 0;
    if (off + 8 <= cb)
        memcpy(&u, c + off, 8);
    else
        memcpy(&u, c + off, cb - off);
    return u;
}

/* 8 fields of a bit stream: lane i the 32 bits from byte b_i (the shuffle
   win), shifted right by sh_i, masked. The 8 bytes are broadcast from
   memory (no shuffle port), so a byte index of 8 or more reads them again:
   only bits above a field's, masked away. */
T static AI __m256i fields(const uint8_t *c, size_t off, size_t cb, __m256i win,
                           __m256i sh, int mask)
{
    __m256i v = _mm256_set1_epi64x((long long)load8(c, off, cb));
    v = _mm256_srlv_epi32(_mm256_shuffle_epi8(v, win), sh);
    return _mm256_and_si256(v, _mm256_set1_epi32(mask));
}

/* 8 nibbles of 4 bytes, column 2t the low one of byte t */
T static AI __m256i nibbles(const uint8_t *c)
{
    uint32_t u;
    memcpy(&u, c, 4);
    __m256i v =
        _mm256_srlv_epi32(_mm256_set1_epi32((int)u),
                          _mm256_setr_epi32(0, 4, 8, 12, 16, 20, 24, 28));
    return _mm256_and_si256(v, _mm256_set1_epi32(15));
}

/* a 16-entry table: lo holds entries 0-7, hi 8-15; bit 3 of the index,
   moved to the sign, picks the half */
T static AI __m256 lut16(__m256 lo, __m256 hi, __m256i idx)
{
    __m256 a = _mm256_permutevar8x32_ps(lo, idx);
    __m256 b = _mm256_permutevar8x32_ps(hi, idx);
    return _mm256_blendv_ps(a, b,
                            _mm256_castsi256_ps(_mm256_slli_epi32(idx, 28)));
}

T static AI float hsum(__m256 v)
{
    __m128 s =
        _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 1));
    return _mm_cvtss_f32(s);
}

/* The weights of columns j .. j + 7 of a row c (n columns, cb code bytes),
   before the row's scale. F is a constant: each kernel keeps its case. */
T static AI __m256 weights(const int F, const uint8_t *c, uint32_t j,
                           uint32_t n, size_t cb, const float *tab, __m256 lo,
                           __m256 hi)
{
    switch (F) {
    case LAMQ_LM8:
        return _mm256_i32gather_ps(
            tab,
            _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i *)(c + j))), 4);
    case LAMQ_LM4:
        return lut16(lo, hi, nibbles(c + j / 2));
    case LAMQ_LM5: /* column i of the group at bit 5i */
        return _mm256_i32gather_ps(
            tab,
            fields(c, (size_t)5 * (j >> 3), cb, WIN8(0, 0, 1, 1, 2, 3, 3, 4),
                   _mm256_setr_epi32(0, 5, 2, 7, 4, 1, 6, 3), 31),
            4);
    case LAMQ_LM6: /* at bit 6i */
        return _mm256_i32gather_ps(
            tab,
            fields(c, (size_t)6 * (j >> 3), cb, WIN8(0, 0, 1, 2, 3, 3, 4, 5),
                   _mm256_setr_epi32(0, 6, 4, 2, 0, 6, 4, 2), 63),
            4);
    /* the trellis: column j's state starts at bit (n - 1 - j) K, so the
       group starts at byte (n - 8 - j) K / 8 and column j + i at bit
       (7 - i) K of it */
    case LAMQ_RTR2:
        return _mm256_i32gather_ps(
            tab,
            fields(c, (size_t)(n - 8 - j) / 4, cb, WIN8(1, 1, 1, 1, 0, 0, 0, 0),
                   _mm256_setr_epi32(6, 4, 2, 0, 6, 4, 2, 0), 4095),
            4);
    case LAMQ_RTR3:
        return _mm256_i32gather_ps(
            tab,
            fields(c, (size_t)(n - 8 - j) * 3 / 8, cb,
                   WIN8(2, 2, 1, 1, 1, 0, 0, 0),
                   _mm256_setr_epi32(5, 2, 7, 4, 1, 6, 3, 0), 4095),
            4);
    case LAMQ_RTR4:
        return _mm256_i32gather_ps(
            tab,
            fields(c, (size_t)(n - 8 - j) / 2, cb, WIN8(3, 3, 2, 2, 1, 1, 0, 0),
                   _mm256_setr_epi32(4, 0, 4, 0, 4, 0, 4, 0), 4095),
            4);
    case LAMQ_NVFP4R: /* E2M1 times the E4M3 of the block of 16 */
        return _mm256_mul_ps(
            lut16(lo, hi, nibbles(c + j / 2)),
            _mm256_set1_ps(janas_lamq_e4m3[c[n / 2 + j / 16]]));
    default: /* LAMQ_BF16: the top half of a float */
        return _mm256_castsi256_ps(
            _mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128(
                                  (const __m128i *)(c + 2 * j))),
                              16));
    }
}

/* the columns of a slice: 8 vectors' activations of it (16 KB) stay in L1
   while the rows of a block go by */
#define SLICE 512
#define BLOCK 16

/* The rows of one format on NV vectors (both constants). The rows go by
   blocks of BLOCK, the columns by slices of SLICE, so that many vectors'
   activations are read from L1 rather than L2, the sums of a row kept
   between slices, in the same order for any number of vectors. The loops
   on the vectors are unrolled by hand (gcc's -O2 would not), for the sums
   to stay in registers. */
T static AI void rows_t(const int F, const int NV, const uint8_t *rows,
                        uint32_t row_bytes, uint32_t n, const float *tab,
                        float outer, const float *x, uint32_t xs, uint32_t r0,
                        uint32_t r1, float *y, uint32_t ys)
{
    /* one chain of sums a vector, whatever the vectors: a row's sum the
       same bits on one token as within a block or a verification of drafts
       (four chains on one vector, two on two, made a reply with drafts
       differ from one without; and measured no faster: the gathers, not
       the FMA's latency, hold the loop) */
    const int U = 1;
    __m256 lo = _mm256_setzero_ps(), hi = lo;
    if (F == LAMQ_LM4 || F == LAMQ_NVFP4R) {
        lo = _mm256_loadu_ps(tab);
        hi = _mm256_loadu_ps(tab + 8);
    }
    /* the code bytes, before the half scale (lm, rtr) */
    size_t cb = row_bytes - 2;
    __m256 part[BLOCK][8];
    for (uint32_t i0 = r0; i0 < r1; i0 += BLOCK) {
        uint32_t i1 = r1 - i0 < BLOCK ? r1 : i0 + BLOCK;
        for (uint32_t j0 = 0; j0 < n; j0 += SLICE) {
            uint32_t j1 = n - j0 < SLICE ? n : j0 + SLICE;
            for (uint32_t i = i0; i < i1; i++) {
                const uint8_t *c = rows + (size_t)i * row_bytes;
                __m256 acc[4][8];
#pragma GCC unroll 8
                for (int u = 0; u < U; u++)
#pragma GCC unroll 8
                    for (int v = 0; v < NV; v++)
                        acc[u][v] =
                            u || !j0 ? _mm256_setzero_ps() : part[i - i0][v];
                uint32_t j = j0;
                for (; j + 8 * U <= j1; j += 8 * U)
#pragma GCC unroll 8
                    for (int u = 0; u < U; u++) {
                        __m256 w = weights(F, c, j + 8 * u, n, cb, tab, lo, hi);
#pragma GCC unroll 8
                        for (int v = 0; v < NV; v++)
                            acc[u][v] = _mm256_fmadd_ps(
                                w,
                                _mm256_loadu_ps(x + (size_t)v * xs + j + 8 * u),
                                acc[u][v]);
                    }
                for (; j < j1; j += 8) {
                    __m256 w = weights(F, c, j, n, cb, tab, lo, hi);
#pragma GCC unroll 8
                    for (int v = 0; v < NV; v++)
                        acc[0][v] = _mm256_fmadd_ps(
                            w, _mm256_loadu_ps(x + (size_t)v * xs + j),
                            acc[0][v]);
                }
#pragma GCC unroll 8
                for (int u = 1; u < U; u++)
#pragma GCC unroll 8
                    for (int v = 0; v < NV; v++)
                        acc[0][v] = _mm256_add_ps(acc[0][v], acc[u][v]);
                if (j1 < n) {
#pragma GCC unroll 8
                    for (int v = 0; v < NV; v++)
                        part[i - i0][v] = acc[0][v];
                    continue;
                }
                float s = 1.0f;
                if (F == LAMQ_NVFP4R) {
                    s = outer;
                } else if (F != LAMQ_BF16) {
                    uint16_t h;
                    memcpy(&h, c + cb, 2);
                    s = _cvtsh_ss(h);
                }
#pragma GCC unroll 8
                for (int v = 0; v < NV; v++)
                    y[(size_t)v * ys + i] = s * hsum(acc[0][v]);
            }
        }
    }
}

/* one function per format and number of vectors */
#define ROWS_FN(F, NV)                                                         \
    T static void rows_##F##_##NV(const uint8_t *rows, uint32_t row_bytes,     \
                                  uint32_t n, const float *tab, float outer,   \
                                  const float *x, uint32_t xs, uint32_t r0,    \
                                  uint32_t r1, float *y, uint32_t ys)          \
    {                                                                          \
        rows_t(F, NV, rows, row_bytes, n, tab, outer, x, xs, r0, r1, y, ys);   \
    }
#define ROWS_FMT(F)                                                            \
    ROWS_FN(F, 1)                                                              \
    ROWS_FN(F, 2)                                                              \
    ROWS_FN(F, 3)                                                              \
    ROWS_FN(F, 4)                                                              \
    ROWS_FN(F, 5)                                                              \
    ROWS_FN(F, 6)                                                              \
    ROWS_FN(F, 7)                                                              \
    ROWS_FN(F, 8)                                                              \
    static const rows_fn rows_##F[8] = {                                       \
        rows_##F##_1, rows_##F##_2, rows_##F##_3, rows_##F##_4,                \
        rows_##F##_5, rows_##F##_6, rows_##F##_7, rows_##F##_8};

typedef void (*rows_fn)(const uint8_t *, uint32_t, uint32_t, const float *,
                        float, const float *, uint32_t, uint32_t, uint32_t,
                        float *, uint32_t);

ROWS_FMT(LAMQ_LM4)
ROWS_FMT(LAMQ_LM5)
ROWS_FMT(LAMQ_LM6)
ROWS_FMT(LAMQ_LM8)
ROWS_FMT(LAMQ_RTR2)
ROWS_FMT(LAMQ_RTR3)
ROWS_FMT(LAMQ_RTR4)
ROWS_FMT(LAMQ_NVFP4R)
ROWS_FMT(LAMQ_BF16)

void janas_lamq_rows_avx2(int fmt, const uint8_t *rows, uint32_t row_bytes,
                          uint32_t n, const float *tab, float outer,
                          const float *x, uint32_t xs, uint32_t nv, uint32_t r0,
                          uint32_t r1, float *y, uint32_t ys)
{
    const rows_fn *f;
    switch (fmt) {
    case LAMQ_LM4:
        f = rows_LAMQ_LM4;
        break;
    case LAMQ_LM5:
        f = rows_LAMQ_LM5;
        break;
    case LAMQ_LM6:
        f = rows_LAMQ_LM6;
        break;
    case LAMQ_LM8:
        f = rows_LAMQ_LM8;
        break;
    case LAMQ_RTR2:
        f = rows_LAMQ_RTR2;
        break;
    case LAMQ_RTR3:
        f = rows_LAMQ_RTR3;
        break;
    case LAMQ_RTR4:
        f = rows_LAMQ_RTR4;
        break;
    case LAMQ_NVFP4R:
        f = rows_LAMQ_NVFP4R;
        break;
    default:
        f = rows_LAMQ_BF16;
        break;
    }
    f[nv - 1](rows, row_bytes, n, tab, outer, x, xs, r0, r1, y, ys);
}

/* The first three stages in a register (lanes 1, 2 and 4 apart): the upper
   lane of each pair gets the lower minus itself, as lower + (-upper) - the
   same bits as the scalar a - b; then the stages between registers. */
T void janas_lamq_fwht_avx2(float *v, uint32_t n)
{
    const float m = -0.0f;
    const __m256 f1 = _mm256_setr_ps(0, m, 0, m, 0, m, 0, m);
    const __m256 f2 = _mm256_setr_ps(0, 0, m, m, 0, 0, m, m);
    const __m256 f4 = _mm256_setr_ps(0, 0, 0, 0, m, m, m, m);
    for (uint32_t i = 0; i < n; i += 8) {
        __m256 a = _mm256_loadu_ps(v + i);
        a = _mm256_add_ps(_mm256_permute_ps(a, 0xb1), _mm256_xor_ps(a, f1));
        a = _mm256_add_ps(_mm256_permute_ps(a, 0x4e), _mm256_xor_ps(a, f2));
        a = _mm256_add_ps(_mm256_permute2f128_ps(a, a, 1),
                          _mm256_xor_ps(a, f4));
        _mm256_storeu_ps(v + i, a);
    }
    for (uint32_t h = 8; h < n; h *= 2)
        for (uint32_t i = 0; i < n; i += 2 * h)
            for (uint32_t t = i; t < i + h; t += 8) {
                __m256 a = _mm256_loadu_ps(v + t);
                __m256 b = _mm256_loadu_ps(v + t + h);
                _mm256_storeu_ps(v + t, _mm256_add_ps(a, b));
                _mm256_storeu_ps(v + t + h, _mm256_sub_ps(a, b));
            }
}

#else
/* ISO C wants a translation unit to declare something */
typedef int janas_lamq_avx2_unused;
#endif
