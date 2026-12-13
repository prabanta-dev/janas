/* SPDX-License-Identifier: GPL-3.0-or-later
   Copyright (C) 2026 Maurizio Cammalleri */
/*
 * lamq_neon.c - the kernels of LookAtMyQuant's formats (lamq.h) on 64-bit
 * ARM, with the Advanced SIMD instructions every ARMv8-A processor has:
 * the FWHT of the activations and the rows' products, 8 columns at a time,
 * as lamq_avx2.c does on x86.
 *
 * There is no gather: the 16-entry tables (lm4, nvfp4r's E2M1) are four
 * registers looked up byte by byte (tbl), the larger ones (lm5, lm6, lm8,
 * the trellis's 4096 states) are read a lane at a time. 8 columns are a
 * whole number of bytes in every format, so a group's fields are cut from
 * one 64-bit word by constant shifts (one bit-field extract each).
 *
 * The FWHT gives the same bits as the portable one; the products add in
 * another order (two lanes of four a vector, then across), so they agree
 * with the portable ones to float's rounding, and give the same bits for
 * any number of vectors.
 */
#if defined(__aarch64__)

#include <arm_neon.h>
#include <stddef.h>
#include <string.h>

#include "lamq_impl.h"
#include "quant.h"

#define AI __attribute__((always_inline)) static inline

/* 8 bytes at c + off, those past cb (the row's code bytes) read as 0: the
   last groups of a stream must not read the scale or the next row (or past
   the blob), and a trellis's bits past its stream are 0 */
AI uint64_t load8(const uint8_t *c, size_t off, size_t cb)
{
    uint64_t u = 0;
    if (off + 8 <= cb)
        memcpy(&u, c + off, 8);
    else
        memcpy(&u, c + off, cb - off);
    return u;
}

/* 8 weights: columns j .. j + 3 in a, j + 4 .. j + 7 in b */
struct w8 {
    float32x4_t a, b;
};

/* 8 entries of a table, field i of u at bit sh0 + i * st (st < 0 counts
   down), width bits wide */
AI struct w8 look8(const float *tab, uint64_t u, int sh0, int st, int width)
{
    uint64_t m = ((uint64_t)1 << width) - 1;
    float32x4_t a = vld1q_dup_f32(tab + (u >> sh0 & m));
    a = vld1q_lane_f32(tab + (u >> (sh0 + st) & m), a, 1);
    a = vld1q_lane_f32(tab + (u >> (sh0 + 2 * st) & m), a, 2);
    a = vld1q_lane_f32(tab + (u >> (sh0 + 3 * st) & m), a, 3);
    float32x4_t b = vld1q_dup_f32(tab + (u >> (sh0 + 4 * st) & m));
    b = vld1q_lane_f32(tab + (u >> (sh0 + 5 * st) & m), b, 1);
    b = vld1q_lane_f32(tab + (u >> (sh0 + 6 * st) & m), b, 2);
    b = vld1q_lane_f32(tab + (u >> (sh0 + 7 * st) & m), b, 3);
    return (struct w8){.a = a, .b = b};
}

/* 8 nibbles of 4 bytes (column 2t the low one of byte t) looked up in a
   16-entry table held as 64 bytes in t: each nibble k becomes the byte
   indices 4k .. 4k + 3 of its float */
AI struct w8 nib8(uint8x16x4_t t, const uint8_t *c)
{
    uint32_t u;
    memcpy(&u, c, 4);
    uint8x8_t raw = vcreate_u8(u);
    uint8x8_t nib = vzip1_u8(vand_u8(raw, vdup_n_u8(15)), vshr_n_u8(raw, 4));
    uint8x16_t n2 = vcombine_u8(nib, nib);
    static const uint8_t rep_a[16] = {0, 0, 0, 0, 1, 1, 1, 1,
                                      2, 2, 2, 2, 3, 3, 3, 3};
    static const uint8_t rep_b[16] = {4, 4, 4, 4, 5, 5, 5, 5,
                                      6, 6, 6, 6, 7, 7, 7, 7};
    static const uint8_t off[16] = {0, 1, 2, 3, 0, 1, 2, 3,
                                    0, 1, 2, 3, 0, 1, 2, 3};
    uint8x16_t o = vld1q_u8(off);
    uint8x16_t ia = vaddq_u8(vshlq_n_u8(vqtbl1q_u8(n2, vld1q_u8(rep_a)), 2), o);
    uint8x16_t ib = vaddq_u8(vshlq_n_u8(vqtbl1q_u8(n2, vld1q_u8(rep_b)), 2), o);
    return (struct w8){.a = vreinterpretq_f32_u8(vqtbl4q_u8(t, ia)),
                       .b = vreinterpretq_f32_u8(vqtbl4q_u8(t, ib))};
}

/* The weights of columns j .. j + 7 of a row c (n columns, cb code bytes),
   before the row's scale. F is a constant: each kernel keeps its case. */
AI struct w8 weights(const int F, const uint8_t *c, uint32_t j, uint32_t n,
                     size_t cb, const float *tab, uint8x16x4_t t16)
{
    switch (F) {
    case LAMQ_LM8:
        return look8(tab, load8(c, j, cb), 0, 8, 8);
    case LAMQ_LM4:
        return nib8(t16, c + j / 2);
    case LAMQ_LM5: /* column i of the group at bit 5i */
        return look8(tab, load8(c, (size_t)5 * (j >> 3), cb), 0, 5, 5);
    case LAMQ_LM6: /* at bit 6i */
        return look8(tab, load8(c, (size_t)6 * (j >> 3), cb), 0, 6, 6);
    /* the trellis: column j's state starts at bit (n - 1 - j) K, so the
       group starts at byte (n - 8 - j) K / 8 and column j + i at bit
       (7 - i) K of it */
    case LAMQ_RTR2:
        return look8(tab, load8(c, (size_t)(n - 8 - j) / 4, cb), 14, -2, 12);
    case LAMQ_RTR3:
        return look8(tab, load8(c, (size_t)(n - 8 - j) * 3 / 8, cb), 21, -3,
                     12);
    case LAMQ_RTR4:
        return look8(tab, load8(c, (size_t)(n - 8 - j) / 2, cb), 28, -4, 12);
    case LAMQ_NVFP4R: { /* E2M1 times the E4M3 of the block of 16 */
        struct w8 w = nib8(t16, c + j / 2);
        float s = janas_lamq_e4m3[c[n / 2 + j / 16]];
        return (struct w8){.a = vmulq_n_f32(w.a, s), .b = vmulq_n_f32(w.b, s)};
    }
    default: { /* LAMQ_BF16: the top half of a float */
        uint16x8_t h = vreinterpretq_u16_u8(vld1q_u8(c + 2 * j));
        return (struct w8){
            .a = vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(h), 16)),
            .b = vreinterpretq_f32_u32(vshll_high_n_u16(h, 16))};
    }
    }
}

/* the columns of a slice: 8 vectors' activations of it (16 KB) stay in L1
   while the rows of a block go by */
#define SLICE 512
#define BLOCK 16

/* The rows of one format on NV vectors (both constants), by blocks of
   BLOCK rows and slices of SLICE columns, as the AVX2 kernel goes: a row's
   two sums a vector kept between slices, in the same order for any number
   of vectors. */
AI void rows_t(const int F, const int NV, const uint8_t *rows,
               uint32_t row_bytes, uint32_t n, const float *tab, float outer,
               const float *x, uint32_t xs, uint32_t r0, uint32_t r1, float *y,
               uint32_t ys)
{
    uint8x16x4_t t16 = {
        {vdupq_n_u8(0), vdupq_n_u8(0), vdupq_n_u8(0), vdupq_n_u8(0)}};
    if (F == LAMQ_LM4 || F == LAMQ_NVFP4R)
        t16 = vld1q_u8_x4((const uint8_t *)tab);
    /* the code bytes, before the half scale (lm, rtr) */
    size_t cb = row_bytes - 2;
    float32x4_t part[BLOCK][8][2];
    for (uint32_t i0 = r0; i0 < r1; i0 += BLOCK) {
        uint32_t i1 = r1 - i0 < BLOCK ? r1 : i0 + BLOCK;
        for (uint32_t j0 = 0; j0 < n; j0 += SLICE) {
            uint32_t j1 = n - j0 < SLICE ? n : j0 + SLICE;
            for (uint32_t i = i0; i < i1; i++) {
                const uint8_t *c = rows + (size_t)i * row_bytes;
                float32x4_t acc[8][2];
#pragma GCC unroll 8
                for (int v = 0; v < NV; v++) {
                    acc[v][0] = j0 ? part[i - i0][v][0] : vdupq_n_f32(0);
                    acc[v][1] = j0 ? part[i - i0][v][1] : vdupq_n_f32(0);
                }
                for (uint32_t j = j0; j < j1; j += 8) {
                    struct w8 w = weights(F, c, j, n, cb, tab, t16);
#pragma GCC unroll 8
                    for (int v = 0; v < NV; v++) {
                        const float *xv = x + (size_t)v * xs + j;
                        acc[v][0] = vfmaq_f32(acc[v][0], w.a, vld1q_f32(xv));
                        acc[v][1] =
                            vfmaq_f32(acc[v][1], w.b, vld1q_f32(xv + 4));
                    }
                }
                if (j1 < n) {
#pragma GCC unroll 8
                    for (int v = 0; v < NV; v++) {
                        part[i - i0][v][0] = acc[v][0];
                        part[i - i0][v][1] = acc[v][1];
                    }
                    continue;
                }
                float s = 1.0f;
                if (F == LAMQ_NVFP4R) {
                    s = outer;
                } else if (F != LAMQ_BF16) {
                    uint16_t h;
                    memcpy(&h, c + cb, 2);
                    s = janas_fp16_to_fp32(h);
                }
#pragma GCC unroll 8
                for (int v = 0; v < NV; v++)
                    y[(size_t)v * ys + i] =
                        s * vaddvq_f32(vaddq_f32(acc[v][0], acc[v][1]));
            }
        }
    }
}

typedef void (*rows_fn)(const uint8_t *, uint32_t, uint32_t, const float *,
                        float, const float *, uint32_t, uint32_t, uint32_t,
                        float *, uint32_t);

/* one function per format and number of vectors */
#define ROWS_FN(F, NV)                                                         \
    static void rows_##F##_##NV(const uint8_t *rows, uint32_t row_bytes,       \
                                uint32_t n, const float *tab, float outer,     \
                                const float *x, uint32_t xs, uint32_t r0,      \
                                uint32_t r1, float *y, uint32_t ys)            \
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

ROWS_FMT(LAMQ_LM4)
ROWS_FMT(LAMQ_LM5)
ROWS_FMT(LAMQ_LM6)
ROWS_FMT(LAMQ_LM8)
ROWS_FMT(LAMQ_RTR2)
ROWS_FMT(LAMQ_RTR3)
ROWS_FMT(LAMQ_RTR4)
ROWS_FMT(LAMQ_NVFP4R)
ROWS_FMT(LAMQ_BF16)

void janas_lamq_rows_neon(int fmt, const uint8_t *rows, uint32_t row_bytes,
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

/* The first two stages in a register (lanes 1 and 2 apart): the upper lane
   of each pair gets the lower plus the upper negated - the same bits as
   the scalar a - b; then the stages between registers. */
void janas_lamq_fwht_neon(float *v, uint32_t n)
{
    static const uint32_t m1[4] = {0, 0x80000000u, 0, 0x80000000u};
    static const uint32_t m2[4] = {0, 0, 0x80000000u, 0x80000000u};
    const uint32x4_t f1 = vld1q_u32(m1), f2 = vld1q_u32(m2);
    for (uint32_t i = 0; i < n; i += 4) {
        float32x4_t a = vld1q_f32(v + i);
        a = vaddq_f32(vrev64q_f32(a), vreinterpretq_f32_u32(veorq_u32(
                                          vreinterpretq_u32_f32(a), f1)));
        a = vaddq_f32(vextq_f32(a, a, 2), vreinterpretq_f32_u32(veorq_u32(
                                              vreinterpretq_u32_f32(a), f2)));
        vst1q_f32(v + i, a);
    }
    for (uint32_t h = 4; h < n; h *= 2)
        for (uint32_t i = 0; i < n; i += 2 * h)
            for (uint32_t t = i; t < i + h; t += 4) {
                float32x4_t a = vld1q_f32(v + t);
                float32x4_t b = vld1q_f32(v + t + h);
                vst1q_f32(v + t, vaddq_f32(a, b));
                vst1q_f32(v + t + h, vsubq_f32(a, b));
            }
}

#else
/* ISO C wants a translation unit to declare something */
typedef int janas_lamq_neon_unused;
#endif
