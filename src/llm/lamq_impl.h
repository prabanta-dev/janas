/* SPDX-License-Identifier: GPL-3.0-or-later
   Copyright (C) 2026 Maurizio Cammalleri */
/*
 * lamq_impl.h - what the files of LookAtMyQuant's formats share among
 * themselves (lamq.c, lamq_table.c, lamq_avx2.c, lamq_neon.c, and
 * gpu_lamq.c for the tables its shader reads), not for the rest of Janas:
 * the scalar decoders, the E2M1 and E4M3 values, the AVX2 and NEON
 * kernels.
 */
#ifndef JANAS_LLM_LAMQ_IMPL_H
#define JANAS_LLM_LAMQ_IMPL_H

#include <stdint.h>

#include "lamq.h"

/* E2M1's 16 values and E4M3's 256 (the NaN codes read as 0), for nvfp4r */
extern const float janas_lamq_e2m1[16];
extern float janas_lamq_e4m3[256];

/* The value table of an lm or rtr format, NULL for the others. */
const float *janas_lamq_table(int fmt);

/* Columns j0 .. j0 + cnt - 1 of one row (its bytes from row, n columns)
   decoded, before the row's scale: the table's value (lm, rtr), E2M1 times
   the block's E4M3 (nvfp4r, before outer), the BF16 value. */
void janas_lamq_decode(int fmt, const uint8_t *row, uint32_t n, uint32_t j0,
                       uint32_t cnt, float *q);
/* The row's scale: its half (lm, rtr), outer (nvfp4r), 1 (bf16). */
float janas_lamq_row_scale(int fmt, const uint8_t *row, uint32_t n,
                           float outer);

/* One row in the input's own basis, as a table's row is looked up: the
   decoded row times its scale, rotated back (s_in's FWHT for lm and rtr,
   the blocks of 16 with s_blk's two bytes of signs for nvfp4r), the values
   for bf16. */
void janas_lamq_unrotate_row(int fmt, const uint8_t *row, uint32_t n,
                             const uint8_t *s_in, const uint8_t *s_blk,
                             float outer, float *out);

/* The 16 int8 signs of nvfp4r as two bytes of bits, and its outer. */
void janas_lamq_nvfp4r_aux(const struct janas_lamq_hdr *b, uint8_t bits[2],
                           float *outer);

#if defined(__x86_64__)
/* Whether the processor has AVX2, FMA and F16C (set once, before main). */
extern int janas_lamq_has_avx2;

/* The AVX2 kernels: FWHT of n floats in place (n a multiple of 8), the
   same bits as the scalar one; y[v * ys + i] = scale_i * sum_j w(i, j)
   x[v * xs + j] for rows [r0, r1) of rows (row_bytes each), nv 1 to 8
   vectors, n a multiple of 8. tab: fmt's table (E2M1 for nvfp4r). */
void janas_lamq_fwht_avx2(float *v, uint32_t n);
void janas_lamq_rows_avx2(int fmt, const uint8_t *rows, uint32_t row_bytes,
                          uint32_t n, const float *tab, float outer,
                          const float *x, uint32_t xs, uint32_t nv, uint32_t r0,
                          uint32_t r1, float *y, uint32_t ys);
#endif

#if defined(__aarch64__)
/* The NEON kernels, the same contracts as the AVX2 ones (n a multiple of
   4 for the FWHT, of 8 for the rows). */
void janas_lamq_fwht_neon(float *v, uint32_t n);
void janas_lamq_rows_neon(int fmt, const uint8_t *rows, uint32_t row_bytes,
                          uint32_t n, const float *tab, float outer,
                          const float *x, uint32_t xs, uint32_t nv, uint32_t r0,
                          uint32_t r1, float *y, uint32_t ys);
#endif

#endif
