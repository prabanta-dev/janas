/* SPDX-License-Identifier: GPL-3.0-or-later
   Copyright (C) 2026 Maurizio Cammalleri */
/*
 * hevc_xform.c - HEVC's inverse transforms (8.6.4, hevc.h): the scaled
 * coefficients of a block of 4 to 32 samples a side into residual
 * samples - its columns, then its rows, each multiplied by the cosines'
 * matrix (or the sine's, for an intra 4x4 of luma) - or shifted alone
 * when the block skips the transform. As the Recommendation writes them:
 * simple before fast, but for the coefficients that are zero.
 */
#include "hevc.h"

#include "hevc_tables.h"

/* transMatrix of 8-316, the basis function j at the sample i */
static const int8_t DST[4][4] = {
    {29, 55, 74, 84}, {74, 74, 0, -74}, {84, -29, -74, 55}, {55, -84, 74, -29}};

/* one dimension (8.6.4.2): the first n_in of x, every stride-th, into the
   n values of y */
static inline void transform(const int32_t *x, int stride, int n_in, int n,
                             int dst, int32_t *y)
{
    int step = 32 / n;
    for (int i = 0; i < n; i++) {
        int32_t sum = 0;
        if (dst)
            for (int j = 0; j < n_in; j++)
                sum += DST[j][i] * x[j * stride];
        else
            for (int j = 0; j < n_in; j++)
                sum += hevc_trans[j * step][i] * x[j * stride];
        y[i] = sum;
    }
}

void hevc_inverse(struct hevc_dec *d, int log2, int dst, int skip, int depth)
{
    int n = 1 << log2, shift = 20 - depth, add = 1 << (shift - 1);
    if (skip) {
        for (int i = 0; i < n * n; i++)
            d->resid[i] = (int16_t)((d->coeff[i] * 128 + add) >> shift);
        return;
    }
    /* the rows and columns past which every coefficient is zero */
    int rows = 0, cols = 0;
    for (int y = 0; y < n; y++)
        for (int x = 0; x < n; x++)
            if (d->coeff[y * n + x]) {
                rows = y + 1;
                if (x >= cols)
                    cols = x + 1;
            }
    int32_t g[32 * 32], col[32];
    for (int x = 0; x < cols; x++) {
        transform(d->coeff + x, n, rows, n, dst, col);
        for (int y = 0; y < n; y++)
            g[y * n + x] = hevc_clip((col[y] + 64) >> 7, -32768, 32767);
    }
    for (int y = 0; y < n; y++) {
        transform(g + y * n, 1, cols, n, dst, col);
        for (int x = 0; x < n; x++)
            d->resid[y * n + x] =
                (int16_t)hevc_clip((col[x] + add) >> shift, -32768, 32767);
    }
}
