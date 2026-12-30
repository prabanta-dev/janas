/* SPDX-License-Identifier: GPL-3.0-or-later
   Copyright (C) 2026 Maurizio Cammalleri */
/*
 * h264_recon.c - a macroblock's samples (h264.h): the prediction and the
 * residual added to it.
 *   Intra (8.3): 4x4 and 8x8 blocks in nine directions from the samples
 *   above and to the left (the 8x8's smoothed first), 16x16 and chroma in
 *   four, a block at a time since each reads the one before.
 *   Inter (8.4.2): each partition from its reference pictures, luma at
 *   quarter samples by the six-tap filter, chroma at eighths bilinearly,
 *   one list or the two weighted (default, explicit or implicit).
 *   Residual (8.5): coefficients scaled by the quantizer and the scaling
 *   lists, the 4x4 and 8x8 inverse transforms, the DC of Intra16x16 and of
 *   chroma through transforms of their own.
 */
#include "h264.h"

#include <string.h>

const uint8_t h264_zigzag4[16] = {0, 1,  4,  8,  5, 2,  3,  6,
                                  9, 12, 13, 10, 7, 11, 14, 15};
const uint8_t h264_zigzag8[64] = {
    0,  1,  8,  16, 9,  2,  3,  10, 17, 24, 32, 25, 18, 11, 4,  5,
    12, 19, 26, 33, 40, 48, 41, 34, 27, 20, 13, 6,  7,  14, 21, 28,
    35, 42, 49, 56, 57, 50, 43, 36, 29, 22, 15, 23, 30, 37, 44, 51,
    58, 59, 52, 45, 38, 31, 39, 46, 53, 60, 61, 54, 47, 55, 62, 63};
const uint8_t h264_blk_x[16] = {0, 1, 0, 1, 2, 3, 2, 3, 0, 1, 0, 1, 2, 3, 2, 3};
const uint8_t h264_blk_y[16] = {0, 0, 1, 1, 0, 0, 1, 1, 2, 2, 3, 3, 2, 2, 3, 3};
const uint8_t h264_qpc[52] = {
    0,  1,  2,  3,  4,  5,  6,  7,  8,  9,  10, 11, 12, 13, 14, 15, 16, 17,
    18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 29, 30, 31, 32, 32, 33,
    34, 34, 35, 35, 36, 36, 37, 37, 37, 38, 38, 38, 39, 39, 39, 39};

static inline uint8_t clip8(int v)
{
    return (uint8_t)(v < 0 ? 0 : v > 255 ? 255 : v);
}

/* ---- the residual ---- */

/* normAdjust4x4 and normAdjust8x8 (8.5.9) */
static int norm4(int m, int pos)
{
    static const uint8_t V[6][3] = {{10, 16, 13}, {11, 18, 14}, {13, 20, 16},
                                    {14, 23, 18}, {16, 25, 20}, {18, 29, 23}};
    int i = pos >> 2, j = pos & 3;
    return V[m][!(i & 1) && !(j & 1) ? 0 : (i & 1) && (j & 1) ? 1 : 2];
}

static int norm8(int m, int pos)
{
    static const uint8_t V[6][6] = {
        {20, 18, 32, 19, 25, 24}, {22, 19, 35, 21, 28, 26},
        {26, 23, 42, 24, 33, 31}, {28, 25, 45, 26, 35, 33},
        {32, 28, 51, 30, 40, 38}, {36, 32, 58, 34, 46, 43}};
    int i = pos >> 3, j = pos & 7, k;
    if (!(i & 3) && !(j & 3))
        k = 0;
    else if ((i & 1) && (j & 1))
        k = 1;
    else if ((i & 3) == 2 && (j & 3) == 2)
        k = 2;
    else if ((!(i & 3) && (j & 1)) || ((i & 1) && !(j & 3)))
        k = 3;
    else if ((!(i & 3) && (j & 3) == 2) || ((i & 3) == 2 && !(j & 3)))
        k = 4;
    else
        k = 5;
    return V[m][k];
}

/* A coefficient times its scale, shifted: left by up when that is not
   negative, else right by -up with rounding. Through 64 bits and kept
   within 24, which no stream within the standard's bounds passes: a broken
   one's numbers then cannot overflow the transforms. */
static int32_t scaled(int64_t v, int up)
{
    v = up >= 0 ? v * ((int64_t)1 << up)
                : (v + ((int64_t)1 << (-up - 1))) >> -up;
    return (int32_t)(v<-(1 << 24) ? -(1 << 24) : v>(1 << 24) ? 1 << 24 : v);
}

/* a 4x4's sixteen numbers (raster) through the inverse transform, added
   to the samples at dst */
static void idct4_add(uint8_t *dst, int stride, int32_t *c)
{
    for (int i = 0; i < 4; i++) {
        int32_t *r = c + 4 * i;
        int e0 = r[0] + r[2], e1 = r[0] - r[2];
        int e2 = (r[1] >> 1) - r[3], e3 = r[1] + (r[3] >> 1);
        r[0] = e0 + e3, r[1] = e1 + e2, r[2] = e1 - e2, r[3] = e0 - e3;
    }
    for (int j = 0; j < 4; j++) {
        int e0 = c[j] + c[8 + j], e1 = c[j] - c[8 + j];
        int e2 = (c[4 + j] >> 1) - c[12 + j], e3 = c[4 + j] + (c[12 + j] >> 1);
        int o[4] = {e0 + e3, e1 + e2, e1 - e2, e0 - e3};
        for (int i = 0; i < 4; i++)
            dst[i * stride + j] =
                clip8(dst[i * stride + j] + ((o[i] + 32) >> 6));
    }
}

static void idct8_line(int32_t *v, int step)
{
    int in[8];
    for (int k = 0; k < 8; k++)
        in[k] = v[k * step];
    int a0 = in[0] + in[4], a4 = in[0] - in[4];
    int a2 = (in[2] >> 1) - in[6], a6 = in[2] + (in[6] >> 1);
    int b0 = a0 + a6, b2 = a4 + a2, b4 = a4 - a2, b6 = a0 - a6;
    int a1 = -in[3] + in[5] - in[7] - (in[7] >> 1);
    int a3 = in[1] + in[7] - in[3] - (in[3] >> 1);
    int a5 = -in[1] + in[7] + in[5] + (in[5] >> 1);
    int a7 = in[3] + in[5] + in[1] + (in[1] >> 1);
    int b1 = a1 + (a7 >> 2), b7 = -(a1 >> 2) + a7;
    int b3 = a3 + (a5 >> 2), b5 = (a3 >> 2) - a5;
    int out[8] = {b0 + b7, b2 + b5, b4 + b3, b6 + b1,
                  b6 - b1, b4 - b3, b2 - b5, b0 - b7};
    for (int k = 0; k < 8; k++)
        v[k * step] = out[k];
}

static void idct8_add(uint8_t *dst, int stride, int32_t *c)
{
    for (int i = 0; i < 8; i++)
        idct8_line(c + 8 * i, 1);
    for (int j = 0; j < 8; j++)
        idct8_line(c + j, 8);
    for (int i = 0; i < 8; i++)
        for (int j = 0; j < 8; j++)
            dst[i * stride + j] =
                clip8(dst[i * stride + j] + ((c[8 * i + j] + 32) >> 6));
}

/* a 4x4 block's coefficients (coding order) scaled into raster; dc: the
   block's first one is given apart, already scaled (NULL: it is scaled
   like the others) */
static void scale4(const struct h264_dec *d, const int32_t *coef, int qp,
                   int list, const int32_t *dc, int32_t *out)
{
    const uint8_t *ws = d->sl.pps->scale4[list];
    int m = qp % 6, sh = qp / 6;
    memset(out, 0, sizeof(int32_t) * 16);
    for (int k = dc ? 1 : 0; k < 16; k++) {
        if (!coef[k])
            continue;
        int pos = h264_zigzag4[k];
        int32_t v = coef[k] * ws[k] * norm4(m, pos);
        out[pos] =
            sh >= 4 ? v * (1 << (sh - 4)) : (v + (1 << (3 - sh))) >> (4 - sh);
    }
    if (dc)
        out[0] = *dc;
}

/* the luma residual of the macroblock added to its samples */
static void add_luma(struct h264_dec *d, uint8_t *y0, int stride)
{
    const struct h264_syn *s = &d->syn;
    const struct h264_mb *me = &d->mb[d->mb_addr];
    int intra = s->kind != MB_INTER, qp = me->qp;
    if (s->t8) {
        const uint8_t *ws = d->sl.pps->scale8[intra ? 0 : 1];
        int m = qp % 6, sh = qp / 6;
        for (int b = 0; b < 4; b++) {
            if (!(s->cbp >> b & 1))
                continue;
            int32_t c[64] = {0};
            const int32_t *co = &s->luma[64 * b];
            int any = 0;
            for (int k = 0; k < 64; k++) {
                if (!co[k])
                    continue;
                int pos = h264_zigzag8[k];
                c[pos] = scaled((int64_t)co[k] * ws[k] * norm8(m, pos), sh - 6);
                any = 1;
            }
            if (any)
                idct8_add(y0 + (b >> 1) * 8 * stride + (b & 1) * 8, stride, c);
        }
        return;
    }
    for (int blk = 0; blk < 16; blk++) {
        if (!(s->cbp >> (blk >> 2) & 1))
            continue;
        int x = h264_blk_x[blk], y = h264_blk_y[blk];
        if (!me->nnz[y * 4 + x])
            continue;
        int32_t c[16];
        scale4(d, &s->luma[16 * blk], qp, intra ? 0 : 3, NULL, c);
        idct4_add(y0 + y * 4 * stride + x * 4, stride, c);
    }
}

/* Intra16x16's residual: the sixteen DC through their own transform, then
   each block with its DC and its fifteen others */
static void add_luma16(struct h264_dec *d, uint8_t *y0, int stride)
{
    const struct h264_syn *s = &d->syn;
    const struct h264_mb *me = &d->mb[d->mb_addr];
    int qp = me->qp, m = qp % 6, sh = qp / 6;
    int32_t dc[16] = {0}, t[16];
    for (int k = 0; k < 16; k++)
        dc[h264_zigzag4[k]] = s->dc16[k];
    for (int i = 0; i < 4; i++) {
        int32_t *r = dc + 4 * i;
        int a = r[0] + r[1], b = r[0] - r[1], c = r[2] + r[3], e = r[2] - r[3];
        t[4 * i] = a + c, t[4 * i + 1] = a - c;
        t[4 * i + 2] = b - e, t[4 * i + 3] = b + e;
    }
    int ls = d->sl.pps->scale4[0][0] * norm4(m, 0);
    for (int j = 0; j < 4; j++) {
        int a = t[j] + t[4 + j], b = t[j] - t[4 + j];
        int c = t[8 + j] + t[12 + j], e = t[8 + j] - t[12 + j];
        int f[4] = {a + c, a - c, b - e, b + e};
        for (int i = 0; i < 4; i++)
            dc[4 * i + j] = scaled((int64_t)f[i] * ls, sh - 6);
    }
    for (int blk = 0; blk < 16; blk++) {
        int x = h264_blk_x[blk], y = h264_blk_y[blk];
        if (!dc[y * 4 + x] && !me->nnz[y * 4 + x])
            continue;
        int32_t c[16];
        scale4(d, &s->luma[16 * blk], qp, 0, &dc[y * 4 + x], c);
        idct4_add(y0 + y * 4 * stride + x * 4, stride, c);
    }
}

static void add_chroma(struct h264_dec *d, uint8_t *c0, int stride, int plane)
{
    const struct h264_syn *s = &d->syn;
    const struct h264_mb *me = &d->mb[d->mb_addr];
    if (!(s->cbp & 0x30))
        return;
    int intra = s->kind != MB_INTER, qp = me->qpc[plane];
    int list = (intra ? 0 : 3) + 1 + plane;
    const int32_t *q = s->cdc[plane];
    int ls = d->sl.pps->scale4[list][0] * norm4(qp % 6, 0);
    int f[4] = {q[0] + q[1] + q[2] + q[3], q[0] - q[1] + q[2] - q[3],
                q[0] + q[1] - q[2] - q[3], q[0] - q[1] - q[2] + q[3]};
    for (int k = 0; k < 4; k++) {
        /* shifted up by the quantizer's sixths, then down five without
           rounding (8.5.11.2) */
        int64_t wide = ((int64_t)f[k] * ls * (1 << (qp / 6))) >> 5;
        int32_t dc = (int32_t)(wide<-(1 << 24) ? -(1 << 24) : wide>(1 << 24)
                                   ? 1 << 24
                                   : wide),
                c[16];
        if (!dc && !me->nnz[16 + 4 * plane + k])
            continue;
        scale4(d, s->cac[plane][k], qp, list, &dc, c);
        idct4_add(c0 + (k >> 1) * 4 * stride + (k & 1) * 4, stride, c);
    }
}

/* ---- intra prediction ---- */

/* An N x N block (4 or 8) in direction mode from its edges: top[-1 ..
   2N-1] the row above from the corner on, left[-1 .. N-1] the column to
   the left from the corner on. have: bit 0 the row above, bit 1 the
   column, for the DC. */
static void pred_dir(uint8_t *dst, int stride, int n, int mode,
                     const uint8_t *top, const uint8_t *left, int have)
{
#define T(i) top[i]
#define L(i) left[i]
#define F3(a, b, c) (((a) + 2 * (b) + (c) + 2) >> 2)
#define F2(a, b) (((a) + (b) + 1) >> 1)
    int last = 2 * n - 1;
    for (int y = 0; y < n; y++)
        for (int x = 0; x < n; x++) {
            int v;
            switch (mode) {
            case 0:
                v = T(x);
                break;
            case 1:
                v = L(y);
                break;
            case 2: {
                int s = 0;
                if (have & 1)
                    for (int i = 0; i < n; i++)
                        s += T(i);
                if (have & 2)
                    for (int i = 0; i < n; i++)
                        s += L(i);
                v = have == 3   ? (s + n) / (2 * n)
                    : have != 0 ? (s + n / 2) / n
                                : 128;
                break;
            }
            case 3:
                v = x + y == last - 1
                        ? (T(last - 1) + 3 * T(last) + 2) >> 2
                        : F3(T(x + y), T(x + y + 1), T(x + y + 2));
                break;
            case 4:
                v = x > y   ? F3(T(x - y - 2), T(x - y - 1), T(x - y))
                    : x < y ? F3(L(y - x - 2), L(y - x - 1), L(y - x))
                            : F3(T(0), T(-1), L(0));
                break;
            case 5: {
                int z = 2 * x - y, i = x - (y >> 1);
                v = z >= 0 && !(z & 1) ? F2(T(i - 1), T(i))
                    : z >= 0           ? F3(T(i - 2), T(i - 1), T(i))
                    : z == -1          ? F3(L(0), T(-1), T(0))
                                       : F3(L(y - 2 * x - 1), L(y - 2 * x - 2),
                                            L(y - 2 * x - 3));
                break;
            }
            case 6: {
                int z = 2 * y - x, i = y - (x >> 1);
                v = z >= 0 && !(z & 1) ? F2(L(i - 1), L(i))
                    : z >= 0           ? F3(L(i - 2), L(i - 1), L(i))
                    : z == -1          ? F3(L(0), T(-1), T(0))
                                       : F3(T(x - 2 * y - 1), T(x - 2 * y - 2),
                                            T(x - 2 * y - 3));
                break;
            }
            case 7: {
                int i = x + (y >> 1);
                v = y & 1 ? F3(T(i), T(i + 1), T(i + 2)) : F2(T(i), T(i + 1));
                break;
            }
            default: {
                int z = x + 2 * y, i = y + (x >> 1), end = 2 * n - 3;
                v = z > end    ? L(n - 1)
                    : z == end ? (L(n - 2) + 3 * L(n - 1) + 2) >> 2
                    : z & 1    ? F3(L(i), L(i + 1), L(i + 2))
                               : F2(L(i), L(i + 1));
                break;
            }
            }
            dst[y * stride + x] = (uint8_t)v;
        }
#undef T
#undef L
#undef F3
#undef F2
}

/* which neighbouring macroblocks an intra macroblock may read: bit 0 left,
   1 above, 2 above right, 3 above left */
static int intra_avail(const struct h264_dec *d)
{
    int nb[4], a = 0;
    h264_neighbours(d, nb);
    for (int i = 0; i < 4; i++)
        if (nb[i] >= 0 &&
            !(d->sl.pps->constrained_intra && d->mb[nb[i]].kind == MB_INTER))
            a |= 1 << i;
    return a;
}

/* The edges of the N x N block at (bx, by) samples of the macroblock:
   which there are (bit 0 above, 1 left, 2 the corner, 3 above right), and
   the samples; a row above without its right half repeats its last. */
static int edges(const uint8_t *blk, int stride, int n, int bx, int by,
                 int avail, int right_decoded, uint8_t *top, uint8_t *left)
{
    int up = by > 0 || (avail & 2), lf = bx > 0 || (avail & 1);
    int corner = bx > 0 && by > 0 ? 1
                 : by > 0         ? (avail & 1) != 0
                 : bx > 0         ? (avail & 2) != 0
                                  : (avail & 8) != 0;
    int upr = by > 0        ? right_decoded
              : bx + n < 16 ? (avail & 2) != 0
                            : (avail & 4) != 0;
    memset(top - 1, 128, (size_t)(2 * n + 1));
    memset(left - 1, 128, (size_t)(n + 1));
    if (up) {
        memcpy(top, blk - stride, (size_t)n);
        if (upr)
            memcpy(top + n, blk - stride + n, (size_t)n);
        else
            memset(top + n, top[n - 1], (size_t)n);
    }
    if (lf)
        for (int i = 0; i < n; i++)
            left[i] = blk[i * stride - 1];
    if (corner)
        top[-1] = left[-1] = blk[-stride - 1];
    return (up ? 1 : 0) | (lf ? 2 : 0) | (corner ? 4 : 0) | (upr ? 8 : 0);
}

/* the 8x8's edges smoothed (8.3.2.2.1) */
static void smooth8(uint8_t *top, uint8_t *left, int have)
{
    uint8_t t[17], l[9];
    int up = have & 1, lf = have & 2, corner = have & 4;
    if (up) {
        t[1] = (uint8_t)(corner ? (top[-1] + 2 * top[0] + top[1] + 2) >> 2
                                : (3 * top[0] + top[1] + 2) >> 2);
        for (int x = 1; x < 15; x++)
            t[1 + x] =
                (uint8_t)((top[x - 1] + 2 * top[x] + top[x + 1] + 2) >> 2);
        t[16] = (uint8_t)((top[14] + 3 * top[15] + 2) >> 2);
    }
    if (lf) {
        l[1] = (uint8_t)(corner ? (left[-1] + 2 * left[0] + left[1] + 2) >> 2
                                : (3 * left[0] + left[1] + 2) >> 2);
        for (int y = 1; y < 7; y++)
            l[1 + y] =
                (uint8_t)((left[y - 1] + 2 * left[y] + left[y + 1] + 2) >> 2);
        l[8] = (uint8_t)((left[6] + 3 * left[7] + 2) >> 2);
    }
    if (corner)
        t[0] = (uint8_t)(!up   ? (3 * top[-1] + left[0] + 2) >> 2
                         : !lf ? (3 * top[-1] + top[0] + 2) >> 2
                               : (top[0] + 2 * top[-1] + left[0] + 2) >> 2);
    if (up)
        memcpy(top, t + 1, 16);
    if (lf)
        memcpy(left, l + 1, 8);
    if (corner)
        top[-1] = left[-1] = t[0];
}

static void intra_nxn(struct h264_dec *d, uint8_t *y0, int stride)
{
    const struct h264_syn *s = &d->syn;
    const struct h264_mb *me = &d->mb[d->mb_addr];
    int avail = intra_avail(d), n = s->t8 ? 8 : 4;
    int qp = me->qp;
    for (int k = 0; k < (s->t8 ? 4 : 16); k++) {
        int x = s->t8 ? (k & 1) * 2 : h264_blk_x[k];
        int y = s->t8 ? (k >> 1) * 2 : h264_blk_y[k];
        uint8_t tb[18], lb[10], *top = tb + 1, *left = lb + 1;
        uint8_t *blk = y0 + y * 4 * stride + x * 4;
        /* the block above right, of this macroblock: decoded already? (its
           place in coding order before this one's) */
        int rx = x + 1, ry = y - 1;
        int right = s->t8 ? k == 2
                          : y > 0 && x < 3 &&
                                ((ry >> 1) << 3 | (rx >> 1) << 2 |
                                 (ry & 1) << 1 | (rx & 1)) < k;
        int have = edges(blk, stride, n, x * 4, y * 4, avail, right, top, left);
        if (s->t8)
            smooth8(top, left, have);
        pred_dir(blk, stride, n, me->ipred[y * 4 + x], top, left, have & 3);
        if (!(s->cbp >> (s->t8 ? k : k >> 2) & 1))
            continue;
        if (s->t8) {
            const uint8_t *ws = d->sl.pps->scale8[0];
            int32_t c[64] = {0};
            int m = qp % 6, sh = qp / 6, any = 0;
            for (int i = 0; i < 64; i++) {
                int32_t co = s->luma[64 * k + i];
                if (!co)
                    continue;
                int pos = h264_zigzag8[i];
                c[pos] = scaled((int64_t)co * ws[i] * norm8(m, pos), sh - 6);
                any = 1;
            }
            if (any)
                idct8_add(blk, stride, c);
        } else if (me->nnz[y * 4 + x]) {
            int32_t c[16];
            scale4(d, &s->luma[16 * k], qp, 0, NULL, c);
            idct4_add(blk, stride, c);
        }
    }
}

/* a plane's prediction of side n (16 luma, 8 chroma) by a fitted slope */
static void pred_plane(uint8_t *dst, int stride, int n)
{
    int half = n / 2, h = 0, v = 0;
    for (int i = 0; i < half; i++) {
        h += (i + 1) * (dst[-stride + half + i] - dst[-stride + half - 2 - i]);
        v += (i + 1) *
             (dst[(half + i) * stride - 1] - dst[(half - 2 - i) * stride - 1]);
    }
    int a = 16 * (dst[(n - 1) * stride - 1] + dst[-stride + n - 1]);
    int k = n == 16 ? 5 : 34;
    int b = (k * h + 32) >> 6, c = (k * v + 32) >> 6;
    for (int y = 0; y < n; y++)
        for (int x = 0; x < n; x++)
            dst[y * stride + x] =
                clip8((a + b * (x - half + 1) + c * (y - half + 1) + 16) >> 5);
}

static void intra_16(struct h264_dec *d, uint8_t *y0, int stride)
{
    int avail = intra_avail(d), mode = d->syn.i16_mode;
    int up = avail & 2, lf = avail & 1;
    if (mode == 3 && up && lf && (avail & 8)) {
        pred_plane(y0, stride, 16);
        return;
    }
    int sum = 0;
    for (int i = 0; i < 16; i++)
        sum += (up ? y0[-stride + i] : 0) + (lf ? y0[i * stride - 1] : 0);
    int dc = up && lf ? (sum + 16) >> 5 : up || lf ? (sum + 8) >> 4 : 128;
    uint8_t top[16];
    if (up)
        memcpy(top, y0 - stride, 16);
    for (int y = 0; y < 16; y++) {
        uint8_t l = lf ? y0[y * stride - 1] : 128;
        for (int x = 0; x < 16; x++)
            y0[y * stride + x] = mode == 0 && up   ? top[x]
                                 : mode == 1 && lf ? l
                                                   : (uint8_t)dc;
    }
}

static void intra_chroma(struct h264_dec *d, uint8_t *c0, int stride)
{
    int avail = intra_avail(d), mode = d->syn.chroma_mode;
    int up = avail & 2, lf = avail & 1;
    if (mode == 3 && up && lf && (avail & 8)) {
        pred_plane(c0, stride, 8);
        return;
    }
    uint8_t top[8], left[8];
    for (int i = 0; i < 8; i++) {
        top[i] = up ? c0[-stride + i] : 128;
        left[i] = lf ? c0[i * stride - 1] : 128;
    }
    for (int k = 0; k < 4 && mode == 0; k++) {
        int bx = (k & 1) * 4, by = (k >> 1) * 4, st = 0, sl = 0, dc;
        for (int i = 0; i < 4; i++)
            st += top[bx + i], sl += left[by + i];
        /* the corner blocks read both edges, the other two the one of
           their own side first */
        if (k == 0 || k == 3)
            dc = up && lf ? (st + sl + 4) >> 3
                 : up     ? (st + 2) >> 2
                 : lf     ? (sl + 2) >> 2
                          : 128;
        else if (k == 1)
            dc = up ? (st + 2) >> 2 : lf ? (sl + 2) >> 2 : 128;
        else
            dc = lf ? (sl + 2) >> 2 : up ? (st + 2) >> 2 : 128;
        for (int y = 0; y < 4; y++)
            memset(c0 + (by + y) * stride + bx, dc, 4);
    }
    for (int y = 0; y < 8 && mode != 0; y++)
        for (int x = 0; x < 8; x++)
            c0[y * stride + x] = mode == 1   ? left[y]
                                 : mode == 2 ? top[x]
                                             : 128; /* plane without edges */
}

/* ---- inter prediction ---- */

static inline int tap6(int a, int b, int c, int d, int e, int f)
{
    return a - 5 * b + 20 * c + 20 * d - 5 * e + f;
}

/* a w x h block of luma of a reference picture at quarter-sample (qx, qy)
   into out (w apart), the picture's edges repeated outwards */
static void luma_block(const struct h264_pic *r, int pw, int ph, int qx, int qy,
                       int w, int h, uint8_t *out)
{
    int fx = qx & 3, fy = qy & 3, x0 = (qx >> 2) - 2, y0 = (qy >> 2) - 2;
    uint8_t src[21 * 21];
    for (int j = 0; j < h + 5; j++) {
        int yy = h264_clip(y0 + j, 0, ph - 1);
        const uint8_t *row = r->plane[0] + (size_t)yy * (size_t)r->stride[0];
        for (int i = 0; i < w + 5; i++)
            src[j * 21 + i] = row[h264_clip(x0 + i, 0, pw - 1)];
    }
#define S(i, j) src[((j) + 2) * 21 + (i) + 2]
    /* the half samples between columns, unrounded, for every row read */
    int hb[21 * 16];
    if (fx)
        for (int j = -2; j < h + 3; j++)
            for (int i = 0; i < w; i++)
                hb[(j + 2) * 16 + i] =
                    tap6(S(i - 2, j), S(i - 1, j), S(i, j), S(i + 1, j),
                         S(i + 2, j), S(i + 3, j));
#define HB(i, j) hb[((j) + 2) * 16 + (i)]
    for (int j = 0; j < h; j++)
        for (int i = 0; i < w; i++) {
            int g = S(i, j), v;
            /* b: between columns; hh: between rows (here and one column
               on); jj: the middle */
            int b = fx ? clip8((HB(i, j) + 16) >> 5) : 0;
#define VH(i)                                                                  \
    clip8((tap6(S(i, j - 2), S(i, j - 1), S(i, j), S(i, j + 1), S(i, j + 2),   \
                S(i, j + 3)) +                                                 \
           16) >>                                                              \
          5)
#define MID                                                                    \
    clip8((tap6(HB(i, j - 2), HB(i, j - 1), HB(i, j), HB(i, j + 1),            \
                HB(i, j + 2), HB(i, j + 3)) +                                  \
           512) >>                                                             \
          10)
            switch (fy * 4 + fx) {
            case 0:
                v = g;
                break;
            case 1:
                v = (g + b + 1) >> 1;
                break;
            case 2:
                v = b;
                break;
            case 3:
                v = (S(i + 1, j) + b + 1) >> 1;
                break;
            case 4:
                v = (g + VH(i) + 1) >> 1;
                break;
            case 8:
                v = VH(i);
                break;
            case 12:
                v = (S(i, j + 1) + VH(i) + 1) >> 1;
                break;
            case 5:
                v = (b + VH(i) + 1) >> 1;
                break;
            case 6:
                v = (b + MID + 1) >> 1;
                break;
            case 7:
                v = (b + VH(i + 1) + 1) >> 1;
                break;
            case 9:
                v = (VH(i) + MID + 1) >> 1;
                break;
            case 10:
                v = MID;
                break;
            case 11:
                v = (VH(i + 1) + MID + 1) >> 1;
                break;
            case 13:
                v = (VH(i) + clip8((HB(i, j + 1) + 16) >> 5) + 1) >> 1;
                break;
            case 14:
                v = (MID + clip8((HB(i, j + 1) + 16) >> 5) + 1) >> 1;
                break;
            default:
                v = (VH(i + 1) + clip8((HB(i, j + 1) + 16) >> 5) + 1) >> 1;
                break;
            }
            out[j * w + i] = (uint8_t)v;
        }
#undef S
#undef HB
#undef VH
#undef MID
}

/* a w x h block of a chroma plane at eighth-sample (ex, ey) */
static void chroma_block(const struct h264_pic *r, int plane, int pw, int ph,
                         int ex, int ey, int w, int h, uint8_t *out)
{
    int fx = ex & 7, fy = ey & 7, x0 = ex >> 3, y0 = ey >> 3;
    const uint8_t *p = r->plane[plane];
    int st = r->stride[plane];
    for (int j = 0; j < h; j++) {
        int ya = h264_clip(y0 + j, 0, ph - 1),
            yb = h264_clip(y0 + j + 1, 0, ph - 1);
        for (int i = 0; i < w; i++) {
            int xa = h264_clip(x0 + i, 0, pw - 1);
            int xb = h264_clip(x0 + i + 1, 0, pw - 1);
            out[j * w + i] = (uint8_t)(((8 - fx) * (8 - fy) * p[ya * st + xa] +
                                        fx * (8 - fy) * p[ya * st + xb] +
                                        (8 - fx) * fy * p[yb * st + xa] +
                                        fx * fy * p[yb * st + xb] + 32) >>
                                       6);
        }
    }
}

/* One or two predictions of n samples made the block's: alone, averaged,
   or weighted. w and o: the two weights and offsets, logwd the weights'
   scale; explicit: 0 none (the default), 1 from the header or implied. */
static void combine(uint8_t *dst, int stride, int w, int h, const uint8_t *p0,
                    const uint8_t *p1, int weighted, const int wt[2],
                    const int off[2], int logwd)
{
    for (int j = 0; j < h; j++)
        for (int i = 0; i < w; i++) {
            int a = p0 ? p0[j * w + i] : 0, b = p1 ? p1[j * w + i] : 0, v;
            if (p0 && p1)
                v = weighted ? ((a * wt[0] + b * wt[1] + (1 << logwd)) >>
                                (logwd + 1)) +
                                   ((off[0] + off[1] + 1) >> 1)
                             : (a + b + 1) >> 1;
            else {
                int k = p0 ? 0 : 1, s = p0 ? a : b;
                v = !weighted ? s
                    : logwd >= 1
                        ? ((s * wt[k] + (1 << (logwd - 1))) >> logwd) + off[k]
                        : s * wt[k] + off[k];
            }
            dst[j * stride + i] = clip8(v);
        }
}

/* the inter prediction of the 4x4 blocks x .. x+w, y .. y+h, whose
   motion is the same */
static void inter_part(struct h264_dec *d, int x, int y, int w, int h)
{
    const struct h264_slice *s = &d->sl;
    struct h264_pic *cur = d->cur;
    size_t at = (size_t)d->mb_addr * 16 + (size_t)(y * 4 + x);
    int pw = d->mb_w * 16, ph = d->mb_h * 16;
    int px = d->mb_x * 16 + x * 4, py = d->mb_y * 16 + y * 4;
    uint8_t lum[2][256], chr[2][2][64];
    int ref[2], used[2];
    for (int l = 0; l < 2; l++) {
        ref[l] = cur->refi[l][at];
        used[l] = ref[l] >= 0;
        if (!used[l])
            continue;
        const struct h264_pic *r = s->ref[l][ref[l]];
        int mx = cur->mv[l][at][0], my = cur->mv[l][at][1];
        luma_block(r, pw, ph, px * 4 + mx, py * 4 + my, w * 4, h * 4, lum[l]);
        for (int c = 0; c < 2; c++)
            chroma_block(r, 1 + c, pw / 2, ph / 2, px * 4 + mx, py * 4 + my,
                         w * 2, h * 2, chr[l][c]);
    }
    /* the weights: the header's (P slices, and B slices that say so), a
       pair's implied by the pictures' distances, or none */
    int mode = s->type == 0 ? s->pps->weighted_pred : s->pps->weighted_bipred;
    int both = used[0] && used[1];
    for (int c = 0; c < 3; c++) {
        int wt[2] = {32, 32}, off[2] = {0, 0}, logwd = 5, weighted = 0;
        if (mode == 1) {
            weighted = 1;
            logwd = c ? s->chroma_log2 : s->luma_log2;
            for (int l = 0; l < 2; l++)
                if (used[l]) {
                    wt[l] = c ? s->wc[l][ref[l]][c - 1] : s->wl[l][ref[l]];
                    off[l] = c ? s->oc[l][ref[l]][c - 1] : s->ol[l][ref[l]];
                }
        } else if (mode == 2 && both) {
            weighted = 1;
            wt[1] = s->implicit[ref[0]][ref[1]];
            wt[0] = 64 - wt[1];
        }
        int sh = c ? 1 : 0, st = cur->stride[c];
        uint8_t *dst = cur->plane[c] + (size_t)(py >> sh) * (size_t)st +
                       (size_t)(px >> sh);
        combine(dst, st, (w * 4) >> sh, (h * 4) >> sh,
                used[0] ? (c ? chr[0][c - 1] : lum[0]) : NULL,
                used[1] ? (c ? chr[1][c - 1] : lum[1]) : NULL, weighted, wt,
                off, logwd);
    }
}

/* the macroblock's inter prediction: runs of 4x4 blocks of one motion,
   as large as the shapes go (a whole macroblock, 8x8, or 4x4) */
static void inter_mb(struct h264_dec *d)
{
    const struct h264_pic *p = d->cur;
    size_t base = (size_t)d->mb_addr * 16;
    int same16 = 1, same8[4] = {1, 1, 1, 1};
    for (int k = 1; k < 16; k++)
        for (int l = 0; l < 2; l++) {
            int q = (k >> 3) * 2 + ((k & 3) >> 1),
                o = (q >> 1) * 8 + (q & 1) * 2;
            int d16 = p->refi[l][base + k] != p->refi[l][base] ||
                      p->mv[l][base + k][0] != p->mv[l][base][0] ||
                      p->mv[l][base + k][1] != p->mv[l][base][1];
            int d8 = p->refi[l][base + k] != p->refi[l][base + o] ||
                     p->mv[l][base + k][0] != p->mv[l][base + o][0] ||
                     p->mv[l][base + k][1] != p->mv[l][base + o][1];
            same16 &= !d16;
            same8[q] &= !d8;
        }
    if (same16) {
        inter_part(d, 0, 0, 4, 4);
        return;
    }
    for (int q = 0; q < 4; q++) {
        int x = (q & 1) * 2, y = (q >> 1) * 2;
        if (same8[q]) {
            inter_part(d, x, y, 2, 2);
            continue;
        }
        for (int k = 0; k < 4; k++)
            inter_part(d, x + (k & 1), y + (k >> 1), 1, 1);
    }
}

void h264_reconstruct(struct h264_dec *d)
{
    const struct h264_syn *s = &d->syn;
    struct h264_pic *p = d->cur;
    uint8_t *y0 = p->plane[0] + (size_t)d->mb_y * 16 * (size_t)p->stride[0] +
                  (size_t)d->mb_x * 16;
    uint8_t *c0[2];
    for (int c = 0; c < 2; c++)
        c0[c] = p->plane[1 + c] +
                (size_t)d->mb_y * 8 * (size_t)p->stride[1 + c] +
                (size_t)d->mb_x * 8;
    if (s->kind == MB_IPCM) {
        for (int j = 0; j < 16; j++)
            memcpy(y0 + j * p->stride[0], s->pcm + 16 * j, 16);
        for (int c = 0; c < 2; c++)
            for (int j = 0; j < 8; j++)
                memcpy(c0[c] + j * p->stride[1 + c],
                       s->pcm + 256 + 64 * c + 8 * j, 8);
        return;
    }
    if (s->kind == MB_INTER) {
        inter_mb(d);
        add_luma(d, y0, p->stride[0]);
    } else if (s->kind == MB_I16) {
        intra_16(d, y0, p->stride[0]);
        add_luma16(d, y0, p->stride[0]);
    } else {
        intra_nxn(d, y0, p->stride[0]);
    }
    for (int c = 0; c < 2; c++) {
        if (s->kind != MB_INTER)
            intra_chroma(d, c0[c], p->stride[1 + c]);
        add_chroma(d, c0[c], p->stride[1 + c], c);
    }
}
