/* SPDX-License-Identifier: GPL-3.0-or-later
   Copyright (C) 2026 Maurizio Cammalleri */
/*
 * vp9_recon.c - a VP9 block's samples (vp9.h): intra prediction from the
 * row above and the column to the left (8.5.1), inter prediction from one
 * or two reference frames, which may be of another size (8.5.2), and the
 * residual - the tokens dequantized (8.6) and taken through the inverse
 * transforms as the Specification builds them, of butterflies (8.7). As
 * the Specification writes them: simple before fast.
 */
#include "vp9.h"

#include <string.h>

#include "vp9_tables.h"

static inline int clip1(const struct vp9_dec *d, int v)
{
    return vp9_clip(v, 0, (1 << d->bit_depth) - 1);
}

/* ---- intra prediction (8.5.1) ---- */

void vp9_predict_intra(struct vp9_dec *d, int plane, int x, int y,
                       int have_left, int have_above, int not_on_right,
                       int tx_sz, int block_idx)
{
    int mode = plane > 0                 ? d->uv_mode
               : d->mi_size >= BLOCK_8X8 ? d->y_mode
                                         : d->sub_modes[block_idx];
    int log2 = tx_sz + 2, size = 1 << log2;
    int max_x = (d->mi_cols * 8) - 1, max_y = (d->mi_rows * 8) - 1;
    if (plane > 0) {
        max_x = ((d->mi_cols * 8) >> d->subsampling_x) - 1;
        max_y = ((d->mi_rows * 8) >> d->subsampling_y) - 1;
    }
    uint16_t *cur = d->cur->plane[plane];
    ptrdiff_t st = d->cur->stride[plane];
    int base = 1 << (d->bit_depth - 1);
    int above_buf[65] = {0}, *above = above_buf + 1, left[32] = {0};
    int pred[32][32];
#define CUR(yy, xx) cur[(ptrdiff_t)(yy) * st + (xx)]
    for (int i = 0; i < size; i++)
        above[i] =
            have_above ? CUR(y - 1, x + i < max_x ? x + i : max_x) : base - 1;
    for (int i = size; i < 2 * size; i++)
        above[i] = have_above && not_on_right && tx_sz == 0
                       ? CUR(y - 1, x + i < max_x ? x + i : max_x)
                       : above[size - 1];
    above[-1] = have_above && have_left
                    ? CUR(y - 1, x - 1 < max_x ? x - 1 : max_x)
                : have_above ? base + 1
                             : base - 1;
    for (int i = 0; i < size; i++)
        left[i] =
            have_left ? CUR(y + i < max_y ? y + i : max_y, x - 1) : base + 1;
#define R2(v, n) vp9_round2((v), (n))
    switch (mode) {
    case V_PRED:
        for (int i = 0; i < size; i++)
            for (int j = 0; j < size; j++)
                pred[i][j] = above[j];
        break;
    case H_PRED:
        for (int i = 0; i < size; i++)
            for (int j = 0; j < size; j++)
                pred[i][j] = left[i];
        break;
    case D207_PRED:
        for (int j = 0; j < size; j++)
            pred[size - 1][j] = left[size - 1];
        for (int i = 0; i < size - 1; i++)
            pred[i][0] = R2(left[i] + left[i + 1], 1);
        for (int i = 0; i < size - 2; i++)
            pred[i][1] = R2(left[i] + 2 * left[i + 1] + left[i + 2], 2);
        pred[size - 2][1] = R2(left[size - 2] + 3 * left[size - 1], 2);
        for (int j = 2; j < size; j++)
            for (int i = size - 2; i >= 0; i--)
                pred[i][j] = pred[i + 1][j - 2];
        break;
    case D45_PRED:
        for (int i = 0; i < size; i++)
            for (int j = 0; j < size; j++)
                pred[i][j] = i + j + 2 < size * 2
                                 ? R2(above[i + j] + above[i + j + 1] * 2 +
                                          above[i + j + 2],
                                      2)
                                 : above[2 * size - 1];
        break;
    case D63_PRED:
        for (int i = 0; i < size; i++)
            for (int j = 0; j < size; j++) {
                int i2 = i / 2;
                pred[i][j] = i & 1 ? R2(above[i2 + j] + above[i2 + j + 1] * 2 +
                                            above[i2 + j + 2],
                                        2)
                                   : R2(above[i2 + j] + above[i2 + j + 1], 1);
            }
        break;
    case D117_PRED:
        for (int j = 0; j < size; j++)
            pred[0][j] = R2(above[j - 1] + above[j], 1);
        pred[1][0] = R2(left[0] + 2 * above[-1] + above[0], 2);
        for (int j = 1; j < size; j++)
            pred[1][j] = R2(above[j - 2] + 2 * above[j - 1] + above[j], 2);
        pred[2][0] = R2(above[-1] + 2 * left[0] + left[1], 2);
        for (int i = 3; i < size; i++)
            pred[i][0] = R2(left[i - 3] + 2 * left[i - 2] + left[i - 1], 2);
        for (int i = 2; i < size; i++)
            for (int j = 1; j < size; j++)
                pred[i][j] = pred[i - 2][j - 1];
        break;
    case D135_PRED:
        pred[0][0] = R2(left[0] + 2 * above[-1] + above[0], 2);
        for (int j = 1; j < size; j++)
            pred[0][j] = R2(above[j - 2] + 2 * above[j - 1] + above[j], 2);
        pred[1][0] = R2(above[-1] + 2 * left[0] + left[1], 2);
        for (int i = 2; i < size; i++)
            pred[i][0] = R2(left[i - 2] + 2 * left[i - 1] + left[i], 2);
        for (int i = 1; i < size; i++)
            for (int j = 1; j < size; j++)
                pred[i][j] = pred[i - 1][j - 1];
        break;
    case D153_PRED:
        pred[0][0] = R2(left[0] + above[-1], 1);
        for (int i = 1; i < size; i++)
            pred[i][0] = R2(left[i - 1] + left[i], 1);
        pred[0][1] = R2(left[0] + 2 * above[-1] + above[0], 2);
        pred[1][1] = R2(above[-1] + 2 * left[0] + left[1], 2);
        for (int i = 2; i < size; i++)
            pred[i][1] = R2(left[i - 2] + 2 * left[i - 1] + left[i], 2);
        for (int j = 2; j < size; j++)
            pred[0][j] = R2(above[j - 3] + 2 * above[j - 2] + above[j - 1], 2);
        for (int i = 1; i < size; i++)
            for (int j = 2; j < size; j++)
                pred[i][j] = pred[i - 1][j - 2];
        break;
    case TM_PRED:
        for (int i = 0; i < size; i++)
            for (int j = 0; j < size; j++)
                pred[i][j] = clip1(d, above[j] + left[i] - above[-1]);
        break;
    default: { /* DC_PRED */
        int sum = 0, avg;
        if (have_left && have_above) {
            for (int k = 0; k < size; k++)
                sum += left[k] + above[k];
            avg = (sum + size) >> (log2 + 1);
        } else if (have_left || have_above) {
            for (int k = 0; k < size; k++)
                sum += have_left ? left[k] : above[k];
            avg = (sum + (1 << (log2 - 1))) >> log2;
        } else {
            avg = base;
        }
        for (int i = 0; i < size; i++)
            for (int j = 0; j < size; j++)
                pred[i][j] = avg;
    }
    }
#undef R2
    for (int i = 0; i < size; i++)
        for (int j = 0; j < size; j++)
            CUR(y + i, x + j) = (uint16_t)pred[i][j];
#undef CUR
}

/* ---- inter prediction (8.5.2) ---- */

/* 8.5.2.1: the vector of the block, a chroma block's averaged from the
   luma blocks it covers */
static void select_mv(const struct vp9_dec *d, int plane, int list,
                      int block_idx, int mv[2])
{
    const int16_t(*b)[2] = d->block_mvs[list];
    if (plane == 0 || d->mi_size >= BLOCK_8X8) {
        mv[0] = b[block_idx][0];
        mv[1] = b[block_idx][1];
        return;
    }
    /* 4:2:0, the only chroma format read: all four */
    for (int c = 0; c < 2; c++) {
        int v = b[0][c] + b[1][c] + b[2][c] + b[3][c];
        mv[c] = (v < 0 ? v - 2 : v + 2) / 4;
    }
}

/* 8.5.2.2 */
static void clamp_mv(const struct vp9_dec *d, int plane, const int mv[2],
                     int out[2])
{
    int sx = plane ? d->subsampling_x : 0, sy = plane ? d->subsampling_y : 0;
    int bh = num_8x8_blocks_high_lookup[d->mi_size];
    int bw = num_8x8_blocks_wide_lookup[d->mi_size];
    int to_top = -((d->mi_row * MI_SIZE) * 16) >> sy;
    int to_bottom = (((d->mi_rows - bh - d->mi_row) * MI_SIZE) * 16) >> sy;
    int to_left = -((d->mi_col * MI_SIZE) * 16) >> sx;
    int to_right = (((d->mi_cols - bw - d->mi_col) * MI_SIZE) * 16) >> sx;
    int spel_left = (INTERP_EXTEND + ((bw * MI_SIZE) >> sx)) << SUBPEL_BITS;
    int spel_right = spel_left - SUBPEL_SHIFTS;
    int spel_top = (INTERP_EXTEND + ((bh * MI_SIZE) >> sy)) << SUBPEL_BITS;
    int spel_bottom = spel_top - SUBPEL_SHIFTS;
    out[0] =
        vp9_clip((2 * mv[0]) >> sy, to_top - spel_top, to_bottom + spel_bottom);
    out[1] =
        vp9_clip((2 * mv[1]) >> sx, to_left - spel_left, to_right + spel_right);
}

/* 8.5.2.3 and 8.5.2.4: the block of one reference into pred (w x h) */
static void block_inter(struct vp9_dec *d, int plane, int list, int x, int y,
                        const int cmv[2], int w, int h, uint16_t *pred)
{
    const struct vp9_buf *ref =
        d->slot[d->ref_frame_idx[d->ref_frame[list] - LAST_FRAME]];
    if (2 * d->frame_width < ref->width || 2 * d->frame_height < ref->height ||
        d->frame_width > 16 * ref->width ||
        d->frame_height > 16 * ref->height) {
        /* not a size to scale from: grey, and the frame is refused */
        d->bad_ref = 1;
        for (int i = 0; i < w * h; i++)
            pred[i] = (uint16_t)(1 << (d->bit_depth - 1));
        return;
    }
    int sub_x = plane ? d->subsampling_x : 0,
        sub_y = plane ? d->subsampling_y : 0;
    int64_t x_scale = ((int64_t)ref->width << REF_SCALE_SHIFT) / d->frame_width;
    int64_t y_scale =
        ((int64_t)ref->height << REF_SCALE_SHIFT) / d->frame_height;
    int64_t base_x = (x * x_scale) >> REF_SCALE_SHIFT;
    int64_t base_y = (y * y_scale) >> REF_SCALE_SHIFT;
    int luma_x = plane ? x << sub_x : x, luma_y = plane ? y << sub_y : y;
    int frac_x =
        (int)((16 * luma_x * x_scale) >> REF_SCALE_SHIFT) & SUBPEL_MASK;
    int frac_y =
        (int)((16 * luma_y * y_scale) >> REF_SCALE_SHIFT) & SUBPEL_MASK;
    int dx = (int)((cmv[1] * x_scale) >> REF_SCALE_SHIFT) + frac_x;
    int dy = (int)((cmv[0] * y_scale) >> REF_SCALE_SHIFT) + frac_y;
    int step_x = (int)((16 * x_scale) >> REF_SCALE_SHIFT);
    int step_y = (int)((16 * y_scale) >> REF_SCALE_SHIFT);
    int start_x = (int)(base_x << SUBPEL_BITS) + dx;
    int start_y = (int)(base_y << SUBPEL_BITS) + dy;
    int last_x = ((ref->width + sub_x) >> sub_x) - 1;
    int last_y = ((ref->height + sub_y) >> sub_y) - 1;
    int max = (1 << d->bit_depth) - 1;
    const uint16_t *rp = ref->plane[plane];
    ptrdiff_t st = ref->stride[plane];
    const int16_t(*filter)[8] = subpel_filters[d->interp_filter];
    if (step_x == 16 && step_y == 16) {
        /* a reference of the frame's own size, the common case: one
           fraction for the whole block each way, the rows and columns it
           needs taken once - from the reference where they lie inside it,
           else with its border repeated - and a filter of fraction 0
           copies (its one tap is 128) */
        int x0 = (start_x >> 4) - 3, y0 = (start_y >> 4) - 3;
        int fx = start_x & 15, fy = start_y & 15, sw = w + 7, sh = h + 7;
        uint16_t edge[(64 + 7) * (64 + 7)], mid[(64 + 7) * 64];
        const uint16_t *src = rp + (ptrdiff_t)y0 * st + x0;
        ptrdiff_t ss = st;
        if (x0 < 0 || y0 < 0 || x0 + sw - 1 > last_x || y0 + sh - 1 > last_y) {
            for (int r = 0; r < sh; r++) {
                const uint16_t *row =
                    rp + (ptrdiff_t)vp9_clip(y0 + r, 0, last_y) * st;
                for (int c = 0; c < sw; c++)
                    edge[r * sw + c] = row[vp9_clip(x0 + c, 0, last_x)];
            }
            src = edge;
            ss = sw;
        }
        const int16_t *f = filter[fx];
        for (int r = 0; r < sh; r++, src += ss) {
            uint16_t *m = mid + r * w;
            if (!fx) {
                memcpy(m, src + 3, (size_t)w * sizeof *m);
                continue;
            }
            for (int c = 0; c < w; c++) {
                int s = 0;
                for (int t = 0; t < 8; t++)
                    s += f[t] * src[c + t];
                m[c] = (uint16_t)vp9_clip(vp9_round2(s, 7), 0, max);
            }
        }
        f = filter[fy];
        for (int r = 0; r < h; r++) {
            const uint16_t *m = mid + r * w;
            if (!fy) {
                memcpy(pred + r * w, m + 3 * w, (size_t)w * sizeof *m);
                continue;
            }
            for (int c = 0; c < w; c++) {
                int s = 0;
                for (int t = 0; t < 8; t++)
                    s += f[t] * m[c + t * w];
                pred[r * w + c] = (uint16_t)vp9_clip(vp9_round2(s, 7), 0, max);
            }
        }
        return;
    }
    /* scaled: every sample has its own place and fraction (8.5.2.4) */
    int ih = (((h - 1) * step_y + 15) >> 4) + 8;
    uint16_t mid[(((64 - 1) * 80 + 15) >> 4) + 8][64];
    for (int r = 0; r < ih; r++) {
        const uint16_t *row =
            rp + (ptrdiff_t)vp9_clip((start_y >> 4) + r - 3, 0, last_y) * st;
        for (int c = 0; c < w; c++) {
            int p = start_x + step_x * c, s = 0;
            const int16_t *f = filter[p & 15];
            for (int t = 0; t < 8; t++)
                s += f[t] * row[vp9_clip((p >> 4) + t - 3, 0, last_x)];
            mid[r][c] = (uint16_t)vp9_clip(vp9_round2(s, 7), 0, max);
        }
    }
    for (int r = 0; r < h; r++)
        for (int c = 0; c < w; c++) {
            int p = (start_y & 15) + step_y * r, s = 0;
            const int16_t *f = filter[p & 15];
            for (int t = 0; t < 8; t++)
                s += f[t] * mid[(p >> 4) + t][c];
            pred[r * w + c] = (uint16_t)vp9_clip(vp9_round2(s, 7), 0, max);
        }
}

void vp9_predict_inter(struct vp9_dec *d, int plane, int x, int y, int w, int h,
                       int block_idx)
{
    int is_compound = d->ref_frame[1] > INTRA_FRAME;
    uint16_t preds[2][64 * 64];
    for (int list = 0; list < 1 + is_compound; list++) {
        int mv[2], cmv[2];
        select_mv(d, plane, list, block_idx, mv);
        clamp_mv(d, plane, mv, cmv);
        block_inter(d, plane, list, x, y, cmv, w, h, preds[list]);
    }
    uint16_t *cur =
        d->cur->plane[plane] + (ptrdiff_t)y * d->cur->stride[plane] + x;
    for (int i = 0; i < h; i++, cur += d->cur->stride[plane])
        for (int j = 0; j < w; j++)
            cur[j] = is_compound
                         ? (uint16_t)vp9_round2(
                               preds[0][i * w + j] + preds[1][i * w + j], 1)
                         : preds[0][i * w + j];
}

/* ---- the inverse transforms (8.7) ---- */

static int cos64(int angle)
{
    int a = angle & 127;
    if (a <= 32)
        return cos64_lookup[a];
    if (a <= 64)
        return -cos64_lookup[64 - a];
    if (a <= 96)
        return -cos64_lookup[a - 64];
    return cos64_lookup[128 - a];
}

static int sin64(int angle)
{
    return cos64(angle - 32);
}

static void bfly(int32_t *T, int a, int b, int angle, int flip)
{
    int64_t x = (int64_t)T[a] * cos64(angle) - (int64_t)T[b] * sin64(angle);
    int64_t y = (int64_t)T[a] * sin64(angle) + (int64_t)T[b] * cos64(angle);
    T[a] = vp9_round2(x, 14);
    T[b] = vp9_round2(y, 14);
    if (flip) {
        int32_t t = T[a];
        T[a] = T[b];
        T[b] = t;
    }
}

static void hada(int32_t *T, int a, int b, int flip)
{
    if (flip) {
        int t = a;
        a = b;
        b = t;
    }
    /* in 64 bits: a broken stream's sums may not fit 32 */
    int64_t x = T[a], y = T[b];
    T[a] = (int32_t)(x + y);
    T[b] = (int32_t)(x - y);
}

/* 8.7.1.2 and 8.7.1.3: the permutation, then the butterflies of the size
   in the Specification's order, unrolled in vp9_tables.h */
static void idct_whole(int32_t *T, int n)
{
    static const struct vp9_idct_op *const OPS[6] = {
        NULL,           NULL,           vp9_idct_ops_2,
        vp9_idct_ops_3, vp9_idct_ops_4, vp9_idct_ops_5};
    static const uint8_t *const PERM[6] = {
        NULL,           NULL, vp9_idct_perm_2, vp9_idct_perm_3, vp9_idct_perm_4,
        vp9_idct_perm_5};
    static const uint8_t COUNT[6] = {
        0,
        0,
        sizeof vp9_idct_ops_2 / sizeof vp9_idct_ops_2[0],
        sizeof vp9_idct_ops_3 / sizeof vp9_idct_ops_3[0],
        sizeof vp9_idct_ops_4 / sizeof vp9_idct_ops_4[0],
        sizeof vp9_idct_ops_5 / sizeof vp9_idct_ops_5[0]};
    int32_t copy[32];
    memcpy(copy, T, sizeof(int32_t) << n);
    for (int i = 0; i < 1 << n; i++)
        T[i] = copy[PERM[n][i]];
    const struct vp9_idct_op *op = OPS[n];
    for (int i = 0; i < COUNT[n]; i++, op++) {
        int64_t a = T[op->a], b = T[op->b];
        if (op->kind == 2) {
            T[op->a] = (int32_t)(a + b);
            T[op->b] = (int32_t)(a - b);
            continue;
        }
        int32_t x = vp9_round2(a * op->c - b * op->s, 14);
        int32_t y = vp9_round2(a * op->s + b * op->c, 14);
        T[op->a] = op->kind ? y : x;
        T[op->b] = op->kind ? x : y;
    }
}

static void iadst4(int32_t *T)
{
    enum {
        SINPI_1_9 = 5283,
        SINPI_2_9 = 9929,
        SINPI_3_9 = 13377,
        SINPI_4_9 = 15212
    };
    int64_t s0 = (int64_t)SINPI_1_9 * T[0], s1 = (int64_t)SINPI_2_9 * T[0];
    int64_t s2 = (int64_t)SINPI_3_9 * T[1], s3 = (int64_t)SINPI_4_9 * T[2];
    int64_t s4 = (int64_t)SINPI_1_9 * T[2], s5 = (int64_t)SINPI_2_9 * T[3];
    int64_t s6 = (int64_t)SINPI_4_9 * T[3];
    int64_t v = (int64_t)T[0] - T[2] + T[3], s7 = SINPI_3_9 * v;
    int64_t x0 = s0 + s3 + s5, x1 = s1 - s4 - s6, x2 = s7, x3 = s2;
    T[0] = vp9_round2(x0 + x3, 14);
    T[1] = vp9_round2(x1 + x3, 14);
    T[2] = vp9_round2(x2, 14);
    T[3] = vp9_round2(x0 + x1 - x3, 14);
}

static void sbfly(const int32_t *T, int64_t *S, int a, int b, int angle,
                  int flip)
{
    int64_t sa = (int64_t)T[a] * cos64(angle) - (int64_t)T[b] * sin64(angle);
    int64_t sb = (int64_t)T[a] * sin64(angle) + (int64_t)T[b] * cos64(angle);
    S[a] = flip ? sb : sa;
    S[b] = flip ? sa : sb;
}

static void shada(int32_t *T, const int64_t *S, int a, int b)
{
    T[a] = vp9_round2(S[a] + S[b], 14);
    T[b] = vp9_round2(S[a] - S[b], 14);
}

/* 8.7.1.4, 8.7.1.5 */
static void adst_in(int32_t *T, int n)
{
    int32_t copy[16];
    int n0 = 1 << n, n1 = n0 >> 1;
    memcpy(copy, T, sizeof(int32_t) << n);
    for (int i = 0; i < n1; i++) {
        T[2 * i] = copy[n0 - 1 - 2 * i];
        T[2 * i + 1] = copy[2 * i];
    }
}

static void adst_out(int32_t *T, int n)
{
    int32_t copy[16];
    memcpy(copy, T, sizeof(int32_t) << n);
    if (n == 4) {
        for (int a = 0; a < 2; a++)
            for (int b = 0; b < 2; b++)
                for (int c = 0; c < 2; c++)
                    for (int e = 0; e < 2; e++)
                        T[8 * a + 4 * b + 2 * c + e] =
                            copy[8 * (e ^ c) + 4 * (c ^ b) + 2 * (b ^ a) + a];
    } else {
        for (int a = 0; a < 2; a++)
            for (int b = 0; b < 2; b++)
                for (int c = 0; c < 2; c++)
                    T[4 * a + 2 * b + c] = copy[4 * (c ^ b) + 2 * (b ^ a) + a];
    }
}

static void iadst8(int32_t *T)
{
    int64_t S[8];
    adst_in(T, 3);
    for (int i = 0; i < 4; i++)
        sbfly(T, S, 2 * i, 1 + 2 * i, 30 - 8 * i, 1);
    for (int i = 0; i < 4; i++)
        shada(T, S, i, 4 + i);
    for (int i = 0; i < 2; i++)
        sbfly(T, S, 4 + 3 * i, 5 + i, 24 - 16 * i, 1);
    for (int i = 0; i < 2; i++)
        shada(T, S, 4 + i, 6 + i);
    for (int i = 0; i < 2; i++)
        hada(T, i, 2 + i, 0);
    for (int i = 0; i < 2; i++)
        bfly(T, 2 + 4 * i, 3 + 4 * i, 16, 1);
    adst_out(T, 3);
    for (int i = 0; i < 4; i++)
        T[1 + 2 * i] = -T[1 + 2 * i];
}

static void iadst16(int32_t *T)
{
    int64_t S[16];
    adst_in(T, 4);
    for (int i = 0; i < 8; i++)
        sbfly(T, S, 2 * i, 1 + 2 * i, 31 - 4 * i, 1);
    for (int i = 0; i < 8; i++)
        shada(T, S, i, 8 + i);
    for (int i = 0; i < 4; i++)
        sbfly(T, S, 8 + 2 * i, 9 + 2 * i, 28 - 16 * i, 1);
    for (int i = 0; i < 4; i++)
        shada(T, S, 8 + i, 12 + i);
    for (int i = 0; i < 4; i++)
        hada(T, i, 4 + i, 0);
    for (int i = 0; i < 2; i++)
        for (int j = 0; j < 2; j++)
            sbfly(T, S, 4 + 8 * i + 3 * j, 5 + 8 * i + j, 24 - 16 * j, 1);
    for (int i = 0; i < 2; i++)
        for (int j = 0; j < 2; j++)
            shada(T, S, 4 + 8 * j + i, 6 + 8 * j + i);
    for (int i = 0; i < 2; i++)
        for (int j = 0; j < 2; j++)
            hada(T, 8 * j + i, 2 + 8 * j + i, 0);
    for (int i = 0; i < 2; i++)
        for (int j = 0; j < 2; j++)
            bfly(T, 2 + 4 * j + 8 * i, 3 + 4 * j + 8 * i, 48 + 64 * (i ^ j), 0);
    adst_out(T, 4);
    for (int i = 0; i < 2; i++)
        for (int j = 0; j < 2; j++)
            T[1 + 12 * j + 2 * i] = -T[1 + 12 * j + 2 * i];
}

static void iwht(int32_t *T, int shift)
{
    int64_t a = T[0] >> shift, c = T[1] >> shift, e = T[2] >> shift;
    int64_t b = T[3] >> shift, f;
    a += c;
    e -= b;
    f = (a - e) >> 1;
    b = f - b;
    c = f - c;
    a -= b;
    e += c;
    T[0] = (int32_t)a;
    T[1] = (int32_t)b;
    T[2] = (int32_t)c;
    T[3] = (int32_t)e;
}

/* one dimension: the cosine transform, or the sine one */
static void inverse_1d(int32_t *T, int n, int adst)
{
    if (!adst)
        idct_whole(T, n);
    else if (n == 2)
        iadst4(T);
    else if (n == 3)
        iadst8(T);
    else
        iadst16(T);
}

/* 8.6.2, 8.7.2 */
void vp9_reconstruct(struct vp9_dec *d, int plane, int x, int y, int tx_sz)
{
    int n = 2 + tx_sz, n0 = 1 << n, denom = tx_sz == TX_32X32 ? 2 : 1;
    /* get_qindex, get_dc_quant, get_ac_quant (8.6.1) */
    int qindex = d->base_q_idx;
    if (vp9_seg_feature_active(d, SEG_LVL_ALT_Q)) {
        int data = d->feature_data[d->segment_id][SEG_LVL_ALT_Q];
        if (!d->segmentation_abs_or_delta_update)
            data += d->base_q_idx;
        qindex = vp9_clip(data, 0, 255);
    }
    int bd = (d->bit_depth - 8) >> 1;
    int dc = dc_qlookup[bd][vp9_clip(
        qindex + (plane ? d->delta_q_uv_dc : d->delta_q_y_dc), 0, 255)];
    int ac = ac_qlookup[bd][vp9_clip(qindex + (plane ? d->delta_q_uv_ac : 0), 0,
                                     255)];
    uint16_t *cur = d->cur->plane[plane];
    ptrdiff_t st = d->cur->stride[plane];
    int round = n + 2 < 6 ? n + 2 : 6;
    if (d->eob == 1 && d->tx_type == DCT_DCT && !d->lossless) {
        /* the DC alone: every sample of the block gets the same - what
           the butterflies give a row, then a column, of one number
           (cos64(16) twice) */
        int64_t v = ((int64_t)d->tokens[0] * dc) / denom;
        v = vp9_round2((int32_t)v * (int64_t)cos64_lookup[16], 14);
        v = vp9_round2(v * cos64_lookup[16], 14);
        int r = vp9_round2(v, round);
        for (int i = 0; i < n0; i++) {
            uint16_t *px = &cur[(ptrdiff_t)(y + i) * st + x];
            for (int j = 0; j < n0; j++)
                px[j] = (uint16_t)clip1(d, px[j] + r);
        }
        return;
    }
    static int32_t zero_row[32];
    int32_t dq[32][32], T[32];
    int row_adst = d->tx_type == DCT_ADST || d->tx_type == ADST_ADST;
    int col_adst = d->tx_type == ADST_DCT || d->tx_type == ADST_ADST;
    for (int i = 0; i < n0; i++) {
        for (int j = 0; j < n0; j++)
            T[j] =
                (int32_t)(((int64_t)d->tokens[i * n0 + j] * (i + j ? ac : dc)) /
                          denom);
        if (memcmp(T, zero_row, sizeof(int32_t) * (size_t)n0)) {
            if (d->lossless)
                iwht(T, 2);
            else
                inverse_1d(T, n, row_adst);
        }
        memcpy(dq[i], T, sizeof(int32_t) * (size_t)n0);
    }
    for (int j = 0; j < n0; j++) {
        for (int i = 0; i < n0; i++)
            T[i] = dq[i][j];
        if (d->lossless)
            iwht(T, 0);
        else
            inverse_1d(T, n, col_adst);
        for (int i = 0; i < n0; i++) {
            int r = d->lossless ? T[i] : vp9_round2(T[i], round);
            uint16_t *px = &cur[(ptrdiff_t)(y + i) * st + x + j];
            *px = (uint16_t)clip1(d, *px + r);
        }
    }
}
