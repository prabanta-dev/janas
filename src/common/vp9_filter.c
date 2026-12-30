/* SPDX-License-Identifier: GPL-3.0-or-later
   Copyright (C) 2026 Maurizio Cammalleri */
/*
 * vp9_filter.c - VP9's loop filter (8.8, vp9.h): after a frame is
 * decoded, the edges of its prediction and transform blocks smoothed,
 * superblock by superblock, plane by plane, the vertical edges before
 * the horizontal ones - each sample position of an edge judged as the
 * Specification writes it, by the block it lies in.
 */
#include "vp9.h"

#include <stdlib.h>

#include "vp9_tables.h"

/* 8.8.1 */
static void frame_init(struct vp9_dec *d)
{
    int shift = d->loop_filter_level >> 5;
    for (int seg = 0; seg < MAX_SEGMENTS; seg++) {
        int lvl = d->loop_filter_level;
        if (d->segmentation_enabled && d->feature_enabled[seg][SEG_LVL_ALT_L]) {
            lvl = d->feature_data[seg][SEG_LVL_ALT_L];
            if (!d->segmentation_abs_or_delta_update)
                lvl += d->loop_filter_level;
            lvl = vp9_clip(lvl, 0, MAX_LOOP_FILTER);
        }
        for (int ref = 0; ref < MAX_REF_FRAMES; ref++)
            for (int mode = 0; mode < MAX_MODE_LF_DELTAS; mode++)
                d->lvl_lookup[seg][ref][mode] = (uint8_t)lvl;
        if (!d->loop_filter_delta_enabled)
            continue;
        d->lvl_lookup[seg][INTRA_FRAME][0] = (uint8_t)vp9_clip(
            lvl + d->loop_filter_ref_deltas[INTRA_FRAME] * (1 << shift), 0,
            MAX_LOOP_FILTER);
        for (int ref = LAST_FRAME; ref < MAX_REF_FRAMES; ref++)
            for (int mode = 0; mode < MAX_MODE_LF_DELTAS; mode++)
                d->lvl_lookup[seg][ref][mode] = (uint8_t)vp9_clip(
                    lvl + d->loop_filter_ref_deltas[ref] * (1 << shift) +
                        d->loop_filter_mode_deltas[mode] * (1 << shift),
                    0, MAX_LOOP_FILTER);
    }
}

/* 8.8.5: the samples across the edge at (x, y) of the plane filtered;
   step: to the next sample away from the edge */
static void filter_sample(const struct vp9_dec *d, uint16_t *q, ptrdiff_t step,
                          int limit, int blimit, int thresh, int filter_size)
{
    int bd = d->bit_depth - 8;
#define Q(i) q[(i) * step]
#define P(i) q[-((i) + 1) * step]
#define AD(a, b) abs((int)(a) - (int)(b))
    int hev = AD(P(1), P(0)) > thresh << bd || AD(Q(1), Q(0)) > thresh << bd;
    int lim = limit << bd, blim = blimit << bd;
    if (AD(P(3), P(2)) > lim || AD(P(2), P(1)) > lim || AD(P(1), P(0)) > lim ||
        AD(Q(1), Q(0)) > lim || AD(Q(2), Q(1)) > lim || AD(Q(3), Q(2)) > lim ||
        AD(P(0), Q(0)) * 2 + AD(P(1), Q(1)) / 2 > blim)
        return; /* filterMask 0 */
    int one = 1 << bd, flat = 0, flat2 = 0;
    if (filter_size >= TX_8X8)
        flat = !(AD(P(1), P(0)) > one || AD(Q(1), Q(0)) > one ||
                 AD(P(2), P(0)) > one || AD(Q(2), Q(0)) > one ||
                 AD(P(3), P(0)) > one || AD(Q(3), Q(0)) > one);
    if (filter_size >= TX_16X16)
        flat2 = !(AD(P(7), P(0)) > one || AD(Q(7), Q(0)) > one ||
                  AD(P(6), P(0)) > one || AD(Q(6), Q(0)) > one ||
                  AD(P(5), P(0)) > one || AD(Q(5), Q(0)) > one ||
                  AD(P(4), P(0)) > one || AD(Q(4), Q(0)) > one);
    if (filter_size == TX_4X4 || !flat) {
        /* 8.8.5.2: the narrow filter */
        int lo = -(1 << (d->bit_depth - 1)), hi = (1 << (d->bit_depth - 1)) - 1;
        int mid = 0x80 << bd;
        int ps1 = P(1) - mid, ps0 = P(0) - mid, qs0 = Q(0) - mid;
        int qs1 = Q(1) - mid;
        int f = hev ? vp9_clip(ps1 - qs1, lo, hi) : 0;
        f = vp9_clip(f + 3 * (qs0 - ps0), lo, hi);
        int f1 = vp9_clip(f + 4, lo, hi) >> 3,
            f2 = vp9_clip(f + 3, lo, hi) >> 3;
        Q(0) = (uint16_t)(vp9_clip(qs0 - f1, lo, hi) + mid);
        P(0) = (uint16_t)(vp9_clip(ps0 + f2, lo, hi) + mid);
        if (!hev) {
            f = vp9_round2(f1, 1);
            Q(1) = (uint16_t)(vp9_clip(qs1 - f, lo, hi) + mid);
            P(1) = (uint16_t)(vp9_clip(ps1 + f, lo, hi) + mid);
        }
        return;
    }
    /* 8.8.5.3: the wide filter, of 8 or 16 taps */
    int log2 = filter_size == TX_8X8 || !flat2 ? 3 : 4;
    int n = (1 << (log2 - 1)) - 1, F[16];
    for (int i = -n; i < n; i++) {
        int t = q[i * step];
        for (int j = -n; j <= n; j++)
            t += q[vp9_clip(i + j, -(n + 1), n) * step];
        F[i + n] = vp9_round2(t, log2);
    }
    for (int i = -n; i < n; i++)
        q[i * step] = (uint16_t)F[i + n];
#undef Q
#undef P
#undef AD
}

/* 8.8.2: a superblock's edges of one plane and one direction */
static void superblock(struct vp9_dec *d, int plane, int pass, int row, int col)
{
    int sub_x = plane ? d->subsampling_x : 0,
        sub_y = plane ? d->subsampling_y : 0;
    int sub = pass ? sub_y : sub_x, edge_len = 64 >> (pass ? sub_x : sub_y);
    uint16_t *cur = d->cur->plane[plane];
    ptrdiff_t st = d->cur->stride[plane];
    /* the eight samples of the plane from i0 on lie in one block (8 of
       luma, or the 16 of luma under 8 of chroma, which 8.8.2 gives the
       block of the first): what the block decides is found once for them */
    for (int edge = 0; edge < 16 >> sub; edge++)
        for (int i0 = 0; i0 < edge_len; i0 += 8) {
            int x =
                pass ? col * 8 + (i0 << sub_x) : col * 8 + edge * (4 << sub_x);
            int y =
                pass ? row * 8 + edge * (4 << sub_y) : row * 8 + (i0 << sub_y);
            /* onScreen */
            if (x >= 8 * d->mi_cols || y >= 8 * d->mi_rows ||
                (pass == 0 && x == 0) || (pass == 1 && y == 0))
                continue;
            int loop_col = ((x >> 3) >> sub_x) << sub_x;
            int loop_row = ((y >> 3) >> sub_y) << sub_y;
            const struct vp9_mi *m = vp9_mi_at(d, loop_row, loop_col);
            int tx_sz =
                plane ? vp9_uv_tx_size(d, m->mi_size, m->tx_size) : m->tx_size;
            int sb_size =
                sub == 0 || m->mi_size > BLOCK_16X16 ? m->mi_size : BLOCK_16X16;
            int is_intra = m->ref_frame[0] <= INTRA_FRAME;
            int block_edge =
                pass == 0 ? x % (8 * num_8x8_blocks_wide_lookup[sb_size]) == 0
                          : y % (8 * num_8x8_blocks_high_lookup[sb_size]) == 0;
            int is32 = edge % 8 == 0;
            /* 8.8.3 */
            int base_size = tx_sz == TX_4X4 && is32 ? TX_8X8
                            : tx_sz < TX_16X16      ? tx_sz
                                                    : TX_16X16;
            int filter_size = base_size;
            if (pass == 0 && sub_x == 1 && base_size == TX_16X16 &&
                x >> 3 == d->mi_cols - 1)
                filter_size = TX_8X8;
            else if (pass == 1 && sub_y == 1 && base_size == TX_16X16 &&
                     y >> 3 == d->mi_rows - 1)
                filter_size = TX_8X8;
            /* 8.8.4 */
            int mode_type = m->y_mode == NEARESTMV || m->y_mode == NEARMV ||
                            m->y_mode == NEWMV;
            int ref = m->ref_frame[0] < 0 ? 0 : m->ref_frame[0];
            int lvl = d->lvl_lookup[m->segment_id][ref][mode_type];
            if (!lvl)
                continue;
            int sharp = d->loop_filter_sharpness;
            int shift = sharp > 4 ? 2 : sharp > 0 ? 1 : 0;
            int limit = sharp > 0 ? vp9_clip(lvl >> shift, 1, 9 - sharp)
                        : (lvl >> shift) > 1 ? lvl >> shift
                                             : 1;
            int blimit = 2 * (lvl + 2) + limit, thresh = lvl >> 4;
            for (int i = i0; i < i0 + 8 && i < edge_len; i++) {
                /* the sample's own place: on the screen, and (a chroma
                   row at the frame's right edge) at a transform's edge */
                int xs = pass ? col * 8 + (i << sub_x) : x;
                int ys = pass ? y : row * 8 + (i << sub_y);
                if (xs >= 8 * d->mi_cols || ys >= 8 * d->mi_rows)
                    break;
                int tx_edge;
                if (pass == 1 && sub_x == 1 && (d->mi_cols & 1) && (edge & 1) &&
                    xs + 8 >= d->mi_cols * 8)
                    tx_edge = 0;
                else
                    tx_edge = edge % (1 << tx_sz) == 0;
                if (!(block_edge || (tx_edge && (is_intra || !m->skip))))
                    continue;
                filter_sample(
                    d, cur + (ptrdiff_t)(ys >> sub_y) * st + (xs >> sub_x),
                    pass ? st : 1, limit, blimit, thresh, filter_size);
            }
        }
}

void vp9_loop_filter(struct vp9_dec *d)
{
    frame_init(d);
    for (int row = 0; row < d->mi_rows; row += 8)
        for (int col = 0; col < d->mi_cols; col += 8)
            for (int plane = 0; plane < 3; plane++)
                for (int pass = 0; pass < 2; pass++)
                    superblock(d, plane, pass, row, col);
}
