/* SPDX-License-Identifier: GPL-3.0-or-later
   Copyright (C) 2026 Maurizio Cammalleri */
/*
 * hevc_intra.c - HEVC's intra prediction (8.4.4.2, hevc.h): a block of 4
 * to 32 samples a side from the samples to its left and above - those
 * that are decoded, the others taken from their neighbours (8.4.4.2.2) -
 * smoothed for the larger luma blocks (8.4.4.2.3), then one of 35 modes:
 * planar, DC, or 33 directions.
 */
#include "hevc.h"

#include <string.h>

/* the block's neighbours in one line, from the lowest on the left up to
   the corner (at 2n), then along the top to the right (4n + 1 in all),
   each from the picture or, where that is not decoded or may not be used,
   from the one before it in the line */
static void reference(const struct hevc_dec *d, int x, int y, int n, int c,
                      uint16_t *r)
{
    const struct hevc_sps *s = d->active;
    const struct hevc_pic *p = d->cur;
    const uint16_t *px = p->plane[c];
    int stride = p->stride[c], sh = c ? 1 : 0, unit = 4 >> sh;
    int constrained = d->sl.pps->constrained_intra;
    uint8_t ok[129];
    int any = 0;
    for (int i = 0; i <= 4 * n; i += i == 2 * n ? 1 : unit) {
        /* the sample's place: left column, corner, top row */
        int sx = i < 2 * n ? x - 1 : i == 2 * n ? x - 1 : x + i - 2 * n - 1;
        int sy = i < 2 * n ? y + 2 * n - 1 - i : y - 1;
        int count = i == 2 * n ? 1 : unit;
        int lx = sx * (1 << sh), ly = sy * (1 << sh); /* in luma samples */
        int a = hevc_avail(d, x << sh, y << sh, lx, ly) &&
                (!constrained || hevc_blk_at(d, lx, ly)->pred == HEVC_INTRA);
        for (int k = 0; k < count; k++) {
            ok[i + k] = (uint8_t)a;
            if (!a)
                continue;
            int kx = i < 2 * n ? sx : sx + k, ky = i < 2 * n ? sy - k : sy;
            r[i + k] = px[(size_t)ky * (size_t)stride + kx];
        }
        any |= a;
    }
    if (!any) {
        uint16_t grey =
            (uint16_t)(1 << ((c ? s->bit_depth_c : s->bit_depth) - 1));
        for (int i = 0; i <= 4 * n; i++)
            r[i] = grey;
        return;
    }
    int first = 0;
    while (!ok[first])
        first++;
    for (int i = 0; i < first; i++)
        r[i] = r[first];
    for (int i = first + 1; i <= 4 * n; i++)
        if (!ok[i])
            r[i] = r[i - 1];
}

/* the neighbours smoothed (8.4.4.2.3) when the mode and the size ask */
static void smooth(const struct hevc_dec *d, int n, int mode, uint16_t *r)
{
    const struct hevc_sps *s = d->active;
    if (mode == 1 || n == 4)
        return;
    int dv = mode > 26 ? mode - 26 : 26 - mode;
    int dh = mode > 10 ? mode - 10 : 10 - mode;
    int dist = dv < dh ? dv : dh, thres = n == 8 ? 7 : n == 16 ? 1 : 0;
    if (dist <= thres)
        return;
    uint16_t f[129];
    int corner = r[2 * n], lim = 1 << (s->bit_depth - 5);
    int dl = corner + r[0] - 2 * r[n], dt = corner + r[4 * n] - 2 * r[3 * n];
    if (s->strong_smoothing && n == 32 && (dl < 0 ? -dl : dl) < lim &&
        (dt < 0 ? -dt : dt) < lim) {
        for (int i = 1; i < 64; i++) {
            f[64 - i] = (uint16_t)(((64 - i) * corner + i * r[0] + 32) >> 6);
            f[64 + i] = (uint16_t)(((64 - i) * corner + i * r[128] + 32) >> 6);
        }
        memcpy(r + 1, f + 1, 63 * sizeof r[0]);
        memcpy(r + 65, f + 65, 63 * sizeof r[0]);
        return;
    }
    for (int i = 1; i < 4 * n; i++)
        f[i] = (uint16_t)((r[i - 1] + 2 * r[i] + r[i + 1] + 2) >> 2);
    memcpy(r + 1, f + 1, (size_t)(4 * n - 1) * sizeof r[0]);
}

static void planar(uint16_t *px, int stride, int n, int log2, const uint16_t *l,
                   const uint16_t *t)
{
    for (int y = 0; y < n; y++, px += stride)
        for (int x = 0; x < n; x++)
            px[x] =
                (uint16_t)(((n - 1 - x) * l[1 + y] + (x + 1) * t[1 + n] +
                            (n - 1 - y) * t[1 + x] + (y + 1) * l[1 + n] + n) >>
                           (log2 + 1));
}

static void dc(uint16_t *px, int stride, int n, int log2, const uint16_t *l,
               const uint16_t *t, int edge)
{
    int sum = n;
    for (int i = 1; i <= n; i++)
        sum += l[i] + t[i];
    int v = sum >> (log2 + 1);
    for (int y = 0; y < n; y++)
        for (int x = 0; x < n; x++)
            px[y * stride + x] = (uint16_t)v;
    if (!edge)
        return;
    px[0] = (uint16_t)((l[1] + 2 * v + t[1] + 2) >> 2);
    for (int i = 1; i < n; i++) {
        px[i] = (uint16_t)((t[1 + i] + 3 * v + 2) >> 2);
        px[i * stride] = (uint16_t)((l[1 + i] + 3 * v + 2) >> 2);
    }
}

/* the directions (8.4.4.2.6). From the mode 18 on the main line is the
   top one; before it the left one, and the block is written transposed */
static void angular(uint16_t *px, int stride, int n, int mode,
                    const uint16_t *l, const uint16_t *t, int edge, int max)
{
    static const int8_t ANGLE[35] = {
        0,  0,  32,  26,  21,  17,  13,  9,   5,   2,   0,   -2,
        -5, -9, -13, -17, -21, -26, -32, -26, -21, -17, -13, -9,
        -5, -2, 0,   2,   5,   9,   13,  17,  21,  26,  32};
    static const int16_t INV[15] = {-4096, -1638, -910, -630,  -482,
                                    -390,  -315,  -256, -315,  -390,
                                    -482,  -630,  -910, -1638, -4096};
    int vertical = mode >= 18, angle = ANGLE[mode];
    const uint16_t *mn = vertical ? t : l, *side = vertical ? l : t;
    uint16_t buf[32 + 65], *ref = buf + 32;
    for (int i = 0; i <= n; i++)
        ref[i] = mn[i];
    if (angle < 0) {
        int inv = INV[mode - 11];
        if ((n * angle) >> 5 < -1)
            for (int i = (n * angle) >> 5; i < 0; i++)
                ref[i] = side[(i * inv + 128) >> 8];
    } else {
        for (int i = n + 1; i <= 2 * n; i++)
            ref[i] = mn[i];
    }
    for (int j = 0; j < n; j++) { /* along the main line's normal */
        int idx = ((j + 1) * angle) >> 5, fact = ((j + 1) * angle) & 31;
        for (int i = 0; i < n; i++) {
            int v = fact ? ((32 - fact) * ref[i + idx + 1] +
                            fact * ref[i + idx + 2] + 16) >>
                               5
                         : ref[i + idx + 1];
            if (vertical)
                px[j * stride + i] = (uint16_t)v;
            else
                px[i * stride + j] = (uint16_t)v;
        }
    }
    if (angle == 0 && edge) /* the pure directions follow the other side */
        for (int i = 0; i < n; i++) {
            int v = hevc_clip(mn[1] + ((side[1 + i] - mn[0]) >> 1), 0, max);
            if (vertical)
                px[i * stride] = (uint16_t)v;
            else
                px[i] = (uint16_t)v;
        }
}

void hevc_intra_pred(struct hevc_dec *d, int x, int y, int log2, int c,
                     int mode)
{
    const struct hevc_sps *s = d->active;
    int n = 1 << log2, stride = d->cur->stride[c];
    uint16_t r[129], l[66], t[66];
    reference(d, x, y, n, c, r);
    if (c == 0)
        smooth(d, n, mode, r);
    for (int i = 0; i <= 2 * n; i++) {
        l[i] = r[2 * n - i];
        t[i] = r[2 * n + i];
    }
    uint16_t *px = d->cur->plane[c] + (size_t)y * (size_t)stride + x;
    int edge = c == 0 && n < 32;
    if (mode == 0)
        planar(px, stride, n, log2, l, t);
    else if (mode == 1)
        dc(px, stride, n, log2, l, t, edge);
    else
        angular(px, stride, n, mode, l, t, edge,
                (1 << (c ? s->bit_depth_c : s->bit_depth)) - 1);
}
