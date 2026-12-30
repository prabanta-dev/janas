/* SPDX-License-Identifier: GPL-3.0-or-later
   Copyright (C) 2026 Maurizio Cammalleri */
/*
 * hevc_mc.c - HEVC's inter prediction samples (8.5.3.3, hevc.h): a block
 * taken from a reference picture at a vector of quarter samples (eighths
 * for chroma), the fractions through filters of eight taps (four for
 * chroma) kept at 14 bits, then one prediction rounded, or two averaged,
 * or either weighted as the slice says. Samples outside the picture are
 * its border's. As the Recommendation writes it: simple before fast.
 */
#include "hevc.h"

#include <stddef.h>
#include <string.h>

static const int8_t LUMA[4][8] = {{0, 0, 0, 64, 0, 0, 0, 0},
                                  {-1, 4, -10, 58, 17, -5, 1, 0},
                                  {-1, 4, -11, 40, 40, -11, 4, -1},
                                  {0, 1, -5, 17, 58, -10, 4, -1}};
static const int8_t CHROMA[8][4] = {
    {0, 64, 0, 0},    {-2, 58, 10, -2}, {-4, 54, 16, -2}, {-6, 46, 28, -4},
    {-4, 36, 36, -4}, {-4, 28, 46, -6}, {-2, 16, 54, -4}, {-2, 10, 58, -2}};

/* the w x h block of the plane whose first sample is at (x, y) plus the
   fractions (fx, fy), filtered with taps coefficients a side (f: the
   filter of each fraction), into out at 14 bits. Inlined into its two
   callers, each with its count of taps */
static inline __attribute__((always_inline)) void
interpolate(const uint16_t *plane, int stride, int pw, int ph, int x, int y,
            int w, int h, int fx, int fy, int taps, const int8_t *f, int depth,
            int16_t *out)
{
    int before = taps / 2 - 1, sw = w + taps - 1, sh = h + taps - 1;
    uint16_t edge[(64 + 7) * (64 + 7)];
    const uint16_t *src =
        plane + (ptrdiff_t)(y - before) * stride + (x - before);
    ptrdiff_t ss = stride;
    if (x - before < 0 || y - before < 0 || x - before + sw > pw ||
        y - before + sh > ph) { /* past the picture: its border's samples */
        for (int j = 0; j < sh; j++) {
            int sy = hevc_clip(y - before + j, 0, ph - 1);
            const uint16_t *row = plane + (size_t)sy * (size_t)stride;
            for (int i = 0; i < sw; i++)
                edge[j * sw + i] = row[hevc_clip(x - before + i, 0, pw - 1)];
        }
        src = edge;
        ss = sw;
    }
    int shift1 = depth - 8 < 4 ? depth - 8 : 4, shift3 = 14 - depth;
    const int8_t *cx = f + fx * taps, *cy = f + fy * taps;
    if (!fx && !fy) {
        src += before * ss + before;
        for (int j = 0; j < h; j++, src += ss, out += w)
            for (int i = 0; i < w; i++)
                out[i] = (int16_t)(src[i] << shift3);
        return;
    }
    if (!fy) {
        src += before * ss;
        for (int j = 0; j < h; j++, src += ss, out += w)
            for (int i = 0; i < w; i++) {
                int sum = 0;
                for (int k = 0; k < taps; k++)
                    sum += cx[k] * src[i + k];
                out[i] = (int16_t)(sum >> shift1);
            }
        return;
    }
    if (!fx) {
        src += before;
        for (int j = 0; j < h; j++, src += ss, out += w)
            for (int i = 0; i < w; i++) {
                int sum = 0;
                for (int k = 0; k < taps; k++)
                    sum += cy[k] * src[i + k * ss];
                out[i] = (int16_t)(sum >> shift1);
            }
        return;
    }
    int16_t mid[(64 + 7) * 64];
    for (int j = 0; j < sh; j++, src += ss)
        for (int i = 0; i < w; i++) {
            int sum = 0;
            for (int k = 0; k < taps; k++)
                sum += cx[k] * src[i + k];
            mid[j * w + i] = (int16_t)(sum >> shift1);
        }
    for (int j = 0; j < h; j++, out += w)
        for (int i = 0; i < w; i++) {
            int sum = 0;
            for (int k = 0; k < taps; k++)
                sum += cy[k] * mid[(j + k) * w + i];
            out[i] = (int16_t)(sum >> 6);
        }
}

static void luma_block(const uint16_t *plane, int stride, int pw, int ph, int x,
                       int y, int w, int h, int fx, int fy, int depth,
                       int16_t *out)
{
    interpolate(plane, stride, pw, ph, x, y, w, h, fx, fy, 8, &LUMA[0][0],
                depth, out);
}

static void chroma_block(const uint16_t *plane, int stride, int pw, int ph,
                         int x, int y, int w, int h, int fx, int fy, int depth,
                         int16_t *out)
{
    interpolate(plane, stride, pw, ph, x, y, w, h, fx, fy, 4, &CHROMA[0][0],
                depth, out);
}

/* the predictions of the lists in use (p[1] alone, p[0] alone or both)
   into the picture (8.5.3.3.4); wt: the slice's explicit weights */
static void weighted(const struct hevc_dec *d, const struct hevc_mv *m, int c,
                     const int16_t *p[2], uint16_t *px, int stride, int w,
                     int h, int depth, int wt)
{
    const struct hevc_slice *sl = &d->sl;
    int shift1 = 14 - depth, max = (1 << depth) - 1;
    int both = p[0] && p[1], one = p[0] ? 0 : 1;
    if (!wt && !both) {
        const int16_t *a = p[one];
        int add = 1 << (shift1 - 1);
        for (int j = 0; j < h; j++, px += stride, a += w)
            for (int i = 0; i < w; i++)
                px[i] = (uint16_t)hevc_clip((a[i] + add) >> shift1, 0, max);
        return;
    }
    if (!wt) {
        const int16_t *a = p[0], *b = p[1];
        int add = 1 << shift1;
        for (int j = 0; j < h; j++, px += stride, a += w, b += w)
            for (int i = 0; i < w; i++)
                px[i] = (uint16_t)hevc_clip((a[i] + b[i] + add) >> (shift1 + 1),
                                            0, max);
        return;
    }
    int wv[2] = {1, 1}, ov[2] = {0, 0};
    for (int l = 0; l < 2; l++) {
        if (!p[l])
            continue;
        int r = m->ref[l];
        wv[l] = c ? sl->wc[l][r][c - 1] : sl->wl[l][r];
        ov[l] = (c ? sl->oc[l][r][c - 1] : sl->ol[l][r]) * (1 << (depth - 8));
    }
    int lwd = (c ? sl->chroma_log2 : sl->luma_log2) + shift1;
    for (int j = 0; j < h; j++, px += stride)
        for (int i = 0; i < w; i++) {
            int v;
            if (!both) {
                int a = p[one][j * w + i] * wv[one];
                v = lwd >= 1 ? ((a + (1 << (lwd - 1))) >> lwd) + ov[one]
                             : a + ov[one];
            } else {
                v = (p[0][j * w + i] * wv[0] + p[1][j * w + i] * wv[1] +
                     (ov[0] + ov[1] + 1) * (1 << lwd)) >>
                    (lwd + 1);
            }
            px[i] = (uint16_t)hevc_clip(v, 0, max);
        }
}

void hevc_inter_pred(struct hevc_dec *d, int x, int y, int w, int h,
                     const struct hevc_mv *m)
{
    const struct hevc_sps *s = d->active;
    const struct hevc_slice *sl = &d->sl;
    int wt = sl->type == 1 ? sl->pps->weighted_pred : sl->pps->weighted_bipred;
    int16_t buf[2][64 * 64];
    for (int c = 0; c < 3; c++) {
        int sh = c ? 1 : 0, depth = c ? s->bit_depth_c : s->bit_depth;
        int bw = w >> sh, bh = h >> sh, frac = c ? 7 : 3;
        const int16_t *p[2] = {NULL, NULL};
        uint16_t *dst = d->cur->plane[c] +
                        (size_t)(y >> sh) * (size_t)d->cur->stride[c] +
                        (x >> sh);
        /* one reference, at whole samples, unweighted: the samples
           themselves (raised to 14 bits and rounded back they are the
           same), where the block lies inside the reference */
        int one = m->ref[0] < 0 ? 1 : 0;
        if (!wt && (m->ref[0] < 0 || m->ref[1] < 0) &&
            !(m->mv[one][0] & frac) && !(m->mv[one][1] & frac)) {
            const struct hevc_pic *ref = sl->ref[one][m->ref[one]];
            int rx = (x >> sh) + (m->mv[one][0] >> (2 + sh));
            int ry = (y >> sh) + (m->mv[one][1] >> (2 + sh));
            if (rx >= 0 && ry >= 0 && rx + bw <= s->width >> sh &&
                ry + bh <= s->height >> sh) {
                const uint16_t *src =
                    ref->plane[c] + (size_t)ry * (size_t)ref->stride[c] + rx;
                for (int j = 0; j < bh;
                     j++, src += ref->stride[c], dst += d->cur->stride[c])
                    memcpy(dst, src, (size_t)bw * sizeof *dst);
                continue;
            }
        }
        for (int l = 0; l < 2; l++) {
            if (m->ref[l] < 0)
                continue;
            const struct hevc_pic *ref = sl->ref[l][m->ref[l]];
            (c ? chroma_block : luma_block)(
                ref->plane[c], ref->stride[c], s->width >> sh, s->height >> sh,
                (x >> sh) + (m->mv[l][0] >> (2 + sh)),
                (y >> sh) + (m->mv[l][1] >> (2 + sh)), bw, bh,
                m->mv[l][0] & frac, m->mv[l][1] & frac, depth, buf[l]);
            p[l] = buf[l];
        }
        weighted(d, m, c, p, dst, d->cur->stride[c], bw, bh, depth, wt);
    }
}
