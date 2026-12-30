/* SPDX-License-Identifier: GPL-3.0-or-later
   Copyright (C) 2026 Maurizio Cammalleri */
/*
 * h264_deblock.c - H.264's filter across block edges (8.7), on a whole
 * decoded picture: macroblock by macroblock, its vertical edges from the
 * left, then its horizontal ones from the top; each edge of four luma
 * samples a strength from what lies on its two sides (intra, coefficients,
 * other references or motion: 8.7.2.1), which with the quantizers of the
 * two macroblocks says how far the samples next to the edge are moved
 * (8.7.2.3, 8.7.2.4).
 */
#include "h264.h"

#include <stdlib.h>

#include "h264_tables.h"

/* whether the 4x4 at raster b of a macroblock has coefficients: with the
   8x8 transform, any of the 8x8 it lies in */
static int coded(const struct h264_mb *m, int b)
{
    if (!m->t8)
        return m->nnz[b] != 0;
    int o = (b >> 3) * 8 + ((b & 3) >> 1) * 2;
    return m->nnz[o] | m->nnz[o + 1] | m->nnz[o + 4] | m->nnz[o + 5];
}

/* strength 1 or 0 of two inter blocks: other pictures referred to, another
   number of vectors, or vectors a sample or more apart */
static int motion_differs(const struct h264_pic *p, size_t a, size_t b)
{
    uint32_t a0 = p->refi[0][a] >= 0 ? p->refid[0][a] : 0;
    uint32_t a1 = p->refi[1][a] >= 0 ? p->refid[1][a] : 0;
    uint32_t b0 = p->refi[0][b] >= 0 ? p->refid[0][b] : 0;
    uint32_t b1 = p->refi[1][b] >= 0 ? p->refid[1][b] : 0;
    if (!((a0 == b0 && a1 == b1) || (a0 == b1 && a1 == b0)))
        return 1;
#define FAR(la, lb)                                                            \
    (abs(p->mv[la][a][0] - p->mv[lb][b][0]) >= 4 ||                            \
     abs(p->mv[la][a][1] - p->mv[lb][b][1]) >= 4)
    /* a list not used holds no vector: its pair counts as near */
    int straight = (a0 && FAR(0, 0)) || (a1 && FAR(1, 1));
    int crossed = (a0 && FAR(0, 1)) || (a1 && FAR(1, 0));
#undef FAR
    if (a0 != a1) /* two pictures, or one: each vector has its partner */
        return a0 == b0 ? straight : crossed;
    return straight && crossed; /* both to one picture: either pairing */
}

/* one line of samples across an edge: s[-1] is p0, s[0] q0, step apart */
static void filter_line(uint8_t *s, int step, int bs, int alpha, int beta,
                        int tc0, int chroma)
{
    int p0 = s[-step], p1 = s[-2 * step], q0 = s[0], q1 = s[step];
    if (abs(p0 - q0) >= alpha || abs(p1 - p0) >= beta || abs(q1 - q0) >= beta)
        return;
    if (chroma) {
        if (bs == 4) {
            s[-step] = (uint8_t)((2 * p1 + p0 + q1 + 2) >> 2);
            s[0] = (uint8_t)((2 * q1 + q0 + p1 + 2) >> 2);
        } else {
            int tc = tc0 + 1;
            int dl = h264_clip((((q0 - p0) * 4) + (p1 - q1) + 4) >> 3, -tc, tc);
            s[-step] = (uint8_t)h264_clip(p0 + dl, 0, 255);
            s[0] = (uint8_t)h264_clip(q0 - dl, 0, 255);
        }
        return;
    }
    int p2 = s[-3 * step], q2 = s[2 * step];
    int ap = abs(p2 - p0) < beta, aq = abs(q2 - q0) < beta;
    if (bs == 4) {
        int strong = abs(p0 - q0) < (alpha >> 2) + 2;
        if (ap && strong) {
            int p3 = s[-4 * step];
            s[-step] = (uint8_t)((p2 + 2 * p1 + 2 * p0 + 2 * q0 + q1 + 4) >> 3);
            s[-2 * step] = (uint8_t)((p2 + p1 + p0 + q0 + 2) >> 2);
            s[-3 * step] = (uint8_t)((2 * p3 + 3 * p2 + p1 + p0 + q0 + 4) >> 3);
        } else {
            s[-step] = (uint8_t)((2 * p1 + p0 + q1 + 2) >> 2);
        }
        if (aq && strong) {
            int q3 = s[3 * step];
            s[0] = (uint8_t)((p1 + 2 * p0 + 2 * q0 + 2 * q1 + q2 + 4) >> 3);
            s[step] = (uint8_t)((p0 + q0 + q1 + q2 + 2) >> 2);
            s[2 * step] = (uint8_t)((2 * q3 + 3 * q2 + q1 + q0 + p0 + 4) >> 3);
        } else {
            s[0] = (uint8_t)((2 * q1 + q0 + p1 + 2) >> 2);
        }
        return;
    }
    int tc = tc0 + ap + aq;
    int dl = h264_clip((((q0 - p0) * 4) + (p1 - q1) + 4) >> 3, -tc, tc);
    s[-step] = (uint8_t)h264_clip(p0 + dl, 0, 255);
    s[0] = (uint8_t)h264_clip(q0 - dl, 0, 255);
    if (ap)
        s[-2 * step] =
            (uint8_t)(p1 + h264_clip((p2 + ((p0 + q0 + 1) >> 1) - 2 * p1) >> 1,
                                     -tc0, tc0));
    if (aq)
        s[step] =
            (uint8_t)(q1 + h264_clip((q2 + ((p0 + q0 + 1) >> 1) - 2 * q1) >> 1,
                                     -tc0, tc0));
}

/* An edge of the macroblock at addr: vertical (dir 0) at luma column
   4 * e, or horizontal at row 4 * e. other: the macroblock on its far
   side (addr itself inside). */
static void edge(struct h264_dec *d, int addr, int other, int dir, int e)
{
    struct h264_pic *pic = d->cur;
    const struct h264_mb *q = &d->mb[addr], *p = &d->mb[other];
    const struct h264_slice_keep *k = &d->keep[q->slice];
    int mb_x = addr % d->mb_w, mb_y = addr / d->mb_w;
    int bs[4];
    for (int i = 0; i < 4; i++) {
        /* the two 4x4 blocks: on this side, and across */
        int bq = dir ? e * 4 + i : i * 4 + e;
        int bp = e ? (dir ? bq - 4 : bq - 1) : (dir ? 12 + i : i * 4 + 3);
        if (p->kind != MB_INTER || q->kind != MB_INTER)
            bs[i] = e ? 3 : 4;
        else if (coded(q, bq) || coded(p, bp))
            bs[i] = 2;
        else
            bs[i] = motion_differs(pic, (size_t)addr * 16 + (size_t)bq,
                                   (size_t)other * 16 + (size_t)bp);
    }
    if (!(bs[0] | bs[1] | bs[2] | bs[3]))
        return;
    for (int c = 0; c < 3; c++) {
        if (c && (e & 1))
            continue; /* chroma has the even edges only */
        int qp = c ? (p->qpc[c - 1] + q->qpc[c - 1] + 1) >> 1
                   : (p->qp + q->qp + 1) >> 1;
        /* the chroma quantizers are of each macroblock's own slice
           offsets, kept with it */
        int ia = h264_clip(qp + k->alpha_off, 0, 51);
        int ib = h264_clip(qp + k->beta_off, 0, 51);
        int alpha = h264_alpha[ia], beta = h264_beta[ib];
        int st = pic->stride[c], sh = c ? 1 : 0;
        uint8_t *base = pic->plane[c] + (size_t)(mb_y * 16 >> sh) * (size_t)st +
                        (size_t)(mb_x * 16 >> sh);
        int n = c ? 8 : 16, at = (e * 4) >> sh;
        for (int i = 0; i < n; i++) {
            int b = bs[i * 4 / n];
            if (!b)
                continue;
            uint8_t *s = dir ? base + at * st + i : base + i * st + at;
            filter_line(s, dir ? st : 1, b, alpha, beta,
                        b < 4 ? h264_tc0[b - 1][ia] : 0, c != 0);
        }
    }
}

void h264_deblock_picture(struct h264_dec *d)
{
    int total = d->mb_w * d->mb_h;
    for (int addr = 0; addr < total; addr++) {
        const struct h264_mb *m = &d->mb[addr];
        if (!m->slice || m->slice >= d->cap_keep)
            continue; /* not decoded */
        int off = d->keep[m->slice].deblock_off;
        if (off == 1)
            continue;
        int mb_x = addr % d->mb_w, mb_y = addr / d->mb_w;
        for (int dir = 0; dir < 2; dir++) {
            int other = dir ? addr - d->mb_w : addr - 1;
            int outer = (dir ? mb_y > 0 : mb_x > 0) && d->mb[other].slice &&
                        (off != 2 || d->mb[other].slice == m->slice);
            for (int e = 0; e < 4; e++) {
                if (e == 0 && !outer)
                    continue;
                if (m->t8 && (e & 1))
                    continue; /* no transform edge inside an 8x8 */
                edge(d, addr, e ? addr : other, dir, e);
            }
        }
    }
}
