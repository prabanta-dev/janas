/* SPDX-License-Identifier: GPL-3.0-or-later
   Copyright (C) 2026 Maurizio Cammalleri */
/*
 * hevc_filter.c - HEVC's two filters over a decoded picture (8.7,
 * hevc.h). The deblocking filter (8.7.2): the edges of transform and
 * prediction blocks that lie on the grid of 8 samples, the vertical ones
 * of the whole picture first, each four lines at a time with a strength
 * from what the two sides are (intra, coefficients, motion). Then the
 * sample adaptive offset (8.7.3): per coding tree block an offset by the
 * sample's band of values, or by how it stands between two neighbours.
 */
#include "hevc.h"

#include <stdlib.h>
#include <string.h>

#include "hevc_tables.h"

/* ---- deblocking ---- */

static int iabs(int v)
{
    return v < 0 ? -v : v;
}

/* whether two blocks' motion differs enough for an edge between them
   (8.7.2.4): other pictures, or vectors a sample apart */
static int motion_differs(const struct hevc_mv *p, const struct hevc_mv *q)
{
    int np = (p->ref[0] >= 0) + (p->ref[1] >= 0);
    int nq = (q->ref[0] >= 0) + (q->ref[1] >= 0);
    if (np != nq)
        return 1;
#define FAR(a, la, b, lb)                                                      \
    (iabs((a)->mv[la][0] - (b)->mv[lb][0]) >= 4 ||                             \
     iabs((a)->mv[la][1] - (b)->mv[lb][1]) >= 4)
    if (np == 1) {
        int lp = p->ref[0] >= 0 ? 0 : 1, lq = q->ref[0] >= 0 ? 0 : 1;
        return p->poc[lp] != q->poc[lq] || FAR(p, lp, q, lq);
    }
    if (np == 0)
        return 0;
    int straight = p->poc[0] == q->poc[0] && p->poc[1] == q->poc[1];
    int crossed = p->poc[0] == q->poc[1] && p->poc[1] == q->poc[0];
    if (!straight && !crossed)
        return 1;
    if (p->poc[0] != p->poc[1])
        return straight ? FAR(p, 0, q, 0) || FAR(p, 1, q, 1)
                        : FAR(p, 0, q, 1) || FAR(p, 1, q, 0);
    return (FAR(p, 0, q, 0) || FAR(p, 1, q, 1)) &&
           (FAR(p, 0, q, 1) || FAR(p, 1, q, 0));
#undef FAR
}

/* four lines of a luma edge (8.7.2.5.3, 8.7.2.5.4, 8.7.2.5.7): q0 of the
   first line at px, across the step to the next sample over the edge,
   along the step to the next line */
static void luma_edge(uint16_t *px, ptrdiff_t across, ptrdiff_t along, int beta,
                      int tc, int no_p, int no_q, int max)
{
#define P(i, k) px[(k) * along - ((i) + 1) * across]
#define Q(i, k) px[(k) * along + (i) * across]
    int dp0 = iabs(P(2, 0) - 2 * P(1, 0) + P(0, 0));
    int dp3 = iabs(P(2, 3) - 2 * P(1, 3) + P(0, 3));
    int dq0 = iabs(Q(2, 0) - 2 * Q(1, 0) + Q(0, 0));
    int dq3 = iabs(Q(2, 3) - 2 * Q(1, 3) + Q(0, 3));
    if (dp0 + dq0 + dp3 + dq3 >= beta)
        return;
    int strong = 1;
    for (int k = 0; k < 4; k += 3) {
        int dpq = k ? dp3 + dq3 : dp0 + dq0;
        strong &=
            2 * dpq < (beta >> 2) &&
            iabs(P(3, k) - P(0, k)) + iabs(Q(0, k) - Q(3, k)) < (beta >> 3) &&
            iabs(P(0, k) - Q(0, k)) < ((5 * tc + 1) >> 1);
    }
    int side = (beta + (beta >> 1)) >> 3;
    int dep = dp0 + dp3 < side, deq = dq0 + dq3 < side;
    for (int k = 0; k < 4; k++) {
        int p0 = P(0, k), p1 = P(1, k), p2 = P(2, k), p3 = P(3, k);
        int q0 = Q(0, k), q1 = Q(1, k), q2 = Q(2, k), q3 = Q(3, k);
        if (strong) {
            if (!no_p) {
                P(0, k) = (uint16_t)hevc_clip(
                    (p2 + 2 * p1 + 2 * p0 + 2 * q0 + q1 + 4) >> 3, p0 - 2 * tc,
                    p0 + 2 * tc);
                P(1, k) = (uint16_t)hevc_clip((p2 + p1 + p0 + q0 + 2) >> 2,
                                              p1 - 2 * tc, p1 + 2 * tc);
                P(2, k) = (uint16_t)hevc_clip(
                    (2 * p3 + 3 * p2 + p1 + p0 + q0 + 4) >> 3, p2 - 2 * tc,
                    p2 + 2 * tc);
            }
            if (!no_q) {
                Q(0, k) = (uint16_t)hevc_clip(
                    (p1 + 2 * p0 + 2 * q0 + 2 * q1 + q2 + 4) >> 3, q0 - 2 * tc,
                    q0 + 2 * tc);
                Q(1, k) = (uint16_t)hevc_clip((p0 + q0 + q1 + q2 + 2) >> 2,
                                              q1 - 2 * tc, q1 + 2 * tc);
                Q(2, k) = (uint16_t)hevc_clip(
                    (p0 + q0 + q1 + 3 * q2 + 2 * q3 + 4) >> 3, q2 - 2 * tc,
                    q2 + 2 * tc);
            }
            continue;
        }
        int delta = (9 * (q0 - p0) - 3 * (q1 - p1) + 8) >> 4;
        if (iabs(delta) >= tc * 10)
            continue;
        delta = hevc_clip(delta, -tc, tc);
        if (!no_p) {
            P(0, k) = (uint16_t)hevc_clip(p0 + delta, 0, max);
            if (dep)
                P(1, k) = (uint16_t)hevc_clip(
                    p1 + hevc_clip((((p2 + p0 + 1) >> 1) - p1 + delta) >> 1,
                                   -(tc >> 1), tc >> 1),
                    0, max);
        }
        if (!no_q) {
            Q(0, k) = (uint16_t)hevc_clip(q0 - delta, 0, max);
            if (deq)
                Q(1, k) = (uint16_t)hevc_clip(
                    q1 + hevc_clip((((q2 + q0 + 1) >> 1) - q1 - delta) >> 1,
                                   -(tc >> 1), tc >> 1),
                    0, max);
        }
    }
}

/* two lines of a chroma edge (8.7.2.5.5, 8.7.2.5.8) */
static void chroma_edge(uint16_t *px, ptrdiff_t across, ptrdiff_t along, int tc,
                        int no_p, int no_q, int max)
{
    for (int k = 0; k < 2; k++) {
        int p0 = P(0, k), p1 = P(1, k), q0 = Q(0, k), q1 = Q(1, k);
        int delta = hevc_clip((((q0 - p0) * 4) + p1 - q1 + 4) >> 3, -tc, tc);
        if (!no_p)
            P(0, k) = (uint16_t)hevc_clip(p0 + delta, 0, max);
        if (!no_q)
            Q(0, k) = (uint16_t)hevc_clip(q0 - delta, 0, max);
    }
#undef P
#undef Q
}

static const struct hevc_slice_keep *slice_at(const struct hevc_dec *d, int x,
                                              int y, int *which)
{
    const struct hevc_sps *s = d->active;
    *which = d->ctb_slice[(y >> s->log2_ctb) * s->ctb_w + (x >> s->log2_ctb)];
    return &d->keep[*which];
}

/* the edge on the left (dir 0) or top (dir 1) side of the 4x4 block at
   (x, y) */
static void edge(struct hevc_dec *d, int x, int y, int dir)
{
    const struct hevc_sps *s = d->active;
    const struct hevc_pps *pps = d->sl.pps;
    struct hevc_pic *pic = d->cur;
    int xp = dir ? x : x - 1, yp = dir ? y - 1 : y;
    const struct hevc_blk *q = hevc_blk_at(d, x, y);
    const struct hevc_blk *p = hevc_blk_at(d, xp, yp);
    int tedge = q->flags & (dir ? HEVC_EDGE_H : HEVC_EDGE_V);
    int pedge = q->flags & (dir ? HEVC_PEDGE_H : HEVC_PEDGE_V);
    if ((!tedge && !pedge) || q->pred == HEVC_NONE || p->pred == HEVC_NONE)
        return;
    int sq, sp;
    const struct hevc_slice_keep *kq = slice_at(d, x, y, &sq);
    slice_at(d, xp, yp, &sp);
    if (kq->deblock_off || (sq != sp && !kq->lf_across))
        return;
    if (!pps->lf_across_tiles &&
        d->ctb_tile[(y >> s->log2_ctb) * s->ctb_w + (x >> s->log2_ctb)] !=
            d->ctb_tile[(yp >> s->log2_ctb) * s->ctb_w + (xp >> s->log2_ctb)])
        return;
    int bs;
    if (q->pred == HEVC_INTRA || p->pred == HEVC_INTRA)
        bs = 2;
    else if (tedge && ((q->flags | p->flags) & HEVC_CBF))
        bs = 1;
    else
        bs = motion_differs(hevc_mv_at(d, pic, xp, yp),
                            hevc_mv_at(d, pic, x, y));
    if (!bs)
        return;
    int no_p = p->flags & HEVC_NOFILTER, no_q = q->flags & HEVC_NOFILTER;
    int qpl = (q->qp + p->qp + 1) >> 1;
    int up = s->bit_depth - 8;
    int beta = hevc_beta[hevc_clip(qpl + kq->beta_offset * 2, 0, 51)] << up;
    int tc = hevc_tc[hevc_clip(qpl + 2 * (bs - 1) + kq->tc_offset * 2, 0, 53)]
             << up;
    ptrdiff_t st = pic->stride[0];
    luma_edge(pic->plane[0] + (size_t)y * (size_t)st + x, dir ? st : 1,
              dir ? 1 : st, beta, tc, no_p, no_q, (1 << s->bit_depth) - 1);
    if (bs != 2 || (dir ? y : x) % 16)
        return;
    static const uint8_t QPC[14] = {29, 30, 31, 32, 33, 33, 34,
                                    34, 35, 35, 36, 36, 37, 37};
    for (int c = 1; c < 3; c++) {
        int qi = qpl + (c == 1 ? pps->cb_offset : pps->cr_offset);
        int qc = qi < 30 ? qi : qi > 43 ? qi - 6 : QPC[qi - 30];
        int tcc = hevc_tc[hevc_clip(qc + 2 + kq->tc_offset * 2, 0, 53)]
                  << (s->bit_depth_c - 8);
        st = pic->stride[c];
        chroma_edge(pic->plane[c] + (size_t)(y >> 1) * (size_t)st + (x >> 1),
                    dir ? st : 1, dir ? 1 : st, tcc, no_p, no_q,
                    (1 << s->bit_depth_c) - 1);
    }
}

void hevc_deblock(struct hevc_dec *d)
{
    const struct hevc_sps *s = d->active;
    for (int dir = 0; dir < 2; dir++)
        for (int y = dir ? 8 : 0; y < s->height; y += dir ? 8 : 4)
            for (int x = dir ? 0 : 8; x < s->width; x += dir ? 4 : 8)
                edge(d, x, y, dir);
}

/* ---- sample adaptive offset ---- */

/* whether the offset of the sample of the block at (x, y) may look at
   its neighbour in the block at (xn, yn), luma places (8.7.3.2) */
static int sao_sees(const struct hevc_dec *d, int x, int y, int xn, int yn)
{
    const struct hevc_sps *s = d->active;
    int a = (y >> s->log2_ctb) * s->ctb_w + (x >> s->log2_ctb);
    int b = (yn >> s->log2_ctb) * s->ctb_w + (xn >> s->log2_ctb);
    if (a == b)
        return 1;
    if (d->ctb_tile[a] != d->ctb_tile[b] && !d->sl.pps->lf_across_tiles)
        return 0;
    if (d->ctb_slice[a] == d->ctb_slice[b])
        return 1;
    /* across slices: the later one's flag says */
    return d->keep[d->ctb_slice[d->rs_to_ts[a] > d->rs_to_ts[b] ? a : b]]
        .lf_across;
}

static void sao_ctb(struct hevc_dec *d, int rx, int ry, int c)
{
    static const int8_t HP[4][2] = {{-1, 1}, {0, 0}, {-1, 1}, {1, -1}};
    static const int8_t VP[4][2] = {{0, 0}, {-1, 1}, {-1, 1}, {-1, 1}};
    const struct hevc_sps *s = d->active;
    const struct hevc_sao *o = &d->sao[ry * s->ctb_w + rx];
    if (!o->type[c] || d->ctb_slice_addr[ry * s->ctb_w + rx] < 0)
        return;
    int sh = c ? 1 : 0, size = (1 << s->log2_ctb) >> sh;
    int pw = s->width >> sh, ph = s->height >> sh;
    int depth = c ? s->bit_depth_c : s->bit_depth, max = (1 << depth) - 1;
    int stride = d->cur->stride[c];
    int slices = d->n_keep > 1 || d->sl.pps->tiles; /* borders to look at */
    const uint16_t *src = d->filt[c];
    uint16_t *dst = d->cur->plane[c];
    int16_t val[5] = {0, o->off[c][0], o->off[c][1], o->off[c][2],
                      o->off[c][3]};
    uint8_t band[32] = {0};
    for (int k = 0; k < 4; k++)
        band[(k + o->band[c]) & 31] = (uint8_t)(k + 1);
    int cls = o->eo[c];
    for (int y = ry * size; y < (ry + 1) * size && y < ph; y++)
        for (int x = rx * size; x < (rx + 1) * size && x < pw; x++) {
            if (hevc_blk_at(d, x << sh, y << sh)->flags & HEVC_NOFILTER)
                continue;
            int v = src[(size_t)y * (size_t)stride + x], idx;
            if (o->type[c] == 1) {
                idx = band[v >> (depth - 5)];
            } else {
                int xa = x + HP[cls][0], ya = y + VP[cls][0];
                int xb = x + HP[cls][1], yb = y + VP[cls][1];
                if (xa < 0 || ya < 0 || xa >= pw || ya >= ph || xb < 0 ||
                    yb < 0 || xb >= pw || yb >= ph)
                    continue;
                if (slices &&
                    (!sao_sees(d, x << sh, y << sh, xa << sh, ya << sh) ||
                     !sao_sees(d, x << sh, y << sh, xb << sh, yb << sh)))
                    continue;
                int a = src[(size_t)ya * (size_t)stride + xa];
                int b = src[(size_t)yb * (size_t)stride + xb];
                int e = 2 + (v > a) - (v < a) + (v > b) - (v < b);
                idx = e == 2 ? 0 : e < 2 ? e + 1 : e;
            }
            dst[(size_t)y * (size_t)stride + x] =
                (uint16_t)hevc_clip(v + val[idx], 0, max);
        }
}

void hevc_sao_picture(struct hevc_dec *d)
{
    const struct hevc_sps *s = d->active;
    int any = 0;
    for (int i = 0; i < s->ctb_w * s->ctb_h && !any; i++)
        any = d->sao[i].type[0] | d->sao[i].type[1] | d->sao[i].type[2];
    if (!any)
        return;
    for (int c = 0; c < 3; c++)
        memcpy(d->filt[c], d->cur->plane[c],
               (size_t)(s->width >> (c ? 1 : 0)) *
                   (size_t)(s->height >> (c ? 1 : 0)) * sizeof(uint16_t));
    for (int ry = 0; ry < s->ctb_h; ry++)
        for (int rx = 0; rx < s->ctb_w; rx++)
            for (int c = 0; c < 3; c++)
                sao_ctb(d, rx, ry, c);
}
