/* SPDX-License-Identifier: GPL-3.0-or-later
   Copyright (C) 2026 Maurizio Cammalleri */
/*
 * h264_mv.c - what a macroblock's syntax means before its samples
 * (h264.h): the shapes its type names (Tables 7-13, 7-14, 7-17, 7-18), its
 * intra 4x4 and 8x8 modes from the neighbours' (8.3.1.1, 8.3.2.1), and its
 * motion: each partition's vector predicted from the blocks to its left,
 * above and above right (8.4.1.3), a skipped macroblock's (8.4.1.1), and
 * the direct modes of B slices - spatial (8.4.1.2.2) and temporal
 * (8.4.1.2.3) - which read the picture after this one in display order.
 */
#include "h264.h"

#include <limits.h>
#include <string.h>

/* ---- shapes ---- */

int h264_inter_type(struct h264_syn *y, int slice_type, uint32_t t)
{
    /* the two partitions' lists of the B types 4 to 21, in pairs */
    static const uint8_t PAIR[9][2] = {{1, 1}, {2, 2}, {1, 2}, {2, 1}, {1, 3},
                                       {2, 3}, {3, 1}, {3, 2}, {3, 3}};
    if (slice_type == 0) {
        if (t > 4)
            return -1;
        y->part = t > 3 ? 3 : (int)t;
        memset(y->use, 1, 4);
        return 0;
    }
    if (t > 22)
        return -1;
    if (t == 0) {
        y->direct = 0xf;
    } else if (t < 4) {
        memset(y->use, (int)t, 4);
    } else if (t < 22) {
        const uint8_t *p = PAIR[(t - 4) / 2];
        y->part = t & 1 ? 2 : 1;
        for (int b = 0; b < 4; b++)
            y->use[b] = p[y->part == 1 ? b >> 1 : b & 1];
    } else {
        y->part = 3;
    }
    return 0;
}

int h264_sub_type(struct h264_syn *y, int b8, int slice_type, uint32_t sub)
{
    /* the B sub-types 1 to 12: lists used and shape */
    static const uint8_t B[12][2] = {{1, 0}, {2, 0}, {3, 0}, {1, 1},
                                     {1, 2}, {2, 1}, {2, 2}, {3, 1},
                                     {3, 2}, {1, 3}, {2, 3}, {3, 3}};
    if (slice_type == 0) {
        if (sub > 3)
            return -1;
        y->sub[b8] = (uint8_t)sub;
        y->use[b8] = 1;
        return 0;
    }
    if (sub > 12)
        return -1;
    if (sub == 0) {
        y->direct |= (uint8_t)(1 << b8);
        y->sub[b8] = 0;
        y->use[b8] = 0;
        return 0;
    }
    y->use[b8] = B[sub - 1][0];
    y->sub[b8] = B[sub - 1][1];
    return 0;
}

int h264_sub_parts(int sub)
{
    return sub == 0 ? 1 : sub == 3 ? 4 : 2;
}

void h264_part_rect(const struct h264_syn *y, int b, int p, int *x, int *y0,
                    int *w, int *h)
{
    if (p < 0) {
        switch (y->part) {
        case 0:
            *x = 0, *y0 = 0, *w = 4, *h = 4;
            return;
        case 1:
            *x = 0, *y0 = 2 * b, *w = 4, *h = 2;
            return;
        case 2:
            *x = 2 * b, *y0 = 0, *w = 2, *h = 4;
            return;
        default:
            *x = (b & 1) * 2, *y0 = (b >> 1) * 2, *w = 2, *h = 2;
            return;
        }
    }
    int bx = (b & 1) * 2, by = (b >> 1) * 2;
    switch (y->sub[b]) {
    case 0:
        *x = bx, *y0 = by, *w = 2, *h = 2;
        return;
    case 1:
        *x = bx, *y0 = by + p, *w = 2, *h = 1;
        return;
    case 2:
        *x = bx + p, *y0 = by, *w = 1, *h = 2;
        return;
    default:
        *x = bx + (p & 1), *y0 = by + (p >> 1), *w = 1, *h = 1;
        return;
    }
}

/* ---- neighbours ---- */

void h264_neighbours(const struct h264_dec *d, int nb[4])
{
    int a = d->mb_addr, w = d->mb_w;
    uint16_t s = d->mb[a].slice;
    nb[0] = d->mb_x > 0 ? a - 1 : -1;
    nb[1] = d->mb_y > 0 ? a - w : -1;
    nb[2] = d->mb_y > 0 && d->mb_x < w - 1 ? a - w + 1 : -1;
    nb[3] = d->mb_y > 0 && d->mb_x > 0 ? a - w - 1 : -1;
    for (int i = 0; i < 4; i++)
        if (nb[i] >= 0 && d->mb[nb[i]].slice != s)
            nb[i] = -1;
}

void h264_mb_begin(struct h264_dec *d, int addr)
{
    d->mb_addr = addr;
    d->mb_x = addr % d->mb_w;
    d->mb_y = addr / d->mb_w;
    memset(&d->mb[addr], 0, sizeof d->mb[addr]);
    d->mb[addr].slice = (uint16_t)d->sl.num;
}

/* ---- intra modes ---- */

void h264_intra_modes(struct h264_dec *d)
{
    const struct h264_syn *y = &d->syn;
    struct h264_mb *me = &d->mb[d->mb_addr];
    int nb[4];
    h264_neighbours(d, nb);
    /* a neighbour that cannot be predicted from: not of the slice, or an
       inter macroblock where intra may only read intra */
    for (int i = 0; i < 2; i++)
        if (nb[i] >= 0 && d->mb[nb[i]].kind == MB_INTER &&
            d->sl.pps->constrained_intra)
            nb[i] = -2;
    int step = y->kind == MB_I8 ? 2 : 1;
    for (int k = 0; k < (y->kind == MB_I8 ? 4 : 16); k++) {
        int x = y->kind == MB_I8 ? (k & 1) * 2 : h264_blk_x[k];
        int yy = y->kind == MB_I8 ? (k >> 1) * 2 : h264_blk_y[k];
        int ma, mb, dc = 0;
        if (x > 0)
            ma = me->ipred[yy * 4 + x - 1];
        else if (nb[0] < 0)
            ma = 2, dc = 1;
        else
            ma =
                d->mb[nb[0]].kind <= MB_I8 ? d->mb[nb[0]].ipred[yy * 4 + 3] : 2;
        if (yy > 0)
            mb = me->ipred[(yy - 1) * 4 + x];
        else if (nb[1] < 0)
            mb = 2, dc = 1;
        else
            mb = d->mb[nb[1]].kind <= MB_I8 ? d->mb[nb[1]].ipred[12 + x] : 2;
        int pred = dc ? 2 : ma < mb ? ma : mb;
        int mode = y->prev_mode[k]         ? pred
                   : y->rem_mode[k] < pred ? y->rem_mode[k]
                                           : y->rem_mode[k] + 1;
        for (int j = 0; j < step; j++)
            for (int i = 0; i < step; i++)
                me->ipred[(yy + j) * 4 + x + i] = (int8_t)mode;
    }
}

/* ---- motion ---- */

/* the place of a 4x4 block in coding order, from its column and row */
static int z_of(int x, int y)
{
    return (y >> 1) << 3 | (x >> 1) << 2 | (y & 1) << 1 | (x & 1);
}

/* The motion of the 4x4 block at (x, y) of the macroblock, -1 to 4 each
   way, as a block decoded after the one at coding place cur_z sees it:
   its reference index in list l - -2 when it cannot be read (another
   slice, outside, or not decoded yet), -1 when it has none - and its
   vector. */
static int nb_motion(const struct h264_dec *d, const int nb[4], int l, int x,
                     int y, int cur_z, int mv[2])
{
    int addr = d->mb_addr;
    mv[0] = mv[1] = 0;
    if (x >= 0 && x < 4 && y >= 0 && y < 4) {
        if (z_of(x, y) >= cur_z)
            return -2;
    } else if (y >= 4 || (x >= 4 && y >= 0)) {
        return -2;
    } else {
        addr = y < 0 ? (x < 0 ? nb[3] : x > 3 ? nb[2] : nb[1]) : nb[0];
        if (addr < 0)
            return -2;
    }
    size_t at = (size_t)addr * 16 + (size_t)((y & 3) * 4 + (x & 3));
    int r = d->cur->refi[l][at];
    if (r >= 0) {
        mv[0] = d->cur->mv[l][at][0];
        mv[1] = d->cur->mv[l][at][1];
    }
    return r;
}

/* The predicted vector of a partition of w x h blocks at (x, y) with
   reference r in list l (8.4.1.3). shape: the macroblock's, for the
   directional rules of 16x8 (1) and 8x16 (2); 0 for any other. */
static void predict(const struct h264_dec *d, const int nb[4], int l, int x,
                    int y, int w, int r, int shape, int out[2])
{
    int mva[2], mvb[2], mvc[2], z = z_of(x, y);
    int ra = nb_motion(d, nb, l, x - 1, y, z, mva);
    int rb = nb_motion(d, nb, l, x, y - 1, z, mvb);
    int rc = nb_motion(d, nb, l, x + w, y - 1, z, mvc);
    if (rc == -2)
        rc = nb_motion(d, nb, l, x - 1, y - 1, z, mvc);
    if (shape == 1 && ((y == 0 && rb == r) || (y != 0 && ra == r))) {
        const int *m = y == 0 ? mvb : mva;
        out[0] = m[0], out[1] = m[1];
        return;
    }
    if (shape == 2 && ((x == 0 && ra == r) || (x != 0 && rc == r))) {
        const int *m = x == 0 ? mva : mvc;
        out[0] = m[0], out[1] = m[1];
        return;
    }
    /* only the left one there: it is the prediction */
    if (rb == -2 && rc == -2 && ra != -2) {
        out[0] = mva[0], out[1] = mva[1];
        return;
    }
    int same = (ra == r) + (rb == r) + (rc == r);
    if (same == 1) {
        const int *m = ra == r ? mva : rb == r ? mvb : mvc;
        out[0] = m[0], out[1] = m[1];
        return;
    }
    out[0] = h264_median(mva[0], mvb[0], mvc[0]);
    out[1] = h264_median(mva[1], mvb[1], mvc[1]);
}

/* a rectangle of the macroblock's 4x4 blocks given its motion in list l */
static void store(struct h264_dec *d, int l, int x, int y, int w, int h, int r,
                  const int mv[2])
{
    struct h264_pic *p = d->cur;
    uint32_t id = r >= 0 ? d->sl.ref[l][r]->id : 0;
    for (int j = y; j < y + h; j++)
        for (int i = x; i < x + w; i++) {
            size_t at = (size_t)d->mb_addr * 16 + (size_t)(j * 4 + i);
            p->refi[l][at] = (int8_t)r;
            p->refid[l][at] = id;
            p->mv[l][at][0] = (int16_t)mv[0];
            p->mv[l][at][1] = (int16_t)mv[1];
        }
}

/* The block of the picture after this one that lies where the 4x4 at
   (x, y) does: its vector and the id of the picture it points to (0: an
   intra block, or none), and whether its own reference index was 0. */
static uint32_t colocated(const struct h264_dec *d, int x, int y, int mv[2],
                          int *ref0)
{
    const struct h264_pic *c = d->sl.ref[1][0];
    size_t at = (size_t)d->mb_addr * 16 + (size_t)(y * 4 + x);
    mv[0] = mv[1] = 0;
    *ref0 = 0;
    if (c->intra[d->mb_addr])
        return 0;
    int l = c->refi[0][at] >= 0 ? 0 : 1;
    if (c->refi[l][at] < 0)
        return 0;
    mv[0] = c->mv[l][at][0];
    mv[1] = c->mv[l][at][1];
    *ref0 = c->refi[l][at] == 0;
    return c->refid[l][at];
}

static int min_positive(int a, int b)
{
    return a >= 0 && b >= 0 ? (a < b ? a : b) : (a > b ? a : b);
}

/* the 8x8 blocks of mask predicted direct, the spatial way */
static void direct_spatial(struct h264_dec *d, const int nb[4], int mask)
{
    int ref[2], pred[2][2] = {{0, 0}, {0, 0}};
    for (int l = 0; l < 2; l++) {
        int mv[2];
        int ra = nb_motion(d, nb, l, -1, 0, 0, mv);
        int rb = nb_motion(d, nb, l, 0, -1, 0, mv);
        int rc = nb_motion(d, nb, l, 4, -1, 0, mv);
        if (rc == -2)
            rc = nb_motion(d, nb, l, -1, -1, 0, mv);
        ref[l] = min_positive(ra, min_positive(rb, rc));
        if (ref[l] < 0)
            ref[l] = -1;
    }
    if (ref[0] < 0 && ref[1] < 0) {
        ref[0] = ref[1] = 0; /* nothing around: both lists, no motion */
    } else {
        for (int l = 0; l < 2; l++)
            if (ref[l] >= 0)
                predict(d, nb, l, 0, 0, 4, ref[l], 0, pred[l]);
    }
    int whole = d->sl.sps->direct_8x8_inference;
    int still_ok = d->sl.ref[1][0]->ref == 1; /* a short-term picture */
    for (int b = 0; b < 4; b++) {
        if (!(mask >> b & 1))
            continue;
        for (int k = 0; k < (whole ? 1 : 4); k++) {
            int x = (b & 1) * 2 + (whole ? 0 : k & 1);
            int y = (b >> 1) * 2 + (whole ? 0 : k >> 1);
            /* with the inference the 8x8 reads its outer corner */
            int cx = whole ? (b & 1) * 3 : x, cy = whole ? (b >> 1) * 3 : y;
            int cmv[2], cref0;
            colocated(d, cx, cy, cmv, &cref0);
            int still = still_ok && cref0 && cmv[0] >= -1 && cmv[0] <= 1 &&
                        cmv[1] >= -1 && cmv[1] <= 1;
            for (int l = 0; l < 2; l++) {
                int zero[2] = {0, 0};
                store(d, l, x, y, whole ? 2 : 1, whole ? 2 : 1, ref[l],
                      ref[l] < 0 || (ref[l] == 0 && still) ? zero : pred[l]);
            }
        }
    }
}

static void direct_temporal(struct h264_dec *d, int mask)
{
    const struct h264_slice *s = &d->sl;
    int whole = s->sps->direct_8x8_inference;
    for (int b = 0; b < 4; b++) {
        if (!(mask >> b & 1))
            continue;
        for (int k = 0; k < (whole ? 1 : 4); k++) {
            int x = (b & 1) * 2 + (whole ? 0 : k & 1);
            int y = (b >> 1) * 2 + (whole ? 0 : k >> 1);
            int cx = whole ? (b & 1) * 3 : x, cy = whole ? (b >> 1) * 3 : y;
            int cmv[2], cref0, r0 = 0;
            uint32_t id = colocated(d, cx, cy, cmv, &cref0);
            for (int i = 0; id && i < s->n_ref[0]; i++)
                if (s->ref[0][i]->id == id) {
                    r0 = i;
                    break;
                }
            int m0[2] = {cmv[0], cmv[1]}, m1[2] = {0, 0};
            if (s->dist_scale[r0] != INT_MIN) {
                for (int c = 0; c < 2; c++) {
                    m0[c] = (s->dist_scale[r0] * cmv[c] + 128) >> 8;
                    m1[c] = m0[c] - cmv[c];
                }
            }
            int n = whole ? 2 : 1;
            store(d, 0, x, y, n, n, r0, m0);
            store(d, 1, x, y, n, n, 0, m1);
        }
    }
}

void h264_motion(struct h264_dec *d)
{
    const struct h264_syn *y = &d->syn;
    const struct h264_slice *s = &d->sl;
    int nb[4], none[2] = {0, 0};
    h264_neighbours(d, nb);
    if (y->skip && s->type == 0) { /* P_Skip (8.4.1.1) */
        int mva[2], mvb[2], mv[2] = {0, 0};
        int ra = nb_motion(d, nb, 0, -1, 0, 0, mva);
        int rb = nb_motion(d, nb, 0, 0, -1, 0, mvb);
        if (!(ra == -2 || rb == -2 || (ra == 0 && !mva[0] && !mva[1]) ||
              (rb == 0 && !mvb[0] && !mvb[1])))
            predict(d, nb, 0, 0, 0, 4, 0, 0, mv);
        store(d, 0, 0, 0, 4, 4, 0, mv);
        store(d, 1, 0, 0, 4, 4, -1, none);
        return;
    }
    /* what is not direct first, list by list in coding order: a direct
       8x8 does not predict from this macroblock's other blocks, and they
       do not from it */
    for (int l = 0; l < 2; l++)
        store(d, l, 0, 0, 4, 4, -1, none);
    if (y->direct) {
        if (s->direct_spatial)
            direct_spatial(d, nb, y->direct);
        else
            direct_temporal(d, y->direct);
    }
    int parts = y->part == 0 ? 1 : y->part == 3 ? 4 : 2;
    for (int p = 0; p < parts && y->direct != 0xf; p++) {
        int b8 = y->part == 1 ? 2 * p : p;
        if (y->direct >> b8 & 1)
            continue;
        int subs = y->part == 3 ? h264_sub_parts(y->sub[p]) : 1;
        for (int q = 0; q < subs; q++) {
            int x, y0, w, h;
            h264_part_rect(y, p, y->part == 3 ? q : -1, &x, &y0, &w, &h);
            for (int l = 0; l < 2; l++) {
                if (!(y->use[b8] >> l & 1))
                    continue;
                int r = y->ref[l][b8], mv[2];
                if (r >= s->n_ref[l])
                    r = 0;
                predict(d, nb, l, x, y0, w, r, y->part == 3 ? 0 : y->part, mv);
                mv[0] += y->mvd[l][y0 * 4 + x][0];
                mv[1] += y->mvd[l][y0 * 4 + x][1];
                store(d, l, x, y0, w, h, r, mv);
            }
        }
    }
}

/* ---- a macroblock's start and end ---- */

void h264_syn_skip(struct h264_dec *d)
{
    struct h264_syn *y = &d->syn;
    memset(y, 0, sizeof *y);
    y->kind = MB_INTER;
    y->skip = 1;
    if (d->sl.type == 1)
        y->direct = 0xf;
    else
        memset(y->use, 1, 4);
}

void h264_mb_finish(struct h264_dec *d)
{
    const struct h264_syn *y = &d->syn;
    struct h264_mb *me = &d->mb[d->mb_addr];
    const struct h264_pps *pps = d->sl.pps;
    me->kind = (uint8_t)y->kind;
    me->skip = (uint8_t)y->skip;
    me->direct = y->direct;
    me->t8 = (uint8_t)y->t8;
    /* an I_PCM macroblock counts as coded all over, to its neighbours */
    me->cbp = (uint8_t)(y->kind == MB_IPCM ? 0x2f : y->cbp);
    me->direct16 = y->kind == MB_INTER && y->direct == 0xf && y->part == 0;
    me->chroma_mode = (uint8_t)y->chroma_mode;
    d->last_dqp = 0;
    if (y->kind != MB_IPCM && (y->cbp || y->kind == MB_I16)) {
        d->qp = (d->qp + y->qp_delta + 52) % 52;
        d->last_dqp = y->qp_delta != 0;
    }
    me->dqp = (uint8_t)d->last_dqp;
    me->qp = (int8_t)(y->kind == MB_IPCM ? 0 : d->qp);
    for (int c = 0; c < 2; c++)
        me->qpc[c] = (int8_t)
            h264_qpc[h264_clip(me->qp + pps->chroma_qp_offset[c], 0, 51)];
    memset(me->ipred, 2, sizeof me->ipred);
    d->cur->intra[d->mb_addr] = y->kind != MB_INTER;
    if (y->kind == MB_INTER) {
        h264_motion(d);
    } else {
        int none[2] = {0, 0};
        for (int l = 0; l < 2; l++)
            for (int j = 0; j < 16; j++) {
                size_t at = (size_t)d->mb_addr * 16 + (size_t)j;
                d->cur->refi[l][at] = -1;
                d->cur->refid[l][at] = 0;
                d->cur->mv[l][at][0] = (int16_t)none[0];
                d->cur->mv[l][at][1] = (int16_t)none[1];
            }
        if (y->kind == MB_I4 || y->kind == MB_I8)
            h264_intra_modes(d);
    }
    h264_reconstruct(d);
}
