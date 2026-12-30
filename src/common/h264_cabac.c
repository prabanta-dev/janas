/* SPDX-License-Identifier: GPL-3.0-or-later
   Copyright (C) 2026 Maurizio Cammalleri */
/*
 * h264_cabac.c - a slice's macroblocks in H.264's arithmetic code (9.3,
 * h264.h): the decoding engine - a range, an offset, and for every context
 * a probability state that follows what it decodes - and each syntax
 * element's binarization and choice of context, which mostly asks the
 * macroblocks to the left and above what they were (9.3.3.1.1). Read a
 * bit at a time from the slice's reader: simple before fast.
 */
#include "h264.h"

#include <string.h>

#include "h264_tables.h"

/* ---- the engine ---- */

static void engine_start(struct h264_dec *d)
{
    d->cabac.range = 510;
    d->cabac.offset = br_bits(&d->br, 9);
}

static void contexts_init(struct h264_dec *d)
{
    const struct h264_slice *s = &d->sl;
    const int8_t(*mn)[2] =
        h264_cabac_mn[s->type == 2 ? 0 : 1 + s->cabac_init_idc];
    for (int i = 0; i < 1024; i++) {
        int pre = h264_clip(((mn[i][0] * s->qp) >> 4) + mn[i][1], 1, 126);
        d->cabac.state[i] =
            (uint8_t)(pre <= 63 ? (63 - pre) << 1 : (pre - 64) << 1 | 1);
    }
}

static void renorm(struct h264_dec *d)
{
    struct h264_cabac *c = &d->cabac;
    while (c->range < 256) {
        c->range <<= 1;
        c->offset = c->offset << 1 | br_bit(&d->br);
    }
}

/* a bin with the context ctx */
static int dd(struct h264_dec *d, int ctx)
{
    struct h264_cabac *c = &d->cabac;
    int st = c->state[ctx] >> 1, mps = c->state[ctx] & 1, bin;
    uint32_t lps = h264_range_lps[st][c->range >> 6 & 3];
    c->range -= lps;
    if (c->offset >= c->range) {
        bin = !mps;
        c->offset -= c->range;
        c->range = lps;
        if (st == 0)
            mps = !mps;
        st = h264_trans_lps[st];
    } else {
        bin = mps;
        if (st < 62)
            st++;
    }
    c->state[ctx] = (uint8_t)(st << 1 | mps);
    renorm(d);
    return bin;
}

static int bypass(struct h264_dec *d)
{
    struct h264_cabac *c = &d->cabac;
    c->offset = c->offset << 1 | br_bit(&d->br);
    if (c->offset >= c->range) {
        c->offset -= c->range;
        return 1;
    }
    return 0;
}

static int terminate(struct h264_dec *d)
{
    struct h264_cabac *c = &d->cabac;
    c->range -= 2;
    if (c->offset >= c->range)
        return 1;
    renorm(d);
    return 0;
}

/* ---- neighbours ---- */

struct around {
    const struct h264_mb *a, *b; /* left, above; NULL: not of the slice */
};

static struct around around(const struct h264_dec *d)
{
    int nb[4];
    h264_neighbours(d, nb);
    return (struct around){nb[0] >= 0 ? &d->mb[nb[0]] : NULL,
                           nb[1] >= 0 ? &d->mb[nb[1]] : NULL};
}

/* ---- the macroblock's type ---- */

/* an intra type after its first bin said it is not I_NxN: 25 for I_PCM,
   else 1 to 24; base: the context of the bin after the terminating one */
static int intra16_type(struct h264_dec *d, int base, int in_i_slice)
{
    if (terminate(d))
        return 25;
    int luma = dd(d, base), chroma = dd(d, base + 1);
    if (chroma)
        chroma = 1 + dd(d, base + 1 + in_i_slice);
    /* the mode's two bins: contexts of their own in an I slice, one for
       both elsewhere */
    int pred = dd(d, base + 2 + in_i_slice) << 1;
    pred |= dd(d, base + 2 + 2 * in_i_slice);
    return 1 + pred + 4 * chroma + 12 * luma;
}

/* mb_type as the variable-length code numbers it, for the slice's type */
static int mb_type(struct h264_dec *d, const struct around *n)
{
    const struct h264_slice *s = &d->sl;
    if (s->type == 2) {
        int inc = (n->a && n->a->kind != MB_I4 && n->a->kind != MB_I8) +
                  (n->b && n->b->kind != MB_I4 && n->b->kind != MB_I8);
        return dd(d, 3 + inc) ? intra16_type(d, 6, 1) : 0;
    }
    if (s->type == 0) {
        if (dd(d, 14)) /* intra */
            return 5 + (dd(d, 17) ? intra16_type(d, 18, 0) : 0);
        if (!dd(d, 15))
            return dd(d, 16) ? 3 : 0;
        return dd(d, 17) ? 1 : 2;
    }
    int inc = (n->a && !n->a->direct16) + (n->b && !n->b->direct16);
    if (!dd(d, 27 + inc))
        return 0;
    if (!dd(d, 30))
        return 1 + dd(d, 32);
    int bits = dd(d, 31) << 3;
    bits |= dd(d, 32) << 2;
    bits |= dd(d, 32) << 1;
    bits |= dd(d, 32);
    if (bits < 8)
        return bits + 3;
    if (bits == 13)
        return 23 + (dd(d, 32) ? intra16_type(d, 33, 0) : 0);
    if (bits == 14)
        return 11;
    if (bits == 15)
        return 22;
    return (bits << 1 | dd(d, 32)) - 4;
}

static int sub_type(struct h264_dec *d)
{
    if (d->sl.type == 0) {
        if (dd(d, 21))
            return 0;
        if (!dd(d, 22))
            return 1;
        return dd(d, 23) ? 2 : 3;
    }
    if (!dd(d, 36))
        return 0;
    if (!dd(d, 37))
        return 1 + dd(d, 39);
    int t = 3;
    if (dd(d, 38)) {
        if (dd(d, 39))
            return 11 + dd(d, 39);
        t += 4;
    }
    t += 2 * dd(d, 39);
    return t + dd(d, 39);
}

/* ---- motion ---- */

/* whether the 4x4 at (x, y), -1 to 3 each way, refers past the first
   picture of list l, for the context of a reference index */
static int ref_gt0(const struct h264_dec *d, const struct around *n, int l,
                   int x, int y)
{
    const struct h264_syn *s = &d->syn;
    if (x >= 0 && y >= 0) { /* this macroblock: what its syntax said */
        int b8 = (y >> 1) * 2 + (x >> 1);
        return (s->use[b8] >> l & 1) && !(s->direct >> b8 & 1) &&
               s->ref[l][b8] > 0;
    }
    const struct h264_mb *m = x < 0 ? n->a : n->b;
    if (!m || m->kind != MB_INTER || m->skip)
        return 0;
    int bx = x & 3, by = y & 3;
    if (m->direct >> ((by >> 1) * 2 + (bx >> 1)) & 1)
        return 0;
    size_t at = (size_t)(m - d->mb) * 16 + (size_t)(by * 4 + bx);
    return d->cur->refi[l][at] > 0;
}

static int ref_index(struct h264_dec *d, const struct around *n, int l, int x,
                     int y)
{
    int ctx = ref_gt0(d, n, l, x - 1, y) + 2 * ref_gt0(d, n, l, x, y - 1);
    int r = 0;
    while (dd(d, 54 + ctx)) {
        ctx = (ctx >> 2) + 4;
        if (++r >= 32)
            return -1;
    }
    return r;
}

/* |mvd| of the 4x4 at (x, y) as kept for the contexts */
static int mvd_abs(const struct h264_dec *d, const struct around *n, int l,
                   int x, int y, int comp)
{
    const struct h264_mb *m = x < 0 ? n->a : y < 0 ? n->b : &d->mb[d->mb_addr];
    return m ? m->mvd[l][(y & 3) * 4 + (x & 3)][comp] : 0;
}

/* one component of a vector difference; sum: the neighbours' sizes */
static int mvd_comp(struct h264_dec *d, int base, int sum)
{
    if (!dd(d, base + (sum < 3 ? 0 : sum > 32 ? 2 : 1)))
        return 0;
    int v = 1, ctx = base + 3;
    while (v < 9 && dd(d, ctx)) {
        if (v < 4)
            ctx++;
        v++;
    }
    if (v >= 9) {
        int k = 3;
        while (bypass(d) && k < 24) {
            v += 1 << k;
            k++;
        }
        while (k--)
            v += bypass(d) << k;
    }
    return bypass(d) ? -v : v;
}

static int read_inter(struct h264_dec *d, const struct around *n, int p8ref0)
{
    struct h264_syn *y = &d->syn;
    struct h264_mb *me = &d->mb[d->mb_addr];
    const struct h264_slice *s = &d->sl;
    if (y->part == 3)
        for (int i = 0; i < 4; i++)
            if (h264_sub_type(y, i, s->type, (uint32_t)sub_type(d)) != 0)
                return -1;
    int parts = y->part == 0 ? 1 : y->part == 3 ? 4 : 2;
    for (int l = 0; l < 2; l++)
        for (int p = 0; p < parts; p++) {
            int b8 = y->part == 1 ? 2 * p : p, x, y0, w, h;
            if (!(y->use[b8] >> l & 1) || (y->direct >> b8 & 1))
                continue;
            h264_part_rect(y, p, -1, &x, &y0, &w, &h);
            int r = s->n_ref[l] > 1 && !p8ref0 ? ref_index(d, n, l, x, y0) : 0;
            if (r < 0 || r >= s->n_ref[l])
                return -1;
            for (int q = 0; q < 4; q++)
                if ((q & 1) * 2 >= x && (q & 1) * 2 < x + w &&
                    (q >> 1) * 2 >= y0 && (q >> 1) * 2 < y0 + h)
                    y->ref[l][q] = (int8_t)r;
        }
    for (int l = 0; l < 2; l++)
        for (int p = 0; p < parts; p++) {
            int b8 = y->part == 1 ? 2 * p : p;
            if (!(y->use[b8] >> l & 1) || (y->direct >> b8 & 1))
                continue;
            int subs = y->part == 3 ? h264_sub_parts(y->sub[p]) : 1;
            for (int q = 0; q < subs; q++) {
                int x, y0, w, h, v[2];
                h264_part_rect(y, p, y->part == 3 ? q : -1, &x, &y0, &w, &h);
                for (int c = 0; c < 2; c++)
                    v[c] = mvd_comp(d, c ? 47 : 40,
                                    mvd_abs(d, n, l, x - 1, y0, c) +
                                        mvd_abs(d, n, l, x, y0 - 1, c));
                for (int j = y0; j < y0 + h; j++)
                    for (int i = x; i < x + w; i++)
                        for (int c = 0; c < 2; c++) {
                            int a = v[c] < 0 ? -v[c] : v[c];
                            y->mvd[l][j * 4 + i][c] = (int16_t)v[c];
                            me->mvd[l][j * 4 + i][c] =
                                (uint8_t)(a > 255 ? 255 : a);
                        }
            }
        }
    return 0;
}

/* ---- the coded block pattern, the quantizer ---- */

static int read_cbp(struct h264_dec *d, const struct around *n)
{
    int cbp = 0;
    for (int b = 0; b < 4; b++) {
        /* a neighbouring 8x8 without coefficients raises the context */
        int ca =
            b & 1 ? !(cbp >> (b - 1) & 1) : n->a && !(n->a->cbp >> (b + 1) & 1);
        int cb =
            b & 2 ? !(cbp >> (b - 2) & 1) : n->b && !(n->b->cbp >> (b + 2) & 1);
        cbp |= dd(d, 73 + ca + 2 * cb) << b;
    }
    int ca = n->a && (n->a->cbp >> 4) != 0, cb = n->b && (n->b->cbp >> 4) != 0;
    if (dd(d, 77 + ca + 2 * cb)) {
        ca = n->a && (n->a->cbp >> 4) == 2;
        cb = n->b && (n->b->cbp >> 4) == 2;
        cbp |= (1 + dd(d, 77 + 4 + ca + 2 * cb)) << 4;
    }
    return cbp;
}

static int read_dqp(struct h264_dec *d)
{
    int v = 0, ctx = 60 + (d->last_dqp != 0);
    while (dd(d, ctx)) {
        ctx = 60 + 2 + (v > 0);
        if (++v > 102)
            return 1000;
    }
    return v & 1 ? (v + 1) >> 1 : -(v >> 1);
}

/* ---- the residual ---- */

/* A block's coded_block_flag context: what the blocks to its left and
   above said. Outside the slice an intra macroblock counts them coded. */
static int cbf_inc(const struct h264_dec *d, const struct around *n, int bit_a,
                   int bit_b, int in_a, int in_b, int dc)
{
    const struct h264_mb *me = &d->mb[d->mb_addr];
    int intra = d->syn.kind != MB_INTER, c[2];
    for (int k = 0; k < 2; k++) {
        const struct h264_mb *m = (k ? in_b : in_a) ? me : k ? n->b : n->a;
        int bit = k ? bit_b : bit_a;
        c[k] = !m                   ? intra
               : m->kind == MB_IPCM ? 1
               : dc                 ? m->dc_coded >> bit & 1
                                    : (int)(m->cbf >> bit & 1);
    }
    return c[0] + 2 * c[1];
}

/* A block of max coefficients (4, 15, 16 or 64) of category cat into coef
   in coding order; inc: its coded_block_flag's context (none for 64).
   How many are not zero. */
static int residual(struct h264_dec *d, int32_t *coef, int cat, int max,
                    int inc)
{
    static const int16_t CBF[5] = {0, 4, 8, 12, 16};
    static const int16_t SIG[6] = {105, 120, 134, 149, 152, 402};
    static const int16_t LAST[6] = {166, 181, 195, 210, 213, 417};
    static const int16_t ABS[6] = {227, 237, 247, 257, 266, 426};
    uint8_t sig[64];
    if (cat != 5 && !dd(d, 85 + CBF[cat] + inc))
        return 0;
    int n = max, i;
    memset(sig, 0, sizeof sig);
    for (i = 0; i < n - 1; i++) {
        int si = cat == 5 ? h264_sig8[i] : cat == 3 ? (i < 2 ? i : 2) : i;
        if (!dd(d, SIG[cat] + si))
            continue;
        sig[i] = 1;
        int li = cat == 5 ? h264_last8[i] : cat == 3 ? (i < 2 ? i : 2) : i;
        if (dd(d, LAST[cat] + li)) {
            n = i + 1;
            break;
        }
    }
    if (i == max - 1)
        sig[max - 1] = 1; /* never the last said: the final one is */
    int eq1 = 0, gt1 = 0, count = 0;
    for (i = n - 1; i >= 0; i--) {
        if (!sig[i])
            continue;
        int32_t v = 1;
        if (!dd(d, ABS[cat] + (gt1 ? 0 : eq1 < 3 ? 1 + eq1 : 4))) {
            eq1++;
        } else {
            int cap = 4 - (cat == 3);
            int ctx = ABS[cat] + 5 + (gt1 < cap ? gt1 : cap);
            v = 2;
            while (v < 15 && dd(d, ctx))
                v++;
            if (v >= 15) {
                int k = 0;
                while (bypass(d) && k < 20) {
                    v += 1 << k;
                    k++;
                }
                while (k--)
                    v += bypass(d) << k;
            }
            gt1++;
        }
        coef[i] = bypass(d) ? -v : v;
        count++;
    }
    return count;
}

static void read_residual(struct h264_dec *d, const struct around *n)
{
    struct h264_syn *y = &d->syn;
    struct h264_mb *me = &d->mb[d->mb_addr];
    if (y->kind == MB_I16)
        me->dc_coded |=
            residual(d, y->dc16, 0, 16, cbf_inc(d, n, 0, 0, 0, 0, 1)) > 0;
    for (int b8 = 0; b8 < 4; b8++) {
        if (!(y->cbp >> b8 & 1))
            continue;
        if (y->t8) {
            int c = residual(d, &y->luma[64 * b8], 5, 64, 0);
            for (int k = 0; k < 4; k++) {
                int r = ((b8 >> 1) * 2 + (k >> 1)) * 4 + (b8 & 1) * 2 + (k & 1);
                me->nnz[r] = (uint8_t)(c > 16 ? 16 : c);
                me->cbf |= 1u << r;
            }
            continue;
        }
        for (int k = 0; k < 4; k++) {
            int blk = 4 * b8 + k, x = h264_blk_x[blk], yy = h264_blk_y[blk];
            int r = yy * 4 + x, ac = y->kind == MB_I16;
            int inc = cbf_inc(d, n, x ? r - 1 : r + 3, yy ? r - 4 : r + 12,
                              x > 0, yy > 0, 0);
            int c = residual(d, &y->luma[16 * blk + ac], ac ? 1 : 2,
                             ac ? 15 : 16, inc);
            me->nnz[r] = (uint8_t)c;
            me->cbf |= (uint32_t)(c > 0) << r;
        }
    }
    if (y->cbp & 0x30)
        for (int c = 0; c < 2; c++)
            me->dc_coded |=
                (uint8_t)((residual(d, y->cdc[c], 3, 4,
                                    cbf_inc(d, n, 1 + c, 1 + c, 0, 0, 1)) > 0)
                          << (1 + c));
    if (y->cbp & 0x20)
        for (int c = 0; c < 2; c++)
            for (int k = 0; k < 4; k++) {
                int bit = 16 + 4 * c + k;
                int inc = cbf_inc(d, n, k & 1 ? bit - 1 : bit + 1,
                                  k & 2 ? bit - 2 : bit + 2, k & 1, k & 2, 0);
                int cnt = residual(d, &y->cac[c][k][1], 4, 15, inc);
                me->nnz[16 + 4 * c + k] = (uint8_t)cnt;
                me->cbf |= (uint32_t)(cnt > 0) << bit;
            }
}

/* ---- a macroblock ---- */

static int macroblock(struct h264_dec *d, const struct around *n)
{
    struct h264_syn *y = &d->syn;
    struct h264_mb *me = &d->mb[d->mb_addr];
    const struct h264_slice *s = &d->sl;
    memset(y, 0, sizeof *y);
    int t = mb_type(d, n), p8ref0 = 0;
    if (s->type != 2) {
        int inter = s->type == 0 ? 5 : 23;
        if (t < inter) {
            y->kind = MB_INTER;
            if (h264_inter_type(y, s->type, (uint32_t)t) != 0)
                return -1;
        } else {
            t -= inter;
        }
    }
    if (y->kind != MB_INTER) {
        y->kind = t == 0 ? MB_I4 : t == 25 ? MB_IPCM : MB_I16;
        if (y->kind == MB_I16) {
            y->i16_mode = (t - 1) % 4;
            y->cbp = ((t - 1) / 4 % 3) << 4 | (t > 12 ? 15 : 0);
        }
    }
    if (y->kind == MB_IPCM) {
        /* the samples as bytes, from the next whole byte; the engine
           starts again after them */
        struct h264_br *b = &d->br;
        while (!br_aligned(b))
            br_skip(b, 1);
        for (int i = 0; i < 384; i++)
            y->pcm[i] = (uint8_t)br_bits(b, 8);
        memset(me->nnz, 16, sizeof me->nnz);
        engine_start(d);
        return b->over ? -1 : 0;
    }
    if (y->kind == MB_I4) {
        if (s->pps->transform8x8 &&
            dd(d, 399 + (n->a && n->a->t8) + (n->b && n->b->t8))) {
            y->kind = MB_I8;
            y->t8 = 1;
        }
        for (int i = 0; i < (y->t8 ? 4 : 16); i++) {
            y->prev_mode[i] = (int8_t)dd(d, 68);
            if (!y->prev_mode[i]) {
                int r = dd(d, 69);
                r |= dd(d, 69) << 1;
                y->rem_mode[i] = (int8_t)(r | dd(d, 69) << 2);
            }
        }
    }
    if (y->kind != MB_INTER) {
        int ca = n->a && n->a->kind != MB_INTER && n->a->kind != MB_IPCM &&
                 n->a->chroma_mode != 0;
        int cb = n->b && n->b->kind != MB_INTER && n->b->kind != MB_IPCM &&
                 n->b->chroma_mode != 0;
        if (dd(d, 64 + ca + cb))
            y->chroma_mode = dd(d, 67) ? (dd(d, 67) ? 3 : 2) : 1;
    } else if (!(y->direct == 0xf && y->part == 0)) {
        p8ref0 = 0; /* the arithmetic code has no P_8x8ref0 */
        if (read_inter(d, n, p8ref0) != 0)
            return -1;
    }
    if (y->kind != MB_I16) {
        y->cbp = read_cbp(d, n);
        int small = 0;
        for (int i = 0; i < 4 && y->kind == MB_INTER; i++)
            small |= (y->direct >> i & 1) ? !s->sps->direct_8x8_inference
                                          : y->part == 3 && y->sub[i] != 0;
        if (y->kind == MB_INTER && (y->cbp & 15) && s->pps->transform8x8 &&
            !small)
            y->t8 = dd(d, 399 + (n->a && n->a->t8) + (n->b && n->b->t8));
    }
    /* what the neighbours' contexts read of this macroblock while its
       residual is decoded */
    me->cbp = (uint8_t)y->cbp;
    if (y->cbp || y->kind == MB_I16) {
        y->qp_delta = read_dqp(d);
        if (y->qp_delta < -26 || y->qp_delta > 25)
            return -1;
        read_residual(d, n);
    }
    return d->br.over ? -1 : 0;
}

int h264_cabac_slice_data(struct h264_dec *d)
{
    struct h264_br *b = &d->br;
    const struct h264_slice *s = &d->sl;
    int total = d->mb_w * d->mb_h, addr = s->first_mb;
    while (!br_aligned(b))
        br_skip(b, 1);
    contexts_init(d);
    engine_start(d);
    for (;;) {
        if (addr >= total)
            return h264_fail(d, "more macroblocks than the picture has");
        h264_mb_begin(d, addr);
        struct around n = around(d);
        int skip = 0;
        if (s->type != 2)
            skip = dd(d, (s->type == 0 ? 11 : 24) + (n.a && !n.a->skip) +
                             (n.b && !n.b->skip));
        if (skip)
            h264_syn_skip(d);
        else if (macroblock(d, &n) != 0)
            return h264_fail(d, "a broken macroblock (%d)", addr);
        h264_mb_finish(d);
        addr++;
        if (terminate(d))
            return 0;
        if (b->over)
            return h264_fail(d, "a slice cut short");
    }
}
