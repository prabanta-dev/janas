/* SPDX-License-Identifier: GPL-3.0-or-later
   Copyright (C) 2026 Maurizio Cammalleri */
/*
 * hevc_ctu.c - a slice segment's data (7.3.8, hevc.h): its coding tree
 * units one after the other, each a quadtree of coding units; a coding
 * unit's prediction - intra modes, or the motion of its prediction blocks
 * - and its transform tree, whose blocks are predicted and given their
 * residual as they are read. The syntax elements' binarizations and
 * contexts are 9.3.3 and 9.3.4.2's.
 */
#include "hevc.h"

#include <string.h>

int hevc_avail(const struct hevc_dec *d, int x, int y, int xn, int yn)
{
    const struct hevc_sps *s = d->active;
    if (xn < 0 || yn < 0 || xn >= s->width || yn >= s->height)
        return 0;
    int k = s->log2_min_tb;
    if (d->tb_zs[(yn >> k) * s->tb_w + (xn >> k)] >
        d->tb_zs[(y >> k) * s->tb_w + (x >> k)])
        return 0;
    int ctb = (yn >> s->log2_ctb) * s->ctb_w + (xn >> s->log2_ctb);
    int cur = (y >> s->log2_ctb) * s->ctb_w + (x >> s->log2_ctb);
    return d->ctb_slice_addr[ctb] == d->sl.slice_addr &&
           d->ctb_tile[ctb] == d->ctb_tile[cur];
}

/* ---- what is kept of the blocks ---- */

/* every 4x4 block of a rectangle */
#define EACH_BLK(d, x, y, w, h, b)                                             \
    for (int by_ = (y) >> 2; by_ < ((y) + (h)) >> 2; by_++)                    \
        for (struct hevc_blk *b =                                              \
                 &(d)->blk[by_ * (d)->active->min_w + ((x) >> 2)],             \
                             *be_ = b + ((w) >> 2);                            \
             b < be_; b++)

/* the left and top sides of a rectangle marked as edges of that kind */
static void mark_edges(struct hevc_dec *d, int x, int y, int w, int h, int v,
                       int hz)
{
    EACH_BLK(d, x, y, 4, h, b) b->flags |= (uint8_t)v;
    EACH_BLK(d, x, y, w, 4, b) b->flags |= (uint8_t)hz;
}

/* ---- the quantizer (8.6.1) ---- */

/* the prediction of the group that starts at (x, y) */
static void qp_predict(struct hevc_dec *d, int x, int y)
{
    int mask = (1 << d->active->log2_ctb) - 1;
    int a = x & mask ? hevc_blk_at(d, x - 1, y)->qp : d->qp_last;
    int b = y & mask ? hevc_blk_at(d, x, y - 1)->qp : d->qp_last;
    d->qp_pred = (a + b + 1) >> 1;
}

static void qp_set(struct hevc_dec *d)
{
    int off = 6 * (d->active->bit_depth - 8);
    d->qp = ((d->qp_pred + d->qp_delta + 52 + 2 * off) % (52 + off)) - off;
}

static int delta_qp(struct hevc_dec *d)
{
    if (!d->sl.pps->cu_qp_delta || d->qp_delta_coded)
        return 0;
    d->qp_delta_coded = 1;
    int v = 0;
    while (v < 5 && hevc_bin(d, CTX_QP_DELTA + (v ? 1 : 0)))
        v++;
    if (v == 5) { /* the rest in the Exp-Golomb code of order 0 */
        int k = 0;
        while (k < 16 && hevc_bypass(d))
            v += 1 << k++;
        v += (int)hevc_bypass_bits(d, k);
    }
    if (v && hevc_bypass(d))
        v = -v;
    int off = 6 * (d->active->bit_depth - 8);
    if (v < -(26 + off / 2) || v > 25 + off / 2)
        return hevc_fail(d, "a broken HEVC slice (quantizer)");
    d->qp_delta = v;
    qp_set(d);
    return 0;
}

/* ---- sample adaptive offset (7.3.8.3) ---- */

static void sao_syntax(struct hevc_dec *d, int rx, int ry)
{
    const struct hevc_sps *s = d->active;
    const struct hevc_slice *sl = &d->sl;
    struct hevc_sao *o = &d->sao[d->ctb_addr];
    const uint16_t *tile = d->ctb_tile + d->ctb_addr;
    if (rx > 0 && d->ctb_addr > sl->slice_addr && tile[0] == tile[-1] &&
        hevc_bin(d, CTX_SAO_MERGE)) {
        *o = o[-1];
        return;
    }
    if (ry > 0 && d->ctb_addr - s->ctb_w >= sl->slice_addr &&
        tile[0] == tile[-s->ctb_w] && hevc_bin(d, CTX_SAO_MERGE)) {
        *o = o[-s->ctb_w];
        return;
    }
    for (int c = 0; c < 3; c++) {
        if (!(c ? sl->sao_chroma : sl->sao_luma))
            continue;
        int depth = c ? s->bit_depth_c : s->bit_depth;
        if (c == 2) {
            o->type[2] = o->type[1];
            o->eo[2] = o->eo[1];
        } else {
            o->type[c] = 0;
            if (hevc_bin(d, CTX_SAO_TYPE))
                o->type[c] = hevc_bypass(d) ? 2 : 1;
        }
        if (!o->type[c])
            continue;
        int max = (1 << ((depth < 10 ? depth : 10) - 5)) - 1, abs[4];
        for (int i = 0; i < 4; i++) {
            abs[i] = 0;
            while (abs[i] < max && hevc_bypass(d))
                abs[i]++;
        }
        if (o->type[c] == 1) {
            for (int i = 0; i < 4; i++)
                if (abs[i] && hevc_bypass(d))
                    abs[i] = -abs[i];
            o->band[c] = (uint8_t)hevc_bypass_bits(d, 5);
        } else {
            if (c < 2)
                o->eo[c] = (uint8_t)hevc_bypass_bits(d, 2);
            abs[2] = -abs[2];
            abs[3] = -abs[3];
        }
        for (int i = 0; i < 4; i++)
            o->off[c][i] = (int16_t)abs[i];
    }
}

/* ---- intra modes (8.4.2, 8.4.3) ---- */

/* the luma mode of the block at (x, y): prev says which of the three
   most probable ones (0-2), else rem among the others */
static int luma_mode(struct hevc_dec *d, int x, int y, int prev, int rem)
{
    int a = 1, b = 1, ctb_top = y >> d->active->log2_ctb << d->active->log2_ctb;
    if (hevc_avail(d, x, y, x - 1, y) &&
        hevc_blk_at(d, x - 1, y)->pred == HEVC_INTRA)
        a = hevc_blk_at(d, x - 1, y)->ipm;
    if (y - 1 >= ctb_top && hevc_avail(d, x, y, x, y - 1) &&
        hevc_blk_at(d, x, y - 1)->pred == HEVC_INTRA)
        b = hevc_blk_at(d, x, y - 1)->ipm;
    int c[3];
    if (a == b) {
        if (a < 2) {
            c[0] = 0;
            c[1] = 1;
            c[2] = 26;
        } else {
            c[0] = a;
            c[1] = 2 + ((a + 29) % 32);
            c[2] = 2 + ((a - 2 + 1) % 32);
        }
    } else {
        c[0] = a;
        c[1] = b;
        c[2] = a != 0 && b != 0 ? 0 : a != 1 && b != 1 ? 1 : 26;
    }
    if (prev >= 0)
        return c[prev];
    for (int i = 0; i < 2; i++)
        for (int j = i + 1; j < 3; j++)
            if (c[i] > c[j]) {
                int t = c[i];
                c[i] = c[j];
                c[j] = t;
            }
    for (int i = 0; i < 3; i++)
        if (rem >= c[i])
            rem++;
    return rem;
}

static void intra_modes(struct hevc_dec *d)
{
    struct hevc_cu *cu = &d->cu;
    int n = cu->part == 3 ? 4 : 1, size = 1 << cu->log2;
    int half = n == 4 ? size / 2 : size, prev[4], rem[4];
    for (int i = 0; i < n; i++)
        prev[i] = hevc_bin(d, CTX_PREV_INTRA);
    for (int i = 0; i < n; i++) {
        if (prev[i]) {
            prev[i] = hevc_bypass(d) ? 1 + hevc_bypass(d) : 0;
            rem[i] = 0;
        } else {
            prev[i] = -1;
            rem[i] = (int)hevc_bypass_bits(d, 5);
        }
    }
    for (int i = 0; i < n; i++) {
        int x = cu->x + (i & 1) * half, y = cu->y + (i >> 1) * half;
        cu->ipm[i] = luma_mode(d, x, y, prev[i], rem[i]);
        EACH_BLK(d, x, y, half, half, b) b->ipm = (uint8_t)cu->ipm[i];
    }
    static const uint8_t LISTED[4] = {0, 26, 10, 1};
    if (!hevc_bin(d, CTX_CHROMA_MODE)) {
        cu->ipm_c = cu->ipm[0];
    } else {
        cu->ipm_c = LISTED[hevc_bypass_bits(d, 2)];
        if (cu->ipm_c == cu->ipm[0])
            cu->ipm_c = 34;
    }
}

/* ---- PCM samples (7.3.8.7) ---- */

static void pcm_samples(struct hevc_dec *d)
{
    const struct hevc_sps *s = d->active;
    const struct hevc_cu *cu = &d->cu;
    while (!br_aligned(&d->br))
        br_skip(&d->br, 1);
    for (int c = 0; c < 3; c++) {
        int sh = c ? 1 : 0, n = 1 << (cu->log2 - sh);
        int bits = c ? s->pcm_bits_c : s->pcm_bits;
        int up = (c ? s->bit_depth_c : s->bit_depth) - bits;
        uint16_t *p = d->cur->plane[c] +
                      (size_t)(cu->y >> sh) * (size_t)d->cur->stride[c] +
                      (cu->x >> sh);
        for (int y = 0; y < n; y++, p += d->cur->stride[c])
            for (int x = 0; x < n; x++)
                p[x] = (uint16_t)(br_bits(&d->br, bits) << up);
    }
    hevc_cabac_start(d);
}

/* ---- prediction units (7.3.8.6) ---- */

static int merge_idx(struct hevc_dec *d)
{
    int max = d->sl.max_merge, v = 0;
    if (max > 1 && hevc_bin(d, CTX_MERGE_IDX))
        for (v = 1; v < max - 1 && hevc_bypass(d); v++)
            ;
    return v;
}

static int ref_idx(struct hevc_dec *d, int n)
{
    int v = 0;
    while (v < n - 1 && (v < 2 ? hevc_bin(d, CTX_REF_IDX + v) : hevc_bypass(d)))
        v++;
    return v;
}

static void mvd_coding(struct hevc_dec *d, int mvd[2])
{
    int g0[2], g1[2] = {0, 0};
    g0[0] = hevc_bin(d, CTX_MVD0);
    g0[1] = hevc_bin(d, CTX_MVD0);
    for (int i = 0; i < 2; i++)
        if (g0[i])
            g1[i] = hevc_bin(d, CTX_MVD1);
    for (int i = 0; i < 2; i++) {
        int v = g0[i];
        if (g1[i]) { /* abs_mvd_minus2: Exp-Golomb of order 1 */
            int k = 1;
            v = 2;
            while (k < 16 && hevc_bypass(d))
                v += 1 << k++;
            v += (int)hevc_bypass_bits(d, k);
        }
        mvd[i] = g0[i] && hevc_bypass(d) ? -v : v;
    }
}

/* a prediction block read, its motion found and kept, its samples
   predicted; whether it was merged */
static int prediction_unit(struct hevc_dec *d, int x, int y, int w, int h,
                           int part, int skip)
{
    const struct hevc_slice *sl = &d->sl;
    struct hevc_pu pu = {
        .x = x, .y = y, .w = w, .h = h, .part = part, .merge = -1};
    if (skip || hevc_bin(d, CTX_MERGE_FLAG)) {
        pu.merge = merge_idx(d);
    } else {
        pu.dir = 1;
        if (sl->type == 0) {
            if (w + h != 12 && hevc_bin(d, CTX_INTER_DIR + d->cu.depth))
                pu.dir = 3;
            else
                pu.dir = hevc_bin(d, CTX_INTER_DIR + 4) ? 2 : 1;
        }
        for (int l = 0; l < 2; l++) {
            if (!(pu.dir >> l & 1))
                continue;
            pu.ref[l] = ref_idx(d, sl->n_ref[l]);
            if (!(l == 1 && sl->mvd_l1_zero && pu.dir == 3))
                mvd_coding(d, pu.mvd[l]);
            pu.mvp[l] = hevc_bin(d, CTX_MVP);
        }
    }
    struct hevc_mv m;
    hevc_motion(d, &pu, &m);
    for (int by = y >> 2; by < (y + h) >> 2; by++)
        for (int bx = x >> 2; bx < (x + w) >> 2; bx++)
            d->cur->mv[by * d->active->min_w + bx] = m;
    mark_edges(d, x, y, w, h, HEVC_PEDGE_V, HEVC_PEDGE_H);
    hevc_inter_pred(d, x, y, w, h, &m);
    return pu.merge >= 0;
}

/* a coding unit's prediction blocks by its PartMode; whether the first
   was merged */
static int prediction_units(struct hevc_dec *d, int skip)
{
    const struct hevc_cu *cu = &d->cu;
    int x = cu->x, y = cu->y, n = 1 << cu->log2, q = n / 4, merged;
    switch (cu->part) {
    case 1:
        merged = prediction_unit(d, x, y, n, n / 2, 0, 0);
        prediction_unit(d, x, y + n / 2, n, n / 2, 1, 0);
        break;
    case 2:
        merged = prediction_unit(d, x, y, n / 2, n, 0, 0);
        prediction_unit(d, x + n / 2, y, n / 2, n, 1, 0);
        break;
    case 3:
        merged = prediction_unit(d, x, y, n / 2, n / 2, 0, 0);
        prediction_unit(d, x + n / 2, y, n / 2, n / 2, 1, 0);
        prediction_unit(d, x, y + n / 2, n / 2, n / 2, 2, 0);
        prediction_unit(d, x + n / 2, y + n / 2, n / 2, n / 2, 3, 0);
        break;
    case 4:
        merged = prediction_unit(d, x, y, n, q, 0, 0);
        prediction_unit(d, x, y + q, n, n - q, 1, 0);
        break;
    case 5:
        merged = prediction_unit(d, x, y, n, n - q, 0, 0);
        prediction_unit(d, x, y + n - q, n, q, 1, 0);
        break;
    case 6:
        merged = prediction_unit(d, x, y, q, n, 0, 0);
        prediction_unit(d, x + q, y, n - q, n, 1, 0);
        break;
    case 7:
        merged = prediction_unit(d, x, y, n - q, n, 0, 0);
        prediction_unit(d, x + n - q, y, q, n, 1, 0);
        break;
    default:
        merged = prediction_unit(d, x, y, n, n, 0, skip);
    }
    return merged;
}

/* ---- the transform tree (7.3.8.8, 7.3.8.10) ---- */

/* the order a block's coefficients are read in (7.4.9.11): by the intra
   mode for the small blocks */
static int scan_of(const struct hevc_dec *d, int log2, int c, int mode)
{
    if (d->cu.pred != HEVC_INTRA || !(log2 == 2 || (log2 == 3 && c == 0)))
        return 0;
    return mode >= 6 && mode <= 14 ? 2 : mode >= 22 && mode <= 30 ? 1 : 0;
}

static int transform_unit(struct hevc_dec *d, int x0, int y0, int xb, int yb,
                          int log2, int blk, const int cbf[3])
{
    const struct hevc_cu *cu = &d->cu;
    int intra = cu->pred == HEVC_INTRA, n = 1 << log2, mode = 1;
    mark_edges(d, x0, y0, n, n, HEVC_EDGE_V, HEVC_EDGE_H);
    if (intra) {
        int half = cu->part == 3 ? 1 << (cu->log2 - 1) : 1 << cu->log2;
        mode = cu->ipm[(y0 - cu->y) / half * 2 + (x0 - cu->x) / half];
        hevc_intra_pred(d, x0, y0, log2, 0, mode);
    }
    if ((cbf[0] || cbf[1] || cbf[2]) && delta_qp(d) != 0)
        return -1;
    if (cbf[0]) {
        EACH_BLK(d, x0, y0, n, n, b) b->flags |= HEVC_CBF;
        if (hevc_residual(d, x0, y0, log2, 0, scan_of(d, log2, 0, mode)) != 0)
            return -1;
    }
    /* chroma: with its luma block, or after the fourth of four 4x4 */
    if (log2 == 2 && blk != 3)
        return 0;
    int xc = (log2 == 2 ? xb : x0) >> 1, yc = (log2 == 2 ? yb : y0) >> 1;
    int lc = log2 == 2 ? 2 : log2 - 1;
    for (int c = 1; c < 3; c++) {
        if (intra)
            hevc_intra_pred(d, xc, yc, lc, c, cu->ipm_c);
        if (cbf[c] &&
            hevc_residual(d, xc, yc, lc, c, scan_of(d, lc, c, cu->ipm_c)) != 0)
            return -1;
    }
    return 0;
}

/* up: the chroma flags of the block this one is a quarter of */
static int transform_tree(struct hevc_dec *d, int x0, int y0, int xb, int yb,
                          int log2, int depth, int blk, const int up[3])
{
    const struct hevc_sps *s = d->active;
    const struct hevc_cu *cu = &d->cu;
    int split, cbf[3] = {1, 0, 0};
    if (log2 <= s->log2_max_tb && log2 > s->log2_min_tb &&
        depth < cu->max_depth && !(cu->intra_split && depth == 0))
        split = hevc_bin(d, CTX_SPLIT_TU + 5 - log2);
    else
        split = log2 > s->log2_max_tb || (cu->intra_split && depth == 0) ||
                (s->depth_inter == 0 && cu->pred == HEVC_INTER &&
                 cu->part != 0 && depth == 0);
    for (int c = 1; c < 3; c++) {
        if (log2 == 2)
            cbf[c] = up[c]; /* the four share their parent's block */
        else if (depth == 0 || up[c])
            cbf[c] = hevc_bin(d, CTX_CBF_CHROMA + depth);
    }
    if (split) {
        int h = 1 << (log2 - 1);
        for (int i = 0; i < 4; i++)
            if (transform_tree(d, x0 + (i & 1) * h, y0 + (i >> 1) * h, x0, y0,
                               log2 - 1, depth + 1, i, cbf) != 0)
                return -1;
        return 0;
    }
    if (cu->pred == HEVC_INTRA || depth != 0 || cbf[1] || cbf[2])
        cbf[0] = hevc_bin(d, CTX_CBF_LUMA + (depth == 0));
    return transform_unit(d, x0, y0, xb, yb, log2, blk, cbf);
}

/* ---- coding units (7.3.8.5) ---- */

static int part_mode(struct hevc_dec *d)
{
    const struct hevc_cu *cu = &d->cu;
    const struct hevc_sps *s = d->active;
    if (cu->pred == HEVC_INTRA)
        return hevc_bin(d, CTX_PART_MODE) ? 0 : 3;
    if (hevc_bin(d, CTX_PART_MODE))
        return 0;
    if (cu->log2 == s->log2_min_cb) {
        if (hevc_bin(d, CTX_PART_MODE + 1))
            return 1;
        if (cu->log2 == 3)
            return 2;
        return hevc_bin(d, CTX_PART_MODE + 2) ? 2 : 3;
    }
    int horizontal = hevc_bin(d, CTX_PART_MODE + 1);
    if (!s->amp || hevc_bin(d, CTX_PART_MODE + 3))
        return horizontal ? 1 : 2;
    int second = hevc_bypass(d);
    return horizontal ? 4 + second : 6 + second;
}

static int coding_unit(struct hevc_dec *d, int x0, int y0, int log2, int depth)
{
    const struct hevc_sps *s = d->active;
    const struct hevc_slice *sl = &d->sl;
    struct hevc_cu *cu = &d->cu;
    int n = 1 << log2, skip = 0, pcm = 0, merged = 0;
    memset(cu, 0, sizeof *cu);
    cu->x = x0;
    cu->y = y0;
    cu->log2 = log2;
    cu->depth = depth;
    cu->pred = HEVC_INTRA;
    cu->bypass = sl->pps->transquant_bypass && hevc_bin(d, CTX_BYPASS_FLAG);
    if (sl->type != 2) {
        int inc = (hevc_avail(d, x0, y0, x0 - 1, y0) &&
                   hevc_blk_at(d, x0 - 1, y0)->flags & HEVC_SKIP) +
                  (hevc_avail(d, x0, y0, x0, y0 - 1) &&
                   hevc_blk_at(d, x0, y0 - 1)->flags & HEVC_SKIP);
        skip = hevc_bin(d, CTX_SKIP + inc);
    }
    if (skip)
        cu->pred = HEVC_INTER;
    else if (sl->type != 2 && !hevc_bin(d, CTX_PRED_MODE))
        cu->pred = HEVC_INTER;
    if (!skip && (cu->pred != HEVC_INTRA || log2 == s->log2_min_cb))
        cu->part = part_mode(d);
    if (cu->part == 3 && cu->pred == HEVC_INTRA)
        cu->intra_split = 1;
    qp_set(d);
    uint8_t flags =
        (uint8_t)((skip ? HEVC_SKIP : 0) | (cu->bypass ? HEVC_NOFILTER : 0));
    EACH_BLK(d, x0, y0, n, n, b)
    {
        b->pred = (uint8_t)cu->pred;
        b->flags = flags;
        b->depth = (uint8_t)depth;
        b->ipm = 1;
        b->qp = (int8_t)d->qp;
    }
    mark_edges(d, x0, y0, n, n, HEVC_EDGE_V | HEVC_PEDGE_V,
               HEVC_EDGE_H | HEVC_PEDGE_H);
    if (cu->pred == HEVC_INTRA) {
        if (cu->part == 0 && s->pcm && log2 >= s->log2_min_pcm &&
            log2 <= s->log2_max_pcm)
            pcm = hevc_terminate(d);
        if (pcm) {
            pcm_samples(d);
            if (s->pcm_no_filter)
                EACH_BLK(d, x0, y0, n, n, b) b->flags |= HEVC_NOFILTER;
        } else {
            intra_modes(d);
        }
    } else {
        merged = prediction_units(d, skip);
    }
    if (!pcm && !skip) {
        int root = 1;
        if (cu->pred != HEVC_INTRA && !(cu->part == 0 && merged))
            root = hevc_bin(d, CTX_ROOT_CBF);
        if (root) {
            static const int none[3] = {0, 0, 0};
            cu->max_depth = cu->pred == HEVC_INTRA
                                ? s->depth_intra + cu->intra_split
                                : s->depth_inter;
            if (transform_tree(d, x0, y0, x0, y0, log2, 0, 0, none) != 0)
                return -1;
        }
    }
    /* the unit's quantizer is the one its last delta left */
    EACH_BLK(d, x0, y0, n, n, b) b->qp = (int8_t)d->qp;
    d->qp_last = d->qp;
    return d->br.over ? hevc_fail(d, "an HEVC slice cut short") : 0;
}

static int coding_quadtree(struct hevc_dec *d, int x0, int y0, int log2,
                           int depth)
{
    const struct hevc_sps *s = d->active;
    int n = 1 << log2, split;
    if (x0 + n <= s->width && y0 + n <= s->height && log2 > s->log2_min_cb) {
        int inc = (hevc_avail(d, x0, y0, x0 - 1, y0) &&
                   hevc_blk_at(d, x0 - 1, y0)->depth > depth) +
                  (hevc_avail(d, x0, y0, x0, y0 - 1) &&
                   hevc_blk_at(d, x0, y0 - 1)->depth > depth);
        split = hevc_bin(d, CTX_SPLIT_CU + inc);
    } else {
        split = log2 > s->log2_min_cb;
    }
    if (log2 >= s->log2_ctb - d->sl.pps->qp_delta_depth) {
        d->qp_delta_coded = 0;
        d->qp_delta = 0;
        qp_predict(d, x0, y0);
    }
    if (!split)
        return coding_unit(d, x0, y0, log2, depth);
    int h = n / 2;
    for (int i = 0; i < 4; i++) {
        int x = x0 + (i & 1) * h, y = y0 + (i >> 1) * h;
        if (x < s->width && y < s->height &&
            coding_quadtree(d, x, y, log2 - 1, depth + 1) != 0)
            return -1;
    }
    return 0;
}

/* ---- the slice segment (7.3.8.1, 9.3.1) ---- */

/* the contexts a coding tree unit starts from when it is the first of
   its row and the rows are decoded as a wavefront */
static void row_start(struct hevc_dec *d, int x0, int y0)
{
    int ctb = 1 << d->active->log2_ctb;
    if (hevc_avail(d, x0, y0, x0 + ctb, y0 - ctb))
        d->cabac = d->saved_wpp;
    else
        hevc_cabac_contexts(d);
    d->qp_last = d->sl.qp;
}

int hevc_slice_data(struct hevc_dec *d)
{
    const struct hevc_sps *s = d->active;
    const struct hevc_slice *sl = &d->sl;
    int total = s->ctb_w * s->ctb_h, wpp = sl->pps->wpp;
    for (int ts = d->rs_to_ts[sl->addr];; ts++) {
        int addr = d->ts_to_rs[ts];
        int rx = addr % s->ctb_w, ry = addr / s->ctb_w;
        int x0 = rx << s->log2_ctb, y0 = ry << s->log2_ctb;
        if (d->ctb_slice_addr[addr] >= 0)
            return hevc_fail(d, "an HEVC slice over blocks decoded already");
        d->ctb_addr = addr;
        d->ctb_slice_addr[addr] = sl->slice_addr;
        d->ctb_slice[addr] = (uint16_t)(d->n_keep - 1);
        if (d->ctb_start[addr] & 1) { /* a tile starts */
            hevc_cabac_contexts(d);
            d->qp_last = sl->qp;
            hevc_cabac_start(d);
        } else if (wpp && d->ctb_start[addr] & 2) {
            row_start(d, x0, y0);
            hevc_cabac_start(d);
        } else if (addr == sl->addr) {
            if (sl->dependent) {
                d->cabac = d->saved_ds;
            } else {
                hevc_cabac_contexts(d);
                d->qp_last = sl->qp;
            }
            hevc_cabac_start(d);
        }
        if (sl->sao_luma || sl->sao_chroma)
            sao_syntax(d, rx, ry);
        if (coding_quadtree(d, x0, y0, s->log2_ctb, 0) != 0)
            return -1;
        if (wpp && (rx == 1 ||
                    (addr > 1 && d->ctb_tile[addr] != d->ctb_tile[addr - 2])))
            d->saved_wpp = d->cabac;
        if (hevc_terminate(d)) { /* end_of_slice_segment_flag */
            d->saved_ds = d->cabac;
            return 0;
        }
        if (ts + 1 >= total)
            return hevc_fail(d, "an HEVC slice past its picture's end");
        int next = d->ts_to_rs[ts + 1];
        if (d->ctb_tile[next] != d->ctb_tile[addr] ||
            (wpp && d->ctb_start[next] & 2)) {
            if (!hevc_terminate(d)) /* end_of_subset_one_bit */
                return hevc_fail(d, "a broken HEVC slice (a row's end)");
            while (!br_aligned(&d->br))
                br_skip(&d->br, 1);
        }
        if (d->br.over)
            return hevc_fail(d, "an HEVC slice cut short");
    }
}
