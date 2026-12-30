/* SPDX-License-Identifier: GPL-3.0-or-later
   Copyright (C) 2026 Maurizio Cammalleri */
/*
 * hevc_slice.c - HEVC's slice segment headers and what they decide about
 * pictures (hevc.h): where a picture starts, its order count (8.3.1), the
 * reference picture set that says which decoded pictures stay (8.3.2),
 * the reference lists of a slice (8.3.4), and the pictures given out in
 * the order they are shown (C.5.2).
 */
#include "hevc.h"

#include <stdlib.h>
#include <string.h>

/* ---- the pictures' memory ---- */

static void pic_free(struct hevc_pic *p)
{
    for (int k = 0; k < 3; k++)
        free(p->plane[k]);
    free(p->mv);
    memset(p, 0, sizeof *p);
}

static void frame_free(struct hevc_frame *f)
{
    for (int k = 0; k < 3; k++)
        free(f->plane[k]);
    memset(f, 0, sizeof *f);
}

static size_t plane_samples(const struct hevc_sps *s, int k)
{
    return (size_t)(s->width >> (k ? 1 : 0)) *
           (size_t)(s->height >> (k ? 1 : 0));
}

static int pic_alloc(const struct hevc_sps *s, struct hevc_pic *p)
{
    for (int k = 0; k < 3; k++)
        if (!p->plane[k]) {
            p->plane[k] = malloc(plane_samples(s, k) * sizeof(uint16_t));
            p->stride[k] = s->width >> (k ? 1 : 0);
            if (!p->plane[k])
                return -1;
        }
    if (!p->mv)
        p->mv = malloc((size_t)s->min_w * (size_t)s->min_h * sizeof *p->mv);
    return p->mv ? 0 : -1;
}

/* the sizes of a picture's tiles along one side of n coding tree blocks:
   count of them, spread evenly or as the set lists them (6-3, 6-4); 0, or
   -1 when they do not fit */
static int tile_sizes(int n, int count, int uniform, const uint16_t *listed,
                      int *size)
{
    int left = n;
    if (count > n)
        return -1;
    for (int i = 0; i < count; i++) {
        if (uniform)
            size[i] = (i + 1) * n / count - i * n / count;
        else
            size[i] = i + 1 < count ? listed[i] : left;
        left -= size[i];
        if (size[i] <= 0 || left < 0)
            return -1;
    }
    return 0;
}

/* the order of the coding tree blocks in the picture's tiles (6.5.1) */
static int fill_tiles(struct hevc_dec *d, const struct hevc_sps *s,
                      const struct hevc_pps *p)
{
    int cw[HEVC_MAX_TILE_COLS], rh[HEVC_MAX_TILE_ROWS], ts = 0;
    if (tile_sizes(s->ctb_w, p->tile_cols, p->tile_uniform, p->tile_w, cw) ||
        tile_sizes(s->ctb_h, p->tile_rows, p->tile_uniform, p->tile_h, rh))
        return hevc_fail(d, "a broken picture parameter set (tiles)");
    for (int tr = 0, y0 = 0; tr < p->tile_rows; y0 += rh[tr++])
        for (int tc = 0, x0 = 0; tc < p->tile_cols; x0 += cw[tc++])
            for (int y = y0; y < y0 + rh[tr]; y++)
                for (int x = x0; x < x0 + cw[tc]; x++, ts++) {
                    int rs = y * s->ctb_w + x;
                    d->rs_to_ts[rs] = ts;
                    d->ts_to_rs[ts] = rs;
                    d->ctb_tile[rs] = (uint16_t)(tr * p->tile_cols + tc);
                    d->ctb_start[rs] =
                        (uint8_t)((x == x0 && y == y0) | (x == x0) << 1);
                }
    return 0;
}

/* MinTbAddrZs (6.5.2): a block's place in the order blocks are decoded */
static void fill_tb_zs(struct hevc_dec *d, const struct hevc_sps *s)
{
    int k = s->log2_ctb - s->log2_min_tb;
    for (int y = 0; y < s->tb_h; y++)
        for (int x = 0; x < s->tb_w; x++) {
            uint32_t v = (uint32_t)d->rs_to_ts[(y >> k) * s->ctb_w + (x >> k)]
                         << (2 * k);
            for (int i = 0; i < k; i++) {
                uint32_t m = 1u << i;
                v += (m & (uint32_t)x ? m * m : 0) +
                     (m & (uint32_t)y ? 2 * m * m : 0);
            }
            d->tb_zs[y * s->tb_w + x] = v;
        }
}

static void arrays_free(struct hevc_dec *d)
{
    free(d->blk);
    free(d->sao);
    free(d->ctb_slice_addr);
    free(d->ctb_slice);
    free(d->tb_zs);
    free(d->rs_to_ts);
    free(d->ts_to_rs);
    free(d->ctb_tile);
    free(d->ctb_start);
    d->rs_to_ts = d->ts_to_rs = NULL;
    d->ctb_tile = NULL;
    d->ctb_start = NULL;
    for (int k = 0; k < 3; k++) {
        free(d->filt[k]);
        d->filt[k] = NULL;
    }
    d->blk = NULL;
    d->sao = NULL;
    d->ctb_slice_addr = NULL;
    d->ctb_slice = NULL;
    d->tb_zs = NULL;
}

/* what a picture of the sequence s needs beside its samples */
static int arrays_alloc(struct hevc_dec *d, const struct hevc_sps *s)
{
    size_t ctbs = (size_t)s->ctb_w * (size_t)s->ctb_h;
    d->blk = malloc((size_t)s->min_w * (size_t)s->min_h * sizeof *d->blk);
    d->sao = malloc(ctbs * sizeof *d->sao);
    d->ctb_slice_addr = malloc(ctbs * sizeof *d->ctb_slice_addr);
    d->ctb_slice = malloc(ctbs * sizeof *d->ctb_slice);
    d->tb_zs = malloc((size_t)s->tb_w * (size_t)s->tb_h * sizeof *d->tb_zs);
    d->rs_to_ts = malloc(ctbs * sizeof *d->rs_to_ts);
    d->ts_to_rs = malloc(ctbs * sizeof *d->ts_to_rs);
    d->ctb_tile = malloc(ctbs * sizeof *d->ctb_tile);
    d->ctb_start = malloc(ctbs);
    for (int k = 0; k < 3; k++)
        d->filt[k] = malloc(plane_samples(s, k) * sizeof(uint16_t));
    if (!d->blk || !d->sao || !d->ctb_slice_addr || !d->ctb_slice ||
        !d->tb_zs || !d->rs_to_ts || !d->ts_to_rs || !d->ctb_tile ||
        !d->ctb_start || !d->filt[0] || !d->filt[1] || !d->filt[2])
        return hevc_fail(d, "out of memory");
    return 0;
}

/* ---- pictures given out (C.5.2.4) ---- */

const struct hevc_frame *hevc_out_first(const struct hevc_dec *d)
{
    return d->n_out ? &d->out[0] : NULL;
}

void hevc_out_taken(struct hevc_dec *d)
{
    if (!d->n_out)
        return;
    struct hevc_frame f = d->out[0];
    memmove(d->out, d->out + 1, (size_t)(d->n_out - 1) * sizeof d->out[0]);
    d->n_out--;
    if (d->n_spare < HEVC_OUTQ)
        d->spare[d->n_spare++] = f;
    else
        frame_free(&f);
}

/* a copy of the picture at the end of the queue of those given out */
static void give_out(struct hevc_dec *d, struct hevc_pic *p)
{
    const struct hevc_sps *s = d->active;
    p->output = 0;
    if (d->n_out == HEVC_OUTQ)
        return; /* nobody takes them: this one is lost */
    struct hevc_frame f;
    memset(&f, 0, sizeof f);
    if (d->n_spare)
        f = d->spare[--d->n_spare];
    if (f.width != s->width || f.height != s->height)
        frame_free(&f); /* of a sequence of another size */
    for (int k = 0; k < 3; k++) {
        if (!f.plane[k])
            f.plane[k] = malloc(plane_samples(s, k) * sizeof(uint16_t));
        if (!f.plane[k]) {
            frame_free(&f);
            return;
        }
        memcpy(f.plane[k], p->plane[k], plane_samples(s, k) * sizeof(uint16_t));
    }
    f.time = p->time;
    f.width = s->width;
    f.height = s->height;
    memcpy(f.crop, s->crop, sizeof f.crop);
    f.depth = s->bit_depth;
    f.depth_c = s->bit_depth_c;
    f.full_range = s->full_range;
    f.matrix = s->matrix;
    d->out[d->n_out++] = f;
}

static int waiting(const struct hevc_dec *d)
{
    int n = 0;
    for (int i = 0; i < HEVC_DPB; i++)
        n += d->dpb[i].used && d->dpb[i].output;
    return n;
}

static int held(const struct hevc_dec *d)
{
    int n = 0;
    for (int i = 0; i < HEVC_DPB; i++)
        n += d->dpb[i].used && (d->dpb[i].output || d->dpb[i].ref);
    return n;
}

/* the waiting picture first in output order given out: 0 when none waits */
static int bump(struct hevc_dec *d)
{
    struct hevc_pic *best = NULL;
    for (int i = 0; i < HEVC_DPB; i++) {
        struct hevc_pic *p = &d->dpb[i];
        if (p->used && p->output && (!best || p->poc < best->poc))
            best = p;
    }
    if (!best)
        return 0;
    give_out(d, best);
    return 1;
}

/* whether a waiting picture has waited as long as the sequence allows */
static int late(const struct hevc_dec *d)
{
    const struct hevc_sps *s = d->active;
    if (!s->latency)
        return 0;
    for (int i = 0; i < HEVC_DPB; i++)
        if (d->dpb[i].used && d->dpb[i].output &&
            d->dpb[i].latency >= s->reorder + s->latency - 1)
            return 1;
    return 0;
}

void hevc_flush(struct hevc_dec *d)
{
    if (!d->active)
        return;
    while (bump(d))
        ;
}

void hevc_dpb_reset(struct hevc_dec *d)
{
    hevc_flush(d);
    for (int i = 0; i < HEVC_DPB; i++)
        pic_free(&d->dpb[i]);
    /* frames of another size are not reused */
    for (int i = 0; i < d->n_spare; i++)
        frame_free(&d->spare[i]);
    d->n_spare = 0;
    arrays_free(d);
    d->cur = NULL;
    d->active = NULL;
}

void hevc_pictures_free(struct hevc_dec *d)
{
    hevc_dpb_reset(d);
    for (int i = 0; i < d->n_out; i++)
        frame_free(&d->out[i]);
    d->n_out = 0;
    free(d->keep);
    d->keep = NULL;
    d->cap_keep = 0;
}

/* ---- the reference picture set (8.3.2) ---- */

static struct hevc_pic *free_slot(struct hevc_dec *d)
{
    for (int i = 0; i < HEVC_DPB; i++) {
        struct hevc_pic *p = &d->dpb[i];
        if (p != d->cur && !(p->used && (p->output || p->ref)))
            return p;
    }
    return NULL;
}

/* a picture the set names and the decoder does not have (8.3.3.2): grey,
   predicted from nothing */
static struct hevc_pic *missing_picture(struct hevc_dec *d, int32_t poc)
{
    const struct hevc_sps *s = d->active;
    struct hevc_pic *p = free_slot(d);
    if (!p || pic_alloc(s, p) != 0)
        return NULL;
    for (int k = 0; k < 3; k++) {
        size_t n = plane_samples(s, k);
        uint16_t v = (uint16_t)(1 << ((k ? s->bit_depth_c : s->bit_depth) - 1));
        for (size_t i = 0; i < n; i++)
            p->plane[k][i] = v;
    }
    size_t nb = (size_t)s->min_w * (size_t)s->min_h;
    memset(p->mv, 0, nb * sizeof *p->mv);
    for (size_t i = 0; i < nb; i++)
        p->mv[i].ref[0] = p->mv[i].ref[1] = -1;
    p->used = 1;
    p->output = 0;
    p->poc = poc;
    p->time = d->time;
    return p;
}

/* the reference picture of that order count; lsb_only: compared on the
   bits the long-term syntax carries */
static struct hevc_pic *find_ref(struct hevc_dec *d, int32_t poc, int lsb_only)
{
    int32_t mask = lsb_only ? (1 << d->active->log2_max_poc_lsb) - 1 : -1;
    for (int i = 0; i < HEVC_DPB; i++) {
        struct hevc_pic *p = &d->dpb[i];
        if (p->used && p->ref && p != d->cur && (p->poc & mask) == poc)
            return p;
    }
    return NULL;
}

/* the pictures the set names found and marked, every other let go */
static int apply_rps(struct hevc_dec *d, int32_t poc)
{
    const struct hevc_slice *sl = &d->sl;
    uint8_t keep[HEVC_DPB] = {0};
    d->n_before = d->n_after = d->n_lt_curr = 0;
    /* long-term first: a picture named so stops being short-term */
    for (int i = 0; i < sl->n_lt; i++) {
        struct hevc_pic *p = find_ref(d, sl->lt_poc[i], !sl->lt_msb[i]);
        if (!p)
            p = missing_picture(d, sl->lt_poc[i]);
        if (!p)
            return hevc_fail(d, "no room for a reference picture");
        p->ref = 2;
        keep[p - d->dpb] = 1;
        if (sl->lt_used[i] && d->n_lt_curr < 16)
            d->lt_curr[d->n_lt_curr++] = p;
    }
    for (int i = 0; i < sl->rps.n; i++) {
        int32_t want = poc + sl->rps.dpoc[i];
        struct hevc_pic *p = NULL;
        for (int j = 0; j < HEVC_DPB && !p; j++)
            if (d->dpb[j].used && d->dpb[j].ref == 1 && !keep[j] &&
                &d->dpb[j] != d->cur && d->dpb[j].poc == want)
                p = &d->dpb[j];
        if (!p) {
            p = missing_picture(d, want);
            if (!p)
                return hevc_fail(d, "no room for a reference picture");
            p->ref = 1;
        }
        keep[p - d->dpb] = 1;
        if (!sl->rps.used[i])
            continue;
        if (i < sl->rps.n_neg)
            d->st_before[d->n_before++] = p;
        else
            d->st_after[d->n_after++] = p;
    }
    for (int i = 0; i < HEVC_DPB; i++)
        if (!keep[i] && &d->dpb[i] != d->cur)
            d->dpb[i].ref = 0;
    return 0;
}

/* a slice's two lists from the set's pictures (8.3.4); entry: the order
   the header asks, or NULL */
static void ref_lists(struct hevc_dec *d, uint8_t entry[2][HEVC_MAX_REFS],
                      const int modified[2])
{
    struct hevc_slice *sl = &d->sl;
    int total = d->n_before + d->n_after + d->n_lt_curr;
    for (int x = 0; x < 2; x++) {
        struct hevc_pic *temp[48];
        uint8_t lt[48];
        int n = 0, want = sl->n_ref[x] > total ? sl->n_ref[x] : total;
        while (n < want) {
            struct hevc_pic **a = x ? d->st_after : d->st_before;
            struct hevc_pic **b = x ? d->st_before : d->st_after;
            int na = x ? d->n_after : d->n_before;
            int nb = x ? d->n_before : d->n_after;
            for (int i = 0; i < na && n < want; i++, n++) {
                temp[n] = a[i];
                lt[n] = 0;
            }
            for (int i = 0; i < nb && n < want; i++, n++) {
                temp[n] = b[i];
                lt[n] = 0;
            }
            for (int i = 0; i < d->n_lt_curr && n < want; i++, n++) {
                temp[n] = d->lt_curr[i];
                lt[n] = 1;
            }
        }
        for (int i = 0; i < sl->n_ref[x]; i++) {
            int at = modified[x] ? entry[x][i] : i;
            sl->ref[x][i] = temp[at];
            sl->ref_lt[x][i] = lt[at];
        }
    }
    sl->no_backward = 1;
    for (int x = 0; x < (sl->type == 0 ? 2 : 1); x++)
        for (int i = 0; i < sl->n_ref[x]; i++)
            if (sl->ref[x][i]->poc > d->cur->poc)
                sl->no_backward = 0;
}

/* ---- a picture's start ---- */

static int is_irap(int t)
{
    return t >= 16 && t <= 23;
}

/* the order count of the picture the header starts (8.3.1) */
static int32_t picture_order(struct hevc_dec *d, int nal_type, int tid, int lsb,
                             int no_rasl)
{
    int32_t max = 1 << d->sl.sps->log2_max_poc_lsb, msb = 0;
    if (!(is_irap(nal_type) && no_rasl)) {
        int32_t prev_lsb = d->prev_tid0_poc & (max - 1);
        int32_t prev_msb = d->prev_tid0_poc - prev_lsb;
        if (lsb < prev_lsb && prev_lsb - lsb >= max / 2)
            msb = prev_msb + max;
        else if (lsb > prev_lsb && lsb - prev_lsb > max / 2)
            msb = prev_msb - max;
        else
            msb = prev_msb;
    }
    int32_t poc = msb + lsb;
    /* not a leading picture nor a sub-layer non-reference one */
    int leading = nal_type >= 6 && nal_type <= 9;
    int non_ref = nal_type < 16 && !(nal_type & 1);
    if (tid == 0 && !leading && !non_ref)
        d->prev_tid0_poc = poc;
    return poc;
}

/* pictures given out before the new one takes its place (C.5.2.2) */
static void output_before(struct hevc_dec *d, int irap_start, int discard)
{
    const struct hevc_sps *s = d->active;
    if (irap_start) {
        if (!discard)
            hevc_flush(d);
        for (int i = 0; i < HEVC_DPB; i++)
            d->dpb[i].output = 0;
        return;
    }
    while (waiting(d) > s->reorder || late(d) || held(d) >= s->dpb_size)
        if (!bump(d))
            break;
}

static int picture_start(struct hevc_dec *d, int no_output_prior)
{
    struct hevc_slice *sl = &d->sl;
    const struct hevc_sps *s = sl->sps;
    int t = sl->nal_type, irap = is_irap(t);
    if (irap)
        d->no_rasl = t != 21 || !d->started || d->after_eos;
    d->after_eos = 0;
    d->skip_picture = (t == 8 || t == 9) && d->no_rasl;
    if (d->skip_picture)
        return 1;
    if (!d->started && !irap)
        return hevc_fail(d, "an HEVC stream that does not start at a picture "
                            "decoded alone");
    /* pictures a new sequence says not to show are let go first (C.5.2.2:
       always after a CRA picture that starts one) */
    int discard =
        irap && d->no_rasl && d->started && (t == 21 || no_output_prior);
    for (int i = 0; discard && i < HEVC_DPB; i++)
        d->dpb[i].output = 0;
    if (!d->active || memcmp(d->active, s, sizeof *s)) {
        hevc_dpb_reset(d);
        if (arrays_alloc(d, s) != 0)
            return -1;
        memcpy(&d->kept, s, sizeof *s);
        d->active = &d->kept;
    }
    /* the picture's tiles are its first slice's parameter set's */
    if (fill_tiles(d, s, sl->pps) != 0)
        return -1;
    fill_tb_zs(d, s);
    int32_t poc = picture_order(d, t, sl->temporal_id, sl->poc_lsb, d->no_rasl);
    /* the long-term entries' order counts need the picture's (7-52) */
    int32_t max = 1 << s->log2_max_poc_lsb;
    for (int i = 0; i < sl->n_lt; i++)
        if (sl->lt_msb[i])
            sl->lt_poc[i] += poc - (poc & (max - 1));
    if (irap && d->no_rasl) {
        for (int i = 0; i < HEVC_DPB; i++)
            d->dpb[i].ref = 0;
        output_before(d, 1, discard);
    }
    if (apply_rps(d, poc) != 0)
        return -1;
    if (!(irap && d->no_rasl))
        output_before(d, 0, 0);
    struct hevc_pic *p = free_slot(d);
    if (!p)
        return hevc_fail(d, "no room for a decoded picture");
    if (pic_alloc(s, p) != 0)
        return hevc_fail(d, "out of memory");
    p->used = 1;
    p->ref = 1;
    p->output = 0;
    p->latency = 0;
    p->poc = poc;
    p->time = d->time;
    d->cur = p;
    d->started = 1;
    size_t nb = (size_t)s->min_w * (size_t)s->min_h;
    size_t ctbs = (size_t)s->ctb_w * (size_t)s->ctb_h;
    memset(d->blk, 0, nb * sizeof *d->blk);
    memset(d->sao, 0, ctbs * sizeof *d->sao);
    for (size_t i = 0; i < ctbs; i++)
        d->ctb_slice_addr[i] = -1;
    memset(d->ctb_slice, 0, ctbs * sizeof *d->ctb_slice);
    memset(p->mv, 0, nb * sizeof *p->mv);
    for (size_t i = 0; i < nb; i++)
        p->mv[i].ref[0] = p->mv[i].ref[1] = -1;
    /* what no slice covers stays grey, not what the memory held */
    for (int k = 0; k < 3; k++) {
        size_t n = plane_samples(s, k);
        uint16_t v = (uint16_t)(1 << ((k ? s->bit_depth_c : s->bit_depth) - 1));
        for (size_t i = 0; i < n; i++)
            p->plane[k][i] = v;
    }
    d->n_keep = 0;
    return 0;
}

int hevc_picture_end(struct hevc_dec *d)
{
    struct hevc_pic *p = d->cur;
    if (!p)
        return 0;
    hevc_deblock(d);
    hevc_sao_picture(d);
    d->cur = NULL;
    const struct hevc_sps *s = d->active;
    if (d->sl.pic_output) {
        for (int i = 0; i < HEVC_DPB; i++)
            if (d->dpb[i].used && d->dpb[i].output && d->dpb[i].poc > p->poc)
                d->dpb[i].latency++;
        p->output = 1;
        p->latency = 0;
    }
    while (waiting(d) > s->reorder || late(d))
        if (!bump(d))
            break;
    return 0;
}

/* ---- the header (7.3.6.1) ---- */

static int ceil_log2(int v)
{
    int n = 0;
    while ((1 << n) < v)
        n++;
    return n;
}

/* the long-term pictures a header names (7.4.7.1), their order counts
   still without the picture's own */
static int header_long_term(struct hevc_dec *d, struct h264_br *b)
{
    struct hevc_slice *sl = &d->sl;
    const struct hevc_sps *s = sl->sps;
    uint32_t n_sps = s->n_lt > 0 ? br_ue(b) : 0, n_pics = br_ue(b);
    if (n_sps > (uint32_t)s->n_lt || n_pics > 32 || n_sps + n_pics > 32)
        return hevc_fail(d, "a broken slice header (long-term pictures)");
    int32_t max = 1 << s->log2_max_poc_lsb, cycle = 0;
    sl->n_lt = (int)(n_sps + n_pics);
    for (int i = 0; i < sl->n_lt; i++) {
        if (i < (int)n_sps) {
            int idx = s->n_lt > 1 ? (int)br_bits(b, ceil_log2(s->n_lt)) : 0;
            if (idx >= s->n_lt)
                return hevc_fail(d, "a broken slice header (long-term "
                                    "pictures)");
            sl->lt_poc[i] = s->lt_poc_lsb[idx];
            sl->lt_used[i] = s->lt_used[idx];
        } else {
            sl->lt_poc[i] = (int32_t)br_bits(b, s->log2_max_poc_lsb);
            sl->lt_used[i] = (uint8_t)br_bit(b);
        }
        sl->lt_msb[i] = (uint8_t)br_bit(b);
        if (sl->lt_msb[i]) {
            uint32_t c = br_ue(b);
            if (c > 1u << 20)
                return hevc_fail(d, "a broken slice header (long-term "
                                    "pictures)");
            cycle =
                (i == 0 || i == (int)n_sps) ? (int32_t)c : cycle + (int32_t)c;
            sl->lt_poc[i] -= cycle * max;
        }
    }
    return 0;
}

/* the reference picture set of a picture that is not an IDR one */
static int header_rps(struct hevc_dec *d, struct h264_br *b)
{
    struct hevc_slice *sl = &d->sl;
    struct hevc_sps *s = &d->sps[sl->pps->sps];
    sl->poc_lsb = (int)br_bits(b, s->log2_max_poc_lsb);
    if (!br_bit(b)) {
        if (hevc_read_rps(b, s, s->n_rps, &sl->rps) != 0)
            return hevc_fail(d, "a broken reference picture set");
    } else {
        int idx = s->n_rps > 1 ? (int)br_bits(b, ceil_log2(s->n_rps)) : 0;
        if (idx >= s->n_rps)
            return hevc_fail(d, "a broken slice header (reference picture "
                                "set)");
        sl->rps = s->rps[idx];
    }
    if (s->long_term && header_long_term(d, b) != 0)
        return -1;
    sl->temporal_mvp = s->temporal_mvp ? (int)br_bit(b) : 0;
    return 0;
}

/* explicit weights (7.3.6.3, 7.4.7.3) */
static int pred_weight_table(struct hevc_dec *d, struct h264_br *b)
{
    struct hevc_slice *sl = &d->sl;
    uint32_t ld = br_ue(b);
    int32_t cd = br_se(b);
    if (ld > 7 || (int32_t)ld + cd < 0 || (int32_t)ld + cd > 7)
        return hevc_fail(d, "a broken slice header (weights)");
    sl->luma_log2 = (int)ld;
    sl->chroma_log2 = (int)ld + cd;
    for (int x = 0; x < (sl->type == 0 ? 2 : 1); x++) {
        uint8_t lf[HEVC_MAX_REFS], cf[HEVC_MAX_REFS];
        for (int i = 0; i < sl->n_ref[x]; i++)
            lf[i] = (uint8_t)br_bit(b);
        for (int i = 0; i < sl->n_ref[x]; i++)
            cf[i] = (uint8_t)br_bit(b);
        for (int i = 0; i < sl->n_ref[x]; i++) {
            sl->wl[x][i] = (int16_t)(1 << sl->luma_log2);
            sl->ol[x][i] = 0;
            if (lf[i]) {
                int32_t dw = br_se(b), o = br_se(b);
                if (dw < -128 || dw > 127 || o < -128 || o > 127)
                    return hevc_fail(d, "a broken slice header (weights)");
                sl->wl[x][i] = (int16_t)(sl->wl[x][i] + dw);
                sl->ol[x][i] = (int16_t)o;
            }
            for (int j = 0; j < 2; j++) {
                sl->wc[x][i][j] = (int16_t)(1 << sl->chroma_log2);
                sl->oc[x][i][j] = 0;
                if (!cf[i])
                    continue;
                int32_t dw = br_se(b), o = br_se(b);
                if (dw < -128 || dw > 127 || o < -512 || o > 511)
                    return hevc_fail(d, "a broken slice header (weights)");
                int w = sl->wc[x][i][j] + dw;
                sl->wc[x][i][j] = (int16_t)w;
                sl->oc[x][i][j] = (int16_t)hevc_clip(
                    128 + o - ((128 * w) >> sl->chroma_log2), -128, 127);
            }
        }
    }
    return 0;
}

/* what a P or B slice's header adds: its lists, the weights */
static int header_inter(struct hevc_dec *d, struct h264_br *b)
{
    struct hevc_slice *sl = &d->sl;
    const struct hevc_pps *p = sl->pps;
    int is_b = sl->type == 0;
    sl->n_ref[0] = p->refs_default[0];
    sl->n_ref[1] = is_b ? p->refs_default[1] : 0;
    if (br_bit(b)) {
        uint32_t n0 = br_ue(b) + 1, n1 = is_b ? br_ue(b) + 1 : 0;
        if (n0 > 15 || n1 > 15)
            return hevc_fail(d, "a broken slice header (references)");
        sl->n_ref[0] = (int)n0;
        sl->n_ref[1] = (int)n1;
    }
    int total = d->n_before + d->n_after + d->n_lt_curr;
    if (!total)
        return hevc_fail(d, "a slice predicted from other pictures and none "
                            "to predict from");
    uint8_t entry[2][HEVC_MAX_REFS];
    int modified[2] = {0, 0};
    if (p->lists_modification && total > 1)
        for (int x = 0; x < (is_b ? 2 : 1); x++) {
            modified[x] = (int)br_bit(b);
            for (int i = 0; modified[x] && i < sl->n_ref[x]; i++) {
                entry[x][i] = (uint8_t)br_bits(b, ceil_log2(total));
                if (entry[x][i] >= total)
                    return hevc_fail(d, "a broken slice header (references)");
            }
        }
    ref_lists(d, entry, modified);
    sl->mvd_l1_zero = is_b ? (int)br_bit(b) : 0;
    sl->cabac_init = p->cabac_init_present ? (int)br_bit(b) : 0;
    sl->col_l0 = 1;
    sl->col_ref = 0;
    if (sl->temporal_mvp) {
        if (is_b)
            sl->col_l0 = (int)br_bit(b);
        if (sl->n_ref[sl->col_l0 ? 0 : 1] > 1) {
            uint32_t c = br_ue(b);
            if (c >= (uint32_t)sl->n_ref[sl->col_l0 ? 0 : 1])
                return hevc_fail(d, "a broken slice header (collocated "
                                    "picture)");
            sl->col_ref = (int)c;
        }
    }
    if ((p->weighted_pred && !is_b) || (p->weighted_bipred && is_b))
        if (pred_weight_table(d, b) != 0)
            return -1;
    uint32_t five = br_ue(b);
    if (five > 4)
        return hevc_fail(d, "a broken slice header (merge candidates)");
    sl->max_merge = 5 - (int)five;
    return 0;
}

/* the quantizer, the filters and the entry points that end a header */
static int header_tail(struct hevc_dec *d, struct h264_br *b)
{
    struct hevc_slice *sl = &d->sl;
    const struct hevc_pps *p = sl->pps;
    const struct hevc_sps *s = sl->sps;
    int32_t dq = br_se(b);
    sl->qp = p->init_qp + dq;
    if (sl->qp < -6 * (s->bit_depth - 8) || sl->qp > 51)
        return hevc_fail(d, "a broken slice header (quantizer)");
    sl->cb_offset = sl->cr_offset = 0;
    if (p->slice_chroma_offsets) {
        int32_t cb = br_se(b), cr = br_se(b);
        if (cb < -12 || cb > 12 || cr < -12 || cr > 12)
            return hevc_fail(d, "a broken slice header (quantizer)");
        sl->cb_offset = cb;
        sl->cr_offset = cr;
    }
    sl->deblock_off = p->deblock_off;
    sl->beta_offset = p->beta_offset;
    sl->tc_offset = p->tc_offset;
    if (p->deblock_override && br_bit(b)) {
        sl->deblock_off = (int)br_bit(b);
        if (!sl->deblock_off) {
            int32_t beta = br_se(b), tc = br_se(b);
            if (beta < -6 || beta > 6 || tc < -6 || tc > 6)
                return hevc_fail(d, "a broken slice header (filter)");
            sl->beta_offset = beta;
            sl->tc_offset = tc;
        }
    }
    sl->lf_across = p->lf_across_slices;
    if (p->lf_across_slices &&
        (sl->sao_luma || sl->sao_chroma || !sl->deblock_off))
        sl->lf_across = (int)br_bit(b);
    return 0;
}

/* the entry points, the extension and the alignment after any header */
static int header_end(struct hevc_dec *d, struct h264_br *b)
{
    struct hevc_slice *sl = &d->sl;
    const struct hevc_pps *p = sl->pps;
    sl->n_entry = 0;
    if (p->tiles || p->wpp) {
        uint32_t n = br_ue(b);
        if (n > (uint32_t)sl->sps->ctb_w * (uint32_t)sl->sps->ctb_h)
            return hevc_fail(d, "a broken slice header (entry points)");
        sl->n_entry = (int)n;
        if (n) {
            uint32_t len = br_ue(b) + 1;
            if (len > 32)
                return hevc_fail(d, "a broken slice header (entry points)");
            for (uint32_t i = 0; i < n && !b->over; i++)
                br_skip(b, (int)len);
        }
    }
    if (p->slice_ext) {
        uint32_t n = br_ue(b);
        if (n > 256)
            return hevc_fail(d, "a broken slice header (extension)");
        br_skip(b, (int)n * 8);
    }
    if (!br_bit(b)) /* alignment_bit_equal_to_one */
        return hevc_fail(d, "a broken slice header (alignment)");
    while (!br_aligned(b))
        br_skip(b, 1);
    return b->over ? hevc_fail(d, "a slice header cut short") : 0;
}

/* a new slice's place among those the filters remember */
static int keep_slice(struct hevc_dec *d)
{
    if (d->n_keep == d->cap_keep) {
        int cap = d->cap_keep ? d->cap_keep * 2 : 16;
        struct hevc_slice_keep *k = realloc(d->keep, (size_t)cap * sizeof *k);
        if (!k)
            return hevc_fail(d, "out of memory");
        d->keep = k;
        d->cap_keep = cap;
    }
    if (d->n_keep >= 65535)
        return hevc_fail(d, "too many slices in a picture");
    const struct hevc_slice *sl = &d->sl;
    d->keep[d->n_keep++] =
        (struct hevc_slice_keep){.deblock_off = (int8_t)sl->deblock_off,
                                 .beta_offset = (int8_t)sl->beta_offset,
                                 .tc_offset = (int8_t)sl->tc_offset,
                                 .lf_across = (int8_t)sl->lf_across,
                                 .cb_offset = (int8_t)sl->cb_offset,
                                 .cr_offset = (int8_t)sl->cr_offset};
    return 0;
}

int hevc_slice_header(struct hevc_dec *d, struct h264_br *b, int nal_type,
                      int temporal_id)
{
    struct hevc_slice *sl = &d->sl;
    int first = (int)br_bit(b), no_output_prior = 0;
    if (is_irap(nal_type))
        no_output_prior = (int)br_bit(b);
    uint32_t pps_id = br_ue(b);
    if (pps_id >= HEVC_MAX_PPS || !d->pps[pps_id].valid ||
        !d->sps[d->pps[pps_id].sps].valid)
        return hevc_fail(d, "a slice without its parameter sets");
    const struct hevc_pps *p = &d->pps[pps_id];
    const struct hevc_sps *s = &d->sps[p->sps];
    if (first && d->cur)
        hevc_picture_end(d);
    if (!first &&
        (!d->cur || d->skip_picture || memcmp(s, d->active, sizeof *s)))
        return d->skip_picture ? 1
                               : hevc_fail(d, "a slice segment without "
                                              "its picture's first");
    int dependent = 0, addr = 0;
    if (!first) {
        if (p->dependent_slices)
            dependent = (int)br_bit(b);
        addr = (int)br_bits(b, ceil_log2(s->ctb_w * s->ctb_h));
        if (addr >= s->ctb_w * s->ctb_h)
            return hevc_fail(d, "a broken slice header (address)");
    }
    if (dependent && (sl->pps != p || d->n_keep == 0))
        return hevc_fail(d, "a dependent slice segment without its slice");
    sl->first = first;
    sl->dependent = dependent;
    sl->addr = addr;
    sl->pps = p;
    sl->sps = s;
    if (dependent)
        return header_end(d, b);
    sl->slice_addr = addr;
    sl->nal_type = nal_type;
    sl->temporal_id = temporal_id;
    br_skip(b, p->extra_bits);
    uint32_t type = br_ue(b);
    if (type > 2)
        return hevc_fail(d, "a broken slice header (type)");
    sl->type = (int)type;
    sl->pic_output = p->output_flag_present ? (int)br_bit(b) : 1;
    sl->poc_lsb = 0;
    sl->n_lt = 0;
    sl->temporal_mvp = 0;
    memset(&sl->rps, 0, sizeof sl->rps);
    if (nal_type != 19 && nal_type != 20 && header_rps(d, b) != 0)
        return -1;
    if (b->over)
        return hevc_fail(d, "a slice header cut short");
    if (first) {
        int rc = picture_start(d, no_output_prior);
        if (rc != 0)
            return rc;
    }
    sl->sao_luma = sl->sao_chroma = 0;
    if (s->sao) {
        sl->sao_luma = (int)br_bit(b);
        sl->sao_chroma = (int)br_bit(b);
    }
    sl->n_ref[0] = sl->n_ref[1] = 0;
    sl->max_merge = 5;
    if (type != 2 && header_inter(d, b) != 0)
        return -1;
    if (header_tail(d, b) != 0 || header_end(d, b) != 0)
        return -1;
    return keep_slice(d);
}
