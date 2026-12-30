/* SPDX-License-Identifier: GPL-3.0-or-later
   Copyright (C) 2026 Maurizio Cammalleri */
/*
 * hevc_mv.c - the motion of an HEVC prediction block (8.5.3.2, hevc.h):
 * in merge mode one of a list of candidates - the blocks around it, the
 * block at its place in another picture, pairs of those, zeros - taken
 * whole; otherwise a predictor chosen between two, from the same
 * neighbours, to which the difference read is added.
 */
#include "hevc.h"

#include <string.h>

/* a candidate: per list a vector and a reference index (-1: not used) */
struct cand {
    int16_t mv[2][2];
    int8_t ref[2];
};

/* the block being predicted, as the neighbours' rules see it */
struct pb {
    int x, y, w, h, part;
};

static int same_motion(const struct hevc_mv *a, const struct hevc_mv *b)
{
    for (int l = 0; l < 2; l++) {
        if (a->ref[l] != b->ref[l])
            return 0;
        if (a->ref[l] >= 0 &&
            (a->mv[l][0] != b->mv[l][0] || a->mv[l][1] != b->mv[l][1]))
            return 0;
    }
    return 1;
}

/* the motion of the neighbour at (xn, yn) when it may be used (6.4.2):
   decoded, of this slice, predicted from other pictures; else NULL */
static const struct hevc_mv *neighbour(const struct hevc_dec *d,
                                       const struct pb *b, int xn, int yn)
{
    const struct hevc_cu *cu = &d->cu;
    int n = 1 << cu->log2;
    int same_cu =
        xn >= cu->x && xn < cu->x + n && yn >= cu->y && yn < cu->y + n;
    if (!same_cu) {
        if (!hevc_avail(d, b->x, b->y, xn, yn))
            return NULL;
    } else if (b->w << 1 == n && b->h << 1 == n && b->part == 1 &&
               cu->y + b->h <= yn && cu->x + b->w > xn) {
        return NULL; /* the third quarter, not decoded yet */
    }
    if (hevc_blk_at(d, xn, yn)->pred != HEVC_INTER)
        return NULL;
    return hevc_mv_at(d, d->cur, xn, yn);
}

/* ---- the temporal candidate (8.5.3.2.8, 8.5.3.2.9) ---- */

/* a vector scaled by the ratio of two distances between pictures */
static void scale_mv(int16_t mv[2], int td, int tb)
{
    td = hevc_clip(td, -128, 127);
    tb = hevc_clip(tb, -128, 127);
    if (!td)
        return;
    int tx = (16384 + ((td < 0 ? -td : td) >> 1)) / td;
    int f = hevc_clip((tb * tx + 32) >> 6, -4096, 4095);
    for (int k = 0; k < 2; k++) {
        int v = f * mv[k], a = v < 0 ? -v : v;
        mv[k] = (int16_t)hevc_clip(v < 0 ? -((a + 127) >> 8) : (a + 127) >> 8,
                                   -32768, 32767);
    }
}

/* the collocated block at (x, y) of the collocated picture as a predictor
   for the reference ref of the list x_list: 1 with mv filled */
static int collocated(const struct hevc_dec *d, const struct hevc_pic *col,
                      int x, int y, int x_list, int ref, int16_t mv[2])
{
    const struct hevc_slice *sl = &d->sl;
    const struct hevc_mv *c = hevc_mv_at(d, col, x & ~15, y & ~15);
    int list;
    if (c->ref[0] < 0 && c->ref[1] < 0)
        return 0;
    if (c->ref[0] < 0)
        list = 1;
    else if (c->ref[1] < 0)
        list = 0;
    else
        list = sl->no_backward ? x_list : sl->col_l0;
    int col_lt = c->lt >> list & 1;
    if (sl->ref_lt[x_list][ref] != col_lt)
        return 0;
    mv[0] = c->mv[list][0];
    mv[1] = c->mv[list][1];
    int col_diff = col->poc - c->poc[list];
    int cur_diff = d->cur->poc - sl->ref[x_list][ref]->poc;
    if (!sl->ref_lt[x_list][ref] && col_diff != cur_diff)
        scale_mv(mv, col_diff, cur_diff);
    return 1;
}

static int temporal(const struct hevc_dec *d, const struct pb *b, int x_list,
                    int ref, int16_t mv[2])
{
    const struct hevc_slice *sl = &d->sl;
    const struct hevc_sps *s = d->active;
    if (!sl->temporal_mvp)
        return 0;
    const struct hevc_pic *col =
        sl->ref[sl->type == 0 && !sl->col_l0 ? 1 : 0][sl->col_ref];
    int xb = b->x + b->w, yb = b->y + b->h;
    if (b->y >> s->log2_ctb == yb >> s->log2_ctb && yb < s->height &&
        xb < s->width && collocated(d, col, xb, yb, x_list, ref, mv))
        return 1;
    return collocated(d, col, b->x + (b->w >> 1), b->y + (b->h >> 1), x_list,
                      ref, mv);
}

/* ---- merge mode (8.5.3.2.2 to 8.5.3.2.5) ---- */

static struct cand cand_of(const struct hevc_mv *m)
{
    struct cand c;
    memcpy(c.mv, m->mv, sizeof c.mv);
    c.ref[0] = m->ref[0];
    c.ref[1] = m->ref[1];
    return c;
}

/* the spatial candidates, in the list's order: how many */
static int merge_spatial(const struct hevc_dec *d, const struct pb *b,
                         struct cand *list)
{
    int par = d->sl.pps->log2_par_merge, part = d->cu.part, n = 0;
    /* A1, B1, B0, A0, B2 */
    const int at[5][2] = {{b->x - 1, b->y + b->h - 1},
                          {b->x + b->w - 1, b->y - 1},
                          {b->x + b->w, b->y - 1},
                          {b->x - 1, b->y + b->h},
                          {b->x - 1, b->y - 1}};
    const struct hevc_mv *m[5];
    for (int i = 0; i < 5; i++) {
        m[i] = NULL;
        if (b->x >> par == at[i][0] >> par && b->y >> par == at[i][1] >> par)
            continue;
        m[i] = neighbour(d, b, at[i][0], at[i][1]);
    }
    if (b->part == 1 && (part == 2 || part == 6 || part == 7))
        m[0] = NULL; /* the left half would make the unit one block */
    if (b->part == 1 && (part == 1 || part == 4 || part == 5))
        m[1] = NULL;
    /* a candidate equal to one it is compared with is left out; the
       comparisons are with the neighbours, left out or not */
    int use[5];
    use[0] = m[0] != NULL;
    use[1] = m[1] && !(m[0] && same_motion(m[1], m[0]));
    use[2] = m[2] && !(m[1] && same_motion(m[2], m[1]));
    use[3] = m[3] && !(m[0] && same_motion(m[3], m[0]));
    use[4] = m[4] && !(m[0] && same_motion(m[4], m[0])) &&
             !(m[1] && same_motion(m[4], m[1])) &&
             use[0] + use[1] + use[2] + use[3] != 4;
    for (int i = 0; i < 5; i++)
        if (use[i])
            list[n++] = cand_of(m[i]);
    return n;
}

/* pairs of the candidates so far, one's list 0 with another's list 1 */
static int merge_combined(const struct hevc_dec *d, struct cand *list, int n,
                          int max)
{
    static const uint8_t L0[12] = {0, 1, 0, 2, 1, 2, 0, 3, 1, 3, 2, 3};
    static const uint8_t L1[12] = {1, 0, 2, 0, 2, 1, 3, 0, 3, 1, 3, 2};
    const struct hevc_slice *sl = &d->sl;
    int orig = n;
    for (int k = 0; k < orig * (orig - 1) && n < max; k++) {
        const struct cand *a = &list[L0[k]], *b = &list[L1[k]];
        if (a->ref[0] < 0 || b->ref[1] < 0)
            continue;
        if (sl->ref[0][a->ref[0]] == sl->ref[1][b->ref[1]] &&
            a->mv[0][0] == b->mv[1][0] && a->mv[0][1] == b->mv[1][1])
            continue;
        struct cand c;
        memcpy(c.mv[0], a->mv[0], sizeof c.mv[0]);
        memcpy(c.mv[1], b->mv[1], sizeof c.mv[1]);
        c.ref[0] = a->ref[0];
        c.ref[1] = b->ref[1];
        list[n++] = c;
    }
    return n;
}

static struct cand merge_candidate(const struct hevc_dec *d,
                                   const struct hevc_pu *pu)
{
    const struct hevc_slice *sl = &d->sl;
    const struct hevc_cu *cu = &d->cu;
    struct pb b = {pu->x, pu->y, pu->w, pu->h, pu->part};
    int is_b = sl->type == 0, max = sl->max_merge;
    if (sl->pps->log2_par_merge > 2 && cu->log2 == 3) /* one list a unit */
        b = (struct pb){cu->x, cu->y, 8, 8, 0};
    struct cand list[16];
    int n = merge_spatial(d, &b, list);
    if (n < max) {
        struct cand c = {.ref = {-1, -1}};
        memset(c.mv, 0, sizeof c.mv);
        if (temporal(d, &b, 0, 0, c.mv[0]))
            c.ref[0] = 0;
        if (is_b && temporal(d, &b, 1, 0, c.mv[1]))
            c.ref[1] = 0;
        if (c.ref[0] >= 0 || c.ref[1] >= 0)
            list[n++] = c;
    }
    if (is_b && n > 1 && n < max)
        n = merge_combined(d, list, n, max);
    int refs =
        is_b && sl->n_ref[1] < sl->n_ref[0] ? sl->n_ref[1] : sl->n_ref[0];
    for (int z = 0; n < max; z++) {
        struct cand c;
        memset(&c, 0, sizeof c);
        c.ref[0] = (int8_t)(z < refs ? z : 0);
        c.ref[1] = is_b ? c.ref[0] : -1;
        list[n++] = c;
    }
    struct cand c = list[pu->merge < n ? pu->merge : 0];
    if (c.ref[0] >= 0 && c.ref[1] >= 0 && pu->w + pu->h == 12)
        c.ref[1] = -1; /* the smallest blocks from one picture only */
    return c;
}

/* ---- the predictor of a vector read (8.5.3.2.6, 8.5.3.2.7) ---- */

/* the neighbour's vector that points at the very picture wanted */
static int same_picture(const struct hevc_dec *d, const struct hevc_mv *m,
                        int x_list, int ref, int16_t mv[2])
{
    const struct hevc_slice *sl = &d->sl;
    for (int k = 0; k < 2; k++) {
        int l = k ? !x_list : x_list;
        if (m->ref[l] >= 0 && sl->ref[l][m->ref[l]] == sl->ref[x_list][ref]) {
            mv[0] = m->mv[l][0];
            mv[1] = m->mv[l][1];
            return 1;
        }
    }
    return 0;
}

/* or one that points at another picture of the same kind, scaled by the
   distances when both are short-term */
static int other_picture(const struct hevc_dec *d, const struct hevc_mv *m,
                         int x_list, int ref, int16_t mv[2])
{
    const struct hevc_slice *sl = &d->sl;
    for (int k = 0; k < 2; k++) {
        int l = k ? !x_list : x_list;
        if (m->ref[l] < 0 ||
            sl->ref_lt[l][m->ref[l]] != sl->ref_lt[x_list][ref])
            continue;
        mv[0] = m->mv[l][0];
        mv[1] = m->mv[l][1];
        if (!sl->ref_lt[x_list][ref])
            scale_mv(mv, d->cur->poc - sl->ref[l][m->ref[l]]->poc,
                     d->cur->poc - sl->ref[x_list][ref]->poc);
        return 1;
    }
    return 0;
}

static void predictor(const struct hevc_dec *d, const struct hevc_pu *pu,
                      int x_list, int16_t out[2])
{
    struct pb b = {pu->x, pu->y, pu->w, pu->h, pu->part};
    int ref = pu->ref[x_list], have_a = 0, have_b = 0;
    int16_t a[2] = {0, 0}, bv[2] = {0, 0}, list[3][2];
    const struct hevc_mv *na[2], *nb[3];
    na[0] = neighbour(d, &b, b.x - 1, b.y + b.h);
    na[1] = neighbour(d, &b, b.x - 1, b.y + b.h - 1);
    nb[0] = neighbour(d, &b, b.x + b.w, b.y - 1);
    nb[1] = neighbour(d, &b, b.x + b.w - 1, b.y - 1);
    nb[2] = neighbour(d, &b, b.x - 1, b.y - 1);
    int scaled = na[0] || na[1];
    for (int k = 0; k < 2 && !have_a; k++)
        have_a = na[k] && same_picture(d, na[k], x_list, ref, a);
    for (int k = 0; k < 2 && !have_a; k++)
        have_a = na[k] && other_picture(d, na[k], x_list, ref, a);
    for (int k = 0; k < 3 && !have_b; k++)
        have_b = nb[k] && same_picture(d, nb[k], x_list, ref, bv);
    if (!scaled) {
        /* nothing on the left: what was found above takes its place, and
           the place above goes to a vector that may be scaled */
        if (have_b) {
            have_a = 1;
            a[0] = bv[0];
            a[1] = bv[1];
        }
        have_b = 0;
        for (int k = 0; k < 3 && !have_b; k++)
            have_b = nb[k] && other_picture(d, nb[k], x_list, ref, bv);
    }
    int n = 0;
    if (have_a) {
        list[n][0] = a[0];
        list[n++][1] = a[1];
    }
    if (have_b && !(have_a && a[0] == bv[0] && a[1] == bv[1])) {
        list[n][0] = bv[0];
        list[n++][1] = bv[1];
    }
    if (n < 2 && temporal(d, &b, x_list, ref, list[n]))
        n++;
    while (n < 2) {
        list[n][0] = 0;
        list[n++][1] = 0;
    }
    out[0] = list[pu->mvp[x_list]][0];
    out[1] = list[pu->mvp[x_list]][1];
}

void hevc_motion(struct hevc_dec *d, const struct hevc_pu *pu,
                 struct hevc_mv *out)
{
    const struct hevc_slice *sl = &d->sl;
    struct cand c = {.ref = {-1, -1}};
    memset(c.mv, 0, sizeof c.mv);
    if (pu->merge >= 0) {
        c = merge_candidate(d, pu);
    } else {
        for (int l = 0; l < 2; l++) {
            if (!(pu->dir >> l & 1))
                continue;
            int16_t p[2];
            c.ref[l] = (int8_t)pu->ref[l];
            predictor(d, pu, l, p);
            c.mv[l][0] = (int16_t)(uint16_t)(p[0] + pu->mvd[l][0]);
            c.mv[l][1] = (int16_t)(uint16_t)(p[1] + pu->mvd[l][1]);
        }
    }
    memset(out, 0, sizeof *out);
    for (int l = 0; l < 2; l++) {
        /* an index past the list (a broken stream) falls on its first */
        if (c.ref[l] >= sl->n_ref[l])
            c.ref[l] = sl->n_ref[l] ? 0 : -1;
        out->ref[l] = c.ref[l];
        if (c.ref[l] < 0)
            continue;
        out->mv[l][0] = c.mv[l][0];
        out->mv[l][1] = c.mv[l][1];
        out->poc[l] = sl->ref[l][c.ref[l]]->poc;
        out->lt |= (uint8_t)(sl->ref_lt[l][c.ref[l]] << l);
    }
    if (out->ref[0] < 0 && out->ref[1] < 0) { /* never both unused */
        out->ref[0] = 0;
        out->poc[0] = sl->ref[0][0]->poc;
        out->lt = sl->ref_lt[0][0];
    }
}
