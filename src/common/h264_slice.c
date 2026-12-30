/* SPDX-License-Identifier: GPL-3.0-or-later
   Copyright (C) 2026 Maurizio Cammalleri */
/*
 * h264_slice.c - H.264's slice header (7.3.3) and what follows from it for
 * a picture (h264.h): its order count (8.2.1), the reference lists - their
 * first order and the header's changes to it (8.2.4) - the weights of a
 * bi-predicted pair (8.4.2.3.1) and the scales of the temporal direct mode
 * (8.4.1.2.3); then, once the picture is decoded, which pictures stay
 * references (8.2.5) and which are given out, in the order of their counts
 * (C.4.5.3). Frames only: no fields.
 */
#include "h264.h"

#include <limits.h>
#include <stdlib.h>
#include <string.h>

/* ---- the pictures' memory ---- */

static void pic_free(struct h264_pic *p)
{
    for (int k = 0; k < 3; k++)
        free(p->plane[k]);
    for (int l = 0; l < 2; l++) {
        free(p->mv[l]);
        free(p->refi[l]);
        free(p->refid[l]);
    }
    free(p->intra);
    memset(p, 0, sizeof *p);
}

void h264_pictures_free(struct h264_dec *d)
{
    for (int i = 0; i < H264_DPB; i++)
        pic_free(&d->dpb[i]);
    for (int i = 0; i < d->n_out; i++)
        for (int k = 0; k < 3; k++)
            free(d->out[i].plane[k]);
    for (int i = 0; i < d->n_spare; i++)
        for (int k = 0; k < 3; k++)
            free(d->spare[i].plane[k]);
    d->n_spare = 0;
    free(d->mb);
    free(d->keep);
    d->mb = NULL;
    d->keep = NULL;
    d->cap_keep = 0;
    d->cur = NULL;
    d->active = NULL;
    d->n_out = 0;
}

static int pic_alloc(struct h264_pic *p, int mb_w, int mb_h)
{
    size_t mbs = (size_t)mb_w * (size_t)mb_h;
    p->stride[0] = mb_w * 16;
    p->stride[1] = p->stride[2] = mb_w * 8;
    p->plane[0] = malloc(mbs * 256);
    p->plane[1] = malloc(mbs * 64);
    p->plane[2] = malloc(mbs * 64);
    for (int l = 0; l < 2; l++) {
        p->mv[l] = malloc(mbs * 16 * sizeof *p->mv[l]);
        p->refi[l] = malloc(mbs * 16);
        p->refid[l] = malloc(mbs * 16 * sizeof *p->refid[l]);
    }
    p->intra = malloc(mbs);
    return p->plane[0] && p->plane[1] && p->plane[2] && p->mv[0] && p->mv[1] &&
                   p->refi[0] && p->refi[1] && p->refid[0] && p->refid[1] &&
                   p->intra
               ? 0
               : -1;
}

/* the sequence a slice names, its pictures allocated when it is another
   size than the one before */
static int activate(struct h264_dec *d, const struct h264_sps *s)
{
    if (d->active && d->mb_w == s->mb_w && d->mb_h == s->mb_h) {
        d->active = s;
        return 0;
    }
    h264_flush(d);
    h264_pictures_free(d);
    d->mb_w = s->mb_w;
    d->mb_h = s->mb_h;
    d->mb = calloc((size_t)s->mb_w * (size_t)s->mb_h, sizeof *d->mb);
    int bad = !d->mb;
    for (int i = 0; i < H264_DPB && !bad; i++)
        bad = pic_alloc(&d->dpb[i], s->mb_w, s->mb_h) != 0;
    if (bad) {
        h264_pictures_free(d);
        return h264_fail(d, "out of memory for the pictures");
    }
    d->active = s;
    return 0;
}

/* ---- the header ---- */

/* the changes to a reference list as the header lists them (7.3.3.1) */
struct list_mod {
    int n;
    struct {
        int idc;
        uint32_t v;
    } op[66];
};

static int read_list_mod(struct h264_br *b, struct list_mod *m)
{
    m->n = 0;
    if (!br_bit(b))
        return 0;
    for (;;) {
        uint32_t idc = br_ue(b);
        if (idc == 3)
            return 0;
        if (idc > 3 || m->n == 66 || b->over)
            return -1;
        m->op[m->n].idc = (int)idc;
        m->op[m->n++].v = br_ue(b);
    }
}

static void read_weights(struct h264_br *b, struct h264_slice *s)
{
    s->luma_log2 = (int)br_ue(b);
    s->chroma_log2 = (int)br_ue(b);
    if (s->luma_log2 > 7 || s->chroma_log2 > 7) {
        b->over = 1; /* out of bounds: the header is refused */
        return;
    }
    for (int l = 0; l < (s->type == 1 ? 2 : 1); l++)
        for (int i = 0; i < s->n_ref[l]; i++) {
            s->wflag[l][i] = (uint8_t)br_bit(b);
            s->wl[l][i] = (int16_t)(1 << s->luma_log2);
            s->ol[l][i] = 0;
            if (s->wflag[l][i]) {
                s->wl[l][i] = (int16_t)br_se(b);
                s->ol[l][i] = (int16_t)br_se(b);
            }
            s->wcflag[l][i] = (uint8_t)br_bit(b);
            for (int c = 0; c < 2; c++) {
                s->wc[l][i][c] = (int16_t)(1 << s->chroma_log2);
                s->oc[l][i][c] = 0;
                if (s->wcflag[l][i]) {
                    s->wc[l][i][c] = (int16_t)br_se(b);
                    s->oc[l][i][c] = (int16_t)br_se(b);
                }
            }
        }
}

static int read_marking(struct h264_br *b, struct h264_slice *s)
{
    s->n_mmco = 0;
    s->no_output_prior = s->long_term_ref = s->adaptive = 0;
    if (s->idr) {
        s->no_output_prior = (int)br_bit(b);
        s->long_term_ref = (int)br_bit(b);
        return 0;
    }
    s->adaptive = (int)br_bit(b);
    while (s->adaptive) {
        uint32_t op = br_ue(b);
        if (op == 0)
            break;
        if (op > 6 || s->n_mmco == 66 || b->over)
            return -1;
        s->mmco[s->n_mmco].op = (int)op;
        s->mmco[s->n_mmco].a = op == 5 ? 0 : (int)br_ue(b);
        s->mmco[s->n_mmco].b = op == 3 ? (int)br_ue(b) : 0;
        s->n_mmco++;
    }
    return 0;
}

/* ---- the order count (8.2.1) ---- */

static int32_t order_count(struct h264_dec *d, const struct h264_slice *s)
{
    const struct h264_sps *q = s->sps;
    int max_fn = 1 << q->log2_max_frame_num;
    if (s->idr) {
        d->prev_poc_msb = d->prev_poc_lsb = 0;
        d->prev_frame_num_offset = 0;
        d->prev_frame_num = 0;
    }
    int offset = d->prev_frame_num_offset;
    if (!s->idr && d->prev_frame_num > s->frame_num)
        offset += max_fn;
    int32_t top = 0, bottom = 0;
    if (q->poc_type == 0) {
        int max_lsb = 1 << q->log2_max_poc_lsb, msb = d->prev_poc_msb;
        if (s->poc_lsb < d->prev_poc_lsb &&
            d->prev_poc_lsb - s->poc_lsb >= max_lsb / 2)
            msb += max_lsb;
        else if (s->poc_lsb > d->prev_poc_lsb &&
                 s->poc_lsb - d->prev_poc_lsb > max_lsb / 2)
            msb -= max_lsb;
        top = msb + s->poc_lsb;
        bottom = top + s->delta_poc_bottom;
        if (s->nal_ref_idc) {
            d->prev_poc_msb = msb;
            d->prev_poc_lsb = s->poc_lsb;
        }
    } else if (q->poc_type == 1) {
        int abs_fn = q->poc_cycle_len ? offset + s->frame_num : 0;
        if (!s->nal_ref_idc && abs_fn > 0)
            abs_fn--;
        int64_t expected = 0, per_cycle = 0;
        for (int i = 0; i < q->poc_cycle_len; i++)
            per_cycle += q->poc_cycle[i];
        if (abs_fn > 0) {
            int cycles = (abs_fn - 1) / q->poc_cycle_len;
            int in_cycle = (abs_fn - 1) % q->poc_cycle_len;
            expected = cycles * per_cycle;
            for (int i = 0; i <= in_cycle; i++)
                expected += q->poc_cycle[i];
        }
        if (!s->nal_ref_idc)
            expected += q->offset_non_ref;
        top = (int32_t)(expected + s->delta_poc[0]);
        bottom = top + q->offset_top_bottom + s->delta_poc[1];
    } else {
        top = bottom =
            s->idr ? 0 : 2 * (offset + s->frame_num) - (s->nal_ref_idc ? 0 : 1);
    }
    d->prev_frame_num_offset = offset;
    d->prev_frame_num = s->frame_num;
    return top < bottom ? top : bottom;
}

/* ---- the reference lists (8.2.4) ---- */

static int by_pic_num_desc(const void *a, const void *b)
{
    const struct h264_pic *x = *(struct h264_pic *const *)a;
    const struct h264_pic *y = *(struct h264_pic *const *)b;
    return y->pic_num - x->pic_num;
}

static int by_long_asc(const void *a, const void *b)
{
    const struct h264_pic *x = *(struct h264_pic *const *)a;
    const struct h264_pic *y = *(struct h264_pic *const *)b;
    return x->long_idx - y->long_idx;
}

static int by_poc_desc(const void *a, const void *b)
{
    const struct h264_pic *x = *(struct h264_pic *const *)a;
    const struct h264_pic *y = *(struct h264_pic *const *)b;
    return x->poc < y->poc ? 1 : x->poc > y->poc ? -1 : 0;
}

static int by_poc_asc(const void *a, const void *b)
{
    return -by_poc_desc(a, b);
}

/* the lists as they start (8.2.4.2): how many pictures each holds */
static void lists_init(struct h264_dec *d, struct h264_slice *s,
                       struct h264_pic *list[2][33], int n[2])
{
    struct h264_pic *sh[H264_DPB], *lg[H264_DPB];
    int ns = 0, nl = 0, max_fn = 1 << s->sps->log2_max_frame_num;
    for (int i = 0; i < H264_DPB; i++) {
        struct h264_pic *p = &d->dpb[i];
        if (!p->used || p == d->cur || !p->ref)
            continue;
        if (p->ref == 1) {
            p->frame_num_wrap = p->frame_num > s->frame_num
                                    ? p->frame_num - max_fn
                                    : p->frame_num;
            p->pic_num = p->frame_num_wrap;
            sh[ns++] = p;
        } else {
            lg[nl++] = p;
        }
    }
    qsort(lg, (size_t)nl, sizeof *lg, by_long_asc);
    n[0] = n[1] = 0;
    if (s->type == 0) {
        qsort(sh, (size_t)ns, sizeof *sh, by_pic_num_desc);
        for (int i = 0; i < ns; i++)
            list[0][n[0]++] = sh[i];
    } else {
        struct h264_pic *before[H264_DPB], *after[H264_DPB];
        int nb = 0, na = 0;
        for (int i = 0; i < ns; i++)
            if (sh[i]->poc < d->cur->poc)
                before[nb++] = sh[i];
            else
                after[na++] = sh[i];
        qsort(before, (size_t)nb, sizeof *before, by_poc_desc);
        qsort(after, (size_t)na, sizeof *after, by_poc_asc);
        for (int i = 0; i < nb; i++)
            list[0][n[0]++] = before[i];
        for (int i = 0; i < na; i++)
            list[0][n[0]++] = after[i];
        for (int i = 0; i < na; i++)
            list[1][n[1]++] = after[i];
        for (int i = 0; i < nb; i++)
            list[1][n[1]++] = before[i];
    }
    for (int l = 0; l < (s->type == 1 ? 2 : 1); l++)
        for (int i = 0; i < nl; i++)
            list[l][n[l]++] = lg[i];
    /* two lists alike of more than one picture: the second's first two
       change places */
    if (s->type == 1 && n[1] > 1 && n[0] == n[1] &&
        !memcmp(list[0], list[1], sizeof(list[0][0]) * (size_t)n[0])) {
        struct h264_pic *t = list[1][0];
        list[1][0] = list[1][1];
        list[1][1] = t;
    }
}

/* one list's changes (8.2.4.3): the picture named put at the next place,
   the others moved down past it */
static void list_modify(struct h264_dec *d, const struct h264_slice *s,
                        const struct list_mod *m, struct h264_pic **list,
                        int len)
{
    int max_fn = 1 << s->sps->log2_max_frame_num;
    int pred = s->frame_num, at = 0;
    for (int k = 0; k < m->n && at < len; k++) {
        struct h264_pic *found = NULL;
        if (m->op[k].idc < 2) {
            int diff = (int)(m->op[k].v % (uint32_t)max_fn) + 1;
            int no_wrap = m->op[k].idc == 0 ? pred - diff : pred + diff;
            if (no_wrap < 0)
                no_wrap += max_fn;
            if (no_wrap >= max_fn)
                no_wrap -= max_fn;
            pred = no_wrap;
            int num = no_wrap > s->frame_num ? no_wrap - max_fn : no_wrap;
            for (int i = 0; i < H264_DPB; i++)
                if (d->dpb[i].used && d->dpb[i].ref == 1 &&
                    &d->dpb[i] != d->cur && d->dpb[i].pic_num == num)
                    found = &d->dpb[i];
        } else {
            for (int i = 0; i < H264_DPB; i++)
                if (d->dpb[i].used && d->dpb[i].ref == 2 &&
                    &d->dpb[i] != d->cur &&
                    d->dpb[i].long_idx == (int)m->op[k].v)
                    found = &d->dpb[i];
        }
        if (!found)
            continue; /* a picture that is not there: the list as it is */
        for (int c = len; c > at; c--)
            list[c] = list[c - 1];
        list[at++] = found;
        int to = at;
        for (int c = at; c <= len; c++)
            if (list[c] != found)
                list[to++] = list[c];
    }
}

/* a bi-predicted pair's implicit weight of its second picture, of 64
   (8.4.2.3.1), and the first's temporal scale; INT_MIN: no scale */
static int dist_scale(const struct h264_pic *cur, const struct h264_pic *r0,
                      const struct h264_pic *r1)
{
    int tb = h264_clip(cur->poc - r0->poc, -128, 127);
    int td = h264_clip(r1->poc - r0->poc, -128, 127);
    if (td == 0 || r0->ref == 2)
        return INT_MIN;
    int tx = (16384 + abs(td / 2)) / td;
    return h264_clip((tb * tx + 32) >> 6, -1024, 1023);
}

static int lists_build(struct h264_dec *d, struct h264_slice *s,
                       const struct list_mod mod[2])
{
    struct h264_pic *list[2][33];
    int n[2];
    memset(list, 0, sizeof list);
    lists_init(d, s, list, n);
    for (int l = 0; l < (s->type == 1 ? 2 : 1); l++) {
        list_modify(d, s, &mod[l], list[l], s->n_ref[l]);
        /* a place without a picture (a stream cut, or broken): any
           picture stands in, so nothing reads outside one */
        struct h264_pic *any = NULL;
        for (int i = 0; i < 33 && !any; i++)
            any = list[l][i];
        for (int i = 0; i < H264_DPB && !any; i++)
            if (d->dpb[i].used && &d->dpb[i] != d->cur)
                any = &d->dpb[i];
        if (!any)
            return h264_fail(d, "a slice predicted from pictures the "
                                "stream does not have");
        for (int i = 0; i < s->n_ref[l]; i++)
            s->ref[l][i] = list[l][i] ? list[l][i] : any;
    }
    if (s->type != 1)
        return 0;
    for (int i = 0; i < s->n_ref[0]; i++) {
        s->dist_scale[i] = dist_scale(d->cur, s->ref[0][i], s->ref[1][0]);
        for (int j = 0; j < s->n_ref[1]; j++) {
            int ds = dist_scale(d->cur, s->ref[0][i], s->ref[1][j]);
            int w1 = ds == INT_MIN ? 32 : ds >> 2;
            if (s->ref[1][j]->ref == 2 || w1 < -64 || w1 > 128)
                w1 = 32;
            s->implicit[i][j] = (int8_t)w1;
        }
    }
    return 0;
}

/* ---- a picture's start ---- */

/* A picture given out: its planes go to the queue the caller reads, and
   it takes spare ones (or new ones) in their place, so its slot can be
   decoded into at once; a picture still referred to is copied instead. 0, or -1
   when the queue is full or memory is. */
static int give_out(struct h264_dec *d, struct h264_pic *p)
{
    struct h264_frame f = {{NULL, NULL, NULL}, 0};
    size_t mbs = (size_t)d->mb_w * (size_t)d->mb_h;
    if (d->n_out == H264_OUTQ)
        return -1;
    if (d->n_spare) {
        f = d->spare[--d->n_spare];
    } else {
        f.plane[0] = malloc(mbs * 256);
        f.plane[1] = malloc(mbs * 64);
        f.plane[2] = malloc(mbs * 64);
        if (!f.plane[0] || !f.plane[1] || !f.plane[2]) {
            for (int k = 0; k < 3; k++)
                free(f.plane[k]);
            return -1;
        }
    }
    struct h264_frame *o = &d->out[d->n_out++];
    o->time = p->time;
    for (int k = 0; k < 3; k++) {
        if (p->ref) { /* still referred to: it keeps its samples */
            memcpy(f.plane[k], p->plane[k], mbs * (k ? 64 : 256));
            o->plane[k] = f.plane[k];
        } else {
            o->plane[k] = p->plane[k];
            p->plane[k] = f.plane[k];
        }
    }
    p->output = 0;
    return 0;
}

const struct h264_frame *h264_out_first(const struct h264_dec *d)
{
    return d->n_out ? &d->out[0] : NULL;
}

void h264_out_taken(struct h264_dec *d)
{
    if (!d->n_out)
        return;
    if (d->n_spare < H264_OUTQ)
        d->spare[d->n_spare++] = d->out[0];
    else
        for (int k = 0; k < 3; k++)
            free(d->out[0].plane[k]);
    memmove(d->out, d->out + 1, sizeof(d->out[0]) * (size_t)--d->n_out);
}

/* the picture waiting for its output with the lowest order count */
static struct h264_pic *first_waiting(struct h264_dec *d, int *waiting)
{
    struct h264_pic *first = NULL;
    *waiting = 0;
    for (int i = 0; i < H264_DPB; i++)
        if (d->dpb[i].used && d->dpb[i].output) {
            (*waiting)++;
            if (!first || d->dpb[i].poc < first->poc)
                first = &d->dpb[i];
        }
    return first;
}

/* a slot for the picture: one that is neither a reference nor waiting for
   its output, the earliest waiting ones given out until there is one */
static struct h264_pic *free_slot(struct h264_dec *d)
{
    for (;;) {
        for (int i = 0; i < H264_DPB; i++)
            if (!d->dpb[i].used || (!d->dpb[i].ref && !d->dpb[i].output)) {
                d->dpb[i].used = 0;
                return &d->dpb[i];
            }
        int waiting;
        struct h264_pic *first = first_waiting(d, &waiting);
        if (!first) { /* every slot a reference: the stream's fault */
            for (int i = 0; i < H264_DPB; i++)
                d->dpb[i].ref = 0;
            continue;
        }
        if (give_out(d, first) != 0)
            return NULL;
    }
}

int h264_slice_header(struct h264_dec *d, struct h264_br *b, int nal_type,
                      int nal_ref_idc, int *new_picture)
{
    struct h264_slice *s = &d->sl;
    struct list_mod mod[2] = {{0}, {0}};
    int first_mb = (int)br_ue(b);
    uint32_t type = br_ue(b), pps_id = br_ue(b);
    if (type > 9 || type % 5 > 2)
        return h264_fail(d, "switching slices (SP, SI) are not decoded");
    if (pps_id >= H264_MAX_PPS || !d->pps[pps_id].valid ||
        !d->sps[d->pps[pps_id].sps].valid)
        return h264_fail(d, "a slice without its parameter sets");
    int first = !d->cur || *new_picture;
    int num = first ? 1 : s->num + 1;
    memset(s, 0, sizeof *s);
    s->num = num;
    s->type = (int)(type % 5);
    s->first_mb = first_mb;
    s->pps = &d->pps[pps_id];
    s->sps = &d->sps[s->pps->sps];
    s->idr = nal_type == 5;
    s->nal_ref_idc = nal_ref_idc;
    s->frame_num = (int)br_bits(b, s->sps->log2_max_frame_num);
    if (s->idr)
        s->idr_pic_id = (int)br_ue(b);
    if (s->sps->poc_type == 0) {
        s->poc_lsb = (int)br_bits(b, s->sps->log2_max_poc_lsb);
        if (s->pps->pic_order_present)
            s->delta_poc_bottom = br_se(b);
    } else if (s->sps->poc_type == 1 && !s->sps->delta_pic_order_always_zero) {
        s->delta_poc[0] = br_se(b);
        if (s->pps->pic_order_present)
            s->delta_poc[1] = br_se(b);
    }
    if (s->pps->redundant_pic_cnt && br_ue(b) != 0)
        return 1; /* a redundant copy: passed over */
    if (s->type == 1)
        s->direct_spatial = (int)br_bit(b);
    s->n_ref[0] = s->pps->refs_default[0];
    s->n_ref[1] = s->pps->refs_default[1];
    if (s->type != 2 && br_bit(b)) {
        s->n_ref[0] = (int)br_ue(b) + 1;
        if (s->type == 1)
            s->n_ref[1] = (int)br_ue(b) + 1;
    }
    if (s->type == 2)
        s->n_ref[0] = 0;
    if (s->type != 1)
        s->n_ref[1] = 0;
    if (s->n_ref[0] > 32 || s->n_ref[1] > 32)
        return h264_fail(d, "more reference pictures than a list holds");
    if (s->type != 2 && read_list_mod(b, &mod[0]) != 0)
        return h264_fail(d, "a broken reference list");
    if (s->type == 1 && read_list_mod(b, &mod[1]) != 0)
        return h264_fail(d, "a broken reference list");
    if ((s->pps->weighted_pred && s->type == 0) ||
        (s->pps->weighted_bipred == 1 && s->type == 1))
        read_weights(b, s);
    if (nal_ref_idc && read_marking(b, s) != 0)
        return h264_fail(d, "a broken reference marking");
    if (s->pps->cabac && s->type != 2)
        s->cabac_init_idc = (int)br_ue(b);
    s->qp = s->pps->init_qp + br_se(b);
    if (s->pps->deblock_control) {
        s->deblock_off = (int)br_ue(b);
        if (s->deblock_off != 1) {
            s->alpha_off = br_se(b) * 2;
            s->beta_off = br_se(b) * 2;
        }
    }
    if (b->over || s->qp < 0 || s->qp > 51 || s->cabac_init_idc > 2 ||
        s->deblock_off > 2 || s->alpha_off < -12 || s->alpha_off > 12 ||
        s->beta_off < -12 || s->beta_off > 12 || s->luma_log2 > 7 ||
        s->chroma_log2 > 7 || first_mb >= s->sps->mb_w * s->sps->mb_h)
        return h264_fail(d, "a slice header out of bounds");
    if (first) {
        if (activate(d, s->sps) != 0)
            return -1;
        d->cur = free_slot(d);
        if (!d->cur)
            return h264_fail(d, "decoded pictures not taken, or out of "
                                "memory");
        struct h264_pic *p = d->cur;
        p->used = 1;
        p->ref = 0;
        p->output = 0;
        p->frame_num = s->frame_num;
        p->long_idx = 0;
        p->id = ++d->next_id;
        if (s->idr) /* nothing before an IDR picture is referred to */
            for (int i = 0; i < H264_DPB; i++)
                if (&d->dpb[i] != p)
                    d->dpb[i].ref = 0;
        p->poc = order_count(d, s);
        memset(d->mb, 0, sizeof(*d->mb) * (size_t)d->mb_w * (size_t)d->mb_h);
        *new_picture = 0;
    }
    if (s->num >= 65535)
        return h264_fail(d, "more slices than a picture may have");
    if (s->num >= d->cap_keep) {
        int cap = d->cap_keep ? d->cap_keep * 2 : 16;
        struct h264_slice_keep *k = realloc(d->keep, sizeof(*k) * (size_t)cap);
        if (!k)
            return h264_fail(d, "out of memory");
        d->keep = k;
        d->cap_keep = cap;
    }
    d->keep[s->num] = (struct h264_slice_keep){
        .deblock_off = (int8_t)s->deblock_off,
        .alpha_off = (int8_t)s->alpha_off,
        .beta_off = (int8_t)s->beta_off,
        .chroma_off = {(int8_t)s->pps->chroma_qp_offset[0],
                       (int8_t)s->pps->chroma_qp_offset[1]}};
    if (s->type != 2 && lists_build(d, s, mod) != 0)
        return -1;
    d->qp = s->qp;
    d->last_dqp = 0;
    return 0;
}

/* ---- a picture's end: the references kept (8.2.5), the output ---- */

static struct h264_pic *short_by_num(struct h264_dec *d, int num)
{
    for (int i = 0; i < H264_DPB; i++)
        if (d->dpb[i].used && d->dpb[i].ref == 1 && &d->dpb[i] != d->cur &&
            d->dpb[i].pic_num == num)
            return &d->dpb[i];
    return NULL;
}

static void drop_long(struct h264_dec *d, int idx, const struct h264_pic *but)
{
    for (int i = 0; i < H264_DPB; i++)
        if (d->dpb[i].used && d->dpb[i].ref == 2 && &d->dpb[i] != but &&
            d->dpb[i].long_idx == idx)
            d->dpb[i].ref = 0;
}

static void mark_adaptive(struct h264_dec *d, const struct h264_slice *s)
{
    struct h264_pic *cur = d->cur, *p;
    int max_fn = 1 << s->sps->log2_max_frame_num;
    /* the pictures' numbers as this picture sees them */
    for (int i = 0; i < H264_DPB; i++)
        if (d->dpb[i].used && d->dpb[i].ref == 1 && &d->dpb[i] != cur)
            d->dpb[i].pic_num = d->dpb[i].frame_num > s->frame_num
                                    ? d->dpb[i].frame_num - max_fn
                                    : d->dpb[i].frame_num;
    for (int k = 0; k < s->n_mmco; k++) {
        int a = s->mmco[k].a, b = s->mmco[k].b;
        switch (s->mmco[k].op) {
        case 1:
            if ((p = short_by_num(d, s->frame_num - (a + 1))))
                p->ref = 0;
            break;
        case 2:
            drop_long(d, a, NULL);
            break;
        case 3:
            if ((p = short_by_num(d, s->frame_num - (a + 1)))) {
                drop_long(d, b, p);
                p->ref = 2;
                p->long_idx = b;
            }
            break;
        case 4:
            for (int i = 0; i < H264_DPB; i++)
                if (d->dpb[i].used && d->dpb[i].ref == 2 &&
                    d->dpb[i].long_idx >= a)
                    d->dpb[i].ref = 0;
            break;
        case 5:
            for (int i = 0; i < H264_DPB; i++)
                if (&d->dpb[i] != cur)
                    d->dpb[i].ref = 0;
            /* the picture as if it began a sequence: its count 0 for
               what follows, the earlier pictures before it at the output */
            h264_flush(d);
            cur->frame_num = 0;
            cur->poc = 0;
            d->prev_frame_num = 0;
            d->prev_frame_num_offset = 0;
            d->prev_poc_msb = d->prev_poc_lsb = 0;
            break;
        case 6:
            drop_long(d, a, cur);
            cur->ref = 2;
            cur->long_idx = a;
            break;
        default:
            break;
        }
    }
}

static void mark_sliding(struct h264_dec *d, const struct h264_slice *s)
{
    int n = 0, max = s->sps->max_refs > 1 ? s->sps->max_refs : 1;
    int max_fn = 1 << s->sps->log2_max_frame_num;
    struct h264_pic *oldest = NULL;
    for (int i = 0; i < H264_DPB; i++) {
        struct h264_pic *p = &d->dpb[i];
        if (!p->used || !p->ref || p == d->cur)
            continue;
        n++;
        if (p->ref != 1)
            continue;
        p->frame_num_wrap =
            p->frame_num > s->frame_num ? p->frame_num - max_fn : p->frame_num;
        if (!oldest || p->frame_num_wrap < oldest->frame_num_wrap)
            oldest = p;
    }
    if (n >= max && oldest)
        oldest->ref = 0;
}

/* the pictures waiting given out while more wait than the stream lets */
static void bump(struct h264_dec *d, int keep_back)
{
    for (;;) {
        int waiting;
        struct h264_pic *first = first_waiting(d, &waiting);
        if (waiting <= keep_back || !first || give_out(d, first) != 0)
            return;
    }
}

void h264_flush(struct h264_dec *d)
{
    bump(d, 0);
}

int h264_picture_end(struct h264_dec *d)
{
    struct h264_pic *cur = d->cur;
    const struct h264_slice *s = &d->sl;
    if (!cur)
        return 0;
    cur->time = d->time;
    h264_deblock_picture(d);
    if (s->idr && !s->no_output_prior)
        h264_flush(d); /* an IDR picture: the earlier ones go out first */
    if (s->nal_ref_idc) {
        if (s->idr) {
            cur->ref = s->long_term_ref ? 2 : 1;
            cur->long_idx = 0;
        } else {
            if (s->adaptive)
                mark_adaptive(d, s);
            else
                mark_sliding(d, s);
            if (!cur->ref)
                cur->ref = 1;
        }
    }
    cur->output = 1;
    d->cur = NULL;
    /* how many pictures may wait for their turn: what the stream says, or
       as many as it may refer to */
    int back = s->sps->reorder >= 0 ? s->sps->reorder : H264_MAX_REFS;
    if (back > H264_MAX_REFS)
        back = H264_MAX_REFS;
    bump(d, back);
    return 0;
}
