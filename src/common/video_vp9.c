/* SPDX-License-Identifier: GPL-3.0-or-later
   Copyright (C) 2026 Maurizio Cammalleri */
/*
 * video_vp9.c - Janas's VP9 decoder as its callers see it (video.h): a
 * container's sample is a frame or a superframe (several frames and an
 * index, Annex B: a hidden reference frame and the one shown, mostly);
 * each frame is decoded (6.1, 8.1), kept in the reference slots its
 * header names (8.10), and given out when it says so (8.9), as eight-bit
 * planes or as decoded.
 */
#include "video.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "vp9.h"

struct janas_vp9 {
    struct vp9_dec d;
    struct vp9_buf *shown; /* given to the caller, held until the next */
    uint8_t *plane8[3];
    size_t cap8[3];
};

/* ---- frames' memory ---- */

static void buf_unref(struct vp9_buf *b)
{
    if (!b || --b->refs > 0)
        return;
    for (int k = 0; k < 3; k++)
        free(b->plane[k]);
    free(b);
}

/* a frame for the size in the header: planes of whole superblocks */
static struct vp9_buf *buf_new(const struct vp9_dec *d)
{
    struct vp9_buf *b = calloc(1, sizeof *b);
    if (!b)
        return NULL;
    b->refs = 1;
    b->width = d->frame_width;
    b->height = d->frame_height;
    b->depth = d->bit_depth;
    b->color_space = d->color_space;
    b->full_range = d->color_range;
    b->time = d->time;
    for (int k = 0; k < 3; k++) {
        int sh = k ? 1 : 0;
        b->stride[k] = (d->alloc_cols * 8) >> sh;
        size_t n = (size_t)b->stride[k] * (size_t)((d->alloc_rows * 8) >> sh);
        b->plane[k] = malloc(n * sizeof(uint16_t));
        if (!b->plane[k]) {
            buf_unref(b);
            return NULL;
        }
        /* what is never written (a broken frame) is grey, not old memory */
        for (size_t i = 0; i < n; i++)
            b->plane[k][i] = (uint16_t)(1 << (d->bit_depth - 1));
    }
    return b;
}

static void arrays_free(struct vp9_dec *d)
{
    free(d->mi);
    free(d->prev_mi);
    free(d->prev_segment_ids);
    for (int p = 0; p < 3; p++) {
        free(d->above_nonzero[p]);
        free(d->left_nonzero[p]);
        d->above_nonzero[p] = d->left_nonzero[p] = NULL;
    }
    free(d->above_partition);
    free(d->left_partition);
    free(d->above_seg_pred);
    free(d->left_seg_pred);
    d->mi = NULL;
    d->prev_mi = NULL;
    d->prev_segment_ids = NULL;
    d->above_partition = d->left_partition = NULL;
    d->above_seg_pred = d->left_seg_pred = NULL;
}

/* what a frame of the header's size needs per 8x8 block, cleared (7.2.6:
   a new size forgets the segmentation map and the vectors before) */
static int arrays_alloc(struct vp9_dec *d)
{
    arrays_free(d);
    d->alloc_cols = d->sb64_cols * 8;
    d->alloc_rows = d->sb64_rows * 8;
    size_t n = (size_t)d->alloc_cols * (size_t)d->alloc_rows;
    d->mi = calloc(n, sizeof *d->mi);
    d->prev_mi = calloc(n, sizeof *d->prev_mi);
    d->prev_segment_ids = calloc(n, 1);
    int ok = d->mi && d->prev_mi && d->prev_segment_ids;
    for (int p = 0; p < 3; p++) {
        d->above_nonzero[p] = calloc((size_t)d->alloc_cols * 2 + 16, 1);
        d->left_nonzero[p] = calloc((size_t)d->alloc_rows * 2 + 16, 1);
        ok = ok && d->above_nonzero[p] && d->left_nonzero[p];
    }
    d->above_partition = calloc((size_t)d->alloc_cols + 8, 1);
    d->left_partition = calloc((size_t)d->alloc_rows + 8, 1);
    d->above_seg_pred = calloc((size_t)d->alloc_cols + 8, 1);
    d->left_seg_pred = calloc((size_t)d->alloc_rows + 8, 1);
    ok = ok && d->above_partition && d->left_partition && d->above_seg_pred &&
         d->left_seg_pred;
    return ok ? 0 : vp9_fail(d, "out of memory");
}

/* ---- one frame (6.1, 8.1) ---- */

static void give_out(struct vp9_dec *d, struct vp9_buf *b)
{
    if (d->n_out == (int)(sizeof d->out / sizeof d->out[0])) {
        buf_unref(d->out[0]); /* nobody takes them: the oldest is lost */
        memmove(d->out, d->out + 1, sizeof d->out - sizeof d->out[0]);
        d->n_out--;
    }
    b->refs++;
    b->time = d->time;
    d->out[d->n_out++] = b;
}

/* the reference frames of an inter frame are there and of its kind (their
   sizes are looked at where a block predicts from one: 8.5.2.3) */
static int check_refs(struct vp9_dec *d)
{
    for (int i = 0; i < 3; i++) {
        const struct vp9_buf *r = d->slot[d->ref_frame_idx[i]];
        if (!r)
            return vp9_fail(d, "a VP9 frame predicted from one that is not "
                               "there");
        if (r->depth != d->bit_depth)
            return vp9_fail(d, "a VP9 frame predicted from one of another "
                               "bit depth");
    }
    return 0;
}

/* 8.10, and step 3 of 8.1 */
static void frame_done(struct vp9_dec *d)
{
    size_t n = (size_t)d->alloc_cols * (size_t)d->alloc_rows;
    if (d->segmentation_enabled && d->segmentation_update_map)
        for (size_t i = 0; i < n; i++)
            d->prev_segment_ids[i] = d->mi[i].segment_id;
    if (d->show_frame)
        give_out(d, d->cur);
    for (int i = 0; i < NUM_REF_FRAMES; i++)
        if (d->refresh_frame_flags >> i & 1) {
            buf_unref(d->slot[i]);
            d->slot[i] = d->cur;
            d->cur->refs++;
        }
    for (size_t i = 0; i < n; i++) {
        const struct vp9_mi *m = &d->mi[i];
        d->prev_mi[i] = (struct vp9_prev_mi){
            .ref_frame = {m->ref_frame[0], m->ref_frame[1]},
            .mv = {{m->sub_mvs[0][3][0], m->sub_mvs[0][3][1]},
                   {m->sub_mvs[1][3][0], m->sub_mvs[1][3][1]}}};
    }
}

static int decode_frame(struct vp9_dec *d, const uint8_t *p, size_t sz)
{
    br_init(&d->br, p, sz);
    if (vp9_uncompressed_header(d) != 0)
        return -1;
    if (d->show_existing_frame) {
        struct vp9_buf *b = d->slot[d->frame_to_show_map_idx];
        if (!b)
            return vp9_fail(d, "a VP9 frame to show that is not there");
        give_out(d, b);
        return 0;
    }
    if (d->frame_width > VP9_MAX_SIDE || d->frame_height > VP9_MAX_SIDE ||
        (int64_t)d->frame_width * d->frame_height > (int64_t)1 << 26)
        return vp9_fail(d, "a VP9 picture of %d x %d is not decoded",
                        d->frame_width, d->frame_height);
    if (d->header_size_in_bytes == 0)
        return vp9_fail(d, "a VP9 frame without its compressed header");
    if (d->size_known == 2 || !d->mi) {
        if (arrays_alloc(d) != 0)
            return -1;
        d->size_known = 1;
    }
    if (!d->frame_is_intra && check_refs(d) != 0)
        return -1;
    /* the block arrays start empty: a frame's blocks are all written
       before they are read, but for a broken stream's */
    memset(d->mi, 0,
           (size_t)d->alloc_cols * (size_t)d->alloc_rows * sizeof *d->mi);
    d->bad_ref = 0;
    d->cur = buf_new(d);
    if (!d->cur)
        return vp9_fail(d, "out of memory");
    int rc = vp9_init_bool(d, (size_t)d->header_size_in_bytes);
    if (rc == 0) {
        rc = vp9_compressed_header(d);
        vp9_exit_bool(d);
    }
    if (rc == 0) {
        size_t used = d->br.pos / 8;
        rc = used < sz ? vp9_decode_tiles(d, sz - used)
                       : vp9_fail(d, "a VP9 frame cut short");
    }
    if (rc == 0 && d->bad_ref)
        rc = vp9_fail(d, "a VP9 block predicted from a frame of a size too "
                         "different");
    if (rc == 0) {
        vp9_refresh_probs(d);
        if (d->loop_filter_level)
            vp9_loop_filter(d);
        frame_done(d);
    }
    buf_unref(d->cur);
    d->cur = NULL;
    return rc;
}

/* ---- the decoder's face ---- */

struct janas_vp9 *janas_vp9_open(const uint8_t *config, size_t n, char *why,
                                 size_t wn)
{
    (void)config; /* vpcC says nothing the frames do not say themselves */
    (void)n;
    struct janas_vp9 *h = calloc(1, sizeof *h);
    if (!h)
        snprintf(why, wn, "out of memory");
    return h;
}

int janas_vp9_decode(struct janas_vp9 *h, const uint8_t *data, size_t n,
                     int64_t time, char *why, size_t wn)
{
    struct vp9_dec *d = &h->d;
    size_t sizes[8], count = 0, total = n;
    d->time = time;
    /* a superframe's index (Annex B): a marker byte, the frames' sizes,
       the marker again */
    if (n) {
        uint8_t c = data[n - 1];
        size_t frames = (size_t)(c & 7) + 1, mag = (size_t)(c >> 3 & 3) + 1;
        size_t index = 2 + mag * frames;
        if ((c & 0xe0) == 0xc0 && n >= index && data[n - index] == c) {
            const uint8_t *x = data + n - index + 1;
            size_t sum = 0;
            for (size_t i = 0; i < frames; i++) {
                size_t s = 0;
                for (size_t k = 0; k < mag; k++)
                    s |= (size_t)x[i * mag + k] << (8 * k);
                sizes[count++] = s;
                sum += s;
            }
            total = n - index;
            if (sum > total)
                count = 0; /* not an index after all */
        }
    }
    if (!count) {
        sizes[0] = n;
        count = 1;
        total = n;
    }
    int rc = 0, before = d->n_out;
    size_t at = 0;
    for (size_t i = 0; i < count && rc == 0; i++) {
        if (sizes[i])
            rc = decode_frame(d, data + at, sizes[i]);
        at += sizes[i];
    }
    /* a superframe shows one picture: the last of those its frames say to
       show (the layers of a scalable stream, the lower ones first) */
    while (d->n_out > before + 1) {
        buf_unref(d->out[before]);
        memmove(d->out + before, d->out + before + 1,
                (size_t)(d->n_out - before - 1) * sizeof d->out[0]);
        d->n_out--;
    }
    if (rc != 0)
        snprintf(why, wn, "%s", d->why);
    return rc;
}

static int to_eight(struct janas_vp9 *h, const struct vp9_buf *b)
{
    for (int k = 0; k < 3; k++) {
        int sh = k ? 1 : 0, w = (b->width + sh) >> sh;
        int ht = (b->height + sh) >> sh, down = b->depth - 8;
        size_t count = (size_t)w * (size_t)ht;
        if (count > h->cap8[k]) {
            uint8_t *t = realloc(h->plane8[k], count);
            if (!t)
                return -1;
            h->plane8[k] = t;
            h->cap8[k] = count;
        }
        for (int y = 0; y < ht; y++) {
            const uint16_t *src =
                b->plane[k] + (size_t)y * (size_t)b->stride[k];
            uint8_t *dst = h->plane8[k] + (size_t)y * (size_t)w;
            for (int x = 0; x < w; x++) {
                int v = down ? (src[x] + (1 << (down - 1))) >> down : src[x];
                dst[x] = (uint8_t)(v > 255 ? 255 : v);
            }
        }
    }
    return 0;
}

int janas_vp9_frame(struct janas_vp9 *h, struct janas_video_frame *f)
{
    struct vp9_dec *d = &h->d;
    buf_unref(h->shown);
    h->shown = NULL;
    if (!d->n_out)
        return 0;
    struct vp9_buf *b = d->out[0];
    memmove(d->out, d->out + 1, (size_t)(d->n_out - 1) * sizeof d->out[0]);
    d->n_out--;
    h->shown = b;
    if (to_eight(h, b) != 0)
        return 0;
    f->width = b->width;
    f->height = b->height;
    for (int k = 0; k < 3; k++) {
        f->plane[k] = h->plane8[k];
        f->stride[k] = k ? (b->width + 1) >> 1 : b->width;
    }
    f->time = b->time;
    f->full_range = b->full_range;
    f->matrix = b->color_space == CS_BT_709    ? 1
                : b->color_space == CS_BT_601  ? 6
                : b->color_space == CS_BT_2020 ? 9
                                               : 2;
    return 1;
}

int janas_vp9_frame_deep(const struct janas_vp9 *h, const uint16_t *plane[3],
                         int stride[3])
{
    if (!h->shown)
        return 0;
    for (int k = 0; k < 3; k++) {
        plane[k] = h->shown->plane[k];
        stride[k] = h->shown->stride[k];
    }
    return h->shown->depth;
}

void janas_vp9_end(struct janas_vp9 *h)
{
    (void)h; /* every frame shown is given out as it is decoded */
}

void janas_vp9_close(struct janas_vp9 *h)
{
    if (!h)
        return;
    struct vp9_dec *d = &h->d;
    buf_unref(h->shown);
    for (int i = 0; i < d->n_out; i++)
        buf_unref(d->out[i]);
    for (int i = 0; i < NUM_REF_FRAMES; i++)
        buf_unref(d->slot[i]);
    arrays_free(d);
    for (int k = 0; k < 3; k++)
        free(h->plane8[k]);
    free(h);
}
