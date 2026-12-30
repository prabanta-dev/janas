/* SPDX-License-Identifier: GPL-3.0-or-later
   Copyright (C) 2026 Maurizio Cammalleri */
/*
 * video_h264.c - Janas's H.264 decoder as its callers see it (video.h):
 * the configuration of an MP4 track (avcC: how many bytes a NAL unit's
 * length takes, the parameter sets), then one coded frame at a time - its
 * NAL units, each unescaped and given to its parser (h264.h) - and the
 * pictures in the order they are shown.
 */
#include "video.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "h264.h"

struct janas_h264 {
    struct h264_dec d;
    int taken; /* the queue's first picture was given to the caller */
};

/* a NAL unit: its payload unescaped into the decoder's buffer and read */
static int nal(struct h264_dec *d, const uint8_t *p, size_t n, int *fresh)
{
    if (n < 1)
        return 0;
    int ref_idc = p[0] >> 5 & 3, type = p[0] & 31;
    if (type != 1 && type != 5 && type != 7 && type != 8) {
        if (type >= 2 && type <= 4)
            return h264_fail(d, "data partitioning is not decoded");
        return 0; /* nothing the pictures need */
    }
    if (n > d->cap_rbsp) {
        uint8_t *t = realloc(d->rbsp, n);
        if (!t)
            return h264_fail(d, "out of memory");
        d->rbsp = t;
        d->cap_rbsp = n;
    }
    size_t len = h264_unescape(p + 1, n - 1, d->rbsp);
    br_init(&d->br, d->rbsp, len);
    if (type == 7)
        return h264_read_sps(d, &d->br);
    if (type == 8)
        return h264_read_pps(d, &d->br);
    int rc = h264_slice_header(d, &d->br, type, ref_idc, fresh);
    if (rc != 0)
        return rc < 0 ? -1 : 0;
    return d->sl.pps->cabac ? h264_cabac_slice_data(d)
                            : h264_cavlc_slice_data(d);
}

struct janas_h264 *janas_h264_open(const uint8_t *c, size_t n, char *why,
                                   size_t wn)
{
    struct janas_h264 *h = calloc(1, sizeof *h);
    if (!h) {
        snprintf(why, wn, "out of memory");
        return NULL;
    }
    struct h264_dec *d = &h->d;
    int bad = n < 7 || c[0] != 1, fresh = 1;
    size_t at = 5;
    d->nal_len = bad ? 4 : (c[4] & 3) + 1;
    /* the sequence sets, then the picture sets: a count, then each after
       its length of two bytes */
    for (int kind = 0; kind < 2 && !bad; kind++) {
        if (at >= n) {
            bad = 1;
            break;
        }
        int count = kind ? c[at] : c[at] & 31;
        at++;
        for (int i = 0; i < count && !bad; i++) {
            if (at + 2 > n) {
                bad = 1;
                break;
            }
            size_t len = (size_t)c[at] << 8 | c[at + 1];
            at += 2;
            if (len > n - at) {
                bad = 1;
                break;
            }
            if (nal(d, c + at, len, &fresh) != 0) {
                snprintf(why, wn, "%s", d->why);
                janas_h264_close(h);
                return NULL;
            }
            at += len;
        }
    }
    if (bad) {
        snprintf(why, wn, "not an H.264 configuration (avcC)");
        janas_h264_close(h);
        return NULL;
    }
    return h;
}

int janas_h264_decode(struct janas_h264 *h, const uint8_t *data, size_t n,
                      int64_t time, char *why, size_t wn)
{
    struct h264_dec *d = &h->d;
    int fresh = 1, rc = 0;
    size_t at = 0;
    d->time = time;
    while (rc == 0 && at + (size_t)d->nal_len <= n) {
        size_t len = 0;
        for (int i = 0; i < d->nal_len; i++)
            len = len << 8 | data[at + (size_t)i];
        at += (size_t)d->nal_len;
        if (len > n - at) {
            rc = h264_fail(d, "a NAL unit past the end of its frame");
            break;
        }
        rc = nal(d, data + at, len, &fresh);
        at += len;
    }
    /* what was decoded of the picture stands, broken or not */
    if (d->cur)
        h264_picture_end(d);
    if (rc != 0)
        snprintf(why, wn, "%s", d->why);
    return rc;
}

int janas_h264_frame(struct janas_h264 *h, struct janas_video_frame *f)
{
    struct h264_dec *d = &h->d;
    if (h->taken) {
        h264_out_taken(d);
        h->taken = 0;
    }
    const struct h264_frame *o = h264_out_first(d);
    const struct h264_sps *s = d->active;
    if (!o || !s)
        return 0;
    int lw = d->mb_w * 16;
    f->width = lw - s->crop[0] - s->crop[1];
    f->height = d->mb_h * 16 - s->crop[2] - s->crop[3];
    for (int k = 0; k < 3; k++) {
        int sh = k ? 1 : 0;
        f->stride[k] = lw >> sh;
        f->plane[k] = o->plane[k] +
                      (size_t)(s->crop[2] >> sh) * (size_t)(lw >> sh) +
                      (size_t)(s->crop[0] >> sh);
    }
    f->time = o->time;
    f->full_range = s->full_range;
    f->matrix = s->matrix;
    h->taken = 1;
    return 1;
}

void janas_h264_end(struct janas_h264 *h)
{
    h264_flush(&h->d);
}

void janas_h264_close(struct janas_h264 *h)
{
    if (!h)
        return;
    h264_pictures_free(&h->d);
    free(h->d.rbsp);
    free(h);
}
