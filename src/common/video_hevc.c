/* SPDX-License-Identifier: GPL-3.0-or-later
   Copyright (C) 2026 Maurizio Cammalleri */
/*
 * video_hevc.c - Janas's HEVC decoder as its callers see it (video.h):
 * the configuration of a track (hvcC: how many bytes a NAL unit's length
 * takes, arrays of parameter sets), then one coded frame at a time - its
 * NAL units, each unescaped and given to its parser (hevc.h) - and the
 * pictures in the order they are shown, as eight-bit planes (those of
 * more bits rounded) or as they were decoded.
 */
#include "video.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "hevc.h"

struct janas_hevc {
    struct hevc_dec d;
    int taken; /* the queue's first picture was given to the caller */
    uint8_t *plane8[3];
    size_t cap8[3];
};

/* a NAL unit: its payload unescaped into the decoder's buffer and read */
static int nal(struct hevc_dec *d, const uint8_t *p, size_t n)
{
    if (n < 2)
        return 0;
    int type = p[0] >> 1 & 63, layer = (p[0] & 1) << 5 | p[1] >> 3;
    int tid = (p[1] & 7) - 1;
    if (layer != 0 || tid < 0)
        return 0; /* another layer's: not this decoder's pictures */
    /* a unit that can only come before a picture's first slice ends the
       picture before it: its parameter sets may be about to change */
    if (d->cur && ((type >= 32 && type <= 37) || type == 39))
        hevc_picture_end(d);
    if (type == 36 || type == 37) { /* the sequence ends */
        d->after_eos = 1;
        return 0;
    }
    int slice = type <= 9 || (type >= 16 && type <= 21);
    if (!slice && type != 33 && type != 34)
        return 0; /* nothing the pictures need */
    if (n > d->cap_rbsp) {
        uint8_t *t = realloc(d->rbsp, n);
        if (!t)
            return hevc_fail(d, "out of memory");
        d->rbsp = t;
        d->cap_rbsp = n;
    }
    size_t len = h264_unescape(p + 2, n - 2, d->rbsp);
    br_init(&d->br, d->rbsp, len);
    if (type == 33)
        return hevc_read_sps(d, &d->br);
    if (type == 34)
        return hevc_read_pps(d, &d->br);
    int rc = hevc_slice_header(d, &d->br, type, tid);
    if (rc != 0)
        return rc < 0 ? -1 : 0;
    return hevc_slice_data(d);
}

/* the arrays of NAL units of an hvcC box, from its 23rd byte: 0, 1 when
   the box is broken, -1 when a unit is refused */
static int config_units(struct hevc_dec *d, const uint8_t *c, size_t n)
{
    size_t at = 23;
    for (int a = 0, arrays = c[22]; a < arrays; a++) {
        if (at + 3 > n)
            return 1;
        int count = c[at + 1] << 8 | c[at + 2];
        at += 3;
        for (int i = 0; i < count; i++) {
            if (at + 2 > n)
                return 1;
            size_t len = (size_t)c[at] << 8 | c[at + 1];
            at += 2;
            if (len > n - at)
                return 1;
            if (nal(d, c + at, len) != 0)
                return -1;
            at += len;
        }
    }
    return 0;
}

struct janas_hevc *janas_hevc_open(const uint8_t *c, size_t n, char *why,
                                   size_t wn)
{
    struct janas_hevc *h = calloc(1, sizeof *h);
    if (!h) {
        snprintf(why, wn, "out of memory");
        return NULL;
    }
    struct hevc_dec *d = &h->d;
    d->nal_len = 4;
    if (!c) /* the parameter sets come with the pictures */
        return h;
    int rc = n < 23 || c[0] != 1 ? 1 : 0;
    if (!rc) {
        d->nal_len = (c[21] & 3) + 1;
        rc = config_units(d, c, n);
    }
    if (rc != 0) {
        if (rc > 0)
            snprintf(why, wn, "not an HEVC configuration (hvcC)");
        else
            snprintf(why, wn, "%s", d->why);
        janas_hevc_close(h);
        return NULL;
    }
    return h;
}

int janas_hevc_decode(struct janas_hevc *h, const uint8_t *data, size_t n,
                      int64_t time, char *why, size_t wn)
{
    struct hevc_dec *d = &h->d;
    int rc = 0;
    size_t at = 0;
    d->time = time;
    while (rc == 0 && at + (size_t)d->nal_len <= n) {
        size_t len = 0;
        for (int i = 0; i < d->nal_len; i++)
            len = len << 8 | data[at + (size_t)i];
        at += (size_t)d->nal_len;
        if (len > n - at) {
            rc = hevc_fail(d, "a NAL unit past the end of its frame");
            break;
        }
        rc = nal(d, data + at, len);
        at += len;
    }
    /* what was decoded of the picture stands, broken or not */
    if (d->cur)
        hevc_picture_end(d);
    if (rc != 0)
        snprintf(why, wn, "%s", d->why);
    return rc;
}

int janas_hevc_unit(struct janas_hevc *h, const uint8_t *unit, size_t n,
                    int64_t time, char *why, size_t wn)
{
    struct hevc_dec *d = &h->d;
    d->time = time; /* a picture takes it when its first unit comes */
    int rc = nal(d, unit, n);
    if (rc != 0)
        snprintf(why, wn, "%s", d->why);
    return rc;
}

/* the frame's planes at eight bits a sample, in the decoder's own room */
static int to_eight(struct janas_hevc *h, const struct hevc_frame *o)
{
    for (int k = 0; k < 3; k++) {
        int w = o->width >> (k ? 1 : 0), ht = o->height >> (k ? 1 : 0);
        int depth = k ? o->depth_c : o->depth, sh = depth - 8;
        size_t count = (size_t)w * (size_t)ht;
        if (count > h->cap8[k]) {
            uint8_t *t = realloc(h->plane8[k], count);
            if (!t)
                return -1;
            h->plane8[k] = t;
            h->cap8[k] = count;
        }
        for (size_t i = 0; i < count; i++) {
            int v =
                sh ? (o->plane[k][i] + (1 << (sh - 1))) >> sh : o->plane[k][i];
            h->plane8[k][i] = (uint8_t)(v > 255 ? 255 : v);
        }
    }
    return 0;
}

int janas_hevc_frame(struct janas_hevc *h, struct janas_video_frame *f)
{
    struct hevc_dec *d = &h->d;
    if (h->taken) {
        hevc_out_taken(d);
        h->taken = 0;
    }
    const struct hevc_frame *o = hevc_out_first(d);
    if (!o || to_eight(h, o) != 0)
        return 0;
    f->width = o->width - o->crop[0] - o->crop[1];
    f->height = o->height - o->crop[2] - o->crop[3];
    for (int k = 0; k < 3; k++) {
        int sh = k ? 1 : 0;
        f->stride[k] = o->width >> sh;
        f->plane[k] = h->plane8[k] +
                      (size_t)(o->crop[2] >> sh) * (size_t)(o->width >> sh) +
                      (size_t)(o->crop[0] >> sh);
    }
    f->time = o->time;
    f->full_range = o->full_range;
    f->matrix = o->matrix;
    h->taken = 1;
    return 1;
}

int janas_hevc_frame_deep(const struct janas_hevc *h, const uint16_t *plane[3],
                          int stride[3])
{
    const struct hevc_frame *o = hevc_out_first(&h->d);
    if (!h->taken || !o)
        return 0;
    for (int k = 0; k < 3; k++) {
        int sh = k ? 1 : 0;
        stride[k] = o->width >> sh;
        plane[k] = o->plane[k] +
                   (size_t)(o->crop[2] >> sh) * (size_t)(o->width >> sh) +
                   (size_t)(o->crop[0] >> sh);
    }
    return o->depth;
}

void janas_hevc_end(struct janas_hevc *h)
{
    if (h->d.cur)
        hevc_picture_end(&h->d);
    hevc_flush(&h->d);
}

void janas_hevc_close(struct janas_hevc *h)
{
    if (!h)
        return;
    hevc_pictures_free(&h->d);
    free(h->d.rbsp);
    for (int k = 0; k < 3; k++)
        free(h->plane8[k]);
    free(h);
}
