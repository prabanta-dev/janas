/* SPDX-License-Identifier: GPL-3.0-or-later
   Copyright (C) 2026 Maurizio Cammalleri */
/*
 * video_frames.c - pictures out of a video file (video.h): the file's
 * track of pictures (MP4, MOV, Matroska or WebM; H.264, HEVC or VP9), and the
 * frames asked for given as 8-bit RGB with the time each is shown at - each
 * decoded from the key frame before it, so a long video costs the frames near
 * the ones wanted, not all of them. Colours: the matrix the stream names
 * (BT.709), BT.601 for any other or none, the range it says (16-235 unless
 * full); a chroma sample serves the four luma samples of its square, as the
 * plain conversions do.
 */
#include "video.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "image.h"

static inline uint8_t clip8(int v)
{
    return (uint8_t)(v < 0 ? 0 : v > 255 ? 255 : v);
}

/* a decoded picture as RGB: 0, or -1 on memory */
static int to_rgb(const struct janas_video_frame *f, struct janas_image *im)
{
    /* 16 bits of fraction: the luma's gain, then Cr to red, Cb to blue,
       and both to green */
    static const int K601[2][5] = {{76309, 104597, 132201, 25675, 53279},
                                   {65536, 91881, 116130, 22554, 46802}};
    static const int K709[2][5] = {{76309, 117489, 138438, 13975, 34925},
                                   {65536, 103206, 121609, 12276, 30679}};
    const int *k = (f->matrix == 1 ? K709 : K601)[f->full_range ? 1 : 0];
    int black = f->full_range ? 0 : 16;
    im->w = f->width;
    im->h = f->height;
    im->rgb = malloc((size_t)f->width * (size_t)f->height * 3);
    if (!im->rgb)
        return -1;
    for (int y = 0; y < f->height; y++) {
        const uint8_t *py = f->plane[0] + (size_t)y * (size_t)f->stride[0];
        const uint8_t *pu =
            f->plane[1] + (size_t)(y / 2) * (size_t)f->stride[1];
        const uint8_t *pv =
            f->plane[2] + (size_t)(y / 2) * (size_t)f->stride[2];
        uint8_t *o = im->rgb + (size_t)y * (size_t)f->width * 3;
        for (int x = 0; x < f->width; x++) {
            int l = (py[x] - black) * k[0] + 32768;
            int u = pu[x / 2] - 128, v = pv[x / 2] - 128;
            *o++ = clip8((l + k[1] * v) >> 16);
            *o++ = clip8((l - k[3] * u - k[4] * v) >> 16);
            *o++ = clip8((l + k[2] * u) >> 16);
        }
    }
    return 0;
}

int janas_video_info(const uint8_t *d, size_t n, struct janas_video_info *vi,
                     char *why, size_t wn)
{
    struct janas_video_track t;
    if (janas_video_track(d, n, &t, why, wn) != 0)
        return -1;
    memset(vi, 0, sizeof *vi);
    vi->frames = (int)t.count;
    vi->width = t.width;
    vi->height = t.height;
    /* frames a second: their count over the time they span */
    int64_t lo = 0, hi = 0;
    for (size_t i = 0; i < t.count; i++) {
        if (!i || t.time[i] < lo)
            lo = t.time[i];
        if (!i || t.time[i] > hi)
            hi = t.time[i];
    }
    if (t.count > 1 && hi > lo)
        vi->fps = (double)(t.count - 1) * t.timescale / (double)(hi - lo);
    vi->codec = janas_video_codec_name(t.codec);
    janas_video_track_free(&t);
    if (!vi->codec) {
        snprintf(why, wn,
                 "a video codec this does not decode yet (only H.264, HEVC "
                 "and VP9)");
        return -1;
    }
    return 0;
}

/* ---- the frames asked for ---- */

int janas_video_seek = 1;

/* the next picture wanted given to the reader; *next moved past it and
   past the same one asked again: 0, or -1 with the reason */
static int give(const struct janas_video_frame *f, uint32_t timescale,
                const int *want, int n_want, int *next,
                janas_video_frame_fn *fn, void *ctx, char *why, size_t wn)
{
    struct janas_image im;
    if (to_rgb(f, &im) != 0) {
        snprintf(why, wn, "out of memory");
        return -1;
    }
    int stop = fn(ctx, *next, &im, (double)f->time / (double)timescale) != 0;
    janas_image_free(&im);
    if (stop) {
        snprintf(why, wn, "stopped by the frames' reader");
        return -1;
    }
    int w = want[*next];
    while (*next < n_want && want[*next] == w)
        (*next)++;
    return 0;
}

/* every frame decoded from the file's first, the pictures counted as they
   are shown: the wanted ones from *next on */
static int from_the_start(const uint8_t *d, const struct janas_video_track *t,
                          const int *want, int n_want, int *next,
                          janas_video_frame_fn *fn, void *ctx, char *why,
                          size_t wn)
{
    struct janas_video_dec *h = janas_video_dec_open(t, why, wn);
    if (!h)
        return -1;
    int shown = 0, bad = 0;
    for (size_t i = 0; i <= t->count && *next < n_want && !bad; i++) {
        if (i < t->count)
            bad = janas_video_dec_decode(h, d + t->off[i], t->len[i],
                                         t->time[i], why, wn) != 0;
        else
            janas_video_dec_end(h);
        struct janas_video_frame f;
        while (!bad && janas_video_dec_frame(h, &f)) {
            if (*next < n_want && want[*next] == shown)
                bad = give(&f, t->timescale, want, n_want, next, fn, ctx, why,
                           wn) != 0;
            shown++;
        }
    }
    if (!bad && *next < n_want) {
        snprintf(why, wn, "the video has %d pictures, fewer than asked", shown);
        bad = 1;
    }
    janas_video_dec_close(h);
    return bad ? -1 : 0;
}

struct shown {
    int64_t time;
    size_t coded; /* the frame's place in the order of decoding */
};

static int by_time(const void *a, const void *b)
{
    const struct shown *x = a, *y = b;
    return x->time < y->time ? -1 : x->time > y->time;
}

/* whether a decoder can start at the coded frame i: a key frame, and for
   H.264 one with an IDR slice (a recovery point is a key frame to the
   containers, and not a clean start) */
static int clean_start(const uint8_t *d, const struct janas_video_track *t,
                       size_t i)
{
    if (!t->key[i])
        return 0;
    if (t->codec != 0x61766331u && t->codec != 0x61766333u) /* avc1, avc3 */
        return 1;
    if (!t->config || t->config_len < 5)
        return 0;
    size_t nl = (size_t)(t->config[4] & 3) + 1, at = 0;
    const uint8_t *p = d + t->off[i];
    while (at + nl < t->len[i]) {
        size_t len = 0;
        for (size_t k = 0; k < nl; k++)
            len = len << 8 | p[at + k];
        at += nl;
        if (len > t->len[i] - at)
            return 0;
        if (len && (p[at] & 31) == 5)
            return 1;
        at += len;
    }
    return 0;
}

/* where to start decoding for the coded frame j: the last clean start at
   or before it that is shown no later than it (a key frame's leading
   pictures, shown before it, need the key frame before); 0 if none */
static size_t start_for(const uint8_t *d, const struct janas_video_track *t,
                        size_t j)
{
    for (size_t k = j + 1; k-- > 0;)
        if (t->time[k] <= t->time[j] && clean_start(d, t, k))
            return k;
    return 0;
}

/* The wanted pictures, each decoded from the key frame before it and
   known by its time: 0, -1 with the reason, or 1 when a picture did not
   come where its time says (*next: the first not given yet) */
static int by_key_frames(const uint8_t *d, const struct janas_video_track *t,
                         const struct shown *order, const int *want, int n_want,
                         int *next, janas_video_frame_fn *fn, void *ctx,
                         char *why, size_t wn)
{
    struct janas_video_dec *h = NULL;
    size_t fed = 0; /* the next coded frame the decoder gets */
    int rc = 0, ended = 0;
    while (rc == 0 && *next < n_want) {
        if (want[*next] < 0 || (size_t)want[*next] >= t->count) {
            snprintf(why, wn, "the video has %zu pictures, fewer than asked",
                     t->count);
            rc = -1;
            break;
        }
        size_t j = order[want[*next]].coded, s = start_for(d, t, j);
        if (!h || s > fed) { /* a key frame ahead: nothing between is read */
            janas_video_dec_close(h);
            h = janas_video_dec_open(t, why, wn);
            if (!h) {
                rc = -1;
                break;
            }
            fed = s;
            ended = 0;
        }
        int found = 0;
        while (rc == 0 && !found) {
            struct janas_video_frame f;
            while (rc == 0 && !found && janas_video_dec_frame(h, &f)) {
                if (f.time == t->time[j]) {
                    found = 1;
                    rc = give(&f, t->timescale, want, n_want, next, fn, ctx,
                              why, wn);
                } else if (f.time > t->time[j]) {
                    rc = 1; /* passed without being shown */
                }
            }
            if (rc != 0 || found)
                break;
            if (ended) {
                rc = 1;
            } else if (fed < t->count) {
                if (janas_video_dec_decode(h, d + t->off[fed], t->len[fed],
                                           t->time[fed], why, wn) != 0)
                    rc = -1;
                fed++;
            } else {
                janas_video_dec_end(h);
                ended = 1;
            }
        }
    }
    janas_video_dec_close(h);
    return rc;
}

int janas_video_frames(const uint8_t *d, size_t n, const int *want, int n_want,
                       janas_video_frame_fn *fn, void *ctx, char *why,
                       size_t wn)
{
    struct janas_video_track t;
    if (janas_video_track(d, n, &t, why, wn) != 0)
        return -1;
    int next = 0, rc = 1;
    /* the order the pictures are shown in, by their times: each its own */
    struct shown *order =
        janas_video_seek && t.count ? malloc(t.count * sizeof *order) : NULL;
    if (order) {
        for (size_t i = 0; i < t.count; i++)
            order[i] = (struct shown){t.time[i], i};
        qsort(order, t.count, sizeof *order, by_time);
        int distinct = 1;
        for (size_t i = 1; i < t.count && distinct; i++)
            distinct = order[i].time != order[i - 1].time;
        if (distinct)
            rc = by_key_frames(d, &t, order, want, n_want, &next, fn, ctx, why,
                               wn);
        free(order);
    }
    /* times that say nothing, or a file that does not keep to them: the
       pictures counted from the first */
    if (rc > 0)
        rc = from_the_start(d, &t, want, n_want, &next, fn, ctx, why, wn);
    janas_video_track_free(&t);
    return rc;
}
