/* SPDX-License-Identifier: GPL-3.0-or-later
   Copyright (C) 2026 Maurizio Cammalleri */
/*
 * test_hevc.c - Janas's HEVC decoder (src/common/hevc*.c, video_hevc.c) on
 * small clips coded the ways x265 can - intra alone, P and B frames with a
 * pyramid and weights, wavefront rows, 10 bits, slices with scaling lists
 * and transform skip, asymmetric partitions under constrained intra with a
 * cropped size, lossless units, an open GOP whose leading pictures are
 * passed over: the pictures of each must be, sample for sample, those
 * ffmpeg decodes (the standard's decoding is exact), by their hash. Then
 * the frames as RGB (video_frames.c), and thousands of corrupted and cut
 * copies of each clip, which must be decoded or refused, never more (the
 * sanitizer builds watch). Tiles, PCM, dependent slice segments and
 * long-term pictures, which x265 does not write, are checked outside the
 * repository on the JCT-VC conformance bitstreams.
 */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "common/image.h"
#include "common/video.h"
#include "test_hevc_data.h"

static int failures;

#define CHECK(c, ...)                                                          \
    do {                                                                       \
        if (!(c)) {                                                            \
            fprintf(stderr, "test_hevc: " __VA_ARGS__);                        \
            fputc('\n', stderr);                                               \
            failures++;                                                        \
        }                                                                      \
    } while (0)

static unsigned long long rng = 0x9e3779b97f4a7c15ULL;

static unsigned next(void)
{
    rng ^= rng << 13, rng ^= rng >> 7, rng ^= rng << 17;
    return (unsigned)(rng >> 33);
}

static unsigned long long fnv_more(unsigned long long h, const uint8_t *p,
                                   size_t n)
{
    for (size_t i = 0; i < n; i++)
        h = (h ^ p[i]) * 0x100000001b3ULL;
    return h;
}

/* A clip of n bytes decoded: how many pictures, their size, the hash of
   their samples in the order shown (at their own depth: two bytes each,
   low first, past eight bits); frames it could not decode counted in
   *bad. Every sample of every picture is read. */
static int decode(const uint8_t *d, size_t n, int *w, int *h,
                  unsigned long long *hash, int *bad)
{
    struct janas_video_track t;
    char why[200];
    *bad = 0;
    *hash = 0xcbf29ce484222325ULL;
    if (janas_video_mp4(d, n, &t, why, sizeof why) != 0)
        return -1;
    struct janas_video_dec *dec = janas_video_dec_open(&t, why, sizeof why);
    int shown = 0;
    for (size_t i = 0; dec && i <= t.count; i++) {
        if (i == t.count)
            janas_video_dec_end(dec);
        else if (janas_video_dec_decode(dec, d + t.off[i], t.len[i], t.time[i],
                                        why, sizeof why) != 0)
            (*bad)++;
        struct janas_video_frame f;
        while (janas_video_dec_frame(dec, &f)) {
            const uint16_t *deep[3];
            int ds[3], depth = janas_video_dec_frame_deep(dec, deep, ds);
            for (int k = 0; k < 3; k++) {
                int pw = k ? (f.width + 1) / 2 : f.width;
                int ph = k ? (f.height + 1) / 2 : f.height;
                for (int y = 0; y < ph; y++) {
                    const uint8_t *row8 =
                        f.plane[k] + (size_t)y * (size_t)f.stride[k];
                    if (depth <= 8) {
                        *hash = fnv_more(*hash, row8, (size_t)pw);
                        continue;
                    }
                    volatile uint8_t read8 = row8[pw - 1]; /* it is there */
                    (void)read8;
                    const uint16_t *row = deep[k] + (size_t)y * (size_t)ds[k];
                    for (int x = 0; x < pw; x++) {
                        uint8_t two[2] = {(uint8_t)row[x],
                                          (uint8_t)(row[x] >> 8)};
                        *hash = fnv_more(*hash, two, 2);
                    }
                }
            }
            *w = f.width, *h = f.height;
            shown++;
        }
    }
    janas_video_dec_close(dec);
    janas_video_track_free(&t);
    return dec ? shown : -1;
}

struct seen {
    int n, w, h;
    double last;
    unsigned sum;
};

static int see(void *ctx, int which, const struct janas_image *im, double time)
{
    struct seen *s = ctx;
    (void)which;
    s->n++;
    s->w = im->w, s->h = im->h;
    s->last = time;
    for (int i = 0; i < im->w * im->h * 3; i++)
        s->sum += im->rgb[i];
    return 0;
}

/* a frame's time and the sum of its bytes, by its number among the
   wanted */
struct picked {
    double time[64];
    unsigned sum[64];
    int n;
};

static int pick(void *ctx, int which, const struct janas_image *im, double time)
{
    struct picked *p = ctx;
    if (which < 0 || which >= 64)
        return 1;
    p->time[which] = time;
    p->sum[which] = 0;
    for (int i = 0; i < im->w * im->h * 3; i++)
        p->sum[which] = p->sum[which] * 31 + im->rgb[i];
    p->n++;
    return 0;
}

/* Frames asked alone, in pairs and all together come the same whether
   each is decoded from the key frame before it or all from the first. */
static void seek_check(const struct clip *c)
{
    char why[200] = "";
    struct picked all = {.n = 0};
    int every[64], nf = c->frames < 64 ? c->frames : 64;
    for (int i = 0; i < nf; i++)
        every[i] = i;
    janas_video_seek = 0;
    CHECK(janas_video_frames(c->data, c->n, every, nf, pick, &all, why,
                             sizeof why) == 0 &&
              all.n == nf,
          "%s: every frame from the first: %s", c->name, why);
    janas_video_seek = 1;
    struct picked got = {.n = 0};
    CHECK(janas_video_frames(c->data, c->n, every, nf, pick, &got, why,
                             sizeof why) == 0 &&
              got.n == nf && !memcmp(got.sum, all.sum, sizeof(unsigned) * nf),
          "%s: every frame by key frames differs: %s", c->name, why);
    for (int i = 0; i < nf; i++) {
        int want[2] = {i, nf - 1};
        struct picked one = {.n = 0};
        int rc = janas_video_frames(c->data, c->n, want, 2, pick, &one, why,
                                    sizeof why);
        CHECK(rc == 0 && one.sum[0] == all.sum[i] &&
                  one.time[0] == all.time[i] &&
                  (i == nf - 1 || (one.sum[1] == all.sum[nf - 1] &&
                                   one.time[1] == all.time[nf - 1])),
              "%s: frame %d and the last by key frames differ: %s", c->name, i,
              why);
    }
}

int main(void)
{
    const int n = (int)(sizeof CLIPS / sizeof CLIPS[0]);
    for (int i = 0; i < n; i++) {
        const struct clip *c = &CLIPS[i];
        int w = 0, h = 0, bad = 0;
        unsigned long long hash;
        int shown = decode(c->data, c->n, &w, &h, &hash, &bad);
        CHECK(shown == c->frames && !bad, "%s: %d pictures, %d frames refused",
              c->name, shown, bad);
        CHECK(w == c->w && h == c->h, "%s: pictures of %dx%d", c->name, w, h);
        CHECK(hash == c->fnv, "%s: not the samples ffmpeg decodes", c->name);
        seek_check(c);
    }
    /* frames as RGB: the first and the last of a clip, with their times */
    {
        const struct clip *c = &CLIPS[1];
        struct janas_video_info vi;
        struct seen s = {0};
        char why[200] = "";
        int want[2] = {0, c->frames - 1};
        CHECK(janas_video_info(c->data, c->n, &vi, why, sizeof why) == 0 &&
                  vi.frames == c->frames && vi.width == c->w &&
                  vi.height == c->h && vi.fps > 4.99 && vi.fps < 5.01,
              "%s: what the file holds: %s", c->name, why);
        CHECK(janas_video_frames(c->data, c->n, want, 2, see, &s, why,
                                 sizeof why) == 0 &&
                  s.n == 2 && s.w == c->w && s.h == c->h && s.sum > 0 &&
                  s.last > (c->frames - 1) / 5.0 - 0.01 &&
                  s.last < (c->frames - 1) / 5.0 + 0.01,
              "%s: two frames as RGB: %d seen, the last at %.2f s: %s", c->name,
              s.n, s.last, why);
        int past[1] = {c->frames};
        CHECK(janas_video_frames(c->data, c->n, past, 1, see, &s, why,
                                 sizeof why) != 0,
              "%s: a frame past the last was given", c->name);
    }
    /* broken copies */
    long decoded = 0, refused = 0;
    for (int i = 0; i < n; i++) {
        const struct clip *c = &CLIPS[i];
        uint8_t *b = malloc(c->n);
        if (!b)
            return 1;
        for (int k = 0; k < 1500; k++) {
            size_t len = c->n;
            memcpy(b, c->data, c->n);
            int hits = 1 + (int)(next() % 5);
            for (int j = 0; j < hits; j++)
                b[next() % c->n] = (uint8_t)next();
            if (next() % 8 == 0)
                len = next() % c->n;
            int w, h, bad;
            unsigned long long hash;
            int shown = decode(b, len, &w, &h, &hash, &bad);
            if (shown < 0 || bad)
                refused++;
            else
                decoded++;
        }
        free(b);
    }
    if (failures) {
        fprintf(stderr, "test_hevc: %d failures\n", failures);
        return 1;
    }
    printf("test_hevc: ok (%d clips as ffmpeg decodes them; broken copies: "
           "%ld decoded, %ld refused)\n",
           n, decoded, refused);
    return 0;
}
