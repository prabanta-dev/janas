/* SPDX-License-Identifier: GPL-3.0-or-later
   Copyright (C) 2026 Maurizio Cammalleri */
/*
 * test_video.c - the pictures' track of an MP4 (src/common/video_mp4.c;
 * video_mp4_frag.c for movie fragments)
 * and of a Matroska file (video_mkv.c):
 * of a small file with B-frames, the codec, the size, the timescale, and
 * each coded frame's place, length, time and whether it is a key frame, as
 * ffprobe lists them; a file that is not an MP4 and one without pictures
 * are told apart from a broken one; every truncation and thousands of
 * corrupted copies are read or refused, never more (the sanitizer builds
 * watch).
 */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "common/video.h"
#include "test_video_data.h"

static int failures;

#define CHECK(c, ...)                                                          \
    do {                                                                       \
        if (!(c)) {                                                            \
            fprintf(stderr, "test_video: " __VA_ARGS__);                       \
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

/* a track's samples must lie within the n bytes it was read from */
static void within(const struct janas_video_track *t, size_t n)
{
    for (size_t i = 0; i < t->count; i++)
        if (t->off[i] > n || t->len[i] > n - t->off[i]) {
            CHECK(0, "sample %zu lies past the file", i);
            return;
        }
}

int main(void)
{
    /* in decoding order, as ffprobe -show_entries packet=pts,size,pos,flags */
    static const struct {
        long long time;
        size_t len, off;
        int key;
    } WANT[] = {{0, 1250, 957, 1},     {6144, 156, 2207, 0},
                {2048, 35, 2363, 0},   {4096, 22, 2398, 0},
                {10240, 118, 2420, 0}, {8192, 20, 2538, 0},
                {12288, 540, 2558, 1}, {14336, 68, 3098, 0}};
    const size_t n = sizeof tiny_mp4, nw = sizeof WANT / sizeof WANT[0];
    struct janas_video_track t;
    char why[200] = "";
    int rc = janas_video_mp4(tiny_mp4, n, &t, why, sizeof why);
    CHECK(rc == 0, "the file not read: %d %s", rc, why);
    if (rc == 0) {
        CHECK(t.codec == 0x61766331u, "codec %08x, not avc1", t.codec);
        CHECK(t.width == 48 && t.height == 32, "size %dx%d", t.width, t.height);
        CHECK(t.timescale == 10240, "timescale %u", t.timescale);
        /* avcC: version 1, then the profile; lengths of four bytes */
        CHECK(t.config && t.config_len > 7 && t.config[0] == 1 &&
                  (t.config[4] & 3) == 3,
              "no avcC");
        CHECK(t.count == nw, "%zu frames, not %zu", t.count, nw);
        for (size_t i = 0; i < nw && i < t.count; i++)
            CHECK(t.time[i] == WANT[i].time && t.len[i] == WANT[i].len &&
                      t.off[i] == WANT[i].off && t.key[i] == WANT[i].key,
                  "frame %zu: time %lld, %zu bytes at %zu, key %d", i,
                  (long long)t.time[i], t.len[i], t.off[i], t.key[i]);
        janas_video_track_free(&t);
    }
    /* the same frames in a Matroska file: their times in milliseconds,
       the key frames, and byte for byte the MP4's coded frames */
    {
        static const long long MS[] = {0, 600, 200, 400, 1000, 800, 1200, 1400};
        struct janas_video_track m, p4;
        rc = janas_video_mkv(tiny_mkv, sizeof tiny_mkv, &m, why, sizeof why);
        CHECK(rc == 0, "the Matroska file not read: %d %s", rc, why);
        if (rc == 0 &&
            janas_video_mp4(tiny_mp4, n, &p4, why, sizeof why) == 0) {
            CHECK(m.codec == 0x61766331u && m.width == 48 && m.height == 32 &&
                      m.timescale == 1000 && m.count == nw &&
                      m.config_len == p4.config_len &&
                      !memcmp(m.config, p4.config, p4.config_len),
                  "Matroska: codec %08x, %dx%d, %zu frames", m.codec, m.width,
                  m.height, m.count);
            for (size_t i = 0; i < nw && i < m.count; i++)
                CHECK(m.time[i] == MS[i] && m.key[i] == WANT[i].key &&
                          m.len[i] == p4.len[i] &&
                          !memcmp(tiny_mkv + m.off[i], tiny_mp4 + p4.off[i],
                                  m.len[i]),
                      "Matroska frame %zu: time %lld, %zu bytes, key %d", i,
                      (long long)m.time[i], m.len[i], m.key[i]);
            janas_video_track_free(&p4);
        }
        if (rc == 0)
            janas_video_track_free(&m);
        struct janas_video_track any;
        CHECK(janas_video_track(tiny_mkv, sizeof tiny_mkv, &any, why,
                                sizeof why) == 0 &&
                  any.count == nw,
              "a file of either kind: %s", why);
        janas_video_track_free(&any);
        CHECK(janas_video_track((const uint8_t *)"RIFF....WAVEfmt ", 16, &any,
                                why, sizeof why) != 0,
              "a WAV's start taken for a video");
        /* cut short and corrupted, as the MP4 below */
        /* a file cut inside its last frame: that frame is not given (it was,
           as far as the file went, and half a frame decoded to a picture
           that never was: libvpx's vector vp90-2-15-fuzz-flicker) */
        struct janas_video_track whole, cutm;
        if (janas_video_mkv(tiny_mkv, sizeof tiny_mkv, &whole, why,
                            sizeof why) == 0) {
            size_t last = whole.count - 1;
            size_t keep = whole.off[last] + whole.len[last] - 3;
            CHECK(janas_video_mkv(tiny_mkv, keep, &cutm, why, sizeof why) ==
                          0 &&
                      cutm.count == last,
                  "a Matroska file cut in its last frame: %zu frames of %zu",
                  cutm.count, whole.count);
            janas_video_track_free(&cutm);
            janas_video_track_free(&whole);
        }
        unsigned char *mb = malloc(sizeof tiny_mkv);
        for (int k = 0; mb && k < 20000; k++) {
            size_t len = sizeof tiny_mkv;
            memcpy(mb, tiny_mkv, len);
            int hits = 1 + (int)(next() % 4);
            for (int h = 0; h < hits; h++)
                mb[next() % 760] = (unsigned char)next(); /* the head */
            if (next() % 6 == 0)
                len = next() % len;
            if (janas_video_mkv(mb, len, &m, why, sizeof why) == 0) {
                within(&m, len);
                janas_video_track_free(&m);
            }
        }
        free(mb);
    }
    /* the same frames in movie fragments, one a key frame and one a frame:
       the times as ffprobe lists them (no edit list there: 4096 later),
       the key frames, and byte for byte the coded frames */
    {
        static const struct {
            const unsigned char *d;
            size_t n;
        } F[] = {{tiny_frag, sizeof tiny_frag},
                 {tiny_frag1, sizeof tiny_frag1}};
        for (int k = 0; k < 2; k++) {
            struct janas_video_track f;
            rc = janas_video_mp4(F[k].d, F[k].n, &f, why, sizeof why);
            CHECK(rc == 0 && f.count == nw && f.codec == 0x61766331u &&
                      f.width == 48 && f.height == 32 && f.timescale == 10240,
                  "fragments %d: %d, %zu frames (%s)", k, rc,
                  rc == 0 ? f.count : 0, why);
            if (rc != 0)
                continue;
            within(&f, F[k].n);
            for (size_t i = 0; i < nw && i < f.count; i++)
                CHECK(f.time[i] == WANT[i].time + 4096 &&
                          f.key[i] == WANT[i].key && f.len[i] == WANT[i].len &&
                          !memcmp(F[k].d + f.off[i], tiny_mp4 + WANT[i].off,
                                  f.len[i]),
                      "fragments %d frame %zu: time %lld, %zu bytes, key %d", k,
                      i, (long long)f.time[i], f.len[i], f.key[i]);
            janas_video_track_free(&f);
            /* cut short and corrupted */
            unsigned char *fb = malloc(F[k].n);
            for (int it = 0; fb && it < 20000; it++) {
                size_t len = F[k].n;
                memcpy(fb, F[k].d, len);
                int hits = 1 + (int)(next() % 4);
                for (int h = 0; h < hits; h++) {
                    /* the boxes, not the coded frames: a hit near a moof */
                    size_t at = next() % len;
                    fb[at] = (unsigned char)next();
                }
                if (next() % 6 == 0)
                    len = next() % len;
                if (janas_video_mp4(fb, len, &f, why, sizeof why) == 0) {
                    within(&f, len);
                    janas_video_track_free(&f);
                }
            }
            free(fb);
        }
    }

    /* not an MP4; an MP4's start without its movie */
    static const unsigned char other[] = "RIFF....WAVEfmt ";
    CHECK(janas_video_mp4(other, sizeof other, &t, why, sizeof why) == 1,
          "a WAV's start taken for an MP4");
    CHECK(janas_video_mp4(tiny_mp4, 24, &t, why, sizeof why) == 1,
          "an MP4 without its movie not told so");
    /* cut short and corrupted: read or refused, the samples in the bytes */
    unsigned char *b = malloc(n);
    if (!b)
        return 1;
    long read = 0, refused = 0;
    for (size_t cut = 0; cut < n; cut += 3) {
        memcpy(b, tiny_mp4, cut);
        rc = janas_video_mp4(b, cut, &t, why, sizeof why);
        if (rc == 0) {
            within(&t, cut);
            janas_video_track_free(&t);
            read++;
        } else {
            refused++;
        }
    }
    for (int k = 0; k < 20000; k++) {
        memcpy(b, tiny_mp4, n);
        int hits = 1 + (int)(next() % 4);
        for (int h = 0; h < hits; h++)
            b[next() % 960] = (unsigned char)next(); /* the tables */
        rc = janas_video_mp4(b, n, &t, why, sizeof why);
        if (rc == 0) {
            within(&t, n);
            janas_video_track_free(&t);
            read++;
        } else {
            refused++;
        }
    }
    free(b);
    if (failures) {
        fprintf(stderr, "test_video: %d failures\n", failures);
        return 1;
    }
    printf("test_video: ok (8 frames as ffprobe; broken copies: %ld read, %ld "
           "refused)\n",
           read, refused);
    return 0;
}
