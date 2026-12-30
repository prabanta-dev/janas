/* SPDX-License-Identifier: GPL-3.0-or-later
   Copyright (C) 2026 Maurizio Cammalleri */
/*
 * video_eval.c - a video file's track of pictures (MP4, MOV, Matroska, WebM;
 * H.264, HEVC or VP9) through Janas's decoders (src/common/video.h), its
 * pictures written as raw 4:2:0 frames in the order they are shown: what ffmpeg
 * -i <file> -f rawvideo -pix_fmt yuv420p writes, to compare byte for byte. With
 * "deep", pictures of more than eight bits are written as they were decoded,
 * two bytes a sample (-pix_fmt yuv420p10le). A file that is no container
 * and starts with a start code is read as an HEVC byte stream (Annex B), as
 * the conformance bitstreams are; an IVF file as VP9 frames, as libvpx's
 * test vectors are. With VIDEO_EVAL_SIZES=<file> in the environment each
 * picture's width, height and bits a sample are written there, a line a
 * picture (the test vectors change size on the way).
 *
 * Usage: video_eval <file> <out.yuv|-> [deep]
 */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "common/video.h"

static void write_frame(FILE *o, const struct janas_video_frame *f)
{
    for (int k = 0; k < 3 && o; k++) {
        int w = k ? (f->width + 1) / 2 : f->width;
        int h = k ? (f->height + 1) / 2 : f->height;
        for (int y = 0; y < h; y++)
            fwrite(f->plane[k] + (size_t)y * (size_t)f->stride[k], 1, (size_t)w,
                   o);
    }
}

/* the picture given last at its own depth: 1, or 0 when it has eight bits */
static int write_deep(FILE *o, const struct janas_video_dec *h,
                      const struct janas_video_frame *f)
{
    const uint16_t *plane[3];
    int stride[3];
    if (janas_video_dec_frame_deep(h, plane, stride) <= 8)
        return 0;
    for (int k = 0; k < 3 && o; k++) {
        int w = k ? (f->width + 1) / 2 : f->width;
        int ht = k ? (f->height + 1) / 2 : f->height;
        for (int y = 0; y < ht; y++)
            fwrite(plane[k] + (size_t)y * (size_t)stride[k], 2, (size_t)w, o);
    }
    return 1;
}

/* the picture given last as 8-bit or deeper planes */
static void write_hevc(FILE *o, const struct janas_hevc *h,
                       const struct janas_video_frame *f, int deep)
{
    const uint16_t *plane[3];
    int stride[3];
    if (!deep || janas_hevc_frame_deep(h, plane, stride) <= 8) {
        write_frame(o, f);
        return;
    }
    for (int k = 0; k < 3 && o; k++) {
        int w = k ? (f->width + 1) / 2 : f->width;
        int ht = k ? (f->height + 1) / 2 : f->height;
        for (int y = 0; y < ht; y++)
            fwrite(plane[k] + (size_t)y * (size_t)stride[k], 2, (size_t)w, o);
    }
}

static FILE *sizes; /* VIDEO_EVAL_SIZES */

/* an IVF file: a header of 32 bytes, then frames, each after its size (4
   bytes, low first) and its time (8); the exit status */
static int ivf(const uint8_t *d, size_t n, const char *out, int deep)
{
    char why[200] = "";
    struct janas_vp9 *h = janas_vp9_open(NULL, 0, why, sizeof why);
    if (!h)
        return 1;
    FILE *o = strcmp(out, "-") ? fopen(out, "wb") : NULL;
    struct janas_video_frame f;
    memset(&f, 0, sizeof f);
    size_t at = 32, frames = 0, shown = 0, bad = 0;
    while (at + 12 <= n) {
        size_t len = d[at] | (size_t)d[at + 1] << 8 | (size_t)d[at + 2] << 16 |
                     (size_t)d[at + 3] << 24;
        at += 12;
        if (len > n - at)
            break;
        if (janas_vp9_decode(h, d + at, len, (int64_t)frames, why,
                             sizeof why) != 0 &&
            !bad++)
            fprintf(stderr, "video_eval: frame %zu: %s\n", frames, why);
        frames++;
        at += len;
        while (janas_vp9_frame(h, &f)) {
            const uint16_t *plane[3];
            int stride[3], depth = janas_vp9_frame_deep(h, plane, stride);
            if (sizes)
                fprintf(sizes, "%d %d %d\n", f.width, f.height, depth);
            for (int k = 0; k < 3 && o; k++) {
                int w = k ? (f.width + 1) / 2 : f.width;
                int ht = k ? (f.height + 1) / 2 : f.height;
                for (int y = 0; y < ht; y++)
                    if (deep && depth > 8)
                        fwrite(plane[k] + (size_t)y * (size_t)stride[k], 2,
                               (size_t)w, o);
                    else
                        fwrite(f.plane[k] + (size_t)y * (size_t)f.stride[k], 1,
                               (size_t)w, o);
            }
            shown++;
        }
    }
    printf("%zu coded frames, %zu pictures of %dx%d, %zu not decoded\n", frames,
           shown, f.width, f.height, bad);
    if (o)
        fclose(o);
    janas_vp9_close(h);
    return bad != 0;
}

/* an HEVC byte stream (B.2): its NAL units, each after a start code of
   three bytes, given to the decoder one by one; the exit status */
static int byte_stream(const uint8_t *d, size_t n, const char *out, int deep)
{
    char why[200] = "";
    struct janas_hevc *h = janas_hevc_open(NULL, 0, why, sizeof why);
    if (!h)
        return 1;
    FILE *o = strcmp(out, "-") ? fopen(out, "wb") : NULL;
    struct janas_video_frame f;
    memset(&f, 0, sizeof f);
    size_t at = 0, units = 0, shown = 0, bad = 0;
    while (at + 3 <= n && !(d[at] == 0 && d[at + 1] == 0 && d[at + 2] == 1))
        at++;
    while (at + 3 <= n) {
        size_t start = at + 3, end = start;
        while (end + 3 <= n &&
               !(d[end] == 0 && d[end + 1] == 0 && d[end + 2] == 1))
            end++;
        if (end + 3 > n)
            end = n;
        size_t len = end - start;
        while (len && d[start + len - 1] == 0)
            len--; /* trailing zeros, or the next code's fourth byte */
        if (janas_hevc_unit(h, d + start, len, (int64_t)units, why,
                            sizeof why) != 0 &&
            !bad++)
            fprintf(stderr, "video_eval: unit %zu: %s\n", units, why);
        units++;
        while (janas_hevc_frame(h, &f)) {
            write_hevc(o, h, &f, deep);
            shown++;
        }
        at = end;
    }
    janas_hevc_end(h);
    while (janas_hevc_frame(h, &f)) {
        write_hevc(o, h, &f, deep);
        shown++;
    }
    printf("%zu units, %zu pictures of %dx%d, %zu not decoded\n", units, shown,
           f.width, f.height, bad);
    if (o)
        fclose(o);
    janas_hevc_close(h);
    return bad != 0;
}

int main(int argc, char **argv)
{
    int deep = argc == 4 && !strcmp(argv[3], "deep");
    if (argc != 3 && !deep) {
        fprintf(stderr, "usage: video_eval <file> <out.yuv|-> [deep]\n");
        return 2;
    }
    FILE *in = fopen(argv[1], "rb");
    if (!in) {
        fprintf(stderr, "video_eval: cannot read %s\n", argv[1]);
        return 1;
    }
    fseek(in, 0, SEEK_END);
    long n = ftell(in);
    fseek(in, 0, SEEK_SET);
    uint8_t *d = malloc((size_t)n);
    if (!d || fread(d, 1, (size_t)n, in) != (size_t)n)
        return 1;
    fclose(in);
    struct janas_video_track t;
    char why[200] = "";
    if (getenv("VIDEO_EVAL_SIZES"))
        sizes = fopen(getenv("VIDEO_EVAL_SIZES"), "w");
    if (n > 32 && !memcmp(d, "DKIF", 4)) {
        int rc = ivf(d, (size_t)n, argv[2], deep);
        free(d);
        if (sizes)
            fclose(sizes);
        return rc;
    }
    if (janas_video_track(d, (size_t)n, &t, why, sizeof why) != 0) {
        if (n > 4 && d[0] == 0 && d[1] == 0 && (d[2] == 1 || d[2] == 0)) {
            int rc = byte_stream(d, (size_t)n, argv[2], deep);
            free(d);
            return rc;
        }
        fprintf(stderr, "video_eval: %s\n", why);
        free(d);
        return 1;
    }
    struct janas_video_dec *h = janas_video_dec_open(&t, why, sizeof why);
    if (!h) {
        fprintf(stderr, "video_eval: %s\n", why);
        janas_video_track_free(&t);
        free(d);
        return 1;
    }
    FILE *o = strcmp(argv[2], "-") ? fopen(argv[2], "wb") : NULL;
    struct janas_video_frame f;
    size_t shown = 0, bad = 0;
    for (size_t i = 0; i <= t.count; i++) {
        if (i < t.count) {
            if (janas_video_dec_decode(h, d + t.off[i], t.len[i], t.time[i],
                                       why, sizeof why) != 0) {
                if (!bad++)
                    fprintf(stderr, "video_eval: frame %zu: %s\n", i, why);
            }
        } else {
            janas_video_dec_end(h);
        }
        while (janas_video_dec_frame(h, &f)) {
            if (sizes) {
                const uint16_t *pl[3];
                int st[3], depth = janas_video_dec_frame_deep(h, pl, st);
                fprintf(sizes, "%d %d %d\n", f.width, f.height,
                        depth ? depth : 8);
            }
            if (!deep || !write_deep(o, h, &f))
                write_frame(o, &f);
            shown++;
        }
    }
    printf("%zu coded frames, %zu pictures of %dx%d, %zu not decoded\n",
           t.count, shown, shown ? f.width : 0, shown ? f.height : 0, bad);
    if (o)
        fclose(o);
    janas_video_dec_close(h);
    janas_video_track_free(&t);
    free(d);
    return bad != 0;
}
