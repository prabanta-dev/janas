/* SPDX-License-Identifier: GPL-3.0-or-later
   Copyright (C) 2026 Maurizio Cammalleri */
/*
 * video.h - video files read by Janas's own code, as the sound is
 * (audio.h): no program or library of others. So far the container: the
 * pictures' track of an MP4 or MOV file (video_mp4.c), its coded frames
 * where they lie in the file, when each is shown and which can be decoded
 * alone; and the decoders of those frames, H.264's (video_h264.c),
 * HEVC's (video_hevc.c) and VP9's (video_vp9.c), with one face for the
 * three (video_dec.c).
 */
#ifndef JANAS_COMMON_VIDEO_H
#define JANAS_COMMON_VIDEO_H

#include <stddef.h>
#include <stdint.h>

struct janas_video_track {
    uint32_t codec; /* the sample entry's type, big-endian: 'avc1', 'hvc1' */
    int width, height;
    const uint8_t *config; /* the decoder's configuration (avcC, hvcC, av1C,
                              vpcC), in the file's bytes; NULL: none */
    size_t config_len;
    uint32_t timescale; /* units of time a second */
    /* the coded frames, in the order they are decoded */
    size_t count;
    size_t *off, *len; /* where each lies in the file */
    int64_t *time;     /* when each is shown, in the timescale's units */
    uint8_t *key;      /* 1: decoded without any other frame */
};

/* The first track of pictures of an MP4 or MOV file of n bytes at d: 0
   with *t filled (janas_video_track_free it), 1 when the file is not one
   or has no such track, -1 with the reason in why when it is broken. The
   samples come from the sample tables or from the movie fragments. */
int janas_video_mp4(const uint8_t *d, size_t n, struct janas_video_track *t,
                    char *why, size_t wn);
/* The same of a Matroska or WebM file (video_mkv.c). */
int janas_video_mkv(const uint8_t *d, size_t n, struct janas_video_track *t,
                    char *why, size_t wn);
/* Of a file of either kind: 0, or -1 with the reason (also when it is
   neither, or has no pictures). */
int janas_video_track(const uint8_t *d, size_t n, struct janas_video_track *t,
                      char *why, size_t wn);
void janas_video_track_free(struct janas_video_track *t);

/* ---- H.264 (video_h264.c, h264*.c) ---- */

/* A decoded picture: three planes of 4:2:0 at eight bits (chroma half the
   size each way), valid until the decoder is asked for the next. */
struct janas_video_frame {
    int width, height;
    const uint8_t *plane[3];
    int stride[3];
    int64_t time;           /* the container's, of the coded frame */
    int full_range, matrix; /* the colours: 0-255 or 16-235 luma; the
                               matrix as the stream numbers it (1 BT.709,
                               5 and 6 BT.601, 2 not said) */
};

struct janas_h264;

/* A decoder for a track whose configuration is avcc (an MP4's avcC box):
   NULL with the reason when it is not one, or names what this does not
   decode (fields, more than 8 bits, 4:2:2 and 4:4:4, slice groups). */
struct janas_h264 *janas_h264_open(const uint8_t *avcc, size_t n, char *why,
                                   size_t wn);
/* One coded frame as the track holds it (NAL units, each after its
   length): 0, or -1 with the reason. The pictures it completes are then
   taken with janas_h264_frame, all of them before the next coded frame. */
int janas_h264_decode(struct janas_h264 *h, const uint8_t *data, size_t n,
                      int64_t time, char *why, size_t wn);
/* The next picture in the order they are shown: 1 with *f filled, 0 when
   none is ready. */
int janas_h264_frame(struct janas_h264 *h, struct janas_video_frame *f);
/* after the last coded frame: the pictures still held back become ready */
void janas_h264_end(struct janas_h264 *h);
void janas_h264_close(struct janas_h264 *h);

/* ---- HEVC (video_hevc.c, hevc*.c) ---- */

struct janas_hevc;

/* A decoder for a track whose configuration is hvcc (an MP4's hvcC box, a
   Matroska track's private data): NULL with the reason when it is not
   one, or names what this does not decode (4:2:2, 4:4:4, more than 10
   bits, the range, screen content and layered extensions). The rest as
   H.264's;
   pictures of more than eight bits are given rounded to eight. */
struct janas_hevc *janas_hevc_open(const uint8_t *hvcc, size_t n, char *why,
                                   size_t wn);
int janas_hevc_decode(struct janas_hevc *h, const uint8_t *data, size_t n,
                      int64_t time, char *why, size_t wn);
/* One NAL unit alone, without a length or a start code before it, for a
   stream that is not in a container (Annex B; the decoder opened with no
   configuration, hvcc NULL): 0, or -1 with the reason. Its picture is
   complete when the next picture's first unit comes, or at janas_hevc_end. */
int janas_hevc_unit(struct janas_hevc *h, const uint8_t *unit, size_t n,
                    int64_t time, char *why, size_t wn);
int janas_hevc_frame(struct janas_hevc *h, struct janas_video_frame *f);
/* the picture janas_hevc_frame gave last as it was decoded: the bits of a
   sample (0: no picture), each plane's samples and its stride in samples */
int janas_hevc_frame_deep(const struct janas_hevc *h, const uint16_t *plane[3],
                          int stride[3]);
void janas_hevc_end(struct janas_hevc *h);
void janas_hevc_close(struct janas_hevc *h);

/* ---- VP9 (video_vp9.c, vp9*.c) ---- */

struct janas_vp9;

/* A decoder for a VP9 track (its configuration, vpcC, says nothing the
   frames do not: it may be NULL). Profiles 0 and 2: 4:2:0 at 8, 10 or 12
   bits; the other chroma formats are refused by name. A coded frame may
   be a superframe; every picture it shows is ready after it. The rest as
   HEVC's. */
struct janas_vp9 *janas_vp9_open(const uint8_t *config, size_t n, char *why,
                                 size_t wn);
int janas_vp9_decode(struct janas_vp9 *h, const uint8_t *data, size_t n,
                     int64_t time, char *why, size_t wn);
int janas_vp9_frame(struct janas_vp9 *h, struct janas_video_frame *f);
int janas_vp9_frame_deep(const struct janas_vp9 *h, const uint16_t *plane[3],
                         int stride[3]);
void janas_vp9_end(struct janas_vp9 *h);
void janas_vp9_close(struct janas_vp9 *h);

/* ---- a track's decoder, whichever its codec (video_dec.c) ---- */

struct janas_video_dec;

/* whether this decodes the codec (a sample entry's type): its name, or
   NULL */
const char *janas_video_codec_name(uint32_t codec);
/* NULL with the reason: a codec this does not decode, a track without its
   configuration, or what the codec's own decoder refuses */
struct janas_video_dec *janas_video_dec_open(const struct janas_video_track *t,
                                             char *why, size_t wn);
int janas_video_dec_decode(struct janas_video_dec *v, const uint8_t *data,
                           size_t n, int64_t time, char *why, size_t wn);
int janas_video_dec_frame(struct janas_video_dec *v,
                          struct janas_video_frame *f);
/* as janas_hevc_frame_deep; 0 for a codec of eight bits */
int janas_video_dec_frame_deep(const struct janas_video_dec *v,
                               const uint16_t *plane[3], int stride[3]);
void janas_video_dec_end(struct janas_video_dec *v);
void janas_video_dec_close(struct janas_video_dec *v);

/* ---- pictures of a file (video_frames.c) ---- */

struct janas_image;

struct janas_video_info {
    int frames, width, height;
    double fps;        /* 0: not known (one frame) */
    const char *codec; /* "H.264", "HEVC", "VP9" */
};

/* What a video file of n bytes holds: 0, or -1 with the reason (not a
   file this reads, or a codec this does not decode). */
int janas_video_info(const uint8_t *d, size_t n, struct janas_video_info *vi,
                     char *why, size_t wn);

/* a frame asked for: which of the wanted ones, its picture (the
   function's while it runs) and the time it is shown at, in seconds; not
   0 stops the reading */
typedef int janas_video_frame_fn(void *ctx, int which,
                                 const struct janas_image *im, double time);

/* 1 (the default): janas_video_frames decodes from the key frame before
   each wanted picture; 0: every frame from the first (the tests compare) */
extern int janas_video_seek;

/* The frames numbered want[0 .. n_want) in the order they are shown
   (ascending, from 0), each given to fn as RGB. 0, or -1 with the reason. */
int janas_video_frames(const uint8_t *d, size_t n, const int *want, int n_want,
                       janas_video_frame_fn *fn, void *ctx, char *why,
                       size_t wn);

#endif
