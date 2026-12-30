/* SPDX-License-Identifier: GPL-3.0-or-later
   Copyright (C) 2026 Maurizio Cammalleri */
/*
 * video_dec.c - one face for the decoders of a video track (video.h):
 * H.264's, HEVC's or VP9's, by the codec the container names.
 */
#include "video.h"

#include <stdio.h>
#include <stdlib.h>

struct janas_video_dec {
    struct janas_h264 *avc;
    struct janas_hevc *hevc;
    struct janas_vp9 *vp9;
};

enum { CODEC_NONE, CODEC_AVC, CODEC_HEVC, CODEC_VP9 };

/* a sample entry's type, four characters big-endian */
static int kind(uint32_t codec)
{
    switch (codec) {
    case 0x61766331u: /* avc1 */
    case 0x61766333u: /* avc3 */
        return CODEC_AVC;
    case 0x68766331u: /* hvc1 */
    case 0x68657631u: /* hev1 */
        return CODEC_HEVC;
    case 0x76703039u: /* vp09 */
        return CODEC_VP9;
    }
    return CODEC_NONE;
}

const char *janas_video_codec_name(uint32_t codec)
{
    int k = kind(codec);
    return k == CODEC_AVC    ? "H.264"
           : k == CODEC_HEVC ? "HEVC"
           : k == CODEC_VP9  ? "VP9"
                             : NULL;
}

struct janas_video_dec *janas_video_dec_open(const struct janas_video_track *t,
                                             char *why, size_t wn)
{
    int k = kind(t->codec);
    if (k == CODEC_NONE) {
        snprintf(why, wn,
                 "a video codec this does not decode yet (only H.264, HEVC "
                 "and VP9)");
        return NULL;
    }
    if (!t->config && k != CODEC_VP9) {
        snprintf(why, wn,
                 "a track of pictures without its decoder's configuration");
        return NULL;
    }
    struct janas_video_dec *v = calloc(1, sizeof *v);
    if (!v) {
        snprintf(why, wn, "out of memory");
        return NULL;
    }
    if (k == CODEC_AVC)
        v->avc = janas_h264_open(t->config, t->config_len, why, wn);
    else if (k == CODEC_HEVC)
        v->hevc = janas_hevc_open(t->config, t->config_len, why, wn);
    else
        v->vp9 = janas_vp9_open(t->config, t->config_len, why, wn);
    if (!v->avc && !v->hevc && !v->vp9) {
        free(v);
        return NULL;
    }
    return v;
}

int janas_video_dec_decode(struct janas_video_dec *v, const uint8_t *data,
                           size_t n, int64_t time, char *why, size_t wn)
{
    return v->avc    ? janas_h264_decode(v->avc, data, n, time, why, wn)
           : v->hevc ? janas_hevc_decode(v->hevc, data, n, time, why, wn)
                     : janas_vp9_decode(v->vp9, data, n, time, why, wn);
}

int janas_video_dec_frame(struct janas_video_dec *v,
                          struct janas_video_frame *f)
{
    return v->avc    ? janas_h264_frame(v->avc, f)
           : v->hevc ? janas_hevc_frame(v->hevc, f)
                     : janas_vp9_frame(v->vp9, f);
}

int janas_video_dec_frame_deep(const struct janas_video_dec *v,
                               const uint16_t *plane[3], int stride[3])
{
    return v->hevc  ? janas_hevc_frame_deep(v->hevc, plane, stride)
           : v->vp9 ? janas_vp9_frame_deep(v->vp9, plane, stride)
                    : 0;
}

void janas_video_dec_end(struct janas_video_dec *v)
{
    if (v->avc)
        janas_h264_end(v->avc);
    else if (v->hevc)
        janas_hevc_end(v->hevc);
    else
        janas_vp9_end(v->vp9);
}

void janas_video_dec_close(struct janas_video_dec *v)
{
    if (!v)
        return;
    janas_h264_close(v->avc);
    janas_hevc_close(v->hevc);
    janas_vp9_close(v->vp9);
    free(v);
}
