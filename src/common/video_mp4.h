/* SPDX-License-Identifier: GPL-3.0-or-later
   Copyright (C) 2026 Maurizio Cammalleri */
/*
 * video_mp4.h - between the two readers of an MP4's pictures (private):
 * video_mp4.c, the movie box and its sample tables, and
 * video_mp4_frag.c, the movie fragments.
 */
#ifndef JANAS_COMMON_VIDEO_MP4_H
#define JANAS_COMMON_VIDEO_MP4_H

#include "video.h"

/* what the movie box says of a track kept in fragments */
struct janas_mp4_frag_track {
    uint32_t id;   /* tkhd's; 0: any track */
    int64_t start; /* the edit list's first media time */
    /* trex's defaults for a sample */
    uint32_t duration, size, flags;
};

/* The track's samples from the fragments (moof boxes) of the file of n
   bytes at d, added to t (whose arrays are NULL at first): 0, or -1 with
   the reason. No sample found is no error: t->count stays 0. */
int janas_video_mp4_fragments(const uint8_t *d, size_t n,
                              const struct janas_mp4_frag_track *ft,
                              struct janas_video_track *t, char *why,
                              size_t wn);

#endif
