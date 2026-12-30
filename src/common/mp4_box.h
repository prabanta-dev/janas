/* SPDX-License-Identifier: GPL-3.0-or-later
   Copyright (C) 2026 Maurizio Cammalleri */
/*
 * mp4_box.h - the boxes of the ISO base media file format (MP4, MOV), for
 * its readers: the sound's (audio_mp4.c) and the pictures' (video_mp4.c).
 * Every length is checked against the bytes left.
 */
#ifndef JANAS_COMMON_MP4_BOX_H
#define JANAS_COMMON_MP4_BOX_H

#include <stddef.h>
#include <stdint.h>

static inline uint32_t be32(const uint8_t *p)
{
    return (uint32_t)p[0] << 24 | (uint32_t)p[1] << 16 | (uint32_t)p[2] << 8 |
           p[3];
}

static inline uint64_t be64(const uint8_t *p)
{
    return (uint64_t)be32(p) << 32 | be32(p + 4);
}

static inline uint16_t be16(const uint8_t *p)
{
    return (uint16_t)(p[0] << 8 | p[1]);
}

/* a box at p of the n bytes left: its type, payload and length; 0, or -1 */
struct box {
    uint32_t type;
    const uint8_t *body;
    size_t size, len; /* the whole box, its payload */
};

static inline int box_at(const uint8_t *p, size_t n, struct box *b)
{
    if (n < 8)
        return -1;
    uint64_t size = be32(p);
    size_t head = 8;
    if (size == 1) {
        if (n < 16)
            return -1;
        size = be64(p + 8);
        head = 16;
    } else if (size == 0) {
        size = n;
    }
    if (size < head || size > n)
        return -1;
    b->type = be32(p + 4);
    b->body = p + head;
    b->size = (size_t)size;
    b->len = (size_t)size - head;
    return 0;
}

#define TAG(s)                                                                 \
    ((uint32_t)(s)[0] << 24 | (uint32_t)(s)[1] << 16 | (uint32_t)(s)[2] << 8 | \
     (uint32_t)(s)[3])

/* the first child of type t in a container's payload */
static inline int child(const uint8_t *p, size_t n, uint32_t t, struct box *out)
{
    while (n >= 8) {
        struct box b;
        if (box_at(p, n, &b) != 0)
            return -1;
        if (b.type == t) {
            *out = b;
            return 0;
        }
        p += b.size;
        n -= b.size;
    }
    return -1;
}

#endif
