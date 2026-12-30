/* SPDX-License-Identifier: GPL-3.0-or-later
   Copyright (C) 2026 Maurizio Cammalleri */
/*
 * h264_bits.h - the bits of an H.264 NAL unit's payload (h264*.c): read
 * most significant first, the Exp-Golomb codes, and the payload itself
 * with its emulation prevention bytes (the 03 after two zeros) taken out.
 * Reading past the end gives zeros and is remembered (over), so a parser
 * checks once at the end of a structure.
 */
#ifndef JANAS_COMMON_H264_BITS_H
#define JANAS_COMMON_H264_BITS_H

#include <stddef.h>
#include <stdint.h>

struct h264_br {
    const uint8_t *p;
    size_t bits, pos; /* how many there are, how many are read */
    int over;         /* a read went past the end */
};

static inline void br_init(struct h264_br *b, const uint8_t *p, size_t n)
{
    b->p = p;
    b->bits = n * 8;
    b->pos = 0;
    b->over = 0;
}

static inline uint32_t br_bit(struct h264_br *b)
{
    if (b->pos >= b->bits) {
        b->over = 1;
        return 0;
    }
    uint32_t v = b->p[b->pos >> 3] >> (7 - (b->pos & 7)) & 1;
    b->pos++;
    return v;
}

/* n bits, 32 at most */
static inline uint32_t br_bits(struct h264_br *b, int n)
{
    uint32_t v = 0;
    while (n > 0) {
        if (b->pos >= b->bits) {
            b->over = 1;
            return v << n;
        }
        int have = 8 - (int)(b->pos & 7), take = n < have ? n : have;
        uint32_t byte = b->p[b->pos >> 3];
        v = v << take | (byte >> (have - take) & ((1u << take) - 1));
        b->pos += (size_t)take;
        n -= take;
    }
    return v;
}

/* the next n bits (25 at most) without taking them; zeros past the end */
static inline uint32_t br_peek(const struct h264_br *b, int n)
{
    struct h264_br c = *b;
    uint32_t v = br_bits(&c, n);
    return v;
}

static inline void br_skip(struct h264_br *b, int n)
{
    b->pos += (size_t)n;
    if (b->pos > b->bits) {
        b->pos = b->bits;
        b->over = 1;
    }
}

/* ue(v): zeros, a one, as many bits */
static inline uint32_t br_ue(struct h264_br *b)
{
    int zeros = 0;
    while (zeros < 32 && !br_bit(b)) {
        if (b->over)
            return 0;
        zeros++;
    }
    if (zeros >= 32) {
        b->over = 1;
        return 0;
    }
    return zeros ? (1u << zeros) - 1 + br_bits(b, zeros) : 0;
}

static inline int32_t br_se(struct h264_br *b)
{
    uint32_t k = br_ue(b);
    return k & 1 ? (int32_t)((k + 1) >> 1) : -(int32_t)(k >> 1);
}

/* whether more of the structure follows: bits left before the last one
   set (the stop bit) and its trailing zeros */
static inline int br_more(const struct h264_br *b)
{
    size_t last = b->bits;
    while (last > b->pos &&
           !(b->p[(last - 1) >> 3] >> (7 - ((last - 1) & 7)) & 1))
        last--;
    return last > b->pos + 1;
}

static inline int br_aligned(const struct h264_br *b)
{
    return (b->pos & 7) == 0;
}

/* a NAL unit's payload of n bytes at src without its emulation prevention
   bytes, into dst (n bytes of room): its length */
static inline size_t h264_unescape(const uint8_t *src, size_t n, uint8_t *dst)
{
    size_t o = 0;
    int zeros = 0;
    for (size_t i = 0; i < n; i++) {
        if (zeros >= 2 && src[i] == 3) {
            zeros = 0;
            continue;
        }
        zeros = src[i] ? 0 : zeros + 1;
        dst[o++] = src[i];
    }
    return o;
}

#endif
