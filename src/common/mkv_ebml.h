/* SPDX-License-Identifier: GPL-3.0-or-later
   Copyright (C) 2026 Maurizio Cammalleri */
/*
 * mkv_ebml.h - the EBML elements Matroska and WebM files are made of, for
 * their readers: the sound's (audio_mkv.c) and the pictures' (video_mkv.c).
 * Every length is checked against the bytes left; a size of all ones is
 * "unknown" (what a recorder writes before it knows).
 */
#ifndef JANAS_COMMON_MKV_EBML_H
#define JANAS_COMMON_MKV_EBML_H

#include <stddef.h>
#include <stdint.h>
#include <string.h>

#define UNKNOWN ((uint64_t)-1)

struct ebml {
    const uint8_t *p, *end;
};

/* a variable-length integer: its value (the marker removed when strip),
   its length in *len; -1 when cut short */
static inline int vint(const uint8_t *p, const uint8_t *end, int strip,
                       uint64_t *v, int *len)
{
    if (p >= end || !*p)
        return -1;
    int l = 1;
    while (!(*p & (0x80 >> (l - 1))))
        l++;
    if (l > 8 || end - p < l)
        return -1;
    uint64_t x = strip ? *p & (0xFF >> l) : *p;
    int all_ones = strip && x == (uint64_t)(0xFF >> l);
    for (int i = 1; i < l; i++) {
        x = x << 8 | p[i];
        if (p[i] != 0xFF)
            all_ones = 0;
    }
    *v = all_ones ? UNKNOWN : x;
    *len = l;
    return 0;
}

/* the next element's id and payload: 0, or -1. *cut: the element says it
   is longer than what holds it, and is given as far as that goes */
static inline int element_cut(struct ebml *e, uint32_t *id,
                              const uint8_t **body, uint64_t *size, int *cut)
{
    uint64_t v;
    int l1, l2;
    *cut = 0;
    if (vint(e->p, e->end, 0, &v, &l1) != 0 || l1 > 4)
        return -1;
    *id = (uint32_t)v;
    if (vint(e->p + l1, e->end, 1, size, &l2) != 0)
        return -1;
    *body = e->p + l1 + l2;
    if (*size != UNKNOWN && *size > (uint64_t)(e->end - *body)) {
        *size = (uint64_t)(e->end - *body); /* a file cut short */
        *cut = 1;
    }
    return 0;
}

static inline int element(struct ebml *e, uint32_t *id, const uint8_t **body,
                          uint64_t *size)
{
    int cut;
    return element_cut(e, id, body, size, &cut);
}

static inline uint64_t uint_of(const uint8_t *p, uint64_t n)
{
    uint64_t v = 0;
    for (uint64_t i = 0; i < n && i < 8; i++)
        v = v << 8 | p[i];
    return v;
}

static inline double float_of(const uint8_t *p, uint64_t n)
{
    if (n == 4) {
        uint32_t u = (uint32_t)uint_of(p, 4);
        float f;
        memcpy(&f, &u, 4);
        return f;
    }
    if (n == 8) {
        uint64_t u = uint_of(p, 8);
        double d;
        memcpy(&d, &u, 8);
        return d;
    }
    return 0;
}

#endif
