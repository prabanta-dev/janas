/* SPDX-License-Identifier: GPL-3.0-or-later
   Copyright (C) 2026 Maurizio Cammalleri */
/*
 * video_mp4_frag.c - the pictures of an MP4 kept in movie fragments
 * (video_mp4.h): what a camera's or a browser's recording, a DASH or an
 * HLS segment file hold instead of sample tables. Each moof box's track
 * fragments (traf) of the track: the header's defaults (tfhd) over the
 * movie's (trex), the decoding time the fragment starts at (tfdt; without
 * one, where the fragment before ended), and the runs (trun) - for each
 * sample its duration, size, flags and composition offset, or the
 * defaults. A sample is a key frame when its flags do not say it depends
 * on another (sample_is_non_sync_sample). Every offset and count is
 * checked against the file.
 */
#include "video_mp4.h"

#include <stdio.h>
#include <stdlib.h>

#include "mp4_box.h"

/* tfhd's and trun's flags */
enum {
    TF_BASE = 0x1,
    TF_DESC = 0x2,
    TF_DURATION = 0x8,
    TF_SIZE = 0x10,
    TF_FLAGS = 0x20,
    TR_OFFSET = 0x1,
    TR_FIRST_FLAGS = 0x4,
    TR_DURATION = 0x100,
    TR_SIZE = 0x200,
    TR_FLAGS = 0x400,
    TR_SHIFT = 0x800,
    NON_SYNC = 0x10000
};

/* the samples so far, and the room for them */
struct grow {
    struct janas_video_track *t;
    size_t cap;
};

/* one sample more: 0, or -1 out of memory */
static int add(struct grow *g, size_t off, size_t len, int64_t time, int key)
{
    struct janas_video_track *t = g->t;
    if (t->count == g->cap) {
        size_t cap = g->cap ? 2 * g->cap : 256;
        size_t *o = realloc(t->off, cap * sizeof *o);
        if (o)
            t->off = o;
        size_t *l = realloc(t->len, cap * sizeof *l);
        if (l)
            t->len = l;
        int64_t *tm = realloc(t->time, cap * sizeof *tm);
        if (tm)
            t->time = tm;
        uint8_t *k = realloc(t->key, cap);
        if (k)
            t->key = k;
        if (!o || !l || !tm || !k)
            return -1;
        g->cap = cap;
    }
    t->off[t->count] = off;
    t->len[t->count] = len;
    t->time[t->count] = time;
    t->key[t->count] = (uint8_t)key;
    t->count++;
    return 0;
}

/* a fragment's defaults and place, from trex and its tfhd */
struct frag {
    uint64_t base;                  /* what the runs' offsets count from */
    uint32_t duration, size, flags; /* a sample's defaults */
    int64_t dts;                    /* the next sample's decoding time */
};

/* tfhd's fields over f's: 0, or -1 when the box is cut short */
static int read_tfhd(const struct box *tfhd, struct frag *f)
{
    uint32_t tf = be32(tfhd->body) & 0xFFFFFF;
    size_t at = 8;
    if (tf & TF_BASE) {
        if (at + 8 > tfhd->len)
            return -1;
        f->base = be64(tfhd->body + at);
        at += 8;
    }
    if (tf & TF_DESC)
        at += 4;
    uint32_t *const field[3] = {&f->duration, &f->size, &f->flags};
    static const uint32_t bit[3] = {TF_DURATION, TF_SIZE, TF_FLAGS};
    for (int i = 0; i < 3; i++) {
        if (!(tf & bit[i]))
            continue;
        if (at + 4 > tfhd->len)
            return -1;
        *field[i] = be32(tfhd->body + at);
        at += 4;
    }
    return 0;
}

/* a run's samples; *next the byte after its last: 0, -1 broken, -2 out of
   memory */
static int read_trun(struct grow *g, const struct box *tr, struct frag *f,
                     int64_t start, uint64_t *next, size_t fn)
{
    if (tr->len < 8)
        return -1;
    int version = tr->body[0];
    uint32_t fl = be32(tr->body) & 0xFFFFFF, cnt = be32(tr->body + 4);
    size_t r = 8;
    uint64_t off = *next;
    uint32_t first = f->flags;
    if (fl & TR_OFFSET) {
        if (r + 4 > tr->len)
            return -1;
        off = f->base + (uint64_t)(int64_t)(int32_t)be32(tr->body + r);
        r += 4;
    }
    if (fl & TR_FIRST_FLAGS) {
        if (r + 4 > tr->len)
            return -1;
        first = be32(tr->body + r);
        r += 4;
    }
    size_t per = (fl & TR_DURATION ? 4 : 0) + (fl & TR_SIZE ? 4 : 0) +
                 (fl & TR_FLAGS ? 4 : 0) + (fl & TR_SHIFT ? 4 : 0);
    if (r > tr->len || (per ? cnt > (tr->len - r) / per : cnt > fn))
        return -1;
    if (!per && !f->size) {
        /* samples of no bytes by the run's count alone: their time only */
        f->dts += (int64_t)cnt * f->duration;
        return 0;
    }
    for (uint32_t i = 0; i < cnt; i++) {
        const uint8_t *e = tr->body + r + per * i;
        uint32_t duration = f->duration, size = f->size,
                 flags = i == 0 ? first : f->flags;
        int64_t shift = 0;
        if (fl & TR_DURATION)
            duration = be32(e), e += 4;
        if (fl & TR_SIZE)
            size = be32(e), e += 4;
        if (fl & TR_FLAGS)
            flags = be32(e), e += 4;
        if (fl & TR_SHIFT)
            shift = version ? (int64_t)(int32_t)be32(e) : (int64_t)be32(e);
        if (off > fn || size > fn - off)
            return -1;
        int64_t when = f->dts + shift - start;
        f->dts += duration;
        if (!size)
            continue; /* a sample of no bytes: no picture */
        /* runs may name the same bytes again and again: no more samples
           than a table of their sizes would hold in the file */
        if (g->t->count > fn / 4)
            return -1;
        if (add(g, (size_t)off, size, when, !(flags & NON_SYNC)) != 0)
            return -2;
        off += size;
    }
    *next = off;
    return 0;
}

/* a moof's track fragments of the track: 0, -1, -2 as read_trun; *dts the
   decoding time the next fragment starts at without a tfdt */
static int read_moof(struct grow *g, const struct box *moof, uint64_t moof_at,
                     const struct janas_mp4_frag_track *ft, int64_t *dts,
                     size_t fn)
{
    const uint8_t *p = moof->body;
    size_t left = moof->len;
    struct box traf, tfhd, tfdt, tr;
    for (; left >= 8 && box_at(p, left, &traf) == 0;
         p += traf.size, left -= traf.size) {
        if (traf.type != TAG("traf") ||
            child(traf.body, traf.len, TAG("tfhd"), &tfhd) != 0 ||
            tfhd.len < 8 || (ft->id && be32(tfhd.body + 4) != ft->id))
            continue;
        struct frag f = {.base = moof_at,
                         .duration = ft->duration,
                         .size = ft->size,
                         .flags = ft->flags,
                         .dts = *dts};
        if (read_tfhd(&tfhd, &f) != 0)
            return -1;
        if (child(traf.body, traf.len, TAG("tfdt"), &tfdt) == 0 &&
            tfdt.len >= (tfdt.body[0] == 1 ? 12u : 8u))
            f.dts = tfdt.body[0] == 1 ? (int64_t)be64(tfdt.body + 4)
                                      : (int64_t)be32(tfdt.body + 4);
        const uint8_t *q = traf.body;
        size_t ql = traf.len;
        uint64_t next = f.base;
        for (; ql >= 8 && box_at(q, ql, &tr) == 0; q += tr.size, ql -= tr.size)
            if (tr.type == TAG("trun")) {
                int rc = read_trun(g, &tr, &f, ft->start, &next, fn);
                if (rc != 0)
                    return rc;
            }
        *dts = f.dts;
    }
    return 0;
}

int janas_video_mp4_fragments(const uint8_t *d, size_t n,
                              const struct janas_mp4_frag_track *ft,
                              struct janas_video_track *t, char *why, size_t wn)
{
    struct grow g = {.t = t, .cap = 0};
    struct box b;
    int64_t dts = 0;
    for (size_t at = 0; at + 8 <= n && box_at(d + at, n - at, &b) == 0;
         at += b.size) {
        if (b.type != TAG("moof"))
            continue;
        int rc = read_moof(&g, &b, at, ft, &dts, n);
        if (rc != 0) {
            snprintf(why, wn,
                     rc == -2 ? "out of memory"
                              : "an MP4 file whose fragments are broken");
            return -1;
        }
    }
    return 0;
}
