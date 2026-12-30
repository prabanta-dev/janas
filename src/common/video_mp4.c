/* SPDX-License-Identifier: GPL-3.0-or-later
   Copyright (C) 2026 Maurizio Cammalleri */
/*
 * video_mp4.c - the pictures' track of an ISO base media file (video.h):
 * the first trak whose handler is "vide", its visual sample entry (the
 * codec, the size, the decoder's configuration box), its samples through
 * the sample tables (stsz or stz2, stco or co64, stsc), their times from
 * the decoding durations (stts) and the composition offsets (ctts), less
 * the edit list's start, and the sync samples (stss; without one every
 * sample is one). A track without samples in its tables has them in the
 * movie fragments (video_mp4_frag.c), by the movie's defaults (mvex's
 * trex) and the track's number (tkhd).
 */
#include "video.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "mp4_box.h"
#include "video_mp4.h"

void janas_video_track_free(struct janas_video_track *t)
{
    free(t->off);
    free(t->len);
    free(t->time);
    free(t->key);
    memset(t, 0, sizeof *t);
}

/* the visual sample entry: codec, size and the configuration box */
static void read_stsd(struct janas_video_track *t, const uint8_t *p, size_t n)
{
    static const char *const CONFIG[] = {"avcC", "hvcC", "av1C", "vpcC"};
    struct box e, c;
    if (n < 8 || be32(p + 4) == 0 || box_at(p + 8, n - 8, &e) != 0 ||
        e.len < 78)
        return;
    t->codec = e.type;
    t->width = be16(e.body + 24);
    t->height = be16(e.body + 26);
    for (size_t i = 0; i < sizeof CONFIG / sizeof CONFIG[0]; i++)
        if (child(e.body + 78, e.len - 78, TAG(CONFIG[i]), &c) == 0) {
            t->config = c.body;
            t->config_len = c.len;
            return;
        }
}

/* room for count samples: 0, or -1 */
static int samples_alloc(struct janas_video_track *t, size_t count)
{
    t->off = calloc(count ? count : 1, sizeof *t->off);
    t->len = calloc(count ? count : 1, sizeof *t->len);
    t->time = calloc(count ? count : 1, sizeof *t->time);
    t->key = calloc(count ? count : 1, 1);
    return t->off && t->len && t->time && t->key ? 0 : -1;
}

/* where the samples lie: sizes, chunks' offsets, samples a chunk */
static const char *locate(struct janas_video_track *t, const uint8_t *p,
                          size_t n, size_t fn)
{
    struct box stsz, stsc, stco;
    int co64 = 0, z2 = 0;
    if (child(p, n, TAG("stsz"), &stsz) != 0) {
        if (child(p, n, TAG("stz2"), &stsz) != 0)
            return "no table of sample sizes";
        z2 = 1;
    }
    if (child(p, n, TAG("stco"), &stco) != 0) {
        if (child(p, n, TAG("co64"), &stco) != 0)
            return "no table of chunk offsets";
        co64 = 1;
    }
    if (child(p, n, TAG("stsc"), &stsc) != 0 || stsz.len < 12 || stco.len < 8 ||
        stsc.len < 8)
        return "sample tables cut short";
    uint32_t fixed = z2 ? 0 : be32(stsz.body + 4),
             field = z2 ? stsz.body[7] : 32;
    uint32_t count = be32(stsz.body + 8);
    if ((field != 4 && field != 8 && field != 16 && field != 32) ||
        (!fixed && ((uint64_t)count * field + 7) / 8 > stsz.len - 12))
        return "a table of sample sizes cut short";
    uint32_t nchunks = be32(stco.body + 4), nstsc = be32(stsc.body + 4);
    if ((uint64_t)nchunks * (co64 ? 8 : 4) > stco.len - 8 ||
        (uint64_t)nstsc * 12 > stsc.len - 8)
        return "a table of chunks cut short";
    /* a sample is a byte at least: no more of them than the file's bytes */
    if (count > fn || (count && !nchunks))
        return "more samples than the file can hold";
    if (samples_alloc(t, count) != 0)
        return "out of memory";
    uint32_t s = 0;
    for (uint32_t i = 0; i < nstsc && s < count; i++) {
        const uint8_t *e = stsc.body + 8 + 12 * (size_t)i;
        uint32_t first = be32(e), per = be32(e + 4);
        uint32_t last = i + 1 < nstsc ? be32(e + 12) : nchunks + 1;
        if (first == 0 || last < first)
            return "a table of chunks out of order";
        for (uint32_t ch = first; ch < last && ch <= nchunks && s < count;
             ch++) {
            uint64_t off = co64 ? be64(stco.body + 8 + 8 * (size_t)(ch - 1))
                                : be32(stco.body + 8 + 4 * (size_t)(ch - 1));
            for (uint32_t k = 0; k < per && s < count; k++, s++) {
                const uint8_t *z = stsz.body + 12;
                uint32_t len =
                    fixed         ? fixed
                    : field == 32 ? be32(z + 4 * (size_t)s)
                    : field == 16 ? be16(z + 2 * (size_t)s)
                    : field == 8  ? z[s]
                                 : (uint32_t)(z[s / 2] >> (s & 1 ? 0 : 4)) & 15;
                if (off > fn || len > fn - off)
                    return "a sample past the end of the file";
                t->off[s] = (size_t)off;
                t->len[s] = len;
                off += len;
            }
        }
    }
    t->count = s; /* what the chunks hold */
    return NULL;
}

/* when the samples are shown: the decoding times (stts) plus the
   composition offsets (ctts), less the edit's start */
static void times(struct janas_video_track *t, const uint8_t *p, size_t n,
                  int64_t start)
{
    struct box b;
    size_t s = 0;
    int64_t at = 0;
    if (child(p, n, TAG("stts"), &b) == 0 && b.len >= 8) {
        uint32_t e = be32(b.body + 4);
        for (uint32_t i = 0; i < e && 16 + 8 * (size_t)i <= b.len; i++) {
            uint32_t run = be32(b.body + 8 + 8 * (size_t)i);
            uint32_t delta = be32(b.body + 12 + 8 * (size_t)i);
            for (uint32_t k = 0; k < run && s < t->count; k++, s++) {
                t->time[s] = at - start;
                at += delta;
            }
        }
    }
    if (child(p, n, TAG("ctts"), &b) != 0 || b.len < 8)
        return;
    uint32_t e = be32(b.body + 4);
    s = 0;
    for (uint32_t i = 0; i < e && 16 + 8 * (size_t)i <= b.len; i++) {
        uint32_t run = be32(b.body + 8 + 8 * (size_t)i);
        /* signed in version 1, and in version 0 as the writers use it */
        int32_t shift = (int32_t)be32(b.body + 12 + 8 * (size_t)i);
        for (uint32_t k = 0; k < run && s < t->count; k++, s++)
            t->time[s] += shift;
    }
}

/* the samples decoded alone: stss's, or all of them without one */
static void sync_samples(struct janas_video_track *t, const uint8_t *p,
                         size_t n)
{
    struct box b;
    if (child(p, n, TAG("stss"), &b) != 0 || b.len < 8) {
        memset(t->key, 1, t->count);
        return;
    }
    uint32_t e = be32(b.body + 4);
    for (uint32_t i = 0; i < e && 12 + 4 * (size_t)i <= b.len; i++) {
        uint32_t s = be32(b.body + 8 + 4 * (size_t)i);
        if (s >= 1 && s <= t->count)
            t->key[s - 1] = 1;
    }
}

/* the edit list's first media time (what is shown at 0), 0 without one */
static int64_t edit_start(const uint8_t *trak, size_t n)
{
    struct box edts, elst;
    if (child(trak, n, TAG("edts"), &edts) != 0 ||
        child(edts.body, edts.len, TAG("elst"), &elst) != 0 || elst.len < 8)
        return 0;
    int v = elst.body[0];
    uint32_t cnt = be32(elst.body + 4);
    size_t es = v == 1 ? 20 : 12;
    for (uint32_t i = 0; i < cnt && 8 + es * ((size_t)i + 1) <= elst.len; i++) {
        const uint8_t *e = elst.body + 8 + es * i;
        int64_t mt = v == 1 ? (int64_t)be64(e + 8) : (int32_t)be32(e + 4);
        if (mt >= 0)
            return mt;
    }
    return 0;
}

/* a trak: 1 when it is not of pictures, else NULL or why it is not read */
static const char *read_trak(struct janas_video_track *t, const uint8_t *p,
                             size_t n, size_t fn, int *other,
                             struct janas_mp4_frag_track *ft)
{
    struct box mdia, hdlr, minf, stbl, mdhd, stsd, tkhd;
    *other = child(p, n, TAG("mdia"), &mdia) != 0 ||
             child(mdia.body, mdia.len, TAG("hdlr"), &hdlr) != 0 ||
             hdlr.len < 12 || be32(hdlr.body + 8) != TAG("vide");
    if (*other)
        return NULL;
    if (child(mdia.body, mdia.len, TAG("mdhd"), &mdhd) == 0 && mdhd.len >= 24)
        t->timescale = be32(mdhd.body + (mdhd.body[0] == 1 ? 20 : 12));
    if (child(mdia.body, mdia.len, TAG("minf"), &minf) != 0 ||
        child(minf.body, minf.len, TAG("stbl"), &stbl) != 0)
        return "a track of pictures without sample tables";
    if (child(stbl.body, stbl.len, TAG("stsd"), &stsd) == 0)
        read_stsd(t, stsd.body, stsd.len);
    if (!t->codec || !t->timescale || t->width <= 0 || t->height <= 0)
        return "a track of pictures without its codec, size or timescale";
    const char *why = locate(t, stbl.body, stbl.len, fn);
    if (why)
        return why;
    ft->start = edit_start(p, n);
    if (child(p, n, TAG("tkhd"), &tkhd) == 0 &&
        tkhd.len >= (tkhd.body[0] == 1 ? 24u : 16u))
        ft->id = be32(tkhd.body + (tkhd.body[0] == 1 ? 20 : 12));
    times(t, stbl.body, stbl.len, ft->start);
    sync_samples(t, stbl.body, stbl.len);
    return NULL;
}

/* the sample arrays given back, the rest of the track kept */
static void free_samples(struct janas_video_track *t)
{
    free(t->off);
    free(t->len);
    free(t->time);
    free(t->key);
    t->off = t->len = NULL;
    t->time = NULL;
    t->key = NULL;
    t->count = 0;
}

/* the movie's defaults for the track's fragments (mvex's trex of its
   number) */
static void trex_defaults(const uint8_t *moov, size_t n,
                          struct janas_mp4_frag_track *ft)
{
    struct box mvex, b;
    if (child(moov, n, TAG("mvex"), &mvex) != 0)
        return;
    const uint8_t *p = mvex.body;
    for (size_t left = mvex.len; left >= 8 && box_at(p, left, &b) == 0;
         p += b.size, left -= b.size)
        if (b.type == TAG("trex") && b.len >= 24 &&
            (!ft->id || be32(b.body + 4) == ft->id)) {
            ft->duration = be32(b.body + 12);
            ft->size = be32(b.body + 16);
            ft->flags = be32(b.body + 20);
            return;
        }
}

int janas_video_mp4(const uint8_t *d, size_t n, struct janas_video_track *t,
                    char *why, size_t wn)
{
    memset(t, 0, sizeof *t);
    if (wn)
        why[0] = 0;
    struct box b, moov = {0};
    int is_mp4 = 0;
    for (size_t at = 0; at + 8 <= n && box_at(d + at, n - at, &b) == 0;
         at += b.size) {
        is_mp4 |= b.type == TAG("ftyp") || b.type == TAG("moov");
        if (b.type == TAG("moov"))
            moov = b;
    }
    if (!is_mp4 || !moov.body)
        return 1;
    const uint8_t *p = moov.body;
    size_t left = moov.len;
    while (left >= 8 && box_at(p, left, &b) == 0) {
        int other = 1;
        struct janas_mp4_frag_track ft = {0};
        const char *bad = b.type == TAG("trak")
                              ? read_trak(t, b.body, b.len, n, &other, &ft)
                              : NULL;
        if (bad) {
            snprintf(why, wn, "%s", bad);
            janas_video_track_free(t);
            return -1;
        }
        if (!other) {
            if (t->count)
                return 0;
            /* none in the tables: in the movie fragments */
            free_samples(t);
            trex_defaults(moov.body, moov.len, &ft);
            if (janas_video_mp4_fragments(d, n, &ft, t, why, wn) == 0 &&
                t->count)
                return 0;
            if (!t->count && !why[0])
                snprintf(why, wn, "a track of pictures without any");
            janas_video_track_free(t);
            return -1;
        }
        p += b.size;
        left -= b.size;
    }
    return 1;
}
