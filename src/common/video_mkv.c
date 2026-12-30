/* SPDX-License-Identifier: GPL-3.0-or-later
   Copyright (C) 2026 Maurizio Cammalleri */
/*
 * video_mkv.c - the pictures' track of a Matroska or WebM file (video.h):
 * the first track of type video, its codec and private data (for H.264
 * and HEVC the same configuration an MP4 keeps in avcC or hvcC), its size,
 * and its frames - the simple blocks and block groups of the clusters, each
 * with the time
 * its cluster and its own offset give and whether it is a key frame (the
 * flag of a simple block; a block group without a reference). Blocks with
 * lacing, which video does not use, and tracks compressed or encrypted are
 * refused.
 */
#include "video.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "mkv_ebml.h"

#define ID_SEGMENT 0x18538067
#define ID_INFO 0x1549A966
#define ID_TIMESCALE 0x2AD7B1
#define ID_TRACKS 0x1654AE6B
#define ID_TRACKENTRY 0xAE
#define ID_TRACKNUMBER 0xD7
#define ID_TRACKTYPE 0x83
#define ID_CODECID 0x86
#define ID_CODECPRIVATE 0x63A2
#define ID_VIDEO 0xE0
#define ID_PIXELWIDTH 0xB0
#define ID_PIXELHEIGHT 0xBA
#define ID_CONTENTENCODINGS 0x6D80
#define ID_CLUSTER 0x1F43B675
#define ID_TIMECODE 0xE7
#define ID_SIMPLEBLOCK 0xA3
#define ID_BLOCKGROUP 0xA0
#define ID_BLOCK 0xA1
#define ID_REFERENCEBLOCK 0xFB

struct vtrack {
    uint64_t number;
    char codec[64];
    const uint8_t *priv;
    size_t priv_len;
    int width, height, encoded;
};

/* a track entry: 1 when it is of pictures */
static int read_track(const uint8_t *p, const uint8_t *end, struct vtrack *t)
{
    struct ebml e = {p, end};
    uint64_t type = 0;
    memset(t, 0, sizeof *t);
    while (e.p < e.end) {
        uint32_t id;
        const uint8_t *b;
        uint64_t n;
        if (element(&e, &id, &b, &n) != 0 || n == UNKNOWN)
            break;
        if (id == ID_TRACKNUMBER)
            t->number = uint_of(b, n);
        else if (id == ID_TRACKTYPE)
            type = uint_of(b, n);
        else if (id == ID_CODECID)
            snprintf(t->codec, sizeof t->codec, "%.*s", (int)(n < 63 ? n : 63),
                     (const char *)b);
        else if (id == ID_CODECPRIVATE)
            t->priv = b, t->priv_len = (size_t)n;
        else if (id == ID_CONTENTENCODINGS)
            t->encoded = 1;
        else if (id == ID_VIDEO) {
            struct ebml v = {b, b + n};
            while (v.p < v.end) {
                uint32_t vid;
                const uint8_t *vb;
                uint64_t vn;
                if (element(&v, &vid, &vb, &vn) != 0 || vn == UNKNOWN)
                    break;
                if (vid == ID_PIXELWIDTH)
                    t->width = (int)uint_of(vb, vn);
                else if (vid == ID_PIXELHEIGHT)
                    t->height = (int)uint_of(vb, vn);
                v.p = vb + vn;
            }
        }
        e.p = b + n;
    }
    return type == 1;
}

static int add_frame(struct janas_video_track *t, size_t *cap, size_t off,
                     size_t len, int64_t time, int key)
{
    if (t->count == *cap) {
        size_t c = *cap ? *cap * 2 : 256;
        size_t *o = realloc(t->off, sizeof(*o) * c);
        if (o)
            t->off = o;
        size_t *l = realloc(t->len, sizeof(*l) * c);
        if (l)
            t->len = l;
        int64_t *tm = realloc(t->time, sizeof(*tm) * c);
        if (tm)
            t->time = tm;
        uint8_t *k = realloc(t->key, c);
        if (k)
            t->key = k;
        if (!o || !l || !tm || !k)
            return -1;
        *cap = c;
    }
    t->off[t->count] = off;
    t->len[t->count] = len;
    t->time[t->count] = time;
    t->key[t->count++] = (uint8_t)key;
    return 0;
}

/* A block's payload when it is the track's: 0 with *frame and *len (and
   the block's own time and flags), 1 when it is another track's, -1 when
   it is laced or cut short. */
static int block(const uint8_t *p, uint64_t n, uint64_t track,
                 const uint8_t **frame, size_t *len, int *rel, int *flags)
{
    const uint8_t *end = p + n;
    uint64_t num;
    int l;
    if (vint(p, end, 1, &num, &l) != 0)
        return -1;
    if (num != track)
        return 1;
    p += l;
    if (end - p < 3)
        return -1;
    *rel = (int16_t)(p[0] << 8 | p[1]);
    *flags = p[2];
    if (*flags & 6)
        return -1; /* lacing */
    *frame = p + 3;
    *len = (size_t)(end - p - 3);
    return 0;
}

/* a cluster's blocks of the track; its end, as audio_mkv.c finds it */
static const uint8_t *cluster(const uint8_t *file, const uint8_t *p,
                              const uint8_t *end, uint64_t track,
                              struct janas_video_track *t, size_t *cap,
                              int *err)
{
    struct ebml e = {p, end};
    int64_t base = 0;
    while (e.p < e.end) {
        uint32_t id;
        const uint8_t *b, *fr = NULL;
        uint64_t n;
        size_t len = 0;
        int rel = 0, flags = 0, rc = 1, key = 0, cut;
        if (element_cut(&e, &id, &b, &n, &cut) != 0)
            return e.end;
        /* a block that runs past its cluster or the file's end is not a
           frame: half a frame decodes to something that never was */
        if (cut && (id == ID_SIMPLEBLOCK || id == ID_BLOCKGROUP))
            return e.end;
        if (id == ID_CLUSTER || id == ID_TRACKS || id == 0x1C53BB6B ||
            id == 0x1254C367 || id == 0x114D9B74 || id == ID_INFO ||
            id == 0x1941A469 || id == 0x1043A770)
            return e.p; /* the next top-level element */
        if (n == UNKNOWN)
            return e.end;
        if (id == ID_TIMECODE) {
            base = (int64_t)uint_of(b, n);
        } else if (id == ID_SIMPLEBLOCK) {
            rc = block(b, n, track, &fr, &len, &rel, &flags);
            key = flags >> 7 & 1;
        } else if (id == ID_BLOCKGROUP) {
            struct ebml g = {b, b + n};
            key = 1;
            while (g.p < g.end) {
                uint32_t gid;
                const uint8_t *gb;
                uint64_t gn;
                if (element(&g, &gid, &gb, &gn) != 0 || gn == UNKNOWN)
                    break;
                if (gid == ID_BLOCK)
                    rc = block(gb, gn, track, &fr, &len, &rel, &flags);
                else if (gid == ID_REFERENCEBLOCK)
                    key = 0;
                g.p = gb + gn;
            }
        }
        if (rc < 0 ||
            (rc == 0 && len &&
             add_frame(t, cap, (size_t)(fr - file), len, base + rel, key) != 0))
            *err = 1;
        e.p = b + n;
    }
    return e.end;
}

/* the sample entry's type an MP4 would give the codec, 0 for one unknown */
static uint32_t codec_tag(const char *id)
{
    static const struct {
        const char *id, *tag;
    } C[] = {{"V_MPEG4/ISO/AVC", "avc1"},
             {"V_MPEGH/ISO/HEVC", "hvc1"},
             {"V_VP9", "vp09"},
             {"V_VP8", "vp08"},
             {"V_AV1", "av01"}};
    for (size_t i = 0; i < sizeof C / sizeof C[0]; i++)
        if (!strcmp(id, C[i].id))
            return (uint32_t)C[i].tag[0] << 24 | (uint32_t)C[i].tag[1] << 16 |
                   (uint32_t)C[i].tag[2] << 8 | (uint32_t)C[i].tag[3];
    return 0;
}

int janas_video_mkv(const uint8_t *d, size_t n, struct janas_video_track *t,
                    char *why, size_t wn)
{
    memset(t, 0, sizeof *t);
    if (n < 4 || d[0] != 0x1A || d[1] != 0x45 || d[2] != 0xDF || d[3] != 0xA3)
        return 1;
    struct ebml top = {d, d + n};
    struct vtrack tr;
    uint64_t scale = 1000000; /* nanoseconds a tick */
    size_t cap = 0;
    int found = 0, err = 0;
    while (top.p < top.end) {
        uint32_t id;
        const uint8_t *b;
        uint64_t sz;
        if (element(&top, &id, &b, &sz) != 0)
            break;
        if (id != ID_SEGMENT) {
            if (sz == UNKNOWN)
                break;
            top.p = b + sz;
            continue;
        }
        struct ebml e = {b, sz == UNKNOWN ? top.end : b + sz};
        while (e.p < e.end) {
            const uint8_t *eb;
            uint64_t en;
            if (element(&e, &id, &eb, &en) != 0)
                break;
            if (id == ID_CLUSTER) {
                if (!found)
                    break; /* blocks before the tracks: not read */
                e.p = cluster(d, eb, en == UNKNOWN ? e.end : eb + en, tr.number,
                              t, &cap, &err);
                continue;
            }
            if (en == UNKNOWN)
                break;
            if (id == ID_INFO) {
                struct ebml i = {eb, eb + en};
                while (i.p < i.end) {
                    uint32_t iid;
                    const uint8_t *ib;
                    uint64_t in;
                    if (element(&i, &iid, &ib, &in) != 0 || in == UNKNOWN)
                        break;
                    if (iid == ID_TIMESCALE && uint_of(ib, in))
                        scale = uint_of(ib, in);
                    i.p = ib + in;
                }
            } else if (id == ID_TRACKS && !found) {
                struct ebml k = {eb, eb + en};
                while (k.p < k.end && !found) {
                    uint32_t kid;
                    const uint8_t *kb;
                    uint64_t kn;
                    if (element(&k, &kid, &kb, &kn) != 0 || kn == UNKNOWN)
                        break;
                    if (kid == ID_TRACKENTRY)
                        found = read_track(kb, kb + kn, &tr);
                    k.p = kb + kn;
                }
            }
            e.p = eb + en;
        }
        break;
    }
    if (!found) {
        janas_video_track_free(t);
        return 1;
    }
    const char *bad = tr.encoded  ? "a track of pictures compressed or "
                                    "encrypted in its container"
                      : err       ? "a block of pictures laced, cut short or "
                                    "out of memory"
                      : !t->count ? "a track of pictures without frames"
                      : tr.width <= 0 || tr.height <= 0 || scale > 1000000000
                          ? "a track of pictures without its size or time "
                            "scale"
                          : NULL;
    if (bad) {
        snprintf(why, wn, "%s", bad);
        janas_video_track_free(t);
        return -1;
    }
    t->codec = codec_tag(tr.codec);
    t->width = tr.width;
    t->height = tr.height;
    t->config = tr.priv;
    t->config_len = tr.priv_len;
    t->timescale = (uint32_t)(1000000000 / scale);
    return 0;
}

int janas_video_track(const uint8_t *d, size_t n, struct janas_video_track *t,
                      char *why, size_t wn)
{
    int rc = janas_video_mp4(d, n, t, why, wn);
    if (rc == 1)
        rc = janas_video_mkv(d, n, t, why, wn);
    if (rc == 1)
        snprintf(why, wn,
                 "not a video file this reads (MP4, MOV, Matroska "
                 "or WebM), or one without pictures");
    return rc ? -1 : 0;
}
