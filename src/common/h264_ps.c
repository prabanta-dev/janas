/* SPDX-License-Identifier: GPL-3.0-or-later
   Copyright (C) 2026 Maurizio Cammalleri */
/*
 * h264_ps.c - H.264's parameter sets (h264.h): the sequence parameter set
 * (7.3.2.1.1: profile, the order count's kind, the size in macroblocks,
 * cropping, the scaling lists, and of the usability information the
 * colours and how many frames wait for their turn at the output) and the
 * picture parameter set (7.3.2.2). What the decoder does not do is said
 * here, where it is first seen.
 */
#include "h264.h"

#include <stdarg.h>
#include <stdio.h>
#include <string.h>

#include "h264_tables.h"

int h264_fail(struct h264_dec *d, const char *fmt, ...)
{
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(d->why, sizeof d->why, fmt, ap);
    va_end(ap);
    return -1;
}

/* A scaling list of n numbers in zig-zag order (7.3.2.1.1.1): 1 when the
   list says to use the default one. */
static int scaling_list(struct h264_br *b, uint8_t *list, int n)
{
    int last = 8, next = 8, use_default = 0;
    for (int j = 0; j < n; j++) {
        if (next != 0) {
            int delta = br_se(b);
            next = (last + delta + 256) % 256;
            use_default = j == 0 && next == 0;
        }
        list[j] = (uint8_t)(next == 0 ? last : next);
        last = list[j];
    }
    return use_default;
}

/* The scaling lists of a parameter set: six of 4x4 and, when eights says,
   two of 8x8. A list not sent falls back to fb4/fb8 for the first of its
   kind (the defaults for a sequence, the sequence's for a picture) and to
   the list before it otherwise (Table 7-2). */
static void scaling_lists(struct h264_br *b, int eights, uint8_t s4[6][16],
                          uint8_t s8[2][64], const uint8_t fb4[2][16],
                          const uint8_t fb8[2][64])
{
    for (int i = 0; i < 6 + 2 * eights; i++) {
        int present = (int)br_bit(b);
        if (i < 6) {
            const uint8_t *fall = i % 3 == 0 ? fb4[i / 3] : s4[i - 1];
            if (!present || scaling_list(b, s4[i], 16))
                memcpy(s4[i], present ? h264_default4[i / 3] : fall, 16);
        } else {
            if (!present || scaling_list(b, s8[i - 6], 64))
                memcpy(s8[i - 6], present ? h264_default8[i - 6] : fb8[i - 6],
                       64);
        }
    }
}

static void skip_hrd(struct h264_br *b)
{
    uint32_t n = br_ue(b) + 1;
    br_skip(b, 8);
    for (uint32_t i = 0; i < n && i < 32 && !b->over; i++) {
        br_ue(b);
        br_ue(b);
        br_skip(b, 1);
    }
    br_skip(b, 20);
}

/* the usability information: the colours and the reordering */
static void read_vui(struct h264_br *b, struct h264_sps *s)
{
    if (br_bit(b) && br_bits(b, 8) == 255) /* the pixels' shape */
        br_skip(b, 32);
    if (br_bit(b))
        br_skip(b, 1);
    if (br_bit(b)) { /* the video signal */
        br_skip(b, 3);
        s->full_range = (int)br_bit(b);
        if (br_bit(b)) {
            br_skip(b, 16);
            s->matrix = (int)br_bits(b, 8);
        }
    }
    if (br_bit(b)) {
        br_ue(b);
        br_ue(b);
    }
    if (br_bit(b))
        br_skip(b, 65);
    int nal = (int)br_bit(b);
    if (nal)
        skip_hrd(b);
    int vcl = (int)br_bit(b);
    if (vcl)
        skip_hrd(b);
    if (nal || vcl)
        br_skip(b, 1);
    br_skip(b, 1);
    if (br_bit(b)) { /* the bitstream's bounds */
        br_skip(b, 1);
        for (int i = 0; i < 4; i++)
            br_ue(b);
        s->reorder = (int)br_ue(b);
        s->dpb_frames = (int)br_ue(b);
    }
    if (b->over) /* cut short: as if nothing was said */
        s->reorder = s->dpb_frames = -1;
}

int h264_read_sps(struct h264_dec *d, struct h264_br *b)
{
    struct h264_sps s;
    memset(&s, 0, sizeof s);
    s.reorder = s.dpb_frames = -1;
    s.matrix = 2;
    s.profile = (int)br_bits(b, 8);
    s.constraint = (int)br_bits(b, 8);
    s.level = (int)br_bits(b, 8);
    uint32_t id = br_ue(b);
    if (id >= H264_MAX_SPS)
        return h264_fail(d, "a sequence parameter set numbered %u", id);
    memset(s.scale4, 16, sizeof s.scale4);
    memset(s.scale8, 16, sizeof s.scale8);
    int p = s.profile;
    if (p == 100 || p == 110 || p == 122 || p == 244 || p == 44 || p == 83 ||
        p == 86 || p == 118 || p == 128 || p == 138 || p == 139 || p == 134 ||
        p == 135) {
        uint32_t chroma = br_ue(b);
        if (chroma == 3)
            br_skip(b, 1);
        uint32_t depth_y = br_ue(b), depth_c = br_ue(b);
        int bypass = (int)br_bit(b);
        if (chroma != 1)
            return h264_fail(d, "chroma format %u: only 4:2:0 is decoded",
                             chroma);
        if (depth_y || depth_c)
            return h264_fail(d, "%u bits a sample: only 8 are decoded",
                             8 + (depth_y > depth_c ? depth_y : depth_c));
        if (bypass)
            return h264_fail(d, "lossless macroblocks are not decoded");
        if (br_bit(b)) {
            s.scaling_present = 1;
            scaling_lists(b, 1, s.scale4, s.scale8, h264_default4,
                          h264_default8);
        }
    }
    s.log2_max_frame_num = (int)br_ue(b) + 4;
    s.poc_type = (int)br_ue(b);
    if (s.poc_type == 0) {
        s.log2_max_poc_lsb = (int)br_ue(b) + 4;
    } else if (s.poc_type == 1) {
        s.delta_pic_order_always_zero = (int)br_bit(b);
        s.offset_non_ref = br_se(b);
        s.offset_top_bottom = br_se(b);
        s.poc_cycle_len = (int)br_ue(b);
        if (s.poc_cycle_len > 255)
            return h264_fail(d, "an order count cycle of %d", s.poc_cycle_len);
        for (int i = 0; i < s.poc_cycle_len; i++)
            s.poc_cycle[i] = br_se(b);
    }
    s.max_refs = (int)br_ue(b);
    s.gaps_allowed = (int)br_bit(b);
    s.mb_w = (int)br_ue(b) + 1;
    s.mb_h = (int)br_ue(b) + 1;
    int frame_mbs_only = (int)br_bit(b);
    if (!frame_mbs_only)
        return h264_fail(d, "interlaced video (fields) is not decoded yet");
    s.direct_8x8_inference = (int)br_bit(b);
    if (br_bit(b)) { /* cropping, in units of two luma samples */
        for (int i = 0; i < 4; i++)
            s.crop[i] = (int)br_ue(b) * 2;
    }
    if (br_bit(b))
        read_vui(b, &s);
    if (b->over || s.log2_max_frame_num > 16 || s.log2_max_poc_lsb > 16 ||
        s.poc_type > 2 || s.max_refs > H264_MAX_REFS || s.mb_w > 1024 ||
        s.mb_h > 1024 || s.mb_w * s.mb_h > H264_MAX_MBS ||
        s.crop[0] + s.crop[1] >= s.mb_w * 16 ||
        s.crop[2] + s.crop[3] >= s.mb_h * 16)
        return h264_fail(d, "a sequence parameter set out of bounds");
    s.valid = 1;
    d->sps[id] = s;
    return 0;
}

int h264_read_pps(struct h264_dec *d, struct h264_br *b)
{
    struct h264_pps p;
    memset(&p, 0, sizeof p);
    uint32_t id = br_ue(b), sps = br_ue(b);
    if (id >= H264_MAX_PPS || sps >= H264_MAX_SPS || !d->sps[sps].valid)
        return h264_fail(d, "a picture parameter set without its sequence's");
    const struct h264_sps *s = &d->sps[sps];
    p.sps = (int)sps;
    p.cabac = (int)br_bit(b);
    p.pic_order_present = (int)br_bit(b);
    if (br_ue(b) != 0)
        return h264_fail(d, "slice groups (flexible macroblock order) are "
                            "not decoded");
    p.refs_default[0] = (int)br_ue(b) + 1;
    p.refs_default[1] = (int)br_ue(b) + 1;
    p.weighted_pred = (int)br_bit(b);
    p.weighted_bipred = (int)br_bits(b, 2);
    p.init_qp = 26 + br_se(b);
    br_se(b); /* pic_init_qs: of the switching slices, not decoded */
    p.chroma_qp_offset[0] = p.chroma_qp_offset[1] = br_se(b);
    p.deblock_control = (int)br_bit(b);
    p.constrained_intra = (int)br_bit(b);
    p.redundant_pic_cnt = (int)br_bit(b);
    memcpy(p.scale4, s->scale4, sizeof p.scale4);
    memcpy(p.scale8, s->scale8, sizeof p.scale8);
    if (!b->over && br_more(b)) {
        p.transform8x8 = (int)br_bit(b);
        if (br_bit(b)) {
            /* what stands behind a list not sent: the sequence's first
               intra and inter lists (fall-back rule B), or the defaults
               when the sequence has none (rule A) */
            uint8_t fb4[2][16];
            memcpy(fb4[0], s->scaling_present ? s->scale4[0] : h264_default4[0],
                   16);
            memcpy(fb4[1], s->scaling_present ? s->scale4[3] : h264_default4[1],
                   16);
            scaling_lists(b, p.transform8x8, p.scale4, p.scale8, fb4,
                          s->scaling_present ? s->scale8 : h264_default8);
        }
        p.chroma_qp_offset[1] = br_se(b);
    }
    if (b->over || p.refs_default[0] > 32 || p.refs_default[1] > 32 ||
        p.weighted_bipred == 3 || p.init_qp < 0 || p.init_qp > 51 ||
        p.chroma_qp_offset[0] < -12 || p.chroma_qp_offset[0] > 12 ||
        p.chroma_qp_offset[1] < -12 || p.chroma_qp_offset[1] > 12)
        return h264_fail(d, "a picture parameter set out of bounds");
    p.valid = 1;
    d->pps[id] = p;
    return 0;
}
