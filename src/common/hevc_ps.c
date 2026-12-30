/* SPDX-License-Identifier: GPL-3.0-or-later
   Copyright (C) 2026 Maurizio Cammalleri */
/*
 * hevc_ps.c - HEVC's sequence and picture parameter sets (7.3.2.2,
 * 7.3.2.3, hevc.h): what every picture of a sequence shares - its size,
 * the sizes of its blocks, the tools in use - with the profile, tier and
 * level before it, the short-term reference picture sets, the scaling
 * lists and the usability information. What the decoder does not decode
 * is refused here, with its name.
 */
#include "hevc.h"

#include <stdarg.h>
#include <stdio.h>
#include <string.h>

#include "hevc_tables.h"

int hevc_fail(struct hevc_dec *d, const char *fmt, ...)
{
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(d->why, sizeof d->why, fmt, ap);
    va_end(ap);
    return -1;
}

void hevc_diag_scan(int side, uint8_t (*xy)[2])
{
    int i = 0, x = 0, y = 0;
    while (i < side * side) {
        while (y >= 0) {
            if (x < side && y < side) {
                xy[i][0] = (uint8_t)x;
                xy[i][1] = (uint8_t)y;
                i++;
            }
            y--;
            x++;
        }
        y = x;
        x = 0;
    }
}

/* ---- profile, tier and level (7.3.3) ---- */

/* skipped but for the general profile: *profile gets its number, *compat
   the compatibility flags (flag j at bit j) */
static void profile_tier_level(struct h264_br *b, int sub_layers, int *profile,
                               uint32_t *compat)
{
    br_skip(b, 3); /* profile space, tier */
    *profile = (int)br_bits(b, 5);
    *compat = 0;
    for (int j = 0; j < 32; j++)
        *compat |= br_bit(b) << j;
    br_skip(b, 4 + 43 + 1);
    br_skip(b, 8); /* general_level_idc */
    uint8_t prof[8] = {0}, lev[8] = {0};
    for (int i = 0; i < sub_layers; i++) {
        prof[i] = (uint8_t)br_bit(b);
        lev[i] = (uint8_t)br_bit(b);
    }
    if (sub_layers > 0)
        br_skip(b, 2 * (8 - sub_layers));
    for (int i = 0; i < sub_layers; i++) {
        if (prof[i])
            br_skip(b, 88);
        if (lev[i])
            br_skip(b, 8);
    }
}

/* ---- short-term reference picture sets (7.3.7, 7.4.8) ---- */

/* the set predicted from the set ref and the difference delta */
static int rps_predicted(struct h264_br *b, const struct hevc_rps *ref,
                         int delta, struct hevc_rps *r)
{
    uint8_t used[33], use[33];
    for (int j = 0; j <= ref->n; j++) {
        used[j] = (uint8_t)br_bit(b);
        use[j] = used[j] ? 1 : (uint8_t)br_bit(b);
    }
    int n_pos = ref->n - ref->n_neg, i = 0;
    /* before the picture: the reference's later ones nearest last, the
       reference itself, its earlier ones */
    for (int j = n_pos - 1; j >= 0; j--) {
        int dp = ref->dpoc[ref->n_neg + j] + delta;
        if (dp < 0 && use[ref->n_neg + j]) {
            r->dpoc[i] = dp;
            r->used[i++] = used[ref->n_neg + j];
        }
    }
    if (delta < 0 && use[ref->n]) {
        r->dpoc[i] = delta;
        r->used[i++] = used[ref->n];
    }
    for (int j = 0; j < ref->n_neg; j++) {
        int dp = ref->dpoc[j] + delta;
        if (dp < 0 && use[j]) {
            r->dpoc[i] = dp;
            r->used[i++] = used[j];
        }
    }
    r->n_neg = i;
    /* after it */
    for (int j = ref->n_neg - 1; j >= 0; j--) {
        int dp = ref->dpoc[j] + delta;
        if (dp > 0 && use[j]) {
            r->dpoc[i] = dp;
            r->used[i++] = used[j];
        }
    }
    if (delta > 0 && use[ref->n]) {
        r->dpoc[i] = delta;
        r->used[i++] = used[ref->n];
    }
    for (int j = 0; j < n_pos; j++) {
        int dp = ref->dpoc[ref->n_neg + j] + delta;
        if (dp > 0 && use[ref->n_neg + j]) {
            r->dpoc[i] = dp;
            r->used[i++] = used[ref->n_neg + j];
        }
    }
    r->n = i;
    return i > 16 ? -1 : 0;
}

int hevc_read_rps(struct h264_br *b, struct hevc_sps *s, int idx,
                  struct hevc_rps *r)
{
    memset(r, 0, sizeof *r);
    if (idx != 0 && br_bit(b)) { /* inter_ref_pic_set_prediction_flag */
        int back = idx == s->n_rps ? (int)br_ue(b) + 1 : 1;
        if (back > idx)
            return -1;
        int sign = (int)br_bit(b);
        uint32_t mag = br_ue(b);
        if (mag > 32767)
            return -1;
        return rps_predicted(b, &s->rps[idx - back],
                             (1 - 2 * sign) * ((int)mag + 1), r);
    }
    uint32_t n_neg = br_ue(b), n_pos = br_ue(b);
    if (n_neg > 16 || n_pos > 16 || n_neg + n_pos > 16)
        return -1;
    int32_t at = 0;
    for (uint32_t i = 0; i < n_neg + n_pos; i++) {
        if (i == n_neg)
            at = 0;
        uint32_t step = br_ue(b);
        if (step > 32767)
            return -1;
        at += i < n_neg ? -((int32_t)step + 1) : (int32_t)step + 1;
        r->dpoc[i] = at;
        r->used[i] = (uint8_t)br_bit(b);
    }
    r->n_neg = (int)n_neg;
    r->n = (int)(n_neg + n_pos);
    return 0;
}

/* ---- scaling lists (7.3.4, 7.4.5) ---- */

static void scaling_default(struct hevc_scaling *sc)
{
    uint8_t scan[64][2];
    hevc_diag_scan(8, scan);
    memset(sc, 16, sizeof *sc);
    for (int m = 0; m < 6; m++)
        for (int i = 0; i < 64; i++) {
            uint8_t v = hevc_scaling_default[m / 3][i];
            int at = scan[i][1] * 8 + scan[i][0];
            sc->m8[m][at] = v;
            sc->m16[m][at] = v;
            if (m % 3 == 0)
                sc->m32[m / 3][at] = v;
        }
}

/* the list of a size and a number, and its DC */
static uint8_t *scaling_list(struct hevc_scaling *sc, int size, int m,
                             uint8_t **dc)
{
    static uint8_t none;
    *dc = &none;
    if (size == 0)
        return sc->m4[m];
    if (size == 1)
        return sc->m8[m];
    if (size == 2) {
        *dc = &sc->dc16[m];
        return sc->m16[m];
    }
    *dc = &sc->dc32[m / 3];
    return sc->m32[m / 3];
}

static int scaling_list_data(struct h264_br *b, struct hevc_scaling *sc)
{
    uint8_t scan4[16][2], scan8[64][2];
    struct hevc_scaling def;
    hevc_diag_scan(4, scan4);
    hevc_diag_scan(8, scan8);
    scaling_default(&def);
    for (int size = 0; size < 4; size++)
        for (int m = 0; m < 6; m += size == 3 ? 3 : 1) {
            int n = size == 0 ? 16 : 64, side = size == 0 ? 4 : 8;
            uint8_t *dc, *l = scaling_list(sc, size, m, &dc);
            if (!br_bit(b)) { /* a copy: of the default, or of a list before */
                uint32_t delta = br_ue(b);
                if (size == 3)
                    delta *= 3;
                if (delta > (uint32_t)m)
                    return -1;
                uint8_t *sdc, *src = scaling_list(delta ? sc : &def, size,
                                                  m - (int)delta, &sdc);
                memmove(l, src, (size_t)n);
                *dc = *sdc;
                continue;
            }
            int next = 8;
            if (size > 1) {
                int32_t v = br_se(b);
                if (v < -7 || v > 247)
                    return -1;
                next = v + 8;
                *dc = (uint8_t)next;
            }
            for (int i = 0; i < n; i++) {
                int32_t v = br_se(b);
                if (v < -128 || v > 127)
                    return -1;
                next = (next + v + 256) % 256;
                const uint8_t *xy = side == 4 ? scan4[i] : scan8[i];
                l[xy[1] * side + xy[0]] = (uint8_t)next;
            }
        }
    return b->over ? -1 : 0;
}

/* ---- usability information (E.2.1) ---- */

static void sub_layer_hrd(struct h264_br *b, int cpb_cnt, int sub_pic)
{
    for (int i = 0; i < cpb_cnt && !b->over; i++) {
        br_ue(b);
        br_ue(b);
        if (sub_pic) {
            br_ue(b);
            br_ue(b);
        }
        br_bit(b);
    }
}

static void hrd_parameters(struct h264_br *b, int sub_layers)
{
    int nal = (int)br_bit(b), vcl = (int)br_bit(b), sub_pic = 0;
    if (nal || vcl) {
        sub_pic = (int)br_bit(b);
        if (sub_pic)
            br_skip(b, 8 + 5 + 1 + 5);
        br_skip(b, 8);
        if (sub_pic)
            br_skip(b, 4);
        br_skip(b, 15);
    }
    for (int i = 0; i <= sub_layers && !b->over; i++) {
        int fixed = (int)br_bit(b), within = 1, low_delay = 0, cpb_cnt = 1;
        if (!fixed)
            within = (int)br_bit(b);
        if (within)
            br_ue(b);
        else
            low_delay = (int)br_bit(b);
        if (!low_delay) {
            uint32_t c = br_ue(b);
            if (c > 31) {
                b->over = 1;
                return;
            }
            cpb_cnt = (int)c + 1;
        }
        if (nal)
            sub_layer_hrd(b, cpb_cnt, sub_pic);
        if (vcl)
            sub_layer_hrd(b, cpb_cnt, sub_pic);
    }
}

static void vui(struct h264_br *b, struct hevc_sps *s, int sub_layers)
{
    if (br_bit(b)) /* aspect ratio */
        if (br_bits(b, 8) == 255)
            br_skip(b, 32);
    if (br_bit(b))
        br_skip(b, 1);
    if (br_bit(b)) { /* video_signal_type_present_flag */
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
    br_skip(b, 3);
    if (br_bit(b)) /* default display window: not a crop */
        for (int i = 0; i < 4; i++)
            br_ue(b);
    if (br_bit(b)) { /* timing */
        br_skip(b, 64);
        if (br_bit(b))
            br_ue(b);
        if (br_bit(b))
            hrd_parameters(b, sub_layers);
    }
    if (br_bit(b)) { /* bitstream restriction */
        br_skip(b, 3);
        for (int i = 0; i < 5; i++)
            br_ue(b);
    }
}

/* ---- the sequence parameter set ---- */

static int sps_sizes(struct hevc_dec *d, struct hevc_sps *s, struct h264_br *b)
{
    uint32_t min_cb = br_ue(b) + 3, diff_cb = br_ue(b);
    uint32_t min_tb = br_ue(b) + 2, diff_tb = br_ue(b);
    if (min_cb > 6 || diff_cb > 3 || min_cb + diff_cb > 6 ||
        min_cb + diff_cb < 4)
        return hevc_fail(d, "a broken sequence parameter set (block sizes)");
    if (min_tb > 5 || diff_tb > 3 || min_tb + diff_tb > 5 || min_tb >= min_cb ||
        min_tb + diff_tb > min_cb + diff_cb)
        return hevc_fail(d, "a broken sequence parameter set (transform "
                            "sizes)");
    s->log2_min_cb = (int)min_cb;
    s->log2_ctb = (int)(min_cb + diff_cb);
    s->log2_min_tb = (int)min_tb;
    s->log2_max_tb = (int)(min_tb + diff_tb);
    uint32_t di = br_ue(b), dn = br_ue(b);
    if (di > 4 || dn > 4)
        return hevc_fail(d, "a broken sequence parameter set (transform "
                            "depth)");
    s->depth_inter = (int)di;
    s->depth_intra = (int)dn;
    if (s->width % (1 << min_cb) || s->height % (1 << min_cb))
        return hevc_fail(d, "a broken sequence parameter set (a size that is "
                            "not whole coding blocks)");
    return 0;
}

static int sps_pcm(struct hevc_dec *d, struct hevc_sps *s, struct h264_br *b)
{
    s->pcm = (int)br_bit(b);
    if (!s->pcm)
        return 0;
    s->pcm_bits = (int)br_bits(b, 4) + 1;
    s->pcm_bits_c = (int)br_bits(b, 4) + 1;
    uint32_t mn = br_ue(b) + 3, diff = br_ue(b);
    s->pcm_no_filter = (int)br_bit(b);
    if (mn > 5 || diff > 2 || mn + diff > 5 || (int)mn < s->log2_min_cb ||
        (int)(mn + diff) > s->log2_ctb || s->pcm_bits > s->bit_depth ||
        s->pcm_bits_c > s->bit_depth_c)
        return hevc_fail(d, "a broken sequence parameter set (PCM)");
    s->log2_min_pcm = (int)mn;
    s->log2_max_pcm = (int)(mn + diff);
    return 0;
}

static int sps_rps(struct hevc_dec *d, struct hevc_sps *s, struct h264_br *b)
{
    uint32_t n = br_ue(b);
    if (n > 64)
        return hevc_fail(d, "a broken sequence parameter set (reference "
                            "picture sets)");
    for (uint32_t i = 0; i < n; i++) {
        s->n_rps = (int)n;
        if (hevc_read_rps(b, s, (int)i, &s->rps[i]) != 0 || b->over)
            return hevc_fail(d, "a broken reference picture set");
    }
    s->n_rps = (int)n;
    s->long_term = (int)br_bit(b);
    if (s->long_term) {
        uint32_t nl = br_ue(b);
        if (nl > 32)
            return hevc_fail(d, "a broken sequence parameter set (long-term "
                                "pictures)");
        s->n_lt = (int)nl;
        for (uint32_t i = 0; i < nl; i++) {
            s->lt_poc_lsb[i] = (uint16_t)br_bits(b, s->log2_max_poc_lsb);
            s->lt_used[i] = (uint8_t)br_bit(b);
        }
    }
    return 0;
}

/* the extensions' flags: none of them is decoded */
static int sps_extensions(struct hevc_dec *d, struct h264_br *b)
{
    if (!br_bit(b))
        return 0;
    int range = (int)br_bit(b), multi = (int)br_bit(b), three = (int)br_bit(b);
    int scc = (int)br_bit(b);
    br_skip(b, 4);
    if (range) {
        static const char *const NAME[9] = {
            "transform skip rotation", "transform skip contexts",
            "implicit RDPCM",          "explicit RDPCM",
            "extended precision",      "intra smoothing disabled",
            "high precision offsets",  "persistent Rice adaptation",
            "aligned bypass"};
        for (int i = 0; i < 9; i++)
            if (br_bit(b))
                return hevc_fail(d,
                                 "HEVC's range extension (%s) is not "
                                 "decoded",
                                 NAME[i]);
    }
    if (multi || three)
        return hevc_fail(d, "HEVC's layered extensions are not decoded");
    if (scc)
        return hevc_fail(d, "HEVC's screen content extension is not decoded");
    return 0;
}

int hevc_read_sps(struct hevc_dec *d, struct h264_br *b)
{
    struct hevc_sps s;
    memset(&s, 0, sizeof s);
    s.matrix = 2;
    br_skip(b, 4);
    int sub_layers = (int)br_bits(b, 3), profile;
    uint32_t compat;
    br_skip(b, 1);
    if (sub_layers > 6)
        return hevc_fail(d, "a broken sequence parameter set");
    profile_tier_level(b, sub_layers, &profile, &compat);
    uint32_t id = br_ue(b), chroma = br_ue(b);
    if (id >= HEVC_MAX_SPS || b->over)
        return hevc_fail(d, "a broken sequence parameter set");
    if (chroma != 1)
        return hevc_fail(d, "HEVC in %s is not decoded (only 4:2:0)",
                         chroma == 0   ? "monochrome"
                         : chroma == 2 ? "4:2:2"
                                       : "4:4:4");
    uint32_t w = br_ue(b), h = br_ue(b);
    if (!w || !h || w > HEVC_MAX_SIDE || h > HEVC_MAX_SIDE ||
        (uint64_t)w * h > HEVC_MAX_SAMPLES)
        return hevc_fail(d, "an HEVC picture of %u x %u is not decoded", w, h);
    s.width = (int)w;
    s.height = (int)h;
    if (br_bit(b)) /* conformance window, in chroma samples */
        for (int i = 0; i < 4; i++) {
            uint32_t c = br_ue(b);
            if (c > HEVC_MAX_SIDE)
                return hevc_fail(d, "a broken sequence parameter set (crop)");
            s.crop[i] = (int)c * 2;
        }
    if (s.crop[0] + s.crop[1] >= s.width || s.crop[2] + s.crop[3] >= s.height)
        return hevc_fail(d, "a broken sequence parameter set (crop)");
    uint32_t bd = br_ue(b) + 8, bdc = br_ue(b) + 8;
    if (bd > 10 || bdc > 10)
        return hevc_fail(d, "HEVC at %u bits is not decoded (8 to 10)",
                         bd > bdc ? bd : bdc);
    s.bit_depth = (int)bd;
    s.bit_depth_c = (int)bdc;
    uint32_t lsb = br_ue(b) + 4;
    if (lsb > 16)
        return hevc_fail(d, "a broken sequence parameter set");
    s.log2_max_poc_lsb = (int)lsb;
    for (int i = br_bit(b) ? 0 : sub_layers; i <= sub_layers; i++) {
        uint32_t buf = br_ue(b) + 1, reorder = br_ue(b), lat = br_ue(b);
        if (buf > 16 || reorder >= buf)
            return hevc_fail(d, "a broken sequence parameter set (pictures "
                                "kept)");
        s.dpb_size = (int)buf;
        s.reorder = (int)reorder;
        s.latency = lat > 1000 ? 1000 : (int)lat;
    }
    if (sps_sizes(d, &s, b) != 0)
        return -1;
    s.scaling_enabled = (int)br_bit(b);
    if (s.scaling_enabled) {
        scaling_default(&s.scaling);
        if (br_bit(b) && scaling_list_data(b, &s.scaling) != 0)
            return hevc_fail(d, "a broken scaling list");
    }
    s.amp = (int)br_bit(b);
    s.sao = (int)br_bit(b);
    if (sps_pcm(d, &s, b) != 0 || sps_rps(d, &s, b) != 0)
        return -1;
    s.temporal_mvp = (int)br_bit(b);
    s.strong_smoothing = (int)br_bit(b);
    if (br_bit(b))
        vui(b, &s, sub_layers);
    if (b->over)
        return hevc_fail(d, "a broken sequence parameter set");
    if (sps_extensions(d, b) != 0)
        return -1;
    (void)profile;
    (void)compat;
    int ctb = 1 << s.log2_ctb;
    s.ctb_w = (s.width + ctb - 1) >> s.log2_ctb;
    s.ctb_h = (s.height + ctb - 1) >> s.log2_ctb;
    s.min_w = s.ctb_w << (s.log2_ctb - 2);
    s.min_h = s.ctb_h << (s.log2_ctb - 2);
    s.tb_w = s.ctb_w << (s.log2_ctb - s.log2_min_tb);
    s.tb_h = s.ctb_h << (s.log2_ctb - s.log2_min_tb);
    s.valid = 1;
    memcpy(&d->sps[id], &s, sizeof s);
    return 0;
}

/* ---- the picture parameter set ---- */

static int pps_extensions(struct hevc_dec *d, struct hevc_pps *p,
                          struct h264_br *b)
{
    if (!br_bit(b))
        return 0;
    int range = (int)br_bit(b), multi = (int)br_bit(b), three = (int)br_bit(b);
    int scc = (int)br_bit(b);
    br_skip(b, 4);
    if (range) {
        if (p->transform_skip) {
            uint32_t l = br_ue(b) + 2;
            if (l > 5)
                return hevc_fail(d, "a broken picture parameter set");
            if (l != 2)
                return hevc_fail(d, "HEVC's range extension (transform skip "
                                    "of large blocks) is not decoded");
        }
        if (br_bit(b))
            return hevc_fail(d, "HEVC's range extension (cross-component "
                                "prediction) is not decoded");
        if (br_bit(b))
            return hevc_fail(d, "HEVC's range extension (chroma QP offset "
                                "lists) is not decoded");
        if (br_ue(b) || br_ue(b))
            return hevc_fail(d, "HEVC's range extension (offset scales) is "
                                "not decoded");
    }
    if (multi || three)
        return hevc_fail(d, "HEVC's layered extensions are not decoded");
    if (scc)
        return hevc_fail(d, "HEVC's screen content extension is not decoded");
    return 0;
}

int hevc_read_pps(struct hevc_dec *d, struct h264_br *b)
{
    struct hevc_pps p;
    memset(&p, 0, sizeof p);
    uint32_t id = br_ue(b), sps = br_ue(b);
    if (id >= HEVC_MAX_PPS || sps >= HEVC_MAX_SPS || b->over)
        return hevc_fail(d, "a broken picture parameter set");
    p.sps = (int)sps;
    p.dependent_slices = (int)br_bit(b);
    p.output_flag_present = (int)br_bit(b);
    p.extra_bits = (int)br_bits(b, 3);
    p.sign_hiding = (int)br_bit(b);
    p.cabac_init_present = (int)br_bit(b);
    uint32_t r0 = br_ue(b) + 1, r1 = br_ue(b) + 1;
    int32_t qp = br_se(b);
    if (r0 > 15 || r1 > 15 || qp < -62 || qp > 25)
        return hevc_fail(d, "a broken picture parameter set");
    p.refs_default[0] = (int)r0;
    p.refs_default[1] = (int)r1;
    p.init_qp = 26 + qp;
    p.constrained_intra = (int)br_bit(b);
    p.transform_skip = (int)br_bit(b);
    p.log2_max_ts = 2;
    p.cu_qp_delta = (int)br_bit(b);
    if (p.cu_qp_delta) {
        uint32_t depth = br_ue(b);
        if (depth > 3)
            return hevc_fail(d, "a broken picture parameter set");
        p.qp_delta_depth = (int)depth;
    }
    int32_t cb = br_se(b), cr = br_se(b);
    if (cb < -12 || cb > 12 || cr < -12 || cr > 12)
        return hevc_fail(d, "a broken picture parameter set");
    p.cb_offset = cb;
    p.cr_offset = cr;
    p.slice_chroma_offsets = (int)br_bit(b);
    p.weighted_pred = (int)br_bit(b);
    p.weighted_bipred = (int)br_bit(b);
    p.transquant_bypass = (int)br_bit(b);
    p.tiles = (int)br_bit(b);
    p.wpp = (int)br_bit(b);
    p.tile_cols = p.tile_rows = 1;
    p.lf_across_tiles = 1;
    if (p.tiles) {
        uint32_t cols = br_ue(b) + 1, rows = br_ue(b) + 1;
        if (cols > HEVC_MAX_TILE_COLS || rows > HEVC_MAX_TILE_ROWS)
            return hevc_fail(d, "a broken picture parameter set (tiles)");
        p.tile_cols = (int)cols;
        p.tile_rows = (int)rows;
        p.tile_uniform = (int)br_bit(b);
        for (uint32_t i = 0; !p.tile_uniform && i + 1 < cols + rows - 1; i++) {
            uint32_t v = br_ue(b) + 1;
            if (v > HEVC_MAX_SIDE / 16)
                return hevc_fail(d, "a broken picture parameter set (tiles)");
            if (i + 1 < cols)
                p.tile_w[i] = (uint16_t)v;
            else
                p.tile_h[i + 1 - cols] = (uint16_t)v;
        }
        p.lf_across_tiles = (int)br_bit(b);
    }
    p.lf_across_slices = (int)br_bit(b);
    if (br_bit(b)) { /* deblocking_filter_control_present_flag */
        p.deblock_override = (int)br_bit(b);
        p.deblock_off = (int)br_bit(b);
        if (!p.deblock_off) {
            int32_t beta = br_se(b), tc = br_se(b);
            if (beta < -6 || beta > 6 || tc < -6 || tc > 6)
                return hevc_fail(d, "a broken picture parameter set");
            p.beta_offset = beta;
            p.tc_offset = tc;
        }
    }
    p.scaling_present = (int)br_bit(b);
    if (p.scaling_present) {
        scaling_default(&p.scaling);
        if (scaling_list_data(b, &p.scaling) != 0)
            return hevc_fail(d, "a broken scaling list");
    }
    p.lists_modification = (int)br_bit(b);
    uint32_t par = br_ue(b) + 2;
    if (par > 6)
        return hevc_fail(d, "a broken picture parameter set");
    p.log2_par_merge = (int)par;
    p.slice_ext = (int)br_bit(b);
    if (b->over)
        return hevc_fail(d, "a broken picture parameter set");
    if (pps_extensions(d, &p, b) != 0)
        return -1;
    p.valid = 1;
    d->pps[id] = p;
    return 0;
}
