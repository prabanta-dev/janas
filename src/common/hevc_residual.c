/* SPDX-License-Identifier: GPL-3.0-or-later
   Copyright (C) 2026 Maurizio Cammalleri */
/*
 * hevc_residual.c - a transform block's residual (hevc.h): its
 * coefficients in the arithmetic code (7.3.8.11) - the last significant
 * one's place, then 4x4 sub-blocks backwards from it, each with its
 * significance map, the flags for levels over one and two, the signs (one
 * of them hidden in the parity when the picture says so) and what remains
 * of each level - their scaling by the quantizer (8.6.2, 8.6.3), the
 * inverse transform and the sum with the prediction already in the
 * picture.
 */
#include "hevc.h"

#include <string.h>

#include "hevc_tables.h"

int hevc_chroma_qp(const struct hevc_dec *d, int qp, int c)
{
    static const uint8_t TAB[14] = {29, 30, 31, 32, 33, 33, 34,
                                    34, 35, 35, 36, 36, 37, 37};
    const struct hevc_slice *sl = &d->sl;
    int off = 6 * (d->active->bit_depth_c - 8);
    int qi = qp + (c == 1 ? sl->pps->cb_offset + sl->cb_offset
                          : sl->pps->cr_offset + sl->cr_offset);
    qi = hevc_clip(qi, -off, 57);
    return (qi < 30 ? qi : qi > 43 ? qi - 6 : TAB[qi - 30]) + off;
}

/* last_sig_coeff_{x,y}_prefix and suffix (9.3.4.2.3) */
static int last_position(struct hevc_dec *d, int log2, int c, int *lx, int *ly)
{
    int off = c ? 15 : 3 * (log2 - 2) + ((log2 - 1) >> 2);
    int shift = c ? log2 - 2 : (log2 + 1) >> 2, max = (log2 << 1) - 1, pre[2];
    for (int k = 0; k < 2; k++) {
        int base = (k ? CTX_LAST_Y : CTX_LAST_X) + off, v = 0;
        while (v < max && hevc_bin(d, base + (v >> shift)))
            v++;
        pre[k] = v;
    }
    for (int k = 0; k < 2; k++) {
        if (pre[k] > 3) {
            int n = (pre[k] >> 1) - 1;
            pre[k] =
                (1 << n) * (2 + (pre[k] & 1)) + (int)hevc_bypass_bits(d, n);
        }
    }
    *lx = pre[0];
    *ly = pre[1];
    return pre[0] < (1 << log2) && pre[1] < (1 << log2) ? 0 : -1;
}

/* sig_coeff_flag's context (9.3.4.2.5); prev: the sub-blocks to the right
   (bit 0) and below (bit 1) are coded */
static int sig_ctx(int log2, int c, int scan, int xc, int yc, int prev)
{
    static const uint8_t MAP[16] = {0, 1, 4, 5, 2, 3, 4, 5,
                                    6, 6, 8, 8, 7, 7, 8, 8};
    int ctx;
    if (log2 == 2) {
        ctx = MAP[(yc << 2) + xc];
    } else if (xc + yc == 0) {
        ctx = 0;
    } else {
        int xp = xc & 3, yp = yc & 3;
        if (prev == 0)
            ctx = xp + yp == 0 ? 2 : xp + yp < 3 ? 1 : 0;
        else if (prev == 1)
            ctx = yp == 0 ? 2 : yp == 1 ? 1 : 0;
        else if (prev == 2)
            ctx = xp == 0 ? 2 : xp == 1 ? 1 : 0;
        else
            ctx = 2;
        if (c == 0) {
            if ((xc >> 2) + (yc >> 2) > 0)
                ctx += 3;
            ctx += log2 == 3 ? (scan == 0 ? 9 : 15) : 21;
        } else {
            ctx += log2 == 3 ? 9 : 12;
        }
    }
    return CTX_SIG + (c ? 27 + ctx : ctx);
}

/* coeff_abs_level_remaining with the Rice parameter (9.3.3.11) */
static int level_remaining(struct hevc_dec *d, int rice)
{
    int pre = 0;
    while (pre < 32 && hevc_bypass(d))
        pre++;
    if (pre <= 3)
        return (pre << rice) + (int)hevc_bypass_bits(d, rice);
    if (pre - 3 + rice > 24)
        return -1;
    return (((1 << (pre - 3)) + 2) << rice) +
           (int)hevc_bypass_bits(d, pre - 3 + rice);
}

/* what the greater-than-one flags carry from one sub-block to the next
   (9.3.4.2.6) */
struct levels {
    int g1; /* greater1Ctx after the last flag; 1 before any */
};

/* the levels of the sub-block i whose significant coefficients are at the
   scan positions pos[0 .. n), highest first: into d->coeff */
static int sub_block(struct hevc_dec *d, int log2, int c, int i, int scan,
                     int xs, int ys, const uint8_t *pos, int n,
                     struct levels *lv)
{
    const struct hevc_pps *p = d->sl.pps;
    int set = (i == 0 || c > 0 ? 0 : 2) + (lv->g1 == 0);
    int g1 = 1, first_g1 = -1, abs[16], side = 1 << log2;
    for (int k = 0; k < n; k++) {
        abs[k] = 1;
        if (k >= 8)
            continue;
        int f =
            hevc_bin(d, CTX_GT1 + set * 4 + (g1 < 3 ? g1 : 3) + (c ? 16 : 0));
        if (g1 > 0)
            g1 = f ? 0 : g1 + 1;
        abs[k] += f;
        if (f && first_g1 < 0)
            first_g1 = k;
    }
    lv->g1 = g1;
    if (first_g1 >= 0)
        abs[first_g1] += hevc_bin(d, CTX_GT2 + set + (c ? 4 : 0));
    int hidden = p->sign_hiding && !d->cu.bypass && pos[0] - pos[n - 1] > 3;
    uint32_t signs = hevc_bypass_bits(d, n - hidden) << (32 - (n - hidden));
    int rice = 0, sum = 0;
    for (int k = 0; k < n; k++) {
        if (abs[k] == (k < 8 ? (k == first_g1 ? 3 : 2) : 1)) {
            int r = level_remaining(d, rice);
            if (r < 0 || r > 65535)
                return -1;
            abs[k] += r;
            if (abs[k] > 3 * (1 << rice) && rice < 4)
                rice++;
        }
        sum += abs[k];
        int v = abs[k];
        if (k == n - 1 && hidden ? sum & 1 : signs >> 31)
            v = -v;
        if (!(k == n - 1 && hidden))
            signs <<= 1;
        const uint8_t *xy = hevc_scan[scan][2][pos[k]];
        d->coeff[((ys << 2) + xy[1]) * side + (xs << 2) + xy[0]] =
            hevc_clip(v, -32768, 32767);
    }
    return 0;
}

/* residual_coding( ): the block's levels into d->coeff, raster */
static int coefficients(struct hevc_dec *d, int log2, int c, int scan)
{
    int lx, ly, side = 1 << log2, subs = 1 << (log2 - 2);
    if (last_position(d, log2, c, &lx, &ly) != 0)
        return -1;
    if (scan == 2) {
        int t = lx;
        lx = ly;
        ly = t;
    }
    memset(d->coeff, 0, (size_t)(side * side) * sizeof d->coeff[0]);
    /* where the last one is in the order of sub-blocks and inside its own */
    const uint8_t(*sb)[2] = hevc_scan[scan][log2 - 2],
          (*in)[2] = hevc_scan[scan][2];
    int last_sub = 0, last_pos = 0;
    while (sb[last_sub][0] != lx >> 2 || sb[last_sub][1] != ly >> 2)
        last_sub++;
    while (in[last_pos][0] != (lx & 3) || in[last_pos][1] != (ly & 3))
        last_pos++;
    uint8_t coded[8][8];
    memset(coded, 0, sizeof coded);
    struct levels lv = {.g1 = 1};
    for (int i = last_sub; i >= 0; i--) {
        int xs = sb[i][0], ys = sb[i][1], infer = 0, n = 0;
        int right = xs < subs - 1 && coded[ys][xs + 1];
        int below = ys < subs - 1 && coded[ys + 1][xs];
        coded[ys][xs] = 1;
        if (i < last_sub && i > 0) {
            coded[ys][xs] =
                (uint8_t)hevc_bin(d, CTX_CSBF + (right | below) + (c ? 2 : 0));
            infer = 1;
        }
        if (!coded[ys][xs])
            continue;
        uint8_t pos[16];
        if (i == last_sub)
            pos[n++] = (uint8_t)last_pos;
        for (int k = i == last_sub ? last_pos - 1 : 15; k >= 0; k--) {
            int sig;
            if (k > 0 || !infer) {
                sig = hevc_bin(d, sig_ctx(log2, c, scan, (xs << 2) + in[k][0],
                                          (ys << 2) + in[k][1],
                                          right | below << 1));
                if (sig)
                    infer = 0;
            } else {
                sig = 1; /* the sub-block is coded and nothing else was */
            }
            if (sig)
                pos[n++] = (uint8_t)k;
        }
        if (n && sub_block(d, log2, c, i, scan, xs, ys, pos, n, &lv) != 0)
            return -1;
    }
    return 0;
}

/* the levels scaled into transform coefficients (8.6.3), in place */
static void scale(struct hevc_dec *d, int log2, int c, int skip)
{
    static const uint8_t LEVEL[6] = {40, 45, 51, 57, 64, 72};
    const struct hevc_sps *s = d->active;
    const struct hevc_pps *p = d->sl.pps;
    int depth = c ? s->bit_depth_c : s->bit_depth, side = 1 << log2;
    int qp = c ? hevc_chroma_qp(d, d->qp, c) : d->qp + 6 * (depth - 8);
    int shift = depth + log2 - 5, add = 1 << (shift - 1);
    int mul = LEVEL[qp % 6] << (qp / 6);
    const struct hevc_scaling *sc =
        p->scaling_present ? &p->scaling : &s->scaling;
    int flat = !s->scaling_enabled || (skip && side > 4);
    int m = 3 * (d->cu.pred == HEVC_INTER) + c;
    const uint8_t *list = log2 == 2   ? sc->m4[m]
                          : log2 == 3 ? sc->m8[m]
                          : log2 == 4 ? sc->m16[m]
                                      : sc->m32[m / 3];
    int dc = log2 == 4 ? sc->dc16[m] : log2 == 5 ? sc->dc32[m / 3] : -1;
    for (int y = 0; y < side; y++)
        for (int x = 0; x < side; x++) {
            int32_t *v = &d->coeff[y * side + x];
            if (!*v)
                continue;
            int f = 16;
            if (!flat) {
                f = log2 == 2 ? list[y * 4 + x]
                              : list[(y >> (log2 - 3)) * 8 + (x >> (log2 - 3))];
                if (dc >= 0 && x + y == 0)
                    f = dc;
            }
            int64_t t = ((int64_t)*v * f * mul + add) >> shift;
            *v = (int32_t)(t < -32768 ? -32768 : t > 32767 ? 32767 : t);
        }
}

int hevc_residual(struct hevc_dec *d, int x, int y, int log2, int c, int scan)
{
    const struct hevc_sps *s = d->active;
    const struct hevc_pps *p = d->sl.pps;
    int side = 1 << log2, depth = c ? s->bit_depth_c : s->bit_depth;
    int skip = p->transform_skip && !d->cu.bypass && log2 <= p->log2_max_ts &&
               hevc_bin(d, CTX_TS_FLAG + (c ? 1 : 0));
    if (coefficients(d, log2, c, scan) != 0 || d->br.over)
        return hevc_fail(d, "a broken HEVC slice (coefficients)");
    if (d->cu.bypass) {
        for (int i = 0; i < side * side; i++)
            d->resid[i] = (int16_t)d->coeff[i];
    } else {
        scale(d, log2, c, skip);
        hevc_inverse(d, log2, d->cu.pred == HEVC_INTRA && c == 0 && log2 == 2,
                     skip, depth);
    }
    uint16_t *px = d->cur->plane[c] + (size_t)y * (size_t)d->cur->stride[c] + x;
    int max = (1 << depth) - 1;
    for (int j = 0; j < side; j++, px += d->cur->stride[c])
        for (int i = 0; i < side; i++)
            px[i] = (uint16_t)hevc_clip(px[i] + d->resid[j * side + i], 0, max);
    return 0;
}
