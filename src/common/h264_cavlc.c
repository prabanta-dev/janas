/* SPDX-License-Identifier: GPL-3.0-or-later
   Copyright (C) 2026 Maurizio Cammalleri */
/*
 * h264_cavlc.c - a slice's macroblocks in H.264's variable-length code
 * (h264.h): the slice data's runs of skipped macroblocks (7.3.4), the
 * macroblock layer (7.3.5) - type, prediction, coded block pattern,
 * quantizer - and the residual blocks (7.3.5.3.2, 9.2): coeff_token by the
 * neighbours' counts, the trailing ones, the levels with their growing
 * suffix, the zeros before each.
 */
#include "h264.h"

#include <string.h>

#include "h264_tables.h"

/* the entry of a table of n codes the next bits are, -1 for none */
static int vlc(struct h264_br *b, const struct h264_vlc *t, int n)
{
    uint32_t next = br_peek(b, 16);
    for (int i = 0; i < n; i++)
        if (t[i].len && next >> (16 - t[i].len) == t[i].code) {
            br_skip(b, t[i].len);
            return i;
        }
    return -1;
}

/* A residual block of up to max coefficients (4, 15 or 16) into coef, in
   coding order; nc: what chooses the coeff_token table (-1: chroma DC).
   Returns how many are not zero, -1 on a broken code. */
static int residual(struct h264_br *b, int32_t *coef, int max, int nc)
{
    int col = nc < 0 ? 4 : nc < 2 ? 0 : nc < 4 ? 1 : nc < 8 ? 2 : 3;
    int tok = vlc(b, &h264_coeff_token[col][0][0], 4 * 17);
    if (tok < 0)
        return -1;
    int trailing = tok / 17, total = tok % 17;
    if (total == 0)
        return 0;
    if (total > max)
        return -1;
    int32_t level[16];
    int run[16];
    int suffix_len = total > 10 && trailing < 3 ? 1 : 0;
    for (int i = 0; i < total; i++) {
        if (i < trailing) {
            level[i] = br_bit(b) ? -1 : 1;
            continue;
        }
        int prefix = 0;
        while (prefix < 32 && !br_bit(b) && !b->over)
            prefix++;
        if (prefix >= 32 || b->over)
            return -1;
        int32_t code = (prefix < 15 ? prefix : 15) << suffix_len;
        int size = prefix == 14 && suffix_len == 0 ? 4
                   : prefix >= 15                  ? prefix - 3
                                                   : suffix_len;
        if (size > 0)
            code += (int32_t)br_bits(b, size);
        if (prefix >= 15 && suffix_len == 0)
            code += 15;
        if (prefix >= 16)
            code += (1 << (prefix - 3)) - 4096;
        if (i == trailing && trailing < 3)
            code += 2;
        level[i] = code & 1 ? (-code - 1) >> 1 : (code + 2) >> 1;
        /* no level of a stream within bounds is near this: a broken
           stream's stay where sums of them cannot overflow */
        if (level[i] > (1 << 20) || level[i] < -(1 << 20))
            return -1;
        if (suffix_len == 0)
            suffix_len = 1;
        int32_t mag = level[i] < 0 ? -level[i] : level[i];
        if (mag > (3 << (suffix_len - 1)) && suffix_len < 6)
            suffix_len++;
    }
    int zeros = 0;
    if (total < max) {
        int z = max == 4 ? vlc(b, h264_total_zeros_c420[total - 1], 4)
                         : vlc(b, h264_total_zeros[total - 1], 16);
        if (z < 0)
            return -1;
        zeros = z;
    }
    for (int i = 0; i < total - 1; i++) {
        run[i] = 0;
        if (zeros > 0) {
            int r = vlc(b, h264_run_before[(zeros < 7 ? zeros : 7) - 1], 15);
            if (r < 0 || r > zeros)
                return -1;
            run[i] = r;
            zeros -= r;
        }
    }
    run[total - 1] = zeros;
    int at = -1;
    for (int i = total - 1; i >= 0; i--) {
        at += run[i] + 1;
        if (at >= max)
            return -1;
        coef[at] = level[i];
    }
    return total;
}

/* nC of a block (9.2.1): the mean of the counts of the blocks to its left
   and above, where they are of this slice. plane: 0 luma (x, y in 4x4
   blocks of the macroblock), 1 Cb, 2 Cr (in 2x2). */
static int count_pred(const struct h264_dec *d, int plane, int x, int y)
{
    const struct h264_mb *me = &d->mb[d->mb_addr];
    int nb[4];
    h264_neighbours(d, nb);
    int side = plane ? 2 : 4, base = plane ? 16 + 4 * (plane - 1) : 0;
    int na = -1, nbv = -1;
    if (x > 0)
        na = me->nnz[base + y * side + x - 1];
    else if (nb[0] >= 0)
        na = d->mb[nb[0]].nnz[base + y * side + side - 1];
    if (y > 0)
        nbv = me->nnz[base + (y - 1) * side + x];
    else if (nb[1] >= 0)
        nbv = d->mb[nb[1]].nnz[base + (side - 1) * side + x];
    if (na >= 0 && nbv >= 0)
        return (na + nbv + 1) >> 1;
    return na >= 0 ? na : nbv >= 0 ? nbv : 0;
}

static int read_residual(struct h264_dec *d)
{
    struct h264_syn *y = &d->syn;
    struct h264_mb *me = &d->mb[d->mb_addr];
    struct h264_br *b = &d->br;
    if (y->kind == MB_I16) {
        int n = residual(b, y->dc16, 16, count_pred(d, 0, 0, 0));
        if (n < 0)
            return -1;
        me->dc_coded |= n > 0;
    }
    for (int b8 = 0; b8 < 4; b8++)
        for (int k = 0; k < 4; k++) {
            int blk = 4 * b8 + k;
            int x = h264_blk_x[blk], yy = h264_blk_y[blk];
            if (!(y->cbp >> b8 & 1))
                continue; /* its count stays 0 */
            int32_t c[16] = {0};
            int ac = y->kind == MB_I16;
            int n = residual(b, c, ac ? 15 : 16, count_pred(d, 0, x, yy));
            if (n < 0)
                return -1;
            me->nnz[yy * 4 + x] = (uint8_t)n;
            if (y->t8) /* an 8x8's four interleaved blocks */
                for (int i = 0; i < 16; i++)
                    y->luma[64 * b8 + 4 * i + k] = c[i];
            else
                memcpy(&y->luma[16 * blk + ac], c,
                       sizeof(int32_t) * (ac ? 15 : 16));
        }
    if (y->cbp & 0x30)
        for (int c = 0; c < 2; c++) {
            int n = residual(b, y->cdc[c], 4, -1);
            if (n < 0)
                return -1;
            me->dc_coded |= (n > 0) << (1 + c);
        }
    if (y->cbp & 0x20)
        for (int c = 0; c < 2; c++)
            for (int k = 0; k < 4; k++) {
                int n = residual(b, &y->cac[c][k][1], 15,
                                 count_pred(d, 1 + c, k & 1, k >> 1));
                if (n < 0)
                    return -1;
                me->nnz[16 + 4 * c + k] = (uint8_t)n;
            }
    return 0;
}

/* te(v) of a reference index: with two references one inverted bit */
static int ref_index(struct h264_br *b, int n_ref)
{
    if (n_ref <= 1)
        return 0;
    if (n_ref == 2)
        return !br_bit(b);
    uint32_t v = br_ue(b);
    return v < (uint32_t)n_ref ? (int)v : -1;
}

/* the motion of an inter macroblock: every partition's reference indices,
   list by list, then every partition's vector differences */
static int read_inter(struct h264_dec *d)
{
    struct h264_syn *y = &d->syn;
    struct h264_br *b = &d->br;
    const struct h264_slice *s = &d->sl;
    int ref0 = 0;
    if (y->part == 3) {
        uint32_t t[4];
        for (int i = 0; i < 4; i++) {
            t[i] = br_ue(b);
            if (h264_sub_type(y, i, s->type, t[i]) != 0)
                return -1;
        }
        ref0 = y->i16_mode; /* P_8x8ref0, noted by the caller */
    }
    int parts = y->part == 0 ? 1 : y->part == 3 ? 4 : 2;
    for (int l = 0; l < 2; l++)
        for (int p = 0; p < parts; p++) {
            int b8 = y->part == 1 ? 2 * p : p; /* the partition's first 8x8 */
            if (!(y->use[b8] >> l & 1) || (y->direct >> b8 & 1))
                continue;
            int r = ref0 ? 0 : ref_index(b, s->n_ref[l]);
            if (r < 0)
                return -1;
            int x, y0, w, h;
            h264_part_rect(y, p, -1, &x, &y0, &w, &h);
            for (int q = 0; q < 4; q++)
                if ((q & 1) * 2 >= x && (q & 1) * 2 < x + w &&
                    (q >> 1) * 2 >= y0 && (q >> 1) * 2 < y0 + h)
                    y->ref[l][q] = (int8_t)r;
        }
    for (int l = 0; l < 2; l++)
        for (int p = 0; p < parts; p++) {
            int b8 = y->part == 1 ? 2 * p : p;
            if (!(y->use[b8] >> l & 1) || (y->direct >> b8 & 1))
                continue;
            int subs = y->part == 3 ? h264_sub_parts(y->sub[p]) : 1;
            for (int q = 0; q < subs; q++) {
                int x, y0, w, h;
                h264_part_rect(y, p, y->part == 3 ? q : -1, &x, &y0, &w, &h);
                int16_t mx = (int16_t)br_se(b), my = (int16_t)br_se(b);
                for (int j = y0; j < y0 + h; j++)
                    for (int i = x; i < x + w; i++) {
                        y->mvd[l][j * 4 + i][0] = mx;
                        y->mvd[l][j * 4 + i][1] = my;
                    }
            }
        }
    return b->over ? -1 : 0;
}

static int macroblock(struct h264_dec *d)
{
    struct h264_syn *y = &d->syn;
    struct h264_mb *me = &d->mb[d->mb_addr];
    struct h264_br *b = &d->br;
    const struct h264_slice *s = &d->sl;
    memset(y, 0, sizeof *y);
    uint32_t t = br_ue(b);
    int p8ref0 = 0;
    if (s->type != 2) {
        uint32_t inter = s->type == 0 ? 5 : 23;
        if (t < inter) {
            y->kind = MB_INTER;
            p8ref0 = s->type == 0 && t == 4;
            if (h264_inter_type(y, s->type, t) != 0)
                return -1;
        } else {
            t -= inter;
        }
    }
    if (y->kind != MB_INTER) {
        if (t > 25)
            return -1;
        y->kind = t == 0 ? MB_I4 : t == 25 ? MB_IPCM : MB_I16;
        if (y->kind == MB_I16) {
            y->i16_mode = (int)(t - 1) % 4;
            y->cbp = (int)((t - 1) / 4 % 3) << 4 | (t > 12 ? 15 : 0);
        }
    }
    if (y->kind == MB_IPCM) {
        while (!br_aligned(b))
            br_skip(b, 1);
        for (int i = 0; i < 384; i++)
            y->pcm[i] = (uint8_t)br_bits(b, 8);
        memset(me->nnz, 16, sizeof me->nnz);
        return b->over ? -1 : 0;
    }
    if (y->kind == MB_I4) {
        if (s->pps->transform8x8 && br_bit(b)) {
            y->kind = MB_I8;
            y->t8 = 1;
        }
        for (int i = 0; i < (y->t8 ? 4 : 16); i++) {
            y->prev_mode[i] = (int8_t)br_bit(b);
            if (!y->prev_mode[i])
                y->rem_mode[i] = (int8_t)br_bits(b, 3);
        }
    }
    if (y->kind != MB_INTER) {
        y->chroma_mode = (int)br_ue(b);
        if (y->chroma_mode > 3)
            return -1;
    } else if (!(y->direct == 0xf && y->part == 0)) {
        y->i16_mode = p8ref0;
        int rc = read_inter(d);
        y->i16_mode = 0;
        if (rc != 0)
            return -1;
    }
    if (y->kind != MB_I16) {
        uint32_t c = br_ue(b);
        if (c > 47)
            return -1;
        y->cbp = y->kind == MB_INTER ? h264_cbp_inter[c] : h264_cbp_intra[c];
        /* the 8x8 transform of an inter macroblock: where no part of it
           is smaller than 8x8 (a direct one counts as 8x8 only with
           direct_8x8_inference) */
        int small = 0;
        for (int i = 0; i < 4 && y->kind == MB_INTER; i++)
            small |= (y->direct >> i & 1) ? !s->sps->direct_8x8_inference
                                          : y->part == 3 && y->sub[i] != 0;
        if (y->kind == MB_INTER && (y->cbp & 15) && s->pps->transform8x8 &&
            !small)
            y->t8 = (int)br_bit(b);
    }
    if (y->cbp || y->kind == MB_I16) {
        y->qp_delta = br_se(b);
        if (y->qp_delta < -26 || y->qp_delta > 25)
            return -1;
        if (read_residual(d) != 0)
            return -1;
    }
    return b->over ? -1 : 0;
}

int h264_cavlc_slice_data(struct h264_dec *d)
{
    struct h264_br *b = &d->br;
    const struct h264_slice *s = &d->sl;
    int total = d->mb_w * d->mb_h, addr = s->first_mb, more = 1;
    while (more) {
        if (s->type != 2) {
            uint32_t run = br_ue(b);
            if (b->over || run > (uint32_t)(total - addr))
                return h264_fail(d, "a run of skipped macroblocks past the "
                                    "picture");
            for (uint32_t i = 0; i < run; i++) {
                h264_mb_begin(d, addr++);
                h264_syn_skip(d);
                h264_mb_finish(d);
            }
            more = br_more(b);
            if (!more)
                break;
        }
        if (addr >= total)
            return h264_fail(d, "more macroblocks than the picture has");
        h264_mb_begin(d, addr++);
        if (macroblock(d) != 0)
            return h264_fail(d, "a broken macroblock (%d)", addr - 1);
        h264_mb_finish(d);
        more = br_more(b);
    }
    return 0;
}
