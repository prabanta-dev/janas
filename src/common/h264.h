/* SPDX-License-Identifier: GPL-3.0-or-later
   Copyright (C) 2026 Maurizio Cammalleri */
/*
 * h264.h - the inside of Janas's H.264 decoder (Rec. ITU-T H.264, ISO/IEC
 * 14496-10), shared by its parts:
 *   h264_ps.c       the sequence and picture parameter sets;
 *   h264_slice.c    slice headers, the order of pictures, the reference
 *                   lists and the decoded pictures kept;
 *   h264_cavlc.c    a macroblock's syntax in the variable-length code;
 *   h264_cabac.c    and in the arithmetic code;
 *   h264_mv.c       motion vectors: prediction, the direct modes;
 *   h264_recon.c    a macroblock's samples: intra and inter prediction,
 *                   the residual;
 *   h264_deblock.c  the filter across block edges;
 *   video_h264.c    the decoder as its callers see it (video.h).
 * What it decodes: frames of 4:2:0 at eight bits, progressive (no fields),
 * the Baseline, Main and High profiles without flexible or arbitrary
 * macroblock order. Anything else is refused with its name, not guessed.
 * The sections cited (8.3.1.2 and such) are the Recommendation's.
 */
#ifndef JANAS_COMMON_H264_H
#define JANAS_COMMON_H264_H

#include <stddef.h>
#include <stdint.h>

#include "h264_bits.h"

#define H264_MAX_SPS 32
#define H264_MAX_PPS 256
#define H264_MAX_REFS 16
#define H264_DPB (H264_MAX_REFS + 2)
#define H264_MAX_MBS (1 << 16) /* 4096 x 4096 pixels */
#define H264_OUTQ 64

struct h264_sps {
    int valid;
    int profile, level, constraint;
    int log2_max_frame_num, poc_type, log2_max_poc_lsb;
    int delta_pic_order_always_zero, offset_non_ref, offset_top_bottom;
    int poc_cycle_len;
    int32_t poc_cycle[256];
    int max_refs, gaps_allowed;
    int mb_w, mb_h;
    int direct_8x8_inference;
    int crop[4];    /* left, right, top, bottom, in luma samples */
    int reorder;    /* frames a picture may wait for output; -1: not said */
    int dpb_frames; /* max_dec_frame_buffering; -1: not said */
    int full_range, matrix; /* the colours: 0-255 or 16-235; the matrix
                               (1 BT.709, 5 and 6 BT.601, 2 not said) */
    int scaling_present;
    uint8_t scale4[6][16], scale8[2][64]; /* in zig-zag order */
};

struct h264_pps {
    int valid;
    int sps;
    int cabac, pic_order_present;
    int refs_default[2];
    int weighted_pred, weighted_bipred;
    int init_qp, chroma_qp_offset[2];
    int deblock_control, constrained_intra, redundant_pic_cnt;
    int transform8x8;
    uint8_t scale4[6][16], scale8[2][64]; /* what a slice uses */
};

/* a macroblock's kind */
enum { MB_I4, MB_I8, MB_I16, MB_IPCM, MB_INTER };

/* what the decoder keeps of every macroblock of the picture being decoded,
   for its neighbours and for the filter */
struct h264_mb {
    uint8_t kind;
    uint8_t skip;        /* P_Skip or B_Skip */
    uint8_t direct;      /* bit b: the 8x8 block b is predicted direct */
    uint8_t t8;          /* the 8x8 transform */
    uint8_t cbp;         /* luma: bits 0-3; chroma: bits 4-5 */
    uint8_t chroma_mode; /* intra chroma prediction mode */
    uint8_t dc_coded;    /* bit 0: Intra16x16's DC; 1: Cb's; 2: Cr's */
    uint8_t dqp;         /* mb_qp_delta was not 0 */
    int8_t qp, qpc[2];
    int8_t ipred[16]; /* intra 4x4 modes, raster; 2 (DC) for any other kind */
    uint8_t nnz[24];  /* coefficients of each 4x4: 16 luma raster, Cb, Cr */
    uint8_t mvd[2][16][2]; /* |mvd| capped at 255, for the arithmetic code */
    uint8_t direct16;      /* B_Skip or B_Direct_16x16 */
    /* the blocks the arithmetic code said have coefficients: bits 0-15
       luma 4x4 raster, 16-19 Cb, 20-23 Cr (an 8x8's four alike) */
    uint32_t cbf;
    uint16_t slice; /* which slice of the picture; 0: not decoded */
};

/* a decoded picture and what later pictures need of it */
struct h264_pic {
    uint8_t *plane[3];
    int stride[3];
    int used;   /* holds a picture */
    int ref;    /* 0 not a reference, 1 short-term, 2 long-term */
    int output; /* still to be given out */
    int frame_num, frame_num_wrap, long_idx, pic_num;
    int32_t poc;
    uint32_t id;  /* of this decoded picture, never reused */
    int64_t time; /* the container's */
    /* per 4x4 block: motion vectors, reference indices (-1: none), and the
       reference pictures' ids (0: none); per macroblock: intra or not */
    int16_t (*mv[2])[2];
    int8_t *refi[2];
    uint32_t *refid[2];
    uint8_t *intra;
};

struct h264_slice {
    int type; /* 0 P, 1 B, 2 I */
    int first_mb, num;
    const struct h264_pps *pps;
    const struct h264_sps *sps;
    int frame_num, idr, idr_pic_id, nal_ref_idc;
    int poc_lsb, delta_poc_bottom, delta_poc[2];
    int direct_spatial;
    int n_ref[2];
    struct h264_pic *ref[2][32];
    int cabac_init_idc;
    int qp;
    int deblock_off, alpha_off, beta_off; /* disable idc, offsets (x2) */
    /* explicit weights: log2 denominators, and per list and index the
       luma and chroma weights and offsets */
    int luma_log2, chroma_log2;
    int16_t wl[2][32], ol[2][32], wc[2][32][2], oc[2][32][2];
    uint8_t wflag[2][32], wcflag[2][32];
    /* implicit weights of a pair of references */
    int8_t implicit[32][32];
    /* temporal direct: per reference of list 0, the scale and whether a
       long-term picture makes it a copy */
    int dist_scale[32];
    /* memory management asked by the header */
    int no_output_prior, long_term_ref, adaptive;
    struct {
        int op, a, b;
    } mmco[66];
    int n_mmco;
};

/* a macroblock as its syntax gives it, before it becomes samples */
struct h264_syn {
    int kind, skip;
    int part;              /* inter: 0 16x16, 1 16x8, 2 8x16, 3 8x8 */
    uint8_t sub[4];        /* of an 8x8: 0 8x8, 1 8x4, 2 4x8, 3 4x4 */
    uint8_t use[4];        /* of an 8x8: bit 0 list 0, bit 1 list 1 */
    uint8_t direct;        /* bit b: 8x8 b direct (0xf: the whole macroblock) */
    int8_t ref[2][4];      /* per 8x8 */
    int16_t mvd[2][16][2]; /* per 4x4 raster, a partition's in each of its */
    int8_t prev_mode[16], rem_mode[16]; /* intra 4x4/8x8, in coding order */
    int i16_mode, chroma_mode, cbp, t8, qp_delta;
    int32_t luma[256]; /* a 4x4's sixteen at 16 * its number in coding
                          order; an 8x8's 64 at 64 * its number */
    int32_t dc16[16];
    int32_t cdc[2][4], cac[2][4][16];
    uint8_t pcm[384];
};

/* the arithmetic decoder (9.3): its two registers and every context's
   state, pStateIdx << 1 | valMPS; its bits come from the decoder's reader */
struct h264_cabac {
    uint32_t range, offset;
    uint8_t state[1024];
};

struct h264_dec {
    struct h264_sps sps[H264_MAX_SPS];
    struct h264_pps pps[H264_MAX_PPS];
    const struct h264_sps *active; /* of the pictures allocated */
    int mb_w, mb_h, nal_len;       /* bytes of a NAL unit's length (avcC) */
    struct h264_pic dpb[H264_DPB];
    struct h264_pic *cur;
    struct h264_mb *mb; /* mb_w * mb_h */
    uint32_t next_id;
    /* the order of pictures (8.2.1) */
    int prev_poc_msb, prev_poc_lsb, prev_frame_num, prev_frame_num_offset;
    int32_t prev_ref_has_mmco5;
    int max_long_idx;
    /* the slice and macroblock being decoded */
    struct h264_slice sl;
    struct h264_cabac cabac;
    struct h264_br br;
    int qp, last_dqp;
    int mb_x, mb_y, mb_addr;
    struct h264_syn syn;
    /* each slice's filter settings and reference ids, by slice number */
    struct h264_slice_keep {
        int8_t deblock_off, alpha_off, beta_off, chroma_off[2];
    } *keep;
    int cap_keep;
    /* pictures given out, in output order, for the caller to take: their
       planes, exchanged with spare ones so the picture's place is free
       at once; and the spare ones */
    struct h264_frame {
        uint8_t *plane[3];
        int64_t time;
    } out[H264_OUTQ], spare[H264_OUTQ];
    int n_out, n_spare;
    int64_t time;  /* the container's, of the picture being decoded */
    uint8_t *rbsp; /* a NAL unit's payload unescaped */
    size_t cap_rbsp;
    char why[160]; /* of the last refusal */
};

/* 0, or -1 with dec->why */
int h264_fail(struct h264_dec *d, const char *fmt, ...);

/* h264_ps.c */
int h264_read_sps(struct h264_dec *d, struct h264_br *b);
int h264_read_pps(struct h264_dec *d, struct h264_br *b);

/* h264_slice.c */
int h264_slice_header(struct h264_dec *d, struct h264_br *b, int nal_type,
                      int nal_ref_idc, int *new_picture);
/* the first picture given out and not taken yet (NULL: none), and that
   one done with */
const struct h264_frame *h264_out_first(const struct h264_dec *d);
void h264_out_taken(struct h264_dec *d);
int h264_picture_end(struct h264_dec *d);
void h264_flush(struct h264_dec *d);
void h264_pictures_free(struct h264_dec *d);

/* h264_cavlc.c, h264_cabac.c: the macroblock at d->mb_addr into d->syn; 0,
   or -1. cabac: also 1 when it is the slice's last */
int h264_cavlc_slice_data(struct h264_dec *d);
int h264_cabac_slice_data(struct h264_dec *d);

/* h264_mv.c: the kinds of prediction a macroblock type of a P (slice 0) or
   B (slice 1) slice names, into d->syn: 0, or -1 for a type there is not */
int h264_inter_type(struct h264_syn *y, int slice_type, uint32_t mb_type);
int h264_sub_type(struct h264_syn *y, int b8, int slice_type, uint32_t sub);
/* how many motion vectors an 8x8 of that sub-shape has, and the 4x4
   blocks (raster, within the macroblock) of partition p of 8x8 b */
int h264_sub_parts(int sub);
/* the 4x4 blocks a partition covers: its first (raster) and its size in
   blocks; part: the macroblock's shape, b the partition or the 8x8, p the
   sub-partition */
void h264_part_rect(const struct h264_syn *y, int b, int p, int *x, int *y0,
                    int *w, int *h);
/* a skipped macroblock's syntax; then, for any macroblock parsed into
   d->syn: what its neighbours need kept, its motion or intra modes, its
   samples */
void h264_syn_skip(struct h264_dec *d);
void h264_mb_finish(struct h264_dec *d);
/* a macroblock begun: d->mb_x, d->mb_y, its entry cleared and given to the
   slice */
void h264_mb_begin(struct h264_dec *d, int addr);

/* h264_mv.c: a macroblock's motion from its syntax into the picture */
void h264_motion(struct h264_dec *d);
/* the neighbouring macroblocks' addresses when they are of this slice,
   else -1: left, above, above right, above left */
void h264_neighbours(const struct h264_dec *d, int nb[4]);
/* intra 4x4 modes of the macroblock resolved from the syntax */
void h264_intra_modes(struct h264_dec *d);

/* h264_recon.c */
void h264_reconstruct(struct h264_dec *d);

/* h264_deblock.c */
void h264_deblock_picture(struct h264_dec *d);

/* shared tables (h264_recon.c) */
extern const uint8_t h264_zigzag4[16], h264_zigzag8[64];
extern const uint8_t h264_blk_x[16], h264_blk_y[16]; /* coding order */
extern const uint8_t h264_qpc[52];

static inline int h264_clip(int v, int lo, int hi)
{
    return v < lo ? lo : v > hi ? hi : v;
}

static inline int h264_median(int a, int b, int c)
{
    int mn = a < b ? a : b, mx = a < b ? b : a;
    return c < mn ? mn : c > mx ? mx : c;
}

#endif
