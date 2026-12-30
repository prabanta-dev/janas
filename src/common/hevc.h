/* SPDX-License-Identifier: GPL-3.0-or-later
   Copyright (C) 2026 Maurizio Cammalleri */
/*
 * hevc.h - the inside of Janas's HEVC decoder (Rec. ITU-T H.265, ISO/IEC
 * 23008-2), shared by its parts:
 *   hevc_ps.c        the sequence and picture parameter sets;
 *   hevc_slice.c     slice headers, the order of pictures, the reference
 *                    picture set and lists, the decoded pictures kept;
 *   hevc_cabac.c     the arithmetic decoder and its contexts;
 *   hevc_ctu.c       a slice's coding tree units: the quadtree of coding
 *                    units, their prediction and transform units;
 *   hevc_residual.c  a transform block's coefficients and their scaling;
 *   hevc_xform.c     the inverse transforms;
 *   hevc_intra.c     intra prediction;
 *   hevc_mv.c        motion: merge candidates, predictors, the temporal one;
 *   hevc_mc.c        inter prediction's samples;
 *   hevc_filter.c    the deblocking filter and the sample adaptive offset;
 *   video_hevc.c     the decoder as its callers see it (video.h).
 * What it decodes: the Main and Main 10 profiles - 4:2:0 at 8 to 10 bits,
 * one layer - with tiles, wavefront entry points and dependent slice
 * segments. The range, screen content and layered extensions are refused
 * with their name, not guessed. The sections cited are the
 * Recommendation's (V9, 09/2023).
 */
#ifndef JANAS_COMMON_HEVC_H
#define JANAS_COMMON_HEVC_H

#include <stddef.h>
#include <stdint.h>

#include "h264_bits.h"

#define HEVC_MAX_SPS 16
#define HEVC_MAX_PPS 64
#define HEVC_MAX_REFS 16
#define HEVC_DPB 20
#define HEVC_OUTQ 64
#define HEVC_MAX_SIDE 16888       /* luma samples a side (level 6.2) */
#define HEVC_MAX_SAMPLES 35651584 /* and in a picture */
#define HEVC_MAX_TILE_COLS 20
#define HEVC_MAX_TILE_ROWS 22

/* a short-term reference picture set (7.4.8): pictures before (the first
   n_neg) and after the current one, as differences of picture order */
struct hevc_rps {
    int n_neg, n; /* n: both kinds */
    int32_t dpoc[32];
    uint8_t used[32];
};

/* scaling factors in raster order (m[y * side + x]); the 16x16 and 32x32
   ones are their 8x8 repeated, with the DC apart. 32x32: lists 0 and 3
   of the syntax at 0 and 1 */
struct hevc_scaling {
    uint8_t m4[6][16], m8[6][64], m16[6][64], m32[2][64];
    uint8_t dc16[6], dc32[2];
};

struct hevc_sps {
    int valid;
    int width, height;
    int crop[4]; /* left, right, top, bottom, in luma samples */
    int bit_depth, bit_depth_c;
    int log2_max_poc_lsb;
    int dpb_size, reorder, latency; /* of the highest sub-layer; latency:
                                       sps_max_latency_increase_plus1 */
    int log2_min_cb, log2_ctb, log2_min_tb, log2_max_tb;
    int depth_inter, depth_intra; /* max_transform_hierarchy_depth */
    int scaling_enabled;
    struct hevc_scaling scaling;
    int amp, sao;
    int pcm, pcm_bits, pcm_bits_c, log2_min_pcm, log2_max_pcm, pcm_no_filter;
    int n_rps;
    struct hevc_rps rps[65]; /* the last: a slice header's own */
    int long_term, n_lt;
    uint16_t lt_poc_lsb[32];
    uint8_t lt_used[32];
    int temporal_mvp, strong_smoothing;
    int full_range, matrix;
    /* derived */
    int ctb_w, ctb_h; /* the picture in coding tree blocks */
    int min_w, min_h; /* in 4x4 blocks */
    int tb_w, tb_h;   /* in minimum transform blocks */
};

struct hevc_pps {
    int valid;
    int sps;
    int dependent_slices, output_flag_present, extra_bits;
    int sign_hiding, cabac_init_present;
    int refs_default[2];
    int init_qp;
    int constrained_intra, transform_skip, log2_max_ts;
    int cu_qp_delta, qp_delta_depth;
    int cb_offset, cr_offset, slice_chroma_offsets;
    int weighted_pred, weighted_bipred;
    int transquant_bypass;
    int tiles, wpp;
    /* tiles: how many columns and rows, and when they are not spread
       evenly each one's size in coding tree blocks but the last's */
    int tile_cols, tile_rows, tile_uniform, lf_across_tiles;
    uint16_t tile_w[HEVC_MAX_TILE_COLS], tile_h[HEVC_MAX_TILE_ROWS];
    int lf_across_slices;
    int deblock_override, deblock_off, beta_offset, tc_offset; /* div2 */
    int scaling_present;
    struct hevc_scaling scaling;
    int lists_modification, log2_par_merge;
    int slice_ext;
};

/* the motion of a 4x4 block of a picture, kept with the picture: what
   predicts it, and what its references were when it was decoded */
struct hevc_mv {
    int16_t mv[2][2]; /* per list: x, y in quarter samples */
    int32_t poc[2];   /* the reference pictures' order */
    int8_t ref[2];    /* index in the list; -1: the list is not used */
    uint8_t lt;       /* bit X: list X's reference was a long-term one */
    uint8_t pad;
};

struct hevc_pic {
    uint16_t *plane[3];
    int stride[3];
    int used;    /* holds a picture */
    int ref;     /* 0 not a reference, 1 short-term, 2 long-term */
    int output;  /* still to be given out */
    int latency; /* PicLatencyCount (C.5.2.3) */
    int32_t poc;
    int64_t time;       /* the container's */
    struct hevc_mv *mv; /* min_w * min_h; ref -1 twice: intra */
};

/* what the decoder keeps of every 4x4 luma block of the picture being
   decoded, for its neighbours and for the filters */
enum { HEVC_NONE, HEVC_INTRA, HEVC_INTER };
enum {
    HEVC_EDGE_V = 1,  /* the block's left side is a transform edge */
    HEVC_EDGE_H = 2,  /* its top side */
    HEVC_PEDGE_V = 4, /* a prediction block's edge */
    HEVC_PEDGE_H = 8,
    HEVC_CBF = 16,      /* its luma transform block has coefficients */
    HEVC_NOFILTER = 32, /* PCM with its filters off, or bypass */
    HEVC_SKIP = 64      /* cu_skip_flag */
};
struct hevc_blk {
    uint8_t pred; /* HEVC_NONE: not decoded yet */
    uint8_t flags;
    uint8_t depth; /* of its coding block in the quadtree */
    uint8_t ipm;   /* intra luma prediction mode; 1 (DC) for the others */
    int8_t qp;     /* QpY */
};

/* sample adaptive offset of a coding tree block, per component */
struct hevc_sao {
    uint8_t type[3]; /* 0 none, 1 band, 2 edge */
    uint8_t band[3], eo[3];
    int16_t off[3][4];
};

struct hevc_slice {
    int type;  /* 0 B, 1 P, 2 I */
    int first; /* of the pictures' slice segments */
    int dependent;
    int addr;       /* slice_segment_address */
    int slice_addr; /* SliceAddrRs: of the slice's first segment */
    const struct hevc_pps *pps;
    const struct hevc_sps *sps;
    int nal_type, temporal_id;
    int pic_output;
    int poc_lsb;
    struct hevc_rps rps; /* the short-term set in use */
    int n_lt;
    int32_t lt_poc[32];
    uint8_t lt_msb[32], lt_used[32]; /* lt_msb: lt_poc is the whole order */
    int temporal_mvp;
    int sao_luma, sao_chroma;
    int n_ref[2];
    struct hevc_pic *ref[2][HEVC_MAX_REFS];
    uint8_t ref_lt[2][HEVC_MAX_REFS];
    int mvd_l1_zero, cabac_init, col_l0, col_ref;
    int max_merge;
    int qp, cb_offset, cr_offset;
    int deblock_off, beta_offset, tc_offset;
    int lf_across;
    int n_entry;
    /* explicit weights (7.4.7.3) */
    int luma_log2, chroma_log2;
    int16_t wl[2][HEVC_MAX_REFS], ol[2][HEVC_MAX_REFS];
    int16_t wc[2][HEVC_MAX_REFS][2], oc[2][HEVC_MAX_REFS][2];
    int no_backward; /* NoBackwardPredFlag (8.5.3.2.8) */
};

/* what the filters need of each slice of the picture, by its number */
struct hevc_slice_keep {
    int8_t deblock_off, beta_offset, tc_offset, lf_across;
    int8_t cb_offset, cr_offset;
};

#define HEVC_CTX 160 /* the contexts of the arithmetic code */
struct hevc_cabac {
    uint32_t range, offset;
    uint8_t state[HEVC_CTX]; /* pStateIdx << 1 | valMps */
};

/* a coding unit being decoded */
struct hevc_cu {
    int x, y, log2, depth;
    int pred;   /* HEVC_INTRA or HEVC_INTER */
    int part;   /* PartMode: 0 2Nx2N, 1 2NxN, 2 Nx2N, 3 NxN, 4-7 AMP */
    int bypass; /* cu_transquant_bypass_flag */
    int ipm[4], ipm_c;
    int max_depth; /* MaxTrafoDepth */
    int intra_split;
};

struct hevc_dec {
    struct hevc_sps sps[HEVC_MAX_SPS];
    struct hevc_pps pps[HEVC_MAX_PPS];
    /* the sequence of the pictures allocated: a copy (kept), so that a set
       sent again with other values changes nothing before the next
       picture starts */
    const struct hevc_sps *active;
    struct hevc_sps kept;
    const struct hevc_pps *pps_tab; /* of the address tables below */
    int nal_len;                    /* bytes of a NAL unit's length */
    struct hevc_pic dpb[HEVC_DPB];
    struct hevc_pic *cur;
    /* per 4x4 block, per coding tree block */
    struct hevc_blk *blk;
    struct hevc_sao *sao;
    int32_t *ctb_slice_addr; /* SliceAddrRs of the block's slice; -1 */
    uint16_t *ctb_slice;     /* its slice's number in keep */
    uint32_t *tb_zs;         /* MinTbAddrZs (6.5.2) */
    /* the picture's tiles (6.5.1): the order its coding tree blocks are
       decoded in against their raster order, and per block (raster) its
       tile and whether it starts the tile or a row of it */
    int32_t *rs_to_ts, *ts_to_rs;
    uint16_t *ctb_tile;
    uint8_t *ctb_start; /* bit 0: the tile's first; bit 1: a row's first */
    struct hevc_slice_keep *keep;
    int n_keep, cap_keep;
    uint16_t *filt[3]; /* a second picture for the offset's input */
    /* the order of pictures (8.3.1) */
    int32_t prev_tid0_poc;
    int no_rasl;            /* the last IRAP picture's NoRaslOutputFlag */
    int started, after_eos; /* a picture was decoded; an end of sequence
                               was the last unit */
    int skip_picture;       /* the picture's segments are passed over */
    /* the reference picture set's pictures in use by the current one */
    struct hevc_pic *st_before[16], *st_after[16], *lt_curr[16];
    uint8_t n_before, n_after, n_lt_curr;
    /* the slice segment and what is being decoded */
    struct hevc_slice sl;
    struct hevc_cabac cabac, saved_wpp, saved_ds;
    struct h264_br br;
    struct hevc_cu cu;
    int ctb_addr;                 /* raster */
    int qp, qp_pred, qp_last;     /* QpY, its prediction, the last unit's */
    int qp_delta_coded, qp_delta; /* IsCuQpDeltaCoded, CuQpDeltaVal */
    int qp_c[2];                  /* Qp'Cb, Qp'Cr of the unit */
    int32_t coeff[32 * 32];       /* a transform block's coefficients */
    int16_t resid[32 * 32];
    int merge_x, merge_y, merge_w, merge_h; /* 8.5.3.2.2's single list */
    /* pictures given out, in output order: copies of their planes */
    struct hevc_frame {
        uint16_t *plane[3];
        int64_t time;
        /* of its sequence: the planes' luma size, the window shown, the
           samples' bits, the colours */
        int width, height, crop[4], depth, depth_c, full_range, matrix;
    } out[HEVC_OUTQ], spare[HEVC_OUTQ];
    int n_out, n_spare;
    int64_t time;  /* the container's, of the picture being decoded */
    uint8_t *rbsp; /* a NAL unit's payload unescaped */
    size_t cap_rbsp;
    char why[160]; /* of the last refusal */
};

/* 0, or -1 with dec->why */
int hevc_fail(struct hevc_dec *d, const char *fmt, ...);

/* hevc_ps.c */
/* the up-right diagonal scan of a square of that side (6.5.3): x, y */
void hevc_diag_scan(int side, uint8_t (*xy)[2]);
int hevc_read_sps(struct hevc_dec *d, struct h264_br *b);
int hevc_read_pps(struct hevc_dec *d, struct h264_br *b);
/* a short-term set from the bits, the idx-th of the n the SPS has (idx ==
   n: a slice header's): 0, or -1 */
int hevc_read_rps(struct h264_br *b, struct hevc_sps *s, int idx,
                  struct hevc_rps *r);

/* hevc_slice.c */
/* a slice segment's header: 0 to decode its data, 1 to pass it over, -1 */
int hevc_slice_header(struct hevc_dec *d, struct h264_br *b, int nal_type,
                      int temporal_id);
int hevc_picture_end(struct hevc_dec *d);
const struct hevc_frame *hevc_out_first(const struct hevc_dec *d);
void hevc_out_taken(struct hevc_dec *d);
void hevc_flush(struct hevc_dec *d);
/* the pictures kept given out and let go, with what was allocated for
   their size */
void hevc_dpb_reset(struct hevc_dec *d);
void hevc_pictures_free(struct hevc_dec *d);

/* hevc_cabac.c */
void hevc_cabac_contexts(struct hevc_dec *d); /* 9.3.2.2 */
void hevc_cabac_start(struct hevc_dec *d);    /* 9.3.2.6 */
int hevc_bin(struct hevc_dec *d, int ctx);
int hevc_bypass(struct hevc_dec *d);
uint32_t hevc_bypass_bits(struct hevc_dec *d, int n);
int hevc_terminate(struct hevc_dec *d);

/* the contexts' places in hevc_cabac.state */
enum {
    CTX_SAO_MERGE = 0,
    CTX_SAO_TYPE = 1,
    CTX_SPLIT_CU = 2, /* 3 */
    CTX_BYPASS_FLAG = 5,
    CTX_SKIP = 6, /* 3 */
    CTX_PRED_MODE = 9,
    CTX_PART_MODE = 10, /* 4 */
    CTX_PREV_INTRA = 14,
    CTX_CHROMA_MODE = 15,
    CTX_ROOT_CBF = 16,
    CTX_MERGE_FLAG = 17,
    CTX_MERGE_IDX = 18,
    CTX_INTER_DIR = 19, /* 5 */
    CTX_REF_IDX = 24,   /* 2 */
    CTX_MVP = 26,
    CTX_SPLIT_TU = 27,   /* 3 */
    CTX_CBF_LUMA = 30,   /* 2 */
    CTX_CBF_CHROMA = 32, /* 4 */
    CTX_MVD0 = 36,
    CTX_MVD1 = 37,
    CTX_QP_DELTA = 38, /* 2 */
    CTX_TS_FLAG = 40,  /* 2: luma, chroma */
    CTX_LAST_X = 42,   /* 18 */
    CTX_LAST_Y = 60,   /* 18 */
    CTX_CSBF = 78,     /* 4 */
    CTX_SIG = 82,      /* 42 */
    CTX_GT1 = 124,     /* 24 */
    CTX_GT2 = 148      /* 6 */
};

/* hevc_ctu.c: the slice segment's data; 0, or -1 */
int hevc_slice_data(struct hevc_dec *d);
/* whether the block at (xn, yn) is decoded and of the slice and tile of
   the one at (x, y) (6.4.1) */
int hevc_avail(const struct hevc_dec *d, int x, int y, int xn, int yn);

static inline struct hevc_blk *hevc_blk_at(const struct hevc_dec *d, int x,
                                           int y)
{
    return &d->blk[(y >> 2) * d->active->min_w + (x >> 2)];
}

static inline struct hevc_mv *hevc_mv_at(const struct hevc_dec *d,
                                         const struct hevc_pic *p, int x, int y)
{
    return &p->mv[(y >> 2) * d->active->min_w + (x >> 2)];
}

/* hevc_residual.c: a transform block's coefficients read, scaled,
   transformed and added to the picture; c: the component, (x, y) in its
   samples; scan: 0 diagonal, 1 horizontal, 2 vertical; 0, or -1 */
int hevc_residual(struct hevc_dec *d, int x, int y, int log2, int c, int scan);
/* Qp'Cb or Qp'Cr (c: 1, 2) of a block whose QpY is qp (8.6.1) */
int hevc_chroma_qp(const struct hevc_dec *d, int qp, int c);

/* hevc_xform.c: the n x n coefficients in d->coeff (raster) to residual
   samples in d->resid; dst: the 4x4 sine transform; skip: transform skip;
   depth: the samples' bits */
void hevc_inverse(struct hevc_dec *d, int log2, int dst, int skip, int depth);

/* hevc_intra.c: the block of the component c at (x, y) in its samples
   predicted with the mode */
void hevc_intra_pred(struct hevc_dec *d, int x, int y, int log2, int c,
                     int mode);

/* hevc_mv.c: a prediction block's motion from its syntax. merge: the
   candidate's index, or -1 with dir (bit 0 list 0, bit 1 list 1), the
   reference indices, the differences and the predictor flags */
struct hevc_pu {
    int x, y, w, h, part; /* part: which of the unit's */
    int merge;
    int dir, ref[2], mvp[2];
    int mvd[2][2];
};
void hevc_motion(struct hevc_dec *d, const struct hevc_pu *pu,
                 struct hevc_mv *out);

/* hevc_mc.c: the block's samples predicted from m */
void hevc_inter_pred(struct hevc_dec *d, int x, int y, int w, int h,
                     const struct hevc_mv *m);

/* hevc_filter.c */
void hevc_deblock(struct hevc_dec *d);
void hevc_sao_picture(struct hevc_dec *d);

static inline int hevc_clip(int v, int lo, int hi)
{
    return v < lo ? lo : v > hi ? hi : v;
}

#endif
