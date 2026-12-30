/* SPDX-License-Identifier: GPL-3.0-or-later
   Copyright (C) 2026 Maurizio Cammalleri */
/*
 * vp9.h - the inside of Janas's VP9 decoder, written from the VP9
 * Bitstream & Decoding Process Specification (v0.6, 31 March 2016) and
 * kept close to it: its names for the syntax elements, its processes in
 * its order. Shared by:
 *   vp9_header.c  the boolean decoder, the uncompressed and compressed
 *                 headers, the probabilities kept, loaded and adapted;
 *   vp9_block.c   the tiles: partitions, blocks, their modes, motion
 *                 vector prediction, the coefficients' tokens;
 *   vp9_recon.c   intra and inter prediction, dequantization, the
 *                 inverse transforms;
 *   vp9_filter.c  the loop filter;
 *   video_vp9.c   the decoder as its callers see it (video.h): frames and
 *                 superframes, the reference frames, the output.
 * What it decodes: profiles 0 and 2 (4:2:0 at 8, 10 or 12 bits). The
 * other chroma formats (profiles 1 and 3) are refused by name. The
 * sections cited are the Specification's.
 */
#ifndef JANAS_COMMON_VP9_H
#define JANAS_COMMON_VP9_H

#include <stddef.h>
#include <stdint.h>

#include "h264_bits.h"

/* ---- the Specification's constants (section 3) and names ---- */

#define REFS_PER_FRAME 3
#define MV_FR_SIZE 4
#define MVREF_NEIGHBOURS 8
#define BLOCK_SIZE_GROUPS 4
#define BLOCK_SIZES 13
#define BLOCK_INVALID 14
#define PARTITION_CONTEXTS 16
#define MI_SIZE 8
#define MIN_TILE_WIDTH_B64 4
#define MAX_TILE_WIDTH_B64 64
#define MAX_MV_REF_CANDIDATES 2
#define NUM_REF_FRAMES 8
#define MAX_REF_FRAMES 4
#define IS_INTER_CONTEXTS 4
#define COMP_MODE_CONTEXTS 5
#define REF_CONTEXTS 5
#define MAX_SEGMENTS 8
#define SEG_LVL_ALT_Q 0
#define SEG_LVL_ALT_L 1
#define SEG_LVL_REF_FRAME 2
#define SEG_LVL_SKIP 3
#define SEG_LVL_MAX 4
#define BLOCK_TYPES 2
#define REF_TYPES 2
#define COEF_BANDS 6
#define PREV_COEF_CONTEXTS 6
#define UNCONSTRAINED_NODES 3
#define TX_SIZE_CONTEXTS 2
#define SWITCHABLE_FILTERS 3
#define INTERP_FILTER_CONTEXTS 4
#define SKIP_CONTEXTS 3
#define PARTITION_TYPES 4
#define TX_SIZES 4
#define TX_MODES 5
#define MB_MODE_COUNT 14
#define INTRA_MODES 10
#define INTER_MODES 4
#define INTER_MODE_CONTEXTS 7
#define MV_JOINTS 4
#define MV_CLASSES 11
#define CLASS0_SIZE 2
#define MV_OFFSET_BITS 10
#define MAX_PROB 255
#define MAX_MODE_LF_DELTAS 2
#define COMPANDED_MVREF_THRESH 8
#define MAX_LOOP_FILTER 63
#define REF_SCALE_SHIFT 14
#define SUBPEL_BITS 4
#define SUBPEL_SHIFTS 16
#define SUBPEL_MASK 15
#define MV_BORDER 128
#define INTERP_EXTEND 4
#define BORDERINPIXELS 160
#define MAX_UPDATE_FACTOR 128
#define COUNT_SAT 20

enum {
    BOTH_ZERO,
    ZERO_PLUS_PREDICTED,
    BOTH_PREDICTED,
    NEW_PLUS_NON_INTRA,
    BOTH_NEW,
    INTRA_PLUS_NON_INTRA,
    BOTH_INTRA,
    INVALID_CASE = 9
};
enum { DCT_DCT, ADST_DCT, DCT_ADST, ADST_ADST };
enum {
    BLOCK_4X4,
    BLOCK_4X8,
    BLOCK_8X4,
    BLOCK_8X8,
    BLOCK_8X16,
    BLOCK_16X8,
    BLOCK_16X16,
    BLOCK_16X32,
    BLOCK_32X16,
    BLOCK_32X32,
    BLOCK_32X64,
    BLOCK_64X32,
    BLOCK_64X64
};
enum { PARTITION_NONE, PARTITION_HORZ, PARTITION_VERT, PARTITION_SPLIT };
enum {
    DC_PRED,
    V_PRED,
    H_PRED,
    D45_PRED,
    D135_PRED,
    D117_PRED,
    D153_PRED,
    D207_PRED,
    D63_PRED,
    TM_PRED,
    NEARESTMV,
    NEARMV,
    ZEROMV,
    NEWMV
};
enum { TX_4X4, TX_8X8, TX_16X16, TX_32X32 };
enum { ONLY_4X4, ALLOW_8X8, ALLOW_16X16, ALLOW_32X32, TX_MODE_SELECT };
enum { EIGHTTAP, EIGHTTAP_SMOOTH, EIGHTTAP_SHARP, BILINEAR, SWITCHABLE };
enum { INTRA_FRAME, LAST_FRAME, GOLDEN_FRAME, ALTREF_FRAME };
enum { SINGLE_REFERENCE, COMPOUND_REFERENCE, REFERENCE_MODE_SELECT };
enum { MV_JOINT_ZERO, MV_JOINT_HNZVZ, MV_JOINT_HZVNZ, MV_JOINT_HNZVNZ };
enum {
    MV_CLASS_0,
    MV_CLASS_1,
    MV_CLASS_2,
    MV_CLASS_3,
    MV_CLASS_4,
    MV_CLASS_5,
    MV_CLASS_6,
    MV_CLASS_7,
    MV_CLASS_8,
    MV_CLASS_9,
    MV_CLASS_10
};
enum {
    ZERO_TOKEN,
    ONE_TOKEN,
    TWO_TOKEN,
    THREE_TOKEN,
    FOUR_TOKEN,
    DCT_VAL_CATEGORY1,
    DCT_VAL_CATEGORY2,
    DCT_VAL_CATEGORY3,
    DCT_VAL_CATEGORY4,
    DCT_VAL_CATEGORY5,
    DCT_VAL_CATEGORY6
};
enum { KEY_FRAME, NON_KEY_FRAME };
enum {
    CS_UNKNOWN,
    CS_BT_601,
    CS_BT_709,
    CS_SMPTE_170,
    CS_SMPTE_240,
    CS_BT_2020,
    CS_RESERVED,
    CS_RGB
};

#define VP9_MAX_SIDE 16384

/* ---- the probabilities a frame context holds (10.5), and the counts of
   what was decoded with them (8.3) ---- */

struct vp9_probs {
    uint8_t tx[TX_SIZES][TX_SIZE_CONTEXTS][TX_SIZES - 1];
    uint8_t skip[SKIP_CONTEXTS];
    uint8_t coef[TX_SIZES][BLOCK_TYPES][REF_TYPES][COEF_BANDS]
                [PREV_COEF_CONTEXTS][UNCONSTRAINED_NODES];
    uint8_t partition[PARTITION_CONTEXTS][PARTITION_TYPES - 1];
    uint8_t y_mode[BLOCK_SIZE_GROUPS][INTRA_MODES - 1];
    uint8_t uv_mode[INTRA_MODES][INTRA_MODES - 1];
    uint8_t is_inter[IS_INTER_CONTEXTS];
    uint8_t comp_mode[COMP_MODE_CONTEXTS];
    uint8_t comp_ref[REF_CONTEXTS];
    uint8_t single_ref[REF_CONTEXTS][2];
    uint8_t inter_mode[INTER_MODE_CONTEXTS][INTER_MODES - 1];
    uint8_t interp_filter[INTERP_FILTER_CONTEXTS][SWITCHABLE_FILTERS - 1];
    uint8_t mv_joint[MV_JOINTS - 1];
    uint8_t mv_sign[2];
    uint8_t mv_class[2][MV_CLASSES - 1];
    uint8_t mv_class0_bit[2];
    uint8_t mv_bits[2][MV_OFFSET_BITS];
    uint8_t mv_class0_fr[2][CLASS0_SIZE][MV_FR_SIZE - 1];
    uint8_t mv_fr[2][MV_FR_SIZE - 1];
    uint8_t mv_class0_hp[2];
    uint8_t mv_hp[2];
};

struct vp9_counts {
    uint32_t intra_mode[BLOCK_SIZE_GROUPS][INTRA_MODES];
    uint32_t uv_mode[INTRA_MODES][INTRA_MODES];
    uint32_t partition[PARTITION_CONTEXTS][PARTITION_TYPES];
    uint32_t interp_filter[INTERP_FILTER_CONTEXTS][SWITCHABLE_FILTERS];
    uint32_t inter_mode[INTER_MODE_CONTEXTS][INTER_MODES];
    uint32_t tx_size[TX_SIZES][TX_SIZE_CONTEXTS][TX_SIZES];
    uint32_t is_inter[IS_INTER_CONTEXTS][2];
    uint32_t comp_mode[COMP_MODE_CONTEXTS][2];
    uint32_t single_ref[REF_CONTEXTS][2][2];
    uint32_t comp_ref[REF_CONTEXTS][2];
    uint32_t skip[SKIP_CONTEXTS][2];
    uint32_t mv_joint[MV_JOINTS];
    uint32_t mv_sign[2][2];
    uint32_t mv_class[2][MV_CLASSES];
    uint32_t mv_class0_bit[2][CLASS0_SIZE];
    uint32_t mv_class0_fr[2][CLASS0_SIZE][MV_FR_SIZE];
    uint32_t mv_class0_hp[2][2];
    uint32_t mv_bits[2][MV_OFFSET_BITS][2];
    uint32_t mv_fr[2][MV_FR_SIZE];
    uint32_t mv_hp[2][2];
    uint32_t token[TX_SIZES][BLOCK_TYPES][REF_TYPES][COEF_BANDS]
                  [PREV_COEF_CONTEXTS][UNCONSTRAINED_NODES];
    uint32_t more_coefs[TX_SIZES][BLOCK_TYPES][REF_TYPES][COEF_BANDS]
                       [PREV_COEF_CONTEXTS][2];
};

/* a decoded frame, shared by the reference slots that hold it and by the
   output queue */
struct vp9_buf {
    uint16_t *plane[3];
    int stride[3];
    int width, height, depth, color_space, full_range;
    int refs;
    int64_t time;
};

/* what is kept of every 8x8 of the frame being decoded (6.4.4) */
struct vp9_mi {
    uint8_t skip, tx_size, mi_size, y_mode, segment_id, interp_filter;
    int8_t ref_frame[2];
    uint8_t sub_modes[4];
    int16_t sub_mvs[2][4][2]; /* [list][block]: row, column */
};

/* of the frame before: the reference frames and vectors (8.10) */
struct vp9_prev_mi {
    int8_t ref_frame[2];
    int16_t mv[2][2];
};

struct vp9_dec {
    /* the boolean decoder (9.2) and the bits */
    struct h264_br br;
    uint32_t bool_value, bool_range;
    int64_t bool_max_bits;
    /* the uncompressed header (6.2) */
    int profile, show_existing_frame, frame_to_show_map_idx;
    int frame_type, last_frame_type, show_frame, error_resilient_mode;
    int intra_only, frame_is_intra, reset_frame_context;
    int bit_depth, color_space, color_range, subsampling_x, subsampling_y;
    int refresh_frame_flags;
    int ref_frame_idx[3], ref_frame_sign_bias[4];
    int frame_width, frame_height, mi_cols, mi_rows, sb64_cols, sb64_rows;
    int size_known, last_width, last_height, last_show_frame;
    int use_prev_frame_mvs;
    int allow_high_precision_mv, interpolation_filter;
    int refresh_frame_context, frame_parallel_decoding_mode;
    int frame_context_idx;
    int loop_filter_level, loop_filter_sharpness;
    int loop_filter_delta_enabled, loop_filter_delta_update;
    int loop_filter_ref_deltas[4], loop_filter_mode_deltas[2];
    int base_q_idx, delta_q_y_dc, delta_q_uv_dc, delta_q_uv_ac, lossless;
    int segmentation_enabled, segmentation_update_map;
    int segmentation_temporal_update, segmentation_abs_or_delta_update;
    uint8_t segmentation_tree_probs[7], segmentation_pred_prob[3];
    uint8_t feature_enabled[MAX_SEGMENTS][SEG_LVL_MAX];
    int16_t feature_data[MAX_SEGMENTS][SEG_LVL_MAX];
    int tile_cols_log2, tile_rows_log2;
    int header_size_in_bytes;
    /* the compressed header (6.3) */
    int tx_mode, reference_mode;
    int comp_fixed_ref, comp_var_ref[2];
    struct vp9_probs probs, saved[4];
    struct vp9_counts counts;
    /* the frames: the one being decoded, the reference slots */
    struct vp9_buf *cur, *slot[NUM_REF_FRAMES];
    /* per 8x8: this frame's, the one before's; the segmentation maps */
    struct vp9_mi *mi;
    struct vp9_prev_mi *prev_mi;
    uint8_t *prev_segment_ids;
    int alloc_cols, alloc_rows;
    /* the contexts above and to the left (7.4.1, 7.4.2) */
    uint8_t *above_nonzero[3], *left_nonzero[3];
    uint8_t *above_partition, *left_partition;
    uint8_t *above_seg_pred, *left_seg_pred;
    /* the tile and the block being decoded (6.4) */
    int mi_row_start, mi_row_end, mi_col_start, mi_col_end;
    int mi_row, mi_col, mi_size, avail_u, avail_l;
    int segment_id, skip, is_inter, tx_size, y_mode, uv_mode, interp_filter;
    int ref_frame[2];
    uint8_t sub_modes[4];
    int16_t block_mvs[2][4][2], mv[2][2];
    int16_t nearest_mv[2][2], near_mv[2][2], best_mv[2][2];
    int16_t ref_list_mv[2][2];
    int mode_context[4];
    int left_ref_frame[2], above_ref_frame[2];
    int left_intra, above_intra, left_single, above_single;
    int eob_total, tx_type;
    int eob; /* tokens read of the block: its coefficients are before it */
    int32_t tokens[32 * 32];
    uint8_t token_cache[32 * 32];
    int bad_ref; /* a block predicted from a frame of a size too different */
    /* the loop filter's levels (8.8.1) */
    uint8_t lvl_lookup[MAX_SEGMENTS][MAX_REF_FRAMES][MAX_MODE_LF_DELTAS];
    /* pictures given out, in order */
    struct vp9_buf *out[8];
    int n_out;
    int64_t time;
    char why[160];
};

/* 0, or -1 with dec->why */
int vp9_fail(struct vp9_dec *d, const char *fmt, ...);

/* vp9_header.c */
/* the boolean decoder over the next sz bytes: 0, or -1 */
int vp9_init_bool(struct vp9_dec *d, size_t sz);
int vp9_read_bool(struct vp9_dec *d, int p);
int vp9_read_literal(struct vp9_dec *d, int n);
void vp9_exit_bool(struct vp9_dec *d);
/* a tree's value read with the probabilities at probs (9.3.3) */
int vp9_read_tree(struct vp9_dec *d, const int16_t *tree, const uint8_t *probs);
/* the uncompressed header, and what it does to the contexts: 0, or -1 */
int vp9_uncompressed_header(struct vp9_dec *d);
int vp9_compressed_header(struct vp9_dec *d);
void vp9_refresh_probs(struct vp9_dec *d); /* 6.1.2, 8.4 */

/* vp9_block.c: the frame's tiles, from sz bytes: 0, or -1 */
int vp9_decode_tiles(struct vp9_dec *d, size_t sz);
static inline struct vp9_mi *vp9_mi_at(const struct vp9_dec *d, int row,
                                       int col)
{
    return &d->mi[(size_t)row * (size_t)d->alloc_cols + col];
}
int vp9_seg_feature_active(const struct vp9_dec *d, int feature);
int vp9_get_plane_block_size(const struct vp9_dec *d, int subsize, int plane);
int vp9_uv_tx_size(const struct vp9_dec *d, int mi_size, int tx_size);

/* vp9_recon.c */
void vp9_predict_intra(struct vp9_dec *d, int plane, int x, int y,
                       int have_left, int have_above, int not_on_right,
                       int tx_sz, int block_idx);
void vp9_predict_inter(struct vp9_dec *d, int plane, int x, int y, int w, int h,
                       int block_idx);
void vp9_reconstruct(struct vp9_dec *d, int plane, int x, int y, int tx_sz);

/* vp9_filter.c */
void vp9_loop_filter(struct vp9_dec *d);

static inline int vp9_clip(int v, int lo, int hi)
{
    return v < lo ? lo : v > hi ? hi : v;
}

static inline int vp9_round2(int64_t x, int n)
{
    return n ? (int)((x + ((int64_t)1 << (n - 1))) >> n) : (int)x;
}

#endif
