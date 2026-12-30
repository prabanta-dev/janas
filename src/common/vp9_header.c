/* SPDX-License-Identifier: GPL-3.0-or-later
   Copyright (C) 2026 Maurizio Cammalleri */
/*
 * vp9_header.c - a VP9 frame's two headers and its probabilities (vp9.h):
 * the boolean decoder (9.2); the uncompressed header (6.2) - the frame's
 * type and size, its reference frames, the loop filter, the quantizers,
 * the segmentation, the tiles - with what it resets; the compressed
 * header (6.3), which adjusts the probabilities; the four frame contexts
 * they are kept in, and their adaptation to what a frame decoded (8.4).
 */
#include "vp9.h"

#include <stdarg.h>
#include <stdio.h>
#include <string.h>

#include "vp9_tables.h"

int vp9_fail(struct vp9_dec *d, const char *fmt, ...)
{
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(d->why, sizeof d->why, fmt, ap);
    va_end(ap);
    return -1;
}

/* ---- the boolean decoder (9.2) ---- */

int vp9_read_bool(struct vp9_dec *d, int p)
{
    uint32_t split = 1 + (((d->bool_range - 1) * (uint32_t)p) >> 8);
    int bit;
    if (d->bool_value < split) {
        d->bool_range = split;
        bit = 0;
    } else {
        d->bool_range -= split;
        d->bool_value -= split;
        bit = 1;
    }
    while (d->bool_range < 128) {
        uint32_t nb = 0;
        if (d->bool_max_bits > 0) {
            nb = br_bit(&d->br);
            d->bool_max_bits--;
        }
        d->bool_range <<= 1;
        d->bool_value = (d->bool_value << 1) + nb;
    }
    return bit;
}

int vp9_init_bool(struct vp9_dec *d, size_t sz)
{
    if (sz < 1 || sz > (d->br.bits - d->br.pos) / 8)
        return vp9_fail(d, "a VP9 frame cut short");
    d->bool_value = br_bits(&d->br, 8);
    d->bool_range = 255;
    d->bool_max_bits = 8 * (int64_t)sz - 8;
    if (vp9_read_bool(d, 128) != 0)
        return vp9_fail(d, "a broken VP9 frame (the marker bit)");
    return 0;
}

void vp9_exit_bool(struct vp9_dec *d)
{
    while (d->bool_max_bits > 0) {
        int n = d->bool_max_bits > 1 << 20 ? 1 << 20 : (int)d->bool_max_bits;
        br_skip(&d->br, n);
        d->bool_max_bits -= n;
    }
}

int vp9_read_literal(struct vp9_dec *d, int n)
{
    int x = 0;
    for (int i = 0; i < n; i++)
        x = 2 * x + vp9_read_bool(d, 128);
    return x;
}

int vp9_read_tree(struct vp9_dec *d, const int16_t *tree, const uint8_t *probs)
{
    int n = 0;
    do {
        n = tree[n + vp9_read_bool(d, probs[n >> 1])];
    } while (n > 0);
    return -n;
}

/* ---- the frame contexts ---- */

/* 10.5: the tables as the Specification lists them */
static void default_probs(struct vp9_probs *p)
{
#define COPY(dst, src)                                                         \
    do {                                                                       \
        const int16_t *s_ = (const int16_t *)(src);                            \
        uint8_t *d_ = (uint8_t *)(dst);                                        \
        for (size_t i_ = 0; i_ < sizeof(dst); i_++)                            \
            d_[i_] = (uint8_t)s_[i_];                                          \
    } while (0)
    COPY(p->tx, default_tx_probs);
    COPY(p->skip, default_skip_prob);
    COPY(p->coef, default_coef_probs);
    COPY(p->partition, default_partition_probs);
    COPY(p->y_mode, default_y_mode_probs);
    COPY(p->uv_mode, default_uv_mode_probs);
    COPY(p->is_inter, default_is_inter_prob);
    COPY(p->comp_mode, default_comp_mode_prob);
    COPY(p->comp_ref, default_comp_ref_prob);
    COPY(p->single_ref, default_single_ref_prob);
    COPY(p->inter_mode, default_inter_mode_probs);
    COPY(p->interp_filter, default_interp_filter_probs);
    COPY(p->mv_joint, default_mv_joint_probs);
    COPY(p->mv_sign, default_mv_sign_prob);
    COPY(p->mv_class, default_mv_class_probs);
    COPY(p->mv_class0_bit, default_mv_class0_bit_prob);
    COPY(p->mv_bits, default_mv_bits_prob);
    COPY(p->mv_class0_fr, default_mv_class0_fr_probs);
    COPY(p->mv_fr, default_mv_fr_probs);
    COPY(p->mv_class0_hp, default_mv_class0_hp_prob);
    COPY(p->mv_hp, default_mv_hp_prob);
#undef COPY
}

/* load_probs: everything but tx and skip; load_probs2: those two */
static void load_probs(struct vp9_dec *d, int ctx)
{
    struct vp9_probs keep = d->probs;
    d->probs = d->saved[ctx];
    memcpy(d->probs.tx, keep.tx, sizeof keep.tx);
    memcpy(d->probs.skip, keep.skip, sizeof keep.skip);
}

static void load_probs2(struct vp9_dec *d, int ctx)
{
    memcpy(d->probs.tx, d->saved[ctx].tx, sizeof d->probs.tx);
    memcpy(d->probs.skip, d->saved[ctx].skip, sizeof d->probs.skip);
}

/* 7.2: this frame is decoded without what frames before it left */
static void setup_past_independence(struct vp9_dec *d)
{
    memset(d->feature_data, 0, sizeof d->feature_data);
    memset(d->feature_enabled, 0, sizeof d->feature_enabled);
    d->segmentation_abs_or_delta_update = 0;
    if (d->prev_segment_ids)
        memset(d->prev_segment_ids, 0,
               (size_t)d->alloc_cols * (size_t)d->alloc_rows);
    d->loop_filter_delta_enabled = 1;
    d->loop_filter_ref_deltas[INTRA_FRAME] = 1;
    d->loop_filter_ref_deltas[LAST_FRAME] = 0;
    d->loop_filter_ref_deltas[GOLDEN_FRAME] = -1;
    d->loop_filter_ref_deltas[ALTREF_FRAME] = -1;
    d->loop_filter_mode_deltas[0] = d->loop_filter_mode_deltas[1] = 0;
    memset(d->ref_frame_sign_bias, 0, sizeof d->ref_frame_sign_bias);
    default_probs(&d->probs);
}

/* ---- the uncompressed header (6.2) ---- */

#define F(n) ((int)br_bits(&d->br, (n)))

/* s(n): n bits and a sign */
static int su(struct vp9_dec *d, int n)
{
    int v = F(n);
    return F(1) ? -v : v;
}

static int frame_sync_code(struct vp9_dec *d)
{
    if (F(8) != 0x49 || F(8) != 0x83 || F(8) != 0x42)
        return vp9_fail(d, "a broken VP9 frame (sync code)");
    return 0;
}

static int color_config(struct vp9_dec *d)
{
    d->bit_depth = d->profile >= 2 ? (F(1) ? 12 : 10) : 8;
    d->color_space = F(3);
    if (d->color_space != CS_RGB) {
        d->color_range = F(1);
        d->subsampling_x = d->subsampling_y = 1;
        if (d->profile == 1 || d->profile == 3) {
            d->subsampling_x = F(1);
            d->subsampling_y = F(1);
            F(1);
        }
    } else {
        d->color_range = 1;
        d->subsampling_x = d->subsampling_y = 0;
        if (d->profile == 1 || d->profile == 3)
            F(1);
    }
    if (!d->subsampling_x || !d->subsampling_y)
        return vp9_fail(d, "VP9 in %s is not decoded (only 4:2:0)",
                        d->color_space == CS_RGB ? "RGB"
                        : d->subsampling_x       ? "4:2:2"
                        : d->subsampling_y       ? "4:4:0"
                                                 : "4:4:4");
    return 0;
}

/* 7.2.6 */
static void compute_image_size(struct vp9_dec *d)
{
    d->mi_cols = (d->frame_width + 7) >> 3;
    d->mi_rows = (d->frame_height + 7) >> 3;
    d->sb64_cols = (d->mi_cols + 7) >> 3;
    d->sb64_rows = (d->mi_rows + 7) >> 3;
    int same = d->size_known && d->frame_width == d->last_width &&
               d->frame_height == d->last_height;
    d->use_prev_frame_mvs = same && d->last_show_frame &&
                            !d->error_resilient_mode && !d->frame_is_intra;
    /* a new size: the maps of the old one mean nothing (the caller
       allocates and clears them: size_known 2) */
    d->size_known = same ? 1 : 2;
    d->last_width = d->frame_width;
    d->last_height = d->frame_height;
    d->last_show_frame = d->show_frame;
}

static void frame_size(struct vp9_dec *d)
{
    d->frame_width = F(16) + 1;
    d->frame_height = F(16) + 1;
    compute_image_size(d);
}

static void render_size(struct vp9_dec *d)
{
    if (F(1))
        F(32);
}

static int frame_size_with_refs(struct vp9_dec *d)
{
    int found = 0;
    for (int i = 0; i < 3 && !found; i++) {
        found = F(1);
        if (found) {
            const struct vp9_buf *r = d->slot[d->ref_frame_idx[i]];
            if (!r)
                return vp9_fail(d, "a VP9 frame predicted from one that is "
                                   "not there");
            d->frame_width = r->width;
            d->frame_height = r->height;
        }
    }
    if (!found)
        frame_size(d);
    else
        compute_image_size(d);
    render_size(d);
    return 0;
}

static void loop_filter_params(struct vp9_dec *d)
{
    d->loop_filter_level = F(6);
    d->loop_filter_sharpness = F(3);
    d->loop_filter_delta_enabled = F(1);
    d->loop_filter_delta_update = 0;
    if (d->loop_filter_delta_enabled) {
        d->loop_filter_delta_update = F(1);
        if (d->loop_filter_delta_update) {
            for (int i = 0; i < 4; i++)
                if (F(1))
                    d->loop_filter_ref_deltas[i] = su(d, 6);
            for (int i = 0; i < 2; i++)
                if (F(1))
                    d->loop_filter_mode_deltas[i] = su(d, 6);
        }
    }
}

static int read_delta_q(struct vp9_dec *d)
{
    return F(1) ? su(d, 4) : 0;
}

static int read_prob(struct vp9_dec *d)
{
    return F(1) ? F(8) : 255;
}

static void segmentation_params(struct vp9_dec *d)
{
    d->segmentation_update_map = 0;
    d->segmentation_temporal_update = 0;
    d->segmentation_enabled = F(1);
    if (!d->segmentation_enabled)
        return;
    d->segmentation_update_map = F(1);
    if (d->segmentation_update_map) {
        for (int i = 0; i < 7; i++)
            d->segmentation_tree_probs[i] = (uint8_t)read_prob(d);
        d->segmentation_temporal_update = F(1);
        for (int i = 0; i < 3; i++)
            d->segmentation_pred_prob[i] =
                (uint8_t)(d->segmentation_temporal_update ? read_prob(d) : 255);
    }
    if (F(1)) { /* segmentation_update_data */
        d->segmentation_abs_or_delta_update = F(1);
        for (int i = 0; i < MAX_SEGMENTS; i++)
            for (int j = 0; j < SEG_LVL_MAX; j++) {
                int v = 0, on = F(1);
                d->feature_enabled[i][j] = (uint8_t)on;
                if (on) {
                    v = F(segmentation_feature_bits[j]);
                    if (segmentation_feature_signed[j] && F(1))
                        v = -v;
                }
                d->feature_data[i][j] = (int16_t)v;
            }
    }
}

static void tile_info(struct vp9_dec *d)
{
    int min_log2 = 0, max_log2 = 1;
    while ((MAX_TILE_WIDTH_B64 << min_log2) < d->sb64_cols)
        min_log2++;
    while ((d->sb64_cols >> max_log2) >= MIN_TILE_WIDTH_B64)
        max_log2++;
    max_log2--;
    d->tile_cols_log2 = min_log2;
    while (d->tile_cols_log2 < max_log2 && F(1))
        d->tile_cols_log2++;
    d->tile_rows_log2 = F(1);
    if (d->tile_rows_log2)
        d->tile_rows_log2 += F(1);
}

int vp9_uncompressed_header(struct vp9_dec *d)
{
    if (F(2) != 2)
        return vp9_fail(d, "not a VP9 frame");
    d->profile = F(1);
    d->profile += F(1) << 1;
    if (d->profile == 3)
        F(1);
    d->show_existing_frame = F(1);
    if (d->show_existing_frame) {
        d->frame_to_show_map_idx = F(3);
        d->header_size_in_bytes = 0;
        d->refresh_frame_flags = 0;
        d->loop_filter_level = 0;
        return 0;
    }
    d->last_frame_type = d->frame_type;
    d->frame_type = F(1);
    d->show_frame = F(1);
    d->error_resilient_mode = F(1);
    d->intra_only = 0;
    d->reset_frame_context = 0;
    if (d->frame_type == KEY_FRAME) {
        d->frame_is_intra = 1;
        if (frame_sync_code(d) != 0 || color_config(d) != 0)
            return -1;
        frame_size(d);
        render_size(d);
        d->refresh_frame_flags = 0xff;
    } else {
        d->intra_only = d->show_frame ? 0 : F(1);
        d->frame_is_intra = d->intra_only;
        d->reset_frame_context = d->error_resilient_mode ? 0 : F(2);
        if (d->intra_only) {
            if (frame_sync_code(d) != 0)
                return -1;
            if (d->profile > 0) {
                if (color_config(d) != 0)
                    return -1;
            } else {
                d->color_space = CS_BT_601;
                d->subsampling_x = d->subsampling_y = 1;
                d->bit_depth = 8;
            }
            d->refresh_frame_flags = F(8);
            frame_size(d);
            render_size(d);
        } else {
            d->refresh_frame_flags = F(8);
            for (int i = 0; i < 3; i++) {
                d->ref_frame_idx[i] = F(3);
                d->ref_frame_sign_bias[LAST_FRAME + i] = F(1);
            }
            if (frame_size_with_refs(d) != 0)
                return -1;
            d->allow_high_precision_mv = F(1);
            if (F(1))
                d->interpolation_filter = SWITCHABLE;
            else
                d->interpolation_filter = literal_to_type[F(2)];
        }
    }
    if (!d->error_resilient_mode) {
        d->refresh_frame_context = F(1);
        d->frame_parallel_decoding_mode = F(1);
    } else {
        d->refresh_frame_context = 0;
        d->frame_parallel_decoding_mode = 1;
    }
    d->frame_context_idx = F(2);
    if (d->frame_is_intra || d->error_resilient_mode) {
        setup_past_independence(d);
        if (d->frame_type == KEY_FRAME || d->error_resilient_mode ||
            d->reset_frame_context == 3)
            for (int i = 0; i < 4; i++)
                d->saved[i] = d->probs;
        else if (d->reset_frame_context == 2)
            d->saved[d->frame_context_idx] = d->probs;
        d->frame_context_idx = 0;
    }
    loop_filter_params(d);
    d->base_q_idx = F(8);
    d->delta_q_y_dc = read_delta_q(d);
    d->delta_q_uv_dc = read_delta_q(d);
    d->delta_q_uv_ac = read_delta_q(d);
    d->lossless = d->base_q_idx == 0 && d->delta_q_y_dc == 0 &&
                  d->delta_q_uv_dc == 0 && d->delta_q_uv_ac == 0;
    segmentation_params(d);
    tile_info(d);
    d->header_size_in_bytes = F(16);
    if (d->br.over)
        return vp9_fail(d, "a VP9 frame cut short (header)");
    /* trailing_bits( ) */
    while (d->br.pos & 7)
        br_skip(&d->br, 1);
    if (d->header_size_in_bytes) {
        load_probs(d, d->frame_context_idx);
        load_probs2(d, d->frame_context_idx);
        memset(&d->counts, 0, sizeof d->counts);
    }
    return 0;
}

/* ---- the compressed header (6.3) ---- */

static int inv_recenter_nonneg(int v, int m)
{
    if (v > 2 * m)
        return v;
    return v & 1 ? m - ((v + 1) >> 1) : m + (v >> 1);
}

static void diff_update_prob(struct vp9_dec *d, uint8_t *prob)
{
    if (!vp9_read_bool(d, 252))
        return;
    int delta;
    if (!vp9_read_literal(d, 1)) {
        delta = vp9_read_literal(d, 4);
    } else if (!vp9_read_literal(d, 1)) {
        delta = vp9_read_literal(d, 4) + 16;
    } else if (!vp9_read_literal(d, 1)) {
        delta = vp9_read_literal(d, 5) + 32;
    } else {
        int v = vp9_read_literal(d, 7);
        delta = v < 65 ? v + 64 : (v << 1) - 1 + vp9_read_literal(d, 1);
    }
    if (delta >= MAX_PROB)
        delta = MAX_PROB - 1; /* a broken stream: kept in the table */
    int v = inv_map_table[delta], m = *prob - 1;
    if ((m << 1) <= 255)
        m = 1 + inv_recenter_nonneg(v, m);
    else
        m = 255 - inv_recenter_nonneg(v, 255 - 1 - m);
    *prob = (uint8_t)m;
}

static void update_mv_prob(struct vp9_dec *d, uint8_t *prob)
{
    if (vp9_read_bool(d, 252))
        *prob = (uint8_t)((vp9_read_literal(d, 7) << 1) | 1);
}

/* 6.3.12, 6.3.18 */
static void frame_reference_mode(struct vp9_dec *d)
{
    const int *sb = d->ref_frame_sign_bias;
    int allowed = 0;
    for (int i = 1; i < REFS_PER_FRAME; i++)
        if (sb[i + 1] != sb[1])
            allowed = 1;
    d->reference_mode = SINGLE_REFERENCE;
    if (allowed && vp9_read_literal(d, 1))
        d->reference_mode =
            vp9_read_literal(d, 1) ? REFERENCE_MODE_SELECT : COMPOUND_REFERENCE;
    if (sb[LAST_FRAME] == sb[GOLDEN_FRAME]) {
        d->comp_fixed_ref = ALTREF_FRAME;
        d->comp_var_ref[0] = LAST_FRAME;
        d->comp_var_ref[1] = GOLDEN_FRAME;
    } else if (sb[LAST_FRAME] == sb[ALTREF_FRAME]) {
        d->comp_fixed_ref = GOLDEN_FRAME;
        d->comp_var_ref[0] = LAST_FRAME;
        d->comp_var_ref[1] = ALTREF_FRAME;
    } else {
        d->comp_fixed_ref = LAST_FRAME;
        d->comp_var_ref[0] = GOLDEN_FRAME;
        d->comp_var_ref[1] = ALTREF_FRAME;
    }
}

static void mv_probs(struct vp9_dec *d)
{
    struct vp9_probs *p = &d->probs;
    for (int j = 0; j < MV_JOINTS - 1; j++)
        update_mv_prob(d, &p->mv_joint[j]);
    for (int i = 0; i < 2; i++) {
        update_mv_prob(d, &p->mv_sign[i]);
        for (int j = 0; j < MV_CLASSES - 1; j++)
            update_mv_prob(d, &p->mv_class[i][j]);
        update_mv_prob(d, &p->mv_class0_bit[i]);
        for (int j = 0; j < MV_OFFSET_BITS; j++)
            update_mv_prob(d, &p->mv_bits[i][j]);
    }
    for (int i = 0; i < 2; i++) {
        for (int j = 0; j < CLASS0_SIZE; j++)
            for (int k = 0; k < MV_FR_SIZE - 1; k++)
                update_mv_prob(d, &p->mv_class0_fr[i][j][k]);
        for (int k = 0; k < MV_FR_SIZE - 1; k++)
            update_mv_prob(d, &p->mv_fr[i][k]);
    }
    if (d->allow_high_precision_mv)
        for (int i = 0; i < 2; i++) {
            update_mv_prob(d, &p->mv_class0_hp[i]);
            update_mv_prob(d, &p->mv_hp[i]);
        }
}

int vp9_compressed_header(struct vp9_dec *d)
{
    struct vp9_probs *p = &d->probs;
    /* read_tx_mode, tx_mode_probs */
    if (d->lossless) {
        d->tx_mode = ONLY_4X4;
    } else {
        d->tx_mode = vp9_read_literal(d, 2);
        if (d->tx_mode == ALLOW_32X32)
            d->tx_mode += vp9_read_literal(d, 1);
    }
    if (d->tx_mode == TX_MODE_SELECT)
        for (int t = TX_8X8; t <= TX_32X32; t++)
            for (int i = 0; i < TX_SIZE_CONTEXTS; i++)
                for (int j = 0; j < t; j++)
                    diff_update_prob(d, &p->tx[t][i][j]);
    /* read_coef_probs */
    int max_tx = tx_mode_to_biggest_tx_size[d->tx_mode];
    for (int t = TX_4X4; t <= max_tx; t++)
        if (vp9_read_literal(d, 1))
            for (int i = 0; i < 2; i++)
                for (int j = 0; j < 2; j++)
                    for (int k = 0; k < 6; k++)
                        for (int l = 0; l < (k == 0 ? 3 : 6); l++)
                            for (int m = 0; m < 3; m++)
                                diff_update_prob(d, &p->coef[t][i][j][k][l][m]);
    for (int i = 0; i < SKIP_CONTEXTS; i++)
        diff_update_prob(d, &p->skip[i]);
    if (d->frame_is_intra)
        return 0;
    for (int i = 0; i < INTER_MODE_CONTEXTS; i++)
        for (int j = 0; j < INTER_MODES - 1; j++)
            diff_update_prob(d, &p->inter_mode[i][j]);
    if (d->interpolation_filter == SWITCHABLE)
        for (int j = 0; j < INTERP_FILTER_CONTEXTS; j++)
            for (int i = 0; i < SWITCHABLE_FILTERS - 1; i++)
                diff_update_prob(d, &p->interp_filter[j][i]);
    for (int i = 0; i < IS_INTER_CONTEXTS; i++)
        diff_update_prob(d, &p->is_inter[i]);
    frame_reference_mode(d);
    if (d->reference_mode == REFERENCE_MODE_SELECT)
        for (int i = 0; i < COMP_MODE_CONTEXTS; i++)
            diff_update_prob(d, &p->comp_mode[i]);
    if (d->reference_mode != COMPOUND_REFERENCE)
        for (int i = 0; i < REF_CONTEXTS; i++) {
            diff_update_prob(d, &p->single_ref[i][0]);
            diff_update_prob(d, &p->single_ref[i][1]);
        }
    if (d->reference_mode != SINGLE_REFERENCE)
        for (int i = 0; i < REF_CONTEXTS; i++)
            diff_update_prob(d, &p->comp_ref[i]);
    for (int i = 0; i < BLOCK_SIZE_GROUPS; i++)
        for (int j = 0; j < INTRA_MODES - 1; j++)
            diff_update_prob(d, &p->y_mode[i][j]);
    for (int i = 0; i < PARTITION_CONTEXTS; i++)
        for (int j = 0; j < PARTITION_TYPES - 1; j++)
            diff_update_prob(d, &p->partition[i][j]);
    mv_probs(d);
    return 0;
}

/* ---- adaptation (8.4) ---- */

static uint8_t merge_prob(int pre, uint32_t ct0, uint32_t ct1, uint32_t sat,
                          uint32_t max_factor)
{
    uint32_t den = ct0 + ct1;
    int prob = den == 0
                   ? 128
                   : vp9_clip((int)((ct0 * 256 + (den >> 1)) / den), 1, 255);
    uint32_t count = den < sat ? den : sat;
    int factor = (int)(max_factor * count / sat);
    return (uint8_t)vp9_round2(pre * (256 - factor) + prob * factor, 8);
}

static uint32_t merge_probs(const int16_t *tree, int i, uint8_t *probs,
                            const uint32_t *counts, uint32_t sat,
                            uint32_t max_factor)
{
    int s = tree[i], r = tree[i + 1];
    uint32_t left = s <= 0
                        ? counts[-s]
                        : merge_probs(tree, s, probs, counts, sat, max_factor);
    uint32_t right = r <= 0
                         ? counts[-r]
                         : merge_probs(tree, r, probs, counts, sat, max_factor);
    probs[i >> 1] = merge_prob(probs[i >> 1], left, right, sat, max_factor);
    return left + right;
}

static void adapt_probs(const int16_t *tree, uint8_t *probs,
                        const uint32_t *counts)
{
    merge_probs(tree, 0, probs, counts, COUNT_SAT, MAX_UPDATE_FACTOR);
}

static uint8_t adapt_prob(uint8_t prob, const uint32_t *counts)
{
    return merge_prob(prob, counts[0], counts[1], COUNT_SAT, MAX_UPDATE_FACTOR);
}

/* 8.4.3 */
static void adapt_coef_probs(struct vp9_dec *d)
{
    uint32_t factor = d->frame_is_intra                 ? 112
                      : d->last_frame_type == KEY_FRAME ? 128
                                                        : 112;
    for (int t = 0; t < 4; t++)
        for (int i = 0; i < 2; i++)
            for (int j = 0; j < 2; j++)
                for (int k = 0; k < 6; k++)
                    for (int l = 0; l < (k == 0 ? 3 : 6); l++) {
                        uint8_t *p = d->probs.coef[t][i][j][k][l];
                        merge_probs(small_token_tree, 2, p,
                                    d->counts.token[t][i][j][k][l], 24, factor);
                        merge_probs(binary_tree, 0, p,
                                    d->counts.more_coefs[t][i][j][k][l], 24,
                                    factor);
                    }
}

/* 8.4.4 */
static void adapt_noncoef_probs(struct vp9_dec *d)
{
    struct vp9_probs *p = &d->probs;
    const struct vp9_counts *c = &d->counts;
    for (int i = 0; i < IS_INTER_CONTEXTS; i++)
        p->is_inter[i] = adapt_prob(p->is_inter[i], c->is_inter[i]);
    for (int i = 0; i < COMP_MODE_CONTEXTS; i++)
        p->comp_mode[i] = adapt_prob(p->comp_mode[i], c->comp_mode[i]);
    for (int i = 0; i < REF_CONTEXTS; i++)
        p->comp_ref[i] = adapt_prob(p->comp_ref[i], c->comp_ref[i]);
    for (int i = 0; i < REF_CONTEXTS; i++)
        for (int j = 0; j < 2; j++)
            p->single_ref[i][j] =
                adapt_prob(p->single_ref[i][j], c->single_ref[i][j]);
    for (int i = 0; i < INTER_MODE_CONTEXTS; i++)
        adapt_probs(inter_mode_tree, p->inter_mode[i], c->inter_mode[i]);
    for (int i = 0; i < BLOCK_SIZE_GROUPS; i++)
        adapt_probs(intra_mode_tree, p->y_mode[i], c->intra_mode[i]);
    for (int i = 0; i < INTRA_MODES; i++)
        adapt_probs(intra_mode_tree, p->uv_mode[i], c->uv_mode[i]);
    for (int i = 0; i < PARTITION_CONTEXTS; i++)
        adapt_probs(partition_tree, p->partition[i], c->partition[i]);
    for (int i = 0; i < SKIP_CONTEXTS; i++)
        p->skip[i] = adapt_prob(p->skip[i], c->skip[i]);
    if (d->interpolation_filter == SWITCHABLE)
        for (int i = 0; i < INTERP_FILTER_CONTEXTS; i++)
            adapt_probs(interp_filter_tree, p->interp_filter[i],
                        c->interp_filter[i]);
    if (d->tx_mode == TX_MODE_SELECT)
        for (int i = 0; i < TX_SIZE_CONTEXTS; i++) {
            adapt_probs(tx_size_8_tree, p->tx[TX_8X8][i],
                        c->tx_size[TX_8X8][i]);
            adapt_probs(tx_size_16_tree, p->tx[TX_16X16][i],
                        c->tx_size[TX_16X16][i]);
            adapt_probs(tx_size_32_tree, p->tx[TX_32X32][i],
                        c->tx_size[TX_32X32][i]);
        }
    adapt_probs(mv_joint_tree, p->mv_joint, c->mv_joint);
    for (int i = 0; i < 2; i++) {
        p->mv_sign[i] = adapt_prob(p->mv_sign[i], c->mv_sign[i]);
        adapt_probs(mv_class_tree, p->mv_class[i], c->mv_class[i]);
        p->mv_class0_bit[i] =
            adapt_prob(p->mv_class0_bit[i], c->mv_class0_bit[i]);
        for (int j = 0; j < MV_OFFSET_BITS; j++)
            p->mv_bits[i][j] = adapt_prob(p->mv_bits[i][j], c->mv_bits[i][j]);
        for (int j = 0; j < CLASS0_SIZE; j++)
            adapt_probs(mv_fr_tree, p->mv_class0_fr[i][j],
                        c->mv_class0_fr[i][j]);
        adapt_probs(mv_fr_tree, p->mv_fr[i], c->mv_fr[i]);
        if (d->allow_high_precision_mv) {
            p->mv_class0_hp[i] =
                adapt_prob(p->mv_class0_hp[i], c->mv_class0_hp[i]);
            p->mv_hp[i] = adapt_prob(p->mv_hp[i], c->mv_hp[i]);
        }
    }
}

void vp9_refresh_probs(struct vp9_dec *d)
{
    if (!d->error_resilient_mode && !d->frame_parallel_decoding_mode) {
        load_probs(d, d->frame_context_idx);
        adapt_coef_probs(d);
        if (!d->frame_is_intra) {
            load_probs2(d, d->frame_context_idx);
            adapt_noncoef_probs(d);
        }
    }
    if (d->refresh_frame_context)
        d->saved[d->frame_context_idx] = d->probs;
}
