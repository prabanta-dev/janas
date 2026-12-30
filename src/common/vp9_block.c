/* SPDX-License-Identifier: GPL-3.0-or-later
   Copyright (C) 2026 Maurizio Cammalleri */
/*
 * vp9_block.c - a VP9 frame's tiles (6.4, vp9.h): superblocks of 64x64
 * split by a tree of partitions into blocks; a block's mode info - its
 * segment, whether it is skipped, its transform size, intra modes or
 * reference frames and motion vectors, those predicted from the blocks
 * around and from the frame before (6.5) - and its residual, whose
 * coefficients come as tokens (6.4.24). Each syntax element's tree and
 * probability are 9.3.1 and 9.3.2's, and what was decoded is counted for
 * the adaptation (9.3.4).
 */
#include "vp9.h"

#include <string.h>

#include "vp9_tables.h"

#define NONE (-1)

int vp9_seg_feature_active(const struct vp9_dec *d, int feature)
{
    return d->segmentation_enabled &&
           d->feature_enabled[d->segment_id][feature];
}

int vp9_get_plane_block_size(const struct vp9_dec *d, int subsize, int plane)
{
    int subx = plane > 0 ? d->subsampling_x : 0;
    int suby = plane > 0 ? d->subsampling_y : 0;
    return ss_size_lookup[subsize][subx][suby];
}

int vp9_uv_tx_size(const struct vp9_dec *d, int mi_size, int tx_size)
{
    if (mi_size < BLOCK_8X8)
        return TX_4X4;
    int uv = max_txsize_lookup[vp9_get_plane_block_size(d, mi_size, 1)];
    return tx_size < uv ? tx_size : uv;
}

/* a tree read with probabilities the Specification keeps as a table */
static int read_tree16(struct vp9_dec *d, const int16_t *tree,
                       const int16_t *probs, int n)
{
    uint8_t p[16];
    for (int i = 0; i < n; i++)
        p[i] = (uint8_t)probs[i];
    return vp9_read_tree(d, tree, p);
}

/* ---- motion vector prediction (6.5) ---- */

struct mvref {
    int16_t cand_mv[2][2];
    int cand_frame[2];
    int count;
};

static int is_inside(const struct vp9_dec *d, int r, int c)
{
    return r >= 0 && r < d->mi_rows && c >= d->mi_col_start &&
           c < d->mi_col_end;
}

static int clamp_mv_row(const struct vp9_dec *d, int mvec, int border)
{
    int bh = num_8x8_blocks_high_lookup[d->mi_size];
    int to_top = -((d->mi_row * MI_SIZE) * 8);
    int to_bottom = ((d->mi_rows - bh - d->mi_row) * MI_SIZE) * 8;
    return vp9_clip(mvec, to_top - border, to_bottom + border);
}

static int clamp_mv_col(const struct vp9_dec *d, int mvec, int border)
{
    int bw = num_8x8_blocks_wide_lookup[d->mi_size];
    int to_left = -((d->mi_col * MI_SIZE) * 8);
    int to_right = ((d->mi_cols - bw - d->mi_col) * MI_SIZE) * 8;
    return vp9_clip(mvec, to_left - border, to_right + border);
}

static void add_mv_ref_list(struct vp9_dec *d, struct mvref *m, int list)
{
    if (m->count >= 2)
        return;
    if (m->count > 0 && m->cand_mv[list][0] == d->ref_list_mv[0][0] &&
        m->cand_mv[list][1] == d->ref_list_mv[0][1])
        return;
    d->ref_list_mv[m->count][0] = m->cand_mv[list][0];
    d->ref_list_mv[m->count][1] = m->cand_mv[list][1];
    m->count++;
}

static void get_block_mv(const struct vp9_dec *d, struct mvref *m, int r, int c,
                         int list, int use_prev)
{
    if (use_prev) {
        const struct vp9_prev_mi *p =
            &d->prev_mi[(size_t)r * (size_t)d->alloc_cols + c];
        m->cand_mv[list][0] = p->mv[list][0];
        m->cand_mv[list][1] = p->mv[list][1];
        m->cand_frame[list] = p->ref_frame[list];
    } else {
        const struct vp9_mi *p = vp9_mi_at(d, r, c);
        m->cand_mv[list][0] = p->sub_mvs[list][3][0];
        m->cand_mv[list][1] = p->sub_mvs[list][3][1];
        m->cand_frame[list] = p->ref_frame[list];
    }
}

static void if_same_ref_frame_add_mv(struct vp9_dec *d, struct mvref *m, int r,
                                     int c, int ref_frame, int use_prev)
{
    for (int j = 0; j < 2; j++) {
        get_block_mv(d, m, r, c, j, use_prev);
        if (m->cand_frame[j] == ref_frame) {
            add_mv_ref_list(d, m, j);
            return;
        }
    }
}

static void scale_mv(const struct vp9_dec *d, struct mvref *m, int list,
                     int ref_frame)
{
    if (d->ref_frame_sign_bias[m->cand_frame[list]] !=
        d->ref_frame_sign_bias[ref_frame]) {
        m->cand_mv[list][0] = (int16_t)-m->cand_mv[list][0];
        m->cand_mv[list][1] = (int16_t)-m->cand_mv[list][1];
    }
}

static void if_diff_ref_frame_add_mv(struct vp9_dec *d, struct mvref *m, int r,
                                     int c, int ref_frame, int use_prev)
{
    for (int j = 0; j < 2; j++)
        get_block_mv(d, m, r, c, j, use_prev);
    int same = m->cand_mv[0][0] == m->cand_mv[1][0] &&
               m->cand_mv[0][1] == m->cand_mv[1][1];
    if (m->cand_frame[0] > INTRA_FRAME && m->cand_frame[0] != ref_frame) {
        scale_mv(d, m, 0, ref_frame);
        add_mv_ref_list(d, m, 0);
    }
    if (m->cand_frame[1] > INTRA_FRAME && m->cand_frame[1] != ref_frame &&
        !same) {
        scale_mv(d, m, 1, ref_frame);
        add_mv_ref_list(d, m, 1);
    }
}

/* 6.5.1; block: -1, or which 4x4 of a block under 8x8 */
static void find_mv_refs(struct vp9_dec *d, int ref_frame, int block)
{
    struct mvref m = {.count = 0};
    int different = 0, counter = 0;
    memset(d->ref_list_mv, 0, sizeof d->ref_list_mv);
    const int16_t(*search)[2] = mv_ref_blocks[d->mi_size];
    for (int i = 0; i < 2; i++) {
        int r = d->mi_row + search[i][0], c = d->mi_col + search[i][1];
        if (!is_inside(d, r, c))
            continue;
        const struct vp9_mi *cand = vp9_mi_at(d, r, c);
        different = 1;
        counter += mode_2_counter[cand->y_mode];
        for (int j = 0; j < 2; j++)
            if (cand->ref_frame[j] == ref_frame) {
                /* get_sub_block_mv */
                int idx =
                    block >= 0
                        ? idx_n_column_to_subblock[block][search[i][1] == 0]
                        : 3;
                m.cand_mv[j][0] = cand->sub_mvs[j][idx][0];
                m.cand_mv[j][1] = cand->sub_mvs[j][idx][1];
                add_mv_ref_list(d, &m, j);
                break;
            }
    }
    for (int i = 2; i < MVREF_NEIGHBOURS; i++) {
        int r = d->mi_row + search[i][0], c = d->mi_col + search[i][1];
        if (is_inside(d, r, c)) {
            different = 1;
            if_same_ref_frame_add_mv(d, &m, r, c, ref_frame, 0);
        }
    }
    if (d->use_prev_frame_mvs)
        if_same_ref_frame_add_mv(d, &m, d->mi_row, d->mi_col, ref_frame, 1);
    if (different)
        for (int i = 0; i < MVREF_NEIGHBOURS; i++) {
            int r = d->mi_row + search[i][0], c = d->mi_col + search[i][1];
            if (is_inside(d, r, c))
                if_diff_ref_frame_add_mv(d, &m, r, c, ref_frame, 0);
        }
    if (d->use_prev_frame_mvs)
        if_diff_ref_frame_add_mv(d, &m, d->mi_row, d->mi_col, ref_frame, 1);
    d->mode_context[ref_frame] = counter_to_context[counter];
    for (int i = 0; i < MAX_MV_REF_CANDIDATES; i++) {
        d->ref_list_mv[i][0] =
            (int16_t)clamp_mv_row(d, d->ref_list_mv[i][0], MV_BORDER);
        d->ref_list_mv[i][1] =
            (int16_t)clamp_mv_col(d, d->ref_list_mv[i][1], MV_BORDER);
    }
}

static int use_mv_hp(const int16_t *mv)
{
    int r = mv[0] < 0 ? -mv[0] : mv[0], c = mv[1] < 0 ? -mv[1] : mv[1];
    return (r >> 3) < COMPANDED_MVREF_THRESH &&
           (c >> 3) < COMPANDED_MVREF_THRESH;
}

static void find_best_ref_mvs(struct vp9_dec *d, int list)
{
    for (int i = 0; i < MAX_MV_REF_CANDIDATES; i++) {
        int dr = d->ref_list_mv[i][0], dc = d->ref_list_mv[i][1];
        if (!d->allow_high_precision_mv || !use_mv_hp(d->ref_list_mv[i])) {
            if (dr & 1)
                dr += dr > 0 ? -1 : 1;
            if (dc & 1)
                dc += dc > 0 ? -1 : 1;
        }
        d->ref_list_mv[i][0] =
            (int16_t)clamp_mv_row(d, dr, (BORDERINPIXELS - INTERP_EXTEND) << 3);
        d->ref_list_mv[i][1] =
            (int16_t)clamp_mv_col(d, dc, (BORDERINPIXELS - INTERP_EXTEND) << 3);
    }
    memcpy(d->nearest_mv[list], d->ref_list_mv[0], sizeof d->nearest_mv[0]);
    memcpy(d->near_mv[list], d->ref_list_mv[1], sizeof d->near_mv[0]);
    memcpy(d->best_mv[list], d->ref_list_mv[0], sizeof d->best_mv[0]);
}

static int mv_differs(const int16_t *a, const int16_t *b)
{
    return a[0] != b[0] || a[1] != b[1];
}

static void append_sub8x8_mvs(struct vp9_dec *d, int block, int list)
{
    int16_t sub[2][2];
    int dst = 0;
    find_mv_refs(d, d->ref_frame[list], block);
    if (block == 0) {
        for (int i = 0; i < 2; i++)
            memcpy(sub[dst++], d->ref_list_mv[i], sizeof sub[0]);
    } else if (block <= 2) {
        memcpy(sub[dst++], d->block_mvs[list][0], sizeof sub[0]);
    } else {
        memcpy(sub[dst++], d->block_mvs[list][2], sizeof sub[0]);
        for (int idx = 1; idx >= 0 && dst < 2; idx--)
            if (mv_differs(d->block_mvs[list][idx], sub[0]))
                memcpy(sub[dst++], d->block_mvs[list][idx], sizeof sub[0]);
    }
    for (int n = 0; n < 2 && dst < 2; n++)
        if (mv_differs(d->ref_list_mv[n], sub[0]))
            memcpy(sub[dst++], d->ref_list_mv[n], sizeof sub[0]);
    if (dst < 2)
        memset(sub[dst++], 0, sizeof sub[0]);
    memcpy(d->nearest_mv[list], sub[0], sizeof sub[0]);
    memcpy(d->near_mv[list], sub[1], sizeof sub[0]);
}

/* ---- motion vectors read (6.4.19, 6.4.20) ---- */

static int read_mv_component(struct vp9_dec *d, int comp, int use_hp)
{
    struct vp9_probs *p = &d->probs;
    struct vp9_counts *c = &d->counts;
    int sign = vp9_read_bool(d, p->mv_sign[comp]), mag, fr, hp = 1;
    c->mv_sign[comp][sign]++;
    int cls = vp9_read_tree(d, mv_class_tree, p->mv_class[comp]);
    c->mv_class[comp][cls]++;
    if (cls == MV_CLASS_0) {
        int bit = vp9_read_bool(d, p->mv_class0_bit[comp]);
        c->mv_class0_bit[comp][bit]++;
        fr = vp9_read_tree(d, mv_fr_tree, p->mv_class0_fr[comp][bit]);
        c->mv_class0_fr[comp][bit][fr]++;
        if (use_hp)
            hp = vp9_read_bool(d, p->mv_class0_hp[comp]);
        c->mv_class0_hp[comp][hp]++;
        mag = ((bit << 3) | (fr << 1) | hp) + 1;
    } else {
        int v = 0;
        for (int i = 0; i < cls; i++) {
            int bit = vp9_read_bool(d, p->mv_bits[comp][i]);
            c->mv_bits[comp][i][bit]++;
            v |= bit << i;
        }
        mag = CLASS0_SIZE << (cls + 2);
        fr = vp9_read_tree(d, mv_fr_tree, p->mv_fr[comp]);
        c->mv_fr[comp][fr]++;
        if (use_hp)
            hp = vp9_read_bool(d, p->mv_hp[comp]);
        c->mv_hp[comp][hp]++;
        mag += ((v << 3) | (fr << 1) | hp) + 1;
    }
    return sign ? -mag : mag;
}

static void read_mv(struct vp9_dec *d, int ref)
{
    int use_hp = d->allow_high_precision_mv && use_mv_hp(d->best_mv[ref]);
    int diff[2] = {0, 0};
    int joint = vp9_read_tree(d, mv_joint_tree, d->probs.mv_joint);
    d->counts.mv_joint[joint]++;
    if (joint == MV_JOINT_HZVNZ || joint == MV_JOINT_HNZVNZ)
        diff[0] = read_mv_component(d, 0, use_hp);
    if (joint == MV_JOINT_HNZVZ || joint == MV_JOINT_HNZVNZ)
        diff[1] = read_mv_component(d, 1, use_hp);
    d->mv[ref][0] = (int16_t)(d->best_mv[ref][0] + diff[0]);
    d->mv[ref][1] = (int16_t)(d->best_mv[ref][1] + diff[1]);
}

static void assign_mv(struct vp9_dec *d, int is_compound)
{
    d->mv[1][0] = d->mv[1][1] = 0;
    for (int i = 0; i < 1 + is_compound; i++) {
        if (d->y_mode == NEWMV)
            read_mv(d, i);
        else if (d->y_mode == NEARESTMV)
            memcpy(d->mv[i], d->nearest_mv[i], sizeof d->mv[0]);
        else if (d->y_mode == NEARMV)
            memcpy(d->mv[i], d->near_mv[i], sizeof d->mv[0]);
        else
            d->mv[i][0] = d->mv[i][1] = 0;
    }
}

/* ---- mode info (6.4.5 to 6.4.18) ---- */

static void read_skip(struct vp9_dec *d)
{
    if (vp9_seg_feature_active(d, SEG_LVL_SKIP)) {
        d->skip = 1;
        return;
    }
    int ctx = 0;
    if (d->avail_u)
        ctx += vp9_mi_at(d, d->mi_row - 1, d->mi_col)->skip;
    if (d->avail_l)
        ctx += vp9_mi_at(d, d->mi_row, d->mi_col - 1)->skip;
    d->skip = vp9_read_bool(d, d->probs.skip[ctx]);
    d->counts.skip[ctx][d->skip]++;
}

static void read_tx_size(struct vp9_dec *d, int allow_select)
{
    int max_tx = max_txsize_lookup[d->mi_size];
    if (!(allow_select && d->tx_mode == TX_MODE_SELECT &&
          d->mi_size >= BLOCK_8X8)) {
        int big = tx_mode_to_biggest_tx_size[d->tx_mode];
        d->tx_size = max_tx < big ? max_tx : big;
        return;
    }
    int above = max_tx, left = max_tx;
    if (d->avail_u && !vp9_mi_at(d, d->mi_row - 1, d->mi_col)->skip)
        above = vp9_mi_at(d, d->mi_row - 1, d->mi_col)->tx_size;
    if (d->avail_l && !vp9_mi_at(d, d->mi_row, d->mi_col - 1)->skip)
        left = vp9_mi_at(d, d->mi_row, d->mi_col - 1)->tx_size;
    if (!d->avail_l)
        left = above;
    if (!d->avail_u)
        above = left;
    int ctx = (above + left) > max_tx;
    const int16_t *tree = max_tx == TX_32X32   ? tx_size_32_tree
                          : max_tx == TX_16X16 ? tx_size_16_tree
                                               : tx_size_8_tree;
    d->tx_size = vp9_read_tree(d, tree, d->probs.tx[max_tx][ctx]);
    d->counts.tx_size[max_tx][ctx][d->tx_size]++;
}

static int read_segment_id(struct vp9_dec *d)
{
    return vp9_read_tree(d, segment_tree, d->segmentation_tree_probs);
}

/* 6.4.14 */
static int get_segment_id(const struct vp9_dec *d)
{
    int bw = num_8x8_blocks_wide_lookup[d->mi_size];
    int bh = num_8x8_blocks_high_lookup[d->mi_size];
    int xmis = d->mi_cols - d->mi_col < bw ? d->mi_cols - d->mi_col : bw;
    int ymis = d->mi_rows - d->mi_row < bh ? d->mi_rows - d->mi_row : bh;
    int seg = 7;
    for (int y = 0; y < ymis; y++)
        for (int x = 0; x < xmis; x++) {
            int v = d->prev_segment_ids[(size_t)(d->mi_row + y) *
                                            (size_t)d->alloc_cols +
                                        d->mi_col + x];
            seg = v < seg ? v : seg;
        }
    return seg;
}

static void inter_segment_id(struct vp9_dec *d)
{
    d->segment_id = 0;
    if (!d->segmentation_enabled)
        return;
    int predicted = get_segment_id(d);
    if (!d->segmentation_update_map) {
        d->segment_id = predicted;
        return;
    }
    if (!d->segmentation_temporal_update) {
        d->segment_id = read_segment_id(d);
        return;
    }
    int ctx = d->left_seg_pred[d->mi_row] + d->above_seg_pred[d->mi_col];
    int pred = vp9_read_bool(d, d->segmentation_pred_prob[ctx]);
    d->segment_id = pred ? predicted : read_segment_id(d);
    for (int i = 0; i < num_8x8_blocks_wide_lookup[d->mi_size]; i++)
        d->above_seg_pred[d->mi_col + i] = (uint8_t)pred;
    for (int i = 0; i < num_8x8_blocks_high_lookup[d->mi_size]; i++)
        d->left_seg_pred[d->mi_row + i] = (uint8_t)pred;
}

/* an intra block of a frame that is all intra (6.4.6) */
static void intra_frame_mode_info(struct vp9_dec *d)
{
    d->segment_id = d->segmentation_enabled && d->segmentation_update_map
                        ? read_segment_id(d)
                        : 0;
    read_skip(d);
    read_tx_size(d, 1);
    d->ref_frame[0] = INTRA_FRAME;
    d->ref_frame[1] = NONE;
    d->is_inter = 0;
    const struct vp9_mi *up =
        d->avail_u ? vp9_mi_at(d, d->mi_row - 1, d->mi_col) : NULL;
    const struct vp9_mi *lf =
        d->avail_l ? vp9_mi_at(d, d->mi_row, d->mi_col - 1) : NULL;
    if (d->mi_size >= BLOCK_8X8) {
        int above = up ? up->sub_modes[2] : DC_PRED;
        int left = lf ? lf->sub_modes[1] : DC_PRED;
        d->y_mode = read_tree16(d, intra_mode_tree,
                                kf_y_mode_probs[above][left], INTRA_MODES - 1);
        memset(d->sub_modes, d->y_mode, 4);
    } else {
        int nw = num_4x4_blocks_wide_lookup[d->mi_size];
        int nh = num_4x4_blocks_high_lookup[d->mi_size], mode = DC_PRED;
        for (int idy = 0; idy < 2; idy += nh)
            for (int idx = 0; idx < 2; idx += nw) {
                int above = idy  ? d->sub_modes[idx]
                            : up ? up->sub_modes[2 + idx]
                                 : DC_PRED;
                int left = idx  ? d->sub_modes[idy * 2]
                           : lf ? lf->sub_modes[1 + idy * 2]
                                : DC_PRED;
                mode =
                    read_tree16(d, intra_mode_tree,
                                kf_y_mode_probs[above][left], INTRA_MODES - 1);
                for (int y2 = 0; y2 < nh; y2++)
                    for (int x2 = 0; x2 < nw; x2++)
                        d->sub_modes[(idy + y2) * 2 + idx + x2] = (uint8_t)mode;
            }
        d->y_mode = mode;
    }
    d->uv_mode = read_tree16(d, intra_mode_tree, kf_uv_mode_probs[d->y_mode],
                             INTRA_MODES - 1);
}

/* an intra block of an inter frame (6.4.15) */
static void intra_block_mode_info(struct vp9_dec *d)
{
    struct vp9_probs *p = &d->probs;
    d->ref_frame[0] = INTRA_FRAME;
    d->ref_frame[1] = NONE;
    if (d->mi_size >= BLOCK_8X8) {
        int ctx = size_group_lookup[d->mi_size];
        d->y_mode = vp9_read_tree(d, intra_mode_tree, p->y_mode[ctx]);
        d->counts.intra_mode[ctx][d->y_mode]++;
        memset(d->sub_modes, d->y_mode, 4);
    } else {
        int nw = num_4x4_blocks_wide_lookup[d->mi_size];
        int nh = num_4x4_blocks_high_lookup[d->mi_size], mode = DC_PRED;
        for (int idy = 0; idy < 2; idy += nh)
            for (int idx = 0; idx < 2; idx += nw) {
                mode = vp9_read_tree(d, intra_mode_tree, p->y_mode[0]);
                d->counts.intra_mode[0][mode]++;
                for (int y2 = 0; y2 < nh; y2++)
                    for (int x2 = 0; x2 < nw; x2++)
                        d->sub_modes[(idy + y2) * 2 + idx + x2] = (uint8_t)mode;
            }
        d->y_mode = mode;
    }
    d->uv_mode = vp9_read_tree(d, intra_mode_tree, p->uv_mode[d->y_mode]);
    d->counts.uv_mode[d->y_mode][d->uv_mode]++;
}

/* the contexts of the reference frames' syntax (9.3.2), with the
   Specification's names */
#define AvailU (d->avail_u)
#define AvailL (d->avail_l)
#define AboveIntra (d->above_intra)
#define LeftIntra (d->left_intra)
#define AboveSingle (d->above_single)
#define LeftSingle (d->left_single)
#define AboveRefFrame (d->above_ref_frame)
#define LeftRefFrame (d->left_ref_frame)
#define CompFixedRef (d->comp_fixed_ref)
#define CompVarRef (d->comp_var_ref)

static int comp_mode_ctx(const struct vp9_dec *d)
{
    int ctx;
    if (AvailU && AvailL) {
        if (AboveSingle && LeftSingle)
            ctx = (AboveRefFrame[0] == CompFixedRef) ^
                  (LeftRefFrame[0] == CompFixedRef);
        else if (AboveSingle)
            ctx = 2 + (AboveRefFrame[0] == CompFixedRef || AboveIntra);
        else if (LeftSingle)
            ctx = 2 + (LeftRefFrame[0] == CompFixedRef || LeftIntra);
        else
            ctx = 4;
    } else if (AvailU) {
        ctx = AboveSingle ? AboveRefFrame[0] == CompFixedRef : 3;
    } else if (AvailL) {
        ctx = LeftSingle ? LeftRefFrame[0] == CompFixedRef : 3;
    } else {
        ctx = 1;
    }
    return ctx;
}

static int comp_ref_ctx(const struct vp9_dec *d)
{
    int FixRefIdx = d->ref_frame_sign_bias[CompFixedRef];
    int VarRefIdx = !FixRefIdx, ctx;
    if (AvailU && AvailL) {
        if (AboveIntra && LeftIntra) {
            ctx = 2;
        } else if (LeftIntra) {
            if (AboveSingle)
                ctx = 1 + 2 * (AboveRefFrame[0] != CompVarRef[1]);
            else
                ctx = 1 + 2 * (AboveRefFrame[VarRefIdx] != CompVarRef[1]);
        } else if (AboveIntra) {
            if (LeftSingle)
                ctx = 1 + 2 * (LeftRefFrame[0] != CompVarRef[1]);
            else
                ctx = 1 + 2 * (LeftRefFrame[VarRefIdx] != CompVarRef[1]);
        } else {
            int vrfa =
                AboveSingle ? AboveRefFrame[0] : AboveRefFrame[VarRefIdx];
            int vrfl = LeftSingle ? LeftRefFrame[0] : LeftRefFrame[VarRefIdx];
            if (vrfa == vrfl && CompVarRef[1] == vrfa) {
                ctx = 0;
            } else if (LeftSingle && AboveSingle) {
                if ((vrfa == CompFixedRef && vrfl == CompVarRef[0]) ||
                    (vrfl == CompFixedRef && vrfa == CompVarRef[0]))
                    ctx = 4;
                else if (vrfa == vrfl)
                    ctx = 3;
                else
                    ctx = 1;
            } else if (LeftSingle || AboveSingle) {
                int vrfc = LeftSingle ? vrfa : vrfl;
                int rfs = AboveSingle ? vrfa : vrfl;
                if (vrfc == CompVarRef[1] && rfs != CompVarRef[1])
                    ctx = 1;
                else if (rfs == CompVarRef[1] && vrfc != CompVarRef[1])
                    ctx = 2;
                else
                    ctx = 4;
            } else if (vrfa == vrfl) {
                ctx = 4;
            } else {
                ctx = 2;
            }
        }
    } else if (AvailU) {
        if (AboveIntra)
            ctx = 2;
        else if (AboveSingle)
            ctx = 3 * (AboveRefFrame[0] != CompVarRef[1]);
        else
            ctx = 4 * (AboveRefFrame[VarRefIdx] != CompVarRef[1]);
    } else if (AvailL) {
        if (LeftIntra)
            ctx = 2;
        else if (LeftSingle)
            ctx = 3 * (LeftRefFrame[0] != CompVarRef[1]);
        else
            ctx = 4 * (LeftRefFrame[VarRefIdx] != CompVarRef[1]);
    } else {
        ctx = 2;
    }
    return ctx;
}

static int single_ref_p1_ctx(const struct vp9_dec *d)
{
    int ctx;
    if (AvailU && AvailL) {
        if (AboveIntra && LeftIntra) {
            ctx = 2;
        } else if (LeftIntra) {
            if (AboveSingle)
                ctx = 4 * (AboveRefFrame[0] == LAST_FRAME);
            else
                ctx = 1 + (AboveRefFrame[0] == LAST_FRAME ||
                           AboveRefFrame[1] == LAST_FRAME);
        } else if (AboveIntra) {
            if (LeftSingle)
                ctx = 4 * (LeftRefFrame[0] == LAST_FRAME);
            else
                ctx = 1 + (LeftRefFrame[0] == LAST_FRAME ||
                           LeftRefFrame[1] == LAST_FRAME);
        } else {
            if (AboveSingle && LeftSingle) {
                ctx = 2 * (AboveRefFrame[0] == LAST_FRAME) +
                      2 * (LeftRefFrame[0] == LAST_FRAME);
            } else if (!AboveSingle && !LeftSingle) {
                ctx = 1 + (AboveRefFrame[0] == LAST_FRAME ||
                           AboveRefFrame[1] == LAST_FRAME ||
                           LeftRefFrame[0] == LAST_FRAME ||
                           LeftRefFrame[1] == LAST_FRAME);
            } else {
                int rfs = AboveSingle ? AboveRefFrame[0] : LeftRefFrame[0];
                int crf1 = AboveSingle ? LeftRefFrame[0] : AboveRefFrame[0];
                int crf2 = AboveSingle ? LeftRefFrame[1] : AboveRefFrame[1];
                if (rfs == LAST_FRAME)
                    ctx = 3 + (crf1 == LAST_FRAME || crf2 == LAST_FRAME);
                else
                    ctx = crf1 == LAST_FRAME || crf2 == LAST_FRAME;
            }
        }
    } else if (AvailU) {
        if (AboveIntra)
            ctx = 2;
        else if (AboveSingle)
            ctx = 4 * (AboveRefFrame[0] == LAST_FRAME);
        else
            ctx = 1 + (AboveRefFrame[0] == LAST_FRAME ||
                       AboveRefFrame[1] == LAST_FRAME);
    } else if (AvailL) {
        if (LeftIntra)
            ctx = 2;
        else if (LeftSingle)
            ctx = 4 * (LeftRefFrame[0] == LAST_FRAME);
        else
            ctx = 1 + (LeftRefFrame[0] == LAST_FRAME ||
                       LeftRefFrame[1] == LAST_FRAME);
    } else {
        ctx = 2;
    }
    return ctx;
}

static int single_ref_p2_ctx(const struct vp9_dec *d)
{
    int ctx;
    if (AvailU && AvailL) {
        if (AboveIntra && LeftIntra) {
            ctx = 2;
        } else if (LeftIntra) {
            if (AboveSingle) {
                if (AboveRefFrame[0] == LAST_FRAME)
                    ctx = 3;
                else
                    ctx = 4 * (AboveRefFrame[0] == GOLDEN_FRAME);
            } else {
                ctx = 1 + 2 * (AboveRefFrame[0] == GOLDEN_FRAME ||
                               AboveRefFrame[1] == GOLDEN_FRAME);
            }
        } else if (AboveIntra) {
            if (LeftSingle) {
                if (LeftRefFrame[0] == LAST_FRAME)
                    ctx = 3;
                else
                    ctx = 4 * (LeftRefFrame[0] == GOLDEN_FRAME);
            } else {
                ctx = 1 + 2 * (LeftRefFrame[0] == GOLDEN_FRAME ||
                               LeftRefFrame[1] == GOLDEN_FRAME);
            }
        } else {
            if (AboveSingle && LeftSingle) {
                if (AboveRefFrame[0] == LAST_FRAME &&
                    LeftRefFrame[0] == LAST_FRAME) {
                    ctx = 3;
                } else if (AboveRefFrame[0] == LAST_FRAME) {
                    ctx = 4 * (LeftRefFrame[0] == GOLDEN_FRAME);
                } else if (LeftRefFrame[0] == LAST_FRAME) {
                    ctx = 4 * (AboveRefFrame[0] == GOLDEN_FRAME);
                } else {
                    ctx = 2 * (AboveRefFrame[0] == GOLDEN_FRAME) +
                          2 * (LeftRefFrame[0] == GOLDEN_FRAME);
                }
            } else if (!AboveSingle && !LeftSingle) {
                if (AboveRefFrame[0] == LeftRefFrame[0] &&
                    AboveRefFrame[1] == LeftRefFrame[1])
                    ctx = 3 * (AboveRefFrame[0] == GOLDEN_FRAME ||
                               AboveRefFrame[1] == GOLDEN_FRAME);
                else
                    ctx = 2;
            } else {
                int rfs = AboveSingle ? AboveRefFrame[0] : LeftRefFrame[0];
                int crf1 = AboveSingle ? LeftRefFrame[0] : AboveRefFrame[0];
                int crf2 = AboveSingle ? LeftRefFrame[1] : AboveRefFrame[1];
                if (rfs == GOLDEN_FRAME)
                    ctx = 3 + (crf1 == GOLDEN_FRAME || crf2 == GOLDEN_FRAME);
                else if (rfs == ALTREF_FRAME)
                    ctx = crf1 == GOLDEN_FRAME || crf2 == GOLDEN_FRAME;
                else
                    ctx =
                        1 + 2 * (crf1 == GOLDEN_FRAME || crf2 == GOLDEN_FRAME);
            }
        }
    } else if (AvailU) {
        if (AboveIntra || (AboveRefFrame[0] == LAST_FRAME && AboveSingle))
            ctx = 2;
        else if (AboveSingle)
            ctx = 4 * (AboveRefFrame[0] == GOLDEN_FRAME);
        else
            ctx = 3 * (AboveRefFrame[0] == GOLDEN_FRAME ||
                       AboveRefFrame[1] == GOLDEN_FRAME);
    } else if (AvailL) {
        if (LeftIntra || (LeftRefFrame[0] == LAST_FRAME && LeftSingle))
            ctx = 2;
        else if (LeftSingle)
            ctx = 4 * (LeftRefFrame[0] == GOLDEN_FRAME);
        else
            ctx = 3 * (LeftRefFrame[0] == GOLDEN_FRAME ||
                       LeftRefFrame[1] == GOLDEN_FRAME);
    } else {
        ctx = 2;
    }
    return ctx;
}

static void read_ref_frames(struct vp9_dec *d)
{
    struct vp9_probs *p = &d->probs;
    if (vp9_seg_feature_active(d, SEG_LVL_REF_FRAME)) {
        d->ref_frame[0] = d->feature_data[d->segment_id][SEG_LVL_REF_FRAME];
        d->ref_frame[1] = NONE;
        return;
    }
    int comp_mode = d->reference_mode;
    if (d->reference_mode == REFERENCE_MODE_SELECT) {
        int ctx = comp_mode_ctx(d);
        comp_mode = vp9_read_bool(d, p->comp_mode[ctx]);
        d->counts.comp_mode[ctx][comp_mode]++;
    }
    if (comp_mode == COMPOUND_REFERENCE) {
        int idx = d->ref_frame_sign_bias[d->comp_fixed_ref];
        int ctx = comp_ref_ctx(d);
        int comp_ref = vp9_read_bool(d, p->comp_ref[ctx]);
        d->counts.comp_ref[ctx][comp_ref]++;
        d->ref_frame[idx] = d->comp_fixed_ref;
        d->ref_frame[!idx] = d->comp_var_ref[comp_ref];
        return;
    }
    int ctx = single_ref_p1_ctx(d);
    int p1 = vp9_read_bool(d, p->single_ref[ctx][0]);
    d->counts.single_ref[ctx][0][p1]++;
    d->ref_frame[0] = LAST_FRAME;
    if (p1) {
        ctx = single_ref_p2_ctx(d);
        int p2 = vp9_read_bool(d, p->single_ref[ctx][1]);
        d->counts.single_ref[ctx][1][p2]++;
        d->ref_frame[0] = p2 ? ALTREF_FRAME : GOLDEN_FRAME;
    }
    d->ref_frame[1] = NONE;
}

static int read_inter_mode(struct vp9_dec *d)
{
    int ctx = d->mode_context[d->ref_frame[0]];
    int m = vp9_read_tree(d, inter_mode_tree, d->probs.inter_mode[ctx]);
    d->counts.inter_mode[ctx][m]++;
    return NEARESTMV + m;
}

static void inter_block_mode_info(struct vp9_dec *d)
{
    read_ref_frames(d);
    for (int j = 0; j < 2; j++)
        if (d->ref_frame[j] > INTRA_FRAME) {
            find_mv_refs(d, d->ref_frame[j], -1);
            find_best_ref_mvs(d, j);
        }
    int is_compound = d->ref_frame[1] > INTRA_FRAME;
    if (vp9_seg_feature_active(d, SEG_LVL_SKIP))
        d->y_mode = ZEROMV;
    else if (d->mi_size >= BLOCK_8X8)
        d->y_mode = read_inter_mode(d);
    d->interp_filter = d->interpolation_filter;
    if (d->interpolation_filter == SWITCHABLE) {
        int left = AvailL && LeftRefFrame[0] > INTRA_FRAME
                       ? vp9_mi_at(d, d->mi_row, d->mi_col - 1)->interp_filter
                       : 3;
        int above = AvailU && AboveRefFrame[0] > INTRA_FRAME
                        ? vp9_mi_at(d, d->mi_row - 1, d->mi_col)->interp_filter
                        : 3;
        int ctx = left == above             ? left
                  : left == 3 && above != 3 ? above
                  : left != 3 && above == 3 ? left
                                            : 3;
        d->interp_filter =
            vp9_read_tree(d, interp_filter_tree, d->probs.interp_filter[ctx]);
        d->counts.interp_filter[ctx][d->interp_filter]++;
    }
    if (d->mi_size < BLOCK_8X8) {
        int nw = num_4x4_blocks_wide_lookup[d->mi_size];
        int nh = num_4x4_blocks_high_lookup[d->mi_size];
        for (int idy = 0; idy < 2; idy += nh)
            for (int idx = 0; idx < 2; idx += nw) {
                d->y_mode = read_inter_mode(d);
                if (d->y_mode == NEARESTMV || d->y_mode == NEARMV)
                    for (int j = 0; j < 1 + is_compound; j++)
                        append_sub8x8_mvs(d, idy * 2 + idx, j);
                assign_mv(d, is_compound);
                for (int y2 = 0; y2 < nh; y2++)
                    for (int x2 = 0; x2 < nw; x2++) {
                        int block = (idy + y2) * 2 + idx + x2;
                        for (int l = 0; l < 1 + is_compound; l++)
                            memcpy(d->block_mvs[l][block], d->mv[l],
                                   sizeof d->mv[0]);
                    }
            }
    } else {
        assign_mv(d, is_compound);
        for (int l = 0; l < 1 + is_compound; l++)
            for (int block = 0; block < 4; block++)
                memcpy(d->block_mvs[l][block], d->mv[l], sizeof d->mv[0]);
    }
}

static void inter_frame_mode_info(struct vp9_dec *d)
{
    const struct vp9_mi *up =
        d->avail_u ? vp9_mi_at(d, d->mi_row - 1, d->mi_col) : NULL;
    const struct vp9_mi *lf =
        d->avail_l ? vp9_mi_at(d, d->mi_row, d->mi_col - 1) : NULL;
    LeftRefFrame[0] = lf ? lf->ref_frame[0] : INTRA_FRAME;
    AboveRefFrame[0] = up ? up->ref_frame[0] : INTRA_FRAME;
    LeftRefFrame[1] = lf ? lf->ref_frame[1] : NONE;
    AboveRefFrame[1] = up ? up->ref_frame[1] : NONE;
    d->left_intra = LeftRefFrame[0] <= INTRA_FRAME;
    d->above_intra = AboveRefFrame[0] <= INTRA_FRAME;
    d->left_single = LeftRefFrame[1] <= INTRA_FRAME;
    d->above_single = AboveRefFrame[1] <= INTRA_FRAME;
    inter_segment_id(d);
    read_skip(d);
    if (vp9_seg_feature_active(d, SEG_LVL_REF_FRAME)) {
        d->is_inter =
            d->feature_data[d->segment_id][SEG_LVL_REF_FRAME] != INTRA_FRAME;
    } else {
        int ctx = 0;
        if (AvailU && AvailL)
            ctx = (LeftIntra && AboveIntra) ? 3 : LeftIntra || AboveIntra;
        else if (AvailU || AvailL)
            ctx = 2 * (AvailU ? AboveIntra : LeftIntra);
        d->is_inter = vp9_read_bool(d, d->probs.is_inter[ctx]);
        d->counts.is_inter[ctx][d->is_inter]++;
    }
    read_tx_size(d, !d->skip || !d->is_inter);
    if (d->is_inter)
        inter_block_mode_info(d);
    else
        intra_block_mode_info(d);
}

/* ---- the residual (6.4.21 to 6.4.26) ---- */

static int read_coef(struct vp9_dec *d, int token)
{
    int cat = extra_bits[token][0], n_extra = extra_bits[token][1];
    int coef = extra_bits[token][2];
    if (token == DCT_VAL_CATEGORY6)
        for (int e = 0; e < d->bit_depth - 8; e++)
            coef += vp9_read_bool(d, 255) << (5 + d->bit_depth - e);
    for (int e = 0; e < n_extra; e++)
        coef += vp9_read_bool(d, cat_probs[cat][e]) << (n_extra - 1 - e);
    return coef;
}

static const int16_t *get_scan(struct vp9_dec *d, int plane, int tx_sz,
                               int block_idx)
{
    if (plane > 0 || tx_sz == TX_32X32)
        d->tx_type = DCT_DCT;
    else if (tx_sz == TX_4X4)
        d->tx_type =
            d->lossless || d->is_inter
                ? DCT_DCT
                : mode2txfm_map[d->mi_size < BLOCK_8X8 ? d->sub_modes[block_idx]
                                                       : d->y_mode];
    else
        d->tx_type = mode2txfm_map[d->y_mode];
    static const int16_t *const scans[3][3] = {
        {default_scan_4x4, row_scan_4x4, col_scan_4x4},
        {default_scan_8x8, row_scan_8x8, col_scan_8x8},
        {default_scan_16x16, row_scan_16x16, col_scan_16x16}};
    if (tx_sz == TX_32X32)
        return default_scan_32x32;
    return scans[tx_sz][d->tx_type == ADST_DCT   ? 1
                        : d->tx_type == DCT_ADST ? 2
                                                 : 0];
}

static int pareto(int node, int prob)
{
    if (node < 2)
        return prob;
    int x = (prob - 1) / 2;
    if (prob & 1)
        return pareto_table[x][node - 2];
    return (pareto_table[x][node - 2] + pareto_table[x + 1][node - 2]) >> 1;
}

/* the context of a block's first token: whether the blocks above and to
   the left had coefficients (9.3.2, more_coefs) */
static int first_ctx(const struct vp9_dec *d, int plane, int start_x,
                     int start_y, int tx_sz)
{
    int sx = plane > 0 ? d->subsampling_x : 0;
    int sy = plane > 0 ? d->subsampling_y : 0;
    int max_x = (2 * d->mi_cols) >> sx, max_y = (2 * d->mi_rows) >> sy;
    int x4 = start_x >> 2, y4 = start_y >> 2, above = 0, left = 0;
    for (int i = 0; i < 1 << tx_sz; i++) {
        if (x4 + i < max_x)
            above |= d->above_nonzero[plane][x4 + i];
        if (y4 + i < max_y)
            left |= d->left_nonzero[plane][y4 + i];
    }
    return above + left;
}

static int tokens(struct vp9_dec *d, int plane, int start_x, int start_y,
                  int tx_sz, int block_idx)
{
    int seg_eob = 16 << (tx_sz << 1), n = 4 << tx_sz, check_eob = 1, c;
    const int16_t *scan = get_scan(d, plane, tx_sz, block_idx);
    uint8_t(*probs)[PREV_COEF_CONTEXTS][UNCONSTRAINED_NODES] =
        d->probs.coef[tx_sz][plane > 0][d->is_inter];
    uint32_t(*ct)[PREV_COEF_CONTEXTS][UNCONSTRAINED_NODES] =
        d->counts.token[tx_sz][plane > 0][d->is_inter];
    uint32_t(*cm)[PREV_COEF_CONTEXTS][2] =
        d->counts.more_coefs[tx_sz][plane > 0][d->is_inter];
    memset(d->tokens, 0, (size_t)seg_eob * sizeof d->tokens[0]);
    for (c = 0; c < seg_eob; c++) {
        int pos = scan[c], ctx;
        int band = tx_sz == TX_4X4 ? coefband_4x4[c] : coefband_8x8plus[c];
        if (c == 0) {
            ctx = first_ctx(d, plane, start_x, start_y, tx_sz);
        } else {
            int i = pos / n, j = pos % n, a = (i - 1) * n + j;
            int a2 = i * n + j - 1, nb0, nb1;
            if (i > 0 && j > 0) {
                nb0 = d->tx_type == ADST_DCT ? a2 : a;
                nb1 = d->tx_type == DCT_ADST ? a : a2;
            } else {
                nb0 = nb1 = i > 0 ? a : a2;
            }
            ctx = (1 + d->token_cache[nb0] + d->token_cache[nb1]) >> 1;
        }
        const uint8_t *p = probs[band][ctx];
        if (check_eob) {
            int more = vp9_read_bool(d, p[0]);
            cm[band][ctx][more]++;
            if (!more)
                break;
        }
        int t = 0;
        do {
            int node = t >> 1;
            t = token_tree[t + vp9_read_bool(d, node == 0 ? p[1]
                                                : node == 1
                                                    ? p[2]
                                                    : pareto(node, p[2]))];
        } while (t > 0);
        t = -t;
        ct[band][ctx][t < 2 ? t : 2]++;
        d->token_cache[pos] = (uint8_t)energy_class[t];
        if (t == ZERO_TOKEN) {
            check_eob = 0;
        } else {
            int coef = read_coef(d, t);
            d->tokens[pos] = vp9_read_bool(d, 128) ? -coef : coef;
            check_eob = 1;
        }
    }
    d->eob_total += c > 0;
    d->eob = c;
    return c > 0;
}

static void residual(struct vp9_dec *d)
{
    int bsize = d->mi_size < BLOCK_8X8 ? BLOCK_8X8 : d->mi_size;
    for (int plane = 0; plane < 3; plane++) {
        int tx_sz =
            plane > 0 ? vp9_uv_tx_size(d, d->mi_size, d->tx_size) : d->tx_size;
        int step = 1 << tx_sz;
        int plane_sz = vp9_get_plane_block_size(d, bsize, plane);
        int nw = num_4x4_blocks_wide_lookup[plane_sz];
        int nh = num_4x4_blocks_high_lookup[plane_sz];
        int sub_x = plane > 0 ? d->subsampling_x : 0;
        int sub_y = plane > 0 ? d->subsampling_y : 0;
        int base_x = (d->mi_col * 8) >> sub_x,
            base_y = (d->mi_row * 8) >> sub_y;
        if (d->is_inter) {
            if (d->mi_size < BLOCK_8X8) {
                for (int y = 0; y < nh; y++)
                    for (int x = 0; x < nw; x++)
                        vp9_predict_inter(d, plane, base_x + 4 * x,
                                          base_y + 4 * y, 4, 4, y * nw + x);
            } else {
                vp9_predict_inter(d, plane, base_x, base_y, nw * 4, nh * 4, 0);
            }
        }
        int max_x = (d->mi_cols * 8) >> sub_x,
            max_y = (d->mi_rows * 8) >> sub_y;
        int block_idx = 0;
        for (int y = 0; y < nh; y += step)
            for (int x = 0; x < nw; x += step) {
                int start_x = base_x + 4 * x, start_y = base_y + 4 * y;
                int nonzero = 0;
                if (start_x < max_x && start_y < max_y) {
                    if (!d->is_inter)
                        vp9_predict_intra(d, plane, start_x, start_y,
                                          d->avail_l || x > 0,
                                          d->avail_u || y > 0, x + step < nw,
                                          tx_sz, block_idx);
                    if (!d->skip) {
                        nonzero = tokens(d, plane, start_x, start_y, tx_sz,
                                         block_idx);
                        vp9_reconstruct(d, plane, start_x, start_y, tx_sz);
                    }
                }
                for (int i = 0; i < step; i++) {
                    d->above_nonzero[plane][(start_x >> 2) + i] =
                        (uint8_t)nonzero;
                    d->left_nonzero[plane][(start_y >> 2) + i] =
                        (uint8_t)nonzero;
                }
                block_idx++;
            }
    }
}

/* ---- blocks, partitions, tiles (6.4 to 6.4.4) ---- */

static void decode_block(struct vp9_dec *d, int r, int c, int subsize)
{
    d->mi_row = r;
    d->mi_col = c;
    d->mi_size = subsize;
    d->avail_u = r > 0;
    d->avail_l = c > d->mi_col_start;
    memset(d->block_mvs, 0, sizeof d->block_mvs);
    memset(d->sub_modes, DC_PRED, sizeof d->sub_modes);
    d->interp_filter = 0;
    if (d->frame_is_intra)
        intra_frame_mode_info(d);
    else
        inter_frame_mode_info(d);
    d->eob_total = 0;
    residual(d);
    if (d->is_inter && subsize >= BLOCK_8X8 && d->eob_total == 0)
        d->skip = 1;
    struct vp9_mi m = {
        .skip = (uint8_t)d->skip,
        .tx_size = (uint8_t)d->tx_size,
        .mi_size = (uint8_t)subsize,
        .y_mode = (uint8_t)d->y_mode,
        .segment_id = (uint8_t)d->segment_id,
        .interp_filter = (uint8_t)d->interp_filter,
        .ref_frame = {(int8_t)d->ref_frame[0], (int8_t)d->ref_frame[1]}};
    memcpy(m.sub_modes, d->sub_modes, 4);
    if (d->is_inter)
        memcpy(m.sub_mvs, d->block_mvs, sizeof m.sub_mvs);
    for (int y = 0; y < num_8x8_blocks_high_lookup[subsize]; y++)
        for (int x = 0; x < num_8x8_blocks_wide_lookup[subsize]; x++)
            if (r + y < d->alloc_rows && c + x < d->alloc_cols)
                *vp9_mi_at(d, r + y, c + x) = m;
}

static void decode_partition(struct vp9_dec *d, int r, int c, int bsize)
{
    if (r >= d->mi_rows || c >= d->mi_cols)
        return;
    int num8x8 = num_8x8_blocks_wide_lookup[bsize], half = num8x8 >> 1;
    int has_rows = r + half < d->mi_rows, has_cols = c + half < d->mi_cols;
    /* the probabilities' context: how far the blocks above and to the
       left were split */
    int above = 0, left = 0, bsl = mi_width_log2_lookup[bsize];
    int boffset = mi_width_log2_lookup[BLOCK_64X64] - bsl;
    for (int i = 0; i < num8x8; i++) {
        above |= d->above_partition[c + i];
        left |= d->left_partition[r + i];
    }
    above = (above & (1 << boffset)) > 0;
    left = (left & (1 << boffset)) > 0;
    int ctx = bsl * 4 + left * 2 + above, partition;
    uint8_t p[3];
    for (int i = 0; i < 3; i++)
        p[i] = d->frame_is_intra ? (uint8_t)kf_partition_probs[ctx][i]
                                 : d->probs.partition[ctx][i];
    if (has_rows && has_cols)
        partition = vp9_read_tree(d, partition_tree, p);
    else if (has_cols)
        partition = vp9_read_bool(d, p[1]) ? PARTITION_SPLIT : PARTITION_HORZ;
    else if (has_rows)
        partition = vp9_read_bool(d, p[2]) ? PARTITION_SPLIT : PARTITION_VERT;
    else
        partition = PARTITION_SPLIT;
    d->counts.partition[ctx][partition]++;
    int subsize = subsize_lookup[partition][bsize];
    if (subsize == BLOCK_INVALID) /* a broken stream: no such split */
        subsize = bsize, partition = PARTITION_NONE;
    if (subsize < BLOCK_8X8 || partition == PARTITION_NONE) {
        decode_block(d, r, c, subsize);
    } else if (partition == PARTITION_HORZ) {
        decode_block(d, r, c, subsize);
        if (has_rows)
            decode_block(d, r + half, c, subsize);
    } else if (partition == PARTITION_VERT) {
        decode_block(d, r, c, subsize);
        if (has_cols)
            decode_block(d, r, c + half, subsize);
    } else {
        decode_partition(d, r, c, subsize);
        decode_partition(d, r, c + half, subsize);
        decode_partition(d, r + half, c, subsize);
        decode_partition(d, r + half, c + half, subsize);
    }
    if (bsize == BLOCK_8X8 || partition != PARTITION_SPLIT)
        for (int i = 0; i < num8x8; i++) {
            d->above_partition[c + i] =
                (uint8_t)(15 >> b_width_log2_lookup[subsize]);
            d->left_partition[r + i] =
                (uint8_t)(15 >> b_height_log2_lookup[subsize]);
        }
}

static int get_tile_offset(int tile, int mis, int log2)
{
    int sbs = (mis + 7) >> 3, offset = ((tile * sbs) >> log2) << 3;
    return offset < mis ? offset : mis;
}

int vp9_decode_tiles(struct vp9_dec *d, size_t sz)
{
    int tile_cols = 1 << d->tile_cols_log2, tile_rows = 1 << d->tile_rows_log2;
    size_t above4 = (size_t)d->alloc_cols * 2 + 16;
    size_t left4 = (size_t)d->alloc_rows * 2 + 16;
    for (int p = 0; p < 3; p++)
        memset(d->above_nonzero[p], 0, above4);
    memset(d->above_partition, 0, (size_t)d->alloc_cols + 8);
    memset(d->above_seg_pred, 0, (size_t)d->alloc_cols + 8);
    for (int tr = 0; tr < tile_rows; tr++)
        for (int tc = 0; tc < tile_cols; tc++) {
            int last = tr == tile_rows - 1 && tc == tile_cols - 1;
            size_t tile_size = sz;
            if (!last) {
                if (sz < 4)
                    return vp9_fail(d, "a VP9 frame cut short (tiles)");
                tile_size = br_bits(&d->br, 32);
                if (tile_size > sz - 4)
                    return vp9_fail(d, "a VP9 frame cut short (tiles)");
                sz -= tile_size + 4;
            }
            d->mi_row_start =
                get_tile_offset(tr, d->mi_rows, d->tile_rows_log2);
            d->mi_row_end =
                get_tile_offset(tr + 1, d->mi_rows, d->tile_rows_log2);
            d->mi_col_start =
                get_tile_offset(tc, d->mi_cols, d->tile_cols_log2);
            d->mi_col_end =
                get_tile_offset(tc + 1, d->mi_cols, d->tile_cols_log2);
            if (vp9_init_bool(d, tile_size) != 0)
                return -1;
            for (int r = d->mi_row_start; r < d->mi_row_end; r += 8) {
                for (int p = 0; p < 3; p++)
                    memset(d->left_nonzero[p], 0, left4);
                memset(d->left_partition, 0, (size_t)d->alloc_rows + 8);
                memset(d->left_seg_pred, 0, (size_t)d->alloc_rows + 8);
                for (int c = d->mi_col_start; c < d->mi_col_end; c += 8)
                    decode_partition(d, r, c, BLOCK_64X64);
            }
            vp9_exit_bool(d);
            if (d->br.over)
                return vp9_fail(d, "a VP9 frame cut short");
        }
    return 0;
}
