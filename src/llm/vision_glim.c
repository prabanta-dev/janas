/* SPDX-License-Identifier: GPL-3.0-or-later
   Copyright (C) 2026 Maurizio Cammalleri */
/*
 * vision_glim.c - Muse-Glimmer 1.5's picture encoder (vision.h), from the
 * file tools/mmproj2jns.c writes:
 *   - the picture stretched (Pillow's Lanczos, image_resize.c) to a grid of
 *     cells of patch x merge pixels (28) that keeps its aspect as closely
 *     as a whole grid can within the tokens allowed; scaled to [0, 1],
 *     normalized;
 *   - cut into 14x14 patches, each embedded as a temporal patch of two
 *     frames, one matrix a frame (a still picture is both frames);
 *   - plus the learned positions of a 32x32 grid resampled bilinearly
 *     (pixel centres) to the picture's;
 *   - a LayerNorm, then blocks (vision_vit.c) whose rotary embedding turns
 *     the first half of a head by the patch's column and the second by its
 *     row, both counted from 1; the patches are grouped in windows of
 *     32x32 and a block attends within a window, except every fourth and
 *     the last, which attend to every patch; a LayerNorm;
 *   - a video's patches averaged 2x2;
 *   - 2x2 neighbours joined into one token (channel by channel: the four
 *     of a channel together), then three matrices with an exact GELU
 *     between them, to the language model's width.
 * llama.cpp's graph of it (tools/mtmd/models/muse-glimmer.cpp) is the
 * yardstick; the code is Janas's own.
 */
#include "vision_impl.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "common/image.h"
#include "common/pool.h"
#include "vision_vit.h"

struct glim {
    struct janas_vit vit;
    uint32_t patch, merge, npos, side, proj, mid;
    uint32_t global_every, max_tokens, def_tokens;
    uint32_t vpool, vframe_tokens, vframes;
    float theta, mean[3], stdv[3];
    const uint16_t *patch0, *patch1, *mm0, *mm1, *mm2;
    const float *pos, *pre_w, *pre_b, *post_w, *post_b;
};

/* ---- the open ---- */

static int sizes_read(struct janas_vision *v, struct glim *g)
{
    struct janas_jns *j = &v->j;
    int bad =
        janas_jns_meta_u32(j, "vision.block_count", &g->vit.n_block) ||
        janas_jns_meta_u32(j, "vision.embedding_length", &g->vit.dim) ||
        janas_jns_meta_u32(j, "vision.feed_forward_length", &g->vit.ff) ||
        janas_jns_meta_u32(j, "vision.attention.head_count", &g->vit.heads) ||
        janas_jns_meta_f32(j, "vision.attention.layer_norm_epsilon",
                           &g->vit.eps) ||
        janas_jns_meta_u32(j, "vision.patch_size", &g->patch) ||
        janas_jns_meta_u32(j, "vision.spatial_merge_size", &g->merge) ||
        janas_jns_meta_u32(j, "vision.position_count", &g->npos) ||
        janas_jns_meta_u32(j, "vision.projection_dim", &g->proj) ||
        janas_jns_meta_u32(j, "vision.projection_hidden", &g->mid) ||
        janas_jns_meta_f32(j, "vision.rope.freq_base", &g->theta) ||
        janas_jns_meta_u32(j, "vision.global_every", &g->global_every) ||
        janas_jns_meta_u32(j, "vision.max_tokens", &g->max_tokens) ||
        janas_jns_meta_u32(j, "vision.default_tokens", &g->def_tokens) ||
        janas_jns_meta_u32(j, "vision.video.pool", &g->vpool) ||
        janas_jns_meta_u32(j, "vision.video.max_frame_tokens",
                           &g->vframe_tokens) ||
        janas_jns_meta_u32(j, "vision.video.max_frames", &g->vframes);
    for (int k = 0; !bad && k < 3; k++) {
        char key[40];
        snprintf(key, sizeof key, "vision.image_mean.%d", k);
        bad |= janas_jns_meta_f32(j, key, &g->mean[k]);
        snprintf(key, sizeof key, "vision.image_std.%d", k);
        bad |= janas_jns_meta_f32(j, key, &g->stdv[k]) || g->stdv[k] == 0;
    }
    return bad;
}

const char *janas_vgl_open(struct janas_vision *v)
{
    struct glim *g = calloc(1, sizeof *g);
    if (!g)
        return "out of memory";
    v->own = g;
    if (sizes_read(v, g))
        return "the encoder's sizes are missing";
    while ((g->side + 1) * (g->side + 1) <= g->npos)
        g->side++;
    if (g->side < 1 || g->side * g->side != g->npos || g->patch < 2 ||
        g->merge != 2 || !g->proj || !g->mid || !g->max_tokens ||
        !g->def_tokens || g->vpool < 1 || g->vpool > 8 || !g->vframe_tokens)
        return "the encoder's sizes are out of range";
    g->vit.rms = 0;
    g->vit.act = VIT_GELU_ERF;
    g->vit.biases = 1;
    const char *why = janas_vit_load(v, &g->vit);
    if (why)
        return why;
    uint32_t D = g->vit.dim;
    uint64_t pd = 3ull * g->patch * g->patch, md = (uint64_t)D * 4;
    g->patch0 = janas_vit_tensor(v, "v.patch_embd.0", D, pd, 0);
    g->patch1 = janas_vit_tensor(v, "v.patch_embd.1", D, pd, 0);
    g->pos = janas_vit_tensor(v, "v.pos_embd", g->npos, D, 1);
    g->pre_w = janas_vit_tensor(v, "v.pre_ln.weight", D, 0, 0);
    g->pre_b = janas_vit_tensor(v, "v.pre_ln.bias", D, 0, 0);
    g->post_w = janas_vit_tensor(v, "v.post_ln.weight", D, 0, 0);
    g->post_b = janas_vit_tensor(v, "v.post_ln.bias", D, 0, 0);
    g->mm0 = janas_vit_tensor(v, "mm.0", g->mid, md, 0);
    g->mm1 = janas_vit_tensor(v, "mm.1", g->mid, g->mid, 0);
    g->mm2 = janas_vit_tensor(v, "mm.2", g->proj, g->mid, 0);
    if (!g->patch0 || !g->patch1 || !g->pos || !g->pre_w || !g->pre_b ||
        !g->post_w || !g->post_b || !g->mm0 || !g->mm1 || !g->mm2)
        return "a tensor of the encoder is missing or of another shape";
    v->proj = g->proj;
    v->dim = D;
    v->video_frames = g->vframes;
    return NULL;
}

/* ---- the size ---- */

/* The grid of cells (cell x cell pixels) a picture of w x h is stretched
   to: its sides in cells, shrunk to max_cells when they are more, each
   rounded down or up - of the four grids the one within max_cells whose
   aspect is nearest the picture's, the larger of two equally near. */
static void grid_of(int w, int h, int cell, int max_cells, int *gw, int *gh)
{
    double ch = (double)h / cell, cw = (double)w / cell;
    double ratio = ch > 0 ? cw / ch : 1.0;
    if (ch * cw > (double)max_cells) {
        ch = sqrt((double)max_cells / ratio);
        cw = ch * ratio;
    }
    int hs[2] = {(int)floor(ch), (int)ceil(ch)};
    int ws[2] = {(int)floor(cw), (int)ceil(cw)};
    double want = (double)h / (double)w, best_d = 0;
    int bh = -1, bw = -1;
    for (int a = 0; a < 2; a++)
        for (int b = 0; b < 2; b++) {
            int nh = hs[a], nw = ws[b];
            if (nh < 1 || nw < 1 || nh * nw > max_cells)
                continue;
            double d = fabs((double)nh / (double)nw - want);
            if (bh < 0 || d < best_d || (d == best_d && nh * nw > bh * bw))
                bh = nh, bw = nw, best_d = d;
        }
    if (bh < 0) { /* none fits: rounded, one cell at least */
        bh = (int)lround(ch) > 1 ? (int)lround(ch) : 1;
        bw = (int)lround(cw) > 1 ? (int)lround(cw) : 1;
    }
    *gw = bw;
    *gh = bh;
}

/* a still picture's cells at most: the caller's bound, or the model's
   default, within the model's own */
static int still_cells(const struct glim *g, int max_tokens)
{
    uint32_t m = max_tokens > 0 ? (uint32_t)max_tokens : g->def_tokens;
    return (int)(m < g->max_tokens ? m : g->max_tokens);
}

void janas_vgl_size(const struct janas_vision *v, int w, int h, int max_tokens,
                    int *rw, int *rh, int *nx, int *ny)
{
    const struct glim *g = v->own;
    int cell = (int)(g->patch * g->merge);
    grid_of(w, h, cell, still_cells(g, max_tokens), nx, ny);
    *rw = *nx * cell;
    *rh = *ny * cell;
}

/* ---- the computation ---- */

/* a resized picture's patches in the order of idx (raster indices), each
   [channel][y][x], normalized */
static void patches(const struct glim *g, const struct janas_image *im,
                    const uint32_t *idx, uint32_t n, uint32_t gw, float *pix)
{
    uint32_t P = g->patch;
    for (uint32_t i = 0; i < n; i++) {
        uint32_t r = idx[i] / gw, c = idx[i] % gw;
        float *p = pix + (size_t)i * 3 * P * P;
        for (uint32_t ch = 0; ch < 3; ch++)
            for (uint32_t yy = 0; yy < P; yy++)
                for (uint32_t xx = 0; xx < P; xx++) {
                    uint8_t s = im->rgb[((size_t)(r * P + yy) * (size_t)im->w +
                                         (c * P + xx)) *
                                            3 +
                                        ch];
                    *p++ = (s / 255.0f - g->mean[ch]) / g->stdv[ch];
                }
    }
}

/* where an output sample of `out` falls among `in` source samples (pixel
   centres): the two neighbours and the second's weight */
static void lerp_at(uint32_t i, uint32_t out, uint32_t in, uint32_t *i0,
                    uint32_t *i1, float *w)
{
    float sf = (float)out / (float)in;
    float x = ((float)i + 0.5f) / sf - 0.5f;
    int64_t a = (int64_t)floorf(x), b = a + 1, last = (int64_t)in - 1;
    a = a < 0 ? 0 : a > last ? last : a;
    b = b < 0 ? 0 : b > last ? last : b;
    float d = x - (float)a;
    *i0 = (uint32_t)a;
    *i1 = (uint32_t)b;
    *w = d < 0 ? 0 : d > 1 ? 1 : d;
}

/* The learned positions added to the tokens: the table (its first axis
   the column) resampled to the grid, each patch given its column's and
   row's. */
static void add_positions(const struct glim *g, float *x, const uint32_t *idx,
                          uint32_t n, uint32_t gw, uint32_t gh)
{
    uint32_t D = g->vit.dim, S = g->side;
    for (uint32_t i = 0; i < n; i++) {
        uint32_t a = idx[i] % gw, b = idx[i] / gw;
        uint32_t a0, a1, b0, b1;
        float wa, wb;
        lerp_at(a, gw, S, &a0, &a1, &wa);
        lerp_at(b, gh, S, &b0, &b1, &wb);
        const float *e00 = g->pos + ((size_t)b0 * S + a0) * D;
        const float *e01 = g->pos + ((size_t)b0 * S + a1) * D;
        const float *e10 = g->pos + ((size_t)b1 * S + a0) * D;
        const float *e11 = g->pos + ((size_t)b1 * S + a1) * D;
        float *xi = x + (size_t)i * D;
        for (uint32_t k = 0; k < D; k++) {
            float top = e00[k] * (1 - wa) + e01[k] * wa;
            float bot = e10[k] * (1 - wa) + e11[k] * wa;
            xi[k] += top * (1 - wb) + bot * wb;
        }
    }
}

/* The patches' raster indices grouped in windows of side x side, window by
   window, and the windows' lengths; returns how many windows. */
static uint32_t windows(const struct glim *g, uint32_t gw, uint32_t gh,
                        uint32_t *idx, uint32_t *runs)
{
    uint32_t S = g->side, n = 0, n_runs = 0;
    for (uint32_t wy = 0; wy * S < gh; wy++)
        for (uint32_t wx = 0; wx * S < gw; wx++) {
            uint32_t from = n;
            for (uint32_t y = wy * S; y < (wy + 1) * S && y < gh; y++)
                for (uint32_t x = wx * S; x < (wx + 1) * S && x < gw; x++)
                    idx[n++] = y * gw + x;
            runs[n_runs++] = n - from;
        }
    return n_runs;
}

/* x (the tokens in the order of idx) back in raster order into y, a
   video's averaged pool x pool */
static void to_raster(const struct glim *g, const float *x, const uint32_t *idx,
                      uint32_t gw, uint32_t gh, uint32_t pool, float *y)
{
    uint32_t D = g->vit.dim, n = gw * gh, pw = gw / pool;
    float inv = 1.0f / (float)(pool * pool);
    memset(y, 0, sizeof(float) * (size_t)(n / (pool * pool)) * D);
    for (uint32_t i = 0; i < n; i++) {
        uint32_t r = idx[i] / gw / pool, c = idx[i] % gw / pool;
        float *o = y + ((size_t)r * pw + c) * D;
        const float *xi = x + (size_t)i * D;
        for (uint32_t k = 0; k < D; k++)
            o[k] += xi[k] * inv;
    }
}

/* 2x2 neighbours of the raster grid y (pw x ph) joined into the rows of
   z: a channel's four values together, the neighbours row by row */
static void join(const struct glim *g, const float *y, uint32_t pw, uint32_t ph,
                 float *z)
{
    uint32_t D = g->vit.dim, f = g->merge;
    for (uint32_t oy = 0; oy < ph / f; oy++)
        for (uint32_t ox = 0; ox < pw / f; ox++) {
            float *o = z + ((size_t)oy * (pw / f) + ox) * D * f * f;
            for (uint32_t ry = 0; ry < f; ry++)
                for (uint32_t rx = 0; rx < f; rx++) {
                    const float *s =
                        y + ((size_t)(oy * f + ry) * pw + ox * f + rx) * D;
                    for (uint32_t k = 0; k < D; k++)
                        o[(size_t)k * f * f + ry * f + rx] = s[k];
                }
        }
}

static void gelu_rows(float *x, size_t n)
{
    for (size_t i = 0; i < n; i++)
        x[i] = vk_gelu_erf(x[i]);
}

/* the joined tokens z (nt rows of 4 dim, rounded here) through the three
   matrices: malloc'd nt rows of proj, or NULL */
static float *project(const struct glim *g, struct janas_pool *pool, float *z,
                      uint32_t nt)
{
    uint32_t md = g->vit.dim * g->merge * g->merge;
    float *h1 = malloc(sizeof(float) * (size_t)nt * g->mid);
    float *h2 = malloc(sizeof(float) * (size_t)nt * g->mid);
    float *res = malloc(sizeof(float) * (size_t)nt * g->proj);
    if (h1 && h2 && res) {
        vk_round_bf(z, (size_t)nt * md);
        vk_matmul_rows(pool, NULL, g->mm0, NULL, z, h1, g->mid, md, nt, 0);
        gelu_rows(h1, (size_t)nt * g->mid);
        vk_round_bf(h1, (size_t)nt * g->mid);
        vk_matmul_rows(pool, NULL, g->mm1, NULL, h1, h2, g->mid, g->mid, nt, 0);
        gelu_rows(h2, (size_t)nt * g->mid);
        vk_round_bf(h2, (size_t)nt * g->mid);
        vk_matmul_rows(pool, NULL, g->mm2, NULL, h2, res, g->proj, g->mid, nt,
                       0);
    } else {
        free(res);
        res = NULL;
    }
    free(h1);
    free(h2);
    return res;
}

/* two resized frames of gw x gh patches (the same one twice: a still)
   to their tokens; pool: the video's averaging, 1 for a still */
static float *encode_frames(const struct glim *g, struct janas_pool *pool,
                            const struct janas_image *f0,
                            const struct janas_image *f1, uint32_t gw,
                            uint32_t gh, uint32_t pool_k)
{
    uint32_t D = g->vit.dim, n = gw * gh, hd = D / g->vit.heads;
    uint32_t pd = 3 * g->patch * g->patch;
    uint32_t pw = gw / pool_k, ph = gh / pool_k;
    uint32_t nt = (pw / g->merge) * (ph / g->merge);
    uint32_t *idx = malloc(sizeof(uint32_t) * n);
    uint32_t *runs = malloc(sizeof(uint32_t) * n);
    float *pix = malloc(sizeof(float) * (size_t)n * pd);
    float *x = malloc(sizeof(float) * (size_t)n * D);
    float *y = malloc(sizeof(float) * (size_t)n * D);
    float *rot = malloc(sizeof(float) * (size_t)n * hd);
    float *z = malloc(sizeof(float) * (size_t)nt * D * g->merge * g->merge);
    float *res = NULL;
    if (!idx || !runs || !pix || !x || !y || !rot || !z)
        goto done;
    uint32_t n_runs = windows(g, gw, gh, idx, runs);
    patches(g, f0, idx, n, gw, pix);
    vk_matmul_rows(pool, NULL, g->patch0, NULL, pix, x, D, pd, n, 0);
    if (f1 != f0)
        patches(g, f1, idx, n, gw, pix);
    vk_matmul_rows(pool, NULL, g->patch1, NULL, pix, y, D, pd, n, 0);
    for (size_t i = 0; i < (size_t)n * D; i++)
        x[i] += y[i];
    add_positions(g, x, idx, n, gw, gh);
    janas_vit_norm(&g->vit, y, x, g->pre_w, g->pre_b, n);
    for (uint32_t i = 0; i < n; i++)
        janas_vit_rope(rot + (size_t)i * hd, hd, (float)(idx[i] % gw + 1),
                       (float)(idx[i] / gw + 1), g->theta, 1.0f);
    if (janas_vit_run(&g->vit, pool, y, n, rot, runs, n_runs,
                      g->global_every) != 0)
        goto done;
    janas_vit_norm(&g->vit, x, y, g->post_w, g->post_b, n);
    to_raster(g, x, idx, gw, gh, pool_k, y);
    join(g, y, pw, ph, z);
    res = project(g, pool, z, nt);
done:
    free(idx);
    free(runs);
    free(pix);
    free(x);
    free(y);
    free(rot);
    free(z);
    return res;
}

/* im stretched to rw x rh into *tmp when it is not that size already;
   the picture to read, or NULL on memory */
static const struct janas_image *stretched(const struct janas_image *im, int rw,
                                           int rh, struct janas_image *tmp)
{
    memset(tmp, 0, sizeof *tmp);
    if (im->w == rw && im->h == rh)
        return im;
    if (janas_image_resize_with(im, rw, rh, JANAS_RESIZE_LANCZOS, tmp) != 0)
        return NULL;
    return tmp;
}

int janas_vgl_encode(struct janas_vision *v, const struct janas_image *im,
                     const struct janas_image *second, int max_tokens,
                     struct janas_pool *pool, float **out, int *nx, int *ny,
                     char *err, size_t err_len)
{
    const struct glim *g = v->own;
    *out = NULL;
    uint32_t pool_k = second ? g->vpool : 1;
    int cell = (int)(g->patch * g->merge * pool_k), cw, ch;
    if (second && (second->w != im->w || second->h != im->h)) {
        snprintf(err, err_len, "a video's frames are of different sizes");
        return -1;
    }
    grid_of(im->w, im->h, cell,
            second ? (int)g->vframe_tokens : still_cells(g, max_tokens), &cw,
            &ch);
    int rw = cw * cell, rh = ch * cell;
    struct janas_image t0, t1;
    struct janas_pool *own = NULL;
    const struct janas_image *f0 = stretched(im, rw, rh, &t0);
    const struct janas_image *f1 = second ? stretched(second, rw, rh, &t1) : f0;
    float *res = NULL;
    if (!second)
        memset(&t1, 0, sizeof t1);
    if (f0 && f1 && (pool || (pool = own = janas_pool_create(1, NULL))))
        res = encode_frames(g, pool, f0, f1, (uint32_t)rw / g->patch,
                            (uint32_t)rh / g->patch, pool_k);
    if (own)
        janas_pool_destroy(own);
    janas_image_free(&t0);
    janas_image_free(&t1);
    if (!res) {
        snprintf(err, err_len, "out of memory");
        return -1;
    }
    *out = res;
    *nx = cw;
    *ny = ch;
    return 0;
}
