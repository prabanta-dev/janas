/* SPDX-License-Identifier: GPL-3.0-or-later
   Copyright (C) 2026 Maurizio Cammalleri */
/*
 * vision_pixtral.c - Pixtral's picture encoder (vision.h), the one of
 * Mistral's models (NemoChonk), from the file tools/mmproj2jns.c writes:
 *   - a picture whose longer side is over the model's (1540) shrunk to it,
 *     its sides rounded (halves to even), then each side taken up to a
 *     multiple of patch x merge pixels (28); resampled as OpenCV's
 *     INTER_CUBIC does on floats (four taps, a = -0.75, no widening when
 *     shrinking, nothing clipped), scaled to [0, 1], normalized;
 *   - cut into 14x14 patches, embedded by one matrix, an RMS norm;
 *   - blocks (vision_vit.c) of RMS norms, attention over every patch with
 *     a rotary embedding - the first half of a head turned by the patch's
 *     row, the second by its column at the frequencies in between - and a
 *     gated feed-forward (SiLU);
 *   - an RMS norm, 2x2 neighbours joined (a channel's four together) and
 *     brought back to the encoder's width by the patch merger, then two
 *     matrices with a GELU between them to the language model's width;
 *   - the rows of tokens one after the other, the embedding of the row
 *     break after each but the last.
 * The tokens are given as one row (nx all of them, ny 1): the language
 * model reads them as a sequence. llama.cpp's graph of it
 * (tools/mtmd/models/pixtral.cpp) is the yardstick; the code is Janas's
 * own.
 */
#include "vision_impl.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "common/image.h"
#include "common/pool.h"
#include "vision_vit.h"

struct pix {
    struct janas_vit vit;
    uint32_t patch, merge, proj, longest, row_break;
    float theta, mean[3], stdv[3];
    const uint16_t *patch_w, *merger, *mm1, *mm2;
    const float *pre_w, *in_norm, *mm1_b, *mm2_b, *brk;
};

/* ---- the open ---- */

static int sizes_read(struct janas_vision *v, struct pix *g)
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
        janas_jns_meta_u32(j, "vision.projection_dim", &g->proj) ||
        janas_jns_meta_f32(j, "vision.rope.freq_base", &g->theta) ||
        janas_jns_meta_u32(j, "vision.longest_edge", &g->longest) ||
        janas_jns_meta_u32(j, "vision.row_break", &g->row_break);
    for (int k = 0; !bad && k < 3; k++) {
        char key[40];
        snprintf(key, sizeof key, "vision.image_mean.%d", k);
        bad |= janas_jns_meta_f32(j, key, &g->mean[k]);
        snprintf(key, sizeof key, "vision.image_std.%d", k);
        bad |= janas_jns_meta_f32(j, key, &g->stdv[k]) || g->stdv[k] == 0;
    }
    return bad;
}

const char *janas_vpx_open(struct janas_vision *v)
{
    struct pix *g = calloc(1, sizeof *g);
    if (!g)
        return "out of memory";
    v->own = g;
    if (sizes_read(v, g))
        return "the encoder's sizes are missing";
    char resize[32] = "";
    janas_jns_meta_str(&v->j, "vision.resize", resize, sizeof resize);
    if (strcmp(resize, "bicubic_opencv"))
        return "a resampling of the picture this does not do";
    if (g->patch < 2 || g->merge != 2 || !g->proj ||
        g->longest < g->patch * g->merge || g->longest > 8192)
        return "the encoder's sizes are out of range";
    g->vit.rms = 1;
    g->vit.act = VIT_SWIGLU;
    g->vit.biases = 0;
    const char *why = janas_vit_load(v, &g->vit);
    if (why)
        return why;
    uint32_t D = g->vit.dim;
    uint64_t pd = 3ull * g->patch * g->patch, md = (uint64_t)D * 4;
    g->patch_w = janas_vit_tensor(v, "v.patch_embd", D, pd, 0);
    g->pre_w = janas_vit_tensor(v, "v.pre_ln.weight", D, 0, 0);
    g->merger = janas_vit_tensor(v, "mm.patch_merger", D, md, 0);
    g->in_norm = janas_vit_tensor(v, "mm.input_norm.weight", D, 0, 0);
    g->mm1 = janas_vit_tensor(v, "mm.1", g->proj, D, 0);
    g->mm2 = janas_vit_tensor(v, "mm.2", g->proj, g->proj, 0);
    g->mm1_b = janas_vit_tensor(v, "mm.1.bias", g->proj, 0, 0);
    g->mm2_b = janas_vit_tensor(v, "mm.2.bias", g->proj, 0, 0);
    g->brk = janas_vit_tensor(v, "v.img_break", g->proj, 0, 0);
    if (!g->patch_w || !g->pre_w || !g->merger || !g->in_norm || !g->mm1 ||
        !g->mm2 || (g->row_break && !g->brk))
        return "a tensor of the encoder is missing or of another shape";
    v->proj = g->proj;
    v->dim = D;
    return NULL;
}

/* ---- the size ---- */

/* The size a picture of w x h is resampled to, and its grid of tokens.
   max_tokens (0: none) is the caller's bound, not the model's: a picture
   over it is shrunk further, its sides taken down to whole cells. */
static void target(const struct pix *g, int w, int h, int max_tokens, int *rw,
                   int *rh, int *gx, int *gy)
{
    int cell = (int)(g->patch * g->merge);
    double ratio = (double)(w > h ? w : h) / (double)g->longest;
    if (ratio > 1.0) {
        w = (int)nearbyint(w / ratio) > 1 ? (int)nearbyint(w / ratio) : 1;
        h = (int)nearbyint(h / ratio) > 1 ? (int)nearbyint(h / ratio) : 1;
    }
    int cw = (w + cell - 1) / cell, ch = (h + cell - 1) / cell;
    if (max_tokens > 0 && (int64_t)cw * ch > max_tokens) {
        double beta = sqrt((double)w * h / ((double)max_tokens * cell * cell));
        cw = (int)floor(w / beta / cell);
        ch = (int)floor(h / beta / cell);
        cw = cw > 1 ? cw : 1;
        ch = ch > 1 ? ch : 1;
        while ((int64_t)cw * ch > max_tokens) /* one side a cell long */
            *(cw > ch ? &cw : &ch) -= 1;
    }
    *gx = cw;
    *gy = ch;
    *rw = cw * cell;
    *rh = ch * cell;
}

/* the tokens of a grid as the model reads them: the row breaks too */
static int seq_len(const struct pix *g, int gx, int gy)
{
    return g->row_break ? (gx + 1) * gy - 1 : gx * gy;
}

void janas_vpx_size(const struct janas_vision *v, int w, int h, int max_tokens,
                    int *rw, int *rh, int *nx, int *ny)
{
    const struct pix *g = v->own;
    int gx, gy;
    target(g, w, h, max_tokens, rw, rh, &gx, &gy);
    *nx = seq_len(g, gx, gy);
    *ny = 1;
}

/* ---- the picture ---- */

/* the four taps of each output sample of one axis: source indices
   (clamped to the picture) and weights */
struct tap {
    int idx[4];
    float w[4];
};

static struct tap *taps(int in, int out)
{
    struct tap *t = malloc(sizeof(*t) * (size_t)out);
    const float a = -0.75f;
    double scale = (double)in / out;
    for (int i = 0; t && i < out; i++) {
        float pos = (float)((i + 0.5) * scale - 0.5);
        int base = (int)floorf(pos);
        float x = pos - (float)base, y = 1.0f - x;
        for (int j = 0; j < 4; j++) {
            int s = base + j - 1;
            t[i].idx[j] = s < 0 ? 0 : s > in - 1 ? in - 1 : s;
        }
        t[i].w[0] = a * x * y * y;
        t[i].w[1] = ((a + 2) * x - (a + 3)) * x * x + 1;
        t[i].w[2] = ((a + 2) * y - (a + 3)) * y * y + 1;
        t[i].w[3] = 1 - t[i].w[0] - t[i].w[1] - t[i].w[2];
    }
    return t;
}

/* The picture as rw x rh x 3 floats, normalized: resampled with four taps
   an axis, or as it is when it is that size already. NULL on memory. */
static float *resampled(const struct pix *g, const struct janas_image *im,
                        int rw, int rh)
{
    float *o = malloc(sizeof(float) * (size_t)rw * (size_t)rh * 3);
    int same = im->w == rw && im->h == rh;
    struct tap *cols = same ? NULL : taps(im->w, rw);
    struct tap *rows = same ? NULL : taps(im->h, rh);
    if (!o || (!same && (!cols || !rows))) {
        free(o);
        o = NULL;
    }
    for (int y = 0; o && y < rh; y++)
        for (int x = 0; x < rw; x++) {
            float rgb[3] = {0, 0, 0};
            if (same) {
                const uint8_t *p = im->rgb + ((size_t)y * im->w + x) * 3;
                rgb[0] = p[0], rgb[1] = p[1], rgb[2] = p[2];
            }
            for (int j = 0; !same && j < 4; j++)
                for (int i = 0; i < 4; i++) {
                    const uint8_t *p =
                        im->rgb +
                        ((size_t)rows[y].idx[j] * im->w + cols[x].idx[i]) * 3;
                    float w = cols[x].w[i] * rows[y].w[j];
                    for (int c = 0; c < 3; c++)
                        rgb[c] += p[c] * w;
                }
            float *d = o + ((size_t)y * rw + x) * 3;
            for (int c = 0; c < 3; c++)
                d[c] = (rgb[c] / 255.0f - g->mean[c]) / g->stdv[c];
        }
    free(cols);
    free(rows);
    return o;
}

/* the patches in raster order, each [channel][y][x] */
static void patches(const struct pix *g, const float *img, uint32_t gw,
                    uint32_t gh, float *pix)
{
    uint32_t P = g->patch;
    size_t W = (size_t)gw * P;
    for (uint32_t r = 0; r < gh; r++)
        for (uint32_t c = 0; c < gw; c++) {
            float *p = pix + ((size_t)r * gw + c) * 3 * P * P;
            for (uint32_t ch = 0; ch < 3; ch++)
                for (uint32_t yy = 0; yy < P; yy++)
                    for (uint32_t xx = 0; xx < P; xx++)
                        *p++ = img[((r * P + yy) * W + c * P + xx) * 3 + ch];
        }
}

/* ---- the computation ---- */

/* 2x2 neighbours of the grid y (gw x gh) joined into the rows of z: a
   channel's four values together, the neighbours row by row */
static void join(const struct pix *g, const float *y, uint32_t gw, uint32_t gh,
                 float *z)
{
    uint32_t D = g->vit.dim, f = g->merge;
    for (uint32_t oy = 0; oy < gh / f; oy++)
        for (uint32_t ox = 0; ox < gw / f; ox++) {
            float *o = z + ((size_t)oy * (gw / f) + ox) * D * f * f;
            for (uint32_t ry = 0; ry < f; ry++)
                for (uint32_t rx = 0; rx < f; rx++) {
                    const float *s =
                        y + ((size_t)(oy * f + ry) * gw + ox * f + rx) * D;
                    for (uint32_t k = 0; k < D; k++)
                        o[(size_t)k * f * f + ry * f + rx] = s[k];
                }
        }
}

/* The joined tokens z (nt rows of 4 dim, rounded here) through the patch
   merger and the two matrices, then laid out as the sequence: tx tokens a
   row, the break after each row but the last. malloc'd, or NULL. */
static float *project(const struct pix *g, struct janas_pool *pool, float *z,
                      uint32_t tx, uint32_t ty)
{
    uint32_t D = g->vit.dim, md = D * g->merge * g->merge, nt = tx * ty;
    uint32_t n_seq = (uint32_t)seq_len(g, (int)tx, (int)ty);
    float *m = malloc(sizeof(float) * (size_t)nt * D);
    float *h = malloc(sizeof(float) * (size_t)nt * g->proj);
    float *res = malloc(sizeof(float) * (size_t)n_seq * g->proj);
    if (m && h && res) {
        size_t row = sizeof(float) * g->proj;
        vk_round_bf(z, (size_t)nt * md);
        vk_matmul_rows(pool, NULL, g->merger, NULL, z, m, D, md, nt, 0);
        vk_round_bf(m, (size_t)nt * D);
        vk_matmul_rows(pool, NULL, g->mm1, g->mm1_b, m, h, g->proj, D, nt, 0);
        for (size_t i = 0; i < (size_t)nt * g->proj; i++)
            h[i] = vk_gelu_erf(h[i]);
        vk_round_bf(h, (size_t)nt * g->proj);
        float *o = res;
        for (uint32_t r = 0; r < ty; r++) {
            vk_matmul_rows(pool, NULL, g->mm2, g->mm2_b,
                           h + (size_t)r * tx * g->proj, o, g->proj, g->proj,
                           tx, 0);
            o += (size_t)tx * g->proj;
            if (g->row_break && r + 1 < ty) {
                memcpy(o, g->brk, row);
                o += g->proj;
            }
        }
    } else {
        free(res);
        res = NULL;
    }
    free(m);
    free(h);
    return res;
}

/* the normalized picture of gw x gh patches to its sequence of tokens */
static float *encode_grid(const struct pix *g, struct janas_pool *pool,
                          const float *img, uint32_t gw, uint32_t gh)
{
    uint32_t D = g->vit.dim, n = gw * gh, hd = D / g->vit.heads;
    uint32_t pd = 3 * g->patch * g->patch, f = g->merge;
    float *pix = malloc(sizeof(float) * (size_t)n * pd);
    float *x = malloc(sizeof(float) * (size_t)n * D);
    float *y = malloc(sizeof(float) * (size_t)n * D);
    float *rot = malloc(sizeof(float) * (size_t)n * hd);
    float *z = malloc(sizeof(float) * (size_t)(n / (f * f)) * D * f * f);
    float *res = NULL;
    if (!pix || !x || !y || !rot || !z)
        goto done;
    patches(g, img, gw, gh, pix);
    vk_matmul_rows(pool, NULL, g->patch_w, NULL, pix, x, D, pd, n, 0);
    janas_vit_norm(&g->vit, y, x, g->pre_w, NULL, n);
    /* the column's angles at the frequencies between the row's */
    float between = powf(g->theta, -2.0f / (float)hd);
    for (uint32_t i = 0; i < n; i++)
        janas_vit_rope(rot + (size_t)i * hd, hd, (float)(i / gw),
                       (float)(i % gw), g->theta, between);
    if (janas_vit_run(&g->vit, pool, y, n, rot, NULL, 0, 0) != 0)
        goto done;
    janas_vit_norm(&g->vit, x, y, g->in_norm, NULL, n);
    join(g, x, gw, gh, z);
    res = project(g, pool, z, gw / f, gh / f);
done:
    free(pix);
    free(x);
    free(y);
    free(rot);
    free(z);
    return res;
}

int janas_vpx_encode(struct janas_vision *v, const struct janas_image *im,
                     int max_tokens, struct janas_pool *pool, float **out,
                     int *nx, int *ny, char *err, size_t err_len)
{
    const struct pix *g = v->own;
    *out = NULL;
    int rw, rh, gx, gy;
    target(g, im->w, im->h, max_tokens, &rw, &rh, &gx, &gy);
    struct janas_pool *own = NULL;
    float *img = resampled(g, im, rw, rh), *res = NULL;
    if (img && (pool || (pool = own = janas_pool_create(1, NULL))))
        res = encode_grid(g, pool, img, (uint32_t)rw / g->patch,
                          (uint32_t)rh / g->patch);
    if (own)
        janas_pool_destroy(own);
    free(img);
    if (!res) {
        snprintf(err, err_len, "out of memory");
        return -1;
    }
    *out = res;
    *nx = seq_len(g, gx, gy);
    *ny = 1;
    return 0;
}
