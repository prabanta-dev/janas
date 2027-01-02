/* SPDX-License-Identifier: GPL-3.0-or-later
   Copyright (C) 2027 Maurizio Cammalleri */
/*
 * vision_g3.c - Gemma 3's picture encoder (vision.h), a SigLIP, from the
 * file tools/mmproj2jns.c writes:
 *   - the picture stretched to the model's square (896 x 896) with
 *     Pillow's BILINEAR, as the model's own processor does (its
 *     preprocessor_config.json: resample 2, no pan and scan), scaled to
 *     [0, 1], normalized; llama.cpp keeps the picture's aspect with a
 *     cubic filter and pads it to the square instead, so the two agree on
 *     a picture that is the square already;
 *   - cut into 14 x 14 patches, each through the patch matrix (float) with
 *     its bias, plus the learned position of its place (64 x 64 of them);
 *   - blocks: a LayerNorm, attention of every patch over every other
 *     (q, k, v and the output with biases, no rotation), a LayerNorm, two
 *     matrices with a GELU in its tanh form between them; each part with
 *     its residual; a LayerNorm after the last;
 *   - the patches averaged over squares of 4 x 4, an RMS norm with its
 *     weights, one matrix to the language model's width: 256 tokens.
 * The matrices are in half precision, the sums float. llama.cpp's graph of
 * it (tools/mtmd/models/siglip.cpp) is the yardstick; the code is Janas's
 * own.
 */
#include "vision_impl.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "common/image.h"
#include "common/pool.h"
#include "vision_kernels.h"

struct g3_layer {
    const float *ln1_w, *ln1_b, *ln2_w, *ln2_b;
    const float *q_b, *k_b, *v_b, *o_b, *fc1_b, *fc2_b;
    const uint16_t *q, *k, *v, *o, *fc1, *fc2; /* transposed, half floats */
};

struct g3 {
    uint32_t n_block, dim, ff, heads, patch, proj, side, pool;
    float eps, mean[3], stdv[3];
    const float *patch_w, *patch_b, *pos, *post_w, *post_b, *soft_w;
    const uint16_t *mm;
    struct g3_layer l[MAX_BLOCKS];
};

/* ---- the open ---- */

/* a resident tensor by name: a vector of n floats (cols 0), a float table
   or a half-precision matrix of rows x cols; NULL when it is another */
static const void *tensor(struct janas_vision *v, const char *name,
                          uint32_t type, uint64_t rows, uint64_t cols)
{
    for (uint64_t i = 0; i < v->j.h.n_tensor; i++) {
        const struct janas_jns_tensor *t = &v->j.tensors[i];
        if (strncmp(t->name, name, sizeof t->name))
            continue;
        uint64_t n = cols ? rows * cols : rows;
        if (t->type != type || t->bytes != n * (type == 1 ? 2 : 4) ||
            t->n_dims != (cols ? 2u : 1u))
            return NULL;
        return v->data + (t->offset - v->j.h.resident_offset);
    }
    return NULL;
}

static int sizes_read(struct janas_vision *v, struct g3 *g)
{
    struct janas_jns *j = &v->j;
    int bad =
        janas_jns_meta_u32(j, "vision.block_count", &g->n_block) ||
        janas_jns_meta_u32(j, "vision.embedding_length", &g->dim) ||
        janas_jns_meta_u32(j, "vision.feed_forward_length", &g->ff) ||
        janas_jns_meta_u32(j, "vision.attention.head_count", &g->heads) ||
        janas_jns_meta_f32(j, "vision.attention.layer_norm_epsilon", &g->eps) ||
        janas_jns_meta_u32(j, "vision.patch_size", &g->patch) ||
        janas_jns_meta_u32(j, "vision.projection_dim", &g->proj) ||
        janas_jns_meta_u32(j, "vision.image_size", &g->side) ||
        janas_jns_meta_u32(j, "vision.pool", &g->pool);
    for (int k = 0; !bad && k < 3; k++) {
        char key[40];
        snprintf(key, sizeof key, "vision.image_mean.%d", k);
        bad |= janas_jns_meta_f32(j, key, &g->mean[k]);
        snprintf(key, sizeof key, "vision.image_std.%d", k);
        bad |= janas_jns_meta_f32(j, key, &g->stdv[k]) || g->stdv[k] == 0;
    }
    return bad;
}

const char *janas_vg3_open(struct janas_vision *v)
{
    struct g3 *g = calloc(1, sizeof *g);
    if (!g)
        return "out of memory";
    v->own = g;
    if (sizes_read(v, g))
        return "the encoder's sizes are missing";
    char resize[32] = "";
    janas_jns_meta_str(&v->j, "vision.resize", resize, sizeof resize);
    if (strcmp(resize, "bilinear_pillow"))
        return "a resampling of the picture this does not do";
    if (g->n_block < 1 || g->n_block > MAX_BLOCKS || !g->heads ||
        g->dim % g->heads || g->patch < 2 || g->patch > 64 || !g->proj ||
        !g->ff || !g->pool || g->side % g->patch ||
        g->side / g->patch % g->pool || g->side / g->patch > 256)
        return "the encoder's sizes are out of range";
    uint32_t D = g->dim, F = g->ff, grid = g->side / g->patch;
    uint64_t pd = 3ull * g->patch * g->patch;
    int ok = 1;
    for (uint32_t l = 0; l < g->n_block; l++) {
        struct g3_layer *L = &g->l[l];
        char n[64];
#define VEC(field, part, len)                                                  \
    snprintf(n, sizeof n, "v.blk.%u." part, l);                                \
    ok &= (L->field = tensor(v, n, 0, len, 0)) != NULL
#define MAT(field, part, r, c)                                                 \
    snprintf(n, sizeof n, "v.blk.%u." part, l);                                \
    ok &= (L->field = tensor(v, n, 1, r, c)) != NULL
        VEC(ln1_w, "ln1.weight", D);
        VEC(ln1_b, "ln1.bias", D);
        VEC(ln2_w, "ln2.weight", D);
        VEC(ln2_b, "ln2.bias", D);
        MAT(q, "attn_q", D, D);
        MAT(k, "attn_k", D, D);
        MAT(v, "attn_v", D, D);
        MAT(o, "attn_out", D, D);
        MAT(fc1, "fc1", F, D);
        MAT(fc2, "fc2", D, F);
        VEC(q_b, "attn_q.bias", D);
        VEC(k_b, "attn_k.bias", D);
        VEC(v_b, "attn_v.bias", D);
        VEC(o_b, "attn_out.bias", D);
        VEC(fc1_b, "fc1.bias", F);
        VEC(fc2_b, "fc2.bias", D);
#undef VEC
#undef MAT
    }
    g->patch_w = tensor(v, "v.patch_embd", 0, D, pd);
    g->patch_b = tensor(v, "v.patch_embd.bias", 0, D, 0);
    g->pos = tensor(v, "v.position_embd", 0, (uint64_t)grid * grid, D);
    g->post_w = tensor(v, "v.post_ln.weight", 0, D, 0);
    g->post_b = tensor(v, "v.post_ln.bias", 0, D, 0);
    g->soft_w = tensor(v, "mm.soft_emb_norm.weight", 0, D, 0);
    g->mm = tensor(v, "mm.input_projection", 1, g->proj, D);
    if (!ok || !g->patch_w || !g->patch_b || !g->pos || !g->post_w ||
        !g->post_b || !g->soft_w || !g->mm)
        return "a tensor of the encoder is missing or of another shape";
    v->proj = g->proj;
    v->dim = D;
    /* the picture's tokens see one another, as the model was trained */
    v->both_ways = 1;
    return NULL;
}

/* ---- the size: always the model's square, and its pooled grid ---- */

void janas_vg3_size(const struct janas_vision *v, int w, int h, int max_tokens,
                    int *rw, int *rh, int *nx, int *ny)
{
    const struct g3 *g = v->own;
    (void)w, (void)h, (void)max_tokens;
    *rw = *rh = (int)g->side;
    *nx = *ny = (int)(g->side / g->patch / g->pool);
}

/* ---- the computation ---- */

/* the patches' embeddings: patch i of the normalized picture times the
   patch matrix (float), plus its bias and its position */
struct patch_job {
    const struct g3 *g;
    const float *img;
    float *x;
    uint32_t grid;
};

static void patch_worker(void *arg, int tid, int nt)
{
    struct patch_job *p = arg;
    const struct g3 *g = p->g;
    uint32_t P = g->patch, D = g->dim, n = p->grid * p->grid;
    size_t W = (size_t)p->grid * P, pd = 3 * (size_t)P * P;
    float *pix = malloc(sizeof(float) * pd);
    if (!pix)
        return; /* (the caller's x stays as it was made: zeros) */
    for (uint32_t i = (uint32_t)tid; i < n; i += (uint32_t)nt) {
        uint32_t r = i / p->grid, c = i % p->grid;
        float *q = pix;
        for (uint32_t ch = 0; ch < 3; ch++)
            for (uint32_t yy = 0; yy < P; yy++)
                for (uint32_t xx = 0; xx < P; xx++)
                    *q++ = p->img[((r * P + yy) * W + c * P + xx) * 3 + ch];
        float *x = p->x + (size_t)i * D;
        const float *pos = g->pos + (size_t)i * D;
        for (uint32_t o = 0; o < D; o++) {
            const float *w = g->patch_w + (size_t)o * pd;
            float s = 0;
            for (size_t k = 0; k < pd; k++)
                s += w[k] * pix[k];
            x[o] = s + g->patch_b[o] + pos[o];
        }
    }
    free(pix);
}

static void layer_norm(const struct g3 *g, float *y, const float *x,
                       const float *w, const float *b, uint32_t n)
{
    for (uint32_t i = 0; i < n; i++)
        vk_layer_norm(y + (size_t)i * g->dim, x + (size_t)i * g->dim, w, b,
                      g->dim, g->eps);
}

/* the 64 x 64 patches of x averaged over squares of pool x pool, an RMS
   norm with its weights, the projection: the tokens, malloc'd, or NULL */
static float *project(const struct g3 *g, struct janas_pool *pool,
                      const float *x, uint32_t grid)
{
    uint32_t D = g->dim, k = g->pool, t = grid / k, nt = t * t;
    float *a = calloc((size_t)nt * D, sizeof(float));
    float *res = malloc(sizeof(float) * (size_t)nt * g->proj);
    if (!a || !res) {
        free(a);
        free(res);
        return NULL;
    }
    float inv = 1.0f / (float)(k * k);
    for (uint32_t ty = 0; ty < t; ty++)
        for (uint32_t tx = 0; tx < t; tx++) {
            float *o = a + ((size_t)ty * t + tx) * D;
            for (uint32_t yy = 0; yy < k; yy++)
                for (uint32_t xx = 0; xx < k; xx++) {
                    const float *s =
                        x + ((size_t)(ty * k + yy) * grid + tx * k + xx) * D;
                    for (uint32_t d = 0; d < D; d++)
                        o[d] += s[d];
                }
            for (uint32_t d = 0; d < D; d++)
                o[d] *= inv;
            vk_rms_norm(o, o, g->soft_w, D, g->eps);
        }
    vk_matmul_f16(pool, g->mm, NULL, a, res, g->proj, D, nt, 0);
    free(a);
    return res;
}

/* the normalized square picture to its tokens */
static float *encode_square(const struct g3 *g, struct janas_pool *pool,
                            const float *img)
{
    uint32_t D = g->dim, F = g->ff, grid = g->side / g->patch, n = grid * grid;
    float *x = calloc((size_t)n * D, sizeof(float));
    float *y = malloc(sizeof(float) * (size_t)n * D);
    float *qkv = malloc(sizeof(float) * (size_t)n * 3 * D);
    float *buf = malloc(sizeof(float) * (size_t)n * 2 * D);
    float *h = malloc(sizeof(float) * (size_t)n * F);
    float *res = NULL;
    if (!x || !y || !qkv || !buf || !h)
        goto done;
    struct patch_job pj = {.g = g, .img = img, .x = x, .grid = grid};
    janas_pool_run(pool, patch_worker, &pj);
    float scale = 1.0f / sqrtf((float)(D / g->heads));
    for (uint32_t l = 0; l < g->n_block; l++) {
        const struct g3_layer *L = &g->l[l];
        layer_norm(g, y, x, L->ln1_w, L->ln1_b, n);
        vk_matmul_f16(pool, L->q, L->q_b, y, qkv, D, D, n, 3 * (size_t)D);
        vk_matmul_f16(pool, L->k, L->k_b, y, qkv + D, D, D, n, 3 * (size_t)D);
        vk_matmul_f16(pool, L->v, L->v_b, y, qkv + 2 * (size_t)D, D, D, n,
                      3 * (size_t)D);
        vk_attention(pool, qkv, buf, y, n, D, g->heads, scale);
        vk_matmul_f16(pool, L->o, L->o_b, y, buf, D, D, n, 0);
        for (size_t i = 0; i < (size_t)n * D; i++)
            x[i] += buf[i];
        layer_norm(g, y, x, L->ln2_w, L->ln2_b, n);
        vk_matmul_f16(pool, L->fc1, L->fc1_b, y, h, F, D, n, 0);
        for (size_t i = 0; i < (size_t)n * F; i++)
            h[i] = vk_gelu_tanh(h[i]);
        vk_matmul_f16(pool, L->fc2, L->fc2_b, h, buf, D, F, n, 0);
        for (size_t i = 0; i < (size_t)n * D; i++)
            x[i] += buf[i];
    }
    layer_norm(g, y, x, g->post_w, g->post_b, n);
    res = project(g, pool, y, grid);
done:
    free(x);
    free(y);
    free(qkv);
    free(buf);
    free(h);
    return res;
}

int janas_vg3_encode(struct janas_vision *v, const struct janas_image *im,
                     int max_tokens, struct janas_pool *pool, float **out,
                     int *nx, int *ny, char *err, size_t err_len)
{
    const struct g3 *g = v->own;
    (void)max_tokens;
    *out = NULL;
    int S = (int)g->side;
    struct janas_image rs = {0};
    const struct janas_image *src = im;
    if (im->w != S || im->h != S) {
        if (janas_image_resize_with(im, S, S, JANAS_RESIZE_BILINEAR, &rs) !=
            0) {
            snprintf(err, err_len, "out of memory");
            return -1;
        }
        src = &rs;
    }
    float *img = malloc(sizeof(float) * (size_t)S * (size_t)S * 3), *res = NULL;
    for (size_t i = 0; img && i < (size_t)S * (size_t)S; i++)
        for (int c = 0; c < 3; c++)
            img[i * 3 + (size_t)c] =
                ((float)src->rgb[i * 3 + (size_t)c] / 255.0f - g->mean[c]) /
                g->stdv[c];
    struct janas_pool *own = NULL;
    if (img && (pool || (pool = own = janas_pool_create(1, NULL))))
        res = encode_square(g, pool, img);
    if (own)
        janas_pool_destroy(own);
    free(img);
    if (src == &rs)
        janas_image_free(&rs);
    if (!res) {
        snprintf(err, err_len, "out of memory");
        return -1;
    }
    *out = res;
    *nx = *ny = (int)(g->side / g->patch / g->pool);
    return 0;
}
