/* SPDX-License-Identifier: GPL-3.0-or-later
   Copyright (C) 2026 Maurizio Cammalleri */
/*
 * vision_vit.h - the blocks of a plain ViT (vision_vit.c), shared by the
 * encoders whose files tools/mmproj2jns.c writes (Muse-Glimmer's,
 * vision_glim.c; Pixtral's, vision_pixtral.c): a norm, attention with
 * separate q, k and v and a rotary embedding of the patch's two positions,
 * a norm, a feed-forward; each with its residual. The models compute in
 * bfloat16: what enters a product is rounded to it first, the sums are
 * float. With float throughout, a few tokens of Muse-Glimmer's 50 blocks
 * come out far from what the model's own arithmetic gives (a least cosine
 * of 0.92 against llama.cpp's graph, which rounds the same way, 0.99 with
 * the rounding - as far as that graph is from itself with another
 * attention kernel). Their matrices are kept as the checkpoint has them (a
 * row an output), which is how vision_kernels.c's products by rows read
 * them: nothing is copied at open.
 */
#ifndef JANAS_LLM_VISION_VIT_H
#define JANAS_LLM_VISION_VIT_H

#include <stdint.h>

struct janas_pool;
struct janas_vision;

#define VIT_MAX_BLOCKS 64

/* the feed-forward: down(gelu(up x)), exact GELU, or
   down(silu(gate x) * up x) */
enum { VIT_GELU_ERF = 0, VIT_SWIGLU = 1 };

struct vit_layer {
    const float *ln1_w, *ln1_b, *ln2_w, *ln2_b; /* b NULL: an RMS norm */
    const float *q_b, *k_b, *v_b, *o_b, *up_b, *down_b; /* NULL: none */
    const uint16_t *q, *k, *v, *o, *up, *down, *gate;   /* a row an output */
};

struct janas_vit {
    uint32_t n_block, dim, ff, heads;
    float eps;
    int rms;    /* the norms: 0 LayerNorm with a bias, 1 RMS */
    int act;    /* VIT_GELU_ERF, VIT_SWIGLU */
    int biases; /* the linears have biases */
    struct vit_layer l[VIT_MAX_BLOCKS];
};

/* A tensor of the file by name: floats (cols 0: a vector of rows numbers)
   or a bfloat16 matrix of rows rows of cols numbers (float when as_float),
   or NULL. */
const void *janas_vit_tensor(struct janas_vision *v, const char *name,
                             uint64_t rows, uint64_t cols, int as_float);
/* The blocks' tensors (v.blk.<n>.*) found: NULL, or why not. The sizes and
   kinds of t are the caller's to set first. */
const char *janas_vit_load(struct janas_vision *v, struct janas_vit *t);

/* The rotary table of one token, hd floats (cos, sin of each pair): the
   first half of a head turns with pos_a, the second with pos_b, the
   second's angles times scale_b. */
void janas_vit_rope(float *rot, uint32_t hd, float pos_a, float pos_b,
                    float base, float scale_b);
/* y = norm(x) with the encoder's kind of norm, n rows of dim */
void janas_vit_norm(const struct janas_vit *t, float *y, const float *x,
                    const float *w, const float *b, uint32_t n);

/* The blocks over x (n tokens of dim, in place). rot: n rotary tables.
   runs (NULL: none): the lengths of the windows the tokens are grouped
   in, n_runs of them; a block attends within its window only, except
   every global_every-th and the last, which attend to all. 0, or -1 on
   memory. */
int janas_vit_run(const struct janas_vit *t, struct janas_pool *pool, float *x,
                  uint32_t n, const float *rot, const uint32_t *runs,
                  uint32_t n_runs, uint32_t global_every);

#endif
