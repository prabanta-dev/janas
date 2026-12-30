/* SPDX-License-Identifier: GPL-3.0-or-later
   Copyright (C) 2026 Maurizio Cammalleri */
/*
 * dflash_parts.h - the parts of a DFlash-2 drafter (model_dflash.c) that
 * are arithmetic alone: the convolution along a block, the candidates of a
 * row of logits, a draft's chance from its scores.
 */
#ifndef JANAS_LLM_DFLASH_PARTS_H
#define JANAS_LLM_DFLASH_PARTS_H

#include <stddef.h>
#include <stdint.h>

/*
 * The least temperature a draft's chance is computed at. A draft survives
 * when the model's own choice is the same token: sampled at temperature T
 * that happens with the softmax's probability at T, and a greedy reply
 * (T = 0) takes the best token whatever its margin, which no temperature
 * says. At 1 the chances of a greedy reply came out at 0.14-0.64 for drafts
 * taken 87 times in 100, and the planner asked for one draft a block; at
 * 0.25 and at 0.1 it asked for the same seven (Muse-Glimmer 1.5, 29 Dec
 * 2026). The planner's own record of what each chance was worth corrects
 * the rest.
 */
#define JANAS_DFL_MIN_T 0.25f

/* A convolution's shape: rows of width channels, kernel taps, the
   channels in groups of group (width a multiple of it). */
struct janas_dfl_conv_shape {
    uint32_t width, kernel, group;
};

/*
 * The convolution along a block of n rows (in and out, n x width):
 *
 *   out[t][c] = sum over tap < kernel of
 *               (dyn[t][c / group, tap, side] + base[c, tap, side])
 *               x in[t - tap][c]
 *
 * rows before the block's first being zero. dyn: n rows of 2 x kernel x
 * (width / group) weights of the row's own, a group's first, then the tap,
 * then the side; base: width x kernel x 2, the same order. side 0: the way
 * into a sublayer, 1: the way out. out must not be in.
 */
void janas_dfl_conv(const struct janas_dfl_conv_shape *s, const float *in,
                    const float *dyn, const float *base, int side, uint32_t n,
                    float *out);

/* The k largest of l (n of them, k <= n): their indices in id, the largest
   first; of two equal the lower index first. */
void janas_dfl_top(const float *l, uint32_t n, uint32_t k, uint32_t *id);

/* A draft's chance from the scores of its k candidates, best the chosen
   one: the softmax's probability at temperature T, JANAS_DFL_MIN_T at
   least. */
float janas_dfl_chance(const float *score, uint32_t k, uint32_t best, float T);

/* One of the k candidates drawn with the softmax's probabilities at
   temperature T (JANAS_DFL_MIN_T at least), which are written to probs;
   the random sequence at *rng goes one step on. */
uint32_t janas_dfl_draw(const float *score, uint32_t k, float T, uint64_t *rng,
                        float *probs);

#endif
