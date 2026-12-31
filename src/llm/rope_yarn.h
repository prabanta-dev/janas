/* SPDX-License-Identifier: GPL-3.0-or-later
   Copyright (C) 2026 Maurizio Cammalleri */
/*
 * rope_yarn.h - YaRN's scaling of the rotation (Peng et al., "YaRN:
 * Efficient Context Window Extension of Large Language Models", 2023), as
 * llama.cpp applies it to a model whose file says rope.scaling.type
 * "yarn".
 *
 * A model trained at orig positions and extended s times keeps its fast
 * pairs as they were and slows its slow ones s times, with a ramp between:
 * the angle of pair i is the plain one times 1 / s + (1 - 1 / s) r_i, r_i
 * going from 1 to 0 between the pair that turns beta_fast times in orig
 * positions and the one that turns beta_slow times (rounded outwards). The
 * rotated numbers are then 1 + 0.1 ln s times as large.
 */
#ifndef JANAS_LLM_ROPE_YARN_H
#define JANAS_LLM_ROPE_YARN_H

#include <stdint.h>

/*
 * What each of the n_rot / 2 pairs' angles is divided by (1 for a pair
 * left as it was, s for one fully slowed), into ff. base: the rotation's
 * frequency base. Returns 0, or -1 for numbers out of range.
 */
int janas_yarn_factors(uint32_t n_rot, float base, float s, uint32_t orig,
                       float beta_fast, float beta_slow, float *ff);

/* What cosines and sines are multiplied by. */
float janas_yarn_magnitude(float s);

#endif
