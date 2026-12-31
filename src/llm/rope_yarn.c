/* SPDX-License-Identifier: GPL-3.0-or-later
   Copyright (C) 2026 Maurizio Cammalleri */
/*
 * rope_yarn.c - YaRN's scaling of the rotation (rope_yarn.h).
 */
#include "rope_yarn.h"

#include <math.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

/* the pair (as a real number) that turns `turns` times in orig positions */
static double pair_of(uint32_t n_rot, float base, uint32_t orig, float turns)
{
    return (double)n_rot * log(orig / ((double)turns * 2.0 * M_PI)) /
           (2.0 * log((double)base));
}

int janas_yarn_factors(uint32_t n_rot, float base, float s, uint32_t orig,
                       float beta_fast, float beta_slow, float *ff)
{
    if (n_rot < 2 || !(base > 1.0f) || !(s >= 1.0f) || !orig ||
        !(beta_fast > 0) || !(beta_slow > 0))
        return -1;
    float low = floorf((float)pair_of(n_rot, base, orig, beta_fast)),
          high = ceilf((float)pair_of(n_rot, base, orig, beta_slow));
    if (low < 0)
        low = 0;
    if (high > (float)(n_rot - 1))
        high = (float)(n_rot - 1);
    float gap = high - low < 0.001f ? 0.001f : high - low, fs = 1.0f / s;
    for (uint32_t i = 0; i < n_rot / 2; i++) {
        float y = ((float)i - low) / gap;
        float ramp = 1.0f - (y < 0 ? 0 : y > 1 ? 1 : y);
        ff[i] = 1.0f / (fs * (1.0f - ramp) + ramp);
    }
    return 0;
}

float janas_yarn_magnitude(float s)
{
    return 1.0f + 0.1f * logf(s);
}
