/* SPDX-License-Identifier: GPL-3.0-or-later
   Copyright (C) 2026 Maurizio Cammalleri */
/*
 * dflash_parts.c - a DFlash-2 drafter's arithmetic (see dflash_parts.h).
 */
#include "dflash_parts.h"

#include "vmath.h"

void janas_dfl_conv(const struct janas_dfl_conv_shape *s, const float *in,
                    const float *dyn, const float *base, int side, uint32_t n,
                    float *out)
{
    uint32_t dm = s->width, K = s->kernel, gs = s->group, G = dm / gs;
    size_t per_row = (size_t)2 * K * G;
    for (uint32_t t = 0; t < n; t++) {
        float *o = out + (size_t)t * dm;
        for (uint32_t tap = 0; tap < K && tap <= t; tap++) {
            size_t at = tap + (size_t)K * (uint32_t)side;
            const float *v = in + (size_t)(t - tap) * dm;
            const float *d = dyn + (size_t)t * per_row + (size_t)G * at;
            const float *b = base + (size_t)dm * at;
            for (uint32_t c = 0; c < dm; c++) {
                float term = (d[c / gs] + b[c]) * v[c];
                o[c] = tap ? o[c] + term : term;
            }
        }
    }
}

void janas_dfl_top(const float *l, uint32_t n, uint32_t k, uint32_t *id)
{
    uint32_t have = 0;
    for (uint32_t i = 0; i < n; i++) {
        if (have == k && !(l[i] > l[id[k - 1]]))
            continue;
        uint32_t at = have < k ? have++ : k - 1;
        while (at > 0 && l[i] > l[id[at - 1]]) {
            id[at] = id[at - 1];
            at--;
        }
        id[at] = i;
    }
}

uint32_t janas_dfl_draw(const float *score, uint32_t k, float T, uint64_t *rng,
                        float *probs)
{
    if (!(T > JANAS_DFL_MIN_T))
        T = JANAS_DFL_MIN_T;
    uint32_t top = 0;
    for (uint32_t i = 1; i < k; i++)
        if (score[i] > score[top])
            top = i;
    double sum = 0.0;
    for (uint32_t i = 0; i < k; i++)
        sum += probs[i] = (float)janas_exp_det((score[i] - score[top]) / T);
    for (uint32_t i = 0; i < k; i++)
        probs[i] = (float)(probs[i] / sum);
    /* splitmix64: one step, a number in [0, 1) */
    uint64_t z = (*rng += 0x9e3779b97f4a7c15ull);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    double u = (double)((z ^ (z >> 31)) >> 11) * 0x1.0p-53;
    for (uint32_t i = 0; i + 1 < k; i++)
        if ((u -= probs[i]) < 0)
            return i;
    return k - 1;
}

float janas_dfl_chance(const float *score, uint32_t k, uint32_t best, float T)
{
    if (!(T > JANAS_DFL_MIN_T))
        T = JANAS_DFL_MIN_T;
    double sum = 0.0;
    for (uint32_t i = 0; i < k; i++)
        sum += janas_exp_det((score[i] - score[best]) / T);
    return (float)(1.0 / sum);
}
