/* SPDX-License-Identifier: GPL-3.0-or-later
   Copyright (C) 2026 Maurizio Cammalleri */
/*
 * route.c - a mixture's routing of one token (route.h).
 */
#include "route.h"

#include <math.h>

#include "vmath.h"

/* the largest of r not yet taken (taken[e] set), the first of equals */
static uint32_t largest(const float *r, uint32_t ne, const uint8_t *taken)
{
    uint32_t best = UINT32_MAX;
    for (uint32_t e = 0; e < ne; e++)
        if (!taken[e] && (best == UINT32_MAX || r[e] > r[best]))
            best = e;
    return best;
}

void janas_route_topk(const float *r, uint32_t ne, uint32_t k, uint32_t *ids,
                      float *w)
{
    uint8_t taken[4096] = {0}; /* n_expert <= 4096, checked at load */
    float mx = r[0];
    for (uint32_t e = 1; e < ne; e++)
        mx = r[e] > mx ? r[e] : mx;
    float wsum = 0.0f;
    for (uint32_t i = 0; i < k; i++) {
        uint32_t best = largest(r, ne, taken);
        taken[best] = 1;
        ids[i] = best;
        w[i] = janas_exp_det(r[best] - mx);
        wsum += w[i];
    }
    float inv = janas_recip_det(wsum);
    for (uint32_t i = 0; i < k; i++)
        w[i] = w[i] * inv;
}

void janas_route_sigmoid(const float *r, const float *bias, uint32_t ne,
                         uint32_t k, float scale, uint32_t *ids, float *w)
{
    janas_route_sigmoid_groups(r, bias, ne, k, scale, 1, 1, ids, w);
}

void janas_route_sigmoid_groups(const float *r, const float *bias, uint32_t ne,
                                uint32_t k, float scale, uint32_t groups,
                                uint32_t groups_used, uint32_t *ids, float *w)
{
    uint8_t taken[4096] = {0}; /* n_expert <= 4096, checked at load */
    float p[4096], sel[4096];
    for (uint32_t e = 0; e < ne; e++) {
        p[e] = janas_sigmoid_det(r[e]);
        sel[e] = p[e] + bias[e];
    }
    if (groups > 1) {
        /* a group's score: its two largest choices' sum; the experts of
           the groups not among the groups_used best are out */
        uint32_t per = ne / groups;
        float gs[4096];
        uint8_t gtaken[4096] = {0};
        for (uint32_t g = 0; g < groups; g++) {
            uint8_t none[4096] = {0};
            const float *s = sel + (size_t)g * per;
            uint32_t a = largest(s, per, none);
            none[a] = 1;
            gs[g] = s[a] + s[largest(s, per, none)];
        }
        for (uint32_t i = 0; i < groups_used; i++)
            gtaken[largest(gs, groups, gtaken)] = 1;
        for (uint32_t e = 0; e < ne; e++)
            taken[e] = !gtaken[e / per];
    }
    float wsum = 0.0f;
    for (uint32_t i = 0; i < k; i++) {
        uint32_t best = largest(sel, ne, taken);
        taken[best] = 1;
        ids[i] = best;
        w[i] = p[best];
        wsum += w[i];
    }
    if (wsum < 6.103515625e-5f)
        wsum = 6.103515625e-5f;
    for (uint32_t i = 0; i < k; i++)
        w[i] = w[i] / wsum * scale;
}
