/* SPDX-License-Identifier: GPL-3.0-or-later
   Copyright (C) 2026 Maurizio Cammalleri */
/*
 * test_route_sigmoid.c - MiniCPM5's routing of one token (route.c
 * janas_route_sigmoid) against the same in double precision: the experts
 * are the k largest of sigmoid(logit) + bias, the first of equals - the
 * bias moves the choice and not the weights - and the weights are the
 * chosen sigmoids over their sum, times the scale; a sum under 2^-14 is
 * taken as 2^-14. The GPU's shader is held to these bits by
 * tests/test_gpu_router.c.
 */
#include <math.h>
#include <stdio.h>
#include <string.h>

#include "llm/route.h"

static int failures;

#define CHECK(c, ...)                                                          \
    do {                                                                       \
        if (!(c)) {                                                            \
            printf(__VA_ARGS__);                                               \
            printf("\n");                                                      \
            failures++;                                                        \
        }                                                                      \
    } while (0)

static double sig(double x)
{
    return 1.0 / (1.0 + exp(-x));
}

int main(void)
{
    enum { NE = 8, K = 3 };
    const float scale = 3.66f;
    /* expert 6's logit is the largest, expert 1's bias makes it first of
       the choice with the smallest score; 2 and 5 tie, the lower wins */
    const float r[NE] = {-1.0f, -3.0f, 0.5f, -2.0f, 0.0f, 0.5f, 2.0f, -0.5f};
    const float bias[NE] = {0, 5.0f, 0, 0, 0, 0, 0, 0};
    uint32_t ids[K];
    float w[K];
    janas_route_sigmoid(r, bias, NE, K, scale, ids, w);
    CHECK(ids[0] == 1 && ids[1] == 6 && ids[2] == 2,
          "the choice: %u %u %u, wanted 1 6 2", ids[0], ids[1], ids[2]);
    double sum = sig(-3.0) + sig(2.0) + sig(0.5), tot = 0;
    const double want[K] = {sig(-3.0) / sum * scale, sig(2.0) / sum * scale,
                            sig(0.5) / sum * scale};
    for (int i = 0; i < K; i++) {
        CHECK(fabs(w[i] - want[i]) <= 2e-6 * want[i] + 1e-9,
              "weight %d: %.9g, wanted %.9g", i, w[i], want[i]);
        tot += w[i];
    }
    CHECK(fabs(tot - scale) <= 1e-5, "the weights' sum %.9g, wanted %g", tot,
          scale);
    /* every score next to nothing: the sum is taken as 2^-14, the weights
       stay finite and small */
    float low[NE], none[NE] = {0};
    for (int e = 0; e < NE; e++)
        low[e] = -40.0f;
    janas_route_sigmoid(low, none, NE, K, scale, ids, w);
    CHECK(ids[0] == 0 && ids[1] == 1 && ids[2] == 2,
          "equal scores: %u %u %u, wanted the first three", ids[0], ids[1],
          ids[2]);
    for (int i = 0; i < K; i++)
        CHECK(isfinite(w[i]) && w[i] >= 0 && w[i] < 1e-9f,
              "a weight of a vanishing score: %g", w[i]);
    printf("test_route_sigmoid: %s\n", failures ? "FAILED" : "ok");
    return failures ? 1 : 0;
}
