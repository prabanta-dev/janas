/* SPDX-License-Identifier: GPL-3.0-or-later
   Copyright (C) 2026 Maurizio Cammalleri */
/*
 * test_yarn.c - YaRN's factors (src/llm/rope_yarn.c) on Aion's numbers,
 * worked out by hand: heads of 128 rotated whole, base 32000, a model
 * trained at 2,048 positions and extended 16 times, betas 32 and 1. The
 * pair that turns 32 times in 2,048 positions is 14.3 and the one that
 * turns once 35.7: pairs up to 14 are left as they were, pairs from 36 on
 * are slowed 16 times, and between them the ramp is a straight line.
 * Against llama.cpp on a model the whole is checked by tests/llm_eval.c.
 */
#include <math.h>
#include <stdio.h>

#include "llm/rope_yarn.h"

static int failures;

#define CHECK(c, ...)                                                          \
    do {                                                                       \
        if (!(c)) {                                                            \
            printf(__VA_ARGS__);                                               \
            printf("\n");                                                      \
            failures++;                                                        \
        }                                                                      \
    } while (0)

int main(void)
{
    float ff[64];
    CHECK(janas_yarn_factors(128, 32000.0f, 16.0f, 2048, 32.0f, 1.0f, ff) == 0,
          "Aion's numbers refused");
    for (int i = 0; i <= 14; i++)
        CHECK(ff[i] == 1.0f, "pair %d: %g, wanted 1 (left as it was)", i,
              ff[i]);
    for (int i = 36; i < 64; i++)
        CHECK(fabsf(ff[i] - 16.0f) < 1e-4f, "pair %d: %g, wanted 16", i, ff[i]);
    /* half way up the ramp: 1 / (1/16 * 1/2 + 1/2) */
    CHECK(fabsf(ff[25] - 1.0f / 0.53125f) < 1e-5f, "pair 25: %g, wanted %g",
          ff[25], 1.0 / 0.53125);
    for (int i = 15; i <= 36; i++)
        CHECK(ff[i] > ff[i - 1], "pair %d: %g, not above pair %d's %g", i,
              ff[i], i - 1, ff[i - 1]);
    CHECK(fabsf(janas_yarn_magnitude(16.0f) - 1.2772589f) < 1e-6f,
          "the magnitude for 16: %g", janas_yarn_magnitude(16.0f));
    /* no extension: nothing changes */
    CHECK(janas_yarn_factors(128, 32000.0f, 1.0f, 2048, 32.0f, 1.0f, ff) == 0,
          "a factor of 1 refused");
    for (int i = 0; i < 64; i++)
        CHECK(ff[i] == 1.0f, "a factor of 1, pair %d: %g", i, ff[i]);
    CHECK(janas_yarn_magnitude(1.0f) == 1.0f, "the magnitude for 1");
    /* numbers that mean nothing */
    CHECK(janas_yarn_factors(128, 32000.0f, 0.5f, 2048, 32.0f, 1.0f, ff) != 0,
          "a factor under 1 taken");
    CHECK(janas_yarn_factors(128, 32000.0f, 16.0f, 0, 32.0f, 1.0f, ff) != 0,
          "a trained context of 0 taken");
    CHECK(janas_yarn_factors(0, 32000.0f, 16.0f, 2048, 32.0f, 1.0f, ff) != 0,
          "no pairs taken");
    CHECK(janas_yarn_factors(128, 32000.0f, 16.0f, 2048, 0.0f, 1.0f, ff) != 0,
          "a beta of 0 taken");
    printf("test_yarn: %s\n", failures ? "FAILED" : "ok");
    return failures ? 1 : 0;
}
