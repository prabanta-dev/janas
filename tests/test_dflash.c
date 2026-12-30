/* SPDX-License-Identifier: GPL-3.0-or-later
   Copyright (C) 2026 Maurizio Cammalleri */
/*
 * test_dflash.c - a DFlash-2 drafter's arithmetic (dflash_parts.h): the
 * convolution along a block against the sums written out by hand - a row
 * reads the row before it, the first row nothing before it, each side its
 * own weights, a group's channels the same weight of the row's own - the
 * largest logits in order, and a draft's chance at a temperature, the
 * least one for a greedy reply.
 */
#include <math.h>
#include <stdio.h>

#include "llm/dflash_parts.h"

static int failures;

static void near(const char *what, float got, float want)
{
    if (fabsf(got - want) > 1e-5f * (1.0f + fabsf(want))) {
        printf("%s: %g, wanted %g\n", what, (double)got, (double)want);
        failures++;
    }
}

/* 4 channels in 2 groups, 2 taps, 3 rows */
static void test_conv(void)
{
    struct janas_dfl_conv_shape s = {.width = 4, .kernel = 2, .group = 2};
    float in[3][4] = {{1, 2, 3, 4}, {5, 6, 7, 8}, {9, 10, 11, 12}};
    /* dyn[t]: [side][tap][group], 2 x 2 x 2 a row */
    float dyn[3][8], base[16], out[3][4];
    for (int t = 0; t < 3; t++)
        for (int i = 0; i < 8; i++)
            dyn[t][i] = 0.1f * (float)(t + 1) + 0.01f * (float)i;
    /* base: [side][tap][channel] */
    for (int i = 0; i < 16; i++)
        base[i] = 1.0f + (float)i;
    for (int side = 0; side < 2; side++) {
        janas_dfl_conv(&s, &in[0][0], &dyn[0][0], base, side, 3, &out[0][0]);
        for (int t = 0; t < 3; t++)
            for (int c = 0; c < 4; c++) {
                float want = 0;
                for (int tap = 0; tap < 2 && tap <= t; tap++)
                    want += (dyn[t][(side * 2 + tap) * 2 + c / 2] +
                             base[(side * 2 + tap) * 4 + c]) *
                            in[t - tap][c];
                char what[64];
                snprintf(what, sizeof what, "conv side %d row %d channel %d",
                         side, t, c);
                near(what, out[t][c], want);
            }
    }
    /* the first row by itself: the tap on the row before adds nothing */
    janas_dfl_conv(&s, &in[0][0], &dyn[0][0], base, 0, 1, &out[0][0]);
    near("the first row alone", out[0][0], (dyn[0][0] + base[0]) * 1.0f);
}

static void test_top(void)
{
    float l[8] = {0.5f, 3.0f, -1.0f, 3.0f, 7.0f, 0.0f, 2.0f, 6.5f};
    uint32_t id[3];
    janas_dfl_top(l, 8, 3, id);
    /* of the two 3.0 the lower index; 7, 6.5, then the first 3 */
    if (id[0] != 4 || id[1] != 7 || id[2] != 1) {
        printf("top 3: %u %u %u, wanted 4 7 1\n", id[0], id[1], id[2]);
        failures++;
    }
    uint32_t all[8];
    janas_dfl_top(l, 8, 8, all);
    for (int i = 1; i < 8; i++)
        if (l[all[i]] > l[all[i - 1]]) {
            printf("top 8 not in order at %d\n", i);
            failures++;
        }
}

static void test_chance(void)
{
    float sc[3] = {2.0f, 1.0f, 0.0f};
    double e1 = 1.0 + exp(-1.0) + exp(-2.0);
    near("chance at 1", janas_dfl_chance(sc, 3, 0, 1.0f), (float)(1.0 / e1));
    /* a greedy reply: the least temperature, not a division by zero */
    double e0 = 1.0 + exp(-1.0 / JANAS_DFL_MIN_T) + exp(-2.0 / JANAS_DFL_MIN_T);
    near("chance, greedy", janas_dfl_chance(sc, 3, 0, 0.0f), (float)(1.0 / e0));
    near("one candidate", janas_dfl_chance(sc, 1, 0, 0.0f), 1.0f);
    if (!(janas_dfl_chance(sc, 3, 0, 0.0f) >
          janas_dfl_chance(sc, 3, 0, 1.0f))) {
        printf("a lower temperature did not sharpen the chance\n");
        failures++;
    }
}

int main(void)
{
    test_conv();
    test_top();
    test_chance();
    printf("test_dflash: %s\n", failures ? "FAILED" : "ok");
    return failures ? 1 : 0;
}
