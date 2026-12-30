/* SPDX-License-Identifier: GPL-3.0-or-later
   Copyright (C) 2026 Maurizio Cammalleri */
/*
 * test_sample.c - the sampler's random sequence: the same seed draws the
 * same tokens, and going back n draws (janas_sampler_rewind) draws the last
 * n again, as a reply cut short after a speculative pass needs; at
 * temperature 0 the most likely token, going back or not. llama.cpp's
 * chain (struct janas_sample_more): Janas's order asked as stages draws
 * what the plain draw does; DRY, the repetition penalty and top-n-sigma
 * change what they should; mirostat and XTC draw again the same after a
 * rewind; the stages' names read as llama.cpp writes them. A drafter's
 * proposal (janas_sampler_propose): the tokens picked with it are
 * distributed as those picked without, whatever it proposes, and its draft
 * is taken as often as the two distributions agree.
 */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "llm/sample.h"

static int failures;

#define CHECK(c, ...)                                                          \
    do {                                                                       \
        if (!(c)) {                                                            \
            printf(__VA_ARGS__);                                               \
            printf("\n");                                                      \
            failures++;                                                        \
        }                                                                      \
    } while (0)

#define NV 64
#define DRAWS 40

/* logits spread enough that the draws vary */
static void fill(float *lg, int step)
{
    for (int i = 0; i < NV; i++)
        lg[i] = (float)((i * 7 + step * 13) % NV) / 16.0f;
}

static void picks(struct janas_sampler *s, int from, int n, int32_t *out)
{
    float lg[NV];
    for (int i = 0; i < n; i++) {
        fill(lg, from + i);
        out[i] = janas_sampler_pick(s, lg, NULL);
    }
}

/* the most likely of a row where t is best, to build a history */
static void force(struct janas_sampler *s, int32_t t)
{
    float lg[NV] = {0};
    lg[t] = 50;
    janas_sampler_pick(s, lg, NULL);
}

static void chain(void)
{
    /* Janas's order asked as stages: the plain draw's tokens, at a
       temperature of 1 (where 1/t and x t are the same numbers) */
    struct janas_sampler *a = janas_sampler_create(NV);
    struct janas_sampler *b = janas_sampler_create(NV);
    struct janas_sample_params pa = {
        .temperature = 1.0f, .top_k = 10, .top_p = 0.9f, .min_p = 0.05f};
    struct janas_sample_params pb = pa;
    pb.more.n_stage =
        janas_sample_stages("top_k;temperature;top_p;min_p", pb.more.stage,
                            JANAS_SAMPLE_MAX_STAGES);
    CHECK(pb.more.n_stage == 4, "stages: %d", pb.more.n_stage);
    janas_sampler_set(a, &pa, 777);
    janas_sampler_set(b, &pb, 777);
    int32_t ta[DRAWS], tb[DRAWS];
    picks(a, 0, DRAWS, ta);
    picks(b, 0, DRAWS, tb);
    int same = 1;
    for (int i = 0; i < DRAWS; i++)
        same &= ta[i] == tb[i];
    CHECK(same, "Janas's order as stages draws other tokens than the plain");

    /* mirostat 2, typical, XTC and the dynamic temperature: a rewind
       draws the same again */
    struct janas_sample_params pm = {.temperature = 0.8f, .top_k = 40};
    pm.more.mirostat = 2;
    pm.more.mirostat_tau = 3;
    pm.more.mirostat_eta = 0.2f;
    struct janas_sample_params px = {.temperature = 1.0f, .top_k = 30};
    px.more.typical_p = 0.9f;
    px.more.xtc_probability = 0.5f;
    px.more.xtc_threshold = 0.05f;
    px.more.dynatemp_range = 0.5f;
    const struct janas_sample_params *both[2] = {&pm, &px};
    for (int v = 0; v < 2; v++) {
        janas_sampler_set(a, both[v], 99);
        janas_sampler_mark(a);
        int32_t first[DRAWS], again[DRAWS];
        picks(a, 0, DRAWS, first);
        janas_sampler_rewind(a, 10);
        picks(a, DRAWS - 10, 10, again);
        int ok = 1, valid = 1;
        for (int i = 0; i < 10; i++)
            ok &= again[i] == first[DRAWS - 10 + i];
        for (int i = 0; i < DRAWS; i++)
            valid &= first[i] >= 0 && first[i] < NV;
        CHECK(ok && valid, "%s: the draws after a rewind differ",
              v ? "typical, XTC, dynamic temperature" : "mirostat 2");
    }

    /* DRY: after 1 2 3 1 2, a 3 would go on repeating a run of two */
    struct janas_sample_params pd = {0};
    pd.more.dry_multiplier = 0.8f;
    pd.more.dry_base = 1.75f;
    pd.more.dry_allowed = 2;
    janas_sampler_set(a, &pd, 1);
    janas_sampler_mark(a);
    force(a, 1), force(a, 2), force(a, 3), force(a, 1), force(a, 2);
    float lg[NV] = {0};
    lg[3] = 1.0f, lg[4] = 0.5f;
    int32_t t = janas_sampler_pick(a, lg, NULL);
    CHECK(t == 4, "DRY: picked %d, not 4", t);
    pd.more.dry_multiplier = 0;
    janas_sampler_set(a, &pd, 1);
    janas_sampler_mark(a);
    force(a, 1), force(a, 2), force(a, 3), force(a, 1), force(a, 2);
    t = janas_sampler_pick(a, lg, NULL);
    CHECK(t == 3, "without DRY: picked %d, not 3", t);

    /* the repetition penalty, over the last two tokens alone */
    struct janas_sample_params pr = {0};
    pr.more.repeat = 1.5f;
    pr.more.last_n = 2;
    janas_sampler_set(a, &pr, 1);
    janas_sampler_mark(a);
    force(a, 5);
    memset(lg, 0, sizeof lg);
    lg[5] = 2.0f, lg[6] = 1.5f;
    t = janas_sampler_pick(a, lg, NULL);
    CHECK(t == 6, "repeat penalty: picked %d, not 6", t);
    force(a, 7), force(a, 8); /* 5 out of the window */
    t = janas_sampler_pick(a, lg, NULL);
    CHECK(t == 5, "repeat penalty past its window: picked %d, not 5", t);

    /* top-n-sigma: one logit far above the rest leaves it alone */
    struct janas_sample_params ps = {.temperature = 1.5f};
    ps.more.top_n_sigma = 1;
    janas_sampler_set(a, &ps, 5);
    int alone = 1;
    for (int i = 0; i < 20; i++) {
        for (int j = 0; j < NV; j++)
            lg[j] = (float)(j % 3) * 0.1f;
        lg[17] = 9;
        alone &= janas_sampler_pick(a, lg, NULL) == 17;
    }
    CHECK(alone, "top-n-sigma kept more than the one far above");

    /* the stages' names */
    uint8_t st[JANAS_SAMPLE_MAX_STAGES];
    CHECK(janas_sample_stages("edskypmxt", st, JANAS_SAMPLE_MAX_STAGES) == 9 &&
              st[0] == JANAS_STAGE_PENALTIES &&
              st[8] == JANAS_STAGE_TEMPERATURE,
          "the letters edskypmxt");
    CHECK(janas_sample_stages("top_k, top_p;min_p temperature", st,
                              JANAS_SAMPLE_MAX_STAGES) == 4 &&
              st[1] == JANAS_STAGE_TOP_P,
          "names separated three ways");
    CHECK(janas_sample_stages("dry", st, JANAS_SAMPLE_MAX_STAGES) == 1 &&
              st[0] == JANAS_STAGE_DRY,
          "dry is a name, not d r y");
    CHECK(janas_sample_stages("top_k;bogus", st, JANAS_SAMPLE_MAX_STAGES) < 0,
          "an unknown stage accepted");
    janas_sampler_destroy(a);
    janas_sampler_destroy(b);
}

/* ---- a drafter's proposal (janas_sampler_propose) ---- */

#define MANY 200000

static uint64_t lcg = 88172645463325252ULL;

static double uniform(void)
{
    lcg ^= lcg << 13, lcg ^= lcg >> 7, lcg ^= lcg << 17;
    return (double)(lcg >> 11) * 0x1.0p-53;
}

static int32_t draw_from(const int32_t *id, const float *q, uint32_t n)
{
    double u = uniform();
    for (uint32_t i = 0; i + 1 < n; i++)
        if ((u -= q[i]) < 0)
            return id[i];
    return id[n - 1];
}

/* Tokens picked with drafts drawn from q against tokens picked without:
   the two must be distributed alike, whatever q; returns how often the
   draft was the token. */
static double proposed_alike(const char *what,
                             const struct janas_sample_params *sp,
                             const int32_t *id, const float *q, uint32_t n)
{
    static uint32_t plain[NV], with[NV];
    memset(plain, 0, sizeof plain);
    memset(with, 0, sizeof with);
    struct janas_sampler *a = janas_sampler_create(NV);
    struct janas_sampler *b = janas_sampler_create(NV);
    janas_sampler_set(a, sp, 99);
    janas_sampler_set(b, sp, 4242);
    float lg[NV];
    fill(lg, 3);
    uint32_t taken = 0;
    for (int i = 0; i < MANY; i++) {
        /* the mark: no history, so the penalties' state stays out of it */
        janas_sampler_mark(a);
        janas_sampler_mark(b);
        int32_t ta = janas_sampler_pick(a, lg, NULL);
        int32_t draft = draw_from(id, q, n);
        janas_sampler_propose(b, draft, id, q, n);
        int32_t tb = janas_sampler_pick(b, lg, NULL);
        if (ta < 0 || tb < 0 || ta >= NV || tb >= NV) {
            CHECK(0, "%s: a pick out of the vocabulary", what);
            break;
        }
        plain[ta]++;
        with[tb]++;
        taken += tb == draft;
    }
    for (int t = 0; t < NV; t++) {
        /* five deviations of the difference of two counts, and a little */
        double tol = 5.0 * sqrt((double)plain[t] + (double)with[t]) + 8.0;
        CHECK(fabs((double)plain[t] - (double)with[t]) <= tol,
              "%s: token %d picked %u times without the proposal, %u with",
              what, t, plain[t], with[t]);
    }
    janas_sampler_destroy(a);
    janas_sampler_destroy(b);
    return (double)taken / MANY;
}

static void proposal(void)
{
    float lg[NV], p[NV];
    fill(lg, 3);
    double sum = 0;
    for (int i = 0; i < NV; i++)
        sum += exp(lg[i]);
    for (int i = 0; i < NV; i++)
        p[i] = (float)(exp(lg[i]) / sum);
    /* the six likeliest tokens of that row (logits 63/16 down to 58/16) */
    int32_t top[6];
    float q6[6], qsum = 0;
    for (int k = 0; k < 6; k++) {
        int best = -1;
        for (int i = 0; i < NV; i++) {
            int used = 0;
            for (int j = 0; j < k; j++)
                used |= top[j] == i;
            if (!used && (best < 0 || lg[i] > lg[best]))
                best = i;
        }
        top[k] = best;
        qsum += q6[k] = (float)exp(2.0 * lg[best]); /* sharper than p */
    }
    for (int k = 0; k < 6; k++)
        q6[k] /= qsum;
    const struct janas_sample_params warm = {.temperature = 1.0f};
    double rate = proposed_alike("six sharp candidates", &warm, top, q6, 6);
    /* how often the draft is taken: the sum of min(p, q) */
    double agree = 0;
    for (int k = 0; k < 6; k++)
        agree += p[top[k]] < q6[k] ? p[top[k]] : q6[k];
    CHECK(fabs(rate - agree) < 0.01,
          "six sharp candidates: the draft taken %.4f of the times, not %.4f",
          rate, agree);
    /* candidates the sampler itself has cut: never taken, and no harm */
    const struct janas_sample_params cut = {
        .temperature = 0.7f, .top_k = 4, .top_p = 0.9f};
    proposed_alike("candidates the sampler cut", &cut, top, q6, 6);
    /* the chain's own draw */
    struct janas_sample_params ch = {.temperature = 1.0f, .top_k = 12};
    ch.more.n_stage =
        janas_sample_stages("top_k;temperature;top_p;min_p", ch.more.stage,
                            JANAS_SAMPLE_MAX_STAGES);
    proposed_alike("the chain", &ch, top, q6, 6);
    /* the drafter's probabilities the sampler's own: always the draft */
    int32_t all[NV];
    for (int i = 0; i < NV; i++)
        all[i] = i;
    rate = proposed_alike("the sampler's own probabilities", &warm, all, p, NV);
    CHECK(rate > 0.999, "the sampler's own probabilities: taken %.4f", rate);

    /* one step of the sequence a pick, proposal or not, and the same
       token again after going back */
    struct janas_sampler *a = janas_sampler_create(NV);
    struct janas_sampler *b = janas_sampler_create(NV);
    janas_sampler_set(a, &warm, 5);
    janas_sampler_set(b, &warm, 5);
    janas_sampler_propose(a, top[1], top, q6, 6);
    int32_t first = janas_sampler_pick(a, lg, NULL);
    janas_sampler_pick(b, lg, NULL);
    int32_t ta[8], tb[8];
    picks(a, 10, 8, ta);
    picks(b, 10, 8, tb);
    for (int i = 0; i < 8; i++)
        CHECK(ta[i] == tb[i], "after a proposal, draw %d: %d against %d", i,
              ta[i], tb[i]);
    janas_sampler_rewind(a, 9);
    janas_sampler_propose(a, top[1], top, q6, 6);
    CHECK(janas_sampler_pick(a, lg, NULL) == first,
          "a proposed pick is another after going back");
    /* a greedy pick takes no proposal */
    const struct janas_sample_params cold = {.temperature = 0.0f};
    janas_sampler_set(a, &cold, 5);
    janas_sampler_propose(a, top[5], top, q6, 6);
    CHECK(janas_sampler_pick(a, lg, NULL) == top[0],
          "a greedy pick took a draft");
    janas_sampler_destroy(a);
    janas_sampler_destroy(b);
}

int main(void)
{
    alarm(60);
    struct janas_sampler *a = janas_sampler_create(NV);
    struct janas_sampler *b = janas_sampler_create(NV);
    if (!a || !b) {
        printf("test_sample: out of memory\n");
        return 1;
    }
    const struct janas_sample_params warm = {.temperature = 1.0f};
    janas_sampler_set(a, &warm, 12345);
    janas_sampler_set(b, &warm, 12345);
    int32_t ta[DRAWS], tb[DRAWS], again[DRAWS];
    picks(a, 0, DRAWS, ta);
    picks(b, 0, DRAWS, tb);
    int differ = 0;
    for (int i = 0; i < DRAWS; i++) {
        CHECK(ta[i] == tb[i], "same seed, draw %d: %d against %d", i, ta[i],
              tb[i]);
        differ |= ta[i] != ta[0];
    }
    CHECK(differ, "the draws never vary: the test proves nothing");

    /* b goes back 15 draws and draws them again: the same tokens */
    janas_sampler_rewind(b, 15);
    picks(b, DRAWS - 15, 15, again);
    for (int i = 0; i < 15; i++)
        CHECK(again[i] == ta[DRAWS - 15 + i],
              "after going back 15, draw %d: %d against %d", i, again[i],
              ta[DRAWS - 15 + i]);
    /* and from there on both go on alike */
    picks(a, DRAWS, 10, ta);
    picks(b, DRAWS, 10, tb);
    for (int i = 0; i < 10; i++)
        CHECK(ta[i] == tb[i], "after the rewind, draw %d: %d against %d", i,
              ta[i], tb[i]);

    /* greedy: the most likely token every time, going back or not */
    const struct janas_sample_params cold = {.temperature = 0.0f};
    janas_sampler_set(a, &cold, 7);
    picks(a, 0, 5, ta);
    janas_sampler_rewind(a, 3);
    picks(a, 5, 5, ta + 5);
    for (int i = 0; i < 10; i++) {
        float lg[NV];
        fill(lg, i);
        int best = 0;
        for (int k = 1; k < NV; k++)
            if (lg[k] > lg[best])
                best = k;
        CHECK(ta[i] == best, "greedy, draw %d: %d against %d", i, ta[i], best);
    }

    janas_sampler_destroy(a);
    janas_sampler_destroy(b);
    chain();
    proposal();
    if (failures) {
        printf("test_sample: %d failures\n", failures);
        return 1;
    }
    printf("test_sample: ok\n");
    return 0;
}
