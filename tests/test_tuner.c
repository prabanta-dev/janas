/* SPDX-License-Identifier: GPL-3.0-or-later
   Copyright (C) 2026 Maurizio Cammalleri */
/*
 * test_tuner.c - the self-tuner on simulated costs: it settles on the
 * fastest candidate, keeps the default on near ties, never picks a GPU
 * candidate when the GPU is not allowed, tries the others ever more rarely
 * while they lose, and its saved choices come back; the devices the user
 * allows (common/devices.h) as written and as the tuner keeps to them;
 * level candidates go to the lightest threads, a try made on a busy
 * machine is dropped, and a saved choice far off what it now costs is
 * measured again.
 */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "common/devices.h"
#include "llm/tuner.h"

static int failures;

#define CHECK(c, ...)                                                          \
    do {                                                                       \
        if (!(c)) {                                                            \
            printf(__VA_ARGS__);                                               \
            printf("\n");                                                      \
            failures++;                                                        \
        }                                                                      \
    } while (0)

/* runs passes of class 2 with fixed costs per candidate */
static void run(struct janas_tuner *t, const double *cost, int passes)
{
    for (int i = 0; i < passes; i++) {
        int c = janas_tuner_pick(t, 2);
        janas_tuner_record(t, 2, c, cost[c]);
    }
}

/* runs passes of class cls with fixed costs per candidate, the pass
   number spike (counted from 0) costing times as much */
static void run_cls(struct janas_tuner *t, int cls, const double *cost,
                    int passes, int spike, double times)
{
    for (int i = 0; i < passes; i++) {
        int c = janas_tuner_pick(t, cls);
        janas_tuner_record(t, cls, c, cost[c] * (i == spike ? times : 1.0));
    }
}

/* the threads of a hybrid CPU with siblings, as model_tune.c gives them:
   every thread, one per performance core, the performance cores' threads,
   the performance and efficiency cores without the siblings */
static const struct janas_tune_cand hyb[4] = {{.threads = 20, .weight = 3},
                                              {.threads = 6, .weight = 0},
                                              {.threads = 12, .weight = 1},
                                              {.threads = 14, .weight = 2}};
static const int hyb_def[JANAS_TUNE_CLASSES] = {0, 0, 0, 0};

/* janas-bench's rows: every candidate forced in turn, then the choice the
   engine reports - the blocks' among every thread count, not only the
   default's (issue #95: 8 threads, the CPU alone, chosen where 24 read the
   prompt 34% faster) */
static void forced_rows(void)
{
    const struct janas_tune_cand fc[4] = {{.threads = 8},
                                          {.threads = 24},
                                          {.threads = 8, .alone = 1},
                                          {.threads = 24, .alone = 1}};
    const double cost[4] = {1.0, 0.95, 0.5, 0.35};
    const int fd[JANAS_TUNE_CLASSES] = {0, 0, 0, 0};
    struct janas_tuner f;
    janas_tuner_init(&f, fc, 4, fd, 0);
    janas_tuner_force(&f, 0);
    janas_tuner_pick(&f, 2); /* the warm-up pass, not measured */
    janas_tuner_record(&f, 2, 0, 9.0);
    for (int round = 0; round < 3; round++)
        for (int c = 0; c < 4; c++) {
            janas_tuner_force(&f, c);
            janas_tuner_record(&f, 2, janas_tuner_pick(&f, 2), cost[c]);
        }
    janas_tuner_force(&f, -1);
    /* best first: a pick settles the classes itself */
    int best = janas_tuner_best(&f, 2), pick = janas_tuner_pick(&f, 2);
    CHECK(best == 3 && pick == 3,
          "after forced rows: best %d, pick %d (want 3, 3)", best, pick);
}

static void lighter_threads(void)
{
    struct janas_tuner t;
    /* level within the margin: one thread per performance core, though
       the default is every thread and 14 measured a hair faster */
    for (int cls = 0; cls < JANAS_TUNE_CLASSES; cls++) {
        if (cls == 2)
            continue;
        janas_tuner_init(&t, hyb, 4, hyb_def, 0);
        run_cls(&t, cls, (const double[]){1.0, 1.0, 1.05, 0.99}, 40, -1, 1);
        CHECK(janas_tuner_chosen(&t, cls) && janas_tuner_best(&t, cls) == 1,
              "class %d level: best %d threads, want 6", cls,
              hyb[janas_tuner_best(&t, cls)].threads);
    }
    janas_tuner_init(&t, hyb, 4, hyb_def, 0);
    run(&t, (const double[]){1.0, 1.0, 1.05, 0.99}, 40);
    CHECK(janas_tuner_best(&t, 2) == 1, "blocks level: best %d threads, want 6",
          hyb[janas_tuner_best(&t, 2)].threads);
    /* heavier threads only beyond the margin: 14 at 0.95 of 6's cost wins,
       at 0.98 it does not */
    janas_tuner_init(&t, hyb, 4, hyb_def, 0);
    run_cls(&t, 1, (const double[]){1.1, 1.0, 1.1, 0.95}, 40, -1, 1);
    CHECK(janas_tuner_best(&t, 1) == 3, "14 by 5%%: best %d threads, want 14",
          hyb[janas_tuner_best(&t, 1)].threads);
    janas_tuner_init(&t, hyb, 4, hyb_def, 0);
    run_cls(&t, 1, (const double[]){1.1, 1.0, 1.1, 0.98}, 40, -1, 1);
    CHECK(janas_tuner_best(&t, 1) == 1, "14 by 2%%: best %d threads, want 6",
          hyb[janas_tuner_best(&t, 1)].threads);
    /* the siblings level with one thread per core (a CPU without
       efficiency cores: 8 and 16 threads): one per core */
    const struct janas_tune_cand smt[2] = {{.threads = 16, .weight = 1},
                                           {.threads = 8, .weight = 0}};
    janas_tuner_init(&t, smt, 2, hyb_def, 0);
    run_cls(&t, 1, (const double[]){0.98, 1.0}, 40, -1, 1);
    CHECK(janas_tuner_best(&t, 1) == 1, "SMT level: best %d threads, want 8",
          smt[janas_tuner_best(&t, 1)].threads);
    janas_tuner_init(&t, smt, 2, hyb_def, 0);
    run_cls(&t, 1, (const double[]){0.9, 1.0}, 40, -1, 1);
    CHECK(janas_tuner_best(&t, 1) == 0, "SMT faster: best %d threads, want 16",
          smt[janas_tuner_best(&t, 1)].threads);
    /* the GPU's lower thirst still comes first */
    const struct janas_tune_cand gw[2] = {
        {.threads = 6, .weight = 0}, {.threads = 20, .gpu = 1, .weight = 3}};
    janas_tuner_init(&t, gw, 2, hyb_def, 0);
    janas_tuner_allow_gpu(&t, 1);
    run_cls(&t, 1, (const double[]){1.0, 1.01}, 40, -1, 1);
    CHECK(janas_tuner_best(&t, 1) == 1, "GPU level: best %d, want 1",
          janas_tuner_best(&t, 1));
}

static void busy_machine(void)
{
    struct janas_tuner t;
    const double cost[4] = {1.0, 0.8, 0.9, 0.85};
    /* one try ten times slower (another program for a moment): dropped,
       made again, and the means are the true costs: any of the twelve
       tries after the first two (the first pass is not measured) */
    for (int spike = 3; spike < 13; spike++) {
        janas_tuner_init(&t, hyb, 4, hyb_def, 0);
        run_cls(&t, 1, cost, 40, spike, 10);
        int drops = 0;
        double worst = 0;
        for (int i = 0; i < 4; i++) {
            drops += t.cls[1].dropped[i];
            double e = fabs(t.cls[1].cost[i] / cost[i] - 1);
            worst = e > worst ? e : worst;
        }
        CHECK(janas_tuner_best(&t, 1) == 1 && worst < 1e-9 && drops == 1,
              "spike at pass %d: best %d threads, %d dropped, means off by "
              "%.3f",
              spike, hyb[janas_tuner_best(&t, 1)].threads, drops, worst);
    }
    /* a candidate that is that slow every time is counted after
       JANAS_TUNE_DROPS drops, and the tuner still chooses */
    janas_tuner_init(&t, hyb, 4, hyb_def, 0);
    run_cls(&t, 1, (const double[]){1.0, 0.8, 0.9, 5.0}, 60, -1, 1);
    CHECK(janas_tuner_chosen(&t, 1) && janas_tuner_best(&t, 1) == 1 &&
              t.cls[1].dropped[3] == JANAS_TUNE_DROPS,
          "always slow: chosen %d, best %d threads, %d drops",
          janas_tuner_chosen(&t, 1), hyb[janas_tuner_best(&t, 1)].threads,
          t.cls[1].dropped[3]);
    /* the system says the cores were busy for six passes: the tries are
       not counted (the caller records one only when told to), at most
       JANAS_TUNE_DROPS times a candidate - the second candidate's three
       (the first is tried on the pass before), its fourth counted, the
       next one's two */
    janas_tuner_init(&t, hyb, 4, hyb_def, 0);
    int dropped = 0;
    for (int i = 0; i < 60 && !janas_tuner_chosen(&t, 1); i++) {
        int c = janas_tuner_pick(&t, 1);
        if (i >= 2 && i < 8 && janas_tuner_busy(&t, 1, c)) {
            dropped++;
            continue;
        }
        janas_tuner_record(&t, 1, c, cost[c]);
    }
    CHECK(dropped == 5 && t.cls[1].dropped[1] == JANAS_TUNE_DROPS &&
              t.cls[1].dropped[2] == 2 && janas_tuner_chosen(&t, 1) &&
              janas_tuner_best(&t, 1) == 1 &&
              fabs(t.cls[1].cost[0] - 1.0) < 1e-9,
          "busy: %d dropped (want 5), chosen %d, best %d threads", dropped,
          janas_tuner_chosen(&t, 1), hyb[janas_tuner_best(&t, 1)].threads);
    CHECK(!janas_tuner_measuring(&t, 1) && janas_tuner_measuring(&t, 0),
          "measuring: class 1 %d (want 0), class 0 %d (want 1)",
          janas_tuner_measuring(&t, 1), janas_tuner_measuring(&t, 0));
}

/* a choice saved on a busy machine, every pass ten times dearer: loaded on
   a free one, its first passes find it far off and the class is measured
   again; loaded on as busy a machine, it is kept */
/* Sessions of two blocks each, as a program reading one prompt twice (or a
   short chat) gives: before 9 Dec 2026 the blocks' tries waited for a
   reference passed in the same session, and Qwen4-35B-A3B's prompts never
   tried the NPU that read them 11% faster. With the reference's passes
   kept from session to session, every session makes a try. */
static void short_sessions(const char *home)
{
    setenv("XDG_CACHE_HOME", home, 1);
    struct janas_tune_cand gc[JANAS_TUNE_MAX_CANDS];
    double base[JANAS_TUNE_MAX_CANDS];
    int ng = 0, th[3] = {12, 6, 20};
    for (int dv = 0; dv < 5; dv++)
        for (int k = 0; k < 3; k++) {
            gc[ng] = (struct janas_tune_cand){.threads = th[k],
                                              .gpu = dv == 1 || dv == 3,
                                              .npu = dv == 2 || dv == 3,
                                              .alone = dv == 4};
            double b = (const double[]){1.0, 1.1, 0.9, 1.05, 1.02}[dv];
            base[ng++] = b * (th[k] == 6 ? 0.98 : th[k] == 20 ? 1.03 : 1.0);
        }
    const int gd[JANAS_TUNE_CLASSES] = {0, 0, 0, 0};
    int s = 0, chosen = 0;
    for (; s < 60 && !chosen; s++) {
        struct janas_tuner g;
        janas_tuner_init(&g, gc, ng, gd, 0);
        janas_tuner_allow_gpu(&g, 1);
        janas_tuner_load(&g, "short|key");
        unsigned used = 0;
        for (int i = 0; i < 2; i++) {
            int c = janas_tuner_pick(&g, 2);
            double cf = used >> (c / 3) & 1 ? 1.0 : 1.6;
            used |= 1u << (c / 3);
            /* every third session a prompt of another length: no kept
               pass to judge its tries against */
            uint32_t n = s % 3 == 2 ? 100 : 255;
            janas_tuner_record_block(
                &g, 2, c, cf * base[c] * (n == 255 ? 1.0 : 2.2), 0, n);
        }
        janas_tuner_save(&g, "short|key");
        if (janas_tuner_chosen(&g, 2)) {
            int b = janas_tuner_best(&g, 2);
            chosen = 1;
            CHECK(gc[b].npu && !gc[b].gpu,
                  "short sessions chose %d threads%s, not the NPU",
                  gc[b].threads, janas_tune_devices(&gc[b]));
        }
    }
    CHECK(chosen && s <= 40,
          "short sessions: blocks %s after %d sessions of two (want 40)",
          chosen ? "chosen" : "never chosen", s);
    char f[1024];
    snprintf(f, sizeof(f), "%s/janas/tuning.txt", home);
    unlink(f);
    snprintf(f, sizeof(f), "%s/janas", home);
    rmdir(f);
    rmdir(home);
}

static void stale_saved(const char *home)
{
    setenv("XDG_CACHE_HOME", home, 1);
    const double cost[4] = {1.0, 0.8, 0.9, 0.85};
    double busy[4];
    for (int i = 0; i < 4; i++)
        busy[i] = 10 * cost[i];
    struct janas_tuner t, u;
    janas_tuner_init(&t, hyb, 4, hyb_def, 0);
    run_cls(&t, 0, busy, 40, -1, 1);
    CHECK(janas_tuner_chosen(&t, 0), "busy calibration not chosen");
    janas_tuner_save(&t, "stale|key");

    janas_tuner_init(&u, hyb, 4, hyb_def, 0);
    janas_tuner_load(&u, "stale|key");
    CHECK(janas_tuner_chosen(&u, 0) && janas_tuner_measuring(&u, 0),
          "loaded: chosen %d, checking %d", janas_tuner_chosen(&u, 0),
          janas_tuner_measuring(&u, 0));
    /* a pass on a busy machine is no check */
    int c = janas_tuner_pick(&u, 0);
    janas_tuner_record(&u, 0, c, cost[c]); /* the first, not measured */
    c = janas_tuner_pick(&u, 0);
    CHECK(janas_tuner_busy(&u, 0, c) && u.cls[0].verify == 3,
          "busy check: verify %d", u.cls[0].verify);
    for (int i = 0; i < 3; i++) {
        c = janas_tuner_pick(&u, 0);
        janas_tuner_record(&u, 0, c, cost[c]);
    }
    CHECK(!janas_tuner_chosen(&u, 0) && u.cls[0].threads == 0,
          "stale choice kept: threads %d", u.cls[0].threads);
    run_cls(&u, 0, cost, 40, -1, 1);
    CHECK(janas_tuner_chosen(&u, 0) && janas_tuner_best(&u, 0) == 1 &&
              fabs(u.cls[0].cost[1] - 0.8) < 1e-9,
          "measured again: best %d, cost %.3f (want 1, 0.8)",
          janas_tuner_best(&u, 0), u.cls[0].cost[1]);

    /* as busy now: kept, the check over */
    janas_tuner_init(&u, hyb, 4, hyb_def, 0);
    janas_tuner_load(&u, "stale|key");
    run_cls(&u, 0, busy, 10, -1, 1);
    CHECK(janas_tuner_chosen(&u, 0) && !janas_tuner_measuring(&u, 0) &&
              u.cls[0].verify == 0,
          "consistent choice: chosen %d, still checking %d",
          janas_tuner_chosen(&u, 0), janas_tuner_measuring(&u, 0));
    /* one pass off out of three is noise, not a stale choice */
    janas_tuner_init(&u, hyb, 4, hyb_def, 0);
    janas_tuner_load(&u, "stale|key");
    run_cls(&u, 0, busy, 10, 2, 0.1);
    CHECK(janas_tuner_chosen(&u, 0) && u.cls[0].verify == 0,
          "one pass off: chosen %d", janas_tuner_chosen(&u, 0));
    char f[700];
    snprintf(f, sizeof(f), "%s/janas/tuning.txt", home);
    unlink(f);
    snprintf(f, sizeof(f), "%s/janas", home);
    rmdir(f);
    rmdir(home);
}

int main(void)
{
    /* the cache where XDG_CACHE_HOME says, below: not one the caller's
       environment names */
    unsetenv("JANAS_CACHE_DIR");
    /* a test that deadlocks must fail, not hold the suite for ever */
    alarm(600);
    const struct janas_tune_cand cand[4] = {{.threads = 6},
                                            {.threads = 12},
                                            {.threads = 20},
                                            {.threads = 20, .gpu = 1}};
    const int def[JANAS_TUNE_CLASSES] = {1, 0, 0};
    struct janas_tuner t;

    /* a clearly faster candidate wins */
    janas_tuner_init(&t, cand, 4, def, 0);
    janas_tuner_allow_gpu(&t, 1);
    run(&t, (const double[]){1.0, 1.2, 0.8, 0.9}, 40);
    CHECK(janas_tuner_best(&t, 2) == 2, "best %d, want 2",
          janas_tuner_best(&t, 2));

    /* a near tie keeps the default */
    janas_tuner_init(&t, cand, 4, def, 0);
    janas_tuner_allow_gpu(&t, 1);
    run(&t, (const double[]){1.0, 1.2, 0.99, 1.1}, 40);
    CHECK(janas_tuner_best(&t, 2) == 0, "near tie: best %d, want 0",
          janas_tuner_best(&t, 2));

    /* a class's choice made, its tries' progress, and what leaving the
       GPU out costs (janas_llm_calibrate, janas_llm_eco_cost) */
    janas_tuner_init(&t, cand, 4, def, 0);
    janas_tuner_allow_gpu(&t, 1);
    CHECK(!janas_tuner_chosen(&t, 2) && janas_tuner_progress(&t, 2) == 0 &&
              janas_tuner_without_gpu(&t, 2) == 0,
          "fresh: chosen %d, progress %.2f, without GPU %.2f",
          janas_tuner_chosen(&t, 2), janas_tuner_progress(&t, 2),
          janas_tuner_without_gpu(&t, 2));
    run(&t, (const double[]){1.0, 1.2, 0.9, 0.5}, 6);
    double mid = janas_tuner_progress(&t, 2);
    run(&t, (const double[]){1.0, 1.2, 0.9, 0.5}, 34);
    CHECK(mid > 0 && mid < 1 && janas_tuner_chosen(&t, 2) &&
              janas_tuner_progress(&t, 2) == 1 &&
              fabs(janas_tuner_without_gpu(&t, 2) - 1.8) < 1e-9,
          "tried: progress %.2f then %.2f, chosen %d, without GPU %.3f "
          "(want 1.8)",
          mid, janas_tuner_progress(&t, 2), janas_tuner_chosen(&t, 2),
          janas_tuner_without_gpu(&t, 2));

    /* the GPU candidate is fastest, but not allowed */
    janas_tuner_init(&t, cand, 4, def, 0);
    janas_tuner_allow_gpu(&t, 0);
    run(&t, (const double[]){1.0, 1.2, 0.9, 0.5}, 200);
    for (int i = 0; i < 300; i++)
        CHECK(!t.cand[janas_tuner_pick(&t, 2)].gpu, "GPU picked in eco");
    CHECK(janas_tuner_best(&t, 2) == 2, "eco best %d, want 2",
          janas_tuner_best(&t, 2));
    janas_tuner_allow_gpu(&t, 1);
    run(&t, (const double[]){1.0, 1.2, 0.9, 0.5}, 40);
    CHECK(janas_tuner_best(&t, 2) == 3, "max best %d, want 3",
          janas_tuner_best(&t, 2));

    /* no GPU candidate for one token */
    for (int i = 0; i < 300; i++) {
        int c = janas_tuner_pick(&t, 0);
        CHECK(!t.cand[c].gpu, "GPU picked for one token");
        janas_tuner_record(&t, 0, c, c == 3 ? 0.1 : 1.0);
    }
    CHECK(!t.cand[janas_tuner_best(&t, 0)].gpu, "GPU best for one token");

    /* ... unless the GPU takes single tokens: then it is tried, and kept
       when faster */
    {
        struct janas_tuner g;
        janas_tuner_init(&g, cand, 4, def, 0);
        janas_tuner_allow_gpu(&g, 1);
        janas_tuner_allow_gpu_one(&g, 1);
        int tried_gpu = 0;
        for (int i = 0; i < 300; i++) {
            int c = janas_tuner_pick(&g, 0);
            tried_gpu += g.cand[c].gpu;
            janas_tuner_record(&g, 0, c, c == 3 ? 0.5 : 1.0);
        }
        CHECK(tried_gpu > 0, "GPU never tried for one token");
        CHECK(g.cand[janas_tuner_best(&g, 0)].gpu,
              "faster GPU not best for one token (best %d)",
              janas_tuner_best(&g, 0));
        /* slower: tried, not kept */
        janas_tuner_init(&g, cand, 4, def, 0);
        janas_tuner_allow_gpu(&g, 1);
        janas_tuner_allow_gpu_one(&g, 1);
        for (int i = 0; i < 300; i++) {
            int c = janas_tuner_pick(&g, 0);
            janas_tuner_record(&g, 0, c, c == 3 ? 2.0 : 1.0);
        }
        CHECK(!g.cand[janas_tuner_best(&g, 0)].gpu,
              "slower GPU best for one token");
    }

    /* saved and loaded under a key (in a scratch cache directory) */
    char dir[512];
    const char *tmp = getenv("TMPDIR");
    snprintf(dir, sizeof(dir), "%s/janas_test_tuner_XXXXXX",
             tmp && *tmp ? tmp : "/tmp");
    CHECK(mkdtemp(dir) != NULL, "cannot make a directory in %s\n",
          tmp && *tmp ? tmp : "/tmp");
    char home_dir[600]; /* one level more than exists: made by the save */
    snprintf(home_dir, sizeof(home_dir), "%s/cache", dir);
    setenv("XDG_CACHE_HOME", home_dir, 1);
    janas_tuner_save(&t, "test|key");
    struct janas_tuner u;
    janas_tuner_init(&u, cand, 4, def, 0);
    janas_tuner_allow_gpu(&u, 1);
    janas_tuner_load(&u, "test|key");
    CHECK(janas_tuner_best(&u, 2) == 3, "loaded best %d, want 3",
          janas_tuner_best(&u, 2));
    CHECK(u.cls[2].threads == 20 && u.cls[2].threads == t.cls[2].threads,
          "loaded threads %d, want 20", u.cls[2].threads);
    struct janas_tuner v;
    janas_tuner_init(&v, cand, 4, def, 0);
    janas_tuner_load(&v, "other|key");
    CHECK(janas_tuner_best(&v, 2) == 0, "unknown key: best %d, want 0",
          janas_tuner_best(&v, 2));
    char f[700];
    snprintf(f, sizeof(f), "%s/janas/tuning.txt", home_dir);
    unlink(f);
    snprintf(f, sizeof(f), "%s/janas", home_dir);
    rmdir(f);
    rmdir(home_dir);
    rmdir(dir);

    /* JANAS_CACHE_DIR: the directory itself, over XDG_CACHE_HOME, its
       levels made, the separator at its end left out; empty: as unset */
    snprintf(dir, sizeof(dir), "%s/janas_test_tuner_XXXXXX",
             tmp && *tmp ? tmp : "/tmp");
    CHECK(mkdtemp(dir) != NULL, "cannot make a directory in %s\n",
          tmp && *tmp ? tmp : "/tmp");
    snprintf(home_dir, sizeof(home_dir), "%s/own/deep/", dir);
    setenv("JANAS_CACHE_DIR", home_dir, 1);
    janas_tuner_save(&t, "own|key");
    snprintf(f, sizeof(f), "%s/own/deep/tuning.txt", dir);
    CHECK(access(f, R_OK) == 0, "JANAS_CACHE_DIR: no %s", f);
    char got[700];
    CHECK(janas_cache_sub(got, sizeof got, "tiles/a", 1) == 0 &&
              !strcmp(got + strlen(dir), "/own/deep/tiles/a") &&
              access(got, R_OK) == 0,
          "JANAS_CACHE_DIR's sub-directory: %s", got);
    rmdir(got);
    got[strlen(got) - 2] = 0;
    rmdir(got);
    janas_tuner_init(&u, cand, 4, def, 0);
    janas_tuner_allow_gpu(&u, 1);
    janas_tuner_load(&u, "own|key");
    CHECK(janas_tuner_best(&u, 2) == 3,
          "loaded from JANAS_CACHE_DIR: best %d, want 3",
          janas_tuner_best(&u, 2));
    setenv("JANAS_CACHE_DIR", "", 1);
    CHECK(janas_cache_dir(got, sizeof got, 0) == 0 &&
              !strcmp(got + strlen(got) - 6, "/janas"),
          "JANAS_CACHE_DIR empty: %s, want XDG_CACHE_HOME's", got);
    unsetenv("JANAS_CACHE_DIR");
    unlink(f);
    snprintf(f, sizeof(f), "%s/own/deep", dir);
    rmdir(f);
    snprintf(f, sizeof(f), "%s/own", dir);
    rmdir(f);
    rmdir(dir);

    /* once chosen, the choice and nothing else, whatever happens later -
       the context growing, the machine changing (another program, the
       heat, the power source): measured again only when the user asks
       (tuner.h, 4 Dec 2026) */
    janas_tuner_init(&t, cand, 4, def, 0);
    janas_tuner_allow_gpu(&t, 1);
    run(&t, (const double[]){1.0, 1.2, 0.8, 0.9}, 40);
    CHECK(janas_tuner_best(&t, 2) == 2, "settled best %d, want 2",
          janas_tuner_best(&t, 2));
    int others = 0;
    for (int i = 0; i < 5000; i++) {
        int c = janas_tuner_pick(&t, 2);
        others += c != 2;
        janas_tuner_record(&t, 2, c,
                           i < 2500 ? 0.8 + i * 0.001
                                    : (const double[]){0.6, 0.6, 27, 0.3}[c]);
    }
    CHECK(others == 0 && janas_tuner_best(&t, 2) == 2,
          "after the choice: %d passes elsewhere, best %d (want 0, 2)", others,
          janas_tuner_best(&t, 2));

    /* level with the CPU (within 3%), the devices that draw less power:
       the GPU over the CPU, the NPU over the GPU */
    {
        const struct janas_tune_cand fc[3] = {{.threads = 12},
                                              {.threads = 12, .gpu = 1},
                                              {.threads = 12, .npu = 1}};
        const int fd[JANAS_TUNE_CLASSES] = {0, 0, 0, 0};
        struct janas_tuner g;
        janas_tuner_init(&g, fc, 2, fd, 0);
        janas_tuner_allow_gpu(&g, 1);
        run(&g, (const double[]){1.0, 1.02}, 40);
        CHECK(janas_tuner_best(&g, 2) == 1, "GPU level: best %d, want 1",
              janas_tuner_best(&g, 2));
        janas_tuner_init(&g, fc, 2, fd, 0);
        janas_tuner_allow_gpu(&g, 1);
        run(&g, (const double[]){1.0, 1.05}, 40);
        CHECK(janas_tuner_best(&g, 2) == 0, "GPU slower: best %d, want 0",
              janas_tuner_best(&g, 2));
        janas_tuner_init(&g, fc, 3, fd, 0);
        janas_tuner_allow_gpu(&g, 1);
        run(&g, (const double[]){1.0, 0.95, 0.97}, 60);
        CHECK(janas_tuner_best(&g, 2) == 2, "NPU level: best %d, want 2",
              janas_tuner_best(&g, 2));
    }
    /* forced: always that candidate */
    janas_tuner_force(&v, 1);
    for (int i = 0; i < 10; i++)
        CHECK(janas_tuner_pick(&v, 0) == 1, "forced candidate not used");
    forced_rows();

    /* the user's devices: a class kept to the NPU runs it, slower or not;
       a list chooses among its own; a fixed tuner runs the allowed */
    const struct janas_tune_cand dc[4] = {{.threads = 12},
                                          {.threads = 12, .gpu = 1},
                                          {.threads = 12, .npu = 1},
                                          {.threads = 12, .gpu = 1, .npu = 1}};
    const int dd[JANAS_TUNE_CLASSES] = {0, 0, 0, 0};
    struct janas_tuner d;
    janas_tuner_init(&d, dc, 4, dd, 0);
    janas_tuner_allow_gpu(&d, 1);
    janas_tuner_allow(&d, 2, 1 << JANAS_DEV_NPU);
    int elsewhere = 0;
    for (int i = 0; i < 200; i++) {
        int c = janas_tuner_pick(&d, 2);
        elsewhere += c != 2;
        janas_tuner_record(&d, 2, c, (const double[]){0.5, 0.4, 1.0, 0.9}[c]);
    }
    CHECK(!elsewhere && janas_tuner_best(&d, 2) == 2,
          "npu: %d passes elsewhere, best %d", elsewhere,
          janas_tuner_best(&d, 2));
    janas_tuner_init(&d, dc, 4, dd, 0);
    janas_tuner_allow_gpu(&d, 1);
    janas_tuner_allow(&d, 2, 1 << JANAS_DEV_NPU | 1 << JANAS_DEV_GPU);
    elsewhere = 0;
    for (int i = 0; i < 200; i++) {
        int c = janas_tuner_pick(&d, 2);
        elsewhere += c == 0 || c == 3;
        janas_tuner_record(&d, 2, c, (const double[]){0.3, 1.0, 0.6, 0.2}[c]);
    }
    CHECK(!elsewhere && janas_tuner_best(&d, 2) == 2,
          "npu,gpu: %d passes elsewhere, best %d", elsewhere,
          janas_tuner_best(&d, 2));
    janas_tuner_init(&d, dc, 4, dd, 1);
    janas_tuner_allow(&d, 2, 1 << (JANAS_DEV_GPU | JANAS_DEV_NPU));
    CHECK(janas_tuner_pick(&d, 2) == 3, "fixed, npu+gpu: candidate %d",
          janas_tuner_pick(&d, 2));
    /* the devices as written */
    char why[200], nm[64];
    static const struct {
        const char *spec;
        int mask;
    } specs[] = {{"auto", 0},
                 {"", 0},
                 {"cpu", 1},
                 {"npu", 1 << 2},
                 {"NPU+gpu", 1 << 3},
                 {"gpu+cpu", 1 << 1},
                 {"cpu,npu", 1 | 1 << 2},
                 {"npu,gpu,npu+gpu", 1 << 1 | 1 << 2 | 1 << 3},
                 {"tpu", -1},
                 {"npu,", -1},
                 {"+npu", -1},
                 {"npu++gpu", -1},
                 {"gpu,,npu", -1}};
    for (size_t i = 0; i < sizeof specs / sizeof *specs; i++) {
        int got = janas_devices_mask(specs[i].spec, why, sizeof why);
        CHECK(got == specs[i].mask, "devices \"%s\": %d, want %d",
              specs[i].spec, got, specs[i].mask);
    }
    CHECK(janas_devices_mask(NULL, why, sizeof why) == 0, "devices NULL");
    janas_devices_name(1 << 2 | 1 << 3, nm, sizeof nm);
    CHECK(!strcmp(nm, "npu,npu+gpu"), "name \"%s\"", nm);
    janas_devices_name(0, nm, sizeof nm);
    CHECK(!strcmp(nm, "auto"), "name \"%s\"", nm);
    CHECK(janas_devices_option("--prompt-on", "tpu", why, sizeof why) < 0 &&
              janas_devices_option("--ctx", "4096", why, sizeof why) == 0 &&
              janas_devices_option("--reply-on", NULL, why, sizeof why) < 0,
          "devices options");

    /* the CPU alone for a prompt's blocks (issue #50): chosen where it is
       faster, never for the other passes, and once its side is settled
       the tries keep to it (the fast prompt's sums differ from the CPU's
       in the last bits); the side saved and loaded */
    const struct janas_tune_cand ca[4] = {{.threads = 6},
                                          {.threads = 12},
                                          {.threads = 6, .alone = 1},
                                          {.threads = 12, .alone = 1}};
    const int da[JANAS_TUNE_CLASSES] = {0, 0, 0, 0};
    janas_tuner_init(&t, ca, 4, da, 0);
    run(&t, (const double[]){1.0, 1.1, 0.7, 0.8}, 40);
    CHECK(janas_tuner_best(&t, 2) == 2 && t.cls[2].alone == 1,
          "CPU alone: best %d (side %d), want 2 (1)", janas_tuner_best(&t, 2),
          t.cls[2].alone);
    int alone_picked = 0;
    for (int i = 0; i < 400; i++)
        for (int k = 0; k < JANAS_TUNE_CLASSES; k++) {
            if (k == 2)
                continue;
            int c = janas_tuner_pick(&t, k);
            alone_picked += ca[c].alone;
            janas_tuner_record(&t, k, c, ca[c].alone ? 0.1 : 1.0);
        }
    CHECK(alone_picked == 0, "CPU alone picked %d times for other passes",
          alone_picked);
    snprintf(dir, sizeof(dir), "%s/janas_test_tuner_XXXXXX",
             tmp && *tmp ? tmp : "/tmp");
    CHECK(mkdtemp(dir) != NULL, "cannot make a directory in %s\n",
          tmp && *tmp ? tmp : "/tmp");
    snprintf(home_dir, sizeof(home_dir), "%s/cache", dir);
    setenv("XDG_CACHE_HOME", home_dir, 1);
    janas_tuner_save(&t, "alone|key");
    janas_tuner_init(&u, ca, 4, da, 0);
    janas_tuner_load(&u, "alone|key");
    CHECK(u.cls[2].alone == 1 && janas_tuner_best(&u, 2) == 2,
          "loaded side %d, best %d, want 1, 2", u.cls[2].alone,
          janas_tuner_best(&u, 2));
    janas_tuner_init(&t, ca, 4, da, 0);
    run(&t, (const double[]){1.0, 1.1, 1.5, 1.6}, 40);
    CHECK(t.cls[2].alone == 0, "fast prompt settled: side %d, want 0",
          t.cls[2].alone);
    alone_picked = 0;
    for (int i = 0; i < 4000; i++) {
        int c = janas_tuner_pick(&t, 2);
        alone_picked += ca[c].alone;
        janas_tuner_record(&t, 2, c, ca[c].alone ? 0.3 : 1.0);
    }
    CHECK(alone_picked == 0 && !ca[janas_tuner_best(&t, 2)].alone,
          "side settled, yet the CPU alone picked %d times", alone_picked);
    /* blocks try the devices first, at the default's threads, then the
       threads on the devices that won: with an NPU much faster at any
       threads, only the devices' first tries, each device's first pass,
       not counted, and the unmeasured first pass go elsewhere, and the NPU's
       best threads are found */
    {
        struct janas_tune_cand gc[JANAS_TUNE_MAX_CANDS];
        double gcost[JANAS_TUNE_MAX_CANDS];
        int ng = 0, th[3] = {12, 6, 20};
        for (int dv = 0; dv < 5; dv++)
            for (int k = 0; k < 3; k++) {
                gc[ng] = (struct janas_tune_cand){.threads = th[k],
                                                  .gpu = dv == 1 || dv == 3,
                                                  .npu = dv == 2 || dv == 3,
                                                  .alone = dv == 4};
                double base = (const double[]){1.0, 0.7, 0.3, 0.4, 1.3}[dv];
                gcost[ng++] = base * (dv == 2 && th[k] == 6 ? 0.9 : 1.0);
            }
        const int gd[JANAS_TUNE_CLASSES] = {0, 0, 0, 0};
        struct janas_tuner g;
        janas_tuner_init(&g, gc, ng, gd, 0);
        janas_tuner_allow_gpu(&g, 1);
        int off_npu = 0;
        for (int i = 0; i < 60; i++) {
            int c = janas_tuner_pick(&g, 2);
            off_npu += !gc[c].npu || gc[c].gpu;
            janas_tuner_record(&g, 2, c, gcost[c]);
        }
        int b = janas_tuner_best(&g, 2);
        CHECK(off_npu <= 4 * 3 + 1 + 3 && gc[b].npu && !gc[b].gpu &&
                  gc[b].threads == 6,
              "devices first: %d of 60 blocks off the NPU (want 16 at most), "
              "best %d threads%s",
              off_npu, gc[b].threads, janas_tune_devices(&gc[b]));
    }
    /* the same devices, but a block costs more the deeper it lies, as
       attention does (three times as much per token 2,048 tokens on), in
       prompts read in blocks of 256: tried in turn, the tries fell at
       different depths and Qwen3-4B's prompts settled on the GPU + NPU (3
       Dec 2026) - here the tuner without neighbours chose wrong from 10 to
       17 times in 18 starts. Each try between two passes of a reference,
       or beside its pass at the same position, finds the NPU and its
       threads from any start; and once settled, a try now and then is
       judged so too, not against the choice's mean made elsewhere. Each
       device's first pass costs 1.6 times (the NPU's first try measured
       0.60 of the default, then 0.43): not counted */
    {
        struct janas_tune_cand gc[JANAS_TUNE_MAX_CANDS];
        double base[JANAS_TUNE_MAX_CANDS];
        int ng = 0, th[3] = {12, 6, 20};
        for (int dv = 0; dv < 5; dv++)
            for (int k = 0; k < 3; k++) {
                gc[ng] = (struct janas_tune_cand){.threads = th[k],
                                                  .gpu = dv == 1 || dv == 3,
                                                  .npu = dv == 2 || dv == 3,
                                                  .alone = dv == 4};
                double b = (const double[]){1.0, 0.7, 0.3, 0.4, 1.3}[dv];
                base[ng++] = b * (dv == 2 && th[k] == 6 ? 0.9 : 1.0);
            }
        const int gd[JANAS_TUNE_CLASSES] = {0, 0, 0, 0};
        /* prompt lengths in turn: janas-perf's two depths, one depth,
           prompts of five blocks (each device's tries in turn at one
           depth), of two (every try beside a new prompt), a long one */
        const uint32_t pat[][3] = {{512, 4096, 0},
                                   {4096, 0, 0},
                                   {1280, 0, 0},
                                   {512, 0, 0},
                                   {16384, 0, 0}};
        int wrong = 0, offmax = 0, latemax = 0;
        for (int q = 0; q < 5; q++)
            for (int sh = 0; sh < 18; sh++) {
                struct janas_tuner g;
                janas_tuner_init(&g, gc, ng, gd, 0);
                janas_tuner_allow_gpu(&g, 1);
                int li = 0, off = 0, late = 0, used = 0;
                uint32_t pos = (uint32_t)sh * 256 % pat[q][0];
                for (int i = 0; i < 400; i++) {
                    int c = janas_tuner_pick(&g, 2);
                    int bad = !gc[c].npu || gc[c].gpu;
                    off += bad;
                    late += bad && i >= 64;
                    /* a device's first pass is cold: 1.6 times */
                    double cf = used >> (c / 3) & 1 ? 1.0 : 1.6;
                    used |= 1 << (c / 3);
                    janas_tuner_record_at(
                        &g, 2, c, cf * base[c] * (1.0 + pos / 1024.0), pos);
                    pos += 256;
                    if (pos >= pat[q][li]) {
                        pos = 0;
                        li = li < 2 && pat[q][li + 1] ? li + 1 : 0;
                    }
                }
                int b = janas_tuner_best(&g, 2);
                wrong += !(gc[b].npu && !gc[b].gpu && gc[b].threads == 6);
                offmax = off > offmax ? off : offmax;
                latemax = late > latemax ? late : latemax;
            }
        CHECK(!wrong && offmax <= 36 && latemax <= 2,
              "neighbours: %d of 90 starts chose wrong; at most %d of 400 "
              "blocks off the NPU, %d after the first 64 (want 36, 2)",
              wrong, offmax, latemax);
    }
    snprintf(f, sizeof(f), "%s/janas/tuning.txt", home_dir);
    unlink(f);
    snprintf(f, sizeof(f), "%s/janas", home_dir);
    rmdir(f);
    rmdir(home_dir);

    lighter_threads();
    busy_machine();
    stale_saved(home_dir);
    short_sessions(home_dir);
    rmdir(dir);

    printf("test_tuner: %s\n", failures ? "FAILED" : "ok");
    return failures ? 1 : 0;
}
