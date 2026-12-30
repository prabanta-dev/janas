/* SPDX-License-Identifier: GPL-3.0-or-later
   Copyright (C) 2026 Maurizio Cammalleri */
/*
 * test_gpu_selfcheck_wrong.c - the GPU's self-check (src/llm/gpu_selfcheck.c)
 * against drivers that get some products wrong, as JANAS_GPU_CHECK_WRONG
 * makes it see them (review of 15 Dec 2026), each start in a cache folder
 * of its own:
 *  1. every shader wrong: every type the GPU takes goes to the CPU (the
 *     check kept the first 64 wrong cases, the later types stayed);
 *  2. q6k_row wrong, and the one-vector Q4_K shader the row shaders' place
 *     is taken by: once the row shaders are left out, Q4_K goes to the CPU
 *     too (only the wrong cases were run again, Q4_K's never on it);
 *  3. a start with JANAS_GPU_NO_ROW and one without write two verdicts (the
 *     key left out the paths the environment chose);
 *  4. JANAS_GPU_SELFCHECK=0 still keeps a type written down as stuck on the
 *     CPU;
 *  5. the bf16 products wrong: they go to the CPU (never checked);
 *  6. the fast prompt's exact tiles wrong: Q4_K and Q6_K go to the CPU (never
 *     checked).
 * Skipped without a GPU.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "common/catalog.h"
#include "llm/bf16.h"
#include "llm/gpu.h"
#include "llm/gpu_impl.h"

/* gpu_impl.h declares the GPU only in a build with Vulkan: without it
   there is nothing to check, and nothing here would compile (issue #109) */
#if defined(JANAS_GPU_SPV) && __has_include(<vulkan/vulkan.h>)
#include "llm/quant.h"

static int failures, run;
static char dir[600];

#define CHECK(c, ...)                                                          \
    do {                                                                       \
        if (!(c)) {                                                            \
            printf("FAIL: " __VA_ARGS__);                                      \
            printf("\n");                                                      \
            failures++;                                                        \
        }                                                                      \
    } while (0)

/* a new cache folder, the environment of the last case cleared */
static void fresh(void)
{
    char cmd[800];
    snprintf(cmd, sizeof cmd, "rm -rf '%s'", dir);
    if (system(cmd) != 0)
        printf("test_gpu_selfcheck_wrong: %s not removed\n", dir);
    janas_mkdirs(dir);
    unsetenv("JANAS_GPU_CHECK_WRONG");
    unsetenv("JANAS_GPU_NO_ROW");
    unsetenv("JANAS_GPU_SELFCHECK");
}

static struct janas_gpu *open_gpu(void)
{
    char err[300];
    struct janas_gpu *g = janas_gpu_create(err, sizeof err);
    if (!g)
        printf("test_gpu_selfcheck_wrong: the GPU did not open: %s\n", err);
    return g;
}

static int lines(void)
{
    char path[700], line[1024];
    snprintf(path, sizeof path, "%s/gpu_selfcheck", dir);
    FILE *f = fopen(path, "r");
    int n = 0;
    while (f && fgets(line, sizeof line, f))
        n += strstr(line, " row=") != NULL;
    if (f)
        fclose(f);
    return n;
}

int main(void)
{
    const char *home = getenv("HOME");
    snprintf(dir, sizeof dir, "%s/tmp/janas-test-gscw-%d", home ? home : ".",
             (int)getpid());
    setenv("JANAS_CACHE_DIR", dir, 1);
    fresh();
    struct janas_gpu *g = open_gpu();
    if (!g) {
        printf("test_gpu_selfcheck_wrong: no GPU, skipped\n");
        fresh();
        rmdir(dir);
        return 0;
    }
    int is_drv = g->cuda != NULL;
    janas_gpu_destroy(g);

    /* 1 */
    fresh();
    setenv("JANAS_GPU_CHECK_WRONG", is_drv ? "" : "NV", 1);
    if (!is_drv && (g = open_gpu())) {
        run++;
        static const int types[] = {JANAS_Q4_K,    JANAS_Q6_K,  JANAS_Q8_0,
                                    JANAS_IQ4_XS,  JANAS_Q3_K,  JANAS_Q2_K,
                                    JANAS_IQ2_XXS, JANAS_IQ1_S, JANAS_IQ1_M};
        for (size_t i = 0; i < sizeof types / sizeof *types; i++)
            CHECK(janas_g_type_off(g, types[i]),
                  "every product wrong: type %d left on the GPU (%d types "
                  "off: %s)",
                  types[i], g->n_off, janas_gpu_check_note(g));
        janas_gpu_destroy(g);
    }

    /* 2 */
    fresh();
    setenv("JANAS_GPU_CHECK_WRONG", "q6k_row,q4k_matvec NV 1 SG", 1);
    if (!is_drv && (g = open_gpu())) {
        run++;
        if (g->row_on)
            printf("test_gpu_selfcheck_wrong: no row shaders here, case 2 "
                   "says little\n");
        else
            CHECK(janas_g_type_off(g, JANAS_Q4_K),
                  "the row shaders left out, Q4_K's one-vector shader "
                  "wrong: Q4_K left on the GPU (%s)",
                  janas_gpu_check_note(g));
        janas_gpu_destroy(g);
    }

    /* 3 */
    fresh();
    if (!is_drv) {
        setenv("JANAS_GPU_NO_ROW", "1", 1);
        if ((g = open_gpu()))
            janas_gpu_destroy(g);
        unsetenv("JANAS_GPU_NO_ROW");
        if ((g = open_gpu()))
            janas_gpu_destroy(g);
        run++;
        CHECK(lines() == 2,
              "a start without the row shaders and one with them: %d "
              "verdicts written, 2 wanted",
              lines());
    }

    /* 4 */
    fresh();
    if ((g = open_gpu())) {
        janas_gpu_destroy(g);
        char path[700], line[1024], key[200] = "";
        snprintf(path, sizeof path, "%s/gpu_selfcheck", dir);
        FILE *f = fopen(path, "r");
        while (f && fgets(line, sizeof line, f))
            if (sscanf(line, "%199s row=", key) == 1 && strstr(line, " row="))
                break;
        if (f)
            fclose(f);
        f = key[0] ? fopen(path, "a") : NULL;
        if (f) {
            fprintf(f, "stuck %s type=%d\n", key, JANAS_Q5_K);
            fclose(f);
            setenv("JANAS_GPU_SELFCHECK", "0", 1);
            if ((g = open_gpu())) {
                run++;
                CHECK(janas_g_type_off(g, JANAS_Q5_K),
                      "JANAS_GPU_SELFCHECK=0: a type written down as stuck "
                      "back on the GPU");
                janas_gpu_destroy(g);
            }
        } else
            CHECK(0, "no verdict written in %s", path);
    }

    /* 5 */
    fresh();
    setenv("JANAS_GPU_CHECK_WRONG", "bf16", 1);
    if ((g = open_gpu())) {
        run++;
        CHECK(g->b16_off || !janas_bf16_lanes(),
              "the bf16 products wrong: left on the GPU");
        janas_gpu_destroy(g);
    }

    /* 6 */
    fresh();
    setenv("JANAS_GPU_CHECK_WRONG", "mmq_exact", 1);
    if (!is_drv && janas_gpu_fast_prompt() && (g = open_gpu())) {
        run++;
        CHECK(janas_g_type_off(g, JANAS_Q4_K) &&
                  janas_g_type_off(g, JANAS_Q6_K),
              "the exact tiles wrong: Q4_K %s, Q6_K %s (%s)",
              janas_g_type_off(g, JANAS_Q4_K) ? "off" : "on the GPU",
              janas_g_type_off(g, JANAS_Q6_K) ? "off" : "on the GPU",
              janas_gpu_check_note(g));
        janas_gpu_destroy(g);
    }

    fresh();
    rmdir(dir);
    printf("test_gpu_selfcheck_wrong: %d cases, %s\n", run,
           failures ? "FAILED" : "ok");
    return failures ? 1 : 0;
}
#else
int main(void)
{
    printf("test_gpu_selfcheck_wrong: built without Vulkan, skipped\n");
    return 0;
}
#endif
