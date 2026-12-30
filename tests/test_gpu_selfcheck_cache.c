/* SPDX-License-Identifier: GPL-3.0-or-later
   Copyright (C) 2026 Maurizio Cammalleri */
/*
 * test_gpu_selfcheck_cache.c - the GPU's self-check read back from its
 * cache file (src/llm/gpu_selfcheck.c) when the file lists more types to
 * turn off than the list holds (review of 15 Dec 2026): the 16 types of
 * the file were added to those already off, past the array, over its
 * count. The GPU opened once in a cache folder of its own writes its line;
 * four types written down as stuck and the line written again with 16
 * types, the GPU opened again keeps within its array. Skipped without a
 * GPU.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "common/catalog.h"
#include "llm/gpu.h"
#include "llm/gpu_impl.h"

/* gpu_impl.h declares the GPU only in a build with Vulkan: without it
   there is nothing to check, and nothing here would compile (issue #109) */
#if defined(JANAS_GPU_SPV) && __has_include(<vulkan/vulkan.h>)

int main(void)
{
    const char *home = getenv("HOME");
    char dir[600], path[700], line[1024], err[300];
    snprintf(dir, sizeof dir, "%s/tmp/janas-test-gsc-%d", home ? home : ".",
             (int)getpid());
    janas_mkdirs(dir);
    setenv("JANAS_CACHE_DIR", dir, 1);
    struct janas_gpu *g = janas_gpu_create(err, sizeof err);
    if (!g) {
        printf("test_gpu_selfcheck_cache: no GPU (%s), skipped\n", err);
        rmdir(dir);
        return 0;
    }
    janas_gpu_destroy(g);
    snprintf(path, sizeof path, "%s/gpu_selfcheck", dir);
    FILE *f = fopen(path, "r");
    char key[200] = "";
    while (f && fgets(line, sizeof line, f))
        if (sscanf(line, "%199s row=", key) == 1 && strstr(line, " row="))
            break;
    if (f)
        fclose(f);
    int fail = 0;
    if (!key[0]) {
        printf("test_gpu_selfcheck_cache: no line written in %s\n", path);
        fail = 1;
    } else {
        f = fopen(path, "a");
        if (f) {
            /* four types already off (a start that stopped in their
               check), then the line's sixteen */
            for (int t = 0; t < 4; t++)
                fprintf(f, "stuck %s type=%d\n", key, 200 + t);
            fprintf(f, "%s row=1 mvd=1 mv=1 off=", key);
            for (int t = 0; t < 16; t++)
                fprintf(f, "%s%d", t ? "," : "", 100 + t);
            fprintf(f, "\n");
            fclose(f);
        }
        g = janas_gpu_create(err, sizeof err);
        if (!g) {
            printf("FAIL: the GPU did not open again: %s\n", err);
            fail = 1;
        } else {
            int cap = (int)(sizeof g->off_types / sizeof *g->off_types);
            if (g->n_off < 0 || g->n_off > cap) {
                printf("FAIL: %d types turned off, in a list of %d\n", g->n_off,
                       cap);
                fail = 1;
            }
            janas_gpu_destroy(g);
        }
    }
    char cmd[800];
    snprintf(cmd, sizeof cmd, "rm -rf '%s'", dir);
    if (system(cmd) != 0)
        printf("test_gpu_selfcheck_cache: %s left\n", dir);
    if (!fail)
        printf("test_gpu_selfcheck_cache: ok\n");
    return fail;
}
#else
int main(void)
{
    printf("test_gpu_selfcheck_cache: built without Vulkan, skipped\n");
    return 0;
}
#endif
