/* SPDX-License-Identifier: GPL-3.0-or-later
   Copyright (C) 2026 Maurizio Cammalleri */
/*
 * test_npu_cache.c - the NPU's cache of compiled graphs (src/common/npu.c,
 * review of 15 Dec 2026): a folder others may write is refused (graphs
 * from it would run as they are), and a store a kill cut short, a *.tmp
 * of more than an hour, is removed when the cache is set. Skipped without
 * an NPU (Linux only).
 */
#ifndef __linux__
#include <stdio.h>
int main(void)
{
    printf("test_npu_cache: skipped, written for Linux\n");
    return 0;
}
#else
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/time.h>
#include <unistd.h>

#include "common/npu.h"

int main(void)
{
    char err[256];
    struct janas_npu *u = janas_npu_create(err, sizeof err);
    if (!u) {
        printf("test_npu_cache: no NPU (%s), skipped\n", err);
        return 0;
    }
    const char *home = getenv("HOME");
    char dir[600], tmp[700], fresh[700], cmd[800];
    snprintf(dir, sizeof dir, "%s/tmp/janas-test-npuc-%d", home ? home : ".",
             (int)getpid());
    int fail = 0;
    if (mkdir(dir, 0700)) {
        printf("FAIL: %s not made\n", dir);
        janas_npu_destroy(u);
        return 1;
    }
    /* others may write it: refused */
    chmod(dir, 0777);
    if (janas_npu_set_cache(u, dir) == 0) {
        printf("FAIL: a folder others may write taken as the cache\n");
        fail = 1;
    }
    chmod(dir, 0700);
    /* an old leftover and a new one: the old removed, the new kept (it
       may be another process's store under way) */
    snprintf(tmp, sizeof tmp, "%s/x.npu.1.1.tmp", dir);
    snprintf(fresh, sizeof fresh, "%s/y.npu.2.2.tmp", dir);
    FILE *f = fopen(tmp, "w"), *g = fopen(fresh, "w");
    if (f)
        fclose(f);
    if (g)
        fclose(g);
    struct timeval old[2] = {{.tv_sec = 1000000000}, {.tv_sec = 1000000000}};
    utimes(tmp, old);
    if (janas_npu_set_cache(u, dir) != 0) {
        printf("FAIL: this user's own folder refused as the cache\n");
        fail = 1;
    }
    if (access(tmp, F_OK) == 0) {
        printf("FAIL: a store cut short years ago left in the cache\n");
        fail = 1;
    }
    if (access(fresh, F_OK) != 0) {
        printf("FAIL: a store under way removed\n");
        fail = 1;
    }
    janas_npu_set_cache(u, NULL);
    janas_npu_destroy(u);
    snprintf(cmd, sizeof cmd, "rm -rf '%s'", dir);
    if (system(cmd) != 0)
        printf("test_npu_cache: %s left\n", dir);
    printf("test_npu_cache: %s\n", fail ? "FAILED" : "ok");
    return fail;
}
#endif
