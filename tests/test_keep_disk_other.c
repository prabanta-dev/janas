/* SPDX-License-Identifier: GPL-3.0-or-later
   Copyright (C) 2026 Maurizio Cammalleri */
/*
 * test_keep_disk_other.c - conversations kept on the disk by one
 * configuration are left there by another (review of 15 Dec 2026): a run
 * with a smaller context deleted the files it could not use, gigabytes the
 * next run wrote again. Qwen3-0.6B from the models' folder (skipped
 * without it), a conversation of some 1500 tokens kept with a context of
 * 4096, the model opened again with 1024; the cache folder the test's own.
 */
#include <dirent.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "common/catalog.h"
#include "janas/llm.h"

static int files(const char *d)
{
    int n = 0;
    DIR *dd = opendir(d);
    struct dirent *e;
    while (dd && (e = readdir(dd))) {
        if (e->d_name[0] == '.')
            continue;
        char p[4200];
        snprintf(p, sizeof p, "%s/%s", d, e->d_name);
        DIR *sub = opendir(p);
        if (sub) {
            closedir(sub);
            n += files(p);
        } else if (!strncmp(e->d_name, "keep", 4) || strstr(p, "/keep"))
            n++;
    }
    if (dd)
        closedir(dd);
    return n;
}

static janas_llm *open_at(const char *path, uint32_t ctx)
{
    struct janas_llm_params mp;
    janas_llm_params_default(&mp);
    mp.n_ctx = ctx;
    mp.mtp_path = NULL;
    janas_llm *llm = NULL;
    return janas_llm_open(path, &mp, &llm) == JANAS_LLM_OK ? llm : NULL;
}

int main(void)
{
    char dir[4096], path[4200], cache[600];
    if (janas_models_dir(dir, sizeof dir) != 0) {
        printf("test_keep_disk_other: no models' folder, skipped\n");
        return 0;
    }
    snprintf(path, sizeof path, "%s/qwen3-0.6b-q4km.jns", dir);
    if (access(path, R_OK) != 0) {
        printf("test_keep_disk_other: %s not found, skipped\n", path);
        return 0;
    }
    const char *home = getenv("HOME");
    snprintf(cache, sizeof cache, "%s/tmp/janas-test-kdo-%d", home ? home : ".",
             (int)getpid());
    janas_mkdirs(cache);
    setenv("JANAS_CACHE_DIR", cache, 1);
    setenv("JANAS_KEEP_DISK_MIN_SECONDS", "0", 1);
    setenv("JANAS_KEEP_DISK_DAY", "64", 1);
    int fail = 0;
    janas_llm *llm = open_at(path, 4096);
    if (!llm) {
        printf("FAIL: %s did not open\n", path);
        return 1;
    }
    struct janas_llm_chat_params cp;
    janas_llm_chat_params_default(&cp);
    cp.thinking = 0;
    cp.temperature = 0;
    cp.max_answer = 2;
    janas_llm_chat *c = NULL;
    janas_llm_chat_create(llm, &cp, &c);
    janas_llm_chat_keep(c, 4, (uint64_t)1 << 30);
    janas_llm_chat_keep_disk(c, (uint64_t)1 << 30);
    static char text[16384];
    size_t at = 0;
    for (int w = 0; w < 700 && at < sizeof text - 32; w++)
        at += (size_t)snprintf(text + at, sizeof text - at, "word%d ", w);
    int32_t rc = janas_llm_chat_send(c, text, -1);
    char buf[256];
    int32_t len;
    while (rc == JANAS_LLM_OK)
        rc = janas_llm_chat_next(c, buf, sizeof buf, &len);
    janas_llm_chat_keep_disk_flush(c);
    janas_llm_chat_destroy(c);
    janas_llm_close(llm);
    int before = files(cache);
    if (before < 1) {
        printf("FAIL: no conversation kept on the disk (%d files)\n", before);
        fail = 1;
    }
    /* the same model with a context too small for that file */
    llm = open_at(path, 1024);
    if (llm) {
        janas_llm_chat_create(llm, &cp, &c);
        janas_llm_chat_keep(c, 4, (uint64_t)1 << 30);
        janas_llm_chat_keep_disk(c, (uint64_t)1 << 30);
        janas_llm_chat_destroy(c);
        janas_llm_close(llm);
    }
    int after = files(cache);
    if (after != before) {
        printf("FAIL: %d kept files before a smaller context, %d after\n",
               before, after);
        fail = 1;
    }
    char cmd[800];
    snprintf(cmd, sizeof cmd, "rm -rf '%s'", cache);
    if (system(cmd) != 0)
        printf("test_keep_disk_other: %s left\n", cache);
    if (!fail)
        printf("test_keep_disk_other: ok (%d files kept)\n", before);
    return fail;
}
