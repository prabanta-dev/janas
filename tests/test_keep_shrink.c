/* SPDX-License-Identifier: GPL-3.0-or-later
   Copyright (C) 2026 Maurizio Cammalleri */
/*
 * test_keep_shrink.c - janas_llm_chat_keep told a smaller number while
 * more conversations are kept (review of 15 Dec 2026): the array shrank
 * before the conversations past the new number were let go, and those
 * were read and freed past its end. Six conversations are read on
 * Qwen3-0.6B (the models' folder's, skipped without it), five kept, then
 * one: the sanitizer builds watch the array.
 */
#include <stdio.h>
#include <string.h>
#include <unistd.h>

#include "common/catalog.h"
#include "janas/llm.h"

int main(void)
{
    char dir[4096], path[4200];
    if (janas_models_dir(dir, sizeof dir) != 0) {
        printf("test_keep_shrink: no models' folder, skipped\n");
        return 0;
    }
    snprintf(path, sizeof path, "%s/qwen3-0.6b-q4km.jns", dir);
    if (access(path, R_OK) != 0) {
        printf("test_keep_shrink: %s not found, skipped\n", path);
        return 0;
    }
    struct janas_llm_params mp;
    janas_llm_params_default(&mp);
    mp.n_ctx = 4096;
    mp.mtp_path = NULL;
    janas_llm *llm = NULL;
    if (janas_llm_open(path, &mp, &llm) != JANAS_LLM_OK || !llm) {
        printf("FAIL: %s did not open: %s\n", path, janas_llm_last_error());
        return 1;
    }
    struct janas_llm_chat_params cp;
    janas_llm_chat_params_default(&cp);
    cp.temperature = 0;
    cp.thinking = 0;
    cp.max_answer = 2;
    janas_llm_chat *c = NULL;
    if (janas_llm_chat_create(llm, &cp, &c) != JANAS_LLM_OK) {
        printf("FAIL: no chat: %s\n", janas_llm_last_error());
        janas_llm_close(llm);
        return 1;
    }
    int fail = 0;
    if (janas_llm_chat_keep(c, 8, (uint64_t)1 << 30) != JANAS_LLM_OK) {
        printf("FAIL: keep 8: %s\n", janas_llm_last_error());
        fail = 1;
    }
    /* six conversations of some hundred tokens each, none sharing the
       other's start: each one read keeps the one before */
    for (int k = 0; k < 6 && !fail; k++) {
        char text[2048];
        int at = snprintf(text, sizeof text, "Conversation %d. ", k);
        for (int w = 0; w < 60 && at < (int)sizeof text - 32; w++)
            at += snprintf(text + at, sizeof text - (size_t)at, "%c%d ",
                           'a' + (k + w) % 26, k * 100 + w);
        int32_t role = JANAS_LLM_ROLE_USER;
        const char *texts[1] = {text};
        int32_t rc = janas_llm_chat_load(c, 1, &role, texts, NULL);
        char buf[256];
        int32_t len;
        while (rc == JANAS_LLM_OK)
            rc = janas_llm_chat_next(c, buf, sizeof buf, &len);
        if (rc != JANAS_LLM_DONE) {
            printf("FAIL: conversation %d: %d %s\n", k, (int)rc,
                   janas_llm_last_error());
            fail = 1;
        }
    }
    int32_t n = 0;
    uint64_t bytes = 0;
    janas_llm_chat_kept(c, &n, &bytes);
    if (!fail && n < 4) {
        printf("FAIL: %d conversations kept, at least 4 wanted\n", (int)n);
        fail = 1;
    }
    int32_t before = n;
    /* fewer than are kept */
    if (janas_llm_chat_keep(c, 1, (uint64_t)1 << 30) != JANAS_LLM_OK ||
        janas_llm_chat_kept(c, &n, &bytes) != JANAS_LLM_OK || n != 1) {
        printf("FAIL: keep 1 with %d kept: %d left\n", (int)before, (int)n);
        fail = 1;
    }
    if (janas_llm_chat_keep(c, 0, 0) != JANAS_LLM_OK ||
        janas_llm_chat_kept(c, &n, &bytes) != JANAS_LLM_OK || n != 0) {
        printf("FAIL: keep 0: %d left\n", (int)n);
        fail = 1;
    }
    janas_llm_chat_destroy(c);
    janas_llm_close(llm);
    if (!fail)
        printf("test_keep_shrink: ok (%d kept, then 1, then none)\n",
               (int)before);
    return fail;
}
