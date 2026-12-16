/* SPDX-License-Identifier: GPL-3.0-or-later
   Copyright (C) 2026 Maurizio Cammalleri */
/*
 * gpu_tok_fail_check.c - a whole pass on a dedicated card that fails
 * (JANAS_GPU_TOK_FAIL_AT, a read of experts that failed, say) hands its
 * block to the CPU on the card's newest state, read back first: marked the
 * host's, the CPU computed on a cache missing every token since the last
 * read-back (review of 15 Dec 2026). Run with the card's whole pass, as a
 * dedicated card: JANAS_GPU=1 JANAS_GPU_TOKEN=1 JANAS_GPU_COPY=1. Qwen3-0.6B
 * from the models' folder; a greedy reply of 40 tokens, then the same with
 * the pass at the 12th token of the reply failed: the two the same up to
 * there at least (after it the CPU's tokens may differ from the card's,
 * whose sums are not bit for bit the CPU's yet, at a close choice). The
 * old code wrote "To make bread at home, you start by gathering
 * ingredients! To make bread..." from there.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "common/catalog.h"
#include "janas/llm.h"

static void reply(janas_llm *llm, const char *fail_at, char *out, size_t cap)
{
    struct janas_llm_chat_params cp;
    janas_llm_chat_params_default(&cp);
    cp.thinking = 0;
    cp.temperature = 0;
    cp.max_answer = 40;
    cp.max_reply = 48;
    janas_llm_chat *c = NULL;
    janas_llm_chat_create(llm, &cp, &c);
    if (fail_at)
        setenv("JANAS_GPU_TOK_FAIL_AT", fail_at, 1);
    else
        unsetenv("JANAS_GPU_TOK_FAIL_AT");
    int32_t rc = janas_llm_chat_send(
        c, "Tell me, in a few sentences, how bread is made at home.", -1);
    if (rc != JANAS_LLM_OK)
        printf("send: %s\n", janas_llm_last_error());
    size_t n = 0;
    char buf[512];
    while (rc == JANAS_LLM_OK) {
        int32_t len = 0;
        rc = janas_llm_chat_next(c, buf, sizeof buf, &len);
        if (rc == JANAS_LLM_OK && len > 0 && n + (size_t)len < cap) {
            memcpy(out + n, buf, (size_t)len);
            n += (size_t)len;
        }
    }
    out[n] = 0;
    unsetenv("JANAS_GPU_TOK_FAIL_AT");
    janas_llm_chat_destroy(c);
}

int main(void)
{
    char dir[4096], path[4200];
    if (janas_models_dir(dir, sizeof dir) != 0) {
        printf("gpu_tok_fail_check: no models' folder, skipped\n");
        return 0;
    }
    snprintf(path, sizeof path, "%s/qwen3-0.6b-q4km.jns", dir);
    if (access(path, R_OK) != 0) {
        printf("gpu_tok_fail_check: %s not found, skipped\n", path);
        return 0;
    }
    struct janas_llm_params mp;
    janas_llm_params_default(&mp);
    mp.n_ctx = 1024;
    mp.mtp_path = NULL;
    janas_llm *llm = NULL;
    if (janas_llm_open(path, &mp, &llm) != JANAS_LLM_OK || !llm) {
        printf("FAIL: %s did not open: %s\n", path, janas_llm_last_error());
        return 1;
    }
    static char a[4096], b[4096];
    reply(llm, NULL, a, sizeof a);
    /* the prompt's tokens and 20 of the reply */
    int32_t ids[256], n = 0;
    janas_llm_tokenize(
        llm, "Tell me, in a few sentences, how bread is made at home.", -1, 0,
        ids, 256, &n);
    char at[32];
    snprintf(at, sizeof at, "%d", (int)n + 10 + 12);
    reply(llm, at, b, sizeof b);
    size_t same = 0;
    while (a[same] && a[same] == b[same])
        same++;
    int32_t kept = 0;
    char *pre = strndup(a, same);
    janas_llm_tokenize(llm, pre ? pre : "", -1, 0, ids, 256, &kept);
    free(pre);
    janas_llm_close(llm);
    if (!a[0] || kept < 13) {
        printf("FAIL: a failed pass at position %s changed the reply after "
               "%d tokens:\n[%s]\n[%s]\n",
               at, (int)kept, a, b);
        return 1;
    }
    printf("gpu_tok_fail_check: ok (failed at %s)\n[%s]\n", at, a);
    return 0;
}
