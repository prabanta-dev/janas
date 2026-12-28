/* SPDX-License-Identifier: GPL-3.0-or-later
   Copyright (C) 2026 Maurizio Cammalleri */
/*
 * gpu_tier_fail_check.c - the card's tier of experts after a load that
 * failed between taking its slots and copying the experts into them
 * (JANAS_GPU_TIER_FAIL_AT): the slots named the new experts while they
 * held the old ones' weights, and every later pass that found them there
 * computed with the wrong weights (review of 15 Dec 2026, I11). Run as a
 * dedicated card with a tier of its own: JANAS_GPU=1 JANAS_GPU_TOKEN=1
 * JANAS_GPU_COPY=1 JANAS_GPU_MOE=1 JANAS_GPU_TIER_MB=3000 (a tier that keeps
 * the failed slots past the prompt). A mixture of
 * experts (argument, or Qwen3.6-35B-A3B's GGUF in the models' folder): a
 * greedy reply of 40 tokens whose first whole pass fails (the prompt's
 * first block on the CPU), then the same failing by its first load of the
 * tier; the two the same (an expert the CPU computes has the card's bits,
 * the tier's content changes no result). The old code answered "To
 * make!!!!!!!!...".
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "common/catalog.h"
#include "janas/llm.h"

static const char *ask = "Tell me, in a few sentences, how bread is made at "
                         "home.";

/* a reply, with the first whole pass failed: by a load of the tier
   (tier 1) or by the pass itself (tier 0, JANAS_GPU_TOK_FAIL_AT=0) */
static void reply(janas_llm *llm, int tier, char *out, size_t cap)
{
    struct janas_llm_chat_params cp;
    janas_llm_chat_params_default(&cp);
    cp.thinking = 0;
    cp.temperature = 0;
    cp.max_answer = 40;
    cp.max_reply = 48;
    janas_llm_chat *c = NULL;
    janas_llm_chat_create(llm, &cp, &c);
    setenv(tier ? "JANAS_GPU_TIER_FAIL_AT" : "JANAS_GPU_TOK_FAIL_AT",
           tier ? "1" : "0", 1);
    int32_t rc = janas_llm_chat_send(c, ask, -1);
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
    unsetenv("JANAS_GPU_TIER_FAIL_AT");
    unsetenv("JANAS_GPU_TOK_FAIL_AT");
    janas_llm_chat_destroy(c);
}

int main(int argc, char **argv)
{
    char dir[4096], path[4200];
    if (argc > 1)
        snprintf(path, sizeof path, "%s", argv[1]);
    else if (janas_models_dir(dir, sizeof dir) == 0)
        snprintf(path, sizeof path,
                 "%s/../bartowski/Qwen_Qwen3.6-35B-A3B-Q4_K_M.gguf", dir);
    else {
        printf("gpu_tier_fail_check: no models' folder, skipped\n");
        return 0;
    }
    if (access(path, R_OK) != 0) {
        printf("gpu_tier_fail_check: %s not found, skipped\n", path);
        return 0;
    }
    struct janas_llm_params mp;
    janas_llm_params_default(&mp);
    mp.n_ctx = 1024;
    mp.no_mtp = 1;
    janas_llm *llm = NULL;
    if (janas_llm_open(path, &mp, &llm) != JANAS_LLM_OK || !llm) {
        printf("FAIL: %s did not open: %s\n", path, janas_llm_last_error());
        return 1;
    }
    static char a[4096], b[4096];
    reply(llm, 0, a, sizeof a);
    reply(llm, 1, b, sizeof b);
    janas_llm_close(llm);
    if (!a[0] || strcmp(a, b) != 0) {
        printf("FAIL: a load of the tier failed and the reply changed:\n"
               "[%s]\n[%s]\n",
               a, b);
        return 1;
    }
    printf("gpu_tier_fail_check: ok\n[%s]\n", a);
    return 0;
}
