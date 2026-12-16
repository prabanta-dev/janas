/* SPDX-License-Identifier: GPL-3.0-or-later
   Copyright (C) 2026 Maurizio Cammalleri */
/*
 * test_aside_seed.c - a question asked aside (janas_llm_chat_aside, as
 * janas-chat asks for titles) leaves a seeded conversation's next reply as
 * it would have been without it: the chat's options set again after the
 * aside restarted the random sequence from the seed (review of 15 Dec
 * 2026). Qwen3-0.6B from the models' folder (skipped without it).
 */
#include <stdio.h>
#include <string.h>
#include <unistd.h>

#include "common/catalog.h"
#include "janas/llm.h"

static void reply(janas_llm_chat *c, const char *ask, char *out, size_t cap)
{
    int32_t rc = janas_llm_chat_send(c, ask, -1);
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
}

int main(void)
{
    char dir[4096], path[4200];
    if (janas_models_dir(dir, sizeof dir) != 0) {
        printf("test_aside_seed: no models' folder, skipped\n");
        return 0;
    }
    snprintf(path, sizeof path, "%s/qwen3-0.6b-q4km.jns", dir);
    if (access(path, R_OK) != 0) {
        printf("test_aside_seed: %s not found, skipped\n", path);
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
    cp.thinking = 0;
    cp.temperature = 0.9f;
    cp.seed = 7;
    cp.max_answer = 40;
    static char t[2][2][4096];
    for (int aside = 0; aside < 2; aside++) {
        janas_llm_chat *c = NULL;
        janas_llm_chat_create(llm, &cp, &c);
        reply(c, "Name an animal and say why you like it.", t[aside][0],
              sizeof t[aside][0]);
        if (aside) {
            char title[256];
            int32_t len = 0;
            janas_llm_chat_aside(c, NULL, 0, "A title for this chat, please.",
                                 -1, 12, title, sizeof title, &len);
        }
        reply(c, "And another one.", t[aside][1], sizeof t[aside][1]);
        janas_llm_chat_destroy(c);
    }
    janas_llm_close(llm);
    int fail = strcmp(t[0][0], t[1][0]) || strcmp(t[0][1], t[1][1]);
    if (fail)
        printf("FAIL: the reply after an aside differs:\n  without: %s\n  "
               "with:    %s\n",
               t[0][1], t[1][1]);
    else
        printf("test_aside_seed: ok\n");
    return fail;
}
