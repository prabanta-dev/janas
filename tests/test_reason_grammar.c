/* SPDX-License-Identifier: GPL-3.0-or-later
   Copyright (C) 2026 Maurizio Cammalleri */
/*
 * test_reason_grammar.c - an answer held to JSON after a reasoning Janas
 * closed itself (max_reasoning): the closing mark was never sampled, so
 * the grammar stayed in the reasoning and let the answer go unchecked
 * (review of 15 Dec 2026). Qwen3-0.6B (the models' folder's, skipped
 * without it) reasons, is stopped after 24 tokens of it, and its answer
 * must be a JSON object.
 */
#include <stdio.h>
#include <string.h>
#include <unistd.h>

#include "common/catalog.h"
#include "janas/llm.h"
#include "llm/json.h"

int main(void)
{
    char dir[4096], path[4200];
    if (janas_models_dir(dir, sizeof dir) != 0) {
        printf("test_reason_grammar: no models' folder, skipped\n");
        return 0;
    }
    snprintf(path, sizeof path, "%s/qwen3-0.6b-q4km.jns", dir);
    if (access(path, R_OK) != 0) {
        printf("test_reason_grammar: %s not found, skipped\n", path);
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
    cp.thinking = 1;
    cp.max_reasoning = 24;
    cp.max_answer = 200;
    janas_llm_chat *c = NULL;
    int fail = 0;
    if (janas_llm_chat_create(llm, &cp, &c) != JANAS_LLM_OK ||
        janas_llm_chat_format(c, JANAS_LLM_FORMAT_JSON, NULL, 0) !=
            JANAS_LLM_OK) {
        printf("FAIL: no chat in JSON mode: %s\n", janas_llm_last_error());
        janas_llm_close(llm);
        return 1;
    }
    /* the model never closing its reasoning itself: Janas does, at 24 */
    int32_t close_id[4], nc = 0;
    if (janas_llm_tokenize(llm, "</think>", -1, 1, close_id, 4, &nc) ==
            JANAS_LLM_OK &&
        nc == 1) {
        float never = -100;
        janas_llm_chat_logit_bias(c, 1, close_id, &never);
    }
    int32_t rc = janas_llm_chat_send(
        c,
        "Think about three cities of Italy and their regions, then give "
        "them as a JSON object mapping each city to its region.",
        -1);
    static char answer[8192];
    size_t an = 0;
    char buf[512];
    while (rc == JANAS_LLM_OK) {
        int32_t len = 0;
        rc = janas_llm_chat_next(c, buf, sizeof buf, &len);
        if (rc == JANAS_LLM_OK && len > 0 && !janas_llm_chat_thinking(c) &&
            an + (size_t)len < sizeof answer) {
            memcpy(answer + an, buf, (size_t)len);
            an += (size_t)len;
        }
    }
    answer[an] = 0;
    struct janas_llm_chat_stats st = {.size = sizeof st};
    janas_llm_chat_stats(c, &st);
    char err[200];
    struct janas_json_doc *d = janas_json_parse(answer, an, err, sizeof err);
    if (rc != JANAS_LLM_DONE || !st.reasoning_cut) {
        printf("FAIL: the reasoning not cut (rc %d, cut %d, %u tokens of "
               "it): %s\n",
               (int)rc, (int)st.reasoning_cut, (unsigned)st.reasoning_tokens,
               answer);
        fail = 1;
    } else if (!d || janas_json_root(d)->type != JANAS_JSON_OBJECT) {
        printf("FAIL: after the reasoning cut the answer is not a JSON "
               "object: %s\n%s\n",
               d ? "another value" : err, answer);
        fail = 1;
    }
    janas_json_free(d);
    janas_llm_chat_destroy(c);
    janas_llm_close(llm);
    if (!fail)
        printf("test_reason_grammar: ok (%zu bytes of JSON after a cut "
               "reasoning)\n",
               an);
    return fail;
}
