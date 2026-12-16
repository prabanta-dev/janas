/* SPDX-License-Identifier: GPL-3.0-or-later
   Copyright (C) 2026 Maurizio Cammalleri */
/*
 * test_chat_vocab.c - the vocabulary of one chat's replies
 * (janas_llm_chat_vocab) is that chat's: another chat of the same model
 * answers in all its words, and the first keeps its own after the second
 * ran (review of 15 Dec 2026: the restriction was the model's, and every
 * chat of it answered in "yes" and "no"). Qwen3-0.6B from the models'
 * folder (skipped without it); the second chat a parallel one.
 */
#include <stdio.h>
#include <string.h>
#include <unistd.h>

#include "common/catalog.h"
#include "janas/llm.h"

static int failures;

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

/* only the letters of "yes" and "no", spaces and punctuation */
static int only_yes_no(const char *s)
{
    for (; *s; s++)
        if (!strchr("yesnoYESNO .,!\n", *s))
            return 0;
    return 1;
}

int main(void)
{
    char dir[4096], path[4200];
    if (janas_models_dir(dir, sizeof dir) != 0) {
        printf("test_chat_vocab: no models' folder, skipped\n");
        return 0;
    }
    snprintf(path, sizeof path, "%s/qwen3-0.6b-q4km.jns", dir);
    if (access(path, R_OK) != 0) {
        printf("test_chat_vocab: %s not found, skipped\n", path);
        return 0;
    }
    struct janas_llm_params mp;
    janas_llm_params_default(&mp);
    mp.n_ctx = 2048;
    mp.mtp_path = NULL;
    janas_llm *llm = NULL;
    if (janas_llm_open(path, &mp, &llm) != JANAS_LLM_OK || !llm) {
        printf("FAIL: %s did not open: %s\n", path, janas_llm_last_error());
        return 1;
    }
    struct janas_llm_chat_params cp;
    janas_llm_chat_params_default(&cp);
    cp.thinking = 0;
    cp.temperature = 0;
    cp.max_answer = 12;
    janas_llm_chat *a = NULL, *b = NULL;
    janas_llm_chat_create(llm, &cp, &a);
    janas_llm_chat_create_parallel(llm, &cp, &b);
    int32_t ids[16], n = 0, k = 0;
    static const char *const words[] = {"yes", "no",  " yes",
                                        " no", "Yes", "No"};
    for (int w = 0; w < 6; w++) {
        if (janas_llm_tokenize(llm, words[w], -1, 0, ids + n, 16 - n, &k) ==
                JANAS_LLM_OK &&
            k == 1)
            n += k;
    }
    if (n < 2 || janas_llm_chat_vocab(a, n, ids) != JANAS_LLM_OK) {
        printf("FAIL: the vocabulary not set (%d tokens): %s\n", (int)n,
               janas_llm_last_error());
        return 1;
    }
    static char ta[2048], tb[2048];
    reply(a, "Is the sky blue? Answer yes or no.", ta, sizeof ta);
    if (!only_yes_no(ta)) {
        printf("FAIL: the restricted chat wrote [%s]\n", ta);
        failures++;
    }
    reply(b, "Name three colours of the rainbow.", tb, sizeof tb);
    if (only_yes_no(tb)) {
        printf("FAIL: the other chat answered in the first's words: [%s]\n",
               tb);
        failures++;
    }
    reply(a, "Is grass green?", ta, sizeof ta);
    if (!only_yes_no(ta)) {
        printf("FAIL: after the other chat, the restricted one wrote [%s]\n",
               ta);
        failures++;
    }
    janas_llm_chat_destroy(b);
    janas_llm_chat_destroy(a);
    janas_llm_close(llm);
    printf("test_chat_vocab: %s\n", failures ? "FAILED" : "ok");
    return failures ? 1 : 0;
}
