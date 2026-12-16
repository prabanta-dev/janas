/* SPDX-License-Identifier: GPL-3.0-or-later
   Copyright (C) 2026 Maurizio Cammalleri */
/*
 * test_seed_drafts.c - a reply drawn with a seed is the same whatever the
 * reply before it left unread: a reply cut short (max_answer) with drafts
 * accepted past the cut took the next seeded reply's sequence back by
 * those draws (review of 15 Dec 2026). On Qwen3-0.6B (the models' folder's,
 * skipped without it), drafts by lookup: the same seeded question asked
 * on a fresh chat and after a cut reply, the two texts compared.
 */
#include <stdio.h>
#include <string.h>
#include <unistd.h>

#include "common/catalog.h"
#include "janas/llm.h"

static size_t reply(janas_llm_chat *c, const char *ask, char *out, size_t cap,
                    uint32_t *drafted)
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
    struct janas_llm_chat_stats st = {.size = sizeof st};
    janas_llm_chat_stats(c, &st);
    if (drafted)
        *drafted = st.accepted;
    return n;
}

int main(void)
{
    char dir[4096], path[4200];
    if (janas_models_dir(dir, sizeof dir) != 0) {
        printf("test_seed_drafts: no models' folder, skipped\n");
        return 0;
    }
    snprintf(path, sizeof path, "%s/qwen3-0.6b-q4km.jns", dir);
    if (access(path, R_OK) != 0) {
        printf("test_seed_drafts: %s not found, skipped\n", path);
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
    struct janas_llm_chat_params cut, seeded;
    janas_llm_chat_params_default(&cut);
    cut.temperature = 0;
    cut.thinking = 0;
    cut.speculate = 1;
    cut.max_answer = 40;
    seeded = cut;
    seeded.temperature = 0.8f;
    seeded.seed = 42;
    seeded.max_answer = 48;
    static const char first[] =
        "Repeat exactly, ten times: the quick brown fox jumps over the lazy "
        "dog.";
    static const char ask[] = "Write two sentences about the sea.";
    static char a[8192], b[8192], skip[8192];
    int fail = 0;
    /* the seeded question on a fresh chat */
    janas_llm_chat *c = NULL;
    if (janas_llm_chat_create(llm, &seeded, &c) != JANAS_LLM_OK) {
        printf("FAIL: no chat: %s\n", janas_llm_last_error());
        janas_llm_close(llm);
        return 1;
    }
    {
        int32_t role = JANAS_LLM_ROLE_USER;
        const char *texts[1] = {ask};
        int32_t rc = janas_llm_chat_load(c, 1, &role, texts, NULL);
        size_t an = 0;
        char buf[512];
        while (rc == JANAS_LLM_OK) {
            int32_t len = 0;
            rc = janas_llm_chat_next(c, buf, sizeof buf, &len);
            if (rc == JANAS_LLM_OK && len > 0 && an + (size_t)len < sizeof a) {
                memcpy(a + an, buf, (size_t)len);
                an += (size_t)len;
            }
        }
        a[an] = 0;
    }
    janas_llm_chat_destroy(c);

    /* a cut reply with drafts first (a repetition: lookup drafts it), then
       the same seeded question, the conversation started again */
    uint32_t drafted = 0;
    janas_llm_chat_create(llm, &cut, &c);
    reply(c, first, skip, sizeof skip, &drafted);
    /* as janas-server takes a request: the parameters, then the
       conversation loaded over what is there */
    janas_llm_chat_set_params(c, &seeded);
    int32_t role = JANAS_LLM_ROLE_USER;
    const char *texts[1] = {ask};
    int32_t rc = janas_llm_chat_load(c, 1, &role, texts, NULL);
    size_t bn = 0;
    char buf[512];
    while (rc == JANAS_LLM_OK) {
        int32_t len = 0;
        rc = janas_llm_chat_next(c, buf, sizeof buf, &len);
        if (rc == JANAS_LLM_OK && len > 0 && bn + (size_t)len < sizeof b) {
            memcpy(b + bn, buf, (size_t)len);
            bn += (size_t)len;
        }
    }
    b[bn] = 0;
    janas_llm_chat_destroy(c);
    if (strcmp(a, b)) {
        printf("FAIL: the seeded reply differs after a cut reply with %u "
               "drafts accepted:\n  fresh: %s\n  after: %s\n",
               drafted, a, b);
        fail = 1;
    }
    janas_llm_close(llm);
    if (!fail)
        printf("test_seed_drafts: ok (%u drafts accepted in the cut reply)\n",
               drafted);
    return fail;
}
