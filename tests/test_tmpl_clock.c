/* SPDX-License-Identifier: GPL-3.0-or-later
   Copyright (C) 2026 Maurizio Cammalleri */
/*
 * test_tmpl_clock.c - a template's strftime_now reads one moment for a
 * conversation, not the clock at each render: the renders of one turn are
 * compared by their starts, and a second passing between two of them made
 * them differ (review of 15 Dec 2026). Qwen3-0.6B (from the models'
 * folder, skipped without it) with a template that prints the time to the
 * second: the prompt counted twice, 1.2 s apart, the same tokens; and the
 * time is text (a format holding <|im_start|> gives no such token).
 */
#include <stdio.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

#include "common/catalog.h"
#include "janas/llm.h"
#include "llm/chat.h"

int main(void)
{
    char dir[4096], path[4200];
    if (janas_models_dir(dir, sizeof dir) != 0) {
        printf("test_tmpl_clock: no models' folder, skipped\n");
        return 0;
    }
    snprintf(path, sizeof path, "%s/qwen3-0.6b-q4km.jns", dir);
    if (access(path, R_OK) != 0) {
        printf("test_tmpl_clock: %s not found, skipped\n", path);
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
    int32_t im_start = -1, k = 0;
    janas_llm_tokenize(llm, "<|im_start|>", -1, 1, &im_start, 1, &k);
    static const char tmpl[] =
        "<|im_start|>system\nNow: {{ strftime_now('%H:%M:%S<|im_start|>') }}"
        "<|im_end|>\n{% for m in messages %}<|im_start|>{{ m.role }}\n"
        "{{ m.content }}<|im_end|>\n{% endfor %}"
        "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}";
    struct janas_llm_chat_params cp;
    janas_llm_chat_params_default(&cp);
    cp.thinking = 0;
    janas_llm_chat *c = NULL;
    janas_llm_chat_create(llm, &cp, &c);
    int fail = janas_llm_chat_template(c, tmpl, -1) != JANAS_LLM_OK;
    janas_llm_chat_begin(c);
    janas_llm_chat_add(c, JANAS_LLM_ROLE_USER, "Hello.", -1);
    static int32_t first[1024];
    int32_t n1 = 0, n2 = 0, starts = 0;
    fail |= janas_llm_chat_count(c, &n1) != JANAS_LLM_OK || n1 > 1024;
    if (!fail)
        memcpy(first, c->ids, (size_t)n1 * sizeof(int32_t));
    struct timespec ts = {.tv_sec = 1, .tv_nsec = 200000000};
    nanosleep(&ts, NULL);
    fail |= janas_llm_chat_count(c, &n2) != JANAS_LLM_OK;
    int same = !fail && n1 == n2 &&
               !memcmp(first, c->ids, (size_t)n1 * sizeof(int32_t));
    for (int32_t i = 0; !fail && i < n2; i++)
        starts += c->ids[i] == im_start;
    janas_llm_chat_destroy(c);
    janas_llm_close(llm);
    if (fail || !same) {
        printf("FAIL: the prompt of one conversation changed with the clock "
               "(%d tokens, then %d)\n",
               n1, n2);
        return 1;
    }
    if (starts != 3) {
        printf("FAIL: %d <|im_start|> (the time's text made one)\n", starts);
        return 1;
    }
    printf("test_tmpl_clock: ok\n");
    return 0;
}
