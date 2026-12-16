/* SPDX-License-Identifier: GPL-3.0-or-later
   Copyright (C) 2026 Maurizio Cammalleri */
/*
 * fork_check.c - several replies to one prompt, the prompt read once
 * (janas_llm_chat_hold_input, janas_llm_chat_copy): S replies to a prompt
 * of some hundreds of tokens, first each on a chat of its own that reads
 * the whole prompt, then together - the model's own chat reads it and
 * stops there, S - 1 parallel chats take a copy of it and read only its
 * last token, and all of them write side by side (janas_llm_chats_step).
 * Each reply must be the same text, greedy and then drawn with a seed of
 * each reply's own, and the reasoning too where the model reasons; the
 * copies must have read one token of the prompt each.
 *
 * Usage: fork_check <model.jns> [S=4] [max_reply=48] [lines=30]
 * (lines: the prompt's, some twenty tokens each: 150 take qwen4exp past
 * its sparse attention's budget)
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "janas/llm.h"

#define MAXC 8
#define TEXT 16384

struct reply {
    janas_llm_chat *c;
    char text[TEXT], think[TEXT];
    size_t n, nt;
    int done;
    uint32_t prompt, cached;
};

static uint32_t S, R;
static char ask[65536];

static void params(struct janas_llm_chat_params *p, int sampled, uint32_t i)
{
    janas_llm_chat_params_default(p);
    p->max_reply = (int32_t)R;
    /* no drafts: a chat alone would check them several tokens a pass,
       which the steps together do not, and a drawn reply follows other
       numbers then (qwen4exp's MTP block) */
    p->speculate = 0;
    if (sampled) {
        p->temperature = 0.8f;
        p->seed = 3000 + i;
    } else {
        p->temperature = 0;
        p->seed = 1;
    }
}

/* one piece of v's reply: 1 while it goes on, 0 when it is over */
static int take(struct reply *v)
{
    char buf[256];
    int32_t len = 0;
    int32_t r = janas_llm_chat_next(v->c, buf, sizeof buf, &len);
    if (r != JANAS_LLM_OK && r != JANAS_LLM_DONE)
        return -1;
    int th = janas_llm_chat_thinking(v->c);
    char *dst = th ? v->think : v->text;
    size_t *n = th ? &v->nt : &v->n;
    if (len > 0 && *n + (size_t)len < TEXT) {
        memcpy(dst + *n, buf, (size_t)len);
        *n += (size_t)len;
        dst[*n] = 0;
    }
    if (r == JANAS_LLM_DONE) {
        struct janas_llm_chat_stats st = {.size = sizeof st};
        janas_llm_chat_stats(v->c, &st);
        v->prompt = st.prompt_tokens;
        v->cached = st.cached_tokens;
        v->done = 1;
        return 0;
    }
    return 1;
}

static int alone(janas_llm *llm, int sampled, struct reply *v)
{
    for (uint32_t i = 0; i < S; i++) {
        struct janas_llm_chat_params p;
        params(&p, sampled, i);
        memset(&v[i], 0, sizeof(v[i]));
        if (janas_llm_chat_create(llm, &p, &v[i].c) != JANAS_LLM_OK ||
            janas_llm_chat_send(v[i].c, ask, -1) != JANAS_LLM_OK)
            return -1;
        int r;
        while ((r = take(&v[i])) > 0)
            ;
        janas_llm_chat_destroy(v[i].c);
        if (r < 0)
            return -1;
    }
    return 0;
}

/* One reply to the prompt, thrown away: the first prompt of a process is
   read while the weights still go to the GPU and the tuner still measures
   its ways, some blocks on the CPU and some on the GPU's fast prompt,
   faithful but not the same bits; the replies after it then differ from
   it, alone as well as together (Qwen3-0.6B on the laptop's Arc, 15 Dec
   2026). What is checked here is the copies, read the way the rest is. */
static int warm(janas_llm *llm)
{
    struct reply w;
    struct janas_llm_chat_params p;
    params(&p, 0, 0);
    memset(&w, 0, sizeof(w));
    if (janas_llm_chat_create(llm, &p, &w.c) != JANAS_LLM_OK ||
        janas_llm_chat_send(w.c, ask, -1) != JANAS_LLM_OK)
        return -1;
    int r;
    while ((r = take(&w)) > 0)
        ;
    janas_llm_chat_destroy(w.c);
    return r < 0 ? -1 : 0;
}

static int together(janas_llm *llm, int sampled, struct reply *v)
{
    for (uint32_t i = 0; i < S; i++) {
        struct janas_llm_chat_params p;
        params(&p, sampled, i);
        memset(&v[i], 0, sizeof(v[i]));
        int32_t rc = i == 0 ? janas_llm_chat_create(llm, &p, &v[i].c)
                            : janas_llm_chat_create_parallel(llm, &p, &v[i].c);
        if (rc != JANAS_LLM_OK) {
            printf("together: chat %u: %s\n", i, janas_llm_last_error());
            return -1;
        }
    }
    /* the first reads the prompt and stops before its first token */
    if (janas_llm_chat_send(v[0].c, ask, -1) != JANAS_LLM_OK ||
        janas_llm_chat_hold_input(v[0].c) != JANAS_LLM_OK) {
        printf("together: hold: %s\n", janas_llm_last_error());
        return -1;
    }
    for (;;) {
        struct janas_llm_chat_stats st = {.size = sizeof st};
        if (take(&v[0]) < 0 || janas_llm_chat_stats(v[0].c, &st) != 0)
            return -1;
        if (st.stage != JANAS_LLM_STAGE_INPUT)
            break;
    }
    if (v[0].n || v[0].nt) {
        printf("together: the first wrote before its hold\n");
        return -1;
    }
    for (uint32_t i = 1; i < S; i++)
        if (janas_llm_chat_copy(v[i].c, v[0].c) != JANAS_LLM_OK ||
            janas_llm_chat_send(v[i].c, ask, -1) != JANAS_LLM_OK) {
            printf("together: copy %u: %s\n", i, janas_llm_last_error());
            return -1;
        }
    int rc = 0;
    for (;;) {
        janas_llm_chat *act[MAXC];
        uint32_t idx[MAXC], na = 0;
        for (uint32_t i = 0; i < S; i++)
            if (!v[i].done) {
                act[na] = v[i].c;
                idx[na++] = i;
            }
        if (!na)
            break;
        if (janas_llm_chats_step(act, (int32_t)na) != JANAS_LLM_OK) {
            printf("together: step: %s\n", janas_llm_last_error());
            rc = -1;
            break;
        }
        for (uint32_t k = 0; k < na && rc == 0; k++)
            if (take(&v[idx[k]]) < 0)
                rc = -1;
        if (rc)
            break;
    }
    for (uint32_t i = 0; i < S; i++)
        janas_llm_chat_destroy(v[i].c);
    return rc;
}

static int compare(const char *what, const struct reply *a,
                   const struct reply *b)
{
    int bad = 0;
    for (uint32_t i = 0; i < S; i++) {
        if (a[i].n != b[i].n || a[i].nt != b[i].nt ||
            memcmp(a[i].text, b[i].text, a[i].n) ||
            memcmp(a[i].think, b[i].think, a[i].nt)) {
            printf("%s: reply %u differs:\n  alone:    %.200s\n  together: "
                   "%.200s\n",
                   what, i, a[i].nt ? a[i].think : a[i].text,
                   b[i].nt ? b[i].think : b[i].text);
            bad++;
        }
        /* a copy reads the prompt's last token only */
        if (i > 0 && b[i].cached + 1 != b[i].prompt) {
            printf("%s: reply %u read %u of its prompt's %u tokens\n", what, i,
                   b[i].prompt - b[i].cached, b[i].prompt);
            bad++;
        }
    }
    printf("%s: %s, prompt %u tokens, copies reading %u each (reply 0: "
           "\"%.60s\")\n",
           what, bad ? "DIFFERENT" : "the same replies", b[0].prompt,
           S > 1 ? b[1].prompt - b[1].cached : 0,
           b[0].n ? b[0].text : b[0].think);
    return bad;
}

int main(int argc, char **argv)
{
    if (argc < 2) {
        fprintf(stderr, "usage: fork_check <model.jns> [S] [max_reply]\n");
        return 2;
    }
    S = argc > 2 ? (uint32_t)atoi(argv[2]) : 4;
    R = argc > 3 ? (uint32_t)atoi(argv[3]) : 48;
    int lines = argc > 4 ? atoi(argv[4]) : 30;
    if (S < 2 || S > MAXC || R < 1 || lines < 1)
        return 2;
    size_t at = 0;
    for (int i = 0; i < lines && at < sizeof ask - 200; i++)
        at += (size_t)snprintf(ask + at, sizeof ask - at,
                               "Line %d: the river number %d runs past the "
                               "old mill and the stone bridge. ",
                               i, i * 7 % 13);
    snprintf(ask + at, sizeof ask - at,
             "\nWhich river numbers appear more than twice? Answer briefly.");
    struct janas_llm_params lp;
    janas_llm_params_default(&lp);
    lp.n_ctx = 4096;
    janas_llm *llm;
    if (janas_llm_open(argv[1], &lp, &llm) != JANAS_LLM_OK) {
        fprintf(stderr, "%s: %s\n", argv[1], janas_llm_last_error());
        return 1;
    }
    if (!janas_llm_parallel_ok(llm)) {
        printf("fork_check: %s takes one conversation at a time\n", argv[1]);
        return 1;
    }
    struct reply *a = calloc(S, sizeof(*a)), *b = calloc(S, sizeof(*b));
    if (warm(llm) != 0) {
        printf("fork_check: the first reply failed\n");
        return 1;
    }
    int bad = 0;
    for (int sampled = 0; sampled < 2 && a && b; sampled++) {
        const char *what = sampled ? "sampled" : "greedy";
        if (alone(llm, sampled, a) != 0 || together(llm, sampled, b) != 0) {
            printf("%s: failed\n", what);
            return 1;
        }
        bad += compare(what, a, b);
    }
    printf("fork_check: %u replies to one prompt: %s\n", S,
           bad ? "FAILED" : "ok");
    free(a);
    free(b);
    janas_llm_close(llm);
    return bad != 0;
}
