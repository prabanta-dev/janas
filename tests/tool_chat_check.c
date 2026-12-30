/* SPDX-License-Identifier: GPL-3.0-or-later
   Copyright (C) 2026 Maurizio Cammalleri */
/*
 * tool_chat_check.c - a model calls a tool and answers from what the tool
 * said, through the public API: the question, the reply's calls, the
 * tool's answer, the reply to it.
 *
 *   tool_chat_check MODEL.jns|MODEL.gguf
 *
 * Passes (exit 0) when the first reply calls get_weather for Rome and the
 * second names the temperature the tool gave (17). A tool run by hand: it
 * opens the model.
 */
#include <stdio.h>
#include <string.h>

#include "janas/llm.h"

static const char TOOLS[] =
    "[{\"type\":\"function\",\"function\":{\"name\":\"get_weather\","
    "\"description\":\"The weather forecast of a city\",\"parameters\":"
    "{\"type\":\"object\",\"properties\":{\"city\":{\"type\":\"string\"},"
    "\"days\":{\"type\":\"integer\"}},\"required\":[\"city\"]}}}]";

/* reads a reply to its end into buf (NUL-terminated), printing it */
static int read_reply(janas_llm_chat *c, char *buf, size_t cap)
{
    size_t n = 0;
    for (;;) {
        char piece[512];
        int32_t len = 0;
        int32_t rc = janas_llm_chat_next(c, piece, sizeof piece, &len);
        if (rc != JANAS_LLM_OK && rc != JANAS_LLM_DONE) {
            printf("\nreply: %s\n", janas_llm_last_error());
            return -1;
        }
        if (len > 0 && n + (size_t)len < cap) {
            memcpy(buf + n, piece, (size_t)len);
            n += (size_t)len;
        }
        if (rc == JANAS_LLM_DONE)
            break;
    }
    buf[n] = 0;
    printf("text: [%s]\n", buf);
    return 0;
}

int main(int argc, char **argv)
{
    if (argc < 2) {
        fprintf(stderr, "usage: tool_chat_check MODEL\n");
        return 2;
    }
    struct janas_llm_params mp;
    janas_llm_params_default(&mp);
    mp.n_ctx = 8192;
    janas_llm *llm = NULL;
    if (janas_llm_open(argv[1], &mp, &llm) != JANAS_LLM_OK || !llm) {
        printf("%s: %s\n", argv[1], janas_llm_last_error());
        return 1;
    }
    struct janas_llm_chat_params cp;
    janas_llm_chat_params_default(&cp);
    janas_llm_chat *c = NULL;
    static char text[16384], name[128], args[4096];
    int ok = janas_llm_chat_create(llm, &cp, &c) == JANAS_LLM_OK;
    if (ok && janas_llm_chat_tools(c, TOOLS, -1) != JANAS_LLM_OK) {
        printf("tools: %s\n", janas_llm_last_error());
        ok = 0;
    }
    ok = ok &&
         janas_llm_chat_send(
             c, "What will the weather be in Rome over the next 2 days?", -1) ==
             JANAS_LLM_OK &&
         read_reply(c, text, sizeof text) == 0;
    int32_t calls = ok ? janas_llm_chat_calls(c) : 0, nl = 0, al = 0;
    printf("calls: %d\n", calls);
    int called = 0;
    for (int32_t i = 0; i < calls; i++) {
        janas_llm_chat_call(c, i, name, sizeof name - 1, &nl, args,
                            sizeof args - 1, &al);
        name[nl] = args[al] = 0;
        printf("call %d: %s %s\n", i, name, args);
        called |= !strcmp(name, "get_weather") && strstr(args, "Rome") != NULL;
    }
    int answered = 0;
    if (called) {
        const char *res[8];
        for (int32_t i = 0; i < calls && i < 8; i++)
            res[i] = "{\"city\": \"Rome\", \"forecast\": \"sunny\", "
                     "\"temperature_celsius\": 17}";
        if (janas_llm_chat_send_results(c, calls < 8 ? calls : 8, res, NULL) !=
            JANAS_LLM_OK)
            printf("results: %s\n", janas_llm_last_error());
        else if (read_reply(c, text, sizeof text) == 0)
            answered = strstr(text, "17") != NULL;
    }
    printf("tool_chat_check: %s\n", called && answered ? "ok"
                                    : called
                                        ? "FAILED (no answer from the tool's)"
                                        : "FAILED (no call)");
    janas_llm_chat_destroy(c);
    janas_llm_close(llm);
    return called && answered ? 0 : 1;
}
