/* SPDX-License-Identifier: GPL-3.0-or-later
   Copyright (C) 2026 Maurizio Cammalleri */
/*
 * test_arch.c - an architecture is found by its whole name: by the name's
 * own length (as Brebus and the converter ask, from a GGUF's string) and
 * by a field's size (as the loader asks, from a JNS header), and a name
 * that is only the beginning of one Janas runs - an older model's - is not
 * that one.
 */
#include <stdio.h>
#include <string.h>

#include "llm/arch.h"

static int failures;

static void found(const char *name, int want)
{
    int by_length = janas_arch_find(name, (unsigned)strlen(name)) != NULL;
    char field[32] = "";
    snprintf(field, sizeof field, "%s", name);
    int by_field = janas_arch_find(field, sizeof field) != NULL;
    if (by_length != want || by_field != want) {
        printf("\"%s\": %s by its length, %s by a field of 32 bytes, wanted "
               "%s\n",
               name, by_length ? "found" : "not found",
               by_field ? "found" : "not found", want ? "found" : "not found");
        failures++;
    }
}

int main(void)
{
    static const char *const known[] = {
        "qwen3",         "llama",         "qwen3moe", "qwen3next",
        "qwen35moe",     "qwen35",        "qwen4exp", "nemotron_h_moe",
        "deepseek4",     "inkling2_loop", "gemma4",   "muse-glimmer",
        "nanbeige",      "zaya1",         "qwen2",    "minicpm5_moe",
        "aion",          "mellum",        "spark2_5", "k2-horizon",
        "hunyuan-dense", "lfm3",          "lfm2",     "lfm2moe",
        "granite",       "bailingmoe3",   "hy_v3",    "flint",
        "deepseek2",     "dory2",         "gpt-oss",  "phi3",
        "gemma3"};
    for (size_t i = 0; i < sizeof(known) / sizeof(known[0]); i++)
        found(known[i], 1);
    /* llama.cpp's names of models Janas does not run, each the beginning
       of one it does; and names that are not names */
    static const char *const unknown[] = {
        "gemma",         "qwen",       "deepseek", "inkling2",
        "nemotron_h",    "qwen3n",     "q",        "",
        "gemma4x",       "qwen35moe2", "llama4",   "muse",
        "muse-glimmer2", "muse-spark"};
    for (size_t i = 0; i < sizeof(unknown) / sizeof(unknown[0]); i++)
        found(unknown[i], 0);
    /* a name that fills its bytes with no end after it */
    const char tight[5] = {'q', 'w', 'e', 'n', '3'};
    const struct janas_arch *a = janas_arch_find(tight, sizeof tight);
    if (!a || strcmp(a->name, "qwen3") != 0) {
        printf("five bytes \"qwen3\" with no end: %s\n", a ? a->name : "none");
        failures++;
    }
    /* the one family a chat leaves reasoning on for, when told nothing */
    static const char *const names[] = {"zaya1", "qwen3", "qwen35moe",
                                        "gemma4"};
    for (size_t i = 0; i < sizeof(names) / sizeof(names[0]); i++) {
        a = janas_arch_find(names[i], (unsigned)strlen(names[i]));
        int want = strcmp(names[i], "zaya1") == 0;
        if (!a || a->think_chat != want) {
            printf("\"%s\": reasoning advised in a chat %d, wanted %d\n",
                   names[i], a ? a->think_chat : -1, want);
            failures++;
        }
    }
    /* a family whose files with experts go by another row (K2-Horizon):
       the row is there, and it is the mixture's */
    a = janas_arch_find("k2-horizon", 10);
    const struct janas_arch *mx =
        a && a->mixture
            ? janas_arch_find(a->mixture, (unsigned)strlen(a->mixture))
            : NULL;
    if (!a || a->cpm || a->mova || !mx || !mx->cpm || !mx->mova ||
        !mx->gate_soft || !mx->group_norm || mx->mixture) {
        printf("k2-horizon: its mixture's row missing or not a mixture's\n");
        failures++;
    }
    printf("test_arch: %s\n", failures ? "FAILED" : "ok");
    return failures ? 1 : 0;
}
