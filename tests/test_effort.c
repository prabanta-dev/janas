/* SPDX-License-Identifier: GPL-3.0-or-later
   Copyright (C) 2026 Maurizio Cammalleri */
/*
 * test_effort.c - the reasoning efforts a chat template lists, and an
 * effort asked made one of them (api_template.c): Qwen4's list, a list in
 * brackets, a template with none, OpenAI's names on Qwen4's levels.
 */
#include <stdio.h>
#include <string.h>

#include "llm/chat.h"

static int fails;

static void same(const char *what, const char *got, const char *want)
{
    if (!(got == want || (got && want && !strcmp(got, want)))) {
        printf("FAIL %s: %s, wanted %s\n", what, got ? got : "NULL",
               want ? want : "NULL");
        fails++;
    }
}

int main(void)
{
    struct janas_tmpl t = {0};
    /* Qwen4-35B-A3B's */
    janas_api_template_levels(
        &t, "{%- if reasoning_effort is not none and reasoning_effort not in "
            "('xhigh', 'high', 'low', 'off') -%}{{ raise_exception('x') }}");
    if (t.n_levels != 4) {
        printf("FAIL Qwen4's list: %d levels\n", t.n_levels);
        fails++;
    }
    same("high", janas_api_effort_level(&t, "high"), "high");
    same("xhigh", janas_api_effort_level(&t, "xhigh"), "xhigh");
    same("none is off", janas_api_effort_level(&t, "none"), "off");
    /* as near to off as to low: the higher */
    same("minimal is low", janas_api_effort_level(&t, "minimal"), "low");
    same("medium is high", janas_api_effort_level(&t, "medium"), "high");
    same("max is xhigh", janas_api_effort_level(&t, "max"), "xhigh");
    same("an unknown name", janas_api_effort_level(&t, "turbo"), NULL);
    /* in brackets, double quotes */
    janas_api_template_levels(
        &t, "{% if reasoning_effort in [\"low\", \"medium\", \"high\"] %}");
    same("brackets: medium", janas_api_effort_level(&t, "medium"), "medium");
    same("brackets: none, nearest", janas_api_effort_level(&t, "none"), "low");
    same("brackets: xhigh", janas_api_effort_level(&t, "xhigh"), "high");
    /* no list: nothing to map to */
    janas_api_template_levels(&t, "{{ reasoning_effort|default('high') }}");
    if (t.n_levels != 0) {
        printf("FAIL no list: %d levels\n", t.n_levels);
        fails++;
    }
    same("no list", janas_api_effort_level(&t, "low"), NULL);
    if (!fails)
        printf("test_effort: ok\n");
    return fails != 0;
}
