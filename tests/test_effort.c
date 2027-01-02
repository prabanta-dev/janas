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
    /* Muse-Glimmer's: a map from each level to its strength, the level
       checked against the map */
    janas_api_template_levels(
        &t, "{%- set reasoning_effort_map = {'low': 8, 'medium': 32, 'high': "
            "256, 'xhigh': 512} -%}{%- if not (reasoning_effort is string and "
            "reasoning_effort in reasoning_effort_map) -%}");
    if (t.n_levels != 4) {
        printf("FAIL a map's keys: %d levels\n", t.n_levels);
        fails++;
    }
    if (t.def_level[0]) {
        printf("FAIL a map: a default of its own, %s\n", t.def_level);
        fails++;
    }
    same("a map: none, nearest", janas_api_effort_level(&t, "none"), "low");
    same("a map: xhigh", janas_api_effort_level(&t, "xhigh"), "xhigh");
    same("a map: max", janas_api_effort_level(&t, "max"), "xhigh");
    /* no list: nothing to map to */
    /* NemoChonk's: the effort copied with its default, then checked */
    janas_api_template_levels(
        &t, "{%- set effort = reasoning_effort | default('high', true) -%}"
            "{%- if effort not in ['low', 'high', 'max'] -%}"
            "{{- raise_exception('x') -}}{%- endif -%}");
    if (t.n_levels != 3) {
        printf("FAIL NemoChonk's levels: %d, wanted 3\n", t.n_levels);
        fails++;
    }
    same("NemoChonk, no reasoning", janas_api_effort_level(&t, "off"), "low");
    same("NemoChonk, medium", janas_api_effort_level(&t, "medium"), "high");
    same("NemoChonk, xhigh", janas_api_effort_level(&t, "xhigh"), "max");
    /* ... and another variable called effort is not the caller's */
    janas_api_template_levels(
        &t, "{%- if effort not in ['low', 'high'] -%}x{%- endif -%}");
    if (t.n_levels != 0) {
        printf("FAIL an effort of the template's own: %d levels\n", t.n_levels);
        fails++;
    }
    janas_api_template_levels(&t, "{{ reasoning_effort|default('high') }}");
    if (t.n_levels != 0) {
        printf("FAIL no list: %d levels\n", t.n_levels);
        fails++;
    }
    same("no list", janas_api_effort_level(&t, "low"), NULL);
    /* gpt-oss's: the effort written as given, for a model of three and
       none to go without: reasoning off is its lowest */
    janas_api_template_levels(
        &t, "{%- if reasoning_effort is not defined %}{%- set "
            "reasoning_effort = \"medium\" %}{%- endif %}{{- \"Reasoning: \" "
            "+ reasoning_effort + \"\\n\\n\" }}");
    if (t.n_levels != 3) {
        printf("FAIL gpt-oss's efforts: %d levels\n", t.n_levels);
        fails++;
    }
    same("gpt-oss: off", janas_api_effort_level(&t, "off"), "low");
    same("gpt-oss: xhigh", janas_api_effort_level(&t, "xhigh"), "high");
    same("gpt-oss: medium", janas_api_effort_level(&t, "medium"), "medium");
    /* Hunyuan v3's: three levels, none of them called off, and a default
       of its own that is no reasoning - reasoning off is its no_think,
       and reasoning asked with no effort named goes to its middle level,
       the higher of the two as near */
    janas_api_template_levels(
        &t, "{%- if not reasoning_effort is defined or reasoning_effort not "
            "in ['high', 'low', 'no_think'] %}{%- set reasoning_effort = "
            "'no_think' %}{%- endif %}");
    if (t.n_levels != 3 || strcmp(t.def_level, "no_think")) {
        printf("FAIL Hunyuan's list: %d levels, default %s\n", t.n_levels,
               t.def_level);
        fails++;
    }
    same("Hunyuan: off", janas_api_effort_level(&t, "off"), "no_think");
    same("Hunyuan: none", janas_api_effort_level(&t, "none"), "no_think");
    same("Hunyuan: medium", janas_api_effort_level(&t, "medium"), "high");
    same("Hunyuan: minimal", janas_api_effort_level(&t, "minimal"), "low");
    if (!janas_api_effort_is_off("no_think") ||
        janas_api_effort_is_off("low") || janas_api_effort_is_off("") ||
        janas_api_effort_is_off(NULL)) {
        printf("FAIL the names of no reasoning\n");
        fails++;
    }
    if (!fails)
        printf("test_effort: ok\n");
    return fails != 0;
}
