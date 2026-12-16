/* SPDX-License-Identifier: GPL-3.0-or-later
   Copyright (C) 2026 Maurizio Cammalleri */
/*
 * test_tex.c - janas-chat's formulas as text (src/chat/tex.h): a few as a
 * model writes them, and those cut short - a group never closed, a formula
 * ending with "{" - which read past the formula with a length of
 * (size_t)-1 before 16 Dec 2026.
 */
#include <stdio.h>
#include <string.h>

#include "chat/tex.h"

static int failures;

static void one(const char *in, const char *want)
{
    char buf[256];
    struct tex_out o = {.p = buf, .cap = sizeof buf};
    buf[0] = 0;
    tex_conv(in, strlen(in), &o);
    if (want && strcmp(buf, want)) {
        printf("tex '%s': '%s', want '%s'\n", in, buf, want);
        failures++;
    }
}

int main(void)
{
    one("\\frac{a+b}{2}", "(a+b)/2");
    /* cut short: anything, but within the formula */
    static const char *const cut[] = {"{",          "x^{",    "\\frac{a}{",
                                      "\\frac{",    "a_{{b}", "\\sqrt{",
                                      "\\frac{a+b", "{{{{",   "x^"};
    for (size_t i = 0; i < sizeof cut / sizeof *cut; i++)
        one(cut[i], NULL);
    printf("test_tex: %s\n", failures ? "FAILED" : "ok");
    return failures ? 1 : 0;
}
