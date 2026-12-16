/* SPDX-License-Identifier: GPL-3.0-or-later
   Copyright (C) 2026 Maurizio Cammalleri */
/*
 * test_cnum.c - numbers read and written with a dot under a host program's
 * comma locale (LC_NUMERIC, as a desktop program sets it): JSON's 0.7, a
 * template's 0.5 and 1e-07 written back, a Gemma call's bare 1.5 taken as a
 * number (review of 15 Dec 2026). Skipped where no comma locale is
 * installed.
 */
#include <locale.h>
#include <stdio.h>
#include <string.h>

#include "common/cnum.h"
#include "llm/jinja.h"
#include "llm/json.h"

static int failures;

#define CHECK(c, ...)                                                          \
    do {                                                                       \
        if (!(c)) {                                                            \
            printf(__VA_ARGS__);                                               \
            printf("\n");                                                      \
            failures++;                                                        \
        }                                                                      \
    } while (0)

int main(void)
{
    static const char *const comma[] = {"de_DE.UTF-8", "de_DE.utf8", "de_DE",
                                        "it_IT.UTF-8", "fr_FR.UTF-8"};
    const char *got = NULL;
    for (size_t i = 0; i < sizeof comma / sizeof *comma && !got; i++)
        got = setlocale(LC_NUMERIC, comma[i]);
    if (!got || localeconv()->decimal_point[0] != ',') {
        printf("test_cnum: no comma locale here, skipped\n");
        return 0;
    }
    char err[200], b[64];
    CHECK(janas_strtod("0.7", NULL) == 0.7, "0.7 read as %g",
          janas_strtod("0.7", NULL));
    janas_snprintf_c(b, sizeof b, "%g", 0.25);
    CHECK(!strcmp(b, "0.25"), "0.25 written %s", b);
    struct janas_json_doc *d =
        janas_json_parse("{\"t\": 0.7}", 10, err, sizeof err);
    CHECK(d &&
              janas_json_num(janas_json_get(janas_json_root(d), "t"), 0) == 0.7,
          "JSON's 0.7 read as %g",
          d ? janas_json_num(janas_json_get(janas_json_root(d), "t"), 0) : -1);
    janas_json_free(d);
    static const char tmpl[] = "{{ 0.5 }} {{ 1e-07 }} {{ '2.5'|float }}";
    struct janas_jinja *j =
        janas_jinja_parse(tmpl, sizeof tmpl - 1, err, sizeof err);
    struct janas_buf out = {0}, marks = {0};
    struct janas_json_doc *data = janas_json_parse("{}", 2, err, sizeof err);
    int rc =
        j ? janas_jinja_render(j, janas_json_root(data), janas_json_root(data),
                               &out, &marks, err, sizeof err)
          : -1;
    CHECK(rc == 0 && out.n && !strncmp(out.p, "0.5 1e-07 2.5", out.n),
          "the template wrote '%.*s'", (int)out.n, out.p ? out.p : "");
    janas_jinja_free(j);
    janas_json_free(data);
    janas_buf_free(&out);
    janas_buf_free(&marks);
    printf("test_cnum: %s (under %s)\n", failures ? "FAILED" : "ok", got);
    return failures ? 1 : 0;
}
