/* SPDX-License-Identifier: GPL-3.0-or-later
   Copyright (C) 2026 Maurizio Cammalleri */
/*
 * test_term_cols.c - the columns janas-chat gives to what it prints
 * (src/chat/term_cols.h), in the C locale, where the C library's
 * wcwidth() knows nothing past ASCII - as on macOS it told the chat
 * nothing at all, and a reply in Japanese was laid out at half its width
 * (issue #105): ASCII and accented Latin one column a character, kana,
 * ideograms, Hangul and full-width forms two, emoji two, combining marks,
 * joiners and control characters none, a stray byte of UTF-8 taken alone.
 */
#include <stdio.h>
#include <string.h>

#include "chat/term_cols.h"

static int failures;

static void cols(const char *what, const char *s, int want)
{
    int got = term_cols(s, strlen(s));
    if (got != want) {
        printf("FAIL: %s: %d columns, not %d\n", what, got, want);
        failures++;
    }
}

int main(void)
{
    cols("ASCII", "hello, world", 12);
    cols("accented Latin", "perch\xc3\xa9 citt\xc3\xa0", 12);
    /* the issue's own prompt: 人工知能について教えて */
    cols("Japanese",
         "\xe4\xba\xba\xe5\xb7\xa5\xe7\x9f\xa5\xe8\x83\xbd\xe3\x81\xab\xe3"
         "\x81\xa4\xe3\x81\x84\xe3\x81\xa6\xe6\x95\x99\xe3\x81\x88\xe3\x81"
         "\xa6",
         22);
    cols("Japanese full stop and comma", "\xe3\x80\x82\xe3\x80\x81", 4);
    cols("katakana", "\xe3\x82\xab\xe3\x82\xbf\xe3\x82\xab\xe3\x83\x8a", 8);
    cols("half-width katakana", "\xef\xbd\xb6\xef\xbe\x80", 2);
    cols("Chinese", "\xe4\xb8\xad\xe6\x96\x87", 4);
    cols("Hangul syllables", "\xed\x95\x9c\xea\xb8\x80", 4);
    cols("full-width Latin", "\xef\xbc\xa1\xef\xbc\xa2", 4);
    cols("an ideogram of plane 2", "\xf0\xa0\x80\x80", 2);
    cols("an emoji", "\xf0\x9f\x98\x80", 2);
    cols("a tick", "\xe2\x9c\x85", 2);
    cols("e and a combining acute", "e\xcc\x81", 1);
    cols("a zero width joiner",
         "a\xe2\x80\x8d"
         "b",
         2);
    cols("a zero width space",
         "a\xe2\x80\x8b"
         "b",
         2);
    cols("Cyrillic", "\xd0\xbf\xd1\x80\xd0\xb8\xd0\xb2\xd0\xb5\xd1\x82", 6);
    cols("Arabic with a mark", "\xd8\xa8\xd9\x8e", 1);
    cols("box drawing", "\xe2\x94\x80\xe2\x96\x84", 2);
    cols("a tab and a bell", "\t\a", 0);
    cols("a stray continuation byte",
         "a\x80"
         "b",
         2);
    cols("mixed",
         "AI\xe3\x81\xaf"
         "ok",
         6);
    /* one character at a time: its bytes and its columns */
    size_t used = 0;
    if (term_char_cols("\xe6\x95\x99x", 4, &used) != 2 || used != 3) {
        printf("FAIL: an ideogram's bytes\n");
        failures++;
    }
    if (term_char_cols("\xe6\x95", 2, &used) < 0 || used != 2) {
        printf("FAIL: a character cut short\n");
        failures++;
    }
    if (failures) {
        printf("test_term_cols: %d FAILED\n", failures);
        return 1;
    }
    printf("test_term_cols: ok\n");
    return 0;
}
