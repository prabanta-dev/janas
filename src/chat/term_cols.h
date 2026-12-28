/* SPDX-License-Identifier: GPL-3.0-or-later
   Copyright (C) 2026 Maurizio Cammalleri */
/* term_cols.h - the columns a terminal gives to UTF-8 text, for everything
   janas-chat lays out (term.h). On its own, so that tests/test_term_cols.c
   reads the same functions. */
#ifndef JANAS_CHAT_TERM_COLS_H
#define JANAS_CHAT_TERM_COLS_H

#include <stddef.h>
#include <stdint.h>

#include "term_width.h"

/*
 * Columns, which are neither bytes nor characters: a tick or an ideogram
 * takes two of them, a combining accent none. The chat used to count the
 * lead bytes of the UTF-8, so a reply with a tick in it - and a model puts
 * them everywhere - wrapped short and the box drifted. Then it asked the C
 * library's wcwidth(), which answers only for the locale's character set
 * and only where wchar_t is Unicode and says so: macOS does not say so,
 * every ideogram counted one column there, a line of Japanese was taken
 * for half its width, and the reply being written was redrawn from too
 * few lines up, its fragments left on the screen again and again (issue
 * #105); Windows has no wcwidth(). Now the chat's own tables, the same
 * everywhere and in any locale: term_width.h, made by tools/gen_width.c
 * from the Unicode Character Database.
 *
 * term_char_cols reads one character and says how wide it is and how many
 * bytes it took.
 */
/* whether cp is in one of the n rising ranges of t */
static int term_in_ranges(const uint32_t t[][2], size_t n, uint32_t cp)
{
    size_t lo = 0, hi = n;
    while (lo < hi) {
        size_t mid = (lo + hi) / 2;
        if (cp < t[mid][0])
            hi = mid;
        else if (cp > t[mid][1])
            lo = mid + 1;
        else
            return 1;
    }
    return 0;
}

/* The columns of the code point cp: none for the control characters and
   what joins the character before it, two for the wide, else one. */
static int term_cp_cols(uint32_t cp)
{
    if (cp < 0x20 || (cp >= 0x7f && cp < 0xa0))
        return 0; /* unprintable: it takes no room of its own */
    if (cp < 0x300)
        return 1; /* ASCII and Latin, the most of what is written */
    if (term_in_ranges(TERM_ZERO, sizeof(TERM_ZERO) / sizeof(TERM_ZERO[0]), cp))
        return 0;
    return term_in_ranges(TERM_WIDE, sizeof(TERM_WIDE) / sizeof(TERM_WIDE[0]),
                          cp)
               ? 2
               : 1;
}

static int term_char_cols(const char *s, size_t n, size_t *bytes)
{
    unsigned char c = (unsigned char)s[0];
    size_t len = c < 0x80 ? 1 : c < 0xe0 ? 2 : c < 0xf0 ? 3 : 4;
    if (c >= 0x80 && c < 0xc0) /* a stray continuation byte: one at a time */
        len = 1;
    if (len > n)
        len = n;
    if (bytes)
        *bytes = len;
    uint32_t cp = c < 0x80   ? c
                  : c < 0xe0 ? (uint32_t)(c & 0x1f)
                  : c < 0xf0 ? (uint32_t)(c & 0x0f)
                             : (uint32_t)(c & 0x07);
    for (size_t i = 1; i < len; i++)
        cp = (cp << 6) | ((unsigned char)s[i] & 0x3f);
    return term_cp_cols(cp);
}

/* The columns of n bytes of UTF-8. */
static int term_cols(const char *s, size_t n)
{
    int cols = 0;
    for (size_t i = 0; i < n;) {
        size_t used;
        cols += term_char_cols(s + i, n - i, &used);
        i += used ? used : 1;
    }
    return cols;
}

#endif
