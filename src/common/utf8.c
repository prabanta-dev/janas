/* SPDX-License-Identifier: GPL-3.0-or-later
   Copyright (C) 2026 Maurizio Cammalleri */
#include "common/utf8.h"

#include <string.h>

/* the length of the valid UTF-8 character at s (n bytes left), 0 if none */
static size_t char_len(const unsigned char *s, size_t n)
{
    unsigned char c = s[0];
    size_t len = c < 0x80                ? 1
                 : c >= 0xC2 && c < 0xE0 ? 2
                 : c >= 0xE0 && c < 0xF0 ? 3
                 : c >= 0xF0 && c < 0xF5 ? 4
                                         : 0;
    if (!len || len > n)
        return 0;
    for (size_t k = 1; k < len; k++)
        if ((s[k] & 0xC0) != 0x80)
            return 0;
    /* no overlong forms, surrogates or code points past U+10FFFF */
    if (len == 3 && ((c == 0xE0 && s[1] < 0xA0) || (c == 0xED && s[1] >= 0xA0)))
        return 0;
    if (len == 4 && ((c == 0xF0 && s[1] < 0x90) || (c == 0xF4 && s[1] >= 0x90)))
        return 0;
    return len;
}

size_t janas_utf8_clean(char *out, size_t cap, const char *in)
{
    size_t w = 0;
    if (!cap)
        return 0;
    const unsigned char *s = (const unsigned char *)(in ? in : "");
    size_t n = strlen((const char *)s);
    for (size_t i = 0; i < n;) {
        size_t l = char_len(s + i, n - i);
        if (l == 1 && (s[i] < 0x20 || s[i] == 0x7f)) {
            i++;
            continue;
        }
        const char *src = l ? (const char *)s + i : "\xEF\xBF\xBD";
        size_t k = l ? l : 3;
        if (w + k >= cap)
            break;
        memcpy(out + w, src, k);
        w += k;
        i += l ? l : 1;
    }
    out[w] = 0;
    return w;
}

int janas_utf8_valid(const char *s, size_t n)
{
    for (size_t i = 0; i < n;) {
        size_t l = char_len((const unsigned char *)s + i, n - i);
        if (!l)
            return 0;
        i += l;
    }
    return 1;
}
