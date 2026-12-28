/* SPDX-License-Identifier: GPL-3.0-or-later
   Copyright (C) 2026 Maurizio Cammalleri */
/*
 * utf8.h - text made valid UTF-8 where a name comes as bytes (a multipart
 * file name, a file of the code interpreter's cage), so that the JSON it
 * goes into can be written (review of 15 Dec 2026: one such name made
 * GET /v1/files fail for every client).
 */
#ifndef JANAS_UTF8_H
#define JANAS_UTF8_H

#include <stddef.h>

/* in copied to out (cap bytes, a NUL at the end): its whole UTF-8
   characters as they are, any other byte as U+FFFD, the controls (below
   0x20 and 0x7f) left out, never a character cut at the end. The bytes
   written, the NUL aside. */
size_t janas_utf8_clean(char *out, size_t cap, const char *in);

/* 1 when s (n bytes) is valid UTF-8 */
int janas_utf8_valid(const char *s, size_t n);

#endif
