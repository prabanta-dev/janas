/* SPDX-License-Identifier: GPL-3.0-or-later
   Copyright (C) 2026 Maurizio Cammalleri */
/*
 * replace.h - a file of the user's editor written whole or not at all
 * (review of 15 Dec 2026, S3): a new file beside it, renamed over it, so
 * that it is never missing; a link's target written, not the link
 * replaced; the old file's mode kept; the new one made by this process
 * alone (O_EXCL, no link followed) and on the disk before its rename.
 */
#ifndef JANAS_SETUP_REPLACE_H
#define JANAS_SETUP_REPLACE_H

#include <stddef.h>

/* text (n bytes) as the content of path: 0, or -1 */
int janas_setup_replace(const char *path, const char *text, size_t n);

#include <stdio.h>

/* The same for a file written through a FILE: a new one beside path's
   target (its name into tmp), and then janas_setup_commit to put it in
   place (closing it): 0, or -1 with the new file removed. */
FILE *janas_setup_begin(const char *path, char *tmp, size_t cap, char *file,
                        size_t fcap);
int janas_setup_commit(FILE *f, const char *tmp, const char *file);

#endif
