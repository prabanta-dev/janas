/* SPDX-License-Identifier: GPL-3.0-or-later
   Copyright (C) 2026 Maurizio Cammalleri */
/*
 * cnum.h - numbers read and written as JSON, templates and Janas's own
 * files write them, with a dot, whatever the host program's locale says
 * (LC_NUMERIC): under a comma locale "0.7" was read as 0 and 0.7 written
 * "0,7", a saved conversation no longer read back and a call's arguments
 * other than on another machine (review of 15 Dec 2026).
 */
#ifndef JANAS_COMMON_CNUM_H
#define JANAS_COMMON_CNUM_H

#include <stddef.h>

/* strtod in the C locale */
double janas_strtod(const char *s, char **end);
/* snprintf in the C locale */
int janas_snprintf_c(char *buf, size_t n, const char *fmt, ...)
    __attribute__((format(printf, 3, 4)));
/* the calling thread in the C locale's numbers until janas_cnum_end with
   what this returned (for printf-like functions of others) */
void *janas_cnum_begin(void);
void janas_cnum_end(void *was);

#endif
