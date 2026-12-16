/* SPDX-License-Identifier: GPL-3.0-or-later
   Copyright (C) 2026 Maurizio Cammalleri */
/*
 * cnum.c - see cnum.h. POSIX: the C locale made once and taken by the
 * calling thread alone around the call (uselocale); Windows: the per-thread
 * locale of the C runtime.
 */
#include "cnum.h"

#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

#ifdef _WIN32
#include <locale.h>

void *janas_cnum_begin(void)
{
    int was = _configthreadlocale(_ENABLE_PER_THREAD_LOCALE);
    const char *cur = setlocale(LC_NUMERIC, NULL);
    char *keep = cur ? _strdup(cur) : NULL;
    setlocale(LC_NUMERIC, "C");
    void **s = malloc(2 * sizeof *s);
    if (!s) {
        free(keep);
        return NULL;
    }
    s[0] = keep;
    s[1] = (void *)(intptr_t)was;
    return s;
}

void janas_cnum_end(void *was)
{
    void **s = was;
    if (!s)
        return;
    if (s[0])
        setlocale(LC_NUMERIC, s[0]);
    if ((intptr_t)s[1] != _ENABLE_PER_THREAD_LOCALE)
        _configthreadlocale((int)(intptr_t)s[1]);
    free(s[0]);
    free(s);
}
#else
#include <locale.h>
#include <pthread.h>
#if defined(__APPLE__)
#include <xlocale.h>
#endif

static locale_t c_loc;
static pthread_once_t c_once = PTHREAD_ONCE_INIT;

static void c_make(void)
{
    c_loc = newlocale(LC_NUMERIC_MASK, "C", (locale_t)0);
}

void *janas_cnum_begin(void)
{
    pthread_once(&c_once, c_make);
    if (!c_loc)
        return NULL;
    return (void *)uselocale(c_loc);
}

void janas_cnum_end(void *was)
{
    if (was)
        uselocale((locale_t)was);
}
#endif

double janas_strtod(const char *s, char **end)
{
    void *w = janas_cnum_begin();
    double v = strtod(s, end);
    janas_cnum_end(w);
    return v;
}

int janas_snprintf_c(char *buf, size_t n, const char *fmt, ...)
{
    va_list ap;
    va_start(ap, fmt);
    void *w = janas_cnum_begin();
    int r = vsnprintf(buf, n, fmt, ap);
    janas_cnum_end(w);
    va_end(ap);
    return r;
}
