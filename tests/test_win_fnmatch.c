/* SPDX-License-Identifier: GPL-3.0-or-later
   Copyright (C) 2026 Maurizio Cammalleri */
/*
 * test_win_fnmatch.c - the fnmatch Janas gives Windows (src/common/
 * win_posix.c): what glibc's answers, and in linear time - trying every
 * tail at every '*' made "*a*a*a*a*a*a*a*a*a*b" against a hundred a's run
 * for ever, a model's pattern holding the files service (review of 15 Dec
 * 2026, P9). Windows only.
 */
#include <stdio.h>
#ifndef _WIN32
int main(void)
{
    printf("test_win_fnmatch: skipped, written for Windows\n");
    return 0;
}
#else
#include <string.h>
#include <time.h>

#include <fnmatch.h>

int main(void)
{
    static const struct {
        const char *p, *s;
        int flags, match;
    } cases[] = {
        {"*.c", "main.c", 0, 1},
        {"*.c", "main.h", 0, 0},
        {"a?c", "abc", 0, 1},
        {"a?c", "ac", 0, 0},
        {"[a-c]x", "bx", 0, 1},
        {"[!a-c]x", "bx", 0, 0},
        {"[]a]", "]", 0, 1},
        {"[ab", "[ab", 0, 1},
        {"\\*", "*", 0, 1},
        {"\\*", "a", 0, 0},
        {"*a*b*c", "xxaxxbxxc", 0, 1},
        {"*a*b*c", "xxaxxcxxb", 0, 0},
        {"README*", "readme.md", FNM_CASEFOLD, 1},
        {"README*", "readme.md", 0, 0},
        {"**", "", 0, 1},
        {"*", "", 0, 1},
        {"?", "", 0, 0},
        {"a*", "a", 0, 1},
    };
    int fail = 0;
    for (size_t i = 0; i < sizeof cases / sizeof *cases; i++)
        if ((fnmatch(cases[i].p, cases[i].s, cases[i].flags) == 0) !=
            cases[i].match) {
            printf("FAIL: fnmatch(\"%s\", \"%s\") should %smatch\n", cases[i].p,
                   cases[i].s, cases[i].match ? "" : "not ");
            fail = 1;
        }
    char a[101];
    memset(a, 'a', 100);
    a[100] = 0;
    clock_t t0 = clock();
    int r = fnmatch("*a*a*a*a*a*a*a*a*a*a*a*a*b", a, 0);
    double s = (double)(clock() - t0) / CLOCKS_PER_SEC;
    if (r == 0 || s > 1) {
        printf("FAIL: a pattern of twelve stars: %s in %.2f s\n",
               r ? "no match" : "a match", s);
        fail = 1;
    }
    printf("test_win_fnmatch: %s\n", fail ? "FAIL" : "ok");
    return fail;
}
#endif
