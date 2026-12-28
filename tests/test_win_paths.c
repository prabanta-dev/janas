/* SPDX-License-Identifier: GPL-3.0-or-later
   Copyright (C) 2026 Maurizio Cammalleri */
/*
 * test_win_paths.c - the paths Windows has more than one text for (review
 * of 15 Dec 2026, P1, P2): a share's path refused before Windows is asked
 * about it (asking signed the user in to the host), a stream's name and a
 * private name in other case not taken for another file. Windows only.
 */
#include <stdio.h>
#ifndef _WIN32
int main(void)
{
    printf("test_win_paths: skipped, written for Windows\n");
    return 0;
}
#else
#include <stdlib.h>
#include <string.h>

#include "common/paths.h"
#include "services/common/private.h"

int main(void)
{
    int fail = 0;
    char out[4096];
    static const char *const shares[] = {
        "//203.0.113.9/a/b", "\\\\203.0.113.9\\a\\b", "//?/C:/x", "//./pipe/x"};
    for (size_t i = 0; i < sizeof shares / sizeof *shares; i++)
        if (janas_path_abs(shares[i]) || janas_path_real(shares[i], out)) {
            printf("FAIL: a share's path taken: %s\n", shares[i]);
            fail = 1;
        }
    /* a file, then its stream's name */
    char tmp[4096];
    const char *t = getenv("TEMP");
    snprintf(tmp, sizeof tmp, "%s\\janas-test-win-%u.pem", t ? t : ".",
             (unsigned)rand());
    FILE *f = fopen(tmp, "w");
    if (f) {
        fputs("x", f);
        fclose(f);
        char s[4200];
        snprintf(s, sizeof s, "%s::$DATA", tmp);
        if (janas_path_real(s, out)) {
            printf("FAIL: a stream's name taken: %s\n", out);
            fail = 1;
        }
        remove(tmp);
    }
    /* a private name in other case */
    if (!janas_private_path("C:/Users/me", "C:/Users/me/work/.ENV") ||
        !janas_private_path("C:/Users/me", "C:/Users/me/work/ID_RSA") ||
        !janas_private_path("C:/Users/me", "C:/Users/me/work/server.PEM")) {
        printf("FAIL: a private name in capitals taken for another\n");
        fail = 1;
    }
    printf("test_win_paths: %s\n", fail ? "FAILED" : "ok");
    return fail;
}
#endif
