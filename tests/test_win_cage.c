/* SPDX-License-Identifier: GPL-3.0-or-later
   Copyright (C) 2026 Maurizio Cammalleri */
/*
 * test_win_cage.c - the Windows cage's folders (review of 15 Dec 2026,
 * P5): each workspace a temporary folder of its own (one for every
 * workspace let one session read what another wrote), the same for the
 * same workspace written in another case or with the other slash. The
 * AppContainer itself needs Windows (wine has none). Windows only.
 */
#include <stdio.h>
#ifndef _WIN32
int main(void)
{
    printf("test_win_cage: skipped, written for Windows\n");
    return 0;
}
#else
#include <string.h>

#include "common/sandbox.h"

int main(void)
{
    char a[4200], b[4200], a2[4200];
    int fail = janas_sandbox_tmp_dir("C:\\work\\A", a, sizeof a) != 0 ||
               janas_sandbox_tmp_dir("C:\\work\\B", b, sizeof b) != 0 ||
               janas_sandbox_tmp_dir("c:/WORK/a", a2, sizeof a2) != 0;
    if (fail)
        printf("FAIL: no temporary folder named\n");
    else if (!strcmp(a, b))
        printf("FAIL: two workspaces share %s\n", a), fail = 1;
    else if (strcmp(a, a2))
        printf("FAIL: one workspace, two folders: %s %s\n", a, a2), fail = 1;
    printf("test_win_cage: %s\n", fail ? "FAIL" : "ok");
    return fail;
}
#endif
