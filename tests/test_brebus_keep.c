/* SPDX-License-Identifier: GPL-3.0-or-later
   Copyright (C) 2026 Maurizio Cammalleri */
/*
 * test_brebus_keep.c - Brebus's page keeps every message of a chat (issue
 * #103): a save the workspace refuses is tried again and said, a chat is
 * not left in the middle of a reply without asking, and a reply is saved
 * in the chat it was asked in - tests/brebus_page/keep.js, run by node
 * from the repository's root on the page's own functions. Skipped where
 * node is not in the PATH, and on Windows (the page is the same).
 */
#include <stdio.h>

#ifdef _WIN32
int main(void)
{
    printf("test_brebus_keep: skipped on Windows (the same page as on "
           "Linux)\n");
    return 0;
}
#else
#include "node_run.h"

int main(void)
{
    char node[4096], out[1 << 14];
    (void)node_addon; /* the module's: not needed here */
    node_bare = 1;    /* JavaScript only: no sanitizer in node */
    if (!node_find(node, sizeof(node))) {
        printf("test_brebus_keep: skipped, no node in the PATH\n");
        return 0;
    }
    if (access("tests/brebus_page/keep.js", R_OK) != 0) {
        printf("test_brebus_keep: FAIL, run it from the repository's root\n");
        return 1;
    }
    int st = node_run(node, NULL,
                      "require(require('path').resolve("
                      "'tests/brebus_page/keep.js'))",
                      NULL, NULL, 60, out, sizeof(out));
    fputs(out, stdout);
    if (st != 0) {
        printf("test_brebus_keep: FAIL (node exit %d)\n", st);
        return 1;
    }
    return 0;
}
#endif
