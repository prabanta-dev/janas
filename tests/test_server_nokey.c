/* SPDX-License-Identifier: GPL-3.0-or-later
   Copyright (C) 2026 Maurizio Cammalleri */
/*
 * test_server_nokey.c - janas-server on an address of the network without
 * a key (review of 15 Dec 2026, I0-8): it only warned, and anyone who
 * reached the port read every stored conversation and file and ran the
 * model. Now it does not start (status 2, the reason said) unless
 * --no-key asks for it; with --no-key it goes on to the model (here a
 * file that is not there, so that nothing is loaded). Linux.
 */
#ifndef __linux__
#include <stdio.h>
int main(void)
{
    printf("test_server_nokey: skipped, written for Linux\n");
    return 0;
}
#else
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/wait.h>
#include <unistd.h>

#include "common/sysinfo.h"

/* the server's status and its first line of stderr */
static int run(const char *server, int no_key, char *said, size_t n)
{
    char cmd[5000];
    snprintf(cmd, sizeof cmd,
             "'%s' --host 0.0.0.0 --port 18997 %s "
             "/nonexistent/janas-test-model.jns 2>&1 >/dev/null",
             server, no_key ? "--no-key" : "");
    FILE *p = popen(cmd, "r");
    if (!p)
        return -1;
    said[0] = 0;
    if (!fgets(said, (int)n, p))
        said[0] = 0;
    char rest[512];
    while (fgets(rest, sizeof rest, p))
        ;
    int st = pclose(p);
    return WIFEXITED(st) ? WEXITSTATUS(st) : -1;
}

int main(void)
{
    char exe[4096], server[4200], said[512];
    if (janas_exe_path(exe, sizeof exe) <= 0)
        return 1;
    char *slash = strrchr(exe, '/'), *dash = strchr(slash, '-');
    char suffix[16] = "";
    if (dash)
        snprintf(suffix, sizeof suffix, "%s", dash);
    *slash = 0;
    snprintf(server, sizeof server, "%s/janas-server%s", exe, suffix);
    if (access(server, X_OK) != 0) {
        printf("test_server_nokey: %s missing, skipped\n", server);
        return 0;
    }
    unsetenv("JANAS_API_KEY");
    int fail = 0;
    int st = run(server, 0, said, sizeof said);
    if (st != 2 || !strstr(said, "no API key")) {
        printf("FAIL: on 0.0.0.0 without a key: status %d, \"%s\"\n", st, said);
        fail = 1;
    }
    st = run(server, 1, said, sizeof said);
    if (st == 2 && strstr(said, "--no-key")) {
        printf("FAIL: --no-key refused: \"%s\"\n", said);
        fail = 1;
    }
    printf("test_server_nokey: %s\n", fail ? "FAILED" : "ok");
    return fail;
}
#endif
