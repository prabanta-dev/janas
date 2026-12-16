/* SPDX-License-Identifier: GPL-3.0-or-later
   Copyright (C) 2026 Maurizio Cammalleri */
/*
 * test_server_parent.c - janas-server started as Brebus starts it, with
 * JANAS_PARENT_PID: SIGTERM still ends it in order, its exit status 0. The
 * thread that watches the parent was made before the stop's signals were
 * blocked, took SIGTERM with the default action, and the server was
 * killed without its orderly stop (review of 15 Dec 2026). Qwen3-0.6B
 * from the models' folder (skipped without it); Linux.
 */
#ifndef __linux__
#include <stdio.h>
int main(void)
{
    printf("test_server_parent: skipped, written for Linux\n");
    return 0;
}
#else
#include <arpa/inet.h>
#include <netinet/in.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <unistd.h>

#include "common/catalog.h"
#include "common/proc.h"
#include "common/sysinfo.h"

static int free_port(void)
{
    int fd = socket(AF_INET, SOCK_STREAM, 0);
    struct sockaddr_in a = {.sin_family = AF_INET,
                            .sin_addr.s_addr = htonl(INADDR_LOOPBACK)};
    socklen_t al = sizeof a;
    int p = -1;
    if (fd >= 0 && bind(fd, (struct sockaddr *)&a, sizeof a) == 0 &&
        getsockname(fd, (struct sockaddr *)&a, &al) == 0)
        p = ntohs(a.sin_port);
    if (fd >= 0)
        close(fd);
    return p;
}

static int listening(int port)
{
    int fd = socket(AF_INET, SOCK_STREAM, 0);
    struct sockaddr_in a = {.sin_family = AF_INET,
                            .sin_port = htons((uint16_t)port),
                            .sin_addr.s_addr = htonl(INADDR_LOOPBACK)};
    int ok = fd >= 0 && connect(fd, (struct sockaddr *)&a, sizeof a) == 0;
    if (fd >= 0)
        close(fd);
    return ok;
}

int main(void)
{
    char exe[4096], dir[4096], model[4200], server[4200];
    if (janas_exe_path(exe, sizeof exe) <= 0)
        return 1;
    char *slash = strrchr(exe, '/'), *dash = strchr(slash, '-');
    char suffix[16] = "";
    if (dash)
        snprintf(suffix, sizeof suffix, "%s", dash);
    *slash = 0;
    snprintf(server, sizeof server, "%s/janas-server%s", exe, suffix);
    if (janas_models_dir(dir, sizeof dir) != 0) {
        printf("test_server_parent: no models' folder, skipped\n");
        return 0;
    }
    snprintf(model, sizeof model, "%s/qwen3-0.6b-q4km.jns", dir);
    if (access(model, R_OK) != 0 || access(server, X_OK) != 0) {
        printf("test_server_parent: %s or %s missing, skipped\n", model,
               server);
        return 0;
    }
    int port = free_port();
    char port_s[16], parent[64];
    snprintf(port_s, sizeof port_s, "%d", port);
    snprintf(parent, sizeof parent, "JANAS_PARENT_PID=%d", (int)getpid());
    const char *argv[] = {server,  model, "--port",     port_s,
                          "--ctx", "512", "--no-store", NULL};
    const char *env[] = {parent, "JANAS_GPU=0", "JANAS_NPU=0", NULL};
    int quiet = janas_null_fd(1);
    struct janas_proc p;
    char err[256];
    if (janas_proc_start(&p, argv, env, NULL, -1, quiet, quiet, 0, err,
                         sizeof err) != 0) {
        printf("FAIL: janas-server did not start: %s\n", err);
        return 1;
    }
    int up = 0;
    for (int i = 0; i < 600 && !up; i++) {
        up = listening(port);
        if (!up)
            usleep(100000);
    }
    janas_proc_kill(&p, 0); /* SIGTERM */
    int code = -2, ended = janas_proc_wait(&p, 30000, &code);
    if (ended != 1) {
        janas_proc_kill(&p, 1);
        janas_proc_wait(&p, -1, NULL);
    }
    int fail = !up || ended != 1 || code != 0;
    if (fail)
        printf("FAIL: janas-server under JANAS_PARENT_PID: %s, then ended %d "
               "with %d (-1: by the signal)\n",
               up ? "listening" : "never listening", ended, code);
    else
        printf("test_server_parent: ok\n");
    return fail;
}
#endif
