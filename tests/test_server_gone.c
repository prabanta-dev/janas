/* SPDX-License-Identifier: GPL-3.0-or-later
   Copyright (C) 2026 Maurizio Cammalleri */
/*
 * test_server_gone.c - a client that asks for a whole reply (no stream)
 * and leaves: its job stops, and the next request is answered at once.
 * The reply went on to its end before (review of 15 Dec 2026): sixteen
 * such clients filled the queue. Qwen3-0.6B from the models' folder
 * (skipped without it), its end-of-turn tokens biased away so that the
 * first reply would run to 4000 tokens; Linux.
 */
#ifndef __linux__
#include <stdio.h>
int main(void)
{
    printf("test_server_gone: skipped, written for Linux\n");
    return 0;
}
#else
#include <arpa/inet.h>
#include <netinet/in.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <time.h>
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

static int dial(int port)
{
    int fd = socket(AF_INET, SOCK_STREAM, 0);
    struct sockaddr_in a = {.sin_family = AF_INET,
                            .sin_port = htons((uint16_t)port),
                            .sin_addr.s_addr = htonl(INADDR_LOOPBACK)};
    if (fd >= 0 && connect(fd, (struct sockaddr *)&a, sizeof a) == 0)
        return fd;
    if (fd >= 0)
        close(fd);
    return -1;
}

static int post(int fd, const char *body)
{
    char head[256];
    int n = snprintf(head, sizeof head,
                     "POST /v1/chat/completions HTTP/1.1\r\nHost: "
                     "127.0.0.1\r\nContent-Type: application/json\r\n"
                     "Content-Length: %zu\r\nConnection: close\r\n\r\n",
                     strlen(body));
    return send(fd, head, (size_t)n, 0) == n &&
                   send(fd, body, strlen(body), 0) == (ssize_t)strlen(body)
               ? 0
               : -1;
}

static double now(void)
{
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (double)t.tv_sec + t.tv_nsec / 1e9;
}

int main(void)
{
#if defined(__SANITIZE_THREAD__)
    /* ThreadSanitizer: its passes some 60 times slower; the next request's time
     * measures the sanitizer */
    printf("test_server_gone: skipped under ThreadSanitizer\n");
    return 0;
#endif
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
        printf("test_server_gone: no models' folder, skipped\n");
        return 0;
    }
    snprintf(model, sizeof model, "%s/qwen3-0.6b-q4km.jns", dir);
    if (access(model, R_OK) != 0 || access(server, X_OK) != 0) {
        printf("test_server_gone: %s or %s missing, skipped\n", model, server);
        return 0;
    }
    int port = free_port();
    char port_s[16];
    snprintf(port_s, sizeof port_s, "%d", port);
    const char *argv[] = {server, model,        "--port", port_s,       "--ctx",
                          "8192", "--parallel", "1",      "--no-store", NULL};
    const char *env[] = {"JANAS_GPU=0", "JANAS_NPU=0", NULL};
    int quiet = janas_null_fd(1);
    struct janas_proc p;
    char err[256];
    if (janas_proc_start(&p, argv, env, NULL, -1, quiet, quiet, 0, err,
                         sizeof err) != 0) {
        printf("FAIL: janas-server did not start: %s\n", err);
        return 1;
    }
    int fd = -1;
    for (int i = 0; i < 600 && fd < 0; i++)
        if ((fd = dial(port)) < 0)
            usleep(100000);
    int fail = fd < 0;
    if (fd >= 0) {
        close(fd);
        /* a long reply, its end-of-turn tokens (<|im_end|>, <|endoftext|>)
           never chosen; the client gone after a second */
        int a = dial(port);
        fail |= a < 0 ||
                post(a, "{\"model\": \"x\", \"max_tokens\": 4000, "
                        "\"temperature\": 0, \"logit_bias\": {\"151645\": "
                        "-100, \"151643\": -100}, \"messages\": [{\"role\": "
                        "\"user\", \"content\": \"Count from one to ten "
                        "thousand in words.\"}]}") != 0;
        sleep(1);
        if (a >= 0)
            close(a);
        double t0 = now();
        int b = dial(port);
        char buf[4096];
        ssize_t got = 0, n;
        if (b >= 0 && post(b, "{\"model\": \"x\", \"max_tokens\": 1, "
                              "\"messages\": [{\"role\": \"user\", "
                              "\"content\": \"Hi\"}]}") == 0)
            while ((n = recv(b, buf + got, sizeof buf - 1 - (size_t)got, 0)) >
                       0 &&
                   got < (ssize_t)sizeof buf - 1)
                got += n;
        buf[got > 0 ? got : 0] = 0;
        double waited = now() - t0;
        if (b >= 0)
            close(b);
        if (!strstr(buf, " 200 ") || waited > 8) {
            printf("FAIL: the next request answered after %.1f s (%.40s)\n",
                   waited, buf);
            fail = 1;
        } else
            printf("test_server_gone: ok (the next request answered after "
                   "%.1f s)\n",
                   waited);
    }
    janas_proc_kill(&p, 0);
    if (janas_proc_wait(&p, 30000, NULL) != 1) {
        janas_proc_kill(&p, 1);
        janas_proc_wait(&p, -1, NULL);
    }
    return fail;
}
#endif
