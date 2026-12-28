/* SPDX-License-Identifier: GPL-3.0-or-later
   Copyright (C) 2026 Maurizio Cammalleri */
/*
 * test_hf_fetch_max.c - janas_hf_get_url_max against a server of its own
 * on the loopback that sends 2 MiB, its length said and not said: refused
 * past a cap of 1 MiB (before reading when said), taken with 4 MiB. What
 * Brebus fetched into memory was bounded at 4 GiB alone (review of 15 Dec
 * 2026, Brebus U6). Linux.
 */
#ifndef __linux__
#include <stdio.h>
int main(void)
{
    printf("test_hf_fetch_max: skipped (Linux only)\n");
    return 0;
}
#else
#include <arpa/inet.h>
#include <netinet/in.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <unistd.h>

#include "common/hf_fetch.h"

#define BODY ((size_t)2 << 20)

static int lfd;

/* each connection: a request read, 2 MiB answered (with Content-Length
   when the path says /said), the connection closed */
static void *serve(void *arg)
{
    (void)arg;
    static char zeros[65536];
    for (;;) {
        int c = accept(lfd, NULL, NULL);
        if (c < 0)
            return NULL;
        char req[2048];
        ssize_t n = recv(c, req, sizeof req - 1, 0);
        req[n > 0 ? n : 0] = 0;
        char head[200];
        int hn = strstr(req, "GET /said")
                     ? snprintf(head, sizeof head,
                                "HTTP/1.1 200 OK\r\nContent-Length: %zu\r\n"
                                "Connection: close\r\n\r\n",
                                BODY)
                     : snprintf(head, sizeof head,
                                "HTTP/1.1 200 OK\r\nConnection: close\r\n\r\n");
        if (send(c, head, (size_t)hn, MSG_NOSIGNAL) == hn)
            for (size_t at = 0; at < BODY; at += sizeof zeros)
                if (send(c, zeros, sizeof zeros, MSG_NOSIGNAL) <= 0)
                    break;
        close(c);
    }
}

int main(void)
{
    lfd = socket(AF_INET, SOCK_STREAM, 0);
    struct sockaddr_in a = {.sin_family = AF_INET,
                            .sin_addr.s_addr = htonl(INADDR_LOOPBACK)};
    socklen_t al = sizeof a;
    if (lfd < 0 || bind(lfd, (struct sockaddr *)&a, sizeof a) != 0 ||
        listen(lfd, 8) != 0 ||
        getsockname(lfd, (struct sockaddr *)&a, &al) != 0) {
        printf("test_hf_fetch_max: no socket, skipped\n");
        return 0;
    }
    pthread_t t;
    pthread_create(&t, NULL, serve, NULL);
    int port = ntohs(a.sin_port), fail = 0;
    static const char *const paths[] = {"said", "unsaid"};
    for (int k = 0; k < 2; k++) {
        char url[128], err[256];
        snprintf(url, sizeof url, "http://127.0.0.1:%d/%s", port, paths[k]);
        struct janas_buf b = {0};
        if (janas_hf_get_url_max(url, (int64_t)1 << 20, &b, err, sizeof err) ==
            0) {
            printf("FAIL: 2 MiB taken under a cap of 1 MiB (%s)\n", paths[k]);
            fail = 1;
        }
        b.n = 0;
        if (janas_hf_get_url_max(url, (int64_t)4 << 20, &b, err, sizeof err) !=
                0 ||
            b.n != BODY) {
            printf("FAIL: 2 MiB not taken under 4 MiB (%s): %s, %zu bytes\n",
                   paths[k], err, b.n);
            fail = 1;
        }
        janas_buf_free(&b);
    }
    printf("test_hf_fetch_max: %s\n", fail ? "FAIL" : "ok");
    return fail;
}
#endif
