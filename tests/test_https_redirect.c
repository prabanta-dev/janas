/* SPDX-License-Identifier: GPL-3.0-or-later
   Copyright (C) 2026 Maurizio Cammalleri */
/*
 * test_https_redirect.c - where the services' fetch (src/services/common/
 * https_get.c) follows a redirect: two small HTTP servers on this
 * computer, the first answering 302 to the second. To the same host it is
 * followed (the first address is the service's own, and may be local); to
 * another host only on the Internet, so "localhost" is refused - a public
 * API's redirect to 127.0.0.1 or a cloud's metadata address was fetched
 * and its body handed to the model (review of 15 Dec 2026). Linux and
 * macOS: POSIX sockets.
 */
#ifdef _WIN32
#include <stdio.h>
int main(void)
{
    printf("test_https_redirect: skipped on Windows\n");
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

#include "llm/json.h"
#include "services/common/https_get.h"

static int failures;

#define CHECK(c, ...)                                                          \
    do {                                                                       \
        if (!(c)) {                                                            \
            printf(__VA_ARGS__);                                               \
            printf("\n");                                                      \
            failures++;                                                        \
        }                                                                      \
    } while (0)

struct srv {
    int fd, port;
    char answer[512];
};

/* the answers changed by the test while a server thread may still send
   the last one */
static pthread_mutex_t answer_mu = PTHREAD_MUTEX_INITIALIZER;

static void set_answer(struct srv *s, const char *fmt, int port)
{
    pthread_mutex_lock(&answer_mu);
    snprintf(s->answer, sizeof s->answer, fmt, port);
    pthread_mutex_unlock(&answer_mu);
}

static void *serve(void *arg)
{
    struct srv *s = arg;
    for (;;) {
        int c = accept(s->fd, NULL, NULL);
        if (c < 0)
            return NULL;
        char req[2048];
        ssize_t n = recv(c, req, sizeof req, 0);
        (void)n;
        char ans[512];
        pthread_mutex_lock(&answer_mu);
        memcpy(ans, s->answer, sizeof ans);
        pthread_mutex_unlock(&answer_mu);
        size_t len = strlen(ans);
        if (send(c, ans, len, 0) != (ssize_t)len)
            perror("send");
        close(c);
    }
}

static int listen_on(struct srv *s)
{
    s->fd = socket(AF_INET, SOCK_STREAM, 0);
    struct sockaddr_in a = {.sin_family = AF_INET,
                            .sin_addr.s_addr = htonl(INADDR_LOOPBACK)};
    socklen_t al = sizeof a;
    if (s->fd < 0 || bind(s->fd, (struct sockaddr *)&a, sizeof a) != 0 ||
        listen(s->fd, 8) != 0 ||
        getsockname(s->fd, (struct sockaddr *)&a, &al) != 0)
        return -1;
    s->port = ntohs(a.sin_port);
    pthread_t t;
    return pthread_create(&t, NULL, serve, s) == 0 ? pthread_detach(t), 0 : -1;
}

int main(void)
{
    static struct srv a, b;
    snprintf(b.answer, sizeof b.answer,
             "HTTP/1.1 200 OK\r\nContent-Type: text/plain\r\n"
             "Content-Length: 6\r\nConnection: close\r\n\r\nsecret");
    if (listen_on(&b) != 0 || listen_on(&a) != 0) {
        printf("test_https_redirect: no sockets\n");
        return 1;
    }
    char url[128], err[300];
    struct janas_buf out = {0};
    /* to the same host: followed */
    set_answer(&a,
               "HTTP/1.1 302 Found\r\nLocation: http://127.0.0.1:%d/x\r\n"
               "Content-Length: 0\r\nConnection: close\r\n\r\n",
               b.port);
    snprintf(url, sizeof url, "http://127.0.0.1:%d/", a.port);
    int st = janas_https_get(url, NULL, 0, &out, err, sizeof err);
    CHECK(st == 200 && out.n == 6 && !memcmp(out.p, "secret", 6),
          "a redirect to the same host not followed: %d %s", st, err);
    /* to another host on this computer: refused */
    set_answer(&a,
               "HTTP/1.1 302 Found\r\nLocation: http://localhost:%d/x\r\n"
               "Content-Length: 0\r\nConnection: close\r\n\r\n",
               b.port);
    out.n = 0;
    st = janas_https_get(url, NULL, 0, &out, err, sizeof err);
    CHECK(st < 0, "a redirect to another host of this computer followed: %d",
          st);
    /* to the cloud's metadata address: refused before any connection */
    set_answer(&a,
               "HTTP/1.1 302 Found\r\n"
               "Location: http://169.254.169.254/latest/meta-data/\r\n"
               "Content-Length: 0\r\nConnection: close\r\n\r\n%.0d",
               0);
    st = janas_https_get(url, NULL, 0, &out, err, sizeof err);
    CHECK(st < 0, "a redirect to 169.254.169.254 followed: %d", st);
    janas_buf_free(&out);
    printf("test_https_redirect: %s\n", failures ? "FAILED" : "ok");
    return failures ? 1 : 0;
}
#endif
