/* SPDX-License-Identifier: GPL-3.0-or-later
   Copyright (C) 2026 Maurizio Cammalleri */
/*
 * test_server_proof.c - janas-server (the program beside this one, with
 * the same suffix) proves it is the one started, before its starter sends
 * the key: given JANAS_PROOF, GET /janas/proof?c=<challenge> answers
 * SHA-256(secret ":" challenge), a new answer for each challenge; without
 * it, the route is not there (review of 15 Dec 2026, Brebus I12).
 * Qwen3-0.6B from the models' folder (skipped without it). Linux.
 */
#ifndef __linux__
#include <stdio.h>
int main(void)
{
    printf("test_server_proof: skipped (Linux only)\n");
    return 0;
}
#else
#include <arpa/inet.h>
#include <libgen.h>
#include <netinet/in.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <time.h>
#include <unistd.h>

#include "common/catalog.h"
#include "common/proc.h"
#include "llm/json.h"
#include "common/proof.h"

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

/* one request, its answer's body into out (NUL-terminated) */
static int ask(int port, const char *method, const char *path, const char *body,
               struct janas_buf *out)
{
    int fd = dial(port);
    if (fd < 0)
        return -1;
    struct janas_buf q = {0};
    janas_buf_printf(&q,
                     "%s %s HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: "
                     "application/json\r\nContent-Length: %zu\r\nConnection: "
                     "close\r\n\r\n",
                     method, path, body ? strlen(body) : 0);
    if (body)
        janas_buf_puts(&q, body);
    size_t at = 0;
    while (at < q.n) {
        ssize_t w = send(fd, q.p + at, q.n - at, 0);
        if (w <= 0)
            break;
        at += (size_t)w;
    }
    janas_buf_free(&q);
    out->n = 0;
    char b[65536];
    ssize_t r;
    while ((r = recv(fd, b, sizeof b, 0)) > 0)
        janas_buf_put(out, b, (size_t)r);
    close(fd);
    janas_buf_put(out, "", 1);
    char *s = strstr(out->p, "\r\n\r\n");
    if (!s)
        return -1;
    s += 4;
    memmove(out->p, s, strlen(s) + 1);
    out->n = strlen(out->p);
    return 0;
}

static const char *str_of(const char *json, const char *key, char *v,
                          size_t cap)
{
    v[0] = 0;
    struct janas_json_doc *d = janas_json_parse(json, strlen(json), NULL, 0);
    const char *s =
        d ? janas_json_str(janas_json_get(janas_json_root(d), key)) : NULL;
    if (s)
        snprintf(v, cap, "%s", s);
    janas_json_free(d);
    return v;
}

int main(int argc, char **argv)
{
    (void)argc;
    char self[1024], server[1200], dir[4096], model[4200];
    snprintf(self, sizeof self, "%s", argv[0]);
    const char *suffix = strchr(basename(self), '-');
    snprintf(self, sizeof self, "%s", argv[0]);
    snprintf(server, sizeof server, "%s/janas-server%s", dirname(self),
             suffix ? suffix : "");
    if (janas_models_dir(dir, sizeof dir) != 0) {
        printf("test_server_proof: no models' folder, skipped\n");
        return 0;
    }
    snprintf(model, sizeof model, "%s/qwen3-0.6b-q4km.jns", dir);
    if (access(model, R_OK) != 0 || access(server, X_OK) != 0) {
        printf("test_server_proof: %s or %s missing, skipped\n", model, server);
        return 0;
    }
    char secret[65], env_proof[80];
    janas_proof_random(secret);
    snprintf(env_proof, sizeof env_proof, "JANAS_PROOF=%s", secret);
    int fail = 0;
    for (int with = 1; with >= 0; with--) {
        int port = free_port();
        char port_s[16];
        snprintf(port_s, sizeof port_s, "%d", port);
        const char *args[] = {server,  model,  "--port",     port_s,
                              "--ctx", "1024", "--no-store", NULL};
        const char *env[] = {"JANAS_GPU=0", "JANAS_NPU=0", "JANAS_API_KEY=k",
                             with ? env_proof : NULL, NULL};
        int quiet = janas_null_fd(1);
        struct janas_proc p;
        char err[256];
        if (janas_proc_start(&p, args, env, NULL, -1, quiet, quiet, 0, err,
                             sizeof err) != 0) {
            printf("FAIL: janas-server did not start: %s\n", err);
            return 1;
        }
        int up = -1;
        for (int i = 0; i < 600 && up < 0; i++)
            if ((up = dial(port)) < 0)
                usleep(100000);
        if (up >= 0)
            close(up);
        struct janas_buf o = {0};
        char ch[65], want[65], got[65], path[120];
        for (int k = 0; k < 2 && up >= 0; k++) {
            janas_proof_random(ch);
            janas_proof_answer(secret, ch, want);
            snprintf(path, sizeof path, "/janas/proof?c=%s", ch);
            got[0] = 0;
            if (ask(port, "GET", path, NULL, &o) == 0)
                str_of(o.p, "proof", got, sizeof got);
            if (with && strcmp(got, want)) {
                printf("FAIL: the proof %s, not %s\n", got, want);
                fail = 1;
            }
            if (!with && got[0]) {
                printf("FAIL: a proof given with no secret\n");
                fail = 1;
            }
        }
        if (up < 0)
            fail = 1;
        janas_buf_free(&o);
        janas_proc_kill(&p, 0);
        if (janas_proc_wait(&p, 30000, NULL) != 1) {
            janas_proc_kill(&p, 1);
            janas_proc_wait(&p, -1, NULL);
        }
    }
    printf("test_server_proof: %s\n", fail ? "FAIL" : "ok");
    return fail;
}
#endif
