/* SPDX-License-Identifier: GPL-3.0-or-later
   Copyright (C) 2026 Maurizio Cammalleri */
/*
 * test_server_evals.c - janas-server (the program beside this one, with
 * the same suffix) running an eval of 2000 inline rows of 4 KiB each,
 * graded by string_check (no model call): done in seconds. The run's whole
 * document, its inline rows with it, was written to the store at every
 * row - 2000 times 8 MB (review of 15 Dec 2026, I12). Qwen3-0.6B from the
 * models' folder to start the server (skipped without it). Linux.
 */
#ifndef __linux__
#include <stdio.h>
int main(void)
{
    printf("test_server_evals: skipped (Linux only)\n");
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

static double now(void)
{
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (double)t.tv_sec + t.tv_nsec / 1e9;
}

int main(int argc, char **argv)
{
    (void)argc;
    char self[1024], server[1200], dir[4096], model[4200], store[1200];
    snprintf(self, sizeof self, "%s", argv[0]);
    const char *suffix = strchr(basename(self), '-');
    snprintf(self, sizeof self, "%s", argv[0]);
    snprintf(server, sizeof server, "%s/janas-server%s", dirname(self),
             suffix ? suffix : "");
    if (janas_models_dir(dir, sizeof dir) != 0) {
        printf("test_server_evals: no models' folder, skipped\n");
        return 0;
    }
    snprintf(model, sizeof model, "%s/qwen3-0.6b-q4km.jns", dir);
    if (access(model, R_OK) != 0 || access(server, X_OK) != 0) {
        printf("test_server_evals: %s or %s missing, skipped\n", model, server);
        return 0;
    }
    const char *h = getenv("HOME");
    snprintf(store, sizeof store, "%s/tmp/janas-test-evals-%d", h ? h : ".",
             (int)getpid());
    int port = free_port();
    char port_s[16];
    snprintf(port_s, sizeof port_s, "%d", port);
    const char *args[] = {server, model,     "--port", port_s, "--ctx",
                          "2048", "--store", store,    NULL};
    const char *env[] = {"JANAS_GPU=0", "JANAS_NPU=0", NULL};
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
    int fail = up < 0;
    struct janas_buf o = {0};
    char eval_id[128] = "", run_id[128] = "", st[64] = "";
    if (!fail &&
        ask(port, "POST", "/v1/evals",
            "{\"name\":\"t\",\"data_source_config\":{\"type\":\"custom\","
            "\"item_schema\":{\"type\":\"object\",\"properties\":{\"x\":"
            "{\"type\":\"string\"}}}},\"testing_criteria\":[{\"type\":"
            "\"string_check\",\"name\":\"same\",\"input\":"
            "\"{{sample.output_text}}\",\"reference\":\"{{item.x}}\","
            "\"operation\":\"eq\"}]}",
            &o) == 0)
        str_of(o.p, "id", eval_id, sizeof eval_id);
    if (!eval_id[0]) {
        printf("FAIL: no eval made: %.300s\n", o.p ? o.p : "");
        fail = 1;
    }
    double took = -1;
    if (!fail) {
        struct janas_buf body = {0};
        janas_buf_puts(&body, "{\"data_source\":{\"type\":\"jsonl\",\"source\":"
                              "{\"type\":\"file_content\",\"content\":[");
        for (int i = 0; i < 2000; i++) {
            janas_buf_printf(&body, "%s{\"item\":{\"x\":\"", i ? "," : "");
            for (int k = 0; k < 4000; k++)
                janas_buf_put(&body, "a", 1);
            janas_buf_puts(&body, "\"},\"sample\":{\"output_text\":\"a\"}}");
        }
        janas_buf_puts(&body, "]}}}");
        janas_buf_put(&body, "", 1);
        char path[300];
        snprintf(path, sizeof path, "/v1/evals/%s/runs", eval_id);
        double t0 = now();
        if (ask(port, "POST", path, body.p, &o) == 0)
            str_of(o.p, "id", run_id, sizeof run_id);
        janas_buf_free(&body);
        snprintf(path, sizeof path, "/v1/evals/%s/runs/%s", eval_id, run_id);
        while (run_id[0] && now() - t0 < 120) {
            if (ask(port, "GET", path, NULL, &o) == 0 &&
                (!strcmp(str_of(o.p, "status", st, sizeof st), "completed") ||
                 !strcmp(st, "failed")))
                break;
            usleep(200000);
        }
        took = now() - t0;
        if (strcmp(st, "completed") || took > 30) {
            printf("FAIL: 2000 inline rows: %s after %.1f s\n",
                   st[0] ? st : "no run", took);
            fail = 1;
        }
    }
    janas_buf_free(&o);
    janas_proc_kill(&p, 0);
    int code;
    if (janas_proc_wait(&p, 10000, &code) != 1)
        janas_proc_kill(&p, 1);
    char rm[1400];
    snprintf(rm, sizeof rm, "rm -rf '%s'", store);
    if (system(rm) != 0)
        printf("test_server_evals: %s left\n", store);
    printf("test_server_evals: %s (%.1f s)\n", fail ? "FAIL" : "ok", took);
    return fail;
}
#endif
