/* SPDX-License-Identifier: GPL-3.0-or-later
   Copyright (C) 2026 Maurizio Cammalleri */
/*
 * test_server_uploads.c - janas-server (the program beside this one, with
 * the same suffix), Uploads API: an upload made of two parts, completed,
 * its File holding both - the parts are now written outside the uploads'
 * lock (review of 15 Dec 2026, D15) and the upload being joined is its own
 * state (D13). Qwen3-0.6B from the models' folder to start the server
 * (skipped without it). Linux.
 */
#ifndef __linux__
#include <stdio.h>
int main(void)
{
    printf("test_server_uploads: skipped (Linux only)\n");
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

/* a part of upload up added: its id into id */
static void part(int port, const char *up, const char *bytes, char *id,
                 size_t cap)
{
    id[0] = 0;
    int fd = dial(port);
    if (fd < 0)
        return;
    struct janas_buf body = {0}, q = {0}, out = {0};
    janas_buf_printf(&body,
                     "--XyZ\r\nContent-Disposition: form-data; name=\"data\";"
                     " filename=\"p\"\r\nContent-Type: application/"
                     "octet-stream\r\n\r\n%s\r\n--XyZ--\r\n",
                     bytes);
    janas_buf_printf(&q,
                     "POST /v1/uploads/%s/parts HTTP/1.1\r\nHost: 127.0.0.1"
                     "\r\nContent-Type: multipart/form-data; boundary=XyZ\r\n"
                     "Content-Length: %zu\r\nConnection: close\r\n\r\n",
                     up, body.n);
    janas_buf_put(&q, body.p, body.n);
    if (send(fd, q.p, q.n, 0) == (ssize_t)q.n) {
        char b[8192];
        ssize_t r;
        while ((r = recv(fd, b, sizeof b, 0)) > 0)
            janas_buf_put(&out, b, (size_t)r);
        janas_buf_put(&out, "", 1);
        char *s = strstr(out.p, "\r\n\r\n");
        if (s)
            str_of(s + 4, "id", id, cap);
    }
    close(fd);
    janas_buf_free(&body);
    janas_buf_free(&q);
    janas_buf_free(&out);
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
        printf("test_server_uploads: no models' folder, skipped\n");
        return 0;
    }
    snprintf(model, sizeof model, "%s/qwen3-0.6b-q4km.jns", dir);
    if (access(model, R_OK) != 0 || access(server, X_OK) != 0) {
        printf("test_server_uploads: %s or %s missing, skipped\n", model,
               server);
        return 0;
    }
    const char *h = getenv("HOME");
    snprintf(store, sizeof store, "%s/tmp/janas-test-uploads-%d", h ? h : ".",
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
    char uid[128] = "", p1[128] = "", p2[128] = "", st[64] = "", fid[128] = "",
         path[300], body[600];
    if (!fail &&
        ask(port, "POST", "/v1/uploads",
            "{\"filename\":\"a.txt\",\"purpose\":\"assistants\",\"bytes\":"
            "10,\"mime_type\":\"text/plain\"}",
            &o) == 0)
        str_of(o.p, "id", uid, sizeof uid);
    if (uid[0]) {
        part(port, uid, "hello", p1, sizeof p1);
        part(port, uid, "world", p2, sizeof p2);
        snprintf(path, sizeof path, "/v1/uploads/%s/complete", uid);
        snprintf(body, sizeof body, "{\"part_ids\":[\"%s\",\"%s\"]}", p1, p2);
        if (ask(port, "POST", path, body, &o) == 0)
            str_of(o.p, "status", st, sizeof st);
        struct janas_json_doc *d = janas_json_parse(o.p, o.n, NULL, 0);
        const char *f =
            d ? janas_json_str(janas_json_get(
                    janas_json_get(janas_json_root(d), "file"), "id"))
              : NULL;
        if (f)
            snprintf(fid, sizeof fid, "%s", f);
        janas_json_free(d);
    }
    if (strcmp(st, "completed") || !fid[0]) {
        printf("FAIL: the upload %s (%s / %s, file %s)\n", st[0] ? st : "none",
               p1, p2, fid);
        fail = 1;
    } else {
        snprintf(path, sizeof path, "/v1/files/%s/content", fid);
        ask(port, "GET", path, NULL, &o);
        if (strcmp(o.p, "helloworld")) {
            printf("FAIL: the file holds %.40s\n", o.p);
            fail = 1;
        }
    }
    janas_buf_free(&o);
    janas_proc_kill(&p, 0);
    if (janas_proc_wait(&p, 30000, NULL) != 1) {
        janas_proc_kill(&p, 1);
        janas_proc_wait(&p, -1, NULL);
    }
    char rm[1400];
    snprintf(rm, sizeof rm, "rm -rf '%s'", store);
    if (system(rm) != 0)
        printf("test_server_uploads: %s left\n", store);
    printf("test_server_uploads: %s\n", fail ? "FAIL" : "ok");
    return fail;
}
#endif
