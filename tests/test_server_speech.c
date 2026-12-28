/* SPDX-License-Identifier: GPL-3.0-or-later
   Copyright (C) 2026 Maurizio Cammalleri */
/*
 * test_server_speech.c - janas-server (the program beside this one, with
 * the same suffix) with whisper-small: a transcription of ten minutes of a
 * sound made here, not streamed, whose client leaves after two seconds -
 * stopped, so the next transcription answers at once. It ran to its end
 * first (review of 15 Dec 2026, fork 2 #15). Qwen3-0.6B and whisper-small
 * from the models' folder (skipped without them). Linux.
 */
#ifndef __linux__
#include <stdio.h>
int main(void)
{
    printf("test_server_speech: skipped (Linux only)\n");
    return 0;
}
#else
#include <math.h>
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



static double now(void)
{
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (double)t.tv_sec + t.tv_nsec / 1e9;
}

/* a WAV of sec seconds at 16 kHz: a wandering tone and noise */
static void wav(struct janas_buf *b, int sec)
{
    uint32_t n = (uint32_t)sec * 16000;
    char h[44];
    memcpy(h, "RIFF", 4);
    uint32_t v = 36 + n * 2;
    memcpy(h + 4, &v, 4);
    memcpy(h + 8, "WAVEfmt ", 8);
    v = 16;
    memcpy(h + 16, &v, 4);
    uint16_t s = 1;
    memcpy(h + 20, &s, 2);
    memcpy(h + 22, &s, 2);
    v = 16000;
    memcpy(h + 24, &v, 4);
    v = 32000;
    memcpy(h + 28, &v, 4);
    s = 2;
    memcpy(h + 32, &s, 2);
    s = 16;
    memcpy(h + 34, &s, 2);
    memcpy(h + 36, "data", 4);
    v = n * 2;
    memcpy(h + 40, &v, 4);
    janas_buf_put(b, h, 44);
    uint32_t x = 1;
    for (uint32_t i = 0; i < n; i++) {
        x = x * 1103515245u + 12345u;
        double f = 200 + 100 * sin(i / 4000.0);
        int16_t smp = (int16_t)(8000 * sin(i * 2 * M_PI * f / 16000) +
                                (int)((x >> 16) % 2000) - 1000);
        janas_buf_put(b, (const char *)&smp, 2);
    }
}

/* the transcription request for audio, sent; the socket, or -1 */
static int send_audio(int port, const struct janas_buf *audio)
{
    int fd = dial(port);
    if (fd < 0)
        return -1;
    struct janas_buf body = {0}, q = {0};
    janas_buf_puts(&body,
                   "--XyZ\r\nContent-Disposition: form-data; name=\"model\""
                   "\r\n\r\nwhisper\r\n--XyZ\r\nContent-Disposition: "
                   "form-data; name=\"file\"; filename=\"a.wav\"\r\n"
                   "Content-Type: audio/wav\r\n\r\n");
    janas_buf_put(&body, audio->p, audio->n);
    janas_buf_puts(&body, "\r\n--XyZ--\r\n");
    janas_buf_printf(&q,
                     "POST /v1/audio/transcriptions HTTP/1.1\r\nHost: "
                     "127.0.0.1\r\nContent-Type: multipart/form-data; "
                     "boundary=XyZ\r\nContent-Length: %zu\r\nConnection: "
                     "close\r\n\r\n",
                     body.n);
    janas_buf_put(&q, body.p, body.n);
    size_t at = 0;
    while (at < q.n) {
        ssize_t w = send(fd, q.p + at, q.n - at, 0);
        if (w <= 0)
            break;
        at += (size_t)w;
    }
    janas_buf_free(&body);
    janas_buf_free(&q);
    return fd;
}

int main(int argc, char **argv)
{
    (void)argc;
    char self[1024], server[1200], dir[4096], model[4200], speech[4200];
    snprintf(self, sizeof self, "%s", argv[0]);
    const char *suffix = strchr(basename(self), '-');
    snprintf(self, sizeof self, "%s", argv[0]);
    snprintf(server, sizeof server, "%s/janas-server%s", dirname(self),
             suffix ? suffix : "");
    if (janas_models_dir(dir, sizeof dir) != 0) {
        printf("test_server_speech: no models' folder, skipped\n");
        return 0;
    }
    snprintf(model, sizeof model, "%s/qwen3-0.6b-q4km.jns", dir);
    snprintf(speech, sizeof speech, "%s/whisper-small.jns", dir);
    if (access(model, R_OK) || access(speech, R_OK) || access(server, X_OK)) {
        printf("test_server_speech: a model or janas-server missing, "
               "skipped\n");
        return 0;
    }
    int port = free_port();
    char port_s[16];
    snprintf(port_s, sizeof port_s, "%d", port);
    const char *args[] = {server,       model,  "--port",         port_s,
                          "--ctx",      "2048", "--speech-model", speech,
                          "--no-store", NULL};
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
    for (int i = 0; i < 900 && up < 0; i++)
        if ((up = dial(port)) < 0)
            usleep(100000);
    if (up >= 0)
        close(up);
    int fail = up < 0;
    double took = -1;
    if (!fail) {
        struct janas_buf longw = {0}, shortw = {0};
        wav(&longw, 600);
        wav(&shortw, 3);
        int fd = send_audio(port, &longw);
        sleep(4);
        if (fd >= 0)
            close(fd); /* the client leaves */
        double t0 = now();
        fd = send_audio(port, &shortw);
        char b[4096];
        while (fd >= 0 && recv(fd, b, sizeof b, 0) > 0)
            ;
        if (fd >= 0)
            close(fd);
        took = now() - t0;
        if (took > 20) {
            printf("FAIL: the next transcription waited %.1f s\n", took);
            fail = 1;
        }
        janas_buf_free(&longw);
        janas_buf_free(&shortw);
    }
    janas_proc_kill(&p, 0);
    if (janas_proc_wait(&p, 30000, NULL) != 1) {
        janas_proc_kill(&p, 1);
        janas_proc_wait(&p, -1, NULL);
    }
    printf("test_server_speech: %s (the next one after %.1f s)\n",
           fail ? "FAIL" : "ok", took);
    return fail;
}
#endif
