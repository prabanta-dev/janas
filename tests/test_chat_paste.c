/* SPDX-License-Identifier: GPL-3.0-or-later
   Copyright (C) 2026 Maurizio Cammalleri */
/*
 * test_chat_paste.c - janas-chat (the program beside this one, with the
 * same suffix) on a pseudo-terminal, as a person uses it (review of 15 Dec
 * 2026):
 * - a paste whose first line is a command: the terminal marks it (bracketed
 *   paste), and the command is not run (it ran at once, the rest of the
 *   paste thrown away; C5);
 * - "abc", then Ctrl-C, then /quit: Ctrl-C gives the line up, so /quit
 *   ends the program (the signal was taken for a resize, the line kept,
 *   "abc/quit" sent to the model and the program went on; C8).
 * - a conversation taken up whose reply is one line of 100000 characters:
 *   shown at once (the store laid the line out again for each byte the
 *   markdown wrote, quadratic; C6).
 * Qwen3-0.6B from the models' folder (skipped without it). Linux.
 */
#ifndef __linux__
#include <stdio.h>
int main(void)
{
    printf("test_chat_paste: skipped (Linux only)\n");
    return 0;
}
#else
#define _GNU_SOURCE
#include <errno.h>
#include <libgen.h>
#include <poll.h>
#include <pty.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

#include "common/catalog.h"

static char seen[1 << 20];
static size_t n_seen;

static double now_s(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + ts.tv_nsec / 1e9;
}

/* what the program writes, kept, until want shows up or the time is over */
static int read_until(int fd, const char *want, double seconds)
{
    double end = now_s() + seconds;
    while (now_s() < end) {
        seen[n_seen] = 0;
        if (want && strstr(seen, want))
            return 1;
        struct pollfd p = {.fd = fd, .events = POLLIN};
        if (poll(&p, 1, 100) <= 0)
            continue;
        ssize_t r = read(fd, seen + n_seen, sizeof seen - 1 - n_seen);
        if (r <= 0)
            return 0; /* the program ended */
        n_seen += (size_t)r;
    }
    seen[n_seen] = 0;
    return want && strstr(seen, want);
}

static void put(int fd, const char *s)
{
    if (write(fd, s, strlen(s)) < 0)
        perror("write");
}

/* janas-chat on a pseudo-terminal of its own, in home; args after the
   model's path */
static pid_t spawn(const char *exe, const char *model, const char *home,
                   const char *const *args, int *fd)
{
    struct winsize ws = {.ws_row = 40, .ws_col = 100};
    pid_t pid = forkpty(fd, NULL, NULL, &ws);
    if (pid != 0)
        return pid;
    const char *argv[16] = {exe, model};
    int n = 2;
    for (; args[n - 2] && n < 15; n++)
        argv[n] = args[n - 2];
    argv[n] = NULL;
    setenv("HOME", home, 1);
    setenv("JANAS_GPU", "0", 1);
    setenv("TERM", "xterm-256color", 1);
    execv(exe, (char *const *)argv);
    _exit(127);
}

/* the calibration question a fresh home asks first: "not now" */
static void past_calibration(int fd)
{
    if (read_until(fd, "Choice [", 60))
        put(fd, "3\r");
}

/* a saved conversation whose reply is a single line of n characters */
static int long_reply(const char *home, size_t n)
{
    char path[1400];
    snprintf(path, sizeof path, "mkdir -p '%s/.local/share/janas/chats'", home);
    if (system(path) != 0)
        return -1;
    snprintf(path, sizeof path, "%s/.local/share/janas/chats/long.jsonl", home);
    FILE *f = fopen(path, "w");
    if (!f)
        return -1;
    fprintf(f, "{\"janas_chat\":1,\"title\":\"long\",\"created\":1,"
               "\"model\":\"Qwen3-0.6B\",\"settings\":{\"thinking\":0,"
               "\"max_reply\":4}}\n"
               "{\"role\":\"user\",\"text\":\"A long line.\",\"at\":1}\n"
               "{\"role\":\"assistant\",\"text\":\"");
    for (size_t i = 0; i < n; i++)
        fputc("abcdefghij *"[i % 12], f);
    fprintf(f, "\",\"at\":1}\n");
    return fclose(f);
}

int main(int argc, char **argv)
{
    (void)argc;
#if defined(__SANITIZE_THREAD__)
    /* ThreadSanitizer: the model's passes some 60 times slower; the times
       this test bounds would measure the sanitizer (as test_server_gone) */
    printf("test_chat_paste: skipped under ThreadSanitizer\n");
    return 0;
#endif
    char dir[4096], model[4200];
    if (janas_models_dir(dir, sizeof dir) != 0) {
        printf("test_chat_paste: no models' folder, skipped\n");
        return 0;
    }
    snprintf(model, sizeof model, "%s/qwen3-0.6b-q4km.jns", dir);
    if (access(model, R_OK) != 0) {
        printf("test_chat_paste: %s not found, skipped\n", model);
        return 0;
    }
    char self[1024], name[1024], exe[2200];
    snprintf(self, sizeof self, "%s", argv[0]);
    const char *base = strrchr(self, '/');
    snprintf(name, sizeof name, "%s", base ? base + 1 : self);
    const char *suffix = strchr(name, '-');
    snprintf(exe, sizeof exe, "%s/janas-chat%s", dirname(self),
             suffix ? suffix : "");
    const char *h = getenv("HOME");
    char home[1200];
    snprintf(home, sizeof home, "%s/tmp/janas-chat-paste-%d", h ? h : ".",
             (int)getpid());
    char mk[1300];
    snprintf(mk, sizeof mk, "mkdir -p '%s'", home);
    if (system(mk) != 0)
        return 1;
    static const char *const fresh[] = {"--no-save", "--keep-disk", "0",
                                        "--max",     "4",           NULL};
    int fd;
    pid_t pid = spawn(exe, model, home, fresh, &fd);
    if (pid < 0) {
        perror("forkpty");
        return 1;
    }
    int ok = 1;
    past_calibration(fd);
    if (!read_until(fd, "/quit to leave", 120)) {
        printf("FAIL: janas-chat did not start: %.300s\n", seen);
        ok = 0;
    }
    read_until(fd, NULL, 3); /* the prompt drawn */
    /* the paste: a command on its first line */
    n_seen = 0;
    put(fd, "\033[200~/system You are a pirate.\rSay hi.\033[201~");
    read_until(fd, NULL, 1);
    put(fd, "\r");
    if (ok && !read_until(fd, "pasted command is not run", 20)) {
        printf("FAIL: a pasted command ran (or nothing was said)\n");
        ok = 0;
    }
    read_until(fd, NULL, 2);
    /* a line given up with Ctrl-C, then /quit */
    put(fd, "abc");
    read_until(fd, NULL, 1);
    put(fd, "\003");
    read_until(fd, NULL, 1);
    put(fd, "/quit\r");
    int st = 0, gone = 0;
    for (double end = now_s() + 30; now_s() < end && !gone;) {
        read_until(fd, NULL, 0.5);
        gone = waitpid(pid, &st, WNOHANG) == pid;
    }
    if (!gone) {
        printf("FAIL: /quit after a line given up with Ctrl-C did not end "
               "janas-chat\n");
        ok = 0;
        kill(pid, SIGKILL);
        waitpid(pid, &st, 0);
    }
    close(fd);
    /* the long reply taken up, then /quit at once */
    static const char *const again[] = {"--continue", "--no-save",
                                        "--keep-disk", "0", NULL};
    if (long_reply(home, 100000) != 0) {
        printf("FAIL: the long conversation not written\n");
        ok = 0;
    } else if ((pid = spawn(exe, model, home, again, &fd)) > 0) {
        n_seen = 0;
        past_calibration(fd);
        /* /quit typed at once: read when the history has been shown */
        double t0 = now_s();
        put(fd, "/quit\r");
        gone = 0;
        for (double end = now_s() + 60; now_s() < end && !gone;) {
            read_until(fd, NULL, 0.2);
            gone = waitpid(pid, &st, WNOHANG) == pid;
        }
        double took = now_s() - t0;
        int shown = gone;
        if (!gone) {
            kill(pid, SIGKILL);
            waitpid(pid, &st, 0);
        }
        close(fd);
        if (getenv("SHOW_TIMES"))
            printf("long reply: %.2f s\n", took);
        if (!shown || took > 10) {
            printf("FAIL: a reply of one 100000-character line took %.1f s "
                   "to show%s\n",
                   took, shown ? "" : " (not shown in 60 s)");
            ok = 0;
        }
    }
    char rm[1300];
    snprintf(rm, sizeof rm, "rm -rf '%s'", home);
    if (system(rm) != 0)
        printf("test_chat_paste: %s left\n", home);
    printf("test_chat_paste: %s\n", ok ? "ok" : "FAIL");
    return ok ? 0 : 1;
}
#endif
