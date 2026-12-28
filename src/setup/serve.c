/* SPDX-License-Identifier: GPL-3.0-or-later
   Copyright (C) 2026 Maurizio Cammalleri */
/*
 * serve.c - janas-setup serve: the servers of the plan janas-setup editor
 * saved, one janas-server for each model, until Ctrl+C; when one stops,
 * the other is stopped too, so that the editor never finds half of it.
 */
#include "serve.h"

#include <pthread.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#ifdef _WIN32
#include <winsock2.h>
#define CLOSE_SOCK closesocket
#else
#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#define CLOSE_SOCK close
#endif

#include "common/proc.h"
#include "common/sock.h"
#include "common/stop.h"
#include "common/sysinfo.h"
#include "calib.h"
#include "plan.h"

static atomic_int stopping;

static void *await_stop(void *arg)
{
    (void)arg;
    janas_stop_wait();
    atomic_store(&stopping, 1);
    return NULL;
}

/* janas-server beside this program, with its variant's suffix
   (janas-setup-asan runs janas-server-asan), else from PATH */
static void server_path(char *buf, size_t len)
{
    char self[4096];
    if (janas_exe_path(self, sizeof self) > 0) {
        char *base = strrchr(self, '/');
        const char *tail = base ? strstr(base, "janas-setup") : NULL;
        if (tail) {
            *base = 0;
            snprintf(buf, len, "%s/janas-server%s", self,
                     tail + strlen("janas-setup"));
            return;
        }
    }
    snprintf(buf, len, "janas-server");
}

static int start(struct janas_proc *p, const char *server, const char *path,
                 const char *name, int port, unsigned ctx, int monitor,
                 int calibrate, int store)
{
    char sport[16], sctx[16], err[256];
    snprintf(sport, sizeof sport, "%d", port);
    snprintf(sctx, sizeof sctx, "%u", ctx ? ctx : SETUP_CTX);
    const char *argv[] = {server,  path, "--port", sport, "--name", name,
                          "--ctx", sctx, NULL,     NULL,  NULL,     NULL};
    int a = 8;
    if (monitor)
        argv[a++] = "--monitor";
    if (calibrate)
        argv[a++] = "--calibrate";
    /* one server keeps the conversations on disk: the store's folder is
       one server's at a time, and the second would stop on it */
    if (!store)
        argv[a++] = "--no-store";
    printf("== %s on http://127.0.0.1:%d\n", name, port);
    if (monitor)
        printf("   the engine at work: http://127.0.0.1:%d/monitor\n", port);
    fflush(stdout);
    /* the server ends with janas-setup however it ends (a crash, a kill):
       it watches this process (review of 15 Dec 2026, S1) */
    static char parent[40];
    snprintf(parent, sizeof parent, "JANAS_PARENT_PID=%ld", (long)getpid());
    const char *env[] = {parent, NULL};
    if (janas_proc_start(p, argv, env, NULL, -1, -1, -1, JANAS_PROC_GROUP, err,
                         sizeof err) != 0) {
        fprintf(stderr, "janas-setup: cannot start %s: %s\n", server, err);
        return -1;
    }
    return 0;
}

/* the calibration of the server on port: 1 under way (or asked), 0 not,
   -1 no answer yet (still loading the model) */
static int cal_state(int port, double *fraction, double *seconds, int *tuned)
{
    janas_sock_init();
    int fd = (int)socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0)
        return -1;
    struct sockaddr_in a = {.sin_family = AF_INET,
                            .sin_port = htons((uint16_t)port)};
    a.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    char req[600], buf[4096];
    size_t n = 0;
    /* the key the servers were given (they inherit JANAS_API_KEY): without
       it every poll had 401 and the wait never ended (S2) */
    const char *key = getenv("JANAS_API_KEY");
    char auth[400] = "";
    if (key && *key && strlen(key) < 300 && !strpbrk(key, "\r\n"))
        snprintf(auth, sizeof auth, "Authorization: Bearer %s\r\n", key);
    int len = snprintf(req, sizeof req,
                       "GET /janas/calibration HTTP/1.1\r\nHost: "
                       "127.0.0.1:%d\r\n%sConnection: close\r\n\r\n",
                       port, auth);
    /* never waiting for ever on whatever listens there (S2) */
#ifdef _WIN32
    DWORD tmo = 5000;
#else
    struct timeval tmo = {.tv_sec = 5};
#endif
    setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, (const char *)&tmo, sizeof tmo);
    if (connect(fd, (struct sockaddr *)&a, sizeof a) == 0 &&
        send(fd, req, len, 0) == len)
        for (long r; n < sizeof buf - 1 &&
                     (r = recv(fd, buf + n, (int)(sizeof buf - 1 - n), 0)) > 0;)
            n += (size_t)r;
    CLOSE_SOCK(fd);
    buf[n] = 0;
    const char *body = strstr(buf, "\r\n\r\n"), *f, *t;
    if (!strncmp(buf, "HTTP/1.1 401", 12) || !strncmp(buf, "HTTP/1.1 403", 12))
        return -2; /* it wants a key we do not have */
    /* a 200 is the server's only when it says whether it calibrates:
       another program on the port answered 200 to anything and was taken
       for it (review of 15 Dec 2026, S6) */
    if (strncmp(buf, "HTTP/1.1 200", 12) != 0 || !body ||
        !strstr(body, "\"running\": "))
        return -1;
    if ((f = strstr(body, "\"fraction\": ")))
        *fraction = atof(f + 12);
    if ((t = strstr(body, "\"seconds\": ")))
        *seconds = atof(t + 11);
    if ((t = strstr(body, "\"tuned\": ")))
        *tuned = atoi(t + 9);
    return strstr(body, "\"running\": true") != NULL;
}

/* until the server on port has calibrated its model, its progress on the
   terminal: one calibration at a time, each measuring a machine nobody
   else is using. 0, or -1 when the server stopped or Ctrl+C was pressed */
static int await_calibration(struct janas_proc *p, const char *name, int port)
{
    int shown = 0, tty = isatty(1);
    for (;;) {
        int code;
        if (atomic_load(&stopping) || janas_proc_wait(p, 1000, &code) == 1)
            return -1;
        double f = 0, sec = 0;
        int tuned = 0, st = cal_state(port, &f, &sec, &tuned);
        if (st == 0) {
            if (tuned < 2)
                printf("%s== %s: not calibrated (the server said why)\n",
                       tty && shown ? "\n" : "", name);
            else if (shown)
                printf("%s== %s: calibrated\n", tty ? "\r" : "", name);
            fflush(stdout);
            return 0;
        }
        if (st == -2) {
            printf("%s== %s: the server asks for a key janas-setup does not "
                   "have (JANAS_API_KEY): its calibration not followed\n",
                   tty && shown ? "\n" : "", name);
            fflush(stdout);
            return 0;
        }
        if (st < 0)
            continue;
        int pct = (int)(f * 100), s = (int)sec;
        if (pct > 99)
            pct = 99;
        char left[32] = "";
        if (f >= 0.1 && sec >= 20)
            snprintf(left, sizeof left, ", ~%d min left",
                     (int)(sec * (1 - f) / f / 60) + 1);
        if (tty)
            printf("\r== %s: calibrating on this computer, %d%%, %d:%02d%s   ",
                   name, pct, s / 60, s % 60, left);
        else if (pct / 10 > shown - 1)
            printf("== %s: calibrating, %d%%\n", name, pct);
        shown = tty ? 1 : pct / 10 + 1;
        fflush(stdout);
    }
}

int setup_serve(int monitor, int calibrate)
{
    struct setup_saved s;
    if (setup_plan_load(&s) != 0) {
        fprintf(stderr, "janas-setup: nothing to serve yet: run janas-setup "
                        "editor first\n");
        return 1;
    }
    if (calibrate >= 0 && calibrate != s.calibrate) { /* the answer given */
        s.calibrate = calibrate;
        setup_plan_set_calibrate(calibrate);
    }
    if (s.calibrate < 0) {
        /* not asked yet (a plan saved before there was the question, or
           by editor --yes): asked now, where someone can answer, else
           told, and asked the next time */
        if (isatty(0) && isatty(1)) {
            s.calibrate = setup_calib_ask(s.code_path, s.complete_path);
            setup_plan_set_calibrate(s.calibrate);
        } else {
            s.calibrate = 0;
            fprintf(stderr,
                    "janas-setup: the models are not calibrated on this "
                    "computer: janas-setup serve --calibrate measures once "
                    "what runs fastest here (recommended)\n");
        }
    }
    char server[4200];
    server_path(server, sizeof server);
    janas_stop_prepare();
    pthread_t t;
    if (pthread_create(&t, NULL, await_stop, NULL) != 0)
        return 1;
    pthread_detach(t);
    struct janas_proc p[2] = {{0}};
    int n = 0;
    if (start(&p[n], server, s.code_path, s.code_name, s.code_port, s.ctx,
              monitor, s.calibrate, 1) == 0)
        n++;
    if (n == 1 && s.calibrate &&
        await_calibration(&p[0], s.code_name, s.code_port) != 0)
        n = -n; /* stopped: the other one not started */
    if (n == 1 && s.complete_path[0] &&
        start(&p[n], server, s.complete_path, s.complete_name, s.complete_port,
              s.ctx, monitor, s.calibrate, 0) == 0 &&
        (++n, s.calibrate) &&
        await_calibration(&p[1], s.complete_name, s.complete_port) != 0)
        n = -n;
    if (n < 0) { /* Ctrl+C or a server stopped while calibrating */
        for (int i = 0; i < -n; i++)
            if (p[i].id) {
                janas_proc_kill(&p[i], 0);
                janas_proc_wait(&p[i], -1, NULL);
            }
        return atomic_load(&stopping) ? 0 : 1;
    }
    int want = s.complete_path[0] ? 2 : 1, rc = n == want ? 0 : 1;
    /* the first one waited for half a second, the other only looked at */
    while (rc == 0 && !atomic_load(&stopping))
        for (int i = 0; i < n; i++) {
            int code;
            if (janas_proc_wait(&p[i], i == 0 ? 500 : 0, &code) == 1) {
                fprintf(stderr, "janas-setup: a server stopped (%d)\n", code);
                rc = 1;
            }
        }
    for (int i = 0; i < n; i++)
        if (p[i].id) {
            janas_proc_kill(&p[i], 0);
            janas_proc_wait(&p[i], -1, NULL);
        }
    return rc;
}
