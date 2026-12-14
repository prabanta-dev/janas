/* SPDX-License-Identifier: GPL-3.0-or-later
   Copyright (C) 2026 Maurizio Cammalleri */
/*
 * bench_run.c - one model's benchmark on this machine, Janas-LLM against
 * llama.cpp, the same weights and the same tokens (docs/benchmarks/
 * method.md), on Linux and on Windows alike. Everything measured goes into
 * <out>/<name>.jsonl, which bench_report turns into the pages and charts.
 *
 *   bench_run --name <name> --jns <file.jns> --gguf <file.gguf>
 *             --text <document> [--ppl-text <text>]
 *             [--llama <backend>=<dir of llama.cpp's programs>]...
 *             [--depths 512,4096,16384,32768] [--gen 256] [--rounds 3]
 *             [--threads 6,12,16,<all>] [--llama-fa on,off] [--llama-ot exps=CPU]
 *             [--series <list>] [--out <dir>] [--pause 10] [--port 8199]
 *
 * --llama: cpu=<dir>, vulkan=<dir>, cuda=<dir>..., each a directory with
 * llama-bench and llama-server (llama-perplexity for --ppl-text: from the
 * first one given). --series: which of Janas-LLM's ways are measured, by
 * default all of them: cpu (the same computation as llama.cpp's on the CPU
 * alone), gpu (the same, the GPU allowed), npu (the prompt on the NPU),
 * auto (as a chat runs: the engine choosing, drafts included).
 *
 * Janas-LLM runs as janas-perf beside this program, one process for each
 * way; llama.cpp as llama-server, its thread counts first chosen with
 * llama-bench (the fastest for replies and for prompts apart), a series with
 * flash attention on and one with it off (--llama-fa), labels
 * llama-<backend>-fa-on and -fa-off: each engine with its best settings.
 */
#include <errno.h>
#include <fcntl.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#ifdef _WIN32
#include <windows.h>
/* after windows.h: the process's peak memory (K32GetProcessMemoryInfo) */
#include <psapi.h>
#else
#include <sys/stat.h>
#include <sys/utsname.h>
#include <unistd.h>
#endif

#include "common/mcp_http.h"
#include "common/proc.h"
#include "common/sha256.h"
#include "common/sock.h"
#include "common/sysinfo.h"
#include "llm/json.h"

#ifdef _WIN32
#define EXE ".exe"
#define SEP "\\"
#else
#define EXE ""
#define SEP "/"
#endif

#define MAX_BACKENDS 6
#define MAX_DEPTHS 16

static char NAME[256], JNS[4096], GGUF[4096], TEXT[4096], PPLTEXT[4096],
    OUT_DIR[4096], DEPTHS[256] = "512,4096,16384,32768",
                   SERIES[256] = "cpu,gpu,npu,auto", THREADS[256] = "",
                   FAS[64] = "on,off", LLAMA_OT[256] = "";
static char BE_NAME[MAX_BACKENDS][32], BE_DIR[MAX_BACKENDS][4096];
static int N_BE, GEN = 256, ROUNDS = 3, PAUSE = 10, PORT = 8199;
static char BIN[4096]; /* where janas-perf is: beside this program */
static FILE *LOG;

static void say(const char *fmt, ...) __attribute__((format(gnu_printf, 1, 2)));
static void say(const char *fmt, ...)
{
    time_t t = time(NULL);
    char hm[16];
    strftime(hm, sizeof hm, "%H:%M:%S", localtime(&t));
    fprintf(stderr, "== %s ", hm);
    va_list ap;
    va_start(ap, fmt);
    vfprintf(stderr, fmt, ap);
    va_end(ap);
    fputc('\n', stderr);
}

static void pause_s(int s)
{
#ifdef _WIN32
    Sleep((DWORD)s * 1000);
#else
    sleep((unsigned)s);
#endif
}

static double now(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + 1e-9 * (double)ts.tv_nsec;
}

/* a JSON string's inside, escaped */
static void jesc(struct janas_buf *b, const char *s)
{
    struct janas_buf t = {0};
    janas_json_write_str(&t, s, strlen(s));
    if (t.p && t.n >= 2)
        janas_buf_put(b, t.p + 1, t.n - 2);
    janas_buf_free(&t);
}

static void emit(struct janas_buf *b)
{
    fwrite(b->p, 1, b->n, LOG);
    fputc('\n', LOG);
    fflush(LOG);
    janas_buf_free(b);
}

/* the share of the time the processors were busy over a second, 0-1 */
static double busy_share(void)
{
#ifdef _WIN32
    FILETIME i0, k0, u0, i1, k1, u1;
    GetSystemTimes(&i0, &k0, &u0);
    Sleep(1000);
    GetSystemTimes(&i1, &k1, &u1);
#define FT(x)                                                                  \
    ((double)(((unsigned long long)(x).dwHighDateTime << 32) |                 \
              (x).dwLowDateTime))
    double idle = FT(i1) - FT(i0), all = FT(k1) - FT(k0) + FT(u1) - FT(u0);
    return all > 0 ? 1 - idle / all : 0;
#else
    unsigned long long v0[10] = {0}, v1[10] = {0};
    for (int k = 0; k < 2; k++) {
        FILE *f = fopen("/proc/stat", "r");
        unsigned long long *v = k ? v1 : v0;
        if (!f ||
            fscanf(f, "cpu %llu %llu %llu %llu %llu %llu %llu %llu", &v[0],
                   &v[1], &v[2], &v[3], &v[4], &v[5], &v[6], &v[7]) != 8) {
            if (f)
                fclose(f);
            return 0;
        }
        fclose(f);
        if (!k)
            sleep(1);
    }
    double all = 0, idle = (double)(v1[3] - v0[3] + v1[4] - v0[4]);
    for (int i = 0; i < 8; i++)
        all += (double)(v1[i] - v0[i]);
    return all > 0 ? 1 - idle / all : 0;
#endif
}

/* waits, up to five minutes, for the machine to be idle (below 8% busy) */
static void idle(void)
{
    double b = 1;
    for (int i = 0; i < 150; i++)
        if ((b = busy_share()) < 0.08)
            return;
    say("the machine is not idle (%.0f%% busy): going on", 100 * b);
}

/* a child's peak memory (KiB) and bytes read from storage; reset of the
   peak where the system allows it */
static void child_peak_reset(const struct janas_proc *p)
{
#ifndef _WIN32
    char path[64];
    snprintf(path, sizeof path, "/proc/%lu/clear_refs", p->pid);
    FILE *f = fopen(path, "w");
    if (f) {
        fputs("5", f);
        fclose(f);
    }
#else
    (void)p;
#endif
}

static long long child_value(const struct janas_proc *p, int io)
{
#ifdef _WIN32
    HANDLE h = (HANDLE)p->id;
    if (io) {
        IO_COUNTERS c;
        return GetProcessIoCounters(h, &c) ? (long long)c.ReadTransferCount
                                           : -1;
    }
    PROCESS_MEMORY_COUNTERS m;
    return K32GetProcessMemoryInfo(h, &m, sizeof m)
               ? (long long)(m.PeakWorkingSetSize / 1024)
               : -1;
#else
    char path[64], line[256];
    snprintf(path, sizeof path, "/proc/%lu/%s", p->pid, io ? "io" : "status");
    const char *key = io ? "read_bytes:" : "VmHWM:";
    FILE *f = fopen(path, "r");
    long long v = -1;
    while (f && fgets(line, sizeof line, f))
        if (strncmp(line, key, strlen(key)) == 0) {
            v = atoll(line + strlen(key));
            break;
        }
    if (f)
        fclose(f);
    return v;
#endif
}

/* runs argv with env laid over, its output into path (NULL: this one's);
   its exit code, or -1 */
static int run(const char *const argv[], const char *const env[],
               const char *path)
{
    int fd = -1;
    if (path) {
        fd = open(path, O_WRONLY | O_CREAT | O_TRUNC, 0644);
        if (fd < 0)
            return -1;
    }
    struct janas_proc p;
    char err[256];
    int code = -1;
    if (janas_proc_start(&p, argv, env, NULL, -1, fd, fd, 0, err, sizeof err) !=
        0) {
        say("%s: %s", argv[0], err);
        code = -1;
    } else if (janas_proc_wait(&p, -1, &code) != 1)
        code = -1;
    if (fd >= 0)
        close(fd);
    return code;
}

static char *read_file(const char *path, size_t *len)
{
    FILE *f = fopen(path, "rb");
    if (!f)
        return NULL;
    fseek(f, 0, SEEK_END);
    long n = ftell(f);
    fseek(f, 0, SEEK_SET);
    char *s = malloc((size_t)n + 1);
    if (fread(s, 1, (size_t)n, f) != (size_t)n) {
        free(s);
        fclose(f);
        return NULL;
    }
    fclose(f);
    s[n] = 0;
    *len = (size_t)n;
    return s;
}

/* one HTTP request to llama-server: its body into out; the status */
static int http(const char *method, const char *path, const char *body,
                struct janas_buf *out, int timeout_ms)
{
    char url[128], err[256];
    snprintf(url, sizeof url, "http://127.0.0.1:%d%s", PORT, path);
    struct janas_url u;
    if (janas_url_parse(url, &u, err, sizeof err) != 0)
        return -1;
    const char *hd[] = {"Content-Type: application/json"};
    struct janas_http h;
    if (janas_http_request(&h, &u, method, hd, body ? 1 : 0, body,
                           body ? strlen(body) : 0, timeout_ms, NULL, err,
                           sizeof err) != 0)
        return -1;
    int st = h.head.status, r;
    while ((r = janas_http_body(&h, out, timeout_ms)) == 1)
        ;
    janas_http_close(&h);
    return r < 0 ? -1 : st;
}

/* a path's last part, after '/' or '\\' */
static const char *base_name(const char *p)
{
    const char *a = strrchr(p, '/'), *b = strrchr(p, '\\');
    const char *s = a > b ? a : b;
    return s ? s + 1 : p;
}

static void describe(void)
{
    struct janas_buf b = {0};
    char cpu[256], os[256] = "", sha[65];
    janas_cpu_name(cpu, sizeof cpu);
#ifdef _WIN32
    OSVERSIONINFOA v = {.dwOSVersionInfoSize = sizeof v};
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"
    if (GetVersionExA(&v))
        snprintf(os, sizeof os, "Windows %lu.%lu build %lu", v.dwMajorVersion,
                 v.dwMinorVersion, v.dwBuildNumber);
#pragma GCC diagnostic pop
#else
    struct utsname un;
    uname(&un);
    FILE *f = fopen("/etc/os-release", "r");
    char line[256];
    while (f && fgets(line, sizeof line, f))
        if (strncmp(line, "PRETTY_NAME=", 12) == 0) {
            snprintf(os, sizeof os, "%s", line + 12);
            os[strcspn(os, "\"\n")] = 0;
            if (os[0] == '"')
                memmove(os, os + 1, strlen(os));
            os[strcspn(os, "\"")] = 0;
        }
    if (f)
        fclose(f);
#endif
    time_t t = time(NULL);
    char when[32];
    strftime(when, sizeof when, "%Y-%m-%dT%H:%M:%S", localtime(&t));
    int mains = janas_on_mains();
    janas_buf_puts(&b, "{\"type\": \"machine\", \"name\": \"");
    jesc(&b, NAME);
    janas_buf_printf(&b, "\", \"when\": \"%s\", \"cpu\": \"", when);
    jesc(&b, cpu);
    janas_buf_printf(&b,
                     "\", \"threads\": %d, \"memory_kib\": %llu, "
                     "\"kernel\": \"",
                     janas_cpu_count(),
                     (unsigned long long)(janas_mem_total() / 1024));
#ifndef _WIN32
    jesc(&b, un.release);
#endif
    janas_buf_puts(&b, "\", \"os\": \"");
    jesc(&b, os);
    janas_buf_printf(&b, "\", \"power\": \"%s\"}",
                     mains < 0 ? ""
                     : mains   ? "1"
                               : "0");
    emit(&b);
    janas_buf_puts(&b, "{\"type\": \"files\", \"jns\": \"");
    jesc(&b, base_name(JNS));
    janas_sha256_file(JNS, sha);
    janas_buf_printf(&b, "\", \"jns_sha256\": \"%s\", \"gguf\": \"", sha);
    jesc(&b, base_name(GGUF));
    janas_sha256_file(GGUF, sha);
    janas_buf_printf(&b, "\", \"gguf_sha256\": \"%s\", \"text\": \"", sha);
    jesc(&b, base_name(TEXT));
    janas_sha256_file(TEXT, sha);
    FILE *fj = fopen(JNS, "rb"), *fg = fopen(GGUF, "rb");
    long long nj = -1, ng = -1;
    if (fj && fseeko(fj, 0, SEEK_END) == 0)
        nj = (long long)ftello(fj);
    if (fg && fseeko(fg, 0, SEEK_END) == 0)
        ng = (long long)ftello(fg);
    if (fj)
        fclose(fj);
    if (fg)
        fclose(fg);
    janas_buf_printf(&b,
                     "\", \"text_sha256\": \"%s\", \"jns_bytes\": %lld, "
                     "\"gguf_bytes\": %lld}",
                     sha, nj, ng);
    emit(&b);
    janas_buf_printf(&b,
                     "{\"type\": \"programs\", \"depths\": \"%s\", \"gen\": "
                     "%d, \"rounds\": %d, \"llama_cpp\": \"",
                     DEPTHS, GEN, ROUNDS);
    for (int i = 0; i < N_BE; i++) {
        janas_buf_printf(&b, "%s%s: ", i ? "; " : "", BE_NAME[i]);
        /* llama-server --version: its build */
        char exe[4200], tmp[4200];
        snprintf(exe, sizeof exe, "%s" SEP "llama-server" EXE, BE_DIR[i]);
        snprintf(tmp, sizeof tmp, "%s" SEP "version.txt", OUT_DIR);
        const char *av[] = {exe, "--version", NULL};
        run(av, NULL, tmp);
        size_t n;
        char *v = read_file(tmp, &n);
        char *bl = v ? strstr(v, "version:") : NULL;
        if (bl) {
            bl[strcspn(bl, "\r\n")] = 0;
            jesc(&b, bl + 9);
        }
        free(v);
    }
    janas_buf_puts(&b, "\"}");
    emit(&b);
}

/* Janas-LLM in one of its ways: janas-perf, writing to the log itself */
static void janas_series(const char *way)
{
    char perf[4200], label[64], prompts[4200], log[4600], gen[16], rounds[16],
        ctx[32];
    snprintf(perf, sizeof perf, "%s" SEP "janas-perf" EXE, BIN);
    snprintf(label, sizeof label, "janas-%s", way);
    snprintf(prompts, sizeof prompts, "%s" SEP "prompts", OUT_DIR);
    snprintf(log, sizeof log, "%s" SEP "%s.jsonl", OUT_DIR, NAME);
    snprintf(gen, sizeof gen, "%d", GEN);
    snprintf(rounds, sizeof rounds, "%d", ROUNDS);
    long most = 0;
    for (const char *p = DEPTHS; *p;) {
        long v = strtol(p, (char **)&p, 10);
        if (v > most)
            most = v;
        if (*p == ',')
            p++;
        else
            break;
    }
    snprintf(ctx, sizeof ctx, "%ld", most + GEN + 64);
    const char *av[24] = {perf,       JNS,    "--run",   prompts,
                          "--depths", DEPTHS, "--gen",   gen,
                          "--rounds", rounds, "--ctx",   ctx,
                          "--json",   log,    "--label", label};
    int n = 16;
    /* the engine's tuning profile in the output directory, apart from the
       user's own: every way starts from nothing and is calibrated first,
       as a user is asked to (janas_llm_calibrate: the configuration
       chosen before the rounds, never tried during them), and the series
       as a chat runs reads a round not counted first, the caches warm as
       after a chat's first minutes. Until 4 December 2026 it tuned itself
       in three rounds not counted (it took three to find the NPU on
       Qwen3-4B) */
    static char xdg[4300];
    snprintf(xdg, sizeof xdg, "XDG_CACHE_HOME=%s" SEP "xdg-%s", OUT_DIR, way);
    const char *env[5] = {xdg, NULL};
    av[n++] = "--calibrate";
    if (strcmp(way, "auto") != 0)
        av[n++] = "--exact";
    else {
        av[n++] = "--warmup";
        av[n++] = "1";
    }
    if (strcmp(way, "cpu") == 0) {
        env[1] = "JANAS_GPU=0";
        env[2] = "JANAS_NPU=0";
    } else if (strcmp(way, "gpu") == 0)
        env[1] = "JANAS_NPU=0";
    else if (strcmp(way, "npu") == 0)
        env[1] = "JANAS_PROMPT_ON=npu";
    av[n] = NULL;
    /* the log is open here too: janas-perf appends between our lines */
    fflush(LOG);
    idle();
    say("%s: Janas-LLM, %s", NAME, way);
    if (run(av, env, NULL) != 0)
        say("Janas-LLM %s failed", way);
    pause_s(PAUSE);
}

/* llama-bench's fastest thread counts for replies and prompts, with flash
   attention on or off (fa: "on", "off") */
static void llama_threads(int be, const char *fa, int *t_tg, int *t_pp)
{
    char counts[256];
    if (THREADS[0])
        snprintf(counts, sizeof counts, "%s", THREADS);
    else
        snprintf(counts, sizeof counts, "6,12,16,%d", janas_cpu_count());
    double best_tg = 0, best_pp = 0;
    *t_tg = *t_pp = 0;
    for (char *p = counts, *e; *p; p = e) {
        int t = (int)strtol(p, &e, 10);
        if (*e == ',')
            e++;
        if (t < 1)
            break;
        char exe[4200], tmp[4200], ts[16];
        snprintf(exe, sizeof exe, "%s" SEP "llama-bench" EXE, BE_DIR[be]);
        snprintf(tmp, sizeof tmp, "%s" SEP "llama-bench.jsonl", OUT_DIR);
        snprintf(ts, sizeof ts, "%d", t);
        const char *ngl = strcmp(BE_NAME[be], "cpu") == 0 ? "0" : "99";
        const char *fa01 = strcmp(fa, "on") == 0 ? "1" : "0";
        /* a model larger than the GPU's memory: the tensors --llama-ot
           names (the experts: exps=CPU) left to the CPU on the GPU's
           backends, as llama.cpp's users run such a mixture */
        int ot = LLAMA_OT[0] && strcmp(BE_NAME[be], "cpu") != 0;
        const char *av[] = {
            exe,      "-m",  GGUF, "-t", ts,      "-ngl",
            ngl,      "-fa", fa01, "-p", "512",   "-n",
            "64",     "-r",  "2",  "-o", "jsonl", ot ? "-ot" : NULL,
            LLAMA_OT, NULL};
        idle();
        run(av, NULL, tmp);
        size_t n;
        char *r = read_file(tmp, &n);
        struct janas_buf b = {0};
        janas_buf_printf(&b,
                         "{\"type\": \"threads\", \"engine\": \"llama.cpp\", "
                         "\"backend\": \"%s\", \"flash_attn\": \"%s\", "
                         "\"threads\": %d, \"bench\": [",
                         BE_NAME[be], fa, t);
        int first = 1;
        for (char *line = r, *nl; line && *line; line = nl) {
            nl = strchr(line, '\n');
            if (nl)
                *nl++ = 0;
            char err[64];
            struct janas_json_doc *d =
                janas_json_parse(line, strlen(line), err, sizeof err);
            if (!d)
                continue;
            const struct janas_json *o = janas_json_root(d);
            double np = janas_json_num(janas_json_get(o, "n_prompt"), 0),
                   ng = janas_json_num(janas_json_get(o, "n_gen"), 0),
                   ts_ = janas_json_num(janas_json_get(o, "avg_ts"), 0);
            if (np > 0 && ts_ > best_pp) {
                best_pp = ts_;
                *t_pp = t;
            }
            if (ng > 0 && ts_ > best_tg) {
                best_tg = ts_;
                *t_tg = t;
            }
            janas_buf_printf(&b, "%s%s", first ? "" : ", ", line);
            first = 0;
            janas_json_free(d);
        }
        janas_buf_puts(&b, "]}");
        emit(&b);
        free(r);
        pause_s(PAUSE);
    }
}

/* llama.cpp on one backend, with flash attention on or off: each engine
   with its best settings, found by measuring (docs/benchmarks/method.md) -
   flash attention made Qwen3-4B's replies at 16,384 tokens on the CPU 2.4
   tokens/s against 5.0 without it, where the GPUs may gain by it (3 Dec
   2026); a series of each, the report taking the faster */
static void llama_series(int be, const char *fa)
{
    int t_tg, t_pp;
    char label[256];
    snprintf(label, sizeof label, "llama-%s-fa-%s", BE_NAME[be], fa);
    say("%s: llama.cpp %s, flash attention %s, thread counts", NAME,
        BE_NAME[be], fa);
    llama_threads(be, fa, &t_tg, &t_pp);
    if (!t_tg || !t_pp) {
        say("llama-bench failed on %s", BE_NAME[be]);
        return;
    }
    long most = 0;
    for (const char *p = DEPTHS; *p;) {
        long v = strtol(p, (char **)&p, 10);
        if (v > most)
            most = v;
        if (*p == ',')
            p++;
        else
            break;
    }
    char exe[4200], ctx[32], tg[16], pp[16], port[16], logp[4400];
    snprintf(exe, sizeof exe, "%s" SEP "llama-server" EXE, BE_DIR[be]);
    snprintf(ctx, sizeof ctx, "%ld", most + GEN + 64);
    snprintf(tg, sizeof tg, "%d", t_tg);
    snprintf(pp, sizeof pp, "%d", t_pp);
    snprintf(port, sizeof port, "%d", PORT);
    snprintf(logp, sizeof logp, "%s" SEP "%s.log", OUT_DIR, label);
    const char *ngl = strcmp(BE_NAME[be], "cpu") == 0 ? "0" : "99";
    const char *av[] = {exe,
                        "-m",
                        GGUF,
                        "-c",
                        ctx,
                        "-t",
                        tg,
                        "-tb",
                        pp,
                        "-ngl",
                        ngl,
                        "-fa",
                        fa,
                        "-np",
                        "1",
                        "--host",
                        "127.0.0.1",
                        "--port",
                        port,
                        "--no-webui",
                        LLAMA_OT[0] && strcmp(BE_NAME[be], "cpu") != 0 ? "-ot"
                                                                       : NULL,
                        LLAMA_OT,
                        NULL};
    idle();
    say("%s: llama.cpp %s, -t %d -tb %d -fa %s", NAME, BE_NAME[be], t_tg, t_pp,
        fa);
    int fd = open(logp, O_WRONLY | O_CREAT | O_TRUNC, 0644);
    struct janas_proc sp;
    char err[256];
    double t0 = now();
    if (janas_proc_start(&sp, av, NULL, NULL, -1, fd, fd, JANAS_PROC_GROUP, err,
                         sizeof err) != 0) {
        say("llama-server: %s", err);
        if (fd >= 0)
            close(fd);
        return;
    }
    int up = 0;
    for (int i = 0; i < 4800 && !up; i++) {
        struct janas_buf b = {0};
        up = http("GET", "/health", NULL, &b, 2000) == 200;
        janas_buf_free(&b);
        if (!up) {
            if (janas_proc_wait(&sp, 250, NULL) != 0)
                break;
        }
    }
    if (!up) {
        say("llama-server did not start: %s", logp);
        janas_proc_kill(&sp, 1);
        if (fd >= 0)
            close(fd);
        return;
    }
    double load = now() - t0;
    struct janas_buf b = {0};
    janas_buf_printf(&b,
                     "{\"type\": \"open\", \"engine\": \"llama.cpp\", "
                     "\"backend\": \"%s\", \"flash_attn\": \"%s\", "
                     "\"label\": \"%s\", \"args\": \"",
                     BE_NAME[be], fa, label);
    for (int i = 1; av[i]; i++) {
        const char *a = av[i];
        if (a == GGUF) /* the file's name, not where it is */
            a = base_name(GGUF);
        janas_buf_puts(&b, i > 1 ? " " : "");
        jesc(&b, a);
    }
    janas_buf_printf(&b, "\", \"load_s\": %.3f, \"peak_kib\": %lld}", load,
                     child_value(&sp, 0));
    emit(&b);
    uint32_t ds[MAX_DEPTHS];
    int nd = 0;
    for (const char *p = DEPTHS; *p && nd < MAX_DEPTHS;) {
        ds[nd++] = (uint32_t)strtol(p, (char **)&p, 10);
        if (*p == ',')
            p++;
        else
            break;
    }
    for (int r = 0; r < ROUNDS; r++)
        for (int k = 0; k < nd; k++) {
            int i = r % 2 ? nd - 1 - k : k;
            char path[4200];
            snprintf(path, sizeof path, "%s" SEP "prompts" SEP "prompt-%u.json",
                     OUT_DIR, ds[i]);
            size_t n;
            char *pj = read_file(path, &n);
            if (!pj || n < 2)
                continue;
            /* the prompt's object, with what the request asks */
            char *close_ = strrchr(pj, '}');
            struct janas_buf body = {0};
            janas_buf_put(&body, pj, (size_t)(close_ - pj));
            janas_buf_printf(&body,
                             ", \"n_predict\": %d, \"cache_prompt\": false, "
                             "\"temperature\": 0, \"stream\": false}",
                             GEN);
            free(pj);
            child_peak_reset(&sp);
            long long rb0 = child_value(&sp, 1);
            struct janas_buf resp = {0};
            int st = http("POST", "/completion", body.p, &resp, 7200000);
            long long rb1 = child_value(&sp, 1);
            janas_buf_free(&body);
            janas_buf_printf(&b,
                             "{\"type\": \"test\", \"engine\": \"llama.cpp\", "
                             "\"backend\": \"%s\", \"flash_attn\": \"%s\", "
                             "\"label\": \"%s\", \"round\": %d, \"depth\": "
                             "%u, \"timings\": ",
                             BE_NAME[be], fa, label, r, ds[i]);
            char e2[64];
            struct janas_json_doc *d =
                st == 200 ? janas_json_parse(resp.p, resp.n, e2, sizeof e2)
                          : NULL;
            const struct janas_json *tm =
                d ? janas_json_get(janas_json_root(d), "timings") : NULL;
            if (tm)
                janas_json_write(&b, tm);
            else
                janas_buf_puts(&b, "null");
            janas_buf_printf(&b, ", \"peak_kib\": %lld, \"read_bytes\": %lld}",
                             child_value(&sp, 0),
                             rb0 >= 0 && rb1 >= 0 ? rb1 - rb0 : -1);
            say("round %d, context %u: %s", r, ds[i], tm ? "done" : "failed");
            if (d)
                janas_json_free(d);
            janas_buf_free(&resp);
            emit(&b);
            pause_s(PAUSE);
        }
    janas_proc_kill(&sp, 0);
    if (janas_proc_wait(&sp, 10000, NULL) != 1)
        janas_proc_kill(&sp, 1);
    if (fd >= 0)
        close(fd);
}

static void perplexity(void)
{
    if (!PPLTEXT[0] || !N_BE)
        return;
    char exe[4200], tmp[4200];
    snprintf(exe, sizeof exe, "%s" SEP "llama-perplexity" EXE, BE_DIR[0]);
    snprintf(tmp, sizeof tmp, "%s" SEP "ppl-llama.txt", OUT_DIR);
    const char *av[] = {exe,    "-m",       GGUF, "-f",   PPLTEXT, "-c",
                        "2048", "--chunks", "40", "-ngl", "0",     NULL};
    idle();
    say("%s: perplexity, llama.cpp", NAME);
    run(av, NULL, tmp);
    size_t n;
    char *t = read_file(tmp, &n);
    char *f = t ? strstr(t, "Final estimate: PPL = ") : NULL;
    struct janas_buf b = {0};
    janas_buf_puts(&b, "{\"type\": \"ppl\", \"engine\": \"llama.cpp\", "
                       "\"result\": \"");
    if (f) {
        f[strcspn(f, "\r\n")] = 0;
        jesc(&b, f);
    }
    janas_buf_puts(&b, "\"}");
    emit(&b);
    free(t);
    char perf[4200];
    snprintf(perf, sizeof perf, "%s" SEP "janas-perf" EXE, BIN);
    snprintf(tmp, sizeof tmp, "%s" SEP "ppl-janas.txt", OUT_DIR);
    const char *aj[] = {perf,   JNS,        "--ppl", PPLTEXT,   "--chunk",
                        "2048", "--chunks", "40",    "--exact", NULL};
    const char *env[] = {"JANAS_GPU=0", "JANAS_NPU=0", NULL};
    idle();
    say("%s: perplexity, Janas-LLM", NAME);
    run(aj, env, tmp);
    t = read_file(tmp, &n);
    f = t ? strstr(t, "perplexity: ") : NULL;
    janas_buf_puts(&b, "{\"type\": \"ppl\", \"engine\": \"janas\", "
                       "\"result\": \"");
    if (f) {
        f[strcspn(f, "\r\n")] = 0;
        jesc(&b, f);
    }
    janas_buf_puts(&b, "\"}");
    emit(&b);
    free(t);
}

static int usage(void)
{
    fprintf(
        stderr,
        "usage: bench_run --name <name> --jns <file.jns> --gguf "
        "<file.gguf> --text <document> [--ppl-text <text>] [--llama "
        "<backend>=<dir>]... [--depths 512,4096,...] [--gen 256] "
        "[--rounds 3] [--threads 6,12,...] [--llama-fa on,off] [--llama-ot exps=CPU] "
        "[--series cpu,gpu,npu,auto] "
        "[--out <dir>] [--pause 10] [--port 8199]\n");
    return 2;
}

int main(int argc, char **argv)
{
    janas_sock_init();
    for (int i = 1; i + 1 < argc; i += 2) {
        const char *a = argv[i], *v = argv[i + 1];
#define S(opt, dst)                                                            \
    if (strcmp(a, opt) == 0) {                                                 \
        snprintf(dst, sizeof dst, "%s", v);                                    \
        continue;                                                              \
    }
        S("--name", NAME)
        S("--jns", JNS)
        S("--gguf", GGUF)
        S("--text", TEXT)
        S("--ppl-text", PPLTEXT)
        S("--out", OUT_DIR)
        S("--depths", DEPTHS)
        S("--series", SERIES)
        S("--threads", THREADS)
        S("--llama-fa", FAS)
        S("--llama-ot", LLAMA_OT)
        if (strcmp(a, "--gen") == 0)
            GEN = atoi(v);
        else if (strcmp(a, "--rounds") == 0)
            ROUNDS = atoi(v);
        else if (strcmp(a, "--pause") == 0)
            PAUSE = atoi(v);
        else if (strcmp(a, "--port") == 0)
            PORT = atoi(v);
        else if (strcmp(a, "--llama") == 0 && N_BE < MAX_BACKENDS &&
                 strchr(v, '=')) {
            size_t k = (size_t)(strchr(v, '=') - v);
            snprintf(BE_NAME[N_BE], sizeof BE_NAME[N_BE], "%.*s", (int)k, v);
            snprintf(BE_DIR[N_BE], sizeof BE_DIR[N_BE], "%s", v + k + 1);
            N_BE++;
        } else
            return usage();
    }
    if (!NAME[0] || !JNS[0] || !GGUF[0] || !TEXT[0] || GEN < 1 || ROUNDS < 1)
        return usage();
    if (janas_exe_path(BIN, sizeof BIN) < 0) {
        fprintf(stderr, "bench_run: where is this program?\n");
        return 1;
    }
    char *s = strrchr(BIN, '/'); /* '/' on every system */
    if (s)
        *s = 0;
    if (!OUT_DIR[0])
        snprintf(OUT_DIR, sizeof OUT_DIR, "bench-%s", NAME);
    char path[4600];
#ifdef _WIN32
    CreateDirectoryA(OUT_DIR, NULL);
    snprintf(path, sizeof path, "%s" SEP "prompts", OUT_DIR);
    CreateDirectoryA(path, NULL);
#else
    mkdir(OUT_DIR, 0755);
    snprintf(path, sizeof path, "%s" SEP "prompts", OUT_DIR);
    mkdir(path, 0755);
#endif
    snprintf(path, sizeof path, "%s" SEP "%s.jsonl", OUT_DIR, NAME);
    LOG = fopen(path, "a");
    if (!LOG) {
        fprintf(stderr, "bench_run: cannot write %s\n", path);
        return 1;
    }
    say("%s: describing the run (the files' SHA-256 take a while)", NAME);
    describe();
    say("%s: prompts", NAME);
    char perf[4200], pdir[4300];
    snprintf(perf, sizeof perf, "%s" SEP "janas-perf" EXE, BIN);
    snprintf(pdir, sizeof pdir, "%s" SEP "prompts", OUT_DIR);
    const char *ap[] = {perf, JNS,        "--prompts", TEXT,
                        pdir, "--depths", DEPTHS,      NULL};
    if (run(ap, NULL, NULL) != 0) {
        say("the prompts could not be written");
        return 1;
    }
    for (char *w = SERIES, *e; *w; w = e) {
        e = w + strcspn(w, ",");
        char way[32];
        snprintf(way, sizeof way, "%.*s", (int)(e - w), w);
        if (*e)
            e++;
        janas_series(way);
    }
    for (int i = 0; i < N_BE; i++)
        for (char *w = FAS, *e; *w; w = e) {
            e = w + strcspn(w, ",");
            char fa[8];
            snprintf(fa, sizeof fa, "%.*s", (int)(e - w), w);
            if (*e)
                e++;
            if (strcmp(fa, "on") && strcmp(fa, "off")) {
                say("--llama-fa: %s is neither on nor off", fa);
                return 2;
            }
            llama_series(i, fa);
        }
    perplexity();
    say("%s: done, %s", NAME, path);
    fclose(LOG);
    return 0;
}
