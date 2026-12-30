/* SPDX-License-Identifier: GPL-3.0-or-later
   Copyright (C) 2026 Maurizio Cammalleri */
/*
 * test_cpu_probe.c - the CPUs' classes from measured speeds, on figures
 * written out (measured ones of the development laptop, and what other
 * processors would give), and the probe itself on this machine: a figure
 * for every CPU, alone and all at once, in a time that is no burden at a
 * program's start, the caller's CPUs left as they were.
 */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

#include "common/sysinfo.h"
#include "llm/cpu_probe.h"

static int failures;

#define CHECK(c, ...)                                                          \
    do {                                                                       \
        if (!(c)) {                                                            \
            printf(__VA_ARGS__);                                               \
            printf("\n");                                                      \
            failures++;                                                        \
        }                                                                      \
    } while (0)

struct speeds {
    const char *name;
    int n;
    float speed[8];
    int cls[8], n_cls;
};

static const struct speeds cases[] = {
    /* GB/s measured on 28 Dec 2026: two kinds of performance core in one
       class, the efficiency and the low-power cores in one each */
    {"Core Ultra 9 185H",
     5,
     {25.6f, 27.1f, 11.7f, 7.7f, 25.5f},
     {0, 0, 1, 2, 0},
     3},
    /* a dense core at 0.70 of a large one is a class of its own */
    {"large and dense cores", 4, {20.0f, 14.0f, 20.1f, 14.1f}, {0, 1, 0, 1}, 2},
    /* cores alike but for the noise */
    {"cores alike", 4, {10.0f, 9.7f, 10.2f, 9.9f}, {0, 0, 0, 0}, 1},
    /* three kinds far apart, given slowest first */
    {"three kinds", 3, {3.0f, 9.0f, 20.0f}, {2, 1, 0}, 3},
    {"one CPU", 1, {5.0f}, {0}, 1},
};

static void classes_of_figures(void)
{
    for (size_t k = 0; k < sizeof(cases) / sizeof(cases[0]); k++) {
        const struct speeds *c = &cases[k];
        int cls[8];
        int n = janas_cpu_classes(c->speed, c->n, cls);
        CHECK(n == c->n_cls, "%s: %d classes, not %d", c->name, n, c->n_cls);
        for (int i = 0; i < c->n; i++)
            CHECK(cls[i] == c->cls[i], "%s: CPU %d in class %d, not %d",
                  c->name, i, cls[i], c->cls[i]);
    }
}

static double seconds(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static void probe_here(void)
{
    struct janas_cpu_layout before, after;
    int rb = janas_cpu_layout(NULL, 0, &before);
    static struct janas_cpu_probe p;
    double t0 = seconds();
    int rc = janas_cpu_probe_run(NULL, 0, &p);
    double took = seconds() - t0;
    int ra = janas_cpu_layout(NULL, 0, &after);
    CHECK(rc == 0 && p.n > 0, "the probe: %d, %d CPUs", rc, p.n);
    if (rc != 0)
        return;
    /* 15 ms a CPU and 50 for all: three times that, and a sanitizer's own */
    double most = (0.015 * p.n + 0.05) * 3 + 2;
#if defined(__SANITIZE_ADDRESS__) || defined(__SANITIZE_THREAD__)
    most += 20;
#endif
    CHECK(took < most, "the probe took %.2f s for %d CPUs (at most %.2f)", took,
          p.n, most);
    int fastest = 0;
    for (int i = 0; i < p.n; i++) {
        CHECK(p.alone[i] > 0 && p.loaded[i] > 0,
              "CPU %d: %.2f GB/s alone, %.2f all at once", p.cpu[i],
              (double)p.alone[i], (double)p.loaded[i]);
        CHECK(p.cls[i] >= 0 && p.cls[i] < p.n_cls, "CPU %d: class %d of %d",
              p.cpu[i], p.cls[i], p.n_cls);
        if (p.alone[i] > p.alone[fastest])
            fastest = i;
    }
    CHECK(p.cls[fastest] == 0, "the fastest CPU in class %d", p.cls[fastest]);
    CHECK(rb == ra && (rb != 0 || before.n == after.n),
          "the caller's CPUs: %d before the probe, %d after", before.n,
          after.n);
}

/* A folder of this test's own, under TMPDIR. */
static int scratch_dir(char *dir, size_t len)
{
    const char *tmp = getenv("TMPDIR");
    snprintf(dir, len, "%s/janas-test-cpu-probe-XXXXXX",
             tmp && *tmp ? tmp : "/tmp");
    return mkdtemp(dir) ? 0 : -1;
}

static void write_text(const char *path, const char *text)
{
    FILE *f = fopen(path, "w");
    if (f) {
        fputs(text, f);
        fclose(f);
    }
}

/* A probe written and read back: the same CPUs and figures, the classes
   computed again; another machine's file, a cut one and one with a figure
   of zero are not read. */
static void file_round_trip(void)
{
    char dir[512], path[600];
    if (scratch_dir(dir, sizeof(dir)) != 0) {
        CHECK(0, "no scratch folder");
        return;
    }
    snprintf(path, sizeof(path), "%s/cpu-probe.txt", dir);
    struct janas_cpu_probe p = {.n = 4,
                                .cpu = {0, 5, 12, 20},
                                .alone = {27.1f, 25.6f, 11.7f, 7.7f},
                                .loaded = {6.7f, 5.7f, 6.7f, 3.9f}},
                           q;
    int cpus[4] = {0, 5, 12, 20}, other[4] = {0, 5, 12, 21};
    uint64_t m = janas_cpu_probe_machine("a processor", cpus, 4);
    CHECK(m != janas_cpu_probe_machine("another processor", cpus, 4),
          "two processors, one machine");
    CHECK(m != janas_cpu_probe_machine("a processor", other, 4),
          "two sets of CPUs, one machine");
    CHECK(janas_cpu_probe_write(path, m, &p) == 0, "probe not written");
    CHECK(janas_cpu_probe_read(path, m, &q) == 0, "probe not read back");
    CHECK(q.n == 4 && q.n_cls == 3, "read %d CPUs in %d classes", q.n, q.n_cls);
    for (int i = 0; i < 4 && i < q.n; i++)
        CHECK(q.cpu[i] == p.cpu[i] && fabsf(q.alone[i] - p.alone[i]) < 0.01f &&
                  fabsf(q.loaded[i] - p.loaded[i]) < 0.01f,
              "CPU %d read as %d: %.3f %.3f", p.cpu[i], q.cpu[i],
              (double)q.alone[i], (double)q.loaded[i]);
    CHECK(q.cls[0] == 0 && q.cls[1] == 0 && q.cls[2] == 1 && q.cls[3] == 2,
          "classes %d %d %d %d", q.cls[0], q.cls[1], q.cls[2], q.cls[3]);
    CHECK(janas_cpu_probe_read(path, m + 1, &q) != 0 && q.n == 0,
          "another machine's file read");
    static const char *const bad[] = {
        "janas cpu probe 1\nmachine 0000000000000001\n",
        "janas cpu probe 1\nmachine 0000000000000001\ncpu 0 27.1\n",
        "janas cpu probe 1\nmachine 0000000000000001\ncpu 0 27.1 0\n",
        "janas cpu probe 1\nmachine 0000000000000001\ncpu 0 nan 3\n",
        "janas cpu probe 1\nmachine 0000000000000001\ncpu -1 27.1 3\n",
        "janas cpu probe 1\nmachine 0000000000000001\ncpu 0 27.1 3 x\n",
        "janas cpu probe 2\nmachine 0000000000000001\ncpu 0 27.1 3\n",
        "",
    };
    for (size_t i = 0; i < sizeof(bad) / sizeof(bad[0]); i++) {
        write_text(path, bad[i]);
        CHECK(janas_cpu_probe_read(path, 1, &q) != 0 && q.n == 0,
              "bad file %d read", (int)i);
    }
    remove(path);
    rmdir(dir);
}

/* The probe asked twice: measured and saved the first time, the same
   figures read the second; JANAS_CPU_PROBE=0 gives none. */
static void get_saves(void)
{
    char dir[512], path[700];
    if (scratch_dir(dir, sizeof(dir)) != 0) {
        CHECK(0, "no scratch folder");
        return;
    }
    setenv("XDG_CACHE_HOME", dir, 1);
    unsetenv("JANAS_CPU_PROBE");
    struct janas_cpu_probe a, b;
    CHECK(janas_cpu_probe_get(NULL, 0, &a) == 0 && a.n > 0, "no probe");
    CHECK(janas_cpu_probe_get(NULL, 0, &b) == 0 && b.n == a.n,
          "no second probe");
    for (int i = 0; i < a.n && i < b.n; i++)
        CHECK(b.cpu[i] == a.cpu[i] && fabsf(b.alone[i] - a.alone[i]) < 0.01f,
              "CPU %d measured again: %.3f then %.3f", a.cpu[i],
              (double)a.alone[i], (double)b.alone[i]);
    setenv("JANAS_CPU_PROBE", "0", 1);
    CHECK(janas_cpu_probe_get(NULL, 0, &b) != 0 && b.n == 0,
          "a probe with JANAS_CPU_PROBE=0");
    unsetenv("JANAS_CPU_PROBE");
    snprintf(path, sizeof(path), "%s/janas/cpu-probe.txt", dir);
    CHECK(remove(path) == 0, "no file at %s", path);
    snprintf(path, sizeof(path), "%s/janas", dir);
    rmdir(path);
    rmdir(dir);
}

/* The probe in words: a class a line, CPUs as ranges, figures as spans. */
static void described(void)
{
    struct janas_cpu_probe p = {
        .n = 6,
        .cpu = {0, 1, 2, 12, 14, 20},
        .alone = {27.1f, 25.6f, 25.6f, 11.7f, 11.7f, 7.7f},
        .loaded = {6.7f, 5.7f, 6.0f, 6.7f, 6.7f, 3.9f},
        .cls = {0, 0, 0, 1, 1, 2},
        .n_cls = 3};
    char buf[512], small[24];
    const char *want = "3 CPUs (0-2): 25.6-27.1 GB/s alone, 5.7-6.7 all at once"
                       "\n  2 CPUs (12,14): 11.7 GB/s alone, 6.7 all at once"
                       "\n  1 CPU (20): 7.7 GB/s alone, 3.9 all at once";
    size_t n = janas_cpu_probe_describe(&p, "\n  ", buf, sizeof(buf));
    CHECK(strcmp(buf, want) == 0 && n == strlen(want), "described as:\n%s",
          buf);
    n = janas_cpu_probe_describe(&p, "\n  ", small, sizeof(small));
    CHECK(n == sizeof(small) - 1 && strlen(small) == n &&
              strncmp(small, want, n) == 0,
          "cut to %d: %s", (int)n, small);
}

int main(void)
{
    described();
    classes_of_figures();
    probe_here();
    file_round_trip();
    get_saves();
    printf("test_cpu_probe: %s\n", failures ? "FAILED" : "ok");
    return failures ? 1 : 0;
}
