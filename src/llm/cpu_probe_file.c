/* SPDX-License-Identifier: GPL-3.0-or-later
   Copyright (C) 2026 Maurizio Cammalleri */
/*
 * cpu_probe_file.c - the probe of the CPUs kept between runs (cpu_probe.h).
 */
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "common/cache_dir.h"
#include "common/sysinfo_os.h"
#include "cpu_probe.h"
#include "jns.h"

#define FILE_HEAD "janas cpu probe 1"

uint64_t janas_cpu_probe_machine(const char *cpu_name, const int *cpus, int n)
{
    uint64_t h = janas_fnv1a(cpu_name, strlen(cpu_name), JANAS_FNV_INIT);
    for (int i = 0; i < n; i++) {
        int32_t c = cpus[i];
        h = janas_fnv1a(&c, sizeof(c), h);
    }
    return h;
}

/* The lines of a probe, to an open file. */
static int write_lines(FILE *f, uint64_t machine,
                       const struct janas_cpu_probe *p)
{
    int ok = fprintf(f, "%s\nmachine %016llx\n", FILE_HEAD,
                     (unsigned long long)machine) > 0;
    for (int i = 0; ok && i < p->n; i++)
        ok = fprintf(f, "cpu %d %.3f %.3f\n", p->cpu[i], (double)p->alone[i],
                     (double)p->loaded[i]) > 0;
    return ok ? 0 : -1;
}

int janas_cpu_probe_write(const char *path, uint64_t machine,
                          const struct janas_cpu_probe *p)
{
    char tmp[1100];
    if (snprintf(tmp, sizeof(tmp), "%s.%d", path, (int)getpid()) >=
        (int)sizeof(tmp))
        return -1;
    FILE *f = fopen(tmp, "w");
    if (!f)
        return -1;
    int rc = write_lines(f, machine, p);
    if (fclose(f) != 0)
        rc = -1;
    if (rc == 0 && rename(tmp, path) != 0)
        rc = -1;
    if (rc != 0)
        remove(tmp);
    return rc;
}

/* One "cpu" line into p; 0, or -1 for a line that is not one, a figure
   that is not above zero, or more CPUs than p holds. */
static int read_cpu_line(const char *line, struct janas_cpu_probe *p)
{
    int cpu;
    float alone, loaded;
    char end;
    if (p->n >= JANAS_MAX_CPUS ||
        sscanf(line, "cpu %d %f %f %c", &cpu, &alone, &loaded, &end) != 3 ||
        cpu < 0 || !(alone > 0) || !(loaded > 0) || alone > 1e6f ||
        loaded > 1e6f)
        return -1;
    p->cpu[p->n] = cpu;
    p->alone[p->n] = alone;
    p->loaded[p->n] = loaded;
    p->n++;
    return 0;
}

int janas_cpu_probe_read(const char *path, uint64_t machine,
                         struct janas_cpu_probe *p)
{
    memset(p, 0, sizeof(*p));
    FILE *f = fopen(path, "r");
    if (!f)
        return -1;
    char line[128];
    unsigned long long m = 0;
    int ok = fgets(line, sizeof(line), f) &&
             strncmp(line, FILE_HEAD "\n", sizeof(FILE_HEAD)) == 0 &&
             fgets(line, sizeof(line), f) &&
             sscanf(line, "machine %16llx", &m) == 1 && m == machine;
    while (ok && fgets(line, sizeof(line), f))
        ok = read_cpu_line(line, p) == 0;
    fclose(f);
    if (!ok || p->n == 0) {
        memset(p, 0, sizeof(*p));
        return -1;
    }
    p->n_cls = janas_cpu_classes(p->alone, p->n, p->cls);
    return 0;
}

/* Whether the probe read is of exactly these CPUs, in this order. */
static int same_cpus(const struct janas_cpu_probe *p, const int *cpus, int n)
{
    if (p->n != n)
        return 0;
    for (int i = 0; i < n; i++)
        if (p->cpu[i] != cpus[i])
            return 0;
    return 1;
}

int janas_cpu_probe_get(const int *cpus, int n, struct janas_cpu_probe *p)
{
    memset(p, 0, sizeof(*p));
    const char *e = getenv("JANAS_CPU_PROBE");
    if (e && strcmp(e, "0") == 0)
        return -1;
    int own[JANAS_MAX_CPUS];
    if (!cpus) {
        n = janas_os_allowed_cpus(own, JANAS_MAX_CPUS);
        cpus = own;
    }
    if (n <= 0 || n > JANAS_MAX_CPUS)
        return -1;
    char name[256] = "", path[1024];
    janas_cpu_name(name, sizeof(name));
    uint64_t machine = janas_cpu_probe_machine(name, cpus, n);
    int have_path = janas_cache_dir(path, sizeof(path), 1) == 0;
    if (have_path) {
        size_t len = strlen(path);
        snprintf(path + len, sizeof(path) - len, "/cpu-probe.txt");
    }
    int again = e && strcmp(e, "new") == 0;
    if (have_path && !again && janas_cpu_probe_read(path, machine, p) == 0 &&
        same_cpus(p, cpus, n))
        return 0;
    if (janas_cpu_probe_run(cpus, n, p) != 0) {
        memset(p, 0, sizeof(*p));
        return -1;
    }
    if (have_path)
        janas_cpu_probe_write(path, machine, p); /* not saved: measured again */
    return 0;
}

/* Appends to buf at *at, never past len - 1. */
static void add(char *buf, size_t len, size_t *at, const char *fmt, ...)
{
    if (*at + 1 >= len)
        return;
    va_list ap;
    va_start(ap, fmt);
    int n = vsnprintf(buf + *at, len - *at, fmt, ap);
    va_end(ap);
    if (n > 0)
        *at = *at + (size_t)n < len ? *at + (size_t)n : len - 1;
}

/* The CPUs of one class as ranges of their numbers, "0-11,14". */
static void add_cpus(const struct janas_cpu_probe *p, int cls, char *buf,
                     size_t len, size_t *at)
{
    int first = -1, last = -1, any = 0;
    for (int i = 0; i <= p->n; i++) {
        int in = i < p->n && p->cls[i] == cls;
        if (in && first >= 0 && p->cpu[i] == last + 1) {
            last = p->cpu[i];
            continue;
        }
        if (first >= 0) {
            add(buf, len, at, first == last ? "%s%d" : "%s%d-%d",
                any ? "," : "", first, last);
            any = 1;
            first = -1;
        }
        if (in)
            first = last = p->cpu[i];
    }
}

/* The least and the most of one class's figures, "5.7-6.7" or "6.7". */
static void add_span(const struct janas_cpu_probe *p, int cls, const float *v,
                     char *buf, size_t len, size_t *at)
{
    float lo = 0, hi = 0;
    for (int i = 0; i < p->n; i++)
        if (p->cls[i] == cls) {
            lo = lo == 0 || v[i] < lo ? v[i] : lo;
            hi = v[i] > hi ? v[i] : hi;
        }
    if (hi - lo < 0.05f)
        add(buf, len, at, "%.1f", (double)hi);
    else
        add(buf, len, at, "%.1f-%.1f", (double)lo, (double)hi);
}

size_t janas_cpu_probe_describe(const struct janas_cpu_probe *p,
                                const char *indent, char *buf, size_t len)
{
    size_t at = 0;
    if (len > 0)
        buf[0] = 0;
    for (int c = 0; c < p->n_cls; c++) {
        int count = 0;
        for (int i = 0; i < p->n; i++)
            count += p->cls[i] == c;
        add(buf, len, &at, "%s%d CPU%s (", c ? indent : "", count,
            count == 1 ? "" : "s");
        add_cpus(p, c, buf, len, &at);
        add(buf, len, &at, "): ");
        add_span(p, c, p->alone, buf, len, &at);
        add(buf, len, &at, " GB/s alone, ");
        add_span(p, c, p->loaded, buf, len, &at);
        add(buf, len, &at, " all at once");
    }
    return at;
}
