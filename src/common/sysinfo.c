/* SPDX-License-Identifier: GPL-3.0-or-later
   Copyright (C) 2026 Maurizio Cammalleri */
/*
 * sysinfo.c - see sysinfo.h. The order of the CPUs, for every system, and
 * what POSIX tells alike on Linux and macOS. What each system tells of its
 * CPUs and memory: sysinfo_linux.c, sysinfo_mac.c, sysinfo_win.c.
 */
#define _GNU_SOURCE
#include "sysinfo.h"
#include "pool.h"
#include "sysinfo_os.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* Whether the system named any CPU's type itself. */
static int speeds_named(const struct janas_cpu_speed *s, int n)
{
    for (int i = 0; i < n; i++)
        if (s[i].named >= 0)
            return 1;
    return 0;
}

/* The fastest CPU's capacity, or 0 unless every CPU has one. */
static long top_capacity(const struct janas_cpu_speed *s, int n)
{
    long top = 0;
    for (int i = 0; i < n; i++) {
        if (s[i].capacity <= 0)
            return 0;
        if (s[i].capacity > top)
            top = s[i].capacity;
    }
    return top;
}

/* Efficiency cores well below the other efficiency cores' top clock are
   the low-power ones: on a tile of their own, without the shared cache
   (a Core Ultra's two at 2.5 GHz beside eight at 3.8). */
static void mark_low_power(const struct janas_cpu_speed *s, int n, int *kind)
{
    long top = 0;
    for (int i = 0; i < n; i++)
        if (kind[i] == 1 && s[i].max_khz > top)
            top = s[i].max_khz;
    for (int i = 0; i < n; i++)
        if (kind[i] == 1 && s[i].max_khz > 0 && s[i].max_khz < top * 85 / 100)
            kind[i] = 2;
}

/*
 * The names first: Intel's hybrid processors list their core types, and
 * that is what the engine was measured on. Then the capacities, which
 * Linux gives on ARM and RISC-V (a Cortex-A55 some 400 beside a
 * Cortex-A76's 1024): until 28 Dec 2026 those processors were all
 * performance cores to the engine, the little cores never set apart. Not
 * the top clocks alone: AMD's dense cores have a lower one than their
 * large cores (3.3 GHz beside 5.1) and the same design, and nothing
 * measured says they are to be set apart.
 */
void janas_cpu_kinds_by_speed(const struct janas_cpu_speed *s, int n, int *kind)
{
    int named = speeds_named(s, n);
    long top = named ? 0 : top_capacity(s, n);
    for (int i = 0; i < n; i++) {
        if (named)
            kind[i] = s[i].named == 1;
        else
            kind[i] = top > 0 && s[i].capacity * 100 < top * JANAS_CPU_SLOW_PCT;
    }
    mark_low_power(s, n, kind);
}

int janas_cpu_layout(const int *allowed, int n_allowed,
                     struct janas_cpu_layout *l)
{
    int cand[JANAS_MAX_CPUS], nc = 0;
    if (allowed) {
        for (int i = 0; i < n_allowed && nc < JANAS_MAX_CPUS; i++)
            cand[nc++] = allowed[i];
    } else {
        nc = janas_os_allowed_cpus(cand, JANAS_MAX_CPUS);
    }
    if (nc <= 0)
        return -1;
    /* kind 0 performance, 1 efficiency, 2 low-power efficiency */
    int kind[JANAS_MAX_CPUS], leader[JANAS_MAX_CPUS];
    janas_os_cpu_kinds(cand, nc, kind, leader);
    l->n = l->n_p_cores = l->n_p_threads = 0;
    /* P leaders, P siblings, E leaders, E siblings */
    for (int pass = 0; pass < 4; pass++)
        for (int i = 0; i < nc; i++) {
            int k = pass < 2 ? 0 : 1, want_leader = pass % 2 == 0;
            if (kind[i] != k)
                continue;
            int first = 1;
            for (int j = 0; j < i && first; j++)
                first = !(kind[j] == k && leader[j] == leader[i]);
            if (first != want_leader)
                continue;
            l->cpus[l->n++] = cand[i];
            if (pass == 0)
                l->n_p_cores++;
            if (pass <= 1)
                l->n_p_threads++;
        }
    if (l->n == 0)
        return -1;
    return 0;
}

#ifndef _WIN32
#include <sys/resource.h>
#include <unistd.h>

double janas_cpu_seconds(void)
{
    struct rusage ru;
    if (getrusage(RUSAGE_SELF, &ru) != 0)
        return -1;
    return (double)ru.ru_utime.tv_sec + (double)ru.ru_utime.tv_usec * 1e-6 +
           (double)ru.ru_stime.tv_sec + (double)ru.ru_stime.tv_usec * 1e-6;
}

int janas_cpu_count(void)
{
    long n = sysconf(_SC_NPROCESSORS_ONLN);
    return n > 0 ? (int)n : 1;
}

#endif /* !_WIN32 */
