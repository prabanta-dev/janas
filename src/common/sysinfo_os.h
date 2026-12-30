/* SPDX-License-Identifier: GPL-3.0-or-later
   Copyright (C) 2026 Maurizio Cammalleri */
/*
 * sysinfo_os.h - what each system tells of its CPUs, for sysinfo.c:
 * Linux's in sysinfo_linux.c, macOS's in sysinfo_mac.c, Windows's in
 * sysinfo_win.c.
 */
#ifndef JANAS_COMMON_SYSINFO_OS_H
#define JANAS_COMMON_SYSINFO_OS_H

/* The CPUs the calling thread may use, at most max. The count, or -1. */
int janas_os_allowed_cpus(int *out, int max);

/* For each of the nc CPUs of cand: its kind (0 performance, 1 efficiency,
   2 low-power efficiency) and the lowest CPU of its physical core. Every
   CPU a performance core of its own where nothing is known. */
void janas_os_cpu_kinds(const int *cand, int nc, int *kind, int *leader);

/* What a system says of one CPU's speed, each word optional. */
struct janas_cpu_speed {
    int named;     /* by the system's own lists of core types: 0 performance,
                      1 efficiency, -1 not said */
    long capacity; /* against the fastest CPU's (Linux's cpu_capacity, 1024
                      the fastest); 0 or less: not said */
    long max_khz;  /* its top clock; 0 or less: not said */
};

/*
 * The kinds of n CPUs (0 performance, 1 efficiency, 2 low-power
 * efficiency) from what the system says of their speed, on any
 * architecture (sysinfo.c). The system's own names where it gives them;
 * else the capacities, where every CPU has one: a CPU under
 * JANAS_CPU_SLOW_PCT of the fastest is an efficiency core. Efficiency cores
 * whose top clock is well under the other efficiency cores' are the
 * low-power ones. Nothing said: every CPU a performance core.
 */
#define JANAS_CPU_SLOW_PCT 80
void janas_cpu_kinds_by_speed(const struct janas_cpu_speed *s, int n,
                              int *kind);

#endif
