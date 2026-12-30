/* SPDX-License-Identifier: GPL-3.0-or-later
   Copyright (C) 2026 Maurizio Cammalleri */
/*
 * cpu_probe.h - what each CPU of this machine is worth, measured.
 *
 * A system names its kinds of core in its own way, or not at all (Intel's
 * lists, ARM's capacities, AMD's CPUID, macOS's two counts, a virtual
 * machine's silence), and a name says the kind, not the speed. The probe
 * times one of the engine's own products, on a block that stays in the
 * cache, on every CPU: each alone, the others asleep, and then all at once.
 * Alone tells the classes apart on any architecture; all at once is what a
 * core gives a parallel pass, which is another figure - a core's clock
 * falls when the others are awake, and not alike for every kind.
 *
 * On a Core Ultra 9 185H (28 Dec 2026): alone 27.1 GB/s of Q4_K weights on
 * the two cores that top at 5.1 GHz, 25.6 on the other performance cores,
 * 11.7 on the efficiency cores, 7.7 on the low-power ones.
 */
#ifndef JANAS_LLM_CPU_PROBE_H
#define JANAS_LLM_CPU_PROBE_H

#include <stddef.h>
#include <stdint.h>

#include "common/sysinfo.h"

struct janas_cpu_probe {
    int n;                        /* CPUs measured */
    int cpu[JANAS_MAX_CPUS];      /* their numbers, as given */
    float alone[JANAS_MAX_CPUS];  /* GB/s of weights, the others asleep */
    float loaded[JANAS_MAX_CPUS]; /* ... every one of them working */
    int cls[JANAS_MAX_CPUS];      /* class by speed alone, 0 the fastest */
    int n_cls;
};

/*
 * Measures the n CPUs of cpus (NULL: every CPU the thread may use). Some
 * 15 ms a CPU and 50 more for all at once. The caller's CPUs are as they
 * were on return. Where a thread cannot be put on a CPU of its choice
 * (macOS) the figures are those of the group the system puts it in.
 * Returns 0, or -1 (no CPU, no memory, no thread).
 */
int janas_cpu_probe_run(const int *cpus, int n, struct janas_cpu_probe *p);

/*
 * The classes of n speeds: a CPU belongs to the class of the fastest CPU
 * not yet classed if it reaches JANAS_CPU_CLASS_PCT of it. 0 the fastest
 * class. Returns their count. 85%: the two kinds of performance core of
 * the processor above (0.94 of each other) are one class, its efficiency
 * cores (0.45) and low-power cores (0.66 of those) one each.
 */
#define JANAS_CPU_CLASS_PCT 85
int janas_cpu_classes(const float *speed, int n, int *cls);

/*
 * The probe kept between runs. A machine's file is told by the processor's
 * name and the CPUs measured: another processor, or a session allowed other
 * CPUs, measures again.
 *
 * janas_cpu_probe_write and _read: one file, a line a CPU ("cpu <number>
 * <alone> <loaded>", GB/s) under the machine's line; _read gives 0 only for
 * a whole file of the machine asked for, with every figure above zero, and
 * computes the classes again. The file is written beside its place and
 * renamed.
 */
uint64_t janas_cpu_probe_machine(const char *cpu_name, const int *cpus, int n);
int janas_cpu_probe_write(const char *path, uint64_t machine,
                          const struct janas_cpu_probe *p);
int janas_cpu_probe_read(const char *path, uint64_t machine,
                         struct janas_cpu_probe *p);

/*
 * The probe of this machine's CPUs (cpus NULL: every CPU the thread may
 * use): read from the cache folder (cache_dir.h) if it was measured before,
 * measured and saved otherwise. JANAS_CPU_PROBE=0 neither reads nor
 * measures; JANAS_CPU_PROBE=new measures again. Returns 0, or -1 with
 * nothing in p.
 */
int janas_cpu_probe_get(const int *cpus, int n, struct janas_cpu_probe *p);

/*
 * The probe in words, a class a line from the fastest, each line after
 * indent: how many CPUs, which, and the least and the most they gave alone
 * and all at once, as
 *   "12 CPUs (0-11): 25.6-27.1 GB/s alone, 5.7-6.7 all at once".
 * Returns the length written (cut to len - 1).
 */
size_t janas_cpu_probe_describe(const struct janas_cpu_probe *p,
                                const char *indent, char *buf, size_t len);

#endif
