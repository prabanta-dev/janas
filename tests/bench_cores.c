/* SPDX-License-Identifier: GPL-3.0-or-later
   Copyright (C) 2026 Maurizio Cammalleri */
/*
 * bench_cores.c - the probe of the CPUs (llm/cpu_probe.h), printed: each
 * CPU's GB/s of weights alone and with all the others working, the class
 * its speed puts it in, and the kind the system gives it (P a performance
 * core's first thread, p its other threads, E an efficiency core, - a CPU
 * the engine leaves out).
 */
#include <stdio.h>

#include "common/sysinfo.h"
#include "llm/cpu_probe.h"

/* The system's word on cpu, from the engine's layout of the CPUs. */
static char kind_of(const struct janas_cpu_layout *l, int cpu)
{
    for (int i = 0; i < l->n; i++)
        if (l->cpus[i] == cpu)
            return i < l->n_p_cores ? 'P' : i < l->n_p_threads ? 'p' : 'E';
    return '-';
}

int main(void)
{
    static struct janas_cpu_probe p;
    struct janas_cpu_layout l = {.n = 0};
    janas_cpu_layout(NULL, 0, &l);
    if (janas_cpu_probe_run(NULL, 0, &p) != 0) {
        fprintf(stderr, "bench_cores: the probe could not run\n");
        return 1;
    }
    printf("GB/s of Q4_K weights in the cache, each CPU\n");
    printf("%4s %5s %6s %7s %10s %6s\n", "CPU", "named", "class", "alone",
           "all at once", "ratio");
    double sum = 0;
    for (int i = 0; i < p.n; i++) {
        printf("%4d %5c %6d %7.1f %10.1f %6.2f\n", p.cpu[i],
               kind_of(&l, p.cpu[i]), p.cls[i], (double)p.alone[i],
               (double)p.loaded[i], (double)(p.loaded[i] / p.alone[i]));
        sum += p.loaded[i];
    }
    printf("%d classes; all at once %.1f GB/s in all\n", p.n_cls, sum);
    return 0;
}
