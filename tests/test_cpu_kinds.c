/* SPDX-License-Identifier: GPL-3.0-or-later
   Copyright (C) 2026 Maurizio Cammalleri */
/*
 * test_cpu_kinds.c - the kinds of core (performance, efficiency, low-power)
 * from what a system says of its CPUs' speed, on processors that are not on
 * the table: each case is what Linux gives there, written out.
 */
#include <stdio.h>
#include <string.h>

#include "common/sysinfo_os.h"

#define MAX 64

struct group {
    int n;         /* CPUs alike */
    int named;     /* -1: the system names no types */
    long capacity; /* 0: it gives none */
    long max_khz;  /* 0: it gives none */
    int kind;      /* what they are to be taken for */
};

struct machine {
    const char *name;
    struct group g[4];
};

static const struct machine machines[] = {
    /* the names, and the two slowest efficiency cores apart */
    {"Core Ultra 9 185H",
     {{12, 0, 0, 5100000, 0}, {8, 1, 0, 3800000, 1}, {2, 1, 0, 2500000, 2}}},
    /* the names with no word on the clocks (a container) */
    {"Core i9-14900HX, no clocks", {{16, 0, 0, 0, 0}, {16, 1, 0, 0, 1}}},
    /* ARM, two kinds: the capacities */
    {"RK3588: 4 Cortex-A76, 4 Cortex-A55",
     {{4, -1, 1024, 2400000, 0}, {4, -1, 414, 1800000, 1}}},
    /* ARM, three kinds: the middle cores are performance cores */
    {"1 Cortex-X4, 5 Cortex-A720, 2 Cortex-A520",
     {{1, -1, 1024, 3300000, 0},
      {5, -1, 870, 3200000, 0},
      {2, -1, 300, 2300000, 1}}},
    /* Apple's cores under Linux */
    {"Apple M1: 4 Firestorm, 4 Icestorm",
     {{4, -1, 1024, 3204000, 0}, {4, -1, 714, 2064000, 1}}},
    /* ARM, one kind */
    {"Snapdragon X Elite: 12 alike", {{12, -1, 1024, 3400000, 0}}},
    /* no names, no capacities: the clocks alone set nothing apart */
    {"Ryzen AI 9 HX 370: large and dense cores",
     {{8, -1, 0, 5100000, 0}, {16, -1, 0, 3300000, 0}}},
    {"Ryzen 9 9950X3D: two chips",
     {{16, -1, 0, 5250000, 0}, {16, -1, 0, 5700000, 0}}},
    /* capacities for some CPUs only: not to be read */
    {"capacities in part", {{4, -1, 1024, 0, 0}, {4, -1, 0, 0, 0}}},
    /* nothing said (a virtual machine) */
    {"nothing said", {{8, -1, 0, 0, 0}}},
};

static int check(const struct machine *m)
{
    struct janas_cpu_speed s[MAX];
    int want[MAX], kind[MAX], n = 0;
    for (int g = 0; g < 4; g++)
        for (int i = 0; i < m->g[g].n && n < MAX; i++, n++) {
            s[n] = (struct janas_cpu_speed){.named = m->g[g].named,
                                            .capacity = m->g[g].capacity,
                                            .max_khz = m->g[g].max_khz};
            want[n] = m->g[g].kind;
        }
    memset(kind, 0xff, sizeof kind);
    janas_cpu_kinds_by_speed(s, n, kind);
    int failures = 0;
    for (int i = 0; i < n; i++)
        if (kind[i] != want[i]) {
            printf("%s: CPU %d of kind %d, not %d\n", m->name, i, kind[i],
                   want[i]);
            failures++;
        }
    return failures;
}

int main(void)
{
    int failures = 0;
    for (size_t i = 0; i < sizeof(machines) / sizeof(machines[0]); i++)
        failures += check(&machines[i]);
    printf("test_cpu_kinds: %s\n", failures ? "FAILED" : "ok");
    return failures ? 1 : 0;
}
