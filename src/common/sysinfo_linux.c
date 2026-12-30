/* SPDX-License-Identifier: GPL-3.0-or-later
   Copyright (C) 2026 Maurizio Cammalleri */
/*
 * sysinfo_linux.c - see sysinfo.h and sysinfo_os.h: what Linux tells of the
 * machine, from sysfs and procfs.
 */
#ifdef __linux__
#define _GNU_SOURCE
#include "sysinfo.h"
#include "pool.h"
#include "sysinfo_os.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <dirent.h>
#include <pthread.h>
#include <sched.h>
#include <stdatomic.h>
#include <unistd.h>

/* Reads a CPU list ("0-11,14") from a sysfs file. Returns the count. */
static int read_cpu_list(const char *path, int *out, int max)
{
    FILE *f = fopen(path, "r");
    if (!f)
        return 0;
    char buf[1024];
    int n = 0;
    if (fgets(buf, sizeof(buf), f)) {
        for (char *p = buf; *p && *p != '\n';) {
            char *end;
            long a = strtol(p, &end, 10), b = a;
            if (end == p)
                break;
            if (*end == '-')
                b = strtol(end + 1, &end, 10);
            for (long c = a; c <= b && n < max; c++)
                out[n++] = (int)c;
            p = *end == ',' ? end + 1 : end;
        }
    }
    fclose(f);
    return n;
}

int janas_cpu_split(int *compute, int *n_compute, int *io, int *n_io, int max)
{
    *n_compute = read_cpu_list("/sys/devices/cpu_core/cpus", compute, max);
    *n_io = read_cpu_list("/sys/devices/cpu_atom/cpus", io, max < 8 ? max : 8);
    if (*n_compute > 0 && *n_io > 0)
        return 1;
    *n_compute = janas_os_allowed_cpus(compute, max);
    if (*n_compute <= 0)
        return -1;
    *n_io = *n_compute < 8 ? *n_compute : 8;
    return 0;
}

/* The lowest CPU sharing a physical core with cpu, or -1. */
static int core_leader(int cpu)
{
    char path[96];
    snprintf(path, sizeof(path),
             "/sys/devices/system/cpu/cpu%d/topology/thread_siblings_list",
             cpu);
    int list[64];
    int n = read_cpu_list(path, list, 64);
    if (n <= 0)
        return -1;
    int lo = list[0];
    for (int i = 1; i < n; i++)
        if (list[i] < lo)
            lo = list[i];
    return lo;
}

/* A number from a sysfs file, or -1. */
static long read_long(const char *path)
{
    FILE *f = fopen(path, "r");
    long v = -1;
    if (f && fscanf(f, "%ld", &v) != 1)
        v = -1;
    if (f)
        fclose(f);
    return v;
}

/* A number Linux gives of one CPU (a file under its sysfs folder), or -1. */
static long cpu_number(int cpu, const char *file)
{
    char path[128];
    snprintf(path, sizeof(path), "/sys/devices/system/cpu/cpu%d/%s", cpu, file);
    return read_long(path);
}

static int in_list(const int *list, int n, int cpu)
{
    for (int i = 0; i < n; i++)
        if (list[i] == cpu)
            return 1;
    return 0;
}

/* The thread's CPUs before Janas first pinned it (janas_pin_current_thread),
   while it stays pinned: a model opened after another in the same thread
   sees every CPU the thread had, not the one the first model pinned it to.
   The Nucleus's Specialist, opened after the Nucleus, ran on one thread at
   5.4 tokens/s (10 Nov 2026) */
static _Thread_local cpu_set_t before_pin;
static _Thread_local int pinned, known;

int janas_os_allowed_cpus(int *out, int max)
{
    cpu_set_t set;
    CPU_ZERO(&set);
    if (pinned)
        set = before_pin;
    else if (sched_getaffinity(0, sizeof(set), &set) != 0)
        return -1;
    int n = 0;
    for (int c = 0; c < CPU_SETSIZE && n < max; c++)
        if (CPU_ISSET(c, &set))
            out[n++] = c;
    return n;
}

void janas_os_cpu_kinds(const int *cand, int nc, int *kind, int *leader)
{
    /* Intel's hybrid processors list their core types; ARM's and RISC-V's
       give each CPU's capacity; every one its top clock */
    int pcores[JANAS_MAX_CPUS], ecores[JANAS_MAX_CPUS];
    int np =
        read_cpu_list("/sys/devices/cpu_core/cpus", pcores, JANAS_MAX_CPUS);
    int ne =
        read_cpu_list("/sys/devices/cpu_atom/cpus", ecores, JANAS_MAX_CPUS);
    struct janas_cpu_speed speed[JANAS_MAX_CPUS];
    for (int i = 0; i < nc; i++) {
        speed[i].named = np <= 0                        ? -1
                         : in_list(pcores, np, cand[i]) ? 0
                         : in_list(ecores, ne, cand[i]) ? 1
                                                        : 0;
        speed[i].capacity = cpu_number(cand[i], "cpu_capacity");
        speed[i].max_khz = cpu_number(cand[i], "cpufreq/cpuinfo_max_freq");
        leader[i] = core_leader(cand[i]);
        if (leader[i] < 0)
            leader[i] = cand[i];
    }
    janas_cpu_kinds_by_speed(speed, nc, kind);
}

int janas_cpus_save(unsigned char save[JANAS_CPU_SAVE_BYTES])
{
    _Static_assert(sizeof(cpu_set_t) <= JANAS_CPU_SAVE_BYTES, "cpu set");
    return sched_getaffinity(0, sizeof(cpu_set_t), (cpu_set_t *)save) == 0 ? 0
                                                                           : -1;
}

void janas_cpus_restore(const unsigned char save[JANAS_CPU_SAVE_BYTES])
{
    const cpu_set_t *set = (const cpu_set_t *)save;
    sched_setaffinity(0, sizeof(cpu_set_t), set);
    /* pinned unless back to the CPUs it had before any pin (models freed
       in any order) */
    if (known)
        pinned = !CPU_EQUAL(set, &before_pin);
}

int janas_pin_current_thread(int cpu)
{
    if (!pinned && sched_getaffinity(0, sizeof(before_pin), &before_pin) == 0)
        pinned = known = 1;
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(cpu, &set);
    return pthread_setaffinity_np(pthread_self(), sizeof(set), &set) ? -1 : 0;
}

int janas_exe_path(char *buf, size_t len)
{
    if (len == 0)
        return -1;
    ssize_t n = readlink("/proc/self/exe", buf, len - 1);
    if (n <= 0)
        return -1;
    buf[n] = 0;
    return (int)n;
}

void janas_cpu_name(char *buf, size_t len)
{
    buf[0] = 0;
    FILE *f = fopen("/proc/cpuinfo", "r");
    char line[512];
    while (f && fgets(line, sizeof(line), f)) {
        char *c = strchr(line, ':');
        if (strncmp(line, "model name", 10) == 0 && c) {
            c++;
            while (*c == ' ')
                c++;
            c[strcspn(c, "\n")] = 0;
            snprintf(buf, len, "%s", c);
            break;
        }
    }
    if (f)
        fclose(f);
}

int janas_on_mains(void)
{
    /* every power supply of type Mains, and the USB ones (a laptop fed
       by USB-C may have its Mains offline): on mains if any is online;
       on battery only if there is a Mains and none is */
    DIR *d = opendir("/sys/class/power_supply");
    if (!d)
        return -1;
    int found = 0, online = 0;
    struct dirent *e;
    while ((e = readdir(d)) != NULL) {
        if (e->d_name[0] == '.')
            continue;
        char path[512], type[32] = "";
        snprintf(path, sizeof(path), "/sys/class/power_supply/%s/type",
                 e->d_name);
        FILE *f = fopen(path, "r");
        if (!f)
            continue;
        if (!fgets(type, sizeof(type), f))
            type[0] = 0;
        fclose(f);
        int mains = strncmp(type, "Mains", 5) == 0;
        if (!mains && strncmp(type, "USB", 3) != 0)
            continue;
        found |= mains;
        snprintf(path, sizeof(path), "/sys/class/power_supply/%s/online",
                 e->d_name);
        if (read_long(path) > 0)
            online = 1;
    }
    closedir(d);
    return online ? 1 : found ? 0 : -1;
}

/* A field of /proc/meminfo, in bytes (0 if missing). */
static uint64_t meminfo(const char *field)
{
    FILE *f = fopen("/proc/meminfo", "r");
    if (!f)
        return 0;
    char line[256];
    unsigned long long kb = 0;
    size_t n = strlen(field);
    while (fgets(line, sizeof(line), f))
        if (strncmp(line, field, n) == 0 && line[n] == ':' &&
            sscanf(line + n + 1, "%llu", &kb) == 1)
            break;
    fclose(f);
    return (uint64_t)kb << 10;
}

/*
 * The memory limit of this process's control group (cgroup v2) and of its
 * parents - a container, systemd's MemoryMax, a VM's slice: the tightest
 * one, and what it leaves (its limit less what the group holds, the
 * inactive file pages counted as free, as MemAvailable counts them).
 * UINT64_MAX when there is none. A process in an 8 GB container on a 32 GB
 * machine sized its caches from the machine's MemAvailable and was killed.
 */
static void cgroup_mem(uint64_t *limit, uint64_t *left)
{
    *limit = *left = UINT64_MAX;
    FILE *f = fopen("/proc/self/cgroup", "r");
    if (!f)
        return;
    char line[512], path[600];
    char *rel = NULL;
    while (fgets(line, sizeof(line), f))
        if (strncmp(line, "0::", 3) == 0) {
            rel = line + 3;
            rel[strcspn(rel, "\n")] = 0;
            break;
        }
    fclose(f);
    if (!rel)
        return;
    for (;;) {
        char v[64];
        snprintf(path, sizeof(path), "/sys/fs/cgroup%s/memory.max", rel);
        FILE *m = fopen(path, "r");
        if (m) {
            if (fgets(v, sizeof(v), m) && strncmp(v, "max", 3) != 0) {
                uint64_t mx = strtoull(v, NULL, 10), cur = 0, inact = 0;
                snprintf(path, sizeof(path), "/sys/fs/cgroup%s/memory.current",
                         rel);
                FILE *c = fopen(path, "r");
                if (c) {
                    if (fgets(v, sizeof(v), c))
                        cur = strtoull(v, NULL, 10);
                    fclose(c);
                }
                snprintf(path, sizeof(path), "/sys/fs/cgroup%s/memory.stat",
                         rel);
                FILE *st = fopen(path, "r");
                if (st) {
                    char l2[128];
                    while (fgets(l2, sizeof(l2), st))
                        if (strncmp(l2, "inactive_file ", 14) == 0) {
                            inact = strtoull(l2 + 14, NULL, 10);
                            break;
                        }
                    fclose(st);
                }
                uint64_t lf = cur > mx ? 0 : mx - cur;
                lf = lf + inact > mx ? mx : lf + inact;
                if (mx < *limit)
                    *limit = mx;
                if (lf < *left)
                    *left = lf;
            }
            fclose(m);
        }
        char *slash = strrchr(rel, '/');
        if (!slash || slash == rel)
            break;
        *slash = 0;
    }
}

uint64_t janas_mem_available(void)
{
    uint64_t a = meminfo("MemAvailable"), lim, left;
    cgroup_mem(&lim, &left);
    return left < a ? left : a;
}

uint64_t janas_mem_total(void)
{
    uint64_t t = meminfo("MemTotal"), lim, left;
    cgroup_mem(&lim, &left);
    return lim < t ? lim : t;
}

uint64_t janas_rss_bytes(void)
{
    FILE *f = fopen("/proc/self/statm", "r");
    if (!f)
        return 0;
    unsigned long long size = 0, resident = 0;
    int ok = fscanf(f, "%llu %llu", &size, &resident) == 2;
    fclose(f);
    long page = sysconf(_SC_PAGESIZE);
    return ok && page > 0 ? (uint64_t)resident * (uint64_t)page : 0;
}

size_t janas_l2_bytes(void)
{
    for (int i = 0; i < 8; i++) {
        char path[96], buf[32];
        snprintf(path, sizeof(path),
                 "/sys/devices/system/cpu/cpu0/cache/index%d/level", i);
        if (read_long(path) != 2)
            continue;
        snprintf(path, sizeof(path),
                 "/sys/devices/system/cpu/cpu0/cache/index%d/size", i);
        FILE *f = fopen(path, "r");
        if (!f)
            return 0;
        char *ok = fgets(buf, sizeof(buf), f);
        fclose(f);
        char *end;
        unsigned long v = ok ? strtoul(buf, &end, 10) : 0;
        if (!ok || end == buf)
            return 0;
        return *end == 'K' ? v << 10 : *end == 'M' ? v << 20 : v;
    }
    return 0;
}

static long long read_ll(const char *path)
{
    FILE *f = fopen(path, "r");
    if (!f)
        return -1;
    long long v = -1;
    if (fscanf(f, "%lld", &v) != 1)
        v = -1;
    fclose(f);
    return v;
}

double janas_package_joules(void)
{
    static _Atomic long long wraps, last = -1;
    long long uj = read_ll("/sys/class/powercap/intel-rapl:0/energy_uj");
    if (uj < 0)
        return -1;
    long long range =
        read_ll("/sys/class/powercap/intel-rapl:0/max_energy_range_uj");
    /* the counter starts again from 0 past its range */
    long long before = atomic_exchange(&last, uj);
    if (before >= 0 && uj < before && range > 0)
        atomic_fetch_add(&wraps, 1);
    return ((double)uj + (double)atomic_load(&wraps) * (double)range) * 1e-6;
}

double janas_run_wait_seconds(void)
{
    /* /proc/self/task/<tid>/schedstat: time on a processor, time waiting
       on a run queue (ns), slices */
    DIR *d = opendir("/proc/self/task");
    if (!d)
        return -1;
    double sum = 0;
    int any = 0;
    struct dirent *e;
    while ((e = readdir(d)) != NULL) {
        if (e->d_name[0] < '0' || e->d_name[0] > '9')
            continue;
        char path[96];
        snprintf(path, sizeof(path), "/proc/self/task/%.40s/schedstat",
                 e->d_name);
        FILE *f = fopen(path, "r");
        if (!f)
            continue;
        unsigned long long run, wait;
        if (fscanf(f, "%llu %llu", &run, &wait) == 2) {
            sum += (double)wait * 1e-9;
            any = 1;
        }
        fclose(f);
    }
    closedir(d);
    return any ? sum : -1;
}

#endif /* __linux__ */
