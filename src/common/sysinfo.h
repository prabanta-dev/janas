/* SPDX-License-Identifier: GPL-3.0-or-later
   Copyright (C) 2026 Maurizio Cammalleri */
/*
 * sysinfo.h - what the machine offers: CPUs for computing and for I/O
 * threads, free memory. Used for the defaults of the library.
 */
#ifndef JANAS_COMMON_SYSINFO_H
#define JANAS_COMMON_SYSINFO_H

#include <stddef.h>
#include <stdint.h>

/*
 * CPUs for the compute threads and for the I/O threads, at most max each.
 * On a hybrid processor the performance cores compute and the efficiency
 * cores serve the I/O; otherwise every CPU the process may use computes and
 * the I/O threads are left unpinned (*n_io > 0 with io unused: see the
 * return value). Returns 1 when io lists CPUs, 0 when the I/O threads
 * should not be pinned, -1 when nothing is known.
 */
int janas_cpu_split(int *compute, int *n_compute, int *io, int *n_io, int max);

/*
 * The CPUs for computing, ordered so that useful thread counts are
 * prefixes: one CPU per performance core, then the other threads of those
 * cores, then the efficiency cores (low-power efficiency cores, much slower,
 * left out). n_p_cores and n_p_threads count the first two groups; n is the
 * total. Without topology information every CPU counts as a performance
 * core of its own. allowed lists the candidates (NULL: every CPU the
 * process may use). Returns 0 or -1.
 */
#define JANAS_MAX_CPUS 256
struct janas_cpu_layout {
    int cpus[JANAS_MAX_CPUS];
    int n, n_p_cores, n_p_threads;
};
int janas_cpu_layout(const int *allowed, int n_allowed,
                     struct janas_cpu_layout *l);

/* The calling thread's CPUs, saved to be given back to it later: a model
   pins the thread that opens it, for as long as it lives. 0 or -1. */
#define JANAS_CPU_SAVE_BYTES 128
int janas_cpus_save(unsigned char save[JANAS_CPU_SAVE_BYTES]);
void janas_cpus_restore(const unsigned char save[JANAS_CPU_SAVE_BYTES]);
/* The path of the running program, with / between its parts on every
   system. Its length, or -1. */
int janas_exe_path(char *buf, size_t len);
/* The processor's name ("Intel(R) Core(TM) Ultra 9 185H"), or "". */
void janas_cpu_name(char *buf, size_t len);
/* The processor's instructions that matter to a model's products, those
   used and those not yet ("avx2 avx-vnni avx512vnni amx-int8..."), each
   counted where the system enables it (cpu_features.c); empty when none
   is known. */
void janas_cpu_features(char *buf, size_t len);

/* On ARM, whether the processor and the system have the instruction set
   named as janas_cpu_features names it ("dotprod", "i8mm"...): 1 or 0;
   0 elsewhere. */
int janas_arm_feature(const char *name);

/* Whether the machine runs on mains power: 1 yes, 0 on battery, -1 unknown
   (no power supply information: a desktop, most likely). */
int janas_on_mains(void);

/* Memory available to new allocations, in bytes (0 if unknown). */
uint64_t janas_mem_available(void);

/* Installed memory, in bytes (0 if unknown). */
uint64_t janas_mem_total(void);

/* The process's resident memory now, in bytes (0 if unknown). */
uint64_t janas_rss_bytes(void);

/* Processor time of the process so far, every thread summed, in seconds
   (-1 if unknown): its growth over a second is how many threads were
   busy. */
double janas_cpu_seconds(void);

/* How long the process's threads have waited, summed, to be given a
   processor they were ready to run on, in seconds (-1 if the system does
   not tell: Linux's schedstat only). Its growth over a pass divided by the
   pass's time and threads is the share of it other programs took. */
double janas_run_wait_seconds(void);

/* The logical processors the system runs (1 if unknown). */
int janas_cpu_count(void);

/* The energy the processor package has used so far, joules, where it can
   be read without privileges (Linux's RAPL, through powercap: Intel, and
   AMD from Zen); -1 elsewhere. The whole processor's, not this process's;
   its growth over a second is the watts. */
double janas_package_joules(void);

/* The level-2 cache of the first CPU, in bytes (0 if unknown). */
size_t janas_l2_bytes(void);

#endif
