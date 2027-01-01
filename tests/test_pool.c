/* SPDX-License-Identifier: GPL-3.0-or-later
   Copyright (C) 2026 Maurizio Cammalleri */
/*
 * test_pool.c - the thread pool: every run reaches exactly the active
 * threads, each once, with n_threads equal to their count, through changes
 * of the active count in both directions; the CPUs a thread pinned by
 * a first model still offers a second one; and a worker that waits spins
 * for the time asked, whatever its core makes of a turn.
 */
#include <stdatomic.h>
#include <stdio.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

#include "common/pool.h"
#include "common/sysinfo.h"

#define N 8

static atomic_int calls[N];
static atomic_int bad_n;

struct job {
    int expect_n;
};

static void fn(void *arg, int tid, int n_threads)
{
    const struct job *j = arg;
    if (n_threads != j->expect_n || tid < 0 || tid >= n_threads)
        atomic_fetch_add(&bad_n, 1);
    else
        atomic_fetch_add(&calls[tid], 1);
}

static double seconds(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static void nap(long ms)
{
    struct timespec ts = {.tv_sec = ms / 1000, .tv_nsec = ms % 1000 * 1000000};
    nanosleep(&ts, NULL);
}

/* Waits for n workers asleep, at most 10 s. Whether they got there. */
static int asleep(const struct janas_pool *p, int n)
{
    double end = seconds() + 10;
    while (janas_pool_sleepers(p) != n && seconds() < end)
        nap(1);
    return janas_pool_sleepers(p) == n;
}

/*
 * The spin is a time. Asked for 300 ms, the workers of a run are all still
 * awake 30 ms after it and asleep some time after the 300: counted in turns,
 * as it was, 300000 of them were over in 12 ms on one kind of core and in 7
 * on another. Asked for none, they sleep at once. The time is counted from
 * before the run: a worker starts its spin inside it, and the thread that
 * reads the clock after it may have waited for a core the spinning workers
 * held (macOS's runner: "asleep after 216 ms of 300").
 */
static int spin_is_a_time(void)
{
    enum { W = 4, SPIN_MS = 300 };
    struct janas_pool *p = janas_pool_create(W, NULL);
    if (!p) {
        printf("spin: no pool\n");
        return 1;
    }
    int failures = 0;
    struct job j = {.expect_n = W};
    janas_pool_set_spin(p, SPIN_MS * 1000);
    double t0 = seconds();
    janas_pool_run(p, fn, &j);
    nap(30);
    /* only a wait cut short fails here: a slow machine makes it longer */
    if (seconds() - t0 < SPIN_MS * 1e-3 * 0.8 && janas_pool_sleepers(p) != 0) {
        printf("spin: %d workers asleep %.0f ms into a spin of %d ms\n",
               janas_pool_sleepers(p), (seconds() - t0) * 1e3, SPIN_MS);
        failures++;
    }
    if (!asleep(p, W - 1)) {
        printf("spin: %d of %d workers asleep 10 s after a spin of %d ms\n",
               janas_pool_sleepers(p), W - 1, SPIN_MS);
        failures++;
    } else if (seconds() - t0 < SPIN_MS * 1e-3 * 0.9) {
        printf("spin: all asleep after %.0f ms of %d\n", (seconds() - t0) * 1e3,
               SPIN_MS);
        failures++;
    }
    janas_pool_set_spin(p, 0);
    janas_pool_run(p, fn, &j);
    if (!asleep(p, W - 1)) {
        printf("spin: %d of %d workers asleep with no spin asked\n",
               janas_pool_sleepers(p), W - 1);
        failures++;
    }
    janas_pool_destroy(p);
    return failures;
}

int main(void)
{
    /* a test that deadlocks must fail, not hold the suite for ever */
    alarm(600);
    struct janas_pool *p = janas_pool_create(N, NULL);
    int failures = 0;
    const int seq[] = {8, 3, 1, 5, 8, 2, 8, 1, 7};
    for (size_t s = 0; s < sizeof(seq) / sizeof(seq[0]); s++) {
        int a = seq[s];
        janas_pool_set_active(p, a);
        for (int t = 0; t < N; t++)
            atomic_store(&calls[t], 0);
        struct job j = {.expect_n = a};
        for (int r = 0; r < 1000; r++)
            janas_pool_run(p, fn, &j);
        for (int t = 0; t < N; t++) {
            int want = t < a ? 1000 : 0;
            if (atomic_load(&calls[t]) != want) {
                printf("active %d: thread %d ran %d times, not %d\n", a, t,
                       atomic_load(&calls[t]), want);
                failures++;
            }
        }
    }
    if (atomic_load(&bad_n)) {
        printf("%d calls with a wrong thread count\n", atomic_load(&bad_n));
        failures++;
    }
    janas_pool_destroy(p);
    failures += spin_is_a_time();
    /* a model pins its caller to one CPU and gives it back when freed: while
       pinned, the CPUs a second model sees are still the thread's own */
    struct janas_cpu_layout before, during, after;
    unsigned char save[JANAS_CPU_SAVE_BYTES];
    if (janas_cpu_layout(NULL, 0, &before) == 0 && before.n > 1 &&
        janas_cpus_save(save) == 0) {
        janas_pin_current_thread(before.cpus[0]);
        during.n = after.n = -1;
        int rd = janas_cpu_layout(NULL, 0, &during);
        janas_cpus_restore(save);
        int ra = janas_cpu_layout(NULL, 0, &after);
        if (rd != 0 || ra != 0 || during.n != before.n || after.n != before.n) {
            printf("pinned: %d CPUs seen (%d), %d after it (%d), %d before\n",
                   during.n, rd, after.n, ra, before.n);
            failures++;
        }
    }
    printf("test_pool: %s\n", failures ? "FAILED" : "ok");
    return failures ? 1 : 0;
}
