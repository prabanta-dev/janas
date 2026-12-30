/* SPDX-License-Identifier: GPL-3.0-or-later
   Copyright (C) 2026 Maurizio Cammalleri */
/*
 * cpu_probe.c - see cpu_probe.h.
 */
#include "cpu_probe.h"

#include <pthread.h>
#include <stdatomic.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "common/pool.h"
#include "common/sysinfo_os.h"
#include "quant.h"

/* The product timed: PROBE_NB Q4_K blocks against as many Q8_K ones, 64.5
   KB of weights - in any core's cache, so that the memory is not what is
   measured. PROBE_REPS products between two looks at the clock. */
enum { PROBE_NB = 448, PROBE_REPS = 8 };
#define PROBE_BYTES ((double)PROBE_NB * sizeof(struct janas_block_q4k))

/* A CPU alone: the best of ALONE_SAMPLES of ALONE_MS, after WARM_MS for its
   clock to rise. All at once: LOAD_MS, the first WARM_MS not counted. */
enum { ALONE_SAMPLES = 5, ALONE_MS = 2, WARM_MS = 4, LOAD_MS = 40 };

struct probe_blocks {
    struct janas_block_q4k w[PROBE_NB];
    struct janas_block_q8k x[PROBE_NB];
};

static double now(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

/* Weights of any bits (every pattern is a Q4_K block) with a scale of 1,
   activations quantized from numbers in -1 .. 1. */
static struct probe_blocks *probe_blocks_new(void)
{
    struct probe_blocks *b = malloc(sizeof(*b));
    float *x = malloc((size_t)PROBE_NB * JANAS_QK * sizeof(float));
    if (!b || !x) {
        free(b);
        free(x);
        return NULL;
    }
    uint32_t r = 12345u;
    for (size_t i = 0; i < sizeof(b->w); i++)
        ((uint8_t *)b->w)[i] =
            (uint8_t)((r = r * 1664525u + 1013904223u) >> 24);
    for (size_t k = 0; k < PROBE_NB; k++)
        b->w[k].d = b->w[k].dmin = 0x3c00; /* 1.0 */
    for (size_t i = 0; i < (size_t)PROBE_NB * JANAS_QK; i++)
        x[i] = (float)((r = r * 1664525u + 1013904223u) >> 8) / 8388608.0f - 1;
    janas_q8k_quantize(x, b->x, (size_t)PROBE_NB * JANAS_QK);
    free(x);
    return b;
}

/* GB/s of weights over the products made from now until end. */
static double products_until(const struct probe_blocks *b, double end)
{
    volatile float sink = 0;
    double t0 = now(), t = t0;
    unsigned long n = 0;
    while (t < end) {
        for (int r = 0; r < PROBE_REPS; r++)
            sink += janas_q4k_dot(b->w, b->x, PROBE_NB);
        n += PROBE_REPS;
        t = now();
    }
    return t > t0 ? (double)n * PROBE_BYTES / (t - t0) * 1e-9 : 0;
}

struct probe_thread {
    const struct probe_blocks *blocks;
    int cpu;
    atomic_int *go; /* all at once: the start (NULL: alone) */
    float gbs;
};

static void wait_for(atomic_int *go)
{
    struct timespec nap = {0, 200000};
    while (!atomic_load_explicit(go, memory_order_acquire))
        nanosleep(&nap, NULL);
}

static void *probe_thread_run(void *v)
{
    struct probe_thread *t = v;
    janas_pin_current_thread(t->cpu);
    if (t->go) {
        wait_for(t->go);
        products_until(t->blocks, now() + WARM_MS * 1e-3);
        t->gbs = (float)products_until(t->blocks,
                                       now() + (LOAD_MS - WARM_MS) * 1e-3);
        return NULL;
    }
    products_until(t->blocks, now() + WARM_MS * 1e-3);
    double best = 0;
    for (int s = 0; s < ALONE_SAMPLES; s++) {
        double g = products_until(t->blocks, now() + ALONE_MS * 1e-3);
        if (g > best)
            best = g;
    }
    t->gbs = (float)best;
    return NULL;
}

/* Each CPU in turn, the others asleep. */
static int probe_alone(const struct probe_blocks *b, struct janas_cpu_probe *p)
{
    for (int i = 0; i < p->n; i++) {
        struct probe_thread t = {.blocks = b, .cpu = p->cpu[i]};
        pthread_t th;
        if (pthread_create(&th, NULL, probe_thread_run, &t) != 0)
            return -1;
        pthread_join(th, NULL);
        p->alone[i] = t.gbs;
    }
    return 0;
}

/* Every CPU at once, started together. */
static int probe_loaded(const struct probe_blocks *b, struct janas_cpu_probe *p)
{
    struct probe_thread *t = calloc((size_t)p->n, sizeof(*t));
    pthread_t *th = calloc((size_t)p->n, sizeof(*th));
    atomic_int go;
    atomic_init(&go, 0);
    int made = 0;
    for (; t && th && made < p->n; made++) {
        t[made] =
            (struct probe_thread){.blocks = b, .cpu = p->cpu[made], .go = &go};
        if (pthread_create(&th[made], NULL, probe_thread_run, &t[made]) != 0)
            break;
    }
    atomic_store_explicit(&go, 1, memory_order_release);
    for (int i = 0; i < made; i++) {
        pthread_join(th[i], NULL);
        p->loaded[i] = t[i].gbs;
    }
    int ok = t && th && made == p->n;
    free(t);
    free(th);
    return ok ? 0 : -1;
}

int janas_cpu_classes(const float *speed, int n, int *cls)
{
    for (int i = 0; i < n; i++)
        cls[i] = -1;
    int n_cls = 0;
    for (int left = n; left > 0; n_cls++) {
        float top = 0;
        for (int i = 0; i < n; i++)
            if (cls[i] < 0 && speed[i] > top)
                top = speed[i];
        for (int i = 0; i < n; i++)
            if (cls[i] < 0 && speed[i] * 100 >= top * JANAS_CPU_CLASS_PCT) {
                cls[i] = n_cls;
                left--;
            }
    }
    return n_cls;
}

int janas_cpu_probe_run(const int *cpus, int n, struct janas_cpu_probe *p)
{
    memset(p, 0, sizeof(*p));
    if (cpus) {
        for (int i = 0; i < n && i < JANAS_MAX_CPUS; i++)
            p->cpu[p->n++] = cpus[i];
    } else {
        p->n = janas_os_allowed_cpus(p->cpu, JANAS_MAX_CPUS);
    }
    if (p->n <= 0)
        return -1;
    struct probe_blocks *b = probe_blocks_new();
    if (!b)
        return -1;
    int rc = probe_alone(b, p);
    if (rc == 0)
        rc = probe_loaded(b, p);
    free(b);
    if (rc == 0)
        p->n_cls = janas_cpu_classes(p->alone, p->n, p->cls);
    return rc;
}
