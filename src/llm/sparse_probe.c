/* SPDX-License-Identifier: GPL-3.0-or-later
   Copyright (C) 2026 Maurizio Cammalleri */
/*
 * sparse_probe.c - a probe of the activations' sparsity, for measuring
 * only: every vector quantized for a product with the weights
 * (janas_q8k_quantize) passes through here. Off unless asked:
 *
 *   JANAS_SPARSE=p        (0 < p < 1) the smallest p of each vector's values,
 *                         by magnitude, set to zero before the product: what
 *                         a product that skips the weights of those inputs
 *                         would compute, and would not read.
 *   JANAS_SPARSE_LEN=n:p,n:p...  the same, p for the vectors of length n
 *                         alone (the model's width, its FFN's...), JANAS_SPARSE
 *                         for the others.
 *   JANAS_SPARSE_STATS=F  at exit, into F: for each length of vector (the
 *                         model's width, its FFN's, its attention's...) how
 *                         many were seen, and the share of their energy
 *                         (sum of x^2) in their smallest 10%, 20% ... 90%.
 */
#include <math.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "sparse_probe.h"

#define LENS 24
#define DECILES 9

/* -1: not read yet; 0: off; 1: on - read by the pool's threads without
   the lock, written once under it, after the settings it guards */
static _Atomic int state = -1;
static float frac;
static struct {
    size_t n;
    float p;
} by_len[8];
static int n_by_len;
static const char *stats_path;
static pthread_mutex_t mu = PTHREAD_MUTEX_INITIALIZER;
static struct {
    size_t n;
    unsigned long long count;
    double share[DECILES]; /* summed over the vectors */
} lens[LENS];

static _Thread_local float *buf, *mag;
static _Thread_local size_t cap;

static int cmp_float(const void *a, const void *b)
{
    float x = *(const float *)a, y = *(const float *)b;
    return x < y ? -1 : x > y;
}

/* the k-th smallest of v[0..n) (v reordered), by quickselect */
static float kth(float *v, long n, long k)
{
    long lo = 0, hi = n - 1;
    while (hi > lo) {
        float p = v[lo + (hi - lo) / 2];
        long i = lo, j = hi;
        while (i <= j) {
            while (v[i] < p)
                i++;
            while (v[j] > p)
                j--;
            if (i <= j) {
                float t = v[i];
                v[i] = v[j];
                v[j] = t;
                i++;
                j--;
            }
        }
        if (k <= j)
            hi = j;
        else if (k >= i)
            lo = i;
        else
            return v[k];
    }
    return v[k];
}

static void write_stats(void)
{
    FILE *f = fopen(stats_path, "w");
    if (!f)
        return;
    fprintf(f, "# length vectors share-of-energy-in-smallest 10%%..90%%\n");
    for (int i = 0; i < LENS && lens[i].n; i++) {
        fprintf(f, "%zu %llu", lens[i].n, lens[i].count);
        for (int d = 0; d < DECILES; d++)
            fprintf(f, " %.5f", lens[i].share[d] / (double)lens[i].count);
        fprintf(f, "\n");
    }
    fclose(f);
}

static void read_env(void)
{
    pthread_mutex_lock(&mu);
    if (atomic_load_explicit(&state, memory_order_relaxed) < 0) {
        const char *p = getenv("JANAS_SPARSE");
        frac = p ? (float)atof(p) : 0;
        if (!(frac > 0 && frac < 1))
            frac = 0;
        const char *l = getenv("JANAS_SPARSE_LEN");
        while (l && *l && n_by_len < 8) {
            char *e;
            unsigned long n = strtoul(l, &e, 10);
            if (*e != ':')
                break;
            float q = strtof(e + 1, &e);
            if (n && q > 0 && q < 1)
                by_len[n_by_len++] = (typeof(by_len[0])){.n = n, .p = q};
            l = *e == ',' ? e + 1 : "";
        }
        stats_path = getenv("JANAS_SPARSE_STATS");
        if (stats_path && !*stats_path)
            stats_path = NULL;
        if (stats_path)
            atexit(write_stats);
        atomic_store_explicit(&state, frac > 0 || n_by_len || stats_path,
                              memory_order_release);
    }
    pthread_mutex_unlock(&mu);
}

static void note(const float *x, size_t n)
{
    for (size_t i = 0; i < n; i++)
        mag[i] = x[i] * x[i];
    qsort(mag, n, sizeof *mag, cmp_float);
    double total = 0, part[DECILES], run = 0;
    for (size_t i = 0; i < n; i++)
        total += mag[i];
    size_t i = 0;
    for (int d = 0; d < DECILES; d++) {
        size_t upto = n * (size_t)(d + 1) / 10;
        for (; i < upto; i++)
            run += mag[i];
        part[d] = total > 0 ? run / total : 0;
    }
    pthread_mutex_lock(&mu);
    int k = 0;
    while (k < LENS && lens[k].n && lens[k].n != n)
        k++;
    if (k < LENS) {
        lens[k].n = n;
        lens[k].count++;
        for (int d = 0; d < DECILES; d++)
            lens[k].share[d] += part[d];
    }
    pthread_mutex_unlock(&mu);
}

const float *janas_sparse_probe(const float *x, size_t n)
{
    int on = atomic_load_explicit(&state, memory_order_acquire);
    if (on < 0) {
        read_env();
        on = atomic_load_explicit(&state, memory_order_acquire);
    }
    if (!on || n < 64)
        return x;
    if (cap < n) {
        free(buf);
        free(mag);
        buf = malloc(n * sizeof *buf);
        mag = malloc(n * sizeof *mag);
        cap = buf && mag ? n : 0;
        if (!cap)
            return x;
    }
    if (stats_path)
        note(x, n);
    float f = frac;
    for (int i = 0; i < n_by_len; i++)
        if (by_len[i].n == n)
            f = by_len[i].p;
    if (f <= 0)
        return x;
    for (size_t i = 0; i < n; i++)
        mag[i] = fabsf(x[i]);
    size_t k = (size_t)(f * (float)n);
    if (k == 0)
        return x;
    float t = kth(mag, (long)n, (long)k - 1);
    /* ties at the threshold: no more than k set to zero */
    size_t zeroed = 0;
    for (size_t i = 0; i < n; i++) {
        float a = fabsf(x[i]);
        if (a < t || (a == t && zeroed < k)) {
            buf[i] = 0;
            zeroed++;
        } else
            buf[i] = x[i];
    }
    return buf;
}
