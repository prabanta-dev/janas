/* SPDX-License-Identifier: GPL-3.0-or-later
   Copyright (C) 2026 Maurizio Cammalleri */
/*
 * expert_cache_warm.c - the expert cache filled with the experts most used
 * (see expert_cache.h): at once, or on a thread of its own while the caller
 * is idle. Each size class takes the experts it has slots for, the most
 * used first, and the filling never evicts anything.
 */
#define _GNU_SOURCE
#include "expert_cache_impl.h"

#include <sched.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define NONE JANAS_EC_NONE

static int by_key(const void *a, const void *b)
{
    uint64_t x = *(const uint64_t *)a, y = *(const uint64_t *)b;
    return (x > y) - (x < y);
}

/* order's n keys by ascending counts[key] (the most frequent loaded last),
   ties by key; with nothing shared between callers, as two caches may sort
   at once. Left as it is without memory for the sort. */
static void sort_by_count(uint32_t *order, size_t n, const uint32_t *counts)
{
    uint64_t *k = n ? malloc(n * sizeof(*k)) : NULL;
    if (!k)
        return;
    for (size_t i = 0; i < n; i++)
        k[i] = (uint64_t)counts[order[i]] << 32 | order[i];
    qsort(k, n, sizeof(*k), by_key);
    for (size_t i = 0; i < n; i++)
        order[i] = (uint32_t)k[i];
    free(k);
}

/*
 * One expert at a time, so a request waits a millisecond at most, and only
 * while the caller is idle: filling the cache during a reply takes the disk
 * and the memory bandwidth away from it, which costs more than it gives
 * (measured on 20 Sep 2026: 18.4 token/s against 24.5 with the cache filled
 * before the first reply). A chat is idle most of the time - while its user
 * reads and types - and that is when the rest of the cache is filled. It
 * stops as soon as the cache is full, and passes over an expert whose class
 * is: it never takes a slot away from anything.
 */
#define WARM_BATCH 1
#define WARM_IDLE 0.05   /* seconds since the last request */
#define WARM_RECENT 0.25 /* it counts as filling for this long after a read */

static void *warmer_main(void *arg)
{
    struct janas_expert_cache *c = arg;
    for (size_t i = 0; i < c->warm_n; i += WARM_BATCH) {
        pthread_mutex_lock(&c->api_lock);
        if (c->warm_stop || c->filled >= c->n_slots) {
            pthread_mutex_unlock(&c->api_lock);
            break;
        }
        double quiet = janas_ec_now() - c->last_request;
        if (quiet < WARM_IDLE) { /* the caller is working: wait */
            pthread_mutex_unlock(&c->api_lock);
            struct timespec ts = {0, (long)((WARM_IDLE - quiet) * 1e9)};
            nanosleep(&ts, NULL);
            i -= WARM_BATCH; /* this one is still to do */
            continue;
        }
        size_t end = i + WARM_BATCH < c->warm_n ? i + WARM_BATCH : c->warm_n;
        uint64_t loaded = 0;
        int32_t got[WARM_BATCH] = {0};
        uint32_t got_layer[WARM_BATCH] = {0};
        for (size_t k = i; k < end && c->filled < c->n_slots; k++) {
            uint32_t key = c->warm_order[k];
            const struct janas_ec_slots *cl =
                &c->cls[janas_ec_key_class(c, key)];
            if (c->where[key] != NONE || cl->filled >= (size_t)cl->n)
                continue;
            /* a filling's insertion is no request's: its slot stamped 0,
               which no request has. Counted as requests (c->request++),
               they made the slots a request was still to use unprotected
               against the reads ahead that followed (review of 15 Dec
               2026) */
            got_layer[loaded] = key / c->j->h.n_expert;
            got[loaded] =
                janas_ec_load(c, got_layer[loaded], key % c->j->h.n_expert);
            if (got[loaded] != NONE)
                c->stamp[got[loaded]] = 0;
            loaded++;
        }
        uint64_t before = c->st.bytes_read;
        int rc = janas_ec_read_jobs(c);
        /* made over here, still under the lock: no request sees the slot
           before (an expert of GSQ-RCO's IQ3_S about 0.7 ms) */
        for (uint64_t k = 0; rc == 0 && c->on_warm && k < loaded; k++)
            if (got[k] != NONE && !c->made[got[k]]) {
                c->made[got[k]] = 1;
                c->on_warm(c->on_warm_ctx, got_layer[k],
                           janas_ec_slot_addr(c, got[k]));
            }
        /* the bytes of the filling are not the bytes a reply had to wait
           for: they are counted apart, so the report stays honest */
        c->st.warm_bytes += c->st.bytes_read - before;
        c->st.bytes_read = before;
        atomic_fetch_add(&c->warm_done, loaded);
        if (loaded)
            atomic_store(&c->warm_last_ns, (uint64_t)(janas_ec_now() * 1e9));
        /* the reads failed: the slots they filled are given back, not
           left mapped with old or partial weights */
        for (uint64_t k = 0; rc != 0 && k < loaded; k++)
            janas_ec_drop_slot(c, got[k]);
        pthread_mutex_unlock(&c->api_lock);
        if (rc != 0)
            break;
        sched_yield();
    }
    atomic_store(&c->warm_over, 1);
    return NULL;
}

/* Of order's n keys, in their order, those each class has slots for (the
   first of each, as many as its slots), moved to the front: how many. */
static size_t within_classes(const struct janas_expert_cache *c,
                             uint32_t *order, size_t n)
{
    size_t room[JANAS_EC_MAX_CLASSES], kept = 0;
    for (int k = 0; k < c->n_cls; k++)
        room[k] = (size_t)c->cls[k].n;
    for (size_t i = 0; i < n; i++) {
        int k = janas_ec_key_class(c, order[i]);
        if (room[k]) {
            room[k]--;
            order[kept++] = order[i];
        }
    }
    return kept;
}

int janas_expert_cache_warm_background(struct janas_expert_cache *c,
                                       const uint32_t *counts)
{
    size_t n_keys = (size_t)c->n_layer * c->j->h.n_expert;
    if (c->has_warmer)
        return -1;
    c->warm_counts = malloc(n_keys * sizeof(uint32_t));
    c->warm_order = malloc(n_keys * sizeof(uint32_t));
    if (!c->warm_counts || !c->warm_order) {
        free(c->warm_counts);
        free(c->warm_order);
        c->warm_counts = c->warm_order = NULL;
        return -1;
    }
    if (counts)
        memcpy(c->warm_counts, counts, n_keys * sizeof(uint32_t));
    else
        memset(c->warm_counts, 0, n_keys * sizeof(uint32_t));
    size_t n = 0;
    for (size_t k = 0; k < n_keys; k++)
        if (c->warm_counts[k])
            c->warm_order[n++] = (uint32_t)k;
    sort_by_count(c->warm_order, n, c->warm_counts);
    /* the least used come first: read the most used first here */
    for (size_t i = 0; i < n / 2; i++) {
        uint32_t t = c->warm_order[i];
        c->warm_order[i] = c->warm_order[n - 1 - i];
        c->warm_order[n - 1 - i] = t;
    }
    /* a cache with a slot for every expert takes the rest too, after the
       profile's, in the file's order: once it is full nothing is read from
       the disk while the model answers. Until 9 Dec 2026 an expert the
       profile did not list was read during the reply that first asked for
       it (Qwen3-4B, a fresh profile: 1.63 GB read during the first prompt
       with a cache of 4 GiB for 2.5 GB) */
    if (janas_ec_holds_all(c))
        for (size_t k = 0; k < n_keys; k++)
            if (!c->warm_counts[k])
                c->warm_order[n++] = (uint32_t)k;
    c->warm_n = within_classes(c, c->warm_order, n);
    atomic_store(&c->warm_done, 0);
    atomic_store(&c->warm_total, c->warm_n);
    atomic_store(&c->warm_last_ns, (uint64_t)(janas_ec_now() * 1e9));
    if (pthread_create(&c->warmer, NULL, warmer_main, c) != 0) {
        atomic_store(&c->warm_total, 0);
        return -1;
    } /* warm_total stays what it meant to load: done may end below it when
         the cache fills up with what the caller asked for instead */
    c->has_warmer = 1;
    return 0;
}

void janas_expert_cache_on_warm(struct janas_expert_cache *c,
                                janas_expert_cache_warm_fn fn, void *ctx)
{
    c->on_warm = fn;
    c->on_warm_ctx = ctx;
}

int janas_expert_cache_warming(const struct janas_expert_cache *c)
{
    if (!c->has_warmer)
        return 0;
    uint64_t t = atomic_load(&((struct janas_expert_cache *)c)->warm_last_ns);
    return t != 0 && janas_ec_now() - (double)t * 1e-9 < WARM_RECENT;
}

void janas_expert_cache_warm_progress(const struct janas_expert_cache *c,
                                      uint64_t *done, uint64_t *total)
{
    /* over, the total is what it did: it stops short when the caller's
       own requests fill the cache first, since the experts they brought in
       are not its to count, and a front end showing done of total would
       show a filling that never ends */
    uint64_t d = atomic_load(&c->warm_done);
    if (done)
        *done = d;
    if (total)
        *total = atomic_load(&c->warm_over) ? d : atomic_load(&c->warm_total);
}

int janas_expert_cache_warm(struct janas_expert_cache *c,
                            const uint32_t *counts)
{
    size_t n_keys = (size_t)c->n_layer * c->j->h.n_expert;
    uint32_t *order = malloc(n_keys * sizeof(uint32_t));
    if (!order)
        return -1;
    size_t n = 0;
    for (size_t k = 0; k < n_keys; k++)
        if (counts[k])
            order[n++] = (uint32_t)k;
    sort_by_count(order, n, counts);
    /* each class its most used, as many as its slots, loaded the least
       used first: the most used end up the most recently used */
    for (size_t i = 0; i < n / 2; i++) {
        uint32_t t = order[i];
        order[i] = order[n - 1 - i];
        order[n - 1 - i] = t;
    }
    size_t kept = within_classes(c, order, n);
    int rc = 0;
    for (size_t i = kept; i-- > 0 && rc == 0;) {
        uint32_t layer = order[i] / c->j->h.n_expert;
        uint32_t e = order[i] % c->j->h.n_expert;
        c->request++; /* every insertion is its own request */
        if (c->where[order[i]] == NONE)
            janas_ec_load(c, layer, e);
        if (c->n_jobs == c->n_slots || c->n_jobs >= 64)
            rc = janas_ec_run_jobs(c);
    }
    if (rc == 0)
        rc = janas_ec_run_jobs(c);
    /* a read failed: which slots it filled is not known here, so none is
       kept (each read again when asked) rather than any with old or
       partial weights */
    for (size_t s = 0; rc != 0 && s < c->n_slots; s++)
        janas_ec_drop_slot(c, (int32_t)s);
    free(order);
    janas_expert_cache_reset_stats(c);
    return rc;
}
