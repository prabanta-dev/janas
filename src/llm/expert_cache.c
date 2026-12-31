/* SPDX-License-Identifier: GPL-3.0-or-later
   Copyright (C) 2026 Maurizio Cammalleri */
/*
 * expert_cache.c - RAM cache of routed experts over a JNS file (see
 * expert_cache.h).
 */
#define _GNU_SOURCE
#include "expert_cache.h"

#include "expert_cache_impl.h"

#include "common/aligned.h"
#include "common/reopen.h"
#include "common/uring.h"
#include "jns_gguf.h"

#include <errno.h>
#include <fcntl.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <time.h>
#include <unistd.h>

#define NONE JANAS_EC_NONE
#define PF_MAX JANAS_EC_PF_MAX
/* reads in flight at most: a request asks for 256 experts at most */
#define URING_QUEUE 256
/* and at most this many in one batch for the ring to be the better way */
#define URING_BATCH 4
/* and again from this many times the threads of the I/O pool on */
#define URING_DEEP_TIMES 4

double janas_ec_now(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}

static double now(void)
{
    return janas_ec_now();
}

static int slot_class(const struct janas_expert_cache *c, int32_t s)
{
    return c->slot_cls ? c->slot_cls[s] : 0;
}

/* Where slot s starts in the arena: its class's region, then its place. */
static uint8_t *slot_addr(const struct janas_expert_cache *c, int32_t s)
{
    const struct janas_ec_slots *k = &c->cls[slot_class(c, s)];
    return c->arena + k->off + (size_t)(s - k->first) * k->size;
}

uint8_t *janas_ec_slot_addr(const struct janas_expert_cache *c, int32_t s)
{
    return slot_addr(c, s);
}

/* The bytes of expert e of the layer a read takes: its own (jns.h). */
static uint64_t expert_bytes(const struct janas_expert_cache *c, uint32_t layer,
                             uint32_t e)
{
    return janas_jns_expert_bytes(c->j, layer, e, c->level);
}

static void unlink_slot(struct janas_expert_cache *c, int32_t s)
{
    struct janas_ec_slots *k = &c->cls[slot_class(c, s)];
    if (c->prev[s] != NONE)
        c->next[c->prev[s]] = c->next[s];
    else
        k->head = c->next[s];
    if (c->next[s] != NONE)
        c->prev[c->next[s]] = c->prev[s];
    else
        k->tail = c->prev[s];
}

/* The slot's place in its layer's list of its class (a slot that holds an
   expert). */
static size_t slot_list(const struct janas_expert_cache *c, int32_t s)
{
    return (size_t)slot_class(c, s) * (c->n_layer + 1) +
           (size_t)(c->key[s] / c->j->h.n_expert);
}

static void layer_unlink(struct janas_expert_cache *c, int32_t s)
{
    size_t l = slot_list(c, s);
    if (c->lprev[s] != NONE)
        c->lnext[c->lprev[s]] = c->lnext[s];
    else
        c->lhead[l] = c->lnext[s];
    if (c->lnext[s] != NONE)
        c->lprev[c->lnext[s]] = c->lprev[s];
    else
        c->ltail[l] = c->lprev[s];
}

static void layer_push_front(struct janas_expert_cache *c, int32_t s)
{
    size_t l = slot_list(c, s);
    c->lprev[s] = NONE;
    c->lnext[s] = c->lhead[l];
    if (c->lhead[l] != NONE)
        c->lprev[c->lhead[l]] = s;
    c->lhead[l] = s;
    if (c->ltail[l] == NONE)
        c->ltail[l] = s;
}

static void push_front(struct janas_expert_cache *c, int32_t s)
{
    struct janas_ec_slots *k = &c->cls[slot_class(c, s)];
    c->prev[s] = NONE;
    c->next[s] = k->head;
    if (k->head != NONE)
        c->prev[k->head] = s;
    k->head = s;
    if (k->tail == NONE)
        k->tail = s;
}

/* Last in line: the next to go (a read ahead not yet asked for). */
static void push_back(struct janas_expert_cache *c, int32_t s)
{
    struct janas_ec_slots *k = &c->cls[slot_class(c, s)];
    c->next[s] = NONE;
    c->prev[s] = k->tail;
    if (k->tail != NONE)
        c->next[k->tail] = s;
    k->tail = s;
    if (k->head == NONE)
        k->head = s;
}

static void layer_push_back(struct janas_expert_cache *c, int32_t s)
{
    size_t l = slot_list(c, s);
    c->lnext[s] = NONE;
    c->lprev[s] = c->ltail[l];
    if (c->ltail[l] != NONE)
        c->lnext[c->ltail[l]] = s;
    c->ltail[l] = s;
    if (c->lhead[l] == NONE)
        c->lhead[l] = s;
}

static void touch(struct janas_expert_cache *c, int32_t s)
{
    if (c->cls[slot_class(c, s)].head != s) {
        unlink_slot(c, s);
        push_front(c, s);
    }
    if (c->key[s] != NONE && c->lhead[slot_list(c, s)] != s) {
        layer_unlink(c, s);
        layer_push_front(c, s);
    }
    c->stamp[s] = c->request;
}

/*
 * The slot of class k to reuse, never one of the current request: the
 * least recently used, or - the class full and the last pass asking for
 * more of its experts than it has slots - the one wanted again latest
 * (see lhead). A key goes to its class alone: a class never takes another
 * class's slot.
 */
static int32_t victim(struct janas_expert_cache *c, int k)
{
    const struct janas_ec_slots *cl = &c->cls[k];
    if (cl->filled == (size_t)cl->n && cl->last_pass_asked > (uint64_t)cl->n) {
        uint32_t nl = c->n_layer;
        const int32_t *lt = c->ltail + (size_t)k * (nl + 1);
        for (uint32_t d = 0; d < nl; d++) {
            uint32_t l = (c->cur_layer + nl - d) % nl;
            for (int32_t s = lt[l]; s != NONE; s = c->lprev[s])
                if (c->stamp[s] != c->request && !c->pf_flag[s])
                    return s;
        }
    }
    for (int32_t s = cl->tail; s != NONE; s = c->prev[s])
        if (c->stamp[s] != c->request && !c->pf_flag[s])
            return s;
    return NONE;
}

/* Slot s given to key k: the expert it held, if any, is no longer there. */
static void take_slot(struct janas_expert_cache *c, int32_t s, int64_t k)
{
    if (c->key[s] != NONE) {
        c->where[c->key[s]] = NONE;
        layer_unlink(c, s);
    } else {
        c->filled++;
        c->cls[slot_class(c, s)].filled++;
    }
    atomic_fetch_add(&c->loads, 1);
    c->key[s] = k;
    c->where[k] = s;
    c->made[s] = 0; /* as read: not made over yet */
}

/* Slot s emptied (its read failed, or never started). */
void janas_ec_drop_slot(struct janas_expert_cache *c, int32_t s)
{
    if (s == NONE || c->key[s] == NONE)
        return;
    c->where[c->key[s]] = NONE;
    layer_unlink(c, s);
    c->key[s] = NONE;
    c->filled--;
    c->cls[slot_class(c, s)].filled--;
}

/* A GGUF's part opened for its experts' pages: O_DIRECT where asked and
   the filesystem takes it, else buffered */
static int gg_open(const char *path, int direct)
{
    if (!path)
        return -1;
#ifdef O_DIRECT
    int fd = direct ? open(path, O_RDONLY | O_CLOEXEC | O_DIRECT) : -1;
#else
    int fd = -1;
    (void)direct;
#endif
    return fd >= 0 ? fd : open(path, O_RDONLY | O_CLOEXEC);
}

static void io_worker(void *arg, int tid, int n_threads)
{
    (void)tid;
    (void)n_threads;
    struct janas_expert_cache *c = arg;
    for (;;) {
        size_t i = atomic_fetch_add(&c->next_job, 1);
        if (i >= c->n_jobs)
            return;
        const struct janas_ec_read *r = &c->jobs[i];
        if (r->virt) { /* a slot the GGUF's plan makes */
            if (janas_gg_read(c->j->gg, r->offset, r->dst, r->bytes) != 0) {
                atomic_store(&c->io_error, 1);
                return;
            }
            continue;
        }
        uint64_t done = 0;
        while (done < r->bytes) {
            ssize_t n = pread(r->fd, r->dst + done, r->bytes - done,
                              (off_t)(r->offset + done));
            if (n < 0 && errno == EINTR)
                continue;
            if (n <= 0) {
                atomic_store(&c->io_error, 1);
                return;
            }
            done += (uint64_t)n;
        }
    }
}

/*
 * Hands the queued reads to the kernel and returns at once: they run while
 * the caller computes on the experts it already has. The ring belongs to
 * whoever holds api_lock, so a request and the background filling never
 * touch it together.
 */
static int submit_jobs(struct janas_expert_cache *c)
{
    if (c->n_jobs == 0)
        return 0;
    c->io_t0 = now();
    int rc = 0;
    for (size_t i = 0; i < c->n_jobs && rc == 0; i++) {
        if (janas_uring_read(c->ring, c->jobs[i].fd, c->jobs[i].dst,
                             c->jobs[i].bytes, c->jobs[i].offset) != 0) {
            /* more reads at once than the ring holds: take these first */
            if (janas_uring_submit(c->ring) != 0 ||
                janas_uring_wait(c->ring) != 0 ||
                janas_uring_read(c->ring, c->jobs[i].fd, c->jobs[i].dst,
                                 c->jobs[i].bytes, c->jobs[i].offset) != 0) {
                rc = -1;
                break;
            }
        }
        c->st.bytes_read += c->jobs[i].bytes;
    }
    c->n_jobs = 0, c->n_virt = 0;
    return rc == 0 ? janas_uring_submit(c->ring) : rc;
}

/* Collects the reads in flight. */
static int collect_jobs(struct janas_expert_cache *c)
{
    if (janas_uring_inflight(c->ring) == 0)
        return 0;
    int rc = janas_uring_wait(c->ring);
    c->st.io_seconds += now() - c->io_t0;
    return rc;
}

/* Reads the queued jobs on the I/O pool; the calling thread takes part. */
static int pool_read_jobs(struct janas_expert_cache *c)
{
    if (c->n_jobs == 0)
        return 0;
    double t0 = now();
    atomic_store(&c->next_job, 0);
    atomic_store(&c->io_error, 0);
    janas_pool_run(c->io, io_worker, c);
    c->st.io_seconds += now() - t0;
    for (size_t i = 0; i < c->n_jobs; i++)
        c->st.bytes_read += c->jobs[i].bytes;
    c->n_jobs = 0, c->n_virt = 0;
    return atomic_load(&c->io_error) ? -1 : 0;
}

/*
 * Which of the two ways reads this batch. The ring costs nothing to start -
 * the caller queues the reads itself - but the kernel makes its workers one
 * at a time, as each of them blocks, so a short queue is read almost one
 * read at a time. The pool is the other way round: its threads are already
 * there, and reaching them is a wake-up, which measured 271 us. So the ring
 * for a short batch, which is a reply written one token at a time and where
 * that wake-up is the whole cost; the pool for what is in between; and past
 * a queue deep enough that the kernel has made its workers, the ring again,
 * because by then they outnumber the pool's and are free to run anywhere.
 */
static int by_ring(const struct janas_expert_cache *c)
{
    if (!c->ring || c->n_virt) /* slots made by the GGUF's plan: the pool */
        return 0;
    return c->n_jobs <= c->ring_batch ||
           (c->ring_deep && c->n_jobs >= c->ring_deep);
}

/* Starts the reads without waiting for them (see janas_expert_cache_begin). */
static int start_jobs(struct janas_expert_cache *c)
{
    c->via_ring = 0;
    if (c->n_jobs == 0)
        return 0;
    if (by_ring(c)) {
        c->via_ring = 1;
        return submit_jobs(c);
    }
    pthread_mutex_lock(&c->lock);
    c->pending = 1;
    pthread_cond_broadcast(&c->cond);
    pthread_mutex_unlock(&c->lock);
    return 0;
}

/* Waits for what start_jobs began. */
static int wait_jobs(struct janas_expert_cache *c)
{
    if (c->via_ring)
        return collect_jobs(c);
    pthread_mutex_lock(&c->lock);
    while (c->pending)
        pthread_cond_wait(&c->cond, &c->lock);
    int rc = c->batch_rc;
    c->batch_rc = 0;
    pthread_mutex_unlock(&c->lock);
    return rc;
}

int janas_ec_read_jobs(struct janas_expert_cache *c)
{
    if (c->n_jobs == 0)
        return 0;
    if (by_ring(c)) {
        int rc = submit_jobs(c);
        return rc == 0 ? collect_jobs(c) : rc;
    }
    return pool_read_jobs(c);
}

static void *coordinator_main(void *arg)
{
    struct janas_expert_cache *c = arg;
    pthread_mutex_lock(&c->lock);
    for (;;) {
        while (!c->pending && !c->stop)
            pthread_cond_wait(&c->cond, &c->lock);
        if (c->stop)
            break;
        pthread_mutex_unlock(&c->lock);
        int rc = pool_read_jobs(c);
        pthread_mutex_lock(&c->lock);
        c->batch_rc = rc;
        c->pending = 0;
        pthread_cond_broadcast(&c->cond);
    }
    pthread_mutex_unlock(&c->lock);
    return NULL;
}

/* Synchronous reads, from the caller: warm-up and janas_expert_cache_fetch. */
int janas_ec_run_jobs(struct janas_expert_cache *c)
{
    double t0 = now();
    int rc = janas_ec_read_jobs(c);
    c->st.wait_seconds += now() - t0;
    return rc;
}

void janas_expert_cache_fold(struct janas_expert_cache *c, uint32_t layers)
{
    c->fold = layers;
}

/* the layer whose slots a looped model's layer reads */
static uint32_t folded(const struct janas_expert_cache *c, uint32_t layer)
{
    return c->fold ? layer % c->fold : layer;
}

int32_t janas_ec_load(struct janas_expert_cache *c, uint32_t layer, uint32_t e)
{
    int64_t k = (int64_t)layer * c->j->h.n_expert + e;
    int32_t s = victim(c, janas_ec_key_class(c, k));
    if (s == NONE)
        return NONE;
    take_slot(c, s, k);
    layer_push_front(c, s);
    touch(c, s);
    uint64_t bytes = expert_bytes(c, layer, e);
    if (c->j->gg) {
        /* a GGUF's: its matrices' pages straight into the slot where its
           plan lays them out so, else the slot made through it */
        struct janas_gg_rd rd[3];
        int n = janas_gg_slot_reads(c->j->gg, layer, e, bytes, rd);
        for (int i = 0; i < n; i++)
            c->jobs[c->n_jobs++] =
                (struct janas_ec_read){.offset = rd[i].off,
                                       .bytes = rd[i].len,
                                       .dst = slot_addr(c, s) + rd[i].at,
                                       .fd = c->gfd[rd[i].part]};
        if (n == 0) {
            c->jobs[c->n_jobs++] = (struct janas_ec_read){
                .offset = janas_jns_expert_offset(c->j, layer, e),
                .bytes = bytes,
                .dst = slot_addr(c, s),
                .virt = 1};
            c->n_virt++;
        }
        return s;
    }
    c->jobs[c->n_jobs++] = (struct janas_ec_read){
        .offset = janas_jns_expert_offset(c->j, layer, e),
        .bytes = bytes,
        .dst = slot_addr(c, s),
        .fd = c->fd};
    return s;
}

static void clamp_layers(const struct janas_jns *j, uint32_t *n_layer,
                         uint32_t *n_main)
{
    if (*n_layer == 0 || *n_layer > j->h.n_layer)
        *n_layer = j->h.n_layer;
    if (*n_main == 0 || *n_main > *n_layer)
        *n_main = *n_layer;
}

uint64_t janas_expert_cache_room(const struct janas_jns *j, uint32_t n_layer,
                                 uint32_t n_main, int level)
{
    struct janas_ec_layout o;
    char err[64];
    clamp_layers(j, &n_layer, &n_main);
    if (janas_ec_layout(j, n_layer, n_main, level, UINT64_MAX, &o, err,
                        sizeof(err)) != 0)
        return 0;
    uint64_t b = janas_ec_part_bytes(&o.main) + janas_ec_part_bytes(&o.wide);
    janas_ec_layout_free(&o);
    return b;
}

/* The bytes of a part's slots. */
static uint64_t part_bytes(const struct janas_expert_cache *c)
{
    const struct janas_ec_slots *k = &c->cls[c->n_cls - 1];
    return k->off + (uint64_t)k->n * k->size;
}

/* The bytes of every slot, the MTP block's after the model's. */
static uint64_t arena_used(const struct janas_expert_cache *c)
{
    uint64_t b = part_bytes(c);
    if (c->wide)
        b += part_bytes(c->wide);
    return b;
}

/*
 * A cache of n_slots slots for the experts of layers first to n_layer - 1,
 * in arena (someone else's, not freed here), or in an arena of its own of
 * used bytes and the guard.
 */
static struct janas_expert_cache *part_create(const struct janas_jns *j,
                                              struct janas_ec_part *pl,
                                              int level, struct janas_pool *io,
                                              uint8_t *arena, uint64_t used,
                                              char *err, size_t err_len)
{
    uint32_t n_layer = pl->n_layer;
    size_t n_keys = (size_t)n_layer * j->h.n_expert;
    size_t n_slots = janas_ec_part_slots(pl);
    struct janas_expert_cache *c = calloc(1, sizeof(*c));
    if (!c)
        return NULL;
    c->j = j;
    c->level = level;
    c->first = pl->first;
    c->n_layer = n_layer;
    c->io = io;
    c->n_slots = n_slots;
    /* the classes one after the other, the smallest first: so a slot and
       the largest class's bytes from it are always inside the arena (a
       card's tier copies that many from any slot, gpu_token_moe.c) */
    c->n_cls = pl->n_cls;
    uint64_t off = 0;
    int32_t at = 0;
    for (int k = 0; k < pl->n_cls; k++) {
        const struct janas_ec_class *q = &pl->cls[k];
        c->cls[k] = (struct janas_ec_slots){.size = q->size,
                                            .off = off,
                                            .first = at,
                                            .n = (int32_t)q->n,
                                            .head = NONE,
                                            .tail = NONE,
                                            .keys = q->keys,
                                            .layer_max = q->layer_max};
        off += (uint64_t)q->n * q->size;
        at += (int32_t)q->n;
    }
    c->slot_bytes = c->cls[c->n_cls - 1].size;
    if (!c->slot_bytes)
        c->slot_bytes = 1;    /* a file whose every slot is empty */
    c->key_cls = pl->key_cls; /* the cache's from now on */
    pl->key_cls = NULL;

    /* O_DIRECT; JANAS_EXPERT_IO=buffered reads through the page cache
   instead (issue #73's suggestion: the system's free memory a second
   cache). On the development laptop (ext4, NVMe; DeepSeek-V4-Flash, 64
   tokens, cold, 19 Nov 2026) a token took 958 ms buffered against
   484-507 direct with the same 9000 MiB cache and the same 59.7% of
   experts from it - the reads themselves twice as slow - and 763-841
   ms buffered with a 2000 MiB cache, the page cache having the rest. A
   probe, kept for filesystems where O_DIRECT is another thing (ZFS) */
    const char *eio = getenv("JANAS_EXPERT_IO");
    int direct = !(eio && !strcmp(eio, "buffered"));
    if (j->gg) {
        /* a GGUF's parts, each opened again for its experts' pages */
        c->n_gfd = janas_gg_parts(j->gg);
        for (int i = 0; i < c->n_gfd; i++)
            c->gfd[i] = gg_open(janas_gg_part_path(j->gg, i), direct);
        c->fd = c->n_gfd ? gg_open(janas_gg_part_path(j->gg, 0), direct) : -1;
        for (int i = 0; i < c->n_gfd; i++)
            if (c->gfd[i] < 0) {
                close(c->fd);
                c->fd = -1;
            }
    } else {
        c->fd = janas_reopen_read(j->fd, direct);
        /* a file system that refuses O_DIRECT (tmpfs, some FUSE mounts):
           read through the page cache, as the GGUF path does, said once -
           it failed with an unrelated "cannot allocate slots" (review of
           15 Dec 2026, B6) */
        if (c->fd < 0 && direct) {
            c->fd = janas_reopen_read(j->fd, 0);
            if (c->fd >= 0)
                fprintf(stderr, "janas: the model's file system refuses "
                                "direct reads: experts read through the "
                                "page cache\n");
        }
    }
    /* on 2 MB boundaries, for a GPU that imports it (model_load.c
       janas_m_huge_pages) */
    size_t arena_bytes = (used + JANAS_ARENA_GUARD + JANAS_HUGE_PAGE - 1) /
                         JANAS_HUGE_PAGE * JANAS_HUGE_PAGE;
    c->arena_foreign = arena != NULL;
    c->arena =
        arena ? arena : janas_aligned_alloc(JANAS_HUGE_PAGE, arena_bytes);
    c->where = malloc(n_keys * sizeof(int32_t));
    c->key = malloc(n_slots * sizeof(int64_t));
    c->prev = malloc(n_slots * sizeof(int32_t));
    c->next = malloc(n_slots * sizeof(int32_t));
    c->stamp = calloc(n_slots, sizeof(uint64_t));
    /* a GGUF's expert in up to three reads */
    c->jobs = malloc(3 * n_slots * sizeof(struct janas_ec_read));
    c->req_new = malloc(256 * sizeof(*c->req_new)); /* a request's most */
    /* the MTP file's block may come as a layer after the model's: one list
       more than there are layers costs nothing */
    c->lprev = malloc(n_slots * sizeof(int32_t));
    c->lnext = malloc(n_slots * sizeof(int32_t));
    size_t n_lists = (size_t)c->n_cls * ((size_t)n_layer + 1);
    c->lhead = malloc(n_lists * sizeof(int32_t));
    c->ltail = malloc(n_lists * sizeof(int32_t));
    c->pf_flag = calloc(n_slots, 1);
    c->made = calloc(n_slots ? n_slots : 1, 1);
    if (c->n_cls > 1 && (c->slot_cls = malloc(n_slots ? n_slots : 1)))
        for (int k = 0; k < c->n_cls; k++)
            memset(c->slot_cls + c->cls[k].first, k, (size_t)c->cls[k].n);
    /* before any way out: janas_expert_cache_destroy destroys them */
    pthread_mutex_init(&c->api_lock, NULL);
    pthread_mutex_init(&c->lock, NULL);
    pthread_cond_init(&c->cond, NULL);
    if (c->fd < 0 || !c->arena || !c->where || !c->key || !c->prev ||
        !c->next || !c->stamp || !c->jobs || !c->req_new || !c->lprev ||
        !c->lnext || !c->lhead || !c->ltail || !c->pf_flag || !c->made ||
        (c->n_cls > 1 && !c->slot_cls)) {
        snprintf(err, err_len, "cannot allocate %zu slots of %llu bytes",
                 n_slots, (unsigned long long)c->slot_bytes);
        janas_expert_cache_destroy(c);
        return NULL;
    }
    /*
     * No MADV_HUGEPAGE: with the kernel's transparent huge pages on
     * "always" and their defrag on "madvise" (as on the development
     * laptop), a region so marked makes every first write to a page try a
     * synchronous compaction of memory, which on a machine with fragmented
     * memory fails and only costs. Measured on 30 Sep 2026 (Qwen3-Next-80B, a
     * fresh 20 GiB cache): ~1,800-8,800 failed compactions a reply, decode
     * 17.5 -> 19.7 tokens/s without it, prefill 51 -> 55, and no loss once
     * the cache is warm (23.0-23.6 against 23.1-23.3) - the kernel still
     * gives huge pages where they are free. JANAS_ARENA_HUGE=1 asks for
     * them again.
     */
    if (!arena && getenv("JANAS_ARENA_HUGE") &&
        atoi(getenv("JANAS_ARENA_HUGE")) > 0)
        madvise(c->arena, arena_bytes, MADV_HUGEPAGE);
    /*
     * Asynchronous reads, where the kernel has io_uring: for the batches it
     * is good at (see by_ring), begin() queues them itself, a system call,
     * instead of waking the coordinator - which on 20 Sep 2026 measured 271
     * us a time, 2.43 ms a token, because a thread woken by a busy one lands
     * on its CPU and takes its turn. JANAS_URING=0 keeps the old way whole,
     * and the two thresholds move with JANAS_URING_BATCH and _DEEP.
     */
    const char *ur = getenv("JANAS_URING");
    if (!ur || atoi(ur) != 0)
        c->ring = janas_uring_create(URING_QUEUE);
    if (c->ring) {
        c->pf_ring[0] = janas_uring_create(PF_MAX);
        c->pf_ring[1] = c->pf_ring[0] ? janas_uring_create(PF_MAX) : NULL;
        if (!c->pf_ring[1]) {
            janas_uring_destroy(c->pf_ring[0]);
            c->pf_ring[0] = NULL;
        }
    }
    c->ring_batch = URING_BATCH;
    /* deep enough that the kernel has made more readers than the pool has
       threads: measured on 21 Sep 2026 at 32 reads, with eight of them */
    c->ring_deep = URING_DEEP_TIMES * (size_t)janas_pool_size(io);
    const char *ub = getenv("JANAS_URING_BATCH");
    if (ub)
        c->ring_batch = (size_t)atoi(ub);
    const char *ud = getenv("JANAS_URING_DEEP");
    if (ud)
        c->ring_deep = (size_t)atoi(ud);
    /* the coordinator stays: it reads the batches the ring is bad at, and it
       is the whole of the reading where there is no io_uring at all */
    if (pthread_create(&c->coordinator, NULL, coordinator_main, c) != 0) {
        snprintf(err, err_len, "cannot start the I/O coordinator");
        janas_expert_cache_destroy(c);
        return NULL;
    }
    c->has_coordinator = 1;
    for (size_t k = 0; k < n_keys; k++)
        c->where[k] = NONE;
    for (size_t l = 0; l < n_lists; l++)
        c->lhead[l] = c->ltail[l] = NONE;
    for (size_t s = 0; s < n_slots; s++) {
        c->key[s] = NONE;
        push_front(c, (int32_t)s);
    }
    c->request = 1; /* stamps start at 0: no slot is in use */
    return c;
}

struct janas_expert_cache *
janas_expert_cache_create_split(const struct janas_jns *j, uint32_t n_layer,
                                uint32_t n_main, uint64_t budget_bytes,
                                int level, struct janas_pool *io, char *err,
                                size_t err_len)
{
    if (level < 1 || level > 3) {
        snprintf(err, err_len, "expert level %d out of range", level);
        return NULL;
    }
    struct janas_ec_layout o;
    clamp_layers(j, &n_layer, &n_main);
    if (janas_ec_layout(j, n_layer, n_main, level, budget_bytes, &o, err,
                        err_len) != 0)
        return NULL;
    uint64_t at = janas_ec_part_bytes(&o.main);
    struct janas_expert_cache *c = NULL;
    if (!o.wide.n_cls) {
        c = part_create(j, &o.main, level, io, NULL, at, err, err_len);
    } else {
        /* the block's slots right after the model's, in the same arena:
           each a whole number of the model's largest */
        c = part_create(j, &o.main, level, io, NULL,
                        at + janas_ec_part_bytes(&o.wide), err, err_len);
        if (c) {
            c->wide = part_create(j, &o.wide, level, io, c->arena + at, 0, err,
                                  err_len);
            if (!c->wide) {
                janas_expert_cache_destroy(c);
                c = NULL;
            }
        }
    }
    janas_ec_layout_free(&o);
    if (c && c->n_cls > 1 && getenv("JANAS_CACHE_VERBOSE"))
        for (int k = 0; k < c->n_cls; k++)
            fprintf(stderr,
                    "expert cache: class %d, %zu of %zu experts in slots of "
                    "%llu bytes (%.2f GB)\n",
                    k, (size_t)c->cls[k].n, c->cls[k].keys,
                    (unsigned long long)c->cls[k].size,
                    (double)c->cls[k].n * (double)c->cls[k].size / 1e9);
    return c;
}

struct janas_expert_cache *janas_expert_cache_create(const struct janas_jns *j,
                                                     uint64_t budget_bytes,
                                                     int level,
                                                     struct janas_pool *io,
                                                     char *err, size_t err_len)
{
    return janas_expert_cache_create_split(j, 0, 0, budget_bytes, level, io,
                                           err, err_len);
}

void janas_expert_cache_destroy(struct janas_expert_cache *c)
{
    if (!c)
        return;
    janas_expert_cache_destroy(c->wide); /* in this arena: before it goes */
    if (c->has_warmer) { /* it holds the lock only for one batch */
        pthread_mutex_lock(&c->api_lock);
        c->warm_stop = 1;
        pthread_mutex_unlock(&c->api_lock);
        pthread_join(c->warmer, NULL);
        c->has_warmer = 0;
    }
    free(c->warm_counts);
    free(c->warm_order);
    for (int p = 0; p < 2; p++) {
        if (c->pf_ring[p] && c->pf_inflight[p]) /* no read may land after */
            janas_uring_wait(c->pf_ring[p]);
        janas_uring_destroy(c->pf_ring[p]);
    }
    free(c->pf_flag);
    free(c->made);
    if (c->has_coordinator) {
        pthread_mutex_lock(&c->lock);
        while (c->pending)
            pthread_cond_wait(&c->cond, &c->lock);
        c->stop = 1;
        pthread_cond_broadcast(&c->cond);
        pthread_mutex_unlock(&c->lock);
        pthread_join(c->coordinator, NULL);
    }
    pthread_mutex_destroy(&c->lock);
    pthread_cond_destroy(&c->cond);
    janas_uring_destroy(c->ring);
    pthread_mutex_destroy(&c->api_lock);
    if (c->fd >= 0)
        close(c->fd);
    for (int i = 0; i < c->n_gfd; i++)
        if (c->gfd[i] >= 0)
            close(c->gfd[i]);
    if (!c->arena_foreign)
        janas_aligned_free(c->arena);
    free(c->where);
    free(c->key);
    free(c->prev);
    free(c->lprev);
    free(c->lnext);
    free(c->lhead);
    free(c->ltail);
    free(c->next);
    free(c->stamp);
    free(c->jobs);
    free(c->req_new);
    free(c->key_cls);
    free(c->slot_cls);
    free(c);
}

uint64_t janas_expert_cache_slot_bytes(const struct janas_expert_cache *c)
{
    return c->slot_bytes;
}

size_t janas_expert_cache_slots(const struct janas_expert_cache *c)
{
    return c->n_slots;
}

int janas_expert_cache_classes(const struct janas_expert_cache *c)
{
    return c->n_cls;
}

int janas_expert_cache_class(const struct janas_expert_cache *c, int k,
                             uint64_t *size, size_t *slots, size_t *experts)
{
    if (k < 0 || k >= c->n_cls)
        return -1;
    if (size)
        *size = c->cls[k].size;
    if (slots)
        *slots = (size_t)c->cls[k].n;
    if (experts)
        *experts = c->cls[k].keys;
    return 0;
}

/* The most one request may ask of a part: the slots of a class that has
   fewer than the experts of it one layer may ask (SIZE_MAX: none such). */
static size_t part_request_max(const struct janas_expert_cache *c)
{
    size_t m = SIZE_MAX;
    for (int k = 0; k < c->n_cls; k++)
        if ((size_t)c->cls[k].n < c->cls[k].layer_max &&
            (size_t)c->cls[k].n < m)
            m = (size_t)c->cls[k].n;
    return m;
}

size_t janas_expert_cache_request_max(const struct janas_expert_cache *c)
{
    size_t m = part_request_max(c);
    if (c->wide && part_request_max(c->wide) < m)
        m = part_request_max(c->wide);
    return m < c->n_slots ? m : c->n_slots;
}

/* The last start of a slot of the part past at and at most end (the part's
   own offsets), or 0 if none. */
static uint64_t part_cut(const struct janas_expert_cache *c, uint64_t at,
                         uint64_t end)
{
    uint64_t best = 0;
    for (int k = 0; k < c->n_cls; k++) {
        const struct janas_ec_slots *q = &c->cls[k];
        uint64_t top = q->off + (uint64_t)q->n * q->size;
        if (!q->n || end < q->off || at >= top)
            continue;
        /* this class's last slot start at most end, or its end */
        uint64_t s =
            end >= top ? top : q->off + (end - q->off) / q->size * q->size;
        if (s > at && s > best)
            best = s;
    }
    return best;
}

uint64_t janas_expert_cache_cut(const struct janas_expert_cache *c, uint64_t at,
                                uint64_t end)
{
    uint64_t main = part_bytes(c), best = part_cut(c, at, end);
    if (c->wide && end > main) {
        uint64_t w = part_cut(c->wide, at > main ? at - main : 0, end - main);
        if (w && main + w > at)
            best = main + w;
    }
    if (main > at && main <= end && main > best)
        best = main;
    return best ? best : end;
}

/* Something is being read into the part, or about to be (under
   api_lock). */
static int part_busy(struct janas_expert_cache *c)
{
    int busy = c->outstanding || c->pf_n[0] || c->pf_n[1] ||
               (c->has_warmer && !atomic_load(&c->warm_over));
    pthread_mutex_lock(&c->lock);
    busy |= c->pending;
    pthread_mutex_unlock(&c->lock);
    return busy;
}

/* The part holds every expert of its layers, and nothing is being read. */
static int part_complete(struct janas_expert_cache *c, uint64_t *loads)
{
    size_t total = (size_t)(c->n_layer - c->first) * c->j->h.n_expert;
    /* between begin and finish the caller holds api_lock: asked there, the
       answer is no rather than waiting on itself (outstanding is the
       caller's own) */
    if (!janas_ec_holds_all(c) || c->outstanding)
        return 0;
    pthread_mutex_lock(&c->api_lock);
    int busy = part_busy(c);
    int full = c->filled >= total;
    *loads = atomic_load(&c->loads);
    pthread_mutex_unlock(&c->api_lock);
    return !busy && full;
}

const uint8_t *janas_expert_cache_resident(struct janas_expert_cache *c,
                                           uint64_t *bytes, uint64_t *loads)
{
    uint64_t wide_loads = 0;
    if (c->asked_wide || !part_complete(c, loads) ||
        (c->wide && !part_complete(c->wide, &wide_loads)))
        return NULL;
    *loads += wide_loads;
    *bytes = arena_used(c) + JANAS_ARENA_GUARD;
    return c->arena;
}

const uint8_t *janas_expert_cache_arena(const struct janas_expert_cache *c,
                                        uint64_t *bytes)
{
    *bytes = arena_used(c) + JANAS_ARENA_GUARD;
    return c->arena;
}

int janas_expert_cache_rebase(struct janas_expert_cache *c, uint8_t *arena)
{
    struct janas_expert_cache *w = c->wide;
    pthread_mutex_lock(&c->api_lock);
    if (w)
        pthread_mutex_lock(&w->api_lock);
    int busy = c->asked_wide || part_busy(c) || (w && part_busy(w));
    /* the new memory takes no O_DIRECT reads (a GPU driver's mapping):
       the file opened again without it, for the loads that may still come
       (the MTP block's slots read through a descriptor of their own) */
    int fd = busy       ? -1
             : c->j->gg ? gg_open(janas_gg_part_path(c->j->gg, 0), 0)
                        : janas_reopen_read(c->j->fd, 0);
    /* a GGUF's parts, buffered too */
    int gfd[256];
    for (int i = 0; fd >= 0 && i < c->n_gfd; i++)
        if ((gfd[i] = gg_open(janas_gg_part_path(c->j->gg, i), 0)) < 0) {
            while (i-- > 0)
                close(gfd[i]);
            close(fd);
            fd = -1;
        }
    int wfd = fd >= 0 && w ? janas_reopen_read(c->j->fd, 0) : -1;
    if (fd < 0 || (w && wfd < 0)) {
        if (fd >= 0) { /* the GGUF's parts opened above too (B7) */
            for (int i = 0; i < c->n_gfd; i++)
                close(gfd[i]);
            close(fd);
        }
        if (w)
            pthread_mutex_unlock(&w->api_lock);
        pthread_mutex_unlock(&c->api_lock);
        return -1;
    }
    memcpy(arena, c->arena, arena_used(c));
    close(c->fd);
    c->fd = fd;
    for (int i = 0; i < c->n_gfd; i++) {
        close(c->gfd[i]);
        c->gfd[i] = gfd[i];
    }
    if (!c->arena_foreign)
        janas_aligned_free(c->arena);
    c->arena = arena;
    c->arena_foreign = 1;
    if (w) {
        close(w->fd);
        w->fd = wfd;
        w->arena = arena + part_bytes(c);
        pthread_mutex_unlock(&w->api_lock);
    }
    pthread_mutex_unlock(&c->api_lock);
    return 0;
}

uint64_t janas_expert_cache_loads(const struct janas_expert_cache *c)
{
    uint64_t n = atomic_load(&((struct janas_expert_cache *)c)->loads);
    return c->wide ? n + janas_expert_cache_loads(c->wide) : n;
}

int janas_expert_cache_holds_all(const struct janas_expert_cache *c,
                                 uint64_t *held, uint64_t *all)
{
    /* the slots it has, and those of every expert, of each class */
    uint64_t h = 0, a = 0;
    for (int k = 0; k < c->n_cls; k++) {
        h += (uint64_t)c->cls[k].n * c->cls[k].size;
        a += (uint64_t)c->cls[k].keys * c->cls[k].size;
    }
    int yes = janas_ec_holds_all(c);
    if (c->wide) {
        uint64_t wh, wa;
        yes &= janas_expert_cache_holds_all(c->wide, &wh, &wa);
        h += wh;
        a += wa;
    }
    if (held)
        *held = h;
    if (all)
        *all = a;
    return yes;
}

/* A set of reads ahead complete (under api_lock); on an I/O error their
   slots are emptied, so that nothing takes them for what they were to
   hold. */
static void pf_collect(struct janas_expert_cache *c, int p)
{
    if (!c->pf_inflight[p])
        return;
    double t0 = now();
    int rc = janas_uring_wait(c->pf_ring[p]);
    c->st.wait_seconds += now() - t0;
    c->pf_inflight[p] = 0;
    if (rc == 0)
        return;
    for (size_t i = 0; i < c->pf_n[p]; i++)
        janas_ec_drop_slot(c, c->pf_slot[p][i]);
}

/* A set settled: complete, and no longer kept (under api_lock). */
static void pf_settle(struct janas_expert_cache *c, int p)
{
    pf_collect(c, p);
    for (size_t i = 0; i < c->pf_n[p]; i++)
        c->pf_flag[c->pf_slot[p][i]] = 0;
    c->pf_n[p] = 0;
}

int janas_expert_cache_prefetch(struct janas_expert_cache *c, uint32_t layer,
                                const uint32_t *ids, size_t n, size_t max)
{
    layer = folded(c, layer);
    if (c->wide && layer >= c->n_layer)
        return janas_expert_cache_prefetch(c->wide, layer, ids, n, max);
    int p = (int)(layer & 1);
    if (!c->pf_ring[p] || layer >= c->n_layer || c->outstanding ||
        c->asked_wide)
        return 0;
    pthread_mutex_lock(&c->api_lock);
    pf_settle(c, p); /* a set left over (its layer never asked) */
    size_t base = (size_t)layer * c->j->h.n_expert, count = 0;
    uint64_t bytes = 0;
    if (max > c->n_slots / 8)
        max = c->n_slots / 8;
    /* and of each class an eighth of its slots at most */
    size_t room[JANAS_EC_MAX_CLASSES];
    for (int k = 0; k < c->n_cls; k++)
        room[k] = (size_t)c->cls[k].n / 8;
    for (size_t i = 0; i < n && count < max && count < PF_MAX; i++) {
        if (ids[i] >= c->j->h.n_expert || c->where[base + ids[i]] != NONE)
            continue;
        int64_t k = (int64_t)base + ids[i];
        int kc = janas_ec_key_class(c, k);
        if (!room[kc])
            continue;
        /* a GGUF's expert ahead only where its pages go straight in */
        struct janas_gg_rd rd[3];
        int nrd = c->j->gg
                      ? janas_gg_slot_reads(c->j->gg, layer, ids[i],
                                            expert_bytes(c, layer, ids[i]), rd)
                      : 0;
        if (c->j->gg && nrd == 0)
            continue;
        int32_t s = victim(c, kc);
        if (s == NONE)
            continue; /* its class has none to give; another may */
        take_slot(c, s, k);
        layer_push_back(c, s);
        unlink_slot(c, s);
        push_back(c, s);
        uint64_t b = expert_bytes(c, layer, ids[i]);
        int queued = 0, ok = 1;
        if (nrd == 0) {
            ok = janas_uring_read(
                     c->pf_ring[p], c->fd, slot_addr(c, s), b,
                     janas_jns_expert_offset(c->j, layer, ids[i])) == 0;
        } else {
            for (; ok && queued < nrd; queued++)
                ok = janas_uring_read(c->pf_ring[p], c->gfd[rd[queued].part],
                                      slot_addr(c, s) + rd[queued].at,
                                      rd[queued].len, rd[queued].off) == 0;
            /* a part of its reads queued: those in flight finished first,
               the slot then given up */
            if (!ok && queued > 1) {
                /* every read of the ring waited for here, those of the
                   slots already taken in this call too: an error among
                   them empties them all, never a slot later taken for
                   read (review of 15 Dec 2026, B4) */
                int bad = janas_uring_submit(c->pf_ring[p]) != 0;
                bad |= janas_uring_wait(c->pf_ring[p]) != 0;
                if (bad) {
                    for (size_t q = 0; q < c->pf_n[p]; q++) {
                        c->pf_flag[c->pf_slot[p][q]] = 0;
                        janas_ec_drop_slot(c, c->pf_slot[p][q]);
                    }
                    c->pf_n[p] = 0;
                    count = 0;
                    bytes = 0;
                }
            }
        }
        if (!ok) { /* the ring is full: this one stays unread */
            janas_ec_drop_slot(c, s);
            break;
        }
        c->pf_flag[s] = 1;
        c->pf_slot[p][c->pf_n[p]++] = s;
        room[kc]--;
        bytes += b;
        count++;
    }
    if (count) {
        c->pf_layer[p] = layer;
        c->pf_inflight[p] = 1;
        c->st.prefetch_reads += count;
        c->st.prefetch_bytes += bytes;
        if (janas_uring_submit(c->pf_ring[p]) != 0)
            pf_settle(c, p); /* waits and empties what did not start */
    }
    pthread_mutex_unlock(&c->api_lock);
    return (int)count;
}

int janas_expert_cache_can_prefetch(const struct janas_expert_cache *c)
{
    return c->pf_ring[0] != NULL;
}

/* begin, and with same set the request before's still: its slots are not
   taken for this one's (victim) */
static int begin_req(struct janas_expert_cache *c, uint32_t layer,
                     const uint32_t *ids, size_t n, const uint8_t **slots,
                     uint8_t *ready, int same)
{
    if (layer >= c->n_layer || n > c->n_slots || n > 256 || c->outstanding ||
        c->asked_wide)
        return -1;
    /* held until finish: the background filling waits for its turn */
    pthread_mutex_lock(&c->api_lock);
    c->n_req_new = 0;
    c->last_request = now();
    if (!same)
        c->request++;
    /* a layer before the last one asked: a new pass */
    if (layer < c->cur_layer)
        for (int k = 0; k < c->n_cls; k++) {
            c->cls[k].last_pass_asked = c->cls[k].pass_asked;
            c->cls[k].pass_asked = 0;
        }
    c->cur_layer = layer;
    /* what the pass asked of each class */
    size_t base = (size_t)layer * c->j->h.n_expert;
    if (c->n_cls == 1)
        c->cls[0].pass_asked += n;
    else
        for (size_t i = 0; i < n; i++)
            if (ids[i] < c->j->h.n_expert)
                c->cls[janas_ec_key_class(c, (int64_t)(base + ids[i]))]
                    .pass_asked++;
    /* reads ahead for this layer (or for one it went past): wait for them;
       counted as used where a request asks for them. This layer's set is
       kept until the layer is done: a prefill block asks for its experts
       64 at a time, and settling the set at the first request left the
       slots read for the later chunks free to go before those asked (6 Oct
       2026: 42% of the reads ahead used, the cache poorer for the decoding
       after). The set of a later layer stays as it is, still in flight. */
    int pf_here[2];
    for (int p = 0; p < 2; p++) {
        pf_here[p] = c->pf_n[p] && layer >= c->pf_layer[p];
        if (pf_here[p])
            pf_collect(c, p);
    }
    int32_t s[256];
    /* hits first, so that they are stamped before any victim is chosen */
    for (size_t i = 0; i < n; i++) {
        if (ids[i] >= c->j->h.n_expert) {
            pthread_mutex_unlock(&c->api_lock);
            return -1;
        }
        s[i] = c->where[base + ids[i]];
        ready[i] = s[i] != NONE;
        if (s[i] != NONE) {
            /* a read ahead for this very layer: counted once */
            if (c->pf_flag[s[i]] == 1 && pf_here[layer & 1] &&
                c->pf_layer[layer & 1] == layer) {
                c->st.prefetch_used++;
                c->pf_flag[s[i]] = 2;
            }
            touch(c, s[i]);
            c->st.hits++;
        }
    }
    /* settled too: a set more than one layer ahead, which is of the pass
       before (the last layer's, when this pass reads nothing ahead) */
    for (int p = 0; p < 2; p++)
        if (c->pf_n[p] &&
            (c->pf_layer[p] < layer || c->pf_layer[p] > layer + 1))
            pf_settle(c, p); /* the unused ones: last in line, free to go */
    int queued = 0;
    for (size_t i = 0; i < n; i++)
        if (s[i] == NONE) {
            int32_t w = c->where[base + ids[i]];
            if (w != NONE) { /* the same id twice in one request */
                s[i] = w;
                continue;
            }
            s[i] = janas_ec_load(c, layer, ids[i]);
            if (s[i] == NONE) {
                /* every free slot of its class held by reads ahead:
                   settled, and free to go */
                for (int p = 0; p < 2; p++)
                    pf_settle(c, p);
                s[i] = janas_ec_load(c, layer, ids[i]);
            }
            if (s[i] != NONE && c->req_new)
                c->req_new[c->n_req_new++] = s[i];
            c->st.misses++;
            queued++;
        }
    c->st.requests += n;
    int lost = 0;
    for (size_t i = 0; i < n; i++)
        lost |= s[i] == NONE;
    for (size_t i = 0; i < n; i++)
        slots[i] = s[i] != NONE ? slot_addr(c, s[i]) : NULL;
    c->outstanding = 1;
    c->lost = lost; /* a slot not found is NULL, never to be read */
    if (start_jobs(c) != 0)
        c->batch_rc = -1; /* finish() reports it, and waits all the same */
    return queued;
}

int janas_expert_cache_begin(struct janas_expert_cache *c, uint32_t layer,
                             const uint32_t *ids, size_t n,
                             const uint8_t **slots, uint8_t *ready)
{
    layer = folded(c, layer);
    if (c->wide && layer >= c->n_layer) {
        if (c->outstanding || c->asked_wide)
            return -1;
        int rc = janas_expert_cache_begin(c->wide, layer, ids, n, slots, ready);
        c->asked_wide = rc >= 0;
        return rc;
    }
    return begin_req(c, layer, ids, n, slots, ready, 0);
}

void janas_expert_cache_demote(struct janas_expert_cache *c, uint32_t layer,
                               const uint32_t *ids, size_t n)
{
    layer = folded(c, layer);
    if (c->wide && layer >= c->n_layer) {
        janas_expert_cache_demote(c->wide, layer, ids, n);
        return;
    }
    uint32_t ne = c->j->h.n_expert;
    if (layer >= c->n_layer)
        return;
    size_t base = (size_t)layer * ne;
    pthread_mutex_lock(&c->api_lock);
    for (size_t i = 0; i < n; i++) {
        if (ids[i] >= ne)
            continue;
        int32_t s = c->where[base + ids[i]];
        if (s == NONE || c->pf_flag[s])
            continue;
        if (c->cls[slot_class(c, s)].tail != s) {
            unlink_slot(c, s);
            push_back(c, s);
        }
        if (c->ltail[slot_list(c, s)] != s) {
            layer_unlink(c, s);
            layer_push_back(c, s);
        }
    }
    pthread_mutex_unlock(&c->api_lock);
}

void janas_expert_cache_present(struct janas_expert_cache *c, uint32_t layer,
                                const uint32_t *ids, size_t n, uint8_t *in)
{
    layer = folded(c, layer);
    if (c->wide && layer >= c->n_layer) {
        janas_expert_cache_present(c->wide, layer, ids, n, in);
        return;
    }
    uint32_t ne = c->j->h.n_expert;
    size_t base = (size_t)layer * ne;
    /* the background filling changes the map under this lock */
    pthread_mutex_lock(&c->api_lock);
    for (size_t i = 0; i < n; i++)
        in[i] = layer < c->n_layer && ids[i] < ne &&
                c->where[base + ids[i]] != NONE;
    pthread_mutex_unlock(&c->api_lock);
}

int janas_expert_cache_claim(struct janas_expert_cache *c, const uint8_t *slot)
{
    for (int k = 0; k < c->n_cls; k++) {
        const struct janas_ec_slots *q = &c->cls[k];
        const uint8_t *at = c->arena + q->off;
        if (slot < at || slot >= at + (size_t)q->n * q->size)
            continue;
        int32_t s = q->first + (int32_t)((size_t)(slot - at) / q->size);
        if (c->made[s])
            return 0;
        c->made[s] = 1;
        return 1;
    }
    return 0; /* not one of its slots (an MTP block's apart) */
}

int janas_expert_cache_finish(struct janas_expert_cache *c)
{
    if (c->asked_wide) {
        c->asked_wide = 0;
        return janas_expert_cache_finish(c->wide);
    }
    double t0 = now();
    int rc = wait_jobs(c);
    if ((c->via_ring && c->batch_rc) || c->lost) /* the submission itself
                                                     failed, or a slot */
        rc = -1;
    /* the reads failed: the slots they filled hold old or partial weights,
       and mapped they would be given as ready to the next request */
    if (rc != 0)
        for (size_t i = 0; i < c->n_req_new; i++)
            janas_ec_drop_slot(c, c->req_new[i]);
    c->n_req_new = 0;
    c->batch_rc = 0;
    c->lost = 0;
    c->outstanding = 0;
    c->st.wait_seconds += now() - t0;
    pthread_mutex_unlock(&c->api_lock);
    return rc;
}

int janas_expert_cache_fetch(struct janas_expert_cache *c, uint32_t layer,
                             const uint32_t *ids, size_t n,
                             const uint8_t **slots)
{
    uint8_t ready[256];
    if (janas_expert_cache_begin(c, layer, ids, n, slots, ready) < 0)
        return -1;
    return janas_expert_cache_finish(c);
}

int janas_expert_cache_fetch_many(struct janas_expert_cache *c, uint32_t layer,
                                  const uint32_t *ids, size_t n,
                                  const uint8_t **slots)
{
    layer = folded(c, layer);
    if (c->wide && layer >= c->n_layer)
        return janas_expert_cache_fetch_many(c->wide, layer, ids, n, slots);
    /* room besides the slots read ahead, which a request never takes */
    if (2 * n > c->n_slots)
        return -1;
    uint8_t ready[256];
    for (size_t i = 0; i < n; i += 256) {
        size_t k = n - i < 256 ? n - i : 256;
        if (begin_req(c, layer, ids + i, k, slots + i, ready, i > 0) < 0)
            return -1;
        if (janas_expert_cache_finish(c) != 0)
            return -1;
    }
    for (size_t i = 0; i < n; i++)
        if (!slots[i])
            return -1;
    return 0;
}

void janas_expert_cache_stats(const struct janas_expert_cache *c,
                              struct janas_expert_cache_stats *s)
{
    struct janas_expert_cache *m = (struct janas_expert_cache *)c;
    pthread_mutex_lock(&m->api_lock);
    *s = c->st;
    pthread_mutex_unlock(&m->api_lock);
    if (!c->wide)
        return;
    /* the MTP block's lookups with the model's, as when they shared the
       slots: the hit rate stays the one of every request */
    struct janas_expert_cache_stats w;
    janas_expert_cache_stats(c->wide, &w);
    s->requests += w.requests;
    s->hits += w.hits;
    s->misses += w.misses;
    s->bytes_read += w.bytes_read;
    s->warm_bytes += w.warm_bytes;
    s->io_seconds += w.io_seconds;
    s->wait_seconds += w.wait_seconds;
    s->prefetch_reads += w.prefetch_reads;
    s->prefetch_used += w.prefetch_used;
    s->prefetch_bytes += w.prefetch_bytes;
}

void janas_expert_cache_reset_stats(struct janas_expert_cache *c)
{
    memset(&c->st, 0, sizeof(c->st));
    if (c->wide)
        janas_expert_cache_reset_stats(c->wide);
}
