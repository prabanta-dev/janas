/* SPDX-License-Identifier: GPL-3.0-or-later
   Copyright (C) 2026 Maurizio Cammalleri */
/*
 * expert_cache_impl.h - how the expert cache cuts its budget in slots
 * (expert_cache_layout.c), shared with expert_cache.c.
 *
 * Each part of the cache (the model's layers, and an MTP block's apart)
 * holds its experts in size classes: a key always goes to its class, whose
 * slots are all of the class's size. An ordinary model has one class, as
 * large as its largest expert: the cache it always had. A layer of
 * LookAtMyQuant's (jns.h janas_jns_expert_bytes) has experts of their own
 * sizes, and each size its class, so that a small expert never takes a
 * large slot.
 */
#ifndef JANAS_LLM_EXPERT_CACHE_IMPL_H
#define JANAS_LLM_EXPERT_CACHE_IMPL_H

#include <pthread.h>
#include <stdatomic.h>
#include <stddef.h>
#include <stdint.h>

#include "expert_cache.h"
#include "jns.h"

/* size classes at most: more distinct sizes are merged, the fewest bytes
   lost (JANAS_CACHE_CLASSES, 1 to this, moves the default) */
#define JANAS_EC_MAX_CLASSES 64
#define JANAS_EC_CLASSES 16

struct janas_ec_class {
    uint64_t size;      /* bytes of a slot, a whole number of pages */
    size_t keys;        /* experts of this class */
    size_t n;           /* its slots */
    uint32_t layer_max; /* the most of its experts in one layer */
};

/* A part's classes, smallest first: layers first to n_layer - 1. */
struct janas_ec_part {
    uint32_t first, n_layer;
    int n_cls;
    struct janas_ec_class cls[JANAS_EC_MAX_CLASSES];
    /* key (layer * n_expert + e, of layers below n_layer) -> class; NULL
       with one class */
    uint8_t *key_cls;
};

/* The bytes of slots for every expert of the part's classes (n ignored). */
uint64_t janas_ec_part_room(const struct janas_ec_part *p);
/* The bytes of the slots it has. */
uint64_t janas_ec_part_bytes(const struct janas_ec_part *p);
/* Its slots. */
size_t janas_ec_part_slots(const struct janas_ec_part *p);

/*
 * The classes of the experts of layers first to n_layer - 1 at a level:
 * those of LookAtMyQuant's layers their own sizes (whole pages), every
 * other one the size of the largest of the others, as the cache always
 * had. 0, or -1 without memory (nothing to free then).
 */
int janas_ec_classes(const struct janas_jns *j, uint32_t first,
                     uint32_t n_layer, int level, struct janas_ec_part *p);

/*
 * A budget cut among the part's classes: each all its experts where
 * every one fits, otherwise the same share of each class's experts, at
 * least min(its experts, least) slots each. 0, or -1 where the budget
 * cannot give every class its least.
 */
int janas_ec_split(struct janas_ec_part *p, uint64_t budget, size_t least);

void janas_ec_part_free(struct janas_ec_part *p);

/* How a budget is cut: the model's part, and an MTP block's apart when its
   experts are larger (wide.n_cls 0: none apart). */
struct janas_ec_layout {
    struct janas_ec_part main, wide;
};

/* 0, or -1 (no memory, or a budget below one layer's experts in a class:
   err says which). */
int janas_ec_layout(const struct janas_jns *j, uint32_t n_layer,
                    uint32_t n_main, int level, uint64_t budget,
                    struct janas_ec_layout *o, char *err, size_t err_len);
void janas_ec_layout_free(struct janas_ec_layout *o);

#define JANAS_EC_NONE (-1)
/* reads ahead at most, for one layer (a prefill block's), and never more
   than an eighth of the cache: kept until their layer asks, they must not
   leave the layer before too few slots to work with */
#define JANAS_EC_PF_MAX 256

struct janas_ec_read {
    uint64_t offset;
    uint64_t bytes;
    uint8_t *dst;
    /* the descriptor read (a GGUF's part's, jns_gguf.h), or a slot made
       through janas_gg_read (virt: never on the ring) */
    int fd, virt;
};

/* A class's slots, first to first + n - 1, from off in the arena, and its
   own replacement (the LRU list and the per-layer lists of the policy) */
struct janas_ec_slots {
    uint64_t size, off;
    int32_t first, n;
    int32_t head, tail; /* most and least recently used */
    size_t filled;      /* slots that hold an expert */
    size_t keys;        /* experts of the class */
    uint32_t layer_max; /* the most of them in one layer */
    uint64_t pass_asked, last_pass_asked;
};

struct janas_expert_cache {
    const struct janas_jns *j;
    int level; /* 1 to 3: how much of a slot is read (see the header) */
    int fd;    /* O_DIRECT, independent of the jns descriptor */
    /* a GGUF read as a JNS (jns_gguf.h): each part's descriptor, O_DIRECT,
       and the jobs queued that its plan makes (janas_gg_read) */
    int gfd[256], n_gfd;
    size_t n_virt;
    int arena_foreign; /* the arena belongs to another (a GPU): not freed */
    struct janas_pool *io;

    uint64_t slot_bytes; /* the largest class's */
    size_t n_slots;
    uint8_t *arena;
    /* the layers it serves: keys of layers below n_layer, experts of those
       from first on (an MTP block's slots apart: the block's first layer) */
    uint32_t first, n_layer;
    struct janas_expert_cache *wide; /* the MTP block's slots, or NULL */
    uint32_t fold;  /* a looped model: layer l is layer l % fold; 0: none */
    int asked_wide; /* the outstanding request is the block's (caller only) */

    /* the size classes, smallest first, each its slots in a region of the
       arena of their own; key -> class and slot -> class (NULL: one) */
    int n_cls;
    struct janas_ec_slots cls[JANAS_EC_MAX_CLASSES];
    uint8_t *key_cls, *slot_cls;

    int32_t *where; /* (layer, expert) -> slot, n_layer * n_expert */
    /* slot -> made over (janas_expert_cache_claim), 0 as each read leaves
       it */
    uint8_t *made;
    int64_t *key; /* slot -> (layer, expert) or NONE */
    int32_t *prev, *next;
    uint64_t *stamp; /* request that last used the slot */
    uint64_t request;
    /*
     * The slots of each layer in a list of their own (one for each class),
     * most recently used first, and the pass the requests make: layer
     * after layer, 0 to the last. When the last pass asked for more
     * experts of a class than it has slots (a prefill block large for the
     * cache), plain LRU is the worst policy there is - the expert thrown
     * out is always the one wanted again soonest, and every request misses
     * (issue #9: 11% of hits in blocks of 256 against 83% in blocks of 64).
     * Then the victim is the one wanted again latest: the current layer's
     * other experts (wanted at the next pass), then the layer before, and
     * back from there.
     */
    int32_t *lprev, *lnext, *lhead, *ltail;
    uint32_t cur_layer;

    struct janas_ec_read *jobs;
    size_t n_jobs;
    /* the slots the request under way reads: given back when its reads
       fail, never left mapped as ready with old or partial weights */
    int32_t *req_new;
    size_t n_req_new;
    atomic_size_t next_job;
    atomic_int io_error;

    struct janas_expert_cache_stats st;

    /* one request or one batch of the background filling at a time */
    pthread_mutex_t api_lock;
    size_t filled;          /* slots that hold an expert */
    _Atomic uint64_t loads; /* experts ever put in a slot */
    double last_request;    /* when the caller last asked for experts */
    /* the background filling of the cache, if it was started */
    pthread_t warmer;
    int has_warmer, warm_stop;
    uint32_t *warm_counts;
    uint32_t *warm_order; /* keys, most used first */
    size_t warm_n;
    _Atomic uint64_t warm_done, warm_total;
    _Atomic uint64_t warm_last_ns; /* when it last read, 0 never */
    _Atomic int warm_over;         /* the filling has ended, done or not */
    /* called on each expert the filling has read, the slot then claimed
       (janas_expert_cache_on_warm) */
    janas_expert_cache_warm_fn on_warm;
    void *on_warm_ctx;

    /* background reads: two ways, chosen per batch by by_ring() - the
       kernel through the ring, or the coordinator driving the I/O pool */
    struct janas_uring *ring;
    size_t ring_batch; /* reads at most, for a batch to go on the ring */
    size_t ring_deep;  /* or this many at least (0: no such batch) */
    int via_ring;      /* how the outstanding batch was started */
    double io_t0;      /* when the reads in flight were handed to the kernel */
    pthread_t coordinator;
    int has_coordinator;
    pthread_mutex_t lock;
    pthread_cond_t cond;
    int pending;     /* a batch is queued or being read (under lock) */
    int outstanding; /* begin called, finish not yet (caller thread only) */
    int stop;
    int batch_rc;
    int lost; /* a request found no slot for an expert: finish() fails it */

    /*
     * Reads ahead (janas_expert_cache_prefetch), two sets: the engine reads
     * ahead for layer l + 1 before layer l asks, so the set for l + 1 is
     * made while the one for l still waits for its request. Each set has a
     * ring of its own (by the layer's parity), so a request waits only for
     * the reads ahead of its own layer, never for another layer's. The
     * slots they fill are flagged (never a victim) until their layer's
     * request settles them.
     */
    struct janas_uring *pf_ring[2];
    uint8_t *pf_flag; /* per slot */
    int32_t pf_slot[2][JANAS_EC_PF_MAX];
    size_t pf_n[2];
    uint32_t pf_layer[2];
    int pf_inflight[2];
};

/* The class of a key, of a slot (expert_cache.c). */
static inline int janas_ec_key_class(const struct janas_expert_cache *c,
                                     int64_t k)
{
    return c->key_cls ? c->key_cls[k] : 0;
}

/* Whether every class has a slot for each of its experts. */
static inline int janas_ec_holds_all(const struct janas_expert_cache *c)
{
    for (int k = 0; k < c->n_cls; k++)
        if ((size_t)c->cls[k].n < c->cls[k].keys)
            return 0;
    return 1;
}

double janas_ec_now(void);
/* Assigns a slot to (layer, expert) and queues its read: NONE if its class
   has none to give. */
int32_t janas_ec_load(struct janas_expert_cache *c, uint32_t layer, uint32_t e);
/* Where slot s starts in the arena. */
uint8_t *janas_ec_slot_addr(const struct janas_expert_cache *c, int32_t s);
/* Reads the queued jobs to the end, on the calling thread. */
int janas_ec_read_jobs(struct janas_expert_cache *c);
/* Synchronous reads, from the caller, the time counted as waited. */
int janas_ec_run_jobs(struct janas_expert_cache *c);
/* slot s given back: its key no longer found in the cache */
void janas_ec_drop_slot(struct janas_expert_cache *c, int32_t s);

#endif
