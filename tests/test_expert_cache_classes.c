/* SPDX-License-Identifier: GPL-3.0-or-later
   Copyright (C) 2026 Maurizio Cammalleri */
/*
 * test_expert_cache_classes.c - the expert cache over experts of different
 * sizes (expert_cache.h: size classes).
 *
 * Writes a small JNS file (in $TMPDIR, else /var/tmp: O_DIRECT needs a real
 * file system) whose first layers are LookAtMyQuant's - each expert its own
 * size, one, two or three pages, given in its checksum's high bits (jns.h
 * janas_jns_expert_bytes) - and whose last is an ordinary one of two-page
 * slots, every expert filled with a pattern of its (layer, expert) and its
 * own length. Then checks: three classes; every expert read whole and
 * intact, in a slot of its class that overlaps no other; the memory of a
 * cache that holds them all the sum of their sizes; the proportional split
 * of a smaller budget; replacement within a class only, against a
 * reference model of the policy; reads ahead, the filling in the
 * background and at once, and where a GPU may cut the arena.
 */
#define _GNU_SOURCE
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "common/pool.h"
#include "llm/expert_cache.h"
#include "llm/jns.h"

static int failures;

#define CHECK(cond, ...)                                                       \
    do {                                                                       \
        if (!(cond)) {                                                         \
            failures++;                                                        \
            fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__);               \
            fprintf(stderr, __VA_ARGS__);                                      \
            fputc('\n', stderr);                                               \
        }                                                                      \
    } while (0)

enum {
    N_LAYER = 4,
    N_EXPERT = 8,
    K = 2,
    PAGE = 4096,
    ALL = N_LAYER * N_EXPERT
};
/* LookAtMyQuant's layers: 0 to LAMQ_LAYERS - 1; the last an ordinary one */
enum { LAMQ_LAYERS = 3, PLAIN = 2 * PAGE, LARGEST = 3 * PAGE };
/* the bytes of every expert: 8 of one page, 16 of two, 8 of three */
enum { ROOM = 8 * PAGE + 16 * 2 * PAGE + 8 * 3 * PAGE };

static uint32_t expert_len(uint32_t l, uint32_t e)
{
    return l < LAMQ_LAYERS ? (1 + (l + e) % 3) * PAGE : PLAIN;
}

static int expert_class(uint32_t l, uint32_t e)
{
    return (int)(expert_len(l, e) / PAGE) - 1;
}

static void fill(uint8_t *p, uint32_t l, uint32_t e, uint32_t n)
{
    for (uint32_t i = 0; i < n; i++)
        p[i] = (uint8_t)(l * 37 + e * 11 + i * 3 + i / 251);
}

static size_t build_metadata(uint8_t *m)
{
    size_t p = 0;
    uint64_t n = 1, klen = 16;
    uint32_t t = 4, v = N_LAYER;
    memcpy(m + p, &n, 8), p += 8;
    memcpy(m + p, &klen, 8), p += 8;
    memcpy(m + p, "test.block_count", 16), p += 16;
    memcpy(m + p, &t, 4), p += 4;
    memcpy(m + p, &v, 4), p += 4;
    return p;
}

static int write_file(const char *path)
{
    static uint8_t img[12288];
    static uint8_t buf[LARGEST];
    memset(img, 0, sizeof(img));
    uint64_t layer_len = N_LAYER * sizeof(struct janas_jns_layer);
    uint64_t slot_len = ALL * sizeof(uint64_t);
    struct janas_jns_header h = {0};
    memcpy(h.magic, JANAS_JNS_MAGIC, 8);
    h.version = JANAS_JNS_VERSION;
    h.header_bytes = JANAS_JNS_ALIGN;
    strcpy(h.arch, "test");
    h.n_layer = N_LAYER;
    h.n_expert = N_EXPERT;
    h.n_expert_used = K;
    h.d_model = 256;
    h.layer_table_offset = 4096;
    h.expert_table_offset = 4096 + layer_len;
    h.expert_sums_offset = h.expert_table_offset + slot_len;
    h.tensor_dir_offset = h.expert_sums_offset + slot_len;
    h.metadata_offset = 6144;
    h.metadata_bytes = build_metadata(img + 6144);
    h.metadata_checksum = janas_crc32(0, img + 6144, h.metadata_bytes);
    h.resident_offset = 8192;
    h.resident_bytes = 4096;
    h.experts_offset = 12288;
    h.experts_bytes = ROOM;
    h.file_bytes = h.experts_offset + h.experts_bytes;
    /* back to back, the last expert first: the offsets must be honoured */
    uint64_t off = h.experts_offset;
    for (int i = ALL - 1; i >= 0; i--) {
        uint32_t l = (uint32_t)i / N_EXPERT, e = (uint32_t)i % N_EXPERT;
        uint32_t len = expert_len(l, e);
        memcpy(img + h.expert_table_offset + 8 * i, &off, 8);
        fill(buf, l, e, len);
        uint64_t sum = janas_crc32(0, buf, len);
        if (l < LAMQ_LAYERS) /* its pages in the high bits */
            sum |= (uint64_t)(len / PAGE) << 32;
        memcpy(img + h.expert_sums_offset + 8 * i, &sum, 8);
        off += len;
    }
    for (uint32_t l = 0; l < N_LAYER; l++) {
        struct janas_jns_layer ly = {0};
        if (l < LAMQ_LAYERS) {
            /* the slot the largest; gate and up one blob, down another */
            ly.slot_bytes = LARGEST;
            ly.m[JANAS_JNS_GATE] = (struct janas_jns_matrix){
                .type = JANAS_JNS_LAMQ, .rows = 32, .cols = 256, .bytes = 512};
            ly.m[JANAS_JNS_DOWN] =
                (struct janas_jns_matrix){.type = JANAS_JNS_LAMQ,
                                          .rows = 256,
                                          .cols = 16,
                                          .offset = 512,
                                          .bytes = 512};
        } else {
            ly.slot_bytes = PLAIN;
            for (int m = 0; m < 3; m++)
                ly.m[m] =
                    (struct janas_jns_matrix){.type = 12,
                                              .rows = 16,
                                              .cols = 256,
                                              .offset = (uint64_t)m * 2304,
                                              .bytes = 2304};
        }
        for (int v = 0; v < 3; v++)
            ly.level_bytes[v] = ly.slot_bytes;
        memcpy(img + h.layer_table_offset + l * sizeof(ly), &ly, sizeof(ly));
    }
    uint64_t s = JANAS_FNV_INIT;
    s = janas_fnv1a(img + h.layer_table_offset, layer_len, s);
    s = janas_fnv1a(img + h.expert_table_offset, slot_len, s);
    s = janas_fnv1a(img + h.expert_sums_offset, slot_len, s);
    h.tables_checksum = s;
    h.header_checksum = janas_fnv1a(&h, sizeof(h), JANAS_FNV_INIT);
    memcpy(img, &h, sizeof(h));

    FILE *f = fopen(path, "wb");
    if (!f)
        return -1;
    fwrite(img, 1, sizeof(img), f);
    for (int i = ALL - 1; i >= 0; i--) {
        uint32_t l = (uint32_t)i / N_EXPERT, e = (uint32_t)i % N_EXPERT;
        fill(buf, l, e, expert_len(l, e));
        fwrite(buf, 1, expert_len(l, e), f);
    }
    return fclose(f);
}

/* A request, checked: every expert whole, in a slot of its class's size
   inside the arena. */
static void ask(struct janas_expert_cache *c, uint32_t layer,
                const uint32_t *ids, int n, const char *what)
{
    static uint8_t expect[LARGEST];
    const uint8_t *slots[N_EXPERT];
    uint64_t bytes;
    const uint8_t *a = janas_expert_cache_arena(c, &bytes);
    CHECK(janas_expert_cache_fetch(c, layer, ids, (size_t)n, slots) == 0,
          "%s: fetch of layer %u failed", what, layer);
    for (int i = 0; i < n; i++) {
        uint32_t len = expert_len(layer, ids[i]);
        fill(expect, layer, ids[i], len);
        CHECK(slots[i] && slots[i] >= a && slots[i] + len <= a + bytes,
              "%s: layer %u expert %u outside the arena", what, layer, ids[i]);
        CHECK(slots[i] && memcmp(slots[i], expect, len) == 0,
              "%s: layer %u expert %u has the wrong bytes", what, layer,
              ids[i]);
    }
}

/* Reference model of the replacement within each class: as the one of
   test_expert_cache.c, a list per class, most recent first. */
struct model {
    int key[3][ALL]; /* -1 free */
    int n[3];
    int cur_layer, pass[3], last_pass[3];
};

static int model_victim(const struct model *m, int k, const int *keys, int nk)
{
    int full = 1;
    for (int s = 0; s < m->n[k]; s++)
        full &= m->key[k][s] != -1;
    for (int d = 0; full && m->last_pass[k] > m->n[k] && d < N_LAYER; d++) {
        int l = (m->cur_layer + N_LAYER - d) % N_LAYER;
        for (int v = m->n[k] - 1; v >= 0; v--) {
            int in_req = 0;
            for (int q = 0; q < nk; q++)
                in_req |= m->key[k][v] == keys[q];
            if (!in_req && m->key[k][v] != -1 && m->key[k][v] / N_EXPERT == l)
                return v;
        }
    }
    int v = m->n[k] - 1;
    for (; v >= 0; v--) {
        int in_req = 0;
        for (int q = 0; q < nk; q++)
            in_req |= m->key[k][v] == keys[q];
        if (!in_req)
            break;
    }
    return v;
}

static int model_fetch(struct model *m, int layer, const uint32_t *ids, int n)
{
    int hits = 0, keys[N_EXPERT];
    if (layer < m->cur_layer)
        for (int k = 0; k < 3; k++)
            m->last_pass[k] = m->pass[k], m->pass[k] = 0;
    m->cur_layer = layer;
    for (int i = 0; i < n; i++) {
        keys[i] = layer * N_EXPERT + (int)ids[i];
        m->pass[expert_class((uint32_t)layer, ids[i])]++;
    }
    for (int i = 0; i < n; i++) {
        int k = expert_class((uint32_t)layer, ids[i]);
        for (int s = 0; s < m->n[k]; s++)
            if (m->key[k][s] == keys[i]) {
                hits++;
                memmove(m->key[k] + 1, m->key[k], (size_t)s * sizeof(int));
                m->key[k][0] = keys[i];
                break;
            }
    }
    for (int i = 0; i < n; i++) {
        int k = expert_class((uint32_t)layer, ids[i]), present = 0;
        for (int s = 0; s < m->n[k]; s++)
            present |= m->key[k][s] == keys[i];
        if (present)
            continue;
        int v = model_victim(m, k, keys, n);
        memmove(m->key[k] + 1, m->key[k], (size_t)v * sizeof(int));
        m->key[k][0] = keys[i];
    }
    return hits;
}

static uint64_t rng = 0x2545F4914F6CDD1Dull;

static uint32_t rnd(void)
{
    rng ^= rng << 13;
    rng ^= rng >> 7;
    rng ^= rng << 17;
    return (uint32_t)(rng >> 32);
}

static void check_classes(struct janas_expert_cache *c, const size_t *want_n,
                          const char *what)
{
    static const size_t keys[3] = {8, 16, 8};
    CHECK(janas_expert_cache_classes(c) == 3, "%s: %d classes", what,
          janas_expert_cache_classes(c));
    for (int k = 0; k < 3; k++) {
        uint64_t size = 0;
        size_t n = 0, e = 0;
        CHECK(janas_expert_cache_class(c, k, &size, &n, &e) == 0 &&
                  size == (uint64_t)(k + 1) * PAGE && e == keys[k] &&
                  (!want_n || n == want_n[k]),
              "%s: class %d of %llu bytes, %zu slots, %zu experts", what, k,
              (unsigned long long)size, n, e);
    }
    CHECK(janas_expert_cache_slot_bytes(c) == LARGEST, "%s: slot bytes %llu",
          what, (unsigned long long)janas_expert_cache_slot_bytes(c));
}

/* Room for every expert: memory the sum of their sizes, each read whole,
   no two slots overlapping, the arena resident once all are in. */
static void check_all(const struct janas_jns *j, struct janas_pool *io)
{
    char err[256];
    CHECK(janas_expert_cache_room(j, 0, 0, 3) == ROOM, "room %llu, not %d",
          (unsigned long long)janas_expert_cache_room(j, 0, 0, 3), ROOM);
    struct janas_expert_cache *c =
        janas_expert_cache_create(j, ROOM, 3, io, err, sizeof(err));
    CHECK(c != NULL, "create (all): %s", err);
    if (!c)
        return;
    static const size_t all_n[3] = {8, 16, 8};
    check_classes(c, all_n, "all");
    uint64_t held = 0, all = 0, bytes = 0, loads = 0;
    CHECK(janas_expert_cache_holds_all(c, &held, &all) && held == ROOM &&
              all == ROOM,
          "all: held %llu of %llu", (unsigned long long)held,
          (unsigned long long)all);
    janas_expert_cache_arena(c, &bytes);
    CHECK(bytes == ROOM + JANAS_ARENA_GUARD, "all: arena of %llu",
          (unsigned long long)bytes);
    CHECK(janas_expert_cache_slots(c) == ALL &&
              janas_expert_cache_request_max(c) == ALL,
          "all: %zu slots, requests of %zu", janas_expert_cache_slots(c),
          janas_expert_cache_request_max(c));
    const uint8_t *at[ALL];
    for (uint32_t l = 0; l < N_LAYER; l++) {
        uint32_t ids[N_EXPERT];
        for (uint32_t e = 0; e < N_EXPERT; e++)
            ids[e] = e;
        ask(c, l, ids, N_EXPERT, "all");
        const uint8_t *slots[N_EXPERT];
        janas_expert_cache_fetch(c, l, ids, N_EXPERT, slots);
        for (uint32_t e = 0; e < N_EXPERT; e++)
            at[l * N_EXPERT + e] = slots[e];
    }
    /* no slot overlaps another */
    for (int a = 0; a < ALL; a++)
        for (int b = a + 1; b < ALL; b++) {
            const uint8_t *pa = at[a], *pb = at[b];
            uint32_t la = expert_len((uint32_t)a / N_EXPERT, a % N_EXPERT),
                     lb = expert_len((uint32_t)b / N_EXPERT, b % N_EXPERT);
            CHECK(pa + la <= pb || pb + lb <= pa,
                  "all: experts %d and %d overlap", a, b);
        }
    struct janas_expert_cache_stats st;
    janas_expert_cache_stats(c, &st);
    CHECK(st.misses == ALL && st.bytes_read == ROOM,
          "all: %llu misses, %llu bytes read", (unsigned long long)st.misses,
          (unsigned long long)st.bytes_read);
    const uint8_t *a = janas_expert_cache_resident(c, &bytes, &loads);
    CHECK(a && bytes == ROOM + JANAS_ARENA_GUARD && loads == ALL,
          "all: not resident (%llu loads)", (unsigned long long)loads);
    /* where a GPU may cut it, from a slot's start and a region of at least
       the largest slot: at another slot's start (or the end), never inside
       one, and the last such start in the region */
    for (int f = 0; a && f < ALL; f++) {
        uint64_t from = (uint64_t)(at[f] - a);
        for (uint64_t end = from + LARGEST; end <= ROOM; end += PAGE) {
            uint64_t cut = janas_expert_cache_cut(c, from, end), last = 0;
            int start = cut == ROOM;
            for (int k = 0; k < ALL; k++) {
                uint64_t s = (uint64_t)(at[k] - a);
                start |= s == cut;
                if (s > from && s <= end && s > last)
                    last = s;
            }
            if (end == ROOM)
                last = ROOM;
            CHECK(cut > from && cut <= end && start && cut == last,
                  "cut %llu of %llu..%llu (last start %llu)",
                  (unsigned long long)cut, (unsigned long long)from,
                  (unsigned long long)end, (unsigned long long)last);
        }
    }
    janas_expert_cache_destroy(c);
}

/* A smaller budget: the same share of each class; a small one, each class
   its least; replacement against the reference model. */
static void check_split(const struct janas_jns *j, struct janas_pool *io)
{
    char err[256];
    struct janas_expert_cache *c =
        janas_expert_cache_create(j, ROOM / 2, 3, io, err, sizeof(err));
    CHECK(c != NULL, "create (half): %s", err);
    if (c) {
        static const size_t half_n[3] = {4, 8, 4};
        check_classes(c, half_n, "half");
        uint64_t held = 0, all = 0;
        CHECK(!janas_expert_cache_holds_all(c, &held, &all) &&
                  held == ROOM / 2 && all == ROOM,
              "half: held %llu of %llu", (unsigned long long)held,
              (unsigned long long)all);
        janas_expert_cache_destroy(c);
    }
    /* a budget with room for two experts of each class: each its least */
    uint64_t small = 2 * (PAGE + 2 * PAGE + 3 * PAGE);
    c = janas_expert_cache_create(j, small, 3, io, err, sizeof(err));
    CHECK(c != NULL, "create (small): %s", err);
    if (!c)
        return;
    check_classes(c, NULL, "small");
    uint64_t held = 0;
    janas_expert_cache_holds_all(c, &held, NULL);
    CHECK(held <= small, "small: %llu bytes over the budget",
          (unsigned long long)held);
    struct model m = {.cur_layer = 0};
    for (int k = 0; k < 3; k++) {
        size_t n = 0;
        janas_expert_cache_class(c, k, NULL, &n, NULL);
        CHECK(n >= K, "small: class %d with %zu slots", k, n);
        m.n[k] = (int)n;
        for (int s = 0; s < ALL; s++)
            m.key[k][s] = -1;
    }
    /* a layer asks at most three of a class: requests of the fewest slots */
    size_t rmax = janas_expert_cache_request_max(c);
    CHECK(rmax >= K && rmax <= 3, "small: requests of %zu", rmax);
    /* within a class: two of class 0 (one page) fill it; class 1's stays
       when a third of class 0 comes */
    uint32_t e1 = 0; /* layer 0 expert 0: (0 + 0) % 3 = 0, class 0 */
    uint32_t e2 = 3; /* class 0 */
    uint32_t e3 = 1; /* class 1 */
    uint32_t e4 = 6; /* class 0 */
    uint64_t model_hits = 0, requests = 0;
    uint32_t seq[4] = {e3, e1, e2, e4};
    for (int i = 0; i < 4; i++) {
        ask(c, 0, &seq[i], 1, "within a class");
        model_hits += (uint64_t)model_fetch(&m, 0, &seq[i], 1);
        requests++;
    }
    uint8_t in[4];
    janas_expert_cache_present(c, 0, seq, 4, in);
    int n0 = (int)m.n[0];
    CHECK(in[0] == 1, "class 1's expert evicted by class 0's");
    if (n0 == 2)
        CHECK(in[1] == 0 && in[2] == 1 && in[3] == 1,
              "class 0: not its least recent evicted (%d %d %d)", in[1], in[2],
              in[3]);
    /* random requests, a pass at a time or not, against the model */
    for (int iter = 0; iter < 4000; iter++) {
        int layer =
            iter % 3 == 0 ? (int)(rnd() % N_LAYER) : (iter / 3) % N_LAYER;
        int n = 1 + (int)(rnd() % rmax);
        uint32_t ids[N_EXPERT];
        int per[3] = {0};
        for (int i = 0; i < n; i++) {
            uint32_t e;
            int dup;
            do {
                e = rnd() % N_EXPERT;
                dup = per[expert_class((uint32_t)layer, e)] >= (int)rmax;
                for (int q = 0; q < i; q++)
                    dup |= ids[q] == e;
            } while (dup);
            ids[i] = e;
            per[expert_class((uint32_t)layer, e)]++;
        }
        ask(c, (uint32_t)layer, ids, n, "random");
        model_hits += (uint64_t)model_fetch(&m, layer, ids, n);
        requests += (uint64_t)n;
    }
    struct janas_expert_cache_stats st;
    janas_expert_cache_stats(c, &st);
    CHECK(st.requests == requests && st.hits == model_hits,
          "small: %llu hits of %llu, model %llu", (unsigned long long)st.hits,
          (unsigned long long)st.requests, (unsigned long long)model_hits);
    printf("test_expert_cache_classes: %llu requests, %llu hits (model "
           "%llu)\n",
           (unsigned long long)requests, (unsigned long long)st.hits,
           (unsigned long long)model_hits);
    /* reads ahead into the classes: the right bytes when asked */
    uint32_t ahead[3] = {0, 1, 2};
    janas_expert_cache_prefetch(c, 2, ahead, 3, 3);
    ask(c, 2, ahead, 2, "after reads ahead");
    janas_expert_cache_destroy(c);
}

/* Filled at once and in the background: each class its most used, never
   more than its slots. */
static void check_warm(const struct janas_jns *j, struct janas_pool *io)
{
    char err[256];
    uint32_t counts[ALL];
    for (int k = 0; k < ALL; k++)
        counts[k] = (uint32_t)(ALL - k); /* layer 0's experts the most */
    struct janas_expert_cache *c =
        janas_expert_cache_create(j, ROOM / 2, 3, io, err, sizeof(err));
    CHECK(c != NULL, "create (warm): %s", err);
    if (c) {
        CHECK(janas_expert_cache_warm(c, counts) == 0, "warm failed");
        CHECK(janas_expert_cache_loads(c) == janas_expert_cache_slots(c),
              "warm: %llu loads for %zu slots",
              (unsigned long long)janas_expert_cache_loads(c),
              janas_expert_cache_slots(c));
        /* the first keys of each class are in */
        int seen[3] = {0};
        for (uint32_t k = 0; k < ALL; k++) {
            uint32_t l = k / N_EXPERT, e = k % N_EXPERT;
            int cl = expert_class(l, e);
            size_t n = 0;
            janas_expert_cache_class(c, cl, NULL, &n, NULL);
            uint8_t in;
            janas_expert_cache_present(c, l, &e, 1, &in);
            CHECK(in == ((size_t)seen[cl] < n), "warm: key %u present %d", k,
                  in);
            seen[cl]++;
        }
        janas_expert_cache_destroy(c);
    }
    c = janas_expert_cache_create(j, ROOM / 2, 3, io, err, sizeof(err));
    if (c) {
        CHECK(janas_expert_cache_warm_background(c, counts) == 0,
              "background filling did not start");
        uint64_t done = 0, total = 1;
        for (int t = 0; t < 10000 && done < total; t++) {
            janas_expert_cache_warm_progress(c, &done, &total);
            if (done < total)
                usleep(1000);
        }
        CHECK(done == total && total == janas_expert_cache_slots(c),
              "background: %llu of %llu", (unsigned long long)done,
              (unsigned long long)total);
        CHECK(janas_expert_cache_loads(c) == janas_expert_cache_slots(c),
              "background: %llu loads for %zu slots (an eviction)",
              (unsigned long long)janas_expert_cache_loads(c),
              janas_expert_cache_slots(c));
        janas_expert_cache_destroy(c);
    }
    /* every expert fits: the filling reads them all, then resident */
    c = janas_expert_cache_create(j, ROOM, 3, io, err, sizeof(err));
    if (c) {
        CHECK(janas_expert_cache_warm_background(c, NULL) == 0,
              "background filling (all) did not start");
        uint64_t bytes, loads;
        const uint8_t *a = NULL;
        for (int t = 0; t < 10000 && !a; t++) {
            a = janas_expert_cache_resident(c, &bytes, &loads);
            if (!a)
                usleep(1000);
        }
        CHECK(a != NULL && loads == ALL, "background (all): not resident");
        for (uint32_t l = 0; l < N_LAYER; l++) {
            uint32_t ids[N_EXPERT];
            for (uint32_t e = 0; e < N_EXPERT; e++)
                ids[e] = e;
            ask(c, l, ids, N_EXPERT, "filled in the background");
        }
        janas_expert_cache_destroy(c);
    }
}

static void run(const char *path, const char *how)
{
    struct janas_jns j;
    char err[256];
    if (janas_jns_open(path, &j, err, sizeof(err)) != 0) {
        CHECK(0, "open: %s", err);
        return;
    }
    rng = 0x2545F4914F6CDD1Dull;
    struct janas_pool *io = janas_pool_create(3, NULL);
    for (uint32_t l = 0; l < N_LAYER; l++)
        for (uint32_t e = 0; e < N_EXPERT; e++)
            CHECK(janas_jns_expert_bytes(&j, l, e, 3) == expert_len(l, e),
                  "layer %u expert %u: %llu bytes", l, e,
                  (unsigned long long)janas_jns_expert_bytes(&j, l, e, 3));
    check_all(&j, io);
    check_split(&j, io);
    check_warm(&j, io);
    /* one class for all (JANAS_CACHE_CLASSES=1): the largest, as before */
    setenv("JANAS_CACHE_CLASSES", "1", 1);
    CHECK(janas_expert_cache_room(&j, 0, 0, 3) == (uint64_t)ALL * LARGEST,
          "one class: room %llu",
          (unsigned long long)janas_expert_cache_room(&j, 0, 0, 3));
    unsetenv("JANAS_CACHE_CLASSES");
    janas_pool_destroy(io);
    janas_jns_close(&j);
    printf("test_expert_cache_classes (%s): done\n", how);
}

int main(void)
{
    alarm(600);
    char path[512];
    const char *dir = getenv("TMPDIR");
    snprintf(path, sizeof(path), "%s/janas_test_classes_%d.jns",
             dir && *dir ? dir : "/var/tmp", (int)getpid());
    if (write_file(path) != 0) {
        fprintf(stderr,
                "cannot write %s: set TMPDIR to a writable directory "
                "on a disk\n",
                path);
        return 1;
    }
    unsetenv("JANAS_URING");
    run(path, "io_uring if available");
    setenv("JANAS_URING", "0", 1);
    run(path, "thread pool");
    unlink(path);
    printf("test_expert_cache_classes: %s\n", failures ? "FAILED" : "ok");
    return failures ? 1 : 0;
}
