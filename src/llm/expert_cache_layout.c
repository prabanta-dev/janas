/* SPDX-License-Identifier: GPL-3.0-or-later
   Copyright (C) 2026 Maurizio Cammalleri */
/*
 * expert_cache_layout.c - the expert cache's size classes and how a budget
 * is cut among them (see expert_cache_impl.h).
 */
#include "expert_cache_impl.h"

#include "expert_cache.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* distinct sizes at most for the merging below: past them, sizes are
   rounded up to a coarser number of pages first */
#define DISTINCT_MAX 2048

static uint64_t round_page(uint64_t b)
{
    return (b + JANAS_JNS_ALIGN - 1) / JANAS_JNS_ALIGN * JANAS_JNS_ALIGN;
}

static int lamq_layer(const struct janas_jns *j, uint32_t l)
{
    return j->layers[l].m[JANAS_JNS_GATE].type == JANAS_JNS_LAMQ;
}

static int by_size(const void *a, const void *b)
{
    uint64_t x = *(const uint64_t *)a, y = *(const uint64_t *)b;
    return (x > y) - (x < y);
}

static int max_classes(void)
{
    const char *e = getenv("JANAS_CACHE_CLASSES");
    int n = e ? atoi(e) : JANAS_EC_CLASSES;
    if (n < 1)
        n = 1;
    if (n > JANAS_EC_MAX_CLASSES)
        n = JANAS_EC_MAX_CLASSES;
    return n;
}

/*
 * The upper bounds of at most nc classes over the distinct sizes v[0..d)
 * (ascending, w[i] experts of each) that waste the fewest bytes: each
 * expert takes a slot of its class's largest size. Groups of neighbours,
 * chosen by dynamic programming over d * d * nc steps. bound[] gets the
 * classes' sizes; returns their number, or -1 without memory.
 */
static int merge_sizes(const uint64_t *v, const uint64_t *w, size_t d, int nc,
                       uint64_t *bound)
{
    if ((size_t)nc >= d) {
        memcpy(bound, v, d * sizeof(*v));
        return (int)d;
    }
    uint64_t *cw = malloc((d + 1) * sizeof(*cw));
    uint64_t *dp = malloc((size_t)nc * (d + 1) * sizeof(*dp));
    uint32_t *from = malloc((size_t)nc * (d + 1) * sizeof(*from));
    if (!cw || !dp || !from) {
        free(cw);
        free(dp);
        free(from);
        return -1;
    }
    cw[0] = 0;
    for (size_t i = 0; i < d; i++)
        cw[i + 1] = cw[i] + w[i];
    /* dp[c][i]: the bytes of the first i sizes in c + 1 classes */
    for (size_t i = 1; i <= d; i++) {
        dp[i] = v[i - 1] * cw[i];
        from[i] = 0;
    }
    for (int c = 1; c < nc; c++) {
        uint64_t *cur = dp + (size_t)c * (d + 1), *prev = cur - (d + 1);
        uint32_t *fc = from + (size_t)c * (d + 1);
        for (size_t i = (size_t)c + 1; i <= d; i++) {
            uint64_t best = UINT64_MAX;
            uint32_t at = 0;
            for (size_t a = (size_t)c; a < i; a++) {
                uint64_t t = prev[a] + v[i - 1] * (cw[i] - cw[a]);
                if (t < best)
                    best = t, at = (uint32_t)a;
            }
            cur[i] = best;
            fc[i] = at;
        }
    }
    /* back from the whole: each class ends where the next one starts */
    size_t i = d;
    for (int c = nc - 1; c >= 0; c--) {
        bound[c] = v[i - 1];
        i = from[(size_t)c * (d + 1) + i];
    }
    free(cw);
    free(dp);
    free(from);
    return nc;
}

int janas_ec_classes(const struct janas_jns *j, uint32_t first,
                     uint32_t n_layer, int level, struct janas_ec_part *p)
{
    memset(p, 0, sizeof(*p));
    p->first = first;
    p->n_layer = n_layer;
    uint32_t ne = j->h.n_expert;
    size_t nk = (size_t)(n_layer - first) * ne;
    /* every layer not of LookAtMyQuant's: one size, its largest */
    uint64_t other = 0;
    int lamq = 0;
    for (uint32_t l = first; l < n_layer; l++) {
        if (lamq_layer(j, l)) {
            lamq = 1;
            continue;
        }
        if (j->layers[l].level_bytes[level - 1] > other)
            other = j->layers[l].level_bytes[level - 1];
    }
    /* the model's layers' experts made over larger than they are read */
    if (first == 0 && j->slot_grow > other)
        other = j->slot_grow;
    p->n_cls = 1;
    p->cls[0] = (struct janas_ec_class){
        .size = other, .keys = nk, .layer_max = nk ? ne : 0};
    if (!lamq || nk == 0)
        return 0;

    uint64_t *sz = malloc(nk * sizeof(*sz)), *v = malloc(nk * sizeof(*v));
    uint64_t *w = malloc(nk * sizeof(*w));
    uint64_t bound[JANAS_EC_MAX_CLASSES];
    if (!sz || !v || !w)
        goto fail;
    for (uint32_t l = first; l < n_layer; l++)
        for (uint32_t e = 0; e < ne; e++)
            sz[(size_t)(l - first) * ne + e] =
                lamq_layer(j, l)
                    ? round_page(janas_jns_expert_bytes(j, l, e, level))
                    : other;
    /* the distinct sizes, coarser pages until they are few enough */
    size_t d = 0;
    for (uint64_t unit = JANAS_JNS_ALIGN;; unit *= 2) {
        for (size_t k = 0; k < nk; k++)
            v[k] = (sz[k] + unit - 1) / unit * unit;
        qsort(v, nk, sizeof(*v), by_size);
        d = 0;
        for (size_t k = 0; k < nk; k++) {
            if (d && v[d - 1] == v[k]) {
                w[d - 1]++;
                continue;
            }
            v[d] = v[k];
            w[d++] = 1;
        }
        if (d <= DISTINCT_MAX)
            break;
    }
    int nc = merge_sizes(v, w, d, max_classes(), bound);
    if (nc < 0)
        goto fail;
    p->n_cls = nc;
    for (int c = 0; c < nc; c++)
        p->cls[c] = (struct janas_ec_class){.size = bound[c]};
    if (nc > 1) {
        p->key_cls = calloc((size_t)n_layer * ne, 1);
        if (!p->key_cls)
            goto fail;
    }
    for (uint32_t l = first; l < n_layer; l++) {
        uint32_t in_layer[JANAS_EC_MAX_CLASSES] = {0};
        for (uint32_t e = 0; e < ne; e++) {
            uint64_t s = sz[(size_t)(l - first) * ne + e];
            int c = 0;
            while (c + 1 < nc && p->cls[c].size < s)
                c++;
            if (p->key_cls)
                p->key_cls[(size_t)l * ne + e] = (uint8_t)c;
            p->cls[c].keys++;
            in_layer[c]++;
        }
        for (int c = 0; c < nc; c++)
            if (in_layer[c] > p->cls[c].layer_max)
                p->cls[c].layer_max = in_layer[c];
    }
    free(sz);
    free(v);
    free(w);
    return 0;
fail:
    free(sz);
    free(v);
    free(w);
    janas_ec_part_free(p);
    return -1;
}

void janas_ec_part_free(struct janas_ec_part *p)
{
    free(p->key_cls);
    p->key_cls = NULL;
}

uint64_t janas_ec_part_room(const struct janas_ec_part *p)
{
    uint64_t b = 0;
    for (int c = 0; c < p->n_cls; c++)
        b += (uint64_t)p->cls[c].keys * p->cls[c].size;
    return b;
}

uint64_t janas_ec_part_bytes(const struct janas_ec_part *p)
{
    uint64_t b = 0;
    for (int c = 0; c < p->n_cls; c++)
        b += (uint64_t)p->cls[c].n * p->cls[c].size;
    return b;
}

size_t janas_ec_part_slots(const struct janas_ec_part *p)
{
    size_t n = 0;
    for (int c = 0; c < p->n_cls; c++)
        n += p->cls[c].n;
    return n;
}

/* Of the classes that may (give: one slot less, above least; otherwise one
   more, within room), the one holding the largest share of its experts
   (give) or the smallest (take); -1 if none. */
static int pick(const struct janas_ec_part *p, const size_t *least, int give,
                uint64_t room)
{
    int best = -1;
    for (int c = 0; c < p->n_cls; c++) {
        const struct janas_ec_class *k = &p->cls[c];
        if (give ? k->n <= least[c]
                 : k->n >= k->keys || !k->size || k->size > room)
            continue;
        if (best >= 0) {
            const struct janas_ec_class *b = &p->cls[best];
            /* k->n / k->keys against b->n / b->keys */
            uint64_t x = (uint64_t)k->n * b->keys, y = (uint64_t)b->n * k->keys;
            if (give ? x <= y : x >= y)
                continue;
        }
        best = c;
    }
    return best;
}

int janas_ec_split(struct janas_ec_part *p, uint64_t budget, size_t least)
{
    uint64_t total = janas_ec_part_room(p), used = 0;
    size_t none[JANAS_EC_MAX_CLASSES] = {0}, low[JANAS_EC_MAX_CLASSES];
    /* every expert where they all fit; a class of empty slots none */
    for (int c = 0; c < p->n_cls; c++) {
        struct janas_ec_class *k = &p->cls[c];
        k->n = k->size ? k->keys : 0;
        if (budget < total && k->size) {
            double f = (double)budget / (double)total * (double)k->keys;
            k->n = f < (double)k->keys ? (size_t)f : k->keys;
        }
        used += (uint64_t)k->n * k->size;
    }
    /* the rounding of the share righted: down where it went over, then
       up a slot at a time, the class with the smallest share first */
    for (int c; used > budget && (c = pick(p, none, 1, 0)) >= 0;)
        p->cls[c].n--, used -= p->cls[c].size;
    for (int c; (c = pick(p, NULL, 0, budget - used)) >= 0;)
        p->cls[c].n++, used += p->cls[c].size;
    /* and every class at least least slots (a request's experts may all be
       of one), taken from those with the largest share */
    size_t before[JANAS_EC_MAX_CLASSES];
    for (int c = 0; c < p->n_cls; c++) {
        struct janas_ec_class *k = &p->cls[c];
        before[c] = k->n;
        low[c] = k->keys < least ? k->keys : least;
        /* slots of nothing: none to hold, and none asked for (a model
           whose every weight is resident: NVIDIA's Dory 2.0) */
        if (!k->size)
            low[c] = 0;
        if (k->n < low[c]) {
            used += (uint64_t)(low[c] - k->n) * k->size;
            k->n = low[c];
        }
    }
    for (int c; used > budget && (c = pick(p, low, 1, 0)) >= 0;)
        p->cls[c].n--, used -= p->cls[c].size;
    if (used <= budget) {
        /* and what a class gave left room for a smaller one's slot */
        for (int c; (c = pick(p, NULL, 0, budget - used)) >= 0;)
            p->cls[c].n++, used += p->cls[c].size;
        return 0;
    }
    /* not enough: the slots the budget holds, for the caller to compare */
    for (int c = 0; c < p->n_cls; c++)
        p->cls[c].n = before[c];
    return -1;
}

void janas_ec_layout_free(struct janas_ec_layout *o)
{
    janas_ec_part_free(&o->main);
    janas_ec_part_free(&o->wide);
}

static uint64_t largest(const struct janas_ec_part *p)
{
    return p->cls[p->n_cls - 1].size;
}

/*
 * The layout of janas_expert_cache_create_split (expert_cache.h): one part
 * for every layer, or the MTP block's layers apart where their experts are
 * larger than the model's and that holds more experts. The block apart is
 * one class, its slots a whole number of the model's largest.
 */
int janas_ec_layout(const struct janas_jns *j, uint32_t n_layer,
                    uint32_t n_main, int level, uint64_t budget,
                    struct janas_ec_layout *o, char *err, size_t err_len)
{
    size_t least = j->h.n_expert_used;
    memset(o, 0, sizeof(*o));
    if (janas_ec_classes(j, 0, n_layer, level, &o->main) != 0) {
        snprintf(err, err_len, "out of memory");
        return -1;
    }
    int ok = janas_ec_split(&o->main, budget, least) == 0;
    struct janas_ec_part m, w;
    if (n_main < n_layer && janas_ec_classes(j, 0, n_main, level, &m) == 0) {
        if (janas_ec_classes(j, n_main, n_layer, level, &w) == 0) {
            uint64_t mm = largest(&m), wm = largest(&w);
            size_t wkeys = (size_t)(n_layer - n_main) * j->h.n_expert;
            janas_ec_part_free(&w);
            /* the block apart: room for one request, or for all its
               experts where the budget holds every expert of both */
            uint64_t ws = mm ? (wm + mm - 1) / mm * mm : 0;
            size_t wn = wkeys < JANAS_EXPERT_CHUNK ? wkeys : JANAS_EXPERT_CHUNK;
            if (mm && budget >= janas_ec_part_room(&m) + (uint64_t)wkeys * ws)
                wn = wkeys;
            /* only where it holds more experts (all of them: in less
               memory) */
            if (wm > mm && mm && budget >= (uint64_t)wn * ws &&
                janas_ec_split(&m, budget - (uint64_t)wn * ws, least) == 0 &&
                janas_ec_part_slots(&m) + wn >= janas_ec_part_slots(&o->main)) {
                janas_ec_part_free(&o->main);
                o->main = m;
                m.key_cls = NULL;
                o->wide = (struct janas_ec_part){
                    .first = n_main, .n_layer = n_layer, .n_cls = 1};
                o->wide.cls[0] =
                    (struct janas_ec_class){.size = ws,
                                            .keys = wkeys,
                                            .n = wn,
                                            .layer_max = j->h.n_expert};
                ok = 1;
            }
        }
        janas_ec_part_free(&m);
    }
    if (!ok) {
        snprintf(err, err_len, "budget below one layer of experts");
        janas_ec_layout_free(o);
        return -1;
    }
    return 0;
}
