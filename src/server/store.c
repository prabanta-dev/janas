/* SPDX-License-Identifier: GPL-3.0-or-later
   Copyright (C) 2026 Maurizio Cammalleri */
/*
 * store.c - what the server keeps for its clients: completions asked to be
 * stored, responses, conversations. In memory, in the order it was made,
 * each kind up to a number of documents past which the oldest go; a
 * document is JSON text, with a second text beside it for what goes with it
 * (the messages of a stored completion). With a directory, every document
 * is also written there as it changes (store_disk.c) and read back when
 * the server starts again; the memory is still where it is read from.
 */
#include "store.h"

#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "store_disk.h"

struct entry {
    char *kind, *id, *json, *aux;
    int64_t created;
    size_t size;  /* of json and aux */
    uint64_t seq; /* the order it was made in, across restarts */
    uint64_t ver; /* its version, to tell which write of it is the last */
    struct entry *prev, *next;
};

struct srv_store {
    pthread_mutex_t mu;
    struct entry *head, *tail; /* oldest first */
    size_t cap;
    struct srv_disk *disk; /* or NULL: memory only */
    uint64_t seq, ver;
    size_t bytes; /* of every document's texts */
    int warned;   /* a write failed, and it was said */
};

static void trim(struct srv_store *st, const char *kind);
static struct entry *find(struct srv_store *st, const char *kind,
                          const char *id);
static int trim_bytes(struct srv_store *st, struct entry *keep);

static size_t doc_size(const char *json, const char *aux)
{
    return (json ? strlen(json) : 0) + (aux ? strlen(aux) : 0);
}

static char *str_dup(const char *s)
{
    if (!s)
        return NULL;
    size_t n = strlen(s);
    char *d = malloc(n + 1);
    if (d)
        memcpy(d, s, n + 1);
    return d;
}

struct srv_store *srv_store_new(size_t cap)
{
    struct srv_store *st = calloc(1, sizeof(*st));
    if (!st)
        return NULL;
    pthread_mutex_init(&st->mu, NULL);
    st->cap = cap ? cap : 1000;
    return st;
}

/* Under st->mu. A document that cannot be written stays in memory; the
   first failure is said, not every one. */

/* A document written to the disk out of st->mu, then put in place under
   it if it is still the document's last version: a document of 64 MiB
   written and synced under the lock stalled every request on the store
   (review of 15 Dec 2026, D15). Called without st->mu. */
static void save_outside(struct srv_store *st, const char *kind, const char *id,
                         uint64_t ver, uint64_t seq, int64_t created,
                         const char *json, const char *aux)
{
    if (!st->disk || !srv_disk_name_ok(kind) || !srv_disk_name_ok(id))
        return;
    char tmp[4096];
    int ok = srv_disk_stage(st->disk, kind, id, ver, seq, created, json, aux,
                            tmp, sizeof tmp) == 0;
    pthread_mutex_lock(&st->mu);
    struct entry *e = ok ? find(st, kind, id) : NULL;
    if (e && e->ver == ver)
        ok = srv_disk_commit(st->disk, kind, id, tmp) == 0;
    else if (ok)
        unlink(tmp); /* a later version, or deleted meanwhile */
    if (!ok && !st->warned) {
        st->warned = 1;
        fprintf(stderr,
                "janas-server: cannot write %s %s to the store's directory: "
                "kept in memory only\n",
                kind, id);
    }
    pthread_mutex_unlock(&st->mu);
}

static void unsave(struct srv_store *st, const struct entry *e)
{
    if (st->disk)
        srv_disk_remove(st->disk, e->kind, e->id);
}

static void entry_free(struct entry *e)
{
    free(e->kind);
    free(e->id);
    free(e->json);
    free(e->aux);
    free(e);
}

static void link_entry(struct srv_store *st, struct entry *e)
{
    e->prev = st->tail;
    e->next = NULL;
    if (st->tail)
        st->tail->next = e;
    else
        st->head = e;
    st->tail = e;
    st->bytes += e->size;
}

static void unlink_entry(struct srv_store *st, struct entry *e)
{
    st->bytes -= e->size;
    if (e->prev)
        e->prev->next = e->next;
    else
        st->head = e->next;
    if (e->next)
        e->next->prev = e->prev;
    else
        st->tail = e->prev;
}

void srv_store_free(struct srv_store *st)
{
    if (!st)
        return;
    for (struct entry *e = st->head; e;) {
        struct entry *nx = e->next;
        entry_free(e);
        e = nx;
    }
    srv_disk_close(st->disk);
    pthread_mutex_destroy(&st->mu);
    free(st);
}

/* the documents read back, before they are put in order */
struct loaded {
    struct entry **e;
    size_t n, cap;
};

static int take(void *arg, const char *kind, const char *id, uint64_t seq,
                int64_t created, char *json, char *aux)
{
    struct loaded *l = arg;
    struct entry *e = calloc(1, sizeof(*e));
    if (l->n == l->cap) {
        size_t cap = l->cap ? 2 * l->cap : 256;
        struct entry **t = realloc(l->e, cap * sizeof(*t));
        if (!t) {
            free(e);
            e = NULL;
        } else {
            l->e = t;
            l->cap = cap;
        }
    }
    if (!e || !(e->kind = str_dup(kind)) || !(e->id = str_dup(id))) {
        if (e)
            free(e->kind);
        free(e);
        free(json);
        free(aux);
        return 1;
    }
    e->json = json;
    e->aux = aux;
    e->size = doc_size(json, aux);
    e->seq = seq;
    e->created = created;
    l->e[l->n++] = e;
    return 0;
}

static int by_seq(const void *a, const void *b)
{
    const struct entry *x = *(struct entry *const *)a,
                       *y = *(struct entry *const *)b;
    return x->seq < y->seq ? -1 : x->seq > y->seq;
}

struct srv_store *srv_store_open(size_t cap, const char *dir, char *err,
                                 size_t err_len)
{
    struct srv_store *st = srv_store_new(cap);
    if (!st) {
        snprintf(err, err_len, "out of memory");
        return NULL;
    }
    if (!dir)
        return st;
    if (!(st->disk = srv_disk_open(dir, err, err_len))) {
        srv_store_free(st);
        return NULL;
    }
    struct loaded l = {0};
    int skipped = srv_disk_load(st->disk, take, &l);
    if (l.n) /* none: l.e is NULL, which qsort may not be given */
        qsort(l.e, l.n, sizeof(*l.e), by_seq);
    for (size_t i = 0; i < l.n; i++) {
        struct entry *e = l.e[i];
        link_entry(st, e);
        if (e->seq > st->seq)
            st->seq = e->seq;
    }
    /* a smaller cap than the last run's: the oldest go now, kind by kind
       (the server has a handful of kinds) */
    char *kinds[32];
    int nk = 0;
    for (size_t i = 0; i < l.n && nk < 32; i++) {
        int seen = 0;
        for (int k = 0; k < nk && !seen; k++)
            seen = !strcmp(kinds[k], l.e[i]->kind);
        if (!seen && (kinds[nk] = str_dup(l.e[i]->kind)))
            nk++;
    }
    free(l.e);
    for (int k = 0; k < nk; k++) {
        trim(st, kinds[k]);
        free(kinds[k]);
    }
    trim_bytes(st, NULL);
    if (skipped)
        fprintf(stderr,
                "janas-server: %d unreadable files in %s left as they are\n",
                skipped, dir);
    return st;
}

size_t srv_store_count(struct srv_store *st)
{
    pthread_mutex_lock(&st->mu);
    size_t n = 0;
    for (struct entry *e = st->head; e; e = e->next)
        n++;
    pthread_mutex_unlock(&st->mu);
    return n;
}

static void unlink_entry(struct srv_store *st, struct entry *e);
static void entry_free(struct entry *e);

/* Past the cap, the oldest of the kind go. Under st->mu. */
static void trim(struct srv_store *st, const char *kind)
{
    size_t count = 0;
    for (struct entry *x = st->head; x; x = x->next)
        count += !strcmp(x->kind, kind);
    for (struct entry *x = st->head; x && count > st->cap;) {
        struct entry *nx = x->next;
        if (!strcmp(x->kind, kind)) {
            unlink_entry(st, x);
            unsave(st, x);
            entry_free(x);
            count--;
        }
        x = nx;
    }
}

/* Past SRV_STORE_MAX bytes, the oldest go but keep - of keep's own kind
   only: a client storing responses dropped everyone's assistants, threads
   and batches (review of 15 Dec 2026, D16). Still past it, keep goes too:
   -1. Without keep (the load), the oldest of any kind. Under st->mu. */
static int trim_bytes(struct srv_store *st, struct entry *keep)
{
    for (struct entry *x = st->head; x && st->bytes > SRV_STORE_MAX;) {
        struct entry *nx = x->next;
        if (x != keep && (!keep || !strcmp(x->kind, keep->kind))) {
            unlink_entry(st, x);
            unsave(st, x);
            entry_free(x);
        }
        x = nx;
    }
    if (keep && st->bytes > SRV_STORE_MAX) {
        unlink_entry(st, keep);
        unsave(st, keep);
        entry_free(keep);
        return -1;
    }
    return 0;
}

static struct entry *find(struct srv_store *st, const char *kind,
                          const char *id)
{
    for (struct entry *e = st->head; e; e = e->next)
        if (!strcmp(e->id, id) && !strcmp(e->kind, kind))
            return e;
    return NULL;
}

int srv_store_put(struct srv_store *st, const char *kind, const char *id,
                  int64_t created, const char *json, const char *aux)
{
    if (doc_size(json, aux) > SRV_STORE_DOC_MAX)
        return -3;
    struct entry *e = calloc(1, sizeof(*e));
    if (!e)
        return -1;
    e->kind = str_dup(kind);
    e->id = str_dup(id);
    e->json = str_dup(json);
    e->aux = str_dup(aux);
    e->created = created;
    e->size = doc_size(json, aux);
    if (!e->kind || !e->id || !e->json || (aux && !e->aux)) {
        entry_free(e);
        return -1;
    }
    pthread_mutex_lock(&st->mu);
    struct entry *old = find(st, kind, id);
    if (old) {
        unlink_entry(st, old);
        entry_free(old);
    }
    e->seq = ++st->seq;
    e->ver = ++st->ver;
    uint64_t seq = e->seq, ver = e->ver;
    link_entry(st, e);
    trim(st, kind);
    int full = trim_bytes(st, e);
    pthread_mutex_unlock(&st->mu);
    if (!full) /* the caller's texts, the entry's own may change meanwhile */
        save_outside(st, kind, id, ver, seq, created, json, aux);
    return full ? -4 : 0;
}

int srv_store_get(struct srv_store *st, const char *kind, const char *id,
                  char **json, char **aux)
{
    pthread_mutex_lock(&st->mu);
    struct entry *e = find(st, kind, id);
    int rc = -1;
    if (e) {
        char *j = json ? str_dup(e->json) : NULL;
        char *a = aux ? str_dup(e->aux) : NULL;
        if ((!json || j) && (!aux || a || !e->aux)) {
            if (json)
                *json = j;
            if (aux)
                *aux = a;
            rc = 0;
        } else {
            free(j);
            free(a);
            rc = -2;
        }
    }
    pthread_mutex_unlock(&st->mu);
    return rc;
}

int srv_store_update(struct srv_store *st, const char *kind, const char *id,
                     const char *json, const char *aux)
{
    char *j = str_dup(json), *a = str_dup(aux);
    int rc = -1;
    if ((json && !j) || (aux && !a)) {
        free(j);
        free(a);
        return -2;
    }
    char *sj = NULL, *sa = NULL;
    uint64_t ver = 0, seq = 0;
    int64_t created = 0;
    pthread_mutex_lock(&st->mu);
    struct entry *e = find(st, kind, id);
    if (e && doc_size(j ? j : e->json, a ? a : e->aux) > SRV_STORE_DOC_MAX)
        rc = -3;
    else if (e) {
        st->bytes -= e->size;
        if (j) {
            free(e->json);
            e->json = j;
            j = NULL;
        }
        if (a) {
            free(e->aux);
            e->aux = a;
            a = NULL;
        }
        e->size = doc_size(e->json, e->aux);
        st->bytes += e->size;
        e->ver = ++st->ver;
        ver = e->ver;
        seq = e->seq;
        created = e->created;
        rc = trim_bytes(st, e) ? -4 : 0;
        if (rc == 0) { /* copies, written below out of the lock */
            sj = str_dup(e->json);
            sa = str_dup(e->aux);
        }
    }
    pthread_mutex_unlock(&st->mu);
    if (rc == 0 && sj)
        save_outside(st, kind, id, ver, seq, created, sj, sa);
    free(sj);
    free(sa);
    free(j);
    free(a);
    return rc;
}

int srv_store_del(struct srv_store *st, const char *kind, const char *id)
{
    pthread_mutex_lock(&st->mu);
    struct entry *e = find(st, kind, id);
    if (e) {
        unlink_entry(st, e);
        unsave(st, e);
        entry_free(e);
    }
    pthread_mutex_unlock(&st->mu);
    return e ? 0 : -1;
}

size_t srv_store_list(struct srv_store *st, const char *kind, char ***ids)
{
    *ids = NULL;
    pthread_mutex_lock(&st->mu);
    size_t n = 0;
    for (struct entry *e = st->head; e; e = e->next)
        n += !strcmp(e->kind, kind);
    char **out = n ? calloc(n, sizeof(char *)) : NULL;
    size_t w = 0;
    for (struct entry *e = st->head; out && e; e = e->next)
        if (!strcmp(e->kind, kind) && (out[w] = str_dup(e->id)))
            w++;
    pthread_mutex_unlock(&st->mu);
    *ids = out;
    return w;
}

void srv_store_list_free(char **ids, size_t n)
{
    for (size_t i = 0; i < n; i++)
        free(ids[i]);
    free(ids);
}
