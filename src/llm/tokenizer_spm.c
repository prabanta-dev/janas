/* SPDX-License-Identifier: GPL-3.0-or-later
   Copyright (C) 2026 Maurizio Cammalleri */
/*
 * tokenizer_spm.c - SentencePiece's BPE by scores (see tokenizer_spm.h).
 *
 * The symbols are stretches of the text, at first one character each, in
 * a linked list; the pairs that would make a token wait in a heap. A pair
 * on the heap goes stale when one of its symbols merges with another
 * neighbour: it is known by its length, which is no longer the two
 * symbols' together, and dropped when it comes up.
 */
#include "tokenizer_spm.h"

#include <stdlib.h>

struct pair {
    float score;
    uint32_t left; /* the left symbol; the right one is its next */
    uint32_t size; /* bytes of the two together, when it was found */
};

struct spm {
    const void *vocab;
    janas_spm_find find;
    const float *score;
    const unsigned char *s;
    uint32_t *at, *n; /* a symbol's first byte and length; 0: merged away */
    int32_t *prev, *next;
    struct pair *heap;
    size_t n_heap;
};

/* a goes before b: the higher score, then the one further left */
static int before(struct pair a, struct pair b)
{
    return a.score > b.score || (a.score == b.score && a.left < b.left);
}

static void heap_push(struct spm *w, struct pair p)
{
    size_t i = w->n_heap++;
    while (i > 0 && before(p, w->heap[(i - 1) / 2])) {
        w->heap[i] = w->heap[(i - 1) / 2];
        i = (i - 1) / 2;
    }
    w->heap[i] = p;
}

static struct pair heap_pop(struct spm *w)
{
    struct pair top = w->heap[0], last = w->heap[--w->n_heap];
    size_t i = 0;
    for (;;) {
        size_t c = 2 * i + 1;
        if (c >= w->n_heap)
            break;
        if (c + 1 < w->n_heap && before(w->heap[c + 1], w->heap[c]))
            c++;
        if (!before(w->heap[c], last))
            break;
        w->heap[i] = w->heap[c];
        i = c;
    }
    w->heap[i] = last;
    return top;
}

/* The pair of two neighbours on the heap, if their texts make a token. */
static void try_pair(struct spm *w, int32_t left, int32_t right)
{
    if (left < 0 || right < 0)
        return;
    uint32_t size = w->n[left] + w->n[right];
    int32_t id = w->find(w->vocab, (const char *)w->s + w->at[left], size);
    if (id >= 0)
        heap_push(w, (struct pair){w->score[id], (uint32_t)left, size});
}

/* The length of the UTF-8 sequence led by byte c, at most n. */
static size_t lead_len(unsigned char c, size_t n)
{
    size_t k = c < 0xC0 ? 1 : c < 0xE0 ? 2 : c < 0xF0 ? 3 : 4;
    return k < n ? k : n;
}

static void put(int32_t id, int32_t *out, size_t max, long *count)
{
    if ((size_t)*count < max)
        out[*count] = id;
    (*count)++;
}

int janas_spm_encode(const void *vocab, janas_spm_find find, const float *score,
                     const int32_t *byte_id, const unsigned char *s, size_t len,
                     int32_t *out, size_t max, long *count)
{
    if (!len)
        return 0;
    struct spm w = {.vocab = vocab, .find = find, .score = score, .s = s};
    w.at = malloc(2 * len * sizeof(uint32_t));
    w.prev = malloc(2 * len * sizeof(int32_t));
    /* every merge takes a symbol away and adds two pairs at most: the
       first ones and those are never more than three a symbol */
    w.heap = malloc(3 * len * sizeof(struct pair));
    if (!w.at || !w.prev || !w.heap) {
        free(w.at);
        free(w.prev);
        free(w.heap);
        return -1;
    }
    w.n = w.at + len;
    w.next = w.prev + len;
    size_t ns = 0;
    for (size_t b = 0; b < len; ns++) {
        size_t l = lead_len(s[b], len - b);
        w.at[ns] = (uint32_t)b;
        w.n[ns] = (uint32_t)l;
        b += l;
    }
    for (size_t i = 0; i < ns; i++) {
        w.prev[i] = (int32_t)i - 1;
        w.next[i] = i + 1 < ns ? (int32_t)i + 1 : -1;
    }
    for (size_t i = 0; i + 1 < ns; i++)
        try_pair(&w, (int32_t)i, (int32_t)i + 1);
    while (w.n_heap) {
        struct pair p = heap_pop(&w);
        int32_t l = (int32_t)p.left, r = w.next[l];
        if (!w.n[l] || r < 0 || w.n[l] + w.n[r] != p.size)
            continue; /* stale */
        w.n[l] += w.n[r];
        w.n[r] = 0;
        w.next[l] = w.next[r];
        if (w.next[r] >= 0)
            w.prev[w.next[r]] = l;
        try_pair(&w, w.prev[l], l);
        try_pair(&w, l, w.next[l]);
    }
    for (int32_t i = 0; i >= 0; i = w.next[i]) {
        const unsigned char *p = s + w.at[i];
        int32_t id = find(vocab, (const char *)p, w.n[i]);
        if (id >= 0) {
            put(id, out, max, count);
            continue;
        }
        for (uint32_t k = 0; k < w.n[i]; k++)
            put(byte_id[p[k]], out, max, count);
    }
    free(w.at);
    free(w.prev);
    free(w.heap);
    return 0;
}
