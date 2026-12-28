/* SPDX-License-Identifier: GPL-3.0-or-later
   Copyright (C) 2026 Maurizio Cammalleri */
/*
 * matvec.c - quantized matrix-vector product on a thread pool (see matvec.h).
 */
#include "matvec.h"
#include "common/sysinfo.h"
#include "lamq.h"
#include "quant.h"

#include <stdatomic.h>
#include <stdlib.h>
#include <string.h>

/*
 * Rows are claimed in chunks: large enough that each thread streams a long
 * contiguous run (the hardware prefetcher restarts at every jump: 16-row
 * chunks reached 44 GB/s where 256-row chunks reach 52, on 6 P-cores), small
 * enough that every thread gets about four chunks on small matrices.
 *
 * The chunk is not fixed: it is a fraction of what is left. On cores of three
 * different speeds a fixed chunk leaves everyone waiting for the last one
 * claimed - with four chunks a thread that is half the tail of the run. Taking
 * 1/(2*threads) of the remaining rows keeps the first chunks long, where the
 * prefetcher earns its keep, and ends with chunks of CHUNK_MIN, where nobody
 * waits long. Chunks of different sizes still partition the rows exactly: a
 * fetch_add publishes its own size, so [old, old+chunk) is nobody else's.
 */
#define CHUNK_MIN 16
#define CHUNK_MAX 256

/* Claims the next chunk of [0, total): returns its first row, or total when
   there is nothing left, and writes the end in *end. */
static inline size_t claim(atomic_size_t *next, size_t total, size_t div,
                           size_t *end)
{
    *end = total;
    size_t seen = atomic_load_explicit(next, memory_order_relaxed);
    if (seen >= total)
        return total;
    size_t rem = total - seen, c = rem / div;
    if (c < CHUNK_MIN)
        c = CHUNK_MIN;
    else if (c > CHUNK_MAX)
        c = CHUNK_MAX;
    c = (c + 7) / 8 * 8; /* PTQ1_P's panels: whole ones in every chunk */
    size_t g0 = atomic_fetch_add_explicit(next, c, memory_order_relaxed);
    if (g0 >= total)
        return total;
    *end = g0 + c < total ? g0 + c : total;
    return g0;
}

/*
 * A chunk's rows on many vectors are taken in pieces whose weights stay in
 * the level-2 cache while every group of eight vectors goes over them: the
 * kernels run the groups outside and the rows inside, so a chunk larger
 * than the cache was read from memory again for each group of eight - the
 * whole matrix once every eight tokens of a prompt. A piece is a quarter of
 * the cache (the rest for the vectors), a cache of 256 KB where the
 * machine does not say. Not by default: on the laptop's Core Ultra (2 MB of
 * L2) a chunk already fits and pieces of 128 KB cost 6% of a prompt (Qwen3-
 * 4B, 52.9 against 56.1 tokens/s, AVX2), and on a Ryzen 5 5500 (512 KB, a
 * prompt 2.2 times slower than llama.cpp's, issue #45) it is not measured
 * yet. JANAS_ROW_PIECE_KB=<n> takes pieces of n KB, -1 a quarter of the
 * L2, 0 or unset the chunk whole.
 */
static size_t row_piece_bytes(void)
{
    static _Atomic size_t bytes; /* 0: not yet known */
    size_t b = atomic_load_explicit(&bytes, memory_order_relaxed);
    if (b)
        return b;
    const char *e = getenv("JANAS_ROW_PIECE_KB");
    if (e && atoi(e) < 0) {
        size_t l2 = janas_l2_bytes();
        b = (l2 ? l2 : (size_t)256 << 10) / 4;
    } else {
        b = e && atoi(e) > 0 ? (size_t)atoi(e) << 10 : SIZE_MAX;
    }
    atomic_store_explicit(&bytes, b, memory_order_relaxed);
    return b;
}

struct matvec_job {
    const struct janas_block_q4k *w;
    const struct janas_block_q8k *x;
    float *y;
    size_t rows;
    size_t nb;  /* blocks per row */
    size_t div; /* the chunk is 1/div of the rows still to claim */
    atomic_size_t next;
};

static void matvec_worker(void *arg, int tid, int n_threads)
{
    (void)tid;
    (void)n_threads;
    struct matvec_job *job = arg;
    for (;;) {
        size_t r1;
        size_t r0 = claim(&job->next, job->rows, job->div, &r1);
        if (r0 >= job->rows)
            break;
        for (size_t r = r0; r < r1; r++)
            job->y[r] = janas_q4k_dot(job->w + r * job->nb, job->x, job->nb);
    }
}

void janas_matvec_q4k(struct janas_pool *pool, const struct janas_block_q4k *w,
                      size_t rows, size_t cols, const struct janas_block_q8k *x,
                      float *y)
{
    struct matvec_job job = {
        .w = w, .x = x, .y = y, .rows = rows, .nb = cols / JANAS_QK};
    job.div = (size_t)janas_pool_active(pool) * 2;
    atomic_init(&job.next, 0);
    janas_pool_run(pool, matvec_worker, &job);
}

struct group_job {
    const struct janas_matvec_task *tasks;
    size_t n;
    size_t *first_row; /* first global row of each task, n + 1 entries */
    size_t div;        /* the chunk is 1/div of the rows still to claim */
    atomic_size_t next;
};

static void group_worker(void *arg, int tid, int n_threads)
{
    (void)tid;
    (void)n_threads;
    struct group_job *job = arg;
    size_t total = job->first_row[job->n];
    size_t t = 0;
    for (;;) {
        size_t g1;
        size_t g0 = claim(&job->next, total, job->div, &g1);
        if (g0 >= total)
            break;
        /* a thread's claims grow, whatever the size: the task index only
           goes forward. A claim may span tasks: each part with its task's
           sizes worked out once, and on one vector all its rows in one
           call (janas_dot_rows) */
        while (g0 < g1) {
            while (job->first_row[t + 1] <= g0)
                t++;
            const struct janas_matvec_task *k = &job->tasks[t];
            size_t r0 = g0 - job->first_row[t];
            size_t end =
                job->first_row[t + 1] < g1 ? job->first_row[t + 1] : g1;
            size_t nr = end - g0;
            /* a row may end inside a group of 256 (janas_dot_rows_n) */
            size_t nb = k->cols / JANAS_QK, tail = k->cols % JANAS_QK;
            size_t row_bytes = janas_qtype_row_bytes(k->type, k->cols);
            const char *w0 = (const char *)k->w + r0 * row_bytes;
            size_t nv = k->n_vec ? k->n_vec : 1;
            size_t xs = k->x_stride ? k->x_stride : nb + (tail != 0);
            size_t ys = k->y_stride ? k->y_stride : k->rows;
            if (k->type == JANAS_Q6_K_P) {
                size_t pb = nb * JANAS_Q6KP_PLANE;
                /* eight rows at a time as tiles, where they serve */
                const uint8_t *pl1 = k->plane[0], *pl0 = k->plane[1];
                size_t r8 = janas_q6k_tile_rows(
                    k->type, w0, row_bytes, pl1 ? pl1 + r0 * pb : NULL,
                    pl0 ? pl0 + r0 * pb : NULL, pb, k->x, xs, nv, nb, nr,
                    k->y + r0, ys);
                for (size_t r = r0 + r8; r < r0 + nr; r++) {
                    const void *row = (const char *)k->w + r * row_bytes;
                    const uint8_t *p1 =
                        k->plane[0] ? (const uint8_t *)k->plane[0] + r * pb
                                    : NULL;
                    const uint8_t *p0 =
                        k->plane[1] ? (const uint8_t *)k->plane[1] + r * pb
                                    : NULL;
                    janas_q6kp_dot_multi(row, p1, p0, k->x, xs, nv, nb,
                                         k->y + r, ys);
                }
            } else if (tail && nv == 1) {
                janas_dot_rows_n(k->type, w0, row_bytes, k->x, k->cols, nr,
                                 k->y + r0);
            } else if (tail) {
                janas_dot_multi_rows_n(k->type, w0, row_bytes, k->x, xs, nv,
                                       k->cols, nr, k->y + r0, ys);
            } else if (nv == 1) {
                janas_dot_rows(k->type, w0, row_bytes, k->x, nb, nr, k->y + r0);
            } else {
                size_t piece = row_piece_bytes() / row_bytes;
                if (nv <= 8 || piece < 1)
                    piece = nv <= 8 ? nr : 1;
                for (size_t i = 0; i < nr; i += piece)
                    janas_dot_multi_rows(
                        k->type, w0 + i * row_bytes, row_bytes, k->x, xs, nv,
                        nb, nr - i < piece ? nr - i : piece, k->y + r0 + i, ys);
            }
            g0 = end;
        }
    }
}

/* A product of LookAtMyQuant's (lamq.h): its input back to floats from
   Q8_K (the precision of the bf16 activations its runtime gives), the
   product with its rotations on the pool, the outputs at their stride. */
static void lamq_task(struct janas_pool *pool,
                      const struct janas_matvec_task *t)
{
    const struct janas_lamq_hdr *b = t->w;
    size_t nb = (t->cols + JANAS_QK - 1) / JANAS_QK,
           xs = t->x_stride ? t->x_stride : nb,
           ys = t->y_stride ? t->y_stride : t->rows,
           nv = t->n_vec ? t->n_vec : 1; /* zero means one, as matvec.h
                                            says (#11) */
    float *x = malloc(nv * (nb * JANAS_QK + t->rows) * sizeof(float));
    if (!x)
        abort();
    float *y = x + nv * nb * JANAS_QK;
    for (size_t v = 0; v < nv; v++)
        for (size_t k = 0; k < nb; k++) {
            const struct janas_block_q8k *q = t->x + v * xs + k;
            float *o = x + v * t->cols + k * JANAS_QK;
            size_t w = t->cols - k * JANAS_QK < JANAS_QK
                           ? t->cols - k * JANAS_QK
                           : JANAS_QK;
            for (size_t i = 0; i < w; i++)
                o[i] = q->d * (float)q->qs[i];
        }
    janas_lamq_matvec(b, pool, x, y, (uint32_t)nv);
    for (size_t v = 0; v < nv; v++)
        memcpy(t->y + v * ys, y + v * t->rows, t->rows * sizeof(float));
    free(x);
}

/* Several products of LookAtMyQuant's in their own formats (a layer's
   experts) in one pool dispatch: the inputs rotated first, then the rows of
   all of them handed out by one counter, then the outputs turned back - a
   dispatch each paid the pool's synchronisation and the rotations sixteen
   times a layer. */
struct lamq_group_job {
    const struct janas_matvec_task *const *t;
    float **xr, **y;
    size_t n, first[65];
    atomic_size_t next;
};

#define LAMQ_CHUNK 32 /* rows an item */

static void lamq_group_worker(void *arg, int tid, int n_threads)
{
    (void)tid;
    (void)n_threads;
    struct lamq_group_job *j = arg;
    size_t total = j->first[j->n];
    for (;;) {
        size_t it = atomic_fetch_add(&j->next, 1);
        if (it >= total)
            return;
        size_t k = 0;
        while (j->first[k + 1] <= it)
            k++;
        const struct janas_matvec_task *t = j->t[k];
        uint32_t r0 = (uint32_t)((it - j->first[k]) * LAMQ_CHUNK),
                 r1 = r0 + LAMQ_CHUNK < t->rows ? r0 + LAMQ_CHUNK
                                                : (uint32_t)t->rows;
        janas_lamq_rows(t->w, j->xr[k], j->y[k], r0, r1, (uint32_t)t->n_vec);
    }
}

static void lamq_group(struct janas_pool *pool,
                       const struct janas_matvec_task *const *t, size_t n)
{
    struct lamq_group_job j = {.t = t, .n = n};
    float *xr[64], *y[64];
    j.xr = xr, j.y = y;
    j.first[0] = 0;
    for (size_t k = 0; k < n; k++) {
        const struct janas_lamq_hdr *b = t[k]->w;
        size_t nb = (t[k]->cols + JANAS_QK - 1) / JANAS_QK,
               xs = t[k]->x_stride ? t[k]->x_stride : nb,
               nv = t[k]->n_vec ? t[k]->n_vec : 1;
        float *x = malloc(nv * (2 * t[k]->cols + t[k]->rows) * sizeof(float));
        if (!x)
            abort();
        xr[k] = x + nv * t[k]->cols;
        y[k] = xr[k] + nv * t[k]->cols;
        for (size_t v = 0; v < nv; v++)
            for (size_t c = 0; c < nb; c++) {
                const struct janas_block_q8k *q = t[k]->x + v * xs + c;
                float *o = x + v * t[k]->cols + c * JANAS_QK;
                size_t w = t[k]->cols - c * JANAS_QK < JANAS_QK
                               ? t[k]->cols - c * JANAS_QK
                               : JANAS_QK;
                for (size_t i = 0; i < w; i++)
                    o[i] = q->d * (float)q->qs[i];
            }
        janas_lamq_prepare(b, x, xr[k], (uint32_t)nv);
        j.first[k + 1] =
            j.first[k] + (t[k]->rows + LAMQ_CHUNK - 1) / LAMQ_CHUNK;
    }
    atomic_init(&j.next, 0);
    janas_pool_run(pool, lamq_group_worker, &j);
    for (size_t k = 0; k < n; k++) {
        size_t ys = t[k]->y_stride ? t[k]->y_stride : t[k]->rows;
        janas_lamq_finish(t[k]->w, y[k], (uint32_t)t[k]->n_vec);
        for (size_t v = 0; v < t[k]->n_vec; v++)
            memcpy(t[k]->y + v * ys, y[k] + v * t[k]->rows,
                   t[k]->rows * sizeof(float));
        free(xr[k] - t[k]->n_vec * t[k]->cols);
    }
}

void janas_matvec_q4k_group(struct janas_pool *pool,
                            const struct janas_matvec_task *tasks, size_t n)
{
    /* LookAtMyQuant's products apart, one by one; the others together */
    size_t n_lamq = 0;
    for (size_t i = 0; i < n; i++)
        n_lamq += tasks[i].type == JANAS_LAMQ;
    if (n_lamq) {
        struct janas_matvec_task *rest =
            n_lamq < n ? malloc((n - n_lamq) * sizeof(*rest)) : NULL;
        size_t nr = 0;
        if (n_lamq < n && !rest)
            abort();
        const struct janas_matvec_task *own[64];
        size_t no = 0;
        for (size_t i = 0; i < n; i++)
            if (tasks[i].type != JANAS_LAMQ)
                rest[nr++] = tasks[i];
            else if (janas_lamq_fast_of(tasks[i].w) || no == 64)
                lamq_task(pool, &tasks[i]); /* a dense one: its Q8_0 copy */
            else
                own[no++] = &tasks[i];
        if (no)
            lamq_group(pool, own, no);
        if (nr)
            janas_matvec_q4k_group(pool, rest, nr);
        free(rest);
        return;
    }
    size_t first_row_small[65];
    size_t *first_row = first_row_small;
    if (n + 1 > sizeof(first_row_small) / sizeof(first_row_small[0])) {
        first_row = malloc((n + 1) * sizeof(size_t));
        if (!first_row)
            abort();
    }
    first_row[0] = 0;
    for (size_t i = 0; i < n; i++)
        first_row[i + 1] = first_row[i] + tasks[i].rows;

    struct group_job job = {.tasks = tasks, .n = n, .first_row = first_row};
    job.div = (size_t)janas_pool_active(pool) * 2;
    atomic_init(&job.next, 0);
    janas_pool_run(pool, group_worker, &job);
    if (first_row != first_row_small)
        free(first_row);
}
