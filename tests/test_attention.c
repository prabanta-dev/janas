/* SPDX-License-Identifier: GPL-3.0-or-later
   Copyright (C) 2026 Maurizio Cammalleri */
/*
 * test_attention.c - grouped-query attention against a double-precision
 * softmax over the same eight-bit keys and values, and blocks against
 * token-by-token calls (bit for bit).
 *
 * The exact path sums in floating point: its threshold is 1e-5. The fast
 * one reads the query as sixteen-bit integers, so the scores rest on an
 * exact integer sum and the error there is that quantization, a relative
 * 3e-5; and it weighs the values with sixteen-bit integers too (7 Oct 2026),
 * whose rounding, half a step of the largest weight of a chunk, adds up over
 * its positions: with the random scores here, whose weights crowd on a few
 * positions, the worst output is 2-6e-4 off. The eight-bit keys and values
 * the reference shares already carry a relative 4e-3, so the threshold of
 * the fast path is 1e-3; on Qwen3-30B-A3B against llama.cpp (400 tokens of
 * C) the fast path gave a mean logit difference of 0.2865 against 0.2893
 * with float weights and 0.2871 exact.
 *
 * The checksum printed at the end covers every output of the run: the AVX2
 * and the AVX-VNNI paths must print the same one (JANAS_KERNELS=avx2 asks
 * for plain AVX2), since both sum the same integers.
 */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "common/catalog.h"
#include "common/pool.h"
#include "common/sysinfo.h"
#include "llm/attention.h"
#include "llm/kv_format.h"

#if defined(__x86_64__)
#include <immintrin.h>
/* the processor's own half, rounded to nearest even */
__attribute__((target("f16c"))) static uint16_t f16c_h(float f)
{
    return (uint16_t)_cvtss_sh(f, 0);
}
#endif
#include "llm/quant.h"

static int failures;
static uint64_t checksum = 0xCBF29CE484222325ull;

static void feed(const void *p, size_t n)
{
    const unsigned char *b = p;
    for (size_t i = 0; i < n; i++) {
        checksum ^= b[i];
        checksum *= 0x100000001B3ull;
    }
}

#define CHECK(cond, ...)                                                       \
    do {                                                                       \
        if (!(cond)) {                                                         \
            failures++;                                                        \
            fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__);               \
            fprintf(stderr, __VA_ARGS__);                                      \
            fputc('\n', stderr);                                               \
        }                                                                      \
    } while (0)

static uint64_t rng_state = 0x9E3779B97F4A7C15ull;

static float rndf(float lo, float hi)
{
    rng_state ^= rng_state << 13;
    rng_state ^= rng_state >> 7;
    rng_state ^= rng_state << 17;
    return lo + (hi - lo) * (float)(rng_state >> 40) / (float)(1u << 24);
}

/* not NULL: a sink a query head (janas_attn_set_sinks), for run() */
static const float *test_sinks;
/* the sink of the head reference() is called for; NAN: none */
static double ref_sink = NAN;

/* Attention of query q (one head) over positions 0 .. n_pos - 1. */
static void reference(const float *q, const int8_t *K, const float *ks,
                      const int8_t *V, const float *vs, uint32_t n_pos,
                      uint32_t hd, double *out)
{
    double *s = malloc(n_pos * sizeof(double)), mx = -INFINITY, sum = 0;
    for (uint32_t t = 0; t < n_pos; t++) {
        double d = 0;
        for (uint32_t i = 0; i < hd; i++)
            d += (double)q[i] * (double)K[(size_t)t * hd + i] * ks[t];
        s[t] = d / sqrt((double)hd);
        if (s[t] > mx)
            mx = s[t];
    }
    for (uint32_t i = 0; i < hd; i++)
        out[i] = 0;
    for (uint32_t t = 0; t < n_pos; t++) {
        double w = exp(s[t] - mx);
        sum += w;
        for (uint32_t i = 0; i < hd; i++)
            out[i] += w * (double)V[(size_t)t * hd + i] * vs[t];
    }
    if (!isnan(ref_sink)) /* one more term, with no value */
        sum += exp(ref_sink - mx);
    for (uint32_t i = 0; i < hd; i++)
        out[i] /= sum;
    free(s);
}

static void run(struct janas_pool *pool, uint32_t n_head, uint32_t n_kv,
                uint32_t hd, uint32_t n_ctx, uint32_t pos0, uint32_t n,
                int scores)
{
    struct janas_attn *a = janas_attn_create(n_head, n_kv, hd, n_ctx,
                                             janas_pool_size(pool), scores);
    size_t qd = (size_t)n_head * hd, kv = (size_t)n_kv * n_ctx * hd;
    int8_t *K = malloc(kv), *V = malloc(kv);
    size_t nsc = (size_t)n_kv * n_ctx;
    float *ks = malloc(nsc * sizeof(float)), *vs = malloc(nsc * sizeof(float));
    float *q = malloc(n * qd * sizeof(float));
    float *blk = malloc(n * qd * sizeof(float));
    float *one = malloc(qd * sizeof(float));
    double *ref = malloc(hd * sizeof(double));
    for (size_t i = 0; i < kv; i++) {
        K[i] = (int8_t)(int)(rndf(-127, 127));
        V[i] = (int8_t)(int)(rndf(-127, 127));
    }
    for (size_t i = 0; i < nsc; i++) {
        ks[i] = rndf(0.001f, 0.02f);
        vs[i] = rndf(0.001f, 0.02f);
    }
    for (size_t i = 0; i < n * qd; i++)
        q[i] = rndf(-3, 3);
    janas_attn_set_sinks(a, test_sinks);
    janas_attn_run(a, pool, q, K, ks, V, vs, n, pos0, blk);
    feed(blk, n * qd * sizeof(float));
    double worst = 0;
    int same = 1;
    uint32_t group = n_head / n_kv;
    for (uint32_t j = 0; j < n; j++) {
        janas_attn_run(a, pool, q + j * qd, K, ks, V, vs, 1, pos0 + j, one);
        if (memcmp(one, blk + j * qd, qd * sizeof(float)) != 0)
            same = 0;
        for (uint32_t h = 0; h < n_head; h++) {
            size_t base = (size_t)(h / group) * n_ctx * hd;
            size_t sb = (size_t)(h / group) * n_ctx;
            ref_sink = test_sinks ? (double)test_sinks[h] : NAN;
            reference(q + j * qd + (size_t)h * hd, K + base, ks + sb, V + base,
                      vs + sb, pos0 + j + 1, hd, ref);
            ref_sink = NAN;
            for (uint32_t i = 0; i < hd; i++) {
                double e = fabs(ref[i] - blk[j * qd + (size_t)h * hd + i]);
                if (e > worst)
                    worst = e;
            }
        }
    }
    CHECK(same,
          "heads %u/%u, pos0 %u, n %u: block differs from token by "
          "token",
          n_head, n_kv, pos0, n);
    /* the exact path keeps the float sum's own error; the fast one adds the
       sixteen-bit query's and weights' quantization (see the top) */
    int fast = janas_attn_scores_mode(a) == JANAS_ATTN_INT16;
    double limit = fast ? 1e-3 : 1e-5;
    CHECK(worst < limit, "heads %u/%u, pos0 %u, n %u, %s: error %g", n_head,
          n_kv, pos0, n, fast ? "fast" : "exact", worst);
    printf("heads %2u/%u dim %3u, positions %4u..%4u, %-5s: error %.2e, "
           "blocks %s\n",
           n_head, n_kv, hd, pos0, pos0 + n - 1, fast ? "fast" : "exact", worst,
           same ? "bit-identical" : "DIFFER");
    free(K);
    free(V);
    free(ks);
    free(vs);
    free(q);
    free(blk);
    free(one);
    free(ref);
    janas_attn_destroy(a);
}

/*
 * A span that attends both ways (a picture's tokens, janas_attn_set_last):
 * n tokens from pos0, the picture's at pic .. pic_end - 1 seeing up to its
 * end, run as the engine runs a block - JANAS_ATTN_MAX_BLOCK tokens a call,
 * the span cut by a call's end - against the reference over the positions
 * each token sees. Not fed to the checksum.
 */
static void run_both(struct janas_pool *pool, uint32_t pos0, uint32_t n,
                     uint32_t pic, uint32_t pic_end, int scores)
{
    /* the engine's choice measures from 1024 positions: room past them */
    uint32_t n_head = 16, n_kv = 2, hd = 128,
             n_ctx = scores == JANAS_ATTN_AUTO ? 4096 : 1024;
    struct janas_attn *a = janas_attn_create(n_head, n_kv, hd, n_ctx,
                                             janas_pool_size(pool), scores);
    size_t qd = (size_t)n_head * hd, kv = (size_t)n_kv * n_ctx * hd;
    size_t nsc = (size_t)n_kv * n_ctx;
    int8_t *K = malloc(kv), *V = malloc(kv);
    float *ks = malloc(nsc * sizeof(float)), *vs = malloc(nsc * sizeof(float));
    float *q = malloc(n * qd * sizeof(float)), *out = malloc(n * qd * 4);
    uint32_t *last = malloc(n * sizeof(uint32_t));
    double *ref = malloc(hd * sizeof(double));
    for (size_t i = 0; i < kv; i++) {
        K[i] = (int8_t)(int)(rndf(-127, 127));
        V[i] = (int8_t)(int)(rndf(-127, 127));
    }
    for (size_t i = 0; i < nsc; i++) {
        ks[i] = rndf(0.001f, 0.02f);
        vs[i] = rndf(0.001f, 0.02f);
    }
    for (size_t i = 0; i < n * qd; i++)
        q[i] = rndf(-3, 3);
    for (uint32_t j = 0; j < n; j++) {
        uint32_t p = pos0 + j;
        last[j] = p >= pic && p < pic_end ? pic_end - 1 : p;
    }
    for (uint32_t s = 0; s < n; s += JANAS_ATTN_MAX_BLOCK) {
        uint32_t len =
            n - s < JANAS_ATTN_MAX_BLOCK ? n - s : JANAS_ATTN_MAX_BLOCK;
        janas_attn_set_last(a, last + s);
        janas_attn_run(a, pool, q + s * qd, K, ks, V, vs, len, pos0 + s,
                       out + s * qd);
    }
    double worst = 0;
    uint32_t group = n_head / n_kv;
    for (uint32_t j = 0; j < n; j++)
        for (uint32_t h = 0; h < n_head; h++) {
            size_t base = (size_t)(h / group) * n_ctx * hd;
            size_t sb = (size_t)(h / group) * n_ctx;
            reference(q + j * qd + (size_t)h * hd, K + base, ks + sb, V + base,
                      vs + sb, last[j] + 1, hd, ref);
            for (uint32_t i = 0; i < hd; i++) {
                double e = fabs(ref[i] - out[j * qd + (size_t)h * hd + i]);
                if (e > worst)
                    worst = e;
            }
        }
    /* and the call after, causal again: set_last holds for one call */
    janas_attn_run(a, pool, q, K, ks, V, vs, 1, pos0 + n, out);
    for (uint32_t h = 0; h < n_head; h++) {
        size_t base = (size_t)(h / group) * n_ctx * hd;
        size_t sb = (size_t)(h / group) * n_ctx;
        reference(q + (size_t)h * hd, K + base, ks + sb, V + base, vs + sb,
                  pos0 + n + 1, hd, ref);
        for (uint32_t i = 0; i < hd; i++) {
            double e = fabs(ref[i] - out[(size_t)h * hd + i]);
            if (e > worst)
                worst = e;
        }
    }
    /* the sixteen-bit way (the engine's own since 16 Dec 2026) with its
       quantization's error, as in run */
    double lim = janas_attn_scores_mode(a) == JANAS_ATTN_INT16 ? 1e-3 : 1e-5;
    CHECK(worst < lim, "both ways, picture %u..%u in %u..%u: error %g", pic,
          pic_end - 1, pos0, pos0 + n - 1, worst);
    printf("both ways, picture %4u..%4u in %4u..%4u: error %.2e\n", pic,
           pic_end - 1, pos0, pos0 + n - 1, worst);
    free(K);
    free(V);
    free(ks);
    free(vs);
    free(q);
    free(out);
    free(last);
    free(ref);
    janas_attn_destroy(a);
}

/* The block again on the portable kernels (janas_attn_set_scalar): 1 if
   every output has the bits of the processor's own kernels in blk. */
static int same_scalar(struct janas_attn *a, struct janas_pool *pool,
                       const float *q, const void *K, const float *ks,
                       const void *V, const float *vs, uint32_t n,
                       uint32_t pos0, const float *blk, size_t qd)
{
    float *alt = malloc(n * qd * sizeof(float));
    janas_attn_set_scalar(a, 1);
    janas_attn_run(a, pool, q, (const int8_t *)K, ks, (const int8_t *)V, vs, n,
                   pos0, alt);
    janas_attn_set_scalar(a, 0);
    int same = memcmp(alt, blk, n * qd * sizeof(float)) == 0;
    free(alt);
    return same;
}

/*
 * Gemma 4's settings: keys and values of sixteen bits, a sliding window and
 * a score scale of 1, against a double-precision reference that sees the
 * same positions. Not fed to the checksum, which stays that of the
 * eight-bit runs.
 */
static void run16(struct janas_pool *pool, uint32_t n_head, uint32_t n_kv,
                  uint32_t hd, uint32_t n_ctx, uint32_t pos0, uint32_t n,
                  uint32_t window)
{
    struct janas_attn *a =
        janas_attn_create(n_head, n_kv, hd, n_ctx, janas_pool_size(pool),
                          JANAS_ATTN_INT16); /* the cache forces FLOAT */
    janas_attn_set_kv(a, JANAS_KVT_I16, JANAS_KVT_I16);
    janas_attn_set_window(a, window);
    janas_attn_set_scale(a, 0.02f);
    size_t qd = (size_t)n_head * hd, kv = (size_t)n_kv * n_ctx * hd;
    int16_t *K = malloc(kv * 2), *V = malloc(kv * 2);
    size_t nsc = (size_t)n_kv * n_ctx;
    float *ks = malloc(nsc * sizeof(float)), *vs = malloc(nsc * sizeof(float));
    float *q = malloc(n * qd * sizeof(float));
    float *blk = malloc(n * qd * sizeof(float));
    float *one = malloc(qd * sizeof(float));
    for (size_t i = 0; i < kv; i++) {
        K[i] = (int16_t)(int)(rndf(-32767, 32767));
        V[i] = (int16_t)(int)(rndf(-32767, 32767));
    }
    for (size_t i = 0; i < nsc; i++) {
        ks[i] = rndf(0.001f, 0.02f) / 258.0f;
        vs[i] = rndf(0.001f, 0.02f) / 258.0f;
    }
    for (size_t i = 0; i < n * qd; i++)
        q[i] = rndf(-3, 3);
    janas_attn_run(a, pool, q, (const int8_t *)K, ks, (const int8_t *)V, vs, n,
                   pos0, blk);
    double worst = 0;
    int same = 1;
    uint32_t group = n_head / n_kv;
    for (uint32_t j = 0; j < n; j++) {
        janas_attn_run(a, pool, q + j * qd, (const int8_t *)K, ks,
                       (const int8_t *)V, vs, 1, pos0 + j, one);
        if (memcmp(one, blk + j * qd, qd * sizeof(float)) != 0)
            same = 0;
        uint32_t p = pos0 + j,
                 lo = window && p + 1 > window ? p + 1 - window : 0;
        for (uint32_t h = 0; h < n_head; h++) {
            size_t base = (size_t)(h / group) * n_ctx * hd;
            size_t sb = (size_t)(h / group) * n_ctx;
            const float *qh = q + j * qd + (size_t)h * hd;
            double mx = -INFINITY, sum = 0, *sc = malloc((p + 1) * 8);
            double out[512] = {0};
            for (uint32_t t = lo; t <= p; t++) {
                double d = 0;
                for (uint32_t i = 0; i < hd; i++)
                    d += (double)qh[i] * K[base + (size_t)t * hd + i] *
                         ks[sb + t];
                sc[t] = d * 0.02;
                mx = sc[t] > mx ? sc[t] : mx;
            }
            for (uint32_t t = lo; t <= p; t++) {
                double w = exp(sc[t] - mx);
                sum += w;
                for (uint32_t i = 0; i < hd; i++)
                    out[i] += w * V[base + (size_t)t * hd + i] * vs[sb + t];
            }
            for (uint32_t i = 0; i < hd; i++) {
                double e =
                    fabs(out[i] / sum - blk[j * qd + (size_t)h * hd + i]);
                worst = e > worst ? e : worst;
            }
            free(sc);
        }
    }
    CHECK(same, "16-bit, window %u, pos0 %u, n %u: block differs", window, pos0,
          n);
    CHECK(same_scalar(a, pool, q, K, ks, V, vs, n, pos0, blk, qd),
          "16-bit, window %u, pos0 %u, n %u: the portable kernels differ",
          window, pos0, n);
    CHECK(janas_attn_scores_mode(a) == JANAS_ATTN_FLOAT,
          "16-bit keys with integer scores");
    CHECK(worst < 1e-5, "16-bit, window %u, pos0 %u, n %u: error %g", window,
          pos0, n, worst);
    printf("heads %2u/%u dim %3u, positions %4u..%4u, 16-bit, window %4u: "
           "error %.2e, blocks %s\n",
           n_head, n_kv, hd, pos0, pos0 + n - 1, window, worst,
           same ? "bit-identical" : "DIFFER");
    free(K);
    free(V);
    free(ks);
    free(vs);
    free(q);
    free(blk);
    free(one);
    janas_attn_destroy(a);
}

/*
 * The formats of kv_format.h: rows written by janas_kv_put from random
 * floats, the attention against a double-precision softmax over the same
 * rows read back by janas_kv_get (four-bit values turned back), and blocks
 * against token-by-token calls, bit for bit. Not fed to the checksum.
 */
static void run_fmt(struct janas_pool *pool, uint32_t n_head, uint32_t n_kv,
                    uint32_t hd, uint32_t n_ctx, uint32_t pos0, uint32_t n,
                    uint32_t window, int kt, int vt, int scores)
{
    struct janas_attn *a = janas_attn_create(n_head, n_kv, hd, n_ctx,
                                             janas_pool_size(pool), scores);
    janas_attn_set_kv(a, kt, vt);
    janas_attn_set_window(a, window);
    janas_attn_set_scale(a, 0.02f);
    size_t kr = janas_kv_row_bytes(kt, hd), vr = janas_kv_row_bytes(vt, hd);
    size_t rows = (size_t)n_kv * n_ctx, qd = (size_t)n_head * hd;
    uint8_t *K = malloc(rows * kr), *V = malloc(rows * vr);
    float *ks = malloc(rows * sizeof(float)),
          *vs = malloc(rows * sizeof(float));
    /* the rows as the attention will see them, in float */
    float *Kf = malloc(rows * hd * sizeof(float)),
          *Vf = malloc(rows * hd * sizeof(float));
    float *q = malloc(n * qd * sizeof(float)), *blk = malloc(n * qd * 4),
          *one = malloc(qd * 4), row[512];
    for (size_t r = 0; r < rows; r++) {
        for (uint32_t i = 0; i < hd; i++)
            row[i] = rndf(-1.5f, 1.5f);
        ks[r] = janas_kv_put(kt, row, hd, K + r * kr, NULL);
        janas_kv_get(kt, K + r * kr, ks[r], hd, Kf + r * hd);
        for (uint32_t i = 0; i < hd; i++)
            row[i] = rndf(-1.0f, 1.0f);
        vs[r] = janas_kv_put(vt, row, hd, V + r * vr, NULL);
        janas_kv_get(vt, V + r * vr, vs[r], hd, Vf + r * hd);
    }
    for (size_t i = 0; i < n * qd; i++)
        q[i] = rndf(-3, 3);
    janas_attn_run(a, pool, q, (const int8_t *)K, ks, (const int8_t *)V, vs, n,
                   pos0, blk);
    double worst = 0;
    int same = 1;
    uint32_t group = n_head / n_kv;
    for (uint32_t j = 0; j < n; j++) {
        janas_attn_run(a, pool, q + j * qd, (const int8_t *)K, ks,
                       (const int8_t *)V, vs, 1, pos0 + j, one);
        if (memcmp(one, blk + j * qd, qd * sizeof(float)) != 0)
            same = 0;
        uint32_t p = pos0 + j,
                 lo = window && p + 1 > window ? p + 1 - window : 0;
        for (uint32_t h = 0; h < n_head; h++) {
            size_t base = (size_t)(h / group) * n_ctx * hd;
            const float *qh = q + j * qd + (size_t)h * hd;
            double mx = -INFINITY, sum = 0, *sc = malloc((p + 1) * 8);
            double out[512] = {0};
            for (uint32_t t = lo; t <= p; t++) {
                double d = 0;
                for (uint32_t i = 0; i < hd; i++)
                    d += (double)qh[i] * Kf[base + (size_t)t * hd + i];
                sc[t] = d * 0.02;
                mx = sc[t] > mx ? sc[t] : mx;
            }
            for (uint32_t t = lo; t <= p; t++) {
                double w = exp(sc[t] - mx);
                sum += w;
                for (uint32_t i = 0; i < hd; i++)
                    out[i] += w * Vf[base + (size_t)t * hd + i];
            }
            for (uint32_t i = 0; i < hd; i++) {
                double e =
                    fabs(out[i] / sum - blk[j * qd + (size_t)h * hd + i]);
                worst = e > worst ? e : worst;
            }
            free(sc);
        }
    }
    /* float scores: the threshold of the exact path, a little more where
       four-bit values are turned back after the sum; the sixteen-bit query
       of eight-bit keys: the fast path's */
    double lim = janas_attn_scores_mode(a) == JANAS_ATTN_INT16 ? 1e-3
                 : vt == JANAS_KVT_Q4R                         ? 3e-5
                                                               : 1e-5;
    CHECK(same, "kv %d/%d, window %u, pos0 %u, n %u: block differs", kt, vt,
          window, pos0, n);
    /* the float scores of eight-bit keys are a diagnostic, outside the
       bits every device shares */
    if (kt != JANAS_KVT_I8 || janas_attn_scores_mode(a) == JANAS_ATTN_INT16)
        CHECK(same_scalar(a, pool, q, K, ks, V, vs, n, pos0, blk, qd),
              "kv %d/%d, window %u, pos0 %u, n %u: the portable kernels "
              "differ",
              kt, vt, window, pos0, n);
    CHECK(worst < lim, "kv %d/%d, window %u, pos0 %u, n %u: error %g", kt, vt,
          window, pos0, n, worst);
    printf("heads %2u/%u dim %3u, positions %4u..%4u, kv %d/%d, window %4u: "
           "error %.2e, blocks %s\n",
           n_head, n_kv, hd, pos0, pos0 + n - 1, kt, vt, window, worst,
           same ? "bit-identical" : "DIFFER");
    janas_attn_destroy(a);
    free(K);
    free(V);
    free(ks);
    free(vs);
    free(Kf);
    free(Vf);
    free(q);
    free(blk);
    free(one);
}

/* The conversions of kv_format.c: halves against F16C (every float of a
   wide sweep, and the edges), bfloat16 against its rule, and four-bit rows
   within half a step of their group. */
static void fmt_unit(void)
{
    int bad_h = 0, bad_b = 0;
    static const float edge[] = {
        0.0f,    -0.0f,    65504.0f, 65519.0f, 65520.0f, 1e9f,      -1e9f,
        6.1e-5f, 5.96e-8f, 2.98e-8f, 2.99e-8f, 1.0f / 3, 1.000488f, 1.0004883f};
    for (size_t i = 0; i < sizeof edge / sizeof edge[0]; i++) {
        float f = edge[i];
        uint16_t h = janas_kv_f2h(f);
        if (fabsf(f) >= 65504.0f) {
            if (h != (f < 0 ? 0xfbffu : 0x7bffu)) /* held at the largest */
                bad_h++;
            continue;
        }
#if defined(__x86_64__)
        if (__builtin_cpu_supports("f16c") && h != f16c_h(f))
            bad_h++;
#endif
        /* a normal half within its precision (below 6.1e-5 the halves
           are subnormal, steps of 6e-8: 2.99e-8 becomes 5.96e-8, rightly) */
        if (fabsf(f) >= 6.104e-5f &&
            fabsf(janas_kv_h2f(h) - f) > fabsf(f) * 1e-3f)
            bad_h++;
    }
    uint32_t x = 12345;
    for (int i = 0; i < 2000000; i++) {
        x = x * 1664525u + 1013904223u;
        float f;
        uint32_t bits = (x & 0x80000000u) | (0x33000000u + x % 0x14800000u);
        memcpy(&f, &bits, 4);
#if defined(__x86_64__)
        /* the conversion against F16C's, where the CPU has it */
        if (__builtin_cpu_supports("f16c")) {
            uint16_t h = janas_kv_f2h(f), r = f16c_h(f);
            if (fabsf(f) < 65504.0f && r != h)
                bad_h++;
        }
#endif
        uint16_t b = janas_kv_f2bf(f);
        float bf = janas_kv_bf2f(b);
        /* the nearest of the two bfloat16 around f, ties to even */
        uint32_t lo = bits & 0xffff0000u, hi = lo + 0x10000u;
        float flo, fhi;
        memcpy(&flo, &lo, 4);
        memcpy(&fhi, &hi, 4);
        double dl = fabs((double)f - flo), dh = fabs((double)fhi - f);
        float want = dl < dh   ? flo
                     : dh < dl ? fhi
                               : ((lo >> 16) & 1 ? fhi : flo);
        if (bf != want)
            bad_b++;
    }
    CHECK(!bad_h, "half conversions: %d wrong", bad_h);
    CHECK(!bad_b, "bfloat16 conversions: %d wrong", bad_b);
    /* four bits: each number back within half a step of its group, after
       the turn there and back */
    float row[256], back[256];
    double worst = 0;
    for (int r = 0; r < 200; r++) {
        for (int i = 0; i < 256; i++)
            row[i] = rndf(-2.0f, 2.0f) * (i % 37 == 0 ? 8.0f : 1.0f);
        uint8_t buf[256];
        float s = janas_kv_put(JANAS_KVT_Q4R, row, 256, buf, NULL);
        janas_kv_get(JANAS_KVT_Q4R, buf, s, 256, back);
        double e2 = 0, n2 = 0;
        for (int i = 0; i < 256; i++) {
            e2 += (double)(back[i] - row[i]) * (back[i] - row[i]);
            n2 += (double)row[i] * row[i];
        }
        double rel = sqrt(e2 / n2);
        worst = rel > worst ? rel : worst;
    }
    /* sixteen levels over a group's range: some 10% of a row's size */
    CHECK(worst < 0.15, "four-bit rows: relative error %g", worst);
    CHECK(janas_kv_row_bytes(JANAS_KVT_Q4R, 128) == 72 &&
              janas_kv_row_bytes(JANAS_KVT_Q4R, 64) == 40 &&
              janas_kv_row_bytes(JANAS_KVT_Q4R, 256) == 144,
          "four-bit rows' bytes");
    printf("formats: halves %s, bfloat16 %s, four-bit rows %.3f of a row\n",
           bad_h ? "WRONG" : "exact", bad_b ? "WRONG" : "exact", worst);
}

/* A block longer than the attention's buffers (JANAS_ATTN_MAX_BLOCK, 64)
   gives what its tokens give one by one: 70 tokens wrote past the
   sixteen-bit queries' room before 30 Dec 2026. Not fed to the checksum. */
static void long_block(struct janas_pool *pool)
{
    enum { NH = 32, NKV = 2, HD = 128, CTX = 512, POS0 = 300, N = 70 };
    struct janas_attn *a = janas_attn_create(
        NH, NKV, HD, CTX, janas_pool_size(pool), JANAS_ATTN_INT16);
    size_t qd = (size_t)NH * HD, kv = (size_t)NKV * CTX * HD;
    size_t nsc = (size_t)NKV * CTX;
    int8_t *K = malloc(kv), *V = malloc(kv);
    float *ks = malloc(nsc * sizeof(float)), *vs = malloc(nsc * sizeof(float));
    float *q = malloc(N * qd * sizeof(float));
    float *blk = malloc(N * qd * sizeof(float));
    float *one = malloc(qd * sizeof(float));
    if (!a || !K || !V || !ks || !vs || !q || !blk || !one) {
        CHECK(0, "a long block: out of memory");
        return;
    }
    for (size_t i = 0; i < kv; i++) {
        K[i] = (int8_t)(int)(rndf(-127, 127));
        V[i] = (int8_t)(int)(rndf(-127, 127));
    }
    for (size_t i = 0; i < nsc; i++) {
        ks[i] = rndf(0.001f, 0.02f);
        vs[i] = rndf(0.001f, 0.02f);
    }
    for (size_t i = 0; i < N * qd; i++)
        q[i] = rndf(-3, 3);
    janas_attn_run(a, pool, q, K, ks, V, vs, N, POS0, blk);
    int same = 1;
    for (uint32_t j = 0; j < N; j++) {
        janas_attn_run(a, pool, q + j * qd, K, ks, V, vs, 1, POS0 + j, one);
        same &= !memcmp(one, blk + j * qd, qd * sizeof(float));
    }
    CHECK(same, "a block of %d tokens differs from token by token", N);
    janas_attn_destroy(a);
    free(K);
    free(V);
    free(ks);
    free(vs);
    free(q);
    free(blk);
    free(one);
}

int main(void)
{
    /* a test that deadlocks must fail, not hold the suite for ever */
    alarm(600);
    struct janas_pool *pool = janas_pool_create(4, NULL);
    for (int i = 0; i < 2; i++) {
        int sc = i ? JANAS_ATTN_INT16 : JANAS_ATTN_FLOAT;
        run(pool, 16, 2, 256, 1024, 0, 1, sc);
        run(pool, 16, 2, 256, 1024, 0, 64, sc);
        run(pool, 16, 2, 256, 1024, 250, 17, sc); /* across a chunk boundary */
        run(pool, 16, 2, 256, 1024, 700, 5, sc);
        run(pool, 32, 4, 128, 1024, 300, 64, sc); /* qwen3moe geometry */
        run(pool, 12, 4, 64, 600, 511, 3, sc);    /* 3 heads per group */
    }
    /* a sink a head (Flint): logits from far under the scores to far over
       them, where the sink takes nearly all the weight; the blocks still
       their tokens' bits, the outputs the reference's with the sink in
       its sum */
    {
        static float sinks[32];
        for (int h = 0; h < 32; h++)
            sinks[h] = -40.0f + 6.5f * (float)h;
        test_sinks = sinks;
        printf("with a sink a head:\n");
        run(pool, 16, 2, 256, 1024, 0, 64, JANAS_ATTN_FLOAT);
        run(pool, 32, 4, 128, 1024, 300, 64, JANAS_ATTN_FLOAT);
        run(pool, 32, 4, 128, 1024, 300, 64, JANAS_ATTN_INT16);
        run(pool, 12, 4, 64, 600, 511, 3, JANAS_ATTN_FLOAT);
        test_sinks = NULL;
    }
    run16(pool, 16, 8, 256, 1024, 0, 64, 0);
    run16(pool, 16, 8, 256, 2048, 700, 64, 256); /* a window of 256 */
    run16(pool, 16, 1, 512, 1024, 250, 17, 0);   /* Gemma 4's full layers */
    run16(pool, 16, 8, 256, 2048, 1030, 5, 1024);
    run_both(pool, 200, 100, 230, 290, JANAS_ATTN_FLOAT); /* across a call
                                                             and a chunk */
    run_both(pool, 0, 64, 0, 64, JANAS_ATTN_FLOAT);       /* the whole call */
    run_both(pool, 500, 200, 510, 690, JANAS_ATTN_FLOAT); /* over three */
    /* the engine's choice, measured at its first call in a cache folder
       of its own: that call's span still both ways (the measures took the
       caller's last positions before 16 Dec 2026) */
    {
        char cd[512];
        const char *home = getenv("HOME");
        snprintf(cd, sizeof cd, "%s/tmp/janas-test-attn-%d", home ? home : ".",
                 (int)getpid());
        janas_mkdirs(cd);
        setenv("JANAS_CACHE_DIR", cd, 1);
        run_both(pool, 0, 64, 0, 64, JANAS_ATTN_AUTO);
        char f[600];
        snprintf(f, sizeof f, "%s/attn.txt", cd);
        remove(f);
        remove(cd);
        unsetenv("JANAS_CACHE_DIR");
    }
    /* the engine's own choice past 1024 positions with a measure on file
       that took the sixteen-bit query for single tokens from 1024 and for
       blocks from 2048 (an entry the calibration wrote on this laptop):
       a block at 1500 went float and its tokens alone int16 - the drafts
       could change the text (review of 15 Dec 2026, C1). One way now,
       the file not read */
    {
        char cd[512], f[600], cpu[128];
        const char *home = getenv("HOME");
        snprintf(cd, sizeof cd, "%s/tmp/janas-test-attn1-%d", home ? home : ".",
                 (int)getpid());
        janas_mkdirs(cd);
        setenv("JANAS_CACHE_DIR", cd, 1);
        janas_cpu_name(cpu, sizeof cpu);
        for (char *c = cpu; *c; c++)
            if (*c == ' ' || *c == '\t')
                *c = '_';
        snprintf(f, sizeof f, "%s/attn.txt", cd);
        FILE *af = fopen(f, "w");
        if (af) {
            fprintf(af, "%s|%d|%u/%u/%u|%u|%u 1024 2048\n", cpu,
                    janas_pool_size(pool), 32u, 8u, 128u, 0u, 4096u);
            fclose(af);
        }
        run(pool, 32, 8, 128, 4096, 1500, 64, JANAS_ATTN_AUTO);
        remove(f);
        remove(cd);
        unsetenv("JANAS_CACHE_DIR");
    }
    fmt_unit();
    static const int kinds[][2] = {{JANAS_KVT_F16, JANAS_KVT_F16},
                                   {JANAS_KVT_BF16, JANAS_KVT_BF16},
                                   {JANAS_KVT_I8, JANAS_KVT_Q4R}};
    for (size_t k = 0; k < sizeof kinds / sizeof kinds[0]; k++)
        for (int i = 0; i < 2; i++) {
            int sc = i ? JANAS_ATTN_INT16 : JANAS_ATTN_FLOAT;
            int kt = kinds[k][0], vt = kinds[k][1];
            run_fmt(pool, 16, 2, 256, 1024, 0, 64, 0, kt, vt, sc);
            run_fmt(pool, 16, 2, 256, 1024, 250, 17, 0, kt, vt, sc);
            run_fmt(pool, 32, 4, 128, 1024, 300, 64, 0, kt, vt, sc);
            run_fmt(pool, 16, 8, 256, 2048, 700, 64, 256, kt, vt, sc);
            run_fmt(pool, 16, 1, 512, 1024, 250, 17, 0, kt, vt, sc);
        }
    long_block(pool); /* last: it draws random numbers of its own */
    janas_pool_destroy(pool);
    if (failures) {
        fprintf(stderr, "%d failures\n", failures);
        return 1;
    }
    printf("test_attention: ok (%s, checksum %016llx)\n",
           janas_use_vnni() == 2 ? "avx512-vnni"
           : janas_use_vnni()    ? "avx-vnni"
                                 : "avx2",
           (unsigned long long)checksum);
    return 0;
}
