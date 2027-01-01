/* SPDX-License-Identifier: GPL-3.0-or-later
   Copyright (C) 2026 Maurizio Cammalleri */
/*
 * test_deltanet.c - the Gated DeltaNet step against the recurrence written
 * out in double precision on the untransposed state S[i][j].
 */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "llm/deltanet.h"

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

static uint64_t rng_state = 0x9E3779B97F4A7C15ull;

static float rndf(float lo, float hi)
{
    rng_state ^= rng_state << 13;
    rng_state ^= rng_state >> 7;
    rng_state ^= rng_state << 17;
    return lo + (hi - lo) * (float)(rng_state >> 40) / (float)(1u << 24);
}

static void unit(float *x, size_t n)
{
    double ss = 0;
    for (size_t i = 0; i < n; i++)
        ss += (double)x[i] * x[i];
    for (size_t i = 0; i < n; i++)
        x[i] = (float)(x[i] / sqrt(ss));
}

typedef void (*step_fn)(float *, const float *, const float *, const float *,
                        float, float, float, float *, size_t, size_t);

/* Runs `steps` tokens through fn and through the double reference. */
static void run(const char *name, step_fn fn, size_t dim, int steps)
{
    float *M = calloc(dim * dim, sizeof(float));
    double *S = calloc(dim * dim, sizeof(double));
    float *q = malloc(dim * sizeof(float)), *k = malloc(dim * sizeof(float));
    float *v = malloc(dim * sizeof(float)), *o = malloc(dim * sizeof(float));
    double worst = 0, scale = 1.0 / sqrt((double)dim);
    for (int t = 0; t < steps; t++) {
        for (size_t i = 0; i < dim; i++) {
            q[i] = rndf(-1, 1);
            k[i] = rndf(-1, 1);
            v[i] = rndf(-2, 2);
        }
        unit(q, dim);
        unit(k, dim);
        float decay = expf(rndf(-0.5f, 0.0f)), beta = rndf(0.05f, 0.95f);
        /* the rows in two ranges, as threads would split a head */
        size_t half = dim / 2;
        fn(M, q, k, v, decay, beta, (float)scale, o, dim, half);
        fn(M + half * dim, q, k, v + half, decay, beta, (float)scale, o + half,
           dim, dim - half);
        for (size_t i = 0; i < dim * dim; i++)
            S[i] *= decay;
        for (size_t j = 0; j < dim; j++) {
            double sk = 0;
            for (size_t i = 0; i < dim; i++)
                sk += S[i * dim + j] * k[i];
            double d = (v[j] - sk) * beta;
            for (size_t i = 0; i < dim; i++)
                S[i * dim + j] += k[i] * d;
        }
        for (size_t j = 0; j < dim; j++) {
            double oj = 0;
            for (size_t i = 0; i < dim; i++)
                oj += S[i * dim + j] * q[i];
            oj *= scale;
            double e = fabs(oj - o[j]) / (1.0 + fabs(oj));
            if (e > worst)
                worst = e;
        }
    }
    double sworst = 0;
    for (size_t i = 0; i < dim; i++)
        for (size_t j = 0; j < dim; j++) {
            double e = fabs(S[i * dim + j] - M[j * dim + i]);
            if (e > sworst)
                sworst = e;
        }
    CHECK(worst < 1e-4 && sworst < 1e-4,
          "%s dim %zu: output error %g, state error %g", name, dim, worst,
          sworst);
    printf("%s dim %3zu, %d steps: output error %.2e, state error %.2e\n", name,
           dim, steps, worst, sworst);
    free(M);
    free(S);
    free(q);
    free(k);
    free(v);
    free(o);
}

/* The half-precision state: the same recurrence, the state rounded to f16
   after every step, against the double reference. */
static void run_h(size_t dim, int steps)
{
    uint16_t *M = calloc(dim * dim, sizeof(uint16_t));
    double *S = calloc(dim * dim, sizeof(double));
    float *q = malloc(dim * sizeof(float)), *k = malloc(dim * sizeof(float));
    float *v = malloc(dim * sizeof(float)), *o = malloc(dim * sizeof(float));
    double worst = 0, scale = 1.0 / sqrt((double)dim), omax = 0;
    for (int t = 0; t < steps; t++) {
        for (size_t i = 0; i < dim; i++) {
            q[i] = rndf(-1, 1);
            k[i] = rndf(-1, 1);
            v[i] = rndf(-2, 2);
        }
        unit(q, dim);
        unit(k, dim);
        float decay = expf(rndf(-0.5f, 0.0f)), beta = rndf(0.05f, 0.95f);
        janas_gdn_step_h(M, q, k, v, decay, beta, (float)scale, o, dim, dim);
        for (size_t i = 0; i < dim * dim; i++)
            S[i] *= decay;
        for (size_t j = 0; j < dim; j++) {
            double sk = 0;
            for (size_t i = 0; i < dim; i++)
                sk += S[i * dim + j] * k[i];
            double d = (v[j] - sk) * beta;
            for (size_t i = 0; i < dim; i++)
                S[i * dim + j] += k[i] * d;
        }
        for (size_t j = 0; j < dim; j++) {
            double oj = 0;
            for (size_t i = 0; i < dim; i++)
                oj += S[i * dim + j] * q[i];
            oj *= scale;
            if (fabs(oj) > omax)
                omax = fabs(oj);
            double e = fabs(oj - o[j]);
            if (e > worst)
                worst = e;
        }
    }
    /* relative to the output scale: f16 keeps ~3 decimal digits */
    CHECK(worst / omax < 5e-3, "half state dim %zu: error %g of %g", dim, worst,
          omax);
    printf("half state dim %3zu, %d steps: output error %.2e (of %.2f)\n", dim,
           steps, worst, omax);
    free(M);
    free(S);
    free(q);
    free(k);
    free(v);
    free(o);
}

/* The portable steps against the processor's (janas_gdn_step and
   janas_gdn_step_h): every output and every number of the state the
   same bits, a few steps on each */
static void same_bits(size_t dim)
{
    size_t n = dim * dim;
    float *M1 = calloc(n, sizeof(float)), *M2 = calloc(n, sizeof(float));
    uint16_t *H1 = calloc(n, 2), *H2 = calloc(n, 2);
    float q[256], k[256], v[256], o1[256], o2[256], o3[256], o4[256];
    int same = 1;
    for (int t = 0; t < 16; t++) {
        for (size_t i = 0; i < dim; i++) {
            q[i] = rndf(-1, 1);
            k[i] = rndf(-1, 1);
            v[i] = rndf(-2, 2);
        }
        unit(q, dim);
        unit(k, dim);
        float decay = expf(rndf(-0.5f, 0.0f)), beta = rndf(0.05f, 0.95f);
        float sc = 1.0f / sqrtf((float)dim);
        janas_gdn_step(M1, q, k, v, decay, beta, sc, o1, dim, dim);
        janas_gdn_step_ref(M2, q, k, v, decay, beta, sc, o2, dim, dim);
        janas_gdn_step_h(H1, q, k, v, decay, beta, sc, o3, dim, dim);
        janas_gdn_step_h_ref(H2, q, k, v, decay, beta, sc, o4, dim, dim);
        same &= !memcmp(o1, o2, dim * 4) && !memcmp(o3, o4, dim * 4);
    }
    same &= !memcmp(M1, M2, n * 4) && !memcmp(H1, H2, n * 2);
    CHECK(same, "dim %zu: the portable step differs from %s", dim,
          janas_gdn_kernel_name());
    printf("dim %3zu: portable and %s steps %s\n", dim, janas_gdn_kernel_name(),
           same ? "bit-identical" : "DIFFER");
    free(M1);
    free(M2);
    free(H1);
    free(H2);
}

/* The step with a decay a key index (Ling 3.0's KDA): the portable one and
   the processor's the same bits; with one number in every place, the bits
   of the step that takes one number; and against the operator written
   plainly in double - each column of the state by its own decay, the
   delta rule, the output - within the half-precision state's error. */
static void decay_by_index(size_t dim)
{
    size_t n = dim * dim;
    uint16_t *H1 = calloc(n, 2), *H2 = calloc(n, 2), *H3 = calloc(n, 2),
             *H4 = calloc(n, 2);
    double *S = calloc(n, sizeof(double)); /* S[j * dim + i] */
    float q[256], k[256], v[256], dv[256], one[256], o1[256], o2[256], o3[256],
        o4[256];
    int same = 1, as_one = 1;
    double worst = 0;
    for (int t = 0; t < 16; t++) {
        for (size_t i = 0; i < dim; i++) {
            q[i] = rndf(-1, 1);
            k[i] = rndf(-1, 1);
            v[i] = rndf(-2, 2);
            dv[i] = expf(rndf(-5.0f, 0.0f));
        }
        unit(q, dim);
        unit(k, dim);
        float d1 = expf(rndf(-0.5f, 0.0f)), beta = rndf(0.05f, 0.95f);
        float sc = 1.0f / sqrtf((float)dim);
        for (size_t i = 0; i < dim; i++)
            one[i] = d1;
        janas_gdn_step_hv(H1, q, k, v, dv, beta, sc, o1, dim, dim);
        janas_gdn_step_hv_ref(H2, q, k, v, dv, beta, sc, o2, dim, dim);
        janas_gdn_step_hv(H3, q, k, v, one, beta, sc, o3, dim, dim);
        janas_gdn_step_h(H4, q, k, v, d1, beta, sc, o4, dim, dim);
        same &= !memcmp(o1, o2, dim * 4);
        as_one &= !memcmp(o3, o4, dim * 4);
        for (size_t j = 0; j < dim; j++) {
            double dot = 0, out = 0;
            for (size_t i = 0; i < dim; i++) {
                S[j * dim + i] *= (double)dv[i];
                dot += S[j * dim + i] * (double)k[i];
            }
            double dl = ((double)v[j] - dot) * (double)beta;
            for (size_t i = 0; i < dim; i++) {
                S[j * dim + i] += (double)k[i] * dl;
                out += S[j * dim + i] * (double)q[i];
            }
            worst = fmax(worst, fabs(out * (double)sc - (double)o1[j]));
        }
    }
    same &= !memcmp(H1, H2, n * 2);
    as_one &= !memcmp(H3, H4, n * 2);
    CHECK(same, "dim %zu: the portable step with a decay an index differs",
          dim);
    CHECK(as_one,
          "dim %zu: a decay an index, all the same, is not the one decay", dim);
    CHECK(worst < 2e-3, "dim %zu: a decay an index is %g from the operator",
          dim, worst);
    printf("dim %3zu: decay by key index %s, %.2g from the operator\n", dim,
           same && as_one ? "bit-identical" : "DIFFERS", worst);
    free(H1);
    free(H2);
    free(H3);
    free(H4);
    free(S);
}

int main(void)
{
    /* a test that deadlocks must fail, not hold the suite for ever */
    alarm(600);
    size_t dims[] = {8, 24, 128};
    for (size_t i = 0; i < sizeof(dims) / sizeof(dims[0]); i++) {
        run("ref ", janas_gdn_step_ref, dims[i], 64);
        run("fast", janas_gdn_step, dims[i], 64);
    }
    run_h(128, 256);
    for (size_t i = 0; i < sizeof(dims) / sizeof(dims[0]); i++)
        same_bits(dims[i]);
    for (size_t i = 0; i < sizeof(dims) / sizeof(dims[0]); i++)
        decay_by_index(dims[i]);
    printf("kernel: %s\n", janas_gdn_kernel_name());
    if (failures) {
        fprintf(stderr, "%d failures\n", failures);
        return 1;
    }
    printf("test_deltanet: ok\n");
    return 0;
}
