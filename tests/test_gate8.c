/* SPDX-License-Identifier: GPL-3.0-or-later
   Copyright (C) 2026 Maurizio Cammalleri */
/*
 * test_gate8.c - the attention's output gate on 8 lanes (vmath.h
 * janas_gate_det8) against the scalar janas_gate_det, bit for bit: gates
 * over the whole range the exponential is clamped in and past it, values of
 * every size, the results below the normal numbers (given as a zero of their
 * sign), zeros of both signs, infinities, and NaN as a value. A gate that
 * is no number is left out: the clamps' minimum and maximum of a NaN are the
 * compiler's choice in the scalar code already.
 */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include "llm/vmath.h"

#if defined(__x86_64__)
static uint32_t state = 0x1234567u;

static uint32_t next(void)
{
    state ^= state << 13;
    state ^= state >> 17;
    state ^= state << 5;
    return state;
}

__attribute__((target("avx2,fma"))) static long compare(const float *x,
                                                        const float *g, long n)
{
    long bad = 0;
    for (long i = 0; i + 8 <= n; i += 8) {
        float v[8];
        _mm256_storeu_ps(
            v, janas_gate_det8(_mm256_loadu_ps(x + i), _mm256_loadu_ps(g + i)));
        for (int k = 0; k < 8; k++) {
            float s = janas_gate_det(x[i + k], g[i + k]);
            int same =
                (isnan(s) && isnan(v[k])) || janas_f2u(s) == janas_f2u(v[k]);
            if (!same && bad++ < 4)
                printf("  x %a gate %a: scalar %a, 8 lanes %a\n",
                       (double)x[i + k], (double)g[i + k], (double)s,
                       (double)v[k]);
        }
    }
    return bad;
}

int main(void)
{
    if (!__builtin_cpu_supports("avx2") || !__builtin_cpu_supports("fma")) {
        printf("test_gate8: skipped (no AVX2)\n");
        return 0;
    }
    enum { N = 1 << 20 };
    static float x[N], g[N];
    static const float edge[] = {
        0.0f,     -0.0f,     1.0f,      -1.0f,          87.9f,   88.0f,
        88.1f,    -79.9f,    -80.0f,    -80.1f,         -88.0f,  -200.0f,
        200.0f,   1.0e-38f,  -1.0e-38f, 1.0e-45f,       3.0e38f, -3.0e38f,
        INFINITY, -INFINITY, NAN,       1.17549435e-38f};
    long ne = (long)(sizeof edge / sizeof edge[0]), n = 0;
    for (long a = 0; a < ne; a++) /* every pair of the edge values */
        for (long b = 0; b < ne; b++, n++)
            x[n] = edge[a], g[n] = edge[b];
    for (; n < N / 2; n++) { /* gates in and around the clamped range */
        x[n] = ((float)(next() >> 8) / 8388608.0f - 1.0f) * 64.0f;
        g[n] = ((float)(next() >> 8) / 8388608.0f - 1.0f) * 100.0f;
    }
    for (; n < N; n++) { /* any bits: every exponent, the tiny results */
        x[n] = janas_u2f(next());
        g[n] = n & 1 ? janas_u2f(next())
                     : ((float)(next() >> 8) / 8388608.0f - 1.0f) * 90.0f;
    }
    for (n = 0; n < N; n++) /* no gate that is not a number */
        if (isnan(g[n]))
            g[n] = 0.5f;
    long bad = compare(x, g, N);
    printf("test_gate8: %ld of %d differ\n", bad, N);
    return bad != 0;
}
#else
int main(void)
{
    printf("test_gate8: skipped (x86-64 only)\n");
    return 0;
}
#endif
