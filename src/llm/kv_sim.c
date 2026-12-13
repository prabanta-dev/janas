/* SPDX-License-Identifier: GPL-3.0-or-later
   Copyright (C) 2026 Maurizio Cammalleri */
/*
 * kv_sim.c - fewer bits for the KV cache, simulated (see kv_sim.h).
 */
#include "kv_sim.h"

#include <math.h>
#include <pthread.h>
#include <stdlib.h>
#include <string.h>

static struct {
    int bits[2]; /* keys, values: 0 = left alone */
    uint32_t group;
    int had[2];
} cfg;
static pthread_once_t once = PTHREAD_ONCE_INIT;

static void parse(void)
{
    const char *s = getenv("JANAS_KV_SIM");
    while (s && *s) {
        if (s[0] == 'h' && (s[1] == 'k' || s[1] == 'v'))
            cfg.had[s[1] == 'v'] = 1;
        else if (s[0] == 'k' || s[0] == 'v')
            cfg.bits[s[0] == 'v'] = atoi(s + 1);
        else if (s[0] == 'g')
            cfg.group = (uint32_t)atoi(s + 1);
        s = strchr(s, ',');
        s = s ? s + 1 : NULL;
    }
    for (int i = 0; i < 2; i++)
        if (cfg.bits[i] < 2 || cfg.bits[i] > 8)
            cfg.bits[i] = 0;
}

int janas_kv_sim_on(void)
{
    pthread_once(&once, parse);
    return cfg.bits[0] || cfg.bits[1];
}

/* the fixed signs of the rotation: a hash of the index */
static float sign_of(uint32_t i)
{
    uint32_t h = i * 2654435761u;
    h ^= h >> 15;
    return (h >> 7) & 1 ? -1.0f : 1.0f;
}

/* orthonormal Walsh-Hadamard over n (a power of two), in place */
static void wht(float *x, uint32_t n)
{
    for (uint32_t len = 1; len < n; len <<= 1)
        for (uint32_t i = 0; i < n; i += 2 * len)
            for (uint32_t j = i; j < i + len; j++) {
                float a = x[j], b = x[j + len];
                x[j] = a + b;
                x[j + len] = a - b;
            }
    float s = 1.0f / sqrtf((float)n);
    for (uint32_t i = 0; i < n; i++)
        x[i] *= s;
}

void janas_kv_sim_row(float *x, uint32_t n, int is_v)
{
    int bits = cfg.bits[is_v];
    if (!bits)
        return;
    int had = cfg.had[is_v] && n && !(n & (n - 1));
    if (had) {
        for (uint32_t i = 0; i < n; i++)
            x[i] *= sign_of(i);
        wht(x, n);
    }
    uint32_t g =
        cfg.group && cfg.group <= n && n % cfg.group == 0 ? cfg.group : n;
    float top = (float)((1 << (bits - 1)) - 1); /* symmetric: 4 bits +-7 */
    for (uint32_t i0 = 0; i0 < n; i0 += g) {
        float mx = 0.0f;
        for (uint32_t i = i0; i < i0 + g; i++)
            if (fabsf(x[i]) > mx)
                mx = fabsf(x[i]);
        if (mx == 0.0f)
            continue;
        float st = mx / top, inv = top / mx;
        for (uint32_t i = i0; i < i0 + g; i++)
            x[i] = (float)lrintf(x[i] * inv) * st;
    }
    if (had) {
        wht(x, n); /* its own inverse */
        for (uint32_t i = 0; i < n; i++)
            x[i] *= sign_of(i);
    }
}
