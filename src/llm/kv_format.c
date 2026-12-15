/* SPDX-License-Identifier: GPL-3.0-or-later
   Copyright (C) 2026 Maurizio Cammalleri */
/*
 * kv_format.c - the numbers of the KV cache (see kv_format.h). The rows are
 * written here one at a time, as the attention layers make them; reading
 * them is the attention's kernels' (attention.c, the GPU's shaders), which
 * must agree with this to the bit: qk_rope.comp writes the same rows.
 */
#include "kv_format.h"

#include <math.h>
#include <string.h>

static const struct {
    const char *name;
    int mode;
} names[] = {
    {"auto", JANAS_KV_AUTO}, {"8", JANAS_KV_8},       {"16", JANAS_KV_16},
    {"k8v4", JANAS_KV_K8V4}, {"fp16", JANAS_KV_FP16}, {"f16", JANAS_KV_FP16},
    {"bf16", JANAS_KV_BF16},
};

int janas_kv_mode_parse(const char *s)
{
    if (!s)
        return -1;
    for (size_t i = 0; i < sizeof names / sizeof names[0]; i++)
        if (!strcmp(s, names[i].name))
            return names[i].mode;
    return -1;
}

const char *janas_kv_mode_name(int mode)
{
    for (size_t i = 0; i < sizeof names / sizeof names[0]; i++)
        if (names[i].mode == mode)
            return names[i].name;
    return "?";
}

int janas_kv_ktype(int mode)
{
    switch (mode) {
    case JANAS_KV_16:
        return JANAS_KVT_I16;
    case JANAS_KV_FP16:
        return JANAS_KVT_F16;
    case JANAS_KV_BF16:
        return JANAS_KVT_BF16;
    default:
        return JANAS_KVT_I8;
    }
}

int janas_kv_vtype(int mode)
{
    return mode == JANAS_KV_K8V4 ? JANAS_KVT_Q4R : janas_kv_ktype(mode);
}

int janas_kv_mode_fits(int mode, uint32_t hd)
{
    if (mode != JANAS_KV_K8V4)
        return 1;
    return hd >= JANAS_KV_Q4_GROUP && !(hd & (hd - 1));
}

size_t janas_kv_row_bytes(int type, uint32_t hd)
{
    switch (type) {
    case JANAS_KVT_I8:
        return hd;
    case JANAS_KVT_Q4R:
        return ((size_t)hd / 2 + (size_t)hd / JANAS_KV_Q4_GROUP * 2 + 7) / 8 *
               8;
    default:
        return 2 * (size_t)hd;
    }
}

int janas_kv_wide(int type)
{
    return type == JANAS_KVT_I16 || type == JANAS_KVT_F16 ||
           type == JANAS_KVT_BF16;
}

uint16_t janas_kv_f2h(float f)
{
    uint32_t x;
    memcpy(&x, &f, 4);
    uint32_t sign = (x >> 16) & 0x8000u, ax = x & 0x7fffffffu;
    if (ax > 0x7f800000u) /* NaN */
        return (uint16_t)(sign | 0x7e00u);
    if (ax >= 0x477fe000u) /* 65504 and past it: held at the largest */
        return (uint16_t)(sign | 0x7bffu);
    if (ax < 0x33000000u) /* below 2^-25: zero (2^-25 itself ties to it) */
        return (uint16_t)sign;
    int e = (int)(ax >> 23) - 127;
    uint32_t m = (ax & 0x7fffffu) | 0x800000u;
    uint32_t h;
    if (e < -14) { /* a subnormal half: m x 2^(e + 1) units of 2^-24 */
        int s = -(e + 1);
        uint32_t rem = m & ((1u << s) - 1u), halfw = 1u << (s - 1);
        h = m >> s;
        if (rem > halfw || (rem == halfw && (h & 1u)))
            h++;
    } else {
        h = (uint32_t)(e + 15) << 10 | (ax & 0x7fffffu) >> 13;
        uint32_t rem = ax & 0x1fffu;
        if (rem > 0x1000u || (rem == 0x1000u && (h & 1u)))
            h++;
    }
    return (uint16_t)(sign | h);
}

float janas_kv_h2f(uint16_t h)
{
    uint32_t sign = (uint32_t)(h & 0x8000u) << 16, e = (h >> 10) & 31u,
             m = h & 1023u, x;
    if (e == 31)
        x = sign | 0x7f800000u | m << 13;
    else if (e)
        x = sign | (e + 112u) << 23 | m << 13;
    else if (m) { /* subnormal: m x 2^-24, exact in a float */
        float f = (float)m * 0x1p-24f;
        memcpy(&x, &f, 4);
        x |= sign;
    } else
        x = sign;
    float f;
    memcpy(&f, &x, 4);
    return f;
}

uint16_t janas_kv_f2bf(float f)
{
    uint32_t x;
    memcpy(&x, &f, 4);
    if ((x & 0x7fffffffu) > 0x7f800000u)
        return (uint16_t)(x >> 16 | 0x40u);
    x += 0x7fffu + ((x >> 16) & 1u);
    return (uint16_t)(x >> 16);
}

float janas_kv_bf2f(uint16_t b)
{
    uint32_t x = (uint32_t)b << 16;
    float f;
    memcpy(&f, &x, 4);
    return f;
}

/* the fixed signs of the turn: a hash of the index (kv_sim.c's) */
static float sign_of(uint32_t i)
{
    uint32_t h = i * 2654435761u;
    h ^= h >> 15;
    return (h >> 7) & 1 ? -1.0f : 1.0f;
}

/* unnormalized Walsh-Hadamard over n (a power of two), in place */
static void wht(float *x, uint32_t n)
{
    for (uint32_t len = 1; len < n; len <<= 1)
        for (uint32_t i = 0; i < n; i += 2 * len)
            for (uint32_t j = i; j < i + len; j++) {
                float a = x[j], b = x[j + len];
                x[j] = a + b;
                x[j + len] = a - b;
            }
}

void janas_kv_unturn(float *x, uint32_t hd)
{
    wht(x, hd);
    float inv = 1.0f / (float)hd; /* a power of two: exact */
    for (uint32_t i = 0; i < hd; i++)
        x[i] = x[i] * inv * sign_of(i);
}

static float put_int(const float *x, uint32_t hd, void *dst, float top,
                     int wide)
{
    float mx = 0.0f;
    for (uint32_t i = 0; i < hd; i++)
        if (fabsf(x[i]) > mx)
            mx = fabsf(x[i]);
    float inv = mx > 0 ? top / mx : 0.0f;
    if (wide) {
        int16_t *r = dst;
        for (uint32_t i = 0; i < hd; i++)
            r[i] = (int16_t)lrintf(x[i] * inv);
    } else {
        int8_t *r = dst;
        for (uint32_t i = 0; i < hd; i++)
            r[i] = (int8_t)lrintf(x[i] * inv);
    }
    return mx / top;
}

static void put_q4(const float *row, uint32_t hd, uint8_t *dst)
{
    float x[512]; /* heads of 512 numbers at most (attention.c) */
    for (uint32_t i = 0; i < hd; i++)
        x[i] = row[i] * sign_of(i);
    wht(x, hd);
    uint16_t *sc = (uint16_t *)(void *)(dst + hd / 2);
    for (uint32_t g = 0; g < hd / JANAS_KV_Q4_GROUP; g++) {
        const float *v = x + g * JANAS_KV_Q4_GROUP;
        uint8_t *b = dst + g * (JANAS_KV_Q4_GROUP / 2);
        float mx = 0.0f;
        for (uint32_t i = 0; i < JANAS_KV_Q4_GROUP; i++)
            if (fabsf(v[i]) > mx)
                mx = fabsf(v[i]);
        uint16_t dh = janas_kv_f2h(mx / 7.0f);
        float d = janas_kv_h2f(dh), id = d > 0.0f ? 1.0f / d : 0.0f;
        int q[JANAS_KV_Q4_GROUP];
        for (uint32_t i = 0; i < JANAS_KV_Q4_GROUP; i++) {
            long r = lrintf(v[i] * id);
            q[i] = (int)(r < -7 ? -7 : r > 7 ? 7 : r) + 8;
        }
        for (uint32_t k = 0; k < JANAS_KV_Q4_GROUP / 2; k++)
            b[k] = (uint8_t)(q[k] | q[k + JANAS_KV_Q4_GROUP / 2] << 4);
        memcpy(sc + g, &dh, 2);
    }
    size_t used = hd / 2 + hd / JANAS_KV_Q4_GROUP * 2;
    memset(dst + used, 0, janas_kv_row_bytes(JANAS_KVT_Q4R, hd) - used);
}

float janas_kv_put(int type, const float *x, uint32_t hd, void *dst, int *held)
{
    switch (type) {
    case JANAS_KVT_I8:
        return put_int(x, hd, dst, 127.0f, 0);
    case JANAS_KVT_I16:
        return put_int(x, hd, dst, 32767.0f, 1);
    case JANAS_KVT_F16: {
        uint16_t *r = dst;
        for (uint32_t i = 0; i < hd; i++) {
            if (held && fabsf(x[i]) > 65504.0f)
                *held = 1;
            r[i] = janas_kv_f2h(x[i]);
        }
        return 1.0f;
    }
    case JANAS_KVT_BF16: {
        uint16_t *r = dst;
        for (uint32_t i = 0; i < hd; i++)
            r[i] = janas_kv_f2bf(x[i]);
        return 1.0f;
    }
    default:
        put_q4(x, hd, dst);
        return 1.0f;
    }
}

void janas_kv_get(int type, const void *src, float scale, uint32_t hd,
                  float *out)
{
    janas_kv_get_raw(type, src, scale, hd, out);
    if (type == JANAS_KVT_Q4R)
        janas_kv_unturn(out, hd);
}

void janas_kv_get_raw(int type, const void *src, float scale, uint32_t hd,
                      float *out)
{
    switch (type) {
    case JANAS_KVT_I8:
        for (uint32_t i = 0; i < hd; i++)
            out[i] = (float)((const int8_t *)src)[i] * scale;
        return;
    case JANAS_KVT_I16:
        for (uint32_t i = 0; i < hd; i++)
            out[i] = (float)((const int16_t *)src)[i] * scale;
        return;
    case JANAS_KVT_F16:
        for (uint32_t i = 0; i < hd; i++)
            out[i] = janas_kv_h2f(((const uint16_t *)src)[i]) * scale;
        return;
    case JANAS_KVT_BF16:
        for (uint32_t i = 0; i < hd; i++)
            out[i] = janas_kv_bf2f(((const uint16_t *)src)[i]) * scale;
        return;
    default:
        break;
    }
    const uint8_t *b = src;
    const uint8_t *scb = b + hd / 2;
    for (uint32_t g = 0; g < hd / JANAS_KV_Q4_GROUP; g++) {
        uint16_t dh;
        memcpy(&dh, scb + 2 * g, 2);
        float d = janas_kv_h2f(dh) * scale;
        const uint8_t *q = b + g * (JANAS_KV_Q4_GROUP / 2);
        float *o = out + g * JANAS_KV_Q4_GROUP;
        for (uint32_t k = 0; k < JANAS_KV_Q4_GROUP / 2; k++) {
            o[k] = (float)((int)(q[k] & 15) - 8) * d;
            o[k + JANAS_KV_Q4_GROUP / 2] = (float)((int)(q[k] >> 4) - 8) * d;
        }
    }
}
