/* SPDX-License-Identifier: GPL-3.0-or-later
   Copyright (C) 2026 Maurizio Cammalleri */
/*
 * quant_bf16.c - BF16 weights (ggml's type 30) as a type of the products:
 * the matrices some files keep in floats where others quantize them
 * (unsloth's UD-..._XL files: the attention, the shared experts, a whole
 * layer's experts; issue #104). The weights are read as they are, sixteen
 * bits each; the activations come in Q8_K as for every other type, and are
 * taken back to floats by their scales of 32, the finer ones.
 *
 * The specification of a product: xf[i] = (float)qs32[i] * d32[i / 32],
 * then janas_bf16_dot(w, xf, n) - bf16.h's eight lanes, the same bits on
 * every processor. The rows and the vectors of a call share the
 * conversion, and each result has the bits of the product alone.
 */
#include "quant.h"

#include <stdlib.h>
#include <string.h>

#include "bf16.h"

/* floats a call keeps on its stack; more are allocated */
enum { ON_STACK = 4096 };

void janas_q8k_to_f32(const struct janas_block_q8k *x, size_t nb, float *y)
{
    for (size_t b = 0; b < nb; b++)
        for (int i = 0; i < JANAS_QK; i++)
            y[b * JANAS_QK + (size_t)i] =
                (float)x[b].qs32[i] * x[b].d32[i / 32];
}

void janas_bf16w_dequantize(const void *w, float *y, size_t n)
{
    const uint8_t *p = w;
    for (size_t i = 0; i < n; i++) {
        uint16_t h;
        memcpy(&h, p + 2 * i, 2);
        uint32_t u = (uint32_t)h << 16;
        memcpy(y + i, &u, 4);
    }
}

/* n floats: buf if they fit, else allocated (*heap, to free) */
static float *room(float *buf, size_t n, float **heap)
{
    *heap = NULL;
    if (n <= ON_STACK)
        return buf;
    *heap = malloc(n * sizeof(float));
    if (!*heap)
        abort();
    return *heap;
}

float janas_bf16w_dot(const void *w, const struct janas_block_q8k *x, size_t nb)
{
    float buf[ON_STACK], *heap, *xf = room(buf, nb * JANAS_QK, &heap);
    janas_q8k_to_f32(x, nb, xf);
    float s = janas_bf16_dot(w, xf, (uint32_t)(nb * JANAS_QK));
    free(heap);
    return s;
}

void janas_bf16w_rows(const void *w, size_t row_bytes,
                      const struct janas_block_q8k *x, size_t nb, size_t rows,
                      float *y)
{
    uint32_t n = (uint32_t)(nb * JANAS_QK);
    float buf[ON_STACK], *heap, *xf = room(buf, n, &heap);
    janas_q8k_to_f32(x, nb, xf);
    const uint16_t *w0 = w;
    size_t r = 0;
    for (; r + 4 <= rows; r += 4)
        janas_bf16_dot4r(w0 + r * (row_bytes / 2), row_bytes / 2, xf, n, y + r);
    for (; r < rows; r++)
        y[r] = janas_bf16_dot(w0 + r * (row_bytes / 2), xf, n);
    free(heap);
}

void janas_bf16w_multi_rows(const void *w, size_t row_bytes,
                            const struct janas_block_q8k *x, size_t x_stride,
                            size_t nv, size_t nb, size_t rows, float *y,
                            size_t y_stride)
{
    uint32_t n = (uint32_t)(nb * JANAS_QK);
    float buf[ON_STACK], *heap, *xf = room(buf, 4 * (size_t)n, &heap);
    const uint16_t *w0 = w;
    /* four vectors at a time, converted once for all the rows */
    for (size_t v = 0; v < nv; v += 4) {
        size_t g = nv - v < 4 ? nv - v : 4;
        for (size_t i = 0; i < g; i++)
            janas_q8k_to_f32(x + (v + i) * x_stride, nb, xf + i * n);
        const float *xs[4] = {xf, xf + (g > 1) * n, xf + (g > 2 ? 2 : 0) * n,
                              xf + (g > 3 ? 3 : 0) * n};
        for (size_t r = 0; r < rows; r++) {
            float o[4];
            janas_bf16_dot4(w0 + r * (row_bytes / 2), xs, n, o);
            for (size_t i = 0; i < g; i++)
                y[r + (v + i) * y_stride] = o[i];
        }
    }
    free(heap);
}
