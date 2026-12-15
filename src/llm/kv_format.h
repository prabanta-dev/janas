/* SPDX-License-Identifier: GPL-3.0-or-later
   Copyright (C) 2026 Maurizio Cammalleri */
/*
 * kv_format.h - the numbers of the KV cache: how a key or value row of
 * head_dim floats is stored, and the modes that pick a format for the keys
 * and one for the values.
 *
 * Every row has a float scale of its own (one per position and KV head, the
 * cache's kscale and vscale), its value the stored number times it:
 *
 *   I8    signed bytes, the largest magnitude 127 (the default since
 *         20 Sep 2026)
 *   I16   int16, the largest 32767 (Gemma 4, whose unscaled scores feel
 *         an eight-bit key)
 *   F16   IEEE half floats, scale 1, rounded to nearest even and held at
 *         +-65504 rather than let past it (llama.cpp's default cache)
 *   BF16  bfloat16, scale 1, rounded to nearest even (what a model's
 *         PyTorch reference keeps)
 *   Q4R   values only: the row turned first (fixed signs, then an
 *         unnormalized Walsh-Hadamard transform: adds and subtracts only,
 *         the same bits on every machine), then four bits a number in
 *         groups of 32 with a half-float scale each (the largest magnitude
 *         of the group over 7, rounded to half; the numbers -7 .. 7 to
 *         that scale, stored plus 8). A group's 32 numbers take 16 bytes,
 *         byte k holding number k in its low half and number k + 16 in its
 *         high one (ggml's Q4_0 order); the head's groups in order, then
 *         their scales, the row padded to a multiple of 8 bytes. Its row
 *         scale is 1. The turn is linear: attention adds the weighted rows
 *         as they are and turns the sum back once (janas_kv_unturn).
 *
 * Simulated on 2 and 14 Dec 2026 against sixteen-bit keys and values (KL of
 * the last 512 of 8192 tokens, Qwen3-4B Italian / code, Qwen3.5-9B): I8
 * 0.0040 / 0.0029 / 0.0061, keys I8 with values Q4R 0.0066 / 0.0049 /
 * 0.0073, 22% fewer bytes (~/tmp/janas/kvsim).
 */
#ifndef JANAS_LLM_KV_FORMAT_H
#define JANAS_LLM_KV_FORMAT_H

#include <stddef.h>
#include <stdint.h>

/* the modes (janas_llm_options.kv_mode, --kv, JANAS_KV) */
enum janas_kv_mode {
    JANAS_KV_AUTO = 0, /* the engine's: see janas_kv_auto */
    JANAS_KV_8 = 1,    /* keys and values I8 */
    JANAS_KV_16 = 2,   /* keys and values I16 */
    JANAS_KV_K8V4 = 3, /* keys I8, values Q4R */
    JANAS_KV_FP16 = 4, /* keys and values F16 */
    JANAS_KV_BF16 = 5  /* keys and values BF16 */
};

/* the formats of a row */
enum janas_kv_type {
    JANAS_KVT_I8 = 0,
    JANAS_KVT_I16 = 1,
    JANAS_KVT_F16 = 2,
    JANAS_KVT_BF16 = 3,
    JANAS_KVT_Q4R = 4
};

#define JANAS_KV_Q4_GROUP 32

/* "auto", "8", "16", "k8v4", "fp16", "bf16" (and "f16"): the mode, or -1 */
int janas_kv_mode_parse(const char *s);
const char *janas_kv_mode_name(int mode);
int janas_kv_ktype(int mode);
int janas_kv_vtype(int mode);
/* 1 when a head of hd numbers can be kept in the mode's formats: Q4R
   needs a power of two of at least 32 */
int janas_kv_mode_fits(int mode, uint32_t hd);
/* bytes of a row of hd numbers */
size_t janas_kv_row_bytes(int type, uint32_t hd);
/* 1 for the formats of sixteen bits a number read as floats by the
   attention (I16, F16, BF16) */
int janas_kv_wide(int type);

/*
 * Stores x (hd floats, 512 at most) as a row of the type at dst and returns
 * its scale. *held, if given, is set when a number of an F16 row was past
 * +-65504 and held there.
 */
float janas_kv_put(int type, const float *x, uint32_t hd, void *dst, int *held);
/* The row's numbers as floats (scale applied); a Q4R row turned back. */
void janas_kv_get(int type, const void *src, float scale, uint32_t hd,
                  float *out);
/* The same, a Q4R row left turned (a sum of them is turned back once). */
void janas_kv_get_raw(int type, const void *src, float scale, uint32_t hd,
                      float *out);
/* The turn of Q4R undone on a sum of hd numbers of turned rows, in place:
   the same unnormalized transform, divided by hd, then the signs. */
void janas_kv_unturn(float *x, uint32_t hd);

/* Half and bfloat16 from a float, rounded to nearest even (a NaN stays a
   NaN); the half saturates at +-65504. And back, exactly. */
uint16_t janas_kv_f2h(float f);
float janas_kv_h2f(uint16_t h);
uint16_t janas_kv_f2bf(float f);
float janas_kv_bf2f(uint16_t b);

#endif
