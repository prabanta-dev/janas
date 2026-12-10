/* SPDX-License-Identifier: GPL-3.0-or-later
   Copyright (C) 2026 Maurizio Cammalleri */
/*
 * langfix.h - a correction of the logits against a language written with
 * another's words or script, from the model's own final hidden state: the
 * method of yi-sudo/qwen4-langfix (Apache-2.0), whose published file
 * (langfix_v4.pt) Janas reads as it is (issue #88). For Qwen4-35B-A3B,
 * which writes a Chinese or an English word in the middle of an Italian
 * sentence now and then.
 *
 * For each row of logits, with h the row's input of the output head (the
 * output norm's result, d wide):
 *
 *   p = softmax(D h + b)                     which of K languages it is
 *   g = clamp((max p - t0) / (t1 - t0), 0, 1)        how sure (gate)
 *   c[v] = sum_k p_k A[v][k]                  the languages' penalties
 *   m[v] = max A[v][k] over the k with p_k >= min(max p, rho), 0 where
 *          every language's A[v][k] < 0 (a script none of them writes)
 *   logits[v] += beta (g c[v] + (1 - g) m[v])
 *
 * A file without the gate (v3c) has g = 1. Off unless a file is given
 * (JANAS_LANGFIX): without one, the logits are the model's, bit for bit.
 */
#ifndef JANAS_LLM_LANGFIX_H
#define JANAS_LLM_LANGFIX_H

#include <stddef.h>
#include <stdint.h>

struct janas_pool;

struct janas_langfix {
    uint32_t k, d, v; /* languages, the hidden state's width, vocabulary */
    float *D, *b, *A; /* [k][d], [k], [v][k] */
    float beta, t0, t1, rho;
    int gate;         /* t0, t1, rho given (v4) */
    uint8_t *claimed; /* [v]: some language's A[v][k] >= 0 */
    char langs[256];  /* the languages' codes, apart by commas */
};

/* The file at path (a PyTorch archive of the method's tensors: only its
   tensors and numbers are read, nothing in it is run), for a model of
   hidden width d: NULL with the reason in why. */
struct janas_langfix *janas_langfix_load(const char *path, uint32_t d,
                                         char *why, size_t wn);
void janas_langfix_free(struct janas_langfix *f);

/* The correction of n rows of logits (each n_vocab wide; the first
   min(v, n_vocab) entries corrected) from their hidden states h (n rows of
   d), on the pool's threads (NULL: the caller's). */
void janas_langfix_apply(const struct janas_langfix *f, struct janas_pool *pool,
                         const float *h, float *logits, uint32_t n,
                         uint32_t n_vocab);

#endif
