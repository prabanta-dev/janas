/* SPDX-License-Identifier: GPL-3.0-or-later
   Copyright (C) 2026 Maurizio Cammalleri */
/*
 * tokenizer_spm.h - SentencePiece's BPE by scores (tokenizer.ggml.model
 * "llama": Llama 2's kind, Nanbeige's): no table of merges, two neighbours
 * become one wherever their texts together are a token, the token of the
 * highest score first, the leftmost among equal ones. What is left that is
 * no token - a character the vocabulary lacks - goes out as its bytes.
 */
#ifndef JANAS_LLM_TOKENIZER_SPM_H
#define JANAS_LLM_TOKENIZER_SPM_H

#include <stddef.h>
#include <stdint.h>

/* The token whose text is these n bytes, or -1. */
typedef int32_t (*janas_spm_find)(const void *vocab, const char *s, size_t n);

/*
 * Encodes len bytes (spaces already written as U+2581) and appends the ids
 * at out[*count], counting past max without writing. score[id] is a
 * token's score, byte_id[b] the token of byte b. Returns 0, or -1 when
 * memory runs out.
 */
int janas_spm_encode(const void *vocab, janas_spm_find find, const float *score,
                     const int32_t *byte_id, const unsigned char *s, size_t len,
                     int32_t *out, size_t max, long *count);

#endif
