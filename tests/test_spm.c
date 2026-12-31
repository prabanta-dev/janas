/* SPDX-License-Identifier: GPL-3.0-or-later
   Copyright (C) 2026 Maurizio Cammalleri */
/*
 * test_spm.c - SentencePiece's BPE by scores (src/llm/tokenizer_spm.c) on a
 * vocabulary small enough to follow by hand: the pair of the highest score
 * merges first, the leftmost among equal ones, a pair one of whose symbols
 * has merged elsewhere is dropped, and a character the vocabulary lacks
 * goes out as its bytes. Against llama.cpp on a model's own vocabulary the
 * tokenizer is checked by tests/tok_check.c, by hand.
 */
#include <stdio.h>
#include <string.h>

#include "llm/tokenizer_spm.h"

static const char *const TOK[] = {"a",  "b",   "c",  "d",   "ab",
                                  "bc", "abc", "aa", "cd",  "abcd",
                                  "x",  "xa",  "ax", "bcd", "\xE2\x96\x81"};
static const float SCORE[] = {0,  0,  0, 0,  -3, -1, -4, -2,
                              -5, -9, 0, -6, -6, -7, 0};
enum { N_TOK = sizeof TOK / sizeof *TOK, BYTE0 = 100 };

static int32_t find(const void *vocab, const char *s, size_t n)
{
    (void)vocab;
    for (int i = 0; i < N_TOK; i++)
        if (strlen(TOK[i]) == n && memcmp(TOK[i], s, n) == 0)
            return i;
    return -1;
}

static int failures;

/* text must encode to the ids listed in want, a string of token texts
   apart by spaces ("#C3" is the token of byte 0xC3) */
static void gives(const char *text, const char *want)
{
    int32_t byte_id[256], out[64];
    for (int b = 0; b < 256; b++)
        byte_id[b] = BYTE0 + b;
    long n = 0;
    char got[512] = "";
    if (janas_spm_encode(NULL, find, SCORE, byte_id,
                         (const unsigned char *)text, strlen(text), out, 64,
                         &n) != 0)
        n = -1;
    for (long i = 0; i < n && i < 64; i++) {
        size_t l = strlen(got);
        if (out[i] >= BYTE0)
            snprintf(got + l, sizeof got - l, "%s#%02X", i ? " " : "",
                     out[i] - BYTE0);
        else
            snprintf(got + l, sizeof got - l, "%s%s", i ? " " : "",
                     TOK[out[i]]);
    }
    if (strcmp(got, want) != 0) {
        printf("\"%s\": %s, wanted %s\n", text, got, want);
        failures++;
    }
}

int main(void)
{
    gives("", "");
    gives("a", "a");
    /* bc (-1) before ab (-3): then a + bc is abc */
    gives("abc", "abc");
    /* ... and abc + d is abcd, though cd and bcd score lower than bc */
    gives("abcd", "abcd");
    /* equal scores: the leftmost pair, and the third a is left alone */
    gives("aaa", "aa a");
    gives("aaaa", "aa aa");
    /* xa and ax score the same: xa is further left; the pair ax found
       before it has lost its a and is dropped */
    gives("xax", "xa x");
    /* no token for two neighbours: each stays */
    gives("da", "d a");
    /* a character the vocabulary lacks: its bytes, the rest merged */
    gives("ab\xC3\xA9"
          "bc",
          "ab #C3 #A9 bc");
    /* SentencePiece's space is a character like any other */
    gives("\xE2\x96\x81"
          "ab",
          "\xE2\x96\x81 ab");
    /* a count past the room given is still the whole count */
    int32_t byte_id[256] = {0}, out[1];
    long n = 0;
    janas_spm_encode(NULL, find, SCORE, byte_id, (const unsigned char *)"dada",
                     4, out, 1, &n);
    if (n != 4) {
        printf("four tokens with room for one: counted %ld\n", n);
        failures++;
    }
    printf("test_spm: %s\n", failures ? "FAILED" : "ok");
    return failures ? 1 : 0;
}
