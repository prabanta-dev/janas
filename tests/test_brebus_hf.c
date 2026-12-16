/* SPDX-License-Identifier: GPL-3.0-or-later
   Copyright (C) 2026 Maurizio Cammalleri */
/*
 * test_brebus_hf.c - Brebus's reading of a GGUF's first bytes from Hugging
 * Face (src/brebus/hf.c, compiled in here): the architecture of a head
 * made here, and heads made to break it - a string's length near 2^64
 * (r->at + n wrapped, and the reading never ended), an array of 2^63
 * elements, arrays of arrays nested deeper than any file - each refused at
 * once (review of 15 Dec 2026).
 */
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include "brebus/hf.c"

static int failures;

#define CHECK(c, ...)                                                          \
    do {                                                                       \
        if (!(c)) {                                                            \
            printf(__VA_ARGS__);                                               \
            printf("\n");                                                      \
            failures++;                                                        \
        }                                                                      \
    } while (0)

static unsigned char h[1 << 20];
static size_t hn;

static void put(const void *p, size_t n)
{
    memcpy(h + hn, p, n);
    hn += n;
}
static void u32(uint32_t v)
{
    put(&v, 4);
}
static void u64(uint64_t v)
{
    put(&v, 8);
}
static void head(uint64_t nkv)
{
    hn = 0;
    put("GGUF", 4);
    u32(3);
    u64(0);
    u64(nkv);
}
static void key(const char *k)
{
    u64(strlen(k));
    put(k, strlen(k));
}

int main(void)
{
    char a[64];
    /* a head that reads: an integer, then the architecture */
    head(2);
    key("general.alignment"), u32(4), u32(32);
    key("general.architecture"), u32(8), u64(5), put("qwen3", 5);
    CHECK(gguf_arch(h, hn, a, sizeof a) == 0 && !strcmp(a, "qwen3"),
          "the architecture of a good head: '%s'", a);
    /* a string whose length wraps the position */
    head(1);
    key("general.architecture"), u32(8), u64(UINT64_MAX - 8);
    CHECK(gguf_arch(h, hn, a, sizeof a) != 0,
          "a string of 2^64 - 8 bytes taken");
    /* a key of the same length */
    head(1);
    u64(UINT64_MAX - 20);
    CHECK(gguf_arch(h, hn, a, sizeof a) != 0, "a key of 2^64 - 20 bytes taken");
    /* an array of 2^63 integers, and of 2^63 empty arrays */
    head(1);
    key("x"), u32(9), u32(4), u64((uint64_t)1 << 63);
    CHECK(gguf_arch(h, hn, a, sizeof a) != 0, "an array of 2^63 taken");
    head(1);
    key("x"), u32(9), u32(9), u64((uint64_t)1 << 63);
    CHECK(gguf_arch(h, hn, a, sizeof a) != 0, "2^63 arrays taken");
    /* arrays of arrays, 80000 deep: refused, not the stack overflowed */
    head(1);
    key("x"), u32(9);
    for (int i = 0; i < 80000 && hn + 16 < sizeof h; i++)
        u32(9), u64(1);
    u32(4), u64(0);
    CHECK(gguf_arch(h, hn, a, sizeof a) != 0, "arrays 80000 deep taken");
    printf("test_brebus_hf: %s\n", failures ? "FAILED" : "ok");
    return failures ? 1 : 0;
}
