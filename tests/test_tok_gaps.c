/* SPDX-License-Identifier: GPL-3.0-or-later
   Copyright (C) 2026 Maurizio Cammalleri */
/*
 * test_tok_gaps.c - a byte-level vocabulary with no token for a byte.
 * Tencent's Hunyuan v3 vocabulary (Hy-MT2-30B-A3B) has none for the
 * carriage return: until 1 January 2027 the tokenizer refused the whole
 * model ("byte 13 has no token"). llama.cpp leaves out of the text a byte
 * it finds no token for, and so does the engine where the model has no
 * unknown token; with one, the byte becomes it. A vocabulary without a
 * letter is still refused.
 *
 * The vocabulary is made here: the byte-level alphabet (a printable byte
 * stands for itself, the others for the code points from 256 on, in byte
 * order), one merge. No model file needed.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "llm/jns.h"
#include "llm/tokenizer.h"

static int failures;

#define CHECK(c, ...)                                                          \
    do {                                                                       \
        if (!(c)) {                                                            \
            printf(__VA_ARGS__);                                               \
            printf("\n");                                                      \
            failures++;                                                        \
        }                                                                      \
    } while (0)

struct buf {
    uint8_t *p;
    size_t n, cap;
};

static void put(struct buf *b, const void *s, size_t n)
{
    if (b->n + n > b->cap) {
        b->cap = (b->n + n) * 2 + 256;
        b->p = realloc(b->p, b->cap);
        if (!b->p)
            abort();
    }
    memcpy(b->p + b->n, s, n);
    b->n += n;
}

static void u32(struct buf *b, uint32_t v)
{
    put(b, &v, 4);
}

static void u64(struct buf *b, uint64_t v)
{
    put(b, &v, 8);
}

static void str(struct buf *b, const char *s)
{
    u64(b, strlen(s));
    put(b, s, strlen(s));
}

/* the byte-level character of byte c, as UTF-8 */
static void alpha(int c, char *out)
{
    static int next[256], made;
    if (!made) {
        int n = 0;
        for (int b = 0; b < 256; b++) {
            int printable = (b >= 33 && b <= 126) || (b >= 161 && b <= 172) ||
                            (b >= 174 && b <= 255);
            next[b] = printable ? b : 256 + n++;
        }
        made = 1;
    }
    int cp = next[c];
    if (cp < 0x80) {
        out[0] = (char)cp, out[1] = 0;
    } else {
        out[0] = (char)(0xC0 | cp >> 6);
        out[1] = (char)(0x80 | (cp & 0x3F));
        out[2] = 0;
    }
}

/*
 * The metadata of a vocabulary: every byte's token but `gap`'s, then "ab"
 * and, with unk, a token <unk> named as the unknown one; one merge, a b.
 * The ids: a byte's is its place among the bytes that have one.
 */
static struct buf vocabulary(int gap, int unk)
{
    struct buf b = {0};
    uint32_t n = 255 + 1 + (unk ? 1 : 0);
    u64(&b, 5 + (unk ? 1 : 0)); /* the keys */
    str(&b, "tokenizer.ggml.model"), u32(&b, 8), str(&b, "gpt2");
    str(&b, "tokenizer.ggml.pre"), u32(&b, 8), str(&b, "qwen2");
    str(&b, "tokenizer.ggml.tokens"), u32(&b, 9), u32(&b, 8), u64(&b, n);
    for (int c = 0; c < 256; c++) {
        char a[4];
        if (c == gap)
            continue;
        alpha(c, a);
        str(&b, a);
    }
    str(&b, "ab");
    if (unk)
        str(&b, "<unk>");
    str(&b, "tokenizer.ggml.token_type"), u32(&b, 9), u32(&b, 5), u64(&b, n);
    for (uint32_t i = 0; i < n; i++)
        u32(&b, unk && i == n - 1 ? 3 : 1);
    str(&b, "tokenizer.ggml.merges"), u32(&b, 9), u32(&b, 8), u64(&b, 1);
    str(&b, "a b");
    if (unk)
        str(&b, "tokenizer.ggml.unknown_token_id"), u32(&b, 4), u32(&b, n - 1);
    return b;
}

/* the id of byte c in a vocabulary without gap's */
static int32_t id_of(int c, int gap)
{
    return c > gap ? c - 1 : c;
}

static struct janas_tokenizer *make(struct buf *b, char *err, size_t len)
{
    struct janas_jns j = {0};
    j.metadata = b->p;
    j.h.metadata_bytes = b->n;
    return janas_tokenizer_create(&j, err, len);
}

int main(void)
{
    char err[200];
    const char text[] = "a\rb\r\nab\r";
    /* no unknown token: the carriage returns are left out */
    struct buf v = vocabulary('\r', 0);
    struct janas_tokenizer *t = make(&v, err, sizeof err);
    CHECK(t != NULL, "a vocabulary without a carriage return refused: %s", err);
    if (t) {
        int32_t ids[16];
        long n = janas_tokenizer_encode(t, text, sizeof text - 1, 0, ids, 16);
        const int32_t want[4] = {id_of('a', '\r'), id_of('b', '\r'),
                                 id_of('\n', '\r'), 255};
        CHECK(n == 4 && !memcmp(ids, want, sizeof want),
              "without an unknown token: %ld tokens, %d %d %d %d", n,
              n > 0 ? ids[0] : -1, n > 1 ? ids[1] : -1, n > 2 ? ids[2] : -1,
              n > 3 ? ids[3] : -1);
        janas_tokenizer_destroy(t);
    }
    free(v.p);
    /* with one: each carriage return becomes it */
    v = vocabulary('\r', 1);
    t = make(&v, err, sizeof err);
    CHECK(t != NULL, "the same with an unknown token refused: %s", err);
    if (t) {
        int32_t ids[16];
        long n = janas_tokenizer_encode(t, text, sizeof text - 1, 0, ids, 16);
        int unks = 0;
        for (long i = 0; i < n && i < 16; i++)
            unks += ids[i] == 256;
        CHECK(n == 7 && unks == 3 && ids[0] == id_of('a', '\r') &&
                  ids[1] == 256,
              "with an unknown token: %ld tokens, %d of them it", n, unks);
        janas_tokenizer_destroy(t);
    }
    free(v.p);
    /* a vocabulary without a letter is not one */
    v = vocabulary('a', 0);
    err[0] = 0;
    t = make(&v, err, sizeof err);
    CHECK(t == NULL && strstr(err, "byte 97"),
          "a vocabulary without the letter a taken (%s)", err);
    if (t)
        janas_tokenizer_destroy(t);
    free(v.p);
    printf("test_tok_gaps: %s\n", failures ? "FAILED" : "ok");
    return failures ? 1 : 0;
}
