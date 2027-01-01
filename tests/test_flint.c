/* SPDX-License-Identifier: GPL-3.0-or-later
   Copyright (C) 2027 Maurizio Cammalleri */
/*
 * test_flint.c - what RecursiveSI's Flint asks of the tokenizer and of the
 * chat, on a vocabulary made here (no model file needed).
 *
 * Its pre-tokenizer ("flint") cuts digits by threes and CJK runs as
 * DeepSeek-V3's does, then takes words by Unicode's cases: capitals then
 * small letters (helloWorld is two words), an English contraction with its
 * word (don't is one). DeepSeek-V3's takes a run of letters whole and the
 * apostrophe with what follows. A merge across the place where one rule
 * cuts and the other does not tells the two apart: the same text is
 * encoded under both names.
 *
 * Its file lists the tokens that end a generation
 * (tokenizer.ggml.eog_token_ids): the marks that open another's turn are
 * there and under no other key. Until 1 January 2027 the list was not
 * read, and a reply went on past <|user|> into a turn of the model's own
 * making.
 *
 * Its file says nothing of sampling and its card does (temperature 1,
 * top-p 0.95, top-k 20): those are the model's own where the file is
 * silent, and another family's file that is silent has none.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "llm/chat.h"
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

enum { OW = 256, N_APOS = 257, ONE_TWO = 258, N_TOKENS = 259 };

/* Every byte's token (its id the byte), then "oW", "n'" and "12" with the
   merges that make them; with eog, a list of three ends of generation. */
static struct buf vocabulary(const char *pre, int eog)
{
    struct buf b = {0};
    u64(&b, 5 + (eog ? 1 : 0)); /* the keys */
    str(&b, "tokenizer.ggml.model"), u32(&b, 8), str(&b, "gpt2");
    str(&b, "tokenizer.ggml.pre"), u32(&b, 8), str(&b, pre);
    str(&b, "tokenizer.ggml.tokens"), u32(&b, 9), u32(&b, 8);
    u64(&b, N_TOKENS);
    for (int c = 0; c < 256; c++) {
        char a[4];
        alpha(c, a);
        str(&b, a);
    }
    str(&b, "oW"), str(&b, "n'"), str(&b, "12");
    str(&b, "tokenizer.ggml.token_type"), u32(&b, 9), u32(&b, 5);
    u64(&b, N_TOKENS);
    for (uint32_t i = 0; i < N_TOKENS; i++)
        u32(&b, 1);
    str(&b, "tokenizer.ggml.merges"), u32(&b, 9), u32(&b, 8), u64(&b, 3);
    str(&b, "o W"), str(&b, "n '"), str(&b, "1 2");
    if (eog) {
        str(&b, "tokenizer.ggml.eog_token_ids"), u32(&b, 9), u32(&b, 5);
        u64(&b, 3);
        u32(&b, 258), u32(&b, 7), u32(&b, 40);
    }
    return b;
}

static struct janas_jns file_of(struct buf *b)
{
    struct janas_jns j = {0};
    j.metadata = b->p;
    j.h.metadata_bytes = b->n;
    return j;
}

/* text under the rule `pre`: its tokens must be want[0..n) */
static void encodes(const char *pre, const char *text, const int32_t *want,
                    long n)
{
    char err[200];
    struct buf b = vocabulary(pre, 0);
    struct janas_jns j = file_of(&b);
    struct janas_tokenizer *t = janas_tokenizer_create(&j, err, sizeof(err));
    CHECK(t != NULL, "%s: no tokenizer: %s", pre, err);
    if (t) {
        int32_t got[64];
        long k = janas_tokenizer_encode(t, text, strlen(text), 0, got, 64);
        int same = k == n;
        for (long i = 0; same && i < n; i++)
            same = got[i] == want[i];
        CHECK(same, "%s: \"%s\" gave %ld tokens, not the %ld expected", pre,
              text, k, n);
        janas_tokenizer_destroy(t);
    }
    free(b.p);
}

static void test_words(void)
{
    /* capitals begin a word: the merge o W has nothing to join */
    const int32_t two_words[] = {'h', 'e', 'l', 'l', 'o',
                                 'W', 'o', 'r', 'l', 'd'};
    const int32_t one_run[] = {'h', 'e', 'l', 'l', OW, 'o', 'r', 'l', 'd'};
    encodes("flint", "helloWorld", two_words, 10);
    encodes("deepseek-v3", "helloWorld", one_run, 9);
    /* a contraction stays with its word: n ' joins */
    const int32_t with_word[] = {'d', 'o', N_APOS, 't'};
    const int32_t apart[] = {'d', 'o', 'n', '\'', 't'};
    encodes("flint", "don't", with_word, 4);
    encodes("deepseek-v3", "don't", apart, 5);
    /* capitals, in any case ('LL): the same */
    const int32_t caps[] = {'W', 'E', '\'', 'L', 'L'};
    encodes("flint", "WE'LL", caps, 5);
    /* digits by threes from the start, under both */
    const int32_t digits[] = {ONE_TWO, '3', '4'};
    encodes("flint", "1234", digits, 3);
    encodes("deepseek-v3", "1234", digits, 3);
    /* capitals then small letters are one word: nothing cut inside */
    const int32_t mixed[] = {'X', 'M', 'L', 'H', 't', 't', 'p', ONE_TWO};
    encodes("flint", "XMLHttp12", mixed, 8);
}

static void test_stops(void)
{
    int32_t out[8] = {0};
    struct buf with = vocabulary("flint", 1), without = vocabulary("flint", 0);
    struct janas_jns j = file_of(&with), k = file_of(&without);
    int n = janas_api_file_stops(&j, out, 8);
    CHECK(n == 3 && out[0] == 258 && out[1] == 7 && out[2] == 40,
          "the file's three ends of generation: %d read (%d %d %d)", n,
          (int)out[0], (int)out[1], (int)out[2]);
    CHECK(janas_api_file_stops(&j, out, 2) == 2,
          "a list longer than the room is cut at the room");
    CHECK(janas_api_file_stops(&k, out, 8) == 0,
          "a file without the list gives none");
    free(with.p);
    free(without.p);
}

static void test_sampling(void)
{
    struct buf b = vocabulary("flint", 0);
    struct janas_jns j = file_of(&b);
    janas_llm *llm = calloc(1, sizeof(*llm));
    if (!llm)
        abort();
    snprintf(j.h.arch, sizeof(j.h.arch), "flint");
    janas_api_read_rec(llm, &j);
    CHECK(llm->rec.temperature == 1.0f && llm->rec.top_p == 0.95f &&
              llm->rec.top_k == 20,
          "a Flint's own sampling: temperature %g, top-p %g, top-k %d",
          (double)llm->rec.temperature, (double)llm->rec.top_p,
          (int)llm->rec.top_k);
    snprintf(j.h.arch, sizeof(j.h.arch), "qwen3");
    janas_api_read_rec(llm, &j);
    CHECK(llm->rec.temperature < 0 && llm->rec.top_p < 0 && llm->rec.top_k < 0,
          "a silent file of another family was given a sampling");
    free(llm);
    free(b.p);
}

int main(void)
{
    test_words();
    test_stops();
    test_sampling();
    if (failures) {
        printf("test_flint: %d failures\n", failures);
        return 1;
    }
    printf("test_flint: ok\n");
    return 0;
}
