/* SPDX-License-Identifier: GPL-3.0-or-later
   Copyright (C) 2026 Maurizio Cammalleri */
/*
 * test_ds3_pieces.c - DeepSeek-V3's pre-tokenizer (src/llm/tokenizer.c,
 * compiled in here): its pieces the same as before 16 Dec 2026, when the
 * end of the third split was searched again for every piece, on random
 * texts of words, digits, CJK characters, spaces and punctuation; and a
 * text of a megabyte without digits cut in well under a second (it cost
 * about 2e11 lookups, hours of the engine's thread: review of 15 Dec 2026).
 * And Spark-X's, the same splitter with a third expression of its own: a
 * newline is a piece by itself and none goes with the punctuation before
 * it, on texts cut by hand.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "llm/tokenizer.c"

static int failures;

/* the piece as it was found before: the split's end searched every time */
static size_t ref_piece(const uint32_t *cp, size_t n, size_t i, int spark)
{
    if (is_number(cp[i])) {
        size_t e = i + 1;
        while (e < n && e - i < 3 && is_number(cp[e]))
            e++;
        return e;
    }
    if (is_cjk(cp[i])) {
        size_t e = i + 1;
        while (e < n && is_cjk(cp[e]))
            e++;
        return e;
    }
    size_t lim = i;
    while (lim < n && !is_number(cp[lim]) && !is_cjk(cp[lim]))
        lim++;
    size_t e = ds3_end(cp, lim, i, spark);
    if (e > i)
        return e;
    while (e < lim && ds3_end(cp, lim, e, spark) == e)
        e++;
    return e;
}

/* text cut as the model's expression cuts it must give the pieces of
   want, which marks each cut with a '|' */
static void cuts(const char *want, int spark)
{
    uint32_t cp[128];
    size_t n = 0, ends[64], ne = 0;
    for (const char *p = want; *p; p++) {
        if (*p == '|')
            ends[ne++] = n;
        else
            cp[n++] = (uint8_t)*p;
    }
    ends[ne++] = n;
    size_t split = 0, k = 0;
    for (size_t i = 0; i < n; k++) {
        size_t e = ds3_piece(cp, n, i, &split, spark);
        if (k >= ne || e != ends[k]) {
            printf("%s, \"%s\": the piece at %zu ends at %zu, wanted %zu\n",
                   spark ? "Spark-X" : "DeepSeek-V3", want, i, e,
                   k < ne ? ends[k] : n);
            failures++;
            return;
        }
        i = e;
    }
}

static uint64_t rng = 0x9e3779b97f4a7c15ull;
static uint32_t rnd(void)
{
    rng ^= rng << 13, rng ^= rng >> 7, rng ^= rng << 17;
    return (uint32_t)rng;
}

int main(void)
{
    static const uint32_t pool[] = {
        'a', 'B', 'z', ' ',  ' ', '\n',   '\t',   '1',    '7',    '0',
        '.', ',', '!', '\'', 's', 0x4e2d, 0x6587, 0x3042, 0x00e9, 0x0394};
    uint32_t cp[600];
    /* the same words, each model's way with the newlines */
    cuts("ab|.\n|cd", 0);
    cuts("ab|.|\n|cd", 1);
    cuts("\n\n|x", 0);
    cuts("\n|\n|x", 1);
    cuts("x|  \n| y", 0);
    cuts("x|  \n| y", 1);
    cuts("a|   | b", 0);
    cuts("a|   | b", 1);
    cuts("12|,|345|6| go", 1);
    cuts("#tag| !?| it|'s", 1);
    for (int t = 0; t < 20000 && !failures; t++) {
        size_t n = 1 + rnd() % 599;
        int spark = t & 1;
        for (size_t k = 0; k < n; k++)
            cp[k] = pool[rnd() % (sizeof pool / sizeof *pool)];
        size_t split = 0;
        for (size_t i = 0; i < n;) {
            size_t a = ds3_piece(cp, n, i, &split, spark),
                   b = ref_piece(cp, n, i, spark);
            if (a != b) {
                printf("text %d: the piece at %zu ends at %zu, before at %zu\n",
                       t, i, a, b);
                failures++;
                break;
            }
            i = a;
        }
    }
    /* a megabyte of words, no digit */
    size_t n = 1u << 20;
    uint32_t *big = malloc(n * sizeof *big);
    if (!big)
        return 1;
    for (size_t k = 0; k < n; k++)
        big[k] = k % 6 == 5 ? ' ' : 'a' + (uint32_t)(k % 7);
    clock_t c0 = clock();
    size_t pieces = 0, split = 0;
    for (size_t i = 0; i < n; pieces++)
        i = ds3_piece(big, n, i, &split, 0);
    double s = (double)(clock() - c0) / CLOCKS_PER_SEC;
    if (s > 2) {
        printf("a megabyte of words cut in %.1f s\n", s);
        failures++;
    }
    free(big);
    printf("test_ds3_pieces: %s (a megabyte in %zu pieces, %.2f s)\n",
           failures ? "FAILED" : "ok", pieces, s);
    return failures ? 1 : 0;
}
