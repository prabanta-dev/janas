/* SPDX-License-Identifier: GPL-3.0-or-later
   Copyright (C) 2026 Maurizio Cammalleri */
/*
 * mtp_eval.c - how often the MTP block guesses what the main model will
 * choose two tokens ahead (the acceptance rate of its drafts under greedy
 * decoding), and how often it guesses the text.
 *
 * Usage: mtp_eval <model.jns> <mtp.jns> <tokens.int32> [pos=h|pos=t]
 *                 [cache=MiB]
 * Besides agreement: how often the main model's choice is among the block's
 * best 2, 3 or 4 candidates, what drafts as a tree would keep.
 * pos=h (default): the row pairing token t_{i+1} with hidden state h_i runs
 * at position i; pos=t: at position i + 1 (row 0 then pairs t_0 with a zero
 * state). cache: the expert cache (20480 MiB by default). A row of hidden
 * state is janas_llm_model_hidden_width wide: qwen4exp's is its residual's
 * streams.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "llm/model.h"

static uint32_t argmax(const float *v, uint32_t n)
{
    uint32_t b = 0;
    for (uint32_t i = 1; i < n; i++)
        if (v[i] > v[b])
            b = i;
    return b;
}

/* where the token t stands among v's values: 0 = the largest */
static uint32_t rank_of(const float *v, uint32_t n, uint32_t t)
{
    uint32_t r = 0;
    for (uint32_t i = 0; i < n; i++)
        r += v[i] > v[t] || (v[i] == v[t] && i < t);
    return r;
}

int main(int argc, char **argv)
{
    if (argc < 4) {
        fprintf(stderr, "usage: mtp_eval <model.jns> <mtp.jns> <tokens> "
                        "[pos=h|pos=t] [cache=MiB]\n");
        return 2;
    }
    int pos_t = 0;
    uint64_t cache_mib = 20480;
    for (int i = 4; i < argc; i++) {
        if (strcmp(argv[i], "pos=t") == 0)
            pos_t = 1;
        else if (strncmp(argv[i], "cache=", 6) == 0)
            cache_mib = strtoull(argv[i] + 6, NULL, 10);
    }
    FILE *f = fopen(argv[3], "rb");
    if (!f) {
        fprintf(stderr, "cannot open %s\n", argv[3]);
        return 1;
    }
    int32_t tok[4096];
    uint32_t n = (uint32_t)fread(tok, sizeof(int32_t), 4096, f);
    fclose(f);
    int ccpus[12] = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11};
    int icpus[8] = {12, 13, 14, 15, 16, 17, 18, 19};
    struct janas_llm_options o = {.cache_bytes = cache_mib << 20,
                                  .n_ctx = n + 64,
                                  .compute_cpus = ccpus,
                                  .n_compute = 12,
                                  .io_cpus = icpus,
                                  .n_io = 8,
                                  .mtp_path = argv[2]};
    char err[256];
    struct janas_llm_model *m = janas_llm_model_load(argv[1], &o, err, 256);
    if (!m) {
        fprintf(stderr, "%s\n", err);
        return 1;
    }
    uint32_t nv = janas_llm_model_n_vocab(m),
             dm = janas_llm_model_hidden_width(m), B = 64;
    float *logits = malloc((size_t)B * nv * sizeof(float));
    float *hid = calloc((size_t)(n + 1) * dm, sizeof(float));
    uint32_t *main_next = malloc(n * sizeof(uint32_t));
    /* main model: its choice after every position, and its hidden states */
    for (uint32_t p = 0; p < n; p += B) {
        uint32_t b = n - p < B ? n - p : B;
        if (janas_llm_model_forward(m, tok + p, b, p, logits, 1) != 0) {
            fprintf(stderr, "the main model failed at position %u\n", p);
            return 1;
        }
        for (uint32_t j = 0; j < b; j++)
            main_next[p + j] = argmax(logits + (size_t)j * nv, nv);
        memcpy(hid + (size_t)(p + 1) * dm, janas_llm_model_hidden(m),
               (size_t)b * dm * sizeof(float));
    }
    /* MTP rows i = 0 .. n - 2: token t_{i+1}, hidden h_i (row i + 1 of
       hid; row 0 is zero), guessing t_{i+2}; with pos=t a first row pairs
       t_0 with the zero state at position 0 */
    uint32_t agree = 0, text = 0, rows = 0, rank[5] = {0};
    uint32_t start = pos_t ? 0 : 1; /* first hid row used */
    for (uint32_t r = start; r < n; r += B) {
        uint32_t b = n - r < B ? n - r : B;
        uint32_t pos0 = pos_t ? r : r - 1;
        /* row k: hidden hid[r + k] = h_{r+k-1}, token t_{r+k} */
        if (janas_llm_mtp_forward(m, tok + r, hid + (size_t)r * dm, b, pos0,
                                  logits, 1) != 0) {
            fprintf(stderr, "the MTP block failed at row %u\n", r);
            return 1;
        }
        for (uint32_t k = 0; k < b; k++) {
            uint32_t i = r + k; /* guesses t_{i+1} */
            if (i < 1 || i + 1 >= n)
                continue;
            uint32_t g = argmax(logits + (size_t)k * nv, nv);
            agree += g == main_next[i];
            uint32_t rk = rank_of(logits + (size_t)k * nv, nv, main_next[i]);
            rank[rk < 4 ? rk : 4]++;
            text += g == (uint32_t)tok[i + 1];
            rows++;
        }
    }
    printf("MTP %s: agrees with the main model %u/%u (%.1f%%), with the "
           "text %u/%u (%.1f%%)\n",
           pos_t ? "pos=t" : "pos=h", agree, rows, 100.0 * agree / rows, text,
           rows, 100.0 * text / rows);
    /* how many of the main model's choices a tree of the block's best
       candidates would hold, by width: what a wider draft could keep */
    printf("the main model's choice among the block's candidates:");
    for (uint32_t k = 0, sum = 0; k < 4; k++) {
        sum += rank[k];
        printf(" top-%u %.1f%%", k + 1, 100.0 * sum / rows);
    }
    printf(", beyond %.1f%%\n", 100.0 * rank[4] / rows);
    free(logits);
    free(hid);
    free(main_next);
    janas_llm_model_free(m);
    return 0;
}
