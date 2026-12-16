/* SPDX-License-Identifier: GPL-3.0-or-later
   Copyright (C) 2026 Maurizio Cammalleri */
/*
 * gpu_shift_check.c - a context shift (janas_llm_model_shift) on a card
 * with memory of its own: the card's newer rows come back before they are
 * moved (review of 15 Dec 2026: the card's copy stayed unshifted and the
 * next pass attended the dropped text). Run as a dedicated card's whole
 * pass: JANAS_GPU=1 JANAS_GPU_TOKEN=1 JANAS_GPU_COPY=1 (on the CPU alone it
 * checks the shift itself). Qwen3-0.6B from the models' folder: 200
 * tokens, 100 of them dropped after the first 20, the next token's logits
 * against those of the 100 kept tokens read from the start (their cosine
 * about 0.975 where the shift is right, 0.897 with the card's copy left
 * unshifted).
 */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "common/catalog.h"
#include "llm/model.h"

static int feed(struct janas_llm_model *m, const int32_t *t, uint32_t n,
                uint32_t pos, float *logits)
{
    for (uint32_t p = 0; p < n; p += 8)
        if (janas_llm_model_forward(m, t + p, n - p < 8 ? n - p : 8, pos + p,
                                    logits, 0) != 0)
            return -1;
    return 0;
}

int main(void)
{
    char dir[4096], path[4200], err[300];
    if (janas_models_dir(dir, sizeof dir) != 0) {
        printf("gpu_shift_check: no models' folder, skipped\n");
        return 0;
    }
    snprintf(path, sizeof path, "%s/qwen3-0.6b-q4km.jns", dir);
    if (access(path, R_OK) != 0) {
        printf("gpu_shift_check: %s not found, skipped\n", path);
        return 0;
    }
    static const int cpus[4] = {0, 1, 2, 3};
    struct janas_llm_options o = {.cache_bytes = 256u << 20,
                                  .n_ctx = 512,
                                  .compute_cpus = cpus,
                                  .n_compute = 4,
                                  .io_cpus = cpus,
                                  .n_io = 1};
    struct janas_llm_model *m = janas_llm_model_load(path, &o, err, sizeof err);
    if (!m) {
        printf("FAIL: %s: %s\n", path, err);
        return 1;
    }
    uint32_t nv = janas_llm_model_n_vocab(m);
    float *a = malloc(sizeof(float) * nv), *b = malloc(sizeof(float) * nv);
    static int32_t t[201], r[101];
    for (int i = 0; i < 201; i++)
        t[i] = 1000 + (i * 7919) % 20000;
    int fail = feed(m, t, 200, 0, a) != 0 ||
               janas_llm_model_shift(m, 20, 100, 200) != 0 ||
               feed(m, t + 200, 1, 100, a) != 0;
    /* the same 100 tokens from the start, then the next */
    memcpy(r, t, 20 * sizeof(int32_t));
    memcpy(r + 20, t + 120, 80 * sizeof(int32_t));
    r[100] = t[200];
    fail |= feed(m, r, 101, 0, b) != 0;
    double dot = 0, na = 0, nb = 0;
    uint32_t ia = 0, ib = 0;
    for (uint32_t i = 0; i < nv; i++) {
        dot += (double)a[i] * b[i], na += (double)a[i] * a[i];
        nb += (double)b[i] * b[i];
        ia = a[i] > a[ia] ? i : ia, ib = b[i] > b[ib] ? i : ib;
    }
    double cosv = dot / sqrt(na * nb + 1e-30);
    free(a);
    free(b);
    janas_llm_model_free(m);
    /* the keys turned back and again in their 8-bit rows: about 0.975 on
       the CPU and on the card; the card's unshifted copy, 0.897 */
    if (fail || ia != ib || cosv < 0.95) {
        printf("FAIL: after the shift the logits are another text's: cos "
               "%.5f, top %u against %u%s\n",
               cosv, ia, ib, fail ? " (a call failed)" : "");
        return 1;
    }
    printf("gpu_shift_check: ok (cos %.6f)\n", cosv);
    return 0;
}
