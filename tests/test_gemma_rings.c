/* SPDX-License-Identifier: GPL-3.0-or-later
   Copyright (C) 2026 Maurizio Cammalleri */
/*
 * test_gemma_rings.c - Gemma 4's sliding-window layers keep their last
 * positions in rings (review of 15 Dec 2026): after a state is loaded, the
 * rings hold its last window alone, and a rewind whose window reaches
 * below it was accepted (zero rows read as positions); a shift with a long
 * kept start and a long drop left the dropped text in rows the next token
 * read as kept positions, and was accepted. Gemma 4 E4B from the models'
 * folder (skipped without it), 1400 positions of made-up tokens.
 */
#include <stdio.h>
#include <stdlib.h>
#include <unistd.h>

#include "common/catalog.h"
#include "llm/model.h"

static int failures;

#define CHECK(c, ...)                                                          \
    do {                                                                       \
        if (!(c)) {                                                            \
            printf(__VA_ARGS__);                                               \
            printf("\n");                                                      \
            failures++;                                                        \
        }                                                                      \
    } while (0)

#define N 1400

/* the N tokens from the start, in blocks */
static int feed(struct janas_llm_model *m, const int32_t *t, float *logits)
{
    for (uint32_t p = 0; p < N; p += 64)
        if (janas_llm_model_forward(m, t + p, N - p < 64 ? N - p : 64, p,
                                    logits, 0) != 0)
            return -1;
    return 0;
}

int main(void)
{
#if defined(__SANITIZE_THREAD__)
    /* ThreadSanitizer: its passes some 60 times slower; 4,200 positions of a
     * model of 4B took more than an hour */
    printf("test_gemma_rings: skipped under ThreadSanitizer\n");
    return 0;
#endif
    char dir[4096], path[4200], err[300];
    if (janas_models_dir(dir, sizeof dir) != 0) {
        printf("test_gemma_rings: no models' folder, skipped\n");
        return 0;
    }
    snprintf(path, sizeof path, "%s/gemma-4-e4b-it-q4km.jns", dir);
    if (access(path, R_OK) != 0) {
        printf("test_gemma_rings: %s not found, skipped\n", path);
        return 0;
    }
    static const int cpus[4] = {0, 1, 2, 3};
    struct janas_llm_options o = {.cache_bytes = 256u << 20,
                                  .n_ctx = 2048,
                                  .compute_cpus = cpus,
                                  .n_compute = 4,
                                  .io_cpus = cpus,
                                  .n_io = 1};
    struct janas_llm_model *m = janas_llm_model_load(path, &o, err, sizeof err);
    if (!m) {
        printf("FAIL: %s: %s\n", path, err);
        return 1;
    }
    static int32_t tok[N];
    for (int i = 0; i < N; i++)
        tok[i] = 1000 + (i * 7919) % 20000;
    float *logits = malloc(sizeof(float) * janas_llm_model_n_vocab(m));
    CHECK(feed(m, tok, logits) == 0, "forward");
    struct janas_llm_state *st = janas_llm_model_state_save(m, N);
    CHECK(st != NULL, "state not saved");
    if (st) {
        CHECK(janas_llm_model_state_load(m, st) == 0, "state not loaded");
        CHECK(janas_llm_model_rewind_ok(m, N), "no rewind to the state's end");
        CHECK(!janas_llm_model_rewind_ok(m, N - 100),
              "a rewind of 100 after a load taken: its window not in the "
              "rings");
        janas_llm_state_free(st);
    }
    /* again from the start: a short drop slides, a long kept start and a
       long drop cannot */
    CHECK(feed(m, tok, logits) == 0, "forward");
    CHECK(janas_llm_model_shift(m, 300, 1000, N) != 0,
          "a shift keeping 300 and dropping 1000 of 1400 taken");
    CHECK(feed(m, tok, logits) == 0, "forward");
    CHECK(janas_llm_model_shift(m, 300, 100, N) == 0,
          "a shift keeping 300 and dropping 100 of 1400 refused");
    free(logits);
    janas_llm_model_free(m);
    printf("test_gemma_rings: %s\n", failures ? "FAILED" : "ok");
    return failures ? 1 : 0;
}
