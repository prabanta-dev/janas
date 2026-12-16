/* SPDX-License-Identifier: GPL-3.0-or-later
   Copyright (C) 2026 Maurizio Cammalleri */
/*
 * gpu_parts_check.c - a pass of several sequences (janas_llm_model_
 * forward_parts) sets the GPU's whole pass aside for that call alone: one
 * such call with a single piece turned it off for the rest of the process
 * (review of 15 Dec 2026). Run with JANAS_GPU=1 JANAS_GPU_TOKEN=1 (skipped
 * on the CPU). Qwen3-0.6B from the models' folder: tokens until the GPU
 * takes them whole, one call of one piece, then 20 tokens more: the GPU
 * takes those too.
 */
#include <stdio.h>
#include <stdlib.h>
#include <unistd.h>

#include "common/catalog.h"
#include "llm/model.h"
#include "llm/model_impl.h"

static uint64_t runs(const struct janas_llm_model *m)
{
    return m->gtok_runs[0] + m->gtok_runs[1] + m->gtok_runs[2];
}

int main(void)
{
    char dir[4096], path[4200], err[300];
    if (janas_models_dir(dir, sizeof dir) != 0) {
        printf("gpu_parts_check: no models' folder, skipped\n");
        return 0;
    }
    snprintf(path, sizeof path, "%s/qwen3-0.6b-q4km.jns", dir);
    if (access(path, R_OK) != 0) {
        printf("gpu_parts_check: %s not found, skipped\n", path);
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
    float *lg = malloc(sizeof(float) * janas_llm_model_n_vocab(m));
    uint32_t pos = 0;
    int32_t t = 1000;
    for (; pos < 300 && runs(m) == 0; pos++, t++) {
        janas_llm_model_forward(m, &t, 1, pos, lg, 0);
        usleep(10000); /* the weights on their way to the GPU */
    }
    if (runs(m) == 0) {
        printf("gpu_parts_check: the GPU took no token whole, skipped\n");
        free(lg);
        janas_llm_model_free(m);
        return 0;
    }
    struct janas_llm_part p = {
        .seq = janas_llm_model_seq_own(m), .tokens = &t, .n = 1, .pos0 = pos};
    int fail = janas_llm_model_forward_parts(m, &p, 1, lg, 0) != 0;
    pos++, t++;
    uint64_t before = runs(m);
    for (int i = 0; i < 20; i++, pos++, t++)
        fail |= janas_llm_model_forward(m, &t, 1, pos, lg, 0) != 0;
    uint64_t after = runs(m);
    free(lg);
    janas_llm_model_free(m);
    if (fail || after < before + 20) {
        printf("FAIL: after one pass of parts the GPU took %llu of 20 "
               "tokens%s\n",
               (unsigned long long)(after - before),
               fail ? " (a pass failed)" : "");
        return 1;
    }
    printf("gpu_parts_check: ok\n");
    return 0;
}
