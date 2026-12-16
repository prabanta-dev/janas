/* SPDX-License-Identifier: GPL-3.0-or-later
   Copyright (C) 2026 Maurizio Cammalleri */
/*
 * test_prefill_block.c - the prompt's block is even whatever is asked
 * (JANAS_PREFILL_BLOCK, a caller's least block): the NPU's whole layers run
 * a block in two halves, and an odd one wrote a row past each half's
 * buffers and lost the block's last token (review of 15 Dec 2026).
 * Qwen3-0.6B's file from the models' folder (skipped without it).
 */
#include <stdio.h>
#include <stdlib.h>
#include <unistd.h>

#include "common/catalog.h"
#include "llm/jns.h"
#include "llm/model.h"

int main(void)
{
    char dir[4096], path[4200], err[300];
    if (janas_models_dir(dir, sizeof dir) != 0) {
        printf("test_prefill_block: no models' folder, skipped\n");
        return 0;
    }
    snprintf(path, sizeof path, "%s/qwen3-0.6b-q4km.jns", dir);
    struct janas_jns j;
    if (access(path, R_OK) != 0 ||
        janas_jns_open(path, &j, err, sizeof err) != 0) {
        printf("test_prefill_block: %s not read, skipped\n", path);
        return 0;
    }
    int fail = 0;
    static const char *const asked[] = {"257", "65", "4095", "300"};
    for (int i = 0; i < 4; i++) {
        setenv("JANAS_PREFILL_BLOCK", asked[i], 1);
        uint32_t b = janas_llm_prefill_block(&j, 0);
        if (b & 1) {
            printf("FAIL: JANAS_PREFILL_BLOCK=%s gave a block of %u\n",
                   asked[i], b);
            fail = 1;
        }
    }
    unsetenv("JANAS_PREFILL_BLOCK");
    uint32_t b = janas_llm_prefill_block(&j, 129);
    if (b & 1) {
        printf("FAIL: at least 129 gave a block of %u\n", b);
        fail = 1;
    }
    janas_jns_close(&j);
    printf("test_prefill_block: %s\n", fail ? "FAILED" : "ok");
    return fail;
}
