/* SPDX-License-Identifier: GPL-3.0-or-later
   Copyright (C) 2026 Maurizio Cammalleri */
/*
 * test_model_scan.c - which files of the models' folder are offered as
 * chat models, by their names: a model's parts (its MTP block, its draft
 * heads, its vision part) and the models of other trades are not.
 */
#include <stdio.h>

#include "common/model_scan.h"

static int failures;

static void named(const char *file, int want)
{
    if (janas_model_file_not_chat(file) != want) {
        printf("%s: %s, wanted %s\n", file,
               want ? "offered as a chat model" : "left out",
               want ? "left out" : "offered");
        failures++;
    }
}

int main(void)
{
    static const char *const models[] = {
        "qwen3-4b-q4km.jns", "zaya1.5-8b-diffusion-q4km.jns",
        "gemma-4-e2b-it-q4km.gguf", "drafty-7b-q4km.jns"};
    static const char *const parts[] = {
        "qwen3.5-9b-mtp.jns", "zaya1.5-8b-diffusion-draft.jns",
        "gemma-4-e2b.vision.jns", "bge-embedding-q8.jns", "whisper-small.jns"};
    for (size_t i = 0; i < sizeof models / sizeof *models; i++)
        named(models[i], 0);
    for (size_t i = 0; i < sizeof parts / sizeof *parts; i++)
        named(parts[i], 1);
    printf("test_model_scan: %s\n", failures ? "FAILED" : "ok");
    return failures ? 1 : 0;
}
