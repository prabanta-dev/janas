/* SPDX-License-Identifier: GPL-3.0-or-later
   Copyright (C) 2026 Maurizio Cammalleri */
/*
 * test_find_mtp.c - janas_llm_find_mtp (src/llm/api_find.c) with a DFlash-2
 * drafter beside the model: a file of architecture "dflash" named after the
 * model is taken when it is of the model's width and vocabulary, and left
 * with the reason when it is of another width or made for another
 * vocabulary. The files are headers and metadata only: the search opens
 * nothing more.
 */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "janas/llm.h"
#include "llm/jns_write.h"

static int failures;

#define CHECK(c, ...)                                                          \
    do {                                                                       \
        if (!(c)) {                                                            \
            fprintf(stderr, "test_find_mtp: " __VA_ARGS__);                    \
            fputc('\n', stderr);                                               \
            failures++;                                                        \
        }                                                                      \
    } while (0)

/* a file of that architecture and width with a vocabulary of n tokens */
static void write_file(const char *dir, const char *name, const char *arch,
                       uint32_t width, uint64_t n_tokens)
{
    static const char *const TOK[] = {"a", "b", "c", "d", "e", "f"};
    struct janas_jw w = {0};
    char path[4400], err[300];
    uint64_t bytes, one = 4;
    float *x = calloc(4, sizeof(float));
    janas_jw_str(&w, "general.architecture", arch);
    janas_jw_strings(&w, "tokenizer.ggml.tokens", n_tokens, TOK, NULL);
    snprintf(path, sizeof path, "%s/%s", dir, name);
    if (!x || janas_jw_tensor(&w, "some.weight", 0, 1, &one, x, 16) != 0 ||
        janas_jw_write(&w, path, arch, width, &bytes, err, sizeof err) != 0) {
        fprintf(stderr, "test_find_mtp: cannot write %s\n", path);
        exit(1);
    }
    janas_jw_free(&w);
}

static void drop(const char *dir, const char *name)
{
    char path[4400];
    snprintf(path, sizeof path, "%s/%s", dir, name);
    unlink(path);
}

int main(void)
{
    const char *tmp = getenv("TMPDIR");
    char dir[4096], model[4400], out[4400];
    snprintf(dir, sizeof dir, "%s/janas-test-find-mtp-XXXXXX",
             tmp && *tmp ? tmp : "/tmp");
    if (!mkdtemp(dir)) {
        fprintf(stderr, "test_find_mtp: no scratch folder\n");
        return 1;
    }
    write_file(dir, "glim-30b-q4km.jns", "muse-glimmer", 64, 5);
    snprintf(model, sizeof model, "%s/glim-30b-q4km.jns", dir);

    /* the model's drafter, named without the quantization */
    write_file(dir, "glim-30b-mtp.jns", "dflash", 64, 5);
    int32_t rc = janas_llm_find_mtp(model, out, (int32_t)sizeof out);
    CHECK(rc == JANAS_LLM_OK && strstr(out, "/glim-30b-mtp.jns"),
          "the drafter beside the model not taken: %s", janas_llm_last_error());
    drop(dir, "glim-30b-mtp.jns");

    /* of another width: left, with the reason */
    write_file(dir, "glim-30b-mtp.jns", "dflash", 48, 5);
    rc = janas_llm_find_mtp(model, out, (int32_t)sizeof out);
    CHECK(rc == JANAS_LLM_EMODEL && strstr(janas_llm_last_error(), "48 wide"),
          "a drafter of another width: %d, %s", (int)rc,
          janas_llm_last_error());
    drop(dir, "glim-30b-mtp.jns");

    /* made for another vocabulary */
    write_file(dir, "glim-30b-mtp.jns", "dflash", 64, 6);
    rc = janas_llm_find_mtp(model, out, (int32_t)sizeof out);
    CHECK(rc == JANAS_LLM_EMODEL &&
              strstr(janas_llm_last_error(), "vocabulary of 6"),
          "a drafter for another vocabulary: %d, %s", (int)rc,
          janas_llm_last_error());
    drop(dir, "glim-30b-mtp.jns");

    /* a drafter that fits but is not named after the model: not taken */
    write_file(dir, "other-mtp.jns", "dflash", 64, 5);
    rc = janas_llm_find_mtp(model, out, (int32_t)sizeof out);
    CHECK(rc == JANAS_LLM_EMODEL, "another model's drafter taken: %d", (int)rc);
    drop(dir, "other-mtp.jns");

    drop(dir, "glim-30b-q4km.jns");
    rmdir(dir);
    if (failures) {
        fprintf(stderr, "test_find_mtp: %d failures\n", failures);
        return 1;
    }
    printf("test_find_mtp: ok\n");
    return 0;
}
