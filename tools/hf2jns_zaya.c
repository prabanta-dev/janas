/* SPDX-License-Identifier: GPL-3.0-or-later
   Copyright (C) 2026 Maurizio Cammalleri */
/*
 * hf2jns_zaya.c - the draft heads of a ZAYA "Diffusion" model (Zyphra's
 * ZAYA1.5-8B-Diffusion: draft-heads.safetensors, which its GGUF files do
 * not hold) into a JNS file beside the model, which the engine loads as it
 * loads an MTP block (model_zaya_draft.c).
 *
 * The model drafts by itself: rows of a mask token after the newest token
 * go through its own layers, and these heads turn each one's final state
 * into the next tokens' logits - a projection to the vocabulary, plus what
 * the token drafted before adds through a low-rank table ("Markov head"):
 *
 *   logits = h . out^T + w1[token before] . w2
 *
 * The checkpoint (bf16): diffusion_output_layer.weight [vocab, d],
 * diffusion_markov_head.w1 [vocab, rank], diffusion_markov_head.w2 [rank,
 * vocab]. As the engine has them, the rows of the model's own vocabulary
 * alone (the checkpoint's table is longer than the tokenizer):
 *
 *   zaya.draft_out.weight   Q8_0  d -> vocab
 *   zaya.markov_w1.weight   F16   a token's row of rank numbers
 *   zaya.markov_w2t.weight  Q8_0  rank -> vocab (w2 transposed: a product
 *                                 as the projection's)
 *   zaya.draft              F32   the block of mask rows, the mask token,
 *                                 the rank (config.json's single_forward)
 *
 * Eight bits: these make proposals, which the model itself checks - what
 * their precision changes is how many are accepted, not the text's law.
 * The metadata region is the main model's.
 *
 * Usage: hf2jns_zaya <main.jns> <config.json> <draft-heads.safetensors>
 *                    <out.jns>
 */
#define _GNU_SOURCE
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "common/pool.h"
#include "llm/jns.h"
#include "llm/json.h"
#include "llm/quant.h"

#include "mtp_block.h"

static _Noreturn void die(const char *msg, const char *arg)
{
    mtp_die(msg, arg);
}

#include "st_read.h"

/* A tensor of the output made here: n_dims dims in ggml order, its bytes
   (taken over). */
static void add_made(const char *name, uint32_t type, uint64_t cols,
                     uint64_t rows, uint8_t *data, uint64_t bytes)
{
    if (n_outs == (int)(sizeof(outs) / sizeof(outs[0])))
        die("too many tensors", name);
    struct out_tensor *o = &outs[n_outs++];
    snprintf(o->name, sizeof(o->name), "%s", name);
    o->type = type;
    o->n_dims = rows > 1 ? 2 : 1;
    o->dims[0] = cols;
    o->dims[1] = rows;
    o->dims[2] = o->dims[3] = 1;
    o->data = data;
    o->bytes = bytes;
    printf("  %-26s %llu x %llu, %.1f MB\n", name, (unsigned long long)rows,
           (unsigned long long)cols, (double)bytes / 1e6);
}

/* The checkpoint's matrix name [r, c] as floats, its shape checked. */
static float *matrix(const char *name, uint64_t r, uint64_t c)
{
    struct st_tensor t;
    uint64_t n;
    float *x = st_load(name, &n, &t);
    if (t.dims != 2 || t.shape[0] != r || t.shape[1] != c)
        die("a tensor of another shape", name);
    return x;
}

/* the file's one slot: zeros */
static void no_slot(const struct janas_jns_layer *ly, uint32_t e, uint8_t *slot)
{
    (void)ly;
    (void)e;
    (void)slot;
}

int main(int argc, char **argv)
{
    if (argc != 5) {
        fprintf(stderr, "usage: hf2jns_zaya <main.jns> <config.json> "
                        "<draft-heads.safetensors> <out.jns>\n");
        return 2;
    }
    (void)add; /* st_read.h's: the tensors here are cut or turned first */
    mtp_prog = "hf2jns_zaya";
    struct janas_jns main_j;
    char err[256];
    if (janas_jns_open(argv[1], &main_j, err, sizeof(err)) != 0)
        die(err, argv[1]);
    if (strncmp(main_j.h.arch, "zaya", 4) != 0)
        die("not a ZAYA model", argv[1]);
    const struct janas_jns_tensor *te =
        janas_jns_tensor(&main_j, "token_embd.weight");
    uint64_t nv = te && te->n_dims == 2 ? te->dims[1] : 0, d = main_j.h.d_model;
    if (!nv)
        die("the model's token embeddings missing", argv[1]);
    /* the heads' configuration */
    FILE *cf = fopen(argv[2], "rb");
    static char ctext[1 << 16];
    size_t cn = cf ? fread(ctext, 1, sizeof(ctext) - 1, cf) : 0;
    if (!cf || cn == 0 || cn == sizeof(ctext) - 1)
        die("cannot read", argv[2]);
    fclose(cf);
    struct janas_json_doc *doc = janas_json_parse(ctext, cn, err, sizeof(err));
    if (!doc)
        die(err, argv[2]);
    const struct janas_json *c = janas_json_root(doc);
    const struct janas_json *sf = janas_json_get(c, "single_forward");
    uint64_t cv = (uint64_t)janas_json_num(janas_json_get(c, "vocab_size"), 0),
             cd = (uint64_t)janas_json_num(janas_json_get(c, "hidden_size"), 0);
    float conf[3] = {
        (float)janas_json_num(sf ? janas_json_get(sf, "block_size") : NULL, 0),
        (float)janas_json_num(sf ? janas_json_get(sf, "mask_token_id") : NULL,
                              -1),
        (float)janas_json_num(sf ? janas_json_get(sf, "markov_rank") : NULL,
                              0)};
    uint64_t rank = (uint64_t)conf[2];
    if (!sf || conf[0] < 2 || conf[1] < 0 || conf[1] >= (float)nv || !rank ||
        rank % 32 || cd != d || cv < nv || d % 32)
        die("not the configuration of this model's draft heads", argv[2]);
    janas_json_free(doc);
    st_open(&shards[n_shards++], argv[3]);
    printf("ZAYA draft heads for %s: width %llu, vocabulary %llu (the "
           "checkpoint's %llu), rank %llu, %g mask rows, mask token %g\n",
           main_j.h.arch, (unsigned long long)d, (unsigned long long)nv,
           (unsigned long long)cv, (unsigned long long)rank, (double)conf[0],
           (double)conf[1]);

    uint64_t bytes;
    /* the projection: the vocabulary's rows, eight bits */
    float *x = matrix("diffusion_output_layer.weight", cv, d);
    uint8_t *q = to_q8(x, nv * d, &bytes);
    free(x);
    add_made("zaya.draft_out.weight", T_Q8, d, nv, q, bytes);
    /* a token's row of the low-rank table, half precision */
    x = matrix("diffusion_markov_head.w1", cv, rank);
    uint16_t *h = malloc(nv * rank * 2);
    if (!h)
        die("out of memory", NULL);
    for (uint64_t i = 0; i < nv * rank; i++)
        h[i] = janas_fp32_to_fp16(x[i]);
    free(x);
    add_made("zaya.markov_w1.weight", T_F16, rank, nv, (uint8_t *)h,
             nv * rank * 2);
    /* its other side, turned so that a token's weights are a row */
    x = matrix("diffusion_markov_head.w2", rank, cv);
    float *xt = malloc(nv * rank * sizeof(float));
    if (!xt)
        die("out of memory", NULL);
    for (uint64_t v = 0; v < nv; v++)
        for (uint64_t r = 0; r < rank; r++)
            xt[v * rank + r] = x[r * cv + v];
    free(x);
    q = to_q8(xt, nv * rank, &bytes);
    free(xt);
    add_made("zaya.markov_w2t.weight", T_Q8, rank, nv, q, bytes);
    uint8_t *cfb = malloc(sizeof(conf));
    if (!cfb)
        die("out of memory", NULL);
    memcpy(cfb, conf, sizeof(conf));
    add_made("zaya.draft", T_F32, 3, 1, cfb, sizeof(conf));

    /* the file's layout wants a layer and a slot: the smallest there is,
       three matrices of one row of zeros, read by nothing */
    struct janas_jns_layer ly = {.slot_bytes = JANAS_JNS_ALIGN};
    for (int p = 0; p < 3; p++)
        ly.m[p] =
            (struct janas_jns_matrix){.type = JANAS_Q8_0,
                                      .rows = 1,
                                      .cols = 32,
                                      .offset = 256 * (uint64_t)p,
                                      .bytes = sizeof(struct janas_block_q8_0)};
    for (int i = 0; i < 3; i++)
        ly.level_bytes[i] = ly.slot_bytes;
    mtp_n_slots = 1;
    mtp_write(&main_j, &ly, no_slot, argv[4]);
    janas_jns_close(&main_j);
    return 0;
}
