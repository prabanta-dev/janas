/* SPDX-License-Identifier: GPL-3.0-or-later
   Copyright (C) 2026 Maurizio Cammalleri */
/*
 * hf2jns_mtp.c - the multi-token prediction (MTP) block of Qwen3-Next, or of
 * a dense Qwen3.5, from the original safetensors checkpoint into a one-layer
 * JNS file; or the block of a GGUF draft head (unsloth's MTP files of
 * Qwen3.8-Flash-Next, qwen4exp), copied as it is.
 *
 * GGUF conversions of these models drop the MTP block; the checkpoint keeps
 * it under mtp.* (bf16). This tool quantizes the matrices to Q4_K with
 * Janas's own quantizer, writes the routed experts as expert slots (so the
 * engine streams them through an expert cache, like every other layer) -
 * for a dense model, its feed-forward as the one slot, as gguf2jns does -
 * and everything else as resident tensors, named like the main model's
 * layer tensors ("blk.0.*") plus "mtp.*" for the block's own parts. The
 * metadata region is copied from the main model's JNS: the hyperparameters
 * are the same. Whether the model is dense, and how many experts it has,
 * is the main model's; the shapes are the checkpoint's.
 *
 * Conventions checked on the weights themselves: the checkpoint's RMS norms
 * are zero-centred (the effective scale is 1 + w; its norms have negative
 * means, and the main model's norms in the GGUF equal the checkpoint's plus
 * 1 exactly), and the projections keep the checkpoint's row order (every
 * row of attn_q and attn_k correlates 0.997 with the same checkpoint row).
 * The same holds for Qwen3.5-9B: its GGUF norms are the checkpoint's plus 1,
 * to the bit.
 *
 * Usage: hf2jns_mtp <main.jns> <shard.safetensors>... <out.jns>
 *        hf2jns_mtp <main.jns> hf:<owner>/<repo>[@revision] <out.jns>
 *        hf2jns_mtp <main.jns> <head.gguf> <out.jns>
 * The block may be spread over several shards: give every one that has a
 * part of it (or one file holding just the block's tensors). With hf: the
 * block's tensors alone are read from the repository on Hugging Face, with
 * range requests - Qwen3.5-9B's 487 MB instead of its 14 GB of shards -
 * into <out.jns>.mtp.safetensors, deleted once converted.
 *
 * A GGUF head holds the block as its last one (block_count less
 * nextn_predict_layers, the trunk's blocks absent): its tensors are copied
 * in their types, its token embeddings and output head left out - the
 * engine takes the main model's, as the head's "shared" files do. That
 * part, and the writer of the file, are in mtp_block.h, which gguf2jns
 * shares to write the block a whole model's GGUF keeps as its last.
 */
#define _GNU_SOURCE
#include <fcntl.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "common/hf_fetch.h"
#include "common/pool.h"
#include "llm/gguf.h"
#include "llm/jns.h"
#include "llm/quant.h"

#include "mtp_block.h"

#define MATRIX_ALIGN 256

static uint64_t align_up(uint64_t x, uint64_t a)
{
    return (x + a - 1) / a * a;
}

static _Noreturn void die(const char *msg, const char *arg)
{
    mtp_die(msg, arg);
}

/* ---- safetensors: an 8-byte header length, a JSON header, the data ---- */

struct st_file {
    FILE *f;
    char *json;
    uint64_t data_start, size; /* size: of the file */
};

struct st_tensor {
    int dims;
    uint64_t shape[4];
    uint64_t begin, end; /* data offsets */
};

static void st_open(struct st_file *s, const char *path)
{
    s->f = fopen(path, "rb");
    uint64_t n;
    if (!s->f || fread(&n, 8, 1, s->f) != 1 || n > (1u << 30))
        die("cannot read", path);
    s->json = malloc(n + 1);
    if (!s->json || fread(s->json, 1, n, s->f) != n)
        die("cannot read the header of", path);
    s->json[n] = 0;
    s->data_start = 8 + n;
    if (fseeko(s->f, 0, SEEK_END) != 0 || ftello(s->f) < (off_t)s->data_start)
        die("cannot read", path);
    s->size = (uint64_t)ftello(s->f);
}

/* Parses the entry of one tensor: {"dtype":"BF16","shape":[..],
   "data_offsets":[b,e]}. Only bf16 is accepted. */
static int st_find(const struct st_file *s, const char *name,
                   struct st_tensor *t)
{
    char key[256];
    snprintf(key, sizeof(key), "\"%s\"", name);
    const char *p = strstr(s->json, key);
    if (!p)
        return -1;
    const char *obj = strchr(p + strlen(key), '{');
    const char *end = obj ? strchr(obj, '}') : NULL;
    if (!obj || !end)
        return -1;
    const char *dt = strstr(obj, "\"dtype\"");
    const char *sh = strstr(obj, "\"shape\"");
    const char *of = strstr(obj, "\"data_offsets\"");
    if (!dt || !sh || !of || dt > end || sh > end || of > end ||
        !strstr(dt, "\"BF16\"") || strstr(dt, "\"BF16\"") > end)
        return -1;
    /* what the file says is input: every field inside the entry, a shape
       of one to four numbers, the data inside the file */
    sh = strchr(sh, '[');
    of = strchr(of, '[');
    if (!sh || !of || sh > end || of > end)
        return -1;
    t->dims = 0;
    const char *q = sh + 1;
    while (*q == ' ')
        q++;
    while (*q >= '0' && *q <= '9' && t->dims < 4) {
        t->shape[t->dims++] = strtoull(q, (char **)&q, 10);
        while (*q == ',' || *q == ' ')
            q++;
    }
    if (*q != ']' || t->dims == 0)
        return -1;
    char *r;
    t->begin = strtoull(of + 1, &r, 10);
    while (*r == ',' || *r == ' ')
        r++;
    t->end = strtoull(r, NULL, 10);
    uint64_t count = 1;
    for (int i = 0; i < t->dims; i++)
        if (t->shape[i] == 0 ||
            __builtin_mul_overflow(count, t->shape[i], &count))
            return -1;
    if (count > UINT64_MAX / 2 || t->end < t->begin ||
        t->end > s->size - s->data_start)
        return -1;
    return t->end - t->begin == 2 * count ? 0 : -1;
}

/* The shards given; a tensor is looked for in each. */
static struct st_file shards[64];
static int n_shards;

/* The tensor as float32 (malloc'd), with its element count. */
static float *st_load(const char *name, uint64_t *n, struct st_tensor *t)
{
    const struct st_file *s = NULL;
    for (int i = 0; i < n_shards && !s; i++)
        if (st_find(&shards[i], name, t) == 0)
            s = &shards[i];
    if (!s)
        die("tensor missing or not bf16", name);
    *n = (t->end - t->begin) / 2;
    uint16_t *raw = malloc(*n * 2);
    float *x = malloc(*n * sizeof(float));
    if (!raw || !x || fseeko(s->f, (off_t)(s->data_start + t->begin), 0) ||
        fread(raw, 2, *n, s->f) != *n)
        die("cannot read", name);
    for (uint64_t i = 0; i < *n; i++) {
        uint32_t u = (uint32_t)raw[i] << 16;
        memcpy(&x[i], &u, 4);
    }
    free(raw);
    return x;
}

/* ---- tensors of the output ---- */

enum { T_F32 = 0, T_F16 = 1, T_Q4K = JANAS_Q4_K };

/* Rows x cols matrix to Q4_K, rows split over the pool. */
struct quant_job {
    const float *x;
    struct janas_block_q4k *y;
    uint64_t rows, cols;
};

static void quant_worker(void *arg, int tid, int n_threads)
{
    struct quant_job *q = arg;
    for (uint64_t r = (uint64_t)tid; r < q->rows; r += (uint64_t)n_threads)
        janas_q4k_quantize(q->x + r * q->cols, q->y + r * (q->cols / JANAS_QK),
                           q->cols);
}

static uint8_t *to_q4k(struct janas_pool *pool, const float *x, uint64_t rows,
                       uint64_t cols, uint64_t *bytes)
{
    if (cols % JANAS_QK)
        die("row length not a multiple of 256", NULL);
    *bytes = rows * (cols / JANAS_QK) * sizeof(struct janas_block_q4k);
    struct janas_block_q4k *y = malloc(*bytes);
    if (!y)
        die("out of memory", NULL);
    struct quant_job q = {x, y, rows, cols};
    janas_pool_run(pool, quant_worker, &q);
    return (uint8_t *)y;
}

/* Adds a resident tensor from the checkpoint. kind: T_F32 (norms get
   +1 when norm is set), T_F16 or T_Q4K. Dims in ggml order. */
static void add(struct janas_pool *pool, const char *src, const char *dst,
                uint32_t kind, int norm)
{
    struct st_tensor t;
    uint64_t n;
    float *x = st_load(src, &n, &t);
    if (t.dims > 2)
        die("a tensor of more than two dimensions", src);
    if (n_outs == (int)(sizeof(outs) / sizeof(outs[0])))
        die("too many tensors in the block", src);
    struct out_tensor *o = &outs[n_outs++];
    snprintf(o->name, sizeof(o->name), "%s", dst);
    o->type = kind;
    /* checkpoint shape [rows, cols] -> ggml dims {cols, rows} */
    o->n_dims = t.dims == 2 && t.shape[0] > 1 ? 2 : 1;
    o->dims[0] = t.shape[t.dims - 1];
    o->dims[1] = o->n_dims == 2 ? t.shape[0] : 1;
    o->dims[2] = o->dims[3] = 1;
    if (kind == T_Q4K) {
        o->data = to_q4k(pool, x, o->dims[1], o->dims[0], &o->bytes);
    } else if (kind == T_F16) {
        uint16_t *h = malloc(n * 2);
        if (!h)
            die("out of memory", NULL);
        for (uint64_t i = 0; i < n; i++)
            h[i] = janas_fp32_to_fp16(x[i]);
        o->data = (uint8_t *)h;
        o->bytes = n * 2;
    } else {
        if (norm)
            for (uint64_t i = 0; i < n; i++)
                x[i] += 1.0f;
        o->data = malloc(n * 4);
        if (!o->data)
            die("out of memory", NULL);
        memcpy(o->data, x, n * 4);
        o->bytes = n * 4;
    }
    free(x);
    printf("  %-34s <- %s\n", dst, src);
}

/* The checkpoint's name of a feed-forward matrix of the block: expert e's,
   or the dense one's. */
static void slot_name(char *nm, size_t len, const char *layer, int dense,
                      uint32_t e, const char *part)
{
    if (dense)
        snprintf(nm, len, "%smlp.%s.weight", layer, part);
    else
        snprintf(nm, len, "%smlp.experts.%u.%s.weight", layer, e, part);
}

/* The shape of a tensor, from whichever shard has it. */
static int shape_of(const char *name, struct st_tensor *t)
{
    for (int i = 0; i < n_shards; i++)
        if (st_find(&shards[i], name, t) == 0)
            return 1;
    return 0;
}

/* ---- a safetensors checkpoint: quantized here ---- */

static struct janas_pool *ckpt_pool;
static int ckpt_dense;
static const char *const ckpt_parts[3] = {"gate_proj", "up_proj", "down_proj"};
#define CKPT_LAYER "mtp.layers.0."

static void ckpt_collect(const struct janas_jns *main_j,
                         struct janas_jns_layer *ly)
{
    /* a dense model is one expert a layer with no router (gguf2jns) */
    const uint32_t n_exp = (uint32_t)main_j->h.n_expert;
    const int dense = ckpt_dense = n_exp == 1;
    struct janas_pool *pool = ckpt_pool;
    const char *L = CKPT_LAYER;
    char a[160];
#define SRC(x) (snprintf(a, sizeof(a), "%s%s", L, x), a)
    add(pool, SRC("input_layernorm.weight"), "blk.0.attn_norm.weight", T_F32,
        1);
    add(pool, SRC("self_attn.q_proj.weight"), "blk.0.attn_q.weight", T_Q4K, 0);
    add(pool, SRC("self_attn.k_proj.weight"), "blk.0.attn_k.weight", T_Q4K, 0);
    add(pool, SRC("self_attn.v_proj.weight"), "blk.0.attn_v.weight", T_Q4K, 0);
    add(pool, SRC("self_attn.o_proj.weight"), "blk.0.attn_output.weight", T_Q4K,
        0);
    add(pool, SRC("self_attn.q_norm.weight"), "blk.0.attn_q_norm.weight", T_F32,
        1);
    add(pool, SRC("self_attn.k_norm.weight"), "blk.0.attn_k_norm.weight", T_F32,
        1);
    add(pool, SRC("post_attention_layernorm.weight"),
        "blk.0.post_attention_norm.weight", T_F32, 1);
    if (!dense) {
        add(pool, SRC("mlp.gate.weight"), "blk.0.ffn_gate_inp.weight", T_F32,
            0);
        add(pool, SRC("mlp.shared_expert.gate_proj.weight"),
            "blk.0.ffn_gate_shexp.weight", T_Q4K, 0);
        add(pool, SRC("mlp.shared_expert.up_proj.weight"),
            "blk.0.ffn_up_shexp.weight", T_Q4K, 0);
        add(pool, SRC("mlp.shared_expert.down_proj.weight"),
            "blk.0.ffn_down_shexp.weight", T_Q4K, 0);
        add(pool, SRC("mlp.shared_expert_gate.weight"),
            "blk.0.ffn_gate_inp_shexp.weight", T_F16, 0);
    }
    add(pool, "mtp.fc.weight", "mtp.eh_proj.weight", T_Q4K, 0);
    add(pool, "mtp.pre_fc_norm_embedding.weight", "mtp.enorm.weight", T_F32, 1);
    add(pool, "mtp.pre_fc_norm_hidden.weight", "mtp.hnorm.weight", T_F32, 1);
    add(pool, "mtp.norm.weight", "mtp.norm.weight", T_F32, 1);

    /* expert slot: gate, up, down in Q4_K, shaped as the checkpoint's first
       expert (Qwen3-Next: 512 x 2048, 512 x 2048, 2048 x 512), or as its
       dense feed-forward */
    uint64_t off = 0;
    uint32_t rows[3], cols[3];
    for (int p = 0; p < 3; p++) {
        char nm[160];
        slot_name(nm, sizeof(nm), L, dense, 0, ckpt_parts[p]);
        struct st_tensor t;
        if (n_shards == 0 || !shape_of(nm, &t) || t.dims != 2)
            die("feed-forward matrix missing or not 2-D", nm);
        rows[p] = (uint32_t)t.shape[0];
        cols[p] = (uint32_t)t.shape[1];
    }
    for (int p = 0; p < 3; p++) {
        off = align_up(off, MATRIX_ALIGN);
        ly->m[p] = (struct janas_jns_matrix){
            .type = JANAS_Q4_K,
            .rows = rows[p],
            .cols = cols[p],
            .offset = off,
            .bytes = (uint64_t)rows[p] * cols[p] / JANAS_QK *
                     sizeof(struct janas_block_q4k)};
        off += ly->m[p].bytes;
    }
    ly->slot_bytes = align_up(off, JANAS_JNS_ALIGN);
    /* no bit planes: the three levels of a version 3 slot are all of it
       (left at zero, the file was refused: issue #6) */
    for (int i = 0; i < 3; i++)
        ly->level_bytes[i] = ly->slot_bytes;
#undef SRC
}

/* expert e's slot, quantized from the checkpoint */
static void ckpt_slot(const struct janas_jns_layer *ly, uint32_t e,
                      uint8_t *slot)
{
    for (int p = 0; p < 3; p++) {
        char nm[160];
        slot_name(nm, sizeof(nm), CKPT_LAYER, ckpt_dense, e, ckpt_parts[p]);
        struct st_tensor t;
        uint64_t n, bytes;
        float *x = st_load(nm, &n, &t);
        if (t.dims != 2 || t.shape[0] != ly->m[p].rows ||
            t.shape[1] != ly->m[p].cols)
            die("unexpected expert shape", nm);
        uint8_t *q = to_q4k(ckpt_pool, x, ly->m[p].rows, ly->m[p].cols, &bytes);
        memcpy(slot + ly->m[p].offset, q, bytes);
        free(q);
        free(x);
    }
}

int main(int argc, char **argv)
{
    if (argc < 4 || argc - 3 > (int)(sizeof(shards) / sizeof(shards[0]))) {
        fprintf(stderr, "usage: hf2jns_mtp <main.jns> <shard.safetensors>... "
                        "<out.jns>\n"
                        "       hf2jns_mtp <main.jns> <head.gguf> <out.jns>\n");
        return 2;
    }
    mtp_prog = "hf2jns_mtp";
    const char *out_path = argv[argc - 1];
    struct janas_jns main_j;
    char err[256];
    if (janas_jns_open(argv[1], &main_j, err, sizeof(err)) != 0)
        die(err, argv[1]);
    size_t la = strlen(argv[2]);
    int gguf = argc == 4 && la > 5 && !strcmp(argv[2] + la - 5, ".gguf");
    char fetched[4096] = "";
    struct janas_jns_layer ly = {0};
    struct janas_pool *pool = NULL;
    if (gguf) {
        mtp_gguf_collect(&main_j, (const char *const[]){argv[2]}, 1, &ly);
    } else {
        for (int i = 2; i < argc - 1; i++) {
            if (strncmp(argv[i], "hf:", 3) == 0) {
                if (*fetched)
                    die("one hf: repository at a time", argv[i]);
                char repo[512], *rev;
                snprintf(repo, sizeof(repo), "%s", argv[i] + 3);
                if ((rev = strchr(repo, '@')))
                    *rev++ = 0;
                snprintf(fetched, sizeof(fetched), "%s.mtp.safetensors",
                         out_path);
                if (janas_hf_fetch_tensors(repo, rev, "mtp.", fetched, err,
                                           sizeof(err)) < 0) {
                    remove(fetched);
                    die(err, NULL);
                }
                st_open(&shards[n_shards++], fetched);
            } else {
                st_open(&shards[n_shards++], argv[i]);
            }
        }
        int cpus[64], nt = 12;
        for (int i = 0; i < nt; i++)
            cpus[i] = i;
        pool = ckpt_pool = janas_pool_create(nt, cpus);
        ckpt_collect(&main_j, &ly);
    }

    mtp_write(&main_j, &ly, gguf ? mtp_gguf_slot : ckpt_slot, out_path);
    if (pool)
        janas_pool_destroy(pool);
    if (gguf)
        mtp_gguf_close();
    janas_jns_close(&main_j);
    if (*fetched)
        remove(fetched);
    return 0;
}
