/* SPDX-License-Identifier: GPL-3.0-or-later
   Copyright (C) 2026 Maurizio Cammalleri */
/*
 * hf2jns_eagle3.c - an EAGLE-3 draft head (Li et al., 2025: one decoder
 * layer that reads three of the main model's hidden states) from its
 * safetensors checkpoint into a one-layer JNS file beside its model, which
 * the engine loads as it loads an MTP block (model_eagle.c).
 *
 * The checkpoint (SpecForge's LlamaForCausalLMEagle3, vLLM's and
 * AngelSlim's Eagle3LlamaForCausalLM): fc [d, 3d] fuses the inputs of three
 * of the main model's layers; midlayer.* is a Llama layer whose attention
 * reads [norm(embedding); norm(fused)] (2d wide, input_layernorm and
 * hidden_norm); norm and lm_head [draft_vocab, d] give logits over a draft
 * vocabulary whose ids d2t maps back (the target id of draft id i is i +
 * d2t[i]). Its norms are plain RMS norms (no +1). As the engine has it:
 *
 *   eagle3.fc.weight       Q4_K  3d -> d
 *   eagle3.layers          F32   the three layers whose input is read: the
 *                                checkpoint's eagle_aux_hidden_state_layer_ids,
 *                                else 2, n_layer / 2, n_layer - 3 (as the
 *                                reference and llama.cpp take them)
 *   eagle3.hidden_norm     F32   on the fused state
 *   eagle3.norm            F32   the output norm
 *   eagle3.lm_head         Q4_K  d -> draft_vocab
 *   eagle3.d2t             F32   the target id of each draft id (exact
 *                                below 2^24)
 *   blk.0.attn_norm        F32   input_layernorm (on the embedding)
 *   blk.0.attn_q/k/v       Q4_K  2d -> heads
 *   blk.0.attn_output      Q4_K
 *   blk.0.ffn_norm         F32   post_attention_layernorm
 *   the feed-forward       Q4_K  the file's one slot (gate, up, down)
 *
 * The metadata region is the main model's (its tokenizer, its geometry).
 * The head must have the main model's width, heads and RoPE: its attention
 * runs on the engine's attention of the model (model_eagle.c).
 *
 * Usage: hf2jns_eagle3 <main.jns> <config.json> <model.safetensors> <out.jns>
 *                      [q8]
 * q8: its matrices in Q8_0 instead of Q4_K (twice the bytes).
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
#include "llm/model.h"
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

#include "st_read.h"

/* a float tensor made here (the layers' ids, the d2t table) */
static void add_floats(const char *name, const float *v, uint64_t n)
{
    if (n_outs == (int)(sizeof(outs) / sizeof(outs[0])))
        die("too many tensors", name);
    struct out_tensor *o = &outs[n_outs++];
    snprintf(o->name, sizeof(o->name), "%s", name);
    o->type = 0;
    o->n_dims = 1;
    o->dims[0] = n;
    o->dims[1] = o->dims[2] = o->dims[3] = 1;
    o->bytes = n * sizeof(float);
    o->data = malloc(o->bytes);
    if (!o->data)
        die("out of memory", NULL);
    memcpy(o->data, v, o->bytes);
    printf("  %-34s %llu numbers\n", name, (unsigned long long)n);
}

/* the mean of a norm's weights: a plain RMS norm's are near 1 */
static double norm_mean(const char *name)
{
    struct st_tensor t;
    uint64_t n;
    float *x = st_load(name, &n, &t);
    double s = 0;
    for (uint64_t i = 0; i < n; i++)
        s += x[i];
    free(x);
    return s / (double)n;
}

static struct janas_pool *pool;
static uint32_t qkind = T_Q4K; /* the matrices' type: Q4_K, or Q8_0 */
static const char *const parts[3] = {"gate_proj", "up_proj", "down_proj"};

static void slot_of(const struct janas_jns_layer *ly, uint32_t e, uint8_t *slot)
{
    (void)e;
    for (int p = 0; p < 3; p++) {
        char nm[96];
        snprintf(nm, sizeof(nm), "midlayer.mlp.%s.weight", parts[p]);
        struct st_tensor t;
        uint64_t n, bytes;
        float *x = st_load(nm, &n, &t);
        uint8_t *q = qkind == T_Q8 ? to_q8(x, n, &bytes)
                                   : to_q4k(pool, x, ly->m[p].rows,
                                            ly->m[p].cols, &bytes);
        memcpy(slot + ly->m[p].offset, q, bytes);
        free(q);
        free(x);
    }
}

static uint32_t meta(const struct janas_jns *j, const char *arch,
                     const char *key)
{
    char k[96];
    uint32_t v = 0;
    snprintf(k, sizeof(k), "%.32s.%s", arch, key);
    janas_jns_meta_u32(j, k, &v);
    return v;
}

static double cfg_num(const struct janas_json *c, const char *key, double def)
{
    return janas_json_num(janas_json_get(c, key), def);
}

int main(int argc, char **argv)
{
    if (argc != 5 && !(argc == 6 && !strcmp(argv[5], "q8"))) {
        fprintf(stderr, "usage: hf2jns_eagle3 <main.jns> <config.json> "
                        "<model.safetensors> <out.jns>\n");
        return 2;
    }
    mtp_prog = "hf2jns_eagle3";
    if (argc == 6)
        qkind = T_Q8;
    struct janas_jns main_j;
    char err[256];
    if (janas_jns_open(argv[1], &main_j, err, sizeof(err)) != 0)
        die(err, argv[1]);
    /* the head's configuration */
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
    uint32_t d = (uint32_t)cfg_num(c, "hidden_size", 0),
             nh = (uint32_t)cfg_num(c, "num_attention_heads", 0),
             nkv = (uint32_t)cfg_num(c, "num_key_value_heads", 0),
             ff = (uint32_t)cfg_num(c, "intermediate_size", 0),
             dv = (uint32_t)cfg_num(c, "draft_vocab_size", 0),
             layers = (uint32_t)cfg_num(c, "num_hidden_layers", 0);
    uint32_t hd = (uint32_t)cfg_num(c, "head_dim", nh ? (double)d / nh : 0);
    double theta = cfg_num(c, "rope_theta", 0);
    if (layers != 1 || !d || !nh || !nkv || !ff || !dv || !hd)
        die("not an EAGLE-3 head's configuration", argv[2]);
    const struct janas_json *jt = janas_json_get(c, "norm_before_fc");
    if (jt && jt->type == JANAS_JSON_TRUE)
        die("a head with a norm before fc (EAGLE-3.1): not yet taken", NULL);
    jt = janas_json_get(c, "norm_before_residual");
    if (jt && jt->type == JANAS_JSON_TRUE)
        die("a head whose residual is normed (norm_before_residual): not "
            "yet taken",
            NULL);
    /* the main model's geometry, which the head shares */
    const char *arch = main_j.h.arch;
    uint32_t L = janas_llm_main_layers(&main_j);
    char kf[96];
    float base = 0;
    snprintf(kf, sizeof(kf), "%.32s.rope.freq_base", arch);
    janas_jns_meta_f32(&main_j, kf, &base);
    uint32_t mh = meta(&main_j, arch, "attention.head_count"),
             mkv = meta(&main_j, arch, "attention.head_count_kv"),
             mhd = meta(&main_j, arch, "attention.key_length");
    if (!mhd && mh)
        mhd = (uint32_t)main_j.h.d_model / mh;
    if (d != main_j.h.d_model || nh != mh || nkv != mkv || hd != mhd ||
        (theta > 0 && fabs(theta - base) > 1e-3 * base)) {
        fprintf(stderr,
                "hf2jns_eagle3: the head (width %u, heads %u/%u of %u, RoPE "
                "%.0f) is not shaped as the model (%u, %u/%u of %u, %.0f)\n",
                d, nh, nkv, hd, theta, (unsigned)main_j.h.d_model, mh, mkv, mhd,
                base);
        return 1;
    }
    float ids[3] = {2.0f, (float)(L / 2), (float)(L - 3)};
    const struct janas_json *aux =
        janas_json_get(c, "eagle_aux_hidden_state_layer_ids");
    if (aux && aux->type == JANAS_JSON_ARRAY) {
        if (aux->n != 3)
            die("eagle_aux_hidden_state_layer_ids: not three layers", NULL);
        int i = 0;
        for (const struct janas_json *v = aux->child; v; v = v->next)
            ids[i++] = (float)janas_json_num(v, -1);
    }
    for (int i = 0; i < 3; i++)
        if (ids[i] < 0 || ids[i] >= (float)L)
            die("a layer to read outside the model", NULL);
    janas_json_free(doc);

    st_open(&shards[n_shards++], argv[3]);
    int cpus[64], nt = 12;
    for (int i = 0; i < nt; i++)
        cpus[i] = i;
    pool = janas_pool_create(nt, cpus);
    printf("EAGLE-3 head for %s: width %u, %u heads (%u for keys and "
           "values) of %u, feed-forward %u, draft vocabulary %u, layers "
           "read %.0f %.0f %.0f of %u\n",
           arch, d, nh, nkv, hd, ff, dv, ids[0], ids[1], ids[2], L);
    /* plain RMS norms, as Llama's: their means near 1 (a zero-centred
       norm, Qwen3.5's, sits near 0 and would want a 1 added) */
    const char *norms[] = {
        "midlayer.input_layernorm.weight", "midlayer.hidden_norm.weight",
        "midlayer.post_attention_layernorm.weight", "norm.weight"};
    for (int i = 0; i < 4; i++) {
        double mn = norm_mean(norms[i]);
        printf("  mean of %s: %.3f\n", norms[i], mn);
        if (mn < 0.2)
            die("a norm that looks zero-centred: not a plain RMS norm",
                norms[i]);
    }
    add(pool, "fc.weight", "eagle3.fc.weight", qkind, 0);
    add(pool, "midlayer.hidden_norm.weight", "eagle3.hidden_norm.weight", T_F32,
        0);
    add(pool, "norm.weight", "eagle3.norm.weight", T_F32, 0);
    add(pool, "lm_head.weight", "eagle3.lm_head.weight", qkind, 0);
    add(pool, "midlayer.input_layernorm.weight", "blk.0.attn_norm.weight",
        T_F32, 0);
    add(pool, "midlayer.self_attn.q_proj.weight", "blk.0.attn_q.weight", qkind,
        0);
    add(pool, "midlayer.self_attn.k_proj.weight", "blk.0.attn_k.weight", qkind,
        0);
    add(pool, "midlayer.self_attn.v_proj.weight", "blk.0.attn_v.weight", qkind,
        0);
    add(pool, "midlayer.self_attn.o_proj.weight", "blk.0.attn_output.weight",
        qkind, 0);
    add(pool, "midlayer.post_attention_layernorm.weight",
        "blk.0.ffn_norm.weight", T_F32, 0);
    add_floats("eagle3.layers", ids, 3);
    /* d2t: offsets in the checkpoint, target ids here - each in the main
       vocabulary, none twice */
    struct st_tensor t;
    if (st_find_type(&shards[0], "d2t", "I64", 8, &t) != 0 ||
        (t.end - t.begin) / 8 != dv)
        die("d2t missing, not I64, or not of the draft vocabulary's size",
            NULL);
    int64_t *off = malloc(dv * 8);
    float *map = malloc(dv * sizeof(float));
    /* the main vocabulary: its token embeddings' rows */
    const struct janas_jns_tensor *te =
        janas_jns_tensor(&main_j, "token_embd.weight");
    uint32_t nv = te && te->n_dims == 2 ? (uint32_t)te->dims[1] : 0;
    if (!nv)
        die("the model's token embeddings missing", argv[1]);
    uint8_t *seen = calloc(nv, 1);
    if (!off || !map || !seen ||
        fseeko(shards[0].f, (off_t)(shards[0].data_start + t.begin), 0) ||
        fread(off, 8, dv, shards[0].f) != dv)
        die("cannot read d2t", NULL);
    for (uint32_t i = 0; i < dv; i++) {
        int64_t id = (int64_t)i + off[i];
        if (id < 0 || id >= (int64_t)nv || seen[id])
            die("d2t: a target id outside the vocabulary, or twice", NULL);
        seen[id] = 1;
        map[i] = (float)id;
    }
    add_floats("eagle3.d2t", map, dv);
    free(off);
    free(map);
    free(seen);

    /* the feed-forward: the file's one slot */
    struct janas_jns_layer ly = {0};
    uint64_t at = 0;
    for (int p = 0; p < 3; p++) {
        char nm[96];
        snprintf(nm, sizeof(nm), "midlayer.mlp.%s.weight", parts[p]);
        if (st_find(&shards[0], nm, &t) != 0 || t.dims != 2)
            die("feed-forward matrix missing or not 2-D", nm);
        at = align_up(at, MATRIX_ALIGN);
        ly.m[p] = (struct janas_jns_matrix){
            .type = qkind,
            .rows = (uint32_t)t.shape[0],
            .cols = (uint32_t)t.shape[1],
            .offset = at,
            .bytes = qkind == T_Q8 ? t.shape[0] * t.shape[1] / 32 *
                                         sizeof(struct janas_block_q8_0)
                                   : t.shape[0] * t.shape[1] / JANAS_QK *
                                         sizeof(struct janas_block_q4k)};
        at += ly.m[p].bytes;
    }
    ly.slot_bytes = align_up(at, JANAS_JNS_ALIGN);
    for (int i = 0; i < 3; i++)
        ly.level_bytes[i] = ly.slot_bytes;
    mtp_n_slots = 1;
    mtp_write(&main_j, &ly, slot_of, argv[4]);
    janas_pool_destroy(pool);
    janas_jns_close(&main_j);
    return 0;
}
