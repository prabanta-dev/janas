/* SPDX-License-Identifier: GPL-3.0-or-later
   Copyright (C) 2026 Maurizio Cammalleri */
/*
 * mtp_block.h - a multi-token prediction (MTP) block as a one-layer JNS
 * file beside its model, as the engine finds it (src/llm/api_find.c): the
 * block's tensors, its expert slots, and the writer. Shared by hf2jns_mtp,
 * which fills the block from a checkpoint or from a GGUF head, and gguf2jns,
 * which writes the block a GGUF keeps as its last one (unsloth's Qwen4,
 * issue #86) beside the model it converts.
 *
 * A GGUF head holds the block as its last one (block_count less
 * nextn_predict_layers): its tensors are copied in their types, blk.N.* as
 * blk.0.* and blk.N.nextn.* as mtp.*, its experts' three-dimensional tensors
 * cut into the slots (a dense head's feed-forward, Qwen3.8-27B's, the one
 * slot); every other tensor of the file - the token embeddings and output
 * head of a head, the trunk of a whole model - is left out: the engine takes
 * the main model's. Its norms are the GGUF's, already in their effective
 * form. The GGUF may be split in parts: the block's tensors are looked for
 * in all of them.
 *
 * The metadata region is copied from the main model's JNS: the
 * hyperparameters are the same.
 */
#ifndef JANAS_TOOLS_MTP_BLOCK_H
#define JANAS_TOOLS_MTP_BLOCK_H

#include <fcntl.h>
#include <setjmp.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "llm/gguf.h"
#include "llm/jns.h"
#include "llm/quant.h"

#define MTP_MATRIX_ALIGN 256
#define MTP_MAX_PARTS 256

/* the program's name in its messages, and where a failure goes back to
   (gguf2jns: the model is written already) instead of exit(1) */
static const char *mtp_prog = "mtp";
static jmp_buf *mtp_catch;

static _Noreturn void mtp_die(const char *msg, const char *arg)
{
    fprintf(stderr, "%s: %s%s%s\n", mtp_prog, msg, arg ? ": " : "",
            arg ? arg : "");
    if (mtp_catch)
        longjmp(*mtp_catch, 1);
    exit(1);
}

static uint64_t mtp_align_up(uint64_t x, uint64_t a)
{
    return (x + a - 1) / a * a;
}

/* ---- the block's resident tensors ---- */

struct out_tensor {
    char name[64];
    uint32_t type, n_dims;
    uint64_t dims[4];
    uint8_t *data;
    uint64_t bytes, offset;
};

static struct out_tensor outs[64];
static int n_outs;
/* the slots of the file: the main model's experts, or (set) this many - an
   EAGLE-3 head's dense feed-forward the one slot (hf2jns_eagle3) */
static uint32_t mtp_n_slots;

/* ---- a GGUF holding the block as its last one ---- */

static struct {
    struct janas_gguf g;
    int fd;
} mtp_parts[MTP_MAX_PARTS];
static int mtp_n_parts;
/* the experts' tensors: gate, up, down, and their parts */
static const struct janas_gguf_tensor *mtp_exp[3];
static int mtp_exp_part[3];

/* n bytes at offset at of a part's data */
static void mtp_read(int part, uint64_t at, void *dst, uint64_t n,
                     const char *what)
{
    at += mtp_parts[part].g.data_start;
    for (uint64_t done = 0; done < n;) {
        ssize_t r = pread(mtp_parts[part].fd, (uint8_t *)dst + done, n - done,
                          (off_t)(at + done));
        if (r <= 0)
            mtp_die("cannot read", what);
        done += (uint64_t)r;
    }
}

/*
 * A pair of matrices llama.cpp's converter fuses by their rows since its
 * Qwen4 (December 2026): the hyper-connections' down and inject, written
 * apart as the engine reads them, the same bytes (gguf2jns does the same
 * for the trunk).
 */
static void mtp_split_fused(struct out_tensor *o, const char *arch,
                            const char *path)
{
    static const struct {
        const char *fused, *a, *b;
    } F[] = {{"hc_attn_down_inject.weight", "hc_attn_down.weight",
              "hc_attn_inject.weight"},
             {"hc_ffn_down_inject.weight", "hc_ffn_down.weight",
              "hc_ffn_inject.weight"}};
    size_t nl = strlen(o->name);
    for (size_t f = 0; f < sizeof F / sizeof *F; f++) {
        size_t fl = strlen(F[f].fused);
        if (nl <= fl || strcmp(o->name + nl - fl, F[f].fused))
            continue;
        char key[96];
        uint64_t a = 0, rows = o->dims[1];
        snprintf(key, sizeof key, "%.32s.hyper_connection.low_rank", arch);
        janas_gguf_uint(&mtp_parts[0].g, key, &a);
        if (o->n_dims != 2 || a == 0 || a >= rows || o->bytes % rows)
            mtp_die("a fused tensor that does not part", path);
        if (n_outs == (int)(sizeof(outs) / sizeof(outs[0])))
            mtp_die("too many tensors in the block", path);
        uint64_t rb = o->bytes / rows;
        struct out_tensor *b = &outs[n_outs++];
        *b = *o;
        b->data = malloc((rows - a) * rb);
        if (!b->data)
            mtp_die("out of memory", NULL);
        memcpy(b->data, o->data + a * rb, (rows - a) * rb);
        b->dims[1] = rows - a;
        b->bytes = (rows - a) * rb;
        o->dims[1] = a;
        o->bytes = a * rb;
        char stem[sizeof o->name];
        memcpy(stem, o->name, nl - fl);
        stem[nl - fl] = 0;
        snprintf(b->name, sizeof b->name, "%s%s", stem, F[f].b);
        snprintf(o->name, sizeof o->name, "%s%s", stem, F[f].a);
        printf("  %-34s and %s, apart\n", o->name, b->name);
        return;
    }
}

/* The block's tensors into outs (the experts' apart), the slot's shape into
   ly, from the n parts of a GGUF (path[0] the first); the main model's
   architecture, experts and width must be the GGUF's. */
__attribute__((unused)) static void
mtp_gguf_collect(const struct janas_jns *main_j, const char *const *path, int n,
                 struct janas_jns_layer *ly)
{
    char err[256], key[128], name[128];
    if (n < 1 || n > MTP_MAX_PARTS)
        mtp_die("too many parts", path[0]);
    for (int i = 0; i < n; i++) {
        if (janas_gguf_open(path[i], &mtp_parts[i].g, err, sizeof(err)) != 0)
            mtp_die(err, path[i]);
        mtp_parts[i].fd = open(path[i], O_RDONLY);
        if (mtp_parts[i].fd < 0)
            mtp_die("cannot open", path[i]);
        mtp_n_parts = i + 1;
    }
    const struct janas_gguf *g0 = &mtp_parts[0].g;
    struct janas_gguf_str a;
    if (janas_gguf_string(g0, "general.architecture", &a) != 0 ||
        a.n != strnlen(main_j->h.arch, sizeof(main_j->h.arch)) ||
        memcmp(a.p, main_j->h.arch, a.n) != 0)
        mtp_die("not a head of the main model's architecture", path[0]);
    uint64_t blocks = 0, nextn = 0;
    snprintf(key, sizeof(key), "%.32s.block_count", main_j->h.arch);
    janas_gguf_uint(g0, key, &blocks);
    snprintf(key, sizeof(key), "%.32s.nextn_predict_layers", main_j->h.arch);
    janas_gguf_uint(g0, key, &nextn);
    if (nextn != 1 || blocks < 2)
        mtp_die("not a head of one prediction block", path[0]);
    uint64_t blk = blocks - nextn;
    char pre[32], nx[48];
    snprintf(pre, sizeof(pre), "blk.%llu.", (unsigned long long)blk);
    snprintf(nx, sizeof(nx), "%snextn.", pre);
    /* a dense model's feed-forward (Qwen3.8-27B's head) is its one slot */
    const int dense = main_j->h.n_expert == 1;
    static const char *const exps[3] = {
        "ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight"};
    static const char *const ffn[3] = {"ffn_gate.weight", "ffn_up.weight",
                                       "ffn_down.weight"};
    const char *const *ex = dense ? ffn : exps;
    for (int pi = 0; pi < n; pi++) {
        const struct janas_gguf *g = &mtp_parts[pi].g;
        for (uint64_t i = 0; i < g->n_tensors; i++) {
            const struct janas_gguf_tensor *t = &g->t[i];
            if (t->name.n >= sizeof(name))
                continue;
            memcpy(name, t->name.p, t->name.n);
            name[t->name.n] = 0;
            if (strncmp(name, pre, strlen(pre)) != 0)
                continue; /* token_embd, output, the trunk: the model's */
            int e = -1;
            for (int p = 0; p < 3; p++)
                if (!strcmp(name + strlen(pre), ex[p]))
                    e = p;
            if (e >= 0) {
                mtp_exp[e] = t;
                mtp_exp_part[e] = pi;
                continue;
            }
            if (n_outs == (int)(sizeof(outs) / sizeof(outs[0])))
                mtp_die("too many tensors in the block", path[pi]);
            struct out_tensor *o = &outs[n_outs++];
            if (!strncmp(name, nx, strlen(nx)))
                /* the final norm by the checkpoint's name (mtp.norm), which
                   the engine reads */
                snprintf(o->name, sizeof(o->name), "mtp.%s",
                         strcmp(name + strlen(nx), "shared_head_norm.weight")
                             ? name + strlen(nx)
                             : "norm.weight");
            else
                snprintf(o->name, sizeof(o->name), "blk.0.%s",
                         name + strlen(pre));
            o->type = t->type;
            o->n_dims = t->n_dims;
            for (int d = 0; d < 4; d++)
                o->dims[d] = d < (int)t->n_dims ? t->dims[d] : 1;
            o->bytes = t->bytes;
            o->data = malloc(t->bytes);
            if (!o->data)
                mtp_die("out of memory", NULL);
            mtp_read(pi, t->offset, o->data, t->bytes, name);
            printf("  %-34s <- %s\n", o->name, name);
            mtp_split_fused(o, main_j->h.arch, path[pi]);
        }
    }
    /* experts with no gate, in a latent space (nemotron_h_moe's and
       nemochonk's: up, relu^2, down): the gate's matrix left empty, as
       gguf2jns writes those models' */
    const int no_gate =
        !dense && !mtp_exp[0] &&
        (!strncmp(main_j->h.arch, "nemochonk", sizeof(main_j->h.arch)) ||
         !strncmp(main_j->h.arch, "nemotron_h_moe", sizeof(main_j->h.arch)));
    uint64_t off = 0;
    for (int p = no_gate ? 1 : 0; p < 3; p++) {
        const struct janas_gguf_tensor *t = mtp_exp[p];
        uint64_t ne = dense ? 1 : t ? t->dims[2] : 0;
        /* three dimensions, or (NemoChonk's head) four, the last 1 */
        int shape = t && (dense ? t->n_dims == 2
                                : t->n_dims == 3 ||
                                      (t->n_dims == 4 && t->dims[3] == 1));
        if (!shape || ne != main_j->h.n_expert)
            mtp_die("experts missing or not as many as the main model's",
                    ex[p]);
        uint64_t per = t->bytes / ne;
        if (per * ne != t->bytes ||
            janas_qtype_row_bytes((int)t->type, t->dims[0]) * t->dims[1] != per)
            mtp_die("experts of an unexpected size", ex[p]);
        off = mtp_align_up(off, MTP_MATRIX_ALIGN);
        ly->m[p] = (struct janas_jns_matrix){.type = t->type,
                                             .rows = (uint32_t)t->dims[1],
                                             .cols = (uint32_t)t->dims[0],
                                             .offset = off,
                                             .bytes = per};
        off += per;
    }
    if (no_gate
            ? ly->m[1].cols != ly->m[2].rows || ly->m[1].rows != ly->m[2].cols
            : ly->m[0].cols != main_j->h.d_model ||
                  ly->m[2].rows != main_j->h.d_model)
        mtp_die("experts of another width than the main model's", path[0]);
    ly->slot_bytes = mtp_align_up(off, JANAS_JNS_ALIGN);
    for (int i = 0; i < 3; i++)
        ly->level_bytes[i] = ly->slot_bytes;
}

/* expert e's slot from the GGUF's three tensors */
__attribute__((unused)) static void
mtp_gguf_slot(const struct janas_jns_layer *ly, uint32_t e, uint8_t *slot)
{
    for (int p = 0; p < 3; p++)
        if (mtp_exp[p]) /* none: experts without a gate */
            mtp_read(mtp_exp_part[p], mtp_exp[p]->offset + e * ly->m[p].bytes,
                     slot + ly->m[p].offset, ly->m[p].bytes, "an expert");
}

__attribute__((unused)) static void mtp_gguf_close(void)
{
    for (int i = 0; i < mtp_n_parts; i++) {
        close(mtp_parts[i].fd);
        janas_gguf_free(&mtp_parts[i].g);
    }
    mtp_n_parts = 0;
}

/* ---- the file ---- */

/* The one-layer JNS of outs and the slots of ly (slot fills expert e's),
   the metadata of the main model's; frees outs. */
static void
mtp_write(const struct janas_jns *main_j, const struct janas_jns_layer *ly,
          void (*slot_of)(const struct janas_jns_layer *, uint32_t, uint8_t *),
          const char *out_path)
{
    const uint32_t n_exp =
        mtp_n_slots ? mtp_n_slots : (uint32_t)main_j->h.n_expert;
    /* layout, as tools/gguf2jns.c */
    uint64_t A = JANAS_JNS_ALIGN, layer_table = A;
    uint64_t expert_table = layer_table + sizeof(struct janas_jns_layer);
    uint64_t expert_sums = expert_table + 8 * (uint64_t)n_exp;
    uint64_t tensor_dir = expert_sums + 8 * (uint64_t)n_exp;
    uint64_t meta_off = mtp_align_up(
        tensor_dir + sizeof(struct janas_jns_tensor) * (uint64_t)n_outs, A);
    uint64_t meta_bytes = main_j->h.metadata_bytes;
    uint64_t resident_off = mtp_align_up(meta_off + meta_bytes, A), pos;
    pos = resident_off;
    for (int i = 0; i < n_outs; i++) {
        outs[i].offset = pos;
        pos = mtp_align_up(pos + outs[i].bytes, A);
    }
    uint64_t resident_bytes = pos - resident_off, experts_off = pos;
    uint64_t *slot_off = calloc(n_exp, 8), *sums = calloc(n_exp, 8);
    if (!slot_off || !sums)
        mtp_die("out of memory", NULL);
    for (uint32_t e = 0; e < n_exp; e++) {
        slot_off[e] = pos;
        pos += ly->slot_bytes;
    }
    uint64_t file_bytes = pos;

    FILE *out = fopen(out_path, "w+b");
    if (!out || ftruncate(fileno(out), (off_t)file_bytes))
        mtp_die("cannot create", out_path);
    for (int i = 0; i < n_outs; i++)
        if (fseeko(out, (off_t)outs[i].offset, 0) ||
            fwrite(outs[i].data, 1, outs[i].bytes, out) != outs[i].bytes)
            mtp_die("write failed", out_path);

    /* experts, one slot each, with the CRC-32 of the whole slot */
    uint8_t *slot = calloc(1, ly->slot_bytes);
    if (!slot)
        mtp_die("out of memory", NULL);
    for (uint32_t e = 0; e < n_exp; e++) {
        memset(slot, 0, ly->slot_bytes);
        slot_of(ly, e, slot);
        sums[e] = janas_crc32(0, slot, ly->slot_bytes);
        if (fseeko(out, (off_t)slot_off[e], 0) ||
            fwrite(slot, 1, ly->slot_bytes, out) != ly->slot_bytes)
            mtp_die("write failed", out_path);
        if ((e + 1) % 64 == 0)
            printf("  experts %u/%u\n", e + 1, n_exp);
    }
    free(slot);

    /* tables, in file order, and their checksum */
    uint64_t tbl_len =
        tensor_dir + sizeof(struct janas_jns_tensor) * n_outs - layer_table;
    uint8_t *tbl = calloc(1, tbl_len);
    if (!tbl)
        mtp_die("out of memory", NULL);
    memcpy(tbl, ly, sizeof(*ly));
    memcpy(tbl + (expert_table - layer_table), slot_off, 8 * (size_t)n_exp);
    memcpy(tbl + (expert_sums - layer_table), sums, 8 * (size_t)n_exp);
    for (int i = 0; i < n_outs; i++) {
        struct janas_jns_tensor t = {0};
        memcpy(t.name, outs[i].name, sizeof(t.name));
        t.type = outs[i].type;
        t.n_dims = outs[i].n_dims;
        memcpy(t.dims, outs[i].dims, sizeof(t.dims));
        t.offset = outs[i].offset;
        t.bytes = outs[i].bytes;
        memcpy(tbl + (tensor_dir - layer_table) + i * sizeof(t), &t, sizeof(t));
    }
    fseeko(out, (off_t)layer_table, 0);
    fwrite(tbl, 1, tbl_len, out);
    fseeko(out, (off_t)meta_off, 0);
    fwrite(main_j->metadata, 1, meta_bytes, out);

    struct janas_jns_header h = {0};
    memcpy(h.magic, JANAS_JNS_MAGIC, 8);
    h.version = JANAS_JNS_VERSION;
    h.header_bytes = JANAS_JNS_ALIGN;
    h.file_bytes = file_bytes;
    memcpy(h.arch, main_j->h.arch, sizeof(h.arch));
    h.n_layer = 1;
    h.n_expert = n_exp;
    h.n_expert_used = mtp_n_slots ? 1 : main_j->h.n_expert_used;
    h.d_model = main_j->h.d_model;
    h.layer_table_offset = layer_table;
    h.expert_table_offset = expert_table;
    h.expert_sums_offset = expert_sums;
    h.tensor_dir_offset = tensor_dir;
    h.n_tensor = (uint64_t)n_outs;
    h.metadata_offset = meta_off;
    h.metadata_bytes = meta_bytes;
    h.resident_offset = resident_off;
    h.resident_bytes = resident_bytes;
    h.experts_offset = experts_off;
    h.experts_bytes = file_bytes - experts_off;
    h.tables_checksum = janas_fnv1a(tbl, tbl_len, JANAS_FNV_INIT);
    h.metadata_checksum = janas_crc32(0, main_j->metadata, meta_bytes);
    h.header_checksum = janas_fnv1a(&h, sizeof(h), JANAS_FNV_INIT);
    fseeko(out, 0, 0);
    fwrite(&h, 1, sizeof(h), out);
    if (fclose(out) != 0)
        mtp_die("write failed", out_path);
    printf("written %s: %.2f GB (resident %.1f MB, experts %.1f MB)\n",
           out_path, file_bytes / 1e9, resident_bytes / 1e6,
           (file_bytes - experts_off) / 1e6);
    free(tbl);
    free(slot_off);
    free(sums);
    for (int i = 0; i < n_outs; i++)
        free(outs[i].data);
    n_outs = 0;
}

#endif
