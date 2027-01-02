/* SPDX-License-Identifier: GPL-3.0-or-later
   Copyright (C) 2026 Maurizio Cammalleri */
/*
 * jns_gguf.c - a GGUF read as a JNS (see jns_gguf.h). The plan - which
 * tensors are experts' matrices, which resident, how each is rewritten - is
 * gguf2jns's, which now writes its file through this one:
 *
 * Routed experts are rewritten one slot per (layer, expert), with gate, up
 * and down back to back. Every other tensor goes into the resident region:
 * as it is; or a feed-forward whose width is not a multiple of 256 (Gemma
 * 4's 26B: 704 and 2112) widened with zeros - rows of zero bytes in gate
 * and up, a zero tail on each row of down, which every type reads as zero
 * weights (qwen4exp's experts, 640 wide, keep their width: the engine reads
 * rows ending inside a group of 256 in the types of blocks of 32 or 64);
 * gate and up fused in one tensor split; MXFP4 written as Q8_0, which holds
 * it exactly (a block whose power of two is below fp16's least, 2^-24, as
 * zeros, counted); BF16 attention matrices as Q8_0; Llama's queries and
 * keys put back in the checkpoint's row order; matrices llama.cpp's
 * converter fused by their rows written apart; with JANAS_GG_PANELS, PTQ1_0
 * as PTQ1_P. A GGUF keeping its MTP block as its last block, of an
 * architecture whose engine reads the block from a file of its own, is the
 * model without it (the metadata's block count and arrays cut).
 */
#define _GNU_SOURCE
#include "llm/jns_gguf.h"

#include <fcntl.h>
#include <pthread.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "common/io_chunk.h"
#include "llm/arch.h"
#include "llm/gguf.h"
#include "llm/quant.h"

#define ALIGN JANAS_JNS_ALIGN
#define MATRIX_ALIGN 256
#define MAX_PARTS 256
#define GGUF_MXFP4 39 /* ggml's type numbers */
#define GGUF_BF16 30
#define MXFP4_BLOCK JANAS_MXFP4_BLOCK
#define Q8_0_BLOCK sizeof(struct janas_block_q8_0)
#define CHUNK ((size_t)16 << 20)

/* how a resident tensor is written */
enum { K_COPY, K_ALIAS, K_ROWS, K_UNPERM, K_PANELS, K_BF16, K_MXFP4 };

/* JANAS_BF16's default: 1 q8, 0 file (bf16_as_q8) */
#define BF16_DEFAULT_Q8 0

struct gt {
    const struct janas_gguf_tensor *t;
    int part;
    uint64_t base; /* the part's data start */
    int expert;
    int kind;
    uint64_t new_offset;
    uint64_t rows, rb, new_rows, new_rb, new_dims[2], new_bytes;
    uint32_t new_type;
    uint32_t unperm;
    char alias[64];
    uint64_t src_off;
};

/* a matrix of a slot: its tensor, where an expert's bytes of it start (e *
   per + off), its rows as they are and as written */
struct gm {
    struct gt *t;
    uint64_t off, per, rows, rb, new_rows, new_rb, cols;
    int panels;
    /* JANAS_GG_DIRECT: the pages of expert 0's matrix start at d before
       its bytes; in the slot at page `at`, `len` bytes of pages */
    uint64_t d, at, len;
};

struct part {
    struct janas_gguf g;
    int fd;
    char *path;
};

struct janas_gg {
    int layout, options;
    struct part parts[MAX_PARTS];
    int n_parts;
    struct gt *tensors;
    size_t n_tensors;
    struct gt **res;
    size_t n_res;
    char *arch;
    uint64_t n_layer, n_block, n_expert, n_used, d_model;
    uint64_t blk0; /* the GGUF's block of layer 0 (the MTP block's) */
    uint64_t *layer_ne;
    struct janas_jns_layer_v2 *layers;
    struct gm (*mats)[3];
    uint8_t *direct; /* a layer read straight into its slots */
    uint8_t *meta;
    uint64_t meta_bytes;
    uint64_t layer_table, expert_table, expert_sums, tensor_dir,
        metadata_offset, resident_offset, resident_bytes, experts_offset,
        experts_bytes, file_bytes;
    uint64_t *slot_off, *layer_at; /* a layer's first slot */
    uint64_t tiny;
    int mtp_file;
    /* the last tensor made whole (unpermuted, in panels), and where */
    pthread_mutex_t lock;
    const struct gt *made_of;
    uint8_t *made;
};

static uint64_t align_up(uint64_t x, uint64_t a)
{
    return (x + a - 1) / a * a;
}

static int failf(char *err, size_t len, const char *fmt, ...)
{
    va_list ap;
    va_start(ap, fmt);
    if (len)
        vsnprintf(err, len, fmt, ap);
    va_end(ap);
    return -1;
}

static int str_eq(const struct janas_gguf_str *s, const char *z)
{
    size_t n = strlen(z);
    return s->n == n && memcmp(s->p, z, n) == 0;
}

static void str_copy(const struct janas_gguf_str *s, char *out, size_t len)
{
    size_t n = s->n < len - 1 ? (size_t)s->n : len - 1;
    memcpy(out, s->p, n);
    out[n] = 0;
}

int janas_gg_is_gguf(const char *path)
{
    int fd = open(path, O_RDONLY | O_CLOEXEC);
    if (fd < 0)
        return -1;
    char m[4];
    ssize_t r = pread(fd, m, 4, 0);
    close(fd);
    return r == 4 && memcmp(m, "GGUF", 4) == 0;
}

static int open_part(struct janas_gg *g, const char *path, char *err,
                     size_t len)
{
    if (g->n_parts == MAX_PARTS)
        return failf(err, len, "%s: too many parts", path);
    struct part *p = &g->parts[g->n_parts];
    char e[512];
    if (janas_gguf_open(path, &p->g, e, sizeof(e)) != 0)
        return failf(err, len, "%s", e);
    p->fd = open(path, O_RDONLY | O_CLOEXEC);
    p->path = strdup(path);
    g->n_parts++; /* freed by janas_gg_close from here */
    if (p->fd < 0 || !p->path)
        return failf(err, len, "%s: cannot open", path);
    struct gt *grown =
        realloc(g->tensors, (g->n_tensors + p->g.n_tensors) * sizeof(*grown));
    if (!grown && p->g.n_tensors)
        return failf(err, len, "out of memory");
    g->tensors = grown;
    for (uint64_t i = 0; i < p->g.n_tensors; i++)
        g->tensors[g->n_tensors++] = (struct gt){
            .t = &p->g.t[i], .part = g->n_parts - 1, .base = p->g.data_start};
    return 0;
}

/* The tensor of this name in any part; the last part that has it wins */
static struct gt *find(const struct janas_gg *g, const char *name)
{
    size_t n = strlen(name);
    for (size_t i = g->n_tensors; i-- > 0;)
        if (g->tensors[i].t->name.n == n &&
            memcmp(g->tensors[i].t->name.p, name, n) == 0)
            return &g->tensors[i];
    return NULL;
}

static int need_uint(const struct janas_gguf *g, const char *key, uint64_t *v,
                     char *err, size_t len)
{
    if (janas_gguf_uint(g, key, v) != 0)
        return failf(err, len, "metadata %s missing, or not a number", key);
    return 0;
}

/* An integer, or the largest of an array of them (nemotron_h_moe's
   expert_used_count, one a layer); 0 if neither. */
static uint64_t uint_or_max(const struct janas_gguf *g, const char *key)
{
    uint64_t v;
    if (janas_gguf_uint(g, key, &v) == 0)
        return v;
    for (uint64_t i = 0; i < g->n_kv; i++) {
        const struct janas_gguf_kv *kv = &g->kv[i];
        if (!str_eq(&kv->key, key) || kv->type != 9)
            continue;
        uint32_t et;
        uint64_t n, best = 0;
        memcpy(&et, kv->val, 4);
        memcpy(&n, kv->val + 4, 8);
        if (et != 4 && et != 5)
            return 0;
        for (uint64_t k = 0; k < n; k++) {
            uint32_t x;
            memcpy(&x, kv->val + 12 + 4 * k, 4);
            if (x > best && !(et == 5 && (int32_t)x < 0))
                best = x;
        }
        return best;
    }
    return 0;
}

/* Matrices llama.cpp's converter writes fused by their rows (its Qwen4 of
   December 2026), each read apart here: two tensors of the JNS with the
   names they had, the same bytes. */
static const struct {
    const char *fused, *a, *b;
} FUSED[] = {
    {"hc_attn_down_inject.weight", "hc_attn_down.weight",
     "hc_attn_inject.weight"},
    {"hc_ffn_down_inject.weight", "hc_ffn_down.weight", "hc_ffn_inject.weight"},
    {"attn_qkv_gate.weight", "attn_qkv.weight", "attn_gate.weight"},
    {"ssm_beta_alpha.weight", "ssm_beta.weight", "ssm_alpha.weight"}};

static int split_fused(struct janas_gg *g, char *err, size_t len)
{
    const struct janas_gguf *g0 = &g->parts[0].g;
    for (size_t i = 0; i < g->n_res; i++) {
        struct gt *t = g->res[i];
        if (t->alias[0])
            continue;
        char name[128];
        str_copy(&t->t->name, name, sizeof(name));
        size_t nl = strlen(name);
        int k = -1;
        for (int f = 0; f < (int)(sizeof FUSED / sizeof *FUSED); f++) {
            size_t fl = strlen(FUSED[f].fused);
            if (nl > fl + 1 && name[nl - fl - 1] == '.' &&
                !strcmp(name + nl - fl, FUSED[f].fused))
                k = f;
        }
        if (k < 0)
            continue;
        uint64_t rows = t->t->dims[1], a = 0;
        if (t->t->n_dims != 2 || rows < 2 || t->t->bytes % rows)
            return failf(err, len, "%s: unexpected shape", name);
        char key[160];
        snprintf(key, sizeof key, "%s.%s", g->arch,
                 k < 2    ? "hyper_connection.low_rank"
                 : k == 2 ? "ssm.inner_size"
                          : "");
        if (k < 3 && janas_gguf_uint(g0, key, &a) != 0)
            return failf(err, len, "%s missing, for a fused tensor", key);
        a = k < 2 ? a : k == 2 ? rows - a : rows / 2;
        if (a == 0 || a >= rows || (k == 3 && rows % 2))
            return failf(err, len,
                         "%s: rows that do not part as its two matrices", name);
        uint64_t rb = t->t->bytes / rows;
        struct gt *b = malloc(sizeof *b);
        struct gt **grown = realloc(g->res, (g->n_res + 1) * sizeof(*grown));
        if (!b || !grown) {
            free(b);
            return failf(err, len, "out of memory");
        }
        g->res = grown;
        *b = *t;
        size_t stem = nl - strlen(FUSED[k].fused);
        snprintf(t->alias, sizeof t->alias, "%.*s%s", (int)stem, name,
                 FUSED[k].a);
        snprintf(b->alias, sizeof b->alias, "%.*s%s", (int)stem, name,
                 FUSED[k].b);
        t->kind = b->kind = K_ALIAS;
        t->src_off = 0;
        t->new_dims[1] = a;
        t->new_bytes = a * rb;
        b->src_off = a * rb;
        b->new_dims[1] = rows - a;
        b->new_bytes = (rows - a) * rb;
        b->expert = 2; /* made here: freed with the plan */
        memmove(g->res + i + 2, g->res + i + 1,
                (g->n_res - i - 1) * sizeof *g->res);
        g->res[i + 1] = b;
        g->n_res++;
        i++;
    }
    return 0;
}

/* The matrices of the products a file may keep in BF16 (unsloth's
   UD-..._XL files; issue #104): the attention's, the recurrent layers',
   the shared experts', a dense feed-forward's, the MTP block's. */
static int product_matrix(const char *name)
{
    static const char *const end[] = {
        ".attn_q.weight",       ".attn_k.weight",
        ".attn_v.weight",       ".attn_output.weight",
        ".attn_qkv.weight",     ".attn_gate.weight",
        ".ssm_out.weight",      ".ffn_gate_shexp.weight",
        ".ffn_up_shexp.weight", ".ffn_down_shexp.weight",
        ".ffn_gate.weight",     ".ffn_up.weight",
        ".ffn_down.weight",     ".nextn.eh_proj.weight"};
    size_t n = strlen(name);
    for (size_t i = 0; i < sizeof end / sizeof *end; i++) {
        size_t e = strlen(end[i]);
        if (n > e && strcmp(name + n - e, end[i]) == 0)
            return 1;
    }
    return 0;
}

/* JANAS_BF16: what becomes of those matrices - "file", read as they are
   (quant_bf16.c: sixteen bits a weight); "q8", rewritten as Q8_0 when the
   file is opened, half the bytes to keep and to read at every token. */
static int bf16_as_q8(void)
{
    const char *e = getenv("JANAS_BF16");
    return e ? !strcmp(e, "q8") : BF16_DEFAULT_Q8;
}

/* A width rounded up to a multiple of 256 (the engine's activations). */
static uint64_t wide(uint64_t n)
{
    return (n + 255) / 256 * 256;
}

static int by_place(const void *a, const void *b)
{
    const struct gt *x = *(const struct gt *const *)a;
    const struct gt *y = *(const struct gt *const *)b;
    if (x->part != y->part)
        return x->part < y->part ? -1 : 1;
    return x->t->offset < y->t->offset ? -1 : x->t->offset > y->t->offset;
}

/* The block a tensor's name is of (blk.N.*), or -1. */
static long long block_of(const struct janas_gguf_str *name)
{
    if (name->n < 6 || memcmp(name->p, "blk.", 4) != 0)
        return -1;
    long long b = 0;
    size_t i = 4;
    for (; i < name->n && name->p[i] >= '0' && name->p[i] <= '9' && b < 1000000;
         i++)
        b = b * 10 + (name->p[i] - '0');
    return i > 4 && i < name->n && name->p[i] == '.' ? b : -1;
}

/* The bytes of one item of a GGUF value type of fixed size, 0 if not. */
static size_t item_bytes(uint32_t type)
{
    static const uint8_t n[13] = {1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8};
    return type < 13 ? n[type] : 0;
}

/* The metadata region: the count of the GGUF's pairs and their bytes as
   they are; with n_layer below the file's n_block blocks (the MTP block
   left out), <arch>.block_count n_layer, <arch>.nextn_predict_layers left
   out and each <arch>.* array of n_block numbers cut to its first n_layer. */
static int make_metadata(struct janas_gg *g, char *err, size_t len)
{
    const struct janas_gguf *g0 = &g->parts[0].g;
    uint64_t raw = g0->kv_end - g0->kv_start;
    uint8_t *meta = malloc(8 + raw);
    if (!meta)
        return failf(err, len, "out of memory");
    g->meta = meta;
    if (g->n_layer == g->n_block) {
        memcpy(meta, &g0->n_kv, 8);
        memcpy(meta + 8, g0->head + g0->kv_start, raw);
        g->meta_bytes = 8 + raw;
        return 0;
    }
    char bc[160], nx[160], pre[160];
    snprintf(bc, sizeof(bc), "%s.block_count", g->arch);
    snprintf(nx, sizeof(nx), "%s.nextn_predict_layers", g->arch);
    snprintf(pre, sizeof(pre), "%s.", g->arch);
    uint64_t n = 0, at = 8;
    for (uint64_t i = 0; i < g0->n_kv; i++) {
        const struct janas_gguf_kv *kv = &g0->kv[i];
        const uint8_t *start = (const uint8_t *)kv->key.p - 8;
        const uint8_t *end = i + 1 < g0->n_kv
                                 ? (const uint8_t *)g0->kv[i + 1].key.p - 8
                                 : g0->head + g0->kv_end;
        uint64_t head = (uint64_t)(kv->val - start); /* key and type */
        if (str_eq(&kv->key, nx))
            continue;
        uint32_t et = 0;
        uint64_t items = 0;
        if (kv->type == 9) {
            memcpy(&et, kv->val, 4);
            memcpy(&items, kv->val + 4, 8);
        }
        if (str_eq(&kv->key, bc)) {
            size_t k = item_bytes(kv->type);
            if (k == 0 || kv->type == 6 || kv->type == 12)
                return failf(err, len, "%s: not an integer", bc);
            memcpy(meta + at, start, head);
            memcpy(meta + at + head, &g->n_layer, k); /* little-endian */
            at += head + k;
        } else if (kv->type == 9 && items == g->n_block && item_bytes(et) &&
                   kv->key.n > strlen(pre) &&
                   !memcmp(kv->key.p, pre, strlen(pre))) {
            memcpy(meta + at, start, head + 4);
            memcpy(meta + at + head + 4, &g->n_layer, 8);
            memcpy(meta + at + head + 12, kv->val + 12,
                   g->n_layer * item_bytes(et));
            at += head + 12 + g->n_layer * item_bytes(et);
        } else {
            memcpy(meta + at, start, (size_t)(end - start));
            at += (uint64_t)(end - start);
        }
        n++;
    }
    memcpy(meta, &n, 8);
    g->meta_bytes = at;
    return 0;
}

static void say(void (*s)(const char *), const char *fmt, ...)
{
    if (!s)
        return;
    char line[512];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(line, sizeof(line), fmt, ap);
    va_end(ap);
    s(line);
}

/* The experts' geometry, layer by layer; the direct layers' slots */
static int plan_experts(struct janas_gg *g, int dense, int sparse,
                        int keep_width, char *err, size_t len)
{
    static const char *const part_name[3] = {"gate", "up", "down"};
    int panels = g->options & JANAS_GG_PANELS;
    for (uint64_t l = 0; l < g->n_layer; l++) {
        uint64_t off = 0;
        if (g->layer_ne[l] == 0)
            continue; /* no experts: an empty slot */
        for (int p = 0; p < 3; p++) {
            char key[160];
            snprintf(key, sizeof(key),
                     dense ? "blk.%llu.ffn_%s.weight"
                           : "blk.%llu.ffn_%s_exps.weight",
                     (unsigned long long)(l + g->blk0), part_name[p]);
            struct gt *t = find(g, key);
            int half = 0; /* gate and up fused: this one's half of the rows */
            /* Phi's dense feed-forward: no gate, and an up of twice the
               rows - the gate's, then the up's (llama.cpp's swiglu) */
            if (dense && p < 2) {
                char gk[160];
                snprintf(gk, sizeof gk, "blk.%llu.ffn_gate.weight",
                         (unsigned long long)(l + g->blk0));
                if (!find(g, gk) && !strcmp(g->arch, "phi3")) {
                    snprintf(key, sizeof(key), "blk.%llu.ffn_up.weight",
                             (unsigned long long)(l + g->blk0));
                    t = find(g, key);
                    half = 1;
                }
            }
            if (!t && !dense && p < 2) {
                snprintf(key, sizeof(key), "blk.%llu.ffn_gate_up_exps.weight",
                         (unsigned long long)(l + g->blk0));
                t = find(g, key);
                half = 1;
            }
            if (!t && sparse && p == 0)
                continue; /* no gate: an empty matrix */
            if (!t)
                return failf(err, len,
                             "%s missing: only models with routed experts in "
                             "every layer, or dense ones, are supported",
                             key);
            uint64_t ne = t->t->n_dims > 2 ? t->t->dims[2] : 1;
            if (ne != g->layer_ne[l] || t->t->bytes % ne ||
                t->t->dims[0] > UINT32_MAX || t->t->dims[1] > UINT32_MAX ||
                t->t->dims[3] != 1 || (half && t->t->dims[1] % 2))
                return failf(err, len, "%s: unexpected shape", key);
            uint64_t per = t->t->bytes / ne;
            uint64_t rows = t->t->dims[1] / (half ? 2 : 1);
            uint64_t cols = t->t->dims[0];
            if (per % t->t->dims[1])
                return failf(err, len, "%s: rows of unequal size", key);
            uint64_t rb = per / t->t->dims[1];
            /* widened to a multiple of 256: the rows of gate and up, the
               row of down; and, in a mixture, the row of gate and up where
               the model itself is no multiple wide (gpt-oss's 2880: a row of
               its MXFP4 blocks, 17 bytes each, would end off a 4-byte word,
               where the GPU's shaders cannot read the next) */
            uint64_t new_rows = p < 2 && !keep_width ? wide(rows) : rows;
            uint64_t new_cols =
                keep_width || (p < 2 && dense) ? cols : wide(cols);
            if (new_cols != cols && (rb * new_cols) % cols)
                return failf(err, len, "%s: cannot widen this type", key);
            if (keep_width &&
                janas_qtype_row_bytes((int)t->t->type, cols) != rb)
                return failf(err, len,
                             "%s: a row the engine cannot read at this width",
                             key);
            uint64_t new_rb = rb * new_cols / cols;
            off = align_up(off, MATRIX_ALIGN);
            int pan = panels && t->t->type == JANAS_PTQ1_0 &&
                      new_rows == rows && new_cols == cols && rows % 8 == 0;
            g->layers[l].m[p] = (struct janas_jns_matrix){
                .type = pan ? JANAS_PTQ1_P : t->t->type,
                .rows = (uint32_t)new_rows,
                .cols = (uint32_t)new_cols,
                .offset = off,
                .bytes = new_rows * new_rb};
            off += new_rows * new_rb;
            t->expert = 1;
            g->mats[l][p] = (struct gm){.t = t,
                                        .off = p == 1 && half ? rows * rb : 0,
                                        .per = per,
                                        .rows = rows,
                                        .rb = rb,
                                        .new_rows = new_rows,
                                        .new_rb = new_rb,
                                        .cols = cols,
                                        .panels = pan};
        }
        g->layers[l].slot_bytes = align_up(off, ALIGN);
        if (g->layout != JANAS_GG_DIRECT)
            continue;
        /* straight into the slot: every matrix as it is and a whole
           number of pages an expert, so that each expert's sits at the
           same place in its pages */
        int direct = 1;
        for (int p = 0; p < 3; p++) {
            const struct gm *s = &g->mats[l][p];
            if (!s->t)
                continue;
            if (s->new_rb != s->rb || s->new_rows != s->rows || s->panels ||
                s->per % ALIGN)
                direct = 0;
        }
        if (!direct)
            continue;
        uint64_t pos = 0;
        for (int p = 0; p < 3; p++) {
            struct gm *s = &g->mats[l][p];
            if (!s->t)
                continue;
            uint64_t src = s->t->base + s->t->t->offset + s->off;
            s->d = src % ALIGN;
            s->at = align_up(pos, ALIGN);
            s->len = align_up(s->d + s->rows * s->rb, ALIGN);
            g->layers[l].m[p].offset = s->at + s->d;
            pos = s->at + s->len;
        }
        g->layers[l].slot_bytes = pos;
        g->direct[l] = 1;
    }
    return 0;
}

/* The resident tensors, in the order of the files, and how each is
   written */
/*
 * Spark-X's attention (spark2_5): the queries', the keys' and the values'
 * matrices are one, attn_qkv, row after row in that order - heads times
 * the key's length rows of queries, key heads times it of keys and as many
 * of values. Read apart here, three tensors of the JNS named as every
 * other model's, the same bytes.
 */
static int split_qkv(struct janas_gg *g, char *err, size_t len)
{
    static const char fused[] = ".attn_qkv.weight";
    static const char *const part[3] = {"attn_q.weight", "attn_k.weight",
                                        "attn_v.weight"};
    /* (Phi's too: its files say no key length, a head is the width by
       the heads) */
    int phi = !strcmp(g->arch, "phi3");
    if (strcmp(g->arch, "spark2_5") != 0 && !phi)
        return 0;
    const struct janas_gguf *g0 = &g->parts[0].g;
    uint64_t heads = 0, kv = 0, kl = 0;
    char key[160];
    snprintf(key, sizeof key, "%s.attention.head_count", g->arch);
    int bad = janas_gguf_uint(g0, key, &heads) != 0;
    snprintf(key, sizeof key, "%s.attention.head_count_kv", g->arch);
    bad |= janas_gguf_uint(g0, key, &kv) != 0;
    snprintf(key, sizeof key, "%s.attention.key_length", g->arch);
    if (janas_gguf_uint(g0, key, &kl) != 0) {
        uint64_t dm = 0;
        snprintf(key, sizeof key, "%s.embedding_length", g->arch);
        bad |= !phi || janas_gguf_uint(g0, key, &dm) != 0 || !heads ||
               dm % (heads ? heads : 1);
        kl = bad ? 0 : dm / heads;
    }
    if (bad || !heads || !kv || !kl || heads > 4096 || kv > heads || kl > 4096)
        return failf(err, len, "the attention's geometry, for a fused q|k|v");
    const uint64_t rows_of[3] = {heads * kl, kv * kl, kv * kl};
    for (size_t i = 0; i < g->n_res; i++) {
        struct gt *t = g->res[i];
        if (t->alias[0])
            continue;
        char name[128];
        str_copy(&t->t->name, name, sizeof(name));
        size_t nl = strlen(name), fl = sizeof(fused) - 1;
        if (nl <= fl || strcmp(name + nl - fl, fused) != 0)
            continue;
        uint64_t rows = t->t->dims[1];
        if (t->t->n_dims != 2 || rows != rows_of[0] + 2 * rows_of[1] ||
            t->t->bytes % rows)
            return failf(err, len, "%s: rows that are not q, k and v", name);
        uint64_t rb = t->t->bytes / rows;
        struct gt *more[2] = {malloc(sizeof(struct gt)),
                              malloc(sizeof(struct gt))};
        struct gt **grown = realloc(g->res, (g->n_res + 2) * sizeof(*grown));
        if (grown)
            g->res = grown;
        if (!more[0] || !more[1] || !grown) {
            free(more[0]);
            free(more[1]);
            return failf(err, len, "out of memory");
        }
        size_t stem = nl - fl + 1; /* the name up to and with its dot */
        struct gt *p[3] = {t, more[0], more[1]};
        *more[0] = *more[1] = *t;
        uint64_t at = 0;
        for (int k = 0; k < 3; k++) {
            snprintf(p[k]->alias, sizeof p[k]->alias, "%.*s%s", (int)stem, name,
                     part[k]);
            p[k]->kind = K_ALIAS;
            p[k]->src_off = at * rb;
            p[k]->new_dims[1] = rows_of[k];
            p[k]->new_bytes = rows_of[k] * rb;
            if (k)
                p[k]->expert = 2; /* made here: freed with the plan */
            at += rows_of[k];
        }
        memmove(g->res + i + 3, g->res + i + 1,
                (g->n_res - i - 1) * sizeof *g->res);
        g->res[i + 1] = more[0];
        g->res[i + 2] = more[1];
        g->n_res += 2;
        i += 2;
    }
    return 0;
}

static int plan_resident(struct janas_gg *g, int cut, uint64_t llama_heads,
                         uint64_t llama_kv, char *err, size_t len)
{
    g->res = malloc((g->n_tensors + 1) * sizeof(*g->res));
    if (!g->res)
        return failf(err, len, "out of memory");
    for (size_t i = 0; i < g->n_tensors; i++) {
        const struct janas_gguf_str *nm = &g->tensors[i].t->name;
        char name[128];
        str_copy(nm, name, sizeof(name));
        /* a name some later part has too counts once, the later one */
        int shadowed = find(g, name) != &g->tensors[i];
        if (g->options & JANAS_GG_MTP) {
            if (block_of(nm) != (long long)g->blk0)
                continue; /* the model's own: the trunk, its embeddings */
        } else if (cut && block_of(nm) >= (long long)g->n_layer)
            continue; /* the MTP block left out of the model */
        if (!g->tensors[i].expert && !shadowed)
            g->res[g->n_res++] = &g->tensors[i];
    }
    qsort(g->res, g->n_res, sizeof(*g->res), by_place);
    int panels = g->options & JANAS_GG_PANELS;
    for (size_t i = 0; i < g->n_res; i++) {
        struct gt *t = g->res[i];
        char name[128];
        str_copy(&t->t->name, name, sizeof(name));
        size_t nl = strlen(name);
        int gu = nl > 16 && (!strcmp(name + nl - 16, ".ffn_gate.weight") ||
                             !strcmp(name + nl - 14, ".ffn_up.weight"));
        int dn = nl > 16 && !strcmp(name + nl - 16, ".ffn_down.weight");
        t->kind = K_COPY;
        t->new_bytes = t->t->bytes;
        t->new_dims[0] = t->t->dims[0];
        t->new_dims[1] = t->t->dims[1];
        t->new_type = t->t->type;
        if (llama_heads && nl > 14 &&
            (!strcmp(name + nl - 14, ".attn_q.weight") ||
             !strcmp(name + nl - 14, ".attn_k.weight"))) {
            uint64_t heads = name[nl - 8] == 'q' ? llama_heads : llama_kv;
            /* a count of 0 divided by zero here, one of 2^31 wrapped */
            if (heads == 0 || heads > 65536)
                return failf(err, len, "%s: a head count of %llu", name,
                             (unsigned long long)heads);
            t->unperm = (uint32_t)heads;
            if (t->t->n_dims != 2 || t->t->dims[1] % (2 * t->unperm) ||
                t->t->bytes % t->t->dims[1])
                return failf(err, len, "%s: unexpected shape", name);
            t->kind = K_UNPERM;
            /* its rows put back in order as they are: the rewrites below
               (MXFP4, BF16 to Q8_0) took its kind, and the rows stayed in
               llama.cpp's order, the attention wrong without a word */
            continue;
        }
        if (panels && t->t->type == JANAS_PTQ1_0 && t->t->n_dims == 2 &&
            t->t->dims[1] % 8 == 0 && strcmp(name, "token_embd.weight") &&
            !(gu || dn) && !llama_heads) {
            t->new_type = JANAS_PTQ1_P; /* the same bytes, moved */
            t->kind = K_PANELS;
            continue;
        }
        if (t->t->type == GGUF_MXFP4) {
            if (t->t->bytes % MXFP4_BLOCK || t->t->dims[0] % 32 ||
                (t->t->n_dims == 2 && (gu || dn) &&
                 (wide(t->t->dims[0]) != t->t->dims[0] ||
                  wide(t->t->dims[1]) != t->t->dims[1])))
                return failf(err, len,
                             "%s: an MXFP4 tensor this converter cannot "
                             "rewrite",
                             name);
            t->new_type = JANAS_Q8_0;
            t->new_bytes = t->t->bytes / MXFP4_BLOCK * Q8_0_BLOCK;
            t->kind = K_MXFP4;
            continue;
        }
        if (t->t->type == GGUF_BF16 && t->t->n_dims == 2 &&
            t->t->dims[0] % 32 == 0 && product_matrix(name) && bf16_as_q8()) {
            t->new_type = JANAS_Q8_0;
            t->new_bytes = t->t->bytes / 64 * Q8_0_BLOCK;
            t->kind = K_BF16;
            continue;
        }
        if (t->t->n_dims != 2 || !(gu || dn))
            continue;
        uint64_t rows = t->t->dims[1], cols = t->t->dims[0];
        if (t->t->bytes % rows)
            return failf(err, len,
                         "a feed-forward matrix with rows of unequal size");
        t->rows = rows;
        t->rb = t->t->bytes / rows;
        t->new_rows = gu ? wide(rows) : rows;
        t->new_dims[1] = t->new_rows;
        t->new_dims[0] = gu ? cols : wide(cols);
        if ((t->rb * t->new_dims[0]) % cols)
            return failf(err, len,
                         "a feed-forward matrix whose type cannot be widened");
        t->new_rb = t->rb * t->new_dims[0] / cols;
        t->new_bytes = t->new_rows * t->new_rb;
        if (t->new_bytes != t->t->bytes)
            t->kind = K_ROWS;
    }
    /* fused matrices written apart (after the widening above, which none
       of them takes) */
    if (split_fused(g, err, len) != 0 || split_qkv(g, err, len) != 0)
        return -1;
    if (!(g->options & JANAS_GG_MTP))
        return 0;
    /* the MTP block's names, as tools/mtp_block.h writes them */
    char pre[40], nx[56];
    snprintf(pre, sizeof(pre), "blk.%llu.", (unsigned long long)g->blk0);
    snprintf(nx, sizeof(nx), "%snextn.", pre);
    for (size_t i = 0; i < g->n_res; i++) {
        struct gt *t = g->res[i];
        char name[128], nn[64];
        if (t->alias[0])
            snprintf(name, sizeof(name), "%s", t->alias);
        else
            str_copy(&t->t->name, name, sizeof(name));
        if (strncmp(name, pre, strlen(pre)) != 0)
            return failf(err, len, "%s: not of the MTP block", name);
        if (!strncmp(name, nx, strlen(nx)))
            snprintf(nn, sizeof(nn), "mtp.%s",
                     strcmp(name + strlen(nx), "shared_head_norm.weight")
                         ? name + strlen(nx)
                         : "norm.weight");
        else
            snprintf(nn, sizeof(nn), "blk.0.%s", name + strlen(pre));
        snprintf(t->alias, sizeof(t->alias), "%s", nn);
        if (t->kind == K_COPY)
            t->kind = K_ALIAS; /* src_off 0: as it is */
    }
    return 0;
}

int janas_gg_open(const char *path, int layout, int options,
                  struct janas_gg **out, char *err, size_t err_len,
                  void (*s)(const char *line))
{
    struct janas_gg *g = calloc(1, sizeof(*g));
    *out = NULL;
    if (!g)
        return failf(err, err_len, "out of memory");
    g->layout = layout;
    g->options = options;
    pthread_mutex_init(&g->lock, NULL);
    char key[160];
    if (open_part(g, path, err, err_len) != 0)
        goto fail;
    const struct janas_gguf *g0 = &g->parts[0].g;
    /* the other parts of a split model */
    uint64_t count = 1, no = 0;
    janas_gguf_uint(g0, "split.count", &count);
    if (count > 1) {
        janas_gguf_uint(g0, "split.no", &no);
        size_t n = strlen(path);
        const char *tail = n >= 20 ? path + n - 20 : NULL;
        if (!tail || no != 0 || count > MAX_PARTS ||
            strncmp(tail, "-00001-of-", 10) != 0 ||
            strcmp(tail + 15, ".gguf") != 0) {
            failf(err, err_len, "%s: give the first file of the split model",
                  path);
            goto fail;
        }
        for (uint64_t i = 2; i <= count; i++) {
            char part[4096];
            snprintf(part, sizeof(part), "%.*s-%05llu-of-%05llu.gguf",
                     (int)(n - 20), path, (unsigned long long)i,
                     (unsigned long long)count);
            if (open_part(g, part, err, err_len) != 0)
                goto fail;
        }
        g0 = &g->parts[0].g;
    }
    struct janas_gguf_str arch_s;
    if (janas_gguf_string(g0, "general.architecture", &arch_s) != 0) {
        failf(err, err_len, "general.architecture missing");
        goto fail;
    }
    if (!(g->arch = malloc(arch_s.n + 1))) {
        failf(err, err_len, "out of memory");
        goto fail;
    }
    str_copy(&arch_s, g->arch, arch_s.n + 1);
    snprintf(key, sizeof(key), "%s.block_count", g->arch);
    if (need_uint(g0, key, &g->n_layer, err, err_len) != 0)
        goto fail;
    /* an MTP block kept as the last block, which the engine reads from a
       file of its own */
    g->n_block = g->n_layer;
    uint64_t nextn = 0;
    snprintf(key, sizeof(key), "%s.nextn_predict_layers", g->arch);
    janas_gguf_uint(g0, key, &nextn);
    const struct janas_arch *ea =
        janas_arch_find(g->arch, (unsigned)strlen(g->arch));
    const int cut = nextn > 0 && nextn < g->n_layer && ea && !ea->nextn_in_file;
    const int mtp_file =
        cut && !(options & JANAS_GG_NO_MTP) &&
        (!strcmp(g->arch, "qwen4exp") || !strcmp(g->arch, "qwen3next"));
    g->mtp_file = mtp_file;
    if (cut) {
        g->n_layer -= nextn;
        uint64_t nt = 0, nb = 0;
        for (size_t i = 0; i < g->n_tensors; i++)
            if (block_of(&g->tensors[i].t->name) >= (long long)g->n_layer) {
                nt++;
                nb += g->tensors[i].t->bytes;
            }
        say(s,
            "%s: %llu blocks, the last %llu the MTP block (blk.%llu, %llu "
            "tensors, %.2f GB): the model is written with %llu, %s",
            g->arch, (unsigned long long)g->n_block, (unsigned long long)nextn,
            (unsigned long long)g->n_layer, (unsigned long long)nt, nb / 1e9,
            (unsigned long long)g->n_layer,
            mtp_file ? "the block as a file of its own beside it"
            : (options & JANAS_GG_NO_MTP)
                ? "the block left out (--no-mtp)"
                : "the block left out (no file of its own for this "
                  "architecture)");
    }
    if ((options & JANAS_GG_MTP) && (!cut || nextn != 1)) {
        failf(err, err_len, "%s: no MTP block kept as its last block", path);
        goto fail;
    }
    /* a dense model is a mixture with one expert and no router: the
       feed-forward of a layer becomes its only slot */
    snprintf(key, sizeof(key), "%s.expert_count", g->arch);
    g->n_expert = 1, g->n_used = 1;
    /* (K2-Horizon's dense files say a count of experts, and it is 0) */
    int dense = janas_gguf_uint(g0, key, &g->n_expert) != 0 || g->n_expert == 0;
    if (dense)
        g->n_expert = 1;
    else {
        snprintf(key, sizeof(key), "%s.expert_used_count", g->arch);
        g->n_used = uint_or_max(g0, key);
        if (g->n_used == 0) {
            failf(err, err_len, "metadata %s missing, or not a number", key);
            goto fail;
        }
    }
    snprintf(key, sizeof(key), "%s.embedding_length", g->arch);
    if (need_uint(g0, key, &g->d_model, err, err_len) != 0)
        goto fail;
    if (g->n_layer == 0 || g->n_layer > JANAS_JNS_MAX_LAYERS ||
        g->n_expert == 0 || g->n_expert > 65536) {
        failf(err, err_len, "%s: layers or experts out of range", path);
        goto fail;
    }
    /* the MTP block: its metadata the model's, its one layer the GGUF's
       last block */
    if (options & JANAS_GG_MTP) {
        if (make_metadata(g, err, err_len) != 0)
            goto fail;
        g->blk0 = g->n_layer;
        g->n_layer = 1;
    }
    int keep_width = strcmp(g->arch, "qwen4exp") == 0;
    uint64_t llama_heads = 0, llama_kv = 0;
    if (strcmp(g->arch, "llama") == 0 &&
        (need_uint(g0, "llama.attention.head_count", &llama_heads, err,
                   err_len) != 0 ||
         need_uint(g0, "llama.attention.head_count_kv", &llama_kv, err,
                   err_len) != 0))
        goto fail;
    /* nemotron_h_moe: only its mixtures have experts, each its own number
       (the table as wide as the layer with the most), no gate */
    /* nemochonk: the same (its dense feed-forwards are plain tensors) */
    int sparse = strcmp(g->arch, "nemotron_h_moe") == 0 ||
                 /* MiniCPM5's first layers are dense */
                 strcmp(g->arch, "minicpm5_moe") == 0 ||
                 strcmp(g->arch, "lfm2moe") == 0 ||     /* LFM2's too */
                 strcmp(g->arch, "bailingmoe3") == 0 || /* and Ling 3.0's */
                 strcmp(g->arch, "deepseek2") == 0 ||   /* GLM-4.7-Flash's */
                 strcmp(g->arch, "hy_v3") == 0 ||       /* and Hunyuan v3's */
                 strcmp(g->arch, "flint") == 0 ||       /* and Flint's */
                 /* K2-Horizon's mixture: the same */
                 (strcmp(g->arch, "k2-horizon") == 0 && !dense) ||
                 strcmp(g->arch, "nemochonk") == 0;
    g->layer_ne = calloc(g->n_layer, sizeof(*g->layer_ne));
    g->layers = calloc(g->n_layer, sizeof(*g->layers));
    g->mats = calloc(g->n_layer, sizeof(*g->mats));
    g->direct = calloc(g->n_layer, 1);
    if (!g->layer_ne || !g->layers || !g->mats || !g->direct) {
        failf(err, err_len, "out of memory");
        goto fail;
    }
    if (sparse) {
        g->n_expert = 0;
        for (uint64_t l = 0; l < g->n_layer; l++) {
            snprintf(key, sizeof(key), "blk.%llu.ffn_up_exps.weight",
                     (unsigned long long)l);
            struct gt *t = find(g, key);
            g->layer_ne[l] = t && t->t->n_dims > 2 ? t->t->dims[2] : 0;
            if (g->layer_ne[l] > g->n_expert)
                g->n_expert = g->layer_ne[l];
        }
        if (g->n_expert == 0 || g->n_expert > 65536) {
            failf(err, err_len, "%s: no layer with experts", path);
            goto fail;
        }
        for (uint64_t l = 0; l < g->n_layer; l++)
            if (g->layer_ne[l] && g->layer_ne[l] < g->n_used) {
                failf(err, err_len,
                      "%s: a layer has fewer experts than are used", path);
                goto fail;
            }
    } else if (strcmp(g->arch, "dory2") != 0)
        /* (NVIDIA's Dory 2.0: one part a layer, a feed-forward of up and
           down alone in some - plain tensors all, no slot) */
        for (uint64_t l = 0; l < g->n_layer; l++)
            g->layer_ne[l] = g->n_expert;
    if (g->n_used > g->n_expert) {
        failf(err, err_len, "%s: more experts used than there are", path);
        goto fail;
    }
    if (plan_experts(g, dense, sparse, keep_width, err, err_len) != 0 ||
        plan_resident(g, cut, llama_heads, llama_kv, err, err_len) != 0)
        goto fail;
    for (uint64_t i = 0; i < g0->n_kv; i++) {
        uint32_t et;
        if (g0->kv[i].type == 9 && (memcpy(&et, g0->kv[i].val, 4), et == 9)) {
            failf(err, err_len,
                  "%s: an array of arrays in the metadata, which a JNS file "
                  "cannot hold",
                  path);
            goto fail;
        }
    }
    if (!(options & JANAS_GG_MTP) && make_metadata(g, err, err_len) != 0)
        goto fail;
    /* layout */
    g->layer_table = ALIGN;
    g->expert_table =
        g->layer_table + sizeof(struct janas_jns_layer_v2) * g->n_layer;
    g->expert_sums = g->expert_table + 8 * g->n_layer * g->n_expert;
    g->tensor_dir = g->expert_sums + 8 * g->n_layer * g->n_expert;
    g->metadata_offset = align_up(
        g->tensor_dir + sizeof(struct janas_jns_tensor) * g->n_res, ALIGN);
    g->resident_offset = align_up(g->metadata_offset + g->meta_bytes, ALIGN);
    uint64_t pos = g->resident_offset;
    for (size_t i = 0; i < g->n_res; i++) {
        g->res[i]->new_offset = pos;
        pos = align_up(pos + g->res[i]->new_bytes, ALIGN);
    }
    g->resident_bytes = pos - g->resident_offset;
    g->experts_offset = pos;
    g->slot_off = malloc(8 * g->n_layer * g->n_expert);
    g->layer_at = malloc(8 * g->n_layer);
    if (!g->slot_off || !g->layer_at) {
        failf(err, err_len, "out of memory");
        goto fail;
    }
    for (uint64_t l = 0; l < g->n_layer; l++) {
        g->layer_at[l] = pos;
        for (uint64_t e = 0; e < g->n_expert; e++) {
            /* an absent slot: offset 0 */
            g->slot_off[l * g->n_expert + e] = e < g->layer_ne[l] ? pos : 0;
            if (e < g->layer_ne[l])
                pos += g->layers[l].slot_bytes;
        }
    }
    g->experts_bytes = pos - g->experts_offset;
    g->file_bytes = pos;
    char what[96];
    if (dense)
        snprintf(what, sizeof(what), "dense feed-forward");
    else
        snprintf(what, sizeof(what), "%llu experts (k %llu)",
                 (unsigned long long)g->n_expert,
                 (unsigned long long)g->n_used);
    say(s,
        "%s: %llu layers, %s, d_model %llu; %zu resident tensors %.2f GB, "
        "experts %.2f GB",
        g->arch, (unsigned long long)g->n_layer, what,
        (unsigned long long)g->d_model, g->n_res, g->resident_bytes / 1e9,
        g->experts_bytes / 1e9);
    *out = g;
    return 0;
fail:
    janas_gg_close(g);
    return -1;
}

void janas_gg_close(struct janas_gg *g)
{
    if (!g)
        return;
    for (size_t i = 0; i < g->n_res; i++)
        if (g->res[i]->expert == 2)
            free(g->res[i]);
    free(g->res);
    free(g->tensors);
    for (int i = 0; i < g->n_parts; i++) {
        if (g->parts[i].fd >= 0)
            close(g->parts[i].fd);
        janas_gguf_free(&g->parts[i].g);
        free(g->parts[i].path);
    }
    free(g->arch);
    free(g->layer_ne);
    free(g->layers);
    free(g->mats);
    free(g->direct);
    free(g->meta);
    free(g->slot_off);
    free(g->layer_at);
    free(g->made);
    pthread_mutex_destroy(&g->lock);
    free(g);
}

uint8_t *janas_gg_head(const struct janas_gg *g, const uint64_t *sums,
                       uint64_t *bytes)
{
    uint64_t n = g->resident_offset;
    uint8_t *img = calloc(1, n);
    if (!img)
        return NULL;
    uint64_t ns = g->n_layer * g->n_expert;
    memcpy(img + g->layer_table, g->layers, sizeof(*g->layers) * g->n_layer);
    memcpy(img + g->expert_table, g->slot_off, 8 * ns);
    if (sums)
        memcpy(img + g->expert_sums, sums, 8 * ns);
    for (size_t i = 0; i < g->n_res; i++) {
        const struct gt *r = g->res[i];
        const struct janas_gguf_tensor *t = r->t;
        struct janas_jns_tensor d = {0};
        if (t->name.n >= sizeof(d.name)) {
            free(img);
            return NULL;
        }
        if (r->alias[0])
            snprintf(d.name, sizeof(d.name), "%s", r->alias);
        else
            memcpy(d.name, t->name.p, t->name.n);
        d.type = r->new_type;
        d.n_dims = t->n_dims;
        memcpy(d.dims, t->dims, sizeof(d.dims));
        d.dims[0] = r->new_dims[0];
        d.dims[1] = r->new_dims[1];
        d.offset = r->new_offset;
        d.bytes = r->new_bytes;
        memcpy(img + g->tensor_dir + i * sizeof(d), &d, sizeof(d));
    }
    memcpy(img + g->metadata_offset, g->meta, g->meta_bytes);
    uint64_t tbl_len = g->tensor_dir +
                       sizeof(struct janas_jns_tensor) * g->n_res -
                       g->layer_table;
    struct janas_jns_header h = {0};
    memcpy(h.magic, JANAS_JNS_MAGIC, 8);
    h.version = 2;
    h.header_bytes = ALIGN;
    h.file_bytes = g->file_bytes;
    memcpy(h.arch, g->arch, strlen(g->arch) < 31 ? strlen(g->arch) : 31);
    h.n_layer = (uint32_t)g->n_layer;
    h.n_expert = (uint32_t)g->n_expert;
    h.n_expert_used = (uint32_t)g->n_used;
    h.d_model = (uint32_t)g->d_model;
    h.layer_table_offset = g->layer_table;
    h.expert_table_offset = g->expert_table;
    h.expert_sums_offset = g->expert_sums;
    h.tensor_dir_offset = g->tensor_dir;
    h.n_tensor = g->n_res;
    h.metadata_offset = g->metadata_offset;
    h.metadata_bytes = g->meta_bytes;
    h.resident_offset = g->resident_offset;
    h.resident_bytes = g->resident_bytes;
    h.experts_offset = g->experts_offset;
    h.experts_bytes = g->experts_bytes;
    h.tables_checksum =
        janas_fnv1a(img + g->layer_table, tbl_len, JANAS_FNV_INIT);
    h.metadata_checksum = janas_crc32(0, g->meta, g->meta_bytes);
    h.header_checksum = janas_fnv1a(&h, sizeof(h), JANAS_FNV_INIT);
    memcpy(img, &h, sizeof(h));
    *bytes = n;
    return img;
}

int janas_gg_jns(struct janas_gg *g, struct janas_jns *j, char *err,
                 size_t err_len)
{
    uint64_t n;
    uint8_t *img = janas_gg_head(g, NULL, &n);
    if (!img)
        return failf(err, err_len, "out of memory, or a tensor name too long");
    /* the direct layout's matrices start where the GGUF's do within a
       page: 32 bytes, its alignment, not 256 */
    int rc =
        janas_jns_parse_aligned(img, (size_t)n, g->file_bytes, j, err, err_len,
                                g->layout == JANAS_GG_DIRECT ? 32 : 256);
    free(img);
    if (rc != 0)
        return -1;
    j->gg = g;
    return 0;
}

uint64_t janas_gg_file_bytes(const struct janas_gg *g)
{
    return g->file_bytes;
}

int janas_gg_parts(const struct janas_gg *g)
{
    return g->n_parts;
}

const char *janas_gg_part_path(const struct janas_gg *g, int i)
{
    return i >= 0 && i < g->n_parts ? g->parts[i].path : NULL;
}

int janas_gg_mtp_file(const struct janas_gg *g)
{
    return g->mtp_file;
}

uint64_t janas_gg_tiny_blocks(const struct janas_gg *g)
{
    return g->tiny;
}

/* n bytes of a part at off */
static int pread_all(const struct janas_gg *g, int part, void *dst, uint64_t n,
                     uint64_t off)
{
    uint8_t *d = dst;
    for (uint64_t done = 0; done < n;) {
        ssize_t r = pread(g->parts[part].fd, d + done, janas_io_len(n - done),
                          (off_t)(off + done));
        if (r <= 0)
            return -1;
        done += (uint64_t)r;
    }
    return 0;
}

/* rows [r0, r1) of rb bytes each at src (a part's), widened to new_rb with
   zero tails, rows at or past `rows` zero, into dst; through tmp (at least
   a row, CHUNK) */
static int rows_widened(const struct janas_gg *g, int part, uint64_t src,
                        uint64_t rows, uint64_t rb, uint64_t new_rb,
                        uint64_t r0, uint64_t r1, uint8_t *dst, uint8_t *tmp)
{
    memset(dst, 0, (r1 - r0) * new_rb);
    uint64_t per = CHUNK / rb ? CHUNK / rb : 1;
    for (uint64_t r = r0; r < r1 && r < rows; r += per) {
        uint64_t k = r1 - r < per ? r1 - r : per;
        if (r + k > rows)
            k = rows - r;
        if (pread_all(g, part, tmp, k * rb, src + r * rb) != 0)
            return -1;
        for (uint64_t i = 0; i < k; i++)
            memcpy(dst + (r - r0 + i) * new_rb, tmp + i * rb, rb);
    }
    return 0;
}

/* A resident tensor made whole (unpermuted, or in panels), kept until the
   next: the caller holds g->lock */
static const uint8_t *made_whole(struct janas_gg *g, const struct gt *t)
{
    if (g->made_of == t)
        return g->made;
    free(g->made);
    g->made_of = NULL;
    uint8_t *in = malloc(t->t->bytes), *outb = malloc(t->t->bytes);
    if (!in || !outb ||
        pread_all(g, t->part, in, t->t->bytes, t->base + t->t->offset) != 0) {
        free(in);
        free(outb);
        g->made = NULL;
        return NULL;
    }
    if (t->kind == K_UNPERM) {
        uint64_t rows = t->t->dims[1], rb = t->t->bytes / rows;
        uint64_t hd = rows / t->unperm, half = hd / 2;
        for (uint64_t h = 0; h < t->unperm; h++)
            for (uint64_t j = 0; j < 2; j++)
                for (uint64_t i = 0; i < half; i++)
                    memcpy(outb + (h * hd + j * half + i) * rb,
                           in + (h * hd + 2 * i + j) * rb, rb);
    } else {
        janas_ptq1_0_to_panels(in, t->t->dims[1], t->t->dims[0], outb);
    }
    free(in);
    g->made = outb;
    g->made_of = t;
    return outb;
}

/* bytes [a, b) of resident tensor t as written, into dst */
static int res_bytes(struct janas_gg *g, const struct gt *t, uint64_t a,
                     uint64_t b, uint8_t *dst)
{
    uint64_t src = t->base + t->t->offset;
    switch (t->kind) {
    case K_COPY:
        return pread_all(g, t->part, dst, b - a, src + a);
    case K_ALIAS:
        return pread_all(g, t->part, dst, b - a, src + t->src_off + a);
    case K_UNPERM:
    case K_PANELS: {
        pthread_mutex_lock(&g->lock);
        const uint8_t *w = made_whole(g, t);
        if (w)
            memcpy(dst, w + a, b - a);
        pthread_mutex_unlock(&g->lock);
        return w ? 0 : -1;
    }
    case K_ROWS: {
        uint64_t r0 = a / t->new_rb, r1 = (b + t->new_rb - 1) / t->new_rb;
        uint8_t *rowsb = malloc((r1 - r0) * t->new_rb),
                *tmp = malloc(CHUNK > t->rb ? CHUNK : t->rb);
        int rc = rowsb && tmp ? rows_widened(g, t->part, src, t->rows, t->rb,
                                             t->new_rb, r0, r1, rowsb, tmp)
                              : -1;
        if (rc == 0)
            memcpy(dst, rowsb + (a - r0 * t->new_rb), b - a);
        free(rowsb);
        free(tmp);
        return rc;
    }
    default: { /* MXFP4 or BF16 to Q8_0, by blocks of 32 values */
        int mx = t->kind == K_MXFP4;
        uint64_t ib = mx ? MXFP4_BLOCK : 64; /* a block's bytes in */
        uint64_t k0 = a / Q8_0_BLOCK, k1 = (b + Q8_0_BLOCK - 1) / Q8_0_BLOCK;
        uint64_t per = CHUNK / ib;
        uint8_t *in = malloc(per * ib), *q = malloc(per * Q8_0_BLOCK);
        float *f = mx ? NULL : malloc(per * 32 * sizeof(float));
        int rc = in && q && (mx || f) ? 0 : -1;
        for (uint64_t k = k0; rc == 0 && k < k1; k += per) {
            uint64_t nb = k1 - k < per ? k1 - k : per;
            if (pread_all(g, t->part, in, nb * ib, src + k * ib) != 0) {
                rc = -1;
                break;
            }
            if (mx) {
                size_t tiny = 0;
                if (janas_mxfp4_to_q8_0(in, (struct janas_block_q8_0 *)q, nb,
                                        &tiny) != 0) {
                    rc = -1;
                    break;
                }
                __atomic_add_fetch(&g->tiny, tiny, __ATOMIC_RELAXED);
            } else {
                const uint16_t *h = (const uint16_t *)in;
                for (uint64_t i = 0; i < nb * 32; i++) {
                    uint32_t u = (uint32_t)h[i] << 16;
                    memcpy(&f[i], &u, 4);
                }
                janas_q8_0_quantize(f, (struct janas_block_q8_0 *)q, nb * 32);
            }
            /* the part of these blocks inside [a, b) */
            uint64_t lo = k * Q8_0_BLOCK, hi = (k + nb) * Q8_0_BLOCK;
            uint64_t x = a > lo ? a : lo, y = b < hi ? b : hi;
            memcpy(dst + (x - a), q + (x - lo), y - x);
        }
        free(in);
        free(q);
        free(f);
        return rc;
    }
    }
}

/* bytes [a, b) of matrix p of expert e of layer l as written, into dst */
static int mat_bytes(struct janas_gg *g, uint64_t l, int p, uint64_t e,
                     uint64_t a, uint64_t b, uint8_t *dst)
{
    const struct gm *s = &g->mats[l][p];
    uint64_t src = s->t->base + s->t->t->offset + e * s->per + s->off;
    if (s->panels) {
        uint64_t n = s->rows * s->rb;
        uint8_t *in = malloc(n), *o = malloc(n);
        int rc = in && o && pread_all(g, s->t->part, in, n, src) == 0 ? 0 : -1;
        if (rc == 0) {
            janas_ptq1_0_to_panels(in, s->rows, s->cols, o);
            memcpy(dst, o + a, b - a);
        }
        free(in);
        free(o);
        return rc;
    }
    if (s->new_rb == s->rb) {
        uint64_t have = s->rows * s->rb; /* the extra rows zero */
        if (a < have && pread_all(g, s->t->part, dst, (b < have ? b : have) - a,
                                  src + a) != 0)
            return -1;
        if (b > have)
            memset(dst + (a > have ? 0 : have - a), 0,
                   b - (a > have ? a : have));
        return 0;
    }
    uint64_t r0 = a / s->new_rb, r1 = (b + s->new_rb - 1) / s->new_rb;
    uint8_t *rowsb = malloc((r1 - r0) * s->new_rb),
            *tmp = malloc(CHUNK > s->rb ? CHUNK : s->rb);
    int rc = rowsb && tmp ? rows_widened(g, s->t->part, src, s->rows, s->rb,
                                         s->new_rb, r0, r1, rowsb, tmp)
                          : -1;
    if (rc == 0)
        memcpy(dst, rowsb + (a - r0 * s->new_rb), b - a);
    free(rowsb);
    free(tmp);
    return rc;
}

int janas_gg_read(struct janas_gg *g, uint64_t off, void *dstv, size_t n)
{
    uint8_t *dst = dstv;
    uint64_t end = off + n, off0 = off;
    if (off < g->resident_offset || end > g->file_bytes || end < off)
        return -1;
    memset(dst, 0, n); /* padding */
    if (off < g->experts_offset) {
        /* the resident tensors that overlap [off, end) */
        size_t lo = 0, hi = g->n_res;
        while (lo < hi) { /* the first whose end is past off */
            size_t mid = (lo + hi) / 2;
            const struct gt *t = g->res[mid];
            if (t->new_offset + t->new_bytes <= off)
                lo = mid + 1;
            else
                hi = mid;
        }
        for (size_t i = lo; i < g->n_res && g->res[i]->new_offset < end; i++) {
            const struct gt *t = g->res[i];
            uint64_t a = off > t->new_offset ? off : t->new_offset;
            uint64_t b = end < t->new_offset + t->new_bytes
                             ? end
                             : t->new_offset + t->new_bytes;
            if (a < b && res_bytes(g, t, a - t->new_offset, b - t->new_offset,
                                   dst + (a - off0)) != 0)
                return -1;
        }
        if (end <= g->experts_offset)
            return 0;
        off = g->experts_offset; /* and the slots after */
    }
    /* the slots that overlap [off, end) */
    uint64_t l = 0;
    while (l + 1 < g->n_layer && g->layer_at[l + 1] <= off)
        l++;
    for (; l < g->n_layer && g->layer_at[l] < end; l++) {
        uint64_t sb = g->layers[l].slot_bytes;
        for (uint64_t e = 0; e < g->layer_ne[l] && sb; e++) {
            uint64_t s0 = g->layer_at[l] + e * sb;
            if (s0 + sb <= off)
                continue;
            if (s0 >= end)
                break;
            for (int p = 0; p < 3; p++) {
                const struct janas_jns_matrix *m = &g->layers[l].m[p];
                if (!g->mats[l][p].t)
                    continue;
                uint64_t m0 = s0 + m->offset, m1 = m0 + m->bytes;
                uint64_t a = off > m0 ? off : m0, b = end < m1 ? end : m1;
                if (a < b && mat_bytes(g, l, p, e, a - m0, b - m0,
                                       dst + (a - off0)) != 0)
                    return -1;
            }
        }
    }
    return 0;
}

int janas_gg_slot_reads(const struct janas_gg *g, uint32_t l, uint32_t e,
                        uint64_t bytes, struct janas_gg_rd *rd)
{
    if (l >= g->n_layer || !g->direct[l] || e >= g->layer_ne[l])
        return 0;
    int n = 0;
    for (int p = 0; p < 3; p++) {
        const struct gm *s = &g->mats[l][p];
        if (!s->t || s->at >= bytes)
            continue;
        uint64_t src = s->t->base + s->t->t->offset + e * s->per + s->off;
        /* Whole pages, and the last may reach past the matrix: where it
           would reach past its part's end - a matrix the file ends with -
           the read comes back short, which the cache takes for a failed
           one. That expert's slot is made through janas_gg_read instead
           (issue #108). */
        if (src - s->d + s->len > g->parts[s->t->part].g.file_bytes)
            return 0;
        rd[n++] = (struct janas_gg_rd){
            .part = s->t->part, .off = src - s->d, .len = s->len, .at = s->at};
    }
    return n;
}
