/* SPDX-License-Identifier: GPL-3.0-or-later
   Copyright (C) 2026 Maurizio Cammalleri */
/*
 * test_jns_gguf.c - a GGUF read as a JNS (src/llm/jns_gguf.c).
 *
 * A small GGUF of a mixture is written here with the cases the plan
 * treats apart: a layer whose down matrix (Q6_K, 420-byte rows) is not a
 * whole number of pages an expert, so its slots are made through a
 * buffered read; a layer whose gate and up are fused and whose matrices are
 * all whole pages, read straight into its slots; an MXFP4 tensor and a
 * BF16 attention matrix copied as it is, or rewritten as Q8_0 with
 * JANAS_BF16=q8; tensors copied as they are. In
 * both layouts every slot's matrices must be the experts' bytes of the
 * GGUF; the direct reads, done as the cache does them (pages of the part
 * into the slot), must give the same matrices as the buffered read; the
 * rewritten tensors must be what the library's converters make; any range
 * read in pieces must be the range read whole; and janas_jns_open must
 * take the GGUF, its janas_jns_pread the same bytes.
 */
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "llm/jns.h"
#include "llm/jns_gguf.h"
#include "llm/quant.h"

static int failures;

#define CHECK(cond, ...)                                                       \
    do {                                                                       \
        if (!(cond)) {                                                         \
            failures++;                                                        \
            fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__);               \
            fprintf(stderr, __VA_ARGS__);                                      \
            fputc('\n', stderr);                                               \
        }                                                                      \
    } while (0)

enum { D = 256, FF = 512, NE = 4, NL = 2, VOCAB = 16 };

/* a growing buffer */
struct buf {
    uint8_t *p;
    size_t n, cap;
};

static void put(struct buf *b, const void *p, size_t n)
{
    if (b->n + n > b->cap) {
        b->cap = (b->n + n) * 2;
        b->p = realloc(b->p, b->cap);
    }
    memcpy(b->p + b->n, p, n);
    b->n += n;
}

static void put_str(struct buf *b, const char *s)
{
    uint64_t n = strlen(s);
    put(b, &n, 8);
    put(b, s, n);
}

static void kv_u32(struct buf *b, const char *k, uint32_t v)
{
    uint32_t t = 4;
    put_str(b, k);
    put(b, &t, 4);
    put(b, &v, 4);
}

struct tdef {
    const char *name;
    uint32_t n_dims;
    uint64_t dims[3];
    uint32_t type;
    uint64_t bytes;
    uint8_t *data;
    uint64_t off; /* from the data's start */
};

static struct tdef td(const char *name, uint32_t n_dims, uint64_t d0,
                      uint64_t d1, uint64_t d2, uint32_t type, uint64_t bytes)
{
    return (struct tdef){.name = name,
                         .n_dims = n_dims,
                         .dims = {d0, d1, d2},
                         .type = type,
                         .bytes = bytes,
                         .data = NULL,
                         .off = 0};
}

static uint32_t seed = 12345;
static uint8_t rnd(void)
{
    seed = seed * 1103515245u + 12345u;
    return (uint8_t)(seed >> 16);
}

static uint8_t *fill(uint64_t n)
{
    uint8_t *p = malloc(n);
    for (uint64_t i = 0; i < n; i++)
        p[i] = rnd();
    return p;
}

/* A GGUF whose last block is an MTP block (qwen3next: the engine reads it
   from a file of its own): the model without it, and "<path>#mtp" the
   block as tools/mtp_block.h writes it beside the model. */
static void mtp_case(const char *path)
{
    uint64_t q4 = 144, per = (uint64_t)FF * (D / 256) * q4;
    struct tdef t[] = {
        td("token_embd.weight", 2, D, VOCAB, 1, 0, (uint64_t)D * VOCAB * 4),
        td("blk.0.attn_norm.weight", 1, D, 1, 1, 0, (uint64_t)D * 4),
        td("blk.0.ffn_gate_exps.weight", 3, D, FF, NE, 12, per * NE),
        td("blk.0.ffn_up_exps.weight", 3, D, FF, NE, 12, per * NE),
        td("blk.0.ffn_down_exps.weight", 3, FF, D, NE, 12, per * NE),
        td("blk.1.attn_norm.weight", 1, D, 1, 1, 0, (uint64_t)D * 4),
        td("blk.1.nextn.eh_proj.weight", 2, 2 * D, D, 1, 0,
           (uint64_t)2 * D * D * 4),
        td("blk.1.nextn.shared_head_norm.weight", 1, D, 1, 1, 0,
           (uint64_t)D * 4),
        td("blk.1.ffn_gate_exps.weight", 3, D, FF, NE, 12, per * NE),
        td("blk.1.ffn_up_exps.weight", 3, D, FF, NE, 12, per * NE),
        td("blk.1.ffn_down_exps.weight", 3, FF, D, NE, 12, per * NE),
    };
    int nt = (int)(sizeof t / sizeof *t);
    for (int i = 0; i < nt; i++)
        t[i].data = fill(t[i].bytes);
    struct buf h = {0};
    uint32_t ver = 3;
    uint64_t nkv = 6, ntt = (uint64_t)nt;
    put(&h, "GGUF", 4);
    put(&h, &ver, 4);
    put(&h, &ntt, 8);
    put(&h, &nkv, 8);
    {
        uint32_t ty = 8;
        put_str(&h, "general.architecture");
        put(&h, &ty, 4);
        put_str(&h, "qwen3next");
    }
    kv_u32(&h, "qwen3next.block_count", 2);
    kv_u32(&h, "qwen3next.nextn_predict_layers", 1);
    kv_u32(&h, "qwen3next.embedding_length", D);
    kv_u32(&h, "qwen3next.expert_count", NE);
    kv_u32(&h, "qwen3next.expert_used_count", 2);
    uint64_t at = 0;
    for (int i = 0; i < nt; i++) {
        t[i].off = at;
        at = (at + t[i].bytes + 31) / 32 * 32;
        put_str(&h, t[i].name);
        put(&h, &t[i].n_dims, 4);
        put(&h, t[i].dims, 8 * t[i].n_dims);
        put(&h, &t[i].type, 4);
        put(&h, &t[i].off, 8);
    }
    uint64_t data_start = (h.n + 31) / 32 * 32;
    FILE *f = fopen(path, "wb");
    CHECK(f != NULL, "cannot write %s", path);
    if (!f)
        return;
    fwrite(h.p, 1, h.n, f);
    for (uint64_t i = h.n; i < data_start; i++)
        fputc(0, f);
    for (int i = 0; i < nt; i++) {
        fseek(f, (long)(data_start + t[i].off), SEEK_SET);
        fwrite(t[i].data, 1, t[i].bytes, f);
    }
    fclose(f);
    struct janas_jns j, b;
    char err[256], mp[600];
    uint32_t v = 0;
    CHECK(janas_jns_open(path, &j, err, sizeof err) == 0, "model: %s", err);
    CHECK(j.h.n_layer == 1 && !janas_jns_tensor(&j, "blk.1.attn_norm.weight") &&
              janas_jns_tensor(&j, "blk.0.attn_norm.weight") &&
              janas_jns_meta_u32(&j, "qwen3next.block_count", &v) == 0 &&
              v == 1 &&
              janas_jns_meta_u32(&j, "qwen3next.nextn_predict_layers", &v) != 0,
          "the model without its MTP block: %u layers", j.h.n_layer);
    CHECK(janas_gg_mtp_file(j.gg), "the block not taken for a file of its own");
    snprintf(mp, sizeof mp, "%s#mtp", path);
    CHECK(janas_jns_open(mp, &b, err, sizeof err) == 0, "block: %s", err);
    if (b.h.n_layer == 1) {
        static const char *const want[3][2] = {
            {"blk.0.attn_norm.weight", "blk.1.attn_norm.weight"},
            {"mtp.eh_proj.weight", "blk.1.nextn.eh_proj.weight"},
            {"mtp.norm.weight", "blk.1.nextn.shared_head_norm.weight"}};
        CHECK(b.h.n_tensor == 3 && b.h.n_expert == NE &&
                  b.h.metadata_bytes == j.h.metadata_bytes &&
                  !memcmp(b.metadata, j.metadata, j.h.metadata_bytes),
              "the block: %llu tensors, its metadata not the model's",
              (unsigned long long)b.h.n_tensor);
        for (int w = 0; w < 3; w++) {
            const struct janas_jns_tensor *x = janas_jns_tensor(&b, want[w][0]);
            const struct tdef *src = NULL;
            for (int i = 0; i < nt; i++)
                if (!strcmp(t[i].name, want[w][1]))
                    src = &t[i];
            CHECK(x && src, "%s missing", want[w][0]);
            if (!x || !src)
                continue;
            uint8_t *r = malloc(x->bytes);
            CHECK(janas_jns_pread(&b, r, x->bytes, x->offset) == 0 &&
                      x->bytes == src->bytes && !memcmp(r, src->data, x->bytes),
                  "%s: not %s's bytes", want[w][0], want[w][1]);
            free(r);
        }
        uint8_t *slot = malloc(b.layers[0].slot_bytes);
        for (uint32_t e = 0; e < NE; e++) {
            CHECK(janas_gg_read(b.gg, janas_jns_expert_offset(&b, 0, e), slot,
                                b.layers[0].slot_bytes) == 0,
                  "block slot");
            for (int p = 0; p < 3; p++)
                CHECK(!memcmp(slot + b.layers[0].m[p].offset,
                              t[8 + p].data + e * per, per),
                      "block expert %u matrix %d", e, p);
        }
        free(slot);
        janas_jns_close(&b);
    }
    janas_jns_close(&j);
    unlink(path);
    for (int i = 0; i < nt; i++)
        free(t[i].data);
    free(h.p);
}

/* The plan of a GGUF written here, read every way. eof: the tensors in
   another order, a matrix of experts the file's last, so the file ends
   inside the last page of the last expert's direct read (issue #108). */
static int run_case(int eof, int bf16_q8)
{
    /* a BF16 matrix of the attention: as the file keeps it, or as Q8_0 */
    setenv("JANAS_BF16", bf16_q8 ? "q8" : "file", 1);
    char path[512];
    const char *tmp = getenv("TMPDIR");
    if (tmp)
        snprintf(path, sizeof(path), "%s/test_jns_gguf_%d.gguf", tmp,
                 (int)getpid());
    else
        snprintf(path, sizeof(path), "%s/tmp/test_jns_gguf_%d.gguf",
                 getenv("HOME") ? getenv("HOME") : ".", (int)getpid());
    /* the tensors */
    uint64_t q4 = 144, q6 = 210;
    struct tdef t[] = {
        td("token_embd.weight", 2, D, VOCAB, 1, 0, (uint64_t)D * VOCAB * 4),
        td("blk.0.attn_k.weight", 2, D, 32, 1, 30, (uint64_t)D * 32 * 2),
        td("blk.0.ffn_gate_exps.weight", 3, D, FF, NE, 12,
           (uint64_t)FF * (D / 256) * q4 * NE),
        td("blk.0.ffn_up_exps.weight", 3, D, FF, NE, 12,
           (uint64_t)FF * (D / 256) * q4 * NE),
        /* Q6_K, 420-byte rows: 107520 bytes an expert, not whole pages */
        td("blk.0.ffn_down_exps.weight", 3, FF, D, NE, 14,
           (uint64_t)D * (FF / 256) * q6 * NE),
        td("blk.1.ffn_gate_up_exps.weight", 3, D, 2 * FF, NE, 12,
           (uint64_t)2 * FF * (D / 256) * q4 * NE),
        td("blk.1.ffn_down_exps.weight", 3, FF, D, NE, 12,
           (uint64_t)D * (FF / 256) * q4 * NE),
        td("output.weight", 2, D, 64, 1, 39, (uint64_t)64 * (D / 32) * 17),
    };
    int nt = (int)(sizeof t / sizeof *t);
    for (int i = 0; i < nt; i++) {
        t[i].data = fill(t[i].bytes);
        if (t[i].type == 39) /* MXFP4: each block's power within fp16's */
            for (uint64_t b = 0; b < t[i].bytes; b += 17)
                t[i].data[b] = (uint8_t)(120 + b / 17 % 10);
        if (t[i].type == 30) /* BF16: finite values */
            for (uint64_t b = 1; b < t[i].bytes; b += 2)
                t[i].data[b] = (uint8_t)(0x3c + (t[i].data[b] & 3));
    }
    /* the GGUF: head, tensor infos, data at a 32-byte boundary (an odd one
       within a page: the first tensor's data not page-aligned) */
    struct buf h = {0};
    uint32_t ver = 3;
    uint64_t nkv = 5, ntt = (uint64_t)nt;
    put(&h, "GGUF", 4);
    put(&h, &ver, 4);
    put(&h, &ntt, 8);
    put(&h, &nkv, 8);
    {
        uint32_t ty = 8;
        put_str(&h, "general.architecture");
        put(&h, &ty, 4);
        put_str(&h, "qwen3moe");
    }
    kv_u32(&h, "qwen3moe.block_count", NL);
    kv_u32(&h, "qwen3moe.embedding_length", D);
    kv_u32(&h, "qwen3moe.expert_count", NE);
    kv_u32(&h, "qwen3moe.expert_used_count", 2);
    /* where each tensor's data lies: in the order of the list, or the
       head's matrix before the second layer's experts */
    static const int ORDER[2][8] = {{0, 1, 2, 3, 4, 5, 6, 7},
                                    {0, 1, 2, 3, 4, 7, 5, 6}};
    uint64_t at = 0;
    for (int k = 0; k < nt; k++) {
        int i = ORDER[eof][k];
        t[i].off = at;
        at = (at + t[i].bytes + 31) / 32 * 32;
    }
    for (int i = 0; i < nt; i++) {
        put_str(&h, t[i].name);
        put(&h, &t[i].n_dims, 4);
        put(&h, t[i].dims, 8 * t[i].n_dims);
        put(&h, &t[i].type, 4);
        put(&h, &t[i].off, 8);
    }
    uint64_t data_start = (h.n + 31) / 32 * 32;
    FILE *f = fopen(path, "wb");
    CHECK(f != NULL, "cannot write %s", path);
    if (!f)
        return 1;
    fwrite(h.p, 1, h.n, f);
    for (uint64_t i = h.n; i < data_start; i++)
        fputc(0, f);
    for (int i = 0; i < nt; i++) {
        fseek(f, (long)(data_start + t[i].off), SEEK_SET);
        fwrite(t[i].data, 1, t[i].bytes, f);
    }
    fclose(f);

    for (int layout = 0; layout < 2; layout++) {
        struct janas_gg *g;
        char err[256];
        if (janas_gg_open(path, layout, 0, &g, err, sizeof err, NULL) != 0) {
            CHECK(0, "layout %d: %s", layout, err);
            continue;
        }
        struct janas_jns j;
        if (janas_gg_jns(g, &j, err, sizeof err) != 0) {
            CHECK(0, "layout %d: %s", layout, err);
            janas_gg_close(g);
            continue;
        }
        CHECK(j.h.n_layer == NL && j.h.n_expert == NE && j.h.n_tensor == 3,
              "layout %d: %u layers, %u experts, %llu resident", layout,
              j.h.n_layer, j.h.n_expert, (unsigned long long)j.h.n_tensor);
        /* the slots: every matrix the experts' bytes of the GGUF */
        for (uint32_t l = 0; l < NL; l++) {
            const struct janas_jns_layer *ly = &j.layers[l];
            uint8_t *slot = malloc(ly->slot_bytes), *dir = NULL;
            uint64_t sb = ly->slot_bytes;
            struct janas_gg_rd rd[3];
            int nrd = janas_gg_slot_reads(g, l, 0, sb, rd);
            CHECK(nrd == (layout == JANAS_GG_DIRECT && l == 1 ? 3 : 0),
                  "layout %d layer %u: %d direct reads", layout, l, nrd);
            for (uint32_t e = 0; e < NE; e++) {
                uint64_t so = janas_jns_expert_offset(&j, l, e);
                CHECK(janas_gg_read(g, so, slot, sb) == 0, "read slot");
                for (int p = 0; p < 3; p++) {
                    const struct janas_jns_matrix *m = &ly->m[p];
                    const struct tdef *s;
                    uint64_t per, off = 0;
                    if (l == 0) {
                        s = &t[2 + p];
                        per = s->bytes / NE;
                    } else if (p < 2) {
                        s = &t[5];
                        per = s->bytes / NE;
                        off = p == 1 ? per / 2 : 0;
                    } else {
                        s = &t[6];
                        per = s->bytes / NE;
                    }
                    uint64_t mb = l == 1 && p < 2 ? per / 2 : per;
                    CHECK(m->bytes == mb, "layer %u matrix %d: %llu bytes", l,
                          p, (unsigned long long)m->bytes);
                    CHECK(
                        !memcmp(slot + m->offset, s->data + e * per + off, mb),
                        "layout %d layer %u expert %u matrix %d: not the "
                        "GGUF's bytes",
                        layout, l, e, p);
                }
                /* the direct reads, as the cache does them */
                int n = janas_gg_slot_reads(g, l, e, sb, rd);
                /* the expert the file ends in is not read by pages: its
                   last page would go past the end */
                if (eof && layout == JANAS_GG_DIRECT && l == 1)
                    CHECK(n == (e == NE - 1 ? 0 : 3),
                          "expert %u of the last matrix: %d direct reads", e,
                          n);
                if (n) {
                    free(dir);
                    dir = calloc(1, sb);
                    int fd = open(path, O_RDONLY);
                    for (int i = 0; i < n; i++) {
                        CHECK(rd[i].off % 4096 == 0 && rd[i].len % 4096 == 0 &&
                                  rd[i].at % 4096 == 0 &&
                                  rd[i].at + rd[i].len <= sb,
                              "a direct read not on pages");
                        /* whole: the cache takes a read cut short by the
                           file's end for a failed one */
                        ssize_t r = pread(fd, dir + rd[i].at, rd[i].len,
                                          (off_t)rd[i].off);
                        CHECK(r == (ssize_t)rd[i].len,
                              "a direct read past the end of the file");
                    }
                    close(fd);
                    for (int p = 0; p < 3; p++) {
                        const struct janas_jns_matrix *m = &ly->m[p];
                        CHECK(!memcmp(dir + m->offset, slot + m->offset,
                                      m->bytes),
                              "layer %u expert %u matrix %d: the direct reads "
                              "differ",
                              l, e, p);
                    }
                }
            }
            free(slot);
            free(dir);
        }
        /* the resident tensors: copied, MXFP4 made Q8_0, BF16 as asked */
        const struct janas_jns_tensor *emb =
            janas_jns_tensor(&j, "token_embd.weight");
        const struct janas_jns_tensor *ak =
            janas_jns_tensor(&j, "blk.0.attn_k.weight");
        const struct janas_jns_tensor *out =
            janas_jns_tensor(&j, "output.weight");
        CHECK(emb && ak && out, "resident tensors missing");
        if (emb && ak && out) {
            uint8_t *r = malloc(j.h.resident_bytes);
            CHECK(janas_gg_read(g, j.h.resident_offset, r,
                                j.h.resident_bytes) == 0,
                  "resident read");
            CHECK(!memcmp(r + (emb->offset - j.h.resident_offset), t[0].data,
                          t[0].bytes),
                  "token_embd not copied");
            CHECK(ak->type == (bf16_q8 ? JANAS_Q8_0 : JANAS_BF16) &&
                      out->type == JANAS_Q8_0,
                  "attn_k of type %u, output of type %u", ak->type, out->type);
            size_t nb = (size_t)t[1].bytes / 64;
            float *fl = malloc(nb * 32 * sizeof(float));
            struct janas_block_q8_0 *q = malloc(nb * sizeof(*q));
            for (size_t i = 0; i < nb * 32; i++) {
                uint32_t u =
                    (uint32_t)(t[1].data[2 * i] | t[1].data[2 * i + 1] << 8)
                    << 16;
                memcpy(&fl[i], &u, 4);
            }
            janas_q8_0_quantize(fl, q, nb * 32);
            if (bf16_q8)
                CHECK(!memcmp(r + (ak->offset - j.h.resident_offset), q,
                              nb * sizeof(*q)),
                      "BF16 not the library's Q8_0");
            else
                CHECK(ak->bytes == t[1].bytes &&
                          !memcmp(r + (ak->offset - j.h.resident_offset),
                                  t[1].data, t[1].bytes),
                      "BF16 not copied as it is");
            free(fl);
            free(q);
            size_t mb = (size_t)t[7].bytes / 17, tiny = 0;
            struct janas_block_q8_0 *mq = malloc(mb * sizeof(*mq));
            CHECK(janas_mxfp4_to_q8_0(t[7].data, mq, mb, &tiny) == 0, "mxfp4");
            CHECK(!memcmp(r + (out->offset - j.h.resident_offset), mq,
                          mb * sizeof(*mq)),
                  "MXFP4 not the library's Q8_0");
            free(mq);
            /* in pieces of odd sizes: the same bytes */
            uint8_t *pc = malloc(j.h.resident_bytes);
            for (uint64_t a = 0; a < j.h.resident_bytes;) {
                uint64_t k = 1 + (rnd() * 97u + rnd()) % 5000;
                if (a + k > j.h.resident_bytes)
                    k = j.h.resident_bytes - a;
                CHECK(janas_gg_read(g, j.h.resident_offset + a, pc + a, k) == 0,
                      "piece read");
                a += k;
            }
            CHECK(!memcmp(pc, r, j.h.resident_bytes),
                  "the resident region read in pieces differs");
            free(pc);
            free(r);
        }
        janas_jns_close(&j); /* the plan with it */
    }
    /* opened by path as any model file */
    struct janas_jns j;
    char err[256];
    CHECK(janas_jns_open(path, &j, err, sizeof err) == 0, "open: %s", err);
    if (j.gg) {
        uint8_t *a = malloc(j.h.resident_bytes),
                *b = malloc(j.h.resident_bytes);
        CHECK(janas_jns_pread(&j, a, j.h.resident_bytes, j.h.resident_offset) ==
                      0 &&
                  janas_gg_read(j.gg, j.h.resident_offset, b,
                                j.h.resident_bytes) == 0 &&
                  !memcmp(a, b, j.h.resident_bytes),
              "janas_jns_pread");
        free(a);
        free(b);
        janas_jns_close(&j);
    }
    CHECK(janas_gg_is_gguf(path) == 1, "not taken for a GGUF");
    unlink(path);
    if (!eof)
        mtp_case(path);
    for (int i = 0; i < nt; i++)
        free(t[i].data);
    free(h.p);
    return 0;
}

int main(void)
{
    if (run_case(0, 0) != 0 || run_case(1, 0) != 0 || run_case(0, 1) != 0)
        return 1;
    if (failures) {
        fprintf(stderr, "test_jns_gguf: %d failures\n", failures);
        return 1;
    }
    printf("test_jns_gguf: ok\n");
    return 0;
}
