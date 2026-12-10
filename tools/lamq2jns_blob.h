/* SPDX-License-Identifier: GPL-3.0-or-later
   Copyright (C) 2026 Maurizio Cammalleri */
/*
 * lamq2jns_blob.h - what lamq2jns writes of a matrix: LookAtMyQuant's
 * formats, their rows' sizes, and a matrix blob of type JANAS_LAMQ
 * (src/llm/lamq.h) built from the pack's tensors, its rows moved as they
 * are. Included by lamq2jns.c alone, after lamq2jns_src.h.
 */
#ifndef LAMQ2JNS_BLOB_H
#define LAMQ2JNS_BLOB_H

#include "lamq2jns_src.h"
#include "llm/lamq.h"

#define PART_ALIGN 64 /* the parts of a blob */

/* ---- the formats ---- */

static int fmt_of(const char *s)
{
    static const struct {
        const char *name;
        int fmt;
    } f[] = {{"lm4", LAMQ_LM4},   {"lm5", LAMQ_LM5},       {"lm6", LAMQ_LM6},
             {"lm8", LAMQ_LM8},   {"rtr2", LAMQ_RTR2},     {"rtr3", LAMQ_RTR3},
             {"rtr4", LAMQ_RTR4}, {"nvfp4r", LAMQ_NVFP4R}, {"fp16", LAMQ_BF16}};
    for (size_t i = 0; i < sizeof(f) / sizeof(f[0]); i++)
        if (!strcmp(s, f[i].name))
            return f[i].fmt;
    die("format %s: not one this converter writes", s);
}

/* The pack's numbering of the experts' formats (codec.py's FMT_TO_ID). */
static const char *fmt_by_id(int id)
{
    static const char *const n[] = {"rtr1", "rtr2", "rtr3", "rtr4",  "lm4",
                                    "lm5",  "lm6",  "lm8",  "nvfp4r"};
    if (id < 1 || id > 8)
        die("an expert's format %d: not one this converter writes", id);
    return n[id];
}

/* Bytes of a row's codes (nvfp4r: its nibbles; bf16: its values). */
static uint64_t code_bytes(int fmt, uint32_t n)
{
    uint64_t bits = fmt == LAMQ_BF16     ? 16
                    : fmt == LAMQ_NVFP4R ? 4
                    : fmt >= LAMQ_RTR2   ? (uint64_t)(fmt - 0x10)
                                         : (uint64_t)fmt;
    uint64_t b = (uint64_t)n * bits;
    /* the bit streams are whole u32 words a row */
    if (b % (fmt == LAMQ_LM5 || (fmt >= LAMQ_RTR2 && fmt <= LAMQ_RTR4) ? 32
                                                                       : 8) ||
        (fmt == LAMQ_LM6 && n % 4) || (fmt == LAMQ_NVFP4R && n % 16))
        die("format %d cannot hold rows of %u", fmt, n);
    return b / 8;
}

static uint64_t row_bytes(int fmt, uint32_t n)
{
    uint64_t cb = code_bytes(fmt, n);
    return fmt == LAMQ_BF16 ? cb : fmt == LAMQ_NVFP4R ? cb + n / 16 : cb + 2;
}

/* ---- a matrix blob ---- */

struct msrc {
    int fmt;
    uint32_t m, n;
    const uint8_t *codes;  /* row i at codes + i * code_bytes */
    const uint8_t *scales; /* f16 a row; nvfp4r: n / 16 E4M3 a row */
    const uint8_t *s_in_i8, *s_in_bits;
    const uint8_t *s_out_i8, *s_out_bits;
    float outer; /* nvfp4r */
    const uint8_t *s_blk;
    const uint32_t *perm; /* row i of the blob is the pack's perm[i] */
};

static uint64_t blob_plan(const struct msrc *s, struct janas_lamq_hdr *h)
{
    memset(h, 0, sizeof(*h));
    h->magic = LAMQ_MAGIC;
    h->fmt = (uint8_t)s->fmt;
    h->rows = s->m;
    h->cols = s->n;
    h->row_bytes = (uint32_t)row_bytes(s->fmt, s->n);
    uint64_t at = sizeof(*h);
    if (s->s_in_i8 || s->s_in_bits) {
        h->flags |= LAMQ_S_IN;
        h->s_in_off = at;
        at = align_up(at + (s->n + 7) / 8, PART_ALIGN);
    }
    if (s->s_out_i8 || s->s_out_bits) {
        h->flags |= LAMQ_S_OUT;
        h->s_out_off = at;
        at = align_up(at + (s->m + 7) / 8, PART_ALIGN);
    }
    if (s->fmt == LAMQ_NVFP4R) {
        h->aux_off = at;
        at = align_up(at + 4 + 16, PART_ALIGN);
    }
    h->rows_off = at;
    h->total_bytes = at + (uint64_t)s->m * h->row_bytes;
    return h->total_bytes;
}

static void signs_to_bits(const uint8_t *s, uint32_t n, uint8_t *out,
                          const char *what)
{
    for (uint32_t j = 0; j < n; j++) {
        int8_t v = (int8_t)s[j];
        if (v != 1 && v != -1)
            die("%s: a sign of %d", what, v);
        if (v > 0)
            out[j >> 3] |= (uint8_t)(1u << (j & 7));
    }
}

/* The blob into out (zeroed, blob_plan's bytes). */
static void blob_build(const struct msrc *s, uint8_t *out, const char *what)
{
    struct janas_lamq_hdr h;
    blob_plan(s, &h);
    memcpy(out, &h, sizeof(h));
    if (s->s_in_i8)
        signs_to_bits(s->s_in_i8, s->n, out + h.s_in_off, what);
    else if (s->s_in_bits)
        memcpy(out + h.s_in_off, s->s_in_bits, (s->n + 7) / 8);
    if (s->s_out_i8)
        signs_to_bits(s->s_out_i8, s->m, out + h.s_out_off, what);
    else if (s->s_out_bits)
        memcpy(out + h.s_out_off, s->s_out_bits, (s->m + 7) / 8);
    if (s->fmt == LAMQ_NVFP4R) {
        memcpy(out + h.aux_off, &s->outer, 4);
        for (int i = 0; i < 16; i++)
            if ((int8_t)s->s_blk[i] != 1 && (int8_t)s->s_blk[i] != -1)
                die("%s: s_blk not of signs", what);
        memcpy(out + h.aux_off + 4, s->s_blk, 16);
    }
    uint64_t cb = code_bytes(s->fmt, s->n);
    uint8_t *r = out + h.rows_off;
    for (uint32_t i = 0; i < s->m; i++, r += h.row_bytes) {
        uint32_t src = s->perm ? s->perm[i] : i;
        memcpy(r, s->codes + (uint64_t)src * cb, cb);
        if (s->fmt == LAMQ_NVFP4R)
            memcpy(r + cb, s->scales + (uint64_t)src * (s->n / 16), s->n / 16);
        else if (s->fmt != LAMQ_BF16)
            memcpy(r + cb, s->scales + (uint64_t)src * 2, 2);
    }
}

#endif
