/* SPDX-License-Identifier: GPL-3.0-or-later
   Copyright (C) 2026 Maurizio Cammalleri */
/*
 * jns_gguf.h - a GGUF model read as the JNS file gguf2jns would write from
 * it, without writing it (discussion #89): the same tables, metadata and
 * resident region, the experts' slots read from the GGUF's tensors.
 *
 * Two layouts. JANAS_GG_WRITE is gguf2jns's, byte for byte (the converter
 * writes it). JANAS_GG_DIRECT is the engine's: where a layer's three
 * matrices of an expert are copied as they are and each is a whole number
 * of 4 KiB pages in the GGUF (every expert of a tensor then sits at the same
 * place within a page), the slot keeps each matrix at that place within a
 * page, so that its pages read with O_DIRECT land in the slot as they are -
 * three reads an expert, nothing copied; the other layers' slots are as
 * gguf2jns writes them, made through a buffered read (janas_gg_read).
 */
#ifndef JANAS_LLM_JNS_GGUF_H
#define JANAS_LLM_JNS_GGUF_H

#include <stddef.h>
#include <stdint.h>

#include "llm/jns.h"

enum { JANAS_GG_WRITE = 0, JANAS_GG_DIRECT = 1 };
/* options: PTQ1_0's matrices as PTQ1_P (gguf2jns --panels), the MTP block
   left out without a file of its own (--no-mtp) */
#define JANAS_GG_PANELS 1
#define JANAS_GG_NO_MTP 2
/* the MTP block a GGUF keeps as its last one, as the one-layer JNS beside
   the model the converter writes (tools/mtp_block.h): blk.N.* as blk.0.*,
   blk.N.nextn.* as mtp.* (shared_head_norm as mtp.norm), its experts the
   slots, the model's metadata. janas_jns_open takes it as "<file.gguf>#mtp" */
#define JANAS_GG_MTP 4

struct janas_gg;

/* Whether path is a GGUF file (its magic): 1, 0, or -1 unreadable. */
int janas_gg_is_gguf(const char *path);

/*
 * The GGUF at path (the first part of a split model) planned as a JNS in
 * layout, with options. *out owned by the caller (janas_gg_close). 0, or -1
 * with the reason in err. say: a line for each fact gguf2jns prints (NULL:
 * none).
 */
int janas_gg_open(const char *path, int layout, int options,
                  struct janas_gg **out, char *err, size_t err_len,
                  void (*say)(const char *line));
void janas_gg_close(struct janas_gg *g);

/*
 * The JNS's tables, metadata and header in memory: [0, resident_offset) of
 * the file, the slots' checksums sums[] (n_layer * n_expert; NULL: zeros).
 * Owned by the caller (free). NULL: out of memory.
 */
uint8_t *janas_gg_head(const struct janas_gg *g, const uint64_t *sums,
                       uint64_t *bytes);

/*
 * The JNS opened over it: as janas_jns_open, fd -1, j->gg set; its experts'
 * checksums zero (not verified). 0, or -1 with the reason in err.
 */
int janas_gg_jns(struct janas_gg *g, struct janas_jns *j, char *err,
                 size_t err_len);

/* Bytes [off, off + n) of the JNS's resident region or experts' slots
   into dst: 0, or -1 (outside them, or the GGUF unreadable). */
int janas_gg_read(struct janas_gg *g, uint64_t off, void *dst, size_t n);

/* The file's size, its resident region and the slot of expert e of layer
   l: offset and bytes (layout's) */
uint64_t janas_gg_file_bytes(const struct janas_gg *g);

/* A read of a slot's pages straight from the GGUF: the part's file, its
   offset and length (4 KiB multiples), where in the slot it lands. */
struct janas_gg_rd {
    int part;
    uint64_t off, len, at;
};

/*
 * How expert e of layer l is read: its direct reads into rd[] (at most
 * three; the number returned), or 0 where the slot is made through
 * janas_gg_read. Within its first bytes (a level) the reads cover it.
 */
int janas_gg_slot_reads(const struct janas_gg *g, uint32_t l, uint32_t e,
                        uint64_t bytes, struct janas_gg_rd *rd);

/* The parts: their number, the path of part i. */
int janas_gg_parts(const struct janas_gg *g);
const char *janas_gg_part_path(const struct janas_gg *g, int i);

/* Whether the plan cut an MTP block to be written as a file of its own
   beside the model (gguf2jns: <model>-mtp.jns) */
int janas_gg_mtp_file(const struct janas_gg *g);

/* MXFP4 blocks below fp16's least scale made zeros so far */
uint64_t janas_gg_tiny_blocks(const struct janas_gg *g);

#endif
