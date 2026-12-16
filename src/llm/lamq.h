/* SPDX-License-Identifier: GPL-3.0-or-later
   Copyright (C) 2026 Maurizio Cammalleri */
/*
 * lamq.h - LookAtMyQuant's weights (the qwen4-packed-1 packs of
 * Qwen4-35B-A3B, 14.7 and 19.1 GB) kept as they are in a JNS file: every
 * matrix in its own format, read by Janas's own decoders and products. The
 * format is the one of ShinMegamiBoson/lookatmyquant (MIT); the code here
 * is Janas's.
 *
 * A quantized matrix W [m rows, n columns] is stored in a rotated basis:
 *
 *   W = R_out^T diag(S) V R_in        R_in = H_n diag(s_in) / sqrt(n)
 *   (R_out only when out_rot)         R_out = H_m diag(s_out) / sqrt(m)
 *   V[i][j] = table[code(i, j)]       S[i] the row's scale
 *
 * with H the +-1 Sylvester Hadamard matrix of a power-of-two order. So
 * y = W x is computed as: xr = FWHT(s_in * x) / sqrt(n); y'[i] = S[i] *
 * sum_j table[code(i, j)] xr[j]; y = out_rot ? s_out * FWHT(y') / sqrt(m)
 * : y'. The tables (Lloyd-Max levels, trellis states) are the pack's
 * luts.safetensors, built in here (lamq_tables.h).
 *
 * In a JNS a matrix is one self-describing blob, of type JANAS_LAMQ (the
 * tensor's or the expert matrix's type), laid out as:
 *
 *   struct janas_lamq_hdr                       64 bytes
 *   s_in   n bits, LSB first, 1 = +1, 0 = -1     (flags & LAMQ_S_IN)
 *   s_out  m bits, likewise                      (flags & LAMQ_S_OUT)
 *   aux    nvfp4r: float outer, then 16 int8 s_blk (+-1)
 *   rows   m rows of row_bytes each, from rows_off
 *
 * every part at the offset its header gives, from the blob's start, each
 * aligned to 64 bytes. A row is its codes followed by its scale as an IEEE
 * half (lm, rtr), or for nvfp4r its n/2 E2M1 bytes then n/16 E4M3 scales,
 * or for bf16 its n BF16 values (no rotation, no scale). The code layouts
 * within a row are the pack's:
 *
 *   lm8   byte j = code of column j
 *   lm6   per 3 bytes b0 b1 b2, v = b0 | b1 << 8 | b2 << 16: column 4t + i
 *         = (v >> 6i) & 63
 *   lm5   a little-endian bit stream of u32 words: column j = bits 5j ..
 *         5j + 4
 *   lm4   byte t: column 2t its low nibble, 2t + 1 its high one
 *   rtrK  (K = 2, 3, 4) a little-endian bit stream of n K / 32 u32 words;
 *         column j's 12-bit state = (stream >> (n - 1 - j) K) & 4095, bits
 *         past the stream reading 0; value = rtrK table[state]
 *   nvfp4r column 2t the low nibble of byte t, 2t + 1 the high one,
 *         E2M1; scale of columns 16b .. 16b + 15 = E4M3 byte b; the input
 *         rotated by blocks of 16: xr[16b + r] = 1/4 sum_c H16[r][c]
 *         s_blk[c] x[16b + c]; W[i][j] = E2M1 * E4M3 * outer
 *
 * Words of a row may be unaligned: read them with memcpy.
 *
 * A table (the input embedding, the output head: 248,320 rows split by
 * the tokens' frequency into buckets of their own formats) is one blob of
 * type JANAS_LAMQ_TABLE: struct janas_lamq_table, then u8 bucket[n_rows],
 * i32 local[n_rows] (the row's place in its bucket), then per bucket an
 * i32 rows[] list (its rows' ids, in its order) and the bucket's matrix
 * blob (JANAS_LAMQ, m = the bucket's rows, n = the width), at the offsets
 * janas_lamq_table.bucket_off[] / rows_off[] give. A row of the embedding
 * is rotated back: e = s_in * FWHT(q) / sqrt(n), q the decoded row; the
 * head's bucket k is an ordinary product whose outputs go to rows[].
 *
 * The n-gram table of qwen4exp (per_layer_token_embd: 160,003,584 rows of
 * 128) is a blob of type JANAS_LAMQ_PLE: struct janas_lamq_ple, then per
 * bucket a 16-byte s_in (128 bits), then u8 bucket_id[n_rows], then
 * u32 prefix[n_blk][n_buckets] (rows of bucket k among rows 0 .. b*4096 -
 * 1), then the rows: bucket k's rows back to back at data_off +
 * byte_off[k], row_bytes[k] each (codes then the half scale, as above).
 * Row r: k = bucket_id[r], its place = prefix[r >> 12][k] + the rows of
 * bucket k among r & ~4095 .. r - 1; decoded and rotated back as an
 * embedding's.
 */
#ifndef JANAS_LLM_LAMQ_H
#define JANAS_LLM_LAMQ_H

#include <stddef.h>
#include <stdint.h>

struct janas_pool;
struct janas_block_q8_0;

#define JANAS_LAMQ 220       /* a matrix blob */
#define JANAS_LAMQ_TABLE 221 /* a bucketed table: embedding, head */
#define JANAS_LAMQ_PLE 222   /* the n-gram table */

enum janas_lamq_fmt {
    LAMQ_LM4 = 4,
    LAMQ_LM5 = 5,
    LAMQ_LM6 = 6,
    LAMQ_LM8 = 8,
    LAMQ_RTR2 = 0x12,
    LAMQ_RTR3 = 0x13,
    LAMQ_RTR4 = 0x14,
    LAMQ_NVFP4R = 0x20,
    LAMQ_BF16 = 0x30
};

#define LAMQ_S_IN 1  /* s_in present (lm, rtr) */
#define LAMQ_S_OUT 2 /* out_rot: s_out present */

#define LAMQ_MAGIC 0x31514d4cu /* "LMQ1" */

struct janas_lamq_hdr {
    uint32_t magic; /* LAMQ_MAGIC */
    uint8_t fmt;    /* enum janas_lamq_fmt */
    uint8_t flags;  /* LAMQ_S_IN | LAMQ_S_OUT */
    uint16_t reserved;
    uint32_t rows, cols;
    uint32_t row_bytes;
    uint32_t reserved2;
    uint64_t s_in_off, s_out_off, aux_off, rows_off; /* from the blob */
    uint64_t total_bytes;                            /* the whole blob */
};

#define LAMQ_TABLE_MAX 16

struct janas_lamq_table {
    uint32_t magic; /* LAMQ_MAGIC */
    uint32_t n_rows, width, n_buckets;
    uint64_t bucket_of_off;              /* u8[n_rows] */
    uint64_t local_off;                  /* i32[n_rows] */
    uint64_t rows_off[LAMQ_TABLE_MAX];   /* i32[bucket's rows] */
    uint64_t bucket_off[LAMQ_TABLE_MAX]; /* the bucket's matrix blob */
    uint32_t bucket_rows[LAMQ_TABLE_MAX];
    uint64_t total_bytes;
};

#define LAMQ_PLE_MAX 32

struct janas_lamq_ple {
    uint32_t magic; /* LAMQ_MAGIC */
    uint32_t n_rows, width, n_buckets;
    uint32_t block_rows; /* 4096 */
    uint32_t n_blk;      /* ceil(n_rows / block_rows) */
    uint8_t fmt[LAMQ_PLE_MAX];
    uint32_t row_bytes[LAMQ_PLE_MAX];
    uint64_t byte_off[LAMQ_PLE_MAX]; /* from data_off */
    uint64_t s_in_off;               /* n_buckets * width / 8 bytes */
    uint64_t bucket_id_off;          /* u8[n_rows] */
    uint64_t prefix_off;             /* u32[n_blk][n_buckets] */
    uint64_t data_off;
    uint64_t total_bytes;
};

/* ---- blobs ---- */

/* The header of the blob at p (bytes long), checked: every part inside
   the blob, the formats and sizes consistent; NULL if not. */
const struct janas_lamq_hdr *janas_lamq_check(const void *p, uint64_t bytes);
/* The same of the header alone (its 64 bytes at p, the blob bytes long):
   every part inside the blob, without reading them - an expert's, read
   from the file before its first use */
const struct janas_lamq_hdr *janas_lamq_check_head(const void *p,
                                                   uint64_t bytes);
/* The bytes of one row of fmt, n columns. 0 for a format not known. */
uint32_t janas_lamq_row_bytes(int fmt, uint32_t n);

/* ---- rotations ---- */

/* v[0..n) = FWHT(s * v) / sqrt(n) in place, n a power of two, s n bits
   (NULL: all +1). */
void janas_lamq_rot_in(float *v, uint32_t n, const uint8_t *s);
/* v[0..n) = s * FWHT(v) / sqrt(n) in place. */
void janas_lamq_rot_out(float *v, uint32_t n, const uint8_t *s);

/* ---- products ---- */

/* y[i] = (W x)[i] for rows i in [r0, r1) of the matrix blob b, x the
   activation rotated for it (janas_lamq_prepare): xr. n_vec vectors, x and
   y of stride cols and rows. Before out_rot's un-rotation, which the
   caller applies to all the rows (janas_lamq_finish). */
void janas_lamq_rows(const struct janas_lamq_hdr *b, const float *xr, float *y,
                     uint32_t r0, uint32_t r1, uint32_t n_vec);
/* xr = the input rotated for blob b: s_in's FWHT (lm, rtr), the blocks of
   16 (nvfp4r), a copy (bf16). n_vec vectors of b->cols. */
void janas_lamq_prepare(const struct janas_lamq_hdr *b, const float *x,
                        float *xr, uint32_t n_vec);
/* y = out_rot's un-rotation of n_vec rows of b->rows (nothing without
   LAMQ_S_OUT). */
void janas_lamq_finish(const struct janas_lamq_hdr *b, float *y,
                       uint32_t n_vec);
/* The whole product y = W x of blob b, its rows on the pool's threads
   (NULL: the caller's): prepare, rows, finish. */
void janas_lamq_matvec(const struct janas_lamq_hdr *b, struct janas_pool *pool,
                       const float *x, float *y, uint32_t n_vec);
/* The kernels of the rotations and products: on = 1 the AVX2 ones where
   the processor has them, the NEON ones on 64-bit ARM (the default), 0 the
   portable ones, the reference
   (for the tests and the benchmark); -1 changes nothing. Returns the
   choice before. Between products only. */
int janas_lamq_simd(int on);

/* The whole matrix of blob b in the input's own basis, its rotations
   undone (m x n floats into w, row after row): for a device that takes
   weights as they are, the NPU's compiled graphs. 0, -1 out of memory. */
int janas_lamq_dense(const struct janas_lamq_hdr *b, float *w);

/* ---- fast copies (lamq_fast.c) ---- */

/* Blob b's rows decoded into Q8_0 in its rotated basis, once (lm and rtr
   without out_rot, whole groups of 256 columns): janas_lamq_matvec uses
   them from then on. 1 made, 0 not for this blob, -1 out of memory. */
int janas_lamq_fast_add(const struct janas_lamq_hdr *b,
                        struct janas_pool *pool);
/* The copy of b, or NULL. */
const struct janas_block_q8_0 *
janas_lamq_fast_of(const struct janas_lamq_hdr *b);
/* y = W x through the copy q: x rotated, quantized to Q8_K, the Q8_0
   product on the pool. */
void janas_lamq_fast_matvec(const struct janas_lamq_hdr *b,
                            const struct janas_block_q8_0 *q,
                            struct janas_pool *pool, const float *x, float *y,
                            uint32_t n_vec);
/* The copies of the blobs in [lo, hi) freed (a model closed). */
void janas_lamq_fast_drop(const void *lo, const void *hi);

/* ---- tables ---- */

/* The table blob at p, checked; NULL if not. */
const struct janas_lamq_table *janas_lamq_table_check(const void *p,
                                                      uint64_t bytes);
/* Row r of the embedding table t, rotated back, into out[t->width]. */
void janas_lamq_table_row(const struct janas_lamq_table *t, uint32_t r,
                          float *out);
/* The head: logits[v] (n_vec rows of t->n_rows) of the activations x
   (n_vec rows of t->width), every bucket's product scattered to its rows. */
void janas_lamq_table_head(const struct janas_lamq_table *t,
                           struct janas_pool *pool, const float *x,
                           float *logits, uint32_t n_vec);

/* The n-gram table's row r into out[width]: the header p (its first
   bytes, through prefix_off's table) in memory, the rows read by pread
   from fd at file offset base + data_off + ..., or, with fd < 0, from the
   table in memory at address base (the machine holds it: ple_ram) */
int janas_lamq_ple_row(const struct janas_lamq_ple *p, const uint8_t *bucket_id,
                       const uint32_t *prefix, const uint8_t *s_in, int fd,
                       uint64_t base, uint32_t r, float *out);

#endif
