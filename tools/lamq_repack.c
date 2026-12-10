/* SPDX-License-Identifier: GPL-3.0-or-later
   Copyright (C) 2026 Maurizio Cammalleri */
/*
 * lamq_repack.c - a JNS of LookAtMyQuant's weights as lamq2jns wrote it
 * until 10 December 2026, every expert of a layer in a slot as large as
 * the layer's largest, rewritten with each expert at its own size, back to
 * back (janas_jns_expert_bytes): the same tensors and the same blobs, the
 * experts' region smaller by the slots' padding (1.87 GB of the 14.7 GB
 * pack's file, 2.92 GB of the 19.1 GB one). For files converted before
 * the packs' sources were deleted; lamq2jns writes this layout itself.
 *
 *   lamq_repack <in.jns> <out.jns>
 */
#define _GNU_SOURCE
#include <fcntl.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "llm/jns.h"
#include "llm/lamq.h"

#define ALIGN JANAS_JNS_ALIGN

static void die(const char *what)
{
    fprintf(stderr, "lamq_repack: %s\n", what);
    exit(1);
}

static uint64_t align_up(uint64_t v, uint64_t a)
{
    return (v + a - 1) / a * a;
}

static void read_at(int fd, void *p, uint64_t n, uint64_t off)
{
    for (uint64_t done = 0; done < n;) {
        ssize_t r =
            pread(fd, (uint8_t *)p + done, n - done, (off_t)(off + done));
        if (r <= 0)
            die("read error");
        done += (uint64_t)r;
    }
}

static void write_at(int fd, const void *p, uint64_t n, uint64_t off)
{
    for (uint64_t done = 0; done < n;) {
        ssize_t r = pwrite(fd, (const uint8_t *)p + done, n - done,
                           (off_t)(off + done));
        if (r <= 0)
            die("write error");
        done += (uint64_t)r;
    }
}

/* a blob's whole size, from its header at off */
static uint64_t blob_bytes(int fd, uint64_t off)
{
    struct janas_lamq_hdr h;
    read_at(fd, &h, sizeof(h), off);
    if (h.magic != LAMQ_MAGIC || h.total_bytes < sizeof(h))
        die("an expert's blob is not LookAtMyQuant's");
    return h.total_bytes;
}

int main(int argc, char **argv)
{
    if (argc != 3) {
        fprintf(stderr, "usage: lamq_repack <in.jns> <out.jns>\n");
        return 2;
    }
    struct janas_jns j;
    char err[256];
    if (janas_jns_open(argv[1], &j, err, sizeof(err)) != 0) {
        fprintf(stderr, "lamq_repack: %s\n", err);
        return 1;
    }
    const struct janas_jns_header *h = &j.h;
    uint32_t nl = h->n_layer, ne = h->n_expert;
    for (uint32_t l = 0; l < nl; l++)
        if (j.layers[l].m[JANAS_JNS_GATE].type != JANAS_JNS_LAMQ)
            die("not a JNS of LookAtMyQuant's experts");
    size_t n = (size_t)nl * ne;
    uint64_t *off = malloc(n * 8), *sum = malloc(n * 8), *gu = malloc(n * 8),
             *dn = malloc(n * 8);
    if (!off || !sum || !gu || !dn)
        die("out of memory");
    /* each expert's blobs where the old slot had them, its new size */
    uint64_t pos = h->experts_offset, most = 0;
    for (uint32_t l = 0; l < nl; l++)
        for (uint32_t e = 0; e < ne; e++) {
            size_t at = (size_t)l * ne + e;
            uint64_t o = janas_jns_expert_offset(&j, l, e);
            if ((j.expert_sum[at] >> 32) != 0)
                die("already repacked");
            gu[at] = blob_bytes(j.fd, o);
            dn[at] = blob_bytes(j.fd, o + j.layers[l].m[JANAS_JNS_DOWN].offset);
            uint64_t own = align_up(align_up(gu[at], 256) + dn[at], ALIGN);
            off[at] = pos;
            pos += own;
            most = own > most ? own : most;
        }
    int out = open(argv[2], O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0644);
    if (out < 0 || ftruncate(out, (off_t)pos) != 0)
        die("cannot write the output");
    /* everything before the experts as it is: header, tables, metadata,
       resident tensors (the n-gram table's rows among them) */
    uint8_t *buf = malloc(64u << 20);
    if (!buf)
        die("out of memory");
    for (uint64_t at = 0; at < h->experts_offset;) {
        uint64_t k = h->experts_offset - at < (64u << 20)
                         ? h->experts_offset - at
                         : (64u << 20);
        read_at(j.fd, buf, k, at);
        write_at(out, buf, k, at);
        at += k;
    }
    /* the experts, each at its own size: gate-up, then down on the next
       256-byte boundary; its pages and CRC in its checksum */
    uint8_t *e_buf = calloc(1, most);
    if (!e_buf)
        die("out of memory");
    for (uint32_t l = 0; l < nl; l++) {
        for (uint32_t e = 0; e < ne; e++) {
            size_t at = (size_t)l * ne + e;
            uint64_t o = janas_jns_expert_offset(&j, l, e),
                     d0 = align_up(gu[at], 256),
                     own = align_up(d0 + dn[at], ALIGN);
            memset(e_buf, 0, own);
            read_at(j.fd, e_buf, gu[at], o);
            read_at(j.fd, e_buf + d0, dn[at],
                    o + j.layers[l].m[JANAS_JNS_DOWN].offset);
            sum[at] = (own / ALIGN) << 32 | janas_crc32(0, e_buf, own);
            write_at(out, e_buf, own, off[at]);
        }
        printf("\r  layer %u/%u", l + 1, nl);
        fflush(stdout);
    }
    printf("\n");
    /* the tables: the new offsets and sums, the layer table as it was */
    write_at(out, off, n * 8, h->expert_table_offset);
    write_at(out, sum, n * 8, h->expert_sums_offset);
    struct janas_jns_header nh = *h;
    nh.file_bytes = pos;
    nh.experts_bytes = pos - h->experts_offset;
    size_t layer_len = (size_t)nl * sizeof(struct janas_jns_layer),
           dir_len = (size_t)h->n_tensor * sizeof(struct janas_jns_tensor);
    uint8_t *lt = malloc(layer_len), *dir = malloc(dir_len);
    if (!lt || !dir)
        die("out of memory");
    read_at(j.fd, lt, layer_len, h->layer_table_offset);
    read_at(j.fd, dir, dir_len, h->tensor_dir_offset);
    uint64_t c = JANAS_FNV_INIT;
    c = janas_fnv1a(lt, layer_len, c);
    c = janas_fnv1a(off, n * 8, c);
    c = janas_fnv1a(sum, n * 8, c);
    c = janas_fnv1a(dir, dir_len, c);
    nh.tables_checksum = c;
    nh.header_checksum = 0;
    nh.header_checksum = janas_fnv1a(&nh, sizeof(nh), JANAS_FNV_INIT);
    write_at(out, &nh, sizeof(nh), 0);
    if (close(out) != 0)
        die("cannot close the output");
    printf("written %s: %.2f GB (experts %.2f GB instead of %.2f)\n", argv[2],
           pos / 1e9, nh.experts_bytes / 1e9, h->experts_bytes / 1e9);
    janas_jns_close(&j);
    return 0;
}
