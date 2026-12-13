/* SPDX-License-Identifier: GPL-3.0-or-later
   Copyright (C) 2026 Maurizio Cammalleri */
/*
 * gguf2jns - converts a GGUF model into the Janas-LLM file format (JNS, see
 * src/llm/jns.h). The plan of the file - what goes where, how each tensor
 * is rewritten - is src/llm/jns_gguf.c's, which the engine reads a GGUF
 * through as well (discussion #89); this writes it.
 *
 * Routed experts are rewritten one slot per (layer, expert), with gate, up
 * and down back to back, so the engine can read an expert with a single
 * aligned O_DIRECT request. Every other tensor goes, unchanged, into the
 * resident region. A dense model has no experts to route: its feed-forward
 * becomes the single slot of the layer, written in the same way.
 *
 * A feed-forward whose width is not a multiple of 256 (Gemma 4's 26B: 704
 * and 2112) is widened with zeros to the next one - rows of zero bytes in
 * gate and up, a zero tail on each row of down: every weight type reads zero
 * bytes as zero weights, so the products are the same, and the engine's
 * activations, quantized 256 at a time, fit. Qwen3.8-Flash-Next's experts
 * (qwen4exp, 640 wide) keep their width: the engine reads rows that end
 * inside a group of 256 in the types stored in blocks of 32 or 64
 * (janas_dot_rows_n), the only ones such a down can have, and the zeros
 * would be a fifth more bytes read at every token. Gate and up fused in
 * one tensor (ffn_gate_up_exps) are split into the two matrices of the
 * slot.
 *
 * A resident tensor in MXFP4 (unsloth's Qwen3-Coder-Next files have their
 * shared experts so, issue #18) is written as Q8_0, which holds it exactly:
 * an MXFP4 weight is an integer of -12 to 12 times a power of two, a block's
 * one (E8M0, 2^(e - 128)), and so is Q8_0's with the power as its fp16
 * scale. Only a block whose power is below fp16's least, 2^-24, and whose
 * weights are so below 3.6e-7, is written as zeros (counted). Routed
 * experts in MXFP4 (the MXFP4_MOE files) stay MXFP4, which the engine reads
 * as it is: as Q8_0 they would read twice the bytes at every token.
 *
 * Llama's queries and keys (general.architecture "llama") are written in the
 * row order of the original checkpoint: llama.cpp's converter permutes the
 * rows of each head, [2][half] to [half][2], for its rotation of adjacent
 * pairs, and Janas-LLM rotates halves, as Qwen's files have it. The rows are
 * moved whole, so any type of weight moves exactly.
 *
 * A model split into several GGUF files (name-00001-of-0000N.gguf) is read
 * from all of them: give the first. Data is copied in streaming; the model
 * is never held in memory.
 *
 * The file written is the one the Python converter it replaced wrote, byte
 * for byte (JNS version 2): the fingerprints in MODELS.md hold for both.
 *
 * --panels (or JANAS_PANELS=1): PTQ1_0's matrices of the products (all
 * but the token embedding, rows a multiple of eight) written as PTQ1_P,
 * Janas' panels of eight rows (quant.h, janas_ptq1_0_to_panels): the same
 * bytes moved, the same bits computed, on the CPU, the GPU and the NPU.
 *
 * A GGUF that keeps its multi-token prediction (MTP) block as its last
 * block (<arch>.nextn_predict_layers, unsloth's Qwen4-35B-A3B, issue #86),
 * of an architecture whose engine does not read the block from the model's
 * file (no nextn_in_file in src/llm/arch.c; qwen35moe's does, and its files
 * are written whole as before), is written as the model without it - the
 * first block_count - nextn blocks, block_count so in the metadata,
 * nextn_predict_layers left out and the arrays of one item a block cut to
 * the blocks written, as the files that keep the block apart have them - and
 * the block as the file beside it the engine takes it from, <model>-mtp.jns,
 * as hf2jns_mtp writes it from such a file of its own (mtp_block.h).
 * --no-mtp leaves the block out and writes no file of it.
 *
 * --dry-run: what would be written, and nothing written.
 *
 * Usage: gguf2jns [--panels] [--no-mtp] [--dry-run] <model.gguf> <model.jns>
 */
#include <errno.h>
#include <fcntl.h>
#include <setjmp.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "llm/jns.h"
#include "llm/jns_gguf.h"
#include "llm/quant.h"
#include "mtp_block.h"

#define CHUNK ((size_t)16 << 20)

static const char *part_path[256];
static int n_parts;

static _Noreturn void die(const char *fmt, const char *arg)
{
    fprintf(stderr, "gguf2jns: ");
    fprintf(stderr, fmt, arg);
    fputc('\n', stderr);
    exit(1);
}

static void say(const char *line)
{
    printf("%s\n", line);
}

static void put(int fd, const void *p, uint64_t n, uint64_t at)
{
    const uint8_t *b = p;
    for (uint64_t w = 0; w < n;) {
        ssize_t x = pwrite(fd, b + w, (size_t)(n - w), (off_t)(at + w));
        if (x <= 0)
            die("write failed: %s", strerror(errno));
        w += (uint64_t)x;
    }
}

/* The MTP block of the GGUF, as the file beside the model just written
   (mtp_block.h); 0 when written, -1 if not (the reason said). */
static int write_mtp(const char *model, const char *path)
{
    struct janas_jns j;
    char err[256];
    if (janas_jns_open(model, &j, err, sizeof(err)) != 0) {
        fprintf(stderr, "gguf2jns: %s: %s\n", model, err);
        return -1;
    }
    jmp_buf back;
    if (setjmp(back)) {
        mtp_catch = NULL;
        mtp_gguf_close();
        janas_jns_close(&j);
        remove(path);
        return -1;
    }
    mtp_prog = "gguf2jns";
    mtp_catch = &back;
    struct janas_jns_layer ly = {0};
    mtp_gguf_collect(&j, part_path, n_parts, &ly);
    mtp_write(&j, &ly, mtp_gguf_slot, path);
    mtp_catch = NULL;
    mtp_gguf_close();
    janas_jns_close(&j);
    return 0;
}

int main(int argc, char **argv)
{
    int no_mtp = 0, dry = 0, options = 0;
    for (; argc > 1 && !strncmp(argv[1], "--", 2); argc--, argv++) {
        if (!strcmp(argv[1], "--panels"))
            options |= JANAS_GG_PANELS;
        else if (!strcmp(argv[1], "--no-mtp"))
            no_mtp = 1;
        else if (!strcmp(argv[1], "--dry-run"))
            dry = 1;
        else
            break;
    }
    const char *pe = getenv("JANAS_PANELS");
    if (pe && atoi(pe) > 0)
        options |= JANAS_GG_PANELS;
    if (no_mtp)
        options |= JANAS_GG_NO_MTP;
    if (argc != 3) {
        fprintf(stderr,
                "usage: gguf2jns [--panels] [--no-mtp] [--dry-run] "
                "<model.gguf> <model.jns>\n"
                "  a model split into name-0000N-of-0000M.gguf is read from "
                "all its parts: give the first\n"
                "  --no-mtp: an MTP block kept as the file's last block, "
                "which the engine reads from a file of its own, is left out "
                "and not written as <model>-mtp.jns\n"
                "  --dry-run: say what would be written, write nothing\n");
        return 2;
    }
    const char *src = argv[1], *dst = argv[2];
    struct janas_gg *g;
    char err[512];
    if (janas_gg_open(src, JANAS_GG_WRITE, options, &g, err, sizeof(err),
                      say) != 0)
        die("%s", err);
    struct janas_jns j;
    if (janas_gg_jns(g, &j, err, sizeof(err)) != 0)
        die("%s", err);
    uint64_t file_bytes = janas_gg_file_bytes(g);
    if (dry) {
        printf("--dry-run: %s not written (%.2f GB), metadata %llu bytes\n",
               dst, file_bytes / 1e9, (unsigned long long)j.h.metadata_bytes);
        return 0;
    }
    int out_fd = open(dst, O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0644);
    if (out_fd < 0 || ftruncate(out_fd, (off_t)file_bytes) != 0)
        die("%s: cannot write", dst);
    uint8_t *buf = malloc(CHUNK);
    if (!buf)
        die("%s", "out of memory");
    /* the resident region */
    for (uint64_t at = j.h.resident_offset; at < j.h.experts_offset;) {
        uint64_t k =
            j.h.experts_offset - at < CHUNK ? j.h.experts_offset - at : CHUNK;
        if (janas_gg_read(g, at, buf, (size_t)k) != 0)
            die("%s", "the GGUF file cannot be read (cut short?)");
        put(out_fd, buf, k, at);
        at += k;
    }
    /* the experts' slots, each with its CRC-32 */
    uint32_t nl = j.h.n_layer, ne = j.h.n_expert;
    uint64_t *sums = calloc((size_t)nl * ne, sizeof(*sums));
    if (!sums)
        die("%s", "out of memory");
    uint64_t copied = 0;
    for (uint32_t l = 0; l < nl; l++) {
        uint64_t sb = j.layers[l].slot_bytes;
        uint8_t *slot = sb > CHUNK ? malloc(sb) : buf;
        if (!slot)
            die("%s", "out of memory");
        for (uint32_t e = 0; e < ne; e++) {
            uint64_t at = j.expert_offset[(size_t)l * ne + e];
            if (!at || !sb)
                continue; /* absent */
            if (janas_gg_read(g, at, slot, (size_t)sb) != 0)
                die("%s", "the GGUF file cannot be read (cut short?)");
            sums[(size_t)l * ne + e] = janas_crc32(0, slot, (size_t)sb);
            put(out_fd, slot, sb, at);
            copied += sb;
        }
        if (slot != buf)
            free(slot);
        printf("\r  layer %u/%u, %.1f GB copied", l + 1, nl, copied / 1e9);
        fflush(stdout);
    }
    printf("\n");
    if (janas_gg_tiny_blocks(g))
        printf("MXFP4: %llu blocks below fp16's least scale written as zeros "
               "(their weights under 3.6e-7)\n",
               (unsigned long long)janas_gg_tiny_blocks(g));
    /* the tables, metadata and header, with the checksums */
    uint64_t hb;
    uint8_t *head = janas_gg_head(g, sums, &hb);
    if (!head)
        die("%s", "out of memory, or a tensor name too long");
    put(out_fd, head, hb, 0);
    if (close(out_fd) != 0)
        die("write failed: %s", strerror(errno));
    printf("written %s: %.2f GB\n", dst, file_bytes / 1e9);
    free(head);
    free(sums);
    free(buf);
    /* the MTP block beside it: x.jns -> x-mtp.jns, where the plan cut it */
    int status = 0;
    n_parts = janas_gg_parts(g);
    for (int i = 0; i < n_parts; i++)
        part_path[i] = janas_gg_part_path(g, i);
    int mtp_file = janas_gg_mtp_file(g);
    if (mtp_file) {
        size_t dl = strlen(dst);
        int ext = dl > 4 && !strcmp(dst + dl - 4, ".jns");
        char *mtp = malloc(dl + 9);
        if (!mtp)
            die("%s", "out of memory");
        snprintf(mtp, dl + 9, "%.*s-mtp.jns", (int)(ext ? dl - 4 : dl), dst);
        fflush(stdout); /* before a failure's lines on stderr */
        if (write_mtp(dst, mtp) == 0)
            printf("the MTP block (blk.%u) written beside it: %s; the "
                   "engine finds it there\n",
                   nl, mtp);
        else {
            fprintf(stderr,
                    "gguf2jns: the MTP block not written; %s is complete "
                    "without it\n",
                    dst);
            status = 1;
        }
        free(mtp);
    }
    janas_jns_close(&j); /* and the plan with it */
    return status;
}
