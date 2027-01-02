/* SPDX-License-Identifier: GPL-3.0-or-later
   Copyright (C) 2026 Maurizio Cammalleri */
/*
 * mmproj2jns.c - the picture encoder of a multimodal model, from the GGUF
 * llama.cpp reads it from (an "mmproj" file) into a JNS file of resident
 * tensors beside the model's: <model>.vision.jns.
 *
 * Muse-Glimmer 1.5 (projector muse-glimmer-1.5) and Pixtral (NemoChonk's)
 * are ViTs with separate q, k and v (src/llm/vision_vit.c). Their matrices
 * are written as they are - a row an output, as the engine's products by
 * rows read them - in bfloat16; a matrix the GGUF keeps in
 * float goes to bfloat16 only when every number of it is one (the
 * checkpoints are bfloat16), and stops the conversion otherwise. Vectors
 * stay float. The metadata holds the sizes, the processor's mean and
 * deviation, and the text of the tokens that frame a picture, which the
 * engine looks up in the model's vocabulary.
 *
 * Usage: mmproj2jns <mmproj.gguf> <out.vision.jns>
 */
#define _GNU_SOURCE
#include <fcntl.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "llm/gguf.h"
#include "llm/jns_write.h"

#define GGML_F32 0
#define GGML_F16 1 /* (Gemma 3's matrices: kept in half precision) */
#define GGML_BF16 30

static _Noreturn void die(const char *msg, const char *arg)
{
    fprintf(stderr, "mmproj2jns: %s%s%s\n", msg, arg ? ": " : "",
            arg ? arg : "");
    exit(1);
}

static struct janas_gguf G;
static int fd = -1;
static struct janas_jw W;

/* ---- the GGUF's metadata ---- */

static const struct janas_gguf_kv *kv_find(const char *key)
{
    size_t n = strlen(key);
    for (uint64_t i = 0; i < G.n_kv; i++)
        if (G.kv[i].key.n == n && !memcmp(G.kv[i].key.p, key, n))
            return &G.kv[i];
    return NULL;
}

static uint32_t need_u32(const char *key)
{
    uint64_t v;
    if (janas_gguf_uint(&G, key, &v) != 0)
        die("the file lacks", key);
    return (uint32_t)v;
}

static uint32_t u32_or(const char *key, uint32_t def)
{
    uint64_t v;
    return janas_gguf_uint(&G, key, &v) == 0 ? (uint32_t)v : def;
}

static float f32_or(const char *key, float def)
{
    const struct janas_gguf_kv *k = kv_find(key);
    float f = def;
    if (k && k->type == 6)
        memcpy(&f, k->val, 4);
    return f;
}

/* element i of an array of floats (type 9 of 6) */
static float need_f32_at(const char *key, uint64_t i)
{
    const struct janas_gguf_kv *k = kv_find(key);
    uint32_t et;
    uint64_t n;
    if (!k || k->type != 9)
        die("the file lacks", key);
    memcpy(&et, k->val, 4);
    memcpy(&n, k->val + 4, 8);
    if (et != 6 || i >= n)
        die("not an array of floats, or too short", key);
    float f;
    memcpy(&f, k->val + 12 + 4 * i, 4);
    return f;
}

static void need_str(const char *key, const char *alt, char *out, size_t len)
{
    struct janas_gguf_str s;
    if (janas_gguf_string(&G, key, &s) != 0 &&
        (!alt || janas_gguf_string(&G, alt, &s) != 0))
        die("the file lacks", key);
    size_t n = s.n < len - 1 ? s.n : len - 1;
    memcpy(out, s.p, n);
    out[n] = 0;
}

/* ---- the tensors ---- */

static const struct janas_gguf_tensor *need_tensor(const char *name)
{
    const struct janas_gguf_tensor *t = janas_gguf_tensor(&G, name);
    if (!t)
        die("tensor missing", name);
    return t;
}

static void *read_tensor(const struct janas_gguf_tensor *t, const char *name)
{
    uint8_t *p = malloc(t->bytes ? t->bytes : 1);
    if (!p)
        die("out of memory", name);
    uint64_t got = 0;
    while (got < t->bytes) {
        size_t want =
            t->bytes - got > (1u << 30) ? (1u << 30) : (size_t)(t->bytes - got);
        ssize_t k =
            pread(fd, p + got, want, (off_t)(G.data_start + t->offset + got));
        if (k <= 0)
            die("cannot read", name);
        got += (uint64_t)k;
    }
    return p;
}

static void put(const char *dst, uint32_t type, uint32_t n_dims,
                const uint64_t *dims, void *data, uint64_t bytes)
{
    if (janas_jw_tensor(&W, dst, type, n_dims, dims, data, bytes) != 0)
        die("out of memory, or a name too long", dst);
}

/* a vector of floats, as it is; 0 when need is 0 and there is none */
static int vec(const char *src, const char *dst, uint64_t n, int need)
{
    const struct janas_gguf_tensor *t = janas_gguf_tensor(&G, src);
    if (!t && !need)
        return 0;
    if (!t)
        die("tensor missing", src);
    if (t->type != GGML_F32 || t->bytes != 4 * n)
        die("not a float vector of the size the file says", src);
    uint64_t dims[1] = {n};
    put(dst, GGML_F32, 1, dims, read_tensor(t, src), 4 * n);
    return 1;
}

/* a float as bfloat16 when it is one */
static int bf_exact(float f, uint16_t *out)
{
    uint32_t u;
    memcpy(&u, &f, 4);
    *out = (uint16_t)(u >> 16);
    return !(u & 0xffff);
}

/* A matrix of rows outputs and cols inputs (the GGUF's dimensions, the
   inputs first, any more of them flattened into the inputs) written in
   bfloat16, a row an output. */
static void mat(const char *src, const char *dst, uint64_t rows, uint64_t cols)
{
    const struct janas_gguf_tensor *t = need_tensor(src);
    uint64_t n = 1;
    for (uint32_t d = 0; d < t->n_dims; d++)
        n *= t->dims[d];
    if (t->n_dims < 2 || t->dims[t->n_dims - 1] != rows || n != rows * cols)
        die("a matrix of another shape", src);
    uint8_t *raw = read_tensor(t, src);
    uint16_t *o = malloc(2 * n);
    if (!o)
        die("out of memory", src);
    if (t->type == GGML_BF16 && t->bytes == 2 * n) {
        memcpy(o, raw, 2 * n);
    } else if (t->type == GGML_F32 && t->bytes == 4 * n) {
        const float *w = (const float *)raw;
        for (uint64_t i = 0; i < n; i++)
            if (!bf_exact(w[i], &o[i]))
                die("a float matrix whose numbers are not bfloat16", src);
    } else {
        die("a matrix neither bfloat16 nor float", src);
    }
    free(raw);
    uint64_t dims[2] = {cols, rows};
    put(dst, GGML_BF16, 2, dims, o, 2 * n);
}

/* a float matrix kept as the GGUF has it (rows of `row` floats) */
static void table(const char *src, const char *dst, uint64_t row,
                  uint64_t count)
{
    const struct janas_gguf_tensor *t = need_tensor(src);
    if (t->type != GGML_F32 || t->n_dims != 2 || t->dims[0] != row ||
        t->dims[1] != count)
        die("not the float table the file says", src);
    uint64_t dims[2] = {row, count};
    put(dst, GGML_F32, 2, dims, read_tensor(t, src), 4 * row * count);
}

/* the blocks' tensors: v.blk.<n>.<part>.weight -> v.blk.<n>.<part> */
static void blocks(uint32_t n_block, uint32_t dim, uint32_t ff, int gate,
                   int biases)
{
    static const char *const M[] = {"attn_q", "attn_k",   "attn_v",  "attn_out",
                                    "ffn_up", "ffn_down", "ffn_gate"};
    char s[96], d[64];
    for (uint32_t l = 0; l < n_block; l++) {
        for (int i = 0; i < 7; i++) {
            if (i == 6 && !gate)
                continue;
            uint64_t rows = i == 4 || i == 6 ? ff : dim;
            uint64_t cols = i == 5 ? ff : dim;
            snprintf(s, sizeof s, "v.blk.%u.%s.weight", l, M[i]);
            snprintf(d, sizeof d, "v.blk.%u.%s", l, M[i]);
            mat(s, d, rows, cols);
            snprintf(s, sizeof s, "v.blk.%u.%s.bias", l, M[i]);
            snprintf(d, sizeof d, "v.blk.%u.%s.bias", l, M[i]);
            if (i < 6)
                vec(s, d, rows, biases);
        }
        for (int k = 1; k <= 2; k++) {
            snprintf(s, sizeof s, "v.blk.%u.ln%d.weight", l, k);
            vec(s, s, dim, 1);
            snprintf(s, sizeof s, "v.blk.%u.ln%d.bias", l, k);
            vec(s, s, dim, biases);
        }
    }
}

/* ---- the metadata both kinds share ---- */

struct sizes {
    uint32_t n_block, dim, ff, heads, patch, merge, proj;
};

static struct sizes common_meta(const char *arch)
{
    struct sizes z = {
        .n_block = need_u32("clip.vision.block_count"),
        .dim = need_u32("clip.vision.embedding_length"),
        .ff = need_u32("clip.vision.feed_forward_length"),
        .heads = need_u32("clip.vision.attention.head_count"),
        .patch = need_u32("clip.vision.patch_size"),
        .merge = u32_or("clip.vision.spatial_merge_size", 1),
        .proj = need_u32("clip.vision.projection_dim"),
    };
    if (!z.n_block || z.n_block > 64 || !z.dim || !z.heads || z.dim % z.heads ||
        !z.patch || !z.merge || !z.proj || !z.ff)
        die("the encoder's sizes are out of range", NULL);
    janas_jw_str(&W, "general.architecture", arch);
    janas_jw_u32(&W, "vision.block_count", z.n_block);
    janas_jw_u32(&W, "vision.embedding_length", z.dim);
    janas_jw_u32(&W, "vision.feed_forward_length", z.ff);
    janas_jw_u32(&W, "vision.attention.head_count", z.heads);
    janas_jw_f32(&W, "vision.attention.layer_norm_epsilon",
                 f32_or("clip.vision.attention.layer_norm_epsilon", 1e-6f));
    janas_jw_u32(&W, "vision.patch_size", z.patch);
    janas_jw_u32(&W, "vision.spatial_merge_size", z.merge);
    janas_jw_u32(&W, "vision.projection_dim", z.proj);
    for (int i = 0; i < 3; i++) {
        char k[40];
        snprintf(k, sizeof k, "vision.image_mean.%d", i);
        janas_jw_f32(&W, k, need_f32_at("clip.vision.image_mean", (uint64_t)i));
        snprintf(k, sizeof k, "vision.image_std.%d", i);
        janas_jw_f32(&W, k, need_f32_at("clip.vision.image_std", (uint64_t)i));
    }
    return z;
}

/* Muse-Glimmer 1.5: LayerNorms and biases, learned positions on a square
   grid, two patch embeddings (the two frames of a temporal patch), three
   projection matrices without bias. What the GGUF does not say is what
   llama.cpp's reader sets for the projector (tools/mtmd/mtmd-model.cpp):
   the rotary base, a global block every fourth, the video's pooling and
   bounds, the tokens' bounds. */
static void glimmer(char *what, size_t what_len, uint32_t *width)
{
    struct sizes z = common_meta("muse_glimmer_vision");
    uint64_t pd = 3ull * z.patch * z.patch;
    const struct janas_gguf_tensor *pos = need_tensor("v.position_embd.weight");
    uint32_t npos = pos->n_dims == 2 ? (uint32_t)pos->dims[1] : 0;
    mat("v.patch_embd.weight", "v.patch_embd.0", z.dim, pd);
    mat("v.patch_embd.weight.1", "v.patch_embd.1", z.dim, pd);
    table("v.position_embd.weight", "v.pos_embd", z.dim, npos);
    vec("v.pre_ln.weight", "v.pre_ln.weight", z.dim, 1);
    vec("v.pre_ln.bias", "v.pre_ln.bias", z.dim, 1);
    vec("v.post_ln.weight", "v.post_ln.weight", z.dim, 1);
    vec("v.post_ln.bias", "v.post_ln.bias", z.dim, 1);
    blocks(z.n_block, z.dim, z.ff, 0, 1);
    uint64_t md = (uint64_t)z.dim * z.merge * z.merge;
    const struct janas_gguf_tensor *m0 = need_tensor("mm.0.weight");
    uint64_t mid = m0->n_dims == 2 ? m0->dims[1] : 0;
    mat("mm.0.weight", "mm.0", mid, md);
    mat("mm.1.weight", "mm.1", mid, mid);
    mat("mm.2.weight", "mm.2", z.proj, mid);
    janas_jw_u32(&W, "vision.position_count", npos);
    janas_jw_u32(&W, "vision.projection_hidden", (uint32_t)mid);
    janas_jw_f32(&W, "vision.rope.freq_base", 10000.0f);
    janas_jw_u32(&W, "vision.global_every", 4);
    janas_jw_u32(&W, "vision.max_tokens", 4096);
    janas_jw_u32(&W, "vision.default_tokens", 1024);
    janas_jw_u32(&W, "vision.video.pool", 2);
    janas_jw_u32(&W, "vision.video.max_frame_tokens", 256);
    janas_jw_u32(&W, "vision.video.max_frames", 600);
    janas_jw_str(&W, "vision.token.image_text", "<|patch|>");
    janas_jw_str(&W, "vision.token.start_text", "<|image_start|>");
    janas_jw_str(&W, "vision.token.end_text", "<|image_end|>");
    janas_jw_str(&W, "vision.token.video_text", "<|video|>");
    janas_jw_str(&W, "vision.token.video_start_text", "<|vid_start|>");
    janas_jw_str(&W, "vision.token.video_end_text", "<|vid_end|>");
    janas_jw_str(&W, "vision.token.video_sep_text", "<|vid_frame_separator|>");
    *width = z.dim;
    snprintf(what, what_len,
             "%u blocks of %u, %u heads, patch %u, merge %u, %u positions "
             "-> %u",
             z.n_block, z.dim, z.heads, z.patch, z.merge, npos, z.proj);
}

/* Pixtral: RMS norms, no biases, a gated feed-forward, no learned
   positions; a patch merger and two projection matrices, and the row
   break's embedding. */
static void pixtral(char *what, size_t what_len, uint32_t *width)
{
    struct sizes z = common_meta("pixtral_vision");
    uint64_t pd = 3ull * z.patch * z.patch;
    mat("v.patch_embd.weight", "v.patch_embd", z.dim, pd);
    vec("v.pre_ln.weight", "v.pre_ln.weight", z.dim, 1);
    blocks(z.n_block, z.dim, z.ff, 1, 0);
    uint64_t md = (uint64_t)z.dim * z.merge * z.merge;
    int merger = janas_gguf_tensor(&G, "mm.patch_merger.weight") != NULL;
    if (merger) {
        mat("mm.patch_merger.weight", "mm.patch_merger", z.dim, md);
        vec("mm.input_norm.weight", "mm.input_norm.weight", z.dim, 1);
    } else if (z.merge != 1) {
        die("a merge size without a patch merger", NULL);
    }
    mat("mm.1.weight", "mm.1", z.proj, z.dim);
    vec("mm.1.bias", "mm.1.bias", z.proj, 0);
    mat("mm.2.weight", "mm.2", z.proj, z.proj);
    vec("mm.2.bias", "mm.2.bias", z.proj, 0);
    int brk = vec("v.token_embd.img_break", "v.img_break", z.proj, 0);
    janas_jw_f32(&W, "vision.rope.freq_base",
                 f32_or("clip.rope.freq_base", 10000.0f));
    janas_jw_u32(&W, "vision.longest_edge",
                 u32_or("clip.vision.preproc_image_size",
                        need_u32("clip.vision.image_size")));
    char algo[64] = "bicubic";
    struct janas_gguf_str s;
    if (janas_gguf_string(&G, "clip.vision.image_resize_algo", &s) == 0)
        need_str("clip.vision.image_resize_algo", NULL, algo, sizeof algo);
    janas_jw_str(&W, "vision.resize", algo);
    janas_jw_u32(&W, "vision.row_break", (uint32_t)brk);
    janas_jw_str(&W, "vision.token.image_text", "[IMG]");
    janas_jw_str(&W, "vision.token.break_text", "[IMG_BREAK]");
    janas_jw_str(&W, "vision.token.end_text", "[IMG_END]");
    *width = z.dim;
    snprintf(what, what_len,
             "%u blocks of %u, %u heads, patch %u, merge %u -> %u", z.n_block,
             z.dim, z.heads, z.patch, z.merge, z.proj);
}

/* A matrix of rows outputs and cols inputs in half precision, written
   transposed - an input's weights for every output together, as the
   engine's products read them (vision_kernels.c vk_matmul_f16) - under
   dst. The GGUF has it an output a row (its dimensions the inputs first),
   or, with `turned`, transposed already. */
static void mat16(const char *src, const char *dst, uint64_t rows,
                  uint64_t cols, int turned)
{
    const struct janas_gguf_tensor *t = need_tensor(src);
    if (t->type != GGML_F16 || t->n_dims != 2 || t->bytes != 2 * rows * cols ||
        t->dims[0] != (turned ? rows : cols) ||
        t->dims[1] != (turned ? cols : rows))
        die("not the half-precision matrix the file says", src);
    uint16_t *raw = read_tensor(t, src), *o = raw;
    if (!turned) {
        o = malloc(2 * rows * cols);
        if (!o)
            die("out of memory", src);
        for (uint64_t r = 0; r < rows; r++)
            for (uint64_t c = 0; c < cols; c++)
                o[c * rows + r] = raw[r * cols + c];
        free(raw);
    }
    uint64_t dims[2] = {rows, cols};
    put(dst, GGML_F16, 2, dims, o, 2 * rows * cols);
}

/* Gemma 3's encoder (SigLIP): learned positions, LayerNorms and linears
   with biases, a feed-forward of two matrices with a GELU between them;
   then an average over squares of patches, an RMS norm and one matrix to
   the language model's width. Its matrices stay in half precision, its
   patch matrix and positions in float. The GGUF names the feed-forward's
   two matrices the other way round (ffn_down is the first, from the
   encoder's width to the wider one): written here as fc1 and fc2. */
static void gemma3(char *what, size_t what_len, uint32_t *width)
{
    struct sizes z = common_meta("gemma3_vision");
    uint32_t side = need_u32("clip.vision.image_size");
    if (side % z.patch || side / z.patch > 256)
        die("a picture's side that is no whole number of patches", NULL);
    uint32_t grid = side / z.patch,
             pool = u32_or("clip.vision.projector.scale_factor", 4);
    if (!pool || grid % pool)
        die("a grid of patches the pooling does not divide", NULL);
    uint64_t pd = 3ull * z.patch * z.patch;
    const struct janas_gguf_tensor *pe = need_tensor("v.patch_embd.weight");
    if (pe->type != GGML_F32 || pe->bytes != 4 * pd * z.dim)
        die("not the float patch matrix the file says", "v.patch_embd.weight");
    uint64_t pdims[2] = {pd, z.dim};
    put("v.patch_embd", GGML_F32, 2, pdims,
        read_tensor(pe, "v.patch_embd.weight"), 4 * pd * z.dim);
    vec("v.patch_embd.bias", "v.patch_embd.bias", z.dim, 1);
    table("v.position_embd.weight", "v.position_embd", z.dim,
          (uint64_t)grid * grid);
    char s[96], d[64];
    static const char *const A[] = {"attn_q", "attn_k", "attn_v", "attn_out"};
    for (uint32_t l = 0; l < z.n_block; l++) {
        for (int i = 0; i < 4; i++) {
            snprintf(s, sizeof s, "v.blk.%u.%s.weight", l, A[i]);
            snprintf(d, sizeof d, "v.blk.%u.%s", l, A[i]);
            mat16(s, d, z.dim, z.dim, 0);
            snprintf(s, sizeof s, "v.blk.%u.%s.bias", l, A[i]);
            vec(s, s, z.dim, 1);
        }
        /* the first of the two is the one whose inputs are the encoder's
           width */
        snprintf(s, sizeof s, "v.blk.%u.ffn_down.weight", l);
        const struct janas_gguf_tensor *fd_ = need_tensor(s);
        int swapped = fd_->n_dims == 2 && fd_->dims[0] == z.dim;
        const char *first = swapped ? "ffn_down" : "ffn_up",
                   *second = swapped ? "ffn_up" : "ffn_down";
        snprintf(s, sizeof s, "v.blk.%u.%s.weight", l, first);
        snprintf(d, sizeof d, "v.blk.%u.fc1", l);
        mat16(s, d, z.ff, z.dim, 0);
        snprintf(s, sizeof s, "v.blk.%u.%s.bias", l, first);
        snprintf(d, sizeof d, "v.blk.%u.fc1.bias", l);
        vec(s, d, z.ff, 1);
        snprintf(s, sizeof s, "v.blk.%u.%s.weight", l, second);
        snprintf(d, sizeof d, "v.blk.%u.fc2", l);
        mat16(s, d, z.dim, z.ff, 0);
        snprintf(s, sizeof s, "v.blk.%u.%s.bias", l, second);
        snprintf(d, sizeof d, "v.blk.%u.fc2.bias", l);
        vec(s, d, z.dim, 1);
        for (int k = 1; k <= 2; k++) {
            snprintf(s, sizeof s, "v.blk.%u.ln%d.weight", l, k);
            vec(s, s, z.dim, 1);
            snprintf(s, sizeof s, "v.blk.%u.ln%d.bias", l, k);
            vec(s, s, z.dim, 1);
        }
    }
    vec("v.post_ln.weight", "v.post_ln.weight", z.dim, 1);
    vec("v.post_ln.bias", "v.post_ln.bias", z.dim, 1);
    vec("mm.soft_emb_norm.weight", "mm.soft_emb_norm.weight", z.dim, 1);
    /* (the GGUF holds this one transposed already) */
    mat16("mm.input_projection.weight", "mm.input_projection", z.proj, z.dim,
          1);
    janas_jw_u32(&W, "vision.image_size", side);
    janas_jw_u32(&W, "vision.pool", pool);
    janas_jw_str(&W, "vision.resize", "bilinear_pillow");
    /* (the model's own soft token, 262144, is past the vocabulary of its
       files: the positions are held by the token the vocabulary has for
       what is no text) */
    janas_jw_str(&W, "vision.token.image_text", "[multimodal]");
    janas_jw_str(&W, "vision.token.start_text", "<start_of_image>");
    janas_jw_str(&W, "vision.token.end_text", "<end_of_image>");
    /* the model's template marks a picture's place with the start mark,
       and its processor writes a blank line before the picture's start
       and after its end (transformers' Gemma3Processor) */
    janas_jw_str(&W, "vision.token.place_text", "<start_of_image>");
    janas_jw_str(&W, "vision.frame_text", "\n\n");
    *width = z.dim;
    snprintf(what, what_len,
             "%u blocks of %u, %u heads, patch %u, %u x %u patches pooled by "
             "%u -> %u tokens of %u",
             z.n_block, z.dim, z.heads, z.patch, grid, grid, pool,
             grid / pool * (grid / pool), z.proj);
}

int main(int argc, char **argv)
{
    if (argc != 3) {
        fprintf(stderr, "usage: mmproj2jns <mmproj.gguf> <out.vision.jns>\n");
        return 2;
    }
    char err[300], kind[64], what[200];
    if (janas_gguf_open(argv[1], &G, err, sizeof err) != 0)
        die(err, NULL);
    fd = open(argv[1], O_RDONLY | O_CLOEXEC);
    if (fd < 0)
        die("cannot open", argv[1]);
    need_str("clip.vision.projector_type", "clip.projector_type", kind,
             sizeof kind);
    uint32_t width = 0;
    if (!strcmp(kind, "muse-glimmer-1.5"))
        glimmer(what, sizeof what, &width);
    else if (!strcmp(kind, "pixtral"))
        pixtral(what, sizeof what, &width);
    else if (!strcmp(kind, "gemma3"))
        gemma3(what, sizeof what, &width);
    else
        die("not a projector this converts (muse-glimmer-1.5, pixtral, "
            "gemma3)",
            kind);
    janas_jw_str(&W, "vision.projector_type", kind);
    const char *arch = !strcmp(kind, "pixtral")  ? "pixtral_vision"
                       : !strcmp(kind, "gemma3") ? "gemma3_vision"
                                                 : "muse_glimmer_vision";
    uint64_t file_bytes = 0;
    if (janas_jw_write(&W, argv[2], arch, width, &file_bytes, err,
                       sizeof err) != 0)
        die(err, NULL);
    printf("written %s: %d tensors, %.1f MB (%s)\n", argv[2], W.n,
           file_bytes / 1e6, what);
    janas_jw_free(&W);
    janas_gguf_free(&G);
    close(fd);
    return 0;
}
