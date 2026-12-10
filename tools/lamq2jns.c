/* SPDX-License-Identifier: GPL-3.0-or-later
   Copyright (C) 2026 Maurizio Cammalleri */
/*
 * lamq2jns - LookAtMyQuant's packs of Qwen4-35B-A3B (format qwen4-packed-1,
 * the 14.7 and 19.1 GB repositories of shinmegamiboson) into a JNS file,
 * every weight kept in its LookAtMyQuant format (src/llm/lamq.h).
 *
 * The names, shapes and types of the tensors are those of gguf2jns's file
 * of the original model (qwen4exp, llama.cpp's names), but for the
 * quantized matrices, which are blobs of type JANAS_LAMQ; the input
 * embedding and the output head are blobs of type JANAS_LAMQ_TABLE, the
 * n-gram table one of type JANAS_LAMQ_PLE, last in the resident region and
 * its rows at its end, read from the disk a row at a time. The pack's codes
 * are not unpacked: a row is moved, its codes followed by its scale, and
 * the sign vectors of int8 become bits.
 *
 * Conventions, checked on the weights against gguf2jns's file of
 * unsloth's GGUF of the same model:
 *   - every RMS norm's weight is the checkpoint's plus 1 (to the bit), but
 *     the gated norm of the linear attention (ssm_norm), as it is;
 *   - ssm_a = -exp(A_log); conv1d [channels, 1, 4] is (4, channels) as it is;
 *   - the indexer's index_qk_proj is its queries' rows then its key's;
 *   - the routers are LookAtMyQuant's own (refitted): close to the GGUF's,
 *     not equal;
 *   - llama.cpp puts the value heads of the linear attention in another
 *     order: the checkpoint's head 2k + r (r of the 2 heads of key head k)
 *     is its r * 16 + k. The rows of the value part of attn_qkv, of
 *     attn_gate, ssm_alpha, ssm_beta, ssm_a, ssm_dt and the value channels
 *     of ssm_conv1d are moved so. ssm_out's columns cannot be moved (its
 *     input is rotated with all of them): ssm_out keeps the checkpoint's
 *     order of its 4096 inputs, and the engine puts its input back in that
 *     order before the product (the value heads, tiled to grouped).
 *
 * Experts: one per (layer, expert), the gate and up of the expert fused
 * (1024 rows: gate, then up) as one JANAS_LAMQ blob, down after it on the
 * next 256-byte boundary, each expert of its own size in whole pages and
 * back to back (its formats differ from the others', so does its size):
 * the size in its checksum's high bits (janas_jns_expert_bytes); the layer
 * table gives the largest expert's geometry, m[1] empty.
 *
 * The pack is read where it is (mapped), a layer at a time.
 *
 * Usage: lamq2jns [--layers N] [--dry-run] <pack_dir> <meta.kv | model.jns>
 *                 <out.jns>
 *   meta.kv: GGUF's metadata section of the original model, as a JNS file
 *   keeps it, or a qwen4exp JNS file to take it from; general.name is given
 *   the pack's tier, every other key kept.
 *   --layers N: the first N layers only (n_layer N in the header, the
 *   metadata as it is) and the n-gram table's rows of its first buckets
 *   (the rest a hole of the file), to check a conversion quickly.
 *   Before writing, the file system must keep 25 GB free after it.
 */
#include <errno.h>
#include <math.h>
#include <stdarg.h>
#include <sys/statvfs.h>

#include "lamq2jns_src.h"
#include "lamq2jns_blob.h"
#include "llm/lamq.h"

#define ALIGN 4096
#define MATRIX_ALIGN 256
#define MIN_FREE ((uint64_t)25 << 30)
#define DEV_PLE_BYTES ((uint64_t)256 << 20)

static _Noreturn void die(const char *fmt, ...)
{
    va_list ap;
    fflush(stdout);
    fprintf(stderr, "lamq2jns: ");
    va_start(ap, fmt);
    vfprintf(stderr, fmt, ap);
    va_end(ap);
    fputc('\n', stderr);
    exit(1);
}

static void *xcalloc(size_t n, size_t sz)
{
    void *p = calloc(n ? n : 1, sz);
    if (!p)
        die("out of memory");
    return p;
}

static const char *pack;
static int out_fd = -1;
static int writing;

static void pwrite_all(const void *p, uint64_t n, uint64_t off)
{
    const uint8_t *b = p;
    while (n) {
        ssize_t w =
            pwrite(out_fd, b, n > (1u << 30) ? (1u << 30) : n, (off_t)off);
        if (w <= 0)
            die("write failed: %s", strerror(errno));
        b += w;
        off += (uint64_t)w;
        n -= (uint64_t)w;
    }
}

/* ---- the model, from config.json ---- */

static struct {
    uint32_t n_layer, hidden, n_head, n_kv, head_dim;
    uint32_t nk, nv, dk, dv, conv_k;
    uint32_t n_exp, k_used, ffi, shi;
    uint32_t hc, hc_rank;
    uint32_t idx_heads, idx_dim, idx_kv, idx_budget;
    uint32_t ple_layer, ple_dim, ngram, hpn, ple_kernel;
    uint32_t eos, vocab, fai;
    uint8_t full[JANAS_JNS_MAX_LAYERS];
    double eps, theta;
} C;

static uint32_t cfg_u32(const char *obj, const char *key)
{
    uint64_t v = js_uint(js_get(obj, key), key);
    if (v > UINT32_MAX)
        die("config.json: %s out of range", key);
    return (uint32_t)v;
}

static void config_load(void)
{
    char path[1200];
    snprintf(path, sizeof(path), "%s/manifest.json", pack);
    char *man = read_text(path), fmt[64];
    if (js_str(js_get(man, "format"), fmt, sizeof(fmt)) != 0 ||
        strcmp(fmt, "qwen4-packed-1"))
        die("%s: format %s, not qwen4-packed-1 (a -split pack is not read)",
            path, fmt);
    free(man);
    snprintf(path, sizeof(path), "%s/config.json", pack);
    char *cfg = read_text(path);
    const char *t = js_get(cfg, "text_config");
    if (!t)
        die("%s: no text_config", path);
    C.n_layer = cfg_u32(t, "num_hidden_layers");
    C.hidden = cfg_u32(t, "hidden_size");
    C.n_head = cfg_u32(t, "num_attention_heads");
    C.n_kv = cfg_u32(t, "num_key_value_heads");
    C.head_dim = cfg_u32(t, "head_dim");
    C.nk = cfg_u32(t, "linear_num_key_heads");
    C.nv = cfg_u32(t, "linear_num_value_heads");
    C.dk = cfg_u32(t, "linear_key_head_dim");
    C.dv = cfg_u32(t, "linear_value_head_dim");
    C.conv_k = cfg_u32(t, "linear_conv_kernel_dim");
    C.n_exp = cfg_u32(t, "num_experts");
    C.k_used = cfg_u32(t, "num_experts_per_tok");
    C.ffi = cfg_u32(t, "moe_intermediate_size");
    C.shi = cfg_u32(t, "shared_expert_intermediate_size");
    C.hc = cfg_u32(t, "hc_count");
    C.hc_rank = cfg_u32(t, "hc_lowrank");
    C.idx_heads = cfg_u32(t, "indexer_n_heads");
    C.idx_dim = cfg_u32(t, "indexer_head_dim");
    C.idx_kv = cfg_u32(t, "indexer_kv_heads");
    C.idx_budget = cfg_u32(t, "indexer_budget");
    C.ple_dim = cfg_u32(t, "ple_embed_dim");
    C.ngram = cfg_u32(t, "ngram_size");
    C.hpn = cfg_u32(t, "heads_per_ngram");
    C.ple_kernel = cfg_u32(t, "ple_conv_kernel_size");
    C.eos = cfg_u32(t, "eos_token_id");
    C.vocab = cfg_u32(t, "vocab_size");
    C.fai = cfg_u32(t, "full_attention_interval");
    if (js_num(js_get(t, "rms_norm_eps"), &C.eps) != 0)
        die("config.json: no rms_norm_eps");
    if (js_num(js_get(js_get(t, "rope_parameters"), "rope_theta"), &C.theta) !=
        0)
        die("config.json: no rope_parameters.rope_theta");
    const char *ple = js_get(t, "ple_layer_ids");
    if (!js_at(ple, 0) || js_at(ple, 1))
        die("config.json: not one n-gram layer");
    C.ple_layer = (uint32_t)js_uint(js_at(ple, 0), "ple_layer_ids") - 1;
    if (C.n_layer == 0 || C.n_layer > JANAS_JNS_MAX_LAYERS ||
        C.ple_layer >= C.n_layer || C.nv % C.nk || C.n_exp == 0 ||
        C.n_exp > JANAS_JNS_MAX_EXPERTS)
        die("config.json: unexpected sizes");
    const char *lt = js_get(t, "layer_types");
    for (uint32_t l = 0; l < C.n_layer; l++) {
        char s[32];
        if (js_str(js_at(lt, l), s, sizeof(s)) != 0)
            die("config.json: layer_types");
        if (!strcmp(s, "full_attention"))
            C.full[l] = 1;
        else if (strcmp(s, "linear_attention"))
            die("config.json: layer type %s", s);
    }
    free(cfg);
}

/* ---- the metadata, checked against the pack ---- */

static struct kv M;

static void same(const char *key, int64_t want)
{
    int64_t v = kv_int(&M, key);
    if (v != want)
        die("metadata %s is %lld, the pack's config.json says %lld", key,
            (long long)v, (long long)want);
}

static void metadata_check(const struct st_file *steer)
{
    char k[128];
    uint32_t t;
    char arch[32] = {0};
    const uint8_t *a = kv_find(&M, "general.architecture", &t);
    uint64_t al;
    if (!a || t != 8 || (memcpy(&al, a, 8), al >= sizeof(arch)))
        die("metadata general.architecture missing");
    memcpy(arch, a + 8, al);
    if (strcmp(arch, "qwen4exp"))
        die("metadata of a %s model, not qwen4exp", arch);
#define Q(key, v) (snprintf(k, sizeof(k), "qwen4exp.%s", key), same(k, v))
    Q("block_count", C.n_layer);
    Q("embedding_length", C.hidden);
    Q("attention.head_count", C.n_head);
    Q("attention.head_count_kv", C.n_kv);
    Q("attention.key_length", C.head_dim);
    Q("attention.value_length", C.head_dim);
    Q("expert_count", C.n_exp);
    Q("expert_used_count", C.k_used);
    Q("expert_feed_forward_length", C.ffi);
    Q("expert_shared_feed_forward_length", C.shi);
    Q("ssm.conv_kernel", C.conv_k);
    Q("ssm.state_size", C.dk);
    Q("ssm.group_count", C.nk);
    Q("ssm.time_step_rank", C.nv);
    Q("ssm.inner_size", (int64_t)C.nv * C.dv);
    Q("full_attention_interval", C.fai);
    Q("hyper_connection.count", C.hc);
    Q("hyper_connection.low_rank", C.hc_rank);
    Q("attention.indexer.head_count", C.idx_heads);
    Q("attention.indexer.key_length", C.idx_dim);
    Q("ple.ngram_size", C.ngram);
    Q("ple.heads_per_ngram", C.hpn);
    Q("ple.conv_kernel", C.ple_kernel);
    Q("ple.eos_token_id", C.eos);
#undef Q
    if (fabs(kv_float(&M, "qwen4exp.attention.layer_norm_rms_epsilon") -
             C.eps) > 1e-3 * C.eps ||
        fabs(kv_float(&M, "qwen4exp.rope.freq_base") - C.theta) >
            1e-6 * C.theta)
        die("metadata: rms_norm_eps or rope_theta not the pack's");
    uint64_t n;
    int found = 0;
    for (uint64_t i = 0; i < kv_array_len(&M, "qwen4exp.ple.layers"); i++)
        found |= kv_int_at(&M, "qwen4exp.ple.layers", i, &n) == C.ple_layer;
    if (!found || n != 1)
        die("metadata qwen4exp.ple.layers is not the pack's layer %u",
            C.ple_layer);
    for (uint32_t l = 0; l < C.n_layer; l++)
        if ((kv_int_at(&M, "qwen4exp.attention.recurrent_layers", l, &n) !=
             0) == C.full[l])
            die("metadata: layer %u's kind is not the pack's", l);
    if (kv_array_len(&M, "tokenizer.ggml.tokens") > C.vocab)
        die("metadata: more tokens than the pack's vocabulary");
    /* the n-gram hashes, the pack's own int64 */
    static const char *const ple_keys[3][2] = {
        {"layer_multipliers", "qwen4exp.ple.layer_multipliers"},
        {"ngram_heads_offsets", "qwen4exp.ple.head_offsets"},
        {"ngram_heads_vocab_sizes", "qwen4exp.ple.head_vocab_sizes"}};
    for (int i = 0; i < 3; i++) {
        char name[200];
        struct st_tensor s;
        snprintf(name, sizeof(name),
                 "model.language_model.layers.%u.ple.ple_embedding.%s",
                 C.ple_layer, ple_keys[i][0]);
        st_need(steer, name, "I64", 1, 0, 0, 0, &s);
        if (kv_array_len(&M, ple_keys[i][1]) != s.elems)
            die("metadata %s: not as long as the pack's %s", ple_keys[i][1],
                name);
        for (uint64_t j = 0; j < s.elems; j++)
            if (kv_int_at(&M, ple_keys[i][1], j, &n) != i64_at(s.p, j))
                die("metadata %s[%llu] is not the pack's", ple_keys[i][1],
                    (unsigned long long)j);
    }
}

/* The section with general.name given the pack's tier. */
static uint8_t *new_name;
static uint64_t new_name_len;
static uint8_t *meta_out;
static uint64_t meta_out_bytes;

static void copy_entry(const uint8_t *e, uint64_t bytes, void *arg)
{
    (void)arg;
    uint64_t kl;
    memcpy(&kl, e, 8);
    if (kl == 12 && !memcmp(e + 8, "general.name", 12)) {
        uint32_t t = 8;
        memcpy(meta_out + meta_out_bytes, e, 8 + kl);
        memcpy(meta_out + meta_out_bytes + 8 + kl, &t, 4);
        memcpy(meta_out + meta_out_bytes + 12 + kl, &new_name_len, 8);
        memcpy(meta_out + meta_out_bytes + 20 + kl, new_name, new_name_len);
        meta_out_bytes += 20 + kl + new_name_len;
        return;
    }
    memcpy(meta_out + meta_out_bytes, e, bytes);
    meta_out_bytes += bytes;
}

static void metadata_rename(void)
{
    char path[1200], tier[64], name[512] = "Qwen4-35B-A3B";
    snprintf(path, sizeof(path), "%s/manifest.json", pack);
    char *man = read_text(path);
    if (js_str(js_get(man, "tier"), tier, sizeof(tier)) != 0)
        die("%s: no tier", path);
    double gb;
    if (js_num(js_get(man, "ram_weights_gb"), &gb) != 0)
        gb = 0;
    free(man);
    uint32_t t;
    const uint8_t *p = kv_find(&M, "general.name", &t);
    uint64_t n;
    if (p && t == 8 && (memcpy(&n, p, 8), n < 400)) {
        memcpy(name, p + 8, n);
        name[n] = 0;
    }
    /* the repositories' names, by tier */
    size_t l = strlen(name);
    if (!strcmp(tier, "stage3_sweetspot"))
        snprintf(name + l, sizeof(name) - l, " LookAtMyQuant 14.7GB");
    else if (!strcmp(tier, "stage2_nearlossless"))
        snprintf(name + l, sizeof(name) - l, " LookAtMyQuant 19.1GB");
    else
        snprintf(name + l, sizeof(name) - l, " LookAtMyQuant %s %.1fGB", tier,
                 gb);
    new_name = (uint8_t *)strdup(name);
    new_name_len = strlen(name);
    int has = p != NULL;
    meta_out = xcalloc(M.bytes + new_name_len + 64, 1);
    uint64_t count = M.count + !has;
    memcpy(meta_out, &count, 8);
    meta_out_bytes = 8;
    kv_walk(&M, copy_entry, NULL);
    if (!has) {
        uint64_t kl = 12;
        memcpy(meta_out + meta_out_bytes, &kl, 8);
        memcpy(meta_out + meta_out_bytes + 8, "general.name", 12);
        meta_out_bytes += 20;
        copy_entry(meta_out + meta_out_bytes - 20, 0, NULL);
        meta_out_bytes -= 20;
    }
    printf("general.name: %s\n", name);
}

/* ---- the resident tensors: planned, then written in the same order ---- */

struct out_tensor {
    struct janas_jns_tensor d;
};

static struct out_tensor *outs;
static size_t n_out, cap_out, cur_out;
static uint64_t res_pos; /* planning: the next offset from the region */
static uint64_t written; /* bytes written (not holes) */

/* The tensor's offset in the file, while writing; planning, it is
   recorded with its bytes. */
static uint64_t add_tensor(const char *name, uint32_t type, uint32_t nd,
                           uint64_t d0, uint64_t d1, uint64_t bytes)
{
    if (writing) {
        const struct janas_jns_tensor *d = &outs[cur_out++].d;
        if (cur_out > n_out || strcmp(d->name, name) || d->bytes != bytes)
            die("%s: not as planned", name);
        written += bytes;
        return d->offset;
    }
    if (strlen(name) >= sizeof(outs[0].d.name))
        die("tensor name too long: %s", name);
    if (n_out == cap_out) {
        cap_out = cap_out ? 2 * cap_out : 1024;
        outs = realloc(outs, cap_out * sizeof(*outs));
        if (!outs)
            die("out of memory");
    }
    struct janas_jns_tensor *d = &outs[n_out++].d;
    memset(d, 0, sizeof(*d));
    snprintf(d->name, sizeof(d->name), "%s", name);
    d->type = type;
    d->n_dims = nd;
    d->dims[0] = d0;
    d->dims[1] = nd > 1 ? d1 : 1;
    d->dims[2] = d->dims[3] = 1;
    d->offset = res_pos; /* from the region, made absolute later */
    d->bytes = bytes;
    res_pos = align_up(res_pos + bytes, ALIGN);
    return 0;
}

/* The value heads of the linear attention: row group t of llama.cpp's order
   is the checkpoint's group src (see the top). */
static uint32_t vhead_src(uint32_t t)
{
    uint32_t per = C.nv / C.nk;
    return (t % C.nk) * per + t / C.nk;
}

/* perm[] of rows of groups of g rows from row first on, by value head. */
static uint32_t *vhead_perm(uint32_t rows, uint32_t first, uint32_t g)
{
    uint32_t *p = xcalloc(rows, sizeof(*p));
    if (first + C.nv * g != rows)
        die("the value heads do not fill the rows");
    for (uint32_t i = 0; i < rows; i++)
        p[i] = i < first
                   ? i
                   : first + vhead_src((i - first) / g) * g + (i - first) % g;
    return p;
}

/* ---- a layer of the pack ---- */

struct layer_src {
    uint32_t l;
    struct st_file st;
    char *meta;
    const char *linears;
};

static void layer_open(struct layer_src *L, uint32_t l)
{
    char path[1200];
    L->l = l;
    snprintf(path, sizeof(path), "%s/layer_%02u_packed.safetensors", pack, l);
    st_open(&L->st, path);
    snprintf(path, sizeof(path), "%s/layer_%02u_meta.json", pack, l);
    L->meta = read_text(path);
    L->linears = js_get(L->meta, "linears");
    if (!L->linears)
        die("%s: no linears", path);
}

static void layer_close(struct layer_src *L)
{
    st_close(&L->st);
    free(L->meta);
    L->meta = NULL;
}

/* A dense projection lin.<sub> of the layer, m x n, as a blob named name. */
static void emit_lin(struct layer_src *L, const char *sub, const char *name,
                     uint32_t m, uint32_t n, const uint32_t *perm)
{
    const char *lm = js_get(L->linears, sub);
    char f[16], key[256];
    if (js_str(js_get(lm, "fmt"), f, sizeof(f)) != 0)
        die("layer %u: no linear %s in its meta", L->l, sub);
    const char *sh = js_get(lm, "shape");
    if (js_uint(js_at(sh, 0), sub) != m || js_uint(js_at(sh, 1), sub) != n)
        die("layer %u: %s is not %u x %u", L->l, sub, m, n);
    const char *orot = js_get(lm, "out_rot");
    int out_rot = orot && !strncmp(orot, "true", 4);
    struct msrc s = {.fmt = fmt_of(f), .m = m, .n = n, .perm = perm};
    struct st_tensor t;
    uint64_t cb = code_bytes(s.fmt, n);
    if (out_rot && perm)
        die("layer %u: %s: rows of an out-rotated matrix cannot be moved", L->l,
            sub);
    if (s.fmt == LAMQ_BF16) {
        snprintf(key, sizeof(key), "lin.%s.dense", sub);
        st_need(&L->st, key, "BF16", 2, m, n, 0, &t);
        s.codes = t.p;
    } else {
        snprintf(key, sizeof(key), "lin.%s.codes", sub);
        if (st_find(&L->st, key, &t) != 0 || t.bytes != (uint64_t)m * cb ||
            t.shape[0] != m)
            die("layer %u: %s: not %u rows of %s", L->l, key, m, f);
        s.codes = t.p;
    }
    if (s.fmt == LAMQ_NVFP4R) {
        snprintf(key, sizeof(key), "lin.%s.block_scales", sub);
        st_need(&L->st, key, "U8", 2, m, n / 16, 0, &t);
        s.scales = t.p;
        snprintf(key, sizeof(key), "lin.%s.outer", sub);
        st_need(&L->st, key, "F32", 1, 1, 0, 0, &t);
        memcpy(&s.outer, t.p, 4);
        snprintf(key, sizeof(key), "lin.%s.s_blk", sub);
        st_need(&L->st, key, "I8", 1, 16, 0, 0, &t);
        s.s_blk = t.p;
    } else if (s.fmt != LAMQ_BF16) {
        snprintf(key, sizeof(key), "lin.%s.scales", sub);
        st_need(&L->st, key, "F16", 1, m, 0, 0, &t);
        s.scales = t.p;
        snprintf(key, sizeof(key), "lin.%s.s_in", sub);
        st_need(&L->st, key, "I8", 1, n, 0, 0, &t);
        s.s_in_i8 = t.p;
        if (out_rot) {
            snprintf(key, sizeof(key), "lin.%s.s_out", sub);
            st_need(&L->st, key, "I8", 1, m, 0, 0, &t);
            s.s_out_i8 = t.p;
        }
    }
    struct janas_lamq_hdr h;
    uint64_t bytes = blob_plan(&s, &h);
    uint64_t off = add_tensor(name, JANAS_LAMQ, 2, n, m, bytes);
    if (!writing)
        return;
    uint8_t *b = xcalloc(bytes, 1);
    blob_build(&s, b, name);
    pwrite_all(b, bytes, off);
    free(b);
}

enum xform { X_NONE, X_PLUS1, X_NEGEXP };

/* A tensor of steering.safetensors (bf16): rows [row0, row0 + rows) of d0
   values, as F32 (type 0) or BF16 (30), transformed, its rows moved by
   perm. 1-D when d1 is 0. */
static struct st_file steer;

static void emit_steer(const char *name, const char *hf, uint32_t type,
                       enum xform x, uint64_t d0, uint64_t d1, uint64_t row0,
                       const uint32_t *perm)
{
    char full[256];
    struct st_tensor t;
    snprintf(full, sizeof(full), "model.language_model.%s", hf);
    st_need(&steer, full, "BF16", -1, 0, 0, 0, &t);
    uint64_t rows = d1 ? d1 : 1, n = d0 * rows;
    /* the indexer's matrix is written as two: all of it read twice */
    uint64_t src_n = strstr(hf, "index_qk_proj")
                         ? (uint64_t)(C.idx_heads + C.idx_kv) * C.idx_dim * d0
                         : n;
    if (t.elems != src_n || (row0 + rows) * d0 > src_n ||
        (t.nd > 1 && t.shape[t.nd - 1] != d0 && t.shape[t.nd - 1] * d0 != n))
        die("%s: %llu values, not %llu", full, (unsigned long long)t.elems,
            (unsigned long long)src_n);
    uint64_t es = type == 0 ? 4 : 2, bytes = n * es;
    /* rows of one value (a value a head, moved as rows): a vector */
    uint64_t off = d0 == 1 && d1
                       ? add_tensor(name, type, 1, d1, 0, bytes)
                       : add_tensor(name, type, d1 ? 2 : 1, d0, d1, bytes);
    if (!writing)
        return;
    uint8_t *b = xcalloc(bytes, 1);
    for (uint64_t r = 0; r < rows; r++) {
        uint64_t src = row0 + (perm ? perm[r] : r);
        for (uint64_t j = 0; j < d0; j++) {
            uint64_t i = src * d0 + j;
            if (type == 30 && x == X_NONE) {
                memcpy(b + (r * d0 + j) * 2, t.p + 2 * i, 2);
                continue;
            }
            float v = bf16_to_f32(t.p, i);
            if (x == X_PLUS1)
                v += 1.0f;
            else if (x == X_NEGEXP)
                v = -expf(v);
            if (type != 0)
                die("%s: a transformed tensor kept bf16", name);
            memcpy(b + (r * d0 + j) * 4, &v, 4);
        }
    }
    pwrite_all(b, bytes, off);
    free(b);
}

/* The resident tensors of layer l. */
static void emit_layer(struct layer_src *L)
{
    uint32_t l = L->l, h = C.hidden, hd = C.hc * C.hidden;
    char n[96], hf[160];
    static const char *const part[2][2] = {{"attn", "attn_hyper_connection"},
                                           {"ffn", "mlp_hyper_connection"}};
    for (int p = 0; p < 2; p++) {
        snprintf(n, sizeof(n), "blk.%u.hc_%s_norm.weight", l, part[p][0]);
        snprintf(hf, sizeof(hf), "layers.%u.%s.hc_norm.weight", l, part[p][1]);
        emit_steer(n, hf, 0, X_PLUS1, hd, 0, 0, NULL);
        snprintf(n, sizeof(n), "blk.%u.hc_%s_inject.weight", l, part[p][0]);
        snprintf(hf, sizeof(hf), "layers.%u.%s.block_inject_weight.weight", l,
                 part[p][1]);
        emit_steer(n, hf, 30, X_NONE, hd, C.hc, 0, NULL);
        char sub[128];
        snprintf(n, sizeof(n), "blk.%u.hc_%s_down.weight", l, part[p][0]);
        snprintf(sub, sizeof(sub), "%s.input_mix_weight_down", part[p][1]);
        emit_lin(L, sub, n, C.hc_rank, hd, NULL);
        snprintf(n, sizeof(n), "blk.%u.hc_%s_up.weight", l, part[p][0]);
        snprintf(sub, sizeof(sub), "%s.input_mix_weight_up", part[p][1]);
        emit_lin(L, sub, n, hd, C.hc_rank, NULL);
    }
#define BLK(s) (snprintf(n, sizeof(n), "blk.%u." s, l), n)
#define HF(s) (snprintf(hf, sizeof(hf), "layers.%u." s, l), hf)
    if (!C.full[l]) {
        uint32_t qk = 2 * C.nk * C.dk, vd = C.nv * C.dv;
        uint32_t *pqkv = vhead_perm(qk + vd, qk, C.dv);
        uint32_t *pz = vhead_perm(vd, 0, C.dv);
        uint32_t *ph = vhead_perm(C.nv, 0, 1);
        emit_lin(L, "linear_attn.in_proj_qkv", BLK("attn_qkv.weight"), qk + vd,
                 h, pqkv);
        emit_lin(L, "linear_attn.in_proj_z", BLK("attn_gate.weight"), vd, h,
                 pz);
        /* the checkpoint's order of its inputs (see the top) */
        emit_lin(L, "linear_attn.out_proj", BLK("ssm_out.weight"), h, vd, NULL);
        emit_steer(BLK("ssm_alpha.weight"), HF("linear_attn.in_proj_a.weight"),
                   30, X_NONE, h, C.nv, 0, ph);
        emit_steer(BLK("ssm_beta.weight"), HF("linear_attn.in_proj_b.weight"),
                   30, X_NONE, h, C.nv, 0, ph);
        emit_steer(BLK("ssm_conv1d.weight"), HF("linear_attn.conv1d.weight"), 0,
                   X_NONE, C.conv_k, qk + vd, 0, pqkv);
        /* vectors of one value a head: rows of 1, moved, then 1-D */
        emit_steer(BLK("ssm_a"), HF("linear_attn.A_log"), 0, X_NEGEXP, 1, C.nv,
                   0, ph);
        emit_steer(BLK("ssm_dt.bias"), HF("linear_attn.dt_bias"), 0, X_NONE, 1,
                   C.nv, 0, ph);
        emit_steer(BLK("ssm_norm.weight"), HF("linear_attn.norm.weight"), 0,
                   X_NONE, C.dv, 0, 0, NULL);
        free(pqkv);
        free(pz);
        free(ph);
    } else {
        uint32_t q = C.n_head * C.head_dim * 2, kv = C.n_kv * C.head_dim;
        emit_lin(L, "self_attn.q_proj", BLK("attn_q.weight"), q, h, NULL);
        emit_lin(L, "self_attn.k_proj", BLK("attn_k.weight"), kv, h, NULL);
        emit_lin(L, "self_attn.v_proj", BLK("attn_v.weight"), kv, h, NULL);
        emit_lin(L, "self_attn.o_proj", BLK("attn_output.weight"), h, q / 2,
                 NULL);
        emit_steer(BLK("attn_q_norm.weight"), HF("self_attn.q_norm.weight"), 0,
                   X_PLUS1, C.head_dim, 0, 0, NULL);
        emit_steer(BLK("attn_k_norm.weight"), HF("self_attn.k_norm.weight"), 0,
                   X_PLUS1, C.head_dim, 0, 0, NULL);
        /* the indexer's queries, then its key, in one matrix */
        uint32_t iq = C.idx_heads * C.idx_dim, ik = C.idx_kv * C.idx_dim;
        emit_steer(BLK("indexer.q_proj.weight"),
                   HF("self_attn.indexer.index_qk_proj.weight"), 30, X_NONE, h,
                   iq, 0, NULL);
        emit_steer(BLK("indexer.k_proj.weight"),
                   HF("self_attn.indexer.index_qk_proj.weight"), 30, X_NONE, h,
                   ik, iq, NULL);
        emit_steer(BLK("indexer.q_norm.weight"),
                   HF("self_attn.indexer.q_layernorm.weight"), 0, X_PLUS1,
                   C.idx_dim, 0, 0, NULL);
        emit_steer(BLK("indexer.k_norm.weight"),
                   HF("self_attn.indexer.k_layernorm.weight"), 0, X_PLUS1,
                   C.idx_dim, 0, 0, NULL);
    }
    emit_steer(BLK("ffn_gate_inp.weight"), HF("mlp.gate.weight"), 0, X_NONE, h,
               C.n_exp, 0, NULL);
    emit_steer(BLK("ffn_gate_inp_shexp.weight"),
               HF("mlp.shared_expert_gate.weight"), 0, X_NONE, h, 0, 0, NULL);
    emit_lin(L, "mlp.shared_expert.gate_proj", BLK("ffn_gate_shexp.weight"),
             C.shi, h, NULL);
    emit_lin(L, "mlp.shared_expert.up_proj", BLK("ffn_up_shexp.weight"), C.shi,
             h, NULL);
    emit_lin(L, "mlp.shared_expert.down_proj", BLK("ffn_down_shexp.weight"), h,
             C.shi, NULL);
    if (l == C.ple_layer) {
        emit_lin(L, "ple.key_proj", BLK("ple_key.weight"), hd, C.ple_dim, NULL);
        emit_lin(L, "ple.value_proj", BLK("ple_value.weight"), h, C.ple_dim,
                 NULL);
        emit_steer(BLK("ple_norm_key.weight"), HF("ple.norm_key.weight"), 0,
                   X_PLUS1, hd, 0, 0, NULL);
        emit_steer(BLK("ple_norm_query.weight"), HF("ple.norm_query.weight"), 0,
                   X_PLUS1, hd, 0, 0, NULL);
        emit_steer(BLK("ple_norm_conv.weight"), HF("ple.norm_conv.weight"), 0,
                   X_PLUS1, hd, 0, 0, NULL);
        emit_steer(BLK("ple_conv1d.weight"), HF("ple.conv1d.weight"), 30,
                   X_NONE, C.ple_kernel, hd, 0, NULL);
    }
#undef BLK
#undef HF
}

/* ---- the routed experts ---- */

struct expert_layer {
    struct janas_jns_layer t;
};

static struct expert_layer *xl;

/* Expert e's gate-up (side 0) or down (side 1) of layer L. */
static void expert_src(struct layer_src *L, int side, uint32_t e,
                       struct msrc *s)
{
    const char *sd = side ? "dn" : "gu";
    char key[128];
    struct st_tensor fm, sl, t;
    snprintf(key, sizeof(key), "exp.%s.fmt", sd);
    st_need(&L->st, key, "U8", 1, C.n_exp, 0, 0, &fm);
    snprintf(key, sizeof(key), "exp.%s.slot", sd);
    st_need(&L->st, key, "I32", 1, C.n_exp, 0, 0, &sl);
    const char *f = fmt_by_id(fm.p[e]);
    int32_t p = i32_at(sl.p, e);
    snprintf(key, sizeof(key), "exp.%s.%s.eids", sd, f);
    st_need(&L->st, key, "I32", 1, 0, 0, 0, &t);
    uint64_t count = t.elems;
    if (p < 0 || (uint64_t)p >= count || i32_at(t.p, (uint64_t)p) != (int32_t)e)
        die("layer %u: expert %u's %s slot is not its", L->l, e, sd);
    memset(s, 0, sizeof(*s));
    s->fmt = fmt_of(f);
    s->m = side ? C.hidden : 2 * C.ffi;
    s->n = side ? C.ffi : C.hidden;
    uint64_t cb = code_bytes(s->fmt, s->n);
    snprintf(key, sizeof(key), "exp.%s.%s.codes", sd, f);
    if (st_find(&L->st, key, &t) != 0 || t.shape[0] != count ||
        t.bytes != count * s->m * cb)
        die("layer %u: %s: not %llu experts of %u rows", L->l, key,
            (unsigned long long)count, s->m);
    s->codes = t.p + (uint64_t)p * s->m * cb;
    if (s->fmt == LAMQ_NVFP4R) {
        snprintf(key, sizeof(key), "exp.%s.%s.block_scales", sd, f);
        st_need(&L->st, key, "U8", 3, count, s->m, s->n / 16, &t);
        s->scales = t.p + (uint64_t)p * s->m * (s->n / 16);
        snprintf(key, sizeof(key), "exp.%s.%s.outer", sd, f);
        st_need(&L->st, key, "F32", 1, count, 0, 0, &t);
        memcpy(&s->outer, t.p + 4 * (uint64_t)p, 4);
        snprintf(key, sizeof(key), "exp.%s.%s.s_blk", sd, f);
        st_need(&L->st, key, "I8", 2, count, 16, 0, &t);
        s->s_blk = t.p + 16 * (uint64_t)p;
        return;
    }
    snprintf(key, sizeof(key), "exp.%s.%s.scales", sd, f);
    st_need(&L->st, key, "F16", 2, count, s->m, 0, &t);
    s->scales = t.p + (uint64_t)p * s->m * 2;
    if (side == 0) {
        st_need(&L->st, "exp.gu.s_in", "I8", 1, s->n, 0, 0, &t);
        s->s_in_i8 = t.p;
    } else {
        snprintf(key, sizeof(key), "exp.dn.%s.s_in_bits", f);
        st_need(&L->st, key, "U8", 2, count, s->n / 8, 0, &t);
        s->s_in_bits = t.p + (uint64_t)p * (s->n / 8);
    }
    snprintf(key, sizeof(key), "exp.%s.%s.s_out_bits", sd, f);
    if (st_find(&L->st, key, &t) == 0) {
        if (strcmp(t.dtype, "U8") || t.nd != 2 || t.shape[0] != count ||
            t.shape[1] != s->m / 8)
            die("layer %u: %s: unexpected", L->l, key);
        s->s_out_bits = t.p + (uint64_t)p * (s->m / 8);
    }
}

/* each expert's own bytes (its gate-up blob, its down blob on the next
   256-byte boundary, the whole in pages) and its down blob's offset */
static uint64_t *own_bytes, *own_dn;

/* The layer's slot geometry: the largest expert's, for the layer table;
   each expert its own size (janas_jns_expert_bytes) */
static void expert_plan(struct layer_src *L)
{
    uint64_t gu = 0, dn = 0;
    struct janas_lamq_hdr h;
    for (uint32_t e = 0; e < C.n_exp; e++) {
        struct msrc s;
        expert_src(L, 0, e, &s);
        uint64_t b = blob_plan(&s, &h), at = (size_t)L->l * C.n_exp + e;
        gu = b > gu ? b : gu;
        own_dn[at] = align_up(b, MATRIX_ALIGN);
        expert_src(L, 1, e, &s);
        uint64_t d = blob_plan(&s, &h);
        dn = d > dn ? d : dn;
        own_bytes[at] = align_up(own_dn[at] + d, ALIGN);
    }
    struct janas_jns_layer *t = &xl[L->l].t;
    memset(t, 0, sizeof(*t));
    uint64_t dn_off = align_up(gu, MATRIX_ALIGN);
    t->slot_bytes = align_up(dn_off + dn, ALIGN);
    for (int i = 0; i < 3; i++)
        t->level_bytes[i] = t->slot_bytes;
    t->m[JANAS_JNS_GATE] = (struct janas_jns_matrix){.type = JANAS_LAMQ,
                                                     .rows = 2 * C.ffi,
                                                     .cols = C.hidden,
                                                     .offset = 0,
                                                     .bytes = gu};
    t->m[JANAS_JNS_DOWN] = (struct janas_jns_matrix){.type = JANAS_LAMQ,
                                                     .rows = C.hidden,
                                                     .cols = C.ffi,
                                                     .offset = dn_off,
                                                     .bytes = dn};
}

static uint64_t experts_offset;
static uint64_t *slot_off, *sums;

static void expert_write(struct layer_src *L)
{
    const struct janas_jns_layer *t = &xl[L->l].t;
    uint8_t *slot = xcalloc(t->slot_bytes, 1);
    for (uint32_t e = 0; e < C.n_exp; e++) {
        struct msrc s;
        char what[64];
        size_t at = (size_t)L->l * C.n_exp + e;
        uint64_t n = own_bytes[at];
        memset(slot, 0, n);
        snprintf(what, sizeof(what), "layer %u expert %u", L->l, e);
        expert_src(L, 0, e, &s);
        blob_build(&s, slot, what);
        expert_src(L, 1, e, &s);
        blob_build(&s, slot + own_dn[at], what);
        /* its pages in the high bits, the CRC of its bytes in the low */
        sums[at] = (n / ALIGN) << 32 | janas_crc32(0, slot, n);
        pwrite_all(slot, n, slot_off[at]);
        written += n;
    }
    free(slot);
}

/* ---- the embedding and the head ---- */

static void emit_table(const char *file, const char *name)
{
    char path[1200];
    snprintf(path, sizeof(path), "%s/%s_meta.json", pack, file);
    char *meta = read_text(path);
    const char *bk = js_get(meta, "buckets");
    const char *shape = js_get(meta, "shape");
    uint32_t n_rows = (uint32_t)js_uint(js_at(shape, 0), "shape");
    uint32_t width = (uint32_t)js_uint(js_at(shape, 1), "shape");
    if (n_rows != C.vocab || width != C.hidden)
        die("%s: not %u x %u", path, C.vocab, C.hidden);
    snprintf(path, sizeof(path), "%s/%s_packed.safetensors", pack, file);
    struct st_file st;
    st_open(&st, path);
    struct janas_lamq_table tb = {
        .magic = LAMQ_MAGIC, .n_rows = n_rows, .width = width};
    struct msrc src[LAMQ_TABLE_MAX];
    const uint8_t *rows[LAMQ_TABLE_MAX];
    uint8_t *bucket = xcalloc(n_rows, 1);
    int32_t *local = xcalloc(n_rows, sizeof(*local));
    memset(bucket, 0xff, n_rows);
    uint64_t total_rows = 0;
    for (const char *b; (b = js_at(bk, tb.n_buckets));) {
        uint32_t k = tb.n_buckets++;
        char f[16], key[64];
        if (k >= LAMQ_TABLE_MAX)
            die("%s: more than %d buckets", path, LAMQ_TABLE_MAX);
        if (js_uint(js_get(b, "bucket"), "bucket") != k ||
            js_str(js_get(b, "fmt"), f, sizeof(f)) != 0)
            die("%s: bucket %u", path, k);
        uint32_t r = (uint32_t)js_uint(js_get(b, "rows"), "rows");
        struct st_tensor t;
        struct msrc *s = &src[k];
        memset(s, 0, sizeof(*s));
        s->fmt = fmt_of(f);
        s->m = r;
        s->n = width;
        if (s->fmt == LAMQ_NVFP4R)
            die("%s: an nvfp4r bucket", path);
        snprintf(key, sizeof(key), "b%u.rows", k);
        st_need(&st, key, "I32", 1, r, 0, 0, &t);
        rows[k] = t.p;
        for (uint32_t i = 0; i < r; i++) {
            int32_t v = i32_at(t.p, i);
            if (v < 0 || (uint32_t)v >= n_rows || bucket[v] != 0xff)
                die("%s: bucket %u: row %d twice or out of range", path, k, v);
            bucket[v] = (uint8_t)k;
            local[v] = (int32_t)i;
        }
        total_rows += r;
        if (s->fmt == LAMQ_BF16) {
            snprintf(key, sizeof(key), "b%u.dense", k);
            st_need(&st, key, "BF16", 2, r, width, 0, &t);
            s->codes = t.p;
        } else {
            snprintf(key, sizeof(key), "b%u.codes", k);
            if (st_find(&st, key, &t) != 0 || t.shape[0] != r ||
                t.bytes != (uint64_t)r * code_bytes(s->fmt, width))
                die("%s: %s: not %u rows of %s", path, key, r, f);
            s->codes = t.p;
            snprintf(key, sizeof(key), "b%u.scales", k);
            st_need(&st, key, "F16", 1, r, 0, 0, &t);
            s->scales = t.p;
            snprintf(key, sizeof(key), "b%u.s_in", k);
            st_need(&st, key, "I8", 1, width, 0, 0, &t);
            s->s_in_i8 = t.p;
        }
    }
    if (total_rows != n_rows)
        die("%s: the buckets hold %llu rows, not %u", path,
            (unsigned long long)total_rows, n_rows);
    /* the pack's own inverse, where it has one */
    struct st_tensor rb, rl;
    if (st_find(&st, "row_to_bucket", &rb) == 0 &&
        st_find(&st, "row_to_local", &rl) == 0) {
        if (rb.elems != n_rows || rl.elems != n_rows ||
            memcmp(rb.p, bucket, n_rows) || memcmp(rl.p, local, 4 * n_rows))
            die("%s: row_to_bucket / row_to_local are not the buckets' rows",
                path);
    }
    uint64_t at = align_up(sizeof(tb), PART_ALIGN);
    tb.bucket_of_off = at;
    at = align_up(at + n_rows, PART_ALIGN);
    tb.local_off = at;
    at = align_up(at + 4 * (uint64_t)n_rows, PART_ALIGN);
    struct janas_lamq_hdr h;
    for (uint32_t k = 0; k < tb.n_buckets; k++) {
        tb.bucket_rows[k] = src[k].m;
        tb.rows_off[k] = at;
        at = align_up(at + 4 * (uint64_t)src[k].m, PART_ALIGN);
        tb.bucket_off[k] = at;
        at = align_up(at + blob_plan(&src[k], &h), PART_ALIGN);
    }
    tb.total_bytes = at;
    uint64_t off = add_tensor(name, JANAS_LAMQ_TABLE, 2, width, n_rows, at);
    if (writing) {
        pwrite_all(&tb, sizeof(tb), off);
        pwrite_all(bucket, n_rows, off + tb.bucket_of_off);
        pwrite_all(local, 4 * (uint64_t)n_rows, off + tb.local_off);
        for (uint32_t k = 0; k < tb.n_buckets; k++) {
            uint64_t bytes = blob_plan(&src[k], &h);
            uint8_t *b = xcalloc(bytes, 1);
            blob_build(&src[k], b, name);
            pwrite_all(rows[k], 4 * (uint64_t)src[k].m, off + tb.rows_off[k]);
            pwrite_all(b, bytes, off + tb.bucket_off[k]);
            free(b);
        }
    }
    printf("%s: %u buckets, %.1f MB\n", name, tb.n_buckets, at / 1e6);
    free(bucket);
    free(local);
    free(meta);
    st_close(&st);
}

/* ---- the n-gram table ---- */

static uint64_t ple_limit = UINT64_MAX; /* --layers: rows written up to */

static void emit_ple(void)
{
    char path[1200];
    snprintf(path, sizeof(path), "%s/ple_ngram_meta.json", pack);
    char *meta = read_text(path);
    struct janas_lamq_ple p = {.magic = LAMQ_MAGIC};
    p.n_rows = (uint32_t)js_uint(js_get(meta, "num_rows"), "num_rows");
    p.width = (uint32_t)js_uint(js_get(meta, "dim"), "dim");
    p.block_rows = (uint32_t)js_uint(js_get(meta, "block_rows"), "block_rows");
    p.n_buckets = (uint32_t)js_uint(js_get(meta, "n_buckets"), "n_buckets");
    uint64_t bin_bytes = js_uint(js_get(meta, "bin_bytes"), "bin_bytes");
    if ((uint64_t)p.width * (C.ngram - 1) * C.hpn != C.ple_dim)
        die("%s: rows of %u do not make the n-gram embedding", path, p.width);
    if (p.n_buckets == 0 || p.n_buckets > LAMQ_PLE_MAX || p.block_rows == 0 ||
        p.width % 8)
        die("%s: unexpected", path);
    p.n_blk = (p.n_rows + p.block_rows - 1) / p.block_rows;
    /* the hashes' largest row inside the table */
    uint64_t n, last = 0;
    for (uint64_t h = 0; h < kv_array_len(&M, "qwen4exp.ple.head_offsets");
         h++) {
        uint64_t e =
            (uint64_t)kv_int_at(&M, "qwen4exp.ple.head_offsets", h, &n) +
            (uint64_t)kv_int_at(&M, "qwen4exp.ple.head_vocab_sizes", h, &n);
        last = e > last ? e : last;
    }
    if (last > p.n_rows)
        die("%s: %u rows, the hashes reach %llu", path, p.n_rows,
            (unsigned long long)last);
    uint64_t rows_seen = 0, at_data = 0, rows_of[LAMQ_PLE_MAX];
    for (uint32_t k = 0; k < p.n_buckets; k++) {
        const char *b = js_at(js_get(meta, "buckets"), k);
        char f[16];
        if (!b || js_uint(js_get(b, "bucket"), "bucket") != k ||
            js_str(js_get(b, "fmt"), f, sizeof(f)) != 0)
            die("%s: bucket %u", path, k);
        int fmt = fmt_of(f);
        if (fmt == LAMQ_NVFP4R || fmt == LAMQ_BF16)
            die("%s: bucket %u of %s", path, k, f);
        p.fmt[k] = (uint8_t)fmt;
        p.row_bytes[k] = (uint32_t)js_uint(js_get(b, "row_bytes"), "row_bytes");
        p.byte_off[k] = js_uint(js_get(b, "byte_offset"), "byte_offset");
        rows_of[k] = js_uint(js_get(b, "rows"), "rows");
        if (p.row_bytes[k] != row_bytes(fmt, p.width) ||
            p.byte_off[k] != at_data)
            die("%s: bucket %u: rows or offsets not of its format", path, k);
        at_data += rows_of[k] * p.row_bytes[k];
        rows_seen += rows_of[k];
    }
    if (rows_seen != p.n_rows || at_data != bin_bytes)
        die("%s: the buckets are not the table", path);
    free(meta);

    struct st_file sm;
    snprintf(path, sizeof(path), "%s/ple_ngram_meta.safetensors", pack);
    st_open(&sm, path);
    uint64_t at = align_up(sizeof(p), PART_ALIGN);
    p.s_in_off = at;
    at = align_up(at + (uint64_t)p.n_buckets * p.width / 8, PART_ALIGN);
    p.bucket_id_off = at;
    at = align_up(at + p.n_rows, PART_ALIGN);
    p.prefix_off = at;
    at += 4ull * p.n_blk * p.n_buckets;
    p.data_off = align_up(at, ALIGN);
    p.total_bytes = p.data_off + bin_bytes;

    snprintf(path, sizeof(path), "%s/ple_ngram_index.bin", pack);
    /* the index and the rows are plain files: mapped as such */
    {
        int fd = open(path, O_RDONLY | O_CLOEXEC);
        struct stat s;
        if (fd < 0 || fstat(fd, &s) != 0 ||
            (uint64_t)s.st_size != p.n_rows + 4ull * p.n_blk * p.n_buckets)
            die("%s: missing, or not the size the meta says", path);
        close(fd);
        snprintf(path, sizeof(path), "%s/ple_ngram.bin", pack);
        fd = open(path, O_RDONLY | O_CLOEXEC);
        if (fd < 0 || fstat(fd, &s) != 0 || (uint64_t)s.st_size != bin_bytes)
            die("%s: missing, or not the size the meta says", path);
        close(fd);
    }
    uint64_t data_written = bin_bytes < ple_limit ? bin_bytes : 0;
    if (data_written == 0) /* the buckets that end within the limit */
        for (uint32_t k = 0; k < p.n_buckets; k++)
            if (p.byte_off[k] + rows_of[k] * p.row_bytes[k] <= ple_limit)
                data_written = p.byte_off[k] + rows_of[k] * p.row_bytes[k];
    uint64_t off = add_tensor("per_layer_token_embd.weight", JANAS_LAMQ_PLE, 2,
                              p.width, p.n_rows, p.total_bytes);
    if (writing) {
        written -= p.total_bytes - p.data_off - data_written; /* the hole */
        uint8_t *s_in = xcalloc(p.n_buckets, p.width / 8);
        for (uint32_t k = 0; k < p.n_buckets; k++) {
            char key[32];
            struct st_tensor t;
            snprintf(key, sizeof(key), "b%u.s_in", k);
            st_need(&sm, key, "I8", 1, p.width, 0, 0, &t);
            signs_to_bits(t.p, p.width, s_in + (uint64_t)k * p.width / 8, key);
        }
        pwrite_all(&p, sizeof(p), off);
        pwrite_all(s_in, (uint64_t)p.n_buckets * p.width / 8, off + p.s_in_off);
        free(s_in);
        /* the index, checked: every block's prefix the counts before it */
        snprintf(path, sizeof(path), "%s/ple_ngram_index.bin", pack);
        uint8_t *ix = NULL;
        size_t ixs;
        {
            int fd = open(path, O_RDONLY | O_CLOEXEC);
            struct stat s;
            if (fd < 0 || fstat(fd, &s) != 0)
                die("cannot read %s", path);
            ixs = (size_t)s.st_size;
            ix = map_ro(fd, ixs);
            close(fd);
            if (!ix)
                die("cannot map %s", path);
        }
        uint32_t cnt[LAMQ_PLE_MAX] = {0};
        for (uint32_t b = 0; b < p.n_blk; b++) {
            for (uint32_t k = 0; k < p.n_buckets; k++) {
                uint32_t v;
                memcpy(&v, ix + p.n_rows + 4ull * (b * p.n_buckets + k), 4);
                if (v != cnt[k])
                    die("%s: block %u's prefix of bucket %u is %u, not %u",
                        path, b, k, v, cnt[k]);
            }
            uint64_t r1 = (uint64_t)(b + 1) * p.block_rows;
            for (uint64_t r = (uint64_t)b * p.block_rows;
                 r < r1 && r < p.n_rows; r++) {
                if (ix[r] >= p.n_buckets)
                    die("%s: row %llu in bucket %u", path,
                        (unsigned long long)r, ix[r]);
                cnt[ix[r]]++;
            }
        }
        for (uint32_t k = 0; k < p.n_buckets; k++)
            if (cnt[k] != rows_of[k])
                die("%s: bucket %u has %u rows, not %llu", path, k, cnt[k],
                    (unsigned long long)rows_of[k]);
        pwrite_all(ix, p.n_rows, off + p.bucket_id_off);
        pwrite_all(ix + p.n_rows, 4ull * p.n_blk * p.n_buckets,
                   off + p.prefix_off);
        unmap_ro(ix, ixs);
        /* the rows, as they are */
        snprintf(path, sizeof(path), "%s/ple_ngram.bin", pack);
        int fd = open(path, O_RDONLY | O_CLOEXEC);
        const size_t chunk = (size_t)64 << 20;
        uint8_t *buf = xcalloc(chunk, 1);
        for (uint64_t done = 0; done < data_written;) {
            size_t k =
                data_written - done < chunk ? data_written - done : chunk;
            ssize_t r = pread(fd, buf, k, (off_t)done);
            if (r <= 0)
                die("cannot read %s", path);
            pwrite_all(buf, (uint64_t)r, off + p.data_off + done);
            done += (uint64_t)r;
            printf("\r  n-gram rows: %.2f of %.2f GB", done / 1e9,
                   data_written / 1e9);
            fflush(stdout);
        }
        printf("\n");
#ifdef POSIX_FADV_DONTNEED
        posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
#endif
        close(fd);
        free(buf);
    }
    st_close(&sm);
    printf("per_layer_token_embd.weight: %u rows in %u buckets, %.2f GB%s\n",
           p.n_rows, p.n_buckets, p.total_bytes / 1e9,
           data_written < bin_bytes ? " (only the first buckets' rows)" : "");
}

/* ---- the whole file ---- */

static uint32_t n_layer_out;

static void emit_resident(void)
{
    emit_table("embed", "token_embd.weight");
    emit_table("head", "output.weight");
    uint32_t hd = C.hc * C.hidden;
    emit_steer("output_hc_norm.weight", "hyper_connection_mixer.hc_norm.weight",
               0, X_PLUS1, hd, 0, 0, NULL);
    emit_steer("output_hc_down.weight",
               "hyper_connection_mixer.input_mix_weight_down.weight", 30,
               X_NONE, hd, C.hc_rank, 0, NULL);
    emit_steer("output_hc_up.weight",
               "hyper_connection_mixer.input_mix_weight_up.weight", 30, X_NONE,
               C.hc_rank, hd, 0, NULL);
    for (uint32_t l = 0; l < n_layer_out; l++) {
        struct layer_src L = {0};
        layer_open(&L, l);
        emit_layer(&L);
        if (!writing)
            expert_plan(&L);
        else
            expert_write(&L);
        layer_close(&L);
        printf("\r  %s layer %u/%u", writing ? "written" : "planned", l + 1,
               n_layer_out);
        fflush(stdout);
    }
    printf("\n");
    emit_ple();
}

int main(int argc, char **argv)
{
    int dry = 0;
    uint32_t layers = 0;
    for (; argc > 1 && !strncmp(argv[1], "--", 2); argc--, argv++) {
        if (!strcmp(argv[1], "--dry-run"))
            dry = 1;
        else if (!strcmp(argv[1], "--layers") && argc > 2) {
            layers = (uint32_t)strtoul(argv[2], NULL, 10);
            if (layers == 0)
                die("--layers: a number of layers");
            argc--;
            argv++;
        } else
            die("unknown option %s", argv[1]);
    }
    if (argc != 4) {
        fprintf(stderr,
                "usage: lamq2jns [--layers N] [--dry-run] <pack_dir> "
                "<meta.kv | model.jns> <out.jns>\n"
                "  pack_dir: a LookAtMyQuant qwen4-packed-1 pack of "
                "Qwen4-35B-A3B\n"
                "  meta.kv: the original model's GGUF metadata section, or a "
                "qwen4exp JNS to take it from\n"
                "  --layers N: the first N layers and the n-gram table's "
                "first buckets only, to check\n"
                "  --dry-run: say what would be written, write nothing\n");
        return 2;
    }
    pack = argv[1];
    const char *out = argv[3];
    config_load();
    kv_load(&M, argv[2]);
    char path[1200];
    snprintf(path, sizeof(path), "%s/steering.safetensors", pack);
    st_open(&steer, path);
    metadata_check(&steer);
    metadata_rename();
    n_layer_out = layers && layers < C.n_layer ? layers : C.n_layer;
    if (n_layer_out < C.n_layer)
        ple_limit = DEV_PLE_BYTES;

    /* plan */
    xl = xcalloc(n_layer_out, sizeof(*xl));
    own_bytes = xcalloc((size_t)n_layer_out * C.n_exp, 8);
    own_dn = xcalloc((size_t)n_layer_out * C.n_exp, 8);
    emit_resident();
    uint64_t layer_table = ALIGN;
    uint64_t ne = (uint64_t)n_layer_out * C.n_exp;
    uint64_t expert_table =
        layer_table + sizeof(struct janas_jns_layer) * n_layer_out;
    uint64_t expert_sums = expert_table + 8 * ne;
    uint64_t tensor_dir = expert_sums + 8 * ne;
    uint64_t metadata_offset =
        align_up(tensor_dir + sizeof(struct janas_jns_tensor) * n_out, ALIGN);
    uint64_t resident_offset =
        align_up(metadata_offset + meta_out_bytes, ALIGN);
    for (size_t i = 0; i < n_out; i++)
        outs[i].d.offset += resident_offset;
    uint64_t resident_bytes = res_pos;
    experts_offset = resident_offset + resident_bytes;
    slot_off = xcalloc(ne, 8);
    sums = xcalloc(ne, 8);
    uint64_t pos = experts_offset;
    for (uint32_t l = 0; l < n_layer_out; l++)
        for (uint32_t e = 0; e < C.n_exp; e++) {
            slot_off[(size_t)l * C.n_exp + e] = pos;
            pos += own_bytes[(size_t)l * C.n_exp + e];
        }
    uint64_t file_bytes = pos, experts_bytes = pos - experts_offset;
    printf("qwen4exp: %u layers, %u experts (k %u); %zu resident tensors "
           "%.2f GB, experts %.2f GB, file %.2f GB\n",
           n_layer_out, C.n_exp, C.k_used, n_out, resident_bytes / 1e9,
           experts_bytes / 1e9, file_bytes / 1e9);
    if (dry) {
        printf("--dry-run: %s not written\n", out);
        return 0;
    }

    /* room for it, and 25 GB more */
    {
        char dir[1200];
        snprintf(dir, sizeof(dir), "%s", out);
        char *slash = strrchr(dir, '/');
        if (slash)
            *slash = 0;
        else
            snprintf(dir, sizeof(dir), ".");
        struct statvfs vfs;
        struct stat old;
        if (statvfs(dir, &vfs) != 0)
            die("%s: cannot see its file system", dir);
        uint64_t avail = (uint64_t)vfs.f_bavail * vfs.f_frsize;
        if (stat(out, &old) == 0)
#ifdef _WIN32
            avail += (uint64_t)old.st_size;
#else
            avail += (uint64_t)old.st_blocks * 512;
#endif
        uint64_t need = file_bytes;
        if (ple_limit != UINT64_MAX)
            need = file_bytes - (outs[n_out - 1].d.bytes > DEV_PLE_BYTES
                                     ? outs[n_out - 1].d.bytes - DEV_PLE_BYTES
                                     : 0);
        if (avail < need + MIN_FREE)
            die("%s needs %.2f GB: %.2f GB would be left on %s, less than "
                "the 25 GB to keep free",
                out, need / 1e9, ((double)avail - (double)need) / 1e9, dir);
    }

    out_fd = open(out, O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0644);
    if (out_fd < 0 || ftruncate(out_fd, (off_t)file_bytes) != 0)
        die("%s: cannot write", out);
    writing = 1;
    emit_resident();
    if (cur_out != n_out)
        die("fewer tensors written than planned");

    /* tables */
    uint64_t tbl_len =
        tensor_dir + sizeof(struct janas_jns_tensor) * n_out - layer_table;
    uint8_t *tbl = xcalloc(tbl_len, 1);
    for (uint32_t l = 0; l < n_layer_out; l++)
        memcpy(tbl + l * sizeof(struct janas_jns_layer), &xl[l].t,
               sizeof(struct janas_jns_layer));
    memcpy(tbl + (expert_table - layer_table), slot_off, 8 * ne);
    memcpy(tbl + (expert_sums - layer_table), sums, 8 * ne);
    for (size_t i = 0; i < n_out; i++)
        memcpy(tbl + (tensor_dir - layer_table) + i * sizeof(outs[0].d),
               &outs[i].d, sizeof(outs[0].d));
    pwrite_all(tbl, tbl_len, layer_table);
    pwrite_all(meta_out, meta_out_bytes, metadata_offset);

    struct janas_jns_header h = {0};
    memcpy(h.magic, JANAS_JNS_MAGIC, 8);
    h.version = JANAS_JNS_VERSION;
    h.header_bytes = ALIGN;
    h.file_bytes = file_bytes;
    memcpy(h.arch, "qwen4exp", 8);
    h.n_layer = n_layer_out;
    h.n_expert = C.n_exp;
    h.n_expert_used = C.k_used;
    h.d_model = C.hidden;
    h.layer_table_offset = layer_table;
    h.expert_table_offset = expert_table;
    h.expert_sums_offset = expert_sums;
    h.tensor_dir_offset = tensor_dir;
    h.n_tensor = n_out;
    h.metadata_offset = metadata_offset;
    h.metadata_bytes = meta_out_bytes;
    h.resident_offset = resident_offset;
    h.resident_bytes = resident_bytes;
    h.experts_offset = experts_offset;
    h.experts_bytes = experts_bytes;
    h.tables_checksum = janas_fnv1a(tbl, tbl_len, JANAS_FNV_INIT);
    h.metadata_checksum = janas_crc32(0, meta_out, meta_out_bytes);
    h.header_checksum = janas_fnv1a(&h, sizeof(h), JANAS_FNV_INIT);
    pwrite_all(&h, sizeof(h), 0);
    if (close(out_fd) != 0)
        die("%s: write failed: %s", out, strerror(errno));
    printf("written %s: %.2f GB (%.2f GB of data, the rest a hole)\n", out,
           file_bytes / 1e9, written / 1e9);
    free(tbl);
    return 0;
}
