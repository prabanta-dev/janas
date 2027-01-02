/* SPDX-License-Identifier: GPL-3.0-or-later
   Copyright (C) 2026 Maurizio Cammalleri */
/*
 * test_model_files.c - model files that say shapes the engine's buffers
 * are not made for, refused at load rather than read or written past (the
 * review of 15 Dec 2026). Small GGUF files are written here, in $HOME/tmp:
 * a dense model of one layer that loads, then the same with
 *  - more heads than taken (8388609, whose product with the head's width
 *    wrapped in 32 bits),
 *  - a feed-forward in BF16 (it divided by zero at the first prompt, then
 *    was refused; since issue #104 BF16 is one of the products' types,
 *    quant_bf16.c, and it opens),
 *  - a Llama of zero key-value heads (a division by zero at open),
 *  - a Llama's queries and keys in BF16 (once left in llama.cpp's row
 *    order; their rows are put back as they are, and it opens).
 * Each opens, or is refused with a reason: never a crash (the sanitizer
 * builds watch the reads).
 */
#ifndef __linux__
#include <stdio.h>
int main(void)
{
    printf("test_model_files: skipped, written for Linux\n");
    return 0;
}
#else
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "llm/jns.h"
#include "llm/lamq.h"
#include "llm/model.h"
#include "llm/model_impl.h" /* Phi: which rotation factors a pass took */

static int failures;

#define CHECK(c, ...)                                                          \
    do {                                                                       \
        if (!(c)) {                                                            \
            printf(__VA_ARGS__);                                               \
            printf("\n");                                                      \
            failures++;                                                        \
        }                                                                      \
    } while (0)

struct buf {
    uint8_t *p;
    size_t n, cap;
};

static void put(struct buf *b, const void *s, size_t n)
{
    if (b->n + n > b->cap) {
        b->cap = (b->n + n) * 2 + 4096;
        b->p = realloc(b->p, b->cap);
        if (!b->p)
            exit(1);
    }
    memcpy(b->p + b->n, s, n);
    b->n += n;
}
static void u32(struct buf *b, uint32_t v)
{
    put(b, &v, 4);
}
static void u64(struct buf *b, uint64_t v)
{
    put(b, &v, 8);
}
static void str(struct buf *b, const char *s)
{
    u64(b, strlen(s));
    put(b, s, strlen(s));
}
static void kv_u32(struct buf *b, const char *k, uint32_t v)
{
    str(b, k), u32(b, 4), u32(b, v);
}
static void kv_f32(struct buf *b, const char *k, float v)
{
    str(b, k), u32(b, 6), put(b, &v, 4);
}
static void kv_str(struct buf *b, const char *k, const char *v)
{
    str(b, k), u32(b, 8), str(b, v);
}

enum { F32 = 0, Q8_0 = 8, BF16 = 30 };

struct tensor {
    char name[64];
    uint64_t d0, d1, d2;
    uint32_t type;
    uint64_t place0; /* its first Q8_0 block's place among the scattered */
};

static uint64_t bytes_of(const struct tensor *t)
{
    uint64_t n = t->d0 * (t->d1 ? t->d1 : 1) * (t->d2 ? t->d2 : 1);
    return t->type == F32 ? 4 * n : t->type == BF16 ? 2 * n : n / 32 * 34;
}

/* the model's shape, and what of it a case changes */
struct shape {
    const char *arch;
    uint32_t heads, kv, ffn_type, attn_type;
    uint32_t experts; /* 0: dense; a qwen3moe's otherwise */
    int mtp;          /* an MTP block's tensors too */
    uint32_t hd;      /* the key's width (key_length); 0: 64 */
    /* more keys, after the architecture's name: "name=u:123" or
       "name=f:1.5" ("a:" an array of one u32, "b:" of one bool, "t:" a bool,
       "s:" a string),
       up to 24 */
    const char *const *extra;
};

/* the quants every Q8_0 weight holds (1: the default) */
static int q8_value = 1;
/* a Qwen2's biases: this, times 1 to 5 by their place */
static float bias_value = 1.f;
/* 1: the Q8_0 quants differ by their place (1 to 3 times q8_value), so
   that tokens, heads and dimensions are not all alike */
static int q8_vary;
/* 1: the Q8_0 quants signed and scattered, -40 to 40 by their place */
static int q8_mix;

/* 1: the weights of the heads' norms differ by their place (0.5 to 2) */
static int head_norm_vary;
/* a Spark-X's queries, keys and values: 0 fused in one matrix, as its files
   have them; 1 three matrices of the same weights */
static int spark_split;
/* a toy Ling 3.0's one layer: 0 the recurrent kind, 1 the attention from a
   latent */
static int ling_attn;
/* a toy Flint's sinks: this logit for every head */
static float sink_value;
/* a Phi's long rotation factors (its short ones are 1) */
static float rope_long_value = 1.f;
/* not 0: the model's width, and its queries as wide as its heads say */
static uint32_t narrow_dm;
/* not 0: of a model narrow_dm wide only this many dimensions are in use -
   the weights that read or write the others are zero, and the norms'
   weights are sqrt(live_dm / narrow_dm), which makes their output that of
   a model live_dm wide */
static uint32_t live_dm;

#define DM 256u
#define HD 64u
#define FF 512u
#define NV 512u

/* a GGUF of one layer at path: 0, or -1 */
static int write_gguf(const char *path, const struct shape *s)
{
    enum { VE = 4 }; /* a toy K2-Horizon mixture's value experts */
    struct tensor t[36];
    int nt = 0;
    /* (Hunyuan's dense models have Qwen3's tensors) */
    int q3 = !strncmp(s->arch, "qwen3", 5) || !strcmp(s->arch, "hunyuan-dense"),
        q2 = !strcmp(s->arch, "qwen2"), phi = !strcmp(s->arch, "phi3"),
        g3 = !strcmp(s->arch, "gemma3");
    uint32_t heads = s->heads, kv = s->kv;
    /* the shapes of a model of 4 heads of 64 and 2 KV heads, whatever the
       metadata says (the cases say wrong counts) */
    uint32_t qd = narrow_dm ? heads * HD : 4 * HD;
    uint32_t kd = narrow_dm ? kv * HD : 2 * HD;
    uint32_t dm = narrow_dm ? narrow_dm : DM;
#define T(nm, a, b, ty)                                                        \
    do {                                                                       \
        snprintf(t[nt].name, sizeof t[nt].name, "%s", nm);                     \
        t[nt].d0 = a, t[nt].d1 = b, t[nt].d2 = 0, t[nt].type = ty;             \
        t[nt].place0 = 0;                                                      \
        nt++;                                                                  \
    } while (0)
    T("token_embd.weight", dm, NV, Q8_0);
    /* (LFM2 names the output's norm after the embeddings) */
    T(!strcmp(s->arch, "lfm2") ? "token_embd_norm.weight"
                               : "output_norm.weight",
      dm, 0, F32);
    if (!phi && !g3) /* Phi, Gemma 3: the embeddings' matrix is the
                        output's too */
        T("output.weight", dm, NV, Q8_0);
    if (phi) { /* ... and its rotation's two sets of factors */
        T("rope_factors_long.weight", HD / 2, 0, F32);
        T("rope_factors_short.weight", HD / 2, 0, F32);
    }
    T("blk.0.attn_norm.weight", dm, 0, F32);
    int sp = !strcmp(s->arch, "spark2_5");
    /* K2-Horizon's mixture: an output gate, the values routed among VE
       experts (no value matrix), a shared expert and the bias of the
       experts' choice */
    int mova = !strcmp(s->arch, "k2-horizon") && s->experts;
    /* LFM3: the toy's one layer a short convolution of three taps, no
       attention at all */
    int lfm = !strcmp(s->arch, "lfm3") || !strcmp(s->arch, "lfm2");
    /* Ling 3.0: a recurrent layer - q, k and v each a matrix and a
       convolution of four taps, the decays' and the gates' products, 4
       heads of 64 - or an attention from a latent of rank 256, heads of
       32 numbers with positions and 96 without, values of 64 */
    int ling = !strcmp(s->arch, "bailingmoe3");
    int flint = !strcmp(s->arch, "flint");
    int oai = !strcmp(s->arch, "gpt-oss");
    /* DeepSeek-V2's layer: Ling's attention from a latent, with no gate */
    int ds2 = !strcmp(s->arch, "deepseek2");
    if (ling && !ling_attn) {
        static const char *const m5[5] = {"attn_q", "attn_k", "attn_v",
                                          "ssm_f_a", "ssm_g_a"};
        static const char *const c3[3] = {"q", "k", "v"};
        char nm[64];
        for (int i = 0; i < 5; i++) {
            snprintf(nm, sizeof nm, "blk.0.%s.weight", m5[i]);
            T(nm, dm, 256, Q8_0);
            t[nt - 1].place0 = (uint64_t)i * 977;
        }
        for (int i = 0; i < 3; i++) {
            snprintf(nm, sizeof nm, "blk.0.ssm_conv1d_%s.weight", c3[i]);
            T(nm, 4, 1, F32);
            t[nt - 1].d2 = 256;
        }
        T("blk.0.ssm_beta.weight", dm, 4, Q8_0);
        T("blk.0.ssm_dt.bias", 256, 0, F32);
        T("blk.0.ssm_a", 1, 4, F32);
        T("blk.0.ssm_norm.weight", 64, 0, F32);
        T("blk.0.attn_output.weight", 256, dm, Q8_0);
    } else if (ling || ds2) {
        T("blk.0.attn_q_a.weight", dm, 256, Q8_0);
        T("blk.0.attn_q_a_norm.weight", 256, 0, F32);
        T("blk.0.attn_q_b.weight", 256, 4 * 128, Q8_0);
        t[nt - 1].place0 = 311;
        T("blk.0.attn_kv_a_mqa.weight", dm, 256 + 32, Q8_0);
        t[nt - 1].place0 = 1733;
        T("blk.0.attn_kv_a_norm.weight", 256, 0, F32);
        T("blk.0.attn_k_b.weight", 96, 256, Q8_0);
        t[nt - 1].d2 = 4, t[nt - 1].place0 = 59;
        T("blk.0.attn_v_b.weight", 256, 64, Q8_0);
        t[nt - 1].d2 = 4, t[nt - 1].place0 = 4021;
        if (ling)
            T("blk.0.attn_gate.weight", dm, 4, Q8_0);
        T("blk.0.attn_output.weight", 256, dm, Q8_0);
    } else if (lfm) {
        T("blk.0.shortconv.in_proj.weight", dm, 3 * dm, Q8_0);
        T("blk.0.shortconv.conv.weight", 3, dm, F32);
        T("blk.0.shortconv.out_proj.weight", dm, dm, Q8_0);
    } else if ((sp && !spark_split) || phi) /* Spark-X: q, k and v in one
                                               matrix; Phi's too */
        T("blk.0.attn_qkv.weight", dm, qd + 2 * kd, Q8_0);
    else {
        T("blk.0.attn_q.weight", dm, qd, s->attn_type);
        T("blk.0.attn_k.weight", dm, kd, s->attn_type);
        t[nt - 1].place0 = sp ? (uint64_t)qd * (dm / 32) : 0;
        if (mova) {
            T("blk.0.attn_v_exps.weight", dm, kd, Q8_0);
            t[nt - 1].d2 = VE;
            T("blk.0.attn_v_gate.weight", dm, VE, Q8_0);
            T("blk.0.attn_v_gate.bias", VE, 0, F32);
            T("blk.0.attn_gate.weight", dm, qd, Q8_0);
        } else {
            T("blk.0.attn_v.weight", dm, kd, Q8_0);
            t[nt - 1].place0 = sp ? (uint64_t)(qd + kd) * (dm / 32) : 0;
        }
    }
    if (!lfm && !ling && !ds2)
        T("blk.0.attn_output.weight", qd, dm, Q8_0);
    if (sp) /* ... and a gate a head on the attention's output */
        T("blk.0.attn_gate.weight", dm, heads, BF16);
    if (q3 || flint || g3) {
        T("blk.0.attn_q_norm.weight", HD, 0, F32);
        T("blk.0.attn_k_norm.weight", HD, 0, F32);
    }
    if (g3) { /* Gemma's norms after each part */
        T("blk.0.post_attention_norm.weight", dm, 0, F32);
        T("blk.0.post_ffw_norm.weight", dm, 0, F32);
    }
    if (flint || oai) /* a logit a head in the softmax, with no value */
        T("blk.0.attn_sinks.weight", heads, 0, F32);
    if (oai) /* gpt-oss: the output's bias too */
        T("blk.0.attn_output.bias", dm, 0, F32);
    if (q2 || oai) { /* Qwen2: a bias on q, k and v, and no key_length said */
        T("blk.0.attn_q.bias", qd, 0, F32);
        T("blk.0.attn_k.bias", kd, 0, F32);
        T("blk.0.attn_v.bias", kd, 0, F32);
    }
    T(oai ? "blk.0.post_attention_norm.weight" : "blk.0.ffn_norm.weight", dm, 0,
      F32);
    if (oai) { /* gpt-oss: a bias on the router and on every expert's three */
        T("blk.0.ffn_gate_inp.bias", s->experts, 0, F32);
        T("blk.0.ffn_gate_exps.bias", FF, s->experts, F32);
        T("blk.0.ffn_up_exps.bias", FF, s->experts, F32);
        T("blk.0.ffn_down_exps.bias", dm, s->experts, F32);
    }
    if (s->experts) {
        T("blk.0.ffn_gate_inp.weight", dm, s->experts, F32);
        T("blk.0.ffn_gate_exps.weight", dm, FF, s->ffn_type);
        t[nt - 1].d2 = s->experts;
        T("blk.0.ffn_up_exps.weight", dm, FF, s->ffn_type);
        t[nt - 1].d2 = s->experts;
        T("blk.0.ffn_down_exps.weight", FF, dm, s->ffn_type);
        t[nt - 1].d2 = s->experts;
        if (mova || ling || flint || ds2) {
            T("blk.0.ffn_gate_shexp.weight", dm, FF, Q8_0);
            T("blk.0.ffn_up_shexp.weight", dm, FF, Q8_0);
            T("blk.0.ffn_down_shexp.weight", FF, dm, Q8_0);
        }
        if (mova || ling ||
            ds2) /* (Flint's files have no bias of the choice) */
            T("blk.0.exp_probs_b.bias", s->experts, 0, F32);
    } else if (phi) { /* gate and up one matrix, the gate's rows first */
        T("blk.0.ffn_up.weight", dm, 2 * FF, s->ffn_type);
        T("blk.0.ffn_down.weight", FF, dm, s->ffn_type);
    } else {
        T("blk.0.ffn_gate.weight", dm, FF, s->ffn_type);
        T("blk.0.ffn_up.weight", dm, FF, s->ffn_type);
        T("blk.0.ffn_down.weight", FF, dm, s->ffn_type);
    }
    if (!strcmp(s->arch, "qwen4exp")) { /* the streams' final mix */
        T("output_hc_norm.weight", 2 * dm, 0, F32);
        T("output_hc_down.weight", 2 * dm, 256, Q8_0);
        T("output_hc_up.weight", 256, 2 * dm, Q8_0);
    }
    if (s->mtp) {
        T("mtp.eh_proj.weight", 2 * dm, dm, Q8_0);
        T("mtp.enorm.weight", dm, 0, F32);
        T("mtp.hnorm.weight", dm, 0, F32);
        T("mtp.norm.weight", dm, 0, F32);
    }
#undef T
    struct buf b = {0};
    put(&b, "GGUF", 4);
    u32(&b, 3);
    u64(&b, (uint64_t)nt);
    size_t n_extra = 0;
    while (s->extra && s->extra[n_extra])
        n_extra++;
    /* (LFM3 says its KV heads layer by layer: among the case's keys) */
    u64(&b, (s->experts ? 14 : 11) + n_extra - (q2 ? 1 : 0) -
                (lfm || ling ? 1 : 0));
    char k[96];
    kv_str(&b, "general.architecture", s->arch);
#define KU(name, v) snprintf(k, sizeof k, "%s." name, s->arch), kv_u32(&b, k, v)
    KU("block_count", 1);
    KU("context_length", 4096);
    KU("embedding_length", dm);
    KU("feed_forward_length", FF);
    KU("attention.head_count", heads);
    if (!lfm && !ling) /* (Ling's too: an array, among the case's keys) */
        KU("attention.head_count_kv", kv);
    if (!q2)
        KU("attention.key_length", s->hd ? s->hd : HD);
    KU("attention.value_length", s->hd ? s->hd : HD);
    if (s->experts) {
        KU("expert_count", s->experts);
        KU("expert_used_count", 2);
        KU("expert_feed_forward_length", FF);
    }
#undef KU
    for (size_t i = 0; i < n_extra; i++) {
        const char *e = strchr(s->extra[i], '=');
        snprintf(k, sizeof k, "%s.%.*s", s->arch, (int)(e - s->extra[i]),
                 s->extra[i]);
        if (e[1] == 'u')
            kv_u32(&b, k, (uint32_t)strtoul(e + 3, NULL, 10));
        else if (e[1] == 'a') { /* an array of one u32 */
            str(&b, k), u32(&b, 9), u32(&b, 4), u64(&b, 1);
            u32(&b, (uint32_t)strtoul(e + 3, NULL, 10));
        } else if (e[1] == 'b') { /* an array of one bool */
            uint8_t v = (uint8_t)strtoul(e + 3, NULL, 10);
            str(&b, k), u32(&b, 9), u32(&b, 7), u64(&b, 1);
            put(&b, &v, 1);
        } else if (e[1] == 's') { /* a string */
            kv_str(&b, k, e + 3);
        } else if (e[1] == 't') { /* a bool */
            uint8_t v = (uint8_t)strtoul(e + 3, NULL, 10);
            str(&b, k), u32(&b, 7);
            put(&b, &v, 1);
        } else
            kv_f32(&b, k, strtof(e + 3, NULL));
    }
    snprintf(k, sizeof k, "%s.attention.layer_norm_rms_epsilon", s->arch);
    kv_f32(&b, k, 1e-6f);
    snprintf(k, sizeof k, "%s.rope.freq_base", s->arch);
    kv_f32(&b, k, 10000.f);
    uint64_t off = 0;
    for (int i = 0; i < nt; i++) {
        str(&b, t[i].name);
        u32(&b, t[i].d2 ? 3 : t[i].d1 ? 2 : 1);
        u64(&b, t[i].d0);
        if (t[i].d1)
            u64(&b, t[i].d1);
        if (t[i].d2)
            u64(&b, t[i].d2);
        u32(&b, t[i].type);
        u64(&b, off);
        off += (bytes_of(&t[i]) + 31) / 32 * 32;
    }
    while (b.n % 32)
        put(&b, "", 1);
    /* the weights: small numbers (Q8_0 blocks of scale 1/64, quants 1) */
    for (int i = 0; i < nt; i++) {
        uint64_t n = bytes_of(&t[i]), padded = (n + 31) / 32 * 32;
        uint8_t *w = calloc(1, padded);
        if (!w)
            return -1;
        if (t[i].type == Q8_0)
            for (uint64_t j = 0; j + 34 <= n; j += 34) {
                uint64_t per_row = t[i].d0 / 32, blk = j / 34;
                if (live_dm &&
                    ((t[i].d0 == dm && blk % per_row * 32 >= live_dm) ||
                     (t[i].d1 == dm && blk / per_row >= live_dm)))
                    continue; /* a dimension not in use: zeros */
                /* by row and column where widths are compared: the same
                   weight in a narrow model and in its wide twin */
                uint64_t place = narrow_dm ? blk / per_row * 5 + blk % per_row
                                           : blk + t[i].place0;
                w[j] = 0x00, w[j + 1] = 0x24; /* fp16 1/64 */
                memset(w + j + 2, q8_value, 32);
                for (int e = 0; q8_vary && e < 32; e++)
                    w[j + 2 + e] =
                        (uint8_t)(q8_value *
                                  (1 + (int)((place * 7 + (uint64_t)e) % 3)));
                /* signed and scattered: directions that differ, so that a
                   layer more or a norm more shows in the logits */
                for (int e = 0; q8_mix && e < 32; e++) {
                    uint64_t h =
                        (place * 32 + (uint64_t)e + 1) * 0x9E3779B97F4A7C15ull;
                    w[j + 2 + e] = (uint8_t)(int8_t)((int)(h >> 40) % 81 - 40);
                }
            }
        else if (t[i].type == F32)
            for (uint64_t j = 0; j + 4 <= n; j += 4) {
                float one = strstr(t[i].name, ".bias")
                                ? bias_value * (float)(1 + j / 4 % 5)
                                : 1.f;
                if (live_dm && t[i].d0 == dm && !t[i].d1)
                    one = j / 4 < live_dm ? sqrtf((float)live_dm / (float)dm)
                                          : 0.f;
                if (strstr(t[i].name, "attn_sinks"))
                    one = sink_value;
                if (strstr(t[i].name, "rope_factors_long"))
                    one = rope_long_value;
                /* the heads' norms with weights that differ: a rotation
                   does not commute with them */
                if (head_norm_vary && strstr(t[i].name, "_norm.weight") &&
                    t[i].d0 == HD)
                    one = 0.5f + 0.25f * (float)(j / 4 % 7);
                memcpy(w + j, &one, 4);
            }
        else
            for (uint64_t j = 0; j + 2 <= n; j += 2)
                w[j] = 0x80, w[j + 1] = 0x3c; /* bf16 1/64, as the Q8_0's */
        put(&b, w, padded);
        free(w);
    }
    FILE *f = fopen(path, "wb");
    int ok = f && fwrite(b.p, 1, b.n, f) == b.n;
    if (f)
        ok &= fclose(f) == 0;
    free(b.p);
    return ok ? 0 : -1;
}

/* the model at path opened: 1, or 0 with the reason in err */
static int opens(const char *path, char *err, size_t len)
{
    static const int cpus[2] = {0, 1};
    struct janas_llm_options o = {.cache_bytes = 64u << 20,
                                  .n_ctx = 64,
                                  .compute_cpus = cpus,
                                  .n_compute = 2,
                                  .io_cpus = cpus,
                                  .n_io = 1};
    struct janas_llm_model *m = janas_llm_model_load(path, &o, err, len);
    if (!m)
        return 0;
    janas_llm_model_free(m);
    return 1;
}

/* The logits after four tokens of the model at path into out (NV of them):
   1, or 0 with the reason. */
static int last_logits(const char *path, float *out, char *err, size_t len)
{
    static const int cpus[2] = {0, 1};
    static const int32_t tok[4] = {1, 7, 3, 300};
    struct janas_llm_options o = {.cache_bytes = 64u << 20,
                                  .n_ctx = 64,
                                  .compute_cpus = cpus,
                                  .n_compute = 2,
                                  .io_cpus = cpus,
                                  .n_io = 1};
    struct janas_llm_model *m = janas_llm_model_load(path, &o, err, len);
    if (!m)
        return 0;
    int ok = janas_llm_model_n_vocab(m) == NV &&
             janas_llm_model_forward(m, tok, 4, 0, out, 0) == 0;
    janas_llm_model_free(m);
    if (!ok)
        snprintf(err, len, "the pass failed");
    return ok;
}

/*
 * BF16 among the products' types (issue #104): a model whose feed-forward,
 * or whose attention, the file keeps in BF16 gives the logits of its twin
 * in Q8_0 - the same weights, 1/64 each, exact in both - but for the last
 * bits of sums made in another order.
 */
static void bf16_cases(const char *path)
{
    static const struct {
        const char *what, *arch;
        uint32_t ffn, attn;
    } c[] = {{"a feed-forward in BF16", "qwen3", BF16, Q8_0},
             {"an attention in BF16", "qwen3", Q8_0, BF16},
             {"a Llama's queries and keys in BF16", "llama", Q8_0, BF16}};
    static float ref[NV], got[NV];
    char err[512];
    setenv("JANAS_BF16", "file", 1);
    for (size_t i = 0; i < sizeof c / sizeof *c; i++) {
        struct shape q8 = {c[i].arch, 4, 2, Q8_0, Q8_0, 0, 0, 0, NULL};
        struct shape bf = {c[i].arch, 4, 2, c[i].ffn, c[i].attn, 0, 0, 0, NULL};
        err[0] = 0;
        if (write_gguf(path, &q8) != 0 ||
            !last_logits(path, ref, err, sizeof err) ||
            write_gguf(path, &bf) != 0 ||
            !last_logits(path, got, err, sizeof err)) {
            CHECK(0, "%s: no logits (%s)", c[i].what, err);
            continue;
        }
        double worst = 0, mag = 0;
        for (uint32_t v = 0; v < NV; v++) {
            double d = fabs((double)got[v] - ref[v]);
            CHECK(isfinite(got[v]), "%s: logit %u is %g", c[i].what, v, got[v]);
            worst = d > worst ? d : worst;
            mag = fabs(ref[v]) > mag ? fabs(ref[v]) : mag;
        }
        CHECK(mag > 0 && worst <= 1e-4 * mag,
              "%s: logits %g from the Q8_0 twin's (largest %g)", c[i].what,
              worst, mag);
    }
    unsetenv("JANAS_BF16");
}

/*
 * Qwen2 (and 2.5): Llama's layers with a bias added to the queries, keys
 * and values, in a file that does not say the heads' size. With biases of
 * zero its logits are the Llama twin's; with others they are not.
 */
static void qwen2_case(const char *path)
{
    static float ref[NV], zero[NV], one[NV];
    struct shape ll = {"llama", 4, 2, Q8_0, Q8_0, 0, 0, 0, NULL};
    struct shape q2 = {"qwen2", 4, 2, Q8_0, Q8_0, 0, 0, 0, NULL};
    char err[512] = "";
    q8_vary = 1;
    int ok =
        write_gguf(path, &ll) == 0 && last_logits(path, ref, err, sizeof err);
    bias_value = 0.f;
    ok = ok && write_gguf(path, &q2) == 0 &&
         last_logits(path, zero, err, sizeof err);
    bias_value = 64.f;
    ok = ok && write_gguf(path, &q2) == 0 &&
         last_logits(path, one, err, sizeof err);
    bias_value = 1.f;
    q8_vary = 0;
    CHECK(ok, "a Qwen2 of one layer: no logits (%s)", err);
    if (!ok)
        return;
    double off = 0, moved = 0, mag = 0;
    for (uint32_t v = 0; v < NV; v++) {
        mag = fmax(mag, fabs((double)ref[v]));
        off = fmax(off, fabs((double)zero[v] - ref[v]));
        moved = fmax(moved, fabs((double)one[v] - zero[v]));
        CHECK(isfinite(one[v]), "a Qwen2's logit %u is %g", v, one[v]);
    }
    /* the twin keeps its keys and values at eight bits, Qwen2 at sixteen */
    CHECK(mag > 0 && off <= 1e-3 * mag,
          "a Qwen2 with biases of zero: %g from its Llama twin (largest %g)",
          off, mag);
    CHECK(moved > 100 * off && moved > 1e-3 * mag,
          "a Qwen2's biases change too little: %g (largest logit %g)", moved,
          mag);
}

/*
 * A width that is no multiple of 256 (Qwen2.5-0.5B's 896; refused before
 * 30 Dec 2026): the activations' last group is padded with zeros and the
 * rows end inside it. A Llama 320 wide gives the logits of its twin 768
 * wide of which 320 dimensions are in use (whole groups everywhere); and
 * a Qwen2 of five heads, whose queries are 320 wide too, gives a block the
 * logits of its tokens one by one.
 */
static void narrow_case(const char *path)
{
    static float nar[NV], wide[NV], blk[NV], one[NV];
    static const int cpus[2] = {0, 1};
    static const int32_t tok[4] = {1, 7, 3, 300};
    struct shape ll = {"llama", 4, 2, Q8_0, Q8_0, 0, 0, 0, NULL};
    struct shape q2 = {"qwen2", 5, 1, Q8_0, Q8_0, 0, 0, 0, NULL};
    char err[512] = "";
    q8_vary = 1;
    narrow_dm = 768, live_dm = 320;
    int ok =
        write_gguf(path, &ll) == 0 && last_logits(path, wide, err, sizeof err);
    narrow_dm = 320, live_dm = 0;
    ok = ok && write_gguf(path, &ll) == 0 &&
         last_logits(path, nar, err, sizeof err);
    CHECK(ok, "a Llama 320 wide: no logits (%s)", err);
    double worst = 0, mag = 0;
    for (uint32_t v = 0; ok && v < NV; v++) {
        mag = fmax(mag, fabs((double)nar[v]));
        worst = fmax(worst, fabs((double)nar[v] - wide[v]));
    }
    CHECK(!ok || (mag > 0 && worst <= 2e-3 * mag),
          "a Llama 320 wide: %g from its twin 768 wide (largest logit %g)",
          worst, mag);
    ok = write_gguf(path, &q2) == 0 && last_logits(path, blk, err, sizeof err);
    narrow_dm = 0;
    q8_vary = 0;
    CHECK(ok, "a Qwen2 320 wide: no logits (%s)", err);
    if (!ok)
        return;
    struct janas_llm_options o = {.cache_bytes = 64u << 20,
                                  .n_ctx = 64,
                                  .compute_cpus = cpus,
                                  .n_compute = 2,
                                  .io_cpus = cpus,
                                  .n_io = 1};
    struct janas_llm_model *m = janas_llm_model_load(path, &o, err, sizeof err);
    ok = m != NULL;
    for (uint32_t j = 0; ok && j < 4; j++)
        ok = janas_llm_model_forward(m, tok + j, 1, j, one, 0) == 0;
    CHECK(ok && !memcmp(one, blk, sizeof one),
          "a Qwen2 320 wide: a block's logits differ from its tokens' one "
          "by one");
    if (m)
        janas_llm_model_free(m);
}

/*
 * A looped model (Nanbeige: the file's layers run num_loops times, each
 * loop with keys and values of its own, the output norm between two
 * loops unless the file says not): two loops give other logits than one,
 * the norm between them others again, and a block the logits of its
 * tokens one by one, bit for bit.
 */
static void loop_case(const char *path)
{
    static float once[NV], twice[NV], plain[NV], one[NV];
    static const int cpus[2] = {0, 1};
    static const int32_t tok[4] = {1, 7, 3, 300};
    static const char *const two[] = {"num_loops=u:2", NULL};
    static const char *const bare[] = {"num_loops=u:2",
                                       "skip_loop_final_norm=u:1", NULL};
    struct shape s1 = {"nanbeige", 4, 2, Q8_0, Q8_0, 0, 0, 0, NULL};
    struct shape s2 = s1, s3 = s1;
    s2.extra = two;
    s3.extra = bare;
    char err[512] = "";
    q8_mix = 1;
    int ok = write_gguf(path, &s1) == 0 &&
             last_logits(path, once, err, sizeof err) &&
             write_gguf(path, &s3) == 0 &&
             last_logits(path, plain, err, sizeof err) &&
             write_gguf(path, &s2) == 0 &&
             last_logits(path, twice, err, sizeof err);
    q8_mix = 0;
    CHECK(ok, "a looped model of one layer: no logits (%s)", err);
    if (!ok)
        return;
    double loop = 0, norm = 0, mag = 0;
    for (uint32_t v = 0; v < NV; v++) {
        CHECK(isfinite(twice[v]), "a looped model's logit %u is %g", v,
              twice[v]);
        mag = fmax(mag, fabs((double)twice[v]));
        loop = fmax(loop, fabs((double)plain[v] - once[v]));
        norm = fmax(norm, fabs((double)twice[v] - plain[v]));
    }
    CHECK(mag > 0 && loop > 1e-3 * mag,
          "two loops give one loop's logits (%g apart, largest %g)", loop, mag);
    CHECK(norm > 1e-3 * mag,
          "the norm between two loops changes nothing (%g, largest %g)", norm,
          mag);
    struct janas_llm_options o = {.cache_bytes = 64u << 20,
                                  .n_ctx = 64,
                                  .compute_cpus = cpus,
                                  .n_compute = 2,
                                  .io_cpus = cpus,
                                  .n_io = 1};
    struct janas_llm_model *m = janas_llm_model_load(path, &o, err, sizeof err);
    ok = m != NULL;
    for (uint32_t j = 0; ok && j < 4; j++)
        ok = janas_llm_model_forward(m, tok + j, 1, j, one, 0) == 0;
    CHECK(ok && !memcmp(one, twice, sizeof one),
          "a looped model: a block's logits differ from its tokens' one by "
          "one");
    if (m)
        janas_llm_model_free(m);
}

/* Spark-X (spark2_5): the queries, keys and values fused in one matrix give
   the logits of the same weights in three (jns_gguf.c split_qkv), a gate a
   head on the attention's output is read (16 numbers a token where
   Muse-Glimmer's has one for each output), and a block gives its tokens'
   logits one by one past the window of two positions. */
static void spark_case(const char *path)
{
    static float fused[NV], three[NV], one[NV];
    static const int cpus[2] = {0, 1};
    static const int32_t tok[4] = {1, 7, 3, 300};
    static const char *const keys[] = {
        "attention.sliding_window=u:2", "attention.sliding_window_pattern=b:1",
        "rope.dimension_count=u:16",    "rope.dimension_count_swa=u:64",
        "rope.freq_base_swa=f:10000",   NULL};
    struct shape s = {"spark2_5", 4, 2, Q8_0, Q8_0, 0, 0, 0, keys};
    char err[512] = "";
    q8_mix = 1;
    int ok =
        write_gguf(path, &s) == 0 && last_logits(path, fused, err, sizeof err);
    spark_split = 1;
    ok = ok && write_gguf(path, &s) == 0 &&
         last_logits(path, three, err, sizeof err);
    spark_split = 0;
    ok = ok && write_gguf(path, &s) == 0;
    q8_mix = 0;
    CHECK(ok, "a Spark-X of one layer: no logits (%s)", err);
    if (!ok)
        return;
    double mag = 0;
    for (uint32_t v = 0; v < NV; v++) {
        CHECK(isfinite(fused[v]), "a Spark-X's logit %u is %g", v, fused[v]);
        mag = fmax(mag, fabs((double)fused[v]));
    }
    CHECK(mag > 0 && !memcmp(fused, three, sizeof fused),
          "q, k and v fused in one matrix: not the logits of the three "
          "(largest %g)",
          mag);
    struct janas_llm_options o = {.cache_bytes = 64u << 20,
                                  .n_ctx = 64,
                                  .compute_cpus = cpus,
                                  .n_compute = 2,
                                  .io_cpus = cpus,
                                  .n_io = 1};
    struct janas_llm_model *m = janas_llm_model_load(path, &o, err, sizeof err);
    ok = m != NULL;
    for (uint32_t j = 0; ok && j < 4; j++)
        ok = janas_llm_model_forward(m, tok + j, 1, j, one, 0) == 0;
    CHECK(ok && !memcmp(one, fused, sizeof one),
          "a Spark-X: a block's logits differ from its tokens' one by one");
    if (m)
        janas_llm_model_free(m);
}

/* K2-Horizon (k2-horizon): a dense file that says its count of experts, 0,
   is read; its norms by groups (two slices of the width, each by its own
   root mean square) give other logits than one norm over the whole width,
   and a block its tokens' logits one by one. */
static void k2_case(const char *path)
{
    static float two[NV], whole[NV], one[NV];
    static const int cpus[2] = {0, 1};
    static const int32_t tok[4] = {1, 7, 3, 300};
    static const char *const g2[] = {"expert_count=u:0",
                                     "expert_used_count=u:0",
                                     "attention.group_norm_groups=u:2", NULL};
    static const char *const g1[] = {"expert_count=u:0",
                                     "expert_used_count=u:0",
                                     "attention.group_norm_groups=u:1", NULL};
    struct shape s = {"k2-horizon", 4, 2, Q8_0, Q8_0, 0, 0, 0, g1};
    char err[512] = "";
    q8_mix = 1;
    int ok =
        write_gguf(path, &s) == 0 && last_logits(path, whole, err, sizeof err);
    s.extra = g2;
    ok = ok && write_gguf(path, &s) == 0 &&
         last_logits(path, two, err, sizeof err);
    q8_mix = 0;
    CHECK(ok, "a K2-Horizon of one layer: no logits (%s)", err);
    if (!ok)
        return;
    double mag = 0, apart = 0;
    for (uint32_t v = 0; v < NV; v++) {
        CHECK(isfinite(two[v]), "a K2-Horizon's logit %u is %g", v, two[v]);
        mag = fmax(mag, fabs((double)two[v]));
        apart = fmax(apart, fabs((double)two[v] - whole[v]));
    }
    CHECK(mag > 0 && apart > 1e-3 * mag,
          "norms by two groups give the logits of one norm (%g apart, "
          "largest %g)",
          apart, mag);
    struct janas_llm_options o = {.cache_bytes = 64u << 20,
                                  .n_ctx = 64,
                                  .compute_cpus = cpus,
                                  .n_compute = 2,
                                  .io_cpus = cpus,
                                  .n_io = 1};
    struct janas_llm_model *m = janas_llm_model_load(path, &o, err, sizeof err);
    ok = m != NULL;
    for (uint32_t j = 0; ok && j < 4; j++)
        ok = janas_llm_model_forward(m, tok + j, 1, j, one, 0) == 0;
    CHECK(ok && !memcmp(one, two, sizeof one),
          "a K2-Horizon: a block's logits differ from its tokens' one by one");
    if (m)
        janas_llm_model_free(m);
}

/* K2-Horizon's mixture (MoVA): a file with experts is read by the
   mixture's row - an output gate, a shared expert, the values routed
   (model_mova.c). The toy takes both its feed-forward experts, so the bias
   of the choice moves only which two of the four value experts a token
   takes: the logits must move with it, and a block must give its tokens'
   logits one by one. */
static void mova_case(const char *path)
{
    static float low[NV], high[NV], one[NV];
    static const int cpus[2] = {0, 1};
    static const int32_t tok[4] = {1, 7, 3, 300};
    static const char *const keys[] = {"expert_weights_norm=u:1",
                                       "expert_weights_scale=f:2.5",
                                       "expert_gating_func=u:2",
                                       "attention.value_expert_count=u:4",
                                       "attention.value_expert_used_count=u:2",
                                       "attention.group_norm_groups=u:2",
                                       NULL};
    struct shape s = {"k2-horizon", 4, 2, Q8_0, Q8_0, 2, 0, 0, keys};
    char err[512] = "";
    q8_mix = 1;
    bias_value = 20.f; /* the experts with the largest bias: the last two */
    int ok =
        write_gguf(path, &s) == 0 && last_logits(path, high, err, sizeof err);
    bias_value = -20.f; /* ... and the first two */
    ok = ok && write_gguf(path, &s) == 0 &&
         last_logits(path, low, err, sizeof err);
    CHECK(ok, "a K2-Horizon mixture of one layer: no logits (%s)", err);
    if (!ok) {
        q8_mix = 0, bias_value = 1.f;
        return;
    }
    double mag = 0, apart = 0;
    for (uint32_t v = 0; v < NV; v++) {
        CHECK(isfinite(low[v]) && isfinite(high[v]),
              "a K2-Horizon mixture's logit %u is %g, %g", v, low[v], high[v]);
        mag = fmax(mag, fabs((double)low[v]));
        apart = fmax(apart, fabs((double)low[v] - high[v]));
    }
    CHECK(mag > 0 && apart > 1e-3 * mag,
          "other value experts chosen, the same logits (%g apart, largest "
          "%g)",
          apart, mag);
    struct janas_llm_options o = {.cache_bytes = 64u << 20,
                                  .n_ctx = 64,
                                  .compute_cpus = cpus,
                                  .n_compute = 2,
                                  .io_cpus = cpus,
                                  .n_io = 1};
    struct janas_llm_model *m = janas_llm_model_load(path, &o, err, sizeof err);
    ok = m != NULL;
    for (uint32_t j = 0; ok && j < 4; j++)
        ok = janas_llm_model_forward(m, tok + j, 1, j, one, 0) == 0;
    CHECK(ok && !memcmp(one, low, sizeof one),
          "a K2-Horizon mixture: a block's logits differ from its tokens' "
          "one by one (%s)",
          err);
    if (m)
        janas_llm_model_free(m);
    q8_mix = 0, bias_value = 1.f;
}

/* Hunyuan's dense models (hunyuan-dense): Qwen3's tensors, the heads'
   norms after the rotation. With norm weights that differ the order shows:
   the same file under Qwen3's name gives other logits; and a block gives
   its tokens' logits one by one. */
static void hunyuan_case(const char *path)
{
    static float after[NV], before[NV], one[NV];
    static const int cpus[2] = {0, 1};
    static const int32_t tok[4] = {1, 7, 3, 300};
    struct shape s = {"hunyuan-dense", 4, 2, Q8_0, Q8_0, 0, 0, 0, NULL};
    struct shape q = s;
    q.arch = "qwen3";
    char err[512] = "";
    q8_mix = 1, head_norm_vary = 1;
    int ok = write_gguf(path, &q) == 0 &&
             last_logits(path, before, err, sizeof err) &&
             write_gguf(path, &s) == 0 &&
             last_logits(path, after, err, sizeof err);
    q8_mix = 0, head_norm_vary = 0;
    CHECK(ok, "a Hunyuan dense model of one layer: no logits (%s)", err);
    if (!ok)
        return;
    double mag = 0, apart = 0;
    for (uint32_t v = 0; v < NV; v++) {
        CHECK(isfinite(after[v]), "a Hunyuan's logit %u is %g", v, after[v]);
        mag = fmax(mag, fabs((double)after[v]));
        apart = fmax(apart, fabs((double)after[v] - before[v]));
    }
    CHECK(mag > 0 && apart > 1e-3 * mag,
          "the heads' norms after the rotation give the logits of the norms "
          "before it (%g apart, largest %g)",
          apart, mag);
    struct janas_llm_options o = {.cache_bytes = 64u << 20,
                                  .n_ctx = 64,
                                  .compute_cpus = cpus,
                                  .n_compute = 2,
                                  .io_cpus = cpus,
                                  .n_io = 1};
    struct janas_llm_model *m = janas_llm_model_load(path, &o, err, sizeof err);
    ok = m != NULL;
    for (uint32_t j = 0; ok && j < 4; j++)
        ok = janas_llm_model_forward(m, tok + j, 1, j, one, 0) == 0;
    CHECK(ok && !memcmp(one, after, sizeof one),
          "a Hunyuan: a block's logits differ from its tokens' one by one");
    if (m)
        janas_llm_model_free(m);
}

/* Granite (granite): Llama's layers, the attention's scores times the
   file's attention.scale. The scale must reach the scores - another scale
   gives other logits (a tiny one: the toy's scores are so large that
   scales near each other pick the same token alone), and no scale said is
   1 / sqrt(head), 0.125 here -
   and a file whose embedding, residual or logit scale is not 1 is
   refused, not read as if it were. */
static void granite_case(const char *path)
{
    static float file[NV], root[NV], said[NV];
    static const char *const tiny[] = {"attention.scale=f:0.000001",
                                       "logit_scale=f:1", NULL};
    static const char *const k8[] = {"attention.scale=f:0.125", NULL};
    static const char *const bad[3][2] = {{"embedding_scale=f:12", NULL},
                                          {"residual_scale=f:0.22", NULL},
                                          {"logit_scale=f:8", NULL}};
    struct shape s = {"granite", 4, 2, Q8_0, Q8_0, 0, 0, 0, tiny};
    char err[512] = "";
    q8_mix = 1;
    int ok =
        write_gguf(path, &s) == 0 && last_logits(path, file, err, sizeof err);
    s.extra = NULL;
    ok = ok && write_gguf(path, &s) == 0 &&
         last_logits(path, root, err, sizeof err);
    s.extra = k8;
    ok = ok && write_gguf(path, &s) == 0 &&
         last_logits(path, said, err, sizeof err);
    CHECK(ok, "a Granite of one layer: no logits (%s)", err);
    if (ok) {
        double mag = 0, apart = 0;
        for (uint32_t v = 0; v < NV; v++) {
            CHECK(isfinite(file[v]), "a Granite's logit %u is %g", v, file[v]);
            mag = fmax(mag, fabs((double)file[v]));
            apart = fmax(apart, fabs((double)file[v] - root[v]));
        }
        CHECK(mag > 0 && apart > 1e-3 * mag,
              "a Granite's attention.scale does not reach the scores (%g "
              "apart, largest %g)",
              apart, mag);
        CHECK(!memcmp(root, said, sizeof root),
              "a Granite with no scale said is not one with 1 / sqrt(head)");
    }
    for (int i = 0; i < 3; i++) {
        s.extra = bad[i];
        err[0] = 0;
        CHECK(write_gguf(path, &s) == 0 && !opens(path, err, sizeof err) &&
                  strstr(err, "scale"),
              "a Granite with %s was not refused (%s)", bad[i][0], err);
    }
    /* its switch for the rotation: off is another model, on is this one */
    static const char *const no_rot[] = {"rope.scaling.finetuned=t:0", NULL};
    static const char *const rot[] = {"rope.scaling.finetuned=t:1", NULL};
    s.extra = no_rot, err[0] = 0;
    CHECK(write_gguf(path, &s) == 0 && !opens(path, err, sizeof err) &&
              strstr(err, "rotation"),
          "a Granite without the rotation was not refused (%s)", err);
    s.extra = rot;
    CHECK(write_gguf(path, &s) == 0 &&
              last_logits(path, said, err, sizeof err) &&
              !memcmp(root, said, sizeof root),
          "a Granite that says its rotation is on is not the plain one (%s)",
          err);
    q8_mix = 0;
}

/* Flint (flint): Qwen3's attention with a sink a head in its softmax, a
   mixture of MiniCPM5's kind whose files have no bias for the choice. One
   layer of 8 experts: it opens and a block gives its tokens' logits one by
   one; the sinks reach the attention - sinks far above every score leave
   it nothing, and the logits are others than with sinks far below, which
   add nothing; and a file whose rotated layers are not its windowed ones
   is refused, not read with the rotation where the windows are. */
static void flint_case(const char *path)
{
    static float low[NV], high[NV], one[NV];
    static const int cpus[2] = {0, 1};
    static const int32_t tok[4] = {1, 7, 3, 300};
    static const char *const keys[] = {"attention.sliding_window_pattern=b:0",
                                       "attention.sliding_window=u:8",
                                       "attention.rope_pattern=b:0",
                                       "expert_weights_norm=t:1",
                                       "expert_weights_scale=f:1",
                                       NULL};
    static const char *const other[] = {"attention.sliding_window_pattern=b:0",
                                        "attention.sliding_window=u:8",
                                        "attention.rope_pattern=b:1",
                                        "expert_weights_norm=t:1",
                                        "expert_weights_scale=f:1",
                                        NULL};
    struct shape s = {"flint", 4, 2, Q8_0, Q8_0, 8, 0, 0, keys};
    char err[512] = "";
    q8_mix = 1;
    sink_value = -1e4f;
    int ok =
        write_gguf(path, &s) == 0 && last_logits(path, low, err, sizeof err);
    CHECK(ok, "a Flint of one layer: no logits (%s)", err);
    if (ok) {
        struct janas_llm_options o = {.cache_bytes = 64u << 20,
                                      .n_ctx = 64,
                                      .compute_cpus = cpus,
                                      .n_compute = 2,
                                      .io_cpus = cpus,
                                      .n_io = 1};
        struct janas_llm_model *m =
            janas_llm_model_load(path, &o, err, sizeof err);
        int fw = m != NULL;
        for (uint32_t j = 0; fw && j < 4; j++)
            fw = janas_llm_model_forward(m, tok + j, 1, j, one, 0) == 0;
        CHECK(fw && !memcmp(one, low, sizeof one),
              "a Flint: a block's logits differ from its tokens' one by one");
        if (m)
            janas_llm_model_free(m);
    }
    sink_value = 1e4f;
    ok = ok && write_gguf(path, &s) == 0 &&
         last_logits(path, high, err, sizeof err);
    if (ok) {
        double mag = 0, apart = 0;
        for (uint32_t v = 0; v < NV; v++) {
            CHECK(isfinite(low[v]) && isfinite(high[v]),
                  "a Flint's logit %u is %g, %g", v, low[v], high[v]);
            mag = fmax(mag, fabs((double)low[v]));
            apart = fmax(apart, fabs((double)low[v] - high[v]));
        }
        CHECK(mag > 0 && apart > 1e-3 * mag,
              "a Flint's sinks do not reach the attention (%g apart, "
              "largest %g)",
              apart, mag);
    }
    s.extra = other, err[0] = 0;
    CHECK(write_gguf(path, &s) == 0 && !opens(path, err, sizeof err),
          "a Flint that rotates a layer without a window was not refused");
    sink_value = 0, q8_mix = 0;
}

/* the logits after each of four tokens, one call a token: 1 or 0 */
static int step_logits(const char *path, float out[4][NV], char *err,
                       size_t len)
{
    static const int cpus[2] = {0, 1};
    static const int32_t tok[4] = {1, 7, 3, 300};
    struct janas_llm_options o = {.cache_bytes = 64u << 20,
                                  .n_ctx = 64,
                                  .compute_cpus = cpus,
                                  .n_compute = 2,
                                  .io_cpus = cpus,
                                  .n_io = 1};
    struct janas_llm_model *m = janas_llm_model_load(path, &o, err, len);
    int ok = m != NULL;
    for (uint32_t j = 0; ok && j < 4; j++)
        ok = janas_llm_model_forward(m, tok + j, 1, j, out[j], 0) == 0;
    if (m)
        janas_llm_model_free(m);
    return ok;
}

/* Microsoft's Phi (phi3): Llama's dense layers from a file with no output
   matrix (the embeddings'), the queries, keys and values in one matrix,
   the feed-forward's gate and up in one, and two sets of rotation factors.
   One layer: it opens; both sets and the magnitude are read; the factors
   are chosen by the positions a pass reaches - with an original context of
   2 positions, the first two tokens take the short ones, the third and
   fourth the long - and within the original context a block gives its
   tokens' logits one by one. */
static void phi_case(const char *path)
{
    static float one[NV], blk[NV];
    static const int cpus[2] = {0, 1};
    static const int32_t tok[4] = {1, 7, 3, 300};
    static const char *const keys[] = {
        "rope.scaling.original_context_length=u:2",
        "rope.scaling.attn_factor=f:1.5", NULL};
    struct shape s = {"phi3", 4, 2, Q8_0, Q8_0, 0, 0, 0, keys};
    char err[512] = "";
    q8_mix = 1;
    rope_long_value = 3.f;
    int ok =
        write_gguf(path, &s) == 0 && last_logits(path, blk, err, sizeof err);
    CHECK(ok, "a Phi of one layer: no logits (%s)", err);
    for (uint32_t v = 0; ok && v < NV; v++)
        CHECK(isfinite(blk[v]), "a Phi's logit %u is %g", v, blk[v]);
    struct janas_llm_options o = {.cache_bytes = 64u << 20,
                                  .n_ctx = 64,
                                  .compute_cpus = cpus,
                                  .n_compute = 2,
                                  .io_cpus = cpus,
                                  .n_io = 1};
    struct janas_llm_model *m =
        ok ? janas_llm_model_load(path, &o, err, sizeof err) : NULL;
    CHECK(!ok || m, "a Phi does not open again: %s", err);
    if (m) {
        CHECK(m->phi_long && m->phi_short && m->phi_long != m->phi_short &&
                  m->phi_long[0] == 3.f && m->phi_short[0] == 1.f &&
                  m->phi_orig == 2,
              "a Phi's two sets of rotation factors were not read");
        CHECK(m->rope_mscale == 1.5f, "a Phi's rotation magnitude is %g",
              (double)m->rope_mscale);
        /* token by token: the sequence is within the original context for
           two tokens, then past it */
        int fw = 1;
        for (uint32_t j = 0; fw && j < 4; j++) {
            fw = janas_llm_model_forward(m, tok + j, 1, j, one, 0) == 0;
            CHECK(!fw || m->rope_freqs == (j < 2 ? m->phi_short : m->phi_long),
                  "a Phi: token %u turned by the %s factors", j,
                  m->rope_freqs == m->phi_long ? "long" : "short");
        }
        CHECK(fw, "a Phi: a token's pass failed");
        /* (the block above reached past it: the long factors for all four,
           the tokens' short ones for the first two - other logits) */
        janas_llm_model_free(m);
    }
    /* a sequence that stays within the original context: a block gives
       its tokens' logits one by one */
    static const char *const within[] = {
        "rope.scaling.original_context_length=u:16", NULL};
    s.extra = within;
    static float tk[4][NV];
    ok = ok && write_gguf(path, &s) == 0 &&
         last_logits(path, blk, err, sizeof err) &&
         step_logits(path, tk, err, sizeof err);
    CHECK(ok && !memcmp(blk, tk[3], sizeof blk),
          "a Phi: a block's logits differ from its tokens' one by one");
    rope_long_value = 1.f;
    q8_mix = 0;
}

/* Google's Gemma 3: Gemma 4's norms after each part, on one geometry of
   heads, from a file that names no pattern of windows and no output
   matrix. One layer: it opens; the layer sees the window (the first five
   of every six do), on a rotation base of 10,000 where the file says none;
   the full layers' angles are divided by the file's linear factor; a block
   gives its tokens' logits one by one. */
static void gemma3_case(const char *path)
{
    static float blk[NV], tk[4][NV];
    static const int cpus[2] = {0, 1};
    static const char *const keys[] = {"attention.sliding_window=u:2",
                                       "rope.scaling.type=s:linear",
                                       "rope.scaling.factor=f:8", NULL};
    struct shape s = {"gemma3", 4, 2, Q8_0, Q8_0, 0, 0, 0, keys};
    char err[512] = "";
    q8_mix = 1;
    int ok = write_gguf(path, &s) == 0 &&
             last_logits(path, blk, err, sizeof err) &&
             step_logits(path, tk, err, sizeof err);
    CHECK(ok, "a Gemma 3 of one layer: no logits (%s)", err);
    for (uint32_t v = 0; ok && v < NV; v++)
        CHECK(isfinite(blk[v]), "a Gemma 3's logit %u is %g", v, blk[v]);
    CHECK(!ok || !memcmp(blk, tk[3], sizeof blk),
          "a Gemma 3: a block's logits differ from its tokens' one by one");
    struct janas_llm_options o = {.cache_bytes = 64u << 20,
                                  .n_ctx = 64,
                                  .compute_cpus = cpus,
                                  .n_compute = 2,
                                  .io_cpus = cpus,
                                  .n_io = 1};
    struct janas_llm_model *m =
        ok ? janas_llm_model_load(path, &o, err, sizeof err) : NULL;
    CHECK(!ok || m, "a Gemma 3 does not open again: %s", err);
    if (m) {
        CHECK(m->layers[0].swa && m->window == 2,
              "a Gemma 3's first layer does not see the window (window %u)",
              m->window);
        CHECK(m->rope_base_swa == 10000.0f,
              "a Gemma 3's window layers turn on a base of %g",
              (double)m->rope_base_swa);
        CHECK(m->rope_freqs && m->rope_freqs[0] == 8.0f &&
                  m->rope_freqs[m->n_rot / 2 - 1] == 8.0f,
              "a Gemma 3's full layers' angles are not divided by the "
              "file's factor");
        janas_llm_model_free(m);
    }
    q8_mix = 0;
}

/* OpenAI's gpt-oss: Llama's attention with a bias on its four products
   and a sink a head, a window in the even layers though the file names no
   pattern, a mixture whose router and experts have biases and an
   activation of their own. One layer of 8 experts: it opens; a block gives
   its tokens' logits one by one; the biases reach the logits (twice the
   biases, other logits). Its sinks are Flint's (above, and
   test_attention.c): here the experts' output is so much larger than the
   attention's that a sink does not show. */
static void gpt_oss_case(const char *path)
{
    static float one_b[NV], two_b[NV], one[NV];
    static const int cpus[2] = {0, 1};
    static const int32_t tok[4] = {1, 7, 3, 300};
    static const char *const keys[] = {"attention.sliding_window=u:8", NULL};
    struct shape s = {"gpt-oss", 4, 2, Q8_0, Q8_0, 8, 0, 0, keys};
    char err[512] = "";
    q8_mix = 1;
    bias_value = 0.05f;
    sink_value = -1e4f;
    int ok =
        write_gguf(path, &s) == 0 && last_logits(path, one_b, err, sizeof err);
    CHECK(ok, "a gpt-oss of one layer: no logits (%s)", err);
    if (ok) {
        struct janas_llm_options o = {.cache_bytes = 64u << 20,
                                      .n_ctx = 64,
                                      .compute_cpus = cpus,
                                      .n_compute = 2,
                                      .io_cpus = cpus,
                                      .n_io = 1};
        struct janas_llm_model *m =
            janas_llm_model_load(path, &o, err, sizeof err);
        int fw = m != NULL;
        for (uint32_t j = 0; fw && j < 4; j++)
            fw = janas_llm_model_forward(m, tok + j, 1, j, one, 0) == 0;
        CHECK(fw && !memcmp(one, one_b, sizeof one),
              "a gpt-oss: a block's logits differ from its tokens' one by "
              "one");
        if (m)
            janas_llm_model_free(m);
    }
    double mag = 0;
    for (uint32_t v = 0; ok && v < NV; v++) {
        CHECK(isfinite(one_b[v]), "a gpt-oss's logit %u is %g", v, one_b[v]);
        mag = fmax(mag, fabs((double)one_b[v]));
    }
    bias_value = 0.1f;
    if (ok && write_gguf(path, &s) == 0 &&
        last_logits(path, two_b, err, sizeof err)) {
        double apart = 0;
        for (uint32_t v = 0; v < NV; v++)
            apart = fmax(apart, fabs((double)one_b[v] - two_b[v]));
        CHECK(mag > 0 && apart > 1e-3 * mag,
              "a gpt-oss's biases do not reach the logits (%g apart, "
              "largest %g)",
              apart, mag);
    } else {
        CHECK(!ok, "a gpt-oss with other biases: no logits (%s)", err);
    }
    sink_value = 0, q8_mix = 0, bias_value = 1.f;
}

/* DeepSeek-V2's layers (deepseek2: Z.ai's GLM-4.7-Flash): the attention
   from a latent in every layer, with no gate a head, before a mixture of
   8 experts. One layer: it opens, the tokens before are seen - the last of
   four gives other logits than the same token alone - and a block gives
   its tokens' logits one by one. */
static void deepseek2_case(const char *path)
{
    static float blk[NV], one[NV], alone[NV];
    static const int cpus[2] = {0, 1};
    static const int32_t tok[4] = {1, 7, 3, 300};
    static const char *const keys[] = {
        "attention.key_length_mla=u:128", "attention.value_length_mla=u:64",
        "attention.kv_lora_rank=u:256",   "attention.q_lora_rank=u:256",
        "rope.dimension_count=u:32",      "expert_weights_norm=t:1",
        "expert_weights_scale=f:1.8",     NULL};
    struct shape s = {"deepseek2", 4, 1, Q8_0, Q8_0, 8, 0, 0, keys};
    struct janas_llm_options o = {.cache_bytes = 64u << 20,
                                  .n_ctx = 64,
                                  .compute_cpus = cpus,
                                  .n_compute = 2,
                                  .io_cpus = cpus,
                                  .n_io = 1};
    char err[512] = "";
    q8_mix = 1;
    int ok =
        write_gguf(path, &s) == 0 && last_logits(path, blk, err, sizeof err);
    struct janas_llm_model *m =
        ok ? janas_llm_model_load(path, &o, err, sizeof err) : NULL;
    ok = ok && m != NULL;
    for (uint32_t j = 0; ok && j < 4; j++)
        ok = janas_llm_model_forward(m, tok + j, 1, j, one, 0) == 0;
    if (m)
        janas_llm_model_free(m);
    m = ok ? janas_llm_model_load(path, &o, err, sizeof err) : NULL;
    ok = ok && m && janas_llm_model_forward(m, tok + 3, 1, 0, alone, 0) == 0;
    if (m)
        janas_llm_model_free(m);
    q8_mix = 0;
    CHECK(ok, "a DeepSeek-V2 layer: no logits (%s)", err);
    if (!ok)
        return;
    for (uint32_t v = 0; v < NV; v++)
        CHECK(isfinite(blk[v]), "a DeepSeek-V2 layer's logit %u is %g", v,
              blk[v]);
    CHECK(!memcmp(one, blk, sizeof one),
          "a DeepSeek-V2 layer: a block's logits differ from its tokens' one "
          "by one");
    CHECK(memcmp(alone, blk, sizeof alone) != 0,
          "a DeepSeek-V2 layer does not see the tokens before");
}

/* Ling 3.0 (bailingmoe3), its two kinds of layer one at a time, each before
   a mixture of 8 experts in 4 groups.
   The recurrent kind: the state carries - the last of four tokens gives
   other logits than the same token alone - a block gives its tokens'
   logits one by one (the state, the convolutions' and the log from call
   to call), and the decay reaches the state: another lower bound gives
   other logits at the fourth token and the same at the first, where the
   state is empty.
   The attention from a latent: the tokens before are seen, and a block
   gives its tokens' logits one by one (the keys and values in the cache). */
static void ling_case(const char *path, int attn)
{
    static float blk[NV], one[NV], alone[NV], other[NV], first[2][NV];
    static const int cpus[2] = {0, 1};
    static const int32_t tok[4] = {1, 7, 3, 300};
    static const char *const rec[] = {"attention.head_count_kv=a:0",
                                      "ssm.conv_kernel=u:4",
                                      "kda.head_dim=u:64",
                                      "kda.gate_lower_bound=f:-5",
                                      "attention.key_length_mla=u:128",
                                      "attention.value_length_mla=u:64",
                                      "attention.kv_lora_rank=u:256",
                                      "attention.q_lora_rank=u:256",
                                      "rope.dimension_count=u:32",
                                      "expert_weights_norm=t:1",
                                      "expert_weights_scale=f:2.5",
                                      "expert_group_count=u:4",
                                      "expert_group_used_count=u:2",
                                      NULL};
    static const char *keys[14];
    size_t nk = 0;
    for (; rec[nk]; nk++)
        keys[nk] = rec[nk];
    keys[nk] = NULL;
    if (attn)
        keys[0] = "attention.head_count_kv=a:1";
    struct shape s = {"bailingmoe3", 4, 4, Q8_0, Q8_0, 8, 0, 0, keys};
    struct janas_llm_options o = {.cache_bytes = 64u << 20,
                                  .n_ctx = 64,
                                  .compute_cpus = cpus,
                                  .n_compute = 2,
                                  .io_cpus = cpus,
                                  .n_io = 1};
    char err[512] = "";
    const char *what = attn ? "attention" : "recurrent layer";
    q8_mix = 1, ling_attn = attn;
    int ok =
        write_gguf(path, &s) == 0 && last_logits(path, blk, err, sizeof err);
    struct janas_llm_model *m =
        ok ? janas_llm_model_load(path, &o, err, sizeof err) : NULL;
    ok = ok && m != NULL;
    for (uint32_t j = 0; ok && j < 4; j++) {
        ok = janas_llm_model_forward(m, tok + j, 1, j, one, 0) == 0;
        if (j == 0)
            memcpy(first[0], one, sizeof one);
    }
    if (m)
        janas_llm_model_free(m);
    m = ok ? janas_llm_model_load(path, &o, err, sizeof err) : NULL;
    ok = ok && m && janas_llm_model_forward(m, tok + 3, 1, 0, alone, 0) == 0;
    if (m)
        janas_llm_model_free(m);
    CHECK(ok, "a Ling's %s: no logits (%s)", what, err);
    if (ok) {
        double mag = 0, apart = 0;
        for (uint32_t v = 0; v < NV; v++) {
            CHECK(isfinite(blk[v]), "a Ling's logit %u is %g", v, blk[v]);
            mag = fmax(mag, fabs((double)blk[v]));
            apart = fmax(apart, fabs((double)blk[v] - alone[v]));
        }
        CHECK(!memcmp(blk, one, sizeof blk),
              "a Ling's %s: a block's logits differ from its tokens' one by "
              "one",
              what);
        CHECK(mag > 0 && apart > 1e-4 * mag,
              "a Ling's %s does not see the tokens before (%g apart, largest "
              "%g)",
              what, apart, mag);
    }
    if (ok && !attn) { /* the decay's bound */
        keys[3] = "kda.gate_lower_bound=f:-0.01";
        ok = write_gguf(path, &s) == 0 &&
             last_logits(path, other, err, sizeof err);
        m = ok ? janas_llm_model_load(path, &o, err, sizeof err) : NULL;
        ok = ok && m && janas_llm_model_forward(m, tok, 1, 0, first[1], 0) == 0;
        if (m)
            janas_llm_model_free(m);
        double mag = 0, apart = 0;
        for (uint32_t v = 0; ok && v < NV; v++) {
            mag = fmax(mag, fabs((double)blk[v]));
            apart = fmax(apart, fabs((double)blk[v] - other[v]));
        }
        CHECK(ok && apart > 1e-4 * mag,
              "a Ling's decay does not reach the state (%g apart, largest "
              "%g; %s)",
              apart, mag, err);
        CHECK(ok && !memcmp(first[0], first[1], sizeof first[0]),
              "a Ling's decay changes the first token, whose state is empty");
        /* a bound that is not negative is no decay at all: refused */
        keys[3] = "kda.gate_lower_bound=f:0.5";
        err[0] = 0;
        CHECK(write_gguf(path, &s) == 0 && !opens(path, err, sizeof err),
              "a Ling with a positive bound of the decay was not refused");
    }
    q8_mix = 0, ling_attn = 0;
}

/* LFM3 (lfm3): a layer that is a short convolution with a state
   (model_sconv.c). The toy has that layer alone, so a token's logits
   depend on the tokens before only through the state: the last of four
   tokens must give other logits than the same token alone, and a block
   its tokens' logits one by one - the state carried from call to call. */
static void lfm_case(const char *path, const char *arch)
{
    static float four[NV], alone[NV], one[NV];
    static const int cpus[2] = {0, 1};
    static const int32_t tok[4] = {1, 7, 3, 300};
    static const char *const keys3[] = {
        "attention.head_count_kv=a:0", "attention.sliding_window_pattern=b:0",
        "attention.sliding_window=u:2", "shortconv.l_cache=u:3", NULL};
    /* LFM2: no windows, the output's norm under its other name */
    static const char *const keys2[] = {"attention.head_count_kv=a:0",
                                        "shortconv.l_cache=u:3", NULL};
    struct shape s = {arch, 4, 2, Q8_0, Q8_0, 0, 0, 0, keys3};
    if (!strcmp(arch, "lfm2"))
        s.extra = keys2;
    char err[512] = "";
    q8_mix = 1;
    int ok =
        write_gguf(path, &s) == 0 && last_logits(path, four, err, sizeof err);
    q8_mix = 0;
    CHECK(ok, "an LFM3 of one layer: no logits (%s)", err);
    if (!ok)
        return;
    struct janas_llm_options o = {.cache_bytes = 64u << 20,
                                  .n_ctx = 64,
                                  .compute_cpus = cpus,
                                  .n_compute = 2,
                                  .io_cpus = cpus,
                                  .n_io = 1};
    struct janas_llm_model *m = janas_llm_model_load(path, &o, err, sizeof err);
    ok = m != NULL && janas_llm_model_forward(m, tok + 3, 1, 0, alone, 0) == 0;
    for (uint32_t j = 0; ok && j < 4; j++)
        ok = janas_llm_model_forward(m, tok + j, 1, j, one, 0) == 0;
    CHECK(ok, "an LFM3 of one layer: its tokens one by one failed (%s)", err);
    if (m)
        janas_llm_model_free(m);
    if (!ok)
        return;
    double mag = 0, apart = 0;
    for (uint32_t v = 0; v < NV; v++) {
        CHECK(isfinite(four[v]), "an LFM3's logit %u is %g", v, four[v]);
        mag = fmax(mag, fabs((double)four[v]));
        apart = fmax(apart, fabs((double)four[v] - alone[v]));
    }
    CHECK(mag > 0 && apart > 1e-3 * mag,
          "the convolution's state changes nothing (%g apart, largest %g)",
          apart, mag);
    CHECK(!memcmp(one, four, sizeof one),
          "an LFM3: a block's logits differ from its tokens' one by one");
}

/* ---- JNS files: a mixture of experts written here as a GGUF, made a JNS
   by gguf2jns (beside this program), then its tables changed and their
   checksums made again ---- */

static uint8_t *slurp(const char *path, size_t *n)
{
    FILE *f = fopen(path, "rb");
    if (!f)
        return NULL;
    fseek(f, 0, SEEK_END);
    long len = ftell(f);
    fseek(f, 0, SEEK_SET);
    uint8_t *p = len > 0 ? malloc((size_t)len) : NULL;
    if (p && fread(p, 1, (size_t)len, f) != (size_t)len) {
        free(p);
        p = NULL;
    }
    fclose(f);
    *n = (size_t)len;
    return p;
}

static int spill(const char *path, const uint8_t *p, size_t n)
{
    FILE *f = fopen(path, "wb");
    int ok = f && fwrite(p, 1, n, f) == n;
    if (f)
        ok &= fclose(f) == 0;
    return ok ? 0 : -1;
}

/* the checksums of a JNS image made again after its tables changed */
static void resum(uint8_t *img)
{
    struct janas_jns_header *h = (struct janas_jns_header *)img;
    uint64_t slots = (uint64_t)h->n_layer * h->n_expert;
    uint64_t sum = JANAS_FNV_INIT;
    size_t entry = h->version == 2 ? sizeof(struct janas_jns_layer_v2)
                                   : sizeof(struct janas_jns_layer);
    sum = janas_fnv1a(img + h->layer_table_offset, h->n_layer * entry, sum);
    sum = janas_fnv1a(img + h->expert_table_offset, slots * 8, sum);
    sum = janas_fnv1a(img + h->expert_sums_offset, slots * 8, sum);
    sum = janas_fnv1a(img + h->tensor_dir_offset,
                      h->n_tensor * sizeof(struct janas_jns_tensor), sum);
    h->tables_checksum = sum;
    h->header_checksum = 0;
    h->header_checksum = janas_fnv1a(h, sizeof *h, JANAS_FNV_INIT);
}

/* layer 0's matrices and the bytes of its slot level 1 reads, in either
   version of the table (gguf2jns writes version 2 without planes) */
static struct janas_jns_matrix *mats0(uint8_t *img, uint64_t *level1)
{
    struct janas_jns_header *h = (struct janas_jns_header *)img;
    if (h->version == 2) {
        struct janas_jns_layer_v2 *l =
            (struct janas_jns_layer_v2 *)(img + h->layer_table_offset);
        *level1 = l->slot_bytes;
        return l->m;
    }
    struct janas_jns_layer *l =
        (struct janas_jns_layer *)(img + h->layer_table_offset);
    *level1 = l->level_bytes[0];
    return l->m;
}

static struct janas_jns_tensor *tensor_named(uint8_t *img, const char *name)
{
    struct janas_jns_header *h = (struct janas_jns_header *)img;
    struct janas_jns_tensor *t =
        (struct janas_jns_tensor *)(img + h->tensor_dir_offset);
    for (uint64_t i = 0; i < h->n_tensor; i++)
        if (!strcmp(t[i].name, name))
            return &t[i];
    return NULL;
}

/* an NVFP4R blob of rows x cols at p (its rows zero); its bytes */
static uint64_t nvfp4r_blob(uint8_t *p, uint32_t rows, uint32_t cols)
{
    struct janas_lamq_hdr h = {.magic = LAMQ_MAGIC,
                               .fmt = LAMQ_NVFP4R,
                               .rows = rows,
                               .cols = cols,
                               .row_bytes = cols / 2 + cols / 16,
                               .aux_off = 64,
                               .rows_off = 128};
    h.total_bytes = 128 + (uint64_t)rows * h.row_bytes;
    memset(p, 0, h.total_bytes);
    memcpy(p, &h, sizeof h);
    float one = 1.f;
    memcpy(p + 64, &one, 4);
    memset(p + 68, 1, 16);
    return h.total_bytes;
}

static int jns_opens(const char *path, char *err, size_t len)
{
    struct janas_jns j;
    if (janas_jns_open(path, &j, err, len) != 0)
        return 0;
    janas_jns_close(&j);
    return 1;
}

/* A gpt-oss whose width is no multiple of 256 (320), converted: the rows
   of its experts' gate and up come out in whole groups (512 weights, the
   tail zeros), as the GPU's shaders read them - a row of 2880 MXFP4
   weights ends off a 4-byte word - and the file gives the GGUF's logits
   but for the last group's rounding. */
static void gpt_oss_jns_case(const char *dir)
{
    static float direct[NV], conv[NV];
    static const char *const keys[] = {"attention.sliding_window=u:8", NULL};
    char exe[4096], tool[4200], gg[600], js[600], cmd[6000], err[512] = "";
    ssize_t el = readlink("/proc/self/exe", exe, sizeof exe - 1);
    if (el <= 0)
        return;
    exe[el] = 0;
    *strrchr(exe, '/') = 0;
    snprintf(tool, sizeof tool, "%s/gguf2jns", exe);
    if (access(tool, X_OK) != 0)
        return; /* said by jns_cases */
    snprintf(gg, sizeof gg, "%s/janas-test-oai-%d.gguf", dir, (int)getpid());
    snprintf(js, sizeof js, "%s/janas-test-oai-%d.jns", dir, (int)getpid());
    snprintf(cmd, sizeof cmd, "'%s' '%s' '%s' >/dev/null 2>&1", tool, gg, js);
    struct shape s = {"gpt-oss", 4, 2, Q8_0, Q8_0, 8, 0, 0, keys};
    q8_mix = 1, bias_value = 0.05f, narrow_dm = 320;
    int ok =
        write_gguf(gg, &s) == 0 && last_logits(gg, direct, err, sizeof err);
    CHECK(ok, "a gpt-oss 320 wide: no logits (%s)", err);
    ok = ok && system(cmd) == 0;
    CHECK(ok, "a gpt-oss 320 wide not converted to JNS");
    struct janas_jns j;
    if (ok && janas_jns_open(js, &j, err, sizeof err) == 0) {
        CHECK(j.layers[0].m[JANAS_JNS_GATE].cols == 512 &&
                  j.layers[0].m[JANAS_JNS_UP].cols == 512 &&
                  j.layers[0].m[JANAS_JNS_DOWN].rows == 320,
              "a gpt-oss 320 wide: gate's rows %u wide, up's %u, down of %u "
              "rows (512, 512, 320)",
              j.layers[0].m[JANAS_JNS_GATE].cols,
              j.layers[0].m[JANAS_JNS_UP].cols,
              j.layers[0].m[JANAS_JNS_DOWN].rows);
        janas_jns_close(&j);
    } else {
        CHECK(!ok, "the gpt-oss converted does not open: %s", err);
    }
    if (ok && last_logits(js, conv, err, sizeof err)) {
        double worst = 0, mag = 0;
        for (uint32_t v = 0; v < NV; v++) {
            mag = fmax(mag, fabs((double)direct[v]));
            worst = fmax(worst, fabs((double)direct[v] - conv[v]));
        }
        CHECK(mag > 0 && worst <= 2e-2 * mag,
              "a gpt-oss 320 wide, converted: %g from the GGUF's logits "
              "(largest %g)",
              worst, mag);
    } else {
        CHECK(!ok, "the gpt-oss converted: no logits (%s)", err);
    }
    q8_mix = 0, bias_value = 1.f, narrow_dm = 0;
    remove(gg);
    remove(js);
}

static void jns_cases(const char *dir)
{
    char exe[4096], tool[4200], gg[600], js[600], pj[600], cmd[6000], err[512];
    ssize_t el = readlink("/proc/self/exe", exe, sizeof exe - 1);
    if (el <= 0)
        return;
    exe[el] = 0;
    *strrchr(exe, '/') = 0;
    snprintf(tool, sizeof tool, "%s/gguf2jns", exe);
    if (access(tool, X_OK) != 0) {
        printf("test_model_files: no gguf2jns beside it, JNS cases "
               "skipped\n");
        return;
    }
    snprintf(gg, sizeof gg, "%s/janas-test-moe-%d.gguf", dir, (int)getpid());
    snprintf(js, sizeof js, "%s/janas-test-moe-%d.jns", dir, (int)getpid());
    snprintf(pj, sizeof pj, "%s/janas-test-moe-%d-p.jns", dir, (int)getpid());
    struct shape moe = {"qwen3moe", 4, 2, Q8_0, Q8_0, 4, 0, 0, NULL};
    snprintf(cmd, sizeof cmd, "'%s' '%s' '%s' >/dev/null 2>&1", tool, gg, js);
    if (write_gguf(gg, &moe) != 0 || system(cmd) != 0) {
        CHECK(0, "a mixture of experts not converted to JNS");
        remove(gg);
        return;
    }
    remove(gg);
    size_t n;
    uint8_t *img = slurp(js, &n), *w = img ? malloc(n) : NULL;
    if (!w) {
        CHECK(0, "%s not read", js);
        return;
    }
    err[0] = 0;
    CHECK(opens(js, err, sizeof err), "the mixture made does not open: %s",
          err);
    /* PTQ1_P: its panels hold 8 rows */
    for (int bad = 0; bad < 2; bad++) {
        memcpy(w, img, n);
        uint64_t lv;
        struct janas_jns_matrix *g = &mats0(w, &lv)[JANAS_JNS_GATE];
        g->type = 216;
        g->rows = bad ? 1001 : 1000;
        g->cols = DM;
        g->bytes = (uint64_t)g->rows * (DM / 128 * 28);
        resum(w);
        spill(pj, w, n);
        err[0] = 0;
        int o = jns_opens(pj, err, sizeof err);
        CHECK(o == !bad, "PTQ1_P of %u rows: %s (%s)", g->rows,
              o ? "taken" : "refused", err);
    }
    /* a LookAtMyQuant blob in a resident tensor of a model that is not
       LookAtMyQuant's: its rows the directory's, then one more */
    for (int bad = 0; bad < 2; bad++) {
        memcpy(w, img, n);
        struct janas_jns_tensor *t =
            tensor_named(w, "blk.0.attn_output.weight");
        if (!t) {
            CHECK(0, "no attn_output in the JNS");
            break;
        }
        t->type = JANAS_LAMQ;
        nvfp4r_blob(w + t->offset, (uint32_t)t->dims[1] + (uint32_t)bad,
                    (uint32_t)t->dims[0]);
        resum(w);
        spill(pj, w, n);
        err[0] = 0;
        int o = opens(pj, err, sizeof err);
        CHECK(bad ? !o && strstr(err, "blob") : !strstr(err, "blob"),
              "a resident blob of %s rows: %s (%s)",
              bad ? "more" : "the directory's", o ? "taken" : "refused", err);
    }
    /* LookAtMyQuant's experts: gate and up one blob, down after it; every
       expert's header read at open, the third's of one row too many */
    for (int bad = 0; bad < 2; bad++) {
        memcpy(w, img, n);
        struct janas_jns_header *h = (struct janas_jns_header *)w;
        uint64_t lv;
        struct janas_jns_matrix *mx = mats0(w, &lv);
        uint64_t gate_bytes = 128 + (uint64_t)(2 * FF) * (DM / 2 + DM / 16);
        uint64_t down_at = (gate_bytes + 255) / 256 * 256;
        uint64_t down_bytes = 128 + (uint64_t)DM * (FF / 2 + FF / 16);
        if (down_at + down_bytes > lv) {
            CHECK(0, "LookAtMyQuant's experts do not fit the slot");
            break;
        }
        mx[JANAS_JNS_GATE] = (struct janas_jns_matrix){.type = JANAS_LAMQ,
                                                       .rows = 2 * FF,
                                                       .cols = DM,
                                                       .bytes = gate_bytes};
        mx[JANAS_JNS_UP] = (struct janas_jns_matrix){0};
        mx[JANAS_JNS_DOWN] = (struct janas_jns_matrix){.type = JANAS_LAMQ,
                                                       .rows = DM,
                                                       .cols = FF,
                                                       .offset = down_at,
                                                       .bytes = down_bytes};
        const uint64_t *eo = (const uint64_t *)(w + h->expert_table_offset);
        for (uint32_t e = 0; e < h->n_expert; e++) {
            nvfp4r_blob(w + eo[e], 2 * FF + (bad && e == 2), DM);
            nvfp4r_blob(w + eo[e] + down_at, DM, FF);
        }
        resum(w);
        spill(pj, w, n);
        err[0] = 0;
        int o = opens(pj, err, sizeof err);
        CHECK(bad ? !o && strstr(err, "expert 2") : !strstr(err, "broken"),
              "LookAtMyQuant's experts%s: %s (%s)",
              bad ? ", the third of a row too many" : "",
              o ? "taken" : "refused", err);
    }
    /* an MTP block of the mixture: as made it is taken; its up of half
       the rows (its bytes consistent) is not of the model's shapes */
    {
        char mg[600], mj[600], mp[600];
        snprintf(mg, sizeof mg, "%s/janas-test-mtp-%d.gguf", dir,
                 (int)getpid());
        snprintf(mj, sizeof mj, "%s/janas-test-mtp-%d.jns", dir, (int)getpid());
        snprintf(mp, sizeof mp, "%s/janas-test-mtp-%d-p.jns", dir,
                 (int)getpid());
        struct shape mt = moe;
        mt.mtp = 1;
        snprintf(cmd, sizeof cmd, "'%s' --no-mtp '%s' '%s' >/dev/null 2>&1",
                 tool, mg, mj);
        size_t mn;
        uint8_t *mi = NULL;
        if (write_gguf(mg, &mt) == 0 && system(cmd) == 0 &&
            (mi = slurp(mj, &mn))) {
            for (int bad = 0; bad < 2; bad++) {
                uint64_t lv;
                struct janas_jns_matrix *mx = mats0(mi, &lv);
                if (bad) {
                    mx[JANAS_JNS_UP].rows = FF / 2;
                    mx[JANAS_JNS_UP].bytes /= 2;
                    resum(mi);
                }
                spill(mp, mi, mn);
                static const int cpus[2] = {0, 1};
                struct janas_llm_options o = {.cache_bytes = 64u << 20,
                                              .n_ctx = 64,
                                              .compute_cpus = cpus,
                                              .n_compute = 2,
                                              .io_cpus = cpus,
                                              .n_io = 1,
                                              .mtp_path = mp};
                err[0] = 0;
                struct janas_llm_model *m =
                    janas_llm_model_load(js, &o, err, sizeof err);
                CHECK(bad ? !m && strstr(err, "MTP") : m != NULL,
                      "an MTP block%s: %s (%s)",
                      bad ? " whose up has half the rows" : "",
                      m ? "taken" : "refused", err);
                if (m)
                    janas_llm_model_free(m);
            }
        } else
            CHECK(0, "an MTP block not made");
        free(mi);
        remove(mg);
        remove(mj);
        remove(mp);
    }
    free(w);
    free(img);
    if (!getenv("KEEP")) {
        remove(js);
        remove(pj);
    }
}

/* the refusal of a model whose hyperparameters the buffers are not made
   for, against a control that passes that check: the reason each gives */
static void hyper_cases(const char *dir)
{
    char path[600], err[512], ctl[512];
    snprintf(path, sizeof path, "%s/janas-test-hyp-%d.gguf", dir,
             (int)getpid());
    static const char *const ds4_ok[] = {
        "hash_layer_count=u:0",
        "hyper_connection.count=u:4",
        "hyper_connection.sinkhorn_iterations=u:20",
        "hyper_connection.epsilon=f:0.000001",
        "attention.q_lora_rank=u:256",
        "attention.output_group_count=u:64",
        "attention.output_lora_rank=u:256",
        "attention.indexer.head_count=u:4",
        "attention.indexer.top_k=u:64",
        "expert_weights_scale=f:1",
        "attention.compress_rope_freq_base=f:160000",
        "rope.dimension_count=u:64",
        NULL};
    static const char *const ds4_bad[] = {
        "hash_layer_count=u:0",
        "hyper_connection.count=u:4",
        "hyper_connection.sinkhorn_iterations=u:20",
        "hyper_connection.epsilon=f:0.000001",
        "attention.q_lora_rank=u:256",
        "attention.output_group_count=u:128",
        "attention.output_lora_rank=u:256",
        "attention.indexer.head_count=u:4",
        "attention.indexer.top_k=u:64",
        "expert_weights_scale=f:1",
        "attention.compress_rope_freq_base=f:160000",
        "rope.dimension_count=u:64",
        NULL};
#define SSM                                                                    \
    "ssm.conv_kernel=u:4", "ssm.state_size=u:128", "ssm.group_count=u:2",      \
        "ssm.time_step_rank=u:2", "ssm.inner_size=u:256"
    static const char *const hc_ok[] = {SSM, "hyper_connection.count=u:2",
                                        "hyper_connection.low_rank=u:256",
                                        NULL};
    static const char *const hc_bad[] = {SSM, "hyper_connection.count=u:2",
                                         "hyper_connection.low_rank=u:102400",
                                         NULL};
#define NG(per)                                                                \
    SSM, "hyper_connection.count=u:2", "hyper_connection.low_rank=u:256",      \
        "ple.layers=a:0", "ple.ngram_size=u:3", "ple.heads_per_ngram=u:" per,  \
        "ple.conv_kernel=u:4", "embedding_length_per_layer_input=u:128", NULL
    static const char *const ng_ok[] = {NG("1")};
    static const char *const ng_bad[] = {NG("2147483649")};
#undef NG
#undef SSM
    struct {
        const char *what;
        struct shape ok, bad;
        const char *why; /* in the refusal of bad, not of ok */
    } c[] = {
        {"DeepSeek-V4 of 128 output groups",
         {"deepseek4", 128, 1, Q8_0, Q8_0, 4, 0, 512, ds4_ok},
         {"deepseek4", 128, 1, Q8_0, Q8_0, 4, 0, 512, ds4_bad},
         "hyperparameters"},
        {"qwen4exp of a low rank wider than its streams",
         {"qwen4exp", 4, 2, Q8_0, Q8_0, 4, 0, 0, hc_ok},
         {"qwen4exp", 4, 2, Q8_0, Q8_0, 4, 0, 0, hc_bad},
         "inconsistent counts"},
        {"qwen4exp of 2^31 + 1 n-gram heads (wrapping to 2 in 32 bits)",
         {"qwen4exp", 4, 2, Q8_0, Q8_0, 4, 0, 0, ng_ok},
         {"qwen4exp", 4, 2, Q8_0, Q8_0, 4, 0, 0, ng_bad},
         "n-gram embeddings: inconsistent sizes"},
        {"heads of 2048",
         {"qwen3", 4, 2, Q8_0, Q8_0, 0, 0, 0, NULL},
         {"qwen3", 4, 2, Q8_0, Q8_0, 0, 0, 2048, NULL},
         "out of range"},
    };
    for (size_t i = 0; i < sizeof c / sizeof *c; i++) {
        ctl[0] = err[0] = 0;
        if (write_gguf(path, &c[i].ok) != 0) {
            CHECK(0, "%s: not written", c[i].what);
            continue;
        }
        opens(path, ctl, sizeof ctl);
        if (write_gguf(path, &c[i].bad) != 0) {
            CHECK(0, "%s: not written", c[i].what);
            continue;
        }
        int o = opens(path, err, sizeof err);
        CHECK(!o && strstr(err, c[i].why) && !strstr(ctl, c[i].why),
              "%s: %s (%s; its control: %s)", c[i].what,
              o ? "taken" : "refused", err, ctl[0] ? ctl : "taken");
    }
    remove(path);
}

/* Gemma 4's per-layer table of fewer rows than tokens, on the models'
   folder's E2B where it is (skipped elsewhere): a copy of its tables and
   tensors whose weights are left as a hole of zeros (the check comes
   before any product), then the table one row short */
static void ple_case(const char *dir)
{
    const char *md = getenv("JANAS_MODELS");
    char src[4096], dst[600], err[512];
    snprintf(src, sizeof src, "%s/jns/gemma-4-e2b-it-q4km.jns",
             md && *md ? md : "models");
    size_t pn = 0;
    FILE *f = fopen(src, "rb");
    if (!f) {
        printf("test_model_files: %s not found, Gemma 4's case skipped\n", src);
        return;
    }
    struct janas_jns_header h;
    if (fread(&h, sizeof h, 1, f) != 1) {
        fclose(f);
        return;
    }
    pn = (size_t)h.resident_offset;
    uint8_t *img = malloc(pn);
    fseek(f, 0, SEEK_SET);
    int ok = img && fread(img, 1, pn, f) == pn;
    fclose(f);
    if (!ok) {
        free(img);
        return;
    }
    snprintf(dst, sizeof dst, "%s/janas-test-ple-%d.jns", dir, (int)getpid());
    for (int bad = 0; bad < 2; bad++) {
        if (bad) {
            struct janas_jns_tensor *t =
                tensor_named(img, "per_layer_token_embd.weight");
            if (!t) {
                CHECK(0, "no per-layer table in %s", src);
                break;
            }
            t->bytes -= t->bytes / t->dims[1];
            t->dims[1]--;
            resum(img);
        }
        FILE *o = fopen(dst, "wb");
        ok = o && fwrite(img, 1, pn, o) == pn &&
             ftruncate(fileno(o), (off_t)h.file_bytes) == 0;
        if (o)
            fclose(o);
        if (!ok)
            break;
        err[0] = 0;
        int op = opens(dst, err, sizeof err);
        CHECK(bad ? !op && strstr(err, "fewer rows") : op,
              "Gemma 4's per-layer table%s: %s (%s)",
              bad ? " one row short" : "", op ? "taken" : "refused", err);
    }
    free(img);
    remove(dst);
}

/* two files alike but for their weights (the same name, shapes and size,
   as a fine-tune): their caches (kept conversations, expert profiles)
   apart - they were one, and a conversation computed by one was restored
   into the other (review of 15 Dec 2026) */
static void fingerprint_case(const char *dir)
{
    char p1[600], p2[600], c1[1024] = "", c2[1024] = "", err[300];
    snprintf(p1, sizeof p1, "%s/janas-test-fp1-%d.jns", dir, (int)getpid());
    snprintf(p2, sizeof p2, "%s/janas-test-fp2-%d.jns", dir, (int)getpid());
    char exe[4096], tool[4200], gg[700], cmd[6000];
    ssize_t el = readlink("/proc/self/exe", exe, sizeof exe - 1);
    if (el <= 0)
        return;
    exe[el] = 0;
    *strrchr(exe, '/') = 0;
    snprintf(tool, sizeof tool, "%s/gguf2jns", exe);
    snprintf(gg, sizeof gg, "%s/janas-test-fp-%d.gguf", dir, (int)getpid());
    struct shape moe = {"qwen3moe", 4, 2, Q8_0, Q8_0, 4, 0, 0, NULL};
    const char *out[2] = {p1, p2};
    char *fp[2] = {c1, c2};
    static const int cpus[2] = {0, 1};
    for (int k = 0; k < 2; k++) {
        q8_value = 1 + k;
        snprintf(cmd, sizeof cmd, "'%s' '%s' '%s' >/dev/null 2>&1", tool, gg,
                 out[k]);
        if (write_gguf(gg, &moe) != 0 || system(cmd) != 0) {
            CHECK(0, "fingerprint: the files not made");
            q8_value = 1;
            return;
        }
        struct janas_llm_options o = {.cache_bytes = 64u << 20,
                                      .n_ctx = 64,
                                      .compute_cpus = cpus,
                                      .n_compute = 2,
                                      .io_cpus = cpus,
                                      .n_io = 1};
        struct janas_llm_model *m =
            janas_llm_model_load(out[k], &o, err, sizeof err);
        if (m) {
            janas_llm_model_cache_file(m, "keep", fp[k], 1024, 0);
            janas_llm_model_free(m);
        }
    }
    q8_value = 1;
    CHECK(c1[0] && c2[0] && strcmp(c1, c2) != 0,
          "two models alike but for their weights share a cache: %s", c1);
    remove(gg);
    remove(p1);
    remove(p2);
}

/* A6: the light experts not in RAM are left out only when asked for
   (min_quality LOWEST), never by default: a mixture of 32 experts with a
   cache of an eighth of them, opened at each quality */
static void skip_case(const char *dir)
{
    char exe[4096], tool[4200], gg[600], js[600], cmd[9000], err[512];
    ssize_t el = readlink("/proc/self/exe", exe, sizeof exe - 1);
    if (el <= 0)
        return;
    exe[el] = 0;
    *strrchr(exe, '/') = 0;
    snprintf(tool, sizeof tool, "%s/gguf2jns", exe);
    if (access(tool, X_OK) != 0)
        return;
    snprintf(gg, sizeof gg, "%s/janas-test-skip-%d.gguf", dir, (int)getpid());
    snprintf(js, sizeof js, "%s/janas-test-skip-%d.jns", dir, (int)getpid());
    struct shape moe = {"qwen3moe", 4, 2, Q8_0, Q8_0, 32, 0, 0, NULL};
    snprintf(cmd, sizeof cmd, "'%s' '%s' '%s' >/dev/null 2>&1", tool, gg, js);
    if (write_gguf(gg, &moe) != 0 || system(cmd) != 0) {
        CHECK(0, "the mixture of 32 experts not converted to JNS");
        remove(gg);
        return;
    }
    remove(gg);
    struct janas_jns j;
    if (janas_jns_open(js, &j, err, sizeof err) != 0) {
        CHECK(0, "the mixture of 32 experts does not open: %s", err);
        remove(js);
        return;
    }
    uint64_t all = j.h.experts_bytes;
    janas_jns_close(&j);
    static const int cpus[2] = {0, 1};
    static const struct {
        int q;
        int skip;
    } want[] = {{-1, 1}, {0, 0}, {1, 0}, {2, 0}};
    for (size_t i = 0; i < sizeof want / sizeof *want; i++) {
        struct janas_llm_options o = {.cache_bytes = all / 8,
                                      .n_ctx = 64,
                                      .compute_cpus = cpus,
                                      .n_compute = 2,
                                      .io_cpus = cpus,
                                      .n_io = 1,
                                      .min_quality = want[i].q};
        err[0] = 0;
        struct janas_llm_model *m =
            janas_llm_model_load(js, &o, err, sizeof err);
        if (!m) {
            CHECK(0, "quality %d: the mixture does not load: %s", want[i].q,
                  err);
            continue;
        }
        float t = janas_llm_model_miss_skip(m);
        CHECK((t > 0) == want[i].skip,
              "quality %d with an eighth of the experts in cache: light "
              "experts not in RAM %s (threshold %g)",
              want[i].q, t > 0 ? "left out" : "read", (double)t);
        janas_llm_model_free(m);
    }
    remove(js);
}

int main(void)
{
    const char *home = getenv("HOME");
    char dir[512], path[600], err[512];
    snprintf(dir, sizeof dir, "%s/tmp", home ? home : ".");
    snprintf(path, sizeof path, "%s/janas-test-model-%d.gguf", dir,
             (int)getpid());
    struct {
        const char *what;
        struct shape s;
        int open;        /* 1: it opens */
        const char *why; /* part of the reason when refused */
    } cases[] = {
        {"a dense Qwen3 of one layer",
         {"qwen3", 4, 2, Q8_0, Q8_0, 0, 0, 0, NULL},
         1,
         NULL},
        {"8388609 heads",
         {"qwen3", 8388609, 2, Q8_0, Q8_0, 0, 0, 0, NULL},
         0,
         NULL},
        {"a feed-forward in BF16",
         {"qwen3", 4, 2, BF16, Q8_0, 0, 0, 0, NULL},
         1,
         NULL},
        {"a Llama of one layer",
         {"llama", 4, 2, Q8_0, Q8_0, 0, 0, 0, NULL},
         1,
         NULL},
        {"a Llama of 0 KV heads",
         {"llama", 4, 0, Q8_0, Q8_0, 0, 0, 0, NULL},
         0,
         NULL},
        {"a Llama's queries and keys in BF16",
         {"llama", 4, 2, Q8_0, BF16, 0, 0, 0, NULL},
         1,
         NULL},
    };
    for (size_t i = 0; i < sizeof cases / sizeof *cases; i++) {
        if (write_gguf(path, &cases[i].s) != 0) {
            printf("test_model_files: cannot write %s\n", path);
            return 1;
        }
        err[0] = 0;
        int o = opens(path, err, sizeof err);
        CHECK(o == cases[i].open, "%s: %s (%s)", cases[i].what,
              o ? "opened" : "refused", err);
        if (!o && cases[i].why)
            CHECK(strstr(err, cases[i].why),
                  "%s: refused for another reason: %s", cases[i].what, err);
    }
    bf16_cases(path);
    qwen2_case(path);
    narrow_case(path);
    loop_case(path);
    spark_case(path);
    k2_case(path);
    mova_case(path);
    hunyuan_case(path);
    granite_case(path);
    flint_case(path);
    deepseek2_case(path);
    gpt_oss_case(path);
    phi_case(path);
    gemma3_case(path);
    ling_case(path, 0);
    ling_case(path, 1);
    lfm_case(path, "lfm3");
    lfm_case(path, "lfm2");
    if (!getenv("KEEP"))
        remove(path);
    jns_cases(dir);
    gpt_oss_jns_case(dir);
    hyper_cases(dir);
    ple_case(dir);
    fingerprint_case(dir);
    skip_case(dir);
    printf("test_model_files: %s\n", failures ? "FAILED" : "ok");
    return failures ? 1 : 0;
}
#endif
