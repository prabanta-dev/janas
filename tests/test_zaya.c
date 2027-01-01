/* SPDX-License-Identifier: GPL-3.0-or-later
   Copyright (C) 2026 Maurizio Cammalleri */
/*
 * test_zaya.c - ZAYA1's layers (src/llm/model_zaya.c) on a model of two
 * layers written here as a GGUF: what a pass reads of the positions before
 * it, and the router's class for "no expert".
 *
 *  - a block's logits are those of its tokens one by one, bit for bit;
 *  - a pass may start again inside the last one, and gives the same;
 *  - a pass that starts before the positions the sequence keeps is refused;
 *  - a state saved, written to a file, read and put back goes on as the
 *    conversation it was taken from;
 *  - where the router's last class wins, no expert is added: the logits of
 *    the same model with experts that write zeros, and not those of the
 *    model that takes its experts;
 *  - a context that shifts leaves what the sequence keeps as it was, under
 *    the positions' new numbers;
 *  - the GPU's whole pass (gpu_token_zaya.c), where there is a GPU that
 *    takes it, gives the CPU's logits bit for bit - blocks, single tokens,
 *    a pass begun again inside the last, the CPU's pass after the GPU's
 *    and the GPU's after that - on a GPU that shares the host's memory and
 *    as a card with memory of its own (JANAS_GPU_COPY=1), each in a
 *    process of its own. JANAS_TEST_GPU_STRICT=1 makes a GPU that takes no
 *    whole pass a failure, not a line;
 *  - with draft heads (written here as a checkpoint and converted by
 *    hf2jns_zaya beside this program, the model by gguf2jns), a greedy
 *    reply is the same tokens with the model's own drafts as without - the
 *    mask rows that ride each pass leave the cache and the kept positions
 *    as they were, and a draft the model refuses is taken back - and a
 *    sampled one runs to its end.
 *
 * The numbers themselves are compared with llama.cpp's outside the suite
 * (tests/llm_eval.c on the model's own file).
 */
#ifdef _WIN32
#include <stdio.h>
int main(void)
{
    /* child processes, alarms and the tools beside the test: POSIX's */
    printf("test_zaya: skipped (not on Windows)\n");
    return 0;
}
#else
#include <ftw.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <spawn.h>
#include <sys/wait.h>
#include <unistd.h>

#include "llm/generate.h"
#include "llm/model.h"
#include "llm/model_impl.h" /* the kept positions, the GPU's counts */

static int failures;

#define CHECK(c, ...)                                                          \
    do {                                                                       \
        if (!(c)) {                                                            \
            printf("FAIL: " __VA_ARGS__);                                      \
            printf("\n");                                                      \
            failures++;                                                        \
        }                                                                      \
    } while (0)

enum {
    DM = 256, /* the model's width */
    HD = 64,  /* a head */
    NH = 4,   /* query heads */
    NKV = 2,  /* key and value heads */
    NE = 4,   /* experts a layer */
    FF = 256, /* an expert's width */
    RW = 32,  /* the router's */
    NV = 320, /* tokens */
    NL = 2,   /* layers */
    NQK = (NH + NKV) * HD
};

enum { F32 = 0, Q8_0 = 8, Q4_K = 12 };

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

struct tensor {
    char name[64];
    uint64_t d[4];
    uint32_t type;
};

static uint64_t count_of(const struct tensor *t)
{
    uint64_t n = 1;
    for (int i = 0; i < 4; i++)
        n *= t->d[i] ? t->d[i] : 1;
    return n;
}

static uint64_t bytes_of(const struct tensor *t)
{
    return t->type == F32    ? 4 * count_of(t)
           : t->type == Q4_K ? count_of(t) / 256 * 144
                             : count_of(t) / 32 * 34;
}

/* a number in -1 .. 1 from a tensor's name and a place in it */
static float noise(const char *name, uint64_t i)
{
    uint64_t h = 1469598103934665603ull;
    for (const char *c = name; *c; c++)
        h = (h ^ (uint8_t)*c) * 1099511628211ull;
    h = (h ^ i) * 0x9e3779b97f4a7c15ull;
    h ^= h >> 29;
    return (float)(int)((h >> 11) % 2001 - 1000) / 1000.0f;
}

static int ends(const char *name, const char *tail)
{
    size_t n = strlen(name), t = strlen(tail);
    return n >= t && !strcmp(name + n - t, tail);
}

/* what a case changes of the model */
struct shape {
    float skip_bias; /* added to the router's last class */
    int zero_down;   /* the experts' down matrices all zeros */
    int q4k; /* the experts in Q4_K, as the GPU's whole pass reads them */
};

/* an f32 tensor's number at place i */
static float value_of(const struct tensor *t, uint64_t i, const struct shape *s)
{
    const char *n = t->name;
    if (ends(n, "norm.weight") || ends(n, "cca_temp.weight") ||
        ends(n, "res_scale_in.weight") || ends(n, "resid_scale.weight"))
        return 1.0f + 0.1f * noise(n, i);
    if (ends(n, "res_scale_hs.weight"))
        return 0.5f + 0.1f * noise(n, i);
    if (ends(n, "exp_probs_b.bias"))
        return i == NE ? s->skip_bias : 0.0f;
    if (ends(n, "ssm_conv1d.weight"))
        return 0.5f + 0.3f * noise(n, i);
    if (ends(n, "cca_conv_grp.weight"))
        return 0.1f * noise(n, i);
    if (ends(n, "ffn_gate_inp.weight"))
        return 0.05f * noise(n, i);
    if (ends(n, "ffn_router_out.weight"))
        return 0.8f * noise(n, i); /* scores apart: an expert each token */
    if (ends(n, ".bias"))
        return 0.05f * noise(n, i);
    return 0.2f * noise(n, i); /* the router's layers and its state's */
}

static int write_zaya(const char *path, const struct shape *s)
{
    struct tensor t[80];
    int nt = 0;
#define T(nm, a, b, c, e, ty)                                                  \
    do {                                                                       \
        snprintf(t[nt].name, sizeof t[nt].name, "%s", nm);                     \
        t[nt].d[0] = a, t[nt].d[1] = b, t[nt].d[2] = c, t[nt].d[3] = e;        \
        t[nt].type = ty;                                                       \
        nt++;                                                                  \
    } while (0)
    T("token_embd.weight", DM, NV, 0, 0, Q8_0);
    T("res_scale_in.weight", DM, 0, 0, 0, F32);
    T("res_scale_in.bias", DM, 0, 0, 0, F32);
    T("output_norm.weight", DM, 0, 0, 0, F32);
    for (int l = 0; l < NL; l++) {
        char nm[64];
#define L(suffix, a, b, c, e, ty)                                              \
    do {                                                                       \
        snprintf(nm, sizeof nm, "blk.%d." suffix, l);                          \
        T(nm, a, b, c, e, ty);                                                 \
    } while (0)
        L("attn_norm.weight", DM, 0, 0, 0, F32);
        L("attn_q.weight", DM, NH * HD, 0, 0, Q8_0);
        L("attn_k.weight", DM, NKV * HD, 0, 0, Q8_0);
        L("attn_v.weight", DM, NKV * HD, 0, 0, Q8_0);
        L("attn_output.weight", NH * HD, DM, 0, 0, Q8_0);
        L("ssm_conv1d.weight", 2, NQK, 0, 0, F32);
        L("ssm_conv1d.bias", NQK, 0, 0, 0, F32);
        L("cca_conv_grp.weight", HD, HD, NH + NKV, 2, F32);
        L("cca_conv_grp.bias", NQK, 0, 0, 0, F32);
        L("cca_temp.weight", NKV, 0, 0, 0, F32);
        L("attn_res_scale_hs.weight", DM, 0, 0, 0, F32);
        L("attn_resid_scale.weight", DM, 0, 0, 0, F32);
        L("attn_resid_scale.bias", DM, 0, 0, 0, F32);
        L("ffn_norm.weight", DM, 0, 0, 0, F32);
        L("ffn_gate_inp.weight", DM, RW, 0, 0, F32);
        L("ffn_gate_inp.bias", RW, 0, 0, 0, F32);
        if (l)
            L("ffn_router_eda.weight", RW, 0, 0, 0, F32);
        L("ffn_router_norm.weight", RW, 0, 0, 0, F32);
        L("ffn_router_fc1.weight", RW, RW, 0, 0, F32);
        L("ffn_router_fc1.bias", RW, 0, 0, 0, F32);
        L("ffn_router_fc2.weight", RW, RW, 0, 0, F32);
        L("ffn_router_fc2.bias", RW, 0, 0, 0, F32);
        L("ffn_router_out.weight", RW, NE + 1, 0, 0, F32);
        L("exp_probs_b.bias", NE + 1, 0, 0, 0, F32);
        L("ffn_gate_up_exps.weight", DM, 2 * FF, NE, 0, s->q4k ? Q4_K : Q8_0);
        L("ffn_down_exps.weight", FF, DM, NE, 0, s->q4k ? Q4_K : Q8_0);
        L("ffn_res_scale_hs.weight", DM, 0, 0, 0, F32);
        L("ffn_resid_scale.weight", DM, 0, 0, 0, F32);
        L("ffn_resid_scale.bias", DM, 0, 0, 0, F32);
#undef L
    }
#undef T
    struct buf b = {0};
    put(&b, "GGUF", 4);
    u32(&b, 3);
    u64(&b, (uint64_t)nt);
    u64(&b, 16);
    str(&b, "general.architecture"), u32(&b, 8), str(&b, "zaya1");
    kv_u32(&b, "zaya1.block_count", NL);
    kv_u32(&b, "zaya1.context_length", 4096);
    kv_u32(&b, "zaya1.embedding_length", DM);
    kv_u32(&b, "zaya1.attention.head_count", NH);
    kv_u32(&b, "zaya1.attention.head_count_kv", NKV);
    kv_f32(&b, "zaya1.rope.freq_base", 5000000.f);
    kv_f32(&b, "zaya1.attention.layer_norm_rms_epsilon", 1e-5f);
    kv_u32(&b, "zaya1.expert_count", NE);
    kv_u32(&b, "zaya1.expert_used_count", 1);
    kv_u32(&b, "zaya1.attention.key_length", HD);
    kv_u32(&b, "zaya1.attention.value_length", HD);
    kv_u32(&b, "zaya1.rope.dimension_count", HD / 2);
    kv_u32(&b, "zaya1.expert_feed_forward_length", FF);
    kv_u32(&b, "zaya1.ssm.conv_kernel", 2);
    kv_u32(&b, "zaya1.router_hidden_size", RW);
    uint64_t off = 0;
    for (int i = 0; i < nt; i++) {
        int nd = t[i].d[3] ? 4 : t[i].d[2] ? 3 : t[i].d[1] ? 2 : 1;
        str(&b, t[i].name);
        u32(&b, (uint32_t)nd);
        for (int k = 0; k < nd; k++)
            u64(&b, t[i].d[k]);
        u32(&b, t[i].type);
        u64(&b, off);
        off += (bytes_of(&t[i]) + 31) / 32 * 32;
    }
    while (b.n % 32)
        put(&b, "", 1);
    for (int i = 0; i < nt; i++) {
        uint64_t n = bytes_of(&t[i]), padded = (n + 31) / 32 * 32;
        uint8_t *w = calloc(1, padded);
        if (!w)
            return -1;
        int zero = s->zero_down && ends(t[i].name, "ffn_down_exps.weight");
        if (t[i].type == Q8_0) {
            /* blocks of scale 1/256 (fp16 0x1c00), quants -12 .. 12 */
            for (uint64_t j = 0; j + 34 <= n; j += 34) {
                w[j] = 0x00, w[j + 1] = 0x1c;
                for (uint64_t e = 0; e < 32 && !zero; e++)
                    w[j + 2 + e] = (uint8_t)(int8_t)lrintf(
                        12.0f * noise(t[i].name, j / 34 * 32 + e));
            }
        } else if (t[i].type == Q4_K) {
            /* blocks of 144 bytes: the two scales 2^-13 (fp16 0x0800), the
               sub-blocks' scales and the quants any bytes */
            for (uint64_t j = 0; j + 144 <= n && !zero; j += 144) {
                w[j + 1] = w[j + 3] = 0x08;
                for (uint64_t e = 4; e < 144; e++)
                    w[j + e] = (uint8_t)lrintf(
                        127.5f + 127.5f * noise(t[i].name, j + e));
            }
        } else {
            for (uint64_t j = 0; j < count_of(&t[i]); j++) {
                float v = value_of(&t[i], j, s);
                memcpy(w + 4 * j, &v, 4);
            }
        }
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

static const char *heads_path; /* draft heads opened with the model */

static struct janas_llm_model *open_with(const char *path, int gpu)
{
    static const int cpus[2] = {0, 1};
    char err[512] = "";
    struct janas_llm_options o = {.cache_bytes = 64u << 20,
                                  .n_ctx = 64,
                                  .compute_cpus = cpus,
                                  .n_compute = 2,
                                  .io_cpus = cpus,
                                  .n_io = 1,
                                  .use_gpu = gpu,
                                  .mtp_path = heads_path};
    struct janas_llm_model *m = janas_llm_model_load(path, &o, err, sizeof err);
    CHECK(m != NULL, "the model does not open: %s", err);
    return m;
}

static struct janas_llm_model *open_model(const char *path)
{
    return open_with(path, 0);
}

static const int32_t TOK[6] = {1, 7, 3, 300, 42, 9};

/* the logits after TOK's first n tokens, one pass: 1, or 0 */
static int block(struct janas_llm_model *m, uint32_t n, float *out)
{
    return janas_llm_model_forward(m, TOK, n, 0, out, 0) == 0;
}

static int all_finite(const float *v)
{
    for (uint32_t i = 0; i < NV; i++)
        if (!isfinite(v[i]))
            return 0;
    return 1;
}

static double apart(const float *a, const float *b)
{
    double d = 0;
    for (uint32_t i = 0; i < NV; i++)
        d = fmax(d, fabs((double)a[i] - b[i]));
    return d;
}

/* a block, its tokens one by one, a pass begun again inside the last, and
   one begun before what is kept */
static void passes(const char *path)
{
    static float blk[NV], one[NV], again[NV];
    struct janas_llm_model *m = open_model(path);
    if (!m)
        return;
    int ok = block(m, 5, blk);
    CHECK(ok && all_finite(blk), "a block of five tokens: no logits");
    /* tokens 3 and 4 again, from inside the pass just made */
    ok = ok && janas_llm_model_forward(m, TOK + 3, 2, 3, again, 0) == 0;
    CHECK(ok && !memcmp(again, blk, sizeof blk),
          "a pass begun again at position 3 differs from the block (%g)",
          apart(again, blk));
    for (uint32_t j = 0; ok && j < 5; j++)
        ok = janas_llm_model_forward(m, TOK + j, 1, j, one, 0) == 0;
    CHECK(ok && !memcmp(one, blk, sizeof blk),
          "the tokens one by one differ from the block (%g)", apart(one, blk));
    /* the sequence keeps the last pass's positions: token 4's alone now */
    CHECK(janas_llm_model_forward(m, TOK + 2, 1, 2, one, 0) != 0,
          "a pass from position 2, which the sequence no longer keeps, was "
          "taken");
    /* refused, it left the sequence where it was? No: a pass from the
       start is always taken */
    CHECK(block(m, 5, again) && !memcmp(again, blk, sizeof blk),
          "the block again from the start differs");
    janas_llm_model_free(m);
}

/* a state of four positions saved, through a file, into another model */
static void states(const char *path, const char *state_path)
{
    static float want[NV], got[NV];
    struct janas_llm_model *m = open_model(path);
    if (!m)
        return;
    int ok = block(m, 4, got);
    struct janas_llm_state *st = ok ? janas_llm_model_state_save(m, 4) : NULL;
    CHECK(st != NULL, "a state of four positions was not saved");
    ok = ok && st && janas_llm_model_forward(m, TOK + 4, 2, 4, want, 0) == 0;
    FILE *f = st ? fopen(state_path, "wb") : NULL;
    int wrote = f && janas_llm_state_write(m, st, f) == 0;
    if (f)
        wrote &= fclose(f) == 0;
    CHECK(!st || wrote, "the state was not written");
    janas_llm_state_free(st);
    janas_llm_model_free(m);
    m = ok && wrote ? open_model(path) : NULL;
    if (!m)
        return;
    f = fopen(state_path, "rb");
    st = f ? janas_llm_state_read(m, f) : NULL;
    if (f)
        fclose(f);
    CHECK(st != NULL, "the state was not read back");
    ok = st && janas_llm_model_state_load(m, st) == 0 &&
         janas_llm_model_forward(m, TOK + 4, 2, 4, got, 0) == 0;
    CHECK(ok && !memcmp(got, want, sizeof want),
          "from a state put back, tokens 4 and 5 give other logits (%g)",
          ok ? apart(got, want) : -1.0);
    janas_llm_state_free(st);
    janas_llm_model_free(m);
    unlink(state_path);
}

/* the logits after five tokens of the model s describes: 1, or 0 */
static int logits_of(const char *path, const struct shape *s, float *out)
{
    if (write_zaya(path, s) != 0)
        return 0;
    struct janas_llm_model *m = open_model(path);
    int ok = m && block(m, 5, out);
    if (m)
        janas_llm_model_free(m);
    return ok;
}

/* the router's last class: where it wins no expert is added */
static void no_expert(const char *path)
{
    static float plain[NV], skipped[NV], zeros[NV];
    struct shape a = {.skip_bias = 0.0f, .zero_down = 0};
    struct shape b = {.skip_bias = 10.0f, .zero_down = 0};
    struct shape c = {.skip_bias = 0.0f, .zero_down = 1};
    int ok = logits_of(path, &a, plain) && logits_of(path, &b, skipped) &&
             logits_of(path, &c, zeros);
    CHECK(ok, "the three models: no logits");
    if (!ok)
        return;
    double mag = 0;
    for (uint32_t i = 0; i < NV; i++)
        mag = fmax(mag, fabs((double)plain[i]));
    CHECK(!memcmp(skipped, zeros, sizeof zeros),
          "no expert taken: %g from the model whose experts write zeros",
          apart(skipped, zeros));
    CHECK(apart(plain, zeros) > 1e-3 * mag,
          "the experts change too little: %g (largest logit %g)",
          apart(plain, zeros), mag);
}

/* What the sequence keeps for a pass from position n, every layer's:
   1, or 0. */
static int kept(struct janas_llm_model *m, uint32_t n, float *out)
{
    return janas_m_zaya_state_get(m, m->cur, n, out) == 0;
}

/* A context that shifts: the positions kept are called by other numbers,
   and are the same numbers - where the last pass lies past what is
   dropped, and where it runs into it. */
static void shifts(const char *path)
{
    static float lg[NV];
    struct janas_llm_model *m = open_model(path);
    if (!m)
        return;
    size_t nf = janas_m_zaya_state_floats(m);
    float *was = malloc(nf * sizeof(float)), *now = malloc(nf * sizeof(float));
    /* tokens 0 .. 3 in a block, then 4 and 5 alone: the last pass is at 5,
       past positions 1 and 2, which are dropped */
    int ok = was && now && block(m, 4, lg) &&
             janas_llm_model_forward(m, TOK + 4, 1, 4, lg, 0) == 0 &&
             janas_llm_model_forward(m, TOK + 5, 1, 5, lg, 0) == 0 &&
             kept(m, 6, was);
    ok = ok && janas_llm_model_shift(m, 1, 2, 6) == 0 && kept(m, 4, now);
    CHECK(ok && !memcmp(was, now, nf * sizeof(float)),
          "a shift past the last pass changed what the sequence keeps");
    CHECK(ok && janas_llm_model_forward(m, TOK + 1, 1, 4, lg, 0) == 0 &&
              all_finite(lg),
          "no pass after the shift");
    /* a block of six, then positions 1 .. 4 dropped: the pass runs into
       them, and the sequence goes on from its end, now position 2 */
    ok = ok && block(m, 6, lg) && kept(m, 6, was);
    ok = ok && janas_llm_model_shift(m, 1, 4, 6) == 0 && kept(m, 2, now);
    CHECK(ok && !memcmp(was, now, nf * sizeof(float)),
          "a shift into the last pass changed what the sequence keeps");
    CHECK(ok && janas_llm_model_forward(m, TOK + 2, 1, 2, lg, 0) == 0 &&
              all_finite(lg),
          "no pass after the second shift");
    free(was);
    free(now);
    janas_llm_model_free(m);
}

/* The CPU's logits the GPU's whole pass must give: after a block of five
   tokens, and after the sixth. */
static float want5[NV], want6[NV];

static int by_cpu(const char *path)
{
    struct janas_llm_model *m = open_model(path);
    int ok = m && block(m, 5, want5) &&
             janas_llm_model_forward(m, TOK + 5, 1, 5, want6, 0) == 0;
    if (m)
        janas_llm_model_free(m);
    return ok;
}

static uint64_t whole_passes(const struct janas_llm_model *m)
{
    return m->gtok_runs[0] + m->gtok_runs[1] + m->gtok_runs[2];
}

/* The GPU's whole pass against by_cpu's logits, in this process: its
   failures returned. */
static int gpu_passes(const char *path, int copy)
{
    static float got[NV];
    if (copy)
        setenv("JANAS_GPU_COPY", "1", 1);
    const char *where = copy ? "as a card of its own" : "sharing memory";
    failures = 0;
    struct janas_llm_model *m = open_with(path, 1);
    if (!m)
        return failures;
    if (!janas_llm_model_gpu(m)) {
        printf("  no GPU: its whole pass not checked\n");
        janas_llm_model_free(m);
        return 0;
    }
    /* a first block: the experts may reach the GPU only after it */
    int ok = block(m, 5, got);
    CHECK(ok && !memcmp(got, want5, sizeof got),
          "GPU %s, first block: not the CPU's logits (%g)", where,
          apart(got, want5));
    uint64_t before = whole_passes(m);
    ok = ok && block(m, 5, got);
    CHECK(ok && !memcmp(got, want5, sizeof got),
          "GPU %s, a block: not the CPU's logits (%g)", where,
          apart(got, want5));
    for (uint32_t j = 0; ok && j < 5; j++)
        ok = janas_llm_model_forward(m, TOK + j, 1, j, got, 0) == 0;
    CHECK(ok && !memcmp(got, want5, sizeof got),
          "GPU %s, tokens one by one: not the CPU's logits (%g)", where,
          apart(got, want5));
    ok = ok && block(m, 5, got) &&
         janas_llm_model_forward(m, TOK + 3, 2, 3, got, 0) == 0;
    CHECK(ok && !memcmp(got, want5, sizeof got),
          "GPU %s, a pass begun again at position 3: not the CPU's (%g)", where,
          apart(got, want5));
    uint64_t whole = whole_passes(m) - before;
    /* the CPU's pass after the GPU's - the state the GPU made is the one
       it reads - and the GPU's after that, on the CPU's */
    m->gpu_off = 1;
    ok = ok && janas_llm_model_forward(m, TOK + 5, 1, 5, got, 0) == 0;
    CHECK(ok && !memcmp(got, want6, sizeof got),
          "GPU %s, the CPU's pass after the GPU's: not the CPU's logits (%g)",
          where, apart(got, want6));
    m->gpu_off = 0;
    ok = ok && janas_llm_model_forward(m, TOK + 5, 1, 5, got, 0) == 0;
    CHECK(ok && !memcmp(got, want6, sizeof got),
          "GPU %s, its pass after the CPU's: not the CPU's logits (%g)", where,
          apart(got, want6));
    if (!whole) {
        const char *strict = getenv("JANAS_TEST_GPU_STRICT");
        printf("  GPU %s: no whole pass taken (JANAS_GPU_VERBOSE=1 says why)\n",
               where);
        CHECK(!(strict && atoi(strict) > 0), "the GPU took no whole pass");
    }
    janas_llm_model_free(m);
    return failures;
}

extern char **environ;

/* The test's own program, as it was started: a GPU case runs it again */
static const char *self_path;

/* gpu_passes in a process of its own (the GPU's settings are read once a
   process), its failures added to this one's. The program started again
   with the case as its arguments, not a fork: a process with threads that
   forks and goes on is refused by macOS's Objective-C, which the GPU's
   way there uses. */
static void gpu_case(const char *path, int copy)
{
    fflush(stdout);
    char *const argv[] = {(char *)self_path, "gpu", (char *)path,
                          copy ? "1" : "0", NULL};
    pid_t kid = -1;
    if (posix_spawn(&kid, self_path, NULL, NULL, argv, environ) != 0)
        kid = -1;
    int st = 0;
    CHECK(kid > 0 && waitpid(kid, &st, 0) == kid && WIFEXITED(st) &&
              WEXITSTATUS(st) == 0,
          "the GPU's whole pass %s",
          copy ? "as a card with memory of its own" : "sharing the memory");
}

/* ---- the model's own drafts ---- */

enum { RANK = 32, CKPT_V = NV + 16 }; /* the checkpoint's table is longer */

/* n numbers of a tensor as bfloat16, from its name */
static int put_bf16(FILE *f, const char *name, uint64_t n, float scale)
{
    for (uint64_t i = 0; i < n; i++) {
        float v = scale * noise(name, i);
        uint32_t u;
        memcpy(&u, &v, 4);
        uint16_t h = (uint16_t)(u >> 16);
        if (fwrite(&h, 2, 1, f) != 1)
            return -1;
    }
    return 0;
}

/* Draft heads as their makers' checkpoint has them, and its configuration:
   0, or -1. */
static int write_heads(const char *st_path, const char *cfg_path)
{
    uint64_t o = (uint64_t)CKPT_V * DM * 2, w = (uint64_t)CKPT_V * RANK * 2;
    char hdr[1024];
    int hn = snprintf(
        hdr, sizeof hdr,
        "{\"diffusion_markov_head.w1\":{\"dtype\":\"BF16\",\"shape\":[%d,%d],"
        "\"data_offsets\":[0,%llu]},"
        "\"diffusion_markov_head.w2\":{\"dtype\":\"BF16\",\"shape\":[%d,%d],"
        "\"data_offsets\":[%llu,%llu]},"
        "\"diffusion_output_layer.weight\":{\"dtype\":\"BF16\","
        "\"shape\":[%d,%d],\"data_offsets\":[%llu,%llu]}}",
        CKPT_V, RANK, (unsigned long long)w, RANK, CKPT_V,
        (unsigned long long)w, (unsigned long long)(2 * w), CKPT_V, DM,
        (unsigned long long)(2 * w), (unsigned long long)(2 * w + o));
    uint64_t len = (uint64_t)hn;
    FILE *f = fopen(st_path, "wb");
    int ok = f && fwrite(&len, 8, 1, f) == 1 && fwrite(hdr, 1, len, f) == len &&
             put_bf16(f, "w1", (uint64_t)CKPT_V * RANK, 0.5f) == 0 &&
             put_bf16(f, "w2", (uint64_t)CKPT_V * RANK, 0.5f) == 0 &&
             put_bf16(f, "out", (uint64_t)CKPT_V * DM, 0.2f) == 0;
    if (f)
        ok &= fclose(f) == 0;
    f = fopen(cfg_path, "w");
    ok = ok && f &&
         fprintf(f,
                 "{\"vocab_size\": %d, \"hidden_size\": %d, "
                 "\"single_forward\": {\"block_size\": 16, "
                 "\"mask_token_id\": 4, \"markov_rank\": %d}}\n",
                 CKPT_V, DM, RANK) > 0;
    if (f)
        ok &= fclose(f) == 0;
    return ok ? 0 : -1;
}

enum { NEW = 24 }; /* tokens of a reply */

/* A reply to TOK's first three tokens: 1, or 0. */
static int reply(struct janas_llm_model *m, int drafts, float temperature,
                 int32_t *out, struct janas_gen_stats *st)
{
    struct janas_gen_options o = {.spec_mode =
                                      drafts ? JANAS_SPEC_MTP : JANAS_SPEC_OFF,
                                  .spec_k = 7,
                                  .eos = -1,
                                  .temperature = temperature,
                                  .seed = 11};
    return janas_llm_generate(m, TOK, 3, NEW, &o, out, st) == NEW;
}

/* The model as a JNS with its draft heads beside it: a greedy reply with
   the drafts is the reply without; a sampled one runs. */
static void drafts(const char *path, const char *scratch)
{
    char exe[4096], js[700], hs[700], st[700], cf[700], cmd[9000];
    ssize_t el = readlink("/proc/self/exe", exe, sizeof exe - 1);
    if (el <= 0)
        return;
    exe[el] = 0;
    *strrchr(exe, '/') = 0;
    snprintf(js, sizeof js, "%s/model.jns", scratch);
    snprintf(hs, sizeof hs, "%s/heads.jns", scratch);
    snprintf(st, sizeof st, "%s/heads.safetensors", scratch);
    snprintf(cf, sizeof cf, "%s/config.json", scratch);
    snprintf(cmd, sizeof cmd, "'%s/gguf2jns' '%s' '%s' >/dev/null 2>&1", exe,
             path, js);
    struct shape plain = {.skip_bias = 0.0f, .zero_down = 0};
    char tool[4200];
    snprintf(tool, sizeof tool, "%s/hf2jns_zaya", exe);
    if (access(tool, X_OK) != 0) {
        printf("  no hf2jns_zaya beside the test: the drafts not checked\n");
        return;
    }
    if (write_zaya(path, &plain) != 0 || system(cmd) != 0 ||
        write_heads(st, cf) != 0) {
        CHECK(0, "the model as a JNS, or its heads' checkpoint: not written");
        return;
    }
    snprintf(cmd, sizeof cmd, "'%s' '%s' '%s' '%s' '%s' >/dev/null 2>&1", tool,
             js, cf, st, hs);
    CHECK(system(cmd) == 0, "the draft heads were not converted");
    static int32_t plain_out[NEW], draft_out[NEW];
    struct janas_gen_stats a, b;
    heads_path = hs;
    struct janas_llm_model *m = open_model(js);
    heads_path = NULL;
    if (!m)
        return;
    int ok =
        reply(m, 0, 0.0f, plain_out, &a) && reply(m, 1, 0.0f, draft_out, &b);
    CHECK(ok, "no greedy reply");
    CHECK(ok && !memcmp(plain_out, draft_out, sizeof plain_out),
          "the greedy reply with the model's drafts is not the reply without");
    CHECK(ok && b.drafted > 0 && b.spec_passes > 0,
          "no draft was made (%u drafted in %u passes)", b.drafted,
          b.spec_passes);
    ok = ok && reply(m, 1, 0.8f, draft_out, &b);
    for (int i = 0; ok && i < NEW; i++)
        ok = draft_out[i] >= 0 && draft_out[i] < NV;
    CHECK(ok, "no sampled reply with the model's drafts");
    janas_llm_model_free(m);
}

static int rm_one(const char *p, const struct stat *st, int flag,
                  struct FTW *ftw)
{
    (void)st;
    (void)flag;
    (void)ftw;
    return remove(p);
}

/* The model with experts the GPU's whole pass reads - the one that takes
   its experts, and the one whose router takes none - on the CPU and then
   on the GPU both ways; what the engine writes for itself goes to a
   folder of the test's own, removed after. */
static void gpu_whole(const char *path)
{
    const float skip[2] = {0.0f, 10.0f};
    for (int i = 0; i < 2; i++) {
        struct shape q = {.skip_bias = skip[i], .zero_down = 0, .q4k = 1};
        if (write_zaya(path, &q) != 0 || !by_cpu(path)) {
            CHECK(0, "the model for the GPU: no logits on the CPU");
            break;
        }
        gpu_case(path, 0);
        gpu_case(path, 1);
    }
}

int main(int argc, char **argv)
{
    /* a test that deadlocks must fail, not hold the suite for ever */
    alarm(300);
    self_path = argv[0];
    /* a GPU case of the test above: the model is written, the settings are
       in the environment; the CPU's logits again, then the GPU's */
    if (argc == 4 && !strcmp(argv[1], "gpu")) {
        if (!by_cpu(argv[2])) {
            printf("FAIL: the GPU's case: no logits on the CPU\n");
            return 1;
        }
        int bad = gpu_passes(argv[2], atoi(argv[3]));
        fflush(stdout);
        return bad ? 1 : 0;
    }
    /* in $HOME/tmp, as the other tests' files */
    const char *home = getenv("HOME");
    char path[600], state_path[600], scratch[600];
    snprintf(path, sizeof path, "%s/tmp/janas-test-zaya-%d.gguf",
             home ? home : ".", (int)getpid());
    snprintf(state_path, sizeof state_path, "%s/tmp/janas-test-zaya-%d.state",
             home ? home : ".", (int)getpid());
    snprintf(scratch, sizeof scratch, "%s/tmp/janas-test-zaya-%d.d",
             home ? home : ".", (int)getpid());
    /* the GPU's whole pass asked for, and what the engine writes for
       itself kept in a folder of the test's own: said before the first
       model, as these are read once a process (the models open their GPU
       by their options, the CPU's ones none) */
    const char *env[][2] = {{"JANAS_NPU", "0"},
                            {"JANAS_TUNE", "0"},
                            {"JANAS_GPU_ALWAYS", "1"},
                            {"JANAS_GPU_TOKEN", "1"},
                            {"JANAS_GPU_BLOCK", "1"},
                            {"JANAS_GPU_MOE", "1"},
                            {"JANAS_GPU_FAST_PROMPT", "0"},
                            {"XDG_CACHE_HOME", scratch},
                            {"XDG_CONFIG_HOME", scratch},
                            {"XDG_DATA_HOME", scratch},
                            {"XDG_STATE_HOME", scratch}};
    unsetenv("JANAS_GPU");
    mkdir(scratch, 0700);
    for (size_t i = 0; i < sizeof env / sizeof *env; i++)
        setenv(env[i][0], env[i][1], 1);
    struct shape plain = {.skip_bias = 0.0f, .zero_down = 0};
    if (write_zaya(path, &plain) != 0) {
        printf("FAIL: the model's file was not written\n");
        return 1;
    }
    passes(path);
    states(path, state_path);
    no_expert(path);
    if (write_zaya(path, &plain) == 0)
        shifts(path);
    gpu_whole(path);
    drafts(path, scratch);
    nftw(scratch, rm_one, 16, FTW_DEPTH | FTW_PHYS);
    unlink(path);
    printf("test_zaya: %s\n", failures ? "FAILED" : "ok");
    return failures ? 1 : 0;
}
#endif
