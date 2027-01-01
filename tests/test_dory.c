/* SPDX-License-Identifier: GPL-3.0-or-later
   Copyright (C) 2027 Maurizio Cammalleri */
/*
 * test_dory.c - what NVIDIA's Dory 2.0 asks of the file handle and of the
 * chat, with no model file.
 *
 * The model runs a block of its file's layers several times between input
 * and output layers: the handle shows the layers as they are run
 * (janas_jns_loop_span), each shown layer with the tables of the file's
 * layer it is (janas_jns_file_layer), and a tensor named by a shown layer
 * is the file's. A whole model looped (Nanbeige, janas_jns_loop) is the
 * span from the first layer to the last.
 *
 * Its file says nothing of sampling and its card does (temperature 1,
 * top-p 0.95): those are the model's own where the file is silent.
 *
 * And a toy Dory, written here as a GGUF file in $HOME/tmp (Linux): nine
 * layers - three input, a block of three, three output, each a gated
 * delta product, an attention and a feed-forward - 256 wide, every matrix
 * BF16. It opens; a block gives its tokens' logits one by one; the loops
 * reach the logits (one loop gives others than two), and a count past the
 * model's most is that most; tokens taken back and computed again give the
 * same logits (the recurrent layers replay their log, a shown layer its
 * own); the loops' shared attention cache gives the first token's logits
 * of the cache a loop and others after it; a pattern that is not as long
 * as the layers is refused.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include <math.h>
#include <stdint.h>

#include "llm/chat.h"
#include "llm/jns.h"
#include "llm/model.h"

static int failures;

#define CHECK(c, ...)                                                          \
    do {                                                                       \
        if (!(c)) {                                                            \
            printf(__VA_ARGS__);                                               \
            printf("\n");                                                      \
            failures++;                                                        \
        }                                                                      \
    } while (0)

/* A handle of n layers and ne experts a layer, each layer's slot_bytes its
   own number + 1 and each expert's offset 100 * layer + expert. */
static struct janas_jns handle(uint32_t n, uint32_t ne)
{
    struct janas_jns j = {0};
    j.h.n_layer = n;
    j.h.n_expert = ne;
    j.layers = calloc(n, sizeof(*j.layers));
    j.expert_offset = calloc((size_t)n * ne + 1, 8);
    j.expert_sum = calloc((size_t)n * ne + 1, 8);
    if (!j.layers || !j.expert_offset || !j.expert_sum)
        abort();
    for (uint32_t l = 0; l < n; l++) {
        j.layers[l].slot_bytes = l + 1;
        for (uint32_t e = 0; e < ne; e++)
            j.expert_offset[(size_t)l * ne + e] = 100 * l + e;
    }
    return j;
}

static void release(struct janas_jns *j)
{
    free(j->layers);
    free(j->expert_offset);
    free(j->expert_sum);
}

static void test_span(void)
{
    /* 2 input layers, a block of 3 run 3 times, 2 output layers */
    static const uint32_t want[13] = {0, 1, 2, 3, 4, 2, 3, 4, 2, 3, 4, 5, 6};
    struct janas_jns j = handle(7, 2);
    CHECK(janas_jns_file_layer(&j, 5) == 5,
          "a handle that loops nothing shows another layer");
    int rc = janas_jns_loop_span(&j, 2, 3, 3);
    CHECK(rc == 0 && j.h.n_layer == 13, "the span: rc %d, %u layers shown", rc,
          j.h.n_layer);
    for (uint32_t l = 0; rc == 0 && l < 13; l++) {
        CHECK(janas_jns_file_layer(&j, l) == want[l],
              "shown layer %u is the file's %u, not %u", l,
              janas_jns_file_layer(&j, l), want[l]);
        CHECK(j.layers[l].slot_bytes == want[l] + 1,
              "shown layer %u has another layer's table", l);
        CHECK(j.expert_offset[(size_t)l * 2 + 1] == 100 * want[l] + 1,
              "shown layer %u has another layer's experts", l);
    }
    CHECK(janas_jns_loop_span(&j, 0, 1, 2) != 0,
          "a handle looped already was looped again");
    release(&j);
    /* one loop: nothing changes */
    struct janas_jns k = handle(7, 1);
    CHECK(janas_jns_loop_span(&k, 2, 3, 1) == 0 && k.h.n_layer == 7 &&
              janas_jns_file_layer(&k, 6) == 6,
          "one loop changed the handle");
    /* spans outside the layers */
    CHECK(janas_jns_loop_span(&k, 5, 3, 2) != 0, "a span past the last layer");
    CHECK(janas_jns_loop_span(&k, 8, 1, 2) != 0, "a span that begins past");
    CHECK(janas_jns_loop_span(&k, 0, 0, 2) != 0, "a span of no layers");
    /* a block at the end, and one at the start */
    CHECK(janas_jns_loop_span(&k, 5, 2, 2) == 0 && k.h.n_layer == 9 &&
              janas_jns_file_layer(&k, 7) == 5 &&
              janas_jns_file_layer(&k, 8) == 6,
          "a block at the end of the layers");
    release(&k);
    struct janas_jns f = handle(4, 1);
    CHECK(janas_jns_loop_span(&f, 0, 2, 2) == 0 && f.h.n_layer == 6 &&
              janas_jns_file_layer(&f, 2) == 0 &&
              janas_jns_file_layer(&f, 3) == 1 &&
              janas_jns_file_layer(&f, 4) == 2 &&
              janas_jns_file_layer(&f, 5) == 3,
          "a block at the start of the layers");
    release(&f);
}

static void test_sampling(void)
{
    struct janas_jns j = {0};
    uint8_t none[8] = {0}; /* metadata of no keys */
    j.metadata = none;
    j.h.metadata_bytes = sizeof(none);
    janas_llm *llm = calloc(1, sizeof(*llm));
    if (!llm)
        abort();
    snprintf(j.h.arch, sizeof(j.h.arch), "dory2");
    janas_api_read_rec(llm, &j);
    CHECK(llm->rec.temperature == 1.0f && llm->rec.top_p == 0.95f &&
              llm->rec.top_k < 0,
          "a Dory's own sampling: temperature %g, top-p %g, top-k %d",
          (double)llm->rec.temperature, (double)llm->rec.top_p,
          (int)llm->rec.top_k);
    snprintf(j.h.arch, sizeof(j.h.arch), "qwen3");
    janas_api_read_rec(llm, &j);
    CHECK(llm->rec.temperature < 0 && llm->rec.top_p < 0,
          "a silent file of another family was given a sampling");
    free(llm);
}

/* ---- a toy Dory as a GGUF file ---- */

#ifdef __linux__

enum {
    TD = 256,
    TV = 512,
    TFF = 512,
    TC = 64,
    TRK = 256,
    T_F32 = 0,
    T_BF16 = 30
};
#define T_PATTERN "M*-M*-M*-"

struct wbuf {
    uint8_t *p;
    size_t n, cap;
};

static void wput(struct wbuf *b, const void *s, size_t n)
{
    if (b->n + n > b->cap) {
        b->cap = (b->n + n) * 2 + 4096;
        b->p = realloc(b->p, b->cap);
        if (!b->p)
            abort();
    }
    memcpy(b->p + b->n, s, n);
    b->n += n;
}

static void w32(struct wbuf *b, uint32_t v)
{
    wput(b, &v, 4);
}

static void w64(struct wbuf *b, uint64_t v)
{
    wput(b, &v, 8);
}

static void wstr(struct wbuf *b, const char *s)
{
    w64(b, strlen(s));
    wput(b, s, strlen(s));
}

static void kv_u(struct wbuf *b, const char *k, uint32_t v)
{
    char key[96];
    snprintf(key, sizeof key, "dory2.%s", k);
    wstr(b, key), w32(b, 4), w32(b, v);
}

static void kv_s(struct wbuf *b, const char *k, const char *v)
{
    wstr(b, k), w32(b, 8), wstr(b, v);
}

struct ten {
    char name[96];
    uint64_t d0, d1;
    uint32_t type;
};

/* the toy's tensors, in the file's order: into t, their number returned */
static int toy_tensors(struct ten *t)
{
    int n = 0;
#define TEN(nm, a, b, ty)                                                      \
    do {                                                                       \
        snprintf(t[n].name, sizeof t[n].name, "%s", nm);                       \
        t[n].d0 = a, t[n].d1 = b, t[n].type = ty;                              \
        n++;                                                                   \
    } while (0)
#define LIN(nm, in, out)                                                       \
    do {                                                                       \
        char w_[96];                                                           \
        snprintf(w_, sizeof w_, "%s.weight", nm);                              \
        TEN(w_, in, out, T_BF16);                                              \
        snprintf(w_, sizeof w_, "%s.bias", nm);                                \
        TEN(w_, out, 0, T_F32);                                                \
    } while (0)
    TEN("token_embd.weight", TD, TV, T_BF16);
    TEN("output_norm.weight", TD, 0, T_F32);
    TEN("output.weight", TD, TV, T_BF16);
    LIN("loop_cond_up", 2 * TC, TC);
    LIN("loop_cond_down", TC, TC);
    LIN("loop_entry_gamma", TC, TD);
    LIN("loop_entry_beta", TC, TD);
    LIN("loop_exit_gate", TC, TD);
    LIN("loop_input_mix", TC, TD);
    LIN("state_update", TD, TD);
    TEN("loop_entry_norm.weight", TD, 0, T_F32);
    TEN("state_alpha.weight", TD, 0, T_F32);
    for (int p = 0; p < 9; p++) {
        char nm[64];
#define BLK(suffix, a, b, ty)                                                  \
    do {                                                                       \
        snprintf(nm, sizeof nm, "blk.%d.%s", p, suffix);                       \
        TEN(nm, a, b, ty);                                                     \
    } while (0)
        BLK("attn_norm.weight", TD, 0, T_F32);
        if (p >= 3) {
            static const char *const cn[3] = {"loop_gamma", "loop_beta",
                                              "loop_gate"};
            for (int i = 0; i < 3; i++) {
                snprintf(nm, sizeof nm, "blk.%d.%s", p, cn[i]);
                LIN(nm, TC, TD);
            }
            snprintf(nm, sizeof nm, "blk.%d.loop_adapter_gate", p);
            LIN(nm, TC, TRK);
            BLK("loop_adapter_down.weight", TD, TRK, T_BF16);
            BLK("loop_adapter_up.weight", TRK, TD, T_BF16);
        }
        char c = T_PATTERN[p];
        if (c == 'M') { /* 2 key heads of 64, 4 value heads, 3 steps */
            BLK("attn_q.weight", TD, 128, T_BF16);
            BLK("attn_k.weight", TD, 3 * 128, T_BF16);
            BLK("attn_v.weight", TD, 3 * 256, T_BF16);
            BLK("attn_gate.weight", TD, 256, T_BF16);
            BLK("ssm_alpha.weight", TD, 4, T_BF16);
            BLK("ssm_beta.weight", TD, 12, T_BF16);
            BLK("ssm_a", 4, 0, T_F32);
            BLK("ssm_dt.bias", 4, 0, T_F32);
            BLK("ssm_conv1d.weight", 4, 3 * 256 + 4 * 128, T_F32);
            BLK("ssm_norm.weight", 256, 0, T_F32);
            BLK("ssm_out.weight", 256, TD, T_BF16);
        } else if (c == '*') { /* 4 heads of 64 on 2 KV heads */
            BLK("attn_q.weight", TD, 256, T_BF16);
            BLK("attn_k.weight", TD, 128, T_BF16);
            BLK("attn_v.weight", TD, 128, T_BF16);
            BLK("attn_output.weight", 256, TD, T_BF16);
        } else {
            BLK("ffn_up.weight", TD, TFF, T_BF16);
            BLK("ffn_down.weight", TFF, TD, T_BF16);
        }
#undef BLK
    }
#undef LIN
#undef TEN
    return n;
}

static uint64_t ten_bytes(const struct ten *t)
{
    uint64_t n = t->d0 * (t->d1 ? t->d1 : 1);
    return t->type == T_F32 ? 4 * n : 2 * n;
}

/* weight i of tensor k: small, signed, scattered; the norms' are 1 */
static float toy_weight(const struct ten *t, int k, uint64_t i)
{
    if (strstr(t->name, "norm.weight"))
        return 1.0f;
    uint64_t h = ((uint64_t)(k + 1) << 32 | i) * 0x9E3779B97F4A7C15ull;
    float u = (float)((h >> 40) % 2001) / 1000.0f - 1.0f; /* -1 .. 1 */
    if (strstr(t->name, "ssm_a"))
        return -0.5f - 0.25f * (float)(i % 3); /* decays below 1 */
    if (strstr(t->name, "conv1d"))
        return 0.5f * u;
    if (strstr(t->name, "token_embd") || strstr(t->name, "output.weight"))
        return u;
    return (t->type == T_F32 ? 0.1f : 0.08f) * u;
}

/* The toy at path: loops the file's count, pattern its letters. 0 or -1. */
static int toy_write(const char *path, uint32_t loops, const char *pattern)
{
    static struct ten t[200];
    int nt = toy_tensors(t);
    struct wbuf b = {0};
    wput(&b, "GGUF", 4);
    w32(&b, 3);
    w64(&b, (uint64_t)nt);
    w64(&b, 25); /* the keys below */
    kv_s(&b, "general.architecture", "dory2");
    kv_u(&b, "block_count", 9);
    kv_u(&b, "context_length", 4096);
    kv_u(&b, "embedding_length", TD);
    kv_u(&b, "feed_forward_length", TFF);
    kv_u(&b, "attention.head_count", 4);
    kv_u(&b, "attention.head_count_kv", 2);
    kv_u(&b, "attention.key_length", 64);
    kv_u(&b, "attention.value_length", 64);
    kv_u(&b, "input_layer_count", 3);
    kv_u(&b, "recurrent_layer_count", 3);
    kv_u(&b, "output_layer_count", 3);
    kv_u(&b, "num_loops", loops);
    kv_s(&b, "dory2.layer_pattern", pattern);
    kv_s(&b, "dory2.recurrent_kv_cache_mode", "per_loop");
    kv_u(&b, "loop_conditioning.hidden_size", TC);
    kv_u(&b, "loop_conditioning.max_loops", 4);
    kv_u(&b, "loop_adapter_rank", TRK);
    kv_u(&b, "loop_input_mixing", 1);
    kv_u(&b, "ssm.conv_kernel", 4);
    kv_u(&b, "ssm.inner_size", 256);
    kv_u(&b, "ssm.state_size", 64);
    kv_u(&b, "ssm.time_step_rank", 4);
    kv_u(&b, "ssm.group_count", 2);
    kv_u(&b, "ssm.householder_count", 3);
    float eps = 1e-5f;
    wstr(&b, "dory2.attention.layer_norm_rms_epsilon"), w32(&b, 6);
    wput(&b, &eps, 4);
    /* (26 keys with the epsilon: the count is patched) */
    uint64_t nk = 26;
    memcpy(b.p + 16, &nk, 8);
    uint64_t off = 0;
    for (int i = 0; i < nt; i++) {
        wstr(&b, t[i].name);
        w32(&b, t[i].d1 ? 2 : 1);
        w64(&b, t[i].d0);
        if (t[i].d1)
            w64(&b, t[i].d1);
        w32(&b, t[i].type);
        w64(&b, off);
        off += (ten_bytes(&t[i]) + 31) / 32 * 32;
    }
    while (b.n % 32)
        wput(&b, "", 1);
    for (int k = 0; k < nt; k++) {
        uint64_t n = t[k].d0 * (t[k].d1 ? t[k].d1 : 1);
        for (uint64_t i = 0; i < n; i++) {
            float v = toy_weight(&t[k], k, i);
            if (t[k].type == T_F32) {
                wput(&b, &v, 4);
            } else {
                uint32_t u;
                memcpy(&u, &v, 4);
                uint16_t h = (uint16_t)(u >> 16);
                wput(&b, &h, 2);
            }
        }
        while (b.n % 32)
            wput(&b, "", 1);
    }
    FILE *f = fopen(path, "wb");
    int ok = f && fwrite(b.p, 1, b.n, f) == b.n;
    if (f)
        ok &= fclose(f) == 0;
    free(b.p);
    return ok ? 0 : -1;
}

static struct janas_llm_model *toy_open(const char *path, uint32_t loops,
                                        int cache, char *err, size_t len)
{
    static const int cpus[2] = {0, 1};
    struct janas_llm_options o = {.cache_bytes = 64u << 20,
                                  .n_ctx = 64,
                                  .compute_cpus = cpus,
                                  .n_compute = 2,
                                  .io_cpus = cpus,
                                  .n_io = 1,
                                  .loops = loops,
                                  .loop_cache = cache};
    return janas_llm_model_load(path, &o, err, len);
}

static const int32_t TOK[6] = {1, 7, 3, 300, 41, 7};

/* the logits after each of the six tokens, one call a token: 1 or 0 */
static int toy_steps(const char *path, uint32_t loops, int cache,
                     float out[6][TV])
{
    char err[256] = "";
    struct janas_llm_model *m = toy_open(path, loops, cache, err, sizeof err);
    int ok = m != NULL && janas_llm_model_n_vocab(m) == TV;
    for (uint32_t j = 0; ok && j < 6; j++)
        ok = janas_llm_model_forward(m, TOK + j, 1, j, out[j], 0) == 0;
    if (m)
        janas_llm_model_free(m);
    if (!ok)
        printf("toy Dory: %s\n", err);
    return ok;
}

static double apart(const float *a, const float *b)
{
    double d = 0;
    for (int v = 0; v < TV; v++)
        d = fmax(d, fabs((double)a[v] - b[v]));
    return d;
}

static void test_toy(void)
{
    static float two[6][TV], one[6][TV], last[6][TV], blk[TV], again[TV];
    char path[512], err[256] = "";
    const char *home = getenv("HOME");
    snprintf(path, sizeof path, "%s/tmp/janas_test_dory_%d.gguf",
             home ? home : ".", (int)getpid());
    int ok = toy_write(path, 2, T_PATTERN) == 0 && toy_steps(path, 0, 0, two);
    CHECK(ok, "a toy Dory: no logits");
    if (!ok) {
        remove(path);
        return;
    }
    double mag = 0;
    for (int v = 0; v < TV; v++) {
        CHECK(isfinite(two[5][v]), "a toy Dory's logit %d is %g", v,
              (double)two[5][v]);
        mag = fmax(mag, fabs((double)two[5][v]));
    }
    CHECK(mag > 0, "a toy Dory's logits are all zero");
    /* a block, then the last two tokens taken back and computed again */
    struct janas_llm_model *m = toy_open(path, 0, 0, err, sizeof err);
    uint32_t most = 0;
    ok = m && janas_llm_model_forward(m, TOK, 6, 0, blk, 0) == 0;
    CHECK(ok && !memcmp(blk, two[5], sizeof blk),
          "a toy Dory: a block's logits differ from its tokens' one by one");
    CHECK(m && janas_llm_model_loops(m, &most) == 2 && most == 4,
          "a toy Dory says other loops than its file's 2 of 4");
    ok = ok && janas_llm_model_forward(m, TOK + 4, 2, 4, again, 0) == 0;
    CHECK(ok && !memcmp(again, two[5], sizeof again),
          "a toy Dory: two tokens taken back and computed again give other "
          "logits");
    if (m)
        janas_llm_model_free(m);
    /* the loops reach the logits; past the most, the most */
    ok = toy_steps(path, 1, 0, one);
    CHECK(ok && apart(one[5], two[5]) > 1e-3 * mag,
          "one loop gives two loops' logits (%g apart, largest %g)",
          apart(one[5], two[5]), mag);
    m = toy_open(path, 9, 0, err, sizeof err);
    CHECK(m && janas_llm_model_loops(m, NULL) == 4,
          "nine loops asked of a model of four at most: not four");
    if (m)
        janas_llm_model_free(m);
    /* one cache for the loops: the first token as a cache a loop, then not */
    ok = toy_steps(path, 0, 2, last);
    CHECK(ok && !memcmp(last[0], two[0], sizeof last[0]),
          "the loops' shared cache changes the first token's logits");
    CHECK(ok && apart(last[5], two[5]) > 1e-4 * mag,
          "the loops' shared cache gives a cache a loop's logits (%g apart, "
          "largest %g)",
          apart(last[5], two[5]), mag);
    /* a pattern shorter than the layers */
    CHECK(toy_write(path, 2, "M*-M*-M*") == 0, "the toy cannot be written");
    m = toy_open(path, 0, 0, err, sizeof err);
    CHECK(m == NULL, "a pattern shorter than the layers was not refused");
    if (m)
        janas_llm_model_free(m);
    remove(path);
}
#else
static void test_toy(void)
{
}
#endif

int main(void)
{
    test_span();
    test_sampling();
    test_toy();
    if (failures) {
        printf("test_dory: %d failures\n", failures);
        return 1;
    }
    printf("test_dory: ok\n");
    return 0;
}
