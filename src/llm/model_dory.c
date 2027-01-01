/* SPDX-License-Identifier: GPL-3.0-or-later
   Copyright (C) 2027 Maurizio Cammalleri */
/*
 * model_dory.c - NVIDIA's Dory 2.0 (dory2, Nemotron Labs Dory2.0-4B): its
 * hyperparameters, its layers and their loop, on Nemotron-H's frame
 * (model_nh.c calls here).
 *
 * The file holds input layers, a block of layers and output layers; the
 * model runs the block several times (one to four, as asked: the file says
 * a count, a request may say another), so the layers it runs are the input
 * ones, the block's once a loop, the output ones. The handle shows them so
 * (janas_jns_loop_span): every shown layer its own state.
 *
 * A layer is one part with its norm (attn_norm) and its residual, the part
 * told by a letter of the file's pattern:
 *   M   a gated delta product (model_gdp.c), its state a value head
 *   *   an attention with no rotation and no norm on its heads
 *   -   a feed-forward, down(relu(up x)^2)
 *
 * The loops are told apart by a condition, 256 numbers made of the loop's
 * place and of the number of loops: c = cond_down(silu(cond_up(e(progress)
 * | e(budget)))), progress (k + 1) / loops, budget loops / max_loops, e(v)
 * the cosines then the sines of 100 v f_i, f_i = 100^(-i / 128). A layer of
 * the block, and the output layers with the last loop's condition, use it
 * four ways, each a small matrix on c:
 *   the normalized input times 1 + gamma(c), plus beta(c)
 *   an adapter on it: up(down(x) * adapter_gate(c)) added
 *   the part's output times 1 + gate(c) before the residual
 * All of it depends on the loop alone, so the vectors are made once, when
 * the model is opened, a shown layer its own.
 *
 * Around the block: h = the input layers' output, state = h. A loop reads
 * state + h - from the second loop on normalized (entry_norm), times 1 +
 * entry_gamma(c), plus entry_beta(c), plus h times input_mix(c) - runs the
 * block's layers to x, and then
 *   b     = sigmoid(state_update(state + h)) * softplus(state_alpha)
 *   new   = state + b (x - state)
 *   state = state + (new - state) * (exit_gate(c) [+ 1 in the first loop])
 * The output layers read the last state.
 *
 * An attention of the block keeps its keys and values a loop
 * (recurrent_kv_cache_mode per_loop) or all its loops in one place, each
 * writing over the one before (last_loop): a shown layer takes the slot of
 * its first loop's twin then. The recurrent states are a loop's always.
 *
 * The products: the file's matrices are BF16, and a product of theirs
 * reads the floats themselves, rounded to bf16 as llama.cpp's does
 * (janas_m_bf16_product: the CPU's eight lanes, which the GPU and the NPU
 * follow); a matrix of another type - a file quantized by others - reads
 * the activations in Q8_K, as every product of the engine
 * (janas_m_dory_product).
 *
 * What is computed is the dory2.cpp of the llama.cpp branch NVIDIA's model
 * card names (pull request 32766 of llama.cpp, not merged on 1 January
 * 2027), the reference the logits are compared against.
 */
#define _GNU_SOURCE
#include <math.h>
#include <stdlib.h>
#include <string.h>

#include "bf16.h"
#include "gpu_token.h"
#include "matvec.h"
#include "vmath.h"

#include "model_impl.h"

#define DY_STEPS 3     /* model_gdp.c's updates a token */
#define DY_MAX_LOOPS 8 /* the loops a file may ask for */

static int meta_u32(struct janas_llm_model *m, const char *suffix, uint32_t *v)
{
    char key[128];
    snprintf(key, sizeof(key), "%.32s.%s", m->j.h.arch, suffix);
    return janas_jns_meta_u32(&m->j, key, v);
}

static int meta_f32(struct janas_llm_model *m, const char *suffix, float *v)
{
    char key[128];
    snprintf(key, sizeof(key), "%.32s.%s", m->j.h.arch, suffix);
    return janas_jns_meta_f32(&m->j, key, v);
}

static int meta_str(struct janas_llm_model *m, const char *suffix, char *out,
                    size_t len)
{
    char key[128];
    snprintf(key, sizeof(key), "%.32s.%s", m->j.h.arch, suffix);
    return janas_jns_meta_str(&m->j, key, out, len);
}

/* The loops to run: JANAS_DORY_LOOPS, else the caller's, else the file's;
   at most the model's. */
static uint32_t loops_asked(uint32_t asked, uint32_t file_loops,
                            uint32_t max_loops)
{
    const char *e = getenv("JANAS_DORY_LOOPS");
    uint32_t n = e ? (uint32_t)atoi(e) : asked ? asked : file_loops;
    if (n < 1)
        n = 1;
    return n > max_loops ? max_loops : n;
}

uint32_t janas_llm_model_loops(const struct janas_llm_model *m, uint32_t *max)
{
    if (max)
        *max = m->dy_max_loops;
    return m->dy_loops;
}

int janas_llm_model_loop_shared(const struct janas_llm_model *m)
{
    return m->dy_loops && m->dy_last_loop;
}

int janas_m_dory_unroll(struct janas_llm_model *m, uint32_t loops, int cache,
                        char *err, size_t err_len)
{
    uint32_t file_loops = 0, max_loops = 0, mix = 0;
    char mode[32] = "";
    if (meta_u32(m, "input_layer_count", &m->dy_in) ||
        meta_u32(m, "recurrent_layer_count", &m->dy_rec) ||
        meta_u32(m, "output_layer_count", &m->dy_out) ||
        meta_u32(m, "num_loops", &file_loops) ||
        meta_u32(m, "loop_conditioning.hidden_size", &m->dy_cond) ||
        meta_u32(m, "loop_conditioning.max_loops", &max_loops) ||
        meta_u32(m, "loop_adapter_rank", &m->dy_rank) ||
        meta_str(m, "layer_pattern", m->dy_pattern, sizeof(m->dy_pattern)) ||
        m->j.h.n_layer >= sizeof(m->dy_pattern) ||
        meta_str(m, "recurrent_kv_cache_mode", mode, sizeof(mode))) {
        snprintf(err, err_len, "Dory 2.0: the loop's metadata missing");
        return -1;
    }
    meta_u32(m, "loop_input_mixing", &mix);
    m->dy_mix = mix != 0;
    const char *asked = getenv("JANAS_DORY_CACHE");
    if (asked)
        snprintf(mode, sizeof(mode), "%s", asked);
    else if (cache == 1 || cache == 2)
        snprintf(mode, sizeof(mode), "%s",
                 cache == 1 ? "per_loop" : "last_loop");
    uint32_t nl = m->j.h.n_layer;
    if (!m->dy_rec || !file_loops || !max_loops || max_loops > DY_MAX_LOOPS ||
        file_loops > max_loops || m->dy_in > nl || m->dy_rec > nl - m->dy_in ||
        m->dy_in + m->dy_rec + m->dy_out != nl || strlen(m->dy_pattern) != nl ||
        strspn(m->dy_pattern, "M*-") != nl || !m->dy_cond || m->dy_cond % 2 ||
        m->dy_cond > 4096 || m->dy_rank == 0 || m->dy_rank % JANAS_QK ||
        (strcmp(mode, "per_loop") != 0 && strcmp(mode, "last_loop") != 0)) {
        snprintf(err, err_len,
                 "Dory 2.0: loop metadata the engine does not "
                 "take");
        return -1;
    }
    m->dy_last_loop = strcmp(mode, "last_loop") == 0;
    m->dy_max_loops = max_loops;
    m->dy_loops = loops_asked(loops, file_loops, max_loops);
    if (janas_jns_loop_span(&m->j, m->dy_in, m->dy_rec, m->dy_loops) != 0) {
        snprintf(err, err_len, "out of memory");
        return -1;
    }
    return 0;
}

/* The letter of shown layer l. */
static char letter(const struct janas_llm_model *m, uint32_t l)
{
    return m->dy_pattern[janas_jns_file_layer(&m->j, l)];
}

/* The loop shown layer l runs in: 0 for the input layers, the last loop
   for the output ones. */
static uint32_t loop_of(const struct janas_llm_model *m, uint32_t l)
{
    if (l < m->dy_in)
        return 0;
    uint32_t k = (l - m->dy_in) / m->dy_rec;
    return k < m->dy_loops ? k : m->dy_loops - 1;
}

int janas_m_dory_kind(struct janas_llm_model *m, uint32_t l)
{
    char c = letter(m, l);
    return c == 'M' ? JANAS_NH_MAMBA : c == '*' ? JANAS_NH_ATTN : JANAS_NH_FFN;
}

uint32_t janas_m_dory_slot(struct janas_llm_model *m, uint32_t l,
                           const struct layer *ly)
{
    if (ly->rec)
        return m->n_rec++;
    if (ly->nh_kind != JANAS_NH_ATTN)
        return UINT32_MAX;
    /* last_loop: the block's attentions write where their first loop's
       twin does */
    uint32_t k = loop_of(m, l);
    if (m->dy_last_loop && k > 0 && l < m->dy_in + m->dy_rec * m->dy_loops)
        return m->layers[l - k * m->dy_rec].slot;
    return m->n_attn++;
}

int janas_m_dory_params(struct janas_llm_model *m)
{
    uint32_t steps = 0, vh = 0, ff = 0;
    if (meta_u32(m, "attention.head_count", &m->n_head) ||
        meta_u32(m, "attention.head_count_kv", &m->n_head_kv) ||
        meta_u32(m, "attention.key_length", &m->head_dim) ||
        meta_f32(m, "attention.layer_norm_rms_epsilon", &m->eps) ||
        meta_u32(m, "feed_forward_length", &ff) ||
        meta_u32(m, "ssm.conv_kernel", &m->d_conv) ||
        meta_u32(m, "ssm.state_size", &m->ds) ||
        meta_u32(m, "ssm.group_count", &m->n_kh) ||
        meta_u32(m, "ssm.time_step_rank", &vh) ||
        meta_u32(m, "ssm.inner_size", &m->d_inner) ||
        meta_u32(m, "ssm.householder_count", &steps))
        return -1;
    /* no RoPE: the rotation tables are made for the head, never used */
    m->n_rot = m->head_dim;
    m->rope_base = 10000.0f;
    m->relu_clamp = 0.0f;
    m->decay_min = 0.0f;
    if (steps != DY_STEPS || m->n_head == 0 || m->n_head_kv == 0 ||
        m->n_head % m->n_head_kv || m->head_dim % 8 || m->head_dim > 512 ||
        m->d_model % JANAS_QK || (m->n_head * m->head_dim) % JANAS_QK ||
        m->d_conv < 2 || m->d_conv > MAX_CONV || m->n_kh == 0 ||
        m->n_kh > 256 || vh == 0 || vh % m->n_kh || vh > 4096 ||
        m->d_inner % vh || m->d_inner % JANAS_QK || m->ds % 8 ||
        m->ds > MAX_SSM_DIM || ff == 0 || ff % JANAS_QK || m->dy_cond > ff)
        return -1;
    /* a key group's rows, in its value heads (model_gdp.c) */
    m->gdp_vpg = vh / m->n_kh;
    m->ssm_hd = m->d_inner / m->n_kh;
    if (m->ssm_hd / m->gdp_vpg > MAX_SSM_DIM)
        return -1;
    /* a token's betas, one a step and value head: what the frame logs */
    m->n_vh = DY_STEPS * vh;
    /* v | k | q */
    m->gdp_vo = 0;
    m->gdp_ko = DY_STEPS * m->d_inner;
    m->gdp_qo = m->gdp_ko + DY_STEPS * m->n_kh * m->ds;
    m->conv_ch = m->gdp_qo + m->n_kh * m->ds;
    if (m->conv_ch % 8)
        return -1;
    /* ... then the output's gate */
    m->qkvz_dim = m->conv_ch + m->d_inner;
    /* float states, two uint16 units a number */
    m->ssm_per = (size_t)m->n_kh * m->ssm_hd * m->ds * 2;
    m->d_ff = ff;
    m->sh_ff = ff;
    return 0;
}

/* A tensor named name, of type type (0 f32, -1 any the products read) and
   shape d0 x d1 (d1 0: one dimension). */
static const struct janas_jns_tensor *named(struct janas_llm_model *m,
                                            const char *name, int type,
                                            uint64_t d0, uint64_t d1, char *err,
                                            size_t err_len)
{
    const struct janas_jns_tensor *t = janas_jns_tensor(&m->j, name);
    int ok = t && t->dims[0] == d0 && (d1 ? t->dims[1] == d1 : 1);
    if (ok)
        ok = type == 0 ? t->type == 0
                       : janas_qtype_block_size((int)t->type) != 0;
    if (!ok)
        snprintf(err, err_len, "tensor %s missing or unexpected", name);
    return ok ? t : NULL;
}

static const struct janas_jns_tensor *need(struct janas_llm_model *m,
                                           uint32_t l, const char *suffix,
                                           int type, uint64_t d0, uint64_t d1,
                                           char *err, size_t err_len)
{
    char name[96];
    snprintf(name, sizeof(name), "blk.%u.%s", l, suffix);
    return named(m, name, type, d0, d1, err, err_len);
}

/*
 * out = W c + b for a small linear of the file: prefix ".weight" (n_in x
 * n_out, any type the products read) and ".bias" (f32). In floats, once:
 * its input is a condition, the same for every token. 0, or -1.
 */
static int linear(struct janas_llm_model *m, const char *prefix, const float *c,
                  uint32_t n_in, float *out, uint32_t n_out, char *err,
                  size_t err_len)
{
    char name[96];
    snprintf(name, sizeof(name), "%s.weight", prefix);
    const struct janas_jns_tensor *w =
        named(m, name, -1, n_in, n_out, err, err_len);
    snprintf(name, sizeof(name), "%s.bias", prefix);
    const struct janas_jns_tensor *b =
        named(m, name, 0, n_out, 0, err, err_len);
    if (!w || !b)
        return -1;
    float *f = malloc((size_t)n_in * n_out * sizeof(float));
    if (!f) {
        snprintf(err, err_len, "out of memory");
        return -1;
    }
    janas_dequantize_rows((int)w->type, data(m, w), n_out, n_in, f);
    const float *bias = f32(m, b);
    for (uint32_t r = 0; r < n_out; r++) {
        float s = 0.0f;
        for (uint32_t i = 0; i < n_in; i++)
            s += f[(size_t)r * n_in + i] * c[i];
        out[r] = s + bias[r];
    }
    free(f);
    return 0;
}

/* The condition of loop k of loops: dy_cond numbers into c. */
static int condition(struct janas_llm_model *m, uint32_t k, uint32_t loops,
                     float *c, char *err, size_t err_len)
{
    uint32_t nc = m->dy_cond, half = nc / 2;
    float *e = malloc((size_t)3 * nc * sizeof(float));
    if (!e) {
        snprintf(err, err_len, "out of memory");
        return -1;
    }
    float v[2] = {(float)(k + 1) / (float)loops,
                  (float)(loops < m->dy_max_loops ? loops : m->dy_max_loops) /
                      (float)m->dy_max_loops};
    for (int s = 0; s < 2; s++)
        for (uint32_t i = 0; i < half; i++) {
            float f = expf((float)i * (-logf(100.0f) / (float)half));
            float a = f * (100.0f * v[s]);
            e[(size_t)s * nc + i] = cosf(a);
            e[(size_t)s * nc + half + i] = sinf(a);
        }
    float *h = e + 2 * nc;
    int rc = linear(m, "loop_cond_up", e, 2 * nc, h, nc, err, err_len);
    for (uint32_t i = 0; rc == 0 && i < nc; i++)
        h[i] = h[i] / (1.0f + expf(-h[i]));
    if (rc == 0)
        rc = linear(m, "loop_cond_down", h, nc, c, nc, err, err_len);
    free(e);
    return rc;
}

/* ggml's softplus: x past 20 as it is */
static inline float softplus(float x)
{
    return x > 20.0f ? x : log1pf(expf(x));
}

/* The vectors of the loops themselves, made once the first layer is
   loaded: each loop's condition, its entry and its exit. */
static int loops_load(struct janas_llm_model *m, char *err, size_t err_len)
{
    uint32_t dm = m->d_model, nc = m->dy_cond, L = m->dy_loops;
    const struct janas_jns_tensor *en = named(m, "loop_entry_norm.weight", 0,
                                              dm, 0, err, err_len),
                                  *sa = named(m, "state_alpha.weight", 0, dm, 0,
                                              err, err_len),
                                  *sb = named(m, "state_update.bias", 0, dm, 0,
                                              err, err_len);
    m->dy_update = named(m, "state_update.weight", -1, dm, dm, err, err_len);
    if (!en || !sa || !sb || !m->dy_update)
        return -1;
    m->dy_entry_norm = f32(m, en);
    m->dy_update_b = f32(m, sb);
    /* a loop: its condition, then entry scale, entry beta, input mix and
       exit gate, d_model each; after the loops softplus(state_alpha) */
    size_t per = nc + (size_t)4 * dm;
    m->dy_loop = calloc(L * per + dm, sizeof(float));
    if (!m->dy_loop) {
        snprintf(err, err_len, "out of memory");
        return -1;
    }
    for (uint32_t k = 0; k < L; k++) {
        float *c = m->dy_loop + k * per, *v = c + nc;
        if (condition(m, k, L, c, err, err_len) ||
            linear(m, "loop_entry_gamma", c, nc, v, dm, err, err_len) ||
            linear(m, "loop_entry_beta", c, nc, v + dm, dm, err, err_len) ||
            (m->dy_mix && linear(m, "loop_input_mix", c, nc, v + 2 * dm, dm,
                                 err, err_len)) ||
            linear(m, "loop_exit_gate", c, nc, v + 3 * dm, dm, err, err_len))
            return -1;
        for (uint32_t i = 0; i < dm; i++) {
            v[i] += 1.0f; /* 1 + gamma */
            if (k == 0)
                v[3 * dm + i] += 1.0f; /* the first loop's exit: + 1 */
        }
    }
    float *alpha = m->dy_loop + L * per;
    for (uint32_t i = 0; i < dm; i++)
        alpha[i] = softplus(f32(m, sa)[i]);
    return 0;
}

/* The condition's four uses by shown layer l, into its vectors. */
static int layer_condition(struct janas_llm_model *m, uint32_t l,
                           struct layer *ly, char *err, size_t err_len)
{
    uint32_t dm = m->d_model, nc = m->dy_cond, rk = m->dy_rank;
    size_t per = nc + (size_t)4 * dm;
    const float *c = m->dy_loop + loop_of(m, l) * per;
    /* (names by the shown layer: the handle finds the file's) */
    char pre[64];
    float *v = malloc(((size_t)3 * dm + rk) * sizeof(float));
    if (!v) {
        snprintf(err, err_len, "out of memory");
        return -1;
    }
    ly->dy_vec = v;
    snprintf(pre, sizeof(pre), "blk.%u.loop_gamma", l);
    if (linear(m, pre, c, nc, v, dm, err, err_len))
        return -1;
    snprintf(pre, sizeof(pre), "blk.%u.loop_beta", l);
    if (linear(m, pre, c, nc, v + dm, dm, err, err_len))
        return -1;
    snprintf(pre, sizeof(pre), "blk.%u.loop_gate", l);
    if (linear(m, pre, c, nc, v + 2 * dm, dm, err, err_len))
        return -1;
    snprintf(pre, sizeof(pre), "blk.%u.loop_adapter_gate", l);
    if (linear(m, pre, c, nc, v + 3 * dm, rk, err, err_len))
        return -1;
    for (uint32_t i = 0; i < dm; i++) {
        v[i] += 1.0f;          /* 1 + gamma */
        v[2 * dm + i] += 1.0f; /* 1 + gate */
    }
    ly->dy_down =
        need(m, l, "loop_adapter_down.weight", -1, dm, rk, err, err_len);
    ly->dy_up = need(m, l, "loop_adapter_up.weight", -1, rk, dm, err, err_len);
    return ly->dy_down && ly->dy_up ? 0 : -1;
}

int janas_m_dory_layer_load(struct janas_llm_model *m, uint32_t l,
                            struct layer *ly, char *err, size_t err_len)
{
    uint32_t dm = m->d_model, ng = m->n_kh, cc = m->conv_ch;
    uint32_t vh = ng * m->gdp_vpg;
    if (!m->dy_loop && loops_load(m, err, err_len) != 0)
        return -1;
#define NEED(var, suffix, type, d0, d1)                                        \
    if (!(var = need(m, l, suffix, type, d0, d1, err, err_len)))               \
        return -1;
    NEED(ly->attn_norm, "attn_norm.weight", 0, dm, 0)
    if (l >= m->dy_in && layer_condition(m, l, ly, err, err_len) != 0)
        return -1;
    if (ly->nh_kind == JANAS_NH_MAMBA) {
        NEED(ly->wq, "attn_q.weight", -1, dm, ng * m->ds)
        NEED(ly->wk, "attn_k.weight", -1, dm, DY_STEPS * ng * m->ds)
        NEED(ly->wv, "attn_v.weight", -1, dm, DY_STEPS * m->d_inner)
        NEED(ly->wo, "ssm_out.weight", -1, m->d_inner, dm)
        NEED(ly->wgate, "attn_gate.weight", -1, dm, m->d_inner)
        NEED(ly->conv, "ssm_conv1d.weight", 0, m->d_conv, cc)
        NEED(ly->nc_alpha, "ssm_alpha.weight", -1, dm, vh)
        NEED(ly->nc_beta, "ssm_beta.weight", -1, dm, m->n_vh)
        NEED(ly->ssm_a, "ssm_a", 0, vh, 0)
        NEED(ly->dt_bias, "ssm_dt.bias", 0, vh, 0)
        NEED(ly->ssm_norm, "ssm_norm.weight", 0, m->d_inner, 0)
        /* the conv's weights transposed: tap after tap, channels together */
        ly->conv_t = malloc((size_t)m->d_conv * cc * sizeof(float));
        if (!ly->conv_t)
            return -1;
        for (uint32_t c = 0; c < cc; c++)
            for (uint32_t i = 0; i < m->d_conv; i++)
                ly->conv_t[(size_t)i * cc + c] =
                    f32(m, ly->conv)[(size_t)c * m->d_conv + i];
    } else if (ly->nh_kind == JANAS_NH_ATTN) {
        uint32_t qd = m->n_head * ly->hd, kvd = ly->n_kv * ly->hd;
        NEED(ly->wq, "attn_q.weight", -1, dm, qd)
        NEED(ly->wk, "attn_k.weight", -1, dm, kvd)
        NEED(ly->wv, "attn_v.weight", -1, dm, kvd)
        NEED(ly->wo, "attn_output.weight", -1, qd, dm)
    } else {
        NEED(ly->sh_up, "ffn_up.weight", -1, dm, m->sh_ff)
        NEED(ly->sh_down, "ffn_down.weight", -1, m->sh_ff, dm)
    }
#undef NEED
    return 0;
}

int janas_m_dory_alloc(struct janas_llm_model *m)
{
    size_t B = m->blk, S = m->sh_ff, dm = m->d_model, rk = m->dy_rank;
    m->sh_h = malloc(B * S * sizeof(float));
    m->sh_hq = malloc(B * S / JANAS_QK * sizeof(*m->sh_hq));
    /* h, the state, a loop's input, and a scratch row each */
    m->dy_buf = malloc(4 * B * dm * sizeof(float));
    m->dy_ad = malloc(B * rk * sizeof(float));
    /* a product's scratch: its input rounded or quantized (the widest is
       the feed-forward's hidden row), its output where the rows go apart */
    size_t wide = S > m->d_inner ? S : m->d_inner;
    if (wide < dm)
        wide = dm;
    m->dy_xb = malloc(B * wide * sizeof(float));
    m->dy_adq = malloc(B * JANAS_QKN(wide) * sizeof(*m->dy_adq));
    m->dy_yb = malloc(B * (size_t)m->qkvz_dim * sizeof(float));
    return m->sh_h && m->sh_hq && m->dy_buf && m->dy_ad && m->dy_adq &&
                   m->dy_xb && m->dy_yb
               ? 0
               : -1;
}

void janas_m_dory_free(struct janas_llm_model *m)
{
    for (uint32_t l = 0; m->layers && l < m->n_layer; l++)
        free(m->layers[l].dy_vec);
    free(m->dy_loop);
    free(m->dy_buf);
    free(m->dy_ad);
    free(m->dy_adq);
    free(m->dy_xb);
    free(m->dy_yb);
    free(m->dy_gpu_loop);
}

void janas_m_dory_product(struct janas_llm_model *m,
                          const struct janas_jns_tensor *w, const float *xf,
                          float *y, uint32_t rows, uint32_t cols, uint32_t n,
                          uint32_t ys)
{
    if (w->type == 30) { /* BF16: the floats, rounded as ggml's product */
        janas_round_bf16_n(xf, m->dy_xb, (size_t)n * cols);
        if (!ys || ys == rows) {
            janas_m_bf16_product(m, data(m, w), m->dy_xb, y, rows, cols, n,
                                 1.0f);
            return;
        }
        janas_m_bf16_product(m, data(m, w), m->dy_xb, m->dy_yb, rows, cols, n,
                             1.0f);
        for (uint32_t j = 0; j < n; j++)
            memcpy(y + (size_t)j * ys, m->dy_yb + (size_t)j * rows,
                   rows * sizeof(float));
        return;
    }
    size_t nbq = JANAS_QKN(cols);
    for (uint32_t j = 0; j < n; j++)
        janas_q8k_quantize(xf + (size_t)j * cols, m->dy_adq + (size_t)j * nbq,
                           cols);
    struct janas_matvec_task t = {.type = (int)w->type,
                                  .w = data(m, w),
                                  .x = m->dy_adq,
                                  .y = y,
                                  .rows = rows,
                                  .cols = cols,
                                  .n_vec = n,
                                  .y_stride = ys ? ys : rows};
    janas_m_products(m, janas_m_gpu(m, 0), &t, 1);
}

struct dy_job {
    struct janas_llm_model *m;
    uint32_t n;
    int step;
    const float *a, *b, *c, *d; /* the step's vectors */
};

enum {
    DY_NORM,  /* xn = norm(x) */
    DY_FILM,  /* xn = norm(x) * scale + beta */
    DY_ADAPT, /* the adapter's output (dy_buf's scratch) added to xn */
    DY_ENTRY, /* x = norm(lin) * scale + beta + h * mix */
    DY_UPDATE /* state += (b (x - state)) * exit, b from the product */
};

static void dy_worker(void *arg, int tid, int n_threads)
{
    struct dy_job *t = arg;
    struct janas_llm_model *m = t->m;
    uint32_t dm = m->d_model;
    size_t B = m->blk;
    float *H = m->dy_buf, *S = H + B * dm, *LIN = S + B * dm, *T = LIN + B * dm;
    for (uint32_t j = (uint32_t)tid; j < t->n; j += (uint32_t)n_threads) {
        float *x = m->x + (size_t)j * dm, *xn = m->xn + (size_t)j * dm;
        float *h = H + (size_t)j * dm, *s = S + (size_t)j * dm;
        float *lin = LIN + (size_t)j * dm, *tmp = T + (size_t)j * dm;
        switch (t->step) {
        case DY_NORM:
            rms_norm(xn, x, t->a, dm, m->eps);
            break;
        case DY_FILM:
            rms_norm(xn, x, t->a, dm, m->eps);
            for (uint32_t i = 0; i < dm; i++)
                xn[i] = xn[i] * t->b[i] + t->c[i];
            break;
        case DY_ADAPT:
            for (uint32_t i = 0; i < dm; i++)
                xn[i] += tmp[i];
            break;
        case DY_ENTRY:
            rms_norm(x, lin, t->a, dm, m->eps);
            for (uint32_t i = 0; i < dm; i++) {
                x[i] = x[i] * t->b[i] + t->c[i];
                if (t->d)
                    x[i] += h[i] * t->d[i];
            }
            break;
        default:
            /* tmp: state_update's product; a its bias, b the alphas, c
               the loop's exit gate */
            for (uint32_t i = 0; i < dm; i++) {
                float be = sigmoid(tmp[i] + t->a[i]) * t->b[i];
                float nw = s[i] + be * (x[i] - s[i]);
                s[i] += (nw - s[i]) * t->c[i];
            }
            break;
        }
    }
}

static void dy_run(struct janas_llm_model *m, uint32_t n, int step,
                   const float *a, const float *b, const float *c,
                   const float *d)
{
    struct dy_job t = {m, n, step, a, b, c, d};
    if (n < 2)
        dy_worker(&t, 0, 1);
    else
        janas_pool_run(m->compute, dy_worker, &t);
}

/* The adapter on the conditioned input: down, times the loop's gate, up,
   added; xn left the layer's input. */
static void adapter(struct janas_llm_model *m, const struct layer *ly,
                    uint32_t n)
{
    uint32_t dm = m->d_model, rk = m->dy_rank;
    float *T = m->dy_buf + 3 * (size_t)m->blk * dm;
    const float *g = ly->dy_vec + (size_t)3 * dm;
    janas_m_dory_product(m, ly->dy_down, m->xn, m->dy_ad, rk, dm, n, 0);
    for (uint32_t j = 0; j < n; j++) {
        float *a = m->dy_ad + (size_t)j * rk;
        for (uint32_t i = 0; i < rk; i++)
            a[i] *= g[i];
    }
    janas_m_dory_product(m, ly->dy_up, m->dy_ad, T, dm, rk, n, 0);
    dy_run(m, n, DY_ADAPT, NULL, NULL, NULL, NULL);
}

/* relu^2 of a block's rows of the feed-forward's hidden numbers */
static void relu2_worker(void *arg, int tid, int n_threads)
{
    struct dy_job *t = arg;
    uint32_t sf = t->m->sh_ff;
    for (uint32_t j = (uint32_t)tid; j < t->n; j += (uint32_t)n_threads) {
        float *h = t->m->sh_h + (size_t)j * sf;
        for (uint32_t i = 0; i < sf; i++)
            h[i] = h[i] > 0.0f ? h[i] * h[i] : 0.0f;
    }
}

/* The feed-forward on the layer's input: down(relu(up x)^2). */
static void feed_forward(struct janas_llm_model *m, const struct layer *ly,
                         uint32_t n)
{
    uint32_t dm = m->d_model, sf = m->sh_ff;
    janas_m_dory_product(m, ly->sh_up, m->xn, m->sh_h, sf, dm, n, 0);
    struct dy_job t = {.m = m, .n = n};
    if (n < 2)
        relu2_worker(&t, 0, 1);
    else
        janas_pool_run(m->compute, relu2_worker, &t);
    janas_m_dory_product(m, ly->sh_down, m->sh_h, m->xn, dm, sf, n, 0);
    janas_m_residual(m, n);
}

/* The attention on the layer's input: the heads' queries, keys and values,
   the cache and the scores as every family's (no rotation, no norm on the
   heads), the output's product. */
static void attention(struct janas_llm_model *m, const struct layer *ly,
                      uint32_t n, uint32_t pos0)
{
    uint32_t dm = m->d_model, qd = m->n_head * ly->hd, kvd = ly->n_kv * ly->hd;
    double ta = now();
    janas_m_dory_product(m, ly->wq, m->xn, m->q, qd, dm, n, 0);
    janas_m_dory_product(m, ly->wk, m->xn, m->kk, kvd, dm, n, 0);
    janas_m_dory_product(m, ly->wv, m->xn, m->vv, kvd, dm, n, 0);
    janas_m_attn_core(m, ly, n, pos0, ta);
    double tc = now();
    janas_m_dory_product(m, ly->wo, m->att, m->xn, dm, qd, n, 0);
    janas_m_residual(m, n);
    m->phase[JANAS_PH_WO] += now() - tc;
}

static int one_layer(struct janas_llm_model *m, uint32_t l, uint32_t n,
                     uint32_t pos0, int npu)
{
    const struct layer *ly = &m->layers[l];
    uint32_t dm = m->d_model;
    /* whole on the NPU where the block goes that way (model_npu_dory.c);
       a layer it could not do is done here, from the same residual */
    int rc = npu ? janas_m_npu_dory_layer(m, l, n, pos0) : -1;
    if (rc == -2)
        return -1;
    if (rc == 0)
        return m->n_obs && janas_m_obs_layer_out(m, l, m->x, n, dm);
    if (ly->dy_vec) {
        dy_run(m, n, DY_FILM, f32(m, ly->attn_norm), ly->dy_vec,
               ly->dy_vec + dm, NULL);
        adapter(m, ly, n);
        m->res_gate = ly->dy_vec + (size_t)2 * dm;
    } else {
        dy_run(m, n, DY_NORM, f32(m, ly->attn_norm), NULL, NULL, NULL);
    }
    trace_row(m, "attn_norm", m->xn + (size_t)(n - 1) * dm, dm);
    if (ly->nh_kind == JANAS_NH_MAMBA)
        janas_m_gdp_layer(m, ly, n);
    else if (ly->nh_kind == JANAS_NH_ATTN)
        attention(m, ly, n, pos0);
    else
        feed_forward(m, ly, n);
    m->res_gate = NULL;
    if (m->trace) {
        const float *v = m->x + (size_t)(n - 1) * dm;
        double nn = 0;
        for (uint32_t i = 0; i < dm; i++)
            nn += (double)v[i] * v[i];
        fprintf(stderr, "l_out-%-3u norm %10.4f  %9.4f %9.4f %9.4f %9.4f\n", l,
                sqrt(nn), v[0], v[1], v[2], v[3]);
    }
    return m->n_obs && janas_m_obs_layer_out(m, l, m->x, n, dm);
}

int janas_m_dory_layers(struct janas_llm_model *m, uint32_t n, uint32_t pos0)
{
    uint32_t dm = m->d_model, nc = m->dy_cond, L = m->dy_loops;
    size_t B = m->blk, row = (size_t)n * dm * sizeof(float);
    size_t per = nc + (size_t)4 * dm;
    float *H = m->dy_buf, *S = H + B * dm, *LIN = S + B * dm, *T = LIN + B * dm;
    const float *alpha = m->dy_loop + L * per;
    uint32_t l = 0;
    int npu = janas_m_npu_dory_ready(m, n), rc;
    for (; l < m->dy_in; l++) {
        if ((rc = one_layer(m, l, n, pos0, npu)) != 0)
            return rc < 0 ? -1 : 0; /* an observer stops the forward here */
    }
    memcpy(H, m->x, row);
    memcpy(S, m->x, row);
    for (uint32_t k = 0; k < L; k++) {
        const float *v = m->dy_loop + k * per + nc;
        for (size_t i = 0; i < (size_t)n * dm; i++)
            LIN[i] = S[i] + H[i];
        if (k == 0)
            memcpy(m->x, LIN, row);
        else
            dy_run(m, n, DY_ENTRY, m->dy_entry_norm, v, v + dm,
                   m->dy_mix ? v + 2 * dm : NULL);
        for (uint32_t i = 0; i < m->dy_rec; i++, l++)
            if ((rc = one_layer(m, l, n, pos0, npu)) != 0)
                return rc < 0 ? -1 : 0;
        /* the state's update, from the loop's input */
        janas_m_dory_product(m, m->dy_update, LIN, T, dm, dm, n, 0);
        dy_run(m, n, DY_UPDATE, m->dy_update_b, alpha, v + 3 * dm, NULL);
    }
    memcpy(m->x, S, row);
    for (; l < m->n_layer; l++)
        if ((rc = one_layer(m, l, n, pos0, npu)) != 0)
            return rc < 0 ? -1 : 0;
    return 0;
}

/* The whole pass on the GPU (gpu_token_dory.c) takes a file whose matrices
   are all BF16: NULL, or why this one is not for it. */
const char *janas_m_dory_gpu_why(const struct janas_llm_model *m)
{
    if (m->dy_update->type != 30)
        return "a Dory quantized by others: its whole pass is for BF16 files";
    for (uint32_t l = 0; l < m->n_layer; l++) {
        const struct layer *ly = &m->layers[l];
        const struct janas_jns_tensor *w[9] = {
            ly->wq,       ly->wk,      ly->wv,    ly->wo,     ly->wgate,
            ly->nc_alpha, ly->nc_beta, ly->sh_up, ly->sh_down};
        for (int i = 0; i < 9; i++)
            if (w[i] && w[i]->type != 30)
                return "a Dory quantized by others: its whole pass is for "
                       "BF16 files";
        if (ly->dy_vec && (ly->dy_down->type != 30 || ly->dy_up->type != 30))
            return "a Dory quantized by others: its whole pass is for BF16 "
                   "files";
    }
    return NULL;
}

void janas_m_dory_gpu_layer(const struct janas_llm_model *m, uint32_t l,
                            struct janas_gpu_tok_layer *g)
{
    const struct layer *ly = &m->layers[l];
#define W(t) ((const uint16_t *)data(m, t))
    g->attn_norm = f32(m, ly->attn_norm);
    /* every layer the model's geometry (the attention's workgroups are
       made for it); only an attention has a cache */
    g->hd = m->head_dim;
    g->n_kv = m->n_head_kv;
    g->n_rot = 0;
    g->slot = ly->slot;
    g->dy_vec = ly->dy_vec;
    if (ly->dy_vec) {
        g->dy_down = W(ly->dy_down);
        g->dy_up = W(ly->dy_up);
    }
    if (ly->nh_kind == JANAS_NH_MAMBA) {
        g->dy_kind = 0;
        g->dy_w[0] = W(ly->wq);
        g->dy_w[1] = W(ly->wk);
        g->dy_w[2] = W(ly->wv);
        g->dy_w[3] = W(ly->wgate);
        g->dy_w[4] = W(ly->nc_beta);
        g->dy_w[5] = W(ly->nc_alpha);
        g->dy_w[6] = W(ly->wo);
        g->conv_w = ly->conv_t;
        g->dt = f32(m, ly->dt_bias);
        g->ssm_a = f32(m, ly->ssm_a);
        g->ssm_norm = f32(m, ly->ssm_norm);
    } else if (ly->nh_kind == JANAS_NH_ATTN) {
        g->dy_kind = 1;
        g->dy_w[0] = W(ly->wq);
        g->dy_w[1] = W(ly->wk);
        g->dy_w[2] = W(ly->wv);
        g->dy_w[3] = W(ly->wo);
        g->cap = m->kv_cap[ly->slot];
        g->kc = m->cur->kcache + m->kv_off[ly->slot];
        g->vc = m->cur->vcache + m->vv_off[ly->slot];
        g->ks = m->cur->kscale + m->ks_off[ly->slot];
        g->vs = m->cur->vscale + m->ks_off[ly->slot];
    } else {
        g->dy_kind = 2;
        g->dy_w[0] = W(ly->sh_up);
        g->dy_w[1] = W(ly->sh_down);
    }
#undef W
}

void janas_m_dory_gpu_model(struct janas_llm_model *m,
                            struct janas_gpu_tok_model *md)
{
    uint32_t dm = m->d_model, L = m->dy_loops;
    size_t per = m->dy_cond + (size_t)4 * dm;
    /* a loop's four vectors side by side, without its condition */
    free(m->dy_gpu_loop);
    m->dy_gpu_loop = malloc((size_t)L * 4 * dm * sizeof(float));
    for (uint32_t k = 0; m->dy_gpu_loop && k < L; k++)
        memcpy(m->dy_gpu_loop + (size_t)k * 4 * dm,
               m->dy_loop + k * per + m->dy_cond, (size_t)4 * dm * 4);
    md->dory = m->dy_gpu_loop != NULL;
    md->dy_mix = m->dy_mix;
    md->dy_in = m->dy_in;
    md->dy_rec = m->dy_rec;
    md->dy_loops = L;
    md->dy_rank = m->dy_rank;
    md->dy_sf = m->sh_ff;
    md->dy_vpg = m->gdp_vpg;
    md->dy_ko = m->gdp_ko;
    md->dy_qo = m->gdp_qo;
    md->dy_loopv = m->dy_gpu_loop;
    md->dy_alpha = m->dy_loop + L * per;
    md->dy_entry_norm = m->dy_entry_norm;
    md->dy_update_b = m->dy_update_b;
    md->dy_update = (const uint16_t *)data(m, m->dy_update);
}
