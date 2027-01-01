/* SPDX-License-Identifier: GPL-3.0-or-later
   Copyright (C) 2026 Maurizio Cammalleri */
/*
 * model_nc.c - Mistral's NemoChonk (nemochonk, NemoChonk-Nano): its
 * hyperparameters, its layers and their loop, on Nemotron-H's frame
 * (model_nh.c calls here).
 *
 * The residual is three streams, all the token's embedding at the start.
 * A part of a layer reads them as one vector - their sum with three
 * weights, then an RMS norm - and writes its output back: the streams
 * mixed by a 3 x 3 matrix, plus the output times three weights.
 *
 * A layer is a mixer and, in most layers, a feed-forward, each with its
 * own read and write. The mixer: where the file gives the layer KV heads,
 * an attention (16 heads of 256 on one KV head, no RoPE, no norm on q and
 * k); elsewhere a recurrent layer (model_gdp.c). The feed-forward: dense
 * (up, relu^2, down) where the file gives a width, a mixture where it
 * gives the experts' - Nemotron-H's latent mixture, with two differences:
 * the router and the experts read a shortcut, the streams as they were
 * before the mixer (their own read and norm), while the shared expert
 * reads the feed-forward's input; and the experts' sum is normalized
 * before it is brought up. relu^2 is of 16 tanh(x / 16) everywhere.
 *
 * Past top_k positions the attention is sparse, an indexer choosing the
 * positions a token attends to (model_qsa_nc.c, on model_qsa.c).
 *
 * What is computed is llama.cpp's src/models/nemochonk.cpp, the reference
 * the logits are compared against.
 */
#define _GNU_SOURCE
#include <math.h>
#include <stdlib.h>
#include <string.h>

#include "matvec.h"
#include "vmath.h"

#include "model_impl.h"

#define NC_STREAMS 3
#define NC_STEPS 3 /* model_gdp.c's updates a token */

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

/* Element i of an integer array of the architecture's metadata, 0 if
   there is none. */
static uint64_t meta_at(struct janas_llm_model *m, const char *suffix,
                        uint64_t i)
{
    char key[128];
    uint64_t v = 0, count = 0;
    snprintf(key, sizeof(key), "%.32s.%s", m->j.h.arch, suffix);
    if (janas_jns_meta_uint_at(&m->j, key, i, &v, &count) != 0)
        return 0;
    return v;
}

int janas_m_nc_kind(struct janas_llm_model *m, uint32_t l)
{
    return meta_at(m, "attention.head_count_kv", l) ? JANAS_NH_ATTN
                                                    : JANAS_NH_MAMBA;
}

int janas_m_nc_params(struct janas_llm_model *m)
{
    uint32_t streams = 0, top_k = 0;
    char key[128], bias[16] = "";
    snprintf(key, sizeof(key), "%.32s.router_bias_space", m->j.h.arch);
    janas_jns_meta_str(&m->j, key, bias, sizeof(bias));
    if (meta_u32(m, "attention.head_count", &m->n_head) ||
        meta_u32(m, "attention.key_length", &m->head_dim) ||
        meta_f32(m, "attention.layer_norm_rms_epsilon", &m->eps) ||
        meta_u32(m, "attention.indexer.top_k", &top_k) ||
        meta_u32(m, "ssm.conv_kernel", &m->d_conv) ||
        meta_u32(m, "ssm.state_size", &m->ds) ||
        meta_u32(m, "ssm.group_count", &m->n_kh) ||
        meta_u32(m, "ssm.inner_size", &m->d_inner) ||
        meta_u32(m, "hyper_connection.count", &streams) ||
        meta_u32(m, "moe_latent_size", &m->moe_lat) ||
        meta_f32(m, "expert_weights_scale", &m->route_scale))
        return -1;
    /* the experts chosen by score plus bias, as Nemotron-H's (route_sigmoid) */
    if (streams != NC_STREAMS || strcmp(bias, "score") != 0 || top_k == 0)
        return -1;
    m->n_head_kv = 1;
    m->relu_clamp = 16.0f; /* llama.cpp's hparams.relu_clamp */
    m->decay_min = 0.0f;
    meta_f32(m, "ssm.decay_min", &m->decay_min);
    /* no RoPE: the rotation tables are made for the head, never used */
    m->n_rot = m->head_dim;
    m->rope_base = 10000.0f;
    if (m->n_head == 0 || m->head_dim % 8 || m->head_dim > 512 ||
        m->d_model % JANAS_QK || m->k > MAX_K ||
        (m->n_head * m->head_dim) % JANAS_QK || m->d_conv < 2 ||
        m->d_conv > MAX_CONV || m->n_kh == 0 || m->n_kh > 256 ||
        m->d_inner % m->n_kh || m->d_inner % JANAS_QK || m->ds % 8 ||
        m->ds > MAX_SSM_DIM || m->moe_lat == 0 || m->moe_lat % JANAS_QK)
        return -1;
    /* a group's value rows, fewer than its state is wide (deltanet.h) */
    m->ssm_hd = m->d_inner / m->n_kh;
    if (m->ssm_hd > m->ds || m->ssm_hd % 8)
        return -1;
    /* a token's betas, one a step and group: what the frame logs */
    m->n_vh = NC_STEPS * m->n_kh;
    /* q | k | v */
    m->conv_ch = m->n_kh * (m->ds + NC_STEPS * (m->ds + m->ssm_hd));
    m->gdp_vpg = 1; /* a value head a group */
    m->gdp_qo = 0;
    m->gdp_ko = m->n_kh * m->ds;
    m->gdp_vo = m->gdp_ko + NC_STEPS * m->n_kh * m->ds;
    if (m->conv_ch % 8)
        return -1;
    /* ... then the output's gate */
    m->qkvz_dim = m->conv_ch + m->d_inner;
    /* float states, two uint16 units a number */
    m->ssm_per = (size_t)m->n_kh * m->ssm_hd * m->ds * 2;
    /* the widest expert, as the experts' buffers take it */
    m->d_ff = 0;
    for (uint32_t l = 0; l < m->n_layer; l++) {
        const struct janas_jns_layer *jl = &m->j.layers[l];
        if (!jl->slot_bytes)
            continue;
        const struct janas_jns_matrix *up = &jl->m[JANAS_JNS_UP],
                                      *dn = &jl->m[JANAS_JNS_DOWN];
        if (up->cols != m->moe_lat || dn->rows != m->moe_lat ||
            dn->cols != up->rows || up->rows % JANAS_QK)
            return -1;
        if (up->rows > m->d_ff)
            m->d_ff = up->rows;
    }
    return m->d_ff ? 0 : -1;
}

/* A tensor of the layer, of type type (0 f32, -1 any the products read)
   and shape d0 x d1 (d1 0: one dimension). */
static const struct janas_jns_tensor *need(struct janas_llm_model *m,
                                           const struct janas_jns *j,
                                           uint32_t l, const char *suffix,
                                           int type, uint64_t d0, uint64_t d1,
                                           char *err, size_t err_len)
{
    char name[96];
    snprintf(name, sizeof(name), "blk.%u.%s", l, suffix);
    (void)m;
    const struct janas_jns_tensor *t = janas_jns_tensor(j, name);
    int ok = t && t->dims[0] == d0 && (d1 ? t->dims[1] == d1 : 1);
    if (ok)
        ok = type == 0 ? t->type == 0
                       : janas_qtype_block_size((int)t->type) != 0;
    if (!ok)
        snprintf(err, err_len, "tensor %s missing or unexpected", name);
    return ok ? t : NULL;
}

/* The weights of a read or a write (3) or a mix (3 x 3), f32. */
static const float *hc(struct janas_llm_model *m, uint32_t l,
                       const char *suffix, int mix, char *err, size_t err_len)
{
    const struct janas_jns_tensor *t = need(m, &m->j, l, suffix, 0, NC_STREAMS,
                                            mix ? NC_STREAMS : 0, err, err_len);
    return t ? f32(m, t) : NULL;
}

/* The recurrent layer's own tensors (model_gdp.c). */
static int load_gdp(struct janas_llm_model *m, uint32_t l, struct layer *ly,
                    char *err, size_t err_len)
{
    uint32_t dm = m->d_model, ng = m->n_kh, cc = m->conv_ch;
    const struct janas_jns *j = &m->j;
#define NEED(var, suffix, type, d0, d1)                                        \
    if (!(var = need(m, j, l, suffix, type, d0, d1, err, err_len)))            \
        return -1;
    NEED(ly->wq, "attn_q.weight", -1, dm, ng * m->ds)
    NEED(ly->wk, "attn_k.weight", -1, dm, NC_STEPS * ng * m->ds)
    NEED(ly->wv, "attn_v.weight", -1, dm, NC_STEPS * m->d_inner)
    NEED(ly->wo, "attn_output.weight", -1, m->d_inner, dm)
    NEED(ly->wgate, "attn_gate.weight", -1, dm, m->d_inner)
    NEED(ly->conv, "ssm_conv1d.weight", 0, m->d_conv, cc)
    NEED(ly->nc_alpha, "ssm_alpha.weight", -1, dm, ng)
    NEED(ly->nc_beta, "ssm_beta.weight", -1, dm, m->n_vh)
    NEED(ly->ssm_a, "ssm_a.weight", 0, ng, 0)
    NEED(ly->dt_bias, "ssm_dt.bias", 0, ng, 0)
    NEED(ly->ssm_norm, "ssm_norm.weight", 0, m->d_inner, 0)
#undef NEED
    /* the conv's weights transposed: tap after tap, channels together */
    ly->conv_t = malloc((size_t)m->d_conv * cc * sizeof(float));
    if (!ly->conv_t)
        return -1;
    for (uint32_t c = 0; c < cc; c++)
        for (uint32_t i = 0; i < m->d_conv; i++)
            ly->conv_t[(size_t)i * cc + c] =
                f32(m, ly->conv)[(size_t)c * m->d_conv + i];
    return 0;
}

/* The mixture's tensors, layer l of file j: Nemotron-H's, the shortcut's
   read and norm and the latent sum's norm. mtp: the draft head's layer -
   no streams to read, and without a shortcut's norm its router and experts
   read the feed-forward's input. */
static int load_moe(struct janas_llm_model *m, const struct janas_jns *j,
                    uint32_t l, struct layer *ly, int mtp, char *err,
                    size_t err_len)
{
    uint32_t dm = m->d_model;
    const struct janas_jns_layer *jl = &j->layers[l];
    const struct janas_jns_tensor *eb;
#define NEED(var, suffix, type, d0, d1)                                        \
    if (!(var = need(m, j, l, suffix, type, d0, d1, err, err_len)))            \
        return -1;
    if (mtp) {
        char name[96];
        snprintf(name, sizeof(name), "blk.%u.ffn_pre_exp_norm.weight", l);
        ly->pre_exp_norm = janas_jns_tensor(j, name);
        if (ly->pre_exp_norm &&
            (ly->pre_exp_norm->type != 0 || ly->pre_exp_norm->dims[0] != dm)) {
            snprintf(err, err_len, "tensor %s unexpected", name);
            return -1;
        }
    } else {
        NEED(ly->pre_exp_norm, "ffn_pre_exp_norm.weight", 0, dm, 0)
    }
    NEED(ly->routed_norm, "ffn_routed_norm.weight", 0, m->moe_lat, 0)
    NEED(ly->gate_inp, "ffn_gate_inp.weight", 0, dm, 0)
    ly->n_exp = (uint32_t)ly->gate_inp->dims[1];
    /* the router's every expert present in the file, and at least the k it
       chooses */
    int absent = 0;
    for (uint32_t e = 0; e < ly->n_exp && e < m->n_expert; e++)
        absent |= janas_jns_expert_offset(j, l, e) == 0;
    if (!jl->slot_bytes || ly->n_exp == 0 || ly->n_exp > m->n_expert ||
        ly->n_exp < m->k || absent || jl->m[JANAS_JNS_GATE].type != 0) {
        snprintf(err, err_len, "layer %u: unexpected experts", l);
        return -1;
    }
    NEED(eb, "exp_probs_b.bias", 0, ly->n_exp, 0)
    ly->exp_bias = f32(m, eb);
    NEED(ly->lat_down, "ffn_latent_down.weight", -1, dm, m->moe_lat)
    NEED(ly->lat_up, "ffn_latent_up.weight", -1, m->moe_lat, dm)
    NEED(ly->sh_up, "ffn_up_shexp.weight", -1, dm, 0)
    NEED(ly->sh_down, "ffn_down_shexp.weight", -1, ly->sh_up->dims[1], dm)
#undef NEED
    if (!mtp &&
        !(ly->nc_read[2] = hc(m, l, "hc_moe_read.weight", 0, err, err_len)))
        return -1;
    /* the router in half precision, converted in place, as the other
       mixtures' (model_load.c) */
    uint16_t *h16 = (uint16_t *)data(m, ly->gate_inp);
    const float *w = f32(m, ly->gate_inp);
    for (size_t i = 0; i < (size_t)dm * ly->n_exp; i++)
        h16[i] = janas_fp32_to_fp16(w[i]);
    ly->router16 = h16;
    return 0;
}

int janas_m_nc_layer_load(struct janas_llm_model *m, uint32_t l,
                          struct layer *ly, char *err, size_t err_len)
{
    uint32_t dm = m->d_model;
    const struct janas_jns *j = &m->j;
    uint32_t ff = (uint32_t)meta_at(m, "feed_forward_length", l);
    uint32_t eff = (uint32_t)meta_at(m, "expert_feed_forward_length", l);
    ly->nc_ffn = eff ? JANAS_NC_MOE : ff ? JANAS_NC_DENSE : JANAS_NC_NONE;
#define NEED(var, suffix, type, d0, d1)                                        \
    if (!(var = need(m, j, l, suffix, type, d0, d1, err, err_len)))            \
        return -1;
    NEED(ly->attn_norm, "attn_norm.weight", 0, dm, 0)
    if (!(ly->nc_read[0] = hc(m, l, "hc_attn_read.weight", 0, err, err_len)) ||
        !(ly->nc_write[0] =
              hc(m, l, "hc_attn_write.weight", 0, err, err_len)) ||
        !(ly->nc_mix[0] = hc(m, l, "hc_attn_mix.weight", 1, err, err_len)))
        return -1;
    if (ly->nh_kind == JANAS_NH_ATTN) {
        uint32_t qd = m->n_head * ly->hd, kvd = ly->n_kv * ly->hd;
        NEED(ly->wq, "attn_q.weight", -1, dm, qd)
        NEED(ly->wk, "attn_k.weight", -1, dm, kvd)
        NEED(ly->wv, "attn_v.weight", -1, dm, kvd)
        NEED(ly->wo, "attn_output.weight", -1, qd, dm)
    } else if (load_gdp(m, l, ly, err, err_len) != 0) {
        return -1;
    }
    if (ly->nc_ffn == JANAS_NC_NONE)
        return 0;
    NEED(ly->ffn_norm, "ffn_norm.weight", 0, dm, 0)
    if (!(ly->nc_read[1] = hc(m, l, "hc_ffn_read.weight", 0, err, err_len)) ||
        !(ly->nc_write[1] = hc(m, l, "hc_ffn_write.weight", 0, err, err_len)) ||
        !(ly->nc_mix[1] = hc(m, l, "hc_ffn_mix.weight", 1, err, err_len)))
        return -1;
    uint32_t sf = 0; /* the width relu^2's buffers take (model_nh.c) */
    if (ly->nc_ffn == JANAS_NC_DENSE) {
        NEED(ly->nc_up, "ffn_up.weight", -1, dm, ff)
        NEED(ly->nc_down, "ffn_down.weight", -1, ff, dm)
        sf = ff;
    } else {
        if (load_moe(m, j, l, ly, 0, err, err_len) != 0)
            return -1;
        sf = (uint32_t)ly->sh_up->dims[1];
    }
#undef NEED
    if (sf % JANAS_QK) {
        snprintf(err, err_len, "layer %u: feed-forward's width", l);
        return -1;
    }
    if (sf > m->sh_ff)
        m->sh_ff = sf;
    return 0;
}

int janas_m_nc_alloc(struct janas_llm_model *m)
{
    size_t B = m->blk, dm = m->d_model, nb = dm / JANAS_QK;
    const struct janas_jns_tensor *hr =
        janas_jns_tensor(&m->j, "hc_head_read.weight");
    if (!hr || hr->type != 0 || hr->dims[0] != NC_STREAMS)
        return -1;
    m->nc_head_read = f32(m, hr);
    m->nc_s = malloc(B * NC_STREAMS * dm * sizeof(float));
    m->nc_sc_xn = malloc(B * dm * sizeof(float));
    m->nc_sc_xq = malloc(B * nb * sizeof(*m->nc_sc_xq));
    m->nc_xq = malloc(B * nb * sizeof(*m->nc_xq));
    if (!m->nc_s || !m->nc_sc_xn || !m->nc_sc_xq || !m->nc_xq)
        return -1;
    char err[160];
    if (janas_m_qsa_load(m, err, sizeof err) != 0) {
        fprintf(stderr, "janas: %s\n", err);
        return -1;
    }
    return 0;
}

void janas_m_nc_free(struct janas_llm_model *m)
{
    free(m->nc_s);
    free(m->nc_sc_xn);
    free(m->nc_sc_xq);
    free(m->nc_xq);
}

/* The streams read as one vector into x, normalized with norm into xn
   and xq: x = sum_k w[k] stream[k]. */
static void read_streams(struct janas_llm_model *m, const float *w,
                         const struct janas_jns_tensor *norm, uint32_t n)
{
    uint32_t dm = m->d_model;
    for (uint32_t j = 0; j < n; j++) {
        const float *s = m->nc_s + (size_t)j * NC_STREAMS * dm;
        float *x = m->x + (size_t)j * dm;
        for (uint32_t i = 0; i < dm; i++)
            x[i] = w[0] * s[i] + w[1] * s[dm + i] + w[2] * s[2 * dm + i];
    }
    janas_m_norm_quant(m, f32(m, norm), 0, n);
}

/* A part's output (in x) written to the streams: stream[i] = sum_k
   mix[i][k] stream[k] + w[i] x. */
static void write_streams(struct janas_llm_model *m, const float *mix,
                          const float *w, uint32_t n)
{
    uint32_t dm = m->d_model;
    for (uint32_t j = 0; j < n; j++) {
        float *s = m->nc_s + (size_t)j * NC_STREAMS * dm;
        const float *x = m->x + (size_t)j * dm;
        for (uint32_t i = 0; i < dm; i++) {
            float a = s[i], b = s[dm + i], c = s[2 * dm + i], u = x[i];
            s[i] = mix[0] * a + mix[1] * b + mix[2] * c + w[0] * u;
            s[dm + i] = mix[3] * a + mix[4] * b + mix[5] * c + w[1] * u;
            s[2 * dm + i] = mix[6] * a + mix[7] * b + mix[8] * c + w[2] * u;
        }
    }
}

/* The mixture on the feed-forward's input (in xn and xq) and the shortcut
   kept before the mixer, its output left in x. */
static int moe_part(struct janas_llm_model *m, const struct layer *ly,
                    struct janas_expert_cache *cache,
                    const struct janas_jns_layer *jl, uint32_t l, uint32_t n)
{
    size_t dm = m->d_model, nb = dm / JANAS_QK;
    /* the router and the experts read the shortcut; the shared expert, after
       them, the feed-forward's own input */
    memcpy(m->nc_xq, m->xq, (size_t)n * nb * sizeof(*m->xq));
    memcpy(m->xn, m->nc_sc_xn, (size_t)n * dm * sizeof(float));
    memcpy(m->xq, m->nc_sc_xq, (size_t)n * nb * sizeof(*m->xq));
    memset(m->x, 0, (size_t)n * dm * sizeof(float));
    if (janas_m_moe_block(m, ly, cache, jl, l, n, MOE_ROUTED) != 0)
        return -1;
    memcpy(m->xq, m->nc_xq, (size_t)n * nb * sizeof(*m->xq));
    janas_m_nh_updown(m, ly->sh_up, ly->sh_down, n);
    return 0;
}

/*
 * The draft head (MTP): one attention and mixture layer on x = eh_proj
 * [enorm(embedding) | hnorm(the trunk's final state)], a plain residual in
 * place of the streams (model.c janas_llm_mtp_forward; llama.cpp's
 * nemochonk.cpp build_mtp). Its tensors, from the head's file.
 */
int janas_m_nc_mtp_load(struct janas_llm_model *m, struct layer *ly, char *err,
                        size_t err_len)
{
    const struct janas_jns *j = &m->mtp_j;
    uint32_t dm = m->d_model, l = 0;
    ly->nh_kind = JANAS_NH_ATTN;
    ly->nc_ffn = JANAS_NC_MOE;
    ly->hd = m->head_dim;
    ly->n_kv = (uint32_t)m->n_head_kv;
    ly->n_rot = 0;
    uint32_t qd = m->n_head * ly->hd, kvd = ly->n_kv * ly->hd;
#define NEED(var, suffix, type, d0, d1)                                        \
    if (!(var = need(m, j, l, suffix, type, d0, d1, err, err_len)))            \
        return -1;
    NEED(ly->attn_norm, "attn_norm.weight", 0, dm, 0)
    NEED(ly->wq, "attn_q.weight", -1, dm, qd)
    NEED(ly->wk, "attn_k.weight", -1, dm, kvd)
    NEED(ly->wv, "attn_v.weight", -1, dm, kvd)
    NEED(ly->wo, "attn_output.weight", -1, qd, dm)
    NEED(ly->ffn_norm, "ffn_norm.weight", 0, dm, 0)
#undef NEED
    if (load_moe(m, j, l, ly, 1, err, err_len) != 0)
        return -1;
    /* relu^2's buffers are the main model's widest (model_nh.c) */
    if (ly->sh_up->dims[1] > m->sh_ff || ly->sh_up->dims[1] % JANAS_QK) {
        snprintf(err, err_len,
                 "the draft head's shared expert is wider than "
                 "the model's");
        return -1;
    }
    return janas_m_qsa_nc_layer(m, j, l, ly, err, err_len);
}

/* ... the experts' shortcut, from x before the attention: its own norm of
   it, kept across the attention (none: the feed-forward's input, taken in
   janas_m_nc_mtp_ffn) */
void janas_m_nc_mtp_shortcut(struct janas_llm_model *m, const struct layer *ly,
                             uint32_t n)
{
    size_t dm = m->d_model, nb = dm / JANAS_QK;
    for (uint32_t j = 0; ly->pre_exp_norm && j < n; j++) {
        float *o = m->nc_sc_xn + (size_t)j * dm;
        rms_norm(o, m->x + (size_t)j * dm, f32(m, ly->pre_exp_norm),
                 (uint32_t)dm, m->eps);
        janas_q8k_quantize(o, m->nc_sc_xq + j * nb, (uint32_t)dm);
    }
}

/* ... and its mixture on the feed-forward's input (in xn and xq), added to
   the residual in x */
int janas_m_nc_mtp_ffn(struct janas_llm_model *m, const struct layer *ly,
                       uint32_t n)
{
    size_t dm = m->d_model, nb = dm / JANAS_QK;
    float *res = m->nc_s; /* the streams' buffer is free here */
    memcpy(res, m->x, (size_t)n * dm * sizeof(float));
    if (!ly->pre_exp_norm) {
        memcpy(m->nc_sc_xn, m->xn, (size_t)n * dm * sizeof(float));
        memcpy(m->nc_sc_xq, m->xq, (size_t)n * nb * sizeof(*m->xq));
    }
    if (moe_part(m, ly, m->mtp_cache, m->mtp_jl, m->mtp_cl, n) != 0)
        return -1;
    for (size_t i = 0; i < (size_t)n * dm; i++)
        m->x[i] += res[i];
    return 0;
}

int janas_m_nc_layers(struct janas_llm_model *m, uint32_t n, uint32_t pos0)
{
    size_t dm = m->d_model, nb = dm / JANAS_QK;
    /* every stream the embedding */
    for (uint32_t j = 0; j < n; j++)
        for (uint32_t k = 0; k < NC_STREAMS; k++)
            memcpy(m->nc_s + ((size_t)j * NC_STREAMS + k) * dm,
                   m->x + (size_t)j * dm, dm * sizeof(float));
    for (uint32_t l = 0; l < m->n_layer; l++) {
        const struct layer *ly = &m->layers[l];
        if (ly->nc_ffn == JANAS_NC_MOE) { /* the shortcut, before the mixer */
            read_streams(m, ly->nc_read[2], ly->pre_exp_norm, n);
            memcpy(m->nc_sc_xn, m->xn, (size_t)n * dm * sizeof(float));
            memcpy(m->nc_sc_xq, m->xq, (size_t)n * nb * sizeof(*m->xq));
        }
        read_streams(m, ly->nc_read[0], ly->attn_norm, n);
        trace_row(m, "attn_norm", m->xn + (size_t)(n - 1) * dm, dm);
        /* the mixers add to x: from zero, x is their output */
        memset(m->x, 0, (size_t)n * dm * sizeof(float));
        if (ly->nh_kind == JANAS_NH_ATTN)
            janas_m_attn_layer(m, ly, n, pos0);
        else
            janas_m_gdp_layer(m, ly, n);
        trace_row(m, "mixer", m->x + (size_t)(n - 1) * dm, dm);
        write_streams(m, ly->nc_mix[0], ly->nc_write[0], n);
        if (ly->nc_ffn != JANAS_NC_NONE) {
            read_streams(m, ly->nc_read[1], ly->ffn_norm, n);
            trace_row(m, "ffn_norm", m->xn + (size_t)(n - 1) * dm, dm);
            if (ly->nc_ffn == JANAS_NC_DENSE) {
                memset(m->x, 0, (size_t)n * dm * sizeof(float));
                janas_m_nh_updown(m, ly->nc_up, ly->nc_down, n);
            } else if (moe_part(m, ly, m->cache, &m->j.layers[l], l, n) != 0) {
                return -1;
            }
            trace_row(m, "ffn", m->x + (size_t)(n - 1) * dm, dm);
            write_streams(m, ly->nc_mix[1], ly->nc_write[1], n);
        }
        if (m->trace) {
            const float *v = m->nc_s + (size_t)(n - 1) * NC_STREAMS * dm;
            double nn = 0;
            for (uint32_t i = 0; i < NC_STREAMS * dm; i++)
                nn += (double)v[i] * v[i];
            fprintf(stderr, "l_out-%-3u norm %10.4f  %9.4f %9.4f %9.4f %9.4f\n",
                    l, sqrt(nn), v[0], v[1], v[2], v[3]);
        }
    }
    /* the output's read: x for the final norm and the head (model.c) */
    for (uint32_t j = 0; j < n; j++) {
        const float *s = m->nc_s + (size_t)j * NC_STREAMS * dm,
                    *w = m->nc_head_read;
        float *x = m->x + (size_t)j * dm;
        for (uint32_t i = 0; i < dm; i++)
            x[i] = w[0] * s[i] + w[1] * s[dm + i] + w[2] * s[2 * dm + i];
    }
    return 0;
}
