/* SPDX-License-Identifier: GPL-3.0-or-later
   Copyright (C) 2027 Maurizio Cammalleri */
/*
 * model_oai.c - what OpenAI's gpt-oss has of its own in a mixture's layer
 * (arch.h's oai): a bias on the router's scores, a bias on each of an
 * expert's three products, and the experts' activation
 *
 *     x = min(gate, 7),  y = clamp(up, -7, 7)
 *     h = x * sigmoid(1.702 x) * (y + 1)
 *
 * (llama.cpp's ggml_swiglu_oai with the constants of its openai-moe.cpp).
 * The rest of the layer is the engine's: Llama's attention with the
 * biases of Qwen2.5's, Flint's sinks, Aion's windows.
 */
#include "model_impl.h"

#include <math.h>
#include <stdio.h>

#include "vmath.h"

#define OAI_ALPHA 1.702f
#define OAI_LIMIT 7.0f

/* x sigmoid(1.702 x) as the GPU's expert_act.comp computes it, bit for
   bit: the exponential and the reciprocal are vmath.h's (a division on a
   GPU is not always the correctly rounded one) */
static inline float oai_gate(float x)
{
    float e = janas_exp_det(fminf(fmaxf(-(OAI_ALPHA * x), -88.0f), 30.0f));
    return x * janas_recip_det(1.0f + e);
}

/* tensor blk.<l>.<suffix>, F32 of d0 (x d1 if d1) numbers, or NULL and err */
static const float *vec(struct janas_llm_model *m, const struct janas_jns *j,
                        uint32_t l, const char *suffix, uint64_t d0,
                        uint64_t d1, char *err, size_t err_len)
{
    char name[64];
    snprintf(name, sizeof name, "blk.%u.%s", l, suffix);
    const struct janas_jns_tensor *t = janas_jns_tensor(j, name);
    if (!t || t->type != 0 || t->dims[0] != d0 ||
        (d1 ? t->n_dims != 2 || t->dims[1] != d1 : t->n_dims != 1)) {
        snprintf(err, err_len, "tensor %s missing or unexpected", name);
        return NULL;
    }
    return f32(m, t);
}

int janas_m_oai_layer(struct janas_llm_model *m, const struct janas_jns *j,
                      uint32_t l, struct layer *ly, char *err, size_t err_len)
{
    uint32_t ne = m->n_expert, ff = j->layers[l].m[JANAS_JNS_GATE].rows,
             dm = m->d_model;
    if (!ly->gate_inp || !ne || !ff) {
        snprintf(err, err_len, "layer %u: gpt-oss's layers are mixtures", l);
        return -1;
    }
    /* the experts' own width: the file's, which the converter may have
       widened to whole groups with rows of zeros (their biases are not) */
    char name[64];
    snprintf(name, sizeof name, "blk.%u.ffn_gate_exps.bias", l);
    const struct janas_jns_tensor *gb = janas_jns_tensor(j, name);
    uint32_t own = gb && gb->dims[0] <= ff ? (uint32_t)gb->dims[0] : ff;
    if (m->oai_ff && m->oai_ff != own) {
        snprintf(err, err_len, "layer %u: experts of another width", l);
        return -1;
    }
    m->oai_ff = own;
    if (!(ly->route_b =
              vec(m, j, l, "ffn_gate_inp.bias", ne, 0, err, err_len)) ||
        !(ly->eb_gate =
              vec(m, j, l, "ffn_gate_exps.bias", own, ne, err, err_len)) ||
        !(ly->eb_up =
              vec(m, j, l, "ffn_up_exps.bias", own, ne, err, err_len)) ||
        !(ly->eb_down =
              vec(m, j, l, "ffn_down_exps.bias", dm, ne, err, err_len)))
        return -1;
    return 0;
}

void janas_m_oai_act(const struct janas_llm_model *m, uint32_t e,
                     const float *gate, const float *up, float *h, uint32_t ff)
{
    const float *bg = m->oai_ly->eb_gate + (size_t)e * m->oai_ff,
                *bu = m->oai_ly->eb_up + (size_t)e * m->oai_ff;
    uint32_t own = m->oai_ff < ff ? m->oai_ff : ff;
    for (uint32_t r = 0; r < own; r++) {
        float x = fminf(gate[r] + bg[r], OAI_LIMIT);
        float y = fminf(fmaxf(up[r] + bu[r], -OAI_LIMIT), OAI_LIMIT);
        h[r] = oai_gate(x) * (y + 1.0f);
    }
    for (uint32_t r = own; r < ff; r++) /* the converter's rows of zeros */
        h[r] = 0.0f;
}

void janas_m_oai_down_bias(struct janas_llm_model *m, uint32_t e, uint32_t a,
                           uint32_t b)
{
    uint32_t dm = m->d_model;
    const float *bd = m->oai_ly->eb_down + (size_t)e * dm;
    for (uint32_t g = a; g < b; g++) {
        float *y = m->dout + (size_t)g * dm;
        for (uint32_t i = 0; i < dm; i++)
            y[i] += bd[i];
    }
}
