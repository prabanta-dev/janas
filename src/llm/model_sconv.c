/* SPDX-License-Identifier: GPL-3.0-or-later
   Copyright (C) 2026 Maurizio Cammalleri */
/*
 * model_sconv.c - LFM3's short convolution, the layers of Liquid AI's
 * models that are not attention, as llama.cpp's build_lfm_shortconv
 * computes them (src/models/lfm-base.cpp).
 *
 * in_proj brings the layer's normalized input to three vectors as wide as
 * the model: b, c and x. The product b x, number by number, goes through a
 * causal convolution of d_conv taps a channel (the file's
 * shortconv.l_cache; no bias, no activation) over the d_conv - 1 products
 * before it; the result times c goes through out_proj. The output is
 * normalized where the layer has a post norm, then added to the residual.
 *
 * The state is the last d_conv - 1 products b x, in conv_buf, with the two
 * buffers, the replay of logged tokens and the log of the other recurrent
 * layers (model_rec.c, model_mamba.c): log_mixed holds b x of the last
 * call.
 */
#include <math.h>
#include <stdlib.h>
#include <string.h>

#include "matvec.h"

#include "model_impl.h"

int janas_m_sconv_load(struct janas_llm_model *m, const struct janas_jns *j,
                       uint32_t l, struct layer *ly, char *err, size_t err_len)
{
    static const char *const nm[3] = {"shortconv.in_proj.weight",
                                      "shortconv.out_proj.weight",
                                      "shortconv.conv.weight"};
    uint32_t dm = m->d_model, dc = m->d_conv;
    const struct janas_jns_tensor *t[3];
    for (int i = 0; i < 3; i++) {
        char name[64];
        snprintf(name, sizeof(name), "blk.%u.%s", l, nm[i]);
        t[i] = janas_jns_tensor(j, name);
        uint64_t d0 = i == 2 ? dc : dm, d1 = i == 0 ? 3 * dm : dm;
        if (!t[i] || t[i]->n_dims != 2 || t[i]->dims[0] != d0 ||
            t[i]->dims[1] != d1 ||
            (i == 2 ? t[i]->type != 0
                    : !janas_qtype_block_size((int)t[i]->type))) {
            snprintf(err, err_len, "tensor %s missing or unexpected", name);
            return -1;
        }
    }
    ly->sc_in = t[0];
    ly->sc_out = t[1];
    ly->conv = t[2];
    /* tap i of channel c at conv_t[i * dm + c] (the file: c * dc + i) */
    ly->conv_t = malloc((size_t)dc * dm * sizeof(float));
    if (!ly->conv_t) {
        snprintf(err, err_len, "out of memory");
        return -1;
    }
    const float *k = f32(m, ly->conv);
    for (uint32_t c = 0; c < dm; c++)
        for (uint32_t i = 0; i < dc; i++)
            ly->conv_t[(size_t)i * dm + c] = k[(size_t)c * dc + i];
    return 0;
}

struct sc_job {
    struct janas_llm_model *m;
    const struct layer *ly;
    uint32_t n;
};

/* The convolution over b x, item = 8 channels across all the rows (the
   replayed ones, then the call's), as Mamba's: the base buffer moves past
   the replayed rows, the call's state goes to the other. */
static void conv_worker(void *arg, int tid, int n_threads)
{
    struct sc_job *a = arg;
    struct janas_llm_model *m = a->m;
    uint32_t cc = m->conv_ch, dc = m->d_conv, rp = m->cur->replay;
    size_t sz = (size_t)m->n_rec * (dc - 1) * cc;
    float *src = m->cur->conv_buf +
                 (size_t)(m->rec_cont ? 1 - m->cur->src : m->cur->src) * sz +
                 (size_t)a->ly->slot * (dc - 1) * cc;
    float *dst = m->cur->conv_buf + (size_t)(1 - m->cur->src) * sz +
                 (size_t)a->ly->slot * (dc - 1) * cc;
    const float *wt = a->ly->conv_t;
    for (uint32_t c0 = (uint32_t)tid * 8; c0 < cc;
         c0 += (uint32_t)n_threads * 8)
        for (uint32_t c = c0; c < c0 + 8 && c < cc; c++) {
            float win[MAX_CONV];
            for (uint32_t i = 0; i + 1 < dc; i++)
                win[i] = src[(size_t)i * cc + c];
            for (uint32_t t = 0; t < rp + a->n; t++) {
                if (t == rp && rp > 0)
                    for (uint32_t i = 0; i + 1 < dc; i++)
                        src[(size_t)i * cc + c] = win[i];
                win[dc - 1] = m->mixed[(size_t)t * cc + c];
                /* a product, then fused multiply-adds, tap after tap: the
                   GPU's gdn_conv.comp the same, so the same bits */
                float s = win[0] * wt[c];
                for (uint32_t i = 1; i < dc; i++)
                    s = fmaf(win[i], wt[(size_t)i * cc + c], s);
                m->conv_out[(size_t)t * cc + c] = s;
                for (uint32_t i = 0; i + 1 < dc; i++)
                    win[i] = win[i + 1];
            }
            for (uint32_t i = 0; i + 1 < dc; i++)
                dst[(size_t)i * cc + c] = win[i];
        }
}

/* The middle of a layer, on the block's rows 0 .. n - 1 of big (b, c, x)
   and on m->cur's state: the replayed rows and the call's, the
   convolution, its output times c into att, the log. */
void janas_m_sconv_core(struct janas_llm_model *m, const struct layer *ly,
                        uint32_t n)
{
    uint32_t cc = m->conv_ch, qz = m->qkvz_dim, rp = m->cur->replay;
    size_t L = JANAS_LLM_MAX_BLOCK;
    float *lm = m->cur->log_mixed + (size_t)ly->slot * L * cc;
    /* rows 0 .. rp - 1: the logged tokens to replay, then this call's */
    memcpy(m->mixed, lm, (size_t)rp * cc * sizeof(float));
    for (uint32_t j = 0; j < n; j++) {
        const float *b = m->big + (size_t)j * qz, *x = b + 2 * cc;
        float *mx = m->mixed + (size_t)(rp + j) * cc;
        for (uint32_t c = 0; c < cc; c++)
            mx[c] = b[c] * x[c];
    }
    trace_row(m, "bx", m->mixed + (size_t)(rp + n - 1) * cc, cc);
    struct sc_job sj = {m, ly, n};
    janas_pool_run(m->compute, conv_worker, &sj);
    trace_row(m, "conv_out", m->conv_out + (size_t)(rp + n - 1) * cc, cc);
    for (uint32_t j = 0; j < n; j++) {
        const float *c = m->big + (size_t)j * qz + cc,
                    *co = m->conv_out + (size_t)(rp + j) * cc;
        float *y = m->att + (size_t)j * cc;
        for (uint32_t i = 0; i < cc; i++)
            y[i] = c[i] * co[i];
    }
    /* logged for a call that may be taken back; a longer one is not */
    if (n <= JANAS_LLM_MAX_BLOCK)
        memcpy(lm, m->mixed + (size_t)rp * cc, (size_t)n * cc * sizeof(float));
}

void janas_m_sconv_layer(struct janas_llm_model *m, const struct layer *ly,
                         uint32_t n)
{
    uint32_t dm = m->d_model, qz = m->qkvz_dim;
    size_t nb = dm / JANAS_QK;
    double ta = now();
    struct janas_matvec_task t = {.type = (int)ly->sc_in->type,
                                  .w = data(m, ly->sc_in),
                                  .x = m->xq,
                                  .y = m->big,
                                  .rows = qz,
                                  .cols = dm,
                                  .n_vec = n};
    janas_m_products(m, janas_m_gpu(m, 0), &t, 1);
    double tb = now();
    m->phase[JANAS_PH_QKV] += tb - ta;
    if (janas_m_on_cur(m)) {
        janas_m_sconv_core(m, ly, n);
    } else {
        /* several pieces (janas_llm_model_forward_parts): each on its own
           sequence's state, the core shown its rows alone */
        float *big = m->big, *att = m->att;
        struct janas_seq *cur = m->cur;
        for (uint32_t i = 0; i < m->n_parts; i++) {
            uint32_t r0 = m->part_row0[i];
            m->big = big + (size_t)r0 * qz;
            m->att = att + (size_t)r0 * dm;
            m->cur = m->parts[i].seq;
            janas_m_sconv_core(m, ly, m->parts[i].n);
        }
        m->big = big;
        m->att = att;
        m->cur = cur;
    }
    double tc = now();
    m->phase[JANAS_PH_SSM] += tc - tb;
    for (uint32_t j = 0; j < n; j++)
        janas_q8k_quantize(m->att + (size_t)j * dm, m->attq + j * nb, dm);
    struct janas_matvec_task to = {.type = (int)ly->sc_out->type,
                                   .w = data(m, ly->sc_out),
                                   .x = m->attq,
                                   .y = m->xn,
                                   .rows = dm,
                                   .cols = dm,
                                   .n_vec = n};
    janas_m_products(m, janas_m_gpu(m, 0), &to, 1);
    if (ly->post_attn)
        janas_m_post_norm(m, f32(m, ly->post_attn), n);
    for (size_t i = 0; i < (size_t)n * dm; i++)
        m->x[i] += m->xn[i];
    trace_row(m, "residual", m->x + (size_t)(n - 1) * dm, dm);
    m->phase[JANAS_PH_WO] += now() - tc;
}
