/* SPDX-License-Identifier: GPL-3.0-or-later
   Copyright (C) 2026 Maurizio Cammalleri */
/*
 * model_qsa.c - qwen4exp's sparse attention: past ix_top + ix_ratio - 1
 * positions a query attends only to the ix_top / ix_ratio blocks of
 * ix_ratio positions its indexer scores highest, and to the positions of
 * its own block while that is incomplete.
 *
 * The indexer, in each attention layer: a key of ix_dim numbers per position
 * (index_k_proj of the layer's input), kept raw; a block's ix_ratio keys
 * pooled into one, their mean normalized (index_k_norm) and turned for the
 * block's first position; a query per head (index_q_proj, normalized and
 * turned for its own position); a block's score the sum over the heads of
 * relu(q_h . key). The tail - positions (q + 1) / ratio * ratio to q, the
 * query's own block until it is complete - is always attended. With no more
 * complete blocks than ix_top / ix_ratio every position is, and the
 * attention is the dense one: only past that is a query's row worked out
 * again here, over the positions chosen.
 *
 * llama.cpp's build_qsa_top_k (src/models/qwen4exp.cpp) takes its top_k +
 * ratio - 1 positions by score, so where the tail is shorter than ratio - 1
 * it adds a few positions of one more block, chosen among equal scores by
 * its sort; the reference it follows, and this file, keep whole blocks.
 */
#define _GNU_SOURCE
#include <float.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

#include "attention.h"
#include "common/aligned.h"
#include "common/pool.h"
#include "jmath.h"
#include "kv_format.h"
#include "vmath.h"

#include "model_impl.h"

#if defined(__x86_64__)
#include <immintrin.h>
#define QSA_AVX2 __attribute__((target("avx2")))
#endif

static void scratch_free(struct janas_llm_model *m);

#define QSA_REP 64        /* query heads a key head, at most */
#define QSA_SPAN_LOAD 128 /* QSA_SPAN, for the allocation before it */

int janas_m_qsa_load(struct janas_llm_model *m, char *err, size_t err_len)
{
    if (m->a->nc) /* a key a position, its own tensors (model_qsa_nc.c) */
        return janas_m_qsa_nc_load(m, err, err_len);
    char key[128];
    uint32_t heads = 0, dim = 0, top = 0;
    snprintf(key, sizeof(key), "%.32s.attention.indexer.head_count",
             m->j.h.arch);
    if (janas_jns_meta_u32(&m->j, key, &heads) != 0)
        return 0; /* no indexer: dense attention throughout */
    snprintf(key, sizeof(key), "%.32s.attention.indexer.key_length",
             m->j.h.arch);
    janas_jns_meta_u32(&m->j, key, &dim);
    snprintf(key, sizeof(key), "%.32s.attention.indexer.top_k", m->j.h.arch);
    janas_jns_meta_u32(&m->j, key, &top);
    /* one ratio for every attention layer that has one: llama.cpp's input
       set is per ratio, and Flash-Next's are all 4 */
    uint32_t ratio = 0;
    snprintf(key, sizeof(key), "%.32s.attention.compress_ratios", m->j.h.arch);
    for (uint32_t l = 0; l < m->n_layer; l++) {
        uint64_t r = 0;
        if (janas_jns_meta_uint_at(&m->j, key, l, &r, NULL) != 0)
            break;
        if (m->layers[l].rec || r == 0)
            continue;
        if (ratio && r != ratio) {
            snprintf(err, err_len, "sparse attention: ratios differ");
            return -1;
        }
        ratio = (uint32_t)r;
    }
    if (!ratio)
        return 0;
    if (heads == 0 || heads > 64 || dim == 0 || dim % 8 || dim > m->head_dim ||
        top == 0 || top % ratio || ratio > 64 || m->n_rot > dim ||
        top + ratio > JANAS_QSA_MAX) {
        snprintf(err, err_len, "sparse attention: inconsistent sizes");
        return -1;
    }
    m->ix_heads = heads;
    m->ix_dim = dim;
    m->ix_top = top;
    m->ix_ratio = ratio;
    uint32_t dm = m->d_model;
    char name[64];
    for (uint32_t l = 0; l < m->n_layer; l++) {
        struct layer *ly = &m->layers[l];
        if (ly->rec)
            continue;
        static const char *const nm[4] = {"q_proj", "k_proj", "q_norm",
                                          "k_norm"};
        const struct janas_jns_tensor *t[4];
        for (int i = 0; i < 4; i++) {
            snprintf(name, sizeof(name), "blk.%u.indexer.%s.weight", l, nm[i]);
            t[i] = janas_jns_tensor(&m->j, name);
            uint64_t d0 = i < 2 ? dm : dim, d1 = i == 0 ? heads * dim : dim;
            int ok = t[i] && t[i]->dims[0] == d0 &&
                     (i < 2 ? t[i]->dims[1] == d1 && t[i]->type == 30
                            : t[i]->n_dims == 1 && t[i]->type == 0);
            if (!ok) {
                snprintf(err, err_len, "tensor %s missing or unexpected", name);
                return -1;
            }
        }
        if (!ly->n_kv || m->n_head / ly->n_kv > QSA_REP || ly->hd > 512 ||
            ly->hd > m->head_dim) {
            snprintf(err, err_len, "sparse attention: too many query heads");
            return -1;
        }
        ly->ix_q = t[0];
        ly->ix_k = t[1];
        ly->ix_qn = t[2];
        ly->ix_kn = t[3];
    }
    return janas_m_qsa_alloc(m, err, err_len);
}

int janas_m_qsa_alloc(struct janas_llm_model *m, char *err, size_t err_len)
{
    uint32_t heads = m->ix_heads, dim = m->ix_dim, top = m->ix_top,
             ratio = m->ix_ratio, dm = m->d_model;
    /* the raw keys of every position, at half precision as llama.cpp keeps
       them, the pooled keys of every block, a block's queries and keys */
    size_t B = m->blk, ctx = m->n_ctx, nbk = (ctx + ratio - 1) / ratio;
    /* on whole pages: the GPU's whole token imports them (model_gpu.c) */
    int own = janas_m_qsa_seq_alloc(m, &m->seq0);
    /* the bf16 products' (janas_gpu_dense_mm: a prompt's blocks) */
    m->ix_qs = janas_m_out_alloc(m, B * heads * dim * sizeof(float));
    m->ix_kb = janas_m_out_alloc(m, B * dim * sizeof(float));
    m->ix_xb = janas_m_out_alloc(m, B * dm * sizeof(float));
    m->ix_w = malloc(B * heads * sizeof(float));
    m->ix_score = malloc(nbk * sizeof(float));
    m->ix_sel = malloc((nbk + 1) * sizeof(uint32_t));
    m->ix_pos = malloc(((size_t)top + ratio) * sizeof(uint32_t));
    /* a token's scores of each head over its positions, then its weights */
    m->ix_sc = malloc((size_t)m->n_head * (top + ratio) * sizeof(float));
    m->ix_sum = malloc(m->n_head * sizeof(double));
    m->ix_part = malloc((top + ratio + QSA_SPAN_LOAD - 1) / QSA_SPAN_LOAD *
                        m->n_head * m->head_dim * sizeof(float));
    if (own != 0 || !m->ix_qs || !m->ix_kb || !m->ix_xb || !m->ix_w ||
        !m->ix_score || !m->ix_sel || !m->ix_pos || !m->ix_sc || !m->ix_sum ||
        !m->ix_part) {
        snprintf(err, err_len, "out of memory for the sparse attention");
        return -1;
    }
    return 0;
}

int janas_m_qsa_seq_alloc(struct janas_llm_model *m, struct janas_seq *s)
{
    if (!m->ix_heads)
        return 0;
    size_t ctx = m->n_ctx, d = m->ix_dim,
           nbk = (ctx + m->ix_ratio - 1) / m->ix_ratio;
    /* on whole pages: the GPU's whole token imports the model's own
       (model_gpu.c) */
    s->ix_raw = janas_aligned_alloc(
        4096,
        ((size_t)janas_m_ix_slots(m) * ctx * d * sizeof(uint16_t) + 4095) &
            ~(size_t)4095);
    s->ix_pool = janas_aligned_alloc(
        4096, ((size_t)janas_m_ix_slots(m) * nbk * d * sizeof(float) + 4095) &
                  ~(size_t)4095);
    return s->ix_raw && s->ix_pool ? 0 : -1;
}

void janas_m_qsa_seq_free(struct janas_seq *s)
{
    janas_aligned_free(s->ix_raw);
    janas_aligned_free(s->ix_pool);
    s->ix_raw = NULL;
    s->ix_pool = NULL;
}

void janas_m_qsa_free(struct janas_llm_model *m)
{
    janas_m_qsa_seq_free(&m->seq0);
    janas_aligned_free(m->ix_qs);
    janas_aligned_free(m->ix_kb);
    janas_aligned_free(m->ix_xb);
    free(m->ix_w);
    free(m->ix_score);
    free(m->ix_sel);
    free(m->ix_pos);
    free(m->ix_sc);
    free(m->ix_sum);
    free(m->ix_part);
    scratch_free(m);
}

/* NeoX rotation of the first n_rot numbers of v for position p, as the
   attention turns its heads (model.c rope_table, model_attn.c) */
static void rope_at(const struct janas_llm_model *m, float *v, uint32_t p)
{
    uint32_t half = m->n_rot / 2;
    for (uint32_t i = 0; i < half; i++) {
        float s, c,
            theta = (float)p * janas_powf(m->rope_base,
                                          -2.0f * (float)i / (float)m->n_rot);
        janas_sincosf(theta, &s, &c);
        float a = v[i], b = v[i + half];
        v[i] = a * c - b * s;
        v[i + half] = a * s + b * c;
    }
}

void janas_m_qsa_rope(const struct janas_llm_model *m, float *out,
                      uint32_t pos0, uint32_t n)
{
    uint32_t half = m->n_rot / 2, r = m->ix_ratio;
    for (uint32_t j = 0; j < n + n / r + 2; j++) {
        uint32_t p = j < n ? pos0 + j : (pos0 / r + (j - n)) * r;
        float *row = out + (size_t)j * m->n_rot;
        for (uint32_t i = 0; i < half; i++) {
            float theta =
                (float)p *
                janas_powf(m->rope_base, -2.0f * (float)i / (float)m->n_rot);
            janas_sincosf(theta, &row[half + i], &row[i]);
        }
    }
}

/* block b of slot sl pooled: the mean of its raw keys, normalized, turned
   for its first position */
static void pool_block(struct janas_llm_model *m, struct janas_seq *sq,
                       const struct layer *ly, uint32_t b)
{
    uint32_t d = m->ix_dim, r = m->ix_ratio;
    size_t nbk = (m->n_ctx + r - 1) / r;
    const uint16_t *raw =
        sq->ix_raw + ((size_t)ly->slot * m->n_ctx + (size_t)b * r) * d;
    float *out = sq->ix_pool + ((size_t)ly->slot * nbk + b) * d;
    if (m->ix_plain) { /* NemoChonk: the position's key as it was kept */
        for (uint32_t i = 0; i < d; i++)
            out[i] = janas_fp16_to_fp32(raw[i]);
        return;
    }
    for (uint32_t i = 0; i < d; i++) {
        float s = 0.0f;
        for (uint32_t k = 0; k < r; k++)
            s += janas_fp16_to_fp32(raw[(size_t)k * d + i]);
        out[i] = s / (float)r;
    }
    rms_norm(out, out, f32(m, ly->ix_kn), d, m->eps);
    rope_at(m, out, b * r);
}

void janas_m_qsa_restore(struct janas_llm_model *m, uint32_t n)
{
    for (uint32_t l = 0; m->ix_heads && l < m->n_layer; l++)
        if (m->layers[l].ix_q)
            for (uint32_t b = 0; (b + 1) * m->ix_ratio <= n; b++)
                pool_block(m, m->cur, &m->layers[l], b);
    /* NemoChonk's draft head: its layer's keys too */
    if (m->ix_heads && m->ix_plain && m->mtp && m->mtp_layer.ix_q)
        for (uint32_t b = 0; b < n; b++)
            pool_block(m, m->cur, &m->mtp_layer, b);
}

/* The context moved along: the raw keys after keep + drop come down drop
   places (they carry no RoPE), and every block from keep's on is pooled
   again, at its new place */
void janas_m_qsa_shift(struct janas_llm_model *m, uint32_t keep, uint32_t drop,
                       uint32_t n_kv)
{
    if (!m->ix_heads)
        return;
    uint32_t d = m->ix_dim, r = m->ix_ratio, n = n_kv - drop;
    /* the model's layers, then (NemoChonk) its draft head's */
    for (uint32_t l = 0; l <= m->n_layer; l++) {
        const struct layer *ly = l < m->n_layer ? &m->layers[l] : &m->mtp_layer;
        if (!ly->ix_q || (l == m->n_layer && !(m->ix_plain && m->mtp)))
            continue;
        uint16_t *raw = m->cur->ix_raw + (size_t)ly->slot * m->n_ctx * d;
        memmove(raw + (size_t)keep * d, raw + (size_t)(keep + drop) * d,
                (size_t)(n - keep) * d * sizeof(uint16_t));
        for (uint32_t b = keep / r; (b + 1) * r <= n; b++)
            pool_block(m, m->cur, ly, b);
    }
}

struct score_job {
    struct janas_llm_model *m;
    const float *pool, *q; /* the layer's pooled keys, the query's heads */
    const float *w;        /* the heads' weights, or NULL */
    uint32_t n_blocks;
};

/* the scores of blocks a .. e - 1 for query heads q, each head's times
   w[h] where w is given (NemoChonk) */
static void block_scores(const struct janas_llm_model *m, const float *pool,
                         const float *q, const float *w, uint32_t a, uint32_t e,
                         float *score)
{
    uint32_t d = m->ix_dim;
    for (uint32_t b = a; b < e; b++) {
        const float *k = pool + (size_t)b * d;
        float sum = 0.0f;
        for (uint32_t h = 0; h < m->ix_heads; h++) {
            float dot = janas_dot_f32(q + (size_t)h * d, k, d);
            if (dot > 0.0f)
                sum += w ? dot * w[h] : dot;
        }
        score[b] = sum;
    }
}

static void score_worker(void *arg, int tid, int n_threads)
{
    struct score_job *s = arg;
    uint32_t per =
        (s->n_blocks + (uint32_t)n_threads - 1) / (uint32_t)n_threads;
    uint32_t a = (uint32_t)tid * per,
             e = a + per < s->n_blocks ? a + per : s->n_blocks;
    block_scores(s->m, s->pool, s->q, s->w, a, e, s->m->ix_score);
}

/* The k-th largest of v[0 .. n) (k < n), v reordered: Hoare's selection */
static float kth_largest(float *v, uint32_t n, uint32_t k)
{
    uint32_t lo = 0, hi = n - 1;
    while (lo < hi) {
        float pivot = v[lo + (hi - lo) / 2];
        uint32_t i = lo, j = hi;
        while (i <= j) {
            while (v[i] > pivot)
                i++;
            while (v[j] < pivot)
                j--;
            if (i <= j) {
                float t = v[i];
                v[i] = v[j];
                v[j] = t;
                i++;
                if (j == 0)
                    break;
                j--;
            }
        }
        if (k <= j)
            hi = j;
        else if (k >= i)
            lo = i;
        else
            break;
    }
    return v[k];
}

/* The keep blocks of highest score among blocks 0 .. n - 1 (n > keep), in
   their order into sel: those above the keep-th score, then among those
   equal to it the earliest */
static void choose(const float *score, float *tmp, uint32_t *sel, uint32_t n,
                   uint32_t keep)
{
    memcpy(tmp, score, n * sizeof(float)); /* tmp: n floats */
    float th = kth_largest(tmp, n, keep - 1);
    uint32_t above = 0;
    for (uint32_t b = 0; b < n; b++)
        above += score[b] > th;
    uint32_t equal = keep - above, k = 0;
    for (uint32_t b = 0; b < n && k < keep; b++)
        if (score[b] > th || (score[b] == th && equal && equal--))
            sel[k++] = b;
}

/* A token's attention over its chosen positions: each head's scores, its
   softmax, then its values, by pieces of QSA_SPAN positions whose sums are
   added in their order. Whoever runs a piece - the threads over the pieces
   and the heads (a single token), or one thread the whole token (a prompt's
   block, its tokens shared out) - a head's numbers come from the same
   operations in the same order, so a token's row is the same bit for bit
   in a block and alone. A row of keys or values is read whole, turned into
   floats (exactly, from 16 or 8 bits) once for the heads of its group. */
struct qsa_query {
    struct janas_llm_model *m;
    const struct layer *ly;
    const float *q; /* the token's query heads, after norm and RoPE */
    float *out;     /* its attention row */
    const uint32_t *pos;
    uint32_t n_pos;
    float *sc;   /* n_head x n_pos: the scores, then the weights */
    float *part; /* the pieces' rows (q_worker, q_run) */
    double *sum; /* each head's sum of weights */
    const struct janas_seq *sq; /* the sequence whose keys and values */
};

#if defined(__x86_64__)
static int qsa_avx2(void)
{
    static int v = -1;
    if (v < 0)
        v = __builtin_cpu_supports("avx2") != 0;
    return v;
}

QSA_AVX2 static void cvt16_avx2(const int16_t *s, float *d, uint32_t n)
{
    uint32_t e = 0;
    for (; e + 8 <= n; e += 8) {
        __m128i v = _mm_loadu_si128((const __m128i *)(const void *)(s + e));
        _mm256_storeu_ps(d + e, _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(v)));
    }
    for (; e < n; e++)
        d[e] = (float)s[e];
}

QSA_AVX2 static void cvt8_avx2(const int8_t *s, float *d, uint32_t n)
{
    uint32_t e = 0;
    for (; e + 8 <= n; e += 8) {
        __m128i v = _mm_loadl_epi64((const __m128i *)(const void *)(s + e));
        _mm256_storeu_ps(d + e, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(v)));
    }
    for (; e < n; e++)
        d[e] = (float)s[e];
}

/* o += w x, a product then a sum, rounded each, as the plain loop */
QSA_AVX2 static void muladd_avx2(float *o, float w, const float *x, uint32_t n)
{
    __m256 wv = _mm256_set1_ps(w);
    uint32_t e = 0;
    for (; e + 8 <= n; e += 8)
        _mm256_storeu_ps(
            o + e, _mm256_add_ps(_mm256_loadu_ps(o + e),
                                 _mm256_mul_ps(wv, _mm256_loadu_ps(x + e))));
    for (; e < n; e++)
        o[e] += w * x[e];
}
#endif

/* numbers e0 .. e0 + n of position p's keys (v 0) or values (v 1) of group
   g, as floats (without the row's scale; four-bit values left turned, their
   sum turned back in qsa_unturn) */
static void kv_row(const struct qsa_query *t, int v, uint32_t g, uint32_t p,
                   uint32_t e0, uint32_t n, float *d)
{
    const struct janas_llm_model *m = t->m;
    const struct layer *ly = t->ly;
    int type = v ? m->vt : m->kt;
    size_t r = (size_t)g * m->kv_cap[ly->slot] + p;
    const int8_t *base = v ? t->sq->vcache + m->vv_off[ly->slot]
                           : t->sq->kcache + m->kv_off[ly->slot];
    if (type != JANAS_KVT_I8 && type != JANAS_KVT_I16) {
        float row[512];
        janas_kv_get_raw(type, base + r * janas_kv_row_bytes(type, ly->hd),
                         1.0f, ly->hd, row);
        memcpy(d, row + e0, n * sizeof(float));
        return;
    }
    size_t at = r * ly->hd + e0;
    if (type == JANAS_KVT_I16) {
        const int16_t *s = (const int16_t *)(const void *)base + at;
#if defined(__x86_64__)
        if (qsa_avx2()) {
            cvt16_avx2(s, d, n);
            return;
        }
#endif
        for (uint32_t e = 0; e < n; e++)
            d[e] = (float)s[e];
    } else {
        const int8_t *s = base + at;
#if defined(__x86_64__)
        if (qsa_avx2()) {
            cvt8_avx2(s, d, n);
            return;
        }
#endif
        for (uint32_t e = 0; e < n; e++)
            d[e] = (float)s[e];
    }
}

static void muladd(float *o, float w, const float *x, uint32_t n)
{
#if defined(__x86_64__)
    if (qsa_avx2()) {
        muladd_avx2(o, w, x, n);
        return;
    }
#endif
    for (uint32_t e = 0; e < n; e++)
        o[e] += w * x[e];
}

/* the scores of group g's heads at positions i0 .. i1 - 1 */
static void q_scores(struct qsa_query *t, uint32_t g, uint32_t i0, uint32_t i1,
                     float *kf)
{
    const struct janas_llm_model *m = t->m;
    const struct layer *ly = t->ly;
    uint32_t hd = ly->hd, rep = m->n_head / ly->n_kv;
    float scale = 1.0f / sqrtf((float)hd);
    const float *ks =
        t->sq->kscale + m->ks_off[ly->slot] + (size_t)g * m->kv_cap[ly->slot];
    for (uint32_t i = i0; i < i1; i++) {
        uint32_t p = t->pos[i];
        kv_row(t, 0, g, p, 0, hd, kf);
        for (uint32_t r = 0; r < rep; r++) {
            uint32_t h = g * rep + r;
            t->sc[(size_t)h * t->n_pos + i] =
                janas_dot_f32(t->q + (size_t)h * hd, kf, hd) * ks[p] * scale;
        }
    }
}

/* head h's weights and their sum: nothing below e^-80 of the largest, as
   the dense attention (attention.c) - over 2,000 positions and more most
   weights fell below the smallest normal float, and every product with
   one took the CPU a hundred times longer: Qwen4-35B-A3B's reply at 4,096
   tokens spent 26 ms a token on them, 5 Dec 2026 */
static void q_softmax(struct qsa_query *t, uint32_t h)
{
    float *sc = t->sc + (size_t)h * t->n_pos, mx = -INFINITY;
    for (uint32_t i = 0; i < t->n_pos; i++)
        if (sc[i] > mx)
            mx = sc[i];
    double sum = 0.0;
    for (uint32_t i = 0; i < t->n_pos; i++) {
        float d = sc[i] - mx;
        sc[i] = d < -80.0f ? 0.0f : janas_expf(d);
        sum += sc[i];
    }
    t->sum[h] = sum;
    /* the weights, once: not again for each piece of the row. A weight
       below the smallest normal float adds less than 4e-34 a number
       (|v| < 2^15): left out, with its slow products */
    const struct layer *ly = t->ly;
    const float *vs =
        t->sq->vscale + t->m->ks_off[ly->slot] +
        (size_t)(h / (t->m->n_head / ly->n_kv)) * t->m->kv_cap[ly->slot];
    for (uint32_t i = 0; i < t->n_pos; i++) {
        float w = (float)(sc[i] / sum) * vs[t->pos[i]];
        sc[i] = w >= FLT_MIN || w <= -FLT_MIN ? w : 0.0f;
    }
}

/* positions i0 .. i1 - 1 of group g's heads into part (rep rows of hd):
   whole rows of values, read once, the positions in their order */
static void q_values(struct qsa_query *t, uint32_t g, uint32_t i0, uint32_t i1,
                     float *part, float *vf)
{
    const struct janas_llm_model *m = t->m;
    uint32_t hd = t->ly->hd, rep = m->n_head / t->ly->n_kv;
    memset(part, 0, (size_t)rep * hd * sizeof(float));
    for (uint32_t i = i0; i < i1; i++) {
        float w[QSA_REP];
        int any = 0;
        for (uint32_t r = 0; r < rep; r++) {
            w[r] = t->sc[(size_t)(g * rep + r) * t->n_pos + i];
            any |= w[r] != 0.0f;
        }
        if (!any)
            continue;
        kv_row(t, 1, g, t->pos[i], 0, hd, vf);
        for (uint32_t r = 0; r < rep; r++)
            if (w[r] != 0.0f)
                muladd(part + (size_t)r * hd, w[r], vf, hd);
    }
}

/* head h's row: its pieces' sums added in their order (stride: floats from a
 * piece's rows to the next's) */
static void q_merge(struct qsa_query *t, uint32_t h, uint32_t nch,
                    size_t stride)
{
    uint32_t hd = t->ly->hd;
    float *out = t->out + (size_t)h * hd;
    const float *pc = t->part + (size_t)h * hd;
    memset(out, 0, hd * sizeof(float));
    for (uint32_t c = 0; c < nch; c++, pc += stride)
        for (uint32_t e = 0; e < hd; e++)
            out[e] += pc[e];
    if (t->m->vt == JANAS_KVT_Q4R) /* four-bit values: turned back */
        janas_kv_unturn(out, hd);
}

#define QSA_SPAN 128 /* positions of a piece */

/* one token on all the threads: the scores and the values by pieces of
   QSA_SPAN positions, the softmax and the sum of the pieces by heads; part
   holds every piece's rows (n_head x hd a piece) */
struct q_par {
    struct qsa_query *t;
    int stage;
};
_Static_assert(QSA_SPAN == QSA_SPAN_LOAD, "the pieces' rows as allocated");

static void q_worker(void *arg, int tid, int n_threads)
{
    struct q_par *a = arg;
    struct qsa_query *t = a->t;
    uint32_t nkv = t->ly->n_kv, hd = t->ly->hd, nh = t->m->n_head,
             rep = nh / nkv, nch = (t->n_pos + QSA_SPAN - 1) / QSA_SPAN;
    float buf[512];
    for (uint32_t it = (uint32_t)tid; it < (a->stage & 1 ? nh : nkv * nch);
         it += (uint32_t)n_threads) {
        uint32_t g = it / nch, i0 = it % nch * QSA_SPAN,
                 i1 = i0 + QSA_SPAN < t->n_pos ? i0 + QSA_SPAN : t->n_pos;
        if (a->stage == 0)
            q_scores(t, g, i0, i1, buf);
        else if (a->stage == 1)
            q_softmax(t, it);
        else if (a->stage == 2)
            q_values(t, g, i0, i1,
                     t->part + ((size_t)(it % nch) * nh + g * rep) * hd, buf);
        else
            q_merge(t, it, nch, (size_t)nh * hd);
    }
}

/* one token on one thread, the same sums in the same order: each piece's
   rows added to the token's row as soon as they are made (part: one
   piece's rows of a group, the row's first numbers 0 + the first piece) */
static void q_run(struct qsa_query *t)
{
    float buf[512];
    uint32_t nkv = t->ly->n_kv, hd = t->ly->hd, rep = t->m->n_head / nkv;
    for (uint32_t g = 0; g < nkv; g++)
        q_scores(t, g, 0, t->n_pos, buf);
    for (uint32_t h = 0; h < t->m->n_head; h++)
        q_softmax(t, h);
    memset(t->out, 0, (size_t)t->m->n_head * hd * sizeof(float));
    for (uint32_t g = 0; g < nkv; g++)
        for (uint32_t i0 = 0; i0 < t->n_pos; i0 += QSA_SPAN) {
            uint32_t i1 = i0 + QSA_SPAN < t->n_pos ? i0 + QSA_SPAN : t->n_pos;
            q_values(t, g, i0, i1, t->part, buf);
            float *out = t->out + (size_t)g * rep * hd;
            for (size_t e = 0; e < (size_t)rep * hd; e++)
                out[e] += t->part[e];
        }
    if (t->m->vt == JANAS_KVT_Q4R) /* four-bit values: turned back */
        for (uint32_t h = 0; h < t->m->n_head; h++)
            janas_kv_unturn(t->out + (size_t)h * hd, hd);
}

/*
 * A prompt's tokens past their budget on the dense
 * attention's sixteen-bit kernels (attention.c janas_attn_scores16 and
 * _values16), run by run of contiguous positions - each chosen block is
 * ix_ratio of them, and neighbours often chosen together: the query and the
 * weights to sixteen bits as the dense attention has them before its budget,
 * the sums exact integer ones, where q_run converts every key and value to
 * floats and multiplies them one by one. Eight-bit keys and values only.
 * On Qwen4-35B-A3B at four bits, CPU only, a prompt's blocks past the
 * budget took 13.7 ms a token instead of 15.3 (13.0 before it), and over
 * 4,600 tokens the most likely token was llama.cpp's (Q8_0) as often
 * either way: 86.6% of the 2,552 positions past the budget, 67 right with
 * one only and 67 with the other (6 Dec 2026).
 * Whether here: only when asked (JANAS_QSA_INT16=1). A token alone takes
 * the float stages on all the threads (q_worker), whose bits q_run gives in
 * a block; the sixteen-bit way in blocks gave a position past the budget
 * other numbers inside a block than alone, so the drafts could change the
 * text (review of 15 Dec 2026, D5). Until 16 Dec 2026 it followed the
 * dense attention's choice. qsa_k16: whether the kernels run here at all.
 */
static int qsa_k16(const struct janas_llm_model *m)
{
    return m->kt == JANAS_KVT_I8 && m->vt == JANAS_KVT_I8 && janas_attn_k16();
}

static int qsa_int16_at(const struct janas_llm_model *m, uint32_t pos)
{
    static int v = -2;
    if (v == -2) {
        const char *e = getenv("JANAS_QSA_INT16");
        v = e && *e ? atoi(e) > 0 : -1;
    }
    (void)pos;
    if (!qsa_k16(m))
        return 0;
    return v > 0;
}

/* the end of the run of contiguous positions from i (at most lim long) */
static uint32_t run_end(const struct qsa_query *t, uint32_t i, uint32_t lim)
{
    uint32_t j = i + 1;
    while (j < t->n_pos && j - i < lim && t->pos[j] == t->pos[j - 1] + 1)
        j++;
    return j;
}

/* one token as q_run, on the sixteen-bit kernels: qi and qs its query heads
   at sixteen bits, wb rep rows of JANAS_ATTN_K16_ROWS floats */
static void q_run16(struct qsa_query *t, int16_t *qi, float *qs, float *wb)
{
    const struct janas_llm_model *m = t->m;
    const struct layer *ly = t->ly;
    uint32_t hd = ly->hd, nkv = ly->n_kv, nh = m->n_head, rep = nh / nkv,
             np = t->n_pos;
    float scale = 1.0f / sqrtf((float)hd);
    for (uint32_t h = 0; h < nh; h++)
        janas_attn_q16(t->q + (size_t)h * hd, hd, qi + (size_t)h * hd, &qs[h]);
    for (uint32_t g = 0; g < nkv; g++) {
        size_t row = (size_t)g * m->kv_cap[ly->slot];
        const int8_t *K = t->sq->kcache + m->kv_off[ly->slot] + row * hd;
        const float *ks = t->sq->kscale + m->ks_off[ly->slot] + row;
        for (uint32_t i = 0, j; i < np; i = j) {
            j = run_end(t, i, np);
            uint32_t p0 = t->pos[i];
            for (uint32_t r0 = 0, step; r0 < rep; r0 += step) {
                step = rep - r0 >= 8   ? 8
                       : rep - r0 >= 4 ? 4
                       : rep - r0 >= 2 ? 2
                                       : 1;
                const int16_t *q[8];
                float qv[8], *sc[8];
                for (uint32_t s = 0; s < step; s++) {
                    uint32_t h = g * rep + r0 + s;
                    q[s] = qi + (size_t)h * hd;
                    qv[s] = qs[h];
                    sc[s] = t->sc + (size_t)h * np + i;
                }
                janas_attn_scores16(q, qv, K + (size_t)p0 * hd, ks + p0, j - i,
                                    hd, scale, sc, (int)step);
            }
        }
    }
    for (uint32_t h = 0; h < nh; h++)
        q_softmax(t, h);
    memset(t->out, 0, (size_t)nh * hd * sizeof(float));
    for (uint32_t g = 0; g < nkv; g++) {
        const int8_t *V = t->sq->vcache + m->vv_off[ly->slot] +
                          (size_t)g * m->kv_cap[ly->slot] * hd;
        for (uint32_t i = 0, j; i < np; i = j) {
            j = run_end(t, i, JANAS_ATTN_K16_ROWS);
            uint32_t p0 = t->pos[i], nt = j - i;
            for (uint32_t r0 = 0, step; r0 < rep; r0 += step) {
                step = rep - r0 >= 8   ? 8
                       : rep - r0 >= 4 ? 4
                       : rep - r0 >= 2 ? 2
                                       : 1;
                float *w[8], *po[8];
                for (uint32_t s = 0; s < step; s++) {
                    uint32_t h = g * rep + r0 + s;
                    w[s] = wb + (size_t)s * JANAS_ATTN_K16_ROWS;
                    memcpy(w[s], t->sc + (size_t)h * np + i,
                           nt * sizeof(float));
                    po[s] = t->part + (size_t)s * hd;
                }
                janas_attn_values16(w, V + (size_t)p0 * hd, nt, hd, po,
                                    (int)step);
                for (uint32_t s = 0; s < step; s++) {
                    float *o = t->out + (size_t)(g * rep + r0 + s) * hd;
                    for (uint32_t e = 0; e < hd; e++)
                        o[e] += po[s][e];
                }
            }
        }
    }
}

/* the positions token p attends to past its budget, into pos (the blocks
   chosen by score, then the tail); their count */
static uint32_t q_positions(const struct janas_llm_model *m, uint32_t p,
                            const float *score, float *tmp, uint32_t *pos)
{
    uint32_t r = m->ix_ratio, keep = m->ix_top / r, tail = (p + 1) / r * r,
             blocks = tail / r;
    choose(score, tmp, pos, blocks, keep);
    uint32_t np = keep * r;
    for (uint32_t i = keep; i-- > 0;)
        for (uint32_t k = r; k-- > 0;)
            pos[i * r + k] = pos[i] * r + k;
    for (uint32_t t = tail; t <= p; t++)
        pos[np++] = t;
    return np;
}

/* a prompt's block: its tokens past their budget shared out among the
   threads, each a whole token at a time on scratch of its own */
struct q_block {
    struct janas_llm_model *m;
    const struct layer *ly;
    const float *pool;
    const struct janas_seq *sq;
    uint32_t r0, n, pos0; /* rows r0 .. r0 + n - 1, positions pos0 on */
};

static void q_block_worker(void *arg, int tid, int n_threads)
{
    struct q_block *a = arg;
    struct janas_llm_model *m = a->m;
    if (tid >= m->ix_nscr)
        return;
    struct janas_qsa_scr *s = &m->ix_scr[tid];
    uint32_t r = m->ix_ratio, keep = m->ix_top / r, nh = m->ix_heads,
             d = m->ix_dim, qd = m->n_head * a->ly->hd;
    for (uint32_t i = (uint32_t)tid; i < a->n; i += (uint32_t)n_threads) {
        uint32_t j = a->r0 + i, p = a->pos0 + i, blocks = (p + 1) / r;
        if (blocks <= keep)
            continue; /* every position: the dense attention stands */
        const float *q = m->ix_qs + (size_t)j * nh * d;
        block_scores(m, a->pool, q,
                     m->ix_plain ? m->ix_w + (size_t)j * nh : NULL, 0, blocks,
                     s->score);
        struct qsa_query t = {.m = m,
                              .ly = a->ly,
                              .q = m->q + (size_t)j * qd,
                              .out = m->att + (size_t)j * qd,
                              .pos = s->pos,
                              .sc = s->sc,
                              .part = s->part,
                              .sum = s->sum,
                              .sq = a->sq};
        t.n_pos = q_positions(m, p, s->score, s->tmp, s->pos);
        if (s->qi && qsa_int16_at(m, p))
            q_run16(&t, s->qi, s->qs, s->wb);
        else
            q_run(&t);
    }
}

static void scratch_free(struct janas_llm_model *m)
{
    struct janas_qsa_scr *s = m->ix_scr;
    for (int i = 0; s && i < m->ix_nscr; i++) {
        free(s[i].score);
        free(s[i].tmp);
        free(s[i].pos);
        free(s[i].sc);
        free(s[i].sum);
        free(s[i].part);
        free(s[i].qi);
        free(s[i].qs);
        free(s[i].wb);
    }
    free(s);
    m->ix_scr = NULL;
    m->ix_nscr = -1;
}

/* each thread's scratch for a prompt's blocks, made the first time; 0
   when there is none */
static int q_scratch(struct janas_llm_model *m)
{
    if (m->ix_nscr)
        return m->ix_nscr > 0 ? 0 : -1;
    int nt = janas_pool_size(m->compute);
    size_t nbk = (m->n_ctx + m->ix_ratio - 1) / m->ix_ratio,
           np = (size_t)m->ix_top + m->ix_ratio;
    struct janas_qsa_scr *s = calloc((size_t)nt, sizeof *s);
    m->ix_nscr = -1; /* none, and not asked for again */
    if (!s)
        return -1;
    m->ix_scr = s;
    for (int i = 0; i < nt; i++) {
        s[i].score = malloc(nbk * sizeof(float));
        s[i].tmp = malloc(nbk * sizeof(float));
        s[i].pos = malloc(np * sizeof(uint32_t));
        s[i].sc = malloc(m->n_head * np * sizeof(float));
        s[i].sum = malloc(m->n_head * sizeof(double));
        s[i].part = malloc((size_t)m->n_head * m->head_dim * sizeof(float));
        if (qsa_k16(m)) {
            s[i].qi = malloc((size_t)m->n_head * m->head_dim * sizeof(int16_t));
            s[i].qs = malloc(m->n_head * sizeof(float));
            s[i].wb = malloc((size_t)8 * JANAS_ATTN_K16_ROWS * sizeof(float));
        }
        if (!s[i].score || !s[i].tmp || !s[i].pos || !s[i].sc || !s[i].sum ||
            !s[i].part || (qsa_k16(m) && (!s[i].qi || !s[i].qs || !s[i].wb))) {
            m->ix_nscr = i + 1; /* what there is, for janas_m_qsa_free */
            scratch_free(m);
            return -1;
        }
    }
    m->ix_nscr = nt;
    return 0;
}

void janas_m_qsa_keys(struct janas_llm_model *m, const struct layer *ly,
                      const float *xb, uint32_t n, uint32_t pos0)
{
    if (!m->ix_heads || !ly->ix_q)
        return;
    uint32_t dm = m->d_model, d = m->ix_dim, r = m->ix_ratio;
    janas_m_bf16_product(m, data(m, ly->ix_k), xb, m->ix_kb, d, dm, n, 1.0f);
    uint16_t *raw = m->cur->ix_raw + (size_t)ly->slot * m->n_ctx * d;
    for (uint32_t j = 0; j < n; j++)
        for (uint32_t i = 0; i < d; i++)
            raw[(size_t)(pos0 + j) * d + i] =
                janas_fp32_to_fp16(m->ix_kb[(size_t)j * d + i]);
    for (uint32_t b = pos0 / r; (b + 1) * r <= pos0 + n; b++)
        pool_block(m, m->cur, ly, b);
}

/* the sparse attention of a piece: rows r0 .. r0 + n - 1 of the block,
   positions pos0 on, of sequence sq; its keys and queries made already */
static void qsa_piece(struct janas_llm_model *m, const struct layer *ly,
                      struct janas_seq *sq, uint32_t r0, uint32_t n,
                      uint32_t pos0)
{
    uint32_t d = m->ix_dim, r = m->ix_ratio, nh = m->ix_heads;
    size_t nbk = (m->n_ctx + r - 1) / r;
    uint16_t *raw = sq->ix_raw + (size_t)ly->slot * m->n_ctx * d;
    for (uint32_t i = 0; i < n; i++) {
        uint32_t j = r0 + i;
        for (uint32_t k = 0; k < d; k++)
            raw[(size_t)(pos0 + i) * d + k] =
                janas_fp32_to_fp16(m->ix_kb[(size_t)j * d + k]);
        for (uint32_t h = 0; h < nh && !m->ix_plain; h++) {
            float *q = m->ix_qs + ((size_t)j * nh + h) * d;
            rms_norm(q, q, f32(m, ly->ix_qn), d, m->eps);
            rope_at(m, q, pos0 + i);
        }
    }
    /* the blocks this call completed, or wrote again */
    for (uint32_t b = pos0 / r; (b + 1) * r <= pos0 + n; b++)
        pool_block(m, sq, ly, b);
    const float *pool = sq->ix_pool + (size_t)ly->slot * nbk * d;
    uint32_t keep = m->ix_top / r, qd = m->n_head * ly->hd;
    if (pos0 + n <= (keep + 1) * r - 1)
        return; /* no token past its budget */
    /* a prompt's block: a token a thread at a time (until 5 Dec 2026 each
       token ran on all the threads one after the other, the threads split
       over the heads only: past its budget a block of Qwen4-35B-A3B
       cost 34 ms a token instead of 16) */
    if (n > 1 && q_scratch(m) == 0) {
        struct q_block qb = {.m = m,
                             .ly = ly,
                             .pool = pool,
                             .sq = sq,
                             .r0 = r0,
                             .n = n,
                             .pos0 = pos0};
        janas_pool_run(m->compute, q_block_worker, &qb);
        return;
    }
    for (uint32_t i = 0; i < n; i++) {
        uint32_t j = r0 + i, p = pos0 + i, blocks = (p + 1) / r;
        if (blocks <= keep)
            continue; /* every position: the dense attention stands */
        struct score_job sj = {.m = m,
                               .pool = pool,
                               .q = m->ix_qs + (size_t)j * nh * d,
                               .w = m->ix_plain ? m->ix_w + (size_t)j * nh
                                                : NULL,
                               .n_blocks = blocks};
        janas_pool_run(m->compute, score_worker, &sj);
        struct qsa_query t = {.m = m,
                              .ly = ly,
                              .q = m->q + (size_t)j * qd,
                              .out = m->att + (size_t)j * qd,
                              .pos = m->ix_pos,
                              .sc = m->ix_sc,
                              .sum = m->ix_sum,
                              .sq = sq};
        t.n_pos = q_positions(m, p, m->ix_score, (float *)(void *)m->ix_sel,
                              m->ix_pos);
        /* on all the threads: the scores and the values by pieces of
           positions, the softmax and the pieces' sums by heads (until 5 Dec
           2026 the threads split the heads only, then the rows' numbers,
           every one reading a little of each row of values: a reply of
           Qwen4-35B-A3B at 4,096 tokens took 95 ms a token instead of 66) */
        t.part = m->ix_part;
        for (int st = 0; st < 4; st++) {
            struct q_par qp = {.t = &t, .stage = st};
            janas_pool_run(m->compute, q_worker, &qp);
        }
    }
}

void janas_m_qsa(struct janas_llm_model *m, const struct layer *ly, uint32_t n,
                 uint32_t pos0)
{
    if (!m->ix_heads || !ly->ix_q)
        return;
    uint32_t dm = m->d_model, d = m->ix_dim, nh = m->ix_heads;
    if (m->ix_plain) {
        janas_m_qsa_nc_prep(m, ly, n);
    } else {
        /* the indexer's keys and queries from the layer's input, at bf16,
           for every row of the pass */
        for (size_t i = 0; i < (size_t)n * dm; i++)
            m->ix_xb[i] = janas_m_round_bf16(m->xn[i]);
        janas_m_bf16_product(m, data(m, ly->ix_k), m->ix_xb, m->ix_kb, d, dm, n,
                             1.0f);
        janas_m_bf16_product(m, data(m, ly->ix_q), m->ix_xb, m->ix_qs, nh * d,
                             dm, n, 1.0f);
    }
    /* then each piece on its own sequence's keys (janas_llm_model_forward_
       parts); one on m->cur otherwise */
    if (janas_m_on_cur(m)) {
        qsa_piece(m, ly, m->cur, 0, n, pos0);
        return;
    }
    for (uint32_t i = 0; i < m->n_parts; i++)
        qsa_piece(m, ly, m->parts[i].seq, m->part_row0[i], m->parts[i].n,
                  m->parts[i].pos0);
}
