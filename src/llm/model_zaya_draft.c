/* SPDX-License-Identifier: GPL-3.0-or-later
   Copyright (C) 2026 Maurizio Cammalleri */
/*
 * model_zaya_draft.c - the drafts a ZAYA "Diffusion" model makes by itself
 * (Zyphra's ZAYA1.5-8B-Diffusion), behind the MTP block's calls
 * (janas_llm_mtp_draft and the like): generate.c drafts with them as it
 * does with a block.
 *
 * The pass that checks a chain of drafts - the newest token x at position
 * p, then the drafts - carries a block of rows more, each the mask token,
 * at positions p + 1 .. p + block (model_zaya.c, janas_m_zaya_canvas):
 * they see the text up to x and one another, not the drafts, and nothing
 * of theirs is kept. Row c's final state says what may stand at position p
 * + 1 + c. Once the pass has taken `acc` of its drafts and chosen the
 * token after them, the positions p + 1 .. p + acc + 1 are settled, and
 * rows acc + 1 .. give the next drafts, through the heads of a file of
 * their own (tools/hf2jns_zaya.c):
 *
 *   logits_i = out . h[acc + 1 + i]  +  w2t . w1[token before]
 *
 * the token before the first draft being the one the pass chose, then each
 * draft in turn. A greedy reply takes each one's likeliest token. A sampled
 * one draws each among its JANAS_SAMPLE_MAX_PROP likeliest at the reply's
 * temperature times tau (0.6, the model's draft_temperature_scale), and
 * gives the sampler what it drew among (janas_llm_mtp_proposal), which
 * takes a draft as often as the two distributions agree: the text's law is
 * the model's own, whatever the heads say.
 *
 * The heads are read over a part of the vocabulary: its lowest token ids
 * (32768 unless the caller or JANAS_DRAFT_VOCAB says otherwise, as an MTP
 * block's draft head) and the tokens the conversation has shown
 * (janas_llm_mtp_note_tokens), their rows copied aside. A draft is a
 * proposal: one outside that part is not proposed, and the model's own
 * choice stands. The whole vocabulary cost a pass half as much again as
 * the rows it carries (30 Dec 2026).
 *
 * What is computed is what vLLM's implementation computes (its pull
 * request 73426, read on 30 December 2026: job/docs has the notes), but
 * for its acceptance rule, which weighs a block of drafts together (Sun et
 * al., arXiv 2403.10444) where the sampler here weighs them one by one.
 */
#define _GNU_SOURCE
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "common/aligned.h"
#include "gpu.h"
#include "jmath.h"
#include "matvec.h"
#include "quant.h"
#include "sample.h"
#include "vmath.h"

#include "model_impl.h"

#define ZD_MAX_DRAFTS 15 /* a block of 16 rows at most */

#define ZD_NOTED 4096 /* tokens past the lowest ids, noted from the text */

struct janas_zaya_draft {
    struct janas_jns j;
    int open;
    uint8_t *res;       /* the file's tensors */
    const uint8_t *out; /* Q8_0, n_vocab x d_model */
    const uint8_t *w2t; /* Q8_0, n_vocab x rank */
    const uint16_t *w1; /* half floats, n_vocab x rank */
    uint32_t block, mask, rank;
    uint32_t rows;  /* mask rows a pass carries: block, or JANAS_ZAYA_BLOCK */
    uint32_t n_max; /* drafts a pass gives at most */
    float tau;
    /* the part of the vocabulary drafted over: ids 0 .. n_low - 1, then the
       n_note tokens noted (their rows of out and w2t copied, note_in says
       which are in) */
    uint32_t n_low, n_note;
    int32_t *note_id;
    uint8_t *note_in, *note_out, *note_w2t;
    int want;      /* the next pass that checks drafts carries the mask rows */
    uint32_t rest; /* passes that ask for them and get none (generate.c) */
    int ready;     /* the last pass's mask rows are whole */
    uint32_t at;   /* the position of the token they were anchored on */
    float *hid;    /* their final states: block x d_model */
    struct janas_block_q8k *xq;
    float *base; /* the projection of the rows drafted from: n_max rows */
    float *bias; /* the token before's */
    float *row;  /* its row of w1 */
    int32_t draft[ZD_MAX_DRAFTS];
    float conf[ZD_MAX_DRAFTS];
    uint32_t n_draft, next;
    int32_t prop_id[ZD_MAX_DRAFTS][JANAS_SAMPLE_MAX_PROP];
    float prop_p[ZD_MAX_DRAFTS][JANAS_SAMPLE_MAX_PROP];
    uint32_t prop_n[ZD_MAX_DRAFTS];
    uint64_t rng;
};

int janas_m_zaya_draft_is(const char *path)
{
    struct janas_jns j;
    char err[256];
    if (janas_jns_open(path, &j, err, sizeof(err)) != 0)
        return 0;
    int is = janas_jns_tensor(&j, "zaya.draft_out.weight") != NULL;
    janas_jns_close(&j);
    return is;
}

void janas_m_zaya_draft_free(struct janas_llm_model *m)
{
    struct janas_zaya_draft *d = m->zdr;
    if (!d)
        return;
    if (d->open)
        janas_jns_close(&d->j);
    janas_aligned_free(d->res);
    free(d->hid);
    free(d->note_id);
    free(d->note_in);
    free(d->note_out);
    free(d->note_w2t);
    free(d->xq);
    free(d->base);
    free(d->bias);
    free(d->row);
    free(d);
    m->zdr = NULL;
}

static int fail(char *err, size_t len, const char *path, const char *why)
{
    snprintf(err, len, "%s: %s", path, why);
    return -1;
}

/* a tensor of the file of that type and shape, or NULL */
static const void *need(const struct janas_zaya_draft *d, const char *name,
                        uint32_t type, uint64_t d0, uint64_t d1)
{
    const struct janas_jns_tensor *t = janas_jns_tensor(&d->j, name);
    if (!t || t->type != type || t->dims[0] != d0 || t->dims[1] != d1)
        return NULL;
    return d->res + (t->offset - d->j.h.resident_offset);
}

int janas_m_zaya_draft_load(struct janas_llm_model *m, const char *path,
                            uint32_t draft_vocab, char *err, size_t len)
{
    if (!m->a->zaya)
        return fail(err, len, path, "draft heads of a ZAYA, for another model");
    struct janas_zaya_draft *d = calloc(1, sizeof(*d));
    if (!d)
        return fail(err, len, path, "out of memory");
    m->zdr = d;
    char why[256];
    if (janas_jns_open(path, &d->j, why, sizeof(why)) != 0)
        return fail(err, len, path, why);
    d->open = 1;
    const struct janas_jns_header *h = &d->j.h;
    d->res = janas_aligned_alloc(4096, h->resident_bytes);
    if (!d->res)
        return fail(err, len, path, "out of memory");
    if (janas_jns_pread(&d->j, d->res, (size_t)h->resident_bytes,
                        h->resident_offset) != 0)
        return fail(err, len, path, "cannot be read");
    const float *conf = need(d, "zaya.draft", 0, 3, 1);
    if (!conf || conf[0] < 2 || conf[0] > ZD_MAX_DRAFTS + 1 || conf[1] < 0 ||
        conf[1] >= (float)m->n_vocab || conf[2] < 1)
        return fail(err, len, path, "not the draft heads of a ZAYA");
    d->block = (uint32_t)conf[0];
    d->mask = (uint32_t)conf[1];
    d->rank = (uint32_t)conf[2];
    uint32_t dm = m->d_model, nv = m->n_vocab;
    d->out = need(d, "zaya.draft_out.weight", JANAS_Q8_0, dm, nv);
    d->w2t = need(d, "zaya.markov_w2t.weight", JANAS_Q8_0, d->rank, nv);
    d->w1 = need(d, "zaya.markov_w1.weight", 1, d->rank, nv);
    if (!d->out || !d->w2t || !d->w1 || d->rank % 32 || dm % 32)
        return fail(err, len, path,
                    "draft heads of another width or vocabulary than the "
                    "model's");
    /* as many drafts as a pass of half the block checks: the newest token
       and block / 2 - 1 drafts, the rows after them still inside the block
       whatever it takes. More were tried (every row the block gives, 14):
       the drafts past the seventh hardly ever stand - 133 accepted of 301
       against 132 of 210 over the same reply - and their rows are not free
       (30 Dec 2026) */
    d->n_max = d->block / 2 - 1;
    d->rows = d->block;
    /* JANAS_ZAYA_BLOCK: fewer mask rows than the model was made with (an
       experiment: fewer rows to pay for, fewer drafts after a long run of
       accepted ones) */
    const char *be = getenv("JANAS_ZAYA_BLOCK");
    if (be && atoi(be) >= 2 && (uint32_t)atoi(be) < d->block)
        d->rows = (uint32_t)atoi(be);
    d->tau = 0.6f;
    const char *te = getenv("JANAS_ZAYA_TAU");
    if (te && atof(te) > 0)
        d->tau = (float)atof(te);
    d->n_low = draft_vocab && draft_vocab < nv ? draft_vocab : nv;
    uint32_t cap = d->n_low < nv ? ZD_NOTED : 0, part = d->n_low + cap;
    size_t wide = dm > d->rank ? dm : d->rank;
    d->hid = malloc((size_t)d->block * dm * sizeof(float));
    d->xq = malloc((size_t)d->n_max * JANAS_QKN(wide) * sizeof(*d->xq));
    d->base = malloc((size_t)d->n_max * part * sizeof(float));
    d->bias = malloc((size_t)part * sizeof(float));
    d->row = malloc((size_t)d->rank * sizeof(float));
    d->note_id = malloc((size_t)(cap + 1) * sizeof(int32_t));
    d->note_in = calloc(nv, 1);
    d->note_out = malloc((size_t)(cap + 1) * (dm / 32) * 34);
    d->note_w2t = malloc((size_t)(cap + 1) * (d->rank / 32) * 34);
    /* the generator copies a row of the block's hidden state after each
       draft: none here, a row of zeros */
    if (!m->mtp_hid)
        m->mtp_hid = calloc((size_t)m->blk * dm, sizeof(float));
    if (!d->hid || !d->xq || !d->base || !d->bias || !d->row || !d->note_id ||
        !d->note_in || !d->note_out || !d->note_w2t || !m->mtp_hid)
        return fail(err, len, path, "out of memory");
    return 0;
}

void janas_m_zaya_draft_note(struct janas_llm_model *m, const int32_t *tokens,
                             uint32_t n)
{
    struct janas_zaya_draft *d = m->zdr;
    size_t ob = (size_t)(m->d_model / 32) * 34,
           wb = (size_t)(d->rank / 32) * 34;
    for (uint32_t j = 0; j < n; j++) {
        int32_t t = tokens[j];
        if (t < 0 || (uint32_t)t >= m->n_vocab || (uint32_t)t < d->n_low ||
            d->note_in[t] || d->n_note == ZD_NOTED)
            continue;
        memcpy(d->note_out + d->n_note * ob, d->out + (size_t)t * ob, ob);
        memcpy(d->note_w2t + d->n_note * wb, d->w2t + (size_t)t * wb, wb);
        d->note_id[d->n_note++] = t;
        d->note_in[t] = 1;
    }
}

uint32_t janas_m_zaya_draft_count(const struct janas_llm_model *m)
{
    return m->zdr->n_max;
}

int janas_m_zaya_draft_want(struct janas_llm_model *m, int on)
{
    struct janas_zaya_draft *d = m->zdr;
    if (!d)
        return 0;
    if (on && d->rest) { /* measured not to pay: a plain pass */
        d->rest--;
        on = 0;
    }
    d->want = on;
    return on;
}

void janas_m_zaya_draft_rest(struct janas_llm_model *m, uint32_t passes)
{
    if (m->zdr)
        m->zdr->rest = passes;
}

uint32_t janas_m_zaya_draft_rows(const struct janas_llm_model *m,
                                 uint32_t *mask)
{
    const struct janas_zaya_draft *d = m->zdr;
    if (!d || !d->want)
        return 0;
    *mask = d->mask;
    return d->rows;
}

void janas_m_zaya_draft_none(struct janas_llm_model *m)
{
    if (m->zdr)
        m->zdr->ready = 0;
}

void janas_m_zaya_draft_keep(struct janas_llm_model *m, const float *x,
                             uint32_t pos)
{
    struct janas_zaya_draft *d = m->zdr;
    uint32_t dm = m->d_model;
    const float *w = f32(m, m->out_norm);
    for (uint32_t c = 0; c < d->rows; c++)
        rms_norm(d->hid + (size_t)c * dm, x + (size_t)c * dm, w, dm, m->eps);
    d->at = pos;
    d->ready = 1;
}

uint32_t janas_m_zaya_draft_proposal(const struct janas_llm_model *m,
                                     uint32_t i, const int32_t **ids,
                                     const float **probs)
{
    const struct janas_zaya_draft *d = m->zdr;
    if (i >= d->n_draft || !d->prop_n[i])
        return 0;
    *ids = d->prop_id[i];
    *probs = d->prop_p[i];
    return d->prop_n[i];
}

/* The tokens drafted over, and the token at place i of them. */
static uint32_t part_n(const struct janas_zaya_draft *d)
{
    return d->n_low + d->n_note;
}

static int32_t token_at(const struct janas_zaya_draft *d, uint32_t i)
{
    return i < d->n_low ? (int32_t)i : d->note_id[i - d->n_low];
}

/* y = W x for n rows of x (cols floats each), W the rows of a Q8_0 matrix
   of the tokens drafted over - its lowest ids in place (low), the noted
   ones copied (noted): n rows of part_n floats, stride floats apart */
static void product(struct janas_llm_model *m, const uint8_t *low,
                    const uint8_t *noted, const float *x, uint32_t cols,
                    uint32_t n, float *y, size_t stride)
{
    struct janas_zaya_draft *d = m->zdr;
    size_t nb = JANAS_QKN(cols);
    for (uint32_t j = 0; j < n; j++)
        janas_q8k_quantize(x + (size_t)j * cols, d->xq + j * nb, cols);
    struct janas_matvec_task t[2] = {{.type = JANAS_Q8_0,
                                      .w = low,
                                      .x = d->xq,
                                      .y = y,
                                      .rows = d->n_low,
                                      .cols = cols,
                                      .n_vec = n,
                                      .y_stride = stride},
                                     {.type = JANAS_Q8_0,
                                      .w = noted,
                                      .x = d->xq,
                                      .y = y + d->n_low,
                                      .rows = d->n_note,
                                      .cols = cols,
                                      .n_vec = n,
                                      .y_stride = stride}};
    janas_gpu_matvec_group(NULL, m->compute, t, d->n_note ? 2 : 1);
}

/* a number in [0, 1) from the drafts' own sequence */
static double draw(struct janas_zaya_draft *d)
{
    d->rng ^= d->rng << 13;
    d->rng ^= d->rng >> 7;
    d->rng ^= d->rng << 17;
    return (double)(d->rng >> 11) * (1.0 / 9007199254740992.0);
}

/* The place of the likeliest of l's n logits and its share of their
   softmax. */
static uint32_t likeliest(const float *l, uint32_t n, float *conf)
{
    uint32_t best = 0;
    for (uint32_t v = 1; v < n; v++)
        if (l[v] > l[best])
            best = v;
    double sum = 0;
    for (uint32_t v = 0; v < n; v++)
        sum += janas_exp_det(l[v] - l[best]);
    *conf = (float)(1.0 / sum);
    return best;
}

/* The places of the JANAS_SAMPLE_MAX_PROP likeliest of l's n logits into
   at, the likeliest first; how many. */
static uint32_t top_of(const float *l, uint32_t n, uint32_t *at)
{
    uint32_t k = 0;
    float low = 0; /* the least of those kept, once full */
    for (uint32_t v = 0; v < n; v++) {
        if (k == JANAS_SAMPLE_MAX_PROP && l[v] <= low)
            continue;
        uint32_t i = k < JANAS_SAMPLE_MAX_PROP ? k++ : k - 1;
        for (; i > 0 && l[at[i - 1]] < l[v]; i--)
            at[i] = at[i - 1];
        at[i] = v;
        low = l[at[k - 1]];
    }
    return k;
}

/* Draft i drawn among its likeliest tokens at the drafts' temperature;
   what it was drawn among kept for the sampler. */
static int32_t drawn(struct janas_zaya_draft *d, const float *l, uint32_t n,
                     uint32_t i, float temp, float *conf)
{
    uint32_t at[JANAS_SAMPLE_MAX_PROP];
    float *p = d->prop_p[i];
    uint32_t k = top_of(l, n, at);
    double sum = 0;
    for (uint32_t c = 0; c < k; c++) {
        p[c] = janas_exp_det((l[at[c]] - l[at[0]]) / temp);
        sum += p[c];
    }
    double u = draw(d) * sum, upto = 0;
    uint32_t pick = k - 1;
    for (uint32_t c = 0; c < k; c++) {
        upto += p[c];
        if (u < upto) {
            pick = c;
            break;
        }
    }
    for (uint32_t c = 0; c < k; c++) {
        p[c] = (float)(p[c] / sum);
        d->prop_id[i][c] = token_at(d, at[c]);
    }
    d->prop_n[i] = k;
    *conf = p[pick];
    return d->prop_id[i][pick];
}

/* The drafts after the tokens the last pass settled (n of them from
   position pos0 + 1, the last the one it chose): into d->draft. */
static void make(struct janas_llm_model *m, const int32_t *tokens, uint32_t n,
                 uint32_t pos0)
{
    struct janas_zaya_draft *d = m->zdr;
    uint32_t dm = m->d_model, first = n; /* the first row drafted from */
    uint32_t k = d->n_max;
    if (first + k > d->rows)
        k = first < d->rows ? d->rows - first : 0;
    /* a draft's position within the context */
    while (k && (uint64_t)pos0 + n + k >= m->n_ctx)
        k--;
    if (!k)
        return;
    int sampled = m->draft_temp > 0.0f && m->draft_seed != 0;
    if (sampled)
        d->rng = m->draft_seed;
    uint32_t np = part_n(d);
    product(m, d->out, d->note_out, d->hid + (size_t)first * dm, dm, k, d->base,
            np);
    int32_t prev = tokens[n - 1];
    for (uint32_t i = 0; i < k; i++) {
        for (uint32_t r = 0; r < d->rank; r++)
            d->row[r] = janas_fp16_to_fp32(d->w1[(size_t)prev * d->rank + r]);
        product(m, d->w2t, d->note_w2t, d->row, d->rank, 1, d->bias, np);
        float *l = d->base + (size_t)i * np;
        for (uint32_t v = 0; v < np; v++)
            l[v] += d->bias[v];
        d->prop_n[i] = 0;
        prev = sampled ? drawn(d, l, np, i, d->tau * m->draft_temp, &d->conf[i])
                       : token_at(d, likeliest(l, np, &d->conf[i]));
        d->draft[i] = prev;
    }
    d->n_draft = k;
}

int janas_m_zaya_draft(struct janas_llm_model *m, const int32_t *tokens,
                       const float *hidden, uint32_t n, uint32_t pos0,
                       int32_t *token, float *conf)
{
    struct janas_zaya_draft *d = m->zdr;
    /* a chained draft: the next of those already made */
    if (hidden != m->hid) {
        if (n != 1 || d->next == 0 || d->next >= d->n_draft ||
            tokens[0] != d->draft[d->next - 1])
            return -1;
        *token = d->draft[d->next];
        *conf = d->conf[d->next++];
        return 0;
    }
    d->n_draft = d->next = 0;
    /* no mask rows in the pass just made (a pass timed without them, the
       context's end), or not that pass's: no draft, said as one that no
       chance is given to */
    *token = 0;
    *conf = -1.0f;
    if (!d->ready || d->at != pos0 || n < 1 || tokens[n - 1] < 0 ||
        (uint32_t)tokens[n - 1] >= m->n_vocab)
        return 0;
    double t0 = now();
    make(m, tokens, n, pos0);
    m->phase[JANAS_PH_OUTPUT] += now() - t0;
    if (!d->n_draft)
        return 0;
    *token = d->draft[0];
    *conf = d->conf[0];
    d->next = 1;
    return 0;
}
