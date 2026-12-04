/* SPDX-License-Identifier: GPL-3.0-or-later
   Copyright (C) 2026 Maurizio Cammalleri */
/*
 * model_calibrate.c - the tuner's tries run on passes of their own, before
 * the model is used, until every kind of pass has its choice (model.h,
 * janas_llm_model_calibrate).
 *
 * Left to the passes of use, the tries went on for a session or more - a
 * chat's prompts are few and short, its replies run at one depth - and
 * every try was a pass slower than it had to be. Here a round is a prompt
 * of CAL_PROMPT tokens in the model's prefill blocks (the blocks' tries,
 * each between two passes of a reference: tuner.c), then at its end
 * single tokens, drafts' passes and a short turn's, always at the same
 * depth, so that their tries compare like with like. The rounds go on
 * until each kind of pass has chosen, at most CAL_ROUNDS.
 */
#define _GNU_SOURCE
#include "model.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

#include "common/sysinfo.h"
#include "model_impl.h"
#include "tuner.h"

#define CAL_PROMPT 2048 /* tokens of a round's prompt, at most */
#define CAL_ROUNDS 64   /* rounds at most: a choice that never comes */
#define CAL_ONES 8      /* single tokens a round */
#define CAL_DRAFTS 3    /* passes of CAL_DRAFT tokens a round */
#define CAL_DRAFT 8
#define CAL_TURNS 2 /* passes of CAL_TURN tokens a round */
#define CAL_TURN 32

/* the share of the tries made: each kind of pass alike */
static double progress(const struct janas_llm_model *m)
{
    double f = 0;
    for (int k = 0; k < JANAS_TUNE_CLASSES; k++)
        f += janas_tuner_progress(&m->tuner, k);
    return f / JANAS_TUNE_CLASSES;
}

static int all_chosen(const struct janas_llm_model *m)
{
    for (int k = 0; k < JANAS_TUNE_CLASSES; k++)
        if (!janas_tuner_chosen(&m->tuner, k))
            return 0;
    return 1;
}

/* tells the caller; nonzero: stop */
static int report(struct janas_llm_model *m, janas_calibrate_fn fn, void *user,
                  int stage, int kind, int cand, double t0)
{
    if (!fn)
        return 0;
    struct janas_calibrate_report r = {.stage = stage,
                                       .kind = kind,
                                       .fraction = progress(m),
                                       .seconds = now() - t0};
    if (cand >= 0 && cand < m->tuner.n_cand) {
        const struct janas_tune_cand *c = &m->tuner.cand[cand];
        r.threads = c->threads;
        snprintf(r.devices, sizeof r.devices, "%s",
                 c->alone           ? "CPU alone"
                 : c->gpu && c->npu ? "CPU + GPU + NPU"
                 : c->gpu           ? "CPU + GPU"
                 : c->npu           ? "CPU + NPU"
                                    : "CPU");
    }
    if (stage == JANAS_CAL_DONE)
        r.fraction = 1;
    return fn(user, &r);
}

/* one pass of n tokens at pos, told after; -1 failed, 1 stopped */
static int pass(struct janas_llm_model *m, const int32_t *text, uint32_t n,
                uint32_t pos, float *logits, janas_calibrate_fn fn, void *user,
                double t0)
{
    if (janas_llm_model_forward(m, text + pos, n, pos, logits, 0) != 0)
        return -1;
    /* the candidate that ran: the tuner's last pick for the class */
    int kind = janas_tune_class(n);
    return report(m, fn, user, JANAS_CAL_TRYING, kind, m->cal_last_cand, t0)
               ? 1
               : 0;
}

int janas_llm_model_calibrate(struct janas_llm_model *m, const int32_t *text,
                              uint32_t n_text, janas_calibrate_fn fn,
                              void *user)
{
    double t0 = now();
    if (m->tuner.fixed)
        return report(m, fn, user, JANAS_CAL_DONE, -1, -1, t0), 0;
    /* the expert cache filling in the background: passes then say nothing
       of the machine (janas_llm_model_settling), so wait for it */
    while (janas_llm_model_settling(m)) {
        if (report(m, fn, user, JANAS_CAL_LOADING, -1, -1, t0))
            return 1;
        usleep(200 * 1000);
    }
    uint32_t block = janas_llm_prefill_block(&m->j, 0),
             most = janas_llm_model_max_block(m),
             ctx = janas_llm_model_n_ctx(m);
    if (block > most)
        block = most;
    if (block < JANAS_TUNE_BLOCK)
        block = JANAS_TUNE_BLOCK;
    /* the prompt: whole blocks, room after it for the small passes */
    uint32_t tail = CAL_ONES + CAL_DRAFTS * CAL_DRAFT + CAL_TURNS * CAL_TURN;
    uint32_t len = CAL_PROMPT < n_text ? CAL_PROMPT : n_text;
    if (len + tail > ctx)
        len = ctx > tail ? ctx - tail : 0;
    /* a small context: smaller blocks, four at least a round, rather than
       none (the choices then made on blocks shorter than a prompt's, which
       a context of 2,048 tokens and more avoids) */
    while (block > JANAS_TUNE_BLOCK && len < 4 * block)
        block /= 2;
    len -= len % block;
    if (len < 2 * block || n_text < len + tail)
        return -1; /* no room for the blocks' tries */
    float *logits = malloc((size_t)janas_llm_model_n_vocab(m) * sizeof(float));
    if (!logits)
        return -1;
    int rc = 0;
    m->calibrating = 1;
    for (int round = 0; round < CAL_ROUNDS && !all_chosen(m) && !rc; round++) {
        /* each pass asks whether every choice is made: the last one can
           come in the middle of a round */
        uint32_t pos = 0;
        for (; pos < len && !rc && !all_chosen(m); pos += block)
            rc = pass(m, text, block, pos, logits, fn, user, t0);
        for (int i = 0; i < CAL_ONES && !rc && !all_chosen(m); i++, pos++)
            rc = pass(m, text, 1, pos, logits, fn, user, t0);
        for (int i = 0; i < CAL_DRAFTS && !rc && !all_chosen(m);
             i++, pos += CAL_DRAFT)
            rc = pass(m, text, CAL_DRAFT, pos, logits, fn, user, t0);
        for (int i = 0; i < CAL_TURNS && !rc && !all_chosen(m);
             i++, pos += CAL_TURN)
            rc = pass(m, text, CAL_TURN, pos, logits, fn, user, t0);
    }
    m->calibrating = 0;
    free(logits);
    /* the choices kept for the next start, also those of a calibration
       stopped half way: the next one goes on from them */
    janas_m_save_state(m, 1);
    if (rc == 0)
        report(m, fn, user, JANAS_CAL_DONE, -1, -1, t0);
    return rc;
}

int janas_llm_model_tuned(const struct janas_llm_model *m)
{
    int chosen = 0, tried = 0;
    for (int k = 0; k < JANAS_TUNE_CLASSES; k++) {
        chosen += janas_tuner_chosen(&m->tuner, k);
        for (int i = 0; i < m->tuner.n_cand; i++)
            tried |= m->tuner.cls[k].tried[i] > 0;
    }
    return chosen == JANAS_TUNE_CLASSES ? 2 : tried ? 1 : 0;
}

void janas_llm_model_retune(struct janas_llm_model *m)
{
    m->tune_forget = 1;
    janas_m_init_tuner(m);
    m->tune_forget = 0;
    /* nothing tried: the saved lines of this model go */
    if (m->tune_key[0])
        janas_tuner_save(&m->tuner, m->tune_key);
}

double janas_llm_model_without_gpu(const struct janas_llm_model *m, int kind)
{
    return kind >= 0 && kind < JANAS_TUNE_CLASSES
               ? janas_tuner_without_gpu(&m->tuner, kind)
               : 0;
}

int janas_llm_jns_calibrate_long(const struct janas_jns_header *h)
{
    /* the calibration's passes cost as the weights a token reads: about
       12 n_layer d_model^2 of a dense model, the share a token reads of a
       mixture's. On the development laptop a minute each billion of them,
       a minute or two either way: Qwen3-4B (2.8 billion) 188 s, Qwen3.5-9B
       (6.4) 367 s, Gemma 4 12B (8.5) 526 s, Ternary-Bonsai-2.5-27B (20)
       1,417 s (4 Dec 2026) - so some tens of minutes from 12 billion; and
       a model the memory does not hold reads its experts from the disk */
    double d = (double)h->d_model, all = 12.0 * h->n_layer * d * d;
    double share = 1;
    if (h->n_expert > 0 && h->file_bytes > 0)
        share = ((double)h->resident_bytes +
                 (double)h->experts_bytes * h->n_expert_used / h->n_expert) /
                (double)h->file_bytes;
    return all * share > 12e9 || h->file_bytes > janas_mem_total() / 10 * 8;
}

int janas_llm_model_calibrate_long(const struct janas_llm_model *m)
{
    return janas_llm_jns_calibrate_long(&m->j.h);
}
