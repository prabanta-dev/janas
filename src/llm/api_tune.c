/* SPDX-License-Identifier: GPL-3.0-or-later
   Copyright (C) 2026 Maurizio Cammalleri */
/*
 * api_tune.c - the calibration of the public API (include/janas/llm.h,
 * janas_llm_calibrate): the model's tuner run to its choices on a text of
 * its own (model_calibrate.c).
 */
#include <stdlib.h>
#include <string.h>

#include "llm/chat.h"
#include "llm/generate.h"
#include "llm/model.h"
#include "llm/tokenizer.h"

/* What the passes read: prose, code and a list, so that a mixture's
   router sends them to experts of each kind; read again and again up to
   the length a round needs. The words themselves do not matter. */
static const char TEXT[] =
    "The old harbour wakes before the town does. Fishing boats come in "
    "under a sky still grey, their nets heavy, and the gulls follow them "
    "as far as the breakwater. By seven the market stalls are up: "
    "sardines and anchovies in silver heaps, a few bream, an octopus that "
    "the children poke at until the seller shoos them off. Prices are "
    "called out, argued over, settled with a handshake.\n\n"
    "```c\n"
    "/* the sum of the squares of an array, in double precision */\n"
    "double sum_squares(const float *x, size_t n)\n"
    "{\n"
    "    double s = 0;\n"
    "    for (size_t i = 0; i < n; i++)\n"
    "        s += (double)x[i] * x[i];\n"
    "    return s;\n"
    "}\n"
    "```\n\n"
    "Things to check before a long walk in the hills:\n"
    "1. Water, at least a litre and a half each.\n"
    "2. A map, and a compass you know how to use.\n"
    "3. Something warm, even in summer: the wind on the ridge is cold.\n"
    "4. The forecast, the evening before and again in the morning.\n"
    "5. Tell someone where you are going and when you expect to be back.\n\n"
    "In 1854 a physician in London traced an outbreak of cholera to a "
    "single public pump. He marked each death on a map of the streets, "
    "and the marks gathered around the pump like iron filings around a "
    "magnet. The handle was removed, and the outbreak, already waning, "
    "came to an end. The map is still shown to students as an example of "
    "how to reason from data: count, place, compare, and only then "
    "explain.\n\n"
    "Q: What is the derivative of x^3 + 2x?\n"
    "A: 3x^2 + 2. Each power comes down as a factor and loses one from "
    "its exponent; a constant times x leaves the constant.\n\n";

/* the calibration's text as tokens, at least n */
static int32_t *text_tokens(const janas_llm *llm, uint32_t n, uint32_t *got)
{
    long one =
        janas_tokenizer_encode(llm->tok, TEXT, sizeof TEXT - 1, 0, NULL, 0);
    if (one <= 0)
        return NULL;
    uint32_t reps = (uint32_t)((n + (uint32_t)one - 1) / (uint32_t)one);
    int32_t *t = malloc((size_t)reps * (size_t)one * sizeof(*t));
    if (!t)
        return NULL;
    for (uint32_t r = 0; r < reps; r++)
        janas_tokenizer_encode(llm->tok, TEXT, sizeof TEXT - 1, 0,
                               t + (size_t)r * one, (size_t)one);
    *got = reps * (uint32_t)one;
    return t;
}

struct relay {
    janas_llm_calibrate_fn fn;
    void *user;
    double base, scale; /* the share of the whole this model's tries are */
    int last;           /* the last model calibrated: its end is the end */
};

static int relay(void *user, const struct janas_calibrate_report *r)
{
    struct relay *x = user;
    struct janas_llm_calibration c = {.size = sizeof c,
                                      .stage = r->stage,
                                      .kind = r->kind,
                                      .threads = r->threads,
                                      .fraction =
                                          x->base + x->scale * r->fraction,
                                      .seconds = r->seconds};
    memcpy(c.devices, r->devices, sizeof c.devices);
    if (c.stage == JANAS_LLM_CAL_DONE && !x->last)
        return 0; /* the drafting model's tries still to come */
    return x->fn(x->user, &c) != 0;
}

int32_t janas_llm_calibrate(janas_llm *llm, janas_llm_calibrate_fn fn,
                            void *user)
{
    if (!llm || !llm->m)
        return janas_api_fail(JANAS_LLM_EINVAL, "no model");
    /* the model's own sequence: free, or held by a chat with nothing in
       it yet (a server's, made at its start) */
    if (llm->chat && janas_llm_session_computed(llm->chat->s) > 0)
        return janas_api_fail(JANAS_LLM_EBUSY,
                              "the model has a conversation: calibrate "
                              "before it, after janas_llm_chat_reset, or "
                              "after it is destroyed");
    uint32_t n = 0;
    int32_t *t = text_tokens(llm, 2048 + 256, &n);
    if (!t)
        return janas_api_fail(JANAS_LLM_ENOMEM, "out of memory");
    /* the drafting model (a second model) after the model: its own
       choices, its passes being the drafts and the prompts it reads too;
       its tries take less, a small model's */
    struct relay x = {fn, user, 0, llm->draft ? 0.85 : 1, !llm->draft};
    int rc = janas_llm_model_calibrate(llm->m, t, n, fn ? relay : NULL, &x);
    if (rc == 0 && llm->draft) {
        x = (struct relay){fn, user, 0.85, 0.15, 1};
        rc = janas_llm_model_calibrate(llm->draft, t, n, fn ? relay : NULL, &x);
    }
    free(t);
    if (rc < 0)
        return janas_api_fail(JANAS_LLM_EFAIL,
                              "the calibration could not run its passes "
                              "(a context of at least 256 tokens is needed)");
    return JANAS_LLM_OK;
}

int32_t janas_llm_tuned(const janas_llm *llm)
{
    if (!llm || !llm->m)
        return janas_api_fail(JANAS_LLM_EINVAL, "no model");
    int a = janas_llm_model_tuned(llm->m),
        b = llm->draft ? janas_llm_model_tuned(llm->draft) : 2;
    return a < b ? a : b;
}

int32_t janas_llm_retune(janas_llm *llm)
{
    if (!llm || !llm->m)
        return janas_api_fail(JANAS_LLM_EINVAL, "no model");
    janas_llm_model_retune(llm->m);
    if (llm->draft)
        janas_llm_model_retune(llm->draft);
    janas_api_apply_mode(llm); /* the tuner made anew allows the GPU */
    return JANAS_LLM_OK;
}

int32_t janas_llm_calibrate_long(const janas_llm *llm)
{
    if (!llm || !llm->m)
        return janas_api_fail(JANAS_LLM_EINVAL, "no model");
    return janas_llm_model_calibrate_long(llm->m) ||
           (llm->draft && janas_llm_model_calibrate_long(llm->draft));
}

int32_t janas_llm_hardware(const janas_llm *llm, char *buf, int32_t cap,
                           int32_t *len)
{
    if (!llm || !llm->m)
        return janas_api_fail(JANAS_LLM_EINVAL, "no model");
    char t[1200];
    janas_llm_model_hardware(llm->m, t, sizeof t);
    return janas_api_copy_out(t, strlen(t), buf, cap, len);
}

int32_t janas_llm_hardware_check(const janas_llm *llm, char *buf, int32_t cap,
                                 int32_t *len)
{
    if (!llm || !llm->m)
        return janas_api_fail(JANAS_LLM_EINVAL, "no model");
    char t[1600];
    int r = janas_llm_model_hardware_check(llm->m, t, sizeof t);
    int32_t rc = janas_api_copy_out(t, strlen(t), buf, cap, len);
    return rc < 0 ? rc : r;
}

int32_t janas_llm_hardware_accept(const janas_llm *llm)
{
    if (!llm || !llm->m)
        return janas_api_fail(JANAS_LLM_EINVAL, "no model");
    if (janas_llm_model_hardware_accept(llm->m) != 0)
        return janas_api_fail(JANAS_LLM_EFAIL,
                              "cannot write ~/.cache/janas/hardware.txt");
    return JANAS_LLM_OK;
}

int32_t janas_llm_eco_cost(const janas_llm *llm, double *prompt, double *reply)
{
    if (!llm || !llm->m)
        return janas_api_fail(JANAS_LLM_EINVAL, "no model");
    double p = janas_llm_model_without_gpu(llm->m, 2),
           r = janas_llm_model_without_gpu(llm->m, 0);
    if (prompt)
        *prompt = p > 0 ? p - 1 : -1;
    if (reply)
        *reply = r > 0 ? r - 1 : -1;
    return JANAS_LLM_OK;
}
