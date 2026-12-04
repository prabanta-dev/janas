/* SPDX-License-Identifier: GPL-3.0-or-later
   Copyright (C) 2026 Maurizio Cammalleri */
/*
 * calibrate.c - a Model's calibration (janas_llm_calibrate) and its
 * hardware's record: calibrate(), hardware() and acceptHardware() run on
 * the engine's thread as jobs; where a calibration stands is kept under the
 * model's lock for status(), which reads it without waiting.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "node/node_impl.h"

static const char *const KINDS[4] = {"replies", "drafts", "prompts",
                                     "short turns"};

struct cal_job {
    int retune;
    int32_t tuned;
    char tuning[512];
    char hw[1600];
    int32_t changed;
};

/* the engine's thread: where it stands, for status() */
static int32_t cal_report(void *user, const struct janas_llm_calibration *w)
{
    struct janas_node_model *m = user;
    pthread_mutex_lock(&m->mu);
    m->cal = *w;
    int stop = m->closing;
    pthread_mutex_unlock(&m->mu);
    return stop; /* a close asked for: what was measured is kept */
}

static void cal_run(struct janas_node_job *j)
{
    struct janas_node_model *m = j->m;
    struct cal_job *cj = j->data;
    pthread_mutex_lock(&m->mu);
    m->cal_running = 1;
    memset(&m->cal, 0, sizeof m->cal);
    m->cal.kind = -1;
    pthread_mutex_unlock(&m->mu);
    if (cj->retune)
        janas_llm_retune(m->llm);
    j->rc = janas_llm_calibrate(m->llm, cal_report, m);
    if (j->rc != JANAS_LLM_OK)
        snprintf(j->error, sizeof j->error, "%s", janas_llm_last_error());
    cj->tuned = janas_llm_tuned(m->llm);
    if (cj->tuned == 2)
        janas_llm_hardware_accept(m->llm);
    int32_t n;
    janas_llm_tuning(m->llm, cj->tuning, sizeof cj->tuning, &n);
    pthread_mutex_lock(&m->mu);
    m->cal_running = 0;
    m->cal_tuned = cj->tuned;
    pthread_mutex_unlock(&m->mu);
}

static napi_value cal_value(napi_env env, struct janas_node_job *j)
{
    struct cal_job *cj = j->data;
    napi_value o;
    if (napi_create_object(env, &o) != napi_ok)
        return NULL;
    janas_node_put(env, o, "tuned", janas_node_number(env, cj->tuned));
    janas_node_put(env, o, "tuning",
                   janas_node_string(env, cj->tuning, strlen(cj->tuning)));
    return o;
}

static void hw_run(struct janas_node_job *j)
{
    struct cal_job *cj = j->data;
    int32_t n;
    j->rc = janas_llm_hardware(j->m->llm, cj->tuning, sizeof cj->tuning, &n);
    if (j->rc == JANAS_LLM_OK) {
        cj->changed =
            janas_llm_hardware_check(j->m->llm, cj->hw, sizeof cj->hw, &n);
        j->rc = cj->changed < 0 ? cj->changed : JANAS_LLM_OK;
    }
    if (j->rc != JANAS_LLM_OK)
        snprintf(j->error, sizeof j->error, "%s", janas_llm_last_error());
}

static napi_value hw_value(napi_env env, struct janas_node_job *j)
{
    struct cal_job *cj = j->data;
    napi_value o;
    if (napi_create_object(env, &o) != napi_ok)
        return NULL;
    janas_node_put(env, o, "text",
                   janas_node_string(env, cj->tuning, strlen(cj->tuning)));
    janas_node_put(env, o, "changed",
                   janas_node_string(env,
                                     cj->changed == 0   ? "no"
                                     : cj->changed == 1 ? "yes"
                                                        : "unknown",
                                     JANAS_NAPI_AUTO_LENGTH));
    janas_node_put(env, o, "changes",
                   janas_node_string(env, cj->hw, strlen(cj->hw)));
    return o;
}

static void accept_run(struct janas_node_job *j)
{
    j->rc = janas_llm_hardware_accept(j->m->llm);
    if (j->rc != JANAS_LLM_OK)
        snprintf(j->error, sizeof j->error, "%s", janas_llm_last_error());
}

/* a job of the model, its promise */
static napi_value post(napi_env env, struct janas_node_model *m,
                       void (*run)(struct janas_node_job *j),
                       napi_value (*value)(napi_env, struct janas_node_job *),
                       int retune)
{
    if (m->closing || !m->llm)
        return janas_node_throw(env, JANAS_NODE_ECLOSED,
                                "janas: the model is closed");
    struct janas_node_job *j = janas_node_job(m, run);
    struct cal_job *cj = j ? calloc(1, sizeof *cj) : NULL;
    napi_value p = cj ? janas_node_promise(env, &j->deferred) : NULL;
    if (!p) {
        free(cj);
        free(j);
        return janas_node_throw(env, JANAS_LLM_ENOMEM, "janas: out of memory");
    }
    cj->retune = retune;
    j->data = cj;
    j->value = value;
    janas_node_post(env, j);
    return p;
}

napi_value janas_node_model_calibrate(napi_env env, napi_callback_info info)
{
    size_t argc = 1;
    napi_value argv[1] = {NULL};
    struct janas_node_model *m = janas_node_self(
        env, info, &janas_node_model_tag, &argc, argv, "Model.calibrate");
    if (!m)
        return NULL;
    static const char *const known[] = {"retune", NULL};
    int retune = 0;
    if (argc &&
        (janas_node_options(env, argv[0], "calibrate", known) < 0 ||
         janas_node_opt_bool(env, argv[0], "calibrate", "retune", &retune) < 0))
        return NULL;
    return post(env, m, cal_run, cal_value, retune);
}

napi_value janas_node_model_hardware(napi_env env, napi_callback_info info)
{
    struct janas_node_model *m = janas_node_self(
        env, info, &janas_node_model_tag, NULL, NULL, "Model.hardware");
    return m ? post(env, m, hw_run, hw_value, 0) : NULL;
}

napi_value janas_node_model_accept_hardware(napi_env env,
                                            napi_callback_info info)
{
    struct janas_node_model *m = janas_node_self(
        env, info, &janas_node_model_tag, NULL, NULL, "Model.acceptHardware");
    return m ? post(env, m, accept_run, NULL, 0) : NULL;
}

napi_value janas_node_calibration(napi_env env, struct janas_node_model *m)
{
    napi_value o;
    if (napi_create_object(env, &o) != napi_ok)
        return NULL;
    pthread_mutex_lock(&m->mu);
    struct janas_llm_calibration c = m->cal;
    int running = m->cal_running;
    int32_t tuned = m->cal_tuned, lng = m->cal_long;
    pthread_mutex_unlock(&m->mu);
    janas_node_put(env, o, "tuned", janas_node_number(env, tuned));
    janas_node_put(env, o, "long", janas_node_bool(env, lng > 0));
    janas_node_put(env, o, "running", janas_node_bool(env, running));
    janas_node_put(env, o, "fraction",
                   janas_node_number(env, running      ? c.fraction
                                          : tuned == 2 ? 1
                                                       : 0));
    janas_node_put(env, o, "seconds", janas_node_number(env, c.seconds));
    janas_node_put(
        env, o, "loading",
        janas_node_bool(env, running && c.stage == JANAS_LLM_CAL_LOADING));
    const char *kind =
        running && c.kind >= 0 && c.kind < 4 ? KINDS[c.kind] : "";
    janas_node_put(env, o, "kind",
                   janas_node_string(env, kind, JANAS_NAPI_AUTO_LENGTH));
    janas_node_put(env, o, "devices",
                   janas_node_string(env, running ? c.devices : "",
                                     JANAS_NAPI_AUTO_LENGTH));
    janas_node_put(env, o, "threads",
                   janas_node_number(env, running ? c.threads : 0));
    return o;
}
