/* SPDX-License-Identifier: GPL-3.0-or-later
   Copyright (C) 2026 Maurizio Cammalleri */
/*
 * models.c - GET /models and GET /models/{model}: the one model this server
 * runs, under the name its clients use for it; DELETE /models/{model}, which
 * a server that runs its model from a file does not do.
 */
#include "server.h"

#include <math.h>
#include <microhttpd.h>
#include <string.h>
#include <yyjson.h>

/* The embedding model, when there is one. */
static yyjson_mut_val *embed_obj(struct srv_req *r, yyjson_mut_doc *d)
{
    yyjson_mut_val *o = yyjson_mut_obj(d);
    yyjson_mut_obj_add_str(d, o, "id", r->srv->cfg.embed_id);
    yyjson_mut_obj_add_str(d, o, "object", "model");
    yyjson_mut_obj_add_int(d, o, "created", srv_engine_created(r->srv->engine));
    yyjson_mut_obj_add_str(d, o, "owned_by", "janas");
    yyjson_mut_obj_add_int(d, o, "embedding_dimensions",
                           srv_engine_embed_dim(r->srv->engine));
    return o;
}

/* The speech model, when there is one. */
static yyjson_mut_val *speech_obj(struct srv_req *r, yyjson_mut_doc *d)
{
    yyjson_mut_val *o = yyjson_mut_obj(d);
    yyjson_mut_obj_add_str(d, o, "id", r->srv->cfg.speech_id);
    yyjson_mut_obj_add_str(d, o, "object", "model");
    yyjson_mut_obj_add_int(d, o, "created", srv_engine_created(r->srv->engine));
    yyjson_mut_obj_add_str(d, o, "owned_by", "janas");
    return o;
}

/* a float parameter as the decimal it was written as (0.7, not
   0.699999988) */
static double dec(float x)
{
    return round((double)x * 1e6) / 1e6;
}

static yyjson_mut_val *model_obj(struct srv_req *r, yyjson_mut_doc *d)
{
    yyjson_mut_val *o = yyjson_mut_obj(d);
    yyjson_mut_obj_add_str(d, o, "id", r->srv->cfg.model_id);
    yyjson_mut_obj_add_str(d, o, "object", "model");
    yyjson_mut_obj_add_int(d, o, "created", srv_engine_created(r->srv->engine));
    yyjson_mut_obj_add_str(d, o, "owned_by", "janas");
    /* not in OpenAI's schema, which allows more: what the model is and how
       it runs on this machine */
    yyjson_mut_obj_add_str(d, o, "description",
                           srv_engine_describe(r->srv->engine));
    /* what Janas cannot do of what the model can (janas_llm_limits), one
       line each: for a program to show, and its user to report */
    char lim[2048];
    int32_t ln = 0;
    yyjson_mut_val *la = yyjson_mut_obj_add_arr(d, o, "limits");
    if (janas_llm_limits(srv_engine_llm(r->srv->engine), lim, sizeof lim,
                         &ln) == JANAS_LLM_OK)
        for (char *p = lim; *p;) {
            char *e = strchr(p, '\n');
            size_t n = e ? (size_t)(e - p) : strlen(p);
            if (n)
                yyjson_mut_arr_add_strncpy(d, la, p, n);
            p += n + (e != NULL);
        }
    /* the request's fields that set the sampling, as OpenRouter lists a
       model's supported_parameters, and the values a request that sets
       none is sampled with: the model's makers' (its file's
       general.sampling.*), Janas's where they say nothing */
    yyjson_mut_val *sp = yyjson_mut_obj_add_arr(d, o, "supported_parameters");
    for (const char *const *q = srv_request_params; *q; q++)
        yyjson_mut_arr_add_str(d, sp, *q);
    struct janas_llm_chat_params ds = {.size = sizeof ds};
    if (janas_llm_sampling(srv_engine_llm(r->srv->engine), NULL, &ds) ==
        JANAS_LLM_OK) {
        yyjson_mut_val *dv = yyjson_mut_obj_add_obj(d, o, "default_sampling");
        yyjson_mut_obj_add_real(d, dv, "temperature", dec(ds.temperature));
        yyjson_mut_obj_add_int(d, dv, "top_k", ds.top_k);
        yyjson_mut_obj_add_real(d, dv, "top_p", dec(ds.top_p));
        yyjson_mut_obj_add_real(d, dv, "min_p", dec(ds.min_p));
        yyjson_mut_obj_add_real(d, dv, "typical_p", dec(ds.typical_p));
        yyjson_mut_obj_add_real(d, dv, "repeat_penalty",
                                dec(ds.repeat_penalty));
        yyjson_mut_obj_add_real(d, dv, "presence_penalty",
                                dec(ds.presence_penalty));
        yyjson_mut_obj_add_real(d, dv, "frequency_penalty",
                                dec(ds.frequency_penalty));
        yyjson_mut_obj_add_int(d, dv, "mirostat", ds.mirostat);
        yyjson_mut_obj_add_strcpy(d, dv, "samplers", ds.samplers);
    }
    if (r->srv->cfg.test) { /* for the test page: Janas presents itself */
        yyjson_mut_val *j = yyjson_mut_obj_add_obj(d, o, "janas");
        yyjson_mut_obj_add_str(d, j, "system",
                               srv_engine_system(r->srv->engine));
    }
    return o;
}

static int reply_doc(struct srv_req *r, yyjson_mut_doc *d)
{
    size_t n = 0;
    char *json = yyjson_mut_write(d, YYJSON_WRITE_NOFLAG, &n);
    yyjson_mut_doc_free(d);
    return srv_reply_json(r, 200, json, n);
}

int srv_models_list(struct srv_req *r)
{
    yyjson_mut_doc *d = yyjson_mut_doc_new(NULL);
    yyjson_mut_val *root = yyjson_mut_obj(d);
    yyjson_mut_doc_set_root(d, root);
    yyjson_mut_obj_add_str(d, root, "object", "list");
    yyjson_mut_val *arr = yyjson_mut_obj_add_arr(d, root, "data");
    yyjson_mut_arr_append(arr, model_obj(r, d));
    if (r->srv->cfg.embed_id)
        yyjson_mut_arr_append(arr, embed_obj(r, d));
    if (r->srv->cfg.speech_id)
        yyjson_mut_arr_append(arr, speech_obj(r, d));
    return reply_doc(r, d);
}

int srv_models_get(struct srv_req *r)
{
    if (r->srv->cfg.embed_id && !strcmp(r->param[0], r->srv->cfg.embed_id)) {
        yyjson_mut_doc *d = yyjson_mut_doc_new(NULL);
        yyjson_mut_doc_set_root(d, embed_obj(r, d));
        return reply_doc(r, d);
    }
    if (r->srv->cfg.speech_id && !strcmp(r->param[0], r->srv->cfg.speech_id)) {
        yyjson_mut_doc *d = yyjson_mut_doc_new(NULL);
        yyjson_mut_doc_set_root(d, speech_obj(r, d));
        return reply_doc(r, d);
    }
    if (strcmp(r->param[0], r->srv->cfg.model_id) != 0)
        return srv_reply_error(r, 404, "invalid_request_error",
                               "model_not_found",
                               "The model '%s' does not exist here: this "
                               "server runs '%s'.",
                               r->param[0], r->srv->cfg.model_id);
    yyjson_mut_doc *d = yyjson_mut_doc_new(NULL);
    yyjson_mut_doc_set_root(d, model_obj(r, d));
    return reply_doc(r, d);
}

int srv_models_delete(struct srv_req *r)
{
    if (strcmp(r->param[0], r->srv->cfg.model_id) != 0)
        return srv_reply_error(r, 404, "invalid_request_error",
                               "model_not_found",
                               "The model '%s' does not exist here: this "
                               "server runs '%s'.",
                               r->param[0], r->srv->cfg.model_id);
    return srv_reply_error(r, 403, "invalid_request_error", "permission_denied",
                           "The model '%s' is the one this server runs, from "
                           "its file: it cannot be deleted through the API.",
                           r->param[0]);
}
