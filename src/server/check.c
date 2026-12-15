/* SPDX-License-Identifier: GPL-3.0-or-later
   Copyright (C) 2026 Maurizio Cammalleri */
/*
 * check.c - a request's own check of its replies (janas_check): several
 * replies to one prompt (n), each checked as it ends, and the first that
 * passes stops the others where the request asks it ("stop": "first", the
 * default). What checks a reply depends on the task, so the request brings
 * it, through the two ways the server already has to reach out:
 *
 *  - "python": code run in the cage of code_interpreter (containers.c),
 *    only where the server runs code (--code-interpreter); the reply is in
 *    the variables candidate (the answer), reasoning and tool_calls (a list
 *    of {name, arguments}); it passes when the code raises nothing. A
 *    container of the request's ("container": an id, with its files: a
 *    test suite) or a new one, removed after;
 *  - "mcp": a tool of an MCP server the request names (server_url, headers,
 *    authorization, as the Responses API's mcp tool), reached under the
 *    server's network policy (--mcp-allow); its arguments the request's,
 *    where a string "{{candidate}}", "{{reasoning}}" or "{{tool_calls}}"
 *    becomes that part of the reply; it passes when the call succeeds, the
 *    tool does not say it failed, and its result is not false - neither
 *    the JSON false nor an object whose "pass", "ok" or "valid" is false.
 *
 * A check runs on a thread of its own, holding the job, so that the engine
 * writes the other replies meanwhile; the job is done when the engine is
 * over with it and its last check has answered.
 */
#include "check.h"
#include "containers.h"

#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "common/mcp_client.h"
#include "janas/mcp.h"
#include "llm/json.h"

#define DETAIL_MAX 2000
#define CALL_SECONDS 120

/* n bytes of s, ended: "" for none */
static char *dup_text(const char *s, size_t n)
{
    char *d = malloc(n + 1);
    if (d) {
        if (n)
            memcpy(d, s, n);
        d[n] = 0;
    }
    return d;
}

/* What a check thread takes with it: its own copy of the reply. */
struct work {
    struct srv_job *j;
    int k;
    char *text, *think, *calls; /* calls: a JSON array */
};

int srv_check_read(yyjson_val *v, struct srv_job *j, char *why, size_t cap)
{
    if (!v)
        return 0;
    if (!yyjson_is_obj(v)) {
        snprintf(why, cap, "'janas_check' must be an object.");
        return -1;
    }
    const char *type = yyjson_get_str(yyjson_obj_get(v, "type"));
    const char *stop = yyjson_get_str(yyjson_obj_get(v, "stop"));
    if (!type || (strcmp(type, "python") && strcmp(type, "mcp"))) {
        snprintf(why, cap,
                 "'janas_check.type' must be \"python\" or "
                 "\"mcp\".");
        return -1;
    }
    if (!strcmp(type, "python") && !yyjson_is_str(yyjson_obj_get(v, "code"))) {
        snprintf(why, cap, "A python check needs its 'code', a string.");
        return -1;
    }
    if (!strcmp(type, "mcp") &&
        (!yyjson_is_str(yyjson_obj_get(v, "server_url")) ||
         !yyjson_is_str(yyjson_obj_get(v, "tool")))) {
        snprintf(why, cap,
                 "An mcp check needs 'server_url' and 'tool', "
                 "strings.");
        return -1;
    }
    yyjson_val *args = yyjson_obj_get(v, "arguments");
    if (args && !yyjson_is_obj(args)) {
        snprintf(why, cap, "'janas_check.arguments' must be an object.");
        return -1;
    }
    if (stop && strcmp(stop, "first") && strcmp(stop, "none")) {
        snprintf(why, cap,
                 "'janas_check.stop' must be \"first\" or "
                 "\"none\".");
        return -1;
    }
    j->check_json = yyjson_val_write(v, 0, NULL);
    if (!j->check_json) {
        snprintf(why, cap, "out of memory");
        return -1;
    }
    j->check_python = !strcmp(type, "python");
    j->check_first = !stop || !strcmp(stop, "first");
    return 0;
}

/* ---- python, in the cage ---- */

static void b64_var(struct janas_buf *b, const char *name, const char *s)
{
    janas_buf_printf(b, "%s = __import__('base64').b64decode('", name);
    janas_base64(b, (const unsigned char *)s, strlen(s));
    janas_buf_puts(b, "').decode('utf-8', 'replace')\n");
}

static int run_python(struct srv *s, yyjson_val *spec, const struct work *w,
                      char **detail)
{
    const char *why = NULL;
    char cid[64];
    yyjson_val *own = yyjson_obj_get(spec, "container");
    int fresh = !yyjson_is_str(own);
    yyjson_doc *auto_doc = NULL;
    if (fresh)
        auto_doc = yyjson_read("{\"type\":\"auto\"}", 15, 0);
    if (srv_container_for(s, fresh ? yyjson_doc_get_root(auto_doc) : own, cid,
                          sizeof cid, &why) != 0) {
        yyjson_doc_free(auto_doc);
        *detail = strdup(why ? why : "no container");
        return 0;
    }
    yyjson_doc_free(auto_doc);
    struct janas_buf b = {0};
    b64_var(&b, "candidate", w->text);
    b64_var(&b, "reasoning", w->think);
    b64_var(&b, "_calls", w->calls);
    janas_buf_puts(&b, "tool_calls = __import__('json').loads(_calls)\n"
                       "del _calls\n");
    janas_buf_puts(&b, yyjson_get_str(yyjson_obj_get(spec, "code")));
    janas_buf_puts(&b, "\n");
    int pass = 0;
    struct srv_cell cell = {0};
    if (b.oom)
        *detail = strdup("out of memory");
    else if (srv_container_run(s, cid, b.p, &cell) != 0)
        *detail = strdup("the container stopped");
    else {
        pass = cell.error == NULL;
        *detail = strdup(cell.error ? cell.error : cell.logs ? cell.logs : "");
    }
    srv_cell_free(&cell);
    janas_buf_free(&b);
    if (fresh)
        srv_container_remove(cid);
    return pass;
}

/* ---- mcp ---- */

/* the request's arguments, the placeholders made the reply's parts */
static yyjson_mut_val *fill(yyjson_mut_doc *d, yyjson_val *v,
                            const struct work *w)
{
    if (yyjson_is_str(v)) {
        const char *t = yyjson_get_str(v);
        if (!strcmp(t, "{{candidate}}"))
            return yyjson_mut_strcpy(d, w->text);
        if (!strcmp(t, "{{reasoning}}"))
            return yyjson_mut_strcpy(d, w->think);
        if (!strcmp(t, "{{tool_calls}}")) {
            yyjson_doc *c = yyjson_read(w->calls, strlen(w->calls), 0);
            yyjson_mut_val *m =
                c ? yyjson_val_mut_copy(d, yyjson_doc_get_root(c)) : NULL;
            yyjson_doc_free(c);
            return m ? m : yyjson_mut_arr(d);
        }
        return yyjson_val_mut_copy(d, v);
    }
    if (yyjson_is_obj(v)) {
        yyjson_mut_val *o = yyjson_mut_obj(d);
        size_t idx, max;
        yyjson_val *k, *x;
        yyjson_obj_foreach(v, idx, max, k, x)
        {
            yyjson_mut_obj_add(o, yyjson_val_mut_copy(d, k), fill(d, x, w));
        }
        return o;
    }
    if (yyjson_is_arr(v)) {
        yyjson_mut_val *a = yyjson_mut_arr(d);
        size_t idx, max;
        yyjson_val *x;
        yyjson_arr_foreach(v, idx, max, x)
        {
            yyjson_mut_arr_append(a, fill(d, x, w));
        }
        return a;
    }
    return yyjson_val_mut_copy(d, v);
}

/* a tool's result that says no: false, or {pass|ok|valid: false} */
static int says_no(const char *out)
{
    yyjson_doc *d = yyjson_read(out, strlen(out), 0);
    yyjson_val *r = yyjson_doc_get_root(d);
    int no = yyjson_is_false(r);
    static const char *const keys[] = {"pass", "ok", "valid"};
    for (int i = 0; i < 3 && yyjson_is_obj(r); i++)
        no |= yyjson_is_false(yyjson_obj_get(r, keys[i]));
    yyjson_doc_free(d);
    return no;
}

static int run_mcp(struct srv *s, yyjson_val *spec, const struct work *w,
                   char **detail)
{
    const char *h[34] = {0};
    char *own[34] = {0};
    int nh = 0;
    yyjson_val *hd = yyjson_obj_get(spec, "headers");
    size_t idx, max;
    yyjson_val *k, *v;
    yyjson_obj_foreach(hd, idx, max, k, v)
    {
        if (nh >= 32 || !yyjson_is_str(v))
            continue;
        size_t n = yyjson_get_len(k) + yyjson_get_len(v) + 3;
        if ((own[nh] = malloc(n))) {
            snprintf(own[nh], n, "%s: %s", yyjson_get_str(k),
                     yyjson_get_str(v));
            h[nh] = own[nh];
            nh++;
        }
    }
    const char *auth = yyjson_get_str(yyjson_obj_get(spec, "authorization"));
    if (auth) {
        size_t n = strlen(auth) + 24;
        if ((own[nh] = malloc(n))) {
            snprintf(own[nh], n, "Authorization: Bearer %s", auth);
            h[nh] = own[nh];
            nh++;
        }
    }
    janas_mcp *m = NULL;
    int32_t rc = janas_mcp_open_url_policy(
        "check", yyjson_get_str(yyjson_obj_get(spec, "server_url")), nh, h, 30,
        &s->cfg.mcp_policy, &m);
    for (int i = 0; i < nh; i++)
        free(own[i]);
    if (rc != JANAS_MCP_OK) {
        *detail = strdup(janas_mcp_last_error());
        return 0;
    }
    yyjson_mut_doc *d = yyjson_mut_doc_new(NULL);
    yyjson_val *a = yyjson_obj_get(spec, "arguments");
    yyjson_mut_val *args = a ? fill(d, a, w) : yyjson_mut_obj(d);
    yyjson_mut_doc_set_root(d, args);
    char *json = yyjson_mut_write(d, 0, NULL);
    yyjson_mut_doc_free(d);
    int pass = 0;
    rc = json ? janas_mcp_call(m, yyjson_get_str(yyjson_obj_get(spec, "tool")),
                               -1, json, -1, CALL_SECONDS)
              : JANAS_MCP_ENOMEM;
    free(json);
    if (rc == JANAS_MCP_OK) {
        int32_t len = 0;
        janas_mcp_result(m, NULL, 0, &len);
        char *out = malloc((size_t)len + 1);
        if (out && janas_mcp_result(m, out, len + 1, &len) == JANAS_MCP_OK) {
            pass = !janas_mcp_result_error(m) && !says_no(out);
            *detail = out;
            out = NULL;
        }
        free(out);
    } else {
        *detail = strdup(janas_mcp_last_error());
    }
    janas_mcp_close(m);
    return pass;
}

/* ---- the thread ---- */

static void *check_main(void *arg)
{
    struct work *w = arg;
    struct srv_job *j = w->j;
    yyjson_doc *doc = yyjson_read(j->check_json, strlen(j->check_json), 0);
    yyjson_val *spec = yyjson_doc_get_root(doc);
    char *detail = NULL;
    int pass = 0;
    if (!spec)
        detail = strdup("out of memory");
    else if (j->check_python)
        pass = run_python(j->srv_ctx, spec, w, &detail);
    else
        pass = run_mcp(j->srv_ctx, spec, w, &detail);
    yyjson_doc_free(doc);
    if (detail && strlen(detail) > DETAIL_MAX)
        detail[DETAIL_MAX] = 0;
    pthread_mutex_lock(&j->mu);
    struct srv_choice *ch = &j->ch[w->k];
    ch->check = pass ? SRV_CHECK_PASSED : SRV_CHECK_FAILED;
    ch->check_detail = detail;
    if (pass && j->check_first && j->won < 0)
        j->won = w->k;
    if (--j->checks_running == 0 && j->engine_over)
        j->done = 1;
    pthread_cond_broadcast(&j->cv);
    pthread_mutex_unlock(&j->mu);
    free(w->text);
    free(w->think);
    free(w->calls);
    free(w);
    srv_job_release(j);
    return NULL;
}

/* the reply's tool calls as a JSON array of {name, arguments} */
static char *calls_json(const struct srv_choice *ch)
{
    yyjson_mut_doc *d = yyjson_mut_doc_new(NULL);
    yyjson_mut_val *a = yyjson_mut_arr(d);
    yyjson_mut_doc_set_root(d, a);
    for (int i = 0; i < ch->n_calls; i++) {
        yyjson_mut_val *o = yyjson_mut_arr_add_obj(d, a);
        yyjson_mut_obj_add_strcpy(d, o, "name",
                                  ch->calls[i].name ? ch->calls[i].name : "");
        yyjson_mut_obj_add_strcpy(d, o, "arguments",
                                  ch->calls[i].args ? ch->calls[i].args : "");
    }
    char *t = yyjson_mut_write(d, 0, NULL);
    yyjson_mut_doc_free(d);
    return t;
}

void srv_check_start(struct srv_job *j, int k)
{
    struct work *w = calloc(1, sizeof *w);
    if (!w)
        return;
    pthread_mutex_lock(&j->mu);
    struct srv_choice *ch = &j->ch[k];
    w->j = j;
    w->k = k;
    w->text = dup_text(ch->text, ch->n_text);
    w->think = dup_text(ch->think, ch->n_think);
    w->calls = calls_json(ch);
    int ok = w->text && w->think && w->calls;
    if (ok) {
        j->refs++;
        j->checks_running++;
        ch->check = SRV_CHECK_RUNNING;
    }
    pthread_mutex_unlock(&j->mu);
    pthread_t th;
    pthread_attr_t at;
    pthread_attr_init(&at);
    pthread_attr_setdetachstate(&at, PTHREAD_CREATE_DETACHED);
    if (ok && pthread_create(&th, &at, check_main, w) == 0) {
        pthread_attr_destroy(&at);
        return;
    }
    pthread_attr_destroy(&at);
    if (ok) { /* no thread: the reply stays unchecked */
        pthread_mutex_lock(&j->mu);
        ch->check = SRV_CHECK_FAILED;
        if (--j->checks_running == 0 && j->engine_over)
            j->done = 1;
        j->refs--; /* not released: the engine still holds it */
        pthread_cond_broadcast(&j->cv);
        pthread_mutex_unlock(&j->mu);
    }
    free(w->text);
    free(w->think);
    free(w->calls);
    free(w);
}
