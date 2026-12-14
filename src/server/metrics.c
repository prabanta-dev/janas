/* SPDX-License-Identifier: GPL-3.0-or-later
   Copyright (C) 2026 Maurizio Cammalleri */
/*
 * metrics.c - GET /metrics, with --monitor: the monitor's counters
 * (janas_llm_monitor) in Prometheus's text format, for the programs that
 * gather them as they do llama-server's. The token counters carry the
 * endings llama-server gives its own (prompt_tokens_total,
 * tokens_predicted_total), so that a client reading those finds them under
 * janas:; the rest are the expert cache's, the card's tier's and the
 * memory's. Counters and sizes only, never the text of a prompt or a reply;
 * behind the server's key, where one is set.
 */
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>

#include "server.h"

struct out {
    char *p;
    size_t len, cap;
    int bad;
};

static void put(struct out *o, const char *fmt, ...)
    __attribute__((format(printf, 2, 3)));
static void put(struct out *o, const char *fmt, ...)
{
    while (!o->bad) {
        va_list ap;
        va_start(ap, fmt);
        int k = vsnprintf(o->p + o->len, o->cap - o->len, fmt, ap);
        va_end(ap);
        if (k < 0) {
            o->bad = 1;
            return;
        }
        if ((size_t)k < o->cap - o->len) {
            o->len += (size_t)k;
            return;
        }
        size_t cap = o->cap * 2 + (size_t)k;
        char *np = realloc(o->p, cap);
        if (!np) {
            o->bad = 1;
            return;
        }
        o->p = np;
        o->cap = cap;
    }
}

/* one metric: its help, its type and its value */
static void metric(struct out *o, const char *name, const char *type,
                   const char *help, double v)
{
    put(o, "# HELP janas:%s %s\n# TYPE janas:%s %s\njanas:%s %.17g\n", name,
        help, name, type, name, v);
}

int srv_metrics(struct srv_req *r)
{
    janas_llm *llm = srv_engine_llm(r->srv->engine);
    struct janas_llm_monitor m = {.size = sizeof m};
    if (janas_llm_monitor(llm, &m) != JANAS_LLM_OK)
        return srv_reply_error(r, 500, "server_error", "engine_error",
                               "The engine's counters could not be read: %s",
                               janas_llm_last_error());
    int64_t done = 0, total = 0;
    janas_llm_preload(llm, &done, &total);
    struct out o = {.cap = 4096};
    if (!(o.p = malloc(o.cap)))
        return srv_reply_error(r, 500, "server_error", "out_of_memory",
                               "Out of memory.");
    metric(&o, "replies_total", "counter",
           "Replies since the model was opened, the one being written "
           "included.",
           (double)m.replies);
    metric(&o, "prompt_tokens_total", "counter",
           "Prompt tokens the replies read.", (double)m.input_tokens);
    metric(&o, "tokens_predicted_total", "counter", "Tokens the replies wrote.",
           (double)m.output_tokens);
    metric(&o, "requests_deferred", "gauge", "Requests waiting for the engine.",
           (double)srv_engine_queued(r->srv->engine));
    metric(&o, "context_size", "gauge", "Tokens a conversation may hold.",
           (double)m.context_size);
    metric(&o, "expert_cache_bytes", "gauge",
           "Memory of the expert cache's slots, bytes (0: no cache, a dense "
           "model or one wholly in memory).",
           (double)m.cache_slots * (double)m.slot_bytes);
    metric(&o, "expert_cache_slots", "gauge", "Slots of the expert cache.",
           (double)m.cache_slots);
    metric(&o, "experts_used_total", "counter",
           "Experts the passes asked the cache for.", (double)m.experts_used);
    metric(&o, "experts_hit_total", "counter",
           "Of them, those found in memory.", (double)m.experts_hit);
    metric(&o, "experts_read_total", "counter",
           "Experts read from the model's file (missed, or read ahead and "
           "then used).",
           (double)m.experts_read);
    metric(&o, "expert_cache_hit_ratio", "gauge",
           "experts_hit_total over experts_used_total (0 before any).",
           m.experts_used ? (double)m.experts_hit / (double)m.experts_used
                          : 0.0);
    metric(&o, "expert_read_bytes_total", "counter",
           "Bytes read from the disk for the replies' experts.",
           (double)m.bytes_read);
    metric(&o, "expert_preload_bytes_total", "counter",
           "Bytes read by the cache's filling in the background.",
           (double)m.warm_bytes);
    metric(&o, "expert_io_wait_seconds_total", "counter",
           "Seconds the replies waited for experts from the disk.",
           m.io_wait_seconds);
    metric(&o, "expert_preload_done", "gauge",
           "Experts the background filling has loaded.", (double)done);
    metric(&o, "expert_preload_total", "gauge",
           "Experts the background filling means to load (equal to "
           "expert_preload_done once it is over).",
           (double)total);
    metric(&o, "gpu_tier_slots", "gauge",
           "Slots for experts in the card's own memory (0: none).",
           (double)m.tier_slots);
    metric(&o, "gpu_tier_bytes", "gauge",
           "Bytes of the card's memory holding experts.",
           (double)m.tier_slots * (double)m.tier_slot_bytes);
    metric(&o, "gpu_tier_hits_total", "counter",
           "Experts the card's passes found in its memory.",
           (double)m.tier_hits);
    metric(&o, "gpu_tier_loads_total", "counter",
           "Experts read into the card's memory.", (double)m.tier_loads);
    metric(&o, "gpu_tier_cpu_total", "counter",
           "Experts of the card's passes the CPU computed.",
           (double)m.tier_cpu);
    metric(&o, "resident_bytes", "gauge",
           "The process's resident memory, bytes.", (double)m.rss_bytes);
    metric(&o, "memory_bytes", "gauge", "The machine's memory, bytes.",
           (double)m.memory_bytes);
    metric(&o, "memory_available_bytes", "gauge",
           "The machine's memory available, bytes.",
           (double)m.memory_available);
    if (o.bad) {
        free(o.p);
        return srv_reply_error(r, 500, "server_error", "out_of_memory",
                               "Out of memory.");
    }
    return srv_reply_bytes(r, 200, o.p, o.len,
                           "text/plain; version=0.0.4; charset=utf-8");
}

/*
 * GET /health: {"status":"ok"} as before, and where the engine stands, for
 * a program that starts the server and shows it: "state" is "calibrating"
 * while the model's calibration runs (GET /janas/calibration says more),
 * "warming" while the expert cache fills in the background (the requests
 * are answered meanwhile, their experts read from the disk where not yet
 * in memory), else "ready"; "preload" the experts loaded of those meant
 * to be. The server listens only once the model is open: before that
 * there is no answer at all, and its stderr says "janas-server: state:
 * opening" (main.c). No key needed, nothing of the conversations said.
 */
int srv_health(struct srv_req *r)
{
    janas_llm *llm = srv_engine_llm(r->srv->engine);
    struct srv_calibration c = {0};
    srv_engine_calibration(r->srv->engine, &c);
    int64_t done = 0, total = 0;
    janas_llm_preload(llm, &done, &total);
    const char *state = c.running      ? "calibrating"
                        : done < total ? "warming"
                                       : "ready";
    char *j = malloc(160);
    if (!j)
        return srv_reply_error(r, 500, "server_error", "out_of_memory",
                               "Out of memory.");
    int n = snprintf(j, 160,
                     "{\"status\":\"ok\",\"state\":\"%s\",\"preload\":"
                     "{\"done\":%lld,\"total\":%lld}}",
                     state, (long long)done, (long long)total);
    return srv_reply_json(r, 200, j, (size_t)n);
}
