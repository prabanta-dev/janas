/* SPDX-License-Identifier: GPL-3.0-or-later
   Copyright (C) 2026 Maurizio Cammalleri */
/*
 * calibration.c - Janas's own routes for the model's calibration
 * (janas_llm_calibrate), for the program that runs the server (Brebus):
 *
 *   GET  /janas/calibration         where it stands
 *   POST /janas/calibration         calibrate, before the next request
 *   POST /janas/calibration/retune  the same, the saved choices forgotten
 *   POST /janas/calibration/stop    stop it, the tries made kept
 *   POST /janas/calibration/keep    keep the choices on changed hardware
 *
 * Each answers the state: {"tuned": 0|1|2, "running": bool, "fraction",
 * "seconds", "kind", "devices", "threads" (the last pass), "long": bool,
 * "hardware": "same"|"changed"|"unknown", "changes": "...", "eco_cost":
 * {"prompt", "reply"} (fractions, -1 not measured), "error"}.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "llm/json.h"
#include "server.h"

static const char *const KINDS[4] = {"replies", "drafts", "prompts",
                                     "short turns"};

static int state(struct srv_req *r)
{
    struct srv_calibration c;
    srv_engine_calibration(r->srv->engine, &c);
    struct janas_buf o = {0};
    janas_buf_printf(&o,
                     "{\"tuned\": %d, \"running\": %s, \"fraction\": %.3f, "
                     "\"seconds\": %.1f, \"kind\": ",
                     (int)c.tuned, c.running ? "true" : "false",
                     c.running      ? c.at.fraction
                     : c.tuned == 2 ? 1.0
                                    : 0.0,
                     c.at.seconds);
    if (c.running && c.at.kind >= 0 && c.at.kind < 4)
        janas_buf_printf(&o, "\"%s\"", KINDS[c.at.kind]);
    else
        janas_buf_puts(&o, "null");
    janas_buf_puts(&o, ", \"devices\": ");
    janas_json_write_str(&o, c.at.devices, strnlen(c.at.devices, 24));
    janas_buf_printf(&o,
                     ", \"threads\": %d, \"loading\": %s, \"long\": %s, "
                     "\"hardware\": \"%s\", \"changes\": ",
                     (int)c.at.threads,
                     c.running && c.at.stage == JANAS_LLM_CAL_LOADING ? "true"
                                                                      : "false",
                     c.long_guess ? "true" : "false",
                     c.hardware == 0   ? "same"
                     : c.hardware == 1 ? "changed"
                                       : "unknown");
    janas_json_write_str(&o, c.changes, strlen(c.changes));
    janas_buf_printf(&o,
                     ", \"eco_cost\": {\"prompt\": %.3f, \"reply\": %.3f}, "
                     "\"error\": ",
                     c.eco_prompt, c.eco_reply);
    janas_json_write_str(&o, c.error, strlen(c.error));
    janas_buf_puts(&o, "}");
    if (o.oom) {
        janas_buf_free(&o);
        return srv_reply_error(r, 500, "server_error", NULL, "Out of memory.");
    }
    return srv_reply_json(r, 200, o.p, o.n); /* takes o.p */
}

int srv_calibration_route(struct srv_req *r)
{
    int get = !strcmp(r->method, "GET"), post = !strcmp(r->method, "POST");
    const char *p = r->path;
    if (get && !strcmp(p, "/janas/calibration"))
        return state(r);
    if (post && !strcmp(p, "/janas/calibration"))
        srv_engine_calibrate(r->srv->engine, 0);
    else if (post && !strcmp(p, "/janas/calibration/retune"))
        srv_engine_calibrate(r->srv->engine, 1);
    else if (post && !strcmp(p, "/janas/calibration/stop"))
        srv_engine_calibrate_stop(r->srv->engine);
    else if (post && !strcmp(p, "/janas/calibration/keep"))
        srv_engine_calibrate_keep(r->srv->engine);
    else
        return -1; /* not one of these */
    return state(r);
}
