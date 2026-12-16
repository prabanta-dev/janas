/* SPDX-License-Identifier: GPL-3.0-or-later
   Copyright (C) 2026 Maurizio Cammalleri */
/*
 * mcp_hide.c - a request's remote MCP tools as the Response repeats them:
 * without the authorization, the headers' names with their values hidden.
 * The credentials are the request's alone; repeated, they were stored,
 * written to disk and served again by GET /v1/responses/{id} to whoever had
 * the id (review of 15 Dec 2026). OpenAI's API does not return them either.
 */
#include "mcp_hide.h"

#include <string.h>

void srv_mcp_hide(yyjson_mut_val *tools)
{
    size_t ti, tmax;
    yyjson_mut_val *tv;
    yyjson_mut_arr_foreach(tools, ti, tmax, tv)
    {
        const char *ty = yyjson_mut_get_str(yyjson_mut_obj_get(tv, "type"));
        if (!yyjson_mut_is_obj(tv) || !ty || strcmp(ty, "mcp"))
            continue;
        yyjson_mut_obj_remove_key(tv, "authorization");
        yyjson_mut_val *hs = yyjson_mut_obj_get(tv, "headers");
        size_t hi, hmax;
        yyjson_mut_val *hk, *hv;
        yyjson_mut_obj_foreach(hs, hi, hmax, hk, hv)
        {
            (void)hk;
            yyjson_mut_set_str(hv, "(hidden)");
        }
    }
}
