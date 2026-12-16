/* SPDX-License-Identifier: GPL-3.0-or-later
   Copyright (C) 2026 Maurizio Cammalleri */
/*
 * test_mcp_hide.c - a Response's echo of the request's tools
 * (src/server/mcp_hide.c, used by responses_in.c's make_echo): an MCP
 * tool's authorization and its headers' values are not repeated, stored
 * nor served again (review of 15 Dec 2026); the other tools as they were.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "server/mcp_hide.c"

int main(void)
{
    static const char req[] =
        "[{\"type\":\"mcp\",\"server_label\":\"gh\",\"server_url\":"
        "\"https://x.example/mcp\",\"authorization\":\"sk-SECRET-1\","
        "\"headers\":{\"X-Api-Key\":\"SECRET-2\"}},"
        "{\"type\":\"function\",\"name\":\"f\",\"authorization\":\"kept\"}]";
    yyjson_doc *d = yyjson_read(req, sizeof req - 1, 0);
    yyjson_mut_doc *m = yyjson_doc_mut_copy(d, NULL);
    srv_mcp_hide(yyjson_mut_doc_get_root(m));
    char *out = yyjson_mut_write(m, 0, NULL);
    int fail = !out || strstr(out, "SECRET") || !strstr(out, "X-Api-Key") ||
               !strstr(out, "server_url") || !strstr(out, "\"kept\"");
    printf("%s%s\n", fail ? "FAIL: " : "", out ? out : "(none)");
    free(out);
    yyjson_mut_doc_free(m);
    yyjson_doc_free(d);
    printf("test_mcp_hide: %s\n", fail ? "FAILED" : "ok");
    return fail;
}
