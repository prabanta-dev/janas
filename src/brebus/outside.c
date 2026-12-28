/* SPDX-License-Identifier: GPL-3.0-or-later
   Copyright (C) 2026 Maurizio Cammalleri */
/*
 * outside.c - another site's page, asked of Brebus's window by a click,
 * opened in the user's browser: only http and https, never this machine's
 * own addresses (they would reach Brebus, or a server of this machine, as
 * a page of their own). The windows of every system ask it here.
 */
#include "brebus.h"
#include "common/mcp_http.h"
#include "common/mcp_policy.h"
#include "common/proc.h"

#include <string.h>
#ifdef _WIN32
#include <ws2tcpip.h>
#else
#include <netdb.h>
#include <sys/socket.h>
#endif
#include <strings.h>

int brebus_open_outside(const char *url)
{
    if (!url || (strncmp(url, "https://", 8) && strncmp(url, "http://", 7)))
        return -1;
    /* the address parsed and resolved, every address it names on the
       Internet: the text after "://" alone let user@127.0.0.1, [::],
       2130706433 or 0x7f.1 through (review of 15 Dec 2026, M3); a URL with
       a user's part is refused as the parser does */
    struct janas_url u;
    char err[160];
    if (janas_url_parse(url, &u, err, sizeof err) != 0 || !u.host[0])
        return -1;
    struct addrinfo hint = {.ai_socktype = SOCK_STREAM}, *ai = NULL;
    if (getaddrinfo(u.host, NULL, &hint, &ai) != 0 || !ai)
        return -1;
    int ok = 1;
    for (struct addrinfo *a = ai; a && ok; a = a->ai_next)
        ok = janas_addr_public(a->ai_addr);
    freeaddrinfo(ai);
    if (!ok)
        return -1;
    return janas_open_url(url);
}
