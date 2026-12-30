/* SPDX-License-Identifier: GPL-3.0-or-later
   Copyright (C) 2026 Maurizio Cammalleri */
/*
 * recipient.c - a reply made of messages with a recipient (see recipient.h).
 */
#include "recipient.h"

#include <string.h>

void janas_rcp_begin(struct janas_rcp *r)
{
    *r = (struct janas_rcp){.head = 1};
}

/* the header names this recipient: "to=NAME", ended by a space or the end */
static int header_to(const struct janas_rcp *r, const char *name)
{
    size_t len = strlen(name);
    for (size_t i = 0; i + 3 + len <= r->n; i++)
        if (!memcmp(r->to + i, "to=", 3) && !memcmp(r->to + i + 3, name, len) &&
            (i + 3 + len == r->n || r->to[i + 3 + len] == ' '))
            return 1;
    return 0;
}

/* a header's token: its text kept while it fits (a recipient is short) */
static void header_add(struct janas_rcp *r, const char *text, size_t n)
{
    if (r->n + n > sizeof r->to)
        return;
    memcpy(r->to + r->n, text, n);
    r->n += n;
}

int janas_rcp_step(struct janas_rcp *r, enum janas_rcp_token kind,
                   const char *text, size_t n, int *paragraph)
{
    *paragraph = 0;
    if (kind == JANAS_RCP_START || kind == JANAS_RCP_EOM) {
        r->head = kind == JANAS_RCP_START;
        r->think = r->tool = 0;
        r->n = 0;
        return 1;
    }
    if (!r->head)
        return 0;
    if (kind == JANAS_RCP_OTHER) {
        header_add(r, text, n);
        return 1;
    }
    r->head = 0;
    r->think = header_to(r, "self");
    r->tool = !r->think && !header_to(r, "user") && !header_to(r, "commentary");
    if (!r->think && !r->tool) {
        *paragraph = r->said;
        r->said = 1;
    }
    return 1;
}
