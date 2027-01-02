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

void janas_rcp_begin_channels(struct janas_rcp *r)
{
    *r = (struct janas_rcp){.head = 1, .channels = 1};
}

/* where the header's recipient begins (after "to="), or NULL */
static const char *recipient(const struct janas_rcp *r, size_t *len)
{
    for (size_t i = 0; i + 3 < r->n; i++) {
        if (memcmp(r->to + i, "to=", 3) != 0)
            continue;
        size_t a = i + 3, b = a;
        while (b < r->n && r->to[b] != ' ' && r->to[b] != '<')
            b++;
        *len = b - a;
        return r->to + a;
    }
    return NULL;
}

size_t janas_rcp_function(const struct janas_rcp *r, const char **name)
{
    static const char ns[] = "functions.";
    size_t len = 0, k = sizeof(ns) - 1;
    const char *to = recipient(r, &len);
    if (!to || !len)
        return 0;
    if (len > k && !memcmp(to, ns, k)) {
        to += k;
        len -= k;
    }
    *name = to;
    return len;
}

/* the header names this channel: the word after <|channel|> */
static int header_channel(const struct janas_rcp *r, const char *name)
{
    static const char mark[] = "<|channel|>";
    size_t len = strlen(name), k = sizeof(mark) - 1;
    for (size_t i = 0; i + k + len <= r->n; i++)
        if (!memcmp(r->to + i, mark, k) && !memcmp(r->to + i + k, name, len))
            return 1;
    return 0;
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
    if (r->channels) {
        size_t len = 0;
        const char *to = recipient(r, &len);
        r->think = header_channel(r, "analysis") && !to;
        r->tool = to && len && !(len == 4 && !memcmp(to, "user", 4));
        if (!r->think && !r->tool) {
            *paragraph = r->said;
            r->said = 1;
        }
        return 1;
    }
    r->think = header_to(r, "self");
    r->tool = !r->think && !header_to(r, "user") && !header_to(r, "commentary");
    if (!r->think && !r->tool) {
        *paragraph = r->said;
        r->said = 1;
    }
    return 1;
}
