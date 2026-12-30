/* SPDX-License-Identifier: GPL-3.0-or-later
   Copyright (C) 2026 Maurizio Cammalleri */
/*
 * recipient.h - a reply made of messages, each with a recipient.
 *
 * Meta's Muse-Glimmer writes a reply as one message or more:
 *   <|start|>assistant to=self<|message|>its reasoning<|eom|>
 *   <|start|>assistant to=user<|message|>the answer<|eot|>
 * The prompt ends with "<|start|>assistant", so a reply begins inside its
 * first header. A message to "self" is the reasoning; one to "user" or to
 * "commentary" is text for the reader; one to any other name is a call of
 * the function so named; the marks and the headers are none of these. This
 * follows the tokens of such a reply and says which is which.
 */
#ifndef JANAS_LLM_RECIPIENT_H
#define JANAS_LLM_RECIPIENT_H

#include <stddef.h>

/* What a token of the reply is. */
enum janas_rcp_token {
    JANAS_RCP_START,   /* <|start|>: a header begins */
    JANAS_RCP_MESSAGE, /* <|message|>: the header ends, the body begins */
    JANAS_RCP_EOM,     /* <|eom|>: the message ends, another may follow */
    JANAS_RCP_OTHER    /* any other token, with its text */
};

struct janas_rcp {
    int head;    /* inside a header */
    int think;   /* inside a message to "self" */
    int tool;    /* inside a message to neither "self", "user" nor
                    "commentary": to a function, a call */
    int said;    /* a message of text has begun in this reply */
    char to[48]; /* the header's text so far */
    size_t n;
};

/* A reply begins: inside its first header, nothing said. */
void janas_rcp_begin(struct janas_rcp *r);

/*
 * One token. Returns 1 if it is a mark or a header's (not part of the
 * reasoning nor of the text), 0 if it belongs to the message r->think tells
 * of. *paragraph is set to 1 when a message of text begins after another
 * one: the caller puts a blank line between the two.
 */
int janas_rcp_step(struct janas_rcp *r, enum janas_rcp_token kind,
                   const char *text, size_t n, int *paragraph);

#endif
