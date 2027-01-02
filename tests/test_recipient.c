/* SPDX-License-Identifier: GPL-3.0-or-later
   Copyright (C) 2026 Maurizio Cammalleri */
/*
 * test_recipient.c - a reply of messages with a recipient (Muse-Glimmer's):
 * the message to "self" is reasoning, those to "user" and "commentary" are
 * text with a blank line between two of them, the marks and the headers are
 * neither; a recipient whose name only begins with "self" is not it.
 * And a reply by channel (gpt-oss's): the "analysis" channel is reasoning,
 * "final" and a "commentary" with no recipient are text, a message with a
 * recipient is a call, its function the name after "functions.", whether
 * the recipient comes after the channel or before it.
 */
#include <stdio.h>
#include <string.h>

#include "llm/recipient.h"

static int failures;

/* a reply as tokens: S <|start|>, M <|message|>, E <|eom|>, else text */
struct tok {
    char kind;
    const char *text;
};

/* runs the reply; what was reasoning and what was text, a '|' where a
   paragraph was asked, a call's tokens in braces */
static int by_channel;  /* the replies below are gpt-oss's */
static char called[64]; /* the function of the last call's header */

static void run(const struct tok *t, size_t n, char *think, char *text)
{
    struct janas_rcp r;
    if (by_channel)
        janas_rcp_begin_channels(&r);
    else
        janas_rcp_begin(&r);
    called[0] = 0;
    think[0] = text[0] = 0;
    for (size_t i = 0; i < n; i++) {
        enum janas_rcp_token k = t[i].kind == 'S'   ? JANAS_RCP_START
                                 : t[i].kind == 'M' ? JANAS_RCP_MESSAGE
                                 : t[i].kind == 'E' ? JANAS_RCP_EOM
                                                    : JANAS_RCP_OTHER;
        int para = 0;
        int mark = janas_rcp_step(&r, k, t[i].text, strlen(t[i].text), &para);
        if (para)
            strcat(text, "|");
        if (k == JANAS_RCP_MESSAGE && r.tool) {
            const char *fn = NULL;
            size_t fl = janas_rcp_function(&r, &fn);
            snprintf(called, sizeof called, "%.*s", (int)fl, fn ? fn : "");
        }
        if (!mark && r.tool)
            strcat(strcat(strcat(text, "{"), t[i].text), "}");
        else if (!mark)
            strcat(r.think ? think : text, t[i].text);
    }
}

static void check(const char *what, const struct tok *t, size_t n,
                  const char *want_think, const char *want_text)
{
    char think[256], text[256];
    run(t, n, think, text);
    if (strcmp(think, want_think) || strcmp(text, want_text)) {
        printf("%s: reasoning \"%s\" text \"%s\", wanted \"%s\" and \"%s\"\n",
               what, think, text, want_think, want_text);
        failures++;
    }
}

#define N(a) (sizeof(a) / sizeof((a)[0]))

int main(void)
{
    /* the usual reply: reasoning, then the answer */
    static const struct tok usual[] = {
        {'T', " to"},       {'T', "="},        {'T', "self"}, {'M', ""},
        {'T', "Need"},      {'T', " one."},    {'E', ""},     {'S', ""},
        {'T', "assistant"}, {'T', " to=user"}, {'M', ""},     {'T', "Rome"},
        {'T', "."}};
    check("reasoning and answer", usual, N(usual), "Need one.", "Rome.");
    /* no reasoning */
    static const struct tok plain[] = {
        {'T', " to=user"}, {'M', ""}, {'T', "Rome."}};
    check("the answer alone", plain, N(plain), "", "Rome.");
    /* an update, then the answer: two paragraphs */
    static const struct tok two[] = {{'T', " to=commentary"},
                                     {'M', ""},
                                     {'T', "Looking."},
                                     {'E', ""},
                                     {'S', ""},
                                     {'T', "assistant to=self"},
                                     {'M', ""},
                                     {'T', "hm"},
                                     {'E', ""},
                                     {'S', ""},
                                     {'T', "assistant to=user"},
                                     {'M', ""},
                                     {'T', "Done."}};
    check("two messages of text", two, N(two), "hm", "Looking.|Done.");
    /* a tool called "selfcheck" is not "self" */
    static const struct tok tool[] = {
        {'T', " to=selfcheck"}, {'M', ""}, {'T', "<call>"}};
    check("a name beginning with self", tool, N(tool), "", "{<call>}");
    /* an update, a call, and nothing of the call is a paragraph of text */
    static const struct tok upd[] = {{'T', " to=commentary"},
                                     {'M', ""},
                                     {'T', "Looking."},
                                     {'E', ""},
                                     {'S', ""},
                                     {'T', "assistant to=get_weather"},
                                     {'M', ""},
                                     {'T', "<c>"}};
    check("text, then a call", upd, N(upd), "", "Looking.{<c>}");
    /* a header too long to keep: text, not lost */
    static const struct tok longh[] = {
        {'T', " to=a_very_long_tool_name_that_goes_on_and_on_and_on_and_on"},
        {'T', "_and_on"},
        {'M', ""},
        {'T', "x"}};
    check("a long header", longh, N(longh), "", "{x}");
    /* ---- gpt-oss's replies, by channel ---- */
    by_channel = 1;
    static const struct tok oai[] = {{'T', "<|channel|>"},
                                     {'T', "analysis"},
                                     {'M', ""},
                                     {'T', "Need"},
                                     {'T', " one."},
                                     {'E', ""},
                                     {'S', ""},
                                     {'T', "assistant"},
                                     {'T', "<|channel|>"},
                                     {'T', "final"},
                                     {'M', ""},
                                     {'T', "Rome"},
                                     {'T', "."}};
    check("channels: reasoning and answer", oai, N(oai), "Need one.", "Rome.");
    static const struct tok fin[] = {
        {'T', "<|channel|>"}, {'T', "final"}, {'M', ""}, {'T', "Rome."}};
    check("channels: the answer alone", fin, N(fin), "", "Rome.");
    /* a call: the recipient after the channel, as the model writes it */
    static const struct tok call[] = {{'T', "<|channel|>"},
                                      {'T', "analysis"},
                                      {'M', ""},
                                      {'T', "call it"},
                                      {'E', ""},
                                      {'S', ""},
                                      {'T', "assistant"},
                                      {'T', "<|channel|>"},
                                      {'T', "comment"},
                                      {'T', "ary"},
                                      {'T', " to"},
                                      {'T', "="},
                                      {'T', "functions"},
                                      {'T', ".get"},
                                      {'T', "_weather"},
                                      {'T', " "},
                                      {'T', "<|constrain|>"},
                                      {'T', "json"},
                                      {'M', ""},
                                      {'T', "{\"city\":"},
                                      {'T', "\"Rome\"}"}};
    check("channels: a call", call, N(call), "call it",
          "{{\"city\":}{\"Rome\"}}");
    if (strcmp(called, "get_weather")) {
        printf("channels: the call's function is \"%s\"\n", called);
        failures++;
    }
    /* ... and before it, as its template writes an earlier call */
    static const struct tok call2[] = {{'T', " to=functions.lookup"},
                                       {'T', "<|channel|>"},
                                       {'T', "commentary json"},
                                       {'M', ""},
                                       {'T', "{}"}};
    check("channels: the recipient first", call2, N(call2), "", "{{}}");
    if (strcmp(called, "lookup")) {
        printf("channels: the function before the channel is \"%s\"\n", called);
        failures++;
    }
    /* a preamble in the commentary channel, to nobody: text; then a final
       message: a paragraph after it */
    static const struct tok pre[] = {{'T', "<|channel|>"},
                                     {'T', "commentary"},
                                     {'M', ""},
                                     {'T', "Looking."},
                                     {'E', ""},
                                     {'S', ""},
                                     {'T', "assistant"},
                                     {'T', "<|channel|>"},
                                     {'T', "final"},
                                     {'M', ""},
                                     {'T', "Done."}};
    check("channels: a preamble", pre, N(pre), "", "Looking.|Done.");
    /* the word analysis in a function's name is not the channel */
    static const struct tok an[] = {{'T', "<|channel|>"},
                                    {'T', "commentary to=functions.analysis"},
                                    {'M', ""},
                                    {'T', "{}"}};
    check("channels: a function named analysis", an, N(an), "", "{{}}");
    by_channel = 0;
    printf("test_recipient: %s\n", failures ? "FAILED" : "ok");
    return failures ? 1 : 0;
}
