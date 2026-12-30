/* SPDX-License-Identifier: GPL-3.0-or-later
   Copyright (C) 2026 Maurizio Cammalleri */
/*
 * test_recipient.c - a reply of messages with a recipient (Muse-Glimmer's):
 * the message to "self" is reasoning, those to "user" and "commentary" are
 * text with a blank line between two of them, the marks and the headers are
 * neither; a recipient whose name only begins with "self" is not it.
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
static void run(const struct tok *t, size_t n, char *think, char *text)
{
    struct janas_rcp r;
    janas_rcp_begin(&r);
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
    printf("test_recipient: %s\n", failures ? "FAILED" : "ok");
    return failures ? 1 : 0;
}
