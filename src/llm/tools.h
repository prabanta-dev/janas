/* SPDX-License-Identifier: GPL-3.0-or-later
   Copyright (C) 2026 Maurizio Cammalleri */
/*
 * tools.h - the tools a model may call, in the words of its chat template.
 *
 * The Qwen models speak one of three dialects, told apart by their
 * templates:
 * - JSON (Qwen3, Qwen3-Next): the tools listed as JSON in the system
 *   message, a call written as <tool_call>{"name": ..., "arguments": ...}
 *   </tool_call>;
 * - XML (Qwen3.5, Qwen3.6): the tools as JSON, a call as
 *   <tool_call><function=name><parameter=key>value</parameter>...;
 * - XML_CODER (Qwen3-Coder): calls as XML, and the tools described in XML
 *   too, under a system message of its own when there is none.
 * <tool_call> and </tool_call> are special tokens of the vocabulary; the
 * rest is text. Texts made here carry the markers as text, and whoever turns
 * them into tokens turns the markers into their ids.
 */
#ifndef JANAS_LLM_TOOLS_H
#define JANAS_LLM_TOOLS_H

#include <stddef.h>
#include <stdint.h>

#include "grammar.h"
#include "json.h"
#include "schema.h"

enum janas_tool_dialect {
    JANAS_TOOLS_NONE,
    JANAS_TOOLS_JSON,
    JANAS_TOOLS_XML,
    JANAS_TOOLS_XML_CODER,
    /* Gemma 4: <|tool>declaration:f{...}<tool|> in the system turn, calls
       <|tool_call>call:f{key:value,...}<tool_call|>, strings between <|"|>
       tokens, answers <|tool_response>response:f{value:...}<tool_response|>
       inside the model's own turn */
    JANAS_TOOLS_GEMMA,
    /* DeepSeek-V4's DSML: the tools as JSON lines under "## Tools" in the
       system message, calls in a <｜DSML｜tool_calls> block of
       <｜DSML｜invoke name="f"> with <｜DSML｜parameter name="k"
       string="true|false"> each, answers <tool_result>...</tool_result> in
       a user turn. ｜DSML｜ is a token of its own, the rest text */
    JANAS_TOOLS_DSML,
    /* Inkling-2-Mini: the tools as a JSON array (keys sorted, no spaces)
       in a system message of their own, <|message_system|>tool_declare
       <|content_xml|>[...]; each call a message of the model's,
       <|message_model|>f<|content_invoke_tool_json|>{"name":"f","args":
       {...}}<|end_message|>; each answer a message of the tool's,
       <|message_tool|>f<|content_text|>...<|end_message|>. The marks are
       tokens of their own, written by the caller (api_chat.c, api_load.c) */
    JANAS_TOOLS_INK,
    /* Muse-Glimmer: the tools and the earlier calls written by its chat
       template alone; a call is a message of the model's to the function,
       "<|start|>assistant to=f<|message|>", holding
       <atem:function_calls><atem:invoke name="f"><atem:parameter name="k">
       value</atem:parameter>...</atem:invoke></atem:function_calls>, strings
       and scalars as they are, lists and objects as JSON; one call a
       message. All of it text, read as the reply goes, without a grammar */
    JANAS_TOOLS_ATEM,
    /* Mistral's (NemoChonk): the tools, the earlier calls and their answers
       written by its chat template alone ([AVAILABLE_TOOLS][...]
       [/AVAILABLE_TOOLS], [TOOL_RESULTS]...[/TOOL_RESULTS]); a call is
       [TOOL_CALLS]f[ARGS]{...}, its arguments a JSON object, one call
       after the other, the last ended by the reply's end. [TOOL_CALLS] and
       [ARGS] are tokens of their own; read as the reply goes, without a
       grammar */
    JANAS_TOOLS_MISTRAL,
    /* MiniCPM5: the tools, the earlier calls and their answers written by
       its chat template alone; a call is <function name="f"><param
       name="k">value</param>...</function>, a value with <, & or a new
       line inside <![CDATA[...]]>, strings and scalars as they are, lists
       and objects as JSON. <function, </function>, <param and </param> are
       tokens of their own: the first two open and close a call; read as
       the reply goes, without a grammar */
    JANAS_TOOLS_CPM,
    /* Spark-X: the tools, the earlier calls and their answers written by
       its chat template alone; a call is <tool_call>f<arg_key>k</arg_key>
       <arg_value>value</arg_value>...</tool_call>, a string as it is,
       anything else as JSON. The six marks are tokens of their own; read
       as the reply goes, without a grammar */
    JANAS_TOOLS_ARGKV,
    /* LFM2 and LFM2.5: the tools, the earlier calls and their answers
       written by the chat template alone; the calls of a reply are one
       Python list between two tokens, <|tool_call_start|>[f(a='x', n=3),
       g()]<|tool_call_end|> - a string in single quotes with backslash
       escapes, a list or a mapping as JSON, anything else as Python writes
       it (True, False, None, numbers). Read as the reply goes, without a
       grammar (janas_tools_pylist_next) */
    JANAS_TOOLS_PYLIST,
    /* gpt-oss's: the tools, the earlier calls and their answers written
       by its chat template alone (a TypeScript namespace "functions" in
       the developer message); a call is a message of the model's to
       "functions.f", its body the arguments as a JSON object, ended by
       <|call|>. Read as the reply goes, without a grammar: the name from
       the message's header (recipient.h), then the body as
       "f\n{...}" (janas_tools_parse) */
    JANAS_TOOLS_HARMONY,
    /* Phi-4-mini's: the tools are a JSON list of functions (name,
       description, parameters) in the system message, which its template
       writes between <|tool|> and <|/tool|> from the message's own
       "tools" (api_template.c gives it, and a system message where the
       conversation has none); the calls of a reply are a JSON list of
       {"name": f, "arguments": {...}} between the tokens <|tool_call|> and
       <|/tool_call|>, written again as the message's text in the turns
       after; an answer is a message of the role "tool". Read as the reply
       goes, without a grammar (janas_tools_jsonlist_next) */
    JANAS_TOOLS_PHI,
};

/* The dialect of a chat template (NONE when it has no tools). */
enum janas_tool_dialect janas_tools_dialect(const char *tmpl);

/* Tool definitions, as OpenAI's API gives them: an array of
   {"type": "function", "function": {...}}, or of the functions alone. */
struct janas_toolset;

struct janas_toolset *janas_toolset_parse(const char *json, size_t n, char *err,
                                          size_t err_len);
void janas_toolset_free(struct janas_toolset *t);
uint32_t janas_toolset_count(const struct janas_toolset *t);
/* The index of the function called name, or -1. */
int janas_toolset_find(const struct janas_toolset *t, const char *name,
                       size_t n);

/* The system message's content when there are tools: sys (NULL for none)
   with the tools, as the dialect's template writes them. */
/* Text that is data, not markup, put into out between U+E000 and U+E001
   (any of those in it dropped): janas_api_add_markup leaves it text */
void janas_tools_plain(struct janas_buf *out, const char *s, size_t n);
void janas_tools_system(struct janas_buf *out, enum janas_tool_dialect d,
                        const struct janas_toolset *t, const char *sys,
                        size_t sys_n);

/* A call made in an earlier turn: its name and its arguments (JSON text). */
struct janas_tool_call {
    const char *name, *args;
    size_t name_n, args_n;
};

/* Inkling: a call's body as its template writes it,
   {"name":"f","args":{...}} - the arguments' keys sorted, no spaces. */
void janas_tools_ink_call(struct janas_buf *out,
                          const struct janas_tool_call *call);

/* An assistant message with calls, after the role: its content, then each
   call as the dialect writes it. */
void janas_tools_assistant(struct janas_buf *out, enum janas_tool_dialect d,
                           const char *content, size_t n,
                           const struct janas_tool_call *calls, size_t n_calls);

/*
 * A call the model wrote, from what came between <tool_call> and
 * </tool_call>, into its name and its arguments as a JSON object. Returns 0,
 * or -1 when it is no call.
 */
int janas_tools_parse(enum janas_tool_dialect d, const struct janas_toolset *t,
                      const char *body, size_t n, struct janas_buf *name,
                      struct janas_buf *args);

/*
 * Phi's list of calls, one call at a time: s (n bytes) is what stands
 * between the two tokens - a JSON list of {"name", "arguments"}, or one
 * such object - and *at the call to read (0 at first; moved to the next).
 * 1 with the call's name and its arguments as a JSON object, 0 at the
 * list's end, -1 when what is there is no such list or names a function
 * not offered.
 */
int janas_tools_jsonlist_next(const struct janas_toolset *t, const char *s,
                              size_t n, size_t *at, struct janas_buf *name,
                              struct janas_buf *args);

/*
 * LFM2's list of calls, one call at a time: s (n bytes) is what stands
 * between the two tokens, *at where to go on from (0 at first; moved past
 * the call read). 1 with the call's name and its arguments as a JSON
 * object, 0 at the list's end, -1 when what is there is no such list or
 * names a function not offered.
 */
int janas_tools_pylist_next(const struct janas_toolset *t, const char *s,
                            size_t n, size_t *at, struct janas_buf *name,
                            struct janas_buf *args);

/*
 * A rule for the body of a call and its closing token, `close`: any of the
 * functions (only < 0) or function `only`, with arguments valid against its
 * parameters.
 */
/* Gemma 4's call rule: the quote token <|"|> too. */
uint32_t janas_tools_rule_gemma(struct janas_gbuild *b,
                                const struct janas_toolset *t, int only,
                                const char *prefix, size_t prefix_n,
                                int32_t close, int32_t quote);

/* Gemma 4: a tool's answer as its template writes it, without the opening
   <|tool_response> (the model's stop token, already in the sequence, or
   written by the caller): response:name{value:<|"|>text<|"|>}<tool_response|>
   - the text as it is, JSON or not, as the template quotes a message's
   content. */
void janas_tools_gemma_response(struct janas_buf *out, const char *name,
                                size_t name_n, const char *text, size_t n);

/* With prefix (prefix_n bytes, 0: none), only the functions whose names
   begin with it - all of them where none does. */
uint32_t janas_tools_rule(struct janas_gbuild *b, struct janas_jsg *j,
                          enum janas_tool_dialect d,
                          const struct janas_toolset *t, int only,
                          const char *prefix, size_t prefix_n, int32_t close);

#endif
