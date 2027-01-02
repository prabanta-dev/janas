/* SPDX-License-Identifier: GPL-3.0-or-later
   Copyright (C) 2026 Maurizio Cammalleri */
/*
 * api.c - the public API (include/janas/llm.h): the model and its tokens;
 * the chat is in api_chat.c and api_reply.c.
 *
 * Chat formats are recognized from the model's own chat template (metadata
 * tokenizer.chat_template) and its special tokens; each format says how a
 * message is framed. A message is turned into tokens the way the rendered
 * conversation would be: the format's special tokens as ids, the text
 * between them tokenized as one run (so the user's text never produces
 * special tokens).
 */
#include "janas/llm.h"

#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>

#include "common/devices.h"
#include "common/npu.h"
#include "common/sysinfo.h"
#include "llm/arch.h"
#include "llm/attention.h"
#include "llm/expert_cache.h"
#include "llm/generate.h"
#include "llm/gpu.h"
#include "llm/jns.h"
#include "llm/kv_format.h"
#include "llm/model.h"
#include "llm/quant.h"
#include "llm/tokenizer.h"
#include "llm/chat.h"
#include "llm/vision.h"
#include "llm/metrics.h"

static _Thread_local char last_error[256];

int32_t janas_api_fail(int32_t code, const char *fmt, ...)
{
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(last_error, sizeof(last_error), fmt, ap);
    va_end(ap);
    return code;
}

double janas_api_now(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + 1e-9 * (double)ts.tv_nsec;
}

int32_t janas_llm_abi_version(void)
{
    return JANAS_LLM_ABI_VERSION;
}

const char *janas_llm_last_error(void)
{
    return last_error;
}

/* For tools built with the library (janas-bench): the objects behind a
   handle. Not part of the public API. */
struct janas_llm_model *janas_llm_internal_model(janas_llm *llm)
{
    return llm->m;
}

struct janas_tokenizer *janas_llm_internal_tokenizer(janas_llm *llm)
{
    return llm->tok;
}

/* The power mode in effect: eco only when asked for - auto no longer
   follows the power source, which would override the user's own energy
   settings (4 Dec 2026) */
void janas_api_apply_mode(janas_llm *llm)
{
    int eco = llm->mode == JANAS_LLM_MODE_ECO;
    janas_llm_model_set_eco(llm->m, eco || !llm->gpu_wanted);
}

void janas_llm_params_default(struct janas_llm_params *p)
{
    memset(p, 0, sizeof(*p));
    p->size = sizeof(*p);
    p->n_ctx = 16384;
}

static uint64_t file_size(const char *path)
{
    struct stat st;
    return stat(path, &st) == 0 ? (uint64_t)st.st_size : 0;
}

/* The words a template puts at the top of the system message while the
   model reasons, at the effort it takes when none is asked for, into
   llm->think_note; empty where it has none. Qwen3.8's:
     {%- set resolved_reasoning_effort = reasoning_effort|default('xhigh') %}
     ...
     {%- if resolved_reasoning_effort == 'xhigh' %}
         {%- set reasoning_instructions = 'Reasoning effort is set to ...' %}
   read from the template rather than written here, so that another
   model's words, or another default, are its own. */
static void find_think_note(janas_llm *llm, const char *tmpl)
{
    static const char DEF[] = "reasoning_effort|default('",
                      SET[] = "set reasoning_instructions = '";
    llm->think_note[0] = 0;
    const char *d = strstr(tmpl, DEF);
    if (!d)
        return;
    d += sizeof DEF - 1;
    const char *e = strchr(d, '\'');
    if (!e || e - d > 32)
        return;
    char key[64];
    snprintf(key, sizeof key, "== '%.*s' %%}", (int)(e - d), d);
    const char *k = strstr(tmpl, key);
    const char *s = k ? strstr(k, SET) : NULL;
    if (!s)
        return;
    s += sizeof SET - 1;
    const char *q = strchr(s, '\'');
    if (!q || (size_t)(q - s) >= sizeof llm->think_note ||
        memchr(s, '\\', (size_t)(q - s)))
        return; /* too long, or escaped: left out rather than cut */
    memcpy(llm->think_note, s, (size_t)(q - s));
    llm->think_note[q - s] = 0;
}

/* The system message a ChatML template writes by itself when the
   conversation has none: the literal after <|im_start|>system\n, up to
   <|im_end|>, where it is plain text. */
static void find_sys_default(janas_llm *llm, const char *tmpl)
{
    static const char OPEN[] = "<|im_start|>system\\n", CLOSE[] = "<|im_end|>";
    llm->sys_default[0] = 0;
    for (const char *s = strstr(tmpl, OPEN); s; s = strstr(s, OPEN)) {
        s += sizeof OPEN - 1;
        const char *e = strstr(s, CLOSE);
        if (!e || e == s || (size_t)(e - s) >= sizeof llm->sys_default)
            continue;
        size_t n = (size_t)(e - s), i = 0;
        while (i < n && s[i] != '\'' && s[i] != '"' && s[i] != '\\' &&
               s[i] != '{' && s[i] != '\n')
            i++;
        if (i < n)
            continue; /* not one literal: built of other things */
        memcpy(llm->sys_default, s, n);
        llm->sys_default[n] = 0;
        return;
    }
}

/* Recognizes the chat format from the template in tmpl; returns 0 or an
   error code. */
/* a token that ends a reply, once, while there is room (the model's file
   says which: never past the list) */
static void add_stop(janas_llm *llm, int32_t t)
{
    if (t >= 0 && llm->n_stop < JANAS_GEN_MAX_STOP &&
        !janas_api_is_stop(llm, t))
        llm->stop[llm->n_stop++] = t;
}

int janas_api_file_stops(const struct janas_jns *j, int32_t *out, int cap)
{
    uint64_t t, n = 0;
    int k = 0;
    for (uint64_t i = 0;
         k < cap && janas_jns_meta_uint_at(j, "tokenizer.ggml.eog_token_ids", i,
                                           &t, &n) == 0;
         i++)
        if (t <= INT32_MAX)
            out[k++] = (int32_t)t;
    return k;
}

/*
 * Replies made of messages with a recipient (chat.h, rcp_start), where a
 * family with no format of its own has a template that writes them and the
 * vocabulary has the three marks: Muse-Glimmer's. Elsewhere none.
 */
static void find_recipients(janas_llm *llm, const char *tmpl)
{
    llm->rcp_start = llm->rcp_message = llm->rcp_eom = -1;
    llm->rcp_channels = 0;
    if (llm->format == FORMAT_OTHER && strstr(tmpl, "<|channel|>analysis") &&
        strstr(tmpl, "<|channel|>final<|message|>")) {
        /* gpt-oss: messages by channel, ended by <|end|>; a call's by
           <|call|>, where the reply stops as at <|return|> */
        int32_t start = janas_tokenizer_find(llm->tok, "<|start|>"),
                message = janas_tokenizer_find(llm->tok, "<|message|>"),
                end = janas_tokenizer_find(llm->tok, "<|end|>"),
                call = janas_tokenizer_find(llm->tok, "<|call|>");
        if (start < 0 || message < 0 || end < 0)
            return;
        llm->rcp_start = start;
        llm->rcp_message = message;
        llm->rcp_eom = end;
        llm->rcp_channels = 1;
        add_stop(llm, janas_tokenizer_find(llm->tok, "<|return|>"));
        if (call >= 0 && strstr(tmpl, "<|call|>")) {
            add_stop(llm, call);
            llm->tools = JANAS_TOOLS_HARMONY;
        }
        return;
    }
    if (llm->format != FORMAT_OTHER ||
        !strstr(tmpl, "<|start|>assistant to=self<|message|>") ||
        !strstr(tmpl, "<|eom|>"))
        return;
    int32_t start = janas_tokenizer_find(llm->tok, "<|start|>"),
            message = janas_tokenizer_find(llm->tok, "<|message|>"),
            eom = janas_tokenizer_find(llm->tok, "<|eom|>");
    if (start < 0 || message < 0 || eom < 0)
        return;
    llm->rcp_start = start;
    llm->rcp_message = message;
    llm->rcp_eom = eom;
    /* its calls: messages to a function, the template writes the rest */
    if (janas_tools_dialect(tmpl) == JANAS_TOOLS_ATEM)
        llm->tools = JANAS_TOOLS_ATEM;
}

static int32_t find_format_in(janas_llm *llm, const struct janas_jns *j,
                              const char *tmpl)
{
    llm->im_start = janas_tokenizer_find(llm->tok, "<|im_start|>");
    llm->im_end = janas_tokenizer_find(llm->tok, "<|im_end|>");
    llm->asst_role = "assistant";
    llm->bos = llm->think_on = llm->hdr_end = -1;
    llm->think_alt[0][0] = llm->think_alt[0][1] = -1;
    llm->think_alt[1][0] = llm->think_alt[1][1] = -1;
    llm->wrap_open = llm->wrap_close = -1;
    llm->quote = llm->decl_open = llm->decl_close = -1;
    int32_t turn_open = janas_tokenizer_find(llm->tok, "<|turn>");
    int32_t turn_close = janas_tokenizer_find(llm->tok, "<turn|>");
    if (turn_open >= 0 && turn_close >= 0 && strstr(tmpl, "<|turn>")) {
        /* Gemma 4: no tools yet (its calls have a syntax of their own) */
        llm->format = FORMAT_GEMMA;
        llm->im_start = turn_open;
        llm->im_end = turn_close;
        llm->asst_role = "model";
        llm->bos = janas_tokenizer_find(llm->tok, "<bos>");
        add_stop(llm, turn_close);
        int32_t eos = janas_tokenizer_find(llm->tok, "<eos>");
        if (eos >= 0)
            add_stop(llm, eos);
        llm->think_open = janas_tokenizer_find(llm->tok, "<|channel>");
        llm->think_close = janas_tokenizer_find(llm->tok, "<channel|>");
        llm->think_on = janas_tokenizer_find(llm->tok, "<|think|>");
        llm->thinker = strstr(tmpl, "enable_thinking") &&
                       llm->think_open >= 0 && llm->think_close >= 0 &&
                       llm->think_on >= 0;
        /* without reasoning the 12B and 26B are given an empty channel;
           E2B and E4B are not, and given one they reason in the reply */
        llm->empty_thought =
            strstr(tmpl, "'<|channel>thought\\n<channel|>'") != NULL;
        /* tools: its own notation (tools.c); a call ends the reply at
           <|tool_response>, which the tools' answers then follow */
        llm->call_open = janas_tokenizer_find(llm->tok, "<|tool_call>");
        llm->call_close = janas_tokenizer_find(llm->tok, "<tool_call|>");
        llm->resp_open = janas_tokenizer_find(llm->tok, "<|tool_response>");
        llm->resp_close = janas_tokenizer_find(llm->tok, "<tool_response|>");
        llm->quote = janas_tokenizer_find(llm->tok, "<|\"|>");
        llm->decl_open = janas_tokenizer_find(llm->tok, "<|tool>");
        llm->decl_close = janas_tokenizer_find(llm->tok, "<tool|>");
        llm->tools = janas_tools_dialect(tmpl);
        if (llm->call_open < 0 || llm->call_close < 0 || llm->resp_open < 0 ||
            llm->resp_close < 0 || llm->quote < 0 || llm->decl_open < 0 ||
            llm->decl_close < 0)
            llm->tools = JANAS_TOOLS_NONE;
        if (llm->tools != JANAS_TOOLS_NONE)
            add_stop(llm, llm->resp_open);
    } else if (janas_tokenizer_find(llm->tok, "<｜User｜>") >= 0 &&
               janas_tokenizer_find(llm->tok, "<｜Assistant｜>") >= 0) {
        /* DeepSeek-V4 (<｜User｜>, <｜Assistant｜>): reasoning, tools */
        llm->format = FORMAT_DEEPSEEK;
        llm->asst_role = "assistant";
        llm->im_start = janas_tokenizer_find(llm->tok, "<｜User｜>");
        llm->hdr_end = janas_tokenizer_find(llm->tok, "<｜Assistant｜>");
        llm->im_end = janas_tokenizer_find(llm->tok, "<｜end▁of▁sentence｜>");
        llm->bos = janas_tokenizer_find(llm->tok, "<｜begin▁of▁sentence｜>");
        if (llm->im_end < 0 || llm->bos < 0)
            return janas_api_fail(JANAS_LLM_EMODEL,
                                  "chat format not supported");
        add_stop(llm, llm->im_end);
        llm->think_open = janas_tokenizer_find(llm->tok, "<think>");
        llm->think_close = janas_tokenizer_find(llm->tok, "</think>");
        llm->thinker = llm->think_open >= 0 && llm->think_close >= 0;
        /* tools: DSML, its marker a token of its own after a "<" */
        llm->call_open = janas_tokenizer_find(llm->tok, "｜DSML｜");
        llm->lt_tok = janas_tokenizer_find(llm->tok, "<");
        llm->call_close = llm->resp_open = llm->resp_close = -1;
        llm->tools = llm->call_open >= 0 && llm->lt_tok >= 0 ? JANAS_TOOLS_DSML
                                                             : JANAS_TOOLS_NONE;
    } else if (janas_tokenizer_find(llm->tok, "<|start_header_id|>") >= 0 &&
               janas_tokenizer_find(llm->tok, "<|end_header_id|>") >= 0 &&
               janas_tokenizer_find(llm->tok, "<|eot_id|>") >= 0 &&
               janas_tokenizer_find(llm->tok, "<|begin_of_text|>") >= 0 &&
               (tmpl[0] == 0 || strstr(tmpl, "<|start_header_id|>"))) {
        /* Llama 3, a base model too: no reasoning, no tools yet */
        llm->format = FORMAT_LLAMA3;
        llm->im_start = janas_tokenizer_find(llm->tok, "<|start_header_id|>");
        llm->hdr_end = janas_tokenizer_find(llm->tok, "<|end_header_id|>");
        llm->im_end = janas_tokenizer_find(llm->tok, "<|eot_id|>");
        llm->bos = janas_tokenizer_find(llm->tok, "<|begin_of_text|>");
        add_stop(llm, llm->im_end);
        int32_t eom = janas_tokenizer_find(llm->tok, "<|eom_id|>");
        if (eom >= 0)
            add_stop(llm, eom);
        llm->think_open = llm->think_close = -1;
        llm->call_open = llm->call_close = -1;
        llm->resp_open = llm->resp_close = -1;
        llm->tools = JANAS_TOOLS_NONE;
    } else if (janas_tokenizer_find(llm->tok, "<|message_user|>") >= 0 &&
               janas_tokenizer_find(llm->tok, "<|content_text|>") >= 0 &&
               janas_tokenizer_find(llm->tok, "<|end_message|>") >= 0 &&
               janas_tokenizer_find(llm->tok,
                                    "<|content_model_end_sampling|>") >= 0 &&
               strstr(tmpl, "<|message_user|>")) {
        /* Inkling-2-Mini: its messages and effort (chat.h) */
        static const char *const roles[4] = {
            "<|message_user|>", "<|message_model|>", "<|message_system|>",
            "<|message_tool|>"};
        llm->format = FORMAT_INKLING;
        for (int i = 0; i < 4; i++)
            llm->ink_role[i] = janas_tokenizer_find(llm->tok, roles[i]);
        llm->ink_text = janas_tokenizer_find(llm->tok, "<|content_text|>");
        llm->ink_endmsg = janas_tokenizer_find(llm->tok, "<|end_message|>");
        llm->asst_role = "assistant";
        llm->im_start = llm->ink_role[0];
        llm->im_end =
            janas_tokenizer_find(llm->tok, "<|content_model_end_sampling|>");
        add_stop(llm, llm->im_end);
        llm->think_open =
            janas_tokenizer_find(llm->tok, "<|content_thinking|>");
        llm->think_close = llm->ink_text;
        llm->thinker = llm->think_open >= 0 &&
                       strstr(tmpl, "Thinking effort level") != NULL;
        /* its calls: <|message_model|>name<|content_invoke_tool_json|>
           {"name":...,"args":{...}}<|end_message|> */
        llm->ink_xml = janas_tokenizer_find(llm->tok, "<|content_xml|>");
        llm->call_open =
            janas_tokenizer_find(llm->tok, "<|content_invoke_tool_json|>");
        llm->call_close = llm->ink_endmsg;
        llm->resp_open = llm->resp_close = -1;
        llm->tools = janas_tools_dialect(tmpl);
        if (llm->tools != JANAS_TOOLS_INK || llm->call_open < 0 ||
            llm->ink_xml < 0 || llm->ink_role[3] < 0)
            llm->tools = JANAS_TOOLS_NONE;
    } else if (llm->im_start >= 0 && llm->im_end >= 0 &&
               (tmpl[0] == 0 || strstr(tmpl, "<|im_start|>"))) {
        llm->format = FORMAT_CHATML;
        add_stop(llm, llm->im_end);
        llm->think_open = janas_tokenizer_find(llm->tok, "<think>");
        llm->think_close = janas_tokenizer_find(llm->tok, "</think>");
        llm->thinker = strstr(tmpl, "enable_thinking") &&
                       llm->think_open >= 0 && llm->think_close >= 0;
        if (llm->thinker)
            find_think_note(llm, tmpl);
        llm->think_kept =
            llm->thinker && strstr(tmpl, "preserve_thinking is undefined or "
                                         "preserve_thinking is true") != NULL;
        /* tools: the template says how calls are written, the vocabulary
           must have the markers as tokens of their own */
        llm->call_open = janas_tokenizer_find(llm->tok, "<tool_call>");
        llm->call_close = janas_tokenizer_find(llm->tok, "</tool_call>");
        llm->resp_open = janas_tokenizer_find(llm->tok, "<tool_response>");
        llm->resp_close = janas_tokenizer_find(llm->tok, "</tool_response>");
        /* ZAYA: the same marks under its maker's name, tokens too */
        if (llm->call_open < 0 && strstr(tmpl, "<zyphra_tool_call>")) {
            llm->call_open =
                janas_tokenizer_find(llm->tok, "<zyphra_tool_call>");
            llm->call_close =
                janas_tokenizer_find(llm->tok, "</zyphra_tool_call>");
            llm->resp_open =
                janas_tokenizer_find(llm->tok, "<zyphra_tool_response>");
            llm->resp_close =
                janas_tokenizer_find(llm->tok, "</zyphra_tool_response>");
        }
        /* LFM2: a list of calls between two tokens of its own */
        if (janas_tools_dialect(tmpl) == JANAS_TOOLS_PYLIST) {
            llm->call_open =
                janas_tokenizer_find(llm->tok, "<|tool_call_start|>");
            llm->call_close =
                janas_tokenizer_find(llm->tok, "<|tool_call_end|>");
        }
        /* MiniCPM5: a call between <function and </function>, tokens */
        if (janas_tools_dialect(tmpl) == JANAS_TOOLS_CPM) {
            llm->call_open = janas_tokenizer_find(llm->tok, "<function");
            llm->call_close = janas_tokenizer_find(llm->tok, "</function>");
        }
        find_sys_default(llm, tmpl);
        llm->tools_braces2 =
            strstr(tmpl, "{{\\\"name\\\": <function-name>") != NULL;
        llm->tools = janas_tools_dialect(tmpl);
        /* the answers' marks are text where the vocabulary has no token
           for them (Qwen2.5), as that model's own template writes them */
        if (llm->call_open < 0 || llm->call_close < 0)
            llm->tools = JANAS_TOOLS_NONE;
    } else if (tmpl[0]) {
        /* a family of its own: its template writes its chats, its end of
           turn ends its replies (below) */
        llm->format = FORMAT_OTHER;
        llm->im_start = llm->im_end = -1;
        llm->think_open = strstr(tmpl, "<think>")
                              ? janas_tokenizer_find(llm->tok, "<think>")
                              : -1;
        llm->think_close = strstr(tmpl, "</think>")
                               ? janas_tokenizer_find(llm->tok, "</think>")
                               : -1;
        /* Mistral's marks (NemoChonk): [THINK] ... [/THINK] */
        if (llm->think_open < 0 && strstr(tmpl, "[THINK]") &&
            strstr(tmpl, "[/THINK]")) {
            llm->think_open = janas_tokenizer_find(llm->tok, "[THINK]");
            llm->think_close = janas_tokenizer_find(llm->tok, "[/THINK]");
        }
        /* K2-Horizon's: three kinds of reasoning, each its own marks, and
           a turn's end of its own name */
        if (llm->think_open < 0 && strstr(tmpl, "<ifm|think>")) {
            static const char *const alt[2][2] = {
                {"<ifm|think_fast>", "</ifm|think_fast>"},
                {"<ifm|think_faster>", "</ifm|think_faster>"}};
            llm->think_open = janas_tokenizer_find(llm->tok, "<ifm|think>");
            llm->think_close = janas_tokenizer_find(llm->tok, "</ifm|think>");
            for (int k = 0; k < 2; k++) {
                int32_t o = janas_tokenizer_find(llm->tok, alt[k][0]),
                        c = janas_tokenizer_find(llm->tok, alt[k][1]);
                if (o >= 0 && c >= 0)
                    llm->think_alt[k][0] = o, llm->think_alt[k][1] = c;
            }
        }
        if (strstr(tmpl, "<|ifm|im_end|>"))
            add_stop(llm, janas_tokenizer_find(llm->tok, "<|ifm|im_end|>"));
        llm->thinker = llm->think_open >= 0 && llm->think_close >= 0 &&
                       (strstr(tmpl, "enable_thinking") ||
                        strstr(tmpl, "reasoning_effort"));
        llm->call_open = llm->call_close = -1;
        llm->resp_open = llm->resp_close = -1;
        llm->tools = JANAS_TOOLS_NONE;
        /* Spark-X's calls: a name, then keys and values between marks, all
           tokens; the template writes the tools and the answers */
        if (janas_tools_dialect(tmpl) == JANAS_TOOLS_ARGKV) {
            /* (K2-Horizon's marks say whose they are, and its calls stand
               in a block between two more) */
            int ifm = strstr(tmpl, "<ifm|arg_key>") != NULL;
            llm->call_open = janas_tokenizer_find(
                llm->tok, ifm ? "<ifm|tool_call>" : "<tool_call>");
            llm->call_close = janas_tokenizer_find(
                llm->tok, ifm ? "</ifm|tool_call>" : "</tool_call>");
            if (llm->call_open >= 0 && llm->call_close >= 0)
                llm->tools = JANAS_TOOLS_ARGKV;
            else
                llm->call_open = llm->call_close = -1;
            if (ifm && llm->tools == JANAS_TOOLS_ARGKV) {
                llm->wrap_open =
                    janas_tokenizer_find(llm->tok, "<ifm|tool_calls>");
                llm->wrap_close =
                    janas_tokenizer_find(llm->tok, "</ifm|tool_calls>");
            }
            /* Hunyuan v3's block of calls, its marks plain */
            if (!ifm && llm->tools == JANAS_TOOLS_ARGKV &&
                strstr(tmpl, "'<tool_calls>'") &&
                strstr(tmpl, "'</tool_calls>'")) {
                llm->wrap_open = janas_tokenizer_find(llm->tok, "<tool_calls>");
                llm->wrap_close =
                    janas_tokenizer_find(llm->tok, "</tool_calls>");
            }
        }
        /* Aion's calls: Qwen3's JSON between marks of its own, tokens;
           the template writes the tools and the answers */
        if (strstr(tmpl, "<|tool_call|>") && strstr(tmpl, "<|/tool_call|>")) {
            llm->call_open = janas_tokenizer_find(llm->tok, "<|tool_call|>");
            llm->call_close = janas_tokenizer_find(llm->tok, "<|/tool_call|>");
            if (llm->call_open >= 0 && llm->call_close >= 0)
                llm->tools = JANAS_TOOLS_JSON;
            else
                llm->call_open = llm->call_close = -1;
        }
        /* Phi's calls: a JSON list between two tokens; the template
           writes the tools from the system message */
        if (janas_tools_dialect(tmpl) == JANAS_TOOLS_PHI) {
            llm->call_open = janas_tokenizer_find(llm->tok, "<|tool_call|>");
            llm->call_close = janas_tokenizer_find(llm->tok, "<|/tool_call|>");
            if (llm->call_open >= 0 && llm->call_close >= 0)
                llm->tools = JANAS_TOOLS_PHI;
            else
                llm->call_open = llm->call_close = -1;
        }
        /* Mistral's calls (NemoChonk): [TOOL_CALLS]f[ARGS]{...}, its two
           marks tokens; the template writes the tools and the answers */
        if (janas_tools_dialect(tmpl) == JANAS_TOOLS_MISTRAL &&
            janas_tokenizer_find(llm->tok, "[ARGS]") >= 0) {
            llm->call_open = janas_tokenizer_find(llm->tok, "[TOOL_CALLS]");
            if (llm->call_open >= 0)
                llm->tools = JANAS_TOOLS_MISTRAL;
        }
    } else {
        return janas_api_fail(JANAS_LLM_EMODEL,
                              "chat format not supported, and the model's "
                              "file has no chat template");
    }
    find_recipients(llm, tmpl);
    uint32_t cs;
    llm->clean_spaces =
        janas_jns_meta_u32(j, "tokenizer.ggml.clean_spaces", &cs) == 0 && cs;
    /* the ends of a turn the file names (llama.cpp's converter writes them
       from the tokenizer's config): the reply stops at them too */
    uint32_t endt;
    if (janas_jns_meta_u32(j, "tokenizer.ggml.eot_token_id", &endt) == 0 &&
        endt <= INT32_MAX)
        add_stop(llm, (int32_t)endt);
    /* not where a message's end is not the reply's (find_recipients) */
    if (janas_jns_meta_u32(j, "tokenizer.ggml.eom_token_id", &endt) == 0 &&
        endt <= INT32_MAX && (int32_t)endt != llm->rcp_eom)
        add_stop(llm, (int32_t)endt);
    /* Gemma 3's files name no end of a turn: the mark its template closes
       every turn with is one (llama.cpp takes it by its name too) */
    if (llm->format == FORMAT_OTHER && strstr(tmpl, "<end_of_turn>"))
        add_stop(llm, janas_tokenizer_find(llm->tok, "<end_of_turn>"));
    /* ... and the list of them, where the file has one */
    int32_t eog[JANAS_GEN_MAX_STOP];
    int n_eog = janas_api_file_stops(j, eog, JANAS_GEN_MAX_STOP);
    for (int i = 0; i < n_eog; i++)
        add_stop(llm, eog[i]);
    /* an embedding model: how its states make one vector */
    char arch[32] = "", key[96];
    uint32_t v;
    janas_jns_meta_str(j, "general.architecture", arch, sizeof(arch));
    snprintf(key, sizeof(key), "%.32s.pooling_type", arch);
    if (janas_jns_meta_u32(j, key, &v) == 0)
        llm->pooling = v;
    if (janas_jns_meta_u32(j, "tokenizer.ggml.add_eos_token", &v) == 0)
        llm->add_eos = v != 0;
    llm->eos_id = -1;
    uint32_t eos;
    if (janas_jns_meta_u32(j, "tokenizer.ggml.eos_token_id", &eos) == 0)
        llm->eos_id = (int32_t)eos;
    if (janas_jns_meta_u32(j, "tokenizer.ggml.eos_token_id", &eos) == 0 &&
        eos <= INT32_MAX)
        add_stop(llm, (int32_t)eos);
    add_stop(llm, janas_tokenizer_find(llm->tok, "<|endoftext|>"));
    return 0;
}

/* The same, reading the template (Gemma 4's: 19 KB) */
static int32_t find_format(janas_llm *llm, const struct janas_jns *j)
{
    size_t cap = (size_t)1 << 17;
    char *tmpl = malloc(cap);
    if (!tmpl)
        return janas_api_fail(JANAS_LLM_ENOMEM, "out of memory");
    if (janas_jns_meta_str(j, "tokenizer.chat_template", tmpl, cap) != 0)
        tmpl[0] = 0;
    int32_t rc = find_format_in(llm, j, tmpl);
    uint32_t bos;
    llm->bos_tok =
        janas_jns_meta_u32(j, "tokenizer.ggml.bos_token_id", &bos) == 0 &&
                bos <= INT32_MAX
            ? (int32_t)bos
            : -1;
    char kind[32] = "";
    uint32_t add_bos = 0;
    janas_jns_meta_str(j, "tokenizer.ggml.model", kind, sizeof(kind));
    janas_jns_meta_u32(j, "tokenizer.ggml.add_bos_token", &add_bos);
    llm->sp_begin = strcmp(kind, "llama") == 0;
    llm->sp_bos = llm->sp_begin && add_bos && llm->bos_tok >= 0;
    if (rc == 0)
        janas_api_template_open(llm, tmpl);
    free(tmpl);
    return rc;
}

/*
 * What a model takes besides its expert cache, from its file's header and
 * metadata, for n_ctx tokens of context: janas_llm_open's estimate, and
 * janas_llm_estimate's, the one same reckoning.
 */
struct mem_need {
    uint64_t resident;        /* the resident weights the engine reads in */
    uint64_t experts;         /* a cache holding every expert slot */
    uint64_t experts_t[4];    /* the same with the experts made over at level 1
                                 (IQ1_M), 2 (IQ2 too) and 3 (IQ3_XXS too),
                                 model_iqt.c; 0 where nothing changes */
    uint64_t kv_token;        /* keys and values a token of context */
    uint32_t kv_len, len_swa; /* their heads' numbers (sliding layers') */
    uint64_t ring_bytes;      /* sliding-window layers' rings, all positions */
    uint32_t ring;            /* their positions */
    uint64_t attn_part;       /* attention's partial results beside the cache */
    uint64_t scratch;         /* a pass's scratch */
    uint64_t npu;   /* the NPU's copies of its matrices (model_npu.c) */
    uint64_t table; /* the per-layer table, read a row at a time unless the
                       memory holds it (janas_llm_options ple_ram) */
};

/*
 * The memory the NPU's copies will take, if an NPU is there to use
 * (JANAS_NPU not 0): its matrices - the resident ones a block's products
 * read, and a dense model's feed-forwards - in INT8, within
 * JANAS_NPU_MAX_MB, times 1.3 for what its driver keeps (measured 0.3-1.3
 * on Meteor Lake, 20 Oct 2026), and 128 MB for the compiler. Taken from the
 * expert cache's share: without it the copies came on top of a cache sized
 * to the memory, and Qwen3-Next-80B ran out of it as the NPU's
 * configurations began. Every type the NPU takes (until 22 Oct 2026 only
 * Q4_K, Q5_K, Q6_K and Q8_0 were counted, and a model of other types,
 * Qwen3.8-Flash-Next's Q2_0, Q3_K and IQ4_XS, would have had its copies on
 * top of the cache), and qwen4exp's bf16 mixes at two bytes a weight
 * (model_hc.c, in FP16 on the NPU).
 */
static uint64_t npu_need(const struct janas_jns *j)
{
    const char *e = getenv("JANAS_NPU");
    if ((e && atoi(e) <= 0) || !janas_npu_available())
        return 0;
    uint64_t n = 0, r0 = j->h.resident_offset, r1 = r0 + j->h.resident_bytes;
    for (uint64_t i = 0; i < j->h.n_tensor; i++) {
        const struct janas_jns_tensor *t = &j->tensors[i];
        int type = (int)t->type;
        /* not the tables (token_embd, and per_layer_token_embd: read a row
           at a time) */
        if (t->n_dims != 2 || t->offset < r0 || t->offset >= r1 ||
            strstr(t->name, "token_embd") || !strcmp(t->name, "output.weight"))
            continue;
        /* bf16: the mixes of the streams and the n-gram layer's value */
        int mix = type == 30 && t->dims[1] >= 64 &&
                  (strstr(t->name, "hc_down") || strstr(t->name, "hc_up") ||
                   strstr(t->name, "ple_value") || strstr(t->name, "indexer"));
        if (mix)
            n += 2 * t->dims[0] * t->dims[1];
        else if (janas_llm_npu_type(type))
            n += t->dims[0] * t->dims[1];
    }
    for (uint32_t l = 0; j->h.n_expert <= 1 && l < j->h.n_layer; l++)
        for (int k = 0; k < 3; k++)
            n += (uint64_t)j->layers[l].m[k].rows * j->layers[l].m[k].cols;
    const char *mb = getenv("JANAS_NPU_MAX_MB");
    uint64_t budget = (uint64_t)(mb && atol(mb) > 0 ? atol(mb) : 4096) << 20;
    if (n > budget)
        n = budget;
    return n ? n / 10 * 13 + ((uint64_t)128 << 20) : 0;
}

/* the bytes a position and KV head takes in the cache of a mode (kv_format.h),
   its heads of len numbers: a key row, a value row and their two scales */
static uint64_t kv_pos(int kv_mode, uint32_t len)
{
    return janas_kv_row_bytes(janas_kv_ktype(kv_mode), len) +
           janas_kv_row_bytes(janas_kv_vtype(kv_mode), len) + 8;
}

/* the mode a model of this family gets without the memory's say: the
   caller's (or JANAS_KV's), else sixteen-bit integers where the family
   wants them (Gemma 4) and eight bits elsewhere */
static int kv_plain(const char *arch, size_t len, int asked)
{
    const char *e = getenv("JANAS_KV");
    int em = janas_kv_mode_parse(e);
    if (em >= 0)
        asked = em;
    const struct janas_arch *a = janas_arch_find(arch, len);
    /* a state of its own format (DeepSeek-V4, Inkling): the loader says
       that a mode asked is not used */
    if (asked != JANAS_KV_AUTO || (a && (a->ds4 || a->ink)))
        return asked;
    return a && a->kv16 ? JANAS_KV_16 : JANAS_KV_8;
}

static void mem_need(const struct janas_jns *j, uint32_t n_ctx, int mtp_file,
                     uint32_t min_block, int kv_mode, struct mem_need *e)
{
    char arch[32] = "";
    janas_jns_meta_str(j, "general.architecture", arch, sizeof(arch));
    uint64_t resident = j->h.resident_bytes, table = 0;
    /* less the per-layer table (Gemma 4's embeddings, Qwen3.8-Flash-Next's
       n-grams), read from the file a row at a time unless the memory holds
       it (janas_llm_open) */
    const struct janas_jns_tensor *ple =
        janas_jns_tensor(j, "per_layer_token_embd.weight");
    if (ple && ple->bytes < resident) {
        resident -= ple->bytes;
        table = ple->bytes;
    }
    /* what the cache would need to hold every slot at once. Not the size of
       the expert region: the cache's slots are all as big as the largest
       (but in LookAtMyQuant's layers, where each expert has a slot of its
       own size class), so where the layers differ (a down matrix in Q6_K in
       one and Q4_K in the next) the region is smaller than the room the
       same slots take in it.
       A dense model is the case that cannot survive the difference - its one
       expert a layer is wanted at every token, in order, so a cache one slot
       short of the layers is a cache that never hits. An MTP block in the
       file with larger experts has slots of its own (expert_cache.h
       create_split), and none is asked of it when the block comes in a
       file of its own (model_load.c). */
    uint32_t n_main = janas_llm_main_layers(j);
    uint64_t experts =
        janas_expert_cache_room(j, mtp_file ? n_main : j->h.n_layer, n_main, 3);
    if (experts < j->h.experts_bytes)
        experts = j->h.experts_bytes;
    /* the experts made over at each level (model_iqt.c): slots of the
       model's layers that large */
    uint64_t experts_t[4] = {0, 0, 0, 0};
    for (int lv = 1; lv <= 3; lv++) {
        uint64_t grow = janas_iqt_slot_grow(j, n_main, lv);
        if (!grow)
            continue;
        struct janas_jns *jw = (struct janas_jns *)j;
        uint64_t was = jw->slot_grow;
        jw->slot_grow = grow;
        experts_t[lv] = janas_expert_cache_room(
            j, mtp_file ? n_main : j->h.n_layer, n_main, 3);
        jw->slot_grow = was;
    }
    /* what a token of context costs: keys and values of the layers that
       have them, in the mode's rows (one byte a number by default) with a
       scale per position and KV head */
    /* a looped model keeps keys and values for every loop */
    uint32_t n_layer = j->h.n_layer * (j->loop_layers ? 1 : janas_jns_loops(j));
    uint32_t kv_heads = 0, kv_len = 0, train = 0;
    char key[96];
    snprintf(key, sizeof(key), "%.32s.attention.head_count_kv", arch);
    janas_jns_meta_u32(j, key, &kv_heads);
    snprintf(key, sizeof(key), "%.32s.attention.key_length", arch);
    if (janas_jns_meta_u32(j, key, &kv_len) != 0) { /* Qwen2: not said */
        uint32_t heads = 0;
        snprintf(key, sizeof(key), "%.32s.attention.head_count", arch);
        if (janas_jns_meta_u32(j, key, &heads) == 0 && heads)
            kv_len = j->h.d_model / heads;
    }
    snprintf(key, sizeof(key), "%.32s.context_length", arch);
    janas_jns_meta_u32(j, key, &train);
    uint64_t kv_token = (uint64_t)n_layer * kv_heads * kv_pos(kv_mode, kv_len);
    /* hybrids that give one count for all layers (Qwen3-Next, Qwen3.5 and
       3.6): only every full_attention_interval-th layer has keys and values
       (see model.c), plus the one of a prediction block. Counted on all of
       them, 262144 tokens of Qwen3-Next-80B took 13.1 GB from the expert
       cache for 3.3 GB of cache, and the engine fell back to four bits and
       eight experts to fit (23 Sep 2026) */
    const struct janas_arch *a = janas_arch_find(arch, sizeof(arch));
    if (a && a->rec != JANAS_REC_NONE) {
        uint32_t interval = 4;
        snprintf(key, sizeof(key), "%.32s.full_attention_interval", arch);
        janas_jns_meta_u32(j, key, &interval);
        if (interval > 0)
            kv_token = (uint64_t)(n_layer / interval + 1) * kv_heads *
                       kv_pos(kv_mode, kv_len);
    }
    /* hybrids say it layer by layer, with nothing where the layer is
       recurrent: those keep a state of fixed size instead of a cache */
    uint64_t n_arr = 0, n_pat = 0;
    const int32_t *per_layer = NULL;
    /* Gemma 4: sliding-window layers with a head size of their own, and an
       attention (its partial results) for each kind of layer */
    const uint8_t *pat = NULL;
    uint32_t len_swa = 0, kv_swa = 0, window = 0;
    /* a sliding-window layer keeps a ring of positions (model_load.c): a
       fixed amount, counted apart from the tokens */
    uint64_t ring_bytes = 0;
    uint32_t ring = 0;
    snprintf(key, sizeof(key), "%.32s.attention.sliding_window", arch);
    if (janas_jns_meta_u32(j, key, &window) == 0 && window) {
        const char *rg = getenv("JANAS_SWA_RING");
        ring = janas_attn_ring_positions(window,
                                         janas_llm_prefill_block(j, min_block));
        if (ring >= n_ctx || (rg && atoi(rg) == 0))
            ring = 0;
    }
    snprintf(key, sizeof(key), "%.32s.attention.sliding_window_pattern", arch);
    if (janas_jns_meta_bytes(j, key, &n_pat, &pat) != 0 || n_pat != n_layer)
        pat = NULL;
    snprintf(key, sizeof(key), "%.32s.attention.key_length_swa", arch);
    janas_jns_meta_u32(j, key, &len_swa);
    /* E2B and E4B: one count of KV heads for both kinds, and the last
       shared_kv_layers layers reading earlier layers' keys and values */
    uint32_t shared = 0;
    snprintf(key, sizeof(key), "%.32s.attention.shared_kv_layers", arch);
    janas_jns_meta_u32(j, key, &shared);
    snprintf(key, sizeof(key), "%.32s.attention.head_count_kv", arch);
    int arr = janas_jns_meta_ints(j, key, &n_arr, &per_layer) == 0 &&
              per_layer && n_arr == n_layer;
    if (arr || (pat && kv_heads)) {
        uint32_t one = kv_heads;
        kv_token = 0;
        for (uint64_t i = 0; i + shared < n_layer; i++) {
            int32_t h = (int32_t)one;
            if (arr)
                memcpy(&h, per_layer + i, sizeof(h));
            uint32_t len = pat && pat[i] && len_swa ? len_swa : kv_len;
            /* keys and values in the mode's rows */
            uint64_t per = h > 0 ? (uint64_t)h * kv_pos(kv_mode, len) : 0;
            if (pat && pat[i] && ring)
                ring_bytes += per * ring;
            else
                kv_token += per;
            if (h > 0 && pat && pat[i])
                kv_swa = (uint32_t)h;
            else if (h > 0 && pat)
                kv_heads = (uint32_t)h;
        }
    }
    /* NVIDIA's Dory 2.0: its attentions are the stars of the pattern, the
       looped block's once a loop (the most loops: a cache the loops share
       needs less, which is not known here) */
    if (a && a->dory) {
        char patn[256] = "";
        uint32_t n_in = 0, n_rec = 0, most = 1, stars = 0;
        snprintf(key, sizeof(key), "%.32s.layer_pattern", arch);
        janas_jns_meta_str(j, key, patn, sizeof(patn));
        snprintf(key, sizeof(key), "%.32s.input_layer_count", arch);
        janas_jns_meta_u32(j, key, &n_in);
        snprintf(key, sizeof(key), "%.32s.recurrent_layer_count", arch);
        janas_jns_meta_u32(j, key, &n_rec);
        snprintf(key, sizeof(key), "%.32s.loop_conditioning.max_loops", arch);
        janas_jns_meta_u32(j, key, &most);
        for (uint32_t i = 0; patn[i]; i++)
            if (patn[i] == '*')
                stars += i >= n_in && i < n_in + n_rec ? most : 1;
        kv_token = (uint64_t)stars * kv_heads * kv_pos(kv_mode, kv_len);
    }
    if (!kv_token || kv_token > (1 << 20))
        kv_token = 64 << 10; /* unsaid or odd: the old bound */
    /* qwen4exp's sparse attention: its indexer keeps every position's key
       at half precision and each block's pooled key at full in every
       attention layer (model_qsa.c) - 4.5 KB a position on
       Qwen3.8-Flash-Next, 1.2 GB at 262,144 tokens, uncounted until 22 Oct
       2026 */
    uint32_t ix_heads = 0, ix_dim = 0;
    snprintf(key, sizeof(key), "%.32s.attention.indexer.head_count", arch);
    if (janas_jns_meta_u32(j, key, &ix_heads) == 0 && ix_heads) {
        snprintf(key, sizeof(key), "%.32s.attention.indexer.key_length", arch);
        janas_jns_meta_u32(j, key, &ix_dim);
        uint64_t ratio = 0;
        snprintf(key, sizeof(key), "%.32s.attention.compress_ratios", arch);
        for (uint32_t l = 0; !ratio && l < n_layer; l++)
            if (janas_jns_meta_uint_at(j, key, l, &ratio, NULL) != 0)
                break;
        uint32_t interval = 1;
        snprintf(key, sizeof(key), "%.32s.full_attention_interval", arch);
        if (a && a->rec != JANAS_REC_NONE &&
            (janas_jns_meta_u32(j, key, &interval) != 0 || interval == 0))
            interval = 4;
        uint64_t n_attn = n_layer / interval;
        if (ratio)
            kv_token += n_attn * ix_dim * 2 + n_attn * ix_dim * 4 / ratio;
    }
    /* and what attention keeps beside the cache, which grows with the
       context as well: uncounted, 262,144 tokens of Qwen3-Next-80B put
       1.08 GB of partial results in the margin left to other programs */
    uint32_t n_head = 0;
    snprintf(key, sizeof(key), "%.32s.attention.head_count", arch);
    janas_jns_meta_u32(j, key, &n_head);
    uint64_t attn_part =
        n_head && kv_heads && kv_len
            ? janas_attn_part_bytes(n_head, kv_heads, kv_len, n_ctx)
            : 0;
    if (pat && n_head && kv_swa && len_swa)
        attn_part += janas_attn_part_bytes(n_head, kv_swa, len_swa,
                                           ring ? ring : n_ctx) +
                     ring_bytes;
    /* and the scratch of a pass, which grows with the prefill block
       (janas_llm_model_max_block): per token, the rows of its experts (gate,
       up, their product, down) and a few rows of the model's width. An
       estimate from the shapes, on the generous side */
    uint32_t embd = 0, ff = 0, k_used = 1;
    snprintf(key, sizeof(key), "%.32s.embedding_length", arch);
    janas_jns_meta_u32(j, key, &embd);
    snprintf(key, sizeof(key), "%.32s.expert_feed_forward_length", arch);
    if (janas_jns_meta_u32(j, key, &ff) != 0) {
        snprintf(key, sizeof(key), "%.32s.feed_forward_length", arch);
        const int32_t *ffs = NULL;
        uint64_t n_ff = 0;
        if (janas_jns_meta_u32(j, key, &ff) != 0 &&
            janas_jns_meta_ints(j, key, &n_ff, &ffs) == 0 && ffs)
            for (uint64_t i = 0; i < n_ff; i++) { /* E2B: the widest */
                int32_t v;
                memcpy(&v, ffs + i, sizeof(v));
                if (v > 0 && (uint32_t)v > ff)
                    ff = (uint32_t)v;
            }
    }
    snprintf(key, sizeof(key), "%.32s.expert_used_count", arch);
    janas_jns_meta_u32(j, key, &k_used);
    uint64_t blk = janas_llm_prefill_block(j, min_block);
    if (blk < 256)
        blk = 256;
    uint64_t scratch =
        blk * (((uint64_t)k_used + 1) * (3ull * ff + embd) + 32ull * embd) *
        sizeof(float);
    /* qwen4exp: a block's residual streams and n-gram rows beside it
       (model_hc.c janas_m_hc_alloc), some seven rows of hc times the width
       a token - 81 MB on Qwen3.8-Flash-Next, uncounted until 22 Oct 2026,
       when the estimate fell 0.27 GiB short of the memory measured */
    uint32_t hc = 0;
    snprintf(key, sizeof(key), "%.32s.hyper_connection.count", arch);
    if (janas_jns_meta_u32(j, key, &hc) == 0 && hc)
        scratch += blk * (8ull * hc * embd + 4ull * embd) * sizeof(float);
    *e = (struct mem_need){
        .resident = resident,
        .experts = experts,
        .experts_t = {0, experts_t[1], experts_t[2], experts_t[3]},
        .kv_token = kv_token,
        .kv_len = kv_len,
        .len_swa = len_swa,
        .ring_bytes = ring_bytes,
        .ring = ring,
        .attn_part = attn_part,
        .scratch = scratch,
        .npu = npu_need(j),
        .table = table};
}

/* What a model needs whatever its expert cache: the resident weights, the
   keys and values of p->n_ctx tokens, the attention's partial results, a
   pass's scratch and the MTP file, which the engine holds whole (its
   experts' cache takes every one), with 256 MiB beside it. */
static uint64_t mem_fixed(const struct mem_need *e,
                          const struct janas_llm_params *p)
{
    uint64_t need = e->resident + (uint64_t)p->n_ctx * e->kv_token +
                    e->attn_part + e->scratch + e->npu;
    if (p->mtp_path)
        need += file_size(p->mtp_path) + ((uint64_t)256 << 20);
    return need;
}

int32_t janas_llm_open(const char *path, const struct janas_llm_params *pp,
                       janas_llm **out)
{
    struct janas_llm_params p;
    janas_llm_params_default(&p);
    if (!path || !out)
        return janas_api_fail(JANAS_LLM_EINVAL, "no path or no output handle");
    double t_open = janas_api_now();
    *out = NULL;
    if (pp) {
        if (pp->size < sizeof(uint32_t) || pp->size > sizeof(p))
            return janas_api_fail(JANAS_LLM_EINVAL, "parameters: unknown size");
        memcpy(&p, pp, pp->size);
        p.size = sizeof(p);
    }
    if (p.n_ctx == 0)
        p.n_ctx = 16384;
    janas_llm *llm = calloc(1, sizeof(*llm));
    if (!llm)
        return janas_api_fail(JANAS_LLM_ENOMEM, "out of memory");
    llm->gpu_wanted = 1; /* wanted unless the caller says otherwise */

    /* the tokenizer and the chat format, from the file's metadata */
    struct janas_jns j;
    char err[256] = "";
    if (janas_jns_open(path, &j, err, sizeof(err)) != 0) {
        free(llm);
        return janas_api_fail(JANAS_LLM_EOPEN, "%s: %s", path, err);
    }
    char kind[64] = "", pre[64] = "", name[96] = "", arch[32] = "";
    janas_jns_meta_str(&j, "tokenizer.ggml.model", kind, sizeof(kind));
    janas_jns_meta_str(&j, "tokenizer.ggml.pre", pre, sizeof(pre));
    janas_jns_meta_str(&j, "general.name", name, sizeof(name));
    janas_jns_meta_str(&j, "general.architecture", arch, sizeof(arch));
    int32_t rc = 0;
    /* byte-level BPE with Qwen's, Llama 3's or DeepSeek's pre-tokenizers,
       or Gemma 4's */
    int known =
        (strcmp(kind, "gpt2") == 0 &&
         (strcmp(pre, "qwen2") == 0 || strcmp(pre, "qwen35") == 0 ||
          /* Hunyuan's is Qwen2's expression (llama.cpp: the same) */
          strcmp(pre, "hunyuan") == 0 || strcmp(pre, "lfm2") == 0 ||
          strcmp(pre, "glm4") == 0 || /* Llama 3's expression */
          strcmp(pre, "granite-docling") == 0 ||
          /* Ling's is Qwen2's expression, written otherwise */
          strcmp(pre, "bailingmoe2") == 0 || strcmp(pre, "qwen4") == 0 ||
          strcmp(pre, "llama-bpe") == 0 || strcmp(pre, "pixtral") == 0 ||
          strcmp(pre, "deepseek-v3") == 0 || strcmp(pre, "joyai-llm") == 0 ||
          strcmp(pre, "hunyuan-dense") == 0 || strcmp(pre, "flint") == 0 ||
          strcmp(pre, "inkling2") == 0 || strcmp(pre, "tekken-num3") == 0 ||
          strcmp(pre, "minicpm5") == 0 || strcmp(pre, "gpt-4o") == 0 ||
          strcmp(pre, "mellum2") == 0 || strcmp(pre, "spark2_5") == 0 ||
          strcmp(pre, "k2-horizon") == 0)) ||
        strcmp(kind, "gemma4") == 0 ||
        /* SentencePiece's own, by scores (tokenizer_spm.h): Nanbeige */
        /* ... and Gemma 3's, with no space before the text */
        (strcmp(kind, "llama") == 0 &&
         (strcmp(arch, "nanbeige") == 0 || strcmp(arch, "gemma3") == 0));
    if (!known)
        rc = janas_api_fail(JANAS_LLM_EMODEL, "tokenizer %s/%s not supported",
                            kind, pre);
    else if (!(llm->tok = janas_tokenizer_create(&j, err, sizeof(err))))
        rc = janas_api_fail(JANAS_LLM_EMODEL, "tokenizer: %s", err);
    else
        rc = find_format(llm, &j);
    if (rc == 0)
        janas_api_read_rec(llm, &j);
    struct mem_need e;
    /* a vision encoder beside it whose pictures attend both ways: the
       prefill block holds a picture whole */
    uint32_t pic_block = janas_api_picture_block(path);
    /* what is left to other programs: the caller's say, or a fifth of the
       memory and at least 2 GiB */
    uint64_t reserve = p.reserve_bytes;
    if (reserve == 0) {
        reserve = janas_mem_total() / 5;
        if (reserve < ((uint64_t)2 << 30))
            reserve = (uint64_t)2 << 30;
    }
    /* the KV cache's numbers: the caller's or JANAS_KV's, else the
       family's (kv_plain) - and where the memory would not hold every
       expert beside an eight-bit cache, values at four bits (K8V4): what
       it saves goes to the experts, which the disk would serve otherwise */
    int kv_mode = kv_plain(arch, sizeof(arch), p.kv_mode);
    mem_need(&j, p.n_ctx, p.mtp_path != NULL, pic_block, kv_mode, &e);
    if (rc == 0 && kv_mode == JANAS_KV_8 && p.cache_bytes == 0 &&
        janas_kv_mode_parse(getenv("JANAS_KV")) < 0 &&
        p.kv_mode == JANAS_KV_AUTO &&
        janas_kv_mode_fits(JANAS_KV_K8V4, e.kv_len) &&
        (!e.len_swa || janas_kv_mode_fits(JANAS_KV_K8V4, e.len_swa)) &&
        /* by the machine's memory, not by what is free when it opens: the
           same command gave another cache, and other replies, on a day
           with a browser open (review of 15 Dec 2026) */
        janas_mem_total() < mem_fixed(&e, &p) + 2 * reserve + e.experts) {
        kv_mode = JANAS_KV_K8V4;
        mem_need(&j, p.n_ctx, p.mtp_path != NULL, pic_block, kv_mode, &e);
        fprintf(stderr, "janas: KV cache k8v4 (values at four bits): the "
                        "memory does not hold every expert beside an "
                        "eight-bit cache\n");
    }
    janas_jns_close(&j);
    if (rc != 0) {
        janas_api_template_close(llm);
        janas_tokenizer_destroy(llm->tok);
        free(llm);
        return rc;
    }

    /* the expert cache takes the free memory, less what the rest needs and
       a fifth of the machine's memory left free: the computer stays usable
       for other programs (a tighter margin pushed the desktop into swap) */
    uint64_t cache = p.cache_bytes;
    int no_npu = 0;
    if (cache == 0) {
        uint64_t avail = janas_mem_available(),
                 need = mem_fixed(&e, &p) + reserve;
        cache = avail > need + ((uint64_t)1 << 30) ? avail - need
                                                   : (uint64_t)1 << 30;
        /*
         * The NPU's copies come out of the cache's share only where the
         * cache still holds every expert without that memory (a dense
         * model's feed-forwards are its experts): elsewhere the cache needs
         * it more. Qwen3.8-27B wrote 1.7 tokens/s with a cache of 10.9 GiB,
         * 5.4 GiB having gone to copies for an NPU the engine then left
         * alone, the GPU reading its prompts faster; it wrote 4.4 without
         * (21 Oct 2026). There the NPU stays off, unless the user asks it
         * to read the prompts (--prompt-on npu).
         */
        if (e.npu && cache < e.experts) {
            char why[96];
            int on =
                janas_devices_mask(getenv("JANAS_PROMPT_ON"), why, sizeof why);
            if (on <= 0 || !(on & (1 << JANAS_DEV_NPU |
                                   1 << (JANAS_DEV_GPU | JANAS_DEV_NPU)))) {
                uint64_t need0 = need - e.npu;
                no_npu = 1;
                cache = avail > need0 + ((uint64_t)1 << 30) ? avail - need0
                                                            : (uint64_t)1 << 30;
            }
        }
        /*
         * The margin for other programs is never given to the cache: the
         * experts that do not fit are read from the disk, which is what the
         * engine is made for. From 1 to 6 Dec 2026 it gave way down to 0.75
         * GiB where only the margin kept every expert out; on the
         * development laptop (30 GB) Qwen4-35B-A3B on the integrated GPU
         * then took a cache of 19.5 GiB, filled at once, the free memory
         * fell to 2.4 GB and other programs were stopped for lack of it.
         */
        if (cache > e.experts)
            cache = e.experts;
    }
    /*
     * The per-layer table in memory where the machine holds it beside a
     * cache of every expert - the experts first: a token reads hundreds of
     * them and a few rows of the table (Qwen3.8-Flash-Next: 480 experts,
     * 16 rows of 90 bytes) - read a row at a time from the file where the
     * memory is short (the development laptop's 30 GB). JANAS_PLE_RAM=1
     * asks for it, the cache giving it the room; 0 never.
     */
    int table_ram = 0;
    if (e.table) {
        const char *pr = getenv("JANAS_PLE_RAM");
        /* the NPU's copies only where it stays on */
        uint64_t avail = janas_mem_available();
        uint64_t need =
            mem_fixed(&e, &p) - (no_npu ? e.npu : 0) + reserve + e.table;
        table_ram = pr ? atoi(pr) > 0
                       : p.cache_bytes == 0 &&
                             avail > need + e.experts + ((uint64_t)1 << 30);
        if (table_ram && p.cache_bytes == 0 && cache + need > avail)
            cache = avail > need + ((uint64_t)1 << 30) ? avail - need
                                                       : (uint64_t)1 << 30;
    }
    /*
     * The experts in the types with a grid made over for the CPU where they
     * are used (model_iqt.c): the same products, 1.5 to 2.9 times as fast,
     * in larger slots (IQ1_M's 36% larger, IQ2's 31-64%, IQ3_XXS's 39%). By
     * itself at the highest level (1 IQ1_M, 2 the IQ2 types too, 3 IQ3_XXS
     * too) at which the memory holds
     * every expert so, beside the rest and the margin for other programs:
     * each is made over once. Where none fits they stay as they are (a slot
     * made over at every read would cost the reading). JANAS_IQ_FAST=0 to 3
     * sets the level.
     */
    int iq_fast = 0;
    if (e.experts_t[1] || e.experts_t[2] || e.experts_t[3]) {
        const char *f = getenv("JANAS_IQ_FAST");
        if (f) {
            iq_fast = atoi(f) < 0 ? 0 : atoi(f) > 3 ? 3 : atoi(f);
        } else if (p.cache_bytes == 0 && cache >= e.experts) {
            uint64_t avail = janas_mem_available(),
                     need = mem_fixed(&e, &p) - (no_npu ? e.npu : 0) +
                            (table_ram ? e.table : 0) + reserve;
            for (int lv = 3; lv >= 1 && !iq_fast; lv--)
                if (e.experts_t[lv] && avail > need + e.experts_t[lv])
                    iq_fast = lv;
        }
        if (iq_fast && p.cache_bytes == 0 && cache >= e.experts) {
            if (e.experts_t[iq_fast] > cache)
                cache = e.experts_t[iq_fast];
        }
    }
    /* the room the experts could have with the margin for other programs
       given too: told to the user where only that margin keeps some of them
       on the disk, never taken */
    uint64_t spare = 0;
    if (p.cache_bytes == 0) {
        uint64_t avail = janas_mem_available(),
                 fixed = mem_fixed(&e, &p) - (no_npu ? e.npu : 0) +
                         (table_ram ? e.table : 0);
        spare = avail > fixed ? avail - fixed : 0;
    }
    /* compute: every usable core (the tuner picks how many per pass);
       I/O: the efficiency cores, or unpinned */
    int ccpus[256], icpus[256], nc = 0, ni = 0;
    int split = janas_cpu_split(ccpus, &nc, icpus, &ni, 256);
    struct janas_cpu_layout lay;
    int have_lay = janas_cpu_layout(NULL, 0, &lay) == 0;
    if (p.mode < JANAS_LLM_MODE_AUTO || p.mode > JANAS_LLM_MODE_MAX)
        p.mode = JANAS_LLM_MODE_AUTO;
    struct janas_llm_options mo = {
        .cache_bytes = cache,
        .n_ctx = p.n_ctx,
        .compute_cpus = have_lay ? lay.cpus : (split >= 0 ? ccpus : NULL),
        .n_compute = have_lay ? lay.n : (split >= 0 ? nc : 4),
        .io_cpus = split > 0 ? icpus : NULL,
        .n_io = split >= 0 ? ni : 4,
        .mtp_path = p.mtp_path,
        /* the GPU is opened unless eco: the tuner decides whether it helps,
           and only what it decides is worth telling the user about */
        .use_gpu = p.mode != JANAS_LLM_MODE_ECO,
        .warm = !p.no_preload,
        .expert_bits = p.expert_bits,
        .attn_scores = p.attn_scores,
        .head_bits = p.head_bits,
        .min_quality = p.min_quality < JANAS_LLM_QUALITY_LOWEST ||
                               p.min_quality > JANAS_LLM_QUALITY_HIGH
                           ? JANAS_LLM_QUALITY_LOW
                           : p.min_quality,
        .no_npu = no_npu,
        .ple_ram = table_ram,
        .min_block = pic_block,
        .no_mtp = p.no_mtp,
        .kv_mode = kv_mode,
        .loops = p.loops > 0 ? (uint32_t)p.loops : 0,
        .loop_cache = p.loop_cache,
        .iq_fast = iq_fast};
    llm->path = strdup(path);
    llm->m = janas_llm_model_load(path, &mo, err, sizeof(err));
    if (!llm->m) {
        janas_api_template_close(llm);
        janas_tokenizer_destroy(llm->tok);
        free(llm);
        return janas_api_fail(JANAS_LLM_EOPEN, "%s: %s", path, err);
    }
    llm->has_mtp = janas_llm_model_has_mtp(llm->m);
    if (p.draft_path) {
        /* the drafting model borrows the target's threads: two pools of
           twenty on twenty cores take the cores from each other */
        struct janas_llm_options dmo = mo;
        dmo.mtp_path = NULL;
        dmo.cache_bytes = 2ull << 30;
        dmo.iq_fast = 0;
        dmo.warm = 0;
        dmo.use_gpu = 0;
        /* the caller's mode, or the draft family's own */
        dmo.kv_mode = p.kv_mode;
        /* a looped model drafts at one loop (Dory 2.0, whose makers draft
           so: "self", the model's own file, drafts for the loops asked) */
        dmo.loops = 1;
        if (strcmp(p.draft_path, "self") == 0)
            p.draft_path = path;
        dmo.shared_compute = janas_llm_model_compute(llm->m);
        llm->draft = janas_llm_model_load(p.draft_path, &dmo, err, sizeof(err));
        if (!llm->draft) {
            janas_llm_model_free(llm->m);
            janas_api_template_close(llm);
            janas_tokenizer_destroy(llm->tok);
            free(llm);
            return janas_api_fail(JANAS_LLM_EOPEN, "%s: %s", p.draft_path, err);
        }
        if (janas_llm_model_n_vocab(llm->draft) !=
            janas_llm_model_n_vocab(llm->m)) {
            uint32_t a = janas_llm_model_n_vocab(llm->m);
            uint32_t b = janas_llm_model_n_vocab(llm->draft);
            janas_llm_model_free(llm->draft);
            janas_llm_model_free(llm->m);
            janas_api_template_close(llm);
            janas_tokenizer_destroy(llm->tok);
            free(llm);
            return janas_api_fail(
                JANAS_LLM_EOPEN,
                "%s: a drafting model must share the vocabulary "
                "(%u tokens against %u)",
                p.draft_path, b, a);
        }
    }
    llm->mode = p.mode;
    janas_api_apply_mode(llm);
    snprintf(llm->name, sizeof(llm->name), "%s", name);
    llm->n_ctx = janas_llm_model_n_ctx(llm->m); /* capped at what it knows */
    p.n_ctx = llm->n_ctx;
    /* where the model is: all in memory once the background filling is
       over, or how much of it is read from the disk as it is needed */
    char warm[256] = "";
    uint64_t warm_n = janas_llm_model_warm(llm->m, NULL), held = 0, all = 0;
    if (janas_llm_model_in_memory(llm->m, &held, &all)) {
        snprintf(warm, sizeof(warm),
                 ", the whole model in memory (%.1f GB)%s%s",
                 (double)(e.resident + all) / 1e9,
                 janas_llm_model_iqt(llm->m)
                     ? ", its IQ experts made over for the CPU"
                     : "",
                 warm_n ? ", loading in the background" : "");
    } else {
        int n = snprintf(warm, sizeof(warm),
                         ", experts %.1f of %.1f GB in memory, the rest read "
                         "from the disk as needed",
                         (double)held / 1e9, (double)all / 1e9);
        if (warm_n && n >= 0 && (size_t)n < sizeof(warm))
            n += snprintf(warm + n, sizeof(warm) - (size_t)n,
                          ", %llu experts loading in the background",
                          (unsigned long long)warm_n);
        /* with that room the down matrix keeps every bit where it can
           (model_load.c): its room counted where the spare memory has it */
        uint64_t room = spare >= e.experts ? e.experts : spare >= all ? all : 0;
        if (room > cache && n >= 0 && (size_t)n < sizeof(warm))
            snprintf(warm + n, sizeof(warm) - (size_t)n,
                     "; it would fit in memory with %.1f GB more: the "
                     "margin for other programs is kept (--reserve to "
                     "change it)",
                     (double)(room - cache) / 1e9);
    }
    char bits[192] = "";
    int nb = janas_llm_model_expert_bits(llm->m);
    uint32_t most = 0, used = janas_llm_model_experts(llm->m, &most);
    int w = 0;
    if (nb != 6)
        w = snprintf(bits, sizeof(bits), ", down matrix at %d bits%s", nb,
                     janas_llm_model_expert_bits_auto(llm->m) ? " (memory)"
                                                              : "");
    if (used < most && w >= 0 && (size_t)w < sizeof(bits))
        w += snprintf(bits + w, sizeof(bits) - (size_t)w,
                      ", %u experts per token", used);
    if (janas_llm_model_miss_skip(llm->m) > 0 && w >= 0 &&
        (size_t)w < sizeof(bits))
        w += snprintf(bits + w, sizeof(bits) - (size_t)w,
                      ", light experts not in RAM left out%s",
                      janas_llm_model_experts_auto(llm->m) ? " (memory)" : "");
    uint64_t d0, d1;
    janas_llm_model_head_requant(llm->m, &d0, &d1);
    if (d0 && w >= 0 && (size_t)w < sizeof(bits))
        w += snprintf(bits + w, sizeof(bits) - (size_t)w,
                      ", output head at 4 bits (%.0f -> %.0f MB)", d0 / 1e6,
                      d1 / 1e6);
    const char *hq = janas_llm_model_hc_quant(llm->m, &d0, &d1);
    if (hq && w >= 0 && (size_t)w < sizeof(bits))
        w += snprintf(bits + w, sizeof(bits) - (size_t)w,
                      ", mixes of the streams %s (%.0f -> %.0f MB)", hq,
                      d0 / 1e6, d1 / 1e6);
    int h16 = janas_llm_model_head16(llm->m, &d0, &d1);
    if (h16 && w >= 0 && (size_t)w < sizeof(bits))
        snprintf(bits + w, sizeof(bits) - (size_t)w,
                 ", output head %s read as Q8_0 (%.0f -> %.0f MB)",
                 h16 == 30 ? "BF16" : "F16", d0 / 1e6, d1 / 1e6);
    llm->cache_bytes = cache;
    llm->reserve_bytes = reserve;
    llm->kv_token = e.kv_token;
    llm->kv_ring = e.ring;
    llm->kv_ring_token = e.ring ? e.ring_bytes / e.ring : 0;
    llm->n_compute = mo.n_compute;
    snprintf(llm->arch, sizeof(llm->arch), "%s", arch);
    snprintf(llm->bits, sizeof(llm->bits), "%s", bits);
    snprintf(llm->warm, sizeof(llm->warm), "%s", warm);
    *out = llm;
    janas_metrics_open(llm, janas_api_now() - t_open);
    return JANAS_LLM_OK;
}

int32_t janas_llm_estimate(const char *path, const struct janas_llm_params *pp,
                           uint64_t *fixed, uint64_t *experts)
{
    struct janas_llm_params p;
    janas_llm_params_default(&p);
    if (!path)
        return janas_api_fail(JANAS_LLM_EINVAL, "no path");
    if (pp) {
        if (pp->size < sizeof(uint32_t) || pp->size > sizeof(p))
            return janas_api_fail(JANAS_LLM_EINVAL, "parameters: unknown size");
        memcpy(&p, pp, pp->size);
        p.size = sizeof(p);
    }
    if (p.n_ctx == 0)
        p.n_ctx = 16384;
    struct janas_jns j;
    char err[256] = "";
    if (janas_jns_open(path, &j, err, sizeof(err)) != 0)
        return janas_api_fail(JANAS_LLM_EOPEN, "%s: %s", path, err);
    struct mem_need e;
    /* a vision encoder beside it whose pictures attend both ways: the
       prefill block holds a picture whole */
    uint32_t pic_block = janas_api_picture_block(path);
    char arch[32] = "";
    janas_jns_meta_str(&j, "general.architecture", arch, sizeof(arch));
    mem_need(&j, p.n_ctx, p.mtp_path != NULL, pic_block,
             kv_plain(arch, sizeof(arch), p.kv_mode), &e);
    janas_jns_close(&j);
    if (fixed)
        *fixed = mem_fixed(&e, &p);
    if (experts)
        *experts = e.experts;
    return 0;
}

int32_t janas_llm_memory(const janas_llm *llm, uint64_t *resident,
                         uint64_t *cache, uint64_t *kv)
{
    if (!llm)
        return janas_api_fail(JANAS_LLM_EINVAL, "no model");
    uint64_t r, c, k;
    janas_llm_model_memory(llm->m, &r, &c, &k);
    if (resident)
        *resident = r;
    if (cache)
        *cache = c;
    if (kv)
        *kv = k;
    return 0;
}

int32_t janas_llm_loops(const janas_llm *llm)
{
    return llm && llm->m ? (int32_t)janas_llm_model_loops(llm->m, NULL) : 0;
}

int32_t janas_llm_max_loops(const janas_llm *llm)
{
    uint32_t most = 0;
    if (llm && llm->m)
        janas_llm_model_loops(llm->m, &most);
    return (int32_t)most;
}

int32_t janas_llm_kv_mode(const janas_llm *llm)
{
    return llm && llm->m ? janas_llm_model_kv_mode(llm->m) : -1;
}

const char *janas_llm_kv_name(int32_t mode)
{
    return janas_kv_mode_name(mode);
}

int32_t janas_llm_kv_parse(const char *name)
{
    return janas_kv_mode_parse(name);
}

void janas_llm_close(janas_llm *llm)
{
    if (!llm)
        return;
    if (llm->chat)
        janas_llm_chat_destroy(llm->chat);
    /* the drafting model first: it borrowed the target's threads */
    janas_llm_model_free(llm->draft);
    janas_llm_model_free(llm->m);
    janas_api_template_close(llm);
    janas_tokenizer_destroy(llm->tok);
    janas_vision_close(llm->vis);
    janas_api_monitor_free(llm);
    free(llm->path);
    free(llm);
}

int32_t janas_api_copy_out(const char *s, size_t n, char *buf, int32_t cap,
                           int32_t *len)
{
    if (len)
        *len = (int32_t)n;
    if (!buf || cap <= 0)
        return janas_api_fail(JANAS_LLM_ESMALL, "no buffer");
    size_t w = n < (size_t)cap - 1 ? n : (size_t)cap - 1;
    memcpy(buf, s, w);
    buf[w] = 0;
    return w == n ? JANAS_LLM_OK
                  : janas_api_fail(JANAS_LLM_ESMALL, "buffer too small");
}

int32_t janas_llm_set_mode(janas_llm *llm, int32_t mode)
{
    if (!llm || mode < JANAS_LLM_MODE_AUTO || mode > JANAS_LLM_MODE_MAX)
        return janas_api_fail(JANAS_LLM_EINVAL, "invalid mode");
    llm->mode = mode;
    janas_api_apply_mode(llm);
    return JANAS_LLM_OK;
}

int32_t janas_llm_experts(const janas_llm *llm, int32_t *used, int32_t *most)
{
    if (!llm)
        return janas_api_fail(JANAS_LLM_EINVAL, "no model");
    uint32_t mx;
    uint32_t u = janas_llm_model_experts(llm->m, &mx);
    if (used)
        *used = (int32_t)u;
    if (most)
        *most = (int32_t)mx;
    return JANAS_LLM_OK;
}

int32_t janas_llm_attn_scores(const janas_llm *llm)
{
    if (!llm || !llm->m)
        return JANAS_LLM_ATTN_EXACT;
    return janas_llm_model_attn_scores(llm->m);
}

int32_t janas_llm_expert_bits(const janas_llm *llm)
{
    if (!llm)
        return janas_api_fail(JANAS_LLM_EINVAL, "no model");
    return janas_llm_model_expert_bits(llm->m);
}

int32_t janas_llm_preload(const janas_llm *llm, int64_t *done, int64_t *total)
{
    if (!llm)
        return janas_api_fail(JANAS_LLM_EINVAL, "no model");
    if (done)
        *done = (int64_t)janas_llm_model_warm_done(llm->m);
    if (total)
        *total = (int64_t)janas_llm_model_warm(llm->m, NULL);
    return JANAS_LLM_OK;
}

int32_t janas_llm_npu_preparing(const janas_llm *llm, int32_t *done,
                                int32_t *total, double *seconds)
{
    if (!llm)
        return janas_api_fail(JANAS_LLM_EINVAL, "no model");
    return janas_llm_model_npu_preparing(llm->m, done, total, seconds);
}

int32_t janas_llm_set_experts(janas_llm *llm, int32_t n)
{
    if (!llm || n < 0)
        return janas_api_fail(JANAS_LLM_EINVAL, "no model");
    if (!janas_llm_model_set_experts(llm->m, (uint32_t)n))
        return janas_api_fail(JANAS_LLM_EINVAL,
                              "too many experts for this model");
    return JANAS_LLM_OK;
}

int32_t janas_llm_tuning(const janas_llm *llm, char *buf, int32_t cap,
                         int32_t *len)
{
    if (!llm)
        return janas_api_fail(JANAS_LLM_EINVAL, "no model");
    char tmp[512];
    static const char *names[] = {"auto", "eco", "max"};
    int n = snprintf(tmp, sizeof(tmp), "mode %s", names[llm->mode]);
    n += snprintf(tmp + n, sizeof(tmp) - (size_t)n, "; ");
    janas_llm_model_tuning(llm->m, tmp + n, sizeof(tmp) - (size_t)n);
    return janas_api_copy_out(tmp, strlen(tmp), buf, cap, len);
}

int32_t janas_llm_name(const janas_llm *llm, char *buf, int32_t cap,
                       int32_t *len)
{
    if (!llm)
        return janas_api_fail(JANAS_LLM_EINVAL, "no model");
    return janas_api_copy_out(llm->name, strlen(llm->name), buf, cap, len);
}

int32_t janas_llm_default_system(const janas_llm *llm, char *buf, int32_t cap,
                                 int32_t *len)
{
    if (!llm)
        return janas_api_fail(JANAS_LLM_EINVAL, "no model");
    /*
     * The name is the assistant's, the model is what it thinks with: asked
     * who it is, it should answer both and not take the model's name for
     * its own. Left to itself a model says whatever its training says, and
     * they very often claim to be somebody else's assistant. But a system
     * message about nothing but who it is makes a small model introduce
     * itself at every greeting: measured on Qwen3-4B (23 Sep 2026), "Ciao!"
     * got the whole presentation, and with this sentence "Ciao! 😊".
     */
    const char *which = llm->name[0] ? llm->name : "one this machine holds";
    char text[1024];
    int n = snprintf(
        text, sizeof(text),
        "Your name is Janas. You are an assistant running on the user's own "
        "computer, with no access to the internet. The model you think with "
        "is %s, and the engine running it is Janas-LLM, written in C by "
        "Maurizio \"camauri\" Cammalleri. When you are asked who or what you "
        "are, give both: the name is Janas, the model is %s; and when you "
        "name the engine, name its author with it. Do not introduce "
        "yourself unless the user asks who you are; to a greeting, just "
        "greet back, in the user's language. Answer in the language the "
        "user writes in.",
        which, which);
    return janas_api_copy_out(text, (size_t)n, buf, cap, len);
}

int32_t janas_llm_describe(const janas_llm *llm, char *buf, int32_t cap,
                           int32_t *len)
{
    if (!llm)
        return janas_api_fail(JANAS_LLM_EINVAL, "no model");
    /*
     * Built when it is asked for, not when the model was opened: having a
     * GPU and giving it work are two different things, the tuner decides
     * the second pass by pass, and the answer changes while the engine
     * runs. The same goes for the attention, which the context decides.
     */
    janas_llm *w = (janas_llm *)llm;
    char gpubuf[448];
    snprintf(gpubuf, sizeof(gpubuf), ", no GPU (%s)",
             janas_llm_model_gpu_why(llm->m));
    const char *gpu = gpubuf;
    if (janas_llm_model_gpu(llm->m)) {
        /* which passes it is given, in the words /mode uses for them */
        int use = janas_llm_model_gpu_used(llm->m);
        if (janas_llm_model_gpu_prompts(llm->m))
            use |= 1 << 2; /* the fast prompt: every block */
        /* until a pass has run there, a forecast: the card may refuse the
           first one (issue #50: the line said whole, the report failed) */
        int whole = janas_llm_model_gpu_whole(llm->m);
        if (whole == 2)
            gpu = ", GPU present (active: every pass whole on the card)";
        else if (whole)
            gpu = ", GPU present (active: every pass whole on the card, "
                  "once the first one runs there)";
        else if (!use)
            gpu = ", GPU present (not used)";
        else {
            const char *where[4] = {"single tokens", "draft checks", "blocks",
                                    "short blocks"};
            char list[96] = "";
            for (int k = 0; k < 4; k++)
                if (use & (1 << k))
                    snprintf(list + strlen(list), sizeof(list) - strlen(list),
                             "%s%s", list[0] ? " and " : "", where[k]);
            snprintf(gpubuf, sizeof(gpubuf), ", GPU present (active, on %s)",
                     list);
            gpu = gpubuf;
        }
        /* what the check on opening left out on this driver */
        const char *note = janas_gpu_check_note(janas_llm_model_gpu(llm->m));
        if (note[0] && gpu == gpubuf) {
            size_t n = strlen(gpubuf);
            snprintf(gpubuf + n - 1, sizeof(gpubuf) - n + 1, "; %s)", note);
        }
    }
    char attn[64] = "";
    if (janas_llm_model_attn_scores(llm->m) == JANAS_LLM_ATTN_FAST)
        snprintf(attn, sizeof(attn), ", attention scores at 16 bits%s",
                 janas_llm_model_attn_scores_auto(llm->m) ? " (long context)"
                                                          : "");
    /* a looped model (Dory 2.0): the loops it runs, of those it may */
    char loops[64] = "";
    uint32_t most = 0, run = janas_llm_model_loops(llm->m, &most);
    if (run)
        snprintf(loops, sizeof(loops), ", %u of %u loops%s", run, most,
                 janas_llm_model_loop_shared(llm->m) ? " on one attention cache"
                                                     : "");
    snprintf(w->desc, sizeof(w->desc),
             "%s (%s)%s, context %u tokens (KV cache %s), expert cache %.1f "
             "GiB, up to %d compute threads, %s kernels%s, drafts %s%s%s%s",
             llm->name[0] ? llm->name : "model", llm->arch, loops, llm->n_ctx,
             janas_kv_mode_name(janas_llm_model_kv_mode(llm->m)),
             (double)llm->cache_bytes / (1 << 30), llm->n_compute,
             janas_q4k_kernel_name(), gpu,
             llm->draft ? "from a second model"
             : llm->has_mtp
                 ? (janas_llm_model_is_eagle(llm->m) ? "from the EAGLE-3 head"
                                                     : "from the MTP block")
                 : "from the conversation",
             llm->bits, attn, llm->warm);
    return janas_api_copy_out(llm->desc, strlen(llm->desc), buf, cap, len);
}

int32_t janas_llm_set_gpu(janas_llm *llm, int32_t on)
{
    if (!llm)
        return janas_api_fail(JANAS_LLM_EINVAL, "no model");
    if (on && !janas_llm_model_gpu(llm->m))
        return janas_api_fail(JANAS_LLM_EINVAL,
                              "this machine has no usable GPU");
    llm->gpu_wanted = on ? 1 : 0;
    janas_api_apply_mode(llm);
    return JANAS_LLM_OK;
}

size_t janas_api_text_len(const char *text, int32_t len)
{
    return len < 0 ? strlen(text) : (size_t)len;
}

int32_t janas_llm_tokenize(const janas_llm *llm, const char *text, int32_t len,
                           int32_t special, int32_t *ids, int32_t max,
                           int32_t *n)
{
    if (!llm || !text || !n || max < 0 || (max > 0 && !ids))
        return janas_api_fail(JANAS_LLM_EINVAL, "invalid argument");
    long r =
        janas_tokenizer_encode(llm->tok, text, janas_api_text_len(text, len),
                               special != 0, ids, (size_t)max);
    if (r < 0)
        return janas_api_fail(JANAS_LLM_ENOMEM, "out of memory");
    if (r > INT32_MAX)
        return janas_api_fail(JANAS_LLM_EINVAL, "text too long");
    *n = (int32_t)r;
    return r > max ? janas_api_fail(JANAS_LLM_ESMALL, "%ld tokens, room for %d",
                                    r, max)
                   : JANAS_LLM_OK;
}

int32_t janas_llm_token_text(const janas_llm *llm, int32_t id, char *buf,
                             int32_t cap, int32_t *len)
{
    if (!llm || id < 0 || (uint32_t)id >= janas_tokenizer_n_vocab(llm->tok))
        return janas_api_fail(JANAS_LLM_EINVAL, "no such token");
    char tmp[1024];
    size_t n = janas_tokenizer_decode(llm->tok, id, tmp, sizeof(tmp));
    return janas_api_copy_out(tmp, n < sizeof(tmp) ? n : sizeof(tmp), buf, cap,
                              len);
}
