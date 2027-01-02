/* SPDX-License-Identifier: GPL-3.0-or-later
   Copyright (C) 2026 Maurizio Cammalleri */
/*
 * chat.h - the objects behind the public handles of janas/llm.h and what
 * the files of the API share: api.c (the model, tokens), api_chat.c (the
 * conversation), api_reply.c (the reply). Private.
 */
#ifndef JANAS_LLM_CHAT_H
#define JANAS_LLM_CHAT_H

#include <stddef.h>
#include <stdint.h>

#include "janas/llm.h"
#include "llm/nucleus.h"
#include "llm/expert_cache.h"
#include "llm/constrain.h"
#include "llm/generate.h"
#include "llm/json.h"
#include "llm/model.h"
#include "llm/tokenizer.h"
#include "llm/recipient.h"
#include "llm/tools.h"

enum chat_format {
    FORMAT_CHATML, /* <|im_start|>role\ntext<|im_end|>\n */
    /* <bos> once, then <|turn>role\ntext<turn|>\n, the assistant called
       "model", the reasoning in <|channel>thought\n...<channel|>:
       ChatML's shape, so im_start and im_end hold <|turn> and <turn|> */
    FORMAT_GEMMA,
    /* Llama 3: <|begin_of_text|> once, then <|start_header_id|>role
       <|end_header_id|>\n\ntext<|eot_id|>, nothing after: ChatML's shape,
       im_start and im_end holding <|start_header_id|> and <|eot_id|>, the
       role closed by hdr_end */
    FORMAT_LLAMA3,
    /* DeepSeek-V4: <｜begin▁of▁sentence｜> once, the system message as it
       is, then <｜User｜>text, and <｜Assistant｜></think>text
       <｜end▁of▁sentence｜> (no newlines, no role names); reasoning opens
       with <think> after <｜Assistant｜>, the earlier turns' dropped.
       im_start holds <｜User｜>, hdr_end <｜Assistant｜>, im_end the end of
       sentence. No tools yet (its DSML) */
    FORMAT_DEEPSEEK,
    /* Inkling-2-Mini: a message is its role's token (<|message_user|>,
       _model, _system, _tool), <|content_text|>, the text, <|end_message|>;
       a reply of the model's ends with <|content_model_end_sampling|>, its
       stop. The prompt does not open the reply: the model writes
       <|message_model|> and <|content_thinking|> (its reasoning, ended by
       <|end_message|>) or <|content_text|> itself. "Thinking effort level:
       0" (or 0.9) as a system message before the first other one says
       whether it reasons. think_open and think_close hold
       <|content_thinking|> and <|content_text|>, im_end the stop. No tools
       yet (its JSON calls) */
    FORMAT_INKLING,
    /* a family Janas has no format of its own for: its chats are written
       by its chat template alone (api_template.c), its replies end at its
       end-of-turn tokens (tokenizer.ggml.eos_token_id, eot_token_id,
       eom_token_id); reasoning read where the template writes <think> and
       the vocabulary has it as a token of its own, no tools */
    FORMAT_OTHER,
};

/* a picture read by the vision encoder (api_image.c): its embeddings and
   its grid of tokens; and where one is in the prompt being built */
struct janas_jinja;
/* a chat template parsed, its text, and how it is told to reason or not:
   enable_thinking (1), reasoning_effort (2), neither (0) */
struct janas_tmpl {
    struct janas_jinja *t;
    char *src;
    int think_var;
    /* the reasoning efforts it takes, as it lists them (Qwen4's
       reasoning_effort not in ('xhigh', 'high', 'low', 'off')); none: any */
    char levels[8][12];
    int n_levels;
    /* the level it takes where the caller names none or one it does not
       list (Hunyuan v3's: set reasoning_effort = 'no_think'); "": not
       said */
    char def_level[12];
};
/* t's levels read from its source (api_template.c) */
void janas_api_template_levels(struct janas_tmpl *t, const char *src);
/* 1 when level is a name of no reasoning (off, none, no_think) */
int janas_api_effort_is_off(const char *level);
/* the level of t for an effort asked: itself, else the nearest of the
   usual names (none, minimal, low, medium, high, xhigh), the higher of two
   as near; NULL when none can take its place */
const char *janas_api_effort_level(const struct janas_tmpl *t,
                                   const char *want);
/* A picture read by the encoder: nx * ny rows. Or a video (groups not 0):
   that many groups of frames, each nx * ny rows, one after the other in
   embd, and the time in seconds each begins at. */
struct cpic {
    float *embd;
    uint32_t nx, ny;
    uint32_t groups;
    float *times;
};
struct ppic {
    uint32_t off; /* of its first token in ids */
    const struct cpic *pic;
    uint32_t g; /* of a video: which group of its frames */
};

struct janas_llm {
    struct janas_llm_model *m;
    char *path;               /* the model's file */
    struct janas_vision *vis; /* its vision encoder, opened at the first
                                 picture (api_image.c) */
    struct janas_tokenizer *tok;
    int format;
    int32_t im_start, im_end;
    const char *asst_role; /* "assistant", or Gemma's "model" */
    int32_t bos;           /* written once at the start, or -1 */
    int32_t hdr_end;       /* Llama 3's <|end_header_id|>, or -1 */
    int32_t think_on;      /* Gemma's <|think|>: reasoning asked for, or -1 */
    int32_t quote, decl_open, decl_close; /* Gemma's <|"|>, <|tool>, <tool|> */
    int32_t think_open, think_close;      /* reasoning markers, or -1 */
    /* K2-Horizon's two faster kinds of reasoning, each between marks of
       its own (<ifm|think_fast>, <ifm|think_faster>): open and close, or
       -1. janas_think_opens and janas_think_closes know all three */
    int32_t think_alt[2][2];
    /* the marks around a reply's block of calls (K2-Horizon's
       <ifm|tool_calls>), never text; or -1 */
    int32_t wrap_open, wrap_close;
    /* Inkling's roles (user, model, system, tool), <|content_text|>,
       <|end_message|> and <|content_xml|> (its tools' declaration) */
    int32_t ink_role[4], ink_text, ink_endmsg, ink_xml;
    /* a template whose replies are messages with a recipient (Muse-Glimmer:
       "<|start|>assistant to=self<|message|>...<|eom|>", then "to=user" and
       <|eot|>): the three marks, -1 where the model has no such replies.
       "self" is the reasoning; "user" and "commentary" are the text */
    int32_t rcp_start, rcp_message, rcp_eom;
    int rcp_channels; /* gpt-oss: the messages go by channel, <|end|> ends
                         one (recipient.h) */
    int thinker;      /* the template knows enable_thinking */
    /* the template's words at the top of the system message while the
       model reasons, at its default effort (Qwen3.8: "Reasoning effort is
       set to xhigh. ..."); empty where it has none */
    char think_note[512];
    /* ChatML: the system message the model's template writes when the
       conversation has none (Qwen2.5: "You are Qwen, created by ..."); ""
       where it writes none */
    char sys_default[512];
    /* its template shows a call's shape between two braces, {{"name": ...}}
       (Qwen2.5), not one */
    int tools_braces2;
    /* the template gives every earlier turn of the assistant its reasoning
       back (Qwen3.8: preserve_thinking unless told otherwise), not only
       those after the user's last question (Qwen3.5 and 3.6) */
    int think_kept;
    int empty_thought; /* Gemma 4: an empty channel when not reasoning */
    /* its chat template, parsed when the model is opened (t NULL: the file
       has none, or it could not be read: tmpl_err says why), and the one
       its user put in its place for every chat (janas_llm_set_template) */
    struct janas_tmpl tfile, tover;
    struct janas_tspecials *tsp; /* its special tokens, by their text */
    char tmpl_err[256];
    int32_t bos_tok; /* tokenizer.ggml.bos_token_id, or -1 */
    /* a raw text begins as SentencePiece's own tokenizer begins it (model
       "llama": Nanbeige): bos_tok first where the file asks for it
       (add_bos_token) and the text does not start with it, then a space
       before the first word (JANAS_TOK_BEGIN) */
    int sp_begin, sp_bos;
    /* tokenizer.ggml.clean_spaces: its decoding takes the spaces before
       punctuation away (Hugging Face's clean_up_tokenization_spaces),
       which Janas does not do: said by janas_llm_limits */
    int clean_spaces;
    enum janas_tool_dialect tools; /* how its template writes tool calls */
    int32_t call_open, call_close; /* <tool_call>, </tool_call>, or -1;
                                      DeepSeek's ｜DSML｜, -1 */
    int32_t lt_tok; /* DeepSeek: "<", which comes before ｜DSML｜ */
    int32_t resp_open, resp_close; /* <tool_response>, </tool_response> */
    uint32_t pooling; /* embeddings: 1 mean, 2 first, 3 last; 0 none */
    int add_eos;      /* the tokenizer ends every text with eos_id */
    int32_t eos_id;
    /* what its makers recommend to sample with (general.sampling.*), the
       parameters' negative values where the file says nothing */
    struct janas_llm_chat_params rec;
    int32_t stop[JANAS_GEN_MAX_STOP];
    int n_stop;
    int has_mtp;
    struct janas_llm_model *draft; /* the drafting model, or NULL */
    uint32_t n_ctx;
    struct janas_llm_chat *chat;
    /* Nucleus mode (api_nucleus.c): the gate is open on m, and the model
       the requests go to */
    int nuc_on;
    struct janas_llm *nuc_spec;
    /* what a monitor reads from another thread (api_stats.c), or NULL */
    struct janas_api_monitor *mon;
    char desc[1024];
    /* what the description is built from, so that it can be built again:
       whether the GPU is given work is a thing that changes */
    uint64_t cache_bytes, reserve_bytes;
    int n_compute;
    char arch[32], bits[192], warm[256];
    char name[96];
    int32_t mode;
    int gpu_wanted;    /* the caller's say, on top of what the mode decides */
    uint64_t kv_token; /* bytes of attention's keys and values per token */
    /* and of the sliding-window layers' rings, per position up to ring
       positions (Gemma 4) */
    uint64_t kv_ring_token;
    uint32_t kv_ring;
};

struct janas_llm_chat {
    janas_llm *llm;
    struct janas_llm_session *s;
    struct janas_seq *seq; /* a parallel chat's own; NULL: the model's */
    struct janas_llm_chat_params p;
    char *system;
    /* DRY's breakers for this vocabulary (api_sampling.c), made for
       breakers_of */
    uint8_t *breakers;
    char breakers_of[256];
    int replying; /* a reply is being read */
    int closed;   /* the last reply ended with a stop token */
    int ended;    /* the reply is over: the next call says DONE */
    int in_think; /* the reply is in its reasoning part */
    /* which kind of reasoning it is in, or was in last (janas_think_opens:
       1 the model's usual marks, 2 and 3 K2-Horizon's faster ones; 0 as 1):
       the mark that closes it is that kind's */
    int think_kind;
    /* JANAS_REASONING_TEMP (api_reply.c phase_temperature): the phase the
       sampler's temperature was last set for (0 none yet, 1 the answer, 2
       the reasoning), and the answer's temperature */
    int t_phase;
    float t_answer;
    int ink_effort; /* Inkling: its effort message written in the sequence */
    int in_turn;    /* Gemma: the reply continues the model's turn (after the
                       tools' answers), no new turn to open */
    int chan_label; /* Gemma: the channel's name ("thought\n") to skip */
    uint32_t reply_tokens;
    uint32_t answer_tokens; /* of them, outside the reasoning */
    /* the closing of a reasoning cut at max_reasoning: already in the
       session, taken one a call as if the model wrote them, so that each
       piece of text comes out as reasoning or answer (close_reasoning) */
    int32_t forced[80];
    uint32_t n_forced, i_forced;
    char *pend; /* reply bytes not yet returned (grown as given: a call that
                   does not read, kept as text, can be long) */
    size_t npend, cap_pend;
    /* where each turn starts in the sequence, so that sliding the context
       forgets whole exchanges, and how long the system message is */
    uint32_t *turn;
    size_t n_turn, cap_turn;
    uint32_t sys_tokens;
    /* the session holds the system message alone, read ahead
       (janas_llm_chat_prepare): 1 while being read, 2 once read */
    int prepared;
    uint64_t dropped; /* tokens forgotten in this conversation */
    /* the message being built: ids, and plain text not yet tokenized */
    int32_t *ids;
    size_t n_ids, cap_ids;
    /* pictures queued for the next user message, and those in ids */
    struct cpic *pics;
    size_t n_pics;
    struct ppic *idpics;
    size_t n_idpics;
    /* the pictures the session holds, where (template's way: a picture
       read before is not read again) */
    struct ppic *media_done;
    size_t n_media_done;
    /* a template of this chat's own (janas_llm_chat_template), and the
       keywords given to whichever it uses (a JSON object, or NULL) */
    struct janas_tmpl town;
    char *kwargs;
    /* the time the template's strftime_now reads: the clock once at a
       conversation's start (janas_llm_chat_begin), not at each of the
       turn's renders, which are compared by their starts; held while a
       turn loads the transcript (its begins are one moment) */
    int64_t tmpl_now;
    int tmpl_now_held;
    char *text;
    size_t n_text, cap_text;
    int text_special; /* the model's special tokens in it are tokens */
    /* counters */
    struct janas_gen_stats st0;
    struct janas_expert_cache_stats cs0;
    double t_send;
    struct janas_llm_chat_stats stats;
    /* the stages of the reply and the reading of its prompt (api_reply.c):
       tokens computed when it began, when building its prompt began, the
       processor time of the reading, when its first token came; the prompt
       kept once read (a model with a recurrent state, api_keep.c); where
       the last message begins in the sequence, and how many tokens of the
       system message are the tools' */
    uint32_t kv_from;
    double t_prep0, input_cpu, t_first;
    /* the prompt's reading, block by block, for the time left: the steps
       read and the sums of a weighted least-squares line of a token's
       cost (seconds) against its position (api_reply.c) */
    uint32_t eta_steps;
    double eta_w, eta_sx, eta_sc, eta_sxx, eta_sxc, eta_last;
    int keep_prompt;
    /* janas_llm_chat_hold_input: the next janas_llm_chat_next that ends
       the prompt returns before the reply's first pass */
    int hold_input;
    uint32_t last_at, tools_tokens;
    /* the metrics (metrics.c): the reply's number, the last progress told */
    unsigned long m_seq;
    double m_last;
    uint32_t m_last_done;
    /*
     * The last replies, remembered with their reasoning: a client that sends
     * the whole conversation back (an HTTP client does, at every request)
     * returns only the answer, and the answer alone would tokenize into a
     * turn the model never saw. A reply found here is put back as it was
     * generated, so the sequence stays the one already computed.
     */
    struct memo {
        char *text; /* the answer, without the reasoning, and the calls
                       (janas_api_memo_key) */
        size_t n_text;
        int32_t *ids; /* the whole turn, from its first special token */
        uint32_t n;
        int closed; /* it ended with a stop token */
        /* SHA-256 of the conversation it answered (janas_api_msgs_digest):
           keyed by its text alone, another client sending the same "OK"
           after a conversation of its own got this one's reasoning */
        uint8_t ctx[32];
    } memo[8];
    int memo_next;
    uint32_t reply_at; /* where the turn of the reply begins; UINT32_MAX:
                          not a turn (raw text) */
    char *rtext;       /* the answer of the reply being read */
    size_t n_rtext, cap_rtext;

    /* Nucleus mode (api_nucleus.c): the conversation last loaded, for the
       Specialist; the gate's decision waited for at the reply's first
       token; who answers; the Specialist's chat */
    int32_t *nuc_roles;
    char **nuc_texts;
    size_t n_nuc;
    int nuc_pending, nuc_route;
    double nuc_handoff; /* seconds from the send to the Specialist's turn */
    struct janas_llm_chat *nuc_chat;

    /* the conversation of janas_llm_chat_begin and _add, not yet run */
    struct cmsg {
        int32_t role;
        char *text;
        size_t n;
        struct janas_tool_call *calls; /* name and args owned here */
        size_t n_calls;
        struct cpic *pics; /* a user message's pictures, owned here */
        size_t n_pics;
        int pics_lent; /* pics are the transcript's (api_transcript.c) */
        char *reason;  /* an assistant's reasoning, or NULL */
        size_t n_reason;
    } *msgs;
    size_t n_msgs, cap_msgs;

    /* tools, and the form of the answer (api_tools.c): those the model
       may call (the grammar's), and of them those written into the system
       message; the rest were added later (janas_llm_chat_tools_add), as
       JSON kept to make the whole again */
    struct janas_toolset *tools, *tools_sys;
    char *tools_json, *more_json;
    int32_t tool_choice, tool_only, parallel;
    char tool_prefix[128]; /* REQUIRED with a name: the calls' names begin
                              with it (tool_prefix_n bytes; 0: any) */
    size_t tool_prefix_n;
    int32_t format;
    struct janas_json_doc *schema;
    struct janas_grammar *g;       /* of the reply being read, with ... */
    struct janas_constraint *cons; /* ... what holds it to it */

    /* the reply's tool calls: the one being written, and those closed;
       held_lt: DeepSeek's "<" kept back until the next token says whether
       a block of calls opens */
    int in_call, held_lt;
    /* Inkling: after the model's <|message_model|>, before its content's
       mark - a call's function name, not text */
    int ink_head;
    /* a reply of messages with a recipient (rcp_start): where it is */
    struct janas_rcp rcp;
    struct janas_buf body;
    struct rcall {
        char *name, *args;
    } *calls;
    size_t n_calls, cap_calls;

    /* the reply's tokens, with their bytes and what was learned of them */
    struct rtok {
        int32_t id, part, n_top;
        float lp;
        uint32_t off, n; /* bytes in tbytes */
    } *toks;
    size_t n_toks, cap_toks;
    struct janas_buf tbytes;
    int32_t *top_id; /* JANAS_SAMPLE_MAX_TOP per token, when kept */

    /* conversations kept computed besides the current one (api_keep.c) */
    struct kept {
        struct janas_llm_saved *sv;
        uint64_t used; /* when it was last current, on keep_clock */
        int prefix;    /* a system message alone, on a model with a
                          recurrent state: not dropped for being held
                          whole by another (api_keep.c) */
    } *kept;
    int32_t n_kept, keep_max;
    uint64_t keep_bytes, kept_bytes, keep_clock;
    /* and on disk, below them (api_keep_disk.c): what each file holds */
    struct kept_file {
        char name[40];
        int32_t *tok;
        uint32_t n, n_kv;
        uint64_t bytes;
        int64_t used; /* the file's time, ns */
        int prefix;
    } *disk;
    int32_t n_disk, cap_disk;
    uint64_t disk_max, disk_bytes;
    char *disk_dir;
    /* what the files may write in a calendar day, across every model
       (keep-written.txt beside their directories), and whether the caller
       set it; the seconds a file must spare to be written (api_keep_disk.c) */
    uint64_t disk_day;
    int disk_day_set;
    double disk_min_s;
    /* what was done on the disk since the caller last asked
       (janas_llm_chat_keep_disk_note) */
    struct disk_news {
        int32_t written, unchanged, cheap, over_day, taken;
        uint64_t written_bytes, taken_bytes, taken_tokens;
        double taken_s, spared_s;
    } disk_news;
    /* the prompt's blocks of at least 64 tokens read so far: seconds and
       tokens, what reading a conversation again would cost here */
    double pf_seconds, pf_tokens;
    double pf_prior; /* seconds a token, as a chat before measured them */
    uint32_t loaded; /* tokens the last conversation loaded had, before its
                        reply */
    float *top_lp;
    size_t top_cap; /* tokens they have room for */
    /* the conversation as it was said (api_transcript.c): its messages, the
       replies with their reasoning and calls; its title (titled: the
       caller's, not the first question's) and when it began; the folder it
       is saved to as it goes and its file there (api_chatfile.c); a reply
       begun and not yet written down; a conversation taken up, to be loaded
       whole at its next message */
    struct tmsg {
        int32_t role;
        char *text, *reasoning;
        struct tcall {
            char *name, *args;
        } *calls;
        size_t n_calls;
        struct cpic *pics; /* a question's pictures, kept for the template */
        size_t n_pics;
        int64_t at; /* seconds since 1970 */
    } *tr;
    size_t n_tr, cap_tr;
    char *tr_title;
    /* the template's way, when the conversation outgrew the context: the
       exchanges loaded from tr[tr_from] on, those before summed up by the
       model in tr_recap (NULL: not asked, or recap off) */
    size_t tr_from;
    char *tr_recap;
    int tr_titled;
    int64_t tr_created;
    char *tr_dir, *tr_path;
    int tr_reply, tr_pending;
};

/* The last error, on this thread; returns code. */
int32_t janas_api_fail(int32_t code, const char *fmt, ...)
    __attribute__((format(gnu_printf, 2, 3)));
double janas_api_now(void);
/* The power mode in effect: auto follows the power source. */
void janas_api_apply_mode(janas_llm *llm);
/* A string into the caller's buffer, NUL-terminated; *len the full length. */
int32_t janas_api_copy_out(const char *s, size_t n, char *buf, int32_t cap,
                           int32_t *len);
size_t janas_api_text_len(const char *text, int32_t len);
int janas_api_is_stop(const janas_llm *llm, int32_t t);
/* The ends of generation a file lists ("tokenizer.ggml.eog_token_ids":
   Flint's end of text and the three marks that open another's turn, which
   no other key names): up to cap of them into out, their number returned;
   0 where the file has no list. A reply stops at each. */
struct janas_jns;
int janas_api_file_stops(const struct janas_jns *j, int32_t *out, int cap);
/* What identifies an assistant's turn among the remembered ones: its
   answer, trimmed, and its calls. */
void janas_api_memo_key(struct janas_buf *b, const char *text, size_t n,
                        const struct janas_tool_call *calls, size_t n_calls);
/* The reply that just ended, remembered with its reasoning. */
void janas_api_memo_store(janas_llm_chat *c);
/* SHA-256 of the conversation's first upto messages: roles, texts, calls,
   reasoning and the pictures' sizes. */
void janas_api_msgs_digest(const janas_llm_chat *c, size_t upto,
                           uint8_t out[32]);
/* Bytes of the answer being read (not the reasoning). */
int janas_api_rtext_add(janas_llm_chat *c, const char *s, size_t n);
/* Building a message (api_chat.c): plain text accumulates, a special token
   flushes it into ids. The rest writes whole parts of the format. Each
   returns 0, or -1 on memory. */
int janas_api_add_text(janas_llm_chat *c, const char *s, size_t n);
int janas_api_flush_text(janas_llm_chat *c);
int janas_api_add_special(janas_llm_chat *c, int32_t id);
/* The newline after a turn's end where the format has one. */
int janas_api_end_turn_nl(janas_llm_chat *c);
/* api_image.c */
int janas_api_add_user(janas_llm_chat *c, const char *text, size_t n,
                       const struct cpic *pics, size_t n_pics);
uint32_t janas_api_media_first(const janas_llm_chat *c);
/* The prefill block a model at path needs for its pictures: 0, or (a
   vision encoder beside it whose pictures attend both ways) their most
   tokens rounded up to 64 */
uint32_t janas_api_picture_block(const char *path);
int janas_api_media_register(janas_llm_chat *c, uint32_t base, uint32_t from);
/* api_image.c: the encoder beside the model, opened at the first
   picture: 0, or -1 with the reason in the library's error */
int janas_api_vision(janas_llm *llm);
void janas_api_pics_free(struct cpic *p, size_t n);
/* the pictures the session holds that will be the same next turn */
void janas_api_media_held(janas_llm_chat *c);
int janas_api_add_message(janas_llm_chat *c, const char *role, const char *text,
                          size_t n);
int janas_api_add_system(janas_llm_chat *c, const char *sys, size_t n);
/* The model's words on reasoning for the system message's top
   (janas_llm.think_note) when this chat's replies reason, else NULL: where
   it is not NULL there is a system message whatever the caller says. */
const char *janas_api_think_note(const janas_llm_chat *c);
/* the template's own system message for a conversation without one, or
   NULL */
const char *janas_api_sys_default(const janas_llm_chat *c);
int janas_api_start_reply(janas_llm_chat *c);
int janas_api_begin_sequence(janas_llm_chat *c);
int janas_api_note_turn(janas_llm_chat *c, uint32_t at);
/* The reply starts: reply_at is where its turn begins in the sequence
   (UINT32_MAX for raw text), total the prompt's length, cached how much of
   it was computed already. 0, or -1 on memory. */
int janas_api_begin_reply(janas_llm_chat *c, uint32_t reply_at, uint32_t total,
                          uint32_t cached);
/* Building a prompt begins (its time is prepare_seconds). */
void janas_api_prep_start(janas_llm_chat *c);
/* The session's options from the chat's parameters. */
int32_t janas_api_options(const janas_llm_chat *c, struct janas_gen_options *o);
/* What janas_llm_chat_prepare read, dropped: the system message or the
   tools change. */
void janas_api_unprepare(janas_llm_chat *c);
/* A prompt of total tokens against max_input: 0, or JANAS_LLM_ELIMIT with
   its size and parts in the stats and said. last_at is set. */
int32_t janas_api_check_input(janas_llm_chat *c, uint32_t total);
/* The prompt's parts into the stats, for total tokens. */
void janas_api_parts(janas_llm_chat *c, uint32_t total);
/* The counters of the reply brought up to date (api_reply.c). */
void janas_api_update_stats(janas_llm_chat *c);
/* Text of the chat format's making, where the markers of reasoning and
   tools ("<tool_call>" ...) are their special tokens. */
int janas_api_add_markup(janas_llm_chat *c, const char *s, size_t n);

/* api_tools.c: what holds the reply that starts now (0, or -1 on memory),
   and the end of it; the reply's calls and tokens forgotten. */
int janas_api_reply_setup(janas_llm_chat *c);
void janas_api_reply_clear(janas_llm_chat *c);
/* Everything the chat holds for tools, at its end. */
void janas_api_tools_free(janas_llm_chat *c);
/* A token of the reply, recorded with what was learned of it (part:
   JANAS_LLM_PART_...); 0, or -1 on memory. */
int janas_api_record(janas_llm_chat *c, int32_t t, int32_t part,
                     const char *bytes, size_t n);
/* A call's closing token: the call written since its opening one becomes
   a call of the reply (or, not being one, text: returned in *text). */
void janas_api_close_call(janas_llm_chat *c, struct janas_buf *text);
/* DeepSeek's block of calls in body (from <｜DSML｜ to
   </｜DSML｜tool_calls>): its invokes into the reply's calls, or the block
   into text when they are not calls */
void janas_api_close_dsml(janas_llm_chat *c, struct janas_buf *text);
void janas_api_close_atem(janas_llm_chat *c, struct janas_buf *text);
/* a call with no closing mark (Mistral's [TOOL_CALLS]f[ARGS]{...}) ended:
   by the next call's opening or the reply's end; nothing elsewhere */
void janas_api_end_calls(janas_llm_chat *c);

/* api_load.c: the messages of janas_llm_chat_add, at the chat's end. */
void janas_api_msgs_free(janas_llm_chat *c);
/* janas_llm_chat_run without writing the conversation down */
int32_t janas_api_run(janas_llm_chat *c);

/* api_transcript.c: the record of the conversation. tr_push appends a
   message (NULL on memory), tr_call a call to one; tr_system puts the
   system message first (NULL or empty: none); tr_turn writes down what was
   sent (a question, or the tools' answers); tr_finish the reply that began,
   tr_settle the same once it is over; tr_from_msgs makes it the
   conversation of janas_llm_chat_add; tr_resume loads a conversation taken
   up with what follows it; tr_clear empties it for a new one (the folder
   it is saved to stays), tr_free at the chat's end. */
struct tmsg *janas_api_tr_push(janas_llm_chat *c, int32_t role,
                               const char *text, size_t n);
int janas_api_tr_call(struct tmsg *m, const char *name, size_t nn,
                      const char *args, size_t an);
int janas_api_tr_system(janas_llm_chat *c, const char *s);
void janas_api_tr_turn(janas_llm_chat *c, const char *text, size_t n,
                       int32_t n_res, const char *const *texts,
                       const int32_t *lens);
void janas_api_tr_finish(janas_llm_chat *c);
void janas_api_tr_settle(janas_llm_chat *c);
void janas_api_tr_from_msgs(janas_llm_chat *c);
int32_t janas_api_tr_resume(janas_llm_chat *c, const char *text, size_t n,
                            int32_t n_res, const char *const *texts,
                            const int32_t *lens);
void janas_api_tr_clear(janas_llm_chat *c);
void janas_api_tr_free(janas_llm_chat *c);
/* the title from the first question, unless the caller gave one */
void janas_api_tr_autotitle(janas_llm_chat *c);
/* api_chatfile.c: the conversation written to its file, when it is saved
   as it goes (nothing otherwise) */
void janas_api_tr_saved(janas_llm_chat *c);
/* the record from a file's bytes, s of n (path: its name, whose ending
   says Markdown): saved_form says it was the saved form; 0, or -1 with
   nothing read */
int janas_api_tr_read(janas_llm_chat *c, const char *s, size_t n,
                      const char *path, int *saved_form);
/* Nucleus mode (api_nucleus.c) */
int janas_api_nuc_keep(janas_llm_chat *c);
void janas_api_nuc_forget(janas_llm_chat *c);
void janas_api_nuc_free(janas_llm_chat *c);
/* api_stats.c: the reply's counters copied for a monitor, at every step;
   the monitor's state freed with the model */
void janas_api_monitor_note(janas_llm_chat *c);
void janas_api_monitor_free(janas_llm *llm);
void janas_api_nuc_arm(janas_llm_chat *c);
const char *janas_api_nuc_decide(janas_llm_chat *c);

/* api_keep.c: before a conversation (c->ids) is loaded over the current
   one, puts in its place the kept one that shares most of it, keeping the
   current one when it would lose much; and at the end frees them all,
   writing them to the disk first when there is one. */
void janas_api_keep_pick(janas_llm_chat *c);
/* api_keep.c: after it is loaded, the prompt of a model with a recurrent
   state is computed and kept, for a second reply to it. */
void janas_api_keep_prompt(janas_llm_chat *c);
/* The system message read ahead, kept as a start of conversations. */
void janas_api_keep_prefix(janas_llm_chat *c);
/* api_keep.c: on a model with a recurrent state, the system message of a
   conversation about to be read from `from` is computed first and kept;
   returns where the rest is to be read from. */
uint32_t janas_api_keep_system(janas_llm_chat *c, uint32_t from);
/* api_keep.c: what a copy of hn tokens, n_kv computed, spares of c->ids */
uint32_t janas_api_keep_reuse(const int32_t *h, uint32_t hn, uint32_t n_kv,
                              const int32_t *ids, size_t n_ids, int recurrent);

/* api_keep_disk.c: the files. best: the one that spares most of c->ids,
   more than floor (-1: none; *r how much). take: that file read whole
   (NULL: it could not be, and it is gone). put: a copy written, if long
   enough and not there already. close: the index freed (files stay). */
int32_t janas_api_disk_best(janas_llm_chat *c, uint32_t floor, uint32_t *r);
struct janas_llm_saved *janas_api_disk_take(janas_llm_chat *c, int32_t i,
                                            int *prefix);
void janas_api_disk_put(janas_llm_chat *c, const struct janas_llm_saved *sv,
                        int prefix);
void janas_api_disk_close(janas_llm_chat *c);
/* api_keep_disk.c: a block of n tokens of a prompt read in dt seconds,
   noted for the cost of reading a conversation again; and that cost, for
   n tokens (negative: nothing measured yet) */
void janas_api_pf_note(janas_llm_chat *c, uint32_t n, double dt);
double janas_api_pf_cost(const janas_llm_chat *c, uint32_t n);
void janas_api_keep_free(janas_llm_chat *c);

/* api_sampling.c: the model's recommended sampling read from its file;
   a chat's parameters with the model's and Janas's in place of the
   negative ones, checked (0, or JANAS_LLM_EINVAL), and into the
   generation's options; DRY's breakers freed */
struct janas_jns;
void janas_api_read_rec(janas_llm *llm, const struct janas_jns *j);
int32_t janas_api_sampling(const janas_llm_chat *c,
                           struct janas_llm_chat_params *out);
int32_t janas_api_sampling_options(janas_llm_chat *c,
                                   struct janas_gen_options *o);
void janas_api_sampling_free(janas_llm_chat *c);

/* api_template.c: a conversation through a chat template (NULL: the
   model's own): its variables as JSON (Janas's, and the conversation's,
   whose strings the interpreter marks), the text it writes with the marks,
   and a text into c->ids with the special tokens read only where unmarked.
   api_load.c: the tokens the model's format in C gives it, a copy. */
void janas_api_template_open(janas_llm *llm, const char *src);
void janas_api_template_close(janas_llm *llm);
void janas_api_template_chat_free(janas_llm_chat *c);
int janas_api_template_on(const janas_llm_chat *c);
int janas_api_template_vars(const janas_llm_chat *c, size_t upto, int gen,
                            int tools, const char *kwargs,
                            struct janas_buf *vars, struct janas_buf *data);
int janas_api_template_text(const janas_llm_chat *c, size_t upto, int gen,
                            int tools, struct janas_buf *out,
                            struct janas_buf *marks);
int janas_api_template_tokens(janas_llm_chat *c, const char *text, size_t n,
                              const char *marks);
int32_t janas_api_template_build(janas_llm_chat *c, uint32_t *reply_off);
int32_t janas_api_template_system(janas_llm_chat *c);
const struct memo *janas_api_memo_find(const janas_llm_chat *c,
                                       const struct cmsg *m);
int32_t janas_api_format_ids(janas_llm_chat *c, int32_t **out, size_t *n);

/* The kind of reasoning token t opens: 0 none, 1 the model's usual mark,
   2 and 3 K2-Horizon's faster kinds. */
static inline int janas_think_opens(const janas_llm *llm, int32_t t)
{
    if (t < 0)
        return 0;
    return t == llm->think_open        ? 1
           : t == llm->think_alt[0][0] ? 2
           : t == llm->think_alt[1][0] ? 3
                                       : 0;
}

/* ... and the kind it closes. */
static inline int janas_think_closes(const janas_llm *llm, int32_t t)
{
    if (t < 0)
        return 0;
    return t == llm->think_close       ? 1
           : t == llm->think_alt[0][1] ? 2
           : t == llm->think_alt[1][1] ? 3
                                       : 0;
}

/* The mark that closes reasoning of a kind (0 as 1), or -1. */
static inline int32_t janas_think_close_of(const janas_llm *llm, int kind)
{
    return kind >= 2 && kind <= 3 && llm->think_alt[kind - 2][1] >= 0
               ? llm->think_alt[kind - 2][1]
               : llm->think_close;
}

#endif
