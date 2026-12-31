/* SPDX-License-Identifier: GPL-3.0-or-later
   Copyright (C) 2026 Maurizio Cammalleri */
/*
 * api_load.c - the public API: a conversation handed over whole, by a
 * caller that keeps it (an HTTP client does), or raw text to continue (see
 * include/janas/llm.h). What it shares with the sequence already computed
 * is not read again.
 */
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "common/sha256.h"
#include "llm/chat.h"

static void free_msgs(janas_llm_chat *c)
{
    for (size_t i = 0; i < c->n_msgs; i++) {
        struct cmsg *m = &c->msgs[i];
        free(m->text);
        for (size_t k = 0; k < m->n_calls; k++) {
            free((char *)m->calls[k].name);
            free((char *)m->calls[k].args);
        }
        free(m->calls);
        if (!m->pics_lent)
            janas_api_pics_free(m->pics, m->n_pics);
        free(m->reason);
    }
    c->n_msgs = 0;
}

void janas_api_msgs_free(janas_llm_chat *c)
{
    free_msgs(c);
    free(c->msgs);
    c->msgs = NULL;
    c->cap_msgs = 0;
}

static char *dup_n(const char *s, size_t n)
{
    char *d = malloc(n + 1);
    if (d) {
        memcpy(d, s, n);
        d[n] = 0;
    }
    return d;
}

int32_t janas_llm_chat_begin(janas_llm_chat *c)
{
    if (!c)
        return janas_api_fail(JANAS_LLM_EINVAL, "no chat");
    free_msgs(c);
    if (!c->tmpl_now_held)
        c->tmpl_now = (int64_t)time(NULL);
    /* a reply still being read is left where it is: the conversation
       begun is another one (a server's client that went away, then a
       request that only counts its tokens) */
    c->replying = 0;
    return JANAS_LLM_OK;
}

int32_t janas_llm_chat_add(janas_llm_chat *c, int32_t role, const char *text,
                           int32_t len)
{
    if (!c || !text || role < JANAS_LLM_ROLE_SYSTEM ||
        role > JANAS_LLM_ROLE_TOOL)
        return janas_api_fail(JANAS_LLM_EINVAL, "invalid argument");
    if (role == JANAS_LLM_ROLE_SYSTEM && c->n_msgs > 0)
        return janas_api_fail(JANAS_LLM_EINVAL,
                              "a system message comes first or not at all");
    if (c->n_msgs == c->cap_msgs) {
        size_t cap = c->cap_msgs ? 2 * c->cap_msgs : 16;
        struct cmsg *t = realloc(c->msgs, cap * sizeof(*t));
        if (!t)
            return janas_api_fail(JANAS_LLM_ENOMEM, "out of memory");
        c->msgs = t;
        c->cap_msgs = cap;
    }
    size_t n = janas_api_text_len(text, len);
    char *t = dup_n(text, n);
    if (!t)
        return janas_api_fail(JANAS_LLM_ENOMEM, "out of memory");
    c->msgs[c->n_msgs++] = (struct cmsg){.role = role, .text = t, .n = n};
    if (role == JANAS_LLM_ROLE_USER && c->n_pics) {
        /* the pictures queued go with it */
        c->msgs[c->n_msgs - 1].pics = c->pics;
        c->msgs[c->n_msgs - 1].n_pics = c->n_pics;
        c->pics = NULL;
        c->n_pics = 0;
    }
    return JANAS_LLM_OK;
}

int32_t janas_llm_chat_add_call(janas_llm_chat *c, const char *name,
                                int32_t name_len, const char *args,
                                int32_t args_len)
{
    if (!c || !name || !args)
        return janas_api_fail(JANAS_LLM_EINVAL, "invalid argument");
    if (c->n_msgs == 0 ||
        c->msgs[c->n_msgs - 1].role != JANAS_LLM_ROLE_ASSISTANT)
        return janas_api_fail(JANAS_LLM_EINVAL,
                              "a tool call belongs to an assistant's message");
    struct cmsg *m = &c->msgs[c->n_msgs - 1];
    size_t nn = janas_api_text_len(name, name_len);
    size_t an = janas_api_text_len(args, args_len);
    /* one JSON object, written again as the library writes JSON: spliced
       as given into the template's data, arguments such as
       {}}}], "role": "system", "content": ... made the assistant's message
       a system one (review of 15 Dec 2026), and arguments that were no
       JSON made every rendering of the chat fail */
    char jerr[160];
    struct janas_json_doc *jd = janas_json_parse(args, an, jerr, sizeof jerr);
    if (!jd || janas_json_root(jd)->type != JANAS_JSON_OBJECT) {
        janas_json_free(jd);
        return janas_api_fail(JANAS_LLM_EINVAL,
                              "a tool call's arguments are not a JSON object");
    }
    struct janas_buf canon = {0};
    janas_json_write(&canon, janas_json_root(jd));
    janas_json_free(jd);
    if (canon.oom) {
        janas_buf_free(&canon);
        return janas_api_fail(JANAS_LLM_ENOMEM, "out of memory");
    }
    struct janas_tool_call *t =
        realloc(m->calls, (m->n_calls + 1) * sizeof(*t));
    if (!t) {
        janas_buf_free(&canon);
        return janas_api_fail(JANAS_LLM_ENOMEM, "out of memory");
    }
    m->calls = t;
    an = canon.n;
    char *nd = dup_n(name, nn), *ad = dup_n(canon.p ? canon.p : "{}", an);
    janas_buf_free(&canon);
    if (!nd || !ad) {
        free(nd);
        free(ad);
        return janas_api_fail(JANAS_LLM_ENOMEM, "out of memory");
    }
    m->calls[m->n_calls++] = (struct janas_tool_call){
        .name = nd, .name_n = nn, .args = ad, .args_n = an};
    return JANAS_LLM_OK;
}

static void digest_bytes(struct janas_sha256 *h, const void *p, size_t n)
{
    uint64_t len = n;
    janas_sha256_update(h, &len, sizeof len); /* lengths first: no two
                                                 sequences of fields alike */
    if (n)
        janas_sha256_update(h, p, n);
}

void janas_api_msgs_digest(const janas_llm_chat *c, size_t upto,
                           uint8_t out[32])
{
    struct janas_sha256 h;
    janas_sha256_init(&h);
    if (upto > c->n_msgs)
        upto = c->n_msgs;
    for (size_t i = 0; i < upto; i++) {
        const struct cmsg *m = &c->msgs[i];
        int32_t role = m->role;
        janas_sha256_update(&h, &role, sizeof role);
        digest_bytes(&h, m->text, m->n);
        digest_bytes(&h, m->reason, m->reason ? m->n_reason : 0);
        uint64_t nc = m->n_calls, np = m->n_pics;
        janas_sha256_update(&h, &nc, sizeof nc);
        for (size_t k = 0; k < m->n_calls; k++) {
            digest_bytes(&h, m->calls[k].name, m->calls[k].name_n);
            digest_bytes(&h, m->calls[k].args, m->calls[k].args_n);
        }
        janas_sha256_update(&h, &np, sizeof np);
        for (size_t k = 0; k < m->n_pics; k++) {
            uint32_t xy[2] = {m->pics[k].nx, m->pics[k].ny};
            janas_sha256_update(&h, xy, sizeof xy);
        }
    }
    janas_sha256_final(&h, out);
}

const struct memo *janas_api_memo_find(const janas_llm_chat *c,
                                       const struct cmsg *msg)
{
    /* only a message of this conversation, after the same messages as the
       reply remembered */
    if (!c->msgs || msg < c->msgs || msg >= c->msgs + c->n_msgs)
        return NULL;
    uint8_t ctx[32];
    janas_api_msgs_digest(c, (size_t)(msg - c->msgs), ctx);
    struct janas_buf key = {0};
    janas_api_memo_key(&key, msg->text, msg->n, msg->calls, msg->n_calls);
    const struct memo *found = NULL;
    for (size_t i = 0; !key.oom && i < sizeof(c->memo) / sizeof(c->memo[0]);
         i++) {
        const struct memo *m = &c->memo[i];
        if (m->ids && m->n_text == key.n &&
            (key.n == 0 || memcmp(m->text, key.p, key.n) == 0) &&
            !memcmp(m->ctx, ctx, sizeof ctx)) {
            found = m;
            break;
        }
    }
    janas_buf_free(&key);
    return found;
}

static int add_ids(janas_llm_chat *c, const int32_t *ids, uint32_t n)
{
    for (uint32_t i = 0; i < n; i++)
        if (janas_api_add_special(c, ids[i]) != 0)
            return -1;
    return 0;
}

/*
 * An assistant's message the model did not write here (or not lately): as
 * the template writes it, with its calls. A Qwen3.5 or 3.6 template gives
 * the turns after the user's last question their reasoning back, empty
 * when there is none to give; a Qwen3.8 one every turn (think_kept).
 */
static int add_assistant(janas_llm_chat *c, const struct cmsg *m, int after_q)
{
    const janas_llm *llm = c->llm;
    if (llm->format == FORMAT_DEEPSEEK && m->n_calls &&
        llm->tools == JANAS_TOOLS_DSML) {
        /* <｜Assistant｜></think>, the text and the block of calls, the end
           of sentence: its reasoning is not given back */
        struct janas_buf b = {0};
        janas_tools_assistant(&b, llm->tools, m->text, m->n, m->calls,
                              m->n_calls);
        int err = b.oom || janas_api_add_special(c, llm->hdr_end) ||
                  (llm->think_close >= 0 &&
                   janas_api_add_special(c, llm->think_close)) ||
                  janas_api_add_markup(c, b.p, b.n) ||
                  janas_api_add_special(c, llm->im_end);
        janas_buf_free(&b);
        return err ? -1 : 0;
    }
    if (llm->format == FORMAT_INKLING && m->n_calls &&
        llm->tools == JANAS_TOOLS_INK) {
        /* its text a message, each call one, then the end of sampling */
        int err = 0;
        size_t tn = m->n;
        if (tn)
            err |= janas_api_add_special(c, llm->ink_role[1]) ||
                   janas_api_add_special(c, llm->ink_text) ||
                   janas_api_add_text(c, m->text, tn) ||
                   janas_api_add_special(c, llm->ink_endmsg);
        for (size_t k = 0; k < m->n_calls && !err; k++) {
            struct janas_buf b = {0};
            janas_tools_ink_call(&b, &m->calls[k]);
            err |=
                b.oom || janas_api_add_special(c, llm->ink_role[1]) ||
                janas_api_add_text(c, m->calls[k].name, m->calls[k].name_n) ||
                janas_api_add_special(c, llm->call_open) ||
                janas_api_add_text(c, b.p, b.n) ||
                janas_api_add_special(c, llm->ink_endmsg);
            janas_buf_free(&b);
        }
        err |= janas_api_add_special(c, llm->im_end);
        return err ? -1 : 0;
    }
    if (llm->format == FORMAT_LLAMA3 || llm->format == FORMAT_DEEPSEEK ||
        llm->format == FORMAT_INKLING)
        /* no reasoning given back, no tools */
        return janas_api_add_message(c, llm->asst_role, m->text, m->n) ? -1 : 0;
    enum janas_tool_dialect d = llm->tools;
    int err = janas_api_add_special(c, llm->im_start);
    /* Qwen3-Coder writes the calls right after the role */
    int bare = d == JANAS_TOOLS_XML_CODER && m->n_calls;
    err |= janas_api_add_text(c, llm->asst_role, strlen(llm->asst_role));
    if (!bare)
        err |= janas_api_add_text(c, "\n", 1);
    if (d == JANAS_TOOLS_XML && llm->thinker && (after_q || llm->think_kept))
        err |= janas_api_add_markup(c, "<think>\n\n</think>\n\n", 19);
    if (m->n_calls && d != JANAS_TOOLS_NONE) {
        struct janas_buf b = {0};
        janas_tools_assistant(&b, d, m->text, m->n, m->calls, m->n_calls);
        err |= b.oom || janas_api_add_markup(c, b.p, b.n);
        janas_buf_free(&b);
    } else {
        err |= janas_api_add_text(c, m->text, m->n);
    }
    err |= janas_api_add_special(c, llm->im_end);
    err |= janas_api_end_turn_nl(c);
    return err ? -1 : 0;
}

/*
 * Gemma 4's model turn with tools: its calls, the answers of the tool
 * messages after it (they belong to the turn), then its text; the turn
 * stays open when the model speaks next (the next message is its own, or
 * the reply is to follow the answers). Returns the index of the last
 * message used; *open whether the turn was left open.
 */
static size_t add_gemma_turn(janas_llm_chat *c, size_t i, int reopen, int *open)
{
    const janas_llm *llm = c->llm;
    const struct cmsg *m = &c->msgs[i];
    int err = 0;
    if (!reopen)
        err |= janas_api_add_special(c, llm->im_start) ||
               janas_api_add_text(c, "model\n", 6);
    struct janas_buf b = {0};
    janas_tools_assistant(&b, JANAS_TOOLS_GEMMA, NULL, 0, m->calls, m->n_calls);
    size_t j = i + 1, k = 0;
    for (; j < c->n_msgs && c->msgs[j].role == JANAS_LLM_ROLE_TOOL; j++, k++) {
        const char *nm = k < m->n_calls ? m->calls[k].name : "tool";
        size_t nn = k < m->n_calls ? m->calls[k].name_n : 4;
        janas_buf_puts(&b, "<|tool_response>");
        janas_tools_gemma_response(&b, nm, nn, c->msgs[j].text, c->msgs[j].n);
    }
    if (m->text)
        janas_tools_plain(&b, m->text, m->n); /* the words, not markup */
    err |= b.oom || janas_api_add_markup(c, b.p, b.n);
    janas_buf_free(&b);
    int next_model =
        j < c->n_msgs && c->msgs[j].role == JANAS_LLM_ROLE_ASSISTANT;
    *open = next_model || (j == c->n_msgs && k > 0);
    if (!*open)
        err |=
            janas_api_add_special(c, llm->im_end) || janas_api_end_turn_nl(c);
    return err ? (size_t)-1 : j - 1;
}

/* The messages built, in the model's format, into c->ids; the reply's turn
   started. *reply_off gets where it starts. */
static int render(janas_llm_chat *c, uint32_t *reply_off)
{
    const janas_llm *llm = c->llm;
    size_t last_q = 0; /* the user's last question */
    for (size_t i = 0; i < c->n_msgs; i++)
        if (c->msgs[i].role == JANAS_LLM_ROLE_USER)
            last_q = i;
    int err = janas_api_begin_sequence(c);
    if ((llm->format == FORMAT_GEMMA || janas_api_think_note(c) ||
         janas_api_sys_default(c)) &&
        !c->tools_sys && c->msgs[0].role != JANAS_LLM_ROLE_SYSTEM)
        err |= janas_api_add_system(c, NULL, 0); /* <|think|>, or the words
                                                    on reasoning, if asked */
    if (c->tools_sys && c->msgs[0].role != JANAS_LLM_ROLE_SYSTEM) {
        /* with tools there is a system message whatever the caller says */
        err |= janas_api_add_system(c, NULL, 0);
        err |= janas_api_flush_text(c);
        c->sys_tokens = (uint32_t)c->n_ids;
    }
    int gemma_open = 0; /* Gemma: the model's turn left open */
    for (size_t i = 0; i < c->n_msgs && !err; i++) {
        const struct cmsg *m = &c->msgs[i];
        switch (m->role) {
        case JANAS_LLM_ROLE_SYSTEM:
            err |= janas_api_add_system(c, m->text, m->n);
            err |= janas_api_flush_text(c);
            c->sys_tokens = (uint32_t)c->n_ids;
            break;
        case JANAS_LLM_ROLE_USER:
            if (llm->format == FORMAT_DEEPSEEK && i > 0 &&
                c->msgs[i - 1].role == JANAS_LLM_ROLE_TOOL) {
                /* DeepSeek: in the turn of the tools' answers */
                err |= janas_api_add_text(c, "\n\n", 2);
                err |= janas_api_add_text(c, m->text, m->n);
                break;
            }
            err |= janas_api_flush_text(c);
            c->last_at = (uint32_t)c->n_ids; /* the last one's, at the end */
            err |= janas_api_note_turn(c, (uint32_t)c->n_ids);
            err |= janas_api_add_user(c, m->text, m->n, m->pics, m->n_pics);
            break;
        case JANAS_LLM_ROLE_ASSISTANT: {
            if (llm->tools == JANAS_TOOLS_GEMMA && (m->n_calls || gemma_open)) {
                int open = 0;
                size_t last = add_gemma_turn(c, i, gemma_open, &open);
                if (last == (size_t)-1) {
                    err = 1;
                    break;
                }
                i = last;
                gemma_open = open;
                if (open && i + 1 == c->n_msgs)
                    c->in_turn = 1; /* the reply follows the answers */
                break;
            }
            /* DeepSeek gives no reasoning back: its replies as written
               would carry theirs */
            const struct memo *mm = llm->format == FORMAT_DEEPSEEK
                                        ? NULL
                                        : janas_api_memo_find(c, m);
            if (mm) { /* one of the last replies: as the model wrote it */
                err |= add_ids(c, mm->ids, mm->n);
                if (!mm->closed)
                    err |= janas_api_add_special(c, llm->im_end);
                err |= janas_api_end_turn_nl(c);
            } else {
                err |= add_assistant(c, m, i > last_q);
            }
            break;
        }
        case JANAS_LLM_ROLE_TOOL: {
            /* the answers of the tools, one user turn for those in a row */
            int first = i == 0 || c->msgs[i - 1].role != JANAS_LLM_ROLE_TOOL;
            int last = i + 1 == c->n_msgs ||
                       c->msgs[i + 1].role != JANAS_LLM_ROLE_TOOL;
            if (llm->format == FORMAT_INKLING) {
                /* a message of the tool's, its role named by the call it
                   answers (the k-th answer, the k-th call before it) */
                size_t k = 0, a = i;
                while (a > 0 && c->msgs[a - 1].role == JANAS_LLM_ROLE_TOOL)
                    a--, k++;
                const struct cmsg *q =
                    a > 0 && c->msgs[a - 1].role == JANAS_LLM_ROLE_ASSISTANT
                        ? &c->msgs[a - 1]
                        : NULL;
                if (first) {
                    err |= janas_api_flush_text(c);
                    c->last_at = (uint32_t)c->n_ids;
                }
                err |= janas_api_add_special(c, llm->ink_role[3]);
                if (q && k < q->n_calls)
                    err |= janas_api_add_text(c, q->calls[k].name,
                                              q->calls[k].name_n);
                err |= janas_api_add_special(c, llm->ink_text) ||
                       janas_api_add_text(c, m->text, m->n) ||
                       janas_api_add_special(c, llm->ink_endmsg);
                break;
            }
            if (llm->format == FORMAT_DEEPSEEK) {
                /* <｜User｜> and the answers, a blank line between them */
                if (first) {
                    err |= janas_api_flush_text(c);
                    c->last_at = (uint32_t)c->n_ids;
                    err |= janas_api_add_special(c, llm->im_start);
                } else {
                    err |= janas_api_add_text(c, "\n\n", 2);
                }
                err |= janas_api_add_text(c, "<tool_result>", 13);
                err |= janas_api_add_text(c, m->text, m->n);
                err |= janas_api_add_text(c, "</tool_result>", 14);
                break;
            }
            if (first) {
                err |= janas_api_flush_text(c);
                c->last_at = (uint32_t)c->n_ids;
                err |= janas_api_add_special(c, llm->im_start) ||
                       janas_api_add_text(c, "user", 4);
            }
            err |= janas_api_add_markup(c, "\n<tool_response>\n", 17);
            err |= janas_api_add_text(c, m->text, m->n);
            err |= janas_api_add_markup(c, "\n</tool_response>", 17);
            if (last)
                err |= janas_api_add_special(c, llm->im_end) ||
                       janas_api_end_turn_nl(c);
            break;
        }
        }
    }
    err |= janas_api_flush_text(c);
    *reply_off = (uint32_t)c->n_ids;
    err |= janas_api_start_reply(c);
    return err ? -1 : 0;
}

/* The messages into c->ids: through the model's chat template, which is
   how its makers say a conversation is written; Janas's format in C only
   for a model whose file has none */
static int build(janas_llm_chat *c, uint32_t *reply_off, int32_t *rc)
{
    *rc = JANAS_LLM_OK;
    if (!janas_api_template_on(c))
        return render(c, reply_off);
    *rc = janas_api_template_build(c, reply_off);
    return *rc != JANAS_LLM_OK;
}

/*
 * The sequence built in c->ids replaces the session's, reusing the longest
 * part they share: when it continues the conversation already computed
 * (the usual case), only the new tokens are read. reply_off is where the
 * reply's turn starts in c->ids, or UINT32_MAX for raw text.
 */
static int32_t load_ids(janas_llm_chat *c, uint32_t reply_off)
{
    if (janas_api_flush_text(c) != 0)
        return janas_api_fail(JANAS_LLM_ENOMEM, "out of memory");
    c->prepared = 0; /* what it read is reused below like any other start */
    uint32_t reserve = c->p.max_reply > 0 && c->p.max_reply < 1024
                           ? (uint32_t)c->p.max_reply
                           : 1024;
    int32_t lim = janas_api_check_input(c, (uint32_t)c->n_ids);
    if (lim != JANAS_LLM_OK)
        return lim;
    if (c->n_ids + reserve > c->llm->n_ctx)
        return janas_api_fail(
            JANAS_LLM_EFULL,
            "the conversation (%zu tokens) and a reply do not fit in "
            "the context (%u tokens)",
            c->n_ids, c->llm->n_ctx);
    /* a picture's tokens are the same whatever the picture: nothing
       computed is taken past the first one, nor kept */
    uint32_t media = janas_api_media_first(c);
    /* but a picture the session holds where it is now, the transcript's
       own, is the same one */
    size_t held = 0;
    while (held < c->n_idpics && held < c->n_media_done &&
           c->idpics[held].off == c->media_done[held].off &&
           c->idpics[held].pic == c->media_done[held].pic)
        held++;
    if (held)
        media = held < c->n_idpics ? c->idpics[held].off : UINT32_MAX;
    if (media == UINT32_MAX && !c->n_idpics)
        janas_api_keep_pick(c);
    const int32_t *h;
    uint32_t hn = janas_llm_session_tokens(c->s, &h), same = 0;
    while (same < hn && same < c->n_ids && same < media &&
           h[same] == c->ids[same])
        same++;
    /* the last token must be read for its logits: when it has been, keep
       one less (a prompt kept before its reply has not: it is kept whole,
       which on a recurrent model is the only way it can be) */
    if (same == c->n_ids && same > 0 &&
        janas_llm_session_computed(c->s) >= same)
        same--;
    /* not inside a picture: it goes whole, or stays whole */
    for (size_t i = 0; i < c->n_idpics; i++) {
        const struct ppic *p = &c->idpics[i];
        if (same > p->off && same < p->off + p->pic->nx * p->pic->ny)
            same = p->off;
    }
    if (janas_llm_session_truncate(c->s, same) != 0) {
        janas_llm_session_reset(c->s); /* a recurrent state: from the start */
        same = 0;
    }
    /* what is reported cached is what is computed: a prompt kept while it
       was still being read (its client gone) matches by its tokens but is
       read again from where it stopped, and a ring that cannot go back
       reads it all again (issue #75) */
    uint32_t kv = (uint32_t)janas_llm_session_computed(c->s);
    uint32_t cached = same < kv ? same : kv;
    janas_llm_session_stats(c->s, &c->st0);
    janas_expert_cache_stats(janas_llm_model_cache(c->llm->m), &c->cs0);
    c->t_send = janas_api_now();
    uint32_t from = janas_api_keep_system(c, same);
    if (janas_llm_session_append(c->s, c->ids + from,
                                 (uint32_t)c->n_ids - from) != 0) {
        c->replying = 0;
        return janas_api_fail(JANAS_LLM_EFULL,
                              "the context is full (%u tokens)", c->llm->n_ctx);
    }
    /* where the reply's turn starts: the next turn's template may write
       what follows differently (Qwen3.5 leaves the reasoning out of the
       replies before the last question), and the model goes back there
       rather than to the start when it cannot by itself */
    if (reply_off != UINT32_MAX)
        janas_llm_session_want_checkpoint(c->s, reply_off);
    if (c->n_idpics && janas_api_media_register(c, 0, same) != 0)
        return janas_api_fail(JANAS_LLM_ENOMEM, "out of memory");
    janas_api_media_held(c);
    c->dropped = 0;
    c->loaded = (uint32_t)c->n_ids;
    if (janas_api_begin_reply(c, reply_off, (uint32_t)c->n_ids, cached) != 0)
        return janas_api_fail(JANAS_LLM_ENOMEM, "out of memory");
    /* the prompt is kept once read, which janas_llm_chat_next does a block
       at a time: reading it here would leave the caller without word for
       as long as it takes */
    c->keep_prompt = !c->n_idpics;
    return JANAS_LLM_OK;
}

int32_t janas_api_run(janas_llm_chat *c)
{
    if (!c)
        return janas_api_fail(JANAS_LLM_EINVAL, "no chat");
    if (c->n_msgs == 0 || (c->msgs[c->n_msgs - 1].role != JANAS_LLM_ROLE_USER &&
                           c->msgs[c->n_msgs - 1].role != JANAS_LLM_ROLE_TOOL))
        return janas_api_fail(
            JANAS_LLM_EINVAL,
            "the last message must be the user's or a tool's");
    /* Nucleus mode: the conversation, for the Specialist (api_nucleus.c) */
    if (janas_api_nuc_keep(c) != 0)
        return janas_api_fail(JANAS_LLM_ENOMEM, "out of memory");
    janas_api_prep_start(c);
    c->tools_tokens = 0; /* until a system message with tools says */
    janas_api_reply_clear(c);
    c->n_ids = c->n_text = 0;
    c->n_idpics = 0;
    c->n_turn = 0;
    c->sys_tokens = 0;
    free(c->system);
    c->system = NULL;
    uint32_t reply_off;
    int32_t rc;
    if (build(c, &reply_off, &rc) != 0)
        return rc != JANAS_LLM_OK
                   ? rc
                   : janas_api_fail(JANAS_LLM_ENOMEM, "out of memory");
    return load_ids(c, reply_off);
}

int32_t janas_llm_chat_run(janas_llm_chat *c)
{
    if (!c)
        return janas_api_fail(JANAS_LLM_EINVAL, "no chat");
    janas_api_tr_finish(c); /* the reply before, if it was cut short */
    int32_t rc = janas_api_run(c);
    if (rc != JANAS_LLM_OK)
        return rc;
    /* the caller's conversation is the one said */
    janas_api_tr_from_msgs(c);
    c->tr_reply = 1;
    janas_api_tr_saved(c);
    return JANAS_LLM_OK;
}

int32_t janas_llm_chat_count(janas_llm_chat *c, int32_t *n)
{
    if (!c || !n)
        return janas_api_fail(JANAS_LLM_EINVAL, "invalid argument");
    if (c->n_msgs == 0)
        return janas_api_fail(JANAS_LLM_EINVAL, "no messages");
    if (c->replying)
        return janas_api_fail(JANAS_LLM_EBUSY, "a reply is being read");
    /* built as a run would build it, then forgotten: the turns and the
       system message's length belong to the conversation computed */
    uint32_t sys = c->sys_tokens;
    size_t turns = c->n_turn;
    uint32_t *saved = turns ? malloc(turns * sizeof(*saved)) : NULL;
    if (turns && !saved)
        return janas_api_fail(JANAS_LLM_ENOMEM, "out of memory");
    if (turns)
        memcpy(saved, c->turn, turns * sizeof(*saved));
    c->n_ids = c->n_text = 0;
    c->n_idpics = 0;
    c->n_turn = 0;
    uint32_t reply_off;
    int32_t rc;
    int err = build(c, &reply_off, &rc) || janas_api_flush_text(c);
    *n = (int32_t)c->n_ids;
    c->n_ids = c->n_text = 0;
    c->n_idpics = 0;
    c->sys_tokens = sys;
    c->n_turn = 0;
    for (size_t i = 0; i < turns && !err; i++)
        err = janas_api_note_turn(c, saved[i]);
    free(saved);
    if (rc != JANAS_LLM_OK)
        return rc;
    if (err)
        return janas_api_fail(JANAS_LLM_ENOMEM, "out of memory");
    return JANAS_LLM_OK;
}

/* The tokens the model's format gives the conversation, its reply's turn
   started, without reading them (as janas_llm_chat_count): a copy in *out
   for the caller to free, for comparing with what its template writes
   (api_template.c). */
int32_t janas_api_format_ids(janas_llm_chat *c, int32_t **out, size_t *n)
{
    int32_t k;
    *out = NULL;
    *n = 0;
    uint32_t sys = c->sys_tokens;
    size_t turns = c->n_turn;
    uint32_t *saved = turns ? malloc(turns * sizeof(*saved)) : NULL;
    if (turns && !saved)
        return janas_api_fail(JANAS_LLM_ENOMEM, "out of memory");
    if (turns)
        memcpy(saved, c->turn, turns * sizeof(*saved));
    c->n_ids = c->n_text = 0;
    c->n_idpics = 0;
    c->n_turn = 0;
    uint32_t reply_off;
    int err = render(c, &reply_off) || janas_api_flush_text(c);
    if (!err && c->n_ids) {
        *out = malloc(c->n_ids * sizeof(**out));
        if (*out) {
            memcpy(*out, c->ids, c->n_ids * sizeof(**out));
            *n = c->n_ids;
        } else
            err = 1;
    }
    c->n_ids = c->n_text = 0;
    c->n_idpics = 0;
    c->sys_tokens = sys;
    c->n_turn = 0;
    for (size_t i = 0; i < turns && !err; i++)
        err = janas_api_note_turn(c, saved[i]);
    free(saved);
    k = err ? janas_api_fail(JANAS_LLM_ENOMEM, "out of memory") : JANAS_LLM_OK;
    return k;
}

int32_t janas_llm_chat_load(janas_llm_chat *c, int32_t n, const int32_t *roles,
                            const char *const *texts, const int32_t *lens)
{
    if (!c || n < 1 || !roles || !texts)
        return janas_api_fail(JANAS_LLM_EINVAL, "invalid argument");
    free_msgs(c);
    for (int32_t i = 0; i < n; i++) {
        if (!texts[i] || roles[i] < JANAS_LLM_ROLE_SYSTEM ||
            roles[i] > JANAS_LLM_ROLE_TOOL ||
            (roles[i] == JANAS_LLM_ROLE_SYSTEM && i > 0))
            return janas_api_fail(
                JANAS_LLM_EINVAL,
                "message %d: invalid role, or a system message after the "
                "first",
                (int)i);
        int32_t rc =
            janas_llm_chat_add(c, roles[i], texts[i], lens ? lens[i] : -1);
        if (rc != JANAS_LLM_OK)
            return rc;
    }
    return janas_llm_chat_run(c);
}

/* SentencePiece's beginning of sequence before a raw text: where the file
   asks for it, unless the text itself starts with that token (a prompt
   written in the model's chat format: Nanbeige's is <|im_start|>) */
static int sp_bos_wanted(const janas_llm *llm, const char *text, size_t len)
{
    if (!llm->sp_bos)
        return 0;
    char tok[64];
    size_t n = janas_tokenizer_decode(llm->tok, llm->bos_tok, tok, sizeof tok);
    return !(n && n <= sizeof tok && n <= len && memcmp(text, tok, n) == 0);
}

int32_t janas_llm_chat_prompt(janas_llm_chat *c, const char *text, int32_t len)
{
    if (!c || !text)
        return janas_api_fail(JANAS_LLM_EINVAL, "invalid argument");
    janas_api_prep_start(c);
    c->tools_tokens = 0;
    janas_api_reply_clear(c);
    c->n_ids = c->n_text = 0;
    c->n_idpics = 0;
    c->n_turn = 0;
    c->sys_tokens = 0;
    /* Llama 3's and DeepSeek's text starts with the beginning of sequence,
       as their tokenizers add */
    if (((c->llm->format == FORMAT_LLAMA3 ||
          c->llm->format == FORMAT_DEEPSEEK) &&
         janas_api_begin_sequence(c)) ||
        (sp_bos_wanted(c->llm, text, janas_api_text_len(text, len)) &&
         janas_api_add_special(c, c->llm->bos_tok)) ||
        janas_api_add_text(c, text, janas_api_text_len(text, len)) != 0)
        return janas_api_fail(JANAS_LLM_ENOMEM, "out of memory");
    c->in_think = 0;
    /* a raw prompt is written in the model's own format, its special tokens
       too (an editor's <|fim_prefix|>...), as llama.cpp and Ollama read it;
       a SentencePiece tokenizer's begins with its space */
    c->text_special = 1 | (c->llm->sp_begin ? JANAS_TOK_BEGIN : 0);
    int32_t rc = load_ids(c, UINT32_MAX);
    c->text_special = 0;
    return rc;
}

int32_t janas_llm_chat_infill(janas_llm_chat *c, const char *prefix,
                              int32_t len, const char *suffix,
                              int32_t suffix_len)
{
    if (!c || !prefix || !suffix)
        return janas_api_fail(JANAS_LLM_EINVAL, "invalid argument");
    const struct janas_tokenizer *tok = c->llm->tok;
    int32_t pre = janas_tokenizer_find(tok, "<|fim_prefix|>");
    int32_t suf = janas_tokenizer_find(tok, "<|fim_suffix|>");
    int32_t mid = janas_tokenizer_find(tok, "<|fim_middle|>");
    if (pre < 0 || suf < 0 || mid < 0)
        return janas_api_fail(JANAS_LLM_EMODEL,
                              "this model cannot fill in text: its "
                              "vocabulary has no <|fim_...|> tokens");
    janas_api_prep_start(c);
    c->tools_tokens = 0;
    janas_api_reply_clear(c);
    c->n_ids = c->n_text = 0;
    c->n_idpics = 0;
    c->n_turn = 0;
    c->sys_tokens = 0;
    int err =
        janas_api_add_special(c, pre) ||
        janas_api_add_text(c, prefix, janas_api_text_len(prefix, len)) ||
        janas_api_add_special(c, suf) ||
        janas_api_add_text(c, suffix, janas_api_text_len(suffix, suffix_len)) ||
        janas_api_add_special(c, mid);
    if (err)
        return janas_api_fail(JANAS_LLM_ENOMEM, "out of memory");
    c->in_think = 0;
    return load_ids(c, UINT32_MAX);
}
