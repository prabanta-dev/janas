/* SPDX-License-Identifier: GPL-3.0-or-later
   Copyright (C) 2026 Maurizio Cammalleri */
/*
 * test_server_request.c - the reading of requests to janas-server's chat
 * and completion endpoints (src/server/request.c): what anybody who can
 * reach the server sends. Valid requests must come out as the right job,
 * invalid ones as the right error, and mangled ones - bytes flipped, cut,
 * repeated, tens of thousands of them from a fixed seed - must neither
 * crash nor leak (run it under asan to know the second).
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "server/engine.c"
#include "server/fim.c"
#include "server/images.c"
#include "server/check.c"

/* check.c runs code in the cage of containers.c: not linked here */
void srv_cell_free(struct srv_cell *c)
{
    (void)c;
}

int srv_container_for(struct srv *s, yyjson_val *spec, char *id, size_t cap,
                      const char **why)
{
    (void)s, (void)spec, (void)id, (void)cap;
    *why = "no containers here";
    return -1;
}

int srv_container_run(struct srv *s, const char *id, const char *code,
                      struct srv_cell *out)
{
    (void)s, (void)id, (void)code, (void)out;
    return -1;
}

void srv_container_remove(const char *cid)
{
    (void)cid;
}

/* images.c reads files from the store: none here */
int srv_files_get(struct srv_files *f, const char *id, struct srv_file *out)
{
    (void)f, (void)id, (void)out;
    return -1;
}

int srv_files_open_content(struct srv_files *f, const char *id)
{
    (void)f, (void)id;
    return -1;
}
#include "server/request.c"
#include "server/request_opts.c"

/* engine.c names tool calls with it; it lives in http.c, not linked here */
void srv_new_id(char *buf, size_t cap, const char *prefix)
{
    snprintf(buf, cap, "%s0", prefix);
}

static int failures;

#define CHECK(c, ...)                                                          \
    do {                                                                       \
        if (!(c)) {                                                            \
            printf(__VA_ARGS__);                                               \
            printf("\n");                                                      \
            failures++;                                                        \
        }                                                                      \
    } while (0)

/* Reads body; returns the error code (NULL when it was accepted). */
static const char *parse(const char *body, int chat, struct srv_job **out)
{
    static char code[64];
    struct srv_job *j = srv_job_new();
    struct srv_parsed pr;
    struct srv_perr e;
    int rc = srv_parse_request(body, strlen(body), chat, j, &pr, &e);
    srv_parsed_free(&pr); /* what the handler would hand to its answer */
    if (out && rc == 0) {
        *out = j;
        return NULL;
    }
    snprintf(code, sizeof(code), "%s", rc ? (e.code ? e.code : "oom") : "");
    srv_job_release(j);
    return rc ? code : NULL;
}

static void valid(void)
{
    struct srv_job *j = NULL;
    const char *err = parse(
        "{\"model\":\"x\",\"messages\":["
        "{\"role\":\"system\",\"content\":\"Be brief.\"},"
        "{\"role\":\"user\",\"content\":\"Hi\"},"
        "{\"role\":\"assistant\",\"content\":null},"
        "{\"role\":\"developer\",\"content\":\"Italian.\"},"
        "{\"role\":\"user\",\"content\":[{\"type\":\"text\",\"text\":\"Ci\"},"
        "{\"type\":\"refusal\",\"refusal\":\"a\"},"
        "{\"type\":\"text\",\"text\":\"o\"}]}],"
        "\"temperature\":0.2,\"top_p\":0.9,\"max_tokens\":50,"
        "\"stop\":[\"END\",\"\"],\"seed\":7,\"stream\":true,"
        "\"stream_options\":{\"include_usage\":true},"
        "\"reasoning_effort\":\"none\"}",
        1, &j);
    CHECK(!err, "valid chat request refused: %s", err);
    if (!j)
        return;
    CHECK(j->n_msg == 4, "messages: %d, want 4", j->n_msg);
    CHECK(j->msg[0].role == JANAS_LLM_ROLE_SYSTEM &&
              !strcmp(j->msg[0].text, "Be brief.\n\nItalian."),
          "system messages not joined at the start: '%s'", j->msg[0].text);
    CHECK(j->msg[2].role == JANAS_LLM_ROLE_ASSISTANT && j->msg[2].n == 0,
          "null content is not empty");
    CHECK(!strcmp(j->msg[3].text, "Ciao"), "text parts not joined: '%s'",
          j->msg[3].text);
    /* a chat's max_tokens is the answer's, the reasoning not counted */
    CHECK(j->p.temperature > 0.19f && j->p.temperature < 0.21f &&
              j->p.max_answer == 50 && j->p.max_reply == 0 && j->p.seed == 7 &&
              j->p.thinking == 0,
          "parameters not taken");
    CHECK(j->n_stop == 1 && !strcmp(j->stop[0], "END"), "stop strings: %d",
          j->n_stop);
    srv_job_release(j);

    /* llama.cpp's sampling, by its server's names; what is left out the
       model's own (negative) */
    j = NULL;
    err = parse(
        "{\"messages\":[{\"role\":\"user\",\"content\":\"Hi\"}],"
        "\"repeat_penalty\":1.1,\"repeat_last_n\":-1,"
        "\"dry_multiplier\":0.8,\"dry_sequence_breakers\":[\"\\n\",\"*\"],"
        "\"mirostat\":2,\"samplers\":[\"top_k\",\"temperature\"]}",
        1, &j);
    CHECK(!err, "llama.cpp's sampling refused: %s", err);
    if (j) {
        CHECK(j->p.repeat_penalty > 1.09f && j->p.repeat_penalty < 1.11f &&
                  j->p.repeat_last_n == 0 && j->p.dry_multiplier > 0.79f &&
                  j->p.mirostat == 2 &&
                  !strcmp(j->p.samplers, "top_k;temperature") &&
                  !strcmp(j->p.dry_breakers, "[\"\\n\",\"*\"]") &&
                  j->p.temperature < 0 && j->p.top_k < 0,
              "llama.cpp's sampling not taken: %s %s", j->p.samplers,
              j->p.dry_breakers);
        srv_job_release(j);
    }
    j = NULL;
    err = parse("{\"messages\":[{\"role\":\"user\",\"content\":\"Hi\"}],"
                "\"mirostat\":3}",
                1, &j);
    CHECK(err != NULL, "mirostat 3 taken");
    if (j)
        srv_job_release(j);

    /* max_completion_tokens counts the reasoning too, as OpenAI has it */
    j = NULL;
    err = parse("{\"messages\":[{\"role\":\"user\",\"content\":\"Hi\"}],"
                "\"max_completion_tokens\":40,\"max_tokens\":9}",
                1, &j);
    CHECK(!err, "max_completion_tokens refused: %s", err);
    if (j) {
        CHECK(j->p.max_reply == 40 && j->p.max_answer == 0,
              "max_completion_tokens is not the whole reply's limit: %d %d",
              j->p.max_reply, j->p.max_answer);
        srv_job_release(j);
    }

    j = NULL;
    err = parse("{\"prompt\":[\"Once upon\"],\"echo\":true}", 0, &j);
    CHECK(!err, "valid completion refused: %s", err);
    if (j) {
        CHECK(j->kind == JOB_TEXT && j->n_prompts == 1 &&
                  !strcmp(j->prompts[0].text, "Once upon") &&
                  j->p.max_reply == 16 && j->n_choices == 1,
              "completion: prompt or OpenAI's default of 16 tokens");
        srv_job_release(j);
    }

    /* tools, calls in the history, the answer's form, several replies */
    j = NULL;
    err = parse(
        "{\"messages\":[{\"role\":\"user\",\"content\":\"Rome?\"},"
        "{\"role\":\"assistant\",\"content\":null,\"tool_calls\":[{"
        "\"id\":\"call_1\",\"type\":\"function\",\"function\":{\"name\":"
        "\"w\",\"arguments\":\"{\\\"city\\\":\\\"Rome\\\"}\"}}]},"
        "{\"role\":\"tool\",\"tool_call_id\":\"call_1\",\"content\":\"21\"}],"
        "\"tools\":[{\"type\":\"function\",\"function\":{\"name\":\"w\"}}],"
        "\"tool_choice\":{\"type\":\"function\",\"function\":{\"name\":"
        "\"w\"}},\"parallel_tool_calls\":false,\"n\":3,\"logprobs\":true,"
        "\"top_logprobs\":2,\"presence_penalty\":0.5,\"logit_bias\":{"
        "\"42\":-100},\"response_format\":{\"type\":\"json_schema\","
        "\"json_schema\":{\"name\":\"x\",\"schema\":{\"type\":"
        "\"object\"}}},\"store\":true,\"metadata\":{\"k\":\"v\"}}",
        1, &j);
    CHECK(!err, "chat request with tools refused: %s", err);
    if (j) {
        CHECK(j->n_msg == 3 && j->msg[1].n_calls == 1 &&
                  !strcmp(j->msg[1].call_name[0], "w") &&
                  !strcmp(j->msg[1].call_args[0], "{\"city\":\"Rome\"}") &&
                  j->msg[2].role == JANAS_LLM_ROLE_TOOL,
              "tool calls of the history");
        CHECK(j->tools && j->tool_choice == JANAS_LLM_TOOLS_FUNCTION &&
                  !strcmp(j->tool_name, "w") && !j->parallel,
              "tools and tool_choice");
        CHECK(j->n_choices == 3 && j->p.logprobs && j->p.top_logprobs == 2 &&
                  j->n_bias == 1 && j->bias_id[0] == 42 &&
                  j->format == JANAS_LLM_FORMAT_SCHEMA && j->schema,
              "n, logprobs, bias, format");
        srv_job_release(j);
    }
    j = NULL;
    err = parse("{\"prompt\":[[1,2,3],\"x\"],\"n\":2,\"best_of\":3,"
                "\"suffix\":\"end\",\"logprobs\":2}",
                0, &j);
    CHECK(!err, "completion with ids, best_of, suffix refused: %s", err);
    if (j) {
        CHECK(j->n_prompts == 2 && j->prompts[0].n_ids == 3 &&
                  j->n_choices == 6 && j->n_keep == 4 && j->suffix &&
                  j->p.top_logprobs == 2,
              "prompts, best_of, suffix");
        srv_job_release(j);
    }
}

static void invalid(void)
{
    static const struct {
        const char *body;
        int chat;
        const char *code;
    } cases[] = {
        {"", 1, "invalid_json"},
        {"[1,2]", 1, "invalid_json"},
        {"{\"messages\":[]}", 1, "missing_messages"},
        {"{\"messages\":[{\"role\":\"system\",\"content\":\"a\"}]}", 1,
         "missing_messages"},
        {"{\"messages\":[{\"content\":\"a\"}]}", 1, "invalid_value"},
        {"{\"messages\":[{\"role\":\"wizard\",\"content\":\"a\"}]}", 1,
         "invalid_value"},
        {"{\"messages\":[{\"role\":\"user\",\"content\":\"a\"},"
         "{\"role\":\"assistant\",\"content\":\"b\"}]}",
         1, "invalid_value"},
        /* a picture part without its picture */
        {"{\"messages\":[{\"role\":\"user\",\"content\":[{\"type\":"
         "\"image_url\"}]}]}",
         1, "invalid_value"},
        /* a video part without its video */
        {"{\"messages\":[{\"role\":\"user\",\"content\":[{\"type\":"
         "\"video_url\"}]}]}",
         1, "invalid_value"},
        /* a picture in the assistant's message */
        {"{\"messages\":[{\"role\":\"user\",\"content\":\"a\"},"
         "{\"role\":\"assistant\",\"content\":[{\"type\":\"image_url\","
         "\"image_url\":{\"url\":\"data:image/png;base64,AA\"}}]},"
         "{\"role\":\"user\",\"content\":\"b\"}]}",
         1, "invalid_value"},
        /* sound: not read */
        {"{\"messages\":[{\"role\":\"user\",\"content\":[{\"type\":"
         "\"input_audio\"}]}]}",
         1, "unsupported_content"},
        /* a part's text not a string: its length is not the bytes */
        {"{\"messages\":[{\"role\":\"user\",\"content\":[{\"type\":"
         "\"text\",\"text\":[1,2,3,4,5,6,7,8]}]}]}",
         1, "invalid_value"},
        {"{\"messages\":[{\"role\":\"user\",\"content\":[{\"type\":"
         "\"text\",\"text\":{\"a\":1}}]}]}",
         1, "invalid_value"},
        {"{\"messages\":[{\"role\":\"user\",\"content\":\"a\"}],"
         "\"temperature\":3}",
         1, "invalid_value"},
        {"{\"messages\":[{\"role\":\"user\",\"content\":\"a\"}],\"n\":0}", 1,
         "invalid_value"},
        {"{\"messages\":[{\"role\":\"user\",\"content\":\"a\"}],"
         "\"tools\":[{\"type\":\"function\"}]}",
         1, "invalid_value"},
        {"{\"messages\":[{\"role\":\"user\",\"content\":\"a\"}],"
         "\"response_format\":{\"type\":\"xml\"}}",
         1, "invalid_value"},
        {"{\"messages\":[{\"role\":\"user\",\"content\":\"a\"}],"
         "\"stop\":[\"a\",\"b\",\"c\",\"d\",\"e\",\"f\",\"g\",\"h\",\"i\","
         "\"j\",\"k\",\"l\",\"m\",\"n\",\"o\",\"p\",\"q\"]}",
         1, "invalid_value"},
        {"{\"messages\":[{\"role\":\"user\",\"content\":\"a\"}],"
         "\"top_logprobs\":3}",
         1, "invalid_value"},
        {"{\"messages\":[{\"role\":\"user\",\"content\":\"a\"}],"
         "\"logit_bias\":{\"x\":1}}",
         1, "invalid_value"},
        {"{\"messages\":[{\"role\":\"user\",\"content\":\"a\"}],"
         "\"tool_choice\":\"always\",\"tools\":[{\"name\":\"f\"}]}",
         1, "invalid_value"},
        {"{\"prompt\":{}}", 0, "invalid_value"},
        {"{\"prompt\":[-1]}", 0, "invalid_value"},
        {"{\"prompt\":\"a\",\"best_of\":2,\"stream\":true}", 0,
         "invalid_value"},
    };
    for (size_t i = 0; i < sizeof(cases) / sizeof(cases[0]); i++) {
        const char *got = parse(cases[i].body, cases[i].chat, NULL);
        CHECK(got && !strcmp(got, cases[i].code), "case %zu: code %s, want %s",
              i, got ? got : "(accepted)", cases[i].code);
    }
}

static uint64_t rnd(uint64_t *s)
{
    *s ^= *s << 13;
    *s ^= *s >> 7;
    *s ^= *s << 17;
    return *s;
}

/* Mangled requests: none may crash or leak, whatever it is answered. */
static void mangled(void)
{
    static const char *const seeds[] = {
        "{\"model\":\"m\",\"messages\":[{\"role\":\"system\",\"content\":"
        "\"s\"},{\"role\":\"user\",\"content\":[{\"type\":\"text\",\"text\":"
        "\"hello\"}]}],\"stop\":[\"x\",\"yy\"],\"max_tokens\":5,"
        "\"stream\":true,\"temperature\":0.5}",
        "{\"prompt\":\"abc\\u00e8\",\"max_tokens\":3,\"echo\":true,"
        "\"stop\":\"z\"}",
    };
    uint64_t s = 0x9e3779b97f4a7c15ull;
    unsigned accepted = 0, total = 0;
    char buf[1024];
    for (int round = 0; round < 20000; round++) {
        const char *src = seeds[round % 2];
        size_t n = strlen(src);
        memcpy(buf, src, n + 1);
        int edits = 1 + (int)(rnd(&s) % 4);
        for (int k = 0; k < edits && n > 0; k++) {
            size_t at = rnd(&s) % n;
            switch (rnd(&s) % 4) {
            case 0: /* a byte changed */
                buf[at] = (char)(rnd(&s) & 0xff);
                break;
            case 1: /* cut there */
                n = at;
                break;
            case 2: /* a byte repeated */
                if (n + 1 < sizeof(buf)) {
                    memmove(buf + at + 1, buf + at, n - at);
                    n++;
                }
                break;
            default: /* a structural character put in */
                buf[at] = "{}[]\",:\\0"[rnd(&s) % 9];
                break;
            }
        }
        buf[n] = 0;
        struct srv_job *j = srv_job_new();
        struct srv_parsed pr;
        struct srv_perr e;
        /* the length given, not strlen: a zero byte inside is data */
        accepted += srv_parse_request(buf, n, round % 2 == 0, j, &pr, &e) == 0;
        srv_parsed_free(&pr);
        total++;
        srv_job_release(j);
    }
    printf("test_server_request: %u of %u mangled requests accepted\n",
           accepted, total);
}

/* /infill's n_indent (engine.c), fed a token at a time */
static void indent(void)
{
    static const struct {
        const char *tokens[8];
        int n_indent;
        const char *want;
    } t[] = {
        /* the body goes on, then a line less indented: cut before it */
        {{"x = 1;\n", "    y", " = 2;\n", "}\n", "int z;"},
         4,
         "x = 1;\n    y = 2;\n"},
        /* blank lines do not end it */
        {{"a;\n", "\n", "    b;\n", "  c;"}, 4, "a;\n\n    b;\n"},
        /* nothing less indented: all of it */
        {{"if (x)\n", "        y();\n", "    z();"},
         4,
         "if (x)\n        y();\n    z();"},
    };
    for (size_t i = 0; i < sizeof(t) / sizeof(t[0]); i++) {
        struct srv_choice ch = {0};
        size_t nl = 0;
        int cut = 0;
        for (int k = 0; k < 8 && t[i].tokens[k] && !cut; k++) {
            grow(&ch.text, &ch.n_text, &ch.cap_text, t[i].tokens[k],
                 strlen(t[i].tokens[k]));
            cut = indent_cut(&ch, t[i].n_indent, &nl);
        }
        CHECK(ch.text && strcmp(ch.text, t[i].want) == 0,
              "n_indent case %zu: '%s'", i, ch.text ? ch.text : "");
        free(ch.text);
    }
}

/* every field GET /v1/models lists as supported_parameters is one the
   reading takes: a value out of its range refused (so it is read), or,
   where any value goes, one accepted; a field added to the list without a
   case here fails */
static void params_listed(void)
{
    static const struct {
        const char *name, *value;
        int refused;
    } cases[] = {
        {"temperature", "9", 1},
        {"top_p", "2", 1},
        {"top_k", "-1", 1},
        {"min_p", "2", 1},
        {"typical_p", "2", 1},
        {"top_n_sigma", "1000", 1},
        {"repeat_penalty", "1000", 1},
        {"repeat_last_n", "-5", 1},
        {"presence_penalty", "5", 1},
        {"frequency_penalty", "5", 1},
        {"xtc_probability", "2", 1},
        {"xtc_threshold", "2", 1},
        {"dry_multiplier", "1000", 1},
        {"dry_base", "0", 1},
        {"dry_allowed_length", "-1", 1},
        {"dry_penalty_last_n", "-5", 1},
        {"mirostat", "5", 1},
        {"mirostat_tau", "1000", 1},
        {"mirostat_eta", "2", 1},
        {"dynatemp_range", "1000", 1},
        {"dynatemp_exponent", "1000", 1},
        {"samplers", "5", 1},
        {"seed", "7", 0},
        {"max_tokens", "-1", 1},
        {"max_completion_tokens", "-1", 1},
        {"n", "0", 1},
        {"stop", "5", 1},
        {"logit_bias", "5", 1},
        {"logprobs", "true", 0},
        {"top_logprobs", "50", 1},
        {"response_format", "{\"type\":\"bogus\"}", 1},
        {"tools", "5", 1},
        {"tool_choice", "\"none\"", 0},
        {"reasoning_effort", "\"none\"", 0},
        {"stream", "true", 0},
    };
    size_t nc = sizeof cases / sizeof *cases, listed = 0;
    for (const char *const *q = srv_request_params; *q; q++, listed++) {
        size_t i = 0;
        while (i < nc && strcmp(cases[i].name, *q))
            i++;
        CHECK(i < nc, "supported parameter '%s' has no case here", *q);
        if (i == nc)
            continue;
        char body[256];
        snprintf(body, sizeof body,
                 "{\"messages\":[{\"role\":\"user\",\"content\":\"Hi\"}],"
                 "\"%s\":%s}",
                 cases[i].name, cases[i].value);
        const char *err = parse(body, 1, NULL);
        if (cases[i].refused)
            CHECK(err != NULL, "'%s': %s not refused: is it read?",
                  cases[i].name, cases[i].value);
        else
            CHECK(err == NULL, "'%s': %s refused (%s)", cases[i].name,
                  cases[i].value, err);
    }
    CHECK(listed == nc, "%zu cases for %zu listed parameters", nc, listed);
}

/* janas_check: the request's own check of its replies (check.c) */
static void checks(void)
{
#define ASK "{\"messages\":[{\"role\":\"user\",\"content\":\"a\"}],\"n\":3,"
    static const struct {
        const char *body;
        const char *code; /* NULL: taken */
        int python, first;
    } cases[] = {
        {ASK "\"janas_check\":{\"type\":\"python\",\"code\":\"assert 1\"}}",
         NULL, 1, 1},
        {ASK "\"janas_check\":{\"type\":\"mcp\",\"server_url\":"
             "\"http://127.0.0.1:1/mcp\",\"tool\":\"t\",\"arguments\":"
             "{\"x\":\"{{candidate}}\"},\"stop\":\"none\"}}",
         NULL, 0, 0},
        {ASK "\"janas_check\":3}", "invalid_value", 0, 0},
        {ASK "\"janas_check\":{\"type\":\"shell\",\"code\":\"ls\"}}",
         "invalid_value", 0, 0},
        {ASK "\"janas_check\":{\"type\":\"python\"}}", "invalid_value", 0, 0},
        {ASK "\"janas_check\":{\"type\":\"mcp\",\"tool\":\"t\"}}",
         "invalid_value", 0, 0},
        {ASK "\"janas_check\":{\"type\":\"mcp\",\"server_url\":\"u\","
             "\"tool\":\"t\",\"arguments\":[1]}}",
         "invalid_value", 0, 0},
        {ASK "\"janas_check\":{\"type\":\"python\",\"code\":\"1\","
             "\"stop\":\"later\"}}",
         "invalid_value", 0, 0},
    };
#undef ASK
    for (size_t i = 0; i < sizeof cases / sizeof cases[0]; i++) {
        struct srv_job *j = NULL;
        const char *err = parse(cases[i].body, 1, &j);
        if (cases[i].code) {
            CHECK(err && !strcmp(err, cases[i].code),
                  "check case %zu: %s instead of %s", i, err ? err : "taken",
                  cases[i].code);
            continue;
        }
        CHECK(!err && j && j->check_json &&
                  j->check_python == cases[i].python &&
                  j->check_first == cases[i].first && j->won == -1,
              "check case %zu: not taken as it should (%s)", i,
              err ? err : "fields");
        srv_job_release(j);
    }
}

/* A picture part with a "text" field of its own: the text was not
   counted but was copied, past the message's buffer (15 Dec 2026) */
static void picture_text(void)
{
    static char body[8192];
    char pad[4001];
    memset(pad, 'x', sizeof pad - 1);
    pad[sizeof pad - 1] = 0;
    snprintf(body, sizeof body,
             "{\"model\":\"x\",\"messages\":[{\"role\":\"user\","
             "\"content\":[{\"type\":\"text\",\"text\":\"a\"},"
             "{\"type\":\"image_url\",\"image_url\":{\"url\":"
             "\"data:image/png;base64,AA\"},\"text\":\"%s\"},"
             "{\"type\":\"text\",\"text\":\"b\"}]}]}",
             pad);
    struct srv_job *j = NULL;
    const char *err = parse(body, 1, &j);
    CHECK(!err, "a picture with a text field refused: %s", err);
    if (!j)
        return;
    CHECK(j->n_msg == 1 && !strcmp(j->msg[0].text, "ab"),
          "a picture's text field taken as the message's: %zu bytes",
          j->n_msg ? strlen(j->msg[0].text) : 0);
    srv_job_release(j);
}

/* A video part beside a picture and text: both kept in their order, the
   video marked, its own text field not the message's */
static void video_part(void)
{
    struct srv_job *j = NULL;
    const char *err = parse(
        "{\"model\":\"x\",\"messages\":[{\"role\":\"user\",\"content\":["
        "{\"type\":\"video_url\",\"video_url\":{\"url\":"
        "\"data:video/mp4;base64,AA\"},\"text\":\"no\"},"
        "{\"type\":\"image_url\",\"image_url\":\"data:image/png;base64,AA\"},"
        "{\"type\":\"text\",\"text\":\"what happens?\"}]}]}",
        1, &j);
    CHECK(!err, "a video part refused: %s", err);
    if (!j)
        return;
    CHECK(j->n_msg == 1 && j->msg[0].n_imgs == 2 &&
              j->msg[0].imgs[0].is_video && !j->msg[0].imgs[1].is_video &&
              !strcmp(j->msg[0].imgs[0].ref, "data:video/mp4;base64,AA") &&
              !strcmp(j->msg[0].text, "what happens?"),
          "a video part: %d parts kept, text '%s'",
          j->n_msg ? j->msg[0].n_imgs : -1, j->n_msg ? j->msg[0].text : "");
    srv_job_release(j);
}

/* A request of nested brackets: refused by the reader (at most 256
   levels), not walked by recursive functions until the stack ends */
static void deep(void)
{
    size_t depth = 200000;
    char *body = malloc(2 * depth + 64);
    if (!body)
        return;
    size_t w = (size_t)sprintf(body, "{\"messages\":");
    for (size_t i = 0; i < depth; i++)
        body[w++] = '[';
    for (size_t i = 0; i < depth; i++)
        body[w++] = ']';
    body[w++] = '}';
    body[w] = 0;
    CHECK(parse(body, 1, NULL) != NULL, "200000 nested arrays accepted");
    free(body);
}

int main(void)
{
    valid();
    picture_text();
    video_part();
    deep();
    invalid();
    mangled();
    indent();
    params_listed();
    checks();
    printf("test_server_request: %s\n", failures ? "FAILED" : "ok");
    return failures ? 1 : 0;
}
