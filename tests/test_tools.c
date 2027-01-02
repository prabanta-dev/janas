/* SPDX-License-Identifier: GPL-3.0-or-later
   Copyright (C) 2026 Maurizio Cammalleri */
/*
 * test_tools.c - the tools in the words of the chat templates
 * (src/llm/tools.c): the three dialects told apart, the system message and
 * the calls of earlier turns written as the templates write them, the calls
 * a model writes read back, and the grammar of a call, which must take what
 * the templates show and refuse arguments outside the schema. Tool
 * definitions come from whoever sends a request: mangled ones must neither
 * crash nor leak (run it under asan to know the second).
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "llm/tools.h"

/* the text the builders write, without the marks of its data
   (janas_tools_plain): what the checks below read */
static void unplain(struct janas_buf *b)
{
    size_t w = 0;
    for (size_t i = 0; i < b->n; i++) {
        if (i + 3 <= b->n && (unsigned char)b->p[i] == 0xEE &&
            (unsigned char)b->p[i + 1] == 0x80 &&
            ((unsigned char)b->p[i + 2] == 0x80 ||
             (unsigned char)b->p[i + 2] == 0x81)) {
            i += 2;
            continue;
        }
        b->p[w++] = b->p[i];
    }
    b->n = w;
    if (b->p)
        janas_buf_put(b, "", 1), b->n--;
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

static const char *TOOLS =
    "[{\"type\":\"function\",\"function\":{\"name\":\"get_weather\","
    "\"description\":\" Weather now \",\"parameters\":{\"type\":\"object\","
    "\"properties\":{\"city\":{\"type\":\"string\",\"description\":\"a "
    "city\"},\"days\":{\"type\":\"integer\"}},\"required\":[\"city\"]}}},"
    "{\"name\":\"ping\"}]";

static struct janas_toolset *tools(void)
{
    char err[128];
    struct janas_toolset *t =
        janas_toolset_parse(TOOLS, strlen(TOOLS), err, sizeof(err));
    CHECK(t != NULL, "toolset: %s", err);
    return t;
}

static void test_dialects(void)
{
    CHECK(janas_tools_dialect("{{ x }}") == JANAS_TOOLS_NONE, "none");
    CHECK(janas_tools_dialect("<tool_call>\\n{\"name\"") == JANAS_TOOLS_JSON,
          "json");
    CHECK(janas_tools_dialect("<tool_call>\\n<function=x>") == JANAS_TOOLS_XML,
          "xml");
    CHECK(janas_tools_dialect("<tool_call><function=x> <name>") ==
              JANAS_TOOLS_XML_CODER,
          "xml coder");
}

static void test_system(void)
{
    struct janas_toolset *t = tools();
    if (!t)
        return;
    CHECK(janas_toolset_count(t) == 2, "count");
    CHECK(janas_toolset_find(t, "ping", 4) == 1, "find");
    CHECK(janas_toolset_find(t, "pin", 3) == -1, "find missing");
    struct janas_buf b = {0};
    janas_tools_system(&b, JANAS_TOOLS_JSON, t, "Be brief.", 9);
    unplain(&b);
    CHECK(b.p && strncmp(b.p, "Be brief.\n\n# Tools\n\nYou may call", 31) == 0,
          "json system start: %s", b.p);
    CHECK(b.p && strstr(b.p, "<tools>\n{\"type\": \"function\", \"function\": "
                             "{\"name\": \"get_weather\""),
          "json system tools: %s", b.p);
    CHECK(b.p && strstr(b.p, "\n{\"name\": \"ping\"}\n</tools>"),
          "json system bare function");
    janas_buf_free(&b);
    janas_tools_system(&b, JANAS_TOOLS_XML, t, " Be brief. ", 11);
    unplain(&b);
    CHECK(b.p && strncmp(b.p, "# Tools\n\nYou have access", 24) == 0,
          "xml system start");
    const char *end = "</IMPORTANT>\n\nBe brief.";
    size_t n = b.p ? strlen(b.p) : 0, k = strlen(end);
    CHECK(n > k && strcmp(b.p + n - k, end) == 0, "xml system end: %s",
          b.p ? b.p + n - k : "");
    janas_buf_free(&b);
    janas_tools_system(&b, JANAS_TOOLS_XML_CODER, t, NULL, 0);
    unplain(&b);
    CHECK(b.p && strncmp(b.p, "You are Qwen, a helpful AI assistant", 36) == 0,
          "coder default system");
    CHECK(b.p && strstr(b.p, "<function>\n<name>get_weather</name>\n"
                             "<description>Weather now</description>\n"
                             "<parameters>\n<parameter>\n<name>city</name>\n"
                             "<type>string</type>\n<description>a city"
                             "</description>\n</parameter>"),
          "coder function: %s", b.p);
    CHECK(b.p && strstr(b.p, "<required>[\"city\"]</required>\n</parameters>"),
          "coder extra keys");
    janas_buf_free(&b);
    janas_toolset_free(t);
    char err[128];
    static const char *const bad[] = {"{}", "[1]", "[{\"type\":\"x\"}]",
                                      "[{\"name\":\"a>b\"}]",
                                      "[{\"name\":\"f\",\"parameters\":1}]"};
    for (size_t i = 0; i < sizeof(bad) / sizeof(bad[0]); i++) {
        t = janas_toolset_parse(bad[i], strlen(bad[i]), err, sizeof(err));
        CHECK(!t, "bad toolset %zu accepted", i);
        janas_toolset_free(t);
    }
}

static void test_assistant(void)
{
    struct janas_tool_call calls[] = {
        {.name = "get_weather", .args = "{\"city\": \"Rome\", \"days\": 2}"},
        {.name = "ping", .args = "{}"},
    };
    for (int i = 0; i < 2; i++) {
        calls[i].name_n = strlen(calls[i].name);
        calls[i].args_n = strlen(calls[i].args);
    }
    struct janas_buf b = {0};
    janas_tools_assistant(&b, JANAS_TOOLS_JSON, "", 0, calls, 2);
    unplain(&b);
    CHECK(b.p && strcmp(b.p, "<tool_call>\n{\"name\": \"get_weather\", "
                             "\"arguments\": {\"city\": \"Rome\", \"days\": "
                             "2}}\n</tool_call>\n<tool_call>\n{\"name\": "
                             "\"ping\", \"arguments\": {}}\n</tool_call>") == 0,
          "json assistant: %s", b.p);
    janas_buf_free(&b);
    janas_tools_assistant(&b, JANAS_TOOLS_XML, "Let me see.", 11, calls, 1);
    unplain(&b);
    CHECK(b.p && strcmp(b.p, "Let me see.\n\n<tool_call>\n<function="
                             "get_weather>\n<parameter=city>\nRome\n"
                             "</parameter>\n<parameter=days>\n2\n"
                             "</parameter>\n</function>\n</tool_call>") == 0,
          "xml assistant: %s", b.p);
    janas_buf_free(&b);
}

static void test_parse(void)
{
    struct janas_toolset *t = tools();
    if (!t)
        return;
    struct janas_buf name = {0}, args = {0};
    const char *j = "\n{\"name\": \"get_weather\", \"arguments\": "
                    "{\"city\":\"Rome\"}}\n";
    CHECK(janas_tools_parse(JANAS_TOOLS_JSON, t, j, strlen(j), &name, &args) ==
                  0 &&
              strcmp(name.p, "get_weather") == 0 &&
              strcmp(args.p, "{\"city\": \"Rome\"}") == 0,
          "parse json: %s %s", name.p, args.p);
    janas_buf_free(&name);
    janas_buf_free(&args);
    const char *x = "\n<function=get_weather>\n<parameter=city>\nNew\nYork\n"
                    "</parameter>\n<parameter=days>\n3\n</parameter>\n"
                    "</function>\n";
    CHECK(janas_tools_parse(JANAS_TOOLS_XML, t, x, strlen(x), &name, &args) ==
                  0 &&
              strcmp(name.p, "get_weather") == 0 &&
              strcmp(args.p, "{\"city\": \"New\\nYork\", \"days\": 3}") == 0,
          "parse xml: %s %s", name.p, args.p);
    janas_buf_free(&name);
    janas_buf_free(&args);
    CHECK(janas_tools_parse(JANAS_TOOLS_JSON, t, "{\"x\":1}", 7, &name,
                            &args) != 0,
          "parse json without a name");
    janas_buf_free(&name);
    janas_buf_free(&args);
    /* a function not offered, arguments of no JSON: no call (review of 15
       Dec 2026: both reached the caller as calls) */
    static const char *const no_call[][2] = {
        {"j", "{\"name\": \"rm_rf\", \"arguments\": {}}"},
        {"j", "{\"name\": \"get_weather\", \"arguments\": \"city=Rome\"}"},
        {"j", "{\"name\": \"get_weather\", \"arguments\": [1]}"},
        {"x", "\n<function=rm_rf>\n<parameter=p>\n/\n</parameter>\n"
              "</function>\n"},
    };
    for (size_t i = 0; i < sizeof no_call / sizeof *no_call; i++) {
        const char *b = no_call[i][1];
        CHECK(janas_tools_parse(no_call[i][0][0] == 'j' ? JANAS_TOOLS_JSON
                                                        : JANAS_TOOLS_XML,
                                t, b, strlen(b), &name, &args) != 0,
              "taken as a call: %s", b);
        janas_buf_free(&name);
        janas_buf_free(&args);
    }
    const char *js = "{\"name\": \"get_weather\", \"arguments\": "
                     "\"{\\\"city\\\": \\\"Rome\\\"}\"}";
    CHECK(janas_tools_parse(JANAS_TOOLS_JSON, t, js, strlen(js), &name,
                            &args) == 0 &&
              strcmp(args.p, "{\"city\": \"Rome\"}") == 0,
          "arguments as a string: %s", args.p ? args.p : "(none)");
    janas_buf_free(&name);
    janas_buf_free(&args);
    /* Gemma's bare values: JSON's numbers as numbers, the rest strings */
    const char *g = "call:get_weather{a:inf,b:0x1A,c:.5,d:-1.5e3,e:nan,f:1.}";
    CHECK(janas_tools_parse(JANAS_TOOLS_GEMMA, t, g, strlen(g), &name, &args) ==
                  0 &&
              strcmp(args.p, "{\"a\":\"inf\",\"b\":\"0x1A\",\"c\":\".5\","
                             "\"d\":-1.5e3,\"e\":\"nan\",\"f\":\"1.\"}") == 0,
          "gemma bare values: %s", args.p ? args.p : "(none)");
    janas_buf_free(&name);
    janas_buf_free(&args);
    janas_toolset_free(t);
}

/* Whether the body (then the closing token 9) matches the call rule. */
static int call_ok(enum janas_tool_dialect d, const char *body)
{
    struct janas_toolset *t = tools();
    struct janas_gbuild *b = janas_gbuild_new();
    struct janas_jsg *j = janas_jsg_new(b);
    uint32_t r = janas_tools_rule(b, j, d, t, -1, NULL, 0, 9);
    struct janas_grammar *g = janas_grammar_make(b);
    struct janas_gmatch *m = g ? janas_gmatch_new(g, r) : NULL;
    int ok = m && janas_gmatch_feed(m, body, strlen(body), -1) == 0 &&
             janas_gmatch_feed(m, NULL, 0, 9) == 0 && janas_gmatch_accepting(m);
    janas_gmatch_free(m);
    janas_grammar_free(g);
    janas_jsg_free(j);
    janas_gbuild_free(b);
    janas_toolset_free(t);
    return ok;
}

static void test_grammar(void)
{
    CHECK(call_ok(JANAS_TOOLS_JSON, "\n{\"name\": \"get_weather\", "
                                    "\"arguments\": {\"city\": \"Rome\"}}\n"),
          "grammar json");
    CHECK(call_ok(JANAS_TOOLS_JSON,
                  "{\"name\": \"ping\", \"arguments\": {\"any\": [1]}}"),
          "grammar json, no parameters");
    CHECK(!call_ok(JANAS_TOOLS_JSON, "{\"name\": \"get_weather\", "
                                     "\"arguments\": {\"days\": 2}}"),
          "grammar json: required missing");
    CHECK(!call_ok(JANAS_TOOLS_JSON, "{\"name\": \"nope\", \"arguments\": {}}"),
          "grammar json: unknown function");
    CHECK(call_ok(JANAS_TOOLS_XML,
                  "\n<function=get_weather>\n<parameter=city>\nRome\n"
                  "</parameter>\n<parameter=days>\n2\n</parameter>\n"
                  "</function>\n"),
          "grammar xml");
    CHECK(!call_ok(JANAS_TOOLS_XML, "<function=get_weather>\n<parameter="
                                    "days>\nx\n</parameter>\n</function>"),
          "grammar xml: bad integer, required missing");
    CHECK(call_ok(JANAS_TOOLS_XML,
                  "\n<function=get_weather>\n<parameter=days>\n2\n"
                  "</parameter>\n<parameter=city>\nRome\n</parameter>\n"
                  "</function>\n"),
          "grammar xml: any order");
    CHECK(!call_ok(JANAS_TOOLS_XML,
                   "\n<function=get_weather>\n<parameter=city>\nRome\n"
                   "</parameter>\n<parameter=city>\nOslo\n</parameter>\n"
                   "</function>\n"),
          "grammar xml: a parameter twice");
    CHECK(!call_ok(JANAS_TOOLS_XML,
                   "\n<function=get_weather>\n<parameter=days>\n2\n"
                   "</parameter>\n</function>\n"),
          "grammar xml: required missing");
}

static uint64_t rng = 0x70015;
static uint32_t next_rand(void)
{
    rng = rng * 6364136223846793005ull + 1442695040888963407ull;
    return (uint32_t)(rng >> 33);
}

static void test_mangled(void)
{
    char buf[1024];
    size_t base = strlen(TOOLS);
    int parsed = 0;
    for (int it = 0; it < 5000; it++) {
        size_t n = base;
        memcpy(buf, TOOLS, n);
        for (int e = 1 + (int)(next_rand() % 3); e > 0 && n; e--) {
            uint32_t at = next_rand() % (uint32_t)n;
            if (next_rand() % 2)
                buf[at] = (char)next_rand();
            else
                n = at;
        }
        char err[64];
        struct janas_toolset *t = janas_toolset_parse(buf, n, err, sizeof(err));
        if (!t)
            continue;
        parsed++;
        for (int d = JANAS_TOOLS_JSON; d <= JANAS_TOOLS_XML_CODER; d++) {
            struct janas_buf s = {0};
            janas_tools_system(&s, d, t, "x", 1);
            unplain(&s);
            janas_buf_free(&s);
            struct janas_gbuild *b = janas_gbuild_new();
            struct janas_jsg *j = janas_jsg_new(b);
            janas_tools_rule(b, j, d, t, -1, NULL, 0, 9);
            struct janas_grammar *g = janas_grammar_make(b);
            janas_grammar_free(g);
            janas_jsg_free(j);
            janas_gbuild_free(b);
        }
        janas_toolset_free(t);
    }
    CHECK(parsed > 0, "mangled: none parsed");
}

/* DeepSeek-V4's DSML: the system text, a turn's calls as the encoding
   writes them (encode_arguments_to_dsml), and back */
static void test_dsml(void)
{
    struct janas_toolset *t = tools();
    if (!t)
        return;
    struct janas_buf b = {0};
    janas_tools_system(&b, JANAS_TOOLS_DSML, t, "Be brief.", 9);
    unplain(&b);
    CHECK(b.p &&
              strncmp(b.p, "Be brief.\n\n## Tools\n\nYou have access", 36) == 0,
          "dsml system start: %.60s", b.p);
    CHECK(b.p && strstr(b.p, "### Available Tool Schemas\n\n{\"name\": "
                             "\"get_weather\", \"description\": "),
          "dsml schemas: %s", b.p);
    CHECK(b.p && strstr(b.p, "\n{\"name\": \"ping\"}\n\nYou MUST strictly"),
          "dsml schemas end");
    janas_buf_free(&b);
    struct janas_tool_call calls[] = {
        {.name = "get_weather", .args = "{\"city\": \"Rome\", \"days\": 2}"},
        {.name = "ping", .args = "{}"},
    };
    for (int i = 0; i < 2; i++) {
        calls[i].name_n = strlen(calls[i].name);
        calls[i].args_n = strlen(calls[i].args);
    }
    janas_tools_assistant(&b, JANAS_TOOLS_DSML, "Let me see.", 11, calls, 2);
    unplain(&b);
    static const char want[] =
        "Let me see.\n\n<｜DSML｜tool_calls>\n<｜DSML｜invoke "
        "name=\"get_weather\">\n<｜DSML｜parameter name=\"city\" "
        "string=\"true\">Rome</｜DSML｜parameter>\n<｜DSML｜parameter "
        "name=\"days\" string=\"false\">2</｜DSML｜parameter>\n</｜DSML｜"
        "invoke>\n<｜DSML｜invoke name=\"ping\">\n\n</｜DSML｜invoke>\n</"
        "｜DSML｜tool_calls>";
    CHECK(b.p && strcmp(b.p, want) == 0, "dsml assistant: %s", b.p);
    struct janas_buf name = {0}, args = {0};
    const char *inv = b.p ? strstr(b.p, "<｜DSML｜invoke") : NULL;
    CHECK(inv &&
              janas_tools_parse(JANAS_TOOLS_DSML, t, inv, strlen(inv), &name,
                                &args) == 0 &&
              strcmp(name.p, "get_weather") == 0 &&
              strcmp(args.p, "{\"city\": \"Rome\", \"days\": 2}") == 0,
          "parse dsml: %s %s", name.p, args.p);
    janas_buf_free(&name);
    janas_buf_free(&args);
    const char *bad = "<｜DSML｜invoke name=\"nope\">\n</｜DSML｜invoke>";
    CHECK(janas_tools_parse(JANAS_TOOLS_DSML, t, bad, strlen(bad), &name,
                            &args) != 0,
          "parse dsml of an unknown function");
    janas_buf_free(&name);
    janas_buf_free(&args);
    janas_buf_free(&b);
    janas_toolset_free(t);
}

/* Muse-Glimmer's calls: a string as it is (a number-looking one too, where
   the schema says string), a number as JSON, a function not offered refused,
   a parameter left open refused */
static void test_atem(void)
{
    struct janas_toolset *t = tools();
    if (!t)
        return;
    CHECK(janas_tools_dialect("x <atem:function_calls> y") == JANAS_TOOLS_ATEM,
          "atem's dialect");
    struct janas_buf name = {0}, args = {0};
    const char *a =
        "<atem:function_calls>\n<atem:invoke name=\"get_weather\">\n"
        "<atem:parameter name=\"city\">New\nYork</atem:parameter>\n"
        "<atem:parameter name=\"days\">3</atem:parameter>\n"
        "</atem:invoke>\n</atem:function_calls>";
    CHECK(janas_tools_parse(JANAS_TOOLS_ATEM, t, a, strlen(a), &name, &args) ==
                  0 &&
              strcmp(name.p, "get_weather") == 0 &&
              strcmp(args.p, "{\"city\": \"New\\nYork\", \"days\": 3}") == 0,
          "parse atem: %s %s", name.p, args.p);
    janas_buf_free(&name);
    janas_buf_free(&args);
    const char *num = "<atem:invoke name=\"get_weather\">\n"
                      "<atem:parameter name=\"city\">10</atem:parameter>\n"
                      "</atem:invoke>";
    CHECK(janas_tools_parse(JANAS_TOOLS_ATEM, t, num, strlen(num), &name,
                            &args) == 0 &&
              strcmp(args.p, "{\"city\": \"10\"}") == 0,
          "atem, a string that looks a number: %s", args.p);
    janas_buf_free(&name);
    janas_buf_free(&args);
    const char *bad[] = {
        "<atem:invoke name=\"nope\">\n</atem:invoke>",
        ("<atem:invoke name=\"get_weather\">\n<atem:parameter name=\"city\">"
         "Rome\n</atem:invoke>"),
        "<atem:invoke name=\"get_weather"};
    for (int i = 0; i < 3; i++) {
        CHECK(janas_tools_parse(JANAS_TOOLS_ATEM, t, bad[i], strlen(bad[i]),
                                &name, &args) != 0,
              "atem, not a call (%d)", i);
        janas_buf_free(&name);
        janas_buf_free(&args);
    }
    janas_toolset_free(t);
}

/* MiniCPM5's calls, what stands between its <function and </function>
   tokens: a string as it is, a number as JSON, a value in a CDATA block
   taken out of it; a function not offered and a parameter left open
   refused */
static void test_cpm(void)
{
    struct janas_toolset *t = tools();
    if (!t)
        return;
    CHECK(janas_tools_dialect("<function name=\"f\"><param name=\"k\">v"
                              "</param></function>") == JANAS_TOOLS_CPM,
          "MiniCPM5's dialect");
    /* Qwen3-Coder's <function=f> is not it */
    CHECK(janas_tools_dialect("<tool_call><function=f><parameter=k>") ==
              JANAS_TOOLS_XML,
          "Qwen's XML taken for MiniCPM5's");
    struct janas_buf name = {0}, args = {0};
    const char *a = " name=\"get_weather\"><param name=\"city\">"
                    "<![CDATA[New\nYork & <Rome>]]></param>"
                    "<param name=\"days\">3</param>";
    CHECK(janas_tools_parse(JANAS_TOOLS_CPM, t, a, strlen(a), &name, &args) ==
                  0 &&
              strcmp(name.p, "get_weather") == 0 &&
              strcmp(args.p, "{\"city\": \"New\\nYork & <Rome>\", "
                             "\"days\": 3}") == 0,
          "parse MiniCPM5's: %s %s", name.p, args.p);
    janas_buf_free(&name);
    janas_buf_free(&args);
    const char *num = " name=\"get_weather\"><param name=\"city\">10</param>";
    CHECK(janas_tools_parse(JANAS_TOOLS_CPM, t, num, strlen(num), &name,
                            &args) == 0 &&
              strcmp(args.p, "{\"city\": \"10\"}") == 0,
          "MiniCPM5's, a string that looks a number: %s", args.p);
    janas_buf_free(&name);
    janas_buf_free(&args);
    const char *bad[] = {" name=\"nope\">",
                         " name=\"get_weather\"><param name=\"city\">Rome",
                         " name=\"get_weather"};
    for (int i = 0; i < 3; i++) {
        CHECK(janas_tools_parse(JANAS_TOOLS_CPM, t, bad[i], strlen(bad[i]),
                                &name, &args) != 0,
              "MiniCPM5's, not a call (%d)", i);
        janas_buf_free(&name);
        janas_buf_free(&args);
    }
    janas_toolset_free(t);
}

/* Spark-X's calls, what stands between its <tool_call> and </tool_call>
   tokens: the name, then keys and values between marks; a string as it
   is, a number as JSON; a function not offered and a value left open
   refused */
static void test_argkv(void)
{
    struct janas_toolset *t = tools();
    if (!t)
        return;
    CHECK(janas_tools_dialect("<tool_call>f<arg_key>k</arg_key><arg_value>v"
                              "</arg_value></tool_call>") == JANAS_TOOLS_ARGKV,
          "Spark-X's dialect");
    struct janas_buf name = {0}, args = {0};
    const char *a = "get_weather<arg_key>city</arg_key><arg_value>New\nYork"
                    "</arg_value><arg_key>days</arg_key><arg_value>3"
                    "</arg_value>";
    CHECK(janas_tools_parse(JANAS_TOOLS_ARGKV, t, a, strlen(a), &name, &args) ==
                  0 &&
              strcmp(name.p, "get_weather") == 0 &&
              strcmp(args.p, "{\"city\": \"New\\nYork\", \"days\": 3}") == 0,
          "parse Spark-X's: %s %s", name.p, args.p);
    janas_buf_free(&name);
    janas_buf_free(&args);
    const char *num = "\nget_weather\n<arg_key>city</arg_key><arg_value>10"
                      "</arg_value>";
    CHECK(janas_tools_parse(JANAS_TOOLS_ARGKV, t, num, strlen(num), &name,
                            &args) == 0 &&
              strcmp(name.p, "get_weather") == 0 &&
              strcmp(args.p, "{\"city\": \"10\"}") == 0,
          "Spark-X's, a string that looks a number: %s %s", name.p, args.p);
    janas_buf_free(&name);
    janas_buf_free(&args);
    /* K2-Horizon's: the marks with their owner's name, lines between, a
       type said and not read */
    CHECK(janas_tools_dialect("<ifm|arg_key>k</ifm|arg_key><ifm|arg_value>v"
                              "</ifm|arg_value>") == JANAS_TOOLS_ARGKV,
          "K2-Horizon's dialect");
    /* its template shows the tools in MiniCPM5's shapes too: still its */
    CHECK(janas_tools_dialect("<function name=\"f\"><param name=\"p\">"
                              "<ifm|arg_key>k</ifm|arg_key><ifm|arg_value>v"
                              "</ifm|arg_value>") == JANAS_TOOLS_ARGKV,
          "K2-Horizon's dialect beside a declaration like MiniCPM5's");
    const char *k2 = "get_weather\n<ifm|arg_key>city</ifm|arg_key>\n"
                     "<ifm|arg_value>Rome</ifm|arg_value>\n<ifm|arg_key>days"
                     "</ifm|arg_key>\n<ifm|arg_type>int</ifm|arg_type>\n"
                     "<ifm|arg_value>2</ifm|arg_value>\n";
    CHECK(janas_tools_parse(JANAS_TOOLS_ARGKV, t, k2, strlen(k2), &name,
                            &args) == 0 &&
              strcmp(name.p, "get_weather") == 0 &&
              strcmp(args.p, "{\"city\": \"Rome\", \"days\": 2}") == 0,
          "parse K2-Horizon's: %s %s", name.p, args.p);
    janas_buf_free(&name);
    janas_buf_free(&args);
    /* Hunyuan v3's: a mark of its own after the name, lines between; a
       call with no arguments is the name and the mark alone; a name that
       is only the mark is no call */
    const char *hy = "get_weather<tool_sep>\n<arg_key>city</arg_key>\n"
                     "<arg_value>Rome</arg_value>\n<arg_key>days</arg_key>\n"
                     "<arg_value>2</arg_value>\n";
    CHECK(janas_tools_parse(JANAS_TOOLS_ARGKV, t, hy, strlen(hy), &name,
                            &args) == 0 &&
              strcmp(name.p, "get_weather") == 0 &&
              strcmp(args.p, "{\"city\": \"Rome\", \"days\": 2}") == 0,
          "parse Hunyuan's: %s %s", name.p, args.p);
    janas_buf_free(&name);
    janas_buf_free(&args);
    const char *hy0 = "get_weather <tool_sep>\n";
    CHECK(janas_tools_parse(JANAS_TOOLS_ARGKV, t, hy0, strlen(hy0), &name,
                            &args) == 0 &&
              strcmp(name.p, "get_weather") == 0 && strcmp(args.p, "{}") == 0,
          "parse Hunyuan's, no arguments: %s %s", name.p, args.p);
    janas_buf_free(&name);
    janas_buf_free(&args);
    const char *hyx = "<tool_sep>\n<arg_key>city</arg_key><arg_value>Rome"
                      "</arg_value>";
    CHECK(janas_tools_parse(JANAS_TOOLS_ARGKV, t, hyx, strlen(hyx), &name,
                            &args) != 0,
          "Hunyuan's, a call without a name taken");
    janas_buf_free(&name);
    janas_buf_free(&args);
    const char *bad[] = {"nope<arg_key>city</arg_key><arg_value>x</arg_value>",
                         "get_weather<arg_key>city</arg_key><arg_value>Rome",
                         "<arg_key>city</arg_key><arg_value>Rome</arg_value>"};
    for (int i = 0; i < 3; i++) {
        CHECK(janas_tools_parse(JANAS_TOOLS_ARGKV, t, bad[i], strlen(bad[i]),
                                &name, &args) != 0,
              "Spark-X's, not a call (%d)", i);
        janas_buf_free(&name);
        janas_buf_free(&args);
    }
    janas_toolset_free(t);
}

/* LFM2's calls: a Python list between two tokens, several calls in it;
   strings in single quotes with their escapes, lists and mappings as JSON,
   True, False and None as Python writes them; a function not offered, a
   list left open and text after the list refused */
static void test_pylist(void)
{
    struct janas_toolset *t = tools();
    if (!t)
        return;
    CHECK(janas_tools_dialect("{{- \"<|tool_call_start|>[\" + x + "
                              "\"]<|tool_call_end|>\" -}}") ==
              JANAS_TOOLS_PYLIST,
          "LFM2's dialect");
    const char *two = "[get_weather(city='New\\nYork, it\\'s', days=3), "
                      "get_weather(city='Rome', opts={\"a\": [1, \"]\"]}, "
                      "ok=True, none=None, f=-1.5e3)]";
    static const char *const want[2][2] = {
        {"get_weather", "{\"city\": \"New\\nYork, it's\", \"days\": 3}"},
        {"get_weather",
         "{\"city\": \"Rome\", \"opts\": {\"a\": [1, \"]\"]}, \"ok\": "
         "true, \"none\": null, \"f\": -1.5e3}"}};
    size_t at = 0;
    for (int i = 0; i < 2; i++) {
        struct janas_buf name = {0}, args = {0};
        int r = janas_tools_pylist_next(t, two, strlen(two), &at, &name, &args);
        janas_buf_put(&name, "", 0);
        janas_buf_put(&args, "", 0);
        CHECK(r == 1 && !strcmp(name.p, want[i][0]) &&
                  !strcmp(args.p, want[i][1]),
              "LFM2's call %d: %d %s %s", i, r, name.p, args.p);
        janas_buf_free(&name);
        janas_buf_free(&args);
    }
    struct janas_buf name = {0}, args = {0};
    CHECK(janas_tools_pylist_next(t, two, strlen(two), &at, &name, &args) == 0,
          "LFM2's list does not end after its two calls");
    janas_buf_free(&name);
    janas_buf_free(&args);
    const char *none = "[get_weather()]";
    CHECK(janas_tools_parse(JANAS_TOOLS_PYLIST, t, none, strlen(none), &name,
                            &args) == 0 &&
              !strcmp(args.p, "{}"),
          "LFM2's call without arguments: %s", args.p ? args.p : "(none)");
    janas_buf_free(&name);
    janas_buf_free(&args);
    const char *bad[] = {"[nope(city='x')]",
                         "[get_weather(city='Rome)]",
                         "get_weather(city='Rome')",
                         "[get_weather(city='Rome'",
                         "[get_weather(city='Rome')] and more",
                         "[get_weather(city)]"};
    for (int i = 0; i < 6; i++) {
        size_t k = 0;
        int r = 1;
        while (r == 1) {
            r = janas_tools_pylist_next(t, bad[i], strlen(bad[i]), &k, &name,
                                        &args);
            janas_buf_free(&name);
            janas_buf_free(&args);
        }
        CHECK(r == -1, "LFM2's, not a list of calls (%d): %d", i, r);
    }
    janas_toolset_free(t);
}

/* Mistral's calls (NemoChonk): the function before [ARGS], a JSON object
   after it; a function not offered, arguments that are no object or no
   JSON, a call without [ARGS] refused */
static void test_mistral(void)
{
    struct janas_toolset *t = tools();
    if (!t)
        return;
    CHECK(janas_tools_dialect("[AVAILABLE_TOOLS][ x [TOOL_CALLS] y [ARGS]") ==
              JANAS_TOOLS_MISTRAL,
          "mistral's dialect");
    CHECK(janas_tools_dialect("[TOOL_CALLS] alone") == JANAS_TOOLS_NONE,
          "not mistral's without the tools' list");
    struct janas_buf name = {0}, args = {0};
    const char *a = "get_weather[ARGS]{\"city\": \"New\\nYork\", \"days\":3}";
    CHECK(janas_tools_parse(JANAS_TOOLS_MISTRAL, t, a, strlen(a), &name,
                            &args) == 0 &&
              strcmp(name.p, "get_weather") == 0 &&
              strcmp(args.p, "{\"city\": \"New\\nYork\", \"days\": 3}") == 0,
          "parse mistral: %s %s", name.p, args.p);
    janas_buf_free(&name);
    janas_buf_free(&args);
    const char *bad[] = {"nope[ARGS]{}", "get_weather[ARGS][1, 2]",
                         "get_weather[ARGS]{\"city\": ", "get_weather{}"};
    for (int i = 0; i < 4; i++) {
        CHECK(janas_tools_parse(JANAS_TOOLS_MISTRAL, t, bad[i], strlen(bad[i]),
                                &name, &args) != 0,
              "mistral, not a call (%d)", i);
        janas_buf_free(&name);
        janas_buf_free(&args);
    }
    janas_toolset_free(t);
}

/* gpt-oss's calls: the function's name, from the message's header, a new
   line and the arguments as a JSON object; a function not offered,
   arguments that are no object or no JSON, no name refused */
static void test_harmony(void)
{
    struct janas_toolset *t = tools();
    if (!t)
        return;
    struct janas_buf name = {0}, args = {0};
    const char *a = "get_weather\n{\"city\":\"Rome\",\"days\":2}";
    CHECK(janas_tools_parse(JANAS_TOOLS_HARMONY, t, a, strlen(a), &name,
                            &args) == 0 &&
              strcmp(name.p, "get_weather") == 0 &&
              strcmp(args.p, "{\"city\": \"Rome\", \"days\": 2}") == 0,
          "parse harmony: %s %s", name.p, args.p);
    janas_buf_free(&name);
    janas_buf_free(&args);
    const char *bad[] = {"nope\n{}", "get_weather\n[1, 2]",
                         "get_weather\n{\"city\": ", "\n{}", "get_weather{}"};
    for (int i = 0; i < 5; i++) {
        CHECK(janas_tools_parse(JANAS_TOOLS_HARMONY, t, bad[i], strlen(bad[i]),
                                &name, &args) != 0,
              "harmony, not a call (%d)", i);
        janas_buf_free(&name);
        janas_buf_free(&args);
    }
    janas_toolset_free(t);
}

/* Phi's calls: a JSON list of {"name", "arguments"} between two tokens,
   read one at a time; an item as OpenAI writes a call; one object alone;
   a function not offered, arguments that are no object, an empty list and
   what is no JSON refused */
static void test_phi(void)
{
    struct janas_toolset *t = tools();
    if (!t)
        return;
    CHECK(janas_tools_dialect("{{ '<|tool|>' + message['tools'] + "
                              "'<|/tool|>' + '<|end|>' }}") == JANAS_TOOLS_PHI,
          "phi's dialect");
    const char *two = "[{\"name\": \"get_weather\", \"arguments\": {\"city\": "
                      "\"Rome\", \"days\": 2}}, {\"type\": \"function\", "
                      "\"function\": {\"name\": \"get_weather\", "
                      "\"arguments\": {\"city\": \"Oslo\"}}}]";
    size_t at = 0;
    struct janas_buf name = {0}, args = {0};
    CHECK(janas_tools_jsonlist_next(t, two, strlen(two), &at, &name, &args) ==
                  1 &&
              at == 1 && !strncmp(name.p, "get_weather", name.n) &&
              strstr(args.p, "Rome"),
          "phi: the first call of two");
    janas_buf_free(&name);
    janas_buf_free(&args);
    CHECK(janas_tools_jsonlist_next(t, two, strlen(two), &at, &name, &args) ==
                  1 &&
              at == 2 && strstr(args.p, "Oslo"),
          "phi: the second call, written as OpenAI's");
    janas_buf_free(&name);
    janas_buf_free(&args);
    CHECK(janas_tools_jsonlist_next(t, two, strlen(two), &at, &name, &args) ==
              0,
          "phi: the list's end");
    const char *one = "{\"name\": \"get_weather\"}";
    at = 0;
    CHECK(janas_tools_jsonlist_next(t, one, strlen(one), &at, &name, &args) ==
                  1 &&
              !strcmp(args.p, "{}"),
          "phi: one object, no arguments");
    janas_buf_free(&name);
    janas_buf_free(&args);
    const char *bad[] = {"[{\"name\": \"nope\", \"arguments\": {}}]",
                         "[{\"name\": \"get_weather\", \"arguments\": [1]}]",
                         "[]", "[{\"name\": \"get_weather\"", "get_weather()"};
    for (int i = 0; i < 5; i++) {
        at = 0;
        CHECK(janas_tools_jsonlist_next(t, bad[i], strlen(bad[i]), &at, &name,
                                        &args) == -1,
              "phi, not a call (%d)", i);
        janas_buf_free(&name);
        janas_buf_free(&args);
    }
    janas_toolset_free(t);
}

int main(void)
{
    test_dsml();
    test_atem();
    test_cpm();
    test_argkv();
    test_pylist();
    test_mistral();
    test_harmony();
    test_phi();
    test_dialects();
    test_system();
    test_assistant();
    test_parse();
    test_grammar();
    test_mangled();
    if (failures) {
        printf("test_tools: %d failures\n", failures);
        return 1;
    }
    printf("test_tools: ok\n");
    return 0;
}
