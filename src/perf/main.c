/* SPDX-License-Identifier: GPL-3.0-or-later
   Copyright (C) 2026 Maurizio Cammalleri */
/*
 * janas-perf - the measurements of the project's benchmarks
 * (docs/benchmarks/method.md), the same definitions as llama.cpp's: a prompt
 * of D tokens read from an empty context (prompt tokens a second, as
 * llama-bench's pp), then a reply written after it (reply tokens a second,
 * as its tg at depth D), and the time to the first token between them. The
 * prompts are chat requests written in the model's own format, a long
 * document and a question about it, and their token ids are written to
 * files, so that llama.cpp reads exactly the same tokens.
 *
 *   janas-perf <model> --prompts <text> <dir> [--depths 512,4096,...]
 *       <dir>/prompt-<D>.int32 (the ids) and prompt-<D>.json
 *       ({"prompt": [ids]}, for llama-server's /completion), each about D
 *       tokens: the text's start, as much as fits, and the question
 *   janas-perf <model> --run <dir> [--depths ...] [--gen 256] [--rounds 3]
 *       [--exact] [--ctx N] [--cache GiB] [--json <file>] [--label <s>]
 *       every depth in every round (the order turned every other round),
 *       one JSON object a line: load time, then per test the prompt's and
 *       the reply's seconds and tokens, the first token's time, the peak
 *       memory, the bytes read from the disk, the expert cache's hits, the
 *       drafts made and kept; round 0 is the first after the model opened
 *       (a cold expert cache); --warmup n runs n rounds before them,
 *       not written, for the engine to tune itself first; --calibrate
 *       calibrates the model first where it never was on this machine
 *       (janas_llm_calibrate: the configuration chosen before the first
 *       round, not tried during the rounds)
 *   janas-perf <model> --ppl <text> [--chunk 2048] [--chunks n]
 *       perplexity as llama-perplexity computes it: chunks of the text, the
 *       second half of each scored
 *
 * --exact: the same computation as llama.cpp's where Janas can choose a
 * cheaper one: every expert the router chose, all their bits, the head as
 * in the file, exact attention scores, no drafts. Without it the engine
 * chooses as in a chat, multi-token prediction drafts included.
 */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/utsname.h>
#include <time.h>

#include "common/env_names.h"
#include "common/model_pick.h"
#include "common/sysinfo.h"
#include "common/words.h"
#include "janas/llm.h"
#include "llm/api_internal.h"
#include "llm/chat.h"
#include "llm/expert_cache.h"
#include "llm/generate.h"
#include "llm/gpu.h"
#include "llm/model.h"
#include "llm/tokenizer.h"

#ifndef JANAS_VERSION
#define JANAS_VERSION "unknown"
#endif

#define MAX_DEPTHS 16

static const char *QUESTION =
    "\n\nRead the document above, then write a detailed summary of it in "
    "plain English: its subject, its main points in order, and what a "
    "reader should remember. Write at least four paragraphs.";

static double now(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + 1e-9 * (double)ts.tv_nsec;
}

static char *read_file(const char *path, size_t *len)
{
    FILE *f = fopen(path, "rb");
    if (!f)
        return NULL;
    fseek(f, 0, SEEK_END);
    long n = ftell(f);
    fseek(f, 0, SEEK_SET);
    char *s = n >= 0 ? malloc((size_t)n + 1) : NULL;
    if (s && fread(s, 1, (size_t)n, f) != (size_t)n) {
        free(s);
        s = NULL;
    }
    fclose(f);
    if (s) {
        s[n] = 0;
        *len = (size_t)n;
    }
    return s;
}

#ifdef _WIN32
#include <windows.h>
#include <psapi.h> /* after windows.h */
/* Windows: the peak working set (KiB) and the bytes read, the two figures
   Linux gives below; the peak cannot be reset there */
static long long proc_value(const char *file, const char *key)
{
    (void)key;
    if (strstr(file, "io")) {
        IO_COUNTERS c;
        return GetProcessIoCounters(GetCurrentProcess(), &c)
                   ? (long long)c.ReadTransferCount
                   : -1;
    }
    PROCESS_MEMORY_COUNTERS m;
    return K32GetProcessMemoryInfo(GetCurrentProcess(), &m, sizeof m)
               ? (long long)(m.PeakWorkingSetSize / 1024)
               : -1;
}
#else
/* a line of /proc/self/status or /proc/self/io: its number */
static long long proc_value(const char *file, const char *key)
{
    FILE *f = fopen(file, "r");
    char line[256];
    long long v = -1;
    size_t kl = strlen(key);
    while (f && fgets(line, sizeof line, f))
        if (strncmp(line, key, kl) == 0) {
            v = atoll(line + kl);
            break;
        }
    if (f)
        fclose(f);
    return v;
}
#endif

/* the peak of the resident memory starts again from here (Linux) */
static void reset_peak(void)
{
    FILE *f = fopen("/proc/self/clear_refs", "w");
    if (f) {
        fputs("5", f);
        fclose(f);
    }
}

static int parse_depths(const char *s, uint32_t *d)
{
    int n = 0;
    while (s && *s && n < MAX_DEPTHS) {
        long v = strtol(s, (char **)&s, 10);
        if (v < 16)
            return -1;
        d[n++] = (uint32_t)v;
        if (*s == ',')
            s++;
        else if (*s)
            return -1;
    }
    return n;
}

/* The ids of a chat request: the text's first `chars` bytes, the question,
   the reply's turn started, in the model's own format. */
static int request_ids(janas_llm *llm, const char *text, size_t chars,
                       int32_t **ids, size_t *n, int quiet)
{
    struct janas_llm_chat_params cp;
    janas_llm_chat_params_default(&cp);
    cp.thinking = 0;
    janas_llm_chat *c;
    if (janas_llm_chat_create(llm, &cp, &c) != JANAS_LLM_OK)
        return -1;
    size_t ql = strlen(QUESTION);
    char *msg = malloc(chars + ql + 1);
    memcpy(msg, text, chars);
    memcpy(msg + chars, QUESTION, ql + 1);
    int32_t role = JANAS_LLM_ROLE_USER;
    const char *texts[1] = {msg};
    int32_t lens[1] = {(int32_t)(chars + ql)};
    int rc = janas_llm_chat_load(c, 1, &role, texts, lens) != JANAS_LLM_OK ||
             janas_api_format_ids(c, ids, n) != JANAS_LLM_OK;
    free(msg);
    if (rc && !quiet)
        fprintf(stderr, "janas-perf: the request: %s\n",
                janas_llm_last_error());
    janas_llm_chat_destroy(c);
    return rc ? -1 : 0;
}

static int make_prompts(janas_llm *llm, const char *text_path, const char *dir,
                        const uint32_t *depths, int nd)
{
    size_t tl;
    char *text = read_file(text_path, &tl);
    if (!text) {
        fprintf(stderr, "janas-perf: cannot read %s\n", text_path);
        return 1;
    }
    for (int i = 0; i < nd; i++) {
        /* the longest start of the text (cut at a line or a space) whose
           request is no longer than the depth */
        /* a token is seldom more than eight bytes of text */
        size_t lo = 0,
               hi = tl < (size_t)depths[i] * 8 ? tl : (size_t)depths[i] * 8;
        int32_t *ids = NULL;
        size_t n = 0;
        while (lo < hi) {
            size_t mid = (lo + hi + 1) / 2;
            /* one that does not fit the context is too long */
            if (request_ids(llm, text, mid, &ids, &n, 1) != 0)
                n = (size_t)depths[i] + 1;
            free(ids);
            ids = NULL;
            if (n <= depths[i])
                lo = mid;
            else
                hi = mid - 1;
        }
        while (lo > 0 && text[lo - 1] != ' ' && text[lo - 1] != '\n')
            lo--;
        if (request_ids(llm, text, lo, &ids, &n, 0) != 0)
            return 1;
        if (lo == tl && n < depths[i])
            fprintf(stderr,
                    "janas-perf: the text gives %zu tokens, short of %u\n", n,
                    (unsigned)depths[i]);
        char path[4200];
        snprintf(path, sizeof path, "%s/prompt-%u.int32", dir,
                 (unsigned)depths[i]);
        FILE *f = fopen(path, "wb");
        if (!f || fwrite(ids, sizeof(int32_t), n, f) != n) {
            fprintf(stderr, "janas-perf: cannot write %s\n", path);
            return 1;
        }
        fclose(f);
        snprintf(path, sizeof path, "%s/prompt-%u.json", dir,
                 (unsigned)depths[i]);
        f = fopen(path, "w");
        if (!f)
            return 1;
        fputs("{\"prompt\": [", f);
        for (size_t k = 0; k < n; k++)
            fprintf(f, "%s%d", k ? "," : "", ids[k]);
        fputs("]}\n", f);
        fclose(f);
        printf("prompt-%u: %zu tokens (%zu bytes of the text)\n",
               (unsigned)depths[i], n, lo);
        free(ids);
    }
    free(text);
    return 0;
}

static int32_t *read_ids(const char *path, size_t *n)
{
    size_t len;
    char *b = read_file(path, &len);
    if (!b)
        return NULL;
    *n = len / sizeof(int32_t);
    return (int32_t *)(void *)b;
}

struct test {
    double prompt_s, first_s, reply_s;
    uint32_t prompt_tokens, reply_tokens;
    long long peak_kib, read_bytes;
    uint64_t requests, hits, cache_read;
    uint32_t drafted, accepted;
    double joules; /* the processor package's, -1: not readable */
};

static int run_one(janas_llm *llm, int exact, const int32_t *ids, size_t n,
                   uint32_t n_gen, struct test *t)
{
    struct janas_llm_model *m = janas_llm_internal_model(llm);
    struct janas_gen_options o = {
        .spec_mode = JANAS_SPEC_OFF, .spec_k = 1, .spec_auto = 1, .eos = -1};
    if (!exact && janas_llm_model_has_mtp(m)) {
        o.spec_mode = JANAS_SPEC_MTP;
        o.spec_k = 8;
    }
    memcpy(o.stop, llm->stop, sizeof o.stop);
    o.n_stop = llm->n_stop;
    memset(t, 0, sizeof *t);
    struct janas_expert_cache_stats c0 = {0}, c1 = {0};
    struct janas_expert_cache *cache = janas_llm_model_cache(m);
    if (cache)
        janas_expert_cache_stats(cache, &c0);
    long long r0 = proc_value("/proc/self/io", "read_bytes:");
    reset_peak();
    double j0 = janas_package_joules();
    struct janas_llm_session *s = janas_llm_session_create(m, &o);
    if (!s || janas_llm_session_append(s, ids, (uint32_t)n) != 0)
        return -1;
    double t0 = now();
    if (janas_llm_session_prefill(s) != 0)
        return -1;
    double t1 = now(), t2 = t1;
    uint32_t got = 0;
    while (got < n_gen) {
        int32_t tok;
        if (janas_llm_session_next(s, &tok) != 0)
            return -1;
        if (!got)
            t2 = now();
        got++;
        int stop = 0;
        for (int k = 0; k < o.n_stop; k++)
            stop |= tok == o.stop[k];
        if (stop)
            break;
    }
    double t3 = now(), j1 = janas_package_joules();
    struct janas_gen_stats st;
    janas_llm_session_stats(s, &st);
    janas_llm_session_destroy(s);
    if (cache)
        janas_expert_cache_stats(cache, &c1);
    t->prompt_s = t1 - t0;
    t->first_s = t2 - t0;
    t->reply_s = t3 - t1;
    t->prompt_tokens = (uint32_t)n;
    t->reply_tokens = got;
    t->peak_kib = proc_value("/proc/self/status", "VmHWM:");
    long long r1 = proc_value("/proc/self/io", "read_bytes:");
    t->read_bytes = r0 >= 0 && r1 >= 0 ? r1 - r0 : -1;
    t->requests = c1.requests - c0.requests;
    t->hits = c1.hits - c0.hits;
    t->cache_read = c1.bytes_read - c0.bytes_read;
    t->drafted = st.drafted;
    t->accepted = st.accepted;
    t->joules = j0 >= 0 && j1 >= 0 ? j1 - j0 : -1;
    return 0;
}

static int perplexity(janas_llm *llm, const char *text_path, uint32_t chunk,
                      int max_chunks)
{
    size_t tl;
    char *text = read_file(text_path, &tl);
    if (!text)
        return 1;
    struct janas_tokenizer *tk = janas_llm_internal_tokenizer(llm);
    int32_t *ids = malloc((tl + 16) * sizeof(int32_t));
    if (!ids) {
        fprintf(stderr, "janas-perf: out of memory for the text's tokens\n");
        free(text);
        return 1;
    }
    /* the BOS the model's format writes (llama-perplexity's add_bos): ahead
       of the whole text, and in place of each chunk's first token */
    int32_t bos = llm->bos;
    long nt = janas_tokenizer_encode(tk, text, tl, 0, ids + (bos >= 0),
                                     (long)tl + 15);
    if (bos >= 0 && nt >= 0) {
        ids[0] = bos;
        nt++;
    }
    struct janas_llm_model *m = janas_llm_internal_model(llm);
    uint32_t nv = janas_llm_model_n_vocab(m), blk = 64;
    float *lg = malloc((size_t)blk * nv * sizeof(float));
    double nll = 0, nll2 = 0;
    long scored = 0;
    int chunks = nt > 0 ? (int)(nt / chunk) : 0;
    /* no whole chunk: an error, not a perplexity of nan that a script
       takes for a run (review of 15 Dec 2026, S8) */
    if (!lg || chunks < 1) {
        if (lg)
            fprintf(stderr,
                    "janas-perf: the text is %ld tokens, less than one "
                    "chunk of %u\n",
                    nt, (unsigned)chunk);
        else
            fprintf(stderr, "janas-perf: out of memory for the logits\n");
        free(lg);
        free(ids);
        free(text);
        return 1;
    }
    if (max_chunks > 0 && chunks > max_chunks)
        chunks = max_chunks;
    for (int c = 0; c < chunks; c++) {
        int32_t *x = ids + (size_t)c * chunk;
        int32_t keep = x[0];
        if (bos >= 0) /* as llama-perplexity: the chunk opens with BOS */
            x[0] = bos;
        for (uint32_t p = 0; p < chunk; p += blk) {
            uint32_t b = chunk - p < blk ? chunk - p : blk;
            if (janas_llm_model_forward(m, x + p, b, p, lg, 1) != 0) {
                fprintf(stderr, "janas-perf: the forward pass failed\n");
                return 1;
            }
            for (uint32_t j = 0; j < b; j++) {
                uint32_t i = p + j;
                if (i < chunk / 2 || i + 1 >= chunk)
                    continue;
                const float *v = lg + (size_t)j * nv;
                double mx = v[0], sum = 0;
                for (uint32_t k = 1; k < nv; k++)
                    if (v[k] > mx)
                        mx = v[k];
                for (uint32_t k = 0; k < nv; k++)
                    sum += exp(v[k] - mx);
                double l = mx + log(sum) - v[x[i + 1]];
                nll += l;
                nll2 += l * l;
                scored++;
            }
        }
        x[0] = keep;
        printf("[%d] %.4f\n", c + 1, exp(nll / scored));
        fflush(stdout);
    }
    double mean = nll / scored, var = nll2 / scored - mean * mean;
    double err = sqrt(var / scored) * exp(mean);
    printf("perplexity: %.4f +/- %.4f (%d chunks of %u, %ld tokens scored)\n",
           exp(mean), err, chunks, (unsigned)chunk, scored);
    free(lg);
    free(ids);
    free(text);
    return 0;
}

/* the calibration's progress, a line each tenth */
static int32_t cal_progress(void *user, const struct janas_llm_calibration *w)
{
    static int tenth = -1;
    (void)user;
    if ((int)(w->fraction * 10) > tenth) {
        tenth = (int)(w->fraction * 10);
        fprintf(stderr, "janas-perf: calibrated %d%%, %.0f s\n", 10 * tenth,
                w->seconds);
    }
    return 0;
}

/* s as the inside of a JSON string, cut to fit cap: quotes and
   backslashes escaped, control characters as spaces */
static void json_text(char *out, size_t cap, const char *s)
{
    size_t k = 0;
    for (; s && *s && k + 3 < cap; s++) {
        unsigned char c = (unsigned char)*s;
        if (c == '"' || c == '\\')
            out[k++] = '\\', out[k++] = (char)c;
        else
            out[k++] = c < 32 ? ' ' : (char)c;
    }
    out[k] = 0;
}

int main(int argc, char **argv)
{
    janas_env_check("janas-perf");
    const char *model = NULL, *prompts = NULL, *run = NULL, *ppl = NULL,
               *dir = NULL, *json = NULL, *label = "";
    uint32_t depths[MAX_DEPTHS] = {512, 4096, 16384};
    int nd = 3, rounds = 3, exact = 0, warmup = 0, calibrate = 0;
    uint32_t n_gen = 256, chunk = 2048, n_ctx = 0;
    int max_chunks = 0;
    double cache_gib = -1;
    for (int i = 1; i < argc; i++) {
        const char *a = argv[i], *v = i + 1 < argc ? argv[i + 1] : NULL;
        if (a[0] != '-' && !model)
            model = a;
        else if (strcmp(a, "--exact") == 0)
            exact = 1;
        else if (strcmp(a, "--calibrate") == 0)
            calibrate = 1;
        else if (!v)
            goto usage;
        else if (strcmp(a, "--prompts") == 0 && i + 2 < argc) {
            prompts = v;
            dir = argv[i + 2];
            i += 2;
        } else if (strcmp(a, "--run") == 0) {
            run = dir = v;
            i++;
        } else if (strcmp(a, "--ppl") == 0) {
            ppl = v;
            i++;
        } else if (strcmp(a, "--depths") == 0) {
            if ((nd = parse_depths(v, depths)) < 1)
                goto usage;
            i++;
        } else if (strcmp(a, "--gen") == 0) {
            n_gen = (uint32_t)atoi(v);
            i++;
        } else if (strcmp(a, "--rounds") == 0) {
            rounds = atoi(v);
            i++;
        } else if (strcmp(a, "--chunk") == 0) {
            chunk = (uint32_t)atoi(v);
            i++;
        } else if (strcmp(a, "--warmup") == 0) {
            warmup = atoi(v);
            i++;
        } else if (strcmp(a, "--chunks") == 0) {
            max_chunks = atoi(v);
            i++;
        } else if (strcmp(a, "--ctx") == 0) {
            n_ctx = (uint32_t)atoi(v);
            i++;
        } else if (strcmp(a, "--cache") == 0) {
            cache_gib = atof(v);
            i++;
        } else if (strcmp(a, "--json") == 0) {
            json = v;
            i++;
        } else if (strcmp(a, "--label") == 0) {
            label = v;
            i++;
        } else
            goto usage;
    }
    if (!model || !!prompts + !!run + !!ppl != 1 || rounds < 1 || n_gen < 1 ||
        chunk < 64)
        goto usage;

    struct janas_model_pick mp;
    if (janas_model_pick("janas-perf", model, &mp) != 0)
        return 1;
    struct janas_llm_params p;
    janas_llm_params_default(&p);
    uint32_t most = depths[0];
    for (int i = 1; i < nd; i++)
        if (depths[i] > most)
            most = depths[i];
    p.n_ctx = n_ctx ? n_ctx
              : ppl ? chunk + 64
              : run ? most + n_gen + 64
                    : 1u << 20;
    if (prompts) /* only the tokenizer and the template are used */
        p.n_ctx = most + 1024;
    if (cache_gib >= 0)
        p.cache_bytes = (uint64_t)(cache_gib * (1u << 30));
    static char mtp_found[4400];
    if (exact) {
        p.no_mtp = 1;
        p.min_quality = JANAS_LLM_QUALITY_HIGH;
        p.expert_bits = 6;
        p.head_bits = 0;
        p.attn_scores = JANAS_LLM_ATTN_EXACT;
    } else if (janas_model_pick_mtp(&mp, mtp_found, sizeof mtp_found))
        p.mtp_path = mtp_found;
    /* --calibrate: the choices made before the rounds, on the model opened
       apart with room for the calibration's prompts (a series' context
       can be too short for them: 512 + 256 + 64 tokens at one depth), and
       saved for the model opened after it */
    double cal_s = 0;
    if (calibrate && run) {
        struct janas_llm_params cp = p;
        if (cp.n_ctx < 2560)
            cp.n_ctx = 2560;
        janas_llm *cl;
        if (janas_llm_open(mp.path, &cp, &cl) != JANAS_LLM_OK) {
            fprintf(stderr, "janas-perf: %s\n", janas_llm_last_error());
            return 1;
        }
        if (exact)
            janas_llm_model_set_experts(janas_llm_internal_model(cl), 0);
        if (janas_llm_tuned(cl) < 2) {
            double c0 = now();
            fprintf(stderr, "janas-perf: calibrating...\n");
            if (janas_llm_calibrate(cl, cal_progress, NULL) != JANAS_LLM_OK)
                fprintf(stderr, "janas-perf: %s\n", janas_llm_last_error());
            cal_s = now() - c0;
        }
        janas_llm_close(cl);
    }
    double tl0 = now();
    janas_llm *llm;
    if (janas_llm_open(mp.path, &p, &llm) != JANAS_LLM_OK) {
        fprintf(stderr, "janas-perf: %s\n", janas_llm_last_error());
        return 1;
    }
    double load_s = now() - tl0;
    struct janas_llm_model *m = janas_llm_internal_model(llm);
    if (exact)
        janas_llm_model_set_experts(m, 0); /* the model's own count */
    if (prompts)
        return make_prompts(llm, prompts, dir, depths, nd);
    if (ppl)
        return perplexity(llm, ppl, chunk, max_chunks);

    char tuning[512] = "";
    janas_llm_tuning(llm, tuning, sizeof tuning, &(int32_t){0});
    for (char *c = tuning; *c; c++)
        if (*c == '"' || *c == '\\' || (unsigned char)*c < 32)
            *c = ' ';
    FILE *out = json ? fopen(json, "a") : stdout;
    if (!out) {
        fprintf(stderr, "janas-perf: cannot write %s\n", json);
        return 1;
    }
    char cpu[128], desc[1024];
    int32_t dl;
    struct utsname un;
    uname(&un);
    janas_cpu_name(cpu, sizeof cpu);
    /* every text from outside escaped: a Windows path's backslashes or a
       label with a quote made the line something other than JSON (review
       of 15 Dec 2026, S7) */
    char label_j[512], path_j[8400], cpu_j[256], sys_j[256], rel_j[256];
    json_text(label_j, sizeof label_j, label);
    json_text(path_j, sizeof path_j, mp.path);
    json_text(cpu_j, sizeof cpu_j, cpu);
    json_text(sys_j, sizeof sys_j, un.sysname);
    json_text(rel_j, sizeof rel_j, un.release);
    janas_llm_describe(llm, desc, sizeof desc, &dl);
    for (char *c = desc; *c; c++)
        if (*c == '"' || *c == '\\' || (unsigned char)*c < 32)
            *c = ' ';
    time_t tt = time(NULL);
    char stamp[32];
    strftime(stamp, sizeof stamp, "%Y-%m-%dT%H:%M:%S", localtime(&tt));
    fprintf(out,
            "{\"type\": \"open\", \"engine\": \"janas\", \"version\": "
            "\"%s\", \"label\": \"%s\", \"mode\": \"%s\", \"when\": \"%s\", "
            "\"model\": \"%s\", \"described\": \"%s\", \"cpu\": \"%s\", "
            "\"system\": \"%s %s\", \"memory_gib\": %.1f, \"mtp\": %d, "
            "\"load_s\": %.3f, \"peak_kib\": %lld, \"gpu\": \"%s\", "
            "\"npu\": \"%s\", \"calibrate_s\": %.1f, \"tuning\": \"%s\"}\n",
            JANAS_VERSION, label_j, exact ? "exact" : "auto", stamp, path_j,
            desc, cpu_j, sys_j, rel_j, (double)janas_mem_total() / (1 << 30),
            janas_llm_model_has_mtp(m), load_s,
            proc_value("/proc/self/status", "VmHWM:"),
            janas_llm_model_gpu(m) ? janas_gpu_name(janas_llm_model_gpu(m))
                                   : "",
            janas_llm_model_npu_name(m) ? janas_llm_model_npu_name(m) : "",
            cal_s, tuning);
    fflush(out);
    /* --warmup: rounds first, not written, for the engine to tune itself
       as a chat's first minutes do (the series as a chat runs) */
    for (int r = -warmup; r < rounds; r++)
        for (int k = 0; k < nd; k++) {
            int i = r % 2 ? nd - 1 - k : k;
            char path[4200];
            snprintf(path, sizeof path, "%s/prompt-%u.int32", dir,
                     (unsigned)depths[i]);
            size_t n;
            int32_t *ids = read_ids(path, &n);
            if (!ids) {
                fprintf(stderr, "janas-perf: cannot read %s\n", path);
                return 1;
            }
            struct test t;
            if (run_one(llm, exact, ids, n, n_gen, &t) != 0) {
                fprintf(stderr, "janas-perf: the test failed\n");
                return 1;
            }
            free(ids);
            if (r < 0) {
                fprintf(stderr, "warm-up, depth %u: prompt %.1f tok/s\n",
                        (unsigned)depths[i], t.prompt_tokens / t.prompt_s);
                continue;
            }
            fprintf(out,
                    "{\"type\": \"test\", \"engine\": \"janas\", \"label\": "
                    "\"%s\", \"mode\": \"%s\", \"round\": %d, \"depth\": %u, "
                    "\"prompt_tokens\": %u, \"prompt_s\": %.4f, "
                    "\"first_s\": %.4f, \"reply_tokens\": %u, "
                    "\"reply_s\": %.4f, \"peak_kib\": %lld, "
                    "\"read_bytes\": %lld, \"expert_requests\": %llu, "
                    "\"expert_hits\": %llu, \"expert_read_bytes\": %llu, "
                    "\"drafted\": %u, \"accepted\": %u, \"joules\": %.2f}\n",
                    label_j, exact ? "exact" : "auto", r, (unsigned)depths[i],
                    t.prompt_tokens, t.prompt_s, t.first_s, t.reply_tokens,
                    t.reply_s, t.peak_kib, t.read_bytes,
                    (unsigned long long)t.requests, (unsigned long long)t.hits,
                    (unsigned long long)t.cache_read, t.drafted, t.accepted,
                    t.joules);
            fflush(out);
            fprintf(stderr,
                    "round %d, depth %u: prompt %.1f tok/s, first token "
                    "%.2f s, reply %.2f tok/s (%u tokens)\n",
                    r, (unsigned)depths[i], t.prompt_tokens / t.prompt_s,
                    t.first_s, t.reply_tokens / t.reply_s, t.reply_tokens);
        }
    if (out != stdout)
        fclose(out);
    janas_llm_close(llm);
    return 0;
usage:
    fprintf(
        stderr,
        "usage: janas-perf <model> --prompts <text> <dir> "
        "[--depths 512,4096,...]\n"
        "       janas-perf <model> --run <dir> [--depths ...] [--gen n] "
        "[--rounds n] [--warmup n] [--calibrate] [--exact] [--ctx n] "
        "[--cache GiB] "
        "[--json file] "
        "[--label s]\n"
        "       janas-perf <model> --ppl <text> [--chunk 2048] [--chunks n] "
        "[--exact]\n");
    return 2;
}
