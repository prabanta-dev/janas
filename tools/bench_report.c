/* SPDX-License-Identifier: GPL-3.0-or-later
   Copyright (C) 2026 Maurizio Cammalleri */
/*
 * bench_report.c - the benchmark pages from the measurements: every
 * <model>.jsonl that bench_run wrote in a directory becomes a page
 * docs/benchmarks/<model>.md with its charts (SVG, a light and a dark one,
 * shown by GitHub after the reader's theme), and a row of the summary in
 * docs/benchmarks.md, between its lines <!-- bench:begin --> and
 * <!-- bench:end -->, the rest of the file as it was.
 *
 *   bench_report <data dir> <docs dir>
 *
 * Every figure is the median of the rounds after the first; the first round
 * after a model opens (a cold cache) is shown apart. llama.cpp's time to the
 * first token is its prompt's time and one reply token's, llama-server
 * giving no more; Janas-LLM's is measured.
 */
#include <dirent.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "llm/json.h"

#define MAX_DEPTHS 16
#define MAX_RUNS 64
#define N_LABELS 7

/* the ways a model is measured, in the charts' order: Janas-LLM's four
   (the CPU's and the GPU's the same computation as llama.cpp's), then
   llama.cpp's backends, as bench_run.c names them */
static const char *LABELS[N_LABELS] = {
    "janas-cpu", "janas-gpu",    "janas-npu", "janas-auto",
    "llama-cpu", "llama-vulkan", "llama-cuda"};
static const char *NAMES[N_LABELS] = {
    "Janas-LLM, CPU", "Janas-LLM, GPU",
    "Janas-LLM, NPU", "Janas-LLM, as a chat runs",
    "llama.cpp, CPU", "llama.cpp, Vulkan",
    "llama.cpp, CUDA"};
static const char *COLOR_LIGHT[N_LABELS] = {"#1e3a8a", "#2563eb", "#7c3aed",
                                            "#93c5fd", "#6b7280", "#d97706",
                                            "#16a34a"};
static const char *COLOR_DARK[N_LABELS] = {"#93c5fd", "#60a5fa", "#c4b5fd",
                                           "#dbeafe", "#9ca3af", "#fbbf24",
                                           "#4ade80"};
/* where each kind of series starts in the tables */
#define L_JCPU 0
#define L_JGPU 1
#define L_JAUTO 3
#define L_LLAMA 4 /* llama.cpp's backends from here on, the CPU first */

struct sample {
    double prompt_tps, reply_tps, first_s, peak_gib, read_gb_tok, hit_pct;
    double drafted, accepted;
    int ok;
};

struct series {
    struct sample s[MAX_DEPTHS][MAX_RUNS]; /* by depth, by round */
    int n[MAX_DEPTHS];
    struct sample cold[MAX_DEPTHS];
    double load_s;
    char args[1024], described[1024], gpu[256], npu[256];
    int present, threads_tg, threads_pp;
};

struct model {
    char name[128], slug[128], when[64], cpu[256], os[128], kernel[64],
        gpu[256], disk[128], power[16];
    double mem_gib;
    int threads;
    char jns[256], jns_sha[80], gguf[256], gguf_sha[80];
    double jns_gb, gguf_gb;
    char janas[64], llama[64];
    uint32_t depth[MAX_DEPTHS];
    int nd, gen, rounds;
    struct series se[N_LABELS];
    char ppl[2][128]; /* janas, llama.cpp */
};

static char *read_file(const char *path, size_t *len)
{
    FILE *f = fopen(path, "rb");
    if (!f)
        return NULL;
    fseek(f, 0, SEEK_END);
    long n = ftell(f);
    fseek(f, 0, SEEK_SET);
    char *s = malloc((size_t)n + 1);
    if (fread(s, 1, (size_t)n, f) != (size_t)n) {
        free(s);
        fclose(f);
        return NULL;
    }
    fclose(f);
    s[n] = 0;
    *len = (size_t)n;
    return s;
}

static void copy_str(char *dst, size_t cap, const struct janas_json *v)
{
    const char *s = janas_json_str(v);
    snprintf(dst, cap, "%s", s ? s : "");
}

static double num(const struct janas_json *o, const char *k)
{
    return janas_json_num(janas_json_get(o, k), NAN);
}

static int label_of(const char *s)
{
    for (int i = 0; i < N_LABELS; i++)
        if (s && strcmp(s, LABELS[i]) == 0)
            return i;
    return -1;
}

static int depth_index(struct model *m, uint32_t d)
{
    for (int i = 0; i < m->nd; i++)
        if (m->depth[i] == d)
            return i;
    if (m->nd == MAX_DEPTHS)
        return -1;
    int i = m->nd++;
    /* kept in order */
    while (i > 0 && m->depth[i - 1] > d) {
        m->depth[i] = m->depth[i - 1];
        for (int l = 0; l < N_LABELS; l++) {
            memcpy(m->se[l].s[i], m->se[l].s[i - 1], sizeof m->se[l].s[i]);
            m->se[l].n[i] = m->se[l].n[i - 1];
            m->se[l].cold[i] = m->se[l].cold[i - 1];
        }
        i--;
    }
    m->depth[i] = d;
    for (int l = 0; l < N_LABELS; l++) {
        memset(m->se[l].s[i], 0, sizeof m->se[l].s[i]);
        m->se[l].n[i] = 0;
        memset(&m->se[l].cold[i], 0, sizeof m->se[l].cold[i]);
    }
    return i;
}

static void read_line(struct model *m, const struct janas_json *o)
{
    const struct janas_json *t = janas_json_get(o, "type");
    if (janas_json_is(t, "machine")) {
        copy_str(m->name, sizeof m->name, janas_json_get(o, "name"));
        copy_str(m->when, sizeof m->when, janas_json_get(o, "when"));
        copy_str(m->cpu, sizeof m->cpu, janas_json_get(o, "cpu"));
        copy_str(m->os, sizeof m->os, janas_json_get(o, "os"));
        copy_str(m->kernel, sizeof m->kernel, janas_json_get(o, "kernel"));
        copy_str(m->gpu, sizeof m->gpu, janas_json_get(o, "gpu"));
        copy_str(m->disk, sizeof m->disk, janas_json_get(o, "disk"));
        copy_str(m->power, sizeof m->power, janas_json_get(o, "power"));
        m->mem_gib = num(o, "memory_kib") / (1 << 20);
        m->threads = (int)num(o, "threads");
    } else if (janas_json_is(t, "files")) {
        copy_str(m->jns, sizeof m->jns, janas_json_get(o, "jns"));
        copy_str(m->jns_sha, sizeof m->jns_sha,
                 janas_json_get(o, "jns_sha256"));
        copy_str(m->gguf, sizeof m->gguf, janas_json_get(o, "gguf"));
        copy_str(m->gguf_sha, sizeof m->gguf_sha,
                 janas_json_get(o, "gguf_sha256"));
        m->jns_gb = num(o, "jns_bytes") / 1e9;
        m->gguf_gb = num(o, "gguf_bytes") / 1e9;
    } else if (janas_json_is(t, "programs")) {
        copy_str(m->janas, sizeof m->janas, janas_json_get(o, "janas"));
        copy_str(m->llama, sizeof m->llama, janas_json_get(o, "llama_cpp"));
        m->gen = (int)num(o, "gen");
        m->rounds = (int)num(o, "rounds");
    } else if (janas_json_is(t, "ppl")) {
        int l = janas_json_is(janas_json_get(o, "engine"), "janas") ? 0 : 1;
        copy_str(m->ppl[l], sizeof m->ppl[l], janas_json_get(o, "result"));
    } else if (janas_json_is(t, "threads")) {
        /* the counts tried: in the raw data; the chosen ones are in the
           server's arguments */
    } else if (janas_json_is(t, "open")) {
        int l = label_of(janas_json_str(janas_json_get(o, "label")));
        if (l < 0)
            return;
        m->se[l].present = 1;
        m->se[l].load_s = num(o, "load_s");
        copy_str(m->se[l].args, sizeof m->se[l].args,
                 janas_json_get(o, "args"));
        copy_str(m->se[l].described, sizeof m->se[l].described,
                 janas_json_get(o, "described"));
        copy_str(m->se[l].gpu, sizeof m->se[l].gpu, janas_json_get(o, "gpu"));
        copy_str(m->se[l].npu, sizeof m->se[l].npu, janas_json_get(o, "npu"));
    } else if (janas_json_is(t, "test")) {
        int l = label_of(janas_json_str(janas_json_get(o, "label")));
        if (l < 0)
            return;
        double d = num(o, "depth");
        int r = (int)num(o, "round");
        if (!(d > 0) || r < 0 || r >= MAX_RUNS)
            return;
        int i = depth_index(m, (uint32_t)d);
        if (i < 0)
            return;
        struct sample s = {0};
        const struct janas_json *tm = janas_json_get(o, "timings");
        if (tm) { /* llama-server's */
            double pn = num(tm, "prompt_n"), pms = num(tm, "prompt_ms"),
                   gn = num(tm, "predicted_n"), gms = num(tm, "predicted_ms");
            if (!(pms > 0) || !(gms > 0) || !(gn > 0))
                return;
            s.prompt_tps = pn / pms * 1e3;
            s.reply_tps = gn / gms * 1e3;
            s.first_s = (pms + gms / gn) / 1e3;
            s.read_gb_tok = num(o, "read_bytes") / 1e9 / gn;
        } else {
            double pt = num(o, "prompt_tokens"), ps = num(o, "prompt_s"),
                   rt = num(o, "reply_tokens"), rs = num(o, "reply_s");
            if (!(ps > 0) || !(rs > 0) || !(rt > 0))
                return;
            s.prompt_tps = pt / ps;
            s.reply_tps = rt / rs;
            s.first_s = num(o, "first_s");
            s.read_gb_tok = num(o, "read_bytes") / 1e9 / rt;
            double rq = num(o, "expert_requests"), h = num(o, "expert_hits");
            s.hit_pct = rq > 0 ? 100 * h / rq : NAN;
            s.drafted = num(o, "drafted");
            s.accepted = num(o, "accepted");
        }
        s.peak_gib = num(o, "peak_kib") / (1 << 20);
        s.ok = 1;
        if (r == 0)
            m->se[l].cold[i] = s;
        else
            m->se[l].s[i][m->se[l].n[i]++] = s;
    }
}

static int cmp_d(const void *a, const void *b)
{
    double x = *(const double *)a, y = *(const double *)b;
    return x < y ? -1 : x > y;
}

/* the median of a field over the warm rounds (the cold one if alone) */
static double median(const struct series *se, int i, size_t off)
{
    double v[MAX_RUNS];
    int n = 0;
    for (int k = 0; k < se->n[i]; k++)
        v[n++] = *(const double *)((const char *)&se->s[i][k] + off);
    if (!n && se->cold[i].ok)
        v[n++] = *(const double *)((const char *)&se->cold[i] + off);
    if (!n)
        return NAN;
    qsort(v, (size_t)n, sizeof *v, cmp_d);
    return n % 2 ? v[n / 2] : (v[n / 2 - 1] + v[n / 2]) / 2;
}

static double spread(const struct series *se, int i, size_t off, int hi)
{
    double r = NAN;
    for (int k = 0; k < se->n[i]; k++) {
        double v = *(const double *)((const char *)&se->s[i][k] + off);
        if (isnan(r) || (hi ? v > r : v < r))
            r = v;
    }
    return r;
}

#define F(x) offsetof(struct sample, x)

static void slugify(const char *s, char *out, size_t cap)
{
    size_t n = 0;
    for (; *s && n + 1 < cap; s++) {
        char c = *s;
        if (c >= 'A' && c <= 'Z')
            c = (char)(c - 'A' + 'a');
        if ((c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') || c == '.')
            out[n++] = c;
        else if (n && out[n - 1] != '-')
            out[n++] = '-';
    }
    out[n] = 0;
}

static void depth_name(uint32_t d, char *b, size_t cap)
{
    if (d >= 1024 && d % 1024 == 0)
        snprintf(b, cap, "%uK", d / 1024);
    else
        snprintf(b, cap, "%u", d);
}

/* a round number above v for the axis, and its step */
static double nice_top(double v, double *step)
{
    if (!(v > 0))
        v = 1;
    double p = pow(10, floor(log10(v))), steps[] = {1, 2, 2.5, 5, 10};
    for (int i = 0; i < 5; i++)
        if (steps[i] * p * 5 >= v) {
            *step = steps[i] * p;
            return ceil(v / *step) * *step;
        }
    *step = 10 * p;
    return ceil(v / *step) * *step;
}

static void fmt_val(double v, char *b, size_t cap)
{
    if (isnan(v))
        snprintf(b, cap, "-");
    else if (v >= 100)
        snprintf(b, cap, "%.0f", v);
    else if (v >= 10)
        snprintf(b, cap, "%.1f", v);
    else
        snprintf(b, cap, "%.2f", v);
}

/*
 * A chart of grouped bars: one group per depth, one bar per way measured,
 * its value written above it. dark: the dark theme's colours.
 */
static int bar_chart(const char *path, const char *title, const char *sub,
                     const char *unit, const struct model *m, size_t off,
                     int dark)
{
    FILE *f = fopen(path, "w");
    if (!f)
        return -1;
    const char *fg = dark ? "#e5e7eb" : "#111827",
               *muted = dark ? "#9ca3af" : "#4b5563",
               *grid = dark ? "#374151" : "#e5e7eb",
               *bg = dark ? "#0d1117" : "#ffffff";
    const char **col = dark ? COLOR_DARK : COLOR_LIGHT;
    int W = 880, H = 440, L = 70, R = 20, T = 92, B = 64;
    /* the legend's rows: as many as its entries need (7 series take two) */
    int rows = 1, lw = L - 40;
    for (int l = 0; l < N_LABELS; l++)
        if (m->se[l].present) {
            int w = 17 + (int)strlen(NAMES[l]) * 6 + 22;
            if (lw + w > W - R) {
                rows++;
                lw = L - 40;
            }
            lw += w;
        }
    T += 18 * (rows - 1);
    H += 18 * (rows - 1);
    int labs[N_LABELS], nl = 0;
    for (int l = 0; l < N_LABELS; l++)
        if (m->se[l].present)
            labs[nl++] = l;
    double top = 0;
    for (int i = 0; i < m->nd; i++)
        for (int k = 0; k < nl; k++) {
            double v = median(&m->se[labs[k]], i, off);
            if (v > top)
                top = v;
        }
    double step;
    top = nice_top(top * 1.08, &step);
    fprintf(f,
            "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"%d\" "
            "height=\"%d\" viewBox=\"0 0 %d %d\" font-family=\"-apple-system,"
            "Segoe UI,Helvetica,Arial,sans-serif\">\n",
            W, H, W, H);
    fprintf(f, "<rect width=\"%d\" height=\"%d\" rx=\"10\" fill=\"%s\"/>\n", W,
            H, bg);
    fprintf(f,
            "<text x=\"%d\" y=\"34\" font-size=\"20\" font-weight=\"600\" "
            "fill=\"%s\">%s</text>\n",
            L - 40, fg, title);
    fprintf(f,
            "<text x=\"%d\" y=\"56\" font-size=\"13\" fill=\"%s\">%s</text>\n",
            L - 40, muted, sub);
    /* the legend, on as many rows as it needs */
    int lx = L - 40, ly = 68;
    for (int k = 0; k < nl; k++) {
        int w = 17 + (int)strlen(NAMES[labs[k]]) * 6 + 22;
        if (lx + w > W - R && lx > L - 40) {
            lx = L - 40;
            ly += 18;
        }
        fprintf(f,
                "<rect x=\"%d\" y=\"%d\" width=\"12\" height=\"12\" rx=\"2\" "
                "fill=\"%s\"/><text x=\"%d\" y=\"%d\" font-size=\"12\" "
                "fill=\"%s\">%s</text>\n",
                lx, ly, col[labs[k]], lx + 17, ly + 11, fg, NAMES[labs[k]]);
        lx += w;
    }
    int ph = H - T - B, pw = W - L - R;
    for (double y = 0; y <= top + step / 2; y += step) {
        int py = T + ph - (int)(ph * y / top);
        char b[32];
        if (step >= 1)
            snprintf(b, sizeof b, "%.0f", y);
        else
            fmt_val(y, b, sizeof b);
        fprintf(f,
                "<line x1=\"%d\" x2=\"%d\" y1=\"%d\" y2=\"%d\" stroke=\"%s\"/>"
                "<text x=\"%d\" y=\"%d\" font-size=\"11\" text-anchor=\"end\" "
                "fill=\"%s\">%s</text>\n",
                L, W - R, py, py, grid, L - 8, py + 4, muted, b);
    }
    fprintf(
        f,
        "<text x=\"16\" y=\"%d\" font-size=\"12\" fill=\"%s\" "
        "transform=\"rotate(-90 16 %d)\" text-anchor=\"middle\">%s</text>\n",
        T + ph / 2, muted, T + ph / 2, unit);
    double gw = (double)pw / (m->nd ? m->nd : 1), bw = gw * 0.8 / (nl ? nl : 1);
    for (int i = 0; i < m->nd; i++) {
        double gx = L + gw * i + gw * 0.1;
        for (int k = 0; k < nl; k++) {
            double v = median(&m->se[labs[k]], i, off);
            if (isnan(v))
                continue;
            int bh = (int)(ph * v / top), x = (int)(gx + bw * k),
                y = T + ph - bh;
            char b[32];
            fmt_val(v, b, sizeof b);
            fprintf(f,
                    "<rect x=\"%d\" y=\"%d\" width=\"%d\" height=\"%d\" "
                    "rx=\"3\" fill=\"%s\"/><text x=\"%d\" y=\"%d\" "
                    "font-size=\"11\" text-anchor=\"middle\" fill=\"%s\">%s"
                    "</text>\n",
                    x, y, (int)bw - 3, bh, col[labs[k]], x + (int)(bw - 3) / 2,
                    y - 5, fg, b);
        }
        char dn[16];
        depth_name(m->depth[i], dn, sizeof dn);
        fprintf(
            f,
            "<text x=\"%d\" y=\"%d\" font-size=\"13\" text-anchor=\"middle\" "
            "fill=\"%s\">%s tokens</text>\n",
            (int)(L + gw * i + gw / 2), T + ph + 22, fg, dn);
    }
    fprintf(f,
            "<text x=\"%d\" y=\"%d\" font-size=\"12\" text-anchor=\"middle\" "
            "fill=\"%s\">context: the prompt's length</text>\n",
            L + pw / 2, H - 14, muted);
    fprintf(f, "</svg>\n");
    fclose(f);
    return 0;
}

static void picture(FILE *o, const char *slug, const char *chart,
                    const char *alt)
{
    fprintf(o,
            "<picture>\n  <source media=\"(prefers-color-scheme: dark)\" "
            "srcset=\"img/%s-%s-dark.svg\">\n  <img alt=\"%s\" "
            "src=\"img/%s-%s-light.svg\" width=\"100%%\">\n</picture>\n\n",
            slug, chart, alt, slug, chart);
}

static void charts(const struct model *m, const char *docs, const char *chart,
                   const char *title, const char *sub, const char *unit,
                   size_t off)
{
    char p[4200];
    for (int dark = 0; dark < 2; dark++) {
        snprintf(p, sizeof p, "%s/benchmarks/img/%s-%s-%s.svg", docs, m->slug,
                 chart, dark ? "dark" : "light");
        bar_chart(p, title, sub, unit, m, off, dark);
    }
}

/* a table of a field: a row per way measured, a column per depth */
static void table(FILE *o, const struct model *m, size_t off, const char *unit,
                  int with_range)
{
    fprintf(o, "| %s |", unit);
    for (int i = 0; i < m->nd; i++) {
        char dn[16];
        depth_name(m->depth[i], dn, sizeof dn);
        fprintf(o, " %s |", dn);
    }
    fprintf(o, "\n|---|");
    for (int i = 0; i < m->nd; i++)
        fprintf(o, "---:|");
    fprintf(o, "\n");
    for (int l = 0; l < N_LABELS; l++) {
        if (!m->se[l].present)
            continue;
        fprintf(o, "| %s |", NAMES[l]);
        for (int i = 0; i < m->nd; i++) {
            char b[32], lo[32], hi[32];
            fmt_val(median(&m->se[l], i, off), b, sizeof b);
            if (with_range && m->se[l].n[i] > 1) {
                fmt_val(spread(&m->se[l], i, off, 0), lo, sizeof lo);
                fmt_val(spread(&m->se[l], i, off, 1), hi, sizeof hi);
                fprintf(o, " **%s** <sub>%s-%s</sub> |", b, lo, hi);
            } else
                fprintf(o, " %s |", b);
        }
        fprintf(o, "\n");
    }
    fprintf(o, "\n");
}

/* the best of the series from .. to - 1 at depth i (higher, or lower
   with low), and which it was in *which */
static double best_of(const struct model *m, int i, size_t off, int from,
                      int to, int low, int *which)
{
    double b = NAN;
    if (which)
        *which = -1;
    for (int l = from; l < to; l++) {
        if (!m->se[l].present)
            continue;
        double v = median(&m->se[l], i, off);
        if (!isnan(v) && (isnan(b) || (low ? v < b : v > b))) {
            b = v;
            if (which)
                *which = l;
        }
    }
    return b;
}

/* the same computation: Janas-LLM's CPU and GPU ways */
static double janas_same(const struct model *m, int i, size_t off, int *w)
{
    return best_of(m, i, off, L_JCPU, L_JGPU + 1, 0, w);
}

static double llama_best(const struct model *m, int i, size_t off, int *w)
{
    return best_of(m, i, off, L_LLAMA, N_LABELS, 0, w);
}

static void page(const struct model *m, const char *docs)
{
    char p[4200];
    snprintf(p, sizeof p, "%s/benchmarks/%s.md", docs, m->slug);
    FILE *o = fopen(p, "w");
    if (!o)
        return;
    fprintf(o,
            "<!-- written by tools/bench_report.c from data/%s.jsonl: edit "
            "the program, not this page -->\n# %s\n\n",
            m->slug, m->name);
    fprintf(o,
            "Measured on %.10s on %s, %.0f GiB of memory, %s (Linux %s); "
            "Janas-LLM `%s` against llama.cpp `%s`. [How these figures are "
            "taken](method.md) · [all models](../benchmarks.md) · [raw "
            "data](data/%s.jsonl)\n\n",
            m->when, m->cpu, m->mem_gib, m->os, m->kernel, m->janas, m->llama,
            m->slug);
    int deep = m->nd - 1;
    char dn[16];
    depth_name(m->depth[deep], dn, sizeof dn);
    int wj, wl;
    double je = janas_same(m, deep, F(reply_tps), &wj),
           lb = llama_best(m, deep, F(reply_tps), &wl);
    if (!isnan(je) && !isnan(lb))
        fprintf(o,
                "> **At %s tokens of context, Janas-LLM writes %.1f tokens/s "
                "computing what llama.cpp computes (%s), llama.cpp %.1f "
                "(%s): %.2f times as fast.**\n\n",
                dn, je, wj == L_JCPU ? "on the CPU" : "with the GPU", lb,
                NAMES[wl] + strlen("llama.cpp, "), je / lb);
    fprintf(o, "## Replies\n\nTokens written per second after a prompt of "
               "that many tokens (higher is better).\n\n");
    charts(m, docs, "reply", "Writing a reply",
           "tokens written per second, after the prompt (higher is better)",
           "tokens/s", F(reply_tps));
    picture(o, m->slug, "reply", "Reply speed by context");
    table(o, m, F(reply_tps), "tokens/s", 1);
    fprintf(o, "## Prompts\n\nPrompt tokens read per second, from an empty "
               "context (higher is better).\n\n");
    charts(m, docs, "prompt", "Reading the prompt",
           "prompt tokens read per second (higher is better)", "tokens/s",
           F(prompt_tps));
    picture(o, m->slug, "prompt", "Prompt speed by context");
    table(o, m, F(prompt_tps), "tokens/s", 1);
    fprintf(o, "## Time to the first token\n\nSeconds from the request to "
               "the reply's first token (lower is better).\n\n");
    charts(m, docs, "first", "Time to the first token",
           "seconds from the request to the first token of the reply "
           "(lower is better)",
           "seconds", F(first_s));
    picture(o, m->slug, "first", "Time to the first token by context");
    table(o, m, F(first_s), "seconds", 1);
    fprintf(o, "## Memory\n\nThe process's peak resident memory during each "
               "test, GiB.\n\n");
    table(o, m, F(peak_gib), "GiB", 0);
    int disk = 0;
    for (int l = 0; l < N_LABELS; l++)
        for (int i = 0; i < m->nd; i++)
            disk |= median(&m->se[l], i, F(read_gb_tok)) > 0.001;
    if (disk) {
        fprintf(o, "## Disk\n\nGB read from the disk per token written: a "
                   "model larger than the memory reads the weights it lacks "
                   "at every token.\n\n");
        table(o, m, F(read_gb_tok), "GB/token", 0);
        fprintf(o, "Janas-LLM's expert cache: share of the experts asked for "
                   "that were in memory.\n\n");
        table(o, m, F(hit_pct), "% hits", 0);
    }
    if (m->se[L_JAUTO].present) {
        double dr = 0, ac = 0;
        for (int i = 0; i < m->nd; i++)
            for (int k = 0; k < m->se[L_JAUTO].n[i]; k++) {
                dr += m->se[L_JAUTO].s[i][k].drafted;
                ac += m->se[L_JAUTO].s[i][k].accepted;
            }
        if (dr > 0)
            fprintf(o,
                    "As a chat runs, Janas-LLM drafts tokens with the model's "
                    "multi-token prediction block and checks them in one "
                    "pass: %.0f%% of %.0f drafts were kept.\n\n",
                    100 * ac / dr, dr);
    }
    if (m->ppl[0][0] || m->ppl[1][0])
        fprintf(o,
                "## Quality\n\nPerplexity on wikitext-2's test text, 40 "
                "chunks of 2,048 tokens, the second half of each scored, "
                "as llama-perplexity scores it (lower is better; the two "
                "should agree):\n\n| | perplexity |\n|---|---|\n| Janas-LLM, "
                "same computation | %s |\n| llama.cpp | %s |\n\n",
                m->ppl[0][0]
                    ? m->ppl[0] +
                          (strncmp(m->ppl[0], "perplexity: ", 12) == 0 ? 12 : 0)
                    : "-",
                m->ppl[1][0]
                    ? m->ppl[1] +
                          (strncmp(m->ppl[1], "Final estimate: PPL = ", 22) == 0
                               ? 22
                               : 0)
                    : "-");
    fprintf(o, "## The first round\n\nThe first test after the model opened, "
               "its caches cold, tokens written per second:\n\n| |");
    for (int i = 0; i < m->nd; i++) {
        depth_name(m->depth[i], dn, sizeof dn);
        fprintf(o, " %s |", dn);
    }
    fprintf(o, "\n|---|");
    for (int i = 0; i < m->nd; i++)
        fprintf(o, "---:|");
    fprintf(o, "\n");
    for (int l = 0; l < N_LABELS; l++) {
        if (!m->se[l].present)
            continue;
        fprintf(o, "| %s |", NAMES[l]);
        for (int i = 0; i < m->nd; i++) {
            char b[32];
            fmt_val(m->se[l].cold[i].ok ? m->se[l].cold[i].reply_tps : NAN, b,
                    sizeof b);
            fprintf(o, " %s |", b);
        }
        fprintf(o, "\n");
    }
    fprintf(o, "\n## What was run\n\n");
    fprintf(o,
            "- Weights: `%s` (%.2f GB, SHA-256 `%s`), read by llama.cpp; "
            "converted to `%s` (%.2f GB, SHA-256 `%s`), read by Janas-LLM "
            "([how](../../MODELS.md)).\n",
            m->gguf, m->gguf_gb, m->gguf_sha, m->jns, m->jns_gb, m->jns_sha);
    fprintf(o,
            "- The same prompts, token for token: the start of a document "
            "and a question about it, in the model's chat format; a reply of "
            "up to %d tokens, greedy, ending where the model ends it. "
            "%d rounds, every context in each, the order turned every other "
            "round; the figures are the medians of the rounds after the "
            "first, with their range.\n",
            m->gen, m->rounds);
    for (int l = 0; l < N_LABELS; l++) {
        if (!m->se[l].present)
            continue;
        if (l < L_LLAMA) {
            static const char *how[L_LLAMA] = {
                "the same computation as llama.cpp's, the GPU and the NPU "
                "left out",
                "the same computation, the GPU allowed (the NPU left out)",
                "the same computation, the prompt's blocks on the NPU",
                "the engine choosing as in a chat, after three rounds not "
                "counted in which it tuned itself (a chat's first minutes)"};
            fprintf(o, "- %s: %s; opened in %.1f s; %s", NAMES[l], how[l],
                    m->se[l].load_s, m->se[l].described);
            if (m->se[l].gpu[0])
                fprintf(o, "; GPU %s", m->se[l].gpu);
            if (m->se[l].npu[0])
                fprintf(o, "; NPU %s", m->se[l].npu);
            fprintf(o, ".\n");
        }
        else
            fprintf(o, "- %s: ready in %.1f s; `llama-server %s`.\n", NAMES[l],
                    m->se[l].load_s, m->se[l].args);
    }
    fprintf(o,
            "- The machine: %s; %d threads; %.0f GiB; disk %s; GPU %s; "
            "%s.\n\n",
            m->cpu, m->threads, m->mem_gib, m->disk[0] ? m->disk : "-",
            m->gpu[0] ? m->gpu : "-",
            strcmp(m->power, "1") == 0   ? "on mains power"
            : strcmp(m->power, "0") == 0 ? "on battery"
                                         : "power not known");
    fclose(o);
}

/* the context the summary shows: 4,096 tokens where measured, else the
   middle one */
static int summary_depth(const struct model *m)
{
    for (int i = 0; i < m->nd; i++)
        if (m->depth[i] == 4096)
            return i;
    return m->nd / 2;
}

/*
 * The summary's chart: a group per model, its reply speed at the summary's
 * context - Janas-LLM computing what llama.cpp computes, llama.cpp's
 * fastest backend, Janas-LLM as a chat runs - each bar its value, each
 * group the ratio of the first two.
 */
static void summary_chart(const char *path, struct model **ms, int nm,
                          int dark)
{
    FILE *f = fopen(path, "w");
    if (!f || !nm) {
        if (f)
            fclose(f);
        return;
    }
    const char *fg = dark ? "#e5e7eb" : "#111827",
               *muted = dark ? "#9ca3af" : "#4b5563",
               *grid = dark ? "#374151" : "#e5e7eb",
               *bg = dark ? "#0d1117" : "#ffffff";
    const char *col[3] = {dark ? COLOR_DARK[L_JGPU] : COLOR_LIGHT[L_JGPU],
                          dark ? COLOR_DARK[L_LLAMA] : COLOR_LIGHT[L_LLAMA],
                          dark ? COLOR_DARK[L_JAUTO] : COLOR_LIGHT[L_JAUTO]};
    const char *names[3] = {"Janas-LLM, the same computation",
                            "llama.cpp, its fastest backend",
                            "Janas-LLM, as a chat runs"};
    int W = 880, L = 200, R = 70, T = 96, rowh = 74;
    int H = T + rowh * nm + 30;
    double v[64][3], top = 0;
    for (int k = 0; k < nm && k < 64; k++) {
        int i = summary_depth(ms[k]);
        v[k][0] = janas_same(ms[k], i, F(reply_tps), NULL);
        v[k][1] = llama_best(ms[k], i, F(reply_tps), NULL);
        v[k][2] = median(&ms[k]->se[L_JAUTO], i, F(reply_tps));
        for (int j = 0; j < 3; j++)
            if (v[k][j] > top)
                top = v[k][j];
    }
    double step;
    top = nice_top(top * 1.05, &step);
    fprintf(f,
            "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"%d\" "
            "height=\"%d\" viewBox=\"0 0 %d %d\" font-family=\"-apple-system,"
            "Segoe UI,Helvetica,Arial,sans-serif\">\n<rect width=\"%d\" "
            "height=\"%d\" rx=\"10\" fill=\"%s\"/>\n",
            W, H, W, H, W, H, bg);
    fprintf(f,
            "<text x=\"30\" y=\"34\" font-size=\"20\" font-weight=\"600\" "
            "fill=\"%s\">Writing a reply, against llama.cpp</text>\n<text "
            "x=\"30\" y=\"56\" font-size=\"13\" fill=\"%s\">tokens written "
            "per second after a prompt of 4,096 tokens, the same machine and "
            "weights (higher is better)</text>\n",
            fg, muted);
    int lx = 30;
    for (int j = 0; j < 3; j++) {
        fprintf(f,
                "<rect x=\"%d\" y=\"68\" width=\"12\" height=\"12\" "
                "rx=\"2\" fill=\"%s\"/><text x=\"%d\" y=\"79\" "
                "font-size=\"12\" fill=\"%s\">%s</text>\n",
                lx, col[j], lx + 17, fg, names[j]);
        lx += 17 + (int)strlen(names[j]) * 6 + 26;
    }
    int pw = W - L - R;
    for (double x = 0; x <= top + step / 2; x += step) {
        int px = L + (int)(pw * x / top);
        fprintf(f,
                "<line x1=\"%d\" x2=\"%d\" y1=\"%d\" y2=\"%d\" "
                "stroke=\"%s\"/><text x=\"%d\" y=\"%d\" font-size=\"11\" "
                "text-anchor=\"middle\" fill=\"%s\">%.0f</text>\n",
                px, px, T - 6, T + rowh * nm, grid, px, T + rowh * nm + 16,
                muted, x);
    }
    for (int k = 0; k < nm && k < 64; k++) {
        int y0 = T + rowh * k + 6;
        fprintf(f,
                "<text x=\"%d\" y=\"%d\" font-size=\"14\" "
                "font-weight=\"600\" text-anchor=\"end\" fill=\"%s\">%s"
                "</text>\n",
                L - 12, y0 + 26, fg, ms[k]->name);
        if (!isnan(v[k][0]) && !isnan(v[k][1]) && v[k][1] > 0)
            fprintf(f,
                    "<text x=\"%d\" y=\"%d\" font-size=\"12\" "
                    "text-anchor=\"end\" fill=\"%s\">%.2fx</text>\n",
                    L - 12, y0 + 44, muted, v[k][0] / v[k][1]);
        for (int j = 0; j < 3; j++) {
            if (isnan(v[k][j]))
                continue;
            int bw = (int)(pw * v[k][j] / top), y = y0 + 20 * j;
            fprintf(f,
                    "<rect x=\"%d\" y=\"%d\" width=\"%d\" height=\"16\" "
                    "rx=\"3\" fill=\"%s\"/><text x=\"%d\" y=\"%d\" "
                    "font-size=\"11\" fill=\"%s\">%.1f</text>\n",
                    L, y, bw, col[j], L + bw + 5, y + 12, fg, v[k][j]);
        }
    }
    fprintf(f, "</svg>\n");
    fclose(f);
}

int main(int argc, char **argv)
{
    if (argc < 3) {
        fprintf(stderr, "usage: bench_report <data dir> <docs dir>\n");
        return 2;
    }
    DIR *d = opendir(argv[1]);
    if (!d) {
        fprintf(stderr, "bench_report: cannot read %s\n", argv[1]);
        return 1;
    }
    char p[4200];
    snprintf(p, sizeof p, "%s/benchmarks/img", argv[2]);
    struct model **ms = NULL;
    int nm = 0;
    struct dirent *e;
    while ((e = readdir(d))) {
        size_t n = strlen(e->d_name);
        if (n < 7 || strcmp(e->d_name + n - 6, ".jsonl") != 0)
            continue;
        snprintf(p, sizeof p, "%s/%s", argv[1], e->d_name);
        size_t len;
        char *text = read_file(p, &len);
        if (!text)
            continue;
        struct model *m = calloc(1, sizeof *m);
        for (char *line = text, *nl; line && *line; line = nl) {
            nl = strchr(line, '\n');
            size_t ll = nl ? (size_t)(nl - line) : strlen(line);
            if (nl)
                nl++;
            char err[128];
            struct janas_json_doc *doc =
                janas_json_parse(line, ll, err, sizeof err);
            if (!doc)
                continue;
            read_line(m, janas_json_root(doc));
            janas_json_free(doc);
        }
        free(text);
        if (!m->name[0] || !m->nd) {
            free(m);
            continue;
        }
        slugify(m->name, m->slug, sizeof m->slug);
        ms = realloc(ms, (size_t)(nm + 1) * sizeof *ms);
        ms[nm++] = m;
        page(m, argv[2]);
        printf("%s: %d contexts\n", m->name, m->nd);
    }
    closedir(d);

    /* the summary, between the markers of docs/benchmarks.md: its chart,
       then a row per model and context */
    for (int dark = 0; dark < 2; dark++) {
        snprintf(p, sizeof p, "%s/benchmarks/img/summary-%s.svg", argv[2],
                 dark ? "dark" : "light");
        summary_chart(p, ms, nm, dark);
    }
    struct janas_buf b = {0};
    janas_buf_puts(
        &b, "<!-- bench:begin -->\n<picture>\n  <source media=\"(prefers-"
            "color-scheme: dark)\" srcset=\"benchmarks/img/summary-dark.svg\">"
            "\n  <img alt=\"Reply speed against llama.cpp, by model\" "
            "src=\"benchmarks/img/summary-light.svg\" width=\"100%\">\n"
            "</picture>\n\n| Model | Context | Janas-LLM, "
            "same computation | llama.cpp, best | | Janas-LLM, as "
            "a chat runs | Prompt, the fastest: Janas-LLM / llama.cpp |\n"
            "|---|---:|---:|---:|---:|---:|---:|\n");
    for (int k = 0; k < nm; k++) {
        const struct model *m = ms[k];
        for (int i = 0; i < m->nd; i++) {
            char dn[16];
            depth_name(m->depth[i], dn, sizeof dn);
            double je = janas_same(m, i, F(reply_tps), NULL),
                   ja = median(&m->se[L_JAUTO], i, F(reply_tps)),
                   lb = llama_best(m, i, F(reply_tps), NULL),
                   jp = best_of(m, i, F(prompt_tps), 0, L_LLAMA, 0, NULL),
                   lp = llama_best(m, i, F(prompt_tps), NULL);
            if (i == 0)
                janas_buf_printf(&b, "| [%s](benchmarks/%s.md) |", m->name,
                                 m->slug);
            else
                janas_buf_puts(&b, "| |");
            janas_buf_printf(&b,
                             " %s | **%.1f** tok/s | %.1f tok/s | **%.2fx** | "
                             "%.1f tok/s | %.0f / %.0f tok/s |\n",
                             dn, je, lb, je / lb, ja, jp, lp);
        }
    }
    janas_buf_puts(&b, "<!-- bench:end -->");
    snprintf(p, sizeof p, "%s/benchmarks.md", argv[2]);
    size_t len;
    char *page_text = read_file(p, &len);
    const char *bg =
                   page_text ? strstr(page_text, "<!-- bench:begin -->") : NULL,
               *en = bg ? strstr(bg, "<!-- bench:end -->") : NULL;
    if (!en) {
        fprintf(stderr,
                "bench_report: %s has no <!-- bench:begin --> and "
                "<!-- bench:end --> lines; the summary:\n%s\n",
                p, b.p);
        return 0;
    }
    FILE *o = fopen(p, "w");
    fwrite(page_text, 1, (size_t)(bg - page_text), o);
    fputs(b.p, o);
    fputs(en + strlen("<!-- bench:end -->"), o);
    fclose(o);
    printf("%s: %d models\n", p, nm);
    janas_buf_free(&b);
    return 0;
}
