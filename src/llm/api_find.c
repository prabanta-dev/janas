/* SPDX-License-Identifier: GPL-3.0-or-later
   Copyright (C) 2026 Maurizio Cammalleri */
/*
 * api_find.c - the multi-token prediction file of a model, found beside it
 * (janas_llm_find_mtp in llm.h).
 *
 * A file is taken by its name and by what its header says. The name: for a
 * model of the catalog the prediction file the catalog names for it, for
 * any other the model's own stem followed by "-mtp" or "-eagle3"
 * (qwen3.5-2b-q4km.jns: qwen3.5-2b-q4km-mtp*.jns or qwen3.5-2b-mtp*.jns,
 * the stem with or without its quantization). The header: Gemma 4's
 * assistant (gemma4-assistant) whose output is as wide as the model and
 * whose vocabulary is the model's, an MTP block (tools/hf2jns_mtp) of the
 * model's architecture, one layer, as wide, with as many experts and as
 * many a token, or an EAGLE-3 head (tools/hf2jns_eagle3) of its
 * architecture, one layer, as wide; both with the model's hyperparameters
 * in their metadata (which the converters copy from the model they were
 * made for). A file that fits by
 * its header alone may be another model's: issue #84 had a fine-tune of
 * Qwen3.6-35B-A3B take the block of another fine-tune beside it, the two
 * alike in every shape. A model with its own block inside its file takes
 * none: the caller names one (--mtp) to have it in place of its own. The
 * name only settles a tie among the files taken: the one sharing the
 * longest start with the model's name wins.
 */
#define _GNU_SOURCE
#include <ctype.h>
#include <dirent.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>
#include <sys/stat.h>

#include "common/catalog.h"
#include "llm/chat.h"
#include "llm/model.h"
#include "jns.h"

/* An MTP block or an assistant is a small part of its model - Qwen3.5-2B's
   45 MB beside 1.3 GB, Qwen3.8-Flash-Next's 1.9 GB beside 66 GB - so a file
   larger than a quarter of the model, and than 2 GiB, is another model,
   whose header is not worth reading. The 2 GiB alone left out the block
   unsloth recommends for Qwen3.8-Flash-Next, its Q8_0, 2.6 GB. */
#define MTP_MIN_CAP ((uint64_t)2 << 30)

/* the hyperparameters an MTP block's metadata carries from its model, by
   the key's end after "<arch>." */
static const char *const SAME[] = {
    "block_count",          "embedding_length",
    "feed_forward_length",  "expert_feed_forward_length",
    "attention.head_count", "attention.head_count_kv"};
#define N_SAME (sizeof SAME / sizeof *SAME)

struct model_shape {
    char arch[32];
    uint32_t d_model, n_expert, n_expert_used;
    uint64_t n_vocab, n_tokens;
    int has[N_SAME];
    uint32_t same[N_SAME];
};

static uint64_t vocab_of(const struct janas_jns *j)
{
    const struct janas_jns_tensor *t = janas_jns_tensor(j, "token_embd.weight");
    return t ? t->dims[1] : 0;
}

static uint64_t tokens_of(const struct janas_jns *j)
{
    uint64_t n = 0;
    const uint8_t *d;
    if (janas_jns_meta_strings(j, "tokenizer.ggml.tokens", &n, &d) != 0)
        return 0;
    return n;
}

static void shape_of(const struct janas_jns *j, struct model_shape *m)
{
    memset(m, 0, sizeof *m);
    snprintf(m->arch, sizeof(m->arch), "%.31s", j->h.arch);
    m->d_model = j->h.d_model;
    m->n_expert = j->h.n_expert;
    m->n_expert_used = j->h.n_expert_used;
    m->n_vocab = vocab_of(j);
    m->n_tokens = tokens_of(j);
    for (size_t i = 0; i < N_SAME; i++) {
        char key[96];
        snprintf(key, sizeof key, "%.31s.%s", m->arch, SAME[i]);
        m->has[i] = janas_jns_meta_u32(j, key, &m->same[i]) == 0;
    }
}

/* 1 if j fits the model m; else 0, and why not in why */
static int fits(const struct janas_jns *j, const struct model_shape *m,
                char *why, size_t len)
{
    const struct janas_jns_header *h = &j->h;
    if (strncmp(h->arch, "gemma4-assistant", sizeof(h->arch)) == 0) {
        uint32_t out = 0;
        if (strcmp(m->arch, "gemma4") != 0)
            snprintf(why, len, "a Gemma 4 assistant, the model is %s", m->arch);
        else if (janas_jns_meta_u32(j, "gemma4-assistant.embedding_length_out",
                                    &out) != 0 ||
                 out != m->d_model)
            snprintf(why, len, "its output is %u wide, the model %u",
                     (unsigned)out, (unsigned)m->d_model);
        else if (vocab_of(j) != m->n_vocab)
            snprintf(why, len, "a vocabulary of %llu, the model's %llu",
                     (unsigned long long)vocab_of(j),
                     (unsigned long long)m->n_vocab);
        else
            return 1;
        return 0;
    }
    /* a DFlash-2 drafter (model_dflash.c): a model of its own
       architecture that reads the main one's rows and writes with its
       table, so of its width and its vocabulary */
    if (strncmp(h->arch, "dflash", sizeof(h->arch)) == 0) {
        uint64_t nt = tokens_of(j);
        if (h->d_model != m->d_model)
            snprintf(why, len, "a drafter %u wide, the model %u",
                     (unsigned)h->d_model, (unsigned)m->d_model);
        else if (nt && m->n_tokens && nt != m->n_tokens)
            snprintf(why, len,
                     "a drafter for a vocabulary of %llu, the model's %llu",
                     (unsigned long long)nt, (unsigned long long)m->n_tokens);
        else
            return 1;
        return 0;
    }
    if (strncmp(h->arch, m->arch, sizeof(h->arch)) != 0) {
        snprintf(why, len, "architecture %.32s, the model's %s", h->arch,
                 m->arch);
        return 0;
    }
    /* an EAGLE-3 head: one layer of its own, no experts */
    int eagle = janas_jns_tensor(j, "eagle3.fc.weight") != NULL;
    if (h->n_layer != 1 ||
        (!eagle && !janas_jns_tensor(j, "mtp.eh_proj.weight"))) {
        snprintf(why, len, "not an MTP block (%u layers)",
                 (unsigned)h->n_layer);
        return 0;
    }
    if (h->d_model != m->d_model) {
        snprintf(why, len, "%u wide, the model %u", (unsigned)h->d_model,
                 (unsigned)m->d_model);
        return 0;
    }
    if (!eagle &&
        (h->n_expert != m->n_expert || h->n_expert_used != m->n_expert_used)) {
        snprintf(why, len, "%u experts, %u a token; the model %u, %u",
                 (unsigned)h->n_expert, (unsigned)h->n_expert_used,
                 (unsigned)m->n_expert, (unsigned)m->n_expert_used);
        return 0;
    }
    uint64_t nt = tokens_of(j);
    if (nt && m->n_tokens && nt != m->n_tokens) {
        snprintf(why, len, "made for a vocabulary of %llu, the model's %llu",
                 (unsigned long long)nt, (unsigned long long)m->n_tokens);
        return 0;
    }
    for (size_t i = 0; i < N_SAME; i++) {
        char key[96];
        uint32_t v;
        snprintf(key, sizeof key, "%.31s.%s", m->arch, SAME[i]);
        if (m->has[i] && janas_jns_meta_u32(j, key, &v) == 0 &&
            v != m->same[i]) {
            snprintf(why, len, "made for a model with %s %u, this one %u",
                     SAME[i], (unsigned)v, (unsigned)m->same[i]);
            return 0;
        }
    }
    return 1;
}

/* a segment of a name that is a quantization: q4km, q4_k_m, udq4kxl,
   iq2_xxs, gq4km, ptq1_p, bf16, f16, f32, mxfp4, nvfp4 */
static int quant_segment(const char *s, size_t n)
{
    char l[32];
    if (n == 0 || n >= sizeof l)
        return 0;
    int digit = 0, q = 0;
    for (size_t i = 0; i < n; i++) {
        l[i] = (char)tolower((unsigned char)s[i]);
        digit |= isdigit((unsigned char)l[i]) != 0;
        q |= l[i] == 'q';
    }
    l[n] = 0;
    return digit && (q || strcmp(l, "f16") == 0 || strcmp(l, "bf16") == 0 ||
                     strcmp(l, "f32") == 0 || strstr(l, "fp4") != NULL);
}

/* whether name (a file's, ".jns" off) is the stem's n bytes with "-mtp"
   or "-eagle3" after them, then nothing more or a separator */
static int stem_mtp(const char *name, const char *stem, size_t n)
{
    if (strncasecmp(name, stem, n) != 0)
        return 0;
    size_t k = !strncasecmp(name + n, "-mtp", 4)      ? 4
               : !strncasecmp(name + n, "-eagle3", 7) ? 7
                                                      : 0;
    if (!k)
        return 0;
    char c = name[n + k];
    return c == 0 || c == '-' || c == '_' || c == '.';
}

/* the name a prediction file beside the model must have: the catalog's,
   or "<stem>-mtp*.jns" */
struct names {
    const char *catalog; /* a model of the catalog: its file, "" for none */
    char stem[256];
    size_t n_full, n_short; /* the stem with and without its quantization */
};

static void names_of(const char *base, struct names *nm)
{
    nm->catalog = NULL;
    for (int i = 0; i < janas_catalog_n; i++)
        if (janas_catalog[i].out && strcmp(janas_catalog[i].out, base) == 0) {
            const struct janas_model_entry *c = &janas_catalog[i];
            nm->catalog = c->extra != JANAS_EXTRA_NONE && c->extra_out
                              ? c->extra_out
                              : "";
            break;
        }
    snprintf(nm->stem, sizeof nm->stem, "%s", base);
    size_t n = strlen(nm->stem);
    if (n > 4 && strcasecmp(nm->stem + n - 4, ".jns") == 0)
        nm->stem[n -= 4] = 0;
    nm->n_full = nm->n_short = n;
    const char *dash = strrchr(nm->stem, '-');
    if (dash && dash > nm->stem &&
        quant_segment(dash + 1, n - (size_t)(dash + 1 - nm->stem)))
        nm->n_short = (size_t)(dash - nm->stem);
}

static int name_ok(const struct names *nm, const char *file)
{
    if (nm->catalog)
        return nm->catalog[0] && strcmp(file, nm->catalog) == 0;
    char name[256];
    snprintf(name, sizeof name, "%s", file);
    size_t n = strlen(name);
    if (n > 4 && strcasecmp(name + n - 4, ".jns") == 0)
        name[n - 4] = 0;
    return stem_mtp(name, nm->stem, nm->n_full) ||
           stem_mtp(name, nm->stem, nm->n_short);
}

/* the last separator of a path: on Windows a backslash too (issue #86:
   ".\model.jns" kept its ".\" in the name the file beside it must start
   with, and a full path's folder was taken for the current one) */
static char *last_sep(char *p)
{
    char *s = strrchr(p, '/');
#ifdef _WIN32
    char *b = strrchr(p, '\\');
    if (b && (!s || b > s))
        s = b;
#endif
    return s;
}

static size_t common_start(const char *a, const char *b)
{
    size_t n = 0;
    while (a[n] && a[n] == b[n])
        n++;
    return n;
}

int32_t janas_llm_find_mtp(const char *model_path, char *out, int32_t cap)
{
    if (!model_path || !out || cap < 2)
        return janas_api_fail(JANAS_LLM_EINVAL, "no path or no room");
    struct janas_jns j;
    char err[256];
    if (janas_jns_open(model_path, &j, err, sizeof(err)) != 0)
        return janas_api_fail(JANAS_LLM_EOPEN, "%s: %s", model_path, err);
    struct model_shape m;
    shape_of(&j, &m);
    /* the model's own block: its file's last layers */
    int inside = janas_llm_main_layers(&j) < j.h.n_layer;
    janas_jns_close(&j);
    /* the largest file worth a look */
    struct stat ms;
    uint64_t most = MTP_MIN_CAP;
    if (stat(model_path, &ms) == 0 && (uint64_t)ms.st_size / 4 > most)
        most = (uint64_t)ms.st_size / 4;

    /* the model's directory and its own name */
    char dir[4096];
    snprintf(dir, sizeof(dir), "%s", model_path);
    char *slash = last_sep(dir);
    const char *base = slash ? model_path + (slash - dir) + 1 : model_path;
    /* the root's separator kept: "/", "C:\" */
    if (slash)
        *(slash == dir || (slash == dir + 2 && dir[1] == ':') ? slash + 1
                                                              : slash) = 0;
    else
        snprintf(dir, sizeof(dir), ".");
    struct names nm;
    names_of(base, &nm);
    DIR *d = opendir(dir);
    if (!d)
        return janas_api_fail(JANAS_LLM_EOPEN, "cannot read %s", dir);
    char best[8192] = "", note[1024] = "";
    size_t best_score = 0;
    int n_notes = 0;
    struct dirent *e;
    while ((e = readdir(d))) {
        size_t n = strlen(e->d_name);
        if (n < 5 || strcmp(e->d_name + n - 4, ".jns") != 0 ||
            strcmp(e->d_name, base) == 0)
            continue;
        char path[8192];
        snprintf(path, sizeof(path), "%s/%s", dir, e->d_name);
        struct stat st;
        if (stat(path, &st) != 0 || !S_ISREG(st.st_mode) ||
            (uint64_t)st.st_size > most)
            continue;
        if (janas_jns_open(path, &j, err, sizeof(err)) != 0)
            continue;
        char why[256] = "";
        int fit = fits(&j, &m, why, sizeof why);
        janas_jns_close(&j);
        int named = name_ok(&nm, e->d_name);
        if (!fit && !named)
            continue; /* another model, or another model's block */
        char line[1024] = "";
        if (inside)
            snprintf(line, sizeof line,
                     "%s, beside the model, not taken: the model has its own "
                     "MTP layer inside (--mtp takes the file in its place)",
                     e->d_name);
        else if (!fit)
            snprintf(line, sizeof line, "%s, beside the model, not taken: %s",
                     e->d_name, why);
        else if (!named && nm.catalog)
            snprintf(line, sizeof line,
                     "%s, beside the model, not taken: the catalog names %s "
                     "for this model (--mtp takes it)",
                     e->d_name, nm.catalog[0] ? nm.catalog : "none");
        else if (!named && nm.n_short < nm.n_full)
            snprintf(line, sizeof line,
                     "%s, beside the model, not taken: it fits the model's "
                     "shape but is not named %s-mtp*.jns or %.*s-mtp*.jns, "
                     "so it may be another model's (--mtp takes it)",
                     e->d_name, nm.stem, (int)nm.n_short, nm.stem);
        else if (!named)
            snprintf(line, sizeof line,
                     "%s, beside the model, not taken: it fits the model's "
                     "shape but is not named %s-mtp*.jns, so it may be "
                     "another model's (--mtp takes it)",
                     e->d_name, nm.stem);
        if (line[0]) {
            if (!n_notes++)
                snprintf(note, sizeof note, "%s", line);
            continue;
        }
        size_t score = common_start(e->d_name, base) + 1;
        if (score > best_score ||
            (score == best_score && strcmp(path, best) < 0)) {
            best_score = score;
            snprintf(best, sizeof(best), "%s", path);
        }
    }
    closedir(d);
    /* a GGUF that keeps the block as its last one (unsloth's Qwen4): that
       block, read from it (jns_gguf.h), where no file beside it is */
    size_t ml = strlen(model_path);
    if (!best[0] && ml > 5 && !strcmp(model_path + ml - 5, ".gguf")) {
        char mp[8192];
        snprintf(mp, sizeof(mp), "%s#mtp", model_path);
        if (janas_jns_open(mp, &j, err, sizeof(err)) == 0) {
            janas_jns_close(&j);
            snprintf(best, sizeof(best), "%s", mp);
        }
    }
    if (!best[0] && n_notes)
        return janas_api_fail(JANAS_LLM_EMODEL, "%s%s", note,
                              n_notes > 1 ? " (and more files)" : "");
    if (!best[0])
        return janas_api_fail(JANAS_LLM_EOPEN, "no MTP file beside %s",
                              model_path);
    if (strlen(best) + 1 > (size_t)cap)
        return janas_api_fail(JANAS_LLM_ESMALL, "path longer than %d", cap);
    memcpy(out, best, strlen(best) + 1);
    return JANAS_LLM_OK;
}
