/* SPDX-License-Identifier: GPL-3.0-or-later
   Copyright (C) 2026 Maurizio Cammalleri */
/*
 * model_pick.c - a model by name, for janas-chat and janas-bench (see
 * model_pick.h).
 */
#define _GNU_SOURCE
#include "common/model_pick.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#include "janas/llm.h"
#include "common/model_scan.h"
#include "common/proc.h"
#include "common/sysinfo.h"

int (*janas_model_menu)(const char *, const struct janas_model_item *, int,
                        int);

static int is_file(const char *path)
{
    struct stat st;
    return stat(path, &st) == 0 && S_ISREG(st.st_mode);
}

static int is_dir(const char *path)
{
    struct stat st;
    return stat(path, &st) == 0 && S_ISDIR(st.st_mode);
}

/* A line from the user, without its newline; NULL at the end of input. */
static char *ask_line(const char *question, char *buf, size_t len)
{
    fputs(question, stderr);
    fflush(stderr);
    if (!fgets(buf, (int)len, stdin))
        return NULL;
    buf[strcspn(buf, "\n")] = 0;
    return buf;
}

int janas_ask_yes(const char *question)
{
    char b[64];
    fprintf(stderr, "%s [y/N] ", question);
    fflush(stderr);
    if (!fgets(b, sizeof(b), stdin))
        return 0;
    return b[0] == 'y' || b[0] == 'Y';
}

static void set_key(struct janas_model_pick *cm, const char *base)
{
    snprintf(cm->key, sizeof(cm->key), "%s", base);
    size_t n = strlen(cm->key);
    if (n > 4 && strcmp(cm->key + n - 4, ".jns") == 0)
        cm->key[n - 4] = 0;
    else if (n > 5 && strcmp(cm->key + n - 5, ".gguf") == 0)
        cm->key[n - 5] = 0;
}

/* The catalog's chat models, numbered from 1, with what is already here. */
static void list(const char *dir)
{
    fprintf(stderr, "The models Janas knows (in %s):\n\n", dir);
    int k = 0;
    for (int i = 0; i < janas_catalog_n; i++) {
        const struct janas_model_entry *m = &janas_catalog[i];
        if (m->not_chat || m->test_only)
            continue;
        char p[4200];
        snprintf(p, sizeof(p), "%s/%s", dir, m->out);
        fprintf(stderr,
                "%2d. %s%s\n    %s; %.1f GB to download, %d GB of "
                "memory or more\n",
                ++k, m->name, is_file(p) ? "  (here)" : "", m->what,
                m->jns_repo ? m->jns_gb : m->gguf_gb, m->ram_gb);
    }
    fputc('\n', stderr);
}

/* The k-th chat model of the list, from 1. */
static const struct janas_model_entry *nth(int k)
{
    for (int i = 0; i < janas_catalog_n; i++)
        if (!janas_catalog[i].not_chat && !janas_catalog[i].test_only &&
            --k == 0)
            return &janas_catalog[i];
    return NULL;
}

static int listed(const struct janas_model_entry *m)
{
    return !m->not_chat && !m->test_only;
}

static double file_gb(const char *path)
{
    struct stat st;
    return stat(path, &st) == 0 ? (double)st.st_size / 1e9 : 0;
}

struct janas_model_item *janas_model_items(const char *dir, int *n, int *n_here)
{
    *n = *n_here = 0;
    struct janas_model_file *f = malloc(JANAS_MODELS_MAX * sizeof *f);
    struct janas_model_item *it =
        calloc((size_t)janas_catalog_n + JANAS_MODELS_MAX, sizeof *it);
    if (!f || !it) {
        free(f);
        free(it);
        return NULL;
    }
    int k = 0;
    for (int i = 0; i < janas_catalog_n; i++) {
        const struct janas_model_entry *m = &janas_catalog[i];
        char p[4400];
        if (!listed(m) || !janas_catalog_here(m, dir, p, sizeof p))
            continue; /* neither its converted file nor its GGUF */
        it[k] = (struct janas_model_item){
            .entry = m, .gb = file_gb(p), .ram_gb = m->ram_gb};
        snprintf(it[k].name, sizeof it[k].name, "%s", m->name);
        snprintf(it[k].path, sizeof it[k].path, "%s", p);
        k++;
    }
    /* the chat models here that no entry of the catalog makes */
    int nf = janas_models_scan(dir, f, JANAS_MODELS_MAX);
    for (int j = 0; j < nf; j++) {
        const char *base = strrchr(f[j].path, '/');
        base = base ? base + 1 : f[j].path;
        int known = 0;
        for (int i = 0; i < janas_catalog_n && !known; i++) {
            const char *g = janas_catalog[i].parts[0], *gs;
            gs = g && (gs = strrchr(g, '/')) ? gs + 1 : g;
            known = strcmp(janas_catalog[i].out, base) == 0 ||
                    (gs && strcmp(gs, base) == 0) ||
                    (janas_catalog[i].extra_out &&
                     strcmp(janas_catalog[i].extra_out, base) == 0);
        }
        if (known)
            continue;
        it[k] = (struct janas_model_item){.gb = (double)f[j].bytes / 1e9};
        snprintf(it[k].name, sizeof it[k].name, "%s", f[j].name);
        snprintf(it[k].path, sizeof it[k].path, "%s", f[j].path);
        k++;
    }
    free(f);
    *n_here = k;
    for (int i = 0; i < janas_catalog_n; i++) {
        const struct janas_model_entry *m = &janas_catalog[i];
        char p[4400];
        if (!listed(m) || janas_catalog_here(m, dir, p, sizeof p))
            continue;
        it[k] = (struct janas_model_item){.entry = m,
                                          .gb = m->jns_repo ? m->jns_gb
                                                            : m->gguf_gb,
                                          .ram_gb = m->ram_gb};
        snprintf(it[k].name, sizeof it[k].name, "%s", m->name);
        k++;
    }
    *n = k;
    if (k == 0) {
        free(it);
        return NULL;
    }
    return it;
}

/* janas-get, beside this program, for the model into dir; 0 if it made it */
static int fetch(const char *prog, const struct janas_model_entry *m,
                 const char *dir, int form)
{
    char self[4096], tool[4200];
    if (janas_exe_path(self, sizeof self) < 0)
        return -1;
    char *slash = strrchr(self, '/');
    if (!slash)
        return -1;
    *slash = 0;
    snprintf(tool, sizeof(tool), "%s/janas-get", self);
    const char *argv[] = {
        tool, m->name, "--dir", dir, form == 2 ? "--gguf" : "--jns", NULL};
    struct janas_proc pr;
    char err[256];
    if (janas_proc_start(&pr, argv, NULL, NULL, -1, -1, -1, 0, err,
                         sizeof err) != 0) {
        fprintf(stderr, "%s: cannot start %s\n", prog, tool);
        return -1;
    }
    int code = -1;
    janas_proc_wait(&pr, -1, &code);
    return code == 0 ? 0 : -1;
}

/*
 * The folder for a first download: the proposed one, or another the user
 * types - and then a word on how the programs will find it again, since
 * only JANAS_MODELS or --models tell them.
 */
static int choose_dir(const char *prog, char *dir, size_t len)
{
    const char *e = getenv("JANAS_MODELS");
    if ((e && *e) || is_dir(dir) || !isatty(STDIN_FILENO))
        return 0;
    char b[4096];
    fprintf(stderr, "The models will go to %s.\n", dir);
    if (!ask_line("Press Enter to accept, or type another folder: ", b,
                  sizeof(b)))
        return -1;
    if (b[0]) {
        snprintf(dir, len, "%s", b);
        fprintf(stderr,
                "Note: %s looks in %s only when told - start it with "
                "--models %s, or set JANAS_MODELS=%s.\n",
                prog, dir, dir, dir);
    }
    return 0;
}

/* A model's file, given or chosen: its folder, and its entry of the
   catalog when it is one's. */
static int take_file(const char *path, struct janas_model_pick *cm)
{
    snprintf(cm->path, sizeof(cm->path), "%s", path);
    snprintf(cm->dir, sizeof(cm->dir), "%s", path);
    char *slash = strrchr(cm->dir, '/');
    const char *base = slash ? slash + 1 : path;
    if (slash)
        *slash = 0;
    else
        snprintf(cm->dir, sizeof(cm->dir), ".");
    cm->entry = NULL;
    for (int i = 0; i < janas_catalog_n; i++)
        if (strcmp(janas_catalog[i].out, base) == 0)
            cm->entry = &janas_catalog[i];
    set_key(cm, cm->entry ? cm->entry->name : base);
    return 0;
}

/* Whether a name is a path: it says where the file is. */
static int has_dir(const char *name)
{
#ifdef _WIN32
    if (strchr(name, '\\'))
        return 1;
#endif
    return strchr(name, '/') != NULL;
}

/* A file of the models' folder by its name, with or without its ending:
   0 and cm filled, or -1. */
static int take_named(const char *name, struct janas_model_pick *cm)
{
    static const char *const ending[] = {"", ".jns", ".gguf"};
    char dir[4096], p[4400];
    if (janas_models_dir(dir, sizeof(dir)) != 0)
        return -1;
    for (size_t i = 0; i < sizeof(ending) / sizeof(ending[0]); i++) {
        int n = snprintf(p, sizeof(p), "%s/%s%s", dir, name, ending[i]);
        if (n > 0 && (size_t)n < sizeof(p) && is_file(p))
            return take_file(p, cm);
    }
    return -1;
}

int janas_model_find(const char *arg, struct janas_model_pick *cm, char *why,
                     size_t len)
{
    memset(cm, 0, sizeof(*cm));
    if (len)
        why[0] = 0;
    if (is_file(arg))
        return take_file(arg, cm);
    if (has_dir(arg)) {
        snprintf(why, len, "there is no file %s", arg);
        return -1;
    }
    if (janas_models_dir(cm->dir, sizeof(cm->dir)) != 0) {
        snprintf(why, len,
                 "no folder for the models (JANAS_MODELS): give %s's path",
                 arg);
        return -1;
    }
    const struct janas_model_entry *m = janas_catalog_find(arg);
    if (!m) {
        if (take_named(arg, cm) == 0)
            return 0;
        snprintf(why, len,
                 "no model called %s: no file of that name here or in %s, "
                 "and no name of the catalog (janas-get lists them)",
                 arg, cm->dir);
        return -1;
    }
    cm->entry = m;
    set_key(cm, m->name);
    if (janas_catalog_here(m, cm->dir, cm->path, sizeof(cm->path)))
        return 0;
    snprintf(why, len, "%s is not in %s yet: janas-get %s", m->name, cm->dir,
             m->name);
    return 1;
}

int janas_model_pick(const char *prog, const char *arg,
                     struct janas_model_pick *cm)
{
    memset(cm, 0, sizeof(*cm));
    if (arg && is_file(arg))
        return take_file(arg, cm);
    /* a file of the models' folder that is no model of the catalog, by its
       name alone (issue #101) */
    if (arg && !has_dir(arg) && !janas_catalog_find(arg) &&
        take_named(arg, cm) == 0)
        return 0;
    memset(cm, 0, sizeof(*cm));
    if (arg &&
        (strchr(arg, '/') || strstr(arg, ".jns") || strstr(arg, ".gguf"))) {
        fprintf(stderr, "%s: there is no file %s\n", prog, arg);
        return -1;
    }
    if (janas_models_dir(cm->dir, sizeof(cm->dir)) != 0) {
        fprintf(stderr,
                "%s: no home directory for the models: give a model's path\n",
                prog);
        return -1;
    }
    const struct janas_model_entry *m = NULL;
    if (arg) {
        m = janas_catalog_find(arg);
        if (!m || m->not_chat) {
            fprintf(stderr,
                    "%s: no model called %s (%s with no model lists them)\n",
                    prog, arg, prog);
            return -1;
        }
    } else {
        if (!isatty(STDIN_FILENO)) {
            fprintf(stderr, "%s: no model given\n", prog);
            return -1;
        }
        if (janas_model_menu && isatty(STDOUT_FILENO)) {
            int n, n_here;
            struct janas_model_item *it =
                janas_model_items(cm->dir, &n, &n_here);
            int k = it ? janas_model_menu(cm->dir, it, n, n_here) : -1;
            if (k >= 0 && !it[k].entry) {
                char p[4400];
                snprintf(p, sizeof p, "%s", it[k].path);
                free(it);
                return take_file(p, cm);
            }
            m = k >= 0 ? it[k].entry : NULL;
            free(it);
            if (!m)
                return -2;
        } else
            list(cm->dir);
        char b[128];
        while (!m) {
            if (!ask_line("Which one (number or name, Enter to leave)? ", b,
                          sizeof(b)) ||
                !b[0])
                return -2;
            int k = atoi(b);
            m = k > 0 ? nth(k) : janas_catalog_find(b);
            if (m && (m->not_chat || m->test_only))
                m = NULL;
            if (!m)
                fprintf(stderr, "not in the list: %s\n", b);
        }
    }
    cm->entry = m;
    set_key(cm, m->name);
    /* its converted file, or its GGUF (janas-get --gguf) */
    if (janas_catalog_here(m, cm->dir, cm->path, sizeof(cm->path)))
        return 0;
    snprintf(cm->path, sizeof(cm->path), "%s/%s", cm->dir, m->out);
    if (!isatty(STDIN_FILENO)) {
        fprintf(stderr, "%s: %s is not here yet: janas-get %s\n", prog, m->name,
                m->name);
        return -1;
    }
    if (choose_dir(prog, cm->dir, sizeof(cm->dir)) != 0)
        return -1;
    if (janas_catalog_here(m, cm->dir, cm->path, sizeof(cm->path)))
        return 0;
    /* the GGUF or the converted file, where the model has a GGUF */
    int form = 1;
    if (janas_catalog_has_gguf(m)) {
        char t[2048], b[64];
        janas_catalog_choice_text(m, t, sizeof(t));
        fprintf(stderr, "%s", t);
        if (!ask_line("Which one? [1] ", b, sizeof(b)))
            return -1;
        form = b[0] == '2' ? 2 : 1;
    }
    char q[512];
    /* converted already, from Hugging Face (janas-get); the catalog's
       GGUF converted here only where that file is missing there */
    if (form == 2)
        snprintf(q, sizeof(q),
                 "%s is not here: download its GGUF (%.1f GB) with its "
                 "prediction file?",
                 m->name, m->gguf_gb);
    else if (m->jns_repo)
        snprintf(q, sizeof(q),
                 "%s is not here: download it (%.1f GB) with its prediction "
                 "file?",
                 m->name, m->jns_gb);
    else
        snprintf(q, sizeof(q),
                 "%s is not here: download it (%.1f GB, and about %.0f GB "
                 "free while it is converted) with its prediction file?",
                 m->name, m->gguf_gb, m->gguf_gb * 2.0 + 0.5);
    if (!janas_ask_yes(q))
        return -1;
    if (fetch(prog, m, cm->dir, form) != 0 ||
        !janas_catalog_here(m, cm->dir, cm->path, sizeof(cm->path))) {
        fprintf(stderr, "%s: %s was not made\n", prog, m->name);
        return -1;
    }
    return 0;
}

const char *janas_model_pick_draft(const struct janas_model_pick *cm, char *buf,
                                   size_t len)
{
    const struct janas_model_entry *d =
        cm->entry && cm->entry->draft ? janas_catalog_find(cm->entry->draft)
                                      : NULL;
    if (!d)
        return NULL;
    snprintf(buf, len, "%s/%s", cm->dir, d->out);
    return is_file(buf) ? buf : NULL;
}

const char *janas_model_pick_mtp(const struct janas_model_pick *cm, char *buf,
                                 size_t len)
{
    size_t pl = strlen(cm->path);
    int gguf = pl > 5 && strcmp(cm->path + pl - 5, ".gguf") == 0;
    if (cm->entry) {
        if (cm->entry->extra == JANAS_EXTRA_NONE || !cm->entry->extra_out)
            return NULL;
        snprintf(buf, len, "%s/%s", cm->dir, cm->entry->extra_out);
        if (is_file(buf))
            return buf;
        if (!gguf)
            return NULL;
        /* a GGUF of the catalog's: the block it keeps as its last one */
    }
    int32_t rc = janas_llm_find_mtp(cm->path, buf, len);
    /* a file beside the model not taken: why, once (the chat looks twice
       when it calibrates) */
    static int said;
    if (rc == JANAS_LLM_EMODEL && !said++)
        fprintf(stderr, "%s\n", janas_llm_last_error());
    return rc == JANAS_LLM_OK ? buf : NULL;
}
