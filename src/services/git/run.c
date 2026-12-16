/* SPDX-License-Identifier: GPL-3.0-or-later
   Copyright (C) 2026 Maurizio Cammalleri */
/*
 * run.c - janas-git runs git (see git.h) as the services run a program
 * (services/common/run.h): no shell, no terminal, so that a password asked
 * (ssh, https) fails at once, and a time limit; with git's own settings
 * for that.
 *
 * A repository's own configuration (.git/config, and what it includes)
 * can name programs git runs: core.fsmonitor at every status, a diff
 * driver's textconv, a filter's clean, a remote's uploadpack... The model
 * names the repository, and one written by code in the cage or unpacked
 * from an archive would have run its programs as the user, out of the
 * cage (review of 15 Dec 2026). Each such setting of the repository's own
 * scope is overridden here for every command (GIT_CONFIG_COUNT, which
 * wins over the files); the user's and the system's settings (git-lfs's
 * filters, a credential helper) stay as they are.
 */
#include <stdio.h>
#include <string.h>
#include <strings.h>

#include "git.h"
#include "services/common/run.h"

/* a key (as git lists it, its section and name in lower case) that names a
   program; its neutral value in *v */
static int runs_program(const char *k, const char **v)
{
    static const struct {
        const char *key, *value;
    } exact[] = {
        {"core.fsmonitor", "false"},    {"core.hookspath", "/dev/null"},
        {"core.sshcommand", ""},        {"core.pager", "cat"},
        {"core.editor", "true"},        {"core.askpass", ""},
        {"core.gitproxy", ""},          {"sequence.editor", "true"},
        {"diff.external", ""},          {"gpg.program", ""},
        {"credential.helper", ""},      {"uploadpack.packobjectshook", ""},
        {"protocol.ext.allow", "never"}};
    for (size_t i = 0; i < sizeof exact / sizeof *exact; i++)
        if (!strcmp(k, exact[i].key)) {
            *v = exact[i].value;
            return 1;
        }
    /* section.<subsection>.name: what the name is, whatever the middle */
    static const struct {
        const char *section, *name;
    } sub[] = {{"diff.", ".command"},      {"diff.", ".textconv"},
               {"filter.", ".clean"},      {"filter.", ".smudge"},
               {"filter.", ".process"},    {"merge.", ".driver"},
               {"gpg.", ".program"},       {"credential.", ".helper"},
               {"remote.", ".uploadpack"}, {"remote.", ".receivepack"},
               {"difftool.", ".cmd"},      {"mergetool.", ".cmd"}};
    size_t n = strlen(k);
    for (size_t i = 0; i < sizeof sub / sizeof *sub; i++) {
        size_t a = strlen(sub[i].section), b = strlen(sub[i].name);
        if (n > a + b && !strncmp(k, sub[i].section, a) &&
            !strcasecmp(k + n - b, sub[i].name)) {
            *v = "";
            return 1;
        }
    }
    return 0;
}

#define MAX_OVER 64

int gt_run(const char *dir, const char *const *argv, int timeout_ms,
           struct janas_buf *out, struct janas_buf *err, char *why,
           size_t why_len)
{
    /* the repository's own settings that name a program: listed (git
       config runs none), then overridden */
    static const char *const list[] = {
        "git",    "config", "--show-scope", "--includes", "--name-only",
        "--list", NULL};
    static const char *const base[] = {"LC_ALL=C", NULL};
    struct janas_buf keys = {0}, kerr = {0};
    char kw[160];
    janas_run(dir, list, base, 10000, &keys, &kerr, kw, sizeof kw);
    janas_buf_free(&kerr);
    char over[2 * MAX_OVER][400];
    const char *env[2 * MAX_OVER + 8];
    size_t ne = 0, no = 0;
    env[ne++] = "GIT_TERMINAL_PROMPT=0";
    env[ne++] = "GIT_EDITOR=true";
    env[ne++] = "GIT_OPTIONAL_LOCKS=0"; /* status takes no lock */
    env[ne++] = "LC_ALL=C";             /* git's words, in English */
    for (char *line = keys.p; line && *line && no < MAX_OVER;) {
        char *end = strchr(line, '\n');
        if (end)
            *end = 0;
        char *tab = strchr(line, '\t');
        const char *v;
        if (tab &&
            (!strncmp(line, "local\t", 6) || !strncmp(line, "worktree\t", 9)) &&
            strlen(tab + 1) < 300 && runs_program(tab + 1, &v)) {
            snprintf(over[2 * no], sizeof over[0], "GIT_CONFIG_KEY_%zu=%s", no,
                     tab + 1);
            snprintf(over[2 * no + 1], sizeof over[0],
                     "GIT_CONFIG_VALUE_%zu=%s", no, v);
            env[ne++] = over[2 * no];
            env[ne++] = over[2 * no + 1];
            no++;
        }
        line = end ? end + 1 : NULL;
    }
    janas_buf_free(&keys);
    char count[48];
    snprintf(count, sizeof count, "GIT_CONFIG_COUNT=%zu", no);
    env[ne++] = count;
    env[ne] = NULL;
    const char *av[64];
    size_t n = 0;
    av[n++] = "git";
    for (size_t i = 0; argv[i] && n < 63; i++)
        av[n++] = argv[i];
    av[n] = NULL;
    return janas_run(dir, av, env, timeout_ms, out, err, why, why_len);
}
