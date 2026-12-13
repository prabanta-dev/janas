/* SPDX-License-Identifier: GPL-3.0-or-later
   Copyright (C) 2026 Maurizio Cammalleri */
/*
 * test_get_update.c - janas-get --check and --update without the network:
 * a folder with none of the catalog's models, one with a file under a
 * model's name that is not its file (an older conversion, say), a model
 * named that is not there, a name the catalog does not know. The download
 * itself is not tried here. POSIX only (Windows's janas-get is tried by
 * hand).
 */
#ifdef _WIN32
#include <stdio.h>
int main(void)
{
    printf("test_get_update: skipped, written for POSIX\n");
    return 0;
}
#else
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#include "common/catalog.h"
#include "common/proc.h"
#include "common/sysinfo.h"

static int failures;

#define CHECK(c, ...)                                                          \
    do {                                                                       \
        if (!(c)) {                                                            \
            printf("FAIL %s:%d: ", __FILE__, __LINE__);                        \
            printf(__VA_ARGS__);                                               \
            printf("\n");                                                      \
            failures++;                                                        \
        }                                                                      \
    } while (0)

static char get[4200], dir[4200], outf[4300];

/* janas-get with args (NULL-terminated, after its name) on dir: its exit
   status, its output (both streams) in out */
static int run(const char *const args[], char *out, size_t len)
{
    const char *argv[8] = {get};
    int n = 1;
    for (; args[n - 1] && n < 7; n++)
        argv[n] = args[n - 1];
    argv[n] = NULL;
    int fd = open(outf, O_WRONLY | O_CREAT | O_TRUNC, 0644);
    struct janas_proc p;
    char err[256];
    out[0] = 0;
    if (fd < 0 || janas_proc_start(&p, argv, NULL, NULL, -1, fd, fd, 0, err,
                                   sizeof err) != 0) {
        if (fd >= 0)
            close(fd);
        snprintf(out, len, "did not start");
        return -1;
    }
    close(fd);
    int code = -1;
    if (janas_proc_wait(&p, 60000, &code) != 1)
        code = -1;
    FILE *f = fopen(outf, "rb");
    if (f) {
        size_t r = fread(out, 1, len - 1, f);
        out[r] = 0;
        fclose(f);
    }
    return code;
}

int main(void)
{
    char exe[4096];
    if (janas_exe_path(exe, sizeof exe) <= 0) {
        printf("test_get_update: where am I?\n");
        return 1;
    }
    /* test_get_update-asan beside janas-get-asan */
    char *slash = strrchr(exe, '/'), *dash = strchr(slash, '-');
    char suffix[16] = "";
    if (dash)
        snprintf(suffix, sizeof suffix, "%s", dash);
    *slash = 0;
    snprintf(get, sizeof get, "%s/janas-get%s", exe, suffix);
    if (access(get, F_OK) != 0) {
        printf("test_get_update: %s is not there\n", get);
        return 1;
    }
    const char *home = getenv("HOME");
    snprintf(dir, sizeof dir, "%s/tmp/janas-test-get-%d", home ? home : ".",
             (int)getpid());
    snprintf(outf, sizeof outf, "%s.out", dir);
    if (janas_mkdirs(dir) != 0) {
        printf("test_get_update: cannot make %s\n", dir);
        return 1;
    }
    static char out[65536];

    /* nothing of the catalog's: all up to date, nothing to do */
    int rc =
        run((const char *[]){"--check", "--dir", dir, NULL}, out, sizeof out);
    CHECK(rc == 0 && strstr(out, "none of the catalog's models"),
          "check, empty: %d %s", rc, out);
    rc = run((const char *[]){"--update", "--dir", dir, NULL}, out, sizeof out);
    CHECK(rc == 0 && strstr(out, "none of the catalog's models"),
          "update, empty: %d %s", rc, out);

    /* a file under the first model's name that is not its file */
    const struct janas_model_entry *m = &janas_catalog[0];
    char path[4400];
    snprintf(path, sizeof path, "%s/%s", dir, m->out);
    FILE *f = fopen(path, "wb");
    CHECK(f && fputs("not a model\n", f) >= 0, "cannot write %s", path);
    if (f)
        fclose(f);
    rc = run((const char *[]){"check", "--dir", dir, NULL}, out, sizeof out);
    CHECK(rc == 1 && strstr(out, m->name) &&
              strstr(out, "not this release's") && strstr(out, "1 of 1"),
          "check, an old file: %d %s", rc, out);

    /* a model named that is not there; a name the catalog does not know */
    const struct janas_model_entry *o =
        janas_catalog_n > 1 ? &janas_catalog[1] : NULL;
    if (o && strcmp(o->out, m->out) != 0) {
        rc = run((const char *[]){"--update", o->name, "--dir", dir, NULL}, out,
                 sizeof out);
        CHECK(rc == 0 && strstr(out, "not in"), "update, not there: %d %s", rc,
              out);
    }
    rc = run((const char *[]){"--update", "no-such-model", "--dir", dir, NULL},
             out, sizeof out);
    CHECK(rc == 2 && strstr(out, "no model called"), "update, unknown: %d %s",
          rc, out);
    /* the old file untouched by all of it */
    struct stat st;
    CHECK(stat(path, &st) == 0 && st.st_size == 12, "%s changed", path);

    remove(path);
    remove(outf);
    rmdir(dir);
    if (failures) {
        printf("test_get_update: %d failures\n", failures);
        return 1;
    }
    printf("test_get_update: ok\n");
    return 0;
}
#endif
