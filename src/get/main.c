/* SPDX-License-Identifier: GPL-3.0-or-later
   Copyright (C) 2026 Maurizio Cammalleri */
/*
 * janas-get - a model ready for Janas in one command: its .jns file, and
 * its prediction file, downloaded already converted from Hugging Face
 * (prabanta-dev/<model>-JNS), every file compared with the fingerprints
 * of MODELS.md. With --from-gguf, or where the converted file is not on
 * Hugging Face, the GGUF the catalog names is downloaded and converted
 * here instead, to the same fingerprints.
 *
 *   janas-get list
 *   janas-get <model> [--dir DIR] [--no-mtp] [--from-gguf [--keep]]
 *   janas-get hf:<owner>/<repo>/<file.jns|file.gguf> [--dir DIR] [--keep]
 *
 * The models go where janas-chat looks for them (janas_models_dir: the
 * environment's JANAS_MODELS, or ~/.local/share/janas/models), unless
 * --dir says otherwise. A model with a draft in the catalog brings it.
 *
 * A download stopped halfway resumes where it stopped; a file already
 * there is checked, not fetched again. A GGUF goes once converted, unless
 * --keep.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/statvfs.h>

#include "common/catalog.h"
#include "common/env_names.h"
#include "common/sysinfo.h"
#include "steps.h"

static void usage(void)
{
    fprintf(stderr,
            "usage: janas-get list\n"
            "       janas-get <model> [--dir DIR] [--no-mtp] [--from-gguf "
            "[--keep]]\n"
            "       janas-get hf:<owner>/<repo>/<file.jns|file.gguf> "
            "[--dir DIR] [--keep]\n"
            "  --dir DIR    where the models go (default: JANAS_MODELS, or\n"
            "               ~/.local/share/janas/models)\n"
            "  --no-mtp     without the model's prediction file or draft\n"
            "  --from-gguf  download the original GGUF and convert it here\n"
            "               (by default the file comes converted, from\n"
            "               Hugging Face's prabanta-dev)\n"
            "  --keep       keep the downloaded GGUF once converted\n");
}

static void list(void)
{
    printf("%-22s %8s %7s  %s\n", "model", "download", "memory", "");
    for (int i = 0; i < janas_catalog_n; i++) {
        const struct janas_model_entry *m = &janas_catalog[i];
        printf("%-22s %6.1f GB %4d GB  %s\n", m->name,
               m->jns_repo ? m->jns_gb : m->gguf_gb, m->ram_gb, m->what);
    }
    printf("\nDownloaded converted from Hugging Face (prabanta-dev); "
           "--from-gguf converts here.\nFingerprints and licences: "
           "MODELS.md. Any other file: janas-get "
           "hf:<owner>/<repo>/<file.jns|file.gguf>\n");
}

static int exists(const char *path)
{
    struct stat st;
    return stat(path, &st) == 0;
}

/* a converter's output compared with MODELS.md; 0 when it matches */
static int check(const char *file, const char *want, const char *who)
{
    int r = get_same(file, want);
    if (r == 1) {
        printf("   %s: fingerprint as in MODELS.md\n", who);
        return 0;
    }
    fprintf(stderr,
            "janas-get: %s wrote %s, and its SHA-256 is not the one of "
            "MODELS.md: please report it (an issue on GitHub)\n",
            who, file);
    return -1;
}

/* gguf2jns from the first part into out, in panels where the catalog
   says (PTQ1_P) */
static int convert(const char *first, const char *out, int panels)
{
    char *plain[] = {"gguf2jns", (char *)first, (char *)out, NULL};
    char *pan[] = {"gguf2jns", "--panels", (char *)first, (char *)out, NULL};
    char **argv = panels ? pan : plain;
    printf("== converting (gguf2jns)\n");
    fflush(stdout);
    return get_run("gguf2jns", argv) == 0 ? 0 : -1;
}

/* The catalog's GGUF downloaded and converted here, its prediction file
   made beside it: the way before the converted files were on Hugging
   Face, and the one --from-gguf takes */
static int from_gguf(const struct janas_model_entry *m, const char *dir,
                     int keep, int no_mtp)
{
    char out[4096], first[4096], flat[4200];
    if (!m->parts[0]) { /* converted from safetensors: its JNS alone */
        fprintf(stderr,
                "janas-get: %s is published converted only (%s); it could "
                "not be downloaded\n",
                m->name, m->jns_repo ? m->jns_repo : "nowhere");
        return 1;
    }
    snprintf(out, sizeof(out), "%s/%s", dir, m->out);
    get_local(first, sizeof(first), dir, m->parts[0]);
    int have = exists(out) &&
               get_same(out, m->jns_sha ? m->jns_sha : m->flat_sha) == 1;
    if (have) {
        printf("%s: already here, fingerprint checked\n", out);
    } else {
        /* room: two copies at the most - the GGUF and what gguf2jns
           writes, then (the GGUF gone) that and what jns_planes writes */
        struct statvfs vf;
        double need = m->gguf_gb * 2.0 * 1e9;
        if (statvfs(dir, &vf) == 0 &&
            (double)vf.f_bavail * (double)vf.f_frsize < need) {
            fprintf(stderr,
                    "janas-get: %s needs about %.0f GB free in %s while it "
                    "works; there are %.0f\n",
                    m->name, need / 1e9, dir,
                    (double)vf.f_bavail * (double)vf.f_frsize / 1e9);
            return 1;
        }
        printf("== %s: downloading\n", m->name);
        for (int p = 0; p < JANAS_CATALOG_PARTS && m->parts[p]; p++)
            if (get_fetch(m->repo, m->parts[p], dir, m->part_sha[p], 0) != 0)
                return 1;
        snprintf(flat, sizeof(flat), "%s.flat", out);
        const char *conv = m->jns_sha ? flat : out;
        if (convert(first, conv, m->panels) != 0 ||
            check(conv, m->flat_sha, "gguf2jns") != 0)
            return 1;
        if (!keep)
            for (int p = 0; p < JANAS_CATALOG_PARTS && m->parts[p]; p++) {
                char part[4096];
                get_local(part, sizeof(part), dir, m->parts[p]);
                remove(part);
            }
        if (m->jns_sha) {
            char *argv[] = {"jns_planes", flat, out, NULL};
            printf("== cutting the experts into bit planes (jns_planes)\n");
            fflush(stdout);
            if (get_run("jns_planes", argv) != 0 ||
                check(out, m->jns_sha, "jns_planes") != 0)
                return 1;
            remove(flat);
        }
    }
    if (m->extra != JANAS_EXTRA_NONE && !no_mtp) {
        char xout[4096];
        snprintf(xout, sizeof(xout), "%s/%s", dir, m->extra_out);
        if (exists(xout) && get_same(xout, m->extra_sha) == 1) {
            printf("%s: already here, fingerprint checked\n", xout);
        } else if (m->extra == JANAS_EXTRA_BLOCK) {
            char src[4096];
            printf("== its MTP block, from %s (hf2jns_mtp)\n",
                   m->extra_repo ? m->extra_repo : m->repo);
            if (get_fetch(m->extra_repo ? m->extra_repo : m->repo, m->extra_src,
                          dir, m->extra_src_sha, 0) != 0)
                return 1;
            get_local(src, sizeof(src), dir, m->extra_src);
            char *argv[] = {"hf2jns_mtp", out, src, xout, NULL};
            fflush(stdout);
            if (get_run("hf2jns_mtp", argv) != 0 ||
                check(xout, m->extra_sha, "hf2jns_mtp") != 0)
                return 1;
            if (!keep)
                remove(src);
        } else if (m->extra == JANAS_EXTRA_GGUF) {
            char src[4096];
            printf("== its assistant\n");
            if (get_fetch(m->repo, m->extra_src, dir, m->extra_src_sha, 0) != 0)
                return 1;
            get_local(src, sizeof(src), dir, m->extra_src);
            if (convert(src, xout, 0) != 0 ||
                check(xout, m->extra_sha, "gguf2jns (assistant)") != 0)
                return 1;
            if (!keep)
                remove(src);
        } else {
            char *argv[] = {"hf2jns_mtp", out, (char *)m->extra_src, xout,
                            NULL};
            printf("== its MTP block, from %s (hf2jns_mtp)\n", m->extra_src);
            fflush(stdout);
            if (get_run("hf2jns_mtp", argv) != 0 ||
                check(xout, m->extra_sha, "hf2jns_mtp") != 0)
                return 1;
        }
    }
    return 0;
}

/* Room for bytes in dir: 0, or -1 having said so. */
static int room(const struct janas_model_entry *m, const char *dir, double need)
{
    struct statvfs vf;
    if (statvfs(dir, &vf) == 0 &&
        (double)vf.f_bavail * (double)vf.f_frsize < need) {
        fprintf(stderr,
                "janas-get: %s needs about %.0f GB free in %s; there are "
                "%.0f\n",
                m->name, need / 1e9, dir,
                (double)vf.f_bavail * (double)vf.f_frsize / 1e9);
        return -1;
    }
    return 0;
}

/* A file of the model already here and the one MODELS.md names. */
static int have(const char *dir, const char *file, const char *sha)
{
    char path[4096];
    snprintf(path, sizeof(path), "%s/%s", dir, file);
    if (!exists(path) || get_same(path, sha) != 1)
        return 0;
    printf("%s: already here, fingerprint checked\n", path);
    return 1;
}

/* The model as the catalog lists it: converted, from Hugging Face; where
   it is not there (nothing downloaded yet), by the GGUF. 0, or 1. */
static int from_catalog(const struct janas_model_entry *m, const char *dir,
                        int keep, int no_mtp, int gguf)
{
    if (m->ram_gb &&
        janas_mem_total() < (uint64_t)m->ram_gb * (1ull << 30) * 85 / 100)
        printf("note: %s is meant for machines with %d GB of memory or "
               "more; this one has %.1f GB\n",
               m->name, m->ram_gb, (double)janas_mem_total() / (1ull << 30));
    if (gguf || !m->jns_repo)
        return from_gguf(m, dir, keep, no_mtp);
    const char *sha = m->jns_sha ? m->jns_sha : m->flat_sha;
    int extra = m->extra != JANAS_EXTRA_NONE && !no_mtp;
    if (!have(dir, m->out, sha)) {
        if (room(m, dir, m->jns_gb * 1.05e9) != 0)
            return 1;
        printf("== %s: downloading, converted (%s)\n", m->name, m->jns_repo);
        int r = get_fetch(m->jns_repo, m->out, dir, sha, 1);
        if (r == -2) {
            printf("   not on Hugging Face yet (or unreachable): from the "
                   "GGUF instead\n");
            return from_gguf(m, dir, keep, no_mtp);
        }
        if (r != 0)
            return 1;
    }
    if (extra && !have(dir, m->extra_out, m->extra_sha)) {
        printf("== its %s\n",
               m->extra == JANAS_EXTRA_GGUF ? "assistant" : "MTP block");
        int r = get_fetch(m->jns_repo, m->extra_out, dir, m->extra_sha, 1);
        if (r == -2) {
            printf("   not on Hugging Face yet (or unreachable): made "
                   "here\n");
            return from_gguf(m, dir, keep, no_mtp);
        }
        if (r != 0)
            return 1;
    }
    return 0;
}

/* hf:<owner>/<repo>/<path>: any .jns, or any GGUF converted in one step,
   checked against the SHA-256 Hugging Face lists */
static int from_hf(const char *spec, const char *dir, int keep)
{
    char repo[512];
    const char *s = spec + 3, *a = strchr(s, '/'),
               *b = a ? strchr(a + 1, '/') : NULL;
    size_t n = b ? (size_t)(b - s) : 0;
    if (!b || n >= sizeof(repo) || !b[1]) {
        usage();
        return 2;
    }
    memcpy(repo, s, n);
    repo[n] = 0;
    const char *path = b + 1;
    char local[4096], out[4200];
    get_local(local, sizeof(local), dir, path);
    /* a file of that name there already is someone's model: never taken
       for a part of this one, nor written over */
    struct stat st;
    if (stat(local, &st) == 0) {
        fprintf(stderr,
                "janas-get: %s is there already: remove it, or download into "
                "another folder (--dir)\n",
                local);
        return 1;
    }
    /* a part left by a download of another repository: not this one's */
    char part[4200], from[4300], was[600] = "";
    snprintf(part, sizeof part, "%s.part", local);
    snprintf(from, sizeof from, "%s.part.from", local);
    FILE *ff = fopen(from, "r");
    if (ff) {
        if (!fgets(was, sizeof was, ff))
            was[0] = 0;
        fclose(ff);
        was[strcspn(was, "\n")] = 0;
    }
    if (strcmp(was, repo) != 0)
        remove(part);
    ff = fopen(from, "w");
    if (ff) {
        fprintf(ff, "%s\n", repo);
        fclose(ff);
    }
    size_t pl = strlen(path);
    if (pl > 4 && strcmp(path + pl - 4, ".jns") == 0) {
        printf("== %s: downloading (not in the catalog: checked against the "
               "SHA-256 Hugging Face lists)\n",
               path);
        if (get_fetch(repo, path, dir, NULL, 0) != 0)
            return 1;
        remove(from);
        printf("\nReady: %s (no fingerprint to compare: not in MODELS.md)\n"
               "Chat with it: janas-chat %s\n",
               local, local);
        return 0;
    }
    snprintf(out, sizeof(out), "%s", local);
    char *dot = strrchr(out, '.');
    if (dot && strcmp(dot, ".gguf") == 0)
        *dot = 0;
    for (char *c = strrchr(out, '/') ? strrchr(out, '/') + 1 : out; *c; c++)
        if (*c >= 'A' && *c <= 'Z')
            *c = (char)(*c - 'A' + 'a');
    strcat(out, ".jns");
    if (stat(out, &st) == 0) {
        fprintf(stderr,
                "janas-get: %s is there already: remove it, or download into "
                "another folder (--dir)\n",
                out);
        return 1;
    }
    printf("== %s: downloading (not in the catalog: checked against the "
           "SHA-256 Hugging Face lists)\n",
           path);
    if (get_fetch(repo, path, dir, NULL, 0) != 0)
        return 1;
    remove(from);
    /* PTQ1_0 in panels (PTQ1_P): the same bits, faster on the CPU */
    if (convert(local, out, 1) != 0)
        return 1;
    if (!keep)
        remove(local);
    printf("\nReady: %s (no fingerprint to compare: not in MODELS.md)\n"
           "Chat with it: janas-chat %s\n",
           out, out);
    return 0;
}

int main(int argc, char **argv)
{
    janas_env_check("janas-get");
    /* a line at a time through a pipe too: Brebus follows the steps */
    setvbuf(stdout, NULL, _IOLBF, 0);
    if (argc < 2) {
        usage();
        return 2;
    }
    static char home_dir[4096];
    const char *dir = NULL;
    int keep = 0, no_mtp = 0, gguf = 0;
    for (int i = 2; i < argc; i++) {
        if (strcmp(argv[i], "--dir") == 0 && i + 1 < argc)
            dir = argv[++i];
        else if (strcmp(argv[i], "--keep") == 0)
            keep = 1;
        else if (strcmp(argv[i], "--no-mtp") == 0)
            no_mtp = 1;
        else if (strcmp(argv[i], "--from-gguf") == 0)
            gguf = 1;
        else {
            usage();
            return 2;
        }
    }
    if (strcmp(argv[1], "list") == 0) {
        list();
        return 0;
    }
    if (strcmp(argv[1], "-h") == 0 || strcmp(argv[1], "--help") == 0) {
        usage();
        return 0;
    }
    if (!dir) {
        if (janas_models_dir(home_dir, sizeof(home_dir)) != 0) {
            fprintf(stderr, "janas-get: no home directory: use --dir\n");
            return 2;
        }
        dir = home_dir;
    }
    if (janas_mkdirs(dir) != 0) {
        fprintf(stderr, "janas-get: cannot make %s\n", dir);
        return 1;
    }
    if (strncmp(argv[1], "hf:", 3) == 0)
        return from_hf(argv[1], dir, keep);
    const struct janas_model_entry *m = janas_catalog_find(argv[1]);
    if (!m) {
        fprintf(stderr, "janas-get: no model called %s (janas-get list)\n",
                argv[1]);
        return 2;
    }
    int r = from_catalog(m, dir, keep, no_mtp, gguf);
    const struct janas_model_entry *d =
        m->draft && !no_mtp ? janas_catalog_find(m->draft) : NULL;
    if (r == 0 && d) {
        printf("== its draft, %s\n", d->name);
        r = from_catalog(d, dir, keep, 1, gguf);
    }
    if (r == 0)
        printf("\nReady: %s/%s\nChat with it: janas-chat %s\n", dir, m->out,
               m->name);
    return r;
}
