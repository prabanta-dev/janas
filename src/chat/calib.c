/* SPDX-License-Identifier: GPL-3.0-or-later
   Copyright (C) 2026 Maurizio Cammalleri */
/*
 * calib.c - janas-chat's side of the calibration (see calib.h).
 */
#include "calib.h"

#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "common/catalog.h"
#include "llm/jns.h"
#include "llm/model.h"

static int calib_path(char *buf, size_t len, const char *key)
{
    const char *x = getenv("XDG_CACHE_HOME"), *h = getenv("HOME");
    char dir[2048];
    if (x && *x)
        snprintf(dir, sizeof dir, "%s/janas", x);
    else if (h && *h)
        snprintf(dir, sizeof dir, "%s/.cache/janas", h);
    else
        return -1;
    janas_mkdirs(dir);
    int n = snprintf(buf, len, "%s/calib-%s.txt", dir, key);
    return n > 0 && (size_t)n < len ? 0 : -1;
}

int chat_calib_choice(const char *key)
{
    char p[2300], w[32] = "";
    if (calib_path(p, sizeof p, key) != 0)
        return CALIB_NONE;
    FILE *f = fopen(p, "r");
    if (!f)
        return CALIB_NONE;
    if (fscanf(f, "%31s", w) != 1)
        w[0] = 0;
    fclose(f);
    return !strcmp(w, "automatic") ? CALIB_AUTO
           : !strcmp(w, "manual")  ? CALIB_MANUAL
                                   : CALIB_NONE;
}

void chat_calib_set(const char *key, int choice)
{
    char p[2300];
    if (calib_path(p, sizeof p, key) != 0)
        return;
    FILE *f = fopen(p, "w");
    if (!f)
        return;
    fprintf(f,
            "%s\n# janas-chat: how this model's configuration is chosen on "
            "this machine (automatic: calibrated; manual: the user's "
            "--prompt-on, --drafts-on, --reply-on, --mode). Delete the file "
            "to be asked again; janas-chat --tune calibrates again.\n",
            choice == CALIB_AUTO ? "automatic" : "manual");
    fclose(f);
}

/* the same guess as janas_llm_calibrate_long, before the model opens:
   from its file's header */
static int long_guess(const char *path)
{
    struct janas_jns_header h;
    FILE *f = fopen(path, "rb");
    int ok = f && fread(&h, sizeof h, 1, f) == 1 &&
             !memcmp(h.magic, JANAS_JNS_MAGIC, sizeof h.magic);
    if (f)
        fclose(f);
    return ok && janas_llm_jns_calibrate_long(&h);
}

int chat_calib_ask(const char *path)
{
    fprintf(stderr,
            "\nThis model has not been calibrated on this machine yet.\n"
            "Calibrating measures how it runs fastest here: which of the "
            "processor, the GPU and the NPU does each part of the work, "
            "with how many threads, and how drafts are made. It runs once, "
            "for %s, and the choices are saved and used from then on.\n\n"
            "  1  automatic: calibrate now (recommended)\n"
            "  2  manual: I will choose the devices myself (--prompt-on, "
            "--drafts-on, --reply-on, --mode)\n"
            "  3  not now: ask again next time\n\n"
            "Choice [1]: ",
            long_guess(path) ? "some tens of minutes on a model this large"
                             : "a few minutes");
    fflush(stderr);
    char b[64];
    if (!fgets(b, sizeof b, stdin))
        return CALIB_NONE;
    char c = b[strspn(b, " \t")];
    if (c == '2') {
        fprintf(stderr,
                "Manual: janas-chat --help lists --prompt-on, --drafts-on "
                "and --reply-on (cpu, gpu, npu, or a list to choose among) "
                "and --mode (eco: without the GPU); /save-config keeps them "
                "for this model. Without them the engine makes its choices "
                "while you chat. janas-chat --tune calibrates whenever you "
                "want.\n\n");
        return CALIB_MANUAL;
    }
    if (c == '3')
        return CALIB_NONE;
    return CALIB_AUTO;
}

/* ---- the calibration on the terminal ---- */

static volatile sig_atomic_t stop_asked;
static void on_int(int sig)
{
    (void)sig;
    stop_asked = 1;
}

struct show {
    int tty;
    int last_tenth;
};

static const char *const KINDS[4] = {"replies", "drafts", "prompts",
                                     "short turns"};

static int32_t progress(void *user, const struct janas_llm_calibration *w)
{
    struct show *s = user;
    int sec = (int)w->seconds;
    if (w->stage == JANAS_LLM_CAL_LOADING) {
        if (s->tty)
            fprintf(stderr,
                    "\rcalibrating: loading the model into memory "
                    "first... %d:%02d   ",
                    sec / 60, sec % 60);
        return stop_asked;
    }
    if (w->stage == JANAS_LLM_CAL_DONE)
        return 0;
    int pct = (int)(w->fraction * 100); /* 100 only when done */
    if (pct > 99)
        pct = 99;
    if (s->tty) {
        char bar[21];
        int k = pct / 5;
        for (int i = 0; i < 20; i++)
            bar[i] = i < k ? '#' : '.';
        bar[20] = 0;
        char what[80] = "";
        if (w->kind >= 0 && w->kind < 4 && w->threads)
            snprintf(what, sizeof what, "%s: %s, %d threads", KINDS[w->kind],
                     w->devices, w->threads);
        /* what is left, from how fast it has gone so far: once a tenth is
           done, rounded up to a minute */
        char left[32] = "";
        if (w->fraction >= 0.1 && w->seconds >= 20) {
            int l =
                (int)(w->seconds * (1 - w->fraction) / w->fraction / 60) + 1;
            snprintf(left, sizeof left, "  ~%d min left", l);
        }
        fprintf(stderr, "\r[%s] %3d%%  %d:%02d%s  %-44.44s", bar, pct, sec / 60,
                sec % 60, left, what);
    } else if (pct / 10 > s->last_tenth) {
        s->last_tenth = pct / 10;
        fprintf(stderr, "calibrating: %d%%, %d:%02d\n", pct, sec / 60,
                sec % 60);
    }
    return stop_asked;
}

/* the calibration with its progress; 1 when it reached its end */
static int calibrate(janas_llm *llm)
{
    struct show s = {.tty = isatty(STDERR_FILENO), .last_tenth = 0};
    fprintf(stderr,
            "calibrating %s on this machine, once (Ctrl-C stops it; the next "
            "start goes on from there):\n",
            janas_llm_calibrate_long(llm) ? "for some tens of minutes"
                                          : "for a few minutes");
    stop_asked = 0;
    void (*was)(int) = signal(SIGINT, on_int);
    int32_t rc = janas_llm_calibrate(llm, progress, &s);
    signal(SIGINT, was);
    if (s.tty)
        fputc('\n', stderr);
    if (rc != JANAS_LLM_OK) {
        fprintf(stderr, "calibration: %s\n", janas_llm_last_error());
        return 0;
    }
    if (janas_llm_tuned(llm) < 2) {
        fprintf(stderr, "calibration stopped: the next start goes on from "
                        "where it is\n");
        return 0;
    }
    char t[512];
    int32_t n;
    if (janas_llm_tuning(llm, t, sizeof t, &n) == JANAS_LLM_OK)
        fprintf(stderr, "calibrated: %s\n", t);
    return 1;
}

static int ask_yes_default(const char *q)
{
    char b[64];
    fprintf(stderr, "%s [Y/n] ", q);
    fflush(stderr);
    if (!fgets(b, sizeof b, stdin))
        return 0;
    char c = b[strspn(b, " \t")];
    return c != 'n' && c != 'N';
}

void chat_calib_engine(janas_llm *llm, int choice, int tune, int interactive)
{
    if (tune < 0)
        return;
    char hw[1600];
    int32_t n;
    int hc = janas_llm_hardware_check(llm, hw, sizeof hw, &n),
        tuned = janas_llm_tuned(llm);
    if (tune == 1) {
        janas_llm_retune(llm);
        if (calibrate(llm))
            janas_llm_hardware_accept(llm);
        return;
    }
    if (tuned == 2 && hc == 1) {
        /* the choices were made on other hardware */
        fprintf(stderr, "\nThe hardware changed since the calibration:\n%s",
                hw);
        if (interactive &&
            ask_yes_default("The saved choices may no longer be the best. "
                            "Calibrate again now?")) {
            janas_llm_retune(llm);
            if (calibrate(llm))
                janas_llm_hardware_accept(llm);
        } else {
            if (!interactive)
                fprintf(stderr, "janas-chat --tune calibrates again\n");
            janas_llm_hardware_accept(llm); /* asked once */
        }
        return;
    }
    if (tuned < 2 && choice == CALIB_AUTO) {
        if (calibrate(llm))
            janas_llm_hardware_accept(llm);
        return;
    }
    if (tuned == 2 && hc == 2)
        janas_llm_hardware_accept(llm); /* the first record */
}
