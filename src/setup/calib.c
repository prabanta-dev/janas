/* SPDX-License-Identifier: GPL-3.0-or-later
   Copyright (C) 2026 Maurizio Cammalleri */
/*
 * calib.c - the question of calib.h. A server started with --calibrate
 * measures, before its first request, which of the processor, the graphics
 * card and the NPU runs each part of the model fastest here, once: the
 * choices are kept, and later starts use them (janas_llm_calibrate).
 */
#include "calib.h"

#include <stdio.h>
#include <string.h>

#include "llm/jns.h"
#include "llm/model.h"

/* the same guess as janas_llm_calibrate_long, from the file's header */
static int long_guess(const char *path)
{
    if (!path || !path[0])
        return 0;
    struct janas_jns_header h;
    FILE *f = fopen(path, "rb");
    int ok = f && fread(&h, sizeof h, 1, f) == 1 &&
             !memcmp(h.magic, JANAS_JNS_MAGIC, sizeof h.magic);
    if (f)
        fclose(f);
    return ok && janas_llm_jns_calibrate_long(&h);
}

int setup_calib_ask(const char *code, const char *complete)
{
    int lng = long_guess(code) || long_guess(complete);
    printf("\nCalibrate the model%s on this computer? When a server first "
           "starts, Janas measures which of the processor, the graphics "
           "card and the NPU runs each part of the work fastest, and with "
           "how many threads. It takes %s, once for each model; the choices "
           "are saved and used from then on, and the editor waits for it. "
           "Recommended: without it the model runs as Janas guesses.\n",
           complete && complete[0] && strcmp(code, complete) ? "s" : "",
           lng ? "some tens of minutes" : "a few minutes");
    printf("Calibrate? [Y/n] ");
    fflush(stdout);
    char a[16];
    if (!fgets(a, sizeof a, stdin))
        return 1; /* no answer: the recommended one */
    char c = a[strspn(a, " \t")];
    if (c == 'n' || c == 'N') {
        printf("Not calibrated: janas-setup serve --calibrate does it "
               "whenever you want.\n");
        return 0;
    }
    return 1;
}
