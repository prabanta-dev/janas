/* SPDX-License-Identifier: GPL-3.0-or-later
   Copyright (C) 2026 Maurizio Cammalleri */
/*
 * test_chat_pipe.c - janas-chat (the program beside this one, with the same
 * suffix) reading its messages from a pipe: a short one, then a line of
 * 263 characters ending in a backslash (the message goes on), then a last
 * one. It wrote one byte past its buffer there (review of 15 Dec 2026),
 * which the sanitizer builds see; here the program must end well. Then a
 * conversation whose first message holds a terminal sequence (OSC 52, the
 * clipboard), taken up with --continue: its title and messages shown
 * without it (they were written raw).
 * Qwen3-0.6B from the models' folder (skipped without it). Linux.
 */
#ifndef __linux__
#include <stdio.h>
int main(void)
{
    printf("test_chat_pipe: skipped (Linux only)\n");
    return 0;
}
#else
#include <libgen.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/wait.h>
#include <unistd.h>

#include "common/catalog.h"

int main(int argc, char **argv)
{
    (void)argc;
    char dir[4096], model[4200];
    if (janas_models_dir(dir, sizeof dir) != 0) {
        printf("test_chat_pipe: no models' folder, skipped\n");
        return 0;
    }
    snprintf(model, sizeof model, "%s/qwen3-0.6b-q4km.jns", dir);
    if (access(model, R_OK) != 0) {
        printf("test_chat_pipe: %s not found, skipped\n", model);
        return 0;
    }
    char self[1024], name[1024], exe[2200];
    snprintf(self, sizeof self, "%s", argv[0]);
    const char *base = strrchr(self, '/');
    snprintf(name, sizeof name, "%s", base ? base + 1 : self);
    const char *suffix = strchr(name, '-');
    snprintf(exe, sizeof exe, "%s/janas-chat%s", dirname(self),
             suffix ? suffix : "");
    const char *h = getenv("HOME");
    char home[1200], in[1300], cmd[16384];
    snprintf(home, sizeof home, "%s/tmp/janas-chat-pipe-%d", h ? h : ".",
             (int)getpid());
    snprintf(cmd, sizeof cmd, "mkdir -p '%s'", home);
    if (system(cmd) != 0)
        return 1;
    snprintf(in, sizeof in, "%s/in.txt", home);
    FILE *f = fopen(in, "w");
    if (!f)
        return 1;
    fputs("hey!\n", f);
    for (int i = 0; i < 263; i++)
        fputc('a', f);
    fputs("\\\nSay ok.\n", f);
    fclose(f);
    snprintf(cmd, sizeof cmd,
             "HOME='%s' JANAS_GPU=0 '%s' '%s' --no-save --keep-disk 0 --max 4 "
             "< '%s' > '%s/out.txt' 2>&1",
             home, exe, model, in, home);
    int st = system(cmd);
    int ok = st != -1 && WIFEXITED(st) && WEXITSTATUS(st) == 0;
    if (!ok) {
        printf("FAIL: janas-chat ended with %d on the piped lines:\n",
               WIFEXITED(st) ? WEXITSTATUS(st) : -1);
        snprintf(cmd, sizeof cmd, "tail -5 '%s/out.txt'", home);
        if (system(cmd) != 0)
            printf("(no output)\n");
    }
    /* a conversation with a terminal sequence in it, taken up */
    f = fopen(in, "w");
    if (f) {
        fputs("\033]52;c;SGVsbG8=\007Say ok.\n", f);
        fclose(f);
    }
    snprintf(cmd, sizeof cmd,
             "HOME='%s' JANAS_GPU=0 '%s' '%s' --keep-disk 0 --max 4 "
             "< '%s' > /dev/null 2>&1",
             home, exe, model, in);
    int st1 = system(cmd);
    /* its saved file given the ESC its reading took out, then taken up on
       a pseudo-terminal (script), where the history is shown */
    snprintf(cmd, sizeof cmd,
             "f=$(ls '%s'/.local/share/janas/chats/*.jsonl | head -1) && "
             "sed -i 's|\"]52;c;|\"\\\\u001b]52;c;|g' \"$f\"",
             home);
    int st2 = system(cmd);
    int script = system("command -v script > /dev/null 2>&1") == 0;
    if (script && st1 == 0 && st2 == 0) {
        snprintf(cmd, sizeof cmd,
                 "(sleep 8; printf '/quit\\r') | HOME='%s' JANAS_GPU=0 "
                 "timeout 40 script -qc \"'%s' '%s' --continue --keep-disk "
                 "0\" /dev/null > '%s/out2.txt' 2>&1",
                 home, exe, model, home);
        /* its end as script and timeout make it: the screen is what
           counts */
        if (system(cmd) == -1)
            st2 = -1;
    }
    char out2[1400];
    snprintf(out2, sizeof out2, "%s/out2.txt", home);
    f = script ? fopen(out2, "rb") : NULL;
    int osc = 0, got = 0, ch, prev = 0;
    while (f && (ch = fgetc(f)) != EOF) {
        got++;
        osc += prev == 0x1b && ch == ']';
        prev = ch;
    }
    if (f)
        fclose(f);
    if (!script)
        printf("test_chat_pipe: no script(1): the taken-up case skipped\n");
    else if (st1 != 0 || st2 != 0 || !got || osc) {
        printf("FAIL: a conversation taken up: exits %d, %d; %d bytes "
               "shown, %d terminal commands (OSC) among them\n",
               st1, st2, got, osc);
        ok = 0;
    }
    snprintf(cmd, sizeof cmd, "rm -rf '%s'", home);
    if (system(cmd) != 0)
        printf("test_chat_pipe: %s left\n", home);
    if (ok)
        printf("test_chat_pipe: ok\n");
    return ok ? 0 : 1;
}
#endif
