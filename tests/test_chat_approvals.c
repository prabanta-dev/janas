/* SPDX-License-Identifier: GPL-3.0-or-later
   Copyright (C) 2026 Maurizio Cammalleri */
/*
 * test_chat_approvals.c - janas-chat's "always" for a tool of another
 * server holds for what the tool is (review of 15 Dec 2026, A17): against
 * mcp_fake_server, the program next to this one, echo approved, then its
 * description changed by the server with its name and version kept - the
 * approval no longer holds - then back as it was, and it holds again. The
 * sources belong to the program, so they are compiled in here. Linux.
 */
#ifndef __linux__
#include <stdio.h>
int main(void)
{
    printf("test_chat_approvals: skipped (Linux only)\n");
    return 0;
}
#else
#include <libgen.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "chat/glossary.c"
#include "chat/layout.c"
#include "chat/mcp_chat.c"

int main(int argc, char **argv)
{
    (void)argc;
    char self[1024], exe[1200], dir[1300], cfg[1400], flag[1400];
    snprintf(self, sizeof self, "%s", argv[0]);
    const char *suffix = strchr(basename(self), '-');
    snprintf(self, sizeof self, "%s", argv[0]);
    snprintf(exe, sizeof exe, "%s/mcp_fake_server%s", dirname(self),
             suffix ? suffix : "");
    const char *h = getenv("HOME");
    snprintf(dir, sizeof dir, "%s/tmp/janas-test-approvals-%d", h ? h : ".",
             (int)getpid());
    snprintf(cfg, sizeof cfg, "mkdir -p '%s'", dir);
    if (system(cfg) != 0)
        return 1;
    snprintf(cfg, sizeof cfg, "%s/mcp.json", dir);
    snprintf(flag, sizeof flag, "%s/changed", dir);
    FILE *f = fopen(cfg, "w");
    if (!f)
        return 1;
    fprintf(f,
            "{\"mcpServers\": {\"fake\": {\"command\": \"%s\", "
            "\"args\": [\"modern\"]}}}\n",
            exe);
    fclose(f);
    setenv("FAKE_ECHO_FILE", flag, 1); /* the server inherits it */
    int fail = 0;
    if (mcpc_start(cfg) < 1 || n_servers < 1) {
        printf("FAIL: the fake server did not start\n");
        return 1;
    }
    char name[300];
    snprintf(name, sizeof name, "%secho", servers[0].prefix);
    mcpc_set_always(name);
    if (!mcpc_always(name))
        printf("FAIL: echo approved, not taken\n"), fail = 1;
    f = fopen(flag, "w");
    if (f)
        fclose(f);
    janas_mcp_refresh(servers[0].m);
    if (mcpc_always(name))
        printf("FAIL: echo changed by its server, still approved\n"), fail = 1;
    unlink(flag);
    janas_mcp_refresh(servers[0].m);
    if (!mcpc_always(name))
        printf("FAIL: echo as it was, its approval lost\n"), fail = 1;
    mcpc_stop();
    unlink(cfg);
    rmdir(dir);
    printf("test_chat_approvals: %s\n", fail ? "FAIL" : "ok");
    return fail;
}
#endif
