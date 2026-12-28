/* SPDX-License-Identifier: GPL-3.0-or-later
   Copyright (C) 2026 Maurizio Cammalleri */
/*
 * private.c - see private.h. The names are matched with '*' alone, the
 * only wildcard they use, so that the same rules hold where the system
 * has no fnmatch.
 */
#include "private.h"

#include <stdio.h>
#include <ctype.h>
#include <string.h>
#include <strings.h>

/* Windows's paths are the same whatever the case of their letters */
#ifdef _WIN32
#define same_n strncasecmp
#else
#define same_n strncmp
#endif

/* Private, under the home: these folders and files and all they hold. */
static const char *const PRIVATE[] = {
    ".ssh",
    ".gnupg",
    ".password-store",
    ".pki",
    ".local/share/keyrings",
    ".config/janas", /* the services' keys */
    ".config/gh",
    ".config/hub",
    ".config/google-chrome",
    ".config/chromium",
    ".config/BraveSoftware",
    ".config/microsoft-edge",
    ".config/vivaldi",
    ".config/opera",
    ".mozilla",
    ".thunderbird",
    ".var/app/org.mozilla.firefox",
    ".var/app/com.google.Chrome",
    ".aws",
    ".azure",
    ".config/gcloud",
    ".kube",
    ".docker",
    ".netrc",
    ".git-credentials",
    ".pgpass",
    ".my.cnf",
    ".npmrc",
    ".pypirc",
    ".cargo/credentials",
    ".cargo/credentials.toml",
    ".bash_history",
    ".zsh_history",
    ".python_history",
    ".lesshst",
    ".local/share/fish/fish_history",
    ".local/share/recently-used.xbel",
    /* tokens the list missed (review of 15 Dec 2026) */
    ".config/git/credentials",
    ".gitconfig", /* URLs with tokens, [credential] */
    ".cache/huggingface/token",
    ".huggingface/token",
    ".config/rclone",
    ".vault-token",
    ".terraform.d/credentials.tfrc.json",
    ".config/op",
    ".config/sops",
    ".config/glab-cli",
    ".local/share/kwalletd",
    ".config/Bitwarden",
    ".config/Bitwarden CLI",
    ".config/Signal",
    ".config/1Password",
    ".claude.json",
    ".claude",
    ".codex",
    ".config/github-copilot",
    ".wg",
    /* Janas's own: conversations, their approvals, the files' backups,
       the services' logs */
    ".local/share/janas",
    ".cache/janas",
#ifdef _WIN32
    /* the applications' data: browsers' profiles, keys, credentials */
    "AppData",
    "NTUSER.DAT",
#endif
};

/* Private by their name, anywhere: environment files, private keys. */
static const char *const PRIVATE_NAMES[] = {
    ".env",      ".env.*",
    "*.pem",     "*.key",
    "*.p12",     "*.pfx",
    "id_rsa*",   "id_ed25519*",
    "id_ecdsa*", "id_dsa*",
    "*.kdbx",    "*.keystore",
    "*.jks",     "credentials.json",
    "secrets.*", "*.ovpn",
};

/*
 * Never written by a tool, though they may be read: what runs code at the
 * next login, shell, desktop session or git command (review of 15 Dec
 * 2026: one approved write to ~/.bashrc was code run as the user).
 */
static const char *const STARTUP[] = {
    ".bashrc",
    ".bash_profile",
    ".bash_login",
    ".bash_logout",
    ".profile",
    ".zshrc",
    ".zprofile",
    ".zshenv",
    ".zlogin",
    ".zlogout",
    ".cshrc",
    ".tcshrc",
    ".kshrc",
    ".mkshrc",
    ".inputrc",
    ".xprofile",
    ".xinitrc",
    ".xsession",
    ".xsessionrc",
    ".pam_environment",
    ".config/fish",
    ".config/autostart",
    ".config/systemd",
    ".config/environment.d",
    ".config/plasma-workspace",
    ".config/git",
    ".local/share/applications",
    ".local/bin",
    ".vimrc",
    ".config/nvim",
    ".emacs",
    ".emacs.d",
    ".ssh",
};

int janas_startup_path(const char *home, const char *path)
{
    size_t hn = strlen(home);
    if (janas_path_under(path, home) && strlen(path) > hn) {
        const char *rel = path + hn + (path[hn] == '/');
        for (size_t i = 0; i < sizeof STARTUP / sizeof STARTUP[0]; i++) {
            size_t n = strlen(STARTUP[i]);
            if (!same_n(rel, STARTUP[i], n) && (!rel[n] || rel[n] == '/'))
                return 1;
        }
    }
    /* a repository's insides: its config and hooks run at git's next
       command */
    for (const char *s = path; *s;) {
        while (*s == '/')
            s++;
        size_t n = strcspn(s, "/");
        if (n == 4 && !same_n(s, ".git", 4) && s[n] == '/')
            return 1;
        s += n;
    }
    return 0;
}

int janas_path_under(const char *path, const char *root)
{
    size_t n = strlen(root);
    if (n == 1 && root[0] == '/') /* the root holds every absolute path */
        return path[0] == '/';
    if (n > 1 && root[n - 1] == '/')
        n--;
    return same_n(path, root, n) == 0 && (path[n] == 0 || path[n] == '/');
}

/* s matches pattern p, whose '*' stand for any run of characters */
/* a name's characters compared as the file system does: without case on
   Windows and macOS (.ENV, ID_RSA, server.PEM opened the same files and
   passed; review of 15 Dec 2026, P1) */
static int same_char(char a, char b)
{
#if defined(_WIN32) || defined(__APPLE__)
    return tolower((unsigned char)a) == tolower((unsigned char)b);
#else
    return a == b;
#endif
}

static int match(const char *p, const char *s, size_t n)
{
    while (*p && *p != '*') {
        if (!n || !same_char(*p, *s))
            return 0;
        p++, s++, n--;
    }
    if (!*p)
        return n == 0;
    while (*p == '*')
        p++;
    for (size_t k = 0; k <= n; k++)
        if (match(p, s + k, n - k))
            return 1;
    return 0;
}

int janas_private_path(const char *home, const char *path)
{
    size_t hn = strlen(home);
    if (janas_path_under(path, home) && strlen(path) > hn) {
        const char *rel = path + hn + (path[hn] == '/');
        for (size_t i = 0; i < sizeof PRIVATE / sizeof PRIVATE[0]; i++) {
            size_t n = strlen(PRIVATE[i]);
            if (!same_n(rel, PRIVATE[i], n) && (!rel[n] || rel[n] == '/'))
                return 1;
        }
    }
    /* any part of the path named as a private file */
    for (const char *s = path; *s;) {
        while (*s == '/')
            s++;
        size_t n = strcspn(s, "/");
        for (size_t i = 0;
             n && i < sizeof PRIVATE_NAMES / sizeof PRIVATE_NAMES[0]; i++)
            if (match(PRIVATE_NAMES[i], s, n))
                return 1;
        s += n;
    }
    return 0;
}
