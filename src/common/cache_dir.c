/* SPDX-License-Identifier: GPL-3.0-or-later
   Copyright (C) 2026 Maurizio Cammalleri */
/*
 * cache_dir.c - the directory where Janas keeps its cache (see
 * cache_dir.h). In both shared libraries: the engine's and the MCP
 * client's.
 */
#include "common/cache_dir.h"

#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

static int is_sep(char c)
{
#ifdef _WIN32
    return c == '/' || c == '\\';
#else
    return c == '/';
#endif
}

/* every level of path that is missing, path's own too */
static int make_dirs(char *path)
{
    char *c = path + 1;
#ifdef _WIN32
    if (path[0] && path[1] == ':') /* a drive's root is there already */
        c = path + 2;
#endif
    for (; *c; c++)
        if (is_sep(*c) && !is_sep(c[-1])) {
            char sep = *c;
            *c = 0;
            /* a level that cannot be made may be one that is there and
               cannot be made again (a share's root): the end decides */
            mkdir(path, 0755);
            *c = sep;
        }
    if (mkdir(path, 0755) != 0 && errno != EEXIST)
        return -1;
    struct stat st;
    return stat(path, &st) == 0 && S_ISDIR(st.st_mode) ? 0 : -1;
}

int janas_cache_dir(char *path, size_t len, int create)
{
    const char *own = getenv("JANAS_CACHE_DIR");
    const char *xdg = getenv("XDG_CACHE_HOME"), *home = getenv("HOME");
    int n = own && *own   ? snprintf(path, len, "%s", own)
            : xdg && *xdg ? snprintf(path, len, "%s/janas", xdg)
            : home        ? snprintf(path, len, "%s/.cache/janas", home)
                          : -1;
    if (n < 0 || (size_t)n + 32 > len)
        return -1;
    /* without the separators it ends with: "dir/" + "/tuning.txt" */
    while (n > 1 && is_sep(path[n - 1]) && !(n == 3 && path[1] == ':'))
        path[--n] = 0;
    return create ? make_dirs(path) : 0;
}

int janas_cache_sub(char *path, size_t len, const char *sub, int create)
{
    if (janas_cache_dir(path, len, 0) != 0)
        return -1;
    size_t l = strlen(path);
    int n = snprintf(path + l, len - l, "/%s", sub);
    if (n < 0 || (size_t)n >= len - l)
        return -1;
    return create ? make_dirs(path) : 0;
}

int janas_cache_dir_set(const char *dir)
{
    if (!dir || !*dir) {
        errno = EINVAL;
        return -1;
    }
    char abs[4096];
    int rooted = is_sep(dir[0]);
#ifdef _WIN32
    rooted = rooted || (dir[0] && dir[1] == ':');
#endif
    if (rooted)
        snprintf(abs, sizeof abs, "%s", dir);
    else {
        char cwd[2048];
        if (!getcwd(cwd, sizeof cwd))
            return -1;
        int n = snprintf(abs, sizeof abs, "%s/%s", cwd, dir);
        if (n < 0 || (size_t)n >= sizeof abs) {
            errno = ENAMETOOLONG;
            return -1;
        }
    }
    return setenv("JANAS_CACHE_DIR", abs, 1);
}
