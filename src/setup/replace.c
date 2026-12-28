/* SPDX-License-Identifier: GPL-3.0-or-later
   Copyright (C) 2026 Maurizio Cammalleri */
#include "replace.h"

#include <errno.h>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#ifdef _WIN32
#include <windows.h>
#endif

#include "common/catalog.h"

int janas_setup_replace(const char *path, const char *text, size_t n)
{
    char file[4096], dir[4096], tmp[4200];
    /* a link (dotfiles kept elsewhere): its target written */
    char *real = realpath(path, NULL);
    snprintf(file, sizeof file, "%s", real ? real : path);
    free(real);
    snprintf(dir, sizeof dir, "%s", file);
    char *slash = strrchr(dir, '/');
    if (slash) {
        *slash = 0;
        if (janas_mkdirs(dir) != 0)
            return -1;
    }
    struct stat st;
    int mode = stat(file, &st) == 0 ? (int)(st.st_mode & 0777) : 0644;
    snprintf(tmp, sizeof tmp, "%s.janas-tmp-%ld", file, (long)getpid());
    remove(tmp);
#ifdef _WIN32
    int fd = open(tmp, O_WRONLY | O_CREAT | O_EXCL | O_BINARY, mode);
#else
    int fd =
        open(tmp, O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC, mode);
#endif
    if (fd < 0)
        return -1;
    int bad = 0;
    for (size_t at = 0; !bad && at < n;) {
        ssize_t w = write(fd, text + at, n - at);
        if (w <= 0)
            bad = 1;
        else
            at += (size_t)w;
    }
#ifndef _WIN32
    bad |= fchmod(fd, (mode_t)mode) != 0; /* the umask aside */
    bad |= fsync(fd) != 0;
#endif
    bad |= close(fd) != 0;
    if (bad) {
        remove(tmp);
        return -1;
    }
#ifdef _WIN32
    /* over the old file in one step: it was removed first, and a failed
       rename left neither */
    if (!MoveFileExA(tmp, file, MOVEFILE_REPLACE_EXISTING)) {
#else
    if (rename(tmp, file) != 0) {
#endif
        remove(tmp);
        return -1;
    }
    return 0;
}

FILE *janas_setup_begin(const char *path, char *tmp, size_t cap, char *file,
                        size_t fcap)
{
    char *real = realpath(path, NULL);
    snprintf(file, fcap, "%s", real ? real : path);
    free(real);
    struct stat st;
    int mode = stat(file, &st) == 0 ? (int)(st.st_mode & 0777) : 0644;
    snprintf(tmp, cap, "%s.janas-tmp-%ld", file, (long)getpid());
    remove(tmp);
#ifdef _WIN32
    int fd = open(tmp, O_WRONLY | O_CREAT | O_EXCL | O_BINARY, mode);
#else
    int fd =
        open(tmp, O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC, mode);
    if (fd >= 0)
        fchmod(fd, (mode_t)mode);
#endif
    FILE *f = fd >= 0 ? fdopen(fd, "w") : NULL;
    if (!f && fd >= 0) {
        close(fd);
        remove(tmp);
    }
    return f;
}

int janas_setup_commit(FILE *f, const char *tmp, const char *file)
{
    int bad = ferror(f) || fflush(f) != 0;
#ifndef _WIN32
    bad |= fsync(fileno(f)) != 0;
#endif
    bad |= fclose(f) != 0;
#ifdef _WIN32
    if (bad || !MoveFileExA(tmp, file, MOVEFILE_REPLACE_EXISTING)) {
#else
    if (bad || rename(tmp, file) != 0) {
#endif
        remove(tmp);
        return -1;
    }
    return 0;
}
