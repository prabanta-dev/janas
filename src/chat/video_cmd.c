/* SPDX-License-Identifier: GPL-3.0-or-later
   Copyright (C) 2026 Maurizio Cammalleri */
/*
 * video_cmd.c - the chat's /video command (video_cmd.h): a video file the
 * library decodes itself (MP4, MOV, Matroska or WebM; H.264, HEVC or VP9), or,
 * for what it does not decode yet, the frames as pictures in a folder, as any
 * program that reads video writes them.
 */
#include "video_cmd.h"

#include <dirent.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>
#include <sys/stat.h>

#define FRAME_MAX_BYTES (32L << 20)
#define FRAMES_MAX 4096
#define VIDEO_MAX_BYTES 0x7fffffffL

static int is_frame(const char *name)
{
    size_t n = strlen(name);
    return (n > 4 && (!strcasecmp(name + n - 4, ".png") ||
                      !strcasecmp(name + n - 4, ".jpg"))) ||
           (n > 5 && !strcasecmp(name + n - 5, ".jpeg"));
}

static int by_name(const void *a, const void *b)
{
    return strcmp(*(char *const *)a, *(char *const *)b);
}

/* the frames' names in the folder, sorted: how many, -1 on memory or a
   folder that cannot be read */
static int frame_names(const char *dir, char ***out)
{
    DIR *d = opendir(dir);
    char **names = NULL;
    int n = 0, cap = 0;
    struct dirent *e;
    while (d && (e = readdir(d))) {
        if (!is_frame(e->d_name) || n == FRAMES_MAX)
            continue;
        if (n == cap) {
            char **t = realloc(names, sizeof(*t) * (size_t)(cap += 64));
            if (!t)
                break;
            names = t;
        }
        if (!(names[n] = strdup(e->d_name)))
            break;
        n++;
    }
    int whole = d && !e;
    if (d)
        closedir(d);
    if (!whole) {
        for (int i = 0; i < n; i++)
            free(names[i]);
        free(names);
        return -1;
    }
    qsort(names, (size_t)n, sizeof(*names), by_name);
    *out = names;
    return n;
}

/* a file's bytes (malloc'd), its length in *n; NULL when it cannot be read
   or is over FRAME_MAX_BYTES */
static void *file_bytes(const char *path, int64_t *n)
{
    FILE *f = fopen(path, "rb");
    long len = -1;
    void *p = NULL;
    if (f && fseek(f, 0, SEEK_END) == 0 && (len = ftell(f)) > 0 &&
        len <= FRAME_MAX_BYTES && fseek(f, 0, SEEK_SET) == 0 &&
        (p = malloc((size_t)len)) &&
        fread(p, 1, (size_t)len, f) != (size_t)len) {
        free(p);
        p = NULL;
    }
    if (f)
        fclose(f);
    *n = p ? (int64_t)len : 0;
    return p;
}

/* a video file, decoded by the library */
static int video_file(janas_llm_chat *c, const char *path, char *say,
                      size_t len)
{
    FILE *f = fopen(path, "rb");
    long n = -1;
    void *p = NULL;
    if (f && fseek(f, 0, SEEK_END) == 0 && (n = ftell(f)) > 0 &&
        n <= VIDEO_MAX_BYTES && fseek(f, 0, SEEK_SET) == 0 &&
        (p = malloc((size_t)n)) && fread(p, 1, (size_t)n, f) != (size_t)n) {
        free(p);
        p = NULL;
    }
    if (f)
        fclose(f);
    if (!p) {
        snprintf(say, len,
                 n > VIDEO_MAX_BYTES ? "%s is over 2 GB" : "cannot read %s",
                 path);
        return -1;
    }
    int ok = janas_llm_chat_video(c, p, (int64_t)n) == JANAS_LLM_OK;
    free(p);
    if (ok)
        snprintf(say, len, "the video goes with your next message");
    else
        snprintf(say, len, "%s", janas_llm_last_error());
    return ok ? 0 : -1;
}

int chat_video_run(janas_llm_chat *c, const char *arg, char *say, size_t len)
{
    char dir[4096];
    double fps = 2.0;
    /* the folder, then the frames a second when a number ends the line */
    snprintf(dir, sizeof dir, "%s", arg);
    char *sp = strrchr(dir, ' ');
    char *end = NULL;
    double v = sp ? strtod(sp + 1, &end) : 0;
    if (sp && end && end != sp + 1 && !*end && v > 0) {
        fps = v;
        while (sp > dir && sp[-1] == ' ')
            sp--;
        *sp = 0;
    }
    if (!dir[0]) {
        snprintf(say, len,
                 "/video <file>: an MP4, MOV, Matroska or WebM file (H.264, "
                 "HEVC or VP9); or /video <folder> [frames a second]: a "
                 "folder of PNG or JPEG frames, in the order of their names");
        return -1;
    }
    struct stat st;
    if (stat(arg, &st) == 0 && S_ISREG(st.st_mode))
        return video_file(c, arg, say, len);
    char **names = NULL;
    int n = frame_names(dir, &names);
    if (n <= 0) {
        snprintf(say, len, n < 0 ? "cannot read %s" : "no PNG or JPEG in %s",
                 dir);
        return -1;
    }
    void **data = calloc((size_t)n, sizeof(*data));
    int64_t *size = calloc((size_t)n, sizeof(*size));
    double *at = calloc((size_t)n, sizeof(*at));
    int ok = data && size && at;
    for (int i = 0; ok && i < n; i++) {
        char path[8192];
        snprintf(path, sizeof path, "%s/%s", dir, names[i]);
        at[i] = (double)i / fps;
        if (!(data[i] = file_bytes(path, &size[i]))) {
            snprintf(say, len, "cannot read %s", path);
            ok = 0;
        }
    }
    if (!data || !size || !at)
        snprintf(say, len, "not enough memory for it");
    else if (ok && janas_llm_chat_video_frames(c, (const void *const *)data,
                                               size, at, n) != JANAS_LLM_OK) {
        snprintf(say, len, "%s", janas_llm_last_error());
        ok = 0;
    } else if (ok) {
        snprintf(say, len,
                 "the video (%d frames, %.1f s) goes with your next message", n,
                 (double)n / fps);
    }
    for (int i = 0; i < n; i++) {
        if (data)
            free(data[i]);
        free(names[i]);
    }
    free(names);
    free(data);
    free(size);
    free(at);
    return ok ? 0 : -1;
}
