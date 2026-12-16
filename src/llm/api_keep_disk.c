/* SPDX-License-Identifier: GPL-3.0-or-later
   Copyright (C) 2026 Maurizio Cammalleri */
/*
 * api_keep_disk.c - the conversations kept computed, on disk below the
 * memory (janas_llm_chat_keep_disk in include/janas/llm.h), so that they
 * outlive the program: a client's long system message and tools, read once
 * and never again.
 *
 * One file a copy, in ~/.cache/janas/keep-<model's fingerprint>/, named by
 * a hash of its tokens. A file is written when a copy leaves the memory to
 * make room, and when the chat ends (what it kept, and its conversation),
 * never at every turn: a copy is hundreds of megabytes, and a disk wears
 * with what is written to it. When a file is chosen it is read whole and
 * becomes a copy in memory like the others. At the start only the tokens
 * of each file are read, to choose among them. The least recently used
 * files go past the room given; a file that another holds whole goes too,
 * as in memory.
 *
 * Written only where it pays, since an SSD wears with every byte written
 * (a consumer NVMe drive is rated for 300-600 TB in all):
 * - a copy is written only when reading it back spares at least
 *   DISK_MIN_SECONDS (JANAS_KEEP_DISK_MIN_SECONDS; 0: the rule is off) and
 *   is at least DISK_GAIN times quicker than the best other way to have it
 *   again: reading its tokens again, at the speed this chat has measured
 *   for its prompts' blocks, or reading a file already there that holds its
 *   start and the rest again. The file is reckoned read at DISK_READ_BPS, a
 *   modest SSD's speed, so that a doubtful case is not written. A short
 *   conversation, or a small model's, is never written;
 * - one already there, the same tokens, is never written again;
 * - all of them together write at most so much a calendar day
 *   (janas_llm_chat_keep_disk_day, JANAS_KEEP_DISK_DAY, DISK_DAY by
 *   default), counted in keep-written.txt beside the models' directories,
 *   for every model and program; past it nothing more is written that day.
 * What was written, left out and read back is told to the caller
 * (janas_llm_chat_keep_disk_note), for its user.
 */
#define _GNU_SOURCE
#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/statvfs.h>
#include <time.h>
#ifdef _WIN32
#include <sys/utime.h>
#endif
#include <unistd.h>

#include "llm/jns.h"
#include "llm/chat.h"

/* shorter copies are not worth a file: reading them again is quick. Not
   so the system message read ahead (a prefix), read again at every start:
   since the services' tools are given when needed it is under a thousand
   tokens (767 with seven services), and kept by DISK_MIN it was never
   written - 14 s of Qwen3.6-35B-A3B at each start, and a conversation of
   a recurrent model cannot be cut back to it. */
#define DISK_MIN 1024
#define DISK_MIN_PREFIX 64

/* A file is written when reading it back spares this many seconds, and is
   this many times quicker, than having the conversation again otherwise;
   the file reckoned read at this many bytes a second (a modest SSD: an
   NVMe drive reads 2-7 GB/s, a SATA one 0.5). */
#define DISK_MIN_SECONDS 10.0
#define DISK_GAIN 3.0
#define DISK_READ_BPS 1e9
/* Written a day at most, by default: 4 GiB is 1.5 TB a year, 0.5% of the
   300 TB a small consumer NVMe drive (500 GB) is rated for over its five
   years' warranty, which allow it 164 GB a day; a few long conversations
   a day fit (a 32K-token one of Qwen3-30B-A3B is 3 GiB). */
#define DISK_DAY ((uint64_t)4 << 30)
#define DAY_FILE "keep-written.txt"
/* the seconds a token of a prompt took to read, as the last chat that
   wrote a file measured them: what a file taken up spared, told before
   this chat has read anything long */
#define COST_FILE "token-seconds.txt"

static int path_of(const janas_llm_chat *c, const char *name, char *buf,
                   size_t len)
{
    int n = snprintf(buf, len, "%s/%s", c->disk_dir, name);
    return n > 0 && (size_t)n < len ? 0 : -1;
}

static int64_t mtime_ns(const struct stat *st)
{
#ifdef _WIN32
    return (int64_t)st->st_mtime * 1000000000; /* seconds only there */
#else
    return (int64_t)st->st_mtim.tv_sec * 1000000000 + st->st_mtim.tv_nsec;
#endif
}

/* The file's time of change set to now: its turn to go comes last. */
static int touch(const char *p)
{
#ifdef _WIN32
    return _utime(p, NULL);
#else
    return utimensat(AT_FDCWD, p, NULL, 0);
#endif
}

static void forget(janas_llm_chat *c, int32_t i, int unlink_it)
{
    char p[4096];
    if (unlink_it && path_of(c, c->disk[i].name, p, sizeof(p)) == 0)
        unlink(p);
    c->disk_bytes -= c->disk[i].bytes;
    free(c->disk[i].tok);
    c->disk[i] = c->disk[--c->n_disk];
}

static void disk_evict(janas_llm_chat *c)
{
    while (c->n_disk > 0 && c->disk_bytes > c->disk_max) {
        int32_t old = 0;
        for (int32_t i = 1; i < c->n_disk; i++)
            if (c->disk[i].used < c->disk[old].used)
                old = i;
        forget(c, old, 1);
    }
}

/* An entry for the file of sv, its tokens copied. */
static int index_add(janas_llm_chat *c, const char *name,
                     const struct janas_llm_saved *sv, uint64_t bytes,
                     int64_t used, int prefix)
{
    if (c->n_disk == c->cap_disk) {
        int32_t cap = c->cap_disk ? 2 * c->cap_disk : 16;
        struct kept_file *t = realloc(c->disk, (size_t)cap * sizeof(*t));
        if (!t)
            return -1;
        c->disk = t;
        c->cap_disk = cap;
    }
    const int32_t *tok;
    uint32_t n_kv, n = janas_llm_saved_tokens(sv, &tok, &n_kv);
    struct kept_file *e = &c->disk[c->n_disk];
    memset(e, 0, sizeof(*e));
    if (!(e->tok = malloc(n * sizeof(int32_t))))
        return -1;
    memcpy(e->tok, tok, n * sizeof(int32_t));
    snprintf(e->name, sizeof(e->name), "%s", name);
    e->n = n;
    e->n_kv = n_kv;
    e->bytes = bytes;
    e->used = used;
    e->prefix = prefix;
    c->n_disk++;
    c->disk_bytes += bytes;
    return 0;
}

static int is_prefix_name(const char *name)
{
    size_t n = strlen(name);
    return n > 6 && !strcmp(name + n - 6, ".p.jkv");
}

void janas_api_pf_note(janas_llm_chat *c, uint32_t n, double dt)
{
    /* the blocks of a short turn cost more a token: a conversation read
       again goes in long ones */
    if (n >= 64 && dt > 0) {
        c->pf_seconds += dt;
        c->pf_tokens += n;
    }
}

double janas_api_pf_cost(const janas_llm_chat *c, uint32_t n)
{
    /* a few blocks say little (a system message alone), the speed a chat
       before measured on this model more */
    if (c->pf_tokens >= 512 || (c->pf_tokens > 0 && !(c->pf_prior > 0)))
        return n * c->pf_seconds / c->pf_tokens;
    if (c->pf_prior > 0)
        return n * c->pf_prior;
    /* nothing long read yet: the session's prompts, all of them */
    struct janas_gen_stats st;
    janas_llm_session_stats(c->s, &st);
    if (st.prompt_tokens >= 64 && st.prefill_seconds > 0)
        return n * st.prefill_seconds / st.prompt_tokens;
    return -1;
}

/* The file that counts the day's writes: beside the models' directories,
   one for them all. */
static int day_path(const janas_llm_chat *c, char *buf, size_t len)
{
    const char *sl = strrchr(c->disk_dir, '/');
#ifdef _WIN32
    const char *bs = strrchr(c->disk_dir, '\\');
    if (bs && (!sl || bs > sl))
        sl = bs;
#endif
    if (!sl)
        return -1;
    int n = snprintf(buf, len, "%.*s/%s", (int)(sl - c->disk_dir), c->disk_dir,
                     DAY_FILE);
    return n > 0 && (size_t)n < len ? 0 : -1;
}

static void today(char *d, size_t len)
{
    time_t t = time(NULL);
    struct tm tm;
    localtime_r(&t, &tm);
    strftime(d, len, "%Y-%m-%d", &tm);
}

/* Bytes written today, by every chat on this machine's cache. */
static uint64_t day_written(const janas_llm_chat *c)
{
    char p[4096], d[16], fd[32];
    unsigned long long b = 0;
    if (day_path(c, p, sizeof(p)) != 0)
        return 0;
    FILE *f = fopen(p, "r");
    if (!f)
        return 0;
    today(d, sizeof(d));
    int ok = fscanf(f, "%31s %llu", fd, &b) == 2 && !strcmp(fd, d);
    fclose(f);
    return ok ? (uint64_t)b : 0;
}

static void day_add(const janas_llm_chat *c, uint64_t bytes)
{
    char p[4096], d[16];
    if (day_path(c, p, sizeof(p)) != 0)
        return;
    uint64_t b = day_written(c) + bytes;
    today(d, sizeof(d));
    FILE *f = fopen(p, "w");
    if (!f)
        return;
    fprintf(f, "%s %llu\n", d, (unsigned long long)b);
    fclose(f);
}

static uint64_t day_max(const janas_llm_chat *c)
{
    if (c->disk_day_set)
        return c->disk_day;
    const char *v = getenv("JANAS_KEEP_DISK_DAY");
    char *end;
    double g = v && *v ? strtod(v, &end) : -1;
    if (v && *v && !*end && g >= 0)
        return (uint64_t)(g * (1 << 30));
    return DISK_DAY;
}

int32_t janas_llm_chat_keep_disk_day(janas_llm_chat *c, uint64_t bytes)
{
    if (!c)
        return janas_api_fail(JANAS_LLM_EINVAL, "no chat");
    c->disk_day = bytes;
    c->disk_day_set = 1;
    return JANAS_LLM_OK;
}

void janas_api_disk_close(janas_llm_chat *c)
{
    while (c->n_disk > 0)
        forget(c, c->n_disk - 1, 0);
    free(c->disk);
    c->disk = NULL;
    c->cap_disk = 0;
    c->disk_bytes = 0;
    free(c->disk_dir);
    c->disk_dir = NULL;
}

int32_t janas_llm_chat_keep_disk(janas_llm_chat *c, uint64_t bytes)
{
    if (!c)
        return janas_api_fail(JANAS_LLM_EINVAL, "no chat");
    janas_api_disk_close(c);
    c->disk_max = 0;
    if (bytes == 0)
        return JANAS_LLM_OK;
    char dir[4096];
    if (janas_llm_model_cache_file(c->llm->m, "keep", dir, sizeof(dir), 1) != 0)
        return janas_api_fail(JANAS_LLM_EFAIL, "no cache directory");
    size_t dn = strlen(dir);
    if (dn > 4 && !strcmp(dir + dn - 4, ".bin"))
        dir[dn - 4] = 0; /* a directory, not the file the name was for */
    if (mkdir(dir, 0700) != 0 && errno != EEXIST)
        return janas_api_fail(JANAS_LLM_EFAIL, "cannot make %s", dir);
    if (!(c->disk_dir = strdup(dir)))
        return janas_api_fail(JANAS_LLM_ENOMEM, "out of memory");
    /* never more than a quarter of the space left on that disk */
    struct statvfs vf;
    uint64_t room = bytes;
    if (statvfs(dir, &vf) == 0) {
        uint64_t free4 = (uint64_t)vf.f_bavail * vf.f_frsize / 4;
        if (room > free4)
            room = free4;
    }
    c->disk_max = room;
    const char *ms = getenv("JANAS_KEEP_DISK_MIN_SECONDS");
    char *end;
    double s = ms && *ms ? strtod(ms, &end) : -1;
    c->disk_min_s = ms && *ms && !*end && s >= 0 ? s : DISK_MIN_SECONDS;
    char cp[4096];
    FILE *cf =
        path_of(c, COST_FILE, cp, sizeof(cp)) == 0 ? fopen(cp, "r") : NULL;
    if (cf) {
        if (fscanf(cf, "%lf", &c->pf_prior) != 1 || !(c->pf_prior > 0))
            c->pf_prior = 0;
        fclose(cf);
    }
    DIR *d = opendir(dir);
    struct dirent *e;
    while (d && (e = readdir(d))) {
        size_t n = strlen(e->d_name);
        char p[4096];
        if (n < 5 || strcmp(e->d_name + n - 4, ".jkv") ||
            path_of(c, e->d_name, p, sizeof(p)) != 0)
            continue;
        if (e->d_name[0] == '.') { /* a write that was not finished */
            unlink(p);
            continue;
        }
        FILE *f = fopen(p, "rb");
        struct stat st;
        struct janas_llm_saved *sv = f && fstat(fileno(f), &st) == 0
                                         ? janas_llm_saved_read(c->s, f, 1)
                                         : NULL;
        if (f)
            fclose(f);
        /* another configuration's (a smaller context, another KV mode):
           left where it is, for the run that has it again - unlinked, one
           run with a smaller context erased gigabytes that the next wrote
           again (review of 15 Dec 2026) */
        if (!sv)
            continue;
        index_add(c, e->d_name, sv, (uint64_t)st.st_size, mtime_ns(&st),
                  is_prefix_name(e->d_name));
        janas_llm_saved_free(sv);
    }
    if (d)
        closedir(d);
    disk_evict(c);
    return JANAS_LLM_OK;
}

int32_t janas_llm_chat_kept_disk(const janas_llm_chat *c, int32_t *n,
                                 uint64_t *bytes)
{
    if (!c)
        return janas_api_fail(JANAS_LLM_EINVAL, "no chat");
    if (n)
        *n = c->n_disk;
    if (bytes)
        *bytes = c->disk_bytes;
    return JANAS_LLM_OK;
}

int32_t janas_api_disk_best(janas_llm_chat *c, uint32_t floor, uint32_t *r)
{
    int rec = janas_llm_model_recurrent(c->llm->m);
    int32_t best = -1;
    *r = floor;
    for (int32_t i = 0; i < c->n_disk; i++) {
        const struct kept_file *e = &c->disk[i];
        uint32_t u =
            janas_api_keep_reuse(e->tok, e->n, e->n_kv, c->ids, c->n_ids, rec);
        if (u > *r) {
            best = i;
            *r = u;
        }
    }
    return best;
}

struct janas_llm_saved *janas_api_disk_take(janas_llm_chat *c, int32_t i,
                                            int *prefix)
{
    char p[4096];
    if (path_of(c, c->disk[i].name, p, sizeof(p)) != 0)
        return NULL;
    double t0 = janas_api_now();
    FILE *f = fopen(p, "rb");
    struct janas_llm_saved *sv = f ? janas_llm_saved_read(c->s, f, 0) : NULL;
    if (f)
        fclose(f);
    if (!sv) {
        /* written with other experts in use, or damaged: of no use */
        forget(c, i, 1);
        return NULL;
    }
    *prefix = c->disk[i].prefix;
    /* said to the user: what the file holds, and what computing it again
       would cost (a request may use only its start: the system message
       read ahead takes up a whole conversation that begins with it) */
    c->disk_news.taken++;
    c->disk_news.taken_bytes += c->disk[i].bytes;
    c->disk_news.taken_tokens += c->disk[i].n_kv;
    c->disk_news.taken_s += janas_api_now() - t0;
    double was = janas_api_pf_cost(c, c->disk[i].n_kv);
    if (was > 0)
        c->disk_news.spared_s += was;
    /* used now: the last to go */
    struct stat st;
    if (touch(p) == 0 && stat(p, &st) == 0)
        c->disk[i].used = mtime_ns(&st);
    return sv;
}

void janas_api_disk_put(janas_llm_chat *c, const struct janas_llm_saved *sv,
                        int prefix)
{
    const int32_t *tok;
    uint32_t n_kv, n = janas_llm_saved_tokens(sv, &tok, &n_kv);
    if (!c->disk_dir || n_kv < (prefix ? DISK_MIN_PREFIX : DISK_MIN))
        return;
    uint64_t h = janas_fnv1a(tok, n * sizeof(int32_t), JANAS_FNV_INIT);
    h = janas_fnv1a(&n_kv, sizeof(n_kv), h);
    char name[40], p[4096], tmp[4096];
    snprintf(name, sizeof(name), "%016llx%s.jkv", (unsigned long long)h,
             prefix ? ".p" : "");
    for (int32_t i = 0; i < c->n_disk; i++)
        if (!strcmp(c->disk[i].name, name)) {
            c->disk_news.unchanged++; /* there already */
            return;
        }
    uint64_t size = janas_llm_saved_bytes(sv);
    if (c->disk_min_s > 0) {
        /* the best other way to have it again: its tokens read again, or
           a file that holds its start read and the rest read again */
        double alt = janas_api_pf_cost(c, n_kv);
        int rec = janas_llm_model_recurrent(c->llm->m);
        for (int32_t i = 0; alt >= 0 && i < c->n_disk; i++) {
            const struct kept_file *e = &c->disk[i];
            uint32_t u =
                janas_api_keep_reuse(e->tok, e->n, e->n_kv, tok, n_kv, rec);
            double a = e->bytes / DISK_READ_BPS +
                       janas_api_pf_cost(c, n_kv > u ? n_kv - u : 0);
            if (u > 0 && a < alt)
                alt = a;
        }
        double back = size / DISK_READ_BPS;
        if (alt < 0 || alt - back < c->disk_min_s || alt < DISK_GAIN * back) {
            /* quicker had again than read back; a system message alone is
               not told, it would be at the end of every short chat */
            c->disk_news.cheap += !prefix;
            return;
        }
    }
    if (day_written(c) + size > day_max(c)) {
        c->disk_news.over_day++;
        return;
    }
    if (path_of(c, name, p, sizeof(p)) != 0 ||
        snprintf(tmp, sizeof(tmp), "%s/.%s", c->disk_dir, name) >=
            (int)sizeof(tmp))
        return;
    int fd = open(tmp, O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0600);
    FILE *f = fd >= 0 ? fdopen(fd, "wb") : NULL;
    if (!f) {
        if (fd >= 0)
            close(fd);
        return;
    }
    int bad = janas_llm_saved_write(c->s, sv, f) != 0;
    bad |= fclose(f) != 0;
    struct stat st;
    if (bad || rename(tmp, p) != 0 || stat(p, &st) != 0) {
        unlink(tmp);
        return;
    }
    day_add(c, (uint64_t)st.st_size);
    char cp[4096];
    FILE *cf = c->pf_tokens >= 512 && path_of(c, COST_FILE, cp, sizeof(cp)) == 0
                   ? fopen(cp, "w")
                   : NULL;
    if (cf) { /* a few bytes, only beside a file written */
        fprintf(cf, "%.9g\n", c->pf_seconds / c->pf_tokens);
        fclose(cf);
    }
    c->disk_news.written++;
    c->disk_news.written_bytes += (uint64_t)st.st_size;
    /* what this file holds whole goes, as in memory (not the system
       messages of a recurrent model, which conversations start from) */
    for (int32_t i = c->n_disk - 1; i >= 0; i--) {
        const struct kept_file *e = &c->disk[i];
        if ((!e->prefix || e->n_kv == n_kv) && e->n_kv <= n_kv && e->n <= n &&
            memcmp(e->tok, tok, e->n_kv * sizeof(int32_t)) == 0)
            forget(c, i, 1);
    }
    if (index_add(c, name, sv, (uint64_t)st.st_size, mtime_ns(&st), prefix) !=
        0)
        unlink(p);
    disk_evict(c);
}

int32_t janas_llm_chat_keep_disk_flush(janas_llm_chat *c)
{
    if (!c)
        return janas_api_fail(JANAS_LLM_EINVAL, "no chat");
    if (!c->disk_dir)
        return JANAS_LLM_OK;
    struct janas_llm_saved *cur = janas_llm_session_save(c->s);
    if (cur) {
        janas_api_disk_put(c, cur, 0);
        janas_llm_saved_free(cur);
    }
    for (int32_t i = 0; i < c->n_kept; i++)
        janas_api_disk_put(c, c->kept[i].sv, c->kept[i].prefix);
    return JANAS_LLM_OK;
}

static void gib(char *b, size_t len, uint64_t bytes)
{
    double g = (double)bytes / (1 << 30);
    snprintf(b, len, g < 0.95 ? "%.2f GiB" : "%.1f GiB", g);
}

/* Appends to t (cap bytes, n used) what fmt says, as far as it fits. */
static void say(char *t, size_t cap, size_t *n, const char *fmt, ...)
    __attribute__((format(gnu_printf, 4, 5)));
static void say(char *t, size_t cap, size_t *n, const char *fmt, ...)
{
    if (*n >= cap - 1)
        return;
    va_list ap;
    va_start(ap, fmt);
    int k = vsnprintf(t + *n, cap - *n, fmt, ap);
    va_end(ap);
    if (k > 0)
        *n = *n + (size_t)k < cap - 1 ? *n + (size_t)k : cap - 1;
}

int32_t janas_llm_chat_keep_disk_note(janas_llm_chat *c, char *buf, int32_t cap,
                                      int32_t *len)
{
    if (!c || !buf || cap <= 0)
        return janas_api_fail(JANAS_LLM_EINVAL, "invalid argument");
    struct disk_news *w = &c->disk_news;
    char t[1024], a[32], b[32];
    size_t n = 0;
    t[0] = 0;
    if (w->taken) {
        gib(a, sizeof(a), w->taken_bytes);
        say(t, sizeof(t), &n,
            "%d conversation%s taken up from the disk: %llu tokens, %s in "
            "%.1f s",
            w->taken, w->taken > 1 ? "s" : "",
            (unsigned long long)w->taken_tokens, a, w->taken_s);
        if (w->spared_s > 0)
            say(t, sizeof(t), &n, "; read again they would take ~%.0f s",
                w->spared_s);
        say(t, sizeof(t), &n, "\n");
    }
    if (c->disk_dir && (w->written || w->over_day)) {
        char m[32];
        gib(a, sizeof(a), w->written_bytes);
        gib(b, sizeof(b), day_written(c));
        gib(m, sizeof(m), day_max(c));
        if (w->written)
            say(t, sizeof(t), &n,
                "kept on the disk for next time: %d conversation%s, %s; %s "
                "written today of %s",
                w->written, w->written == 1 ? "" : "s", a, b, m);
        else
            say(t, sizeof(t), &n, "not kept on the disk: %d conversation%s",
                w->over_day, w->over_day == 1 ? "" : "s");
        if (w->over_day && w->written)
            say(t, sizeof(t), &n, "; %d more not written", w->over_day);
        if (w->over_day)
            say(t, sizeof(t), &n, ", today's writes spent (%s of %s)", b, m);
        say(t, sizeof(t), &n, "\n");
    }
    if (c->disk_dir && w->cheap && !w->written)
        say(t, sizeof(t), &n,
            "not kept on the disk: %d conversation%s quicker read again than "
            "read back\n",
            w->cheap, w->cheap > 1 ? "s" : "");
    int32_t k = (int32_t)n < cap - 1 ? (int32_t)n : cap - 1;
    memcpy(buf, t, (size_t)k);
    buf[k] = 0;
    if (len)
        *len = k;
    memset(w, 0, sizeof(*w));
    return JANAS_LLM_OK;
}
