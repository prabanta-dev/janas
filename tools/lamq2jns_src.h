/* SPDX-License-Identifier: GPL-3.0-or-later
   Copyright (C) 2026 Maurizio Cammalleri */
/*
 * lamq2jns_src.h - what lamq2jns reads: the JSON of a LookAtMyQuant pack
 * (config.json, the metas, the safetensors headers), its safetensors files
 * mapped into memory, and the key/value section of GGUF's metadata a JNS
 * file keeps. Included by lamq2jns.c alone.
 */
#ifndef LAMQ2JNS_SRC_H
#define LAMQ2JNS_SRC_H

#include <fcntl.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>
#ifdef _WIN32
#include <io.h>
#include <windows.h>
#else
#include <sys/mman.h>
#endif

#include "llm/jns.h"

static _Noreturn void die(const char *fmt, ...)
    __attribute__((format(printf, 1, 2)));

static uint64_t align_up(uint64_t x, uint64_t a)
{
    return (x + a - 1) / a * a;
}

/* ---- JSON, enough for the pack's files: values found by key, never
   built into a tree ---- */

static const char *js_ws(const char *p)
{
    while (*p == ' ' || *p == '\n' || *p == '\r' || *p == '\t')
        p++;
    return p;
}

/* Past the value at p (a string, object, array or scalar); NULL if it is
   not one. */
static const char *js_skip(const char *p)
{
    p = js_ws(p);
    if (*p == '"') {
        for (p++; *p && *p != '"'; p++)
            if (*p == '\\' && p[1])
                p++;
        return *p ? p + 1 : NULL;
    }
    if (*p == '{' || *p == '[') {
        char close = *p == '{' ? '}' : ']';
        p = js_ws(p + 1);
        while (*p && *p != close) {
            if (close == '}') {
                p = js_skip(p); /* the key */
                if (!p || *(p = js_ws(p)) != ':')
                    return NULL;
                p++;
            }
            p = js_skip(p);
            if (!p)
                return NULL;
            p = js_ws(p);
            if (*p == ',')
                p = js_ws(p + 1);
            else if (*p != close)
                return NULL;
        }
        return *p ? p + 1 : NULL;
    }
    const char *s = p;
    while (*p && *p != ',' && *p != '}' && *p != ']' && *p != ' ' &&
           *p != '\n' && *p != '\r' && *p != '\t')
        p++;
    return p > s ? p : NULL;
}

/* The value of key in the object at obj (its own keys only, not those of
   the objects inside it), or NULL. */
static const char *js_get(const char *obj, const char *key)
{
    if (!obj || *(obj = js_ws(obj)) != '{')
        return NULL;
    size_t kn = strlen(key);
    const char *p = js_ws(obj + 1);
    while (*p == '"') {
        const char *k = p + 1, *ke = js_skip(p);
        if (!ke || *(p = js_ws(ke)) != ':')
            return NULL;
        const char *v = js_ws(p + 1);
        if ((size_t)(ke - 1 - k) == kn && !memcmp(k, key, kn))
            return v;
        if (!(p = js_skip(v)))
            return NULL;
        p = js_ws(p);
        if (*p != ',')
            return NULL;
        p = js_ws(p + 1);
    }
    return NULL;
}

/* Item i of the array at arr, or NULL. */
static const char *js_at(const char *arr, uint64_t i)
{
    if (!arr || *(arr = js_ws(arr)) != '[')
        return NULL;
    const char *p = js_ws(arr + 1);
    for (uint64_t k = 0; *p && *p != ']'; k++) {
        if (k == i)
            return p;
        if (!(p = js_skip(p)))
            return NULL;
        p = js_ws(p);
        if (*p == ',')
            p = js_ws(p + 1);
    }
    return NULL;
}

/* A string value without escapes into out; -1 if it is none. */
static int js_str(const char *v, char *out, size_t len)
{
    const char *e;
    if (!v || *v != '"' || !(e = js_skip(v)) || (size_t)(e - v - 2) >= len)
        return -1;
    memcpy(out, v + 1, (size_t)(e - v - 2));
    out[e - v - 2] = 0;
    return strchr(out, '\\') ? -1 : 0;
}

/* A number; -1 if the value is none. */
static int js_num(const char *v, double *out)
{
    char *e;
    if (!v)
        return -1;
    *out = strtod(v, &e);
    return e == v ? -1 : 0;
}

static uint64_t js_uint(const char *v, const char *what)
{
    double d;
    if (js_num(v, &d) != 0 || d < 0 || d > 9e15 || d != (double)(uint64_t)d)
        die("%s: not a count", what);
    return (uint64_t)d;
}

/* A whole text file, NUL-terminated. */
static char *read_text(const char *path)
{
    FILE *f = fopen(path, "rb");
    if (!f)
        die("cannot read %s", path);
    if (fseeko(f, 0, SEEK_END) != 0)
        die("cannot read %s", path);
    off_t n = ftello(f);
    if (n < 0 || n > (1 << 30) || fseeko(f, 0, SEEK_SET) != 0)
        die("cannot read %s", path);
    char *s = malloc((size_t)n + 1);
    if (!s || fread(s, 1, (size_t)n, f) != (size_t)n)
        die("cannot read %s", path);
    s[n] = 0;
    fclose(f);
    return s;
}

/* ---- safetensors: an 8-byte header length, a JSON header, the data;
   mapped, read where they are ---- */

struct st_file {
    char path[1024];
    uint8_t *map;
    uint64_t size;
    char *json;
    uint64_t data_start;
};

struct st_tensor {
    char dtype[8];
    int nd;
    uint64_t shape[4];
    uint64_t elems;
    const uint8_t *p;
    uint64_t bytes;
};

/* a whole file mapped to be read, or NULL: mmap, or Windows's views */
static void *map_ro(int fd, uint64_t size)
{
#ifdef _WIN32
    (void)size;
    HANDLE m = CreateFileMappingA((HANDLE)_get_osfhandle(fd), NULL,
                                  PAGE_READONLY, 0, 0, NULL);
    if (!m)
        return NULL;
    void *p = MapViewOfFile(m, FILE_MAP_READ, 0, 0, 0);
    CloseHandle(m);
    return p;
#else
    void *p = mmap(NULL, size, PROT_READ, MAP_SHARED, fd, 0);
    return p == MAP_FAILED ? NULL : p;
#endif
}

static void unmap_ro(void *p, uint64_t size)
{
#ifdef _WIN32
    (void)size;
    UnmapViewOfFile(p);
#else
    munmap(p, size);
#endif
}

static void st_open(struct st_file *s, const char *path)
{
    snprintf(s->path, sizeof(s->path), "%s", path);
    int fd = open(path, O_RDONLY | O_CLOEXEC);
    struct stat st;
    if (fd < 0 || fstat(fd, &st) != 0 || st.st_size < 8)
        die("cannot read %s", path);
    s->size = (uint64_t)st.st_size;
    s->map = map_ro(fd, s->size);
    close(fd);
    if (!s->map)
        die("cannot map %s", path);
    uint64_t n;
    memcpy(&n, s->map, 8);
    if (n > (1u << 28) || n + 8 > s->size)
        die("%s: not a safetensors file", path);
    s->json = malloc(n + 1);
    if (!s->json)
        die("out of memory");
    memcpy(s->json, s->map + 8, n);
    s->json[n] = 0;
    s->data_start = 8 + n;
}

static void st_close(struct st_file *s)
{
    if (s->map) {
        unmap_ro(s->map, s->size);
        free(s->json);
    }
    memset(s, 0, sizeof(*s));
}

static int dtype_size(const char *dt)
{
    if (!strcmp(dt, "U8") || !strcmp(dt, "I8"))
        return 1;
    if (!strcmp(dt, "F16") || !strcmp(dt, "BF16"))
        return 2;
    if (!strcmp(dt, "I32") || !strcmp(dt, "F32"))
        return 4;
    if (!strcmp(dt, "I64"))
        return 8;
    return 0;
}

/* Tensor name of s: 0, or -1 if it is not there. Its bytes are checked
   against its shape and the file. */
static int st_find(const struct st_file *s, const char *name,
                   struct st_tensor *t)
{
    const char *v = js_get(s->json, name);
    if (!v)
        return -1;
    const char *sh = js_get(v, "shape"), *of = js_get(v, "data_offsets");
    if (js_str(js_get(v, "dtype"), t->dtype, sizeof(t->dtype)) != 0 || !sh ||
        !of)
        die("%s: %s: a bad entry", s->path, name);
    t->nd = 0;
    t->elems = 1;
    for (const char *d; (d = js_at(sh, (uint64_t)t->nd));) {
        if (t->nd == 4)
            die("%s: %s: too many dimensions", s->path, name);
        t->shape[t->nd] = js_uint(d, name);
        t->elems *= t->shape[t->nd++];
    }
    uint64_t b = js_uint(js_at(of, 0), name), e = js_uint(js_at(of, 1), name);
    int sz = dtype_size(t->dtype);
    if (!sz || e < b || e - b != t->elems * (uint64_t)sz ||
        s->data_start + e > s->size)
        die("%s: %s: its bytes are not its shape's", s->path, name);
    t->p = s->map + s->data_start + b;
    t->bytes = e - b;
    return 0;
}

/* Like st_find, the tensor required, of this dtype and these dims (0: any
   length there; nd < 0: any number of dims). */
static void st_need(const struct st_file *s, const char *name, const char *dt,
                    int nd, uint64_t d0, uint64_t d1, uint64_t d2,
                    struct st_tensor *t)
{
    if (st_find(s, name, t) != 0)
        die("%s: no tensor %s", s->path, name);
    const uint64_t d[3] = {d0, d1, d2};
    if (strcmp(t->dtype, dt) != 0)
        die("%s: %s is %s, not %s", s->path, name, t->dtype, dt);
    if (nd >= 0) {
        if (t->nd != nd)
            die("%s: %s: %d dimensions, not %d", s->path, name, t->nd, nd);
        for (int i = 0; i < nd && i < 3; i++)
            if (d[i] && t->shape[i] != d[i])
                die("%s: %s: dimension %d is %llu, not %llu", s->path, name, i,
                    (unsigned long long)t->shape[i], (unsigned long long)d[i]);
    }
}

static float bf16_to_f32(const uint8_t *p, uint64_t i)
{
    uint16_t h;
    uint32_t u;
    float f;
    memcpy(&h, p + 2 * i, 2);
    u = (uint32_t)h << 16;
    memcpy(&f, &u, 4);
    return f;
}

static int64_t i64_at(const uint8_t *p, uint64_t i)
{
    int64_t v;
    memcpy(&v, p + 8 * i, 8);
    return v;
}

static int32_t i32_at(const uint8_t *p, uint64_t i)
{
    int32_t v;
    memcpy(&v, p + 4 * i, 4);
    return v;
}

/* ---- GGUF's metadata section, as a JNS keeps it: u64 count, then entries
   (u64 key length, key, u32 type, value) ---- */

struct kv {
    uint8_t *p;
    uint64_t bytes, count;
};

/* Bytes of a value of type t at p (end the limit); 0 if it is malformed. */
static uint64_t kv_value_bytes(const uint8_t *p, const uint8_t *end, uint32_t t,
                               int nested)
{
    static const uint8_t fixed[13] = {1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8};
    if (t > 12)
        return 0;
    if (fixed[t])
        return (uint64_t)(end - p) >= fixed[t] ? fixed[t] : 0;
    uint64_t n;
    if (end - p < 8)
        return 0;
    if (t == 8) {
        memcpy(&n, p, 8);
        return n <= (uint64_t)(end - p) - 8 ? 8 + n : 0;
    }
    /* an array: u32 type, u64 count, items */
    uint32_t et;
    if (nested || end - p < 12)
        return 0;
    memcpy(&et, p, 4);
    memcpy(&n, p + 4, 8);
    uint64_t at = 12;
    for (uint64_t i = 0; i < n; i++) {
        uint64_t b = kv_value_bytes(p + at, end, et, 1);
        if (!b)
            return 0;
        at += b;
    }
    return at;
}

/* Walks the section, checking it; the start of every entry is handed to fn
   (NULL: none). */
static void kv_walk(const struct kv *m,
                    void (*fn)(const uint8_t *entry, uint64_t bytes, void *),
                    void *arg)
{
    const uint8_t *p = m->p + 8, *end = m->p + m->bytes;
    for (uint64_t i = 0; i < m->count; i++) {
        uint64_t kl;
        uint32_t t;
        const uint8_t *e = p;
        if (end - p < 12 || (memcpy(&kl, p, 8), kl > (uint64_t)(end - p) - 12))
            die("the metadata is malformed (entry %llu)",
                (unsigned long long)i);
        p += 8 + kl;
        memcpy(&t, p, 4);
        p += 4;
        uint64_t vb = kv_value_bytes(p, end, t, 0);
        if (!vb)
            die("the metadata is malformed (entry %llu)",
                (unsigned long long)i);
        p += vb;
        if (fn)
            fn(e, (uint64_t)(p - e), arg);
    }
    if (p != end)
        die("the metadata has bytes past its entries");
}

/* The section from a .kv file (the section alone) or a JNS file. */
static void kv_load(struct kv *m, const char *path)
{
    FILE *f = fopen(path, "rb");
    char magic[8];
    if (!f || fread(magic, 1, 8, f) != 8)
        die("cannot read %s", path);
    uint64_t off = 0, bytes;
    if (!memcmp(magic, JANAS_JNS_MAGIC, 8)) {
        struct janas_jns_header h;
        if (fseeko(f, 0, SEEK_SET) != 0 || fread(&h, sizeof(h), 1, f) != 1)
            die("cannot read %s", path);
        if (strncmp(h.arch, "qwen4exp", sizeof(h.arch)))
            die("%s: not a qwen4exp model", path);
        off = h.metadata_offset;
        bytes = h.metadata_bytes;
    } else {
        if (fseeko(f, 0, SEEK_END) != 0)
            die("cannot read %s", path);
        bytes = (uint64_t)ftello(f);
    }
    if (bytes < 8 || bytes > (1u << 30))
        die("%s: no metadata", path);
    m->p = malloc(bytes);
    m->bytes = bytes;
    if (!m->p || fseeko(f, (off_t)off, SEEK_SET) != 0 ||
        fread(m->p, 1, bytes, f) != bytes)
        die("cannot read %s", path);
    fclose(f);
    memcpy(&m->count, m->p, 8);
    kv_walk(m, NULL, NULL);
}

/* The value of key: its type and where it starts; NULL if absent. */
static const uint8_t *kv_find(const struct kv *m, const char *key,
                              uint32_t *type)
{
    const uint8_t *p = m->p + 8;
    size_t kn = strlen(key);
    for (uint64_t i = 0; i < m->count; i++) {
        uint64_t kl;
        memcpy(&kl, p, 8);
        const uint8_t *k = p + 8;
        p += 8 + kl;
        memcpy(type, p, 4);
        p += 4;
        if (kl == kn && !memcmp(k, key, kn))
            return p;
        p += kv_value_bytes(p, m->p + m->bytes, *type, 0);
    }
    return NULL;
}

/* An integer of any of GGUF's widths at p, of type t, as an i64; 0 if t is
   no integer. */
static int kv_int_of(const uint8_t *p, uint32_t t, int64_t *out)
{
    uint8_t u8;
    uint16_t u16;
    uint32_t u32;
    switch (t) {
    case 0:
    case 7:
        *out = *p;
        return 1;
    case 1:
        memcpy(&u8, p, 1);
        *out = (int8_t)u8;
        return 1;
    case 2:
        memcpy(&u16, p, 2);
        *out = u16;
        return 1;
    case 3:
        memcpy(&u16, p, 2);
        *out = (int16_t)u16;
        return 1;
    case 4:
        memcpy(&u32, p, 4);
        *out = u32;
        return 1;
    case 5:
        memcpy(&u32, p, 4);
        *out = (int32_t)u32;
        return 1;
    case 10:
    case 11:
        memcpy(out, p, 8);
        return 1;
    }
    return 0;
}

static int64_t kv_int(const struct kv *m, const char *key)
{
    uint32_t t;
    int64_t v;
    const uint8_t *p = kv_find(m, key, &t);
    if (!p || !kv_int_of(p, t, &v))
        die("metadata %s missing, or not an integer", key);
    return v;
}

static double kv_float(const struct kv *m, const char *key)
{
    uint32_t t;
    const uint8_t *p = kv_find(m, key, &t);
    float f;
    double d;
    if (p && t == 6) {
        memcpy(&f, p, 4);
        return f;
    }
    if (p && t == 12) {
        memcpy(&d, p, 8);
        return d;
    }
    die("metadata %s missing, or not a number", key);
}

/* Item i of an array of integers, and its length in *n; dies if not. */
static int64_t kv_int_at(const struct kv *m, const char *key, uint64_t i,
                         uint64_t *n)
{
    uint32_t t, et;
    const uint8_t *p = kv_find(m, key, &t);
    if (!p || t != 9)
        die("metadata %s missing, or not an array", key);
    memcpy(&et, p, 4);
    memcpy(n, p + 4, 8);
    uint64_t w = kv_value_bytes(p + 12, m->p + m->bytes, et, 1);
    int64_t v;
    if (i >= *n || !w || !kv_int_of(p + 12 + i * w, et, &v))
        die("metadata %s: no integer item %llu", key, (unsigned long long)i);
    return v;
}

/* The length of an array (of anything); dies if the key is none. */
static uint64_t kv_array_len(const struct kv *m, const char *key)
{
    uint32_t t;
    uint64_t n;
    const uint8_t *p = kv_find(m, key, &t);
    if (!p || t != 9)
        die("metadata %s missing, or not an array", key);
    memcpy(&n, p + 4, 8);
    return n;
}

#endif
