/* SPDX-License-Identifier: GPL-3.0-or-later
   Copyright (C) 2026 Maurizio Cammalleri */
/*
 * jns.c - reader and validator of the Janas-LLM model file (see jns.h).
 */
#define _GNU_SOURCE
#include "jns.h"
#include "jns_gguf.h"
#include "common/io_chunk.h"

#include <errno.h>
#include <fcntl.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

/* Largest header + tables prefix the reader accepts, to bound allocations. */
#define MAX_TABLES_BYTES ((uint64_t)256 << 20)

uint64_t janas_fnv1a(const void *data, size_t n, uint64_t h)
{
    const uint8_t *p = data;
    for (size_t i = 0; i < n; i++) {
        h ^= p[i];
        h *= 0x100000001b3ull;
    }
    return h;
}

static uint32_t crc_table[256];

/* Filled before main, so concurrent readers never race with the writer. */
__attribute__((constructor)) static void crc_table_init(void)
{
    for (uint32_t i = 0; i < 256; i++) {
        uint32_t c = i;
        for (int k = 0; k < 8; k++)
            c = c & 1 ? 0xedb88320u ^ (c >> 1) : c >> 1;
        crc_table[i] = c;
    }
}

uint32_t janas_crc32(uint32_t crc, const void *data, size_t n)
{
    const uint8_t *p = data;
    crc = ~crc;
    for (size_t i = 0; i < n; i++)
        crc = crc_table[(crc ^ p[i]) & 0xff] ^ (crc >> 8);
    return ~crc;
}

static int fail(char *err, size_t err_len, const char *fmt, ...)
{
    if (err && err_len) {
        va_list ap;
        va_start(ap, fmt);
        vsnprintf(err, err_len, fmt, ap);
        va_end(ap);
    }
    return -1;
}

/* Block size in weights and bytes per block of a ggml type; 0 if unknown. */
static int type_geometry(uint32_t type, uint64_t *blck, uint64_t *size)
{
    static const struct {
        uint32_t type;
        uint32_t blck, size;
    } t[] = {
        {0, 1, 4},      /* F32 */
        {1, 1, 2},      /* F16 */
        {2, 32, 18},    /* Q4_0 */
        {3, 32, 20},    /* Q4_1 */
        {6, 32, 22},    /* Q5_0 */
        {7, 32, 24},    /* Q5_1 */
        {8, 32, 34},    /* Q8_0 */
        {10, 256, 84},  /* Q2_K */
        {11, 256, 110}, /* Q3_K */
        {12, 256, 144}, /* Q4_K */
        {13, 256, 176}, /* Q5_K */
        {14, 256, 210}, /* Q6_K */
        {214, 256, 82}, /* Q6_K_P, the base plane and the scales */
        {215, 256, 82}, /* Q6_K_PN, the same by neuron */
        {15, 256, 292}, /* Q8_K */
        {20, 32, 18},   /* IQ4_NL */
        {21, 256, 110}, /* IQ3_S */
        {23, 256, 136}, /* IQ4_XS */
        {30, 1, 2},     /* BF16 */
        {39, 32, 17},   /* MXFP4 */
        {40, 64, 36},   /* NVFP4 */
        {42, 64, 18},   /* Q2_0 */
        {143, 128, 28}, /* PTQ1_0 */
        {216, 128, 28}, /* PTQ1_P, Janas' panels of PTQ1_0 */
        {18, 256, 98},  /* IQ3_XXS */
        {16, 256, 66},  /* IQ2_XXS */
        {17, 256, 74},  /* IQ2_XS */
        {22, 256, 82},  /* IQ2_S */
        {29, 256, 56},  /* IQ1_M */
        {19, 256, 50},  /* IQ1_S */
        {26, 1, 4},     /* I32, DeepSeek-V4's token-to-expert tables */
    };
    for (size_t i = 0; i < sizeof(t) / sizeof(t[0]); i++)
        if (t[i].type == type) {
            *blck = t[i].blck;
            *size = t[i].size;
            return 1;
        }
    return 0;
}

/* [off, off + len) lies inside [lo, hi), without overflow. */
static int inside(uint64_t off, uint64_t len, uint64_t lo, uint64_t hi)
{
    uint64_t end;
    if (__builtin_add_overflow(off, len, &end))
        return 0;
    return off >= lo && end <= hi;
}

/* Bytes of an array of n entries of size sz, or 0 on overflow. */
static uint64_t array_bytes(uint64_t n, uint64_t sz)
{
    uint64_t r;
    return __builtin_mul_overflow(n, sz, &r) ? 0 : r;
}

/* GGUF value types */
enum {
    GG_U8 = 0,
    GG_I8,
    GG_U16,
    GG_I16,
    GG_U32,
    GG_I32,
    GG_F32,
    GG_BOOL,
    GG_STRING,
    GG_ARRAY,
    GG_U64,
    GG_I64,
    GG_F64
};

static uint64_t scalar_size(uint32_t t)
{
    switch (t) {
    case GG_U8:
    case GG_I8:
    case GG_BOOL:
        return 1;
    case GG_U16:
    case GG_I16:
        return 2;
    case GG_U32:
    case GG_I32:
    case GG_F32:
        return 4;
    case GG_U64:
    case GG_I64:
    case GG_F64:
        return 8;
    default:
        return 0;
    }
}

/* Reads a u64 at *pos if it fits before end. */
static int take_u64(const uint8_t *m, uint64_t *pos, uint64_t end, uint64_t *v)
{
    if (end - *pos < 8)
        return 0;
    memcpy(v, m + *pos, 8);
    *pos += 8;
    return 1;
}

static int take_u32(const uint8_t *m, uint64_t *pos, uint64_t end, uint32_t *v)
{
    if (end - *pos < 4)
        return 0;
    memcpy(v, m + *pos, 4);
    *pos += 4;
    return 1;
}

/* Skips a string (u64 length + bytes); returns 0 if it does not fit. */
static int skip_string(const uint8_t *m, uint64_t *pos, uint64_t end)
{
    uint64_t n;
    if (!take_u64(m, pos, end, &n) || n > end - *pos)
        return 0;
    *pos += n;
    return 1;
}

/* Skips one value of type t; arrays of arrays are refused. */
static int skip_value(const uint8_t *m, uint64_t *pos, uint64_t end, uint32_t t,
                      int in_array)
{
    uint64_t sz = scalar_size(t);
    if (sz) {
        if (end - *pos < sz)
            return 0;
        *pos += sz;
        return 1;
    }
    if (t == GG_STRING)
        return skip_string(m, pos, end);
    if (t == GG_ARRAY && !in_array) {
        uint32_t et;
        uint64_t n, bytes;
        if (!take_u32(m, pos, end, &et) || !take_u64(m, pos, end, &n))
            return 0;
        sz = scalar_size(et);
        if (sz) {
            if (__builtin_mul_overflow(n, sz, &bytes) || bytes > end - *pos)
                return 0;
            *pos += bytes;
            return 1;
        }
        if (et != GG_STRING || n > end - *pos) /* each string >= 8 bytes */
            return 0;
        for (uint64_t i = 0; i < n; i++)
            if (!skip_string(m, pos, end))
                return 0;
        return 1;
    }
    return 0;
}

/* Walks every entry; 0 if the region is well formed and fully used. */
static int check_metadata(const uint8_t *m, uint64_t bytes)
{
    uint64_t pos = 0, n;
    if (!take_u64(m, &pos, bytes, &n) || n > bytes / 13)
        return 0;
    for (uint64_t i = 0; i < n; i++) {
        uint32_t t;
        if (!skip_string(m, &pos, bytes) || !take_u32(m, &pos, bytes, &t) ||
            !skip_value(m, &pos, bytes, t, 0))
            return 0;
    }
    return pos == bytes; /* fully used, as said: trailing bytes passed (A9) */
}

/* Finds a key; on success *type and *pos (start of the value) are set. */
static int find_key(const struct janas_jns *j, const char *key, uint32_t *type,
                    uint64_t *pos)
{
    const uint8_t *m = j->metadata;
    uint64_t end = j->h.metadata_bytes, p = 0, n, klen;
    size_t want = strlen(key);
    if (!m || !take_u64(m, &p, end, &n))
        return 0;
    for (uint64_t i = 0; i < n; i++) {
        if (!take_u64(m, &p, end, &klen) || klen > end - p)
            return 0;
        int match = klen == want && memcmp(m + p, key, want) == 0;
        p += klen;
        if (!take_u32(m, &p, end, type))
            return 0;
        if (match) {
            *pos = p;
            return 1;
        }
        if (!skip_value(m, &p, end, *type, 0))
            return 0;
    }
    return 0;
}

int janas_jns_meta_u32(const struct janas_jns *j, const char *key,
                       uint32_t *out)
{
    uint32_t t;
    uint64_t p;
    if (!find_key(j, key, &t, &p))
        return -1;
    const uint8_t *v = j->metadata + p;
    uint64_t x = 0;
    switch (t) {
    case GG_U8:
    case GG_BOOL:
        x = v[0];
        break;
    case GG_U16: {
        uint16_t y;
        memcpy(&y, v, 2);
        x = y;
        break;
    }
    case GG_U32:
    case GG_I32: {
        uint32_t y;
        memcpy(&y, v, 4);
        x = y;
        break;
    }
    case GG_U64:
    case GG_I64:
        memcpy(&x, v, 8);
        break;
    default:
        return -1;
    }
    if (x > UINT32_MAX)
        return -1;
    *out = (uint32_t)x;
    return 0;
}

int janas_jns_meta_f32(const struct janas_jns *j, const char *key, float *out)
{
    uint32_t t;
    uint64_t p;
    if (!find_key(j, key, &t, &p))
        return -1;
    if (t == GG_F32) {
        memcpy(out, j->metadata + p, 4);
        return 0;
    }
    if (t == GG_F64) {
        double d;
        memcpy(&d, j->metadata + p, 8);
        *out = (float)d;
        return 0;
    }
    return -1;
}

int janas_jns_meta_strings(const struct janas_jns *j, const char *key,
                           uint64_t *count, const uint8_t **data)
{
    uint32_t t, et;
    uint64_t p;
    if (!find_key(j, key, &t, &p) || t != GG_ARRAY)
        return -1;
    /* validated at open: element type, count, then the elements */
    memcpy(&et, j->metadata + p, 4);
    if (et != GG_STRING)
        return -1;
    memcpy(count, j->metadata + p + 4, 8);
    *data = j->metadata + p + 12;
    return 0;
}

int janas_jns_meta_ints(const struct janas_jns *j, const char *key,
                        uint64_t *count, const int32_t **data)
{
    uint32_t t, et;
    uint64_t p;
    if (!find_key(j, key, &t, &p) || t != GG_ARRAY)
        return -1;
    memcpy(&et, j->metadata + p, 4);
    if (et != GG_I32 && et != GG_U32)
        return -1;
    memcpy(count, j->metadata + p + 4, 8);
    *data = (const int32_t *)(const void *)(j->metadata + p + 12);
    return 0;
}

int janas_jns_meta_floats(const struct janas_jns *j, const char *key,
                          uint64_t *count, const uint8_t **data)
{
    uint32_t t, et;
    uint64_t p;
    if (!find_key(j, key, &t, &p) || t != GG_ARRAY)
        return -1;
    memcpy(&et, j->metadata + p, 4);
    if (et != GG_F32)
        return -1;
    memcpy(count, j->metadata + p + 4, 8);
    *data = j->metadata + p + 12;
    return 0;
}

int janas_jns_meta_uint_at(const struct janas_jns *j, const char *key,
                           uint64_t i, uint64_t *out, uint64_t *count)
{
    uint32_t t, et;
    uint64_t p, n;
    if (!find_key(j, key, &t, &p) || t != GG_ARRAY)
        return -1;
    memcpy(&et, j->metadata + p, 4);
    memcpy(&n, j->metadata + p + 4, 8);
    uint64_t sz = et == GG_U8 || et == GG_I8     ? 1
                  : et == GG_U16 || et == GG_I16 ? 2
                  : et == GG_U32 || et == GG_I32 ? 4
                  : et == GG_U64 || et == GG_I64 ? 8
                                                 : 0;
    if (!sz || i >= n)
        return -1;
    const uint8_t *e = j->metadata + p + 12 + i * sz; /* validated at open */
    uint64_t v = 0;
    memcpy(&v, e, sz); /* little-endian, as the file */
    if ((et == GG_I8 || et == GG_I16 || et == GG_I32) && (e[sz - 1] & 0x80))
        v |= ~0ull << (8 * sz); /* sign-extended */
    *out = v;
    if (count)
        *count = n;
    return 0;
}

int janas_jns_meta_bytes(const struct janas_jns *j, const char *key,
                         uint64_t *count, const uint8_t **data)
{
    uint32_t t, et;
    uint64_t p;
    if (!find_key(j, key, &t, &p) || t != GG_ARRAY)
        return -1;
    memcpy(&et, j->metadata + p, 4);
    if (et != GG_BOOL && et != GG_U8 && et != GG_I8)
        return -1;
    memcpy(count, j->metadata + p + 4, 8);
    *data = j->metadata + p + 12;
    return 0;
}

int janas_jns_meta_str(const struct janas_jns *j, const char *key, char *out,
                       size_t len)
{
    uint32_t t;
    uint64_t p, n;
    if (len == 0 || !find_key(j, key, &t, &p) || t != GG_STRING)
        return -1;
    memcpy(&n, j->metadata + p, 8);
    size_t c = n < len - 1 ? (size_t)n : len - 1;
    memcpy(out, j->metadata + p + 8, c);
    out[c] = 0;
    return 0;
}

uint32_t janas_jns_loops(const struct janas_jns *j)
{
    char key[64];
    uint32_t loops = 1;
    snprintf(key, sizeof key, "%.32s.num_loops", j->h.arch);
    if (janas_jns_meta_u32(j, key, &loops) != 0 || loops < 1 || loops > 64)
        return 1;
    return loops;
}

int janas_jns_loop(struct janas_jns *j)
{
    uint32_t loops = janas_jns_loops(j), nl = j->h.n_layer, ne = j->h.n_expert;
    if (loops < 2 || j->loop_layers || !nl)
        return 0;
    size_t lb = (size_t)nl * sizeof(*j->layers), eb = (size_t)nl * ne * 8;
    struct janas_jns_layer *layers = realloc(j->layers, lb * loops);
    if (layers)
        j->layers = layers;
    uint64_t *off = realloc(j->expert_offset, eb * loops);
    if (off)
        j->expert_offset = off;
    uint64_t *sum = realloc(j->expert_sum, eb * loops);
    if (sum)
        j->expert_sum = sum;
    if (!layers || !off || !sum)
        return -1;
    for (uint32_t k = 1; k < loops; k++) {
        memcpy((uint8_t *)j->layers + k * lb, j->layers, lb);
        memcpy((uint8_t *)j->expert_offset + k * eb, j->expert_offset, eb);
        memcpy((uint8_t *)j->expert_sum + k * eb, j->expert_sum, eb);
    }
    j->loop_layers = nl;
    j->loop_first = 0;
    j->loop_times = loops;
    j->h.n_layer = nl * loops;
    return 0;
}

uint32_t janas_jns_file_layer(const struct janas_jns *j, uint32_t l)
{
    if (!j->loop_layers || l < j->loop_first)
        return l;
    uint32_t r = l - j->loop_first;
    if (r < j->loop_layers * j->loop_times)
        return j->loop_first + r % j->loop_layers;
    return l - j->loop_layers * (j->loop_times - 1);
}

int janas_jns_loop_span(struct janas_jns *j, uint32_t first, uint32_t count,
                        uint32_t times)
{
    uint32_t nl = j->h.n_layer, ne = j->h.n_expert;
    if (j->loop_layers || !count || !times || times > 64 || first > nl ||
        count > nl - first)
        return -1;
    if (times == 1)
        return 0;
    uint32_t shown = nl + count * (times - 1);
    size_t eb = (size_t)ne * 8;
    struct janas_jns_layer *layers = malloc((size_t)shown * sizeof(*layers));
    size_t tb = shown * eb > 0 ? shown * eb : 1;
    uint64_t *off = malloc(tb);
    uint64_t *sum = malloc(tb);
    if (!layers || !off || !sum) {
        free(layers);
        free(off);
        free(sum);
        return -1;
    }
    for (uint32_t l = 0; l < shown; l++) {
        uint32_t r = l - first;
        uint32_t p = l < first           ? l
                     : r < count * times ? first + r % count
                                         : l - count * (times - 1);
        layers[l] = j->layers[p];
        memcpy((uint8_t *)off + l * eb, (uint8_t *)j->expert_offset + p * eb,
               eb);
        memcpy((uint8_t *)sum + l * eb, (uint8_t *)j->expert_sum + p * eb, eb);
    }
    free(j->layers);
    free(j->expert_offset);
    free(j->expert_sum);
    j->layers = layers;
    j->expert_offset = off;
    j->expert_sum = sum;
    j->loop_layers = count;
    j->loop_first = first;
    j->loop_times = times;
    j->h.n_layer = shown;
    return 0;
}

/* "blk.<l>.rest" of a looped handle as the file names it: l modulo the
   file's layers. into, or name itself where there is nothing to change. */
static const char *loop_name(const struct janas_jns *j, const char *name,
                             char *into, size_t len)
{
    if (!j->loop_layers || strncmp(name, "blk.", 4) != 0)
        return name;
    char *end;
    unsigned long l = strtoul(name + 4, &end, 10);
    if (end == name + 4 || *end != '.' || l > UINT32_MAX)
        return name;
    uint32_t p = janas_jns_file_layer(j, (uint32_t)l);
    if (p == l)
        return name;
    snprintf(into, len, "blk.%u%s", p, end);
    return into;
}

const struct janas_jns_tensor *janas_jns_tensor(const struct janas_jns *j,
                                                const char *name)
{
    char folded[sizeof(j->tensors[0].name)];
    name = loop_name(j, name, folded, sizeof folded);
    for (uint64_t t = 0; t < j->h.n_tensor; t++)
        if (strcmp(j->tensors[t].name, name) == 0)
            return &j->tensors[t];
    return NULL;
}

int janas_jns_parse(const uint8_t *image, size_t bytes, uint64_t file_bytes,
                    struct janas_jns *out, char *err, size_t err_len)
{
    return janas_jns_parse_aligned(image, bytes, file_bytes, out, err, err_len,
                                   256);
}

int janas_jns_parse_aligned(const uint8_t *image, size_t bytes,
                            uint64_t file_bytes, struct janas_jns *out,
                            char *err, size_t err_len, uint64_t malign)
{
    if (malign == 0)
        malign = 256;
    memset(out, 0, sizeof(*out));
    out->fd = -1;
    struct janas_jns_header *h = &out->h;

    if (bytes < JANAS_JNS_ALIGN)
        return fail(err, err_len, "file shorter than the header");
    memcpy(h, image, sizeof(*h));
    if (memcmp(h->magic, JANAS_JNS_MAGIC, 8) != 0)
        return fail(err, err_len, "not a JNS file");
    if (h->version != JANAS_JNS_VERSION && h->version != 2)
        return fail(err, err_len, "unsupported JNS version %u", h->version);
    if (h->header_bytes != JANAS_JNS_ALIGN || h->file_bytes != file_bytes)
        return fail(err, err_len, "header size or file size mismatch");

    struct janas_jns_header zeroed = *h;
    zeroed.header_checksum = 0;
    if (janas_fnv1a(&zeroed, sizeof(zeroed), JANAS_FNV_INIT) !=
        h->header_checksum)
        return fail(err, err_len, "header checksum mismatch");

    /* no layers and no experts: a file of resident tensors only (the
       vision encoder of tools/hf2jns_vision.c) */
    int resident_only =
        h->n_layer == 0 && h->n_expert == 0 && h->n_expert_used == 0;
    if ((!resident_only &&
         (h->n_layer < 1 || h->n_layer > JANAS_JNS_MAX_LAYERS ||
          h->n_expert < 1 || h->n_expert > JANAS_JNS_MAX_EXPERTS ||
          h->n_expert_used < 1 || h->n_expert_used > h->n_expert)) ||
        h->n_tensor > JANAS_JNS_MAX_TENSORS)
        return fail(err, err_len, "model dimensions out of range");

    /* tables: all inside the in-memory image, in file order */
    uint64_t n_slots = (uint64_t)h->n_layer * h->n_expert; /* < 2^22 */
    /* the table as the file holds it: version 2 has no levels or planes */
    size_t layer_entry = h->version == 2 ? sizeof(struct janas_jns_layer_v2)
                                         : sizeof(struct janas_jns_layer);
    uint64_t layer_len = array_bytes(h->n_layer, layer_entry);
    uint64_t slot_len = array_bytes(n_slots, sizeof(uint64_t));
    uint64_t dir_len =
        array_bytes(h->n_tensor, sizeof(struct janas_jns_tensor));
    if (!inside(h->layer_table_offset, layer_len, JANAS_JNS_ALIGN, bytes) ||
        !inside(h->expert_table_offset, slot_len, JANAS_JNS_ALIGN, bytes) ||
        !inside(h->expert_sums_offset, slot_len, JANAS_JNS_ALIGN, bytes) ||
        !inside(h->tensor_dir_offset, dir_len, JANAS_JNS_ALIGN, bytes) ||
        h->expert_table_offset < h->layer_table_offset + layer_len ||
        h->expert_sums_offset < h->expert_table_offset + slot_len ||
        h->tensor_dir_offset < h->expert_sums_offset + slot_len)
        return fail(err, err_len, "tables outside the header area");

    uint64_t sum = JANAS_FNV_INIT;
    sum = janas_fnv1a(image + h->layer_table_offset, layer_len, sum);
    sum = janas_fnv1a(image + h->expert_table_offset, slot_len, sum);
    sum = janas_fnv1a(image + h->expert_sums_offset, slot_len, sum);
    sum = janas_fnv1a(image + h->tensor_dir_offset, dir_len, sum);
    if (sum != h->tables_checksum)
        return fail(err, err_len, "table checksum mismatch");

    /* metadata: after the tables, inside the image */
    if (!inside(h->metadata_offset, h->metadata_bytes, JANAS_JNS_ALIGN,
                bytes) ||
        h->metadata_offset < h->tensor_dir_offset + dir_len ||
        h->metadata_bytes < 8 ||
        janas_crc32(0, image + h->metadata_offset, h->metadata_bytes) !=
            h->metadata_checksum ||
        !check_metadata(image + h->metadata_offset, h->metadata_bytes))
        return fail(err, err_len, "bad metadata region");

    /* data regions */
    if (h->resident_offset % JANAS_JNS_ALIGN ||
        h->experts_offset % JANAS_JNS_ALIGN ||
        !inside(h->resident_offset, h->resident_bytes, bytes, file_bytes) ||
        !inside(h->experts_offset, h->experts_bytes, h->resident_offset,
                file_bytes) ||
        h->experts_offset < h->resident_offset + h->resident_bytes)
        return fail(err, err_len, "data regions out of place");

    uint64_t lb = array_bytes(h->n_layer, sizeof(*out->layers));
    out->layers = malloc(lb ? lb : 1);
    out->expert_offset = malloc(slot_len ? slot_len : 1);
    out->expert_sum = malloc(slot_len ? slot_len : 1);
    out->tensors = malloc(dir_len ? dir_len : 1);
    out->metadata = malloc(h->metadata_bytes);
    if (!out->layers || !out->expert_offset || !out->expert_sum ||
        !out->tensors || !out->metadata) {
        janas_jns_close(out);
        return fail(err, err_len, "out of memory");
    }
    if (h->version == 2) {
        for (uint32_t l = 0; l < h->n_layer; l++) {
            struct janas_jns_layer_v2 v2;
            memcpy(&v2, image + h->layer_table_offset + (size_t)l * layer_entry,
                   sizeof(v2));
            struct janas_jns_layer *ly = &out->layers[l];
            memset(ly, 0, sizeof(*ly));
            ly->slot_bytes = v2.slot_bytes;
            for (int i = 0; i < 3; i++) {
                ly->level_bytes[i] = v2.slot_bytes;
                ly->m[i] = v2.m[i];
            }
        }
    } else {
        memcpy(out->layers, image + h->layer_table_offset, layer_len);
        /* hf2jns_mtp before issue #6 wrote version 3 layers with the levels
           left at zero: never a valid value, so read as what it wrote, a
           slot with no planes whose levels are all of it */
        for (uint32_t l = 0; l < h->n_layer; l++) {
            struct janas_jns_layer *ly = &out->layers[l];
            if (!ly->level_bytes[0] && !ly->level_bytes[1] &&
                !ly->level_bytes[2] && !ly->plane[0].type &&
                !ly->plane[1].type) {
                for (int i = 0; i < 3; i++)
                    ly->level_bytes[i] = ly->slot_bytes;
                out->zero_levels++;
            }
        }
    }
    memcpy(out->expert_offset, image + h->expert_table_offset, slot_len);
    memcpy(out->expert_sum, image + h->expert_sums_offset, slot_len);
    memcpy(out->tensors, image + h->tensor_dir_offset, dir_len);
    memcpy(out->metadata, image + h->metadata_offset, h->metadata_bytes);

    uint64_t experts_end = h->experts_offset + h->experts_bytes;
    for (uint32_t l = 0; l < h->n_layer; l++) {
        const struct janas_jns_layer *ly = &out->layers[l];
        /* a layer without experts (nemotron_h_moe's Mamba-2 and attention
           layers): an empty slot, no matrices, every expert absent */
        if (ly->slot_bytes == 0) {
            static const struct janas_jns_layer none;
            int empty = memcmp(ly, &none, sizeof(none)) == 0;
            for (uint32_t e = 0; empty && e < h->n_expert; e++)
                empty = out->expert_offset[(size_t)l * h->n_expert + e] == 0 &&
                        out->expert_sum[(size_t)l * h->n_expert + e] == 0;
            if (!empty) {
                janas_jns_close(out);
                return fail(err, err_len, "layer %u: bad empty slot", l);
            }
            continue;
        }
        if (ly->slot_bytes % JANAS_JNS_ALIGN) {
            janas_jns_close(out);
            return fail(err, err_len, "layer %u: bad slot size", l);
        }
        for (int m = 0; m < 3; m++) {
            const struct janas_jns_matrix *mx = &ly->m[m];
            uint64_t blck, size, row_bytes, total;
            static const struct janas_jns_matrix no_matrix;
            /* no gate (nemotron_h_moe's experts: relu^2 on up alone); no up
               where gate and up are one LookAtMyQuant matrix (lamq.h) */
            if ((m == JANAS_JNS_GATE ||
                 (m == JANAS_JNS_UP &&
                  ly->m[JANAS_JNS_GATE].type == JANAS_JNS_LAMQ)) &&
                memcmp(mx, &no_matrix, sizeof(*mx)) == 0)
                continue;
            /* a LookAtMyQuant blob: its own sizes, checked where it is read
               (janas_lamq_check) */
            if (mx->type == JANAS_JNS_LAMQ) {
                if (mx->rows == 0 || mx->cols == 0 || mx->bytes < 64 ||
                    mx->offset % 256 ||
                    !inside(mx->offset, mx->bytes, 0, ly->slot_bytes)) {
                    janas_jns_close(out);
                    return fail(err, err_len, "layer %u matrix %d: bad blob", l,
                                m);
                }
                continue;
            }
            /* PTQ1_P's panels hold 8 rows: its products advance by whole
               panels, and other rows read and wrote past the matrix */
            if (!type_geometry(mx->type, &blck, &size) || mx->rows == 0 ||
                (mx->type == 216 && mx->rows % 8) || mx->cols == 0 ||
                mx->cols % blck ||
                __builtin_mul_overflow(mx->cols / blck, size, &row_bytes) ||
                __builtin_mul_overflow(row_bytes, mx->rows, &total) ||
                /* by neuron: a float per output channel first */
                __builtin_add_overflow(
                    total, mx->type == 215 ? (uint64_t)mx->cols * 4 : 0,
                    &total) ||
                total != mx->bytes || mx->offset % malign ||
                !inside(mx->offset, mx->bytes, 0, ly->slot_bytes)) {
                janas_jns_close(out);
                return fail(err, err_len, "layer %u matrix %d: bad geometry", l,
                            m);
            }
        }
        /* levels: growing prefixes of the slot, the last the whole slot */
        if (ly->level_bytes[2] != ly->slot_bytes ||
            ly->level_bytes[0] % JANAS_JNS_ALIGN ||
            ly->level_bytes[1] % JANAS_JNS_ALIGN ||
            ly->level_bytes[0] > ly->level_bytes[1] ||
            ly->level_bytes[1] > ly->level_bytes[2]) {
            janas_jns_close(out);
            return fail(err, err_len, "layer %u: bad levels", l);
        }
        for (int m = 0; m < 3; m++)
            if (!inside(ly->m[m].offset, ly->m[m].bytes, 0,
                        ly->level_bytes[0])) {
                janas_jns_close(out);
                return fail(err, err_len, "layer %u: matrix %d past level 1", l,
                            m);
            }
        for (int m = 0; m < 2; m++) {
            const struct janas_jns_matrix *px = &ly->plane[m];
            if (px->type == 0) { /* no planes: the levels must be one */
                if (px->rows || px->cols || px->bytes ||
                    ly->level_bytes[m] != ly->slot_bytes) {
                    janas_jns_close(out);
                    return fail(err, err_len, "layer %u: bad plane %d", l, m);
                }
                continue;
            }
            uint64_t total;
            /* a bare plane: 64 bytes per 256 weights, no scales */
            if ((ly->m[JANAS_JNS_DOWN].type != 214 &&
                 ly->m[JANAS_JNS_DOWN].type != 215) ||
                px->type != ly->m[JANAS_JNS_DOWN].type ||
                px->rows != ly->m[JANAS_JNS_DOWN].rows ||
                px->cols != ly->m[JANAS_JNS_DOWN].cols || px->cols % 256 ||
                __builtin_mul_overflow((uint64_t)px->rows * (px->cols / 256),
                                       64, &total) ||
                total != px->bytes || px->offset % 256 ||
                !inside(px->offset, px->bytes, ly->level_bytes[m],
                        ly->level_bytes[m + 1])) {
                janas_jns_close(out);
                return fail(err, err_len, "layer %u: bad plane %d", l, m);
            }
        }
        for (uint32_t e = 0; e < h->n_expert; e++) {
            size_t at = (size_t)l * h->n_expert + e;
            uint64_t off = out->expert_offset[at];
            /* absent: past the layer's own experts, a tail of them, each
               with a zero checksum (gguf2jns) */
            if (off == 0 && out->expert_sum[at] == 0 &&
                (e + 1 == h->n_expert || out->expert_offset[at + 1] == 0))
                continue;
            uint64_t own = janas_jns_expert_bytes(out, l, e, 3);
            if (off % JANAS_JNS_ALIGN || own > ly->slot_bytes ||
                !inside(off, own, h->experts_offset, experts_end)) {
                janas_jns_close(out);
                return fail(err, err_len, "layer %u expert %u: bad offset", l,
                            e);
            }
        }
    }
    for (uint64_t t = 0; t < h->n_tensor; t++) {
        const struct janas_jns_tensor *tn = &out->tensors[t];
        uint64_t blck, size, rows = 1, want = 0;
        int dims_ok = tn->n_dims >= 1 && tn->n_dims <= 4;
        /* the bytes are what the shape says: the readers trust the dims */
        for (uint32_t d = 1; dims_ok && d < tn->n_dims; d++)
            dims_ok = tn->dims[d] > 0 &&
                      !__builtin_mul_overflow(rows, tn->dims[d], &rows);
        /* and the dims past them nothing (0 or 1): a reader taking dims[1]
           of a vector reads no rows it does not have */
        for (uint32_t d = tn->n_dims; dims_ok && d < 4; d++)
            dims_ok = tn->dims[d] <= 1;
        /* LookAtMyQuant's blobs (lamq.h) carry their own sizes, checked
           where they are read */
        if (tn->type >= JANAS_JNS_LAMQ && tn->type <= JANAS_JNS_LAMQ + 2 &&
            memchr(tn->name, 0, sizeof(tn->name)) != NULL && dims_ok &&
            tn->dims[0] > 0 && tn->bytes >= 64 &&
            inside(tn->offset, tn->bytes, h->resident_offset,
                   h->resident_offset + h->resident_bytes))
            continue;
        if (memchr(tn->name, 0, sizeof(tn->name)) == NULL || !dims_ok ||
            !type_geometry(tn->type, &blck, &size) || tn->dims[0] == 0 ||
            (tn->type == 216 && rows % 8) || tn->dims[0] % blck ||
            __builtin_mul_overflow(tn->dims[0] / blck, size, &want) ||
            __builtin_mul_overflow(want, rows, &want) || want != tn->bytes ||
            !inside(tn->offset, tn->bytes, h->resident_offset,
                    h->resident_offset + h->resident_bytes)) {
            janas_jns_close(out);
            return fail(err, err_len, "tensor %llu: bad entry",
                        (unsigned long long)t);
        }
    }
    return 0;
}

int janas_jns_open(const char *path, struct janas_jns *out, char *err,
                   size_t err_len)
{
    memset(out, 0, sizeof(*out));
    out->fd = -1;
    /* a GGUF: read as the JNS the converter would write from it, in the
       layout that reads its experts' pages straight into their slots */
    /* "<file.gguf>#mtp": the MTP block that GGUF keeps as its last one */
    size_t pl = strlen(path);
    if (pl > 9 && !strcmp(path + pl - 4, "#mtp") &&
        !strncmp(path + pl - 9, ".gguf", 5)) {
        char gp[4096];
        snprintf(gp, sizeof(gp), "%.*s", (int)(pl - 4), path);
        struct janas_gg *g;
        if (janas_gg_open(gp, JANAS_GG_DIRECT, JANAS_GG_MTP, &g, err, err_len,
                          NULL) != 0)
            return -1;
        if (janas_gg_jns(g, out, err, err_len) != 0) {
            janas_gg_close(g);
            return -1;
        }
        return 0;
    }
    if (janas_gg_is_gguf(path) == 1) {
        struct janas_gg *g;
        /* JANAS_GGUF_LAYOUT=write: gguf2jns's slots, every expert made
           through a buffered read (a probe) */
        const char *lo = getenv("JANAS_GGUF_LAYOUT");
        int layout =
            lo && !strcmp(lo, "write") ? JANAS_GG_WRITE : JANAS_GG_DIRECT;
        if (janas_gg_open(path, layout, 0, &g, err, err_len, NULL) != 0)
            return -1;
        if (janas_gg_jns(g, out, err, err_len) != 0) {
            janas_gg_close(g);
            return -1;
        }
        return 0;
    }
    int fd = open(path, O_RDONLY | O_CLOEXEC);
    if (fd < 0)
        return fail(err, err_len, "cannot open %s", path);
    struct stat st;
    struct janas_jns_header h;
    if (fstat(fd, &st) != 0 ||
        pread(fd, &h, sizeof(h), 0) != (ssize_t)sizeof(h)) {
        close(fd);
        return fail(err, err_len, "cannot read the header of %s", path);
    }
    /* the tables end where the resident data begins */
    uint64_t prefix = h.resident_offset;
    if (prefix < JANAS_JNS_ALIGN || prefix > MAX_TABLES_BYTES ||
        prefix > (uint64_t)st.st_size) {
        close(fd);
        return fail(err, err_len, "implausible table area in %s", path);
    }
    uint8_t *image = malloc(prefix);
    if (!image || pread(fd, image, prefix, 0) != (ssize_t)prefix) {
        free(image);
        close(fd);
        return fail(err, err_len, "cannot read the tables of %s", path);
    }
    int rc =
        janas_jns_parse(image, prefix, (uint64_t)st.st_size, out, err, err_len);
    free(image);
    if (rc != 0) {
        close(fd);
        return rc;
    }
    out->fd = fd;
    return 0;
}

int janas_jns_pread(const struct janas_jns *j, void *dst, size_t n,
                    uint64_t off)
{
    if (j->gg)
        return janas_gg_read(j->gg, off, dst, n);
    uint8_t *d = dst;
    for (size_t done = 0; done < n;) {
        ssize_t r =
            pread(j->fd, d + done, janas_io_len(n - done), (off_t)(off + done));
        if (r < 0 && errno == EINTR)
            continue; /* a signal, not a failure: the pass went on (D) */
        if (r <= 0)
            return -1;
        done += (size_t)r;
    }
    return 0;
}

void janas_jns_close(struct janas_jns *j)
{
    if (j->gg)
        janas_gg_close(j->gg);
    if (j->fd >= 0)
        close(j->fd);
    free(j->layers);
    free(j->expert_offset);
    free(j->expert_sum);
    free(j->tensors);
    free(j->metadata);
    memset(j, 0, sizeof(*j));
    j->fd = -1;
}
