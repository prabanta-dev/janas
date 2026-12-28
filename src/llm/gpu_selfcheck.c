/* SPDX-License-Identifier: GPL-3.0-or-later
   Copyright (C) 2026 Maurizio Cammalleri */
/*
 * gpu_selfcheck.c - when the GPU opens, a product of every type it takes,
 * on the vector counts that pick each of its shaders, against the CPU's,
 * bit for bit (a fraction of a second, small random matrices). A shader
 * this device's driver gets wrong is left out: the subgroup-per-row ones,
 * the ones with the lanes on the vectors, q4k_mv (each family has another
 * shader for the same products); a type still wrong without them goes to
 * the CPU. On an Arc B580 a Q6_K shader gave text with no sense, issue
 * #43: with the check the engine answers right from the first run. The
 * result is kept in ~/.cache/janas/gpu_selfcheck under the device, its
 * driver's version, the subgroup size and Janas's version, so that the
 * check runs once per driver. JANAS_GPU_SELFCHECK=0 leaves it out
 * (gpu_check does, to see every shader), =2 runs it even when the cache
 * has the answer; JANAS_GPU_VERBOSE prints what it did. The fast prompt's
 * tiles on 64 vectors where they are the CPU's sums (Q4_K and Q6_K's exact
 * ones; the others round: gpu_fast_check), and the bf16 products where the
 * CPU has their eight lanes. A card through CUDA, HIP or Metal's kernels is
 * checked the same way, its wrong types to the CPU (it has no other
 * shaders).
 */
#include "gpu.h"

#if defined(JANAS_GPU_SPV) && __has_include(<vulkan/vulkan.h>)
#include "gpu_impl.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "bf16.h"
#include "common/aligned.h"
#include "common/pool.h"
#include "matvec.h"
#include "quant.h"
#include "tuner.h" /* janas_cache_dir */

#ifndef JANAS_VERSION
#define JANAS_VERSION "dev"
#endif

enum { ROWS = 128, MAXC = 640, NV_MAX = 64, SLOT = 128 << 10 };

/* the types the products take, their block's bytes and where its scales
   are (offset of d, of a second scale or -1; d -2 IQ1_M's nibbles, -3 PTQ1_P's
   eight at 208 of a panel's block); 640 wide only for the types that sum a tail
 */
static const struct kind {
    int type;
    unsigned block, step; /* bytes a block of 256 weights, a block's */
    int d, m;
    int tail;
} kinds[] = {
    {JANAS_Q4_K, 144, 144, 0, 2, 0},    {JANAS_Q5_K, 176, 176, 0, 2, 0},
    {JANAS_Q6_K, 210, 210, 208, -1, 0}, {JANAS_Q6_K_P, 82, 82, 80, -1, 0},
    {JANAS_Q8_0, 272, 34, 0, -1, 1},    {JANAS_Q4_0, 144, 18, 0, -1, 1},
    {JANAS_IQ4_NL, 144, 18, 0, -1, 1},  {JANAS_Q4_1, 160, 20, 0, 2, 1},
    {JANAS_Q5_1, 192, 24, 0, 2, 1},     {JANAS_MXFP4, 136, 17, -1, -1, 1},
    {JANAS_Q5_0, 176, 22, 0, -1, 1},    {JANAS_Q2_0, 72, 18, 0, -1, 1},
    {JANAS_PTQ1_0, 56, 28, 26, -1, 1},  {JANAS_IQ4_XS, 136, 136, 0, -1, 0},
    {JANAS_Q3_K, 110, 110, 108, -1, 0}, {JANAS_IQ3_S, 110, 110, 0, -1, 0},
    {JANAS_Q2_K, 84, 84, 80, 82, 0},    {JANAS_IQ2_XXS, 66, 66, 0, -1, 0},
    {JANAS_IQ2_XS, 74, 74, 0, -1, 0},   {JANAS_IQ2_S, 82, 82, 0, -1, 0},
    {JANAS_IQ3_XXS, 98, 98, 0, -1, 0},  {JANAS_IQ1_S, 50, 50, 0, -1, 0},
    {JANAS_IQ1_M, 56, 56, -2, -1, 0},   {JANAS_PTQ1_P, 56, 224, -3, -1, 0}};
enum { N_KINDS = sizeof(kinds) / sizeof(kinds[0]) };

/* vector counts: one (the row shaders, or the one-vector ones), 2 and 3
   (the row shaders' variants, the lanes on the vectors), 5 and 9 (the
   shaders of many vectors), 64 (the fast prompt's tiles: tiles_too) */
static const size_t nvs[] = {1, 2, 3, 5, 9, 64};
enum { N_NVS = sizeof(nvs) / sizeof(nvs[0]) };

/* every case of the check, for the arrays of the wrong ones */
enum { N_CASES = N_KINDS * 2 * N_NVS };

/* 64 vectors only where they run on tiles that sum as the CPU: Vulkan's
   fast prompt with the exact Q4_K and Q6_K tiles; elsewhere 64 vectors run
   on the shaders the smaller counts check already */
static int tiles_too(const struct janas_gpu *g, int type)
{
    return !g->cuda && janas_gpu_fast_prompt() && janas_g_tiles_exact() &&
           (type == JANAS_Q4_K || type == JANAS_Q6_K);
}

static uint64_t rng = 0x9e3779b97f4a7c15ull;

static uint32_t rnd(void)
{
    rng ^= rng << 13;
    rng ^= rng >> 7;
    rng ^= rng << 17;
    return (uint32_t)rng;
}

/* random weights of kind k, scales small and normal */
static void fill(const struct kind *k, uint8_t *w, size_t bytes)
{
    for (size_t i = 0; i < bytes; i++)
        w[i] = (uint8_t)rnd();
    if (k->type == JANAS_Q6_K) {
        /* the first row's first block saturated: every weight -32, every
           scale 127, a block sum of 16 * 127 * 16 * -32 * 127 = -1.3e8 on
           the first vector, past 2^24, where the conversion to float rounds
           (review of 15 Dec 2026, I3: random blocks sum to about 1e6) */
        memset(w, 0, 192);
        memset(w + 192, 127, 16);
    }
    for (size_t b = 0; b + k->step <= bytes; b += k->step) {
        uint16_t d = janas_fp32_to_fp16(0.0005f + (rnd() % 1000) * 1e-6f);
        if (k->type == JANAS_MXFP4) {
            w[b] = (uint8_t)(118 + rnd() % 8);
        } else if (k->d == -3) {
            /* PTQ1_P: a panel's block, its eight rows' d at 208 */
            for (int s = 0; s < 8; s++) {
                uint16_t ds =
                    janas_fp32_to_fp16(0.0005f + (rnd() % 1000) * 1e-6f);
                memcpy(w + b + 208 + 2 * s, &ds, 2);
            }
        } else if (k->d == -2) {
            /* IQ1_M: d in the top nibbles of its four scale words */
            for (int s = 0; s < 4; s++) {
                uint16_t sc;
                memcpy(&sc, w + b + 48 + 2 * s, 2);
                sc = (uint16_t)((sc & 0x0fff) | ((d >> 4 * s & 15) << 12));
                memcpy(w + b + 48 + 2 * s, &sc, 2);
            }
        } else {
            memcpy(w + b + k->d, &d, 2);
        }
        if (k->m >= 0) {
            uint16_t m =
                k->type == JANAS_Q4_1 || k->type == JANAS_Q5_1
                    ? janas_fp32_to_fp16(-0.01f + (rnd() % 1000) * 2e-5f)
                    : janas_fp32_to_fp16(0.0002f + (rnd() % 1000) * 1e-6f);
            memcpy(w + b + k->m, &m, 2);
        }
    }
}

/* one product wrong: kind, width, vectors and the shader that ran it */
struct wrong {
    int k;
    size_t cols, nv;
    char shader[96];
};

static char key_now[160]; /* the check's key, for running_write */
static void running_write(const char *key, const char *what);

/* For the tests: JANAS_GPU_CHECK_WRONG, words separated by commas, makes
   the check find wrong the products of the shaders whose name holds one of
   them ("bf16": the bf16 products) - a driver that gets them wrong. */
static int spoiled(const char *shader)
{
    const char *e = getenv("JANAS_GPU_CHECK_WRONG");
    while (e && *e) {
        const char *c = strchr(e, ',');
        size_t n = c ? (size_t)(c - e) : strlen(e);
        if (n && n < 64) {
            char word[64];
            memcpy(word, e, n);
            word[n] = 0;
            if (strstr(shader, word))
                return 1;
        }
        e = c ? c + 1 : NULL;
    }
    return 0;
}

/* Runs kind k's product of cols columns on nv vectors on the GPU, all
   its rows, and compares it with the CPU's: 1 right, 0 wrong (shader
   named), -1 not taken by the GPU. */
static int check_one(struct janas_gpu *g, struct janas_pool *pool,
                     const uint8_t *w, const struct janas_block_q8k *x,
                     float *ya, float *yb, int k, size_t cols, size_t nv,
                     char *shader, size_t len)
{
    size_t nbx = (cols + JANAS_QK - 1) / JANAS_QK;
    snprintf(shader, len, "?");
    struct janas_matvec_task t = {.type = kinds[k].type,
                                  .w = w,
                                  .x = x,
                                  .rows = ROWS,
                                  .cols = cols,
                                  .n_vec = nv,
                                  .x_stride = nbx};
    t.y = ya;
    memset(ya, 0, ROWS * nv * sizeof(float));
    janas_matvec_q4k_group(pool, &t, 1);
    if (!janas_gpu_can(g, &t))
        return -1;
    char what[64];
    snprintf(what, sizeof(what), "type=%d", kinds[k].type);
    running_write(key_now, what);
    t.y = yb;
    memset(yb, 0, ROWS * nv * sizeof(float));
    size_t rows = ROWS;
    int waited;
    if (janas_gpu_begin(g, &t, &rows, 1) != 0)
        return -1;
    if (janas_gpu_finish(g, &waited) != 0) {
        snprintf(shader, len, "(a product that failed) ");
        return 0;
    }
    janas_gpu_last_shader(g, shader, len);
    if (spoiled(shader))
        yb[0] = -yb[0] - 1.0f;
    return memcmp(ya, yb, ROWS * nv * sizeof(float)) == 0;
}

/* The cache's key for this device and driver, and its file. */
/* With the paths the environment chose (JANAS_GPU_NO_ROW, _ROW_NV, _MVD,
   _MV, _NV, the fast prompt and its exact tiles): a start that takes other
   shaders is checked again, not given an answer about those it never ran.
   A card through its maker's API by its name. */
static void cache_key(const struct janas_gpu *g, char *key, size_t len)
{
    if (g->cuda) {
        char name[64];
        int n = 0;
        for (const char *p = janas_gpu_name(g); *p && n < 63; p++)
            name[n++] = *p == ' ' ? '_' : *p;
        name[n] = 0;
        snprintf(key, len, "drv:%s:%s", name, JANAS_VERSION);
        return;
    }
    snprintf(key, len, "%04x:%04x:%08x:sg%u:%s:%s%s:p%d%d%d%d.%u.%d%d",
             g->vendor_id, g->device_id, g->driver_version, g->sg,
             janas_gpu_shares_host(g) ? "shared" : "copy", JANAS_VERSION,
             g->xfma ? ":xfma" : "", g->row_on, g->row_nv, g->mvd_on, g->mv_on,
             g->nvg, janas_gpu_fast_prompt(), janas_g_tiles_exact());
}

/* What a saved check says: 1 found (switches and types applied). */
static int load(struct janas_gpu *g, const char *key, int *flags)
{
    char path[512];
    if (janas_cache_dir(path, sizeof(path) - 32, 0) != 0)
        return 0;
    strcat(path, "/gpu_selfcheck");
    FILE *f = fopen(path, "r");
    if (!f)
        return 0;
    char line[512];
    int found = 0, row = 1, mvd = 1, mv = 1, b16 = 1, off[JANAS_G_OFF_MAX],
        n_off = 0;
    while (fgets(line, sizeof(line), f)) {
        char k[160], types[256] = "";
        int r, d, v, b = 1;
        if (sscanf(line, "%159s row=%d mvd=%d mv=%d off=%255s b16=%d", k, &r,
                   &d, &v, types, &b) < 4 ||
            strcmp(k, key) != 0)
            continue;
        /* the last line of the key counts */
        found = 1;
        row = r;
        mvd = d;
        mv = v;
        b16 = b;
        n_off = 0;
        for (char *p = types; *p && n_off < JANAS_G_OFF_MAX;) {
            off[n_off++] = atoi(p);
            p = strchr(p, ',');
            if (!p)
                break;
            p++;
        }
        if (strcmp(types, "-") == 0)
            n_off = 0;
    }
    fclose(f);
    if (!found)
        return 0;
    g->row_on &= row;
    g->mvd_on &= mvd;
    g->mv_on &= mv;
    g->b16_off |= !b16;
    flags[0] = row;
    flags[1] = mvd;
    flags[2] = mv;
    /* the file's types beside those turned off already, within the array
       (a file of the cache's folder wrote past it, over n_off) */
    for (int i = 0; i < n_off && g->n_off < (int)(sizeof g->off_types /
                                                  sizeof *g->off_types);
         i++)
        g->off_types[g->n_off++] = off[i];
    return 1;
}

static void save(const struct janas_gpu *g, const char *key, int row, int mvd,
                 int mv)
{
    char path[512];
    if (janas_cache_dir(path, sizeof(path) - 32, 1) != 0)
        return;
    strcat(path, "/gpu_selfcheck");
    FILE *f = fopen(path, "a");
    if (!f)
        return;
    fprintf(f, "%s row=%d mvd=%d mv=%d off=", key, row, mvd, mv);
    for (int i = 0; i < g->n_off; i++)
        fprintf(f, "%s%d", i ? "," : "", g->off_types[i]);
    fprintf(f, "%s b16=%d\n", g->n_off ? "" : "-", !g->b16_off);
    fclose(f);
}

/*
 * A start that never ended (issue #85: on a Radeon Vega under Windows a
 * product of the check never finished, and the process, holding the GPU's
 * work, could not be ended until a reboot). Before each product of the
 * check a line in gpu_selfcheck.running says what is under way, and before
 * each shader the driver makes one in gpu_making.running names it; done,
 * the file goes. The next start that finds it on this device and driver
 * writes down what never ended in gpu_selfcheck - "stuck <key> type=<t>":
 * the type to the CPU, the GPU kept for the rest; "stuck <key> make=<id>":
 * that shader not made again, its products with the CPU (the same issue: a
 * start stopped while the driver made the shaders, 5 Dec 2026); "stuck
 * <key> making", stopped between two shaders: the GPU left out - and says
 * so. JANAS_GPU_RETRY=1 tries them again. A product that does not
 * end within JANAS_GPU_CHECK_WAIT_US microseconds (20 s) leaves the GPU out of
 * this start too, and is written down the same way.
 */
/* the file of what is under way: the check's products (making 0), or the
   shaders' making (1) */
static int running_path(char *path, size_t len, int create, int making)
{
    if (janas_cache_dir(path, len - 32, create) != 0)
        return -1;
    strcat(path, making ? "/gpu_making.running" : "/gpu_selfcheck.running");
    return 0;
}

static void running_write(const char *key, const char *what)
{
    char path[512];
    if (running_path(path, sizeof(path), 1, !strncmp(what, "mak", 3)) != 0)
        return;
    FILE *f = fopen(path, "w");
    if (!f)
        return;
    fprintf(f, "%s %s\n", key, what);
    fclose(f); /* on the disk before the GPU is asked */
}

static void running_clear(int making)
{
    char path[512];
    if (running_path(path, sizeof(path), 0, making) == 0)
        remove(path);
}

static void stuck_append(const char *key, const char *what)
{
    char path[512];
    if (janas_cache_dir(path, sizeof(path) - 32, 1) != 0)
        return;
    strcat(path, "/gpu_selfcheck");
    FILE *f = fopen(path, "a");
    if (f) {
        fprintf(f, "stuck %s %s\n", key, what);
        fclose(f);
    }
}

/* a start before stopped under way on key: what it was doing, written
   down as stuck; 1 found */
static int running_found(const char *key, int making, char *what, size_t len)
{
    char path[512], line[512], k[200], w[96];
    if (running_path(path, sizeof(path), 0, making) != 0)
        return 0;
    FILE *f = fopen(path, "r");
    if (!f)
        return 0;
    int found = fgets(line, sizeof(line), f) &&
                sscanf(line, "%199s %95s", k, w) == 2 && !strcmp(k, key);
    fclose(f);
    remove(path);
    if (found) {
        stuck_append(key, w);
        snprintf(what, len, "%s", w);
    }
    return found;
}

/* what was written down as stuck on key: making (1), types into g */
static int stuck_load(struct janas_gpu *g, const char *key)
{
    const char *re = getenv("JANAS_GPU_RETRY");
    if (re && atoi(re) > 0)
        return 0;
    char path[512], line[512], k[200], w[96];
    if (janas_cache_dir(path, sizeof(path) - 32, 0) != 0)
        return 0;
    strcat(path, "/gpu_selfcheck");
    FILE *f = fopen(path, "r");
    if (!f)
        return 0;
    int making = 0, t;
    while (fgets(line, sizeof(line), f))
        if (sscanf(line, "stuck %199s %95s", k, w) == 2 && !strcmp(k, key)) {
            if (!strcmp(w, "making"))
                making = 1;
            else if (sscanf(w, "type=%d", &t) == 1 && g &&
                     !janas_g_type_off(g, t) && g->n_off < JANAS_G_OFF_MAX)
                g->off_types[g->n_off++] = t;
        }
    fclose(f);
    return making;
}

/* the key of the shaders' making: the device and its driver */
static void making_key(const struct janas_gpu *g, char *key, size_t len)
{
    snprintf(key, len, "%04x:%04x:%08x:%s", g->vendor_id, g->device_id,
             g->driver_version, JANAS_VERSION);
}

/* the shaders written down as never made on key, into g */
static void stuck_shaders(struct janas_gpu *g, const char *key)
{
    const char *re = getenv("JANAS_GPU_RETRY");
    char path[512], line[512], k[200], w[96];
    g->n_stuck_mk = 0;
    if ((re && atoi(re) > 0) ||
        janas_cache_dir(path, sizeof(path) - 32, 0) != 0)
        return;
    strcat(path, "/gpu_selfcheck");
    FILE *f = fopen(path, "r");
    if (!f)
        return;
    while (fgets(line, sizeof(line), f) && g->n_stuck_mk < 16)
        if (sscanf(line, "stuck %199s make=%95s", k, w) == 2 &&
            !strcmp(k, key) && !janas_g_make_skip(g, w))
            snprintf(g->stuck_mk[g->n_stuck_mk++], sizeof(g->stuck_mk[0]), "%s",
                     w);
    fclose(f);
}

int janas_g_making_stuck(struct janas_gpu *g, char *err, size_t err_len)
{
    char key[160], what[96];
    making_key(g, key, sizeof(key));
    if (running_found(key, 1, what, sizeof(what))) {
        if (!strncmp(what, "make=", 5))
            fprintf(stderr,
                    "gpu: the last start stopped while this driver made the "
                    "shader %s, and never went on: it is not made again, its "
                    "products go to the CPU (JANAS_GPU_RETRY=1 tries again)\n",
                    what + 5);
        else
            fprintf(stderr,
                    "gpu: the last start stopped while this driver made the "
                    "GPU's shaders, and never went on\n");
    }
    stuck_shaders(g, key);
    if (!stuck_load(NULL, key))
        return 0;
    snprintf(err, err_len,
             "left out: a start before stopped while this driver (%08x) made "
             "the GPU's shaders (JANAS_GPU_RETRY=1 tries again)",
             g->driver_version);
    return 1;
}

void janas_g_making_mark(struct janas_gpu *g, int on)
{
    g->making = on;
    if (!on) {
        running_clear(1);
        return;
    }
    char key[160];
    making_key(g, key, sizeof(key));
    running_write(key, "making");
}

void janas_g_make_mark(struct janas_gpu *g, const char *id)
{
    char key[160], what[112];
    if (!id && !g->making) {
        running_clear(1);
        return;
    }
    making_key(g, key, sizeof(key));
    if (id)
        snprintf(what, sizeof(what), "make=%s", id);
    running_write(key, id ? what : "making");
}

int janas_g_make_skip(struct janas_gpu *g, const char *id)
{
    for (int i = 0; i < g->n_stuck_mk; i++)
        if (!strcmp(g->stuck_mk[i], id))
            return 1;
    return 0;
}

int janas_g_type_off(const struct janas_gpu *g, int type)
{
    for (int i = 0; i < g->n_off; i++)
        if (g->off_types[i] == type)
            return 1;
    return 0;
}

static const char *type_name(int type)
{
    switch (type) {
    case JANAS_Q4_K:
        return "Q4_K";
    case JANAS_Q5_K:
        return "Q5_K";
    case JANAS_Q6_K:
        return "Q6_K";
    case JANAS_Q6_K_P:
        return "Q6_K_P";
    case JANAS_Q8_0:
        return "Q8_0";
    case JANAS_Q4_0:
        return "Q4_0";
    case JANAS_IQ4_NL:
        return "IQ4_NL";
    case JANAS_Q4_1:
        return "Q4_1";
    case JANAS_Q5_1:
        return "Q5_1";
    case JANAS_MXFP4:
        return "MXFP4";
    case JANAS_Q5_0:
        return "Q5_0";
    case JANAS_Q2_0:
        return "Q2_0";
    case JANAS_PTQ1_0:
        return "PTQ1_0";
    case JANAS_PTQ1_P:
        return "PTQ1_P";
    case JANAS_IQ4_XS:
        return "IQ4_XS";
    case JANAS_Q3_K:
        return "Q3_K";
    case JANAS_IQ3_S:
        return "IQ3_S";
    case JANAS_Q2_K:
        return "Q2_K";
    case JANAS_IQ2_XXS:
        return "IQ2_XXS";
    case JANAS_IQ2_XS:
        return "IQ2_XS";
    case JANAS_IQ2_S:
        return "IQ2_S";
    case JANAS_IQ3_XXS:
        return "IQ3_XXS";
    case JANAS_IQ1_S:
        return "IQ1_S";
    case JANAS_IQ1_M:
        return "IQ1_M";
    }
    return "?";
}

/* The line for the user: what the check left out (row, mvd, mv: 0 where
   it turned that family off). */
static void make_note(struct janas_gpu *g, int row, int mvd, int mv)
{
    char *p = g->check_note;
    size_t len = sizeof(g->check_note);
    int n = 0;
    p[0] = 0;
    const char *fam[3] = {"the subgroup-per-row shaders",
                          "the lanes-on-vectors shaders", "q4k_mv"};
    int off[3] = {!row, !mvd, !mv};
    for (int i = 0; i < 3; i++)
        if (off[i] && (size_t)n < len)
            n +=
                snprintf(p + n, len - (size_t)n, "%s%s", n ? ", " : "", fam[i]);
    for (int i = 0; i < g->n_off && (size_t)n < len; i++)
        n += snprintf(p + n, len - (size_t)n, "%s%s",
                      i   ? " "
                      : n ? "; on the CPU: "
                          : "on the CPU: ",
                      type_name(g->off_types[i]));
    if (g->b16_off && (size_t)n < len)
        n += snprintf(p + n, len - (size_t)n, "%sthe bf16 products",
                      n ? "; on the CPU: " : "on the CPU: ");
    if (p[0] && (size_t)n < len)
        snprintf(p + n, len - (size_t)n,
                 " (wrong or never finished on this driver)");
}

/* Every product once; the wrong ones in bad (up to max), their count
   returned. Only the cases in only (n_only of them), where given. */
static int run_all(struct janas_gpu *g, struct janas_pool *pool, uint8_t *w,
                   const struct janas_block_q8k *x, float *ya, float *yb,
                   const struct wrong *only, int n_only, struct wrong *bad,
                   int max)
{
    int n = 0;
    for (int k = 0; k < N_KINDS; k++)
        for (int c = 0; c < 1 + kinds[k].tail; c++)
            for (int v = 0; v < N_NVS; v++) {
                size_t cols = c ? MAXC : 512, nv = nvs[v];
                if (nv > 9 && !tiles_too(g, kinds[k].type))
                    continue;
                int want = !only;
                for (int i = 0; only && i < n_only; i++)
                    want |= only[i].k == k && only[i].cols == cols &&
                            only[i].nv == nv;
                if (!want)
                    continue;
                char sh[96] = "";
                int ok = check_one(g, pool, w + (size_t)k * SLOT, x, ya, yb, k,
                                   cols, nv, sh, sizeof(sh));
                if (g->hung) /* the queue holds it: nothing more */
                    return -1 - k;
                if (ok == 0) {
                    if (n < max)
                        bad[n] = (struct wrong){.k = k, .cols = cols, .nv = nv};
                    if (n < max)
                        snprintf(bad[n].shader, sizeof(bad[n].shader), "%s",
                                 sh);
                    n++;
                }
            }
    return n < max ? n : max;
}

/* The bf16 products on float vectors (janas_gpu_bf16_mv) against the
   CPU's eight lanes, where the CPU has them: a row ending inside a group
   of eight, two and five vectors, scaled; wrong, they go to the CPU. */
static void check_bf16(struct janas_gpu *g)
{
    if (!janas_bf16_lanes())
        return;
    enum { BR = 64, BC = 1003, BN = 5 };
    size_t wb = ((size_t)BR * BC * 2 + 4095) / 4096 * 4096;
    uint16_t *w16 =
        g->cuda ? janas_gpu_alloc(g, wb) : janas_aligned_alloc(4096, wb);
    float *x = malloc((size_t)BN * BC * sizeof(float)),
          *y = malloc((size_t)BN * BR * sizeof(float)),
          *ref = malloc((size_t)BN * BR * sizeof(float));
    int imported = 0;
    if (!w16 || !x || !y || !ref)
        goto out;
    for (size_t i = 0; i < (size_t)BR * BC; i++) {
        float f = (float)((int)(rnd() % 20001) - 10000) * 1e-5f;
        uint32_t u;
        memcpy(&u, &f, 4);
        w16[i] = (uint16_t)(u >> 16);
    }
    for (size_t i = 0; i < (size_t)BN * BC; i++)
        x[i] = (float)((int)(rnd() % 2001) - 1000) / 500.0f;
    if (!g->cuda) {
        if (janas_gpu_import(g, w16, wb) != 0)
            goto out;
        imported = 1;
    }
    size_t min_n = g->min_n;
    g->min_n = 1;
    static const size_t ns[] = {1, 2, BN};
    for (size_t k = 0; k < sizeof ns / sizeof *ns && !g->b16_off; k++) {
        size_t n = ns[k];
        for (size_t v = 0; v < n; v++)
            for (size_t r = 0; r < BR; r++)
                ref[v * BR + r] =
                    janas_bf16_dot(w16 + r * BC, x + v * BC, BC) * 0.25f;
        memset(y, 0, n * BR * sizeof(float));
        if (janas_gpu_bf16_mv(g, w16, x, y, BR, BC, n, 0.25f) != 0)
            continue; /* not taken: nothing to say */
        if (spoiled("bf16"))
            y[0] = -y[0] - 1.0f;
        if (memcmp(y, ref, n * BR * sizeof(float)) != 0)
            g->b16_off = 1;
    }
    g->min_n = min_n;
out:
    if (imported)
        janas_g_drop_region(g, w16);
    if (!g->cuda)
        janas_aligned_free(w16);
    free(x);
    free(y);
    free(ref);
}

void janas_g_selfcheck(struct janas_gpu *g)
{
    const char *e = getenv("JANAS_GPU_SELFCHECK"),
               *re = getenv("JANAS_GPU_RETRY");
    int mode = e ? atoi(e) : 1;
    if (re && atoi(re) > 0 && mode == 1)
        mode = 2; /* tried again: what was saved left aside */
    if (g->broken)
        return;
    char key[160], what[96];
    cache_key(g, key, sizeof(key));
    snprintf(key_now, sizeof(key_now), "%s", key);
    if (mode == 0) {
        /* the check left out, not what never finished (issue #85): those
           types stay on the CPU unless JANAS_GPU_RETRY says otherwise */
        stuck_load(g, key);
        return;
    }
    int st;
    if (running_found(key, 0, what, sizeof(what)) &&
        sscanf(what, "type=%d", &st) == 1)
        fprintf(stderr,
                "gpu: the last start stopped in the GPU's check of a %s "
                "product, which this driver never finished: %s on the CPU "
                "from now on, the GPU kept for the rest (JANAS_GPU_RETRY=1 "
                "tries it again)\n",
                type_name(st), type_name(st));
    stuck_load(g, key);
    int flags[3];
    if (mode == 1 && load(g, key, flags)) {
        make_note(g, flags[0], flags[1], flags[2]);
        return;
    }
    struct timespec t0, t1;
    clock_gettime(CLOCK_MONOTONIC, &t0);
    size_t wbytes = (size_t)N_KINDS * SLOT;
    uint8_t *w = janas_aligned_alloc(4096, wbytes);
    size_t nbx = (MAXC + JANAS_QK - 1) / JANAS_QK;
    struct janas_block_q8k *x = malloc(NV_MAX * nbx * sizeof(*x));
    float *ya = malloc(ROWS * NV_MAX * sizeof(float)),
          *yb = malloc(ROWS * NV_MAX * sizeof(float)), xf[3 * JANAS_QK];
    struct janas_pool *pool = janas_pool_create(2, NULL);
    if (!w || !x || !ya || !yb || !pool)
        goto done;
    for (int k = 0; k < N_KINDS; k++)
        fill(&kinds[k], w + (size_t)k * SLOT, SLOT);
    for (size_t v = 0; v < NV_MAX; v++) {
        /* the activations of a row ending inside a group: its last group
           whole, past the row's end zero (model_ffn.c); the first vector
           all at 127, so that the saturated Q6_K block below sums past
           2^24 */
        for (size_t i = 0; i < nbx * JANAS_QK; i++)
            xf[i] = i >= MAXC ? 0.0f
                    : v == 0  ? 2.0f
                              : (float)((int)(rnd() % 2001) - 1000) / 500.0f;
        janas_q8k_quantize(xf, x + v * nbx, nbx * JANAS_QK);
    }
    if (g->cuda) {
        /* a card through its maker's API: the weights in its own pinned
           memory (it has no way to let an import go), kept to the end */
        janas_aligned_free(w);
        w = janas_gpu_alloc(g, wbytes);
        if (!w)
            goto done_drv;
        for (int k = 0; k < N_KINDS; k++)
            fill(&kinds[k], w + (size_t)k * SLOT, SLOT);
    } else if (janas_gpu_import(g, w, wbytes) != 0)
        goto done;
    int was_row = g->row_on, was_mvd = g->mvd_on, was_mv = g->mv_on;
    /* room for every case: a driver wrong on everything has each of its
       types left out, not the first 64 alone */
    enum { MAXW = N_CASES };
    int n = 0;
    struct wrong *bad = malloc(2 * MAXW * sizeof(*bad)), *still = bad + MAXW;
    if (!bad)
        goto done_w;
    /* a product of the check takes a millisecond: 20 s is one that will
       not end */
    const char *wl = getenv("JANAS_GPU_CHECK_WAIT_US");
    uint64_t limit_us = wl && atol(wl) > 0 ? (uint64_t)atol(wl) : 20000000;
    g->wait_limit_ns = limit_us * 1000ull;
    n = run_all(g, pool, w, x, ya, yb, NULL, 0, bad, MAXW);
    if (n < 0) {
        free(bad);
        goto hung;
    }
    if (!g->broken) {
        check_bf16(g);
        if (g->b16_off)
            fprintf(stderr, "gpu: the GPU's bf16 products differ from the "
                            "CPU's on this driver: on the CPU\n");
    }
    if (n > 0) {
        /* the families with another shader for the same products off, as
           far as one of theirs was wrong; then again */
        for (int i = 0; i < n; i++) {
            if (strstr(bad[i].shader, "_row "))
                g->row_on = 0;
            if (strstr(bad[i].shader, "_mvd "))
                g->mvd_on = 0;
            if (strstr(bad[i].shader, "q4k_mv "))
                g->mv_on = 0;
        }
        /* every case again, not the wrong ones alone: a family left out
           moves the other types onto shaders the first pass never ran */
        int m = run_all(g, pool, w, x, ya, yb, NULL, 0, still, MAXW);
        if (m < 0) {
            n = m;
            free(bad);
            goto hung;
        }
        /* what is still wrong: the type to the CPU */
        for (int i = 0; i < m; i++)
            if (!janas_g_type_off(g, kinds[still[i].k].type) &&
                g->n_off < JANAS_G_OFF_MAX)
                g->off_types[g->n_off++] = kinds[still[i].k].type;
        make_note(g, g->row_on || !was_row, g->mvd_on || !was_mvd,
                  g->mv_on || !was_mv);
        fprintf(stderr,
                "gpu: %d of the GPU's products differ from the CPU's on this "
                "driver (first: %s %s, %zu wide, %zu vectors); left out: "
                "%s (JANAS_GPU_SELFCHECK=0 keeps them, gpu_check tells "
                "more)\n",
                n, bad[0].shader, type_name(kinds[bad[0].k].type), bad[0].cols,
                bad[0].nv, g->check_note);
    }
    free(bad);
    g->wait_limit_ns = 0;
    running_clear(0);
    if (g->broken) {
        /* a GPU that broke under way answered nothing more: no verdict
           kept for the next start, which checks again */
        snprintf(g->check_note, sizeof(g->check_note),
                 "left out: the GPU failed during its check");
    } else {
        if (n == 0)
            make_note(g, 1, 1, 1);
        save(g, key, g->row_on || !was_row, g->mvd_on || !was_mvd,
             g->mv_on || !was_mv);
    }
done_w:
    if (!g->cuda)
        janas_g_drop_region(g, w);
    clock_gettime(CLOCK_MONOTONIC, &t1);
    if (g->verbose || getenv("JANAS_GPU_VERBOSE"))
        fprintf(stderr, "gpu self-check: %d wrong, %.0f ms (%s)\n", n,
                (t1.tv_sec - t0.tv_sec) * 1e3 + (t1.tv_nsec - t0.tv_nsec) / 1e6,
                g->check_note[0] ? g->check_note : "all right");
    goto done;
done_drv:
    w = NULL;
    goto done;
hung: {
    /* written down at once (the process may never end: issue #85); the
       weights the product reads are left where they are - the GPU may
       still be reading them */
    int k = -1 - n, t = kinds[k].type;
    char what[32];
    snprintf(what, sizeof(what), "type=%d", t);
    stuck_append(key, what);
    running_clear(0);
    snprintf(g->check_note, sizeof(g->check_note),
             "left out: a %s product of its check did not end in %g s (the "
             "next start: %s on the CPU)",
             type_name(t), g->wait_limit_ns / 1e9, type_name(t));
    fprintf(stderr, "gpu: the GPU %s\n", g->check_note);
    janas_pool_destroy(pool);
    free(x);
    free(ya);
    free(yb);
    return;
}
done:
    janas_pool_destroy(pool);
    if (!g->cuda)
        janas_aligned_free(w);
    free(x);
    free(ya);
    free(yb);
}

const char *janas_gpu_check_note(const struct janas_gpu *g)
{
    if (g->cuda)
        return "";
    return g->check_note;
}

#else

const char *janas_gpu_check_note(const struct janas_gpu *g)
{
    (void)g;
    return "";
}

#endif
