/* SPDX-License-Identifier: GPL-3.0-or-later
   Copyright (C) 2026 Maurizio Cammalleri */
/*
 * test_langfix.c - the language correction's file and arithmetic
 * (src/llm/langfix.h): a PyTorch archive written here as the published
 * langfix_v4.pt is (a zip of a pickle and the tensors' bytes), read back,
 * and the correction of logits against the formula computed in double;
 * the same without the gate (v3c); and archives refused: a pickle that
 * calls something else than a tensor's rebuilding, a model of another
 * width.
 */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "llm/langfix.h"

static int failures;
#define CHECK(c, ...)                                                          \
    do {                                                                       \
        if (!(c)) {                                                            \
            fprintf(stderr, "test_langfix: FAIL: " __VA_ARGS__);               \
            fprintf(stderr, "\n");                                             \
            failures++;                                                        \
        }                                                                      \
    } while (0)

enum { K = 3, D = 4, V = 6, NV = 8 };

/* ---- a pickle, by its instructions ---- */
struct buf {
    unsigned char b[8192];
    size_t n;
};

static void put(struct buf *b, const void *p, size_t n)
{
    memcpy(b->b + b->n, p, n);
    b->n += n;
}
static void op(struct buf *b, unsigned char c)
{
    put(b, &c, 1);
}
static void str(struct buf *b, const char *s)
{
    uint32_t n = (uint32_t)strlen(s);
    unsigned char h[5] = {'X', (unsigned char)n, (unsigned char)(n >> 8),
                          (unsigned char)(n >> 16), (unsigned char)(n >> 24)};
    put(b, h, 5);
    put(b, s, n);
}
static void global(struct buf *b, const char *mod, const char *name)
{
    op(b, 'c');
    put(b, mod, strlen(mod));
    op(b, '\n');
    put(b, name, strlen(name));
    op(b, '\n');
}
static void int4(struct buf *b, int32_t v)
{
    op(b, 'J');
    unsigned char h[4] = {(unsigned char)v, (unsigned char)(v >> 8),
                          (unsigned char)(v >> 16), (unsigned char)(v >> 24)};
    put(b, h, 4);
}
static void flt(struct buf *b, double d)
{
    unsigned long long v;
    memcpy(&v, &d, 8);
    op(b, 'G');
    for (int i = 7; i >= 0; i--)
        op(b, (unsigned char)(v >> (8 * i)));
}

/* a float tensor of storage key, nd (1 or 2) dimensions, as torch saves */
static void tensor(struct buf *b, const char *key, int nd, int d0, int d1)
{
    global(b, "torch._utils", "_rebuild_tensor_v2");
    op(b, '(');
    op(b, '(');
    str(b, "storage");
    global(b, "torch", "FloatStorage");
    str(b, key);
    str(b, "cpu");
    int4(b, nd == 1 ? d0 : d0 * d1);
    op(b, 't');
    op(b, 'Q');
    int4(b, 0);
    if (nd == 1) {
        int4(b, d0);
        op(b, 0x85);
        int4(b, 1);
        op(b, 0x85);
    } else {
        int4(b, d0);
        int4(b, d1);
        op(b, 0x86);
        int4(b, d1);
        int4(b, 1);
        op(b, 0x86);
    }
    op(b, 0x89);
    global(b, "collections", "OrderedDict");
    op(b, ')');
    op(b, 'R');
    op(b, 't');
    op(b, 'R');
}

/* ---- a zip, stored ---- */
struct file {
    const char *name;
    const void *p;
    size_t n;
};

static void le16(unsigned char *p, unsigned v)
{
    p[0] = (unsigned char)v;
    p[1] = (unsigned char)(v >> 8);
}
static void le32(unsigned char *p, uint32_t v)
{
    le16(p, v & 0xffff);
    le16(p + 2, v >> 16);
}

static int write_zip(const char *path, const struct file *f, int nf)
{
    FILE *o = fopen(path, "wb");
    if (!o)
        return -1;
    uint32_t at[8], pos = 0;
    for (int i = 0; i < nf; i++) {
        unsigned char h[30] = {0};
        le32(h, 0x04034b50);
        le16(h + 4, 20);
        le32(h + 18, (uint32_t)f[i].n);
        le32(h + 22, (uint32_t)f[i].n);
        le16(h + 26, (unsigned)strlen(f[i].name));
        at[i] = pos;
        fwrite(h, 1, 30, o);
        fwrite(f[i].name, 1, strlen(f[i].name), o);
        fwrite(f[i].p, 1, f[i].n, o);
        pos += 30 + (uint32_t)strlen(f[i].name) + (uint32_t)f[i].n;
    }
    uint32_t cd = pos;
    for (int i = 0; i < nf; i++) {
        unsigned char h[46] = {0};
        le32(h, 0x02014b50);
        le16(h + 4, 20);
        le16(h + 6, 20);
        le32(h + 20, (uint32_t)f[i].n);
        le32(h + 24, (uint32_t)f[i].n);
        le16(h + 28, (unsigned)strlen(f[i].name));
        le32(h + 42, at[i]);
        fwrite(h, 1, 46, o);
        fwrite(f[i].name, 1, strlen(f[i].name), o);
        pos += 46 + (uint32_t)strlen(f[i].name);
    }
    unsigned char e[22] = {0};
    le32(e, 0x06054b50);
    le16(e + 8, (unsigned)nf);
    le16(e + 10, (unsigned)nf);
    le32(e + 12, pos - cd);
    le32(e + 16, cd);
    fwrite(e, 1, 22, o);
    return fclose(o);
}

static float Dw[K * D], bw[K], Aw[V * K];

/* the archive: gate 1 with the gate's numbers, 0 without (v3c), 2 with a
   call to something else in its place */
static int archive(const char *path, int gate)
{
    struct buf b = {.n = 0};
    op(&b, 0x80);
    op(&b, 2);
    op(&b, '}');
    op(&b, '(');
    str(&b, "D");
    tensor(&b, "0", 2, K, D);
    str(&b, "b");
    tensor(&b, "1", 1, K, 0);
    str(&b, "A");
    if (gate == 2) { /* os.system("true"): never run, refused */
        global(&b, "os", "system");
        str(&b, "true");
        op(&b, 0x85);
        op(&b, 'R');
    } else
        tensor(&b, "2", 2, V, K);
    str(&b, "beta");
    flt(&b, 0.75);
    str(&b, "langs");
    op(&b, ']');
    op(&b, '(');
    str(&b, "it");
    str(&b, "en");
    str(&b, "zh");
    op(&b, 'e');
    if (gate) {
        str(&b, "gate_t0");
        flt(&b, 0.5);
        str(&b, "gate_t1");
        flt(&b, 0.9);
        str(&b, "gate_rho");
        flt(&b, 0.2);
    }
    op(&b, 'u');
    op(&b, '.');
    struct file f[] = {{"lf/data.pkl", b.b, b.n},
                       {"lf/byteorder", "little", 6},
                       {"lf/data/0", Dw, sizeof Dw},
                       {"lf/data/1", bw, sizeof bw},
                       {"lf/data/2", Aw, sizeof Aw}};
    return write_zip(path, f, 5);
}

/* the formula of langfix.h in double, one row */
static void reference(const float *h, double *out, int gate)
{
    double z[K], p[K], mx = -1e300, sum = 0, pm = 0;
    for (int k = 0; k < K; k++) {
        z[k] = bw[k];
        for (int i = 0; i < D; i++)
            z[k] += (double)Dw[k * D + i] * h[i];
        mx = z[k] > mx ? z[k] : mx;
    }
    for (int k = 0; k < K; k++)
        sum += p[k] = exp(z[k] - mx);
    for (int k = 0; k < K; k++) {
        p[k] /= sum;
        pm = p[k] > pm ? p[k] : pm;
    }
    double g = 1.0, th = pm < 0.2 ? pm : 0.2;
    if (gate) {
        g = (pm - 0.5) / (0.9 - 0.5);
        g = g < 0 ? 0 : g > 1 ? 1 : g;
    }
    for (int v = 0; v < V; v++) {
        double c = 0, m = -1e300, amax = -1e300;
        for (int k = 0; k < K; k++) {
            c += p[k] * Aw[v * K + k];
            amax = Aw[v * K + k] > amax ? Aw[v * K + k] : amax;
            if (p[k] >= th)
                m = Aw[v * K + k] > m ? Aw[v * K + k] : m;
        }
        if (amax < 0)
            m = 0;
        out[v] = 0.75 * (g * c + (1 - g) * m);
    }
}

int main(void)
{
    char dir[512], path[600];
    const char *tmp = getenv("TMPDIR");
    snprintf(dir, sizeof dir, "%s/janas_test_langfix_XXXXXX",
             tmp && *tmp ? tmp : "/tmp");
    if (!mkdtemp(dir)) {
        fprintf(stderr, "test_langfix: cannot make a directory\n");
        return 1;
    }
    snprintf(path, sizeof path, "%s/lf.pt", dir);
    srand(7);
    for (int i = 0; i < K * D; i++)
        Dw[i] = (float)(rand() % 2001 - 1000) / 250.0f;
    for (int i = 0; i < K; i++)
        bw[i] = (float)(rand() % 201 - 100) / 100.0f;
    /* penalties: 0 where a language writes the token, below elsewhere; row
       4 a script none of them writes */
    for (int v = 0; v < V; v++)
        for (int k = 0; k < K; k++)
            Aw[v * K + k] = v == 4        ? -3.0f - (float)k
                            : (v + k) % 3 ? -(float)(v + 1) * 0.5f
                                          : 0.0f;
    /* rows of hidden states: one the probe is sure of, others less */
    float h[3 * D] = {2.0f,  -1.0f, 0.5f,  1.5f, 0.1f, 0.0f,
                      -0.1f, 0.05f, -0.4f, 0.3f, 0.2f, -0.2f};
    for (int gate = 0; gate < 2; gate++) {
        CHECK(archive(path, gate) == 0, "cannot write %s", path);
        char why[256] = "";
        struct janas_langfix *f = janas_langfix_load(path, D, why, sizeof why);
        CHECK(f != NULL, "gate %d: not loaded: %s", gate, why);
        if (!f)
            continue;
        CHECK(f->k == K && f->d == D && f->v == V && f->gate == gate &&
                  fabsf(f->beta - 0.75f) < 1e-7f &&
                  strcmp(f->langs, "it,en,zh") == 0,
              "gate %d: k %u d %u v %u gate %d beta %g langs %s", gate, f->k,
              f->d, f->v, f->gate, f->beta, f->langs);
        float lg[3 * NV];
        for (int i = 0; i < 3 * NV; i++)
            lg[i] = (float)i;
        janas_langfix_apply(f, NULL, h, lg, 3, NV);
        double worst = 0;
        int gated = 0;
        for (int r = 0; r < 3; r++) {
            double ref[V];
            reference(h + r * D, ref, gate);
            for (int v = 0; v < NV; v++) {
                double want = r * NV + v + (v < V ? ref[v] : 0.0);
                double e = fabs(lg[r * NV + v] - want);
                worst = e > worst ? e : worst;
            }
            /* a row of mild certainty: the gate in between */
            double z[K], mx = -1e300, s = 0, pm = 0;
            for (int k = 0; k < K; k++) {
                z[k] = bw[k];
                for (int i = 0; i < D; i++)
                    z[k] += (double)Dw[k * D + i] * h[r * D + i];
                mx = z[k] > mx ? z[k] : mx;
            }
            for (int k = 0; k < K; k++)
                s += exp(z[k] - mx);
            for (int k = 0; k < K; k++)
                pm = exp(z[k] - mx) / s > pm ? exp(z[k] - mx) / s : pm;
            gated += pm < 0.9;
        }
        CHECK(worst < 1e-4, "gate %d: logits off by %g", gate, worst);
        CHECK(!gate || gated > 0, "no row below the gate: the test tests less");
        janas_langfix_free(f);
    }
    /* a pickle that would call os.system: refused, nothing run */
    CHECK(archive(path, 2) == 0, "cannot write %s", path);
    char why[256] = "";
    struct janas_langfix *f = janas_langfix_load(path, D, why, sizeof why);
    CHECK(!f && strstr(why, "not a tensor's"), "a foreign call: %s (loaded %d)",
          why, f != NULL);
    janas_langfix_free(f);
    /* a model of another width */
    CHECK(archive(path, 1) == 0, "cannot write %s", path);
    f = janas_langfix_load(path, D + 1, why, sizeof why);
    CHECK(!f && strstr(why, "do not fit"), "another width: %s", why);
    janas_langfix_free(f);
    unlink(path);
    rmdir(dir);
    printf("test_langfix: %s\n", failures ? "FAILED" : "ok");
    return failures ? 1 : 0;
}
