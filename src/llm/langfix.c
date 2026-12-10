/* SPDX-License-Identifier: GPL-3.0-or-later
   Copyright (C) 2026 Maurizio Cammalleri */
/*
 * langfix.c - the logits' language correction (langfix.h), and the reader
 * of its file: a PyTorch archive, that is a zip of a pickle and the
 * tensors' bytes. A pickle is a program; this one is never run. Its
 * instructions are read as data, only those that build tuples, lists,
 * dictionaries, strings and numbers, and two calls by name - a tensor
 * rebuilt from its storage, an empty OrderedDict - stand for what they
 * would make. Anything else ends the reading with its name.
 */
#include "langfix.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "common/pool.h"
#include "common/zip.h"

#define MAX_K 64              /* languages */
#define MAX_FILE (256u << 20) /* the archive, read whole */

/* ---- the pickle, read as data ---- */

enum {
    P_NONE,
    P_BOOL,
    P_INT,
    P_FLOAT,
    P_STR,
    P_LIST,
    P_TUPLE,
    P_DICT,
    P_GLOBAL,
    P_MARK,
    P_STORAGE,
    P_TENSOR
};

#define MAX_NODES 4096
#define MAX_DIMS 4

struct pnode {
    int kind;
    long long i;
    double f;
    const char *s; /* P_STR, P_GLOBAL ("module name"), P_STORAGE's key */
    size_t sn;
    int head, tail, next, count; /* a container's items, linked */
    /* P_STORAGE: its key (s); P_TENSOR: its storage's key, offset, dims */
    int nd;
    long long dims[MAX_DIMS], strides[MAX_DIMS], offset;
    int f32; /* a FloatStorage */
};

struct pk {
    struct pnode n[MAX_NODES];
    int nn;
    int stack[512], sp;
    int memo[1024];
    int n_memo;
    char gbuf[4096]; /* the GLOBALs' names */
    size_t gn;
    char *why;
    size_t wn;
};

static int fail(struct pk *k, const char *what)
{
    snprintf(k->why, k->wn, "langfix: %s", what);
    return -1;
}

static int node(struct pk *k, int kind)
{
    if (k->nn == MAX_NODES)
        return -1;
    struct pnode *p = &k->n[k->nn];
    memset(p, 0, sizeof *p);
    p->kind = kind;
    p->head = p->tail = p->next = -1;
    return k->nn++;
}

static int push(struct pk *k, int i)
{
    if (i < 0 || k->sp == (int)(sizeof k->stack / sizeof *k->stack))
        return -1;
    k->stack[k->sp++] = i;
    return 0;
}

static int pop(struct pk *k)
{
    return k->sp > 0 ? k->stack[--k->sp] : -1;
}

/* an item added to a container: a copy, so that a node got again from the
   memo may stand in two of them */
static int add(struct pk *k, int c, int item)
{
    if (c < 0 || item < 0)
        return -1;
    int cp = node(k, 0);
    if (cp < 0)
        return -1;
    k->n[cp] = k->n[item];
    k->n[cp].next = -1;
    struct pnode *ct = &k->n[c];
    if (ct->tail < 0)
        ct->head = cp;
    else
        k->n[ct->tail].next = cp;
    ct->tail = cp;
    ct->count++;
    return 0;
}

/* the items above the topmost mark, into a new container of kind */
static int from_mark(struct pk *k, int kind)
{
    int m = k->sp - 1;
    while (m >= 0 && k->n[k->stack[m]].kind != P_MARK)
        m--;
    if (m < 0)
        return -1;
    int c = node(k, kind);
    if (c < 0)
        return -1;
    for (int i = m + 1; i < k->sp; i++)
        if (add(k, c, k->stack[i]) != 0)
            return -1;
    k->sp = m;
    return c;
}

static int item(const struct pk *k, int c, int i)
{
    int x = k->n[c].head;
    while (x >= 0 && i-- > 0)
        x = k->n[x].next;
    return x;
}

static int is_str(const struct pk *k, int x, const char *s)
{
    return x >= 0 && (k->n[x].kind == P_STR || k->n[x].kind == P_GLOBAL) &&
           k->n[x].sn == strlen(s) && memcmp(k->n[x].s, s, k->n[x].sn) == 0;
}

/* (size) or (stride): a tuple of integers */
static int ints(const struct pk *k, int t, long long *v, int *n)
{
    if (t < 0 || k->n[t].kind != P_TUPLE || k->n[t].count > MAX_DIMS)
        return -1;
    *n = 0;
    for (int x = k->n[t].head; x >= 0; x = k->n[x].next) {
        if (k->n[x].kind != P_INT || k->n[x].i < 0)
            return -1;
        v[(*n)++] = k->n[x].i;
    }
    return 0;
}

/* REDUCE: the two calls known, by name */
static int reduce(struct pk *k)
{
    int args = pop(k), fn = pop(k);
    if (args < 0 || fn < 0 || k->n[fn].kind != P_GLOBAL ||
        k->n[args].kind != P_TUPLE)
        return fail(k, "a call where none was expected");
    if (is_str(k, fn, "collections OrderedDict"))
        return push(k, node(k, P_DICT));
    if (!is_str(k, fn, "torch._utils _rebuild_tensor_v2"))
        return fail(k, "a call that is not a tensor's");
    int st = item(k, args, 0), off = item(k, args, 1), sz = item(k, args, 2),
        sd = item(k, args, 3);
    int t = node(k, P_TENSOR);
    if (t < 0 || st < 0 || k->n[st].kind != P_STORAGE || off < 0 ||
        k->n[off].kind != P_INT)
        return fail(k, "a tensor without its storage");
    struct pnode *tn = &k->n[t];
    int ns = 0;
    if (ints(k, sz, tn->dims, &tn->nd) != 0 ||
        ints(k, sd, tn->strides, &ns) != 0 || ns != tn->nd)
        return fail(k, "a tensor's shape");
    tn->s = k->n[st].s;
    tn->sn = k->n[st].sn;
    tn->f32 = k->n[st].f32;
    tn->offset = k->n[off].i;
    return push(k, t);
}

/* BINPERSID: ('storage', torch.<Type>Storage, key, location, numel) */
static int persid(struct pk *k)
{
    int t = pop(k);
    if (t < 0 || k->n[t].kind != P_TUPLE || k->n[t].count < 5 ||
        !is_str(k, item(k, t, 0), "storage"))
        return fail(k, "a persistent id that is not a storage");
    int ty = item(k, t, 1), key = item(k, t, 2);
    if (ty < 0 || k->n[ty].kind != P_GLOBAL || key < 0 ||
        k->n[key].kind != P_STR)
        return fail(k, "a storage's type or key");
    int s = node(k, P_STORAGE);
    if (s < 0)
        return -1;
    k->n[s].s = k->n[key].s;
    k->n[s].sn = k->n[key].sn;
    k->n[s].f32 = is_str(k, ty, "torch FloatStorage");
    return push(k, s);
}

static uint32_t le(const uint8_t *p, int n)
{
    uint32_t v = 0;
    for (int i = n - 1; i >= 0; i--)
        v = v << 8 | p[i];
    return v;
}

/* the pickle's top object, or -1 */
static int unpickle(struct pk *k, const uint8_t *p, size_t n)
{
    size_t i = 0;
#define NEED(m)                                                                \
    do {                                                                       \
        if (n - i < (size_t)(m))                                               \
            return fail(k, "the pickle ends early");                           \
    } while (0)
    while (i < n) {
        uint8_t op = p[i++];
        int x, c;
        switch (op) {
        case 0x80: /* PROTO */
            NEED(1);
            i++;
            break;
        case 0x95: /* FRAME */
            NEED(8);
            i += 8;
            break;
        case '}':
            if (push(k, node(k, P_DICT)))
                return -1;
            break;
        case ']':
            if (push(k, node(k, P_LIST)))
                return -1;
            break;
        case ')':
            if (push(k, node(k, P_TUPLE)))
                return -1;
            break;
        case '(':
            if (push(k, node(k, P_MARK)))
                return -1;
            break;
        case 'X':    /* BINUNICODE */
        case 0x8c: { /* SHORT_BINUNICODE */
            int w = op == 'X' ? 4 : 1;
            NEED(w);
            uint32_t len = le(p + i, w);
            i += (size_t)w;
            NEED(len);
            if ((x = node(k, P_STR)) < 0)
                return -1;
            k->n[x].s = (const char *)p + i;
            k->n[x].sn = len;
            i += len;
            if (push(k, x))
                return -1;
            break;
        }
        case 'c': { /* GLOBAL: "module\nname\n" */
            const uint8_t *a = memchr(p + i, '\n', n - i), *b;
            if (!a || !(b = memchr(a + 1, '\n', n - (size_t)(a + 1 - p))))
                return fail(k, "a GLOBAL without its name");
            size_t ln = (size_t)(b - (p + i));
            if (k->gn + ln + 1 > sizeof k->gbuf || (x = node(k, P_GLOBAL)) < 0)
                return -1;
            char *g = k->gbuf + k->gn;
            memcpy(g, p + i, ln);
            g[a - (p + i)] = ' ';
            g[ln] = 0;
            k->n[x].s = g;
            k->n[x].sn = ln;
            k->gn += ln + 1;
            i = (size_t)(b - p) + 1;
            if (push(k, x))
                return -1;
            break;
        }
        case 'K':
        case 'M':
        case 'J': {
            int w = op == 'K' ? 1 : op == 'M' ? 2 : 4;
            NEED(w);
            if ((x = node(k, P_INT)) < 0)
                return -1;
            uint32_t v = le(p + i, w);
            k->n[x].i = op == 'J' ? (long long)(int32_t)v : (long long)v;
            i += (size_t)w;
            if (push(k, x))
                return -1;
            break;
        }
        case 0x8a: { /* LONG1 */
            NEED(1);
            int w = p[i++];
            NEED(w);
            if (w > 8 || (x = node(k, P_INT)) < 0)
                return fail(k, "a long integer");
            unsigned long long v = 0;
            for (int j = w - 1; j >= 0; j--)
                v = v << 8 | p[i + (size_t)j];
            if (w && w < 8 && (p[i + (size_t)w - 1] & 0x80))
                v |= ~0ull << (8 * w);
            k->n[x].i = (long long)v;
            i += (size_t)w;
            if (push(k, x))
                return -1;
            break;
        }
        case 'G': { /* BINFLOAT, big-endian */
            NEED(8);
            unsigned long long v = 0;
            for (int j = 0; j < 8; j++)
                v = v << 8 | p[i + (size_t)j];
            i += 8;
            double d;
            memcpy(&d, &v, sizeof d);
            if ((x = node(k, P_FLOAT)) < 0)
                return -1;
            k->n[x].f = d;
            if (push(k, x))
                return -1;
            break;
        }
        case 0x88:
        case 0x89:
            if ((x = node(k, P_BOOL)) < 0)
                return -1;
            k->n[x].i = op == 0x88;
            if (push(k, x))
                return -1;
            break;
        case 'N':
            if (push(k, node(k, P_NONE)))
                return -1;
            break;
        case 't':
        case 'l':
        case 'd':
            if ((c = from_mark(k, op == 't'   ? P_TUPLE
                                  : op == 'l' ? P_LIST
                                              : P_DICT)) < 0 ||
                push(k, c))
                return fail(k, "a tuple, list or dict without its mark");
            break;
        case 0x85:
        case 0x86:
        case 0x87: {
            int m = op - 0x84;
            if (k->sp < m || (c = node(k, P_TUPLE)) < 0)
                return fail(k, "a short tuple");
            for (int j = k->sp - m; j < k->sp; j++)
                if (add(k, c, k->stack[j]))
                    return -1;
            k->sp -= m;
            if (push(k, c))
                return -1;
            break;
        }
        case 'a': /* APPEND */
            x = pop(k);
            if (k->sp < 1 || add(k, k->stack[k->sp - 1], x))
                return fail(k, "an append");
            break;
        case 'e':   /* APPENDS */
        case 'u': { /* SETITEMS: keys and values in turn */
            int m = k->sp - 1;
            while (m >= 0 && k->n[k->stack[m]].kind != P_MARK)
                m--;
            if (m < 1)
                return fail(k, "items without their mark");
            c = k->stack[m - 1];
            for (int j = m + 1; j < k->sp; j++)
                if (add(k, c, k->stack[j]))
                    return -1;
            k->sp = m;
            break;
        }
        case 's': { /* SETITEM */
            int v = pop(k), key = pop(k);
            if (k->sp < 1 || add(k, k->stack[k->sp - 1], key) ||
                add(k, k->stack[k->sp - 1], v))
                return fail(k, "a dict's item");
            break;
        }
        case 'Q':
            if (persid(k))
                return -1;
            break;
        case 'R':
            if (reduce(k))
                return -1;
            break;
        case 'q':
        case 'r': { /* BINPUT, LONG_BINPUT */
            int w = op == 'q' ? 1 : 4;
            NEED(w);
            uint32_t at = le(p + i, w);
            i += (size_t)w;
            if (at >= 1024 || k->sp < 1)
                return fail(k, "a memo too large");
            k->memo[at] = k->stack[k->sp - 1];
            break;
        }
        case 0x94: /* MEMOIZE */
            if (k->n_memo >= 1024 || k->sp < 1)
                return fail(k, "a memo too large");
            k->memo[k->n_memo++] = k->stack[k->sp - 1];
            break;
        case 'h':
        case 'j': { /* BINGET, LONG_BINGET */
            int w = op == 'h' ? 1 : 4;
            NEED(w);
            uint32_t at = le(p + i, w);
            i += (size_t)w;
            if (at >= 1024 || k->memo[at] < 0 || push(k, k->memo[at]))
                return fail(k, "a memo not set");
            break;
        }
        case '.':
            return k->sp == 1 ? k->stack[0] : fail(k, "a pickle's end");
        default: {
            char w[64];
            snprintf(w, sizeof w, "an instruction not read (0x%02x)", op);
            return fail(k, w);
        }
        }
    }
#undef NEED
    return fail(k, "a pickle without its end");
}

/* the value of the dictionary d at key */
static int lookup(const struct pk *k, int d, const char *key)
{
    for (int x = k->n[d].head; x >= 0 && k->n[x].next >= 0;
         x = k->n[k->n[x].next].next)
        if (is_str(k, x, key))
            return k->n[x].next;
    return -1;
}

static int number(const struct pk *k, int x, double *v)
{
    if (x < 0)
        return -1;
    if (k->n[x].kind == P_FLOAT)
        *v = k->n[x].f;
    else if (k->n[x].kind == P_INT)
        *v = (double)k->n[x].i;
    else
        return -1;
    return 0;
}

/* ---- the archive ---- */

/* the archive's pickle and tensors' bytes, copied: janas_zip_each frees
   each file after its turn */
struct entries {
    uint8_t *pkl;
    size_t pkl_n;
    struct {
        char key[32];
        uint8_t *p;
        size_t n;
    } data[16];
    int n_data;
};

static uint8_t *copy(const uint8_t *p, size_t n)
{
    uint8_t *c = malloc(n ? n : 1);
    if (c && n)
        memcpy(c, p, n);
    return c;
}

static void entries_free(struct entries *e)
{
    free(e->pkl);
    for (int i = 0; i < e->n_data; i++)
        free(e->data[i].p);
}

static int each(void *ctx, const char *name, size_t name_n, const uint8_t *p,
                size_t p_n)
{
    struct entries *e = ctx;
    /* "<folder>/data.pkl", "<folder>/data/<key>" */
    const char *s = memchr(name, '/', name_n);
    if (!s)
        return 0;
    size_t rest = name_n - (size_t)(s + 1 - name);
    if (rest == 8 && memcmp(s + 1, "data.pkl", 8) == 0 && !e->pkl) {
        if (!(e->pkl = copy(p, p_n)))
            return -1;
        e->pkl_n = p_n;
    } else if (rest > 5 && rest < 5 + 31 && memcmp(s + 1, "data/", 5) == 0 &&
               e->n_data < 16) {
        memcpy(e->data[e->n_data].key, s + 6, rest - 5);
        e->data[e->n_data].key[rest - 5] = 0;
        if (!(e->data[e->n_data].p = copy(p, p_n)))
            return -1;
        e->data[e->n_data].n = p_n;
        e->n_data++;
    }
    return 0;
}

/* the tensor at key in the pickle's dictionary, float32, contiguous, of nd
   dimensions: a copy, its dimensions in dims */
static float *tensor(struct pk *k, const struct entries *e, int top,
                     const char *key, int nd, long long *dims)
{
    int t = lookup(k, top, key);
    char w[96];
    if (t < 0 || k->n[t].kind != P_TENSOR || k->n[t].nd != nd || !k->n[t].f32) {
        snprintf(w, sizeof w, "no float tensor %s of %d dimensions", key, nd);
        fail(k, w);
        return NULL;
    }
    const struct pnode *tn = &k->n[t];
    long long count = 1, step = 1;
    for (int i = nd - 1; i >= 0; i--) {
        if (tn->dims[i] <= 0 || tn->dims[i] > (1ll << 31) ||
            tn->strides[i] != step) {
            snprintf(w, sizeof w, "tensor %s not contiguous", key);
            fail(k, w);
            return NULL;
        }
        dims[i] = tn->dims[i];
        count *= tn->dims[i];
        step *= tn->dims[i];
    }
    for (int i = 0; i < e->n_data; i++)
        if (strlen(e->data[i].key) == tn->sn &&
            memcmp(e->data[i].key, tn->s, tn->sn) == 0) {
            if ((unsigned long long)(tn->offset + count) * 4 > e->data[i].n)
                break;
            float *f = malloc((size_t)count * sizeof(float));
            if (!f)
                break;
            memcpy(f, e->data[i].p + (size_t)tn->offset * 4,
                   (size_t)count * sizeof(float));
            return f;
        }
    snprintf(w, sizeof w, "tensor %s's bytes missing or short", key);
    fail(k, w);
    return NULL;
}

void janas_langfix_free(struct janas_langfix *f)
{
    if (!f)
        return;
    free(f->D);
    free(f->b);
    free(f->A);
    free(f->claimed);
    free(f);
}

struct janas_langfix *janas_langfix_load(const char *path, uint32_t d,
                                         char *why, size_t wn)
{
    struct janas_langfix *f = NULL;
    struct pk *k = NULL;
    uint8_t *z = NULL;
    FILE *fp = fopen(path, "rb");
    if (!fp) {
        snprintf(why, wn, "langfix: cannot open %s", path);
        return NULL;
    }
    long size = fseek(fp, 0, SEEK_END) == 0 ? ftell(fp) : -1;
    if (size <= 0 || (unsigned long)size > MAX_FILE ||
        fseek(fp, 0, SEEK_SET) != 0 || !(z = malloc((size_t)size)) ||
        fread(z, 1, (size_t)size, fp) != (size_t)size) {
        fclose(fp);
        free(z);
        snprintf(why, wn, "langfix: cannot read %s", path);
        return NULL;
    }
    fclose(fp);
    struct entries e = {0};
    char zw[160] = "";
    int zr = janas_zip_each(z, (size_t)size, MAX_FILE, each, &e, zw, sizeof zw);
    free(z);
    z = NULL;
    if (zr != 0 || !e.pkl) {
        snprintf(why, wn, "langfix: %s is not a PyTorch archive%s%s", path,
                 zw[0] ? ": " : "", zw);
        entries_free(&e);
        return NULL;
    }
    if (!(k = calloc(1, sizeof *k)) || !(f = calloc(1, sizeof *f))) {
        snprintf(why, wn, "langfix: no memory");
        goto bad;
    }
    k->why = why;
    k->wn = wn;
    memset(k->memo, 0xff, sizeof k->memo);
    int top = unpickle(k, e.pkl, e.pkl_n);
    if (top < 0)
        goto bad;
    if (k->n[top].kind != P_DICT) {
        fail(k, "the archive's object is not a dictionary");
        goto bad;
    }
    long long dd[2], bd[1], ad[2];
    if (!(f->D = tensor(k, &e, top, "D", 2, dd)) ||
        !(f->b = tensor(k, &e, top, "b", 1, bd)) ||
        !(f->A = tensor(k, &e, top, "A", 2, ad)))
        goto bad;
    if (dd[0] < 1 || dd[0] > MAX_K || bd[0] != dd[0] || ad[1] != dd[0] ||
        dd[1] != (long long)d) {
        snprintf(why, wn,
                 "langfix: shapes D %lldx%lld, b %lld, A %lldx%lld do not fit "
                 "a model %u wide",
                 dd[0], dd[1], bd[0], ad[0], ad[1], d);
        goto bad;
    }
    f->k = (uint32_t)dd[0];
    f->d = d;
    f->v = (uint32_t)ad[0];
    double v;
    f->beta = number(k, lookup(k, top, "beta"), &v) == 0 ? (float)v : 1.0f;
    double t0, t1, rho;
    f->gate = number(k, lookup(k, top, "gate_t0"), &t0) == 0 &&
              number(k, lookup(k, top, "gate_t1"), &t1) == 0 &&
              number(k, lookup(k, top, "gate_rho"), &rho) == 0 && t1 > t0;
    if (f->gate) {
        f->t0 = (float)t0;
        f->t1 = (float)t1;
        f->rho = (float)rho;
    }
    int l = lookup(k, top, "langs");
    if (l >= 0 && k->n[l].kind == P_LIST)
        for (int x = k->n[l].head; x >= 0; x = k->n[x].next)
            if (k->n[x].kind == P_STR) {
                size_t at = strlen(f->langs);
                snprintf(f->langs + at, sizeof f->langs - at, "%s%.*s",
                         at ? "," : "", (int)k->n[x].sn, k->n[x].s);
            }
    if (!(f->claimed = malloc(f->v))) {
        snprintf(why, wn, "langfix: no memory");
        goto bad;
    }
    for (uint32_t r = 0; r < f->v; r++) {
        const float *a = f->A + (size_t)r * f->k;
        float mx = a[0];
        for (uint32_t j = 1; j < f->k; j++)
            mx = a[j] > mx ? a[j] : mx;
        f->claimed[r] = mx >= 0.0f;
    }
    free(k);
    entries_free(&e);
    return f;
bad:
    janas_langfix_free(f);
    free(k);
    entries_free(&e);
    return NULL;
}

/* ---- the correction ---- */

struct apply_job {
    const struct janas_langfix *f;
    float *logits;
    uint32_t n, n_vocab, nv;
    const float *p;     /* [n][k] */
    const float *g;     /* [n] */
    const uint64_t *ok; /* [n]: the plausible languages */
};

static void apply_worker(void *arg, int tid, int n_threads)
{
    const struct apply_job *j = arg;
    const struct janas_langfix *f = j->f;
    uint32_t k = f->k,
             per = (j->nv + (uint32_t)n_threads - 1) / (uint32_t)n_threads,
             lo = (uint32_t)tid * per, hi = lo + per < j->nv ? lo + per : j->nv;
    for (uint32_t v = lo; v < hi; v++) {
        const float *a = f->A + (size_t)v * k;
        for (uint32_t r = 0; r < j->n; r++) {
            const float *p = j->p + (size_t)r * k;
            float c = 0.0f;
            for (uint32_t q = 0; q < k; q++)
                c += p[q] * a[q];
            float g = j->g[r];
            if (g < 1.0f) {
                float m = 0.0f;
                if (f->claimed[v]) {
                    m = -INFINITY;
                    for (uint32_t q = 0; q < k; q++)
                        if (j->ok[r] >> q & 1)
                            m = a[q] > m ? a[q] : m;
                }
                c = g * c + (1.0f - g) * m;
            }
            j->logits[(size_t)r * j->n_vocab + v] += f->beta * c;
        }
    }
}

void janas_langfix_apply(const struct janas_langfix *f, struct janas_pool *pool,
                         const float *h, float *logits, uint32_t n,
                         uint32_t n_vocab)
{
    if (!f || !n)
        return;
    uint32_t k = f->k;
    float *p = malloc((size_t)n * k * sizeof(float) + n * sizeof(float));
    uint64_t *ok = malloc(n * sizeof(uint64_t));
    if (!p || !ok) {
        free(p);
        free(ok);
        return;
    }
    float *g = p + (size_t)n * k;
    for (uint32_t r = 0; r < n; r++) {
        const float *x = h + (size_t)r * f->d;
        float *pr = p + (size_t)r * k, mx = -INFINITY;
        for (uint32_t q = 0; q < k; q++) {
            const float *w = f->D + (size_t)q * f->d;
            double s = f->b[q];
            for (uint32_t i = 0; i < f->d; i++)
                s += (double)w[i] * x[i];
            pr[q] = (float)s;
            mx = pr[q] > mx ? pr[q] : mx;
        }
        double sum = 0;
        for (uint32_t q = 0; q < k; q++)
            sum += pr[q] = expf(pr[q] - mx);
        float pm = 0.0f;
        for (uint32_t q = 0; q < k; q++) {
            pr[q] = (float)(pr[q] / sum);
            pm = pr[q] > pm ? pr[q] : pm;
        }
        g[r] = 1.0f;
        ok[r] = 0;
        if (f->gate) {
            float t = (pm - f->t0) / (f->t1 - f->t0);
            g[r] = t < 0.0f ? 0.0f : t > 1.0f ? 1.0f : t;
            float th = pm < f->rho ? pm : f->rho;
            for (uint32_t q = 0; q < k; q++)
                if (pr[q] >= th)
                    ok[r] |= 1ull << q;
        }
    }
    struct apply_job j = {.f = f,
                          .logits = logits,
                          .n = n,
                          .n_vocab = n_vocab,
                          .nv = f->v < n_vocab ? f->v : n_vocab,
                          .p = p,
                          .g = g,
                          .ok = ok};
    if (pool)
        janas_pool_run(pool, apply_worker, &j);
    else
        apply_worker(&j, 0, 1);
    free(p);
    free(ok);
}
