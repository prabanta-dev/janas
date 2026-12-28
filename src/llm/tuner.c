/* SPDX-License-Identifier: GPL-3.0-or-later
   Copyright (C) 2026 Maurizio Cammalleri */
/*
 * tuner.c - self-tuning on real passes (see tuner.h).
 */
#include "tuner.h"

#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#define WARM_PASSES 1 /* first pass of a class per session: not measured */
#define MARGIN 0.97   /* an alternative must beat the default by 3% */
#define TRIES 3       /* measurements of each candidate before choosing */
/* a try this many times slower than the median of the class's last tries
   on the same devices is dropped (outlier); a saved choice whose first
   STALE_PASSES passes all cost this many times more or less than when it
   was saved is measured again (check_saved) */
#define OUTLIER 3.0
#define STALE_PASSES 3

/* JANAS_TUNE_TRACE=1: the threads settled, every try of an alternative
   after that (against the choice's mean) and the threads moved, on
   stderr: what a long chat does, which the tests only simulate */
static int tracing(void)
{
    static int on = -1;
    if (on < 0)
        on = getenv("JANAS_TUNE_TRACE") && atoi(getenv("JANAS_TUNE_TRACE")) > 0;
    return on;
}

int janas_tune_class(uint32_t n_tokens)
{
    return n_tokens <= 1                  ? 0
           : n_tokens <= 16               ? 1
           : n_tokens >= JANAS_TUNE_BLOCK ? 2
                                          : 3;
}

void janas_tuner_init(struct janas_tuner *t, const struct janas_tune_cand *c,
                      int n, const int def[JANAS_TUNE_CLASSES], int fixed)
{
    memset(t, 0, sizeof(*t));
    t->forced = -1;
    if (n > JANAS_TUNE_MAX_CANDS)
        n = JANAS_TUNE_MAX_CANDS;
    memcpy(t->cand, c, (size_t)n * sizeof(*c));
    t->n_cand = n;
    t->fixed = fixed || n < 2;
    for (int k = 0; k < JANAS_TUNE_CLASSES; k++) {
        t->cls[k].def = def[k] < n ? def[k] : 0;
        t->cls[k].alone = -1;
        t->cls[k].dev = -1;
        t->cls[k].ref = t->cls[k].pend = -1;
    }
}

/* GPU candidates: only when allowed, and for one token only where the
   GPU takes single-token products (elsewhere they would differ only by the
   power its keep-alive costs) */
/* the user's choice of devices for the class allows this candidate */
static int allowed(const struct janas_tuner *t, int cls, int i)
{
    int combo = (t->cand[i].gpu ? 1 : 0) | (t->cand[i].npu ? 2 : 0);
    return !t->allowed[cls] || (t->allowed[cls] >> combo & 1);
}

/* the CPU alone for blocks only; once settled, the side settled */
static int same_side(const struct janas_tuner *t, int cls, int i)
{
    if (cls != 2)
        return !t->cand[i].alone;
    return t->cls[cls].alone < 0 || t->cand[i].alone == t->cls[cls].alone;
}

static int devices_of(const struct janas_tune_cand *c)
{
    return (c->gpu ? 1 : 0) | (c->npu ? 2 : 0) | (c->alone ? 4 : 0);
}

/*
 * Blocks try the devices first, then the threads: the devices at the
 * default's threads, then the other threads on the devices that won. Every
 * pair tried in turn took 60 blocks with an NPU, a GPU and four thread
 * counts (20 candidates, three tries each), Qwen3-4B's first 30,000 or so
 * tokens of prompts read at 109-149 tokens/s against the NPU's 350 - where
 * the threads changed a block's time by 3% at most beside the GPU or the
 * NPU (3 Dec 2026). Now 5 devices then 3 thread counts.
 */
static int in_phase(const struct janas_tuner *t, int cls, int i)
{
    if (cls != 2 || t->cls[cls].threads)
        return 1;
    if (t->cls[cls].dev < 0)
        return t->cand[i].threads == t->cand[t->cls[cls].def].threads;
    return devices_of(&t->cand[i]) == t->cls[cls].dev;
}

static int usable(const struct janas_tuner *t, int cls, int i)
{
    return allowed(t, cls, i) && same_side(t, cls, i) && in_phase(t, cls, i) &&
           (!t->cand[i].npu || cls == 2) &&
           (!t->cand[i].gpu || (t->allow_gpu && (cls > 0 || t->gpu_one))) &&
           (!t->cls[cls].threads || t->cand[i].threads == t->cls[cls].threads);
}

/* The default of a class: its own, or once the threads are settled the
   candidate with those threads and the default's devices (no GPU unless
   the default has it), on the side settled for blocks (the CPU alone or
   not) */
static int class_def(const struct janas_tuner *t, int cls)
{
    int def = t->cls[cls].def;
    /* the user's devices: the allowed candidate of the default's threads
       (or the settled ones), else the first allowed */
    if (!allowed(t, cls, def)) {
        int th = t->cls[cls].threads ? t->cls[cls].threads
                                     : t->cand[def].threads,
            first = -1;
        for (int i = 0; i < t->n_cand; i++)
            if (allowed(t, cls, i) && same_side(t, cls, i) &&
                (!t->cand[i].npu || cls == 2)) {
                if (t->cand[i].threads == th)
                    return i;
                if (first < 0)
                    first = i;
            }
        if (first >= 0)
            return first;
    }
    int alone = t->cls[cls].alone > 0;
    if (!t->cls[cls].threads || (t->cand[def].threads == t->cls[cls].threads &&
                                 t->cand[def].alone == alone))
        return def;
    for (int i = 0; i < t->n_cand; i++)
        if (!t->cand[i].gpu && !t->cand[i].npu && t->cand[i].alone == alone &&
            allowed(t, cls, i) && t->cand[i].threads == t->cls[cls].threads)
            return i;
    return def;
}

/* Blocks: once the devices at the default's threads have their tries, the
   best one's devices are kept for the tries of the threads */
static void settle_devices(struct janas_tuner *t, int cls)
{
    if (cls != 2 || t->cls[cls].threads || t->cls[cls].dev >= 0)
        return;
    for (int i = 0; i < t->n_cand; i++)
        if (usable(t, cls, i) && t->cls[cls].tried[i] < TRIES)
            return;
    int b = janas_tuner_best(t, cls);
    t->cls[cls].dev = devices_of(&t->cand[b]);
    if (tracing())
        fprintf(stderr, "tune class %d pass %u: devices settled on%s\n", cls,
                t->cls[cls].passes,
                janas_tune_devices(&t->cand[b])[0]
                    ? janas_tune_devices(&t->cand[b])
                    : " the CPU");
}

/* Once every candidate has its tries, the threads of the best are kept */
static void settle_threads(struct janas_tuner *t, int cls)
{
    if (t->cls[cls].threads)
        return;
    for (int i = 0; i < t->n_cand; i++)
        if (usable(t, cls, i) && t->cls[cls].tried[i] < TRIES)
            return;
    int b = janas_tuner_best(t, cls);
    t->cls[cls].threads = t->cand[b].threads;
    if (cls == 2)
        t->cls[cls].alone = t->cand[b].alone;
    /* blocks: the other devices at these threads take the means they had at
       the default's, so that they are not explored all over again (and
       the saved profile and the report have a figure for them) */
    if (cls == 2 && t->cls[cls].dev >= 0) {
        int dt = t->cand[t->cls[cls].def].threads;
        for (int i = 0; i < t->n_cand; i++) {
            if (!usable(t, cls, i) || t->cls[cls].tried[i] >= TRIES)
                continue;
            for (int j = 0; j < t->n_cand; j++)
                if (t->cand[j].threads == dt &&
                    devices_of(&t->cand[j]) == devices_of(&t->cand[i]) &&
                    t->cls[cls].tried[j] >= TRIES) {
                    t->cls[cls].cost[i] = t->cls[cls].cost[j];
                    t->cls[cls].rel[i] = t->cls[cls].rel[j];
                    t->cls[cls].nrel[i] = t->cls[cls].nrel[j];
                    t->cls[cls].tried[i] = TRIES;
                    break;
                }
        }
    }
    if (tracing())
        fprintf(stderr, "tune class %d pass %u: threads settled on %d%s\n", cls,
                t->cls[cls].passes, t->cls[cls].threads,
                t->cand[b].alone ? ", the CPU alone" : "");
}

const char *janas_tune_devices(const struct janas_tune_cand *c)
{
    return c->alone           ? ", the CPU alone"
           : c->gpu && c->npu ? " + GPU + NPU"
           : c->gpu           ? " + GPU"
           : c->npu           ? " + NPU"
                              : "";
}

void janas_tuner_allow(struct janas_tuner *t, int cls, int mask)
{
    if (cls < 0 || cls >= JANAS_TUNE_CLASSES)
        return;
    t->allowed[cls] = mask;
    /* the default among the allowed (a fixed tuner runs it as it is) */
    t->cls[cls].def = class_def(t, cls);
}

/* The settling that unforced passes do as they pick (janas_tuner_pick),
   done once the forced ones end: their costs are every candidate's, but
   without it the blocks' choice stayed among the default's threads -
   janas-bench reported 8 threads, the CPU alone, at 211.7 tokens/s where
   its 24 read the prompt at 283.2 (issue #95) */
static void settle_all(struct janas_tuner *t)
{
    for (int cls = 0; cls < JANAS_TUNE_CLASSES; cls++) {
        settle_devices(t, cls);
        settle_threads(t, cls);
    }
}

void janas_tuner_force(struct janas_tuner *t, int cand)
{
    int was = t->forced;
    t->forced = cand >= 0 && cand < t->n_cand ? cand : -1;
    if (was >= 0 && t->forced < 0 && !t->fixed)
        settle_all(t);
}

void janas_tuner_allow_gpu(struct janas_tuner *t, int allow)
{
    t->allow_gpu = allow;
}

void janas_tuner_allow_gpu_one(struct janas_tuner *t, int allow)
{
    t->gpu_one = allow;
}

/* How much power a candidate's devices draw, the least first: the NPU,
   the GPU with it, the GPU, the CPU */
static int next_try(const struct janas_tuner *t, int cls, int ref);

static int thirst(const struct janas_tune_cand *c)
{
    return c->npu && !c->gpu ? 0 : c->npu ? 1 : c->gpu ? 2 : 3;
}

int janas_tuner_best(const struct janas_tuner *t, int cls)
{
    /* the fastest, but candidates within MARGIN of it are level -
       measurements are noisy - and among them the devices that draw the
       least power, then the threads that use the least of the CPU's weaker
       resources (janas_tune_cand.weight), then the default, then the
       fastest (4 Dec 2026: the best performance, the NPU or GPU where they
       only match the CPU). The threads: a sibling thread shares its core,
       an efficiency core is slower and shares a cache, and both draw
       power; on the development laptop (Core Ultra 9 185H, 6 performance
       cores with siblings, 8 efficiency cores) Qwen3.6-35B-A3B's passes of
       2-16 and 17-63 tokens chose 14 threads (25.2 and 14.2 ms a token)
       where 6 measured about the same, and on the 6 performance cores one
       thread each against two wrote 10.9-11.1 tokens/s against 10.1-11.0
       and verified 2 tokens in 124-132 ms against 137-172 (9 Dec 2026); a
       Ryzen 7 4800H's verifications went to its 16 threads where 8 were
       faster. So more threads, or weaker ones, are kept only when they
       beat the lighter candidate by the margin.
       The default's mean counts from its first measurement: waiting for
       all its tries let any alternative tried three times win, even a
       slower one - Qwen3.5-2B's blocks went to 20 threads (3.68 ms a
       token) over the default's 12 (3.22, measured twice) (10 Oct 2026) */
    int def = class_def(t, cls);
    const struct janas_tune_state *k = &t->cls[cls];
    double lo = k->tried[def] > 0 ? k->cost[def] : 1e30;
    for (int i = 0; i < t->n_cand; i++)
        if (i != def && usable(t, cls, i) && k->tried[i] >= TRIES &&
            k->cost[i] < lo)
            lo = k->cost[i];
    int best = -1;
    for (int i = 0; i < t->n_cand; i++) {
        int in = i == def ? k->tried[i] > 0
                          : usable(t, cls, i) && k->tried[i] >= TRIES;
        if (!in || k->cost[i] * MARGIN > lo)
            continue;
        if (best < 0) {
            best = i;
            continue;
        }
        int a = thirst(&t->cand[i]), b = thirst(&t->cand[best]),
            wa = t->cand[i].weight, wb = t->cand[best].weight;
        if (a != b                        ? a < b
            : wa != wb                    ? wa < wb
            : (i == def) != (best == def) ? i == def
                                          : k->cost[i] < k->cost[best])
            best = i;
    }
    return best >= 0 ? best : def;
}

/*
 * Blocks: the tries between two passes of a reference. A block's cost per
 * token grows with its position in the context, and a prompt's blocks run
 * one after another: tried in turn, the NPU's tries fell on the deep
 * blocks of a 4,096-token prompt and the GPU + NPU's near its start, and
 * Qwen3-4B's prompts settled on the GPU + NPU at some 270 tokens/s
 * against the NPU's 350 (3 Dec 2026). A try's ratio to the mean of the
 * reference's passes just before and after it cancels that drift, on any
 * device, with no model of the costs; the reference is the fastest
 * candidate known after a first try each, so its passes cost little: a
 * reference's error shifts the ratios measured against it alike, and the
 * close calls (the threads on one device) are made against the same one.
 */
static int pick_between(struct janas_tuner *t, int cls)
{
    struct janas_tune_state *k = &t->cls[cls];
    if (k->ref < 0) {
        k->ref = class_def(t, cls);
        k->rel[k->ref] = 1.0;
    }
    /* no reference passed yet in this session: a try all the same where
       passes of it are kept from an earlier one (kept_pass) */
    if (k->pend >= 0 || (!k->ref_seen && !k->hn) || k->shift) {
        k->shift = 0;
        return k->ref;
    }
    int next = next_try(t, cls, k->ref);
    if (next < 0)
        return k->ref; /* only the reference's own tries are missing */
    t->trying = 1;
    return next;
}

static int in_order(uint32_t a, uint32_t b)
{
    return a == UINT32_MAX || b == UINT32_MAX || a <= b;
}

/* a pass of the reference (or the choice) c, kept for the tries after */
static void remember(struct janas_tune_state *k, int c, double sec,
                     uint32_t pos, uint32_t n)
{
    k->ref_s = sec;
    k->ref_pos = pos;
    k->ref_c = c;
    k->ref_seen = 1;
    int h = k->hn++ % JANAS_TUNE_HIST;
    k->hpos[h] = pos;
    k->htok[h] = n;
    k->hs[h] = sec;
    k->hc[h] = (int8_t)c;
}

/* The reference c's cost per token on a pass at pos of n tokens, from its
   passes kept - this session's or a saved one's - 0: none. A block's cost
   per token grows with its depth and shrinks with its length (the weights
   read once for more tokens): only the same position and length compare. */
static double kept_pass(const struct janas_tune_state *k, int c, uint32_t pos,
                        uint32_t n)
{
    if (!n || pos == UINT32_MAX)
        return 0;
    int m = k->hn < JANAS_TUNE_HIST ? (int)k->hn : JANAS_TUNE_HIST;
    for (int i = 1; i <= m; i++) {
        int h = (int)((k->hn - (uint32_t)i) % JANAS_TUNE_HIST);
        if (k->hc[h] == c && k->hpos[h] == pos && k->htok[h] == n)
            return k->hs[h];
    }
    return 0;
}

/* The least tried candidate of the class still to try, but ref; -1: none */
static int next_try(const struct janas_tuner *t, int cls, int ref)
{
    int next = -1;
    for (int i = 0; i < t->n_cand; i++)
        if (i != ref && usable(t, cls, i) && t->cls[cls].tried[i] < TRIES &&
            (next < 0 || t->cls[cls].tried[i] < t->cls[cls].tried[next]))
            next = i;
    return next;
}

/*
 * The reference c's cost where the pending try ran: the mean of its passes
 * just before and after it (sec at pos), both on its side of any fall (a
 * new prompt) - one alone is a block's growth away, 25% at long context.
 * Else its last pass at the try's very position, as prompts that repeat
 * their lengths give: prompts of two blocks put every try next to a fall.
 * 0: none, the try is made again.
 */
static double around(const struct janas_tune_state *k, int c, double sec,
                     uint32_t pos)
{
    double a = k->pend_prev, b = in_order(k->pend_pos, pos) ? sec : 0;
    if (a > 0 && b > 0)
        return 0.5 * (a + b);
    if (k->pend_pos == pos && b > 0)
        return b;
    int n = k->hn < JANAS_TUNE_HIST ? k->hn : JANAS_TUNE_HIST;
    for (int i = 1; i <= n; i++) {
        int h = (k->hn - i) % JANAS_TUNE_HIST;
        if (k->hc[h] == c && k->hpos[h] == k->pend_pos &&
            k->pend_pos != UINT32_MAX)
            return k->hs[h];
    }
    return 0;
}

/* every candidate with ratios: its cost at the reference's last pass */
static void rescale(struct janas_tuner *t, int cls)
{
    struct janas_tune_state *k = &t->cls[cls];
    double s = k->ref_s / k->rel[k->ref];
    for (int i = 0; i < t->n_cand; i++)
        if (k->rel[i] > 0) /* the first reference too, once replaced */
            k->cost[i] = k->rel[i] * s;
}

/* a candidate's devices as a bit of janas_tune_state.warm */
static unsigned dev_bit(const struct janas_tune_cand *c)
{
    return 1u << ((c->gpu ? 1 : 0) | (c->npu ? 2 : 0) | (c->alone ? 4 : 0));
}

/* Whether a pass on cand is its devices' first in this class, which then
   become warm: a device that has been idle runs its first pass slower
   (its clocks, its caches, a graph loaded), so that pass says nothing of
   what it does in use */
static int cold(struct janas_tuner *t, int cls, int cand)
{
    unsigned b = dev_bit(&t->cand[cand]);
    if (t->cls[cls].warm & b)
        return 0;
    t->cls[cls].warm |= b;
    if (tracing())
        fprintf(stderr,
                "tune class %d pass %u: first pass on%s: warming up, not "
                "counted\n",
                cls, t->cls[cls].passes,
                janas_tune_devices(&t->cand[cand])[0]
                    ? janas_tune_devices(&t->cand[cand])
                    : " the CPU");
    return 1;
}

/* A pass of the class while its blocks are tried between references */
static void record_between(struct janas_tuner *t, int cls, int cand, double sec,
                           uint32_t pos, uint32_t n)
{
    struct janas_tune_state *k = &t->cls[cls];
    double kept;
    if (cand != k->ref && !k->ref_seen &&
        (kept = kept_pass(k, k->ref, pos, n)) > 0) {
        /* judged at once against the reference's kept pass: the session
           may end before the reference runs again */
        if (cold(t, cls, cand))
            return;
        double r = sec / kept * k->rel[k->ref];
        k->rel[cand] = (k->rel[cand] * k->nrel[cand] + r) / (k->nrel[cand] + 1);
        k->nrel[cand]++;
        k->tried[cand]++;
        if (k->cost[k->ref] > 0)
            k->cost[cand] = k->rel[cand] / k->rel[k->ref] * k->cost[k->ref];
        else
            k->cost[cand] = sec;
        if (tracing())
            fprintf(stderr,
                    "tune class %d pass %u: try %d threads%s %.3f of the "
                    "default (%.2f ms against %.2f kept from before)\n",
                    cls, k->passes, t->cand[cand].threads,
                    janas_tune_devices(&t->cand[cand]), r, 1e3 * sec,
                    1e3 * kept);
        return;
    }
    if (cand != k->ref) {
        /* a try: its ratio once the reference's next pass is measured */
        k->pend = cand;
        k->pend_s = sec;
        k->pend_pos = pos;
        k->pend_prev =
            k->ref_seen && k->ref_c == k->ref && in_order(k->ref_pos, pos)
                ? k->ref_s
                : 0;
        return;
    }
    if (k->pend >= 0) {
        int c = k->pend;
        double nb = around(k, cand, sec, pos);
        if (nb > 0 && cold(t, cls, c))
            nb = 0, k->shift = 0; /* tried again at the next turn */
        else if (nb > 0) {
            double r = k->pend_s / nb * k->rel[k->ref];
            k->rel[c] = (k->rel[c] * k->nrel[c] + r) / (k->nrel[c] + 1);
            k->nrel[c]++;
            k->tried[c]++;
            if (tracing())
                fprintf(stderr,
                        "tune class %d pass %u: try %d threads%s %.3f of the "
                        "default (%.2f ms against %.2f around it)\n",
                        cls, k->passes, t->cand[c].threads,
                        janas_tune_devices(&t->cand[c]), r, 1e3 * k->pend_s,
                        1e3 * nb);
        } else
            k->shift = 1; /* the next try a pass later */
        k->pend = -1;
    }
    k->warm |= dev_bit(&t->cand[cand]);
    remember(k, cand, sec, pos, n);
    if (k->tried[cand] < TRIES)
        k->tried[cand]++;
    rescale(t, cls);
    /* the reference: the fastest candidate tried, its last pass the old
       one's at its ratio */
    int r = k->ref;
    for (int i = 0; i < t->n_cand; i++)
        if (k->nrel[i] && k->rel[i] < k->rel[r] * MARGIN)
            r = i;
    k->ref_s *= k->rel[r] / k->rel[k->ref];
    k->ref = k->ref_c = r;
}

int janas_tuner_pick(struct janas_tuner *t, int cls)
{
    t->trying = 0;
    if (t->forced >= 0) {
        t->cls[cls].passes++;
        return t->forced;
    }
    if (t->fixed)
        return t->cls[cls].def;
    uint32_t p = t->cls[cls].passes++;
    if (p < WARM_PASSES) {
        /* blocks still tried, with passes of the reference kept from an
           earlier session: the pass not measured warms the device to try
           next, so that a session of two blocks makes a try */
        if (cls == 2 && t->cls[cls].hn && t->cls[cls].ref < 0) {
            /* what the saved tries settle (the devices are not saved) */
            settle_devices(t, cls);
            settle_threads(t, cls);
        }
        int d = class_def(t, cls), nx;
        if (cls == 2 && t->cls[cls].hn && t->cls[cls].ref < 0 &&
            (nx = next_try(t, cls, d)) >= 0)
            return nx;
        return d;
    }
    settle_devices(t, cls);
    settle_threads(t, cls);
    /* explore: the least tried candidate until each has TRIES */
    int least = -1;
    for (int i = 0; i < t->n_cand; i++)
        if (usable(t, cls, i) &&
            (least < 0 || t->cls[cls].tried[i] < t->cls[cls].tried[least]))
            least = i;
    if (least >= 0 && t->cls[cls].tried[least] < TRIES) {
        if (cls == 2)
            return pick_between(t, cls);
        t->trying = 1;
        return least;
    }
    /* chosen: the choice, and nothing else (tuner.h) */
    return janas_tuner_best(t, cls);
}

/* whether the class has made its choice, a forced candidate apart */
static int made(const struct janas_tuner *t, int cls)
{
    const struct janas_tune_state *k = &t->cls[cls];
    if (t->fixed)
        return 1;
    if (!k->threads || k->pend >= 0)
        return 0;
    for (int i = 0; i < t->n_cand; i++)
        if (usable(t, cls, i) && k->tried[i] < TRIES)
            return 0;
    return 1;
}

int janas_tuner_chosen(const struct janas_tuner *t, int cls)
{
    return t->forced >= 0 || made(t, cls);
}

double janas_tuner_without_gpu(const struct janas_tuner *t, int cls)
{
    const struct janas_tune_state *k = &t->cls[cls];
    double all = 0, cpu = 0;
    for (int i = 0; i < t->n_cand; i++) {
        if (k->tried[i] < TRIES || k->cost[i] <= 0 || !allowed(t, cls, i) ||
            (t->cand[i].npu && cls != 2))
            continue;
        if (all == 0 || k->cost[i] < all)
            all = k->cost[i];
        if (!t->cand[i].gpu && (cpu == 0 || k->cost[i] < cpu))
            cpu = k->cost[i];
    }
    return all > 0 && cpu > 0 ? cpu / all : 0;
}

double janas_tuner_progress(const struct janas_tuner *t, int cls)
{
    const struct janas_tune_state *k = &t->cls[cls];
    if (janas_tuner_chosen(t, cls))
        return 1;
    unsigned done = 0, all = 0;
    for (int i = 0; i < t->n_cand; i++)
        if (usable(t, cls, i)) {
            done += k->tried[i] < TRIES ? k->tried[i] : TRIES;
            all += TRIES;
        }
    double f = all ? (double)done / all : 0;
    if (f >= 1)
        f = 0.99; /* the last verdict still to come */
    /* blocks: the devices first, then the threads on them */
    if (cls == 2 && !k->threads)
        return k->dev < 0 ? f / 2 : 0.5 + f / 2;
    return f;
}

/* whether the class's blocks are still being tried between references */
static int between(const struct janas_tuner *t, int cls)
{
    if (cls != 2 || t->forced >= 0 || t->cls[cls].ref < 0)
        return 0;
    if (t->cls[cls].pend >= 0)
        return 1;
    for (int i = 0; i < t->n_cand; i++)
        if (usable(t, cls, i) && t->cls[cls].tried[i] < TRIES)
            return 1;
    return 0;
}

void janas_tuner_record(struct janas_tuner *t, int cls, int cand,
                        double sec_per_token)
{
    janas_tuner_record_at(t, cls, cand, sec_per_token, UINT32_MAX);
}

/* A pass measured outside the tries between references */
static void record_pass(struct janas_tuner *t, int cls, int cand,
                        double sec_per_token)
{
    double *c = &t->cls[cls].cost[cand];
    uint32_t n = t->cls[cls].tried[cand];
    /* a plain mean over the first tries, then a moving average */
    double was = *c;
    int choice = cls == 2 && n >= TRIES && cand == janas_tuner_best(t, cls);
    *c = n == 0      ? sec_per_token
         : n < TRIES ? (*c * n + sec_per_token) / (n + 1)
                     : 0.8 * *c + 0.2 * sec_per_token;
    /* blocks: the choice's mean follows the context as it grows, and the
       others' with it, at the ratios their tries found - else, settled
       at a short context, they would look ever faster beside it and take
       over untried */
    if (choice && was > 0)
        for (int i = 0; i < t->n_cand; i++)
            if (i != cand && t->cls[cls].tried[i] >= TRIES)
                t->cls[cls].cost[i] *= *c / was;
    t->cls[cls].tried[cand]++;
}

/*
 * A try that ran while something else held the machine. The engine also
 * asks the system whether the cores were busy (janas_tuner_busy, from
 * model.c), but not every system tells, and a burst shorter than a pass's
 * sampling slips through: a try more than OUTLIER times slower than the
 * median of the class's last tries on the same devices is dropped too, and
 * made again later. Not for blocks, whose cost grows with their depth in
 * the context (three times 2,048 tokens on) and whose tries are measured
 * against a reference around them instead (record_between). A candidate
 * that is that slow every time is kept after JANAS_TUNE_DROPS drops: what
 * it measures is then what it does. Issue #84: a calibration on a busy Ryzen
 * AI 7 H 350 saved a single token at 748.8 ms where it took 77.5.
 */
static int outlier(struct janas_tuner *t, int cls, int cand, double sec)
{
    struct janas_tune_state *k = &t->cls[cls];
    if (cls == 2 || k->dropped[cand] >= JANAS_TUNE_DROPS)
        return 0;
    uint8_t d = (uint8_t)devices_of(&t->cand[cand]);
    double v[JANAS_TUNE_HIST];
    int n = 0,
        m = k->n_seen < JANAS_TUNE_HIST ? (int)k->n_seen : JANAS_TUNE_HIST;
    for (int i = 0; i < m; i++)
        if (k->seen_dev[i] == d) {
            int j = n++;
            for (; j > 0 && v[j - 1] > k->seen[i]; j--)
                v[j] = v[j - 1];
            v[j] = k->seen[i];
        }
    if (n < 2)
        return 0;
    double med = n % 2 ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
    if (sec <= OUTLIER * med)
        return 0;
    k->dropped[cand]++;
    if (tracing())
        fprintf(stderr,
                "tune class %d pass %u: try %d threads%s dropped, %.2f ms "
                "against a median of %.2f\n",
                cls, k->passes, t->cand[cand].threads,
                janas_tune_devices(&t->cand[cand]), 1e3 * sec, 1e3 * med);
    return 1;
}

/* a try counted, for the median of the next ones */
static void seen_add(struct janas_tuner *t, int cls, int cand, double sec)
{
    struct janas_tune_state *k = &t->cls[cls];
    int h = (int)(k->n_seen++ % JANAS_TUNE_HIST);
    k->seen[h] = sec;
    k->seen_dev[h] = (uint8_t)devices_of(&t->cand[cand]);
}

/* A class measured from the start, its default and warm devices kept */
static void reset_class(struct janas_tuner *t, int cls)
{
    struct janas_tune_state *k = &t->cls[cls];
    int def = k->def;
    unsigned warm = k->warm;
    uint32_t passes = k->passes;
    memset(k, 0, sizeof(*k));
    k->def = def;
    k->warm = warm;
    k->passes = passes;
    k->alone = k->dev = -1;
    k->ref = k->pend = -1;
}

/*
 * A choice loaded from the file, checked on the first STALE_PASSES passes
 * that run it: if every one of them costs more than OUTLIER times less or
 * more than it did when saved, the saved figures were measured on another
 * machine than this one is now - most likely a busy one (issue #84, a
 * single token saved at 9.4 times what it took) - and the class is
 * measured again, at once, instead of keeping them for good. Blocks only
 * when they now cost less: their cost grows with the depth in the context
 * and the first blocks of a session wait for a cold cache, which a saved
 * mean does not have. Passes on a busy machine are not checks
 * (janas_tuner_busy). Returns 1 when the class starts over.
 */
static int check_saved(struct janas_tuner *t, int cls, int cand, double sec)
{
    struct janas_tune_state *k = &t->cls[cls];
    if (!janas_tuner_chosen(t, cls)) {
        k->verify = 0; /* still exploring: measured anyway */
        return 0;
    }
    int b = janas_tuner_best(t, cls);
    if (cand != b || k->cost[b] <= 0)
        return 0;
    if (k->saved <= 0)
        k->saved = k->cost[b];
    double r = sec / k->saved;
    k->off += r < 1 / OUTLIER || (cls != 2 && r > OUTLIER);
    if (--k->verify > 0 || k->off < STALE_PASSES)
        return 0;
    if (tracing())
        fprintf(stderr,
                "tune class %d pass %u: the saved choice, %d threads%s, "
                "saved at %.2f ms a token, now %.2f: measured again\n",
                cls, k->passes, t->cand[b].threads,
                janas_tune_devices(&t->cand[b]), 1e3 * k->saved, 1e3 * sec);
    reset_class(t, cls);
    return 1;
}

int janas_tuner_measuring(const struct janas_tuner *t, int cls)
{
    /* forced passes too (janas-bench's rows): they are measured all the
       same, and give the costs the choice is made from */
    if (cls < 0 || cls >= JANAS_TUNE_CLASSES || t->fixed)
        return 0;
    return t->cls[cls].verify > 0 || !made(t, cls);
}

int janas_tuner_busy(struct janas_tuner *t, int cls, int cand)
{
    struct janas_tune_state *k = &t->cls[cls];
    if (t->fixed || k->passes <= WARM_PASSES)
        return 0; /* recorded as it is: not measured */
    if (t->forced < 0) {
        /* the pass ran: its devices are warm, whether it counts or not */
        if (!(k->warm & dev_bit(&t->cand[cand]))) {
            k->warm |= dev_bit(&t->cand[cand]);
            return 1;
        }
        if (made(t, cls))
            return k->verify > 0; /* a check waits for a free machine */
    } else if (made(t, cls))
        return 0;
    if (k->dropped[cand] >= JANAS_TUNE_DROPS)
        return 0;
    k->dropped[cand]++;
    if (tracing())
        fprintf(stderr,
                "tune class %d pass %u: try %d threads%s dropped, the "
                "machine was busy\n",
                cls, k->passes, t->cand[cand].threads,
                janas_tune_devices(&t->cand[cand]));
    return 1;
}

void janas_tuner_record_at(struct janas_tuner *t, int cls, int cand,
                           double sec_per_token, uint32_t pos)
{
    janas_tuner_record_block(t, cls, cand, sec_per_token, pos, 0);
}

void janas_tuner_record_block(struct janas_tuner *t, int cls, int cand,
                              double sec_per_token, uint32_t pos, uint32_t n)
{
    if (t->fixed && t->forced < 0)
        return;
    if (t->cls[cls].passes <= WARM_PASSES) {
        /* not measured, but its devices are warm now */
        t->cls[cls].warm |= dev_bit(&t->cand[cand]);
        return;
    }
    if (t->forced < 0 && t->cls[cls].verify > 0 &&
        check_saved(t, cls, cand, sec_per_token))
        return;
    if (between(t, cls)) {
        record_between(t, cls, cand, sec_per_token, pos, n);
        return;
    }
    /* the other kinds of pass, while exploring: a device's first pass is
       not counted either (the blocks' at the verdict, record_between), nor
       a try far slower than the others (outlier) */
    if (t->trying && t->forced < 0 &&
        (cold(t, cls, cand) || outlier(t, cls, cand, sec_per_token)))
        return;
    if (t->trying)
        seen_add(t, cls, cand, sec_per_token);
    record_pass(t, cls, cand, sec_per_token);
}

/* tuning.txt in the cache's directory (common/cache_dir.h), made if
   needed. */
static int tuning_path(char *path, size_t len, int create)
{
    if (janas_cache_dir(path, len, create) != 0)
        return -1;
    strcat(path, "/tuning.txt");
    return 0;
}

/* Lines: key TAB class TAB candidate TAB cost TAB tries. */
void janas_tuner_load(struct janas_tuner *t, const char *key)
{
    char path[1024], line[1024];
    /* JANAS_RETUNE=1 (janas-chat --tune, janas-server and janas-bench
       --retune): this model's saved choices left aside, measured again,
       and saved over them */
    const char *re = getenv("JANAS_RETUNE");
    if (t->fixed || (re && atoi(re) == 1) ||
        tuning_path(path, sizeof(path), 0) != 0)
        return;
    FILE *f = fopen(path, "r");
    if (!f)
        return;
    size_t kl = strlen(key);
    int loaded = 0;
    while (fgets(line, sizeof(line), f)) {
        int cls, cand;
        double cost;
        unsigned tries;
        if (strncmp(line, key, kl) != 0 || line[kl] != '\t' ||
            sscanf(line + kl + 1, "%d\t%d\t%lf\t%u", &cls, &cand, &cost,
                   &tries) != 4 ||
            cls < 0 || cls >= JANAS_TUNE_CLASSES || cand < 0 ||
            cand >= t->n_cand)
            continue;
        t->cls[cls].cost[cand] = cost;
        t->cls[cls].tried[cand] = tries;
        loaded |= 1 << cls;
    }
    fclose(f);
    /* each class's choice checked on its first passes (check_saved) */
    for (int k = 0; k < JANAS_TUNE_CLASSES; k++)
        if (loaded >> k & 1) {
            t->cls[k].verify = STALE_PASSES;
            t->cls[k].off = 0;
            t->cls[k].saved = 0;
        }
    /* the threads settled: a line of their own, candidate -1; whether the
       CPU reads blocks alone, candidate -2 */
    if (!(f = fopen(path, "r")))
        return;
    while (fgets(line, sizeof(line), f)) {
        int cls, cand;
        double threads;
        unsigned zero;
        if (strncmp(line, key, kl) != 0 || line[kl] != '\t' ||
            sscanf(line + kl + 1, "%d\t%d\t%lf\t%u", &cls, &cand, &threads,
                   &zero) != 4 ||
            cls < 0 || cls >= JANAS_TUNE_CLASSES || cand > -1 || cand < -3)
            continue;
        if (cand == -3) {
            /* a pass of the blocks' reference kept: its cost per token,
               position, tokens and candidate */
            double sec;
            unsigned pos, n;
            int c;
            struct janas_tune_state *k = &t->cls[cls];
            if (cls == 2 &&
                sscanf(line + kl + 1, "%*d\t%*d\t%lf\t%u\t%u\t%d", &sec, &pos,
                       &n, &c) == 4 &&
                sec > 0 && n > 0 && c >= 0 && c < t->n_cand) {
                int h = (int)(k->hn++ % JANAS_TUNE_HIST);
                k->hs[h] = sec;
                k->hpos[h] = pos;
                k->htok[h] = n;
                k->hc[h] = (int8_t)c;
            }
            continue;
        }
        if (cand == -2) {
            if (cls == 2)
                t->cls[cls].alone = threads != 0;
            continue;
        }
        for (int i = 0; i < t->n_cand; i++)
            if (t->cand[i].threads == (int)threads)
                t->cls[cls].threads = (int)threads;
    }
    fclose(f);
}

void janas_tuner_save(const struct janas_tuner *t, const char *key)
{
    char path[1024], tmp[1100], line[1024];
    if (t->fixed || tuning_path(path, sizeof(path), 1) != 0)
        return;
    snprintf(tmp, sizeof(tmp), "%s.%d", path, (int)getpid());
    FILE *out = fopen(tmp, "w");
    if (!out)
        return;
    /* other keys kept as they are */
    FILE *in = fopen(path, "r");
    size_t kl = strlen(key);
    while (in && fgets(line, sizeof(line), in))
        if (!(strncmp(line, key, kl) == 0 && line[kl] == '\t'))
            fputs(line, out);
    if (in)
        fclose(in);
    for (int k = 0; k < JANAS_TUNE_CLASSES; k++)
        for (int i = 0; i < t->n_cand; i++)
            if (t->cls[k].tried[i] > 0)
                fprintf(out, "%s\t%d\t%d\t%.9g\t%u\n", key, k, i,
                        t->cls[k].cost[i], t->cls[k].tried[i]);
    for (int k = 0; k < JANAS_TUNE_CLASSES; k++)
        if (t->cls[k].threads)
            fprintf(out, "%s\t%d\t-1\t%d\t0\n", key, k, t->cls[k].threads);
    if (t->cls[2].alone >= 0)
        fprintf(out, "%s\t2\t-2\t%d\t0\n", key, t->cls[2].alone);
    /* blocks still tried: the reference's passes kept, for the next
       session's tries (kept_pass); older versions skip these lines */
    const struct janas_tune_state *k = &t->cls[2];
    if (!janas_tuner_chosen(t, 2)) {
        int m = k->hn < JANAS_TUNE_HIST ? (int)k->hn : JANAS_TUNE_HIST;
        for (int i = m; i >= 1; i--) {
            int h = (int)((k->hn - (uint32_t)i) % JANAS_TUNE_HIST);
            if (k->htok[h] && k->hpos[h] != UINT32_MAX)
                fprintf(out, "%s\t2\t-3\t%.9g\t%u\t%u\t%d\n", key, k->hs[h],
                        k->hpos[h], k->htok[h], k->hc[h]);
        }
    }
    if (fclose(out) == 0)
        rename(tmp, path);
    else
        remove(tmp);
}

void janas_tuner_report(const struct janas_tuner *t, char *buf, size_t len)
{
    static const char *name[] = {"one token", "2-16 tokens", "blocks",
                                 "17-63 tokens"};
    static const int order[JANAS_TUNE_CLASSES] = {0, 1, 3, 2}; /* by size */
    size_t w = 0;
    buf[0] = 0;
    for (int o = 0; o < JANAS_TUNE_CLASSES && w < len; o++) {
        int k = order[o];
        int b = janas_tuner_best(t, k);
        w += (size_t)snprintf(buf + w, len - w, "%s%s: %d threads%s",
                              o ? "; " : "", name[k], t->cand[b].threads,
                              janas_tune_devices(&t->cand[b]));
        if (t->cls[k].tried[b] >= TRIES && w < len)
            w += (size_t)snprintf(buf + w, len - w, " (%.1f ms/token)",
                                  1e3 * t->cls[k].cost[b]);
    }
}
