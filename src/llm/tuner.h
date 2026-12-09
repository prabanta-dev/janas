/* SPDX-License-Identifier: GPL-3.0-or-later
   Copyright (C) 2026 Maurizio Cammalleri */
/*
 * tuner.h - the engine tunes itself on real passes.
 *
 * Every configuration (how many threads, whether the GPU takes part) gives
 * the same results bit for bit, so the engine can try them on passes: for
 * each kind of pass (one token, a few, a block) it tries each candidate a
 * few times and keeps the fastest - where devices that use less power
 * (the NPU, the GPU) are level with the CPU, them. Once chosen, a class
 * runs its choice and nothing else: the choices are saved per machine and
 * model, and measured again only when the user asks (a new GPU, a new
 * driver), never on the engine's own initiative - nor does it follow the
 * power source or the heat, which would override the user's own energy
 * settings (4 Dec 2026). Save where the figures saved were wrong: a try
 * made while other programs held the cores is not counted, and a saved
 * choice whose first passes in a session all cost three times less (or
 * more) than saved is measured again (issue #84: a calibration on a busy
 * machine saved a single token at 748.8 ms where it took 77.5; 9 Dec 2026).
 */
#ifndef JANAS_LLM_TUNER_H
#define JANAS_LLM_TUNER_H

#include <stddef.h>
#include <stdint.h>

/* janas_cache_dir: where the engine keeps what it learns about this
   machine */
#include "common/cache_dir.h"

/* one token; 2-16 (verification); blocks of JANAS_TUNE_BLOCK and more;
   17 to JANAS_TUNE_BLOCK - 1 (a chat's short turns). The short blocks
   apart since the fast prompt (from JANAS_GPU_FAST_N = 64 tokens) puts
   the long ones nearly all on the GPU: together, their mean chose 20
   threads for Qwen3.5-2B's prompts, which ran faster on 12 (10 Oct 2026) */
#define JANAS_TUNE_CLASSES 4
#define JANAS_TUNE_BLOCK 64
#define JANAS_TUNE_MAX_CANDS 24
#define JANAS_TUNE_HIST 8

struct janas_tune_cand {
    int threads; /* compute threads (a prefix of the pool) */
    int gpu;     /* the GPU takes part in the products */
    int npu;     /* the NPU takes the blocks' products it can (blocks only) */
    int alone;   /* blocks only: the CPU alone, without the GPU's fast
                    prompt (which reads them in the other candidates) */
    /* how much of the CPU's weaker resources its threads use, the least
       first: one thread per performance core 0, the performance cores'
       threads with their siblings 1, one thread per performance core and
       the efficiency cores 2, every thread 3. Of candidates that measure
       level the lightest is kept (tuner.c, janas_tuner_best) */
    int weight;
};

/* " + GPU", " + NPU", " + GPU + NPU" or "": a candidate's devices */
const char *janas_tune_devices(const struct janas_tune_cand *c);

struct janas_tuner {
    struct janas_tune_cand cand[JANAS_TUNE_MAX_CANDS];
    int n_cand;
    int fixed;     /* no tuning: the default candidate of each class */
    int allow_gpu; /* candidates with the GPU may be chosen */
    int gpu_one;   /* ... for one token too (the GPU takes single tokens) */
    int forced;    /* >= 0: every pass uses this candidate (and is measured) */
    int trying;    /* the last pick an alternative tried while exploring,
                      not the class's choice */
    /* the combinations of devices a class may use (common/devices.h: bit
       gpu | npu << 1), the user's choice; 0 any */
    int allowed[JANAS_TUNE_CLASSES];
    struct janas_tune_state {
        double cost[JANAS_TUNE_MAX_CANDS]; /* seconds per token, averaged */
        uint32_t tried[JANAS_TUNE_MAX_CANDS];
        uint32_t passes;
        int def;     /* the default candidate */
        int threads; /* settled by the first tries (0: not yet) */
        /* blocks: whether the CPU reads them alone, settled with the
           threads (-1: not yet). The GPU's fast prompt sums in an order of
           its own, its results differ from the CPU's in the last bits:
           later tries keep to the side settled, so that a chat's prompts
           give the same results once it is */
        int alone;
        /* blocks: the devices (gpu | npu << 1 | alone << 2) the first tries
           chose, all at the default's threads, before the threads are
           tried on them alone (-1: not yet) */
        int dev;
        /* blocks, while exploring: each try between two passes of a
           reference (the fastest candidate known), measured as the ratio
           to their mean - a block costs more the deeper it lies in the
           context, and tries far apart compared one prompt's last blocks
           with another's first. rel: a candidate's mean ratio to the first
           reference (the default, 1), nrel its tries; ref the reference,
           ref_s and ref_pos its last pass; pend the try waiting for the
           pass after it (-1: none) */
        double rel[JANAS_TUNE_MAX_CANDS];
        uint8_t nrel[JANAS_TUNE_MAX_CANDS];
        int ref, ref_seen, pend;
        int ref_c; /* the candidate of ref_s */
        int shift; /* a try had no reference around it: one pass more */
        /* the devices (bit gpu | npu << 1 | alone << 2) that have run a
           pass of this class in this session: a device's first try is
           cold (the NPU 0.60 of the reference, then 0.43; 3 Dec 2026)
           and not counted */
        unsigned warm;
        /* the reference's last passes, by position (tuner.c around) */
        uint32_t hpos[JANAS_TUNE_HIST], hn;
        uint32_t htok[JANAS_TUNE_HIST]; /* their tokens, 0: not known */
        double hs[JANAS_TUNE_HIST];
        int8_t hc[JANAS_TUNE_HIST];
        double ref_s, pend_s, pend_prev;
        uint32_t ref_pos, pend_pos;
        /* the last tries counted (one token, 2-16 and 17-63 tokens), with
           their devices (dev_bit): a try far slower than their median on
           the same devices ran while something else held the machine and
           is dropped, at most JANAS_TUNE_DROPS times per candidate
           (tuner.c, outlier) */
        double seen[JANAS_TUNE_HIST];
        uint8_t seen_dev[JANAS_TUNE_HIST];
        uint32_t n_seen;
        uint8_t dropped[JANAS_TUNE_MAX_CANDS];
        /* a choice loaded from the file: the passes left to check it
           against what it cost when saved (saved, 0 until the first), and
           how many of them were far off it (tuner.c, check_saved) */
        int verify, off;
        double saved;
    } cls[JANAS_TUNE_CLASSES];
};

int janas_tune_class(uint32_t n_tokens);

/* The candidates and each class's default (index into cand). */
void janas_tuner_init(struct janas_tuner *t, const struct janas_tune_cand *c,
                      int n, const int def[JANAS_TUNE_CLASSES], int fixed);

/* The candidate for the next pass of this class, and its measured cost. */
int janas_tuner_pick(struct janas_tuner *t, int cls);
void janas_tuner_record(struct janas_tuner *t, int cls, int cand,
                        double sec_per_token);
/* The same, with the position of the pass's first token in its sequence:
   a try is compared only with the reference's passes on its side of a
   fall (a new prompt). janas_tuner_record: positions unknown. */
void janas_tuner_record_at(struct janas_tuner *t, int cls, int cand,
                           double sec_per_token, uint32_t pos);
/* The same with the pass's tokens: a block's try may then be judged against
   a pass of the reference saved by an earlier session at the same position
   and length, where this session has none around it yet - a session of one
   or two blocks (a short chat, a program reading one prompt) would never
   try the other devices otherwise. */
void janas_tuner_record_block(struct janas_tuner *t, int cls, int cand,
                              double sec_per_token, uint32_t pos, uint32_t n);

/* Whether the passes of a class are still measured to make or check a
   choice (forced passes too, while the class has not chosen): only then is
   it worth seeing whether the machine was busy. */
int janas_tuner_measuring(const struct janas_tuner *t, int cls);
/* The last pass of the class, on cand, ran while other programs held the
   cores. Returns 1 when it is not to be counted - a try is made again later
   (at most JANAS_TUNE_DROPS times per candidate, then counted: a machine
   that is always busy is what there is to measure), a check of a saved
   choice waits for a pass on a free machine - 0 when the caller records it
   all the same (janas_tuner_record_at). */
int janas_tuner_busy(struct janas_tuner *t, int cls, int cand);
#define JANAS_TUNE_DROPS 3

/* Every pass on candidate cand (measured all the same), -1 to stop. */
void janas_tuner_force(struct janas_tuner *t, int cand);

/* The combinations of devices class cls may use (common/devices.h), 0
   any: the user's --prompt-on, --drafts-on, --reply-on. */
void janas_tuner_allow(struct janas_tuner *t, int cls, int mask);

/* Whether candidates using the GPU may be chosen (energy saving: no). */
void janas_tuner_allow_gpu(struct janas_tuner *t, int allow);
/* Whether they may be chosen for one token too: only where the GPU takes
   single-token products (janas_gpu_min_n 1, a discrete GPU). */
void janas_tuner_allow_gpu_one(struct janas_tuner *t, int allow);

/* The best known candidate of a class (for work that is not measured). */
int janas_tuner_best(const struct janas_tuner *t, int cls);

/* Whether a class has made its choice (every candidate it may use tried,
   blocks their devices and then their threads; a fixed tuner always), and
   how far its tries have gone, 0 to 1. */
int janas_tuner_chosen(const struct janas_tuner *t, int cls);
/* How much slower the fastest candidate measured without the GPU is than
   the fastest measured at all, as a ratio (1: as fast); 0 when not known
   (too few tries) */
double janas_tuner_without_gpu(const struct janas_tuner *t, int cls);
double janas_tuner_progress(const struct janas_tuner *t, int cls);

/* Saved choices, under a key naming machine, model and candidates. */
void janas_tuner_load(struct janas_tuner *t, const char *key);
void janas_tuner_save(const struct janas_tuner *t, const char *key);

/* A one-line summary per class, for reports. */
void janas_tuner_report(const struct janas_tuner *t, char *buf, size_t len);

#endif
