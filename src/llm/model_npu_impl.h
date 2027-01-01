/* SPDX-License-Identifier: GPL-3.0-or-later
   Copyright (C) 2026 Maurizio Cammalleri */
/*
 * model_npu_impl.h - what model_npu.c shares with model_npu_hc.c (qwen4exp's
 * whole layers on the NPU): the NPU's state of a model and a few of its
 * helpers. Not for the rest of the engine (model_impl.h has its calls).
 */
#ifndef JANAS_LLM_MODEL_NPU_IMPL_H
#define JANAS_LLM_MODEL_NPU_IMPL_H

#include <stdatomic.h>
#include <stddef.h>
#include <stdint.h>

#include "common/npu.h"
#include "common/npu_ir.h"
#include "model_impl.h"

struct npu_hc;

/* the inputs of a layer's products, for INT8 activations: the attention's
   output (wo), the FFN's norm (gate and up), the FFN's intermediate
   (down), a layer's norm before the attention (q, k, v) */
enum { SITE_ATT, SITE_FFN, SITE_MID, SITE_QKV, N_SITES };

#define NPU_SLOTS 4096 /* matrices: an open-addressed table on w */
#define NPU_XBUFS 16   /* inputs, one per distinct width */

struct npu_entry {
    const void *w;        /* NULL: free slot */
    const void *plane[2]; /* Q6_K_P: the planes it was compiled with */
    struct janas_npu_mm *mm;
    float *y;
    size_t elems; /* rows x cols, against the budget */
    size_t rows;  /* the rows it was compiled for (a share of them) */
    int bad;      /* could not be compiled: CPU */
    int in_arena; /* from the experts' arena: stale when it changes */
};

struct janas_m_npu {
    struct janas_npu *u;
    int block, min_n;
    size_t budget, used; /* bytes of INT8 copies allowed, made */
    /* the experts' arena as seen when this pass began, the cache idle
       (janas_expert_cache_resident says no between its begin and finish,
       where the feed-forwards' products are): NULL if it was not whole or
       not idle; its loads then, and those the arena's matrices were
       compiled at */
    const uint8_t *arena;
    uint64_t arena_bytes, arena_loads, compiled_loads;
    struct npu_entry e[NPU_SLOTS];
    struct {
        size_t cols;
        float *x;
        const struct janas_block_q8k *src; /* what x holds now */
        size_t n_vec;
    } xb[NPU_XBUFS];
    int nx;
    double compile_s;
    uint64_t runs, cpu_fallbacks;
    /* products left to the CPU, by reason: too few vectors, type or
       layout, weights that may change */
    uint64_t no_n, no_type, no_stable;
    /* seconds: inputs expanded, the CPU's share of the groups, waiting for
       the NPU after it, outputs copied (JANAS_NPU_STATS) */
    double t_expand, t_cpu, t_wait, t_copy;
    /* the matrices looked up (and the first time loaded or compiled), the
       runs begun, and the whole of the products' calls that use the NPU */
    double t_entry, t_begin, t_calls;
    /* by shape (JANAS_NPU_STATS=2): runs and their wait, and the products
       refused with that shape, by reason (0 vectors, 1 type or layout,
       2 weights that may change) */
    struct {
        size_t rows, cols;
        int type;
        uint64_t runs, refused[3];
        double wait;
    } sh[32];
    int nsh;
    /* the products' outputs, shared by the matrices of as many rows that
       are never in flight together: by rows and the order among those of
       the same rows in a group (q's, k's and v's, k and v alike); a
       buffer a matrix took 2.3 GB on Qwen3-4B */
    struct {
        size_t rows;
        int ord;
        float *y;
    } yb[64];
    int ny;
    /* the feed-forwards in one run (janas_m_npu_ffn_begin): their input
       and output by width, one in flight */
    struct {
        size_t d;
        float *x, *y;
    } fb[4];
    int nf;
    uint64_t ffn_runs, ffn_refused, y_clash;
    double t_ffn_wait;
    /* seconds spent making the NPU's graphs - the weights dequantized and
       requantized, the graphs written, compiled and run once: kept out of
       the tuner's costs and janas-bench's rates (the first row with the
       NPU measured Qwen3-4B's prompt at 54 tokens/s for 330 with only the
       compilation taken out, 20 Oct 2026) */
    double setup_s;
    /* the preparation as another thread watches it (janas_llm_npu_preparing):
       on from the first graph a pass makes to the pass's end, or through a
       making of the whole layers' graphs; the graphs (or matrices) made of
       those to make (0: not known ahead, the products made as the block
       meets them); when it began; and the microseconds of the session's
       preparations before it */
    atomic_int prep_on, prep_done, prep_total;
    atomic_llong prep_t0_us, prep_us;
    /* whole layers (janas_m_npu_layers): a graph for the first layer's
       norm and input products, then one a layer - its attention's (or
       recurrence's) output in, wo (ssm_out), the residual, the FFN's norm
       and the FFN, the residual, and the next layer's norm and input
       products - the residual between xs[0] and xs[1] by turns; the first
       nl layers, as many as the NPU holds; -1 not possible here, 0 not yet
       made, 1 made */
    int lmode;
    uint32_t nl;
    /* the first layers alone when fewer than nine in ten fit
       (JANAS_NPU_LAYERS=2): slower than the products on all of them where
       measured - Qwen3.5-9B, 17 layers of 32, 55.4 tokens/s against 58.9;
       Gemma 4 E4B holds 41 of 42 (21 Oct 2026) */
    int partial;
    struct janas_npu_mm *lpre, **lg;
    uint32_t loop; /* a looped model's layers a loop: lg[l] may be
                      lg[l - loop], one graph (model_npu.c loop_shared) */
    /* the block in two halves of hb rows, each its buffers (the graphs'
       two bindings): while the NPU runs a layer on one, the CPU does the
       attention or the recurrence of the other. An attention layer's
       inputs in q (with the output gates where there are, as m->big holds
       them), k, v; a recurrent one's in big (q|k|v and z, as m->big) and
       hn (the norm, for the betas and alphas the CPU makes) */
    int hb;
    float *xs[2][2], *att[2], *q[2], *k[2], *v[2], *big[2], *hn[2];
    /* Muse-Glimmer: the attention's output gates, a product of their own */
    float *gt[2];
    float *ple[2]; /* Gemma 4: a layer's per-layer inputs, ple_dim a row */
    /* INT8 activations (JANAS_NPU_A8=1): a8 0 off, 1 calibrating - the
       blocks the NPU would take run on the CPU's path, which gives each
       product input's channel maxima into amax (janas_m_npu_calib; graphs
       to give them did not fit the NPU's memory beside the others) - 2
       the INT8 graphs; a8_left the blocks still to calibrate on, in_calib
       this pass is one */
    int a8, a8_left, in_calib;
    int a8_sites; /* the sites in INT8 (JANAS_NPU_A8_SITES, bit = site) */
    float **amax;
    uint64_t lmode_loads; /* the arena's loads the graphs were made at */
    uint64_t layer_passes;
    double t_layer_wait, t_layer_attn, layers_compile_s;
    /* qwen4exp's whole layers (model_npu_hc.c), NULL until made */
    struct npu_hc *hc;
    /* ZAYA's (model_npu_zaya.c), the same */
    struct npu_zy *zy;
    struct npu_cpm *cpm;   /* MiniCPM5's whole layers (model_npu_cpm.c) */
    struct npu_dory *dory; /* Dory 2.0's (model_npu_dory.c) */
};

/* ---- model_npu.c's helpers, for model_npu_hc.c ---- */

/* tensor t as floats (malloc'd), its heads' rotation undone (perm as
   model_npu.c's unfold: 1 for a recurrent layer's output); NULL if the NPU
   does not take its type */
float *janas_npu_deq(const struct janas_llm_model *m,
                     const struct janas_jns_tensor *t, size_t *rows,
                     size_t *cols, int perm);
/* a matrix of type at w (rows x cols) as floats, rotation undone */
float *janas_npu_deq_matrix(const struct janas_llm_model *m, int type,
                            const void *w, size_t rows, size_t cols);
/* f (freed) into graph ir as INT8 weights with a scale a row; *ok = 0 if
   it cannot */
int janas_npu_weights(struct npu_ir *ir, const char *name, float *f,
                      size_t rows, size_t cols, int *ok);
/* the pool's workers asleep while the NPU works, and back */
int janas_npu_quiet(struct janas_llm_model *m);
void janas_npu_loud(struct janas_llm_model *m, int spin);
/* a preparation shown to janas_llm_model_npu_preparing */
void janas_npu_prep_begin(struct janas_m_npu *n, int total);
void janas_npu_prep_step(struct janas_m_npu *n);
void janas_npu_prep_end(struct janas_m_npu *n);
/* the products' graphs dropped: their memory for the whole layers' */
void janas_npu_drop_products(struct janas_m_npu *n);

/* model_npu_hc.c: qwen4exp's whole layers freed (a model closed) */
void janas_npu_hc_free(struct janas_m_npu *n);
/* model_npu_zaya.c: ZAYA's */
void janas_npu_zaya_free(struct janas_m_npu *n);
void janas_npu_cpm_free(struct janas_m_npu *n);
void janas_npu_dory_free(struct janas_m_npu *n);

#endif
