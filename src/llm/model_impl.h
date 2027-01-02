/* SPDX-License-Identifier: GPL-3.0-or-later
   Copyright (C) 2026 Maurizio Cammalleri */
/*
 * model_impl.h - the insides of a model, for the files that make up
 * model.c's work (model.c, model_state.c). Nothing outside src/llm/model*.c
 * includes it: the rest of the engine sees the opaque struct of model.h.
 */
#ifndef JANAS_LLM_MODEL_IMPL_H
#define JANAS_LLM_MODEL_IMPL_H

#include "model.h"
#include "observe.h"

#include <math.h>
#include <stdio.h>
#include <time.h>

#include "arch.h"
#include "attention.h"
#include "common/pool.h"
#include "gpu.h"
#include "gpu_token.h"
#include "hadamard.h"
#include "jns.h"
#include "jmath.h"
#include "quant.h"
#include "tuner.h"

#define MAX_K 64
#define MAX_CONV 8
#define MAX_SSM_DIM 256
#define SSM_ROWS 32           /* state rows per recurrence work item */
#define JANAS_NG_MAX_LEN 4    /* qwen4exp's n-grams: the longest */
#define JANAS_NG_MAX_HEADS 32 /* and their heads, all lengths together */
#define JANAS_QSA_MAX 8192    /* qwen4exp's sparse attention: positions kept */

struct layer {
    int rec;       /* Gated DeltaNet layer (qwen3next), else attention */
    uint32_t slot; /* index among the layers of its kind: KV or state */
    /* attention geometry: the model's, or per kind of layer (Gemma 4) */
    uint32_t hd, n_kv, n_rot;
    /* an EAGLE-3 head's layer (model_eagle.c): q, k and v read
       [norm(embedding); norm(fused state)], 2 d_model wide, from catq */
    int wide_in;
    int swa; /* sliding window, its own RoPE table and attention */
    /* wv NULL: V is K (Gemma 4's full layers) */
    const struct janas_jns_tensor *attn_norm, *wq, *wk, *wv, *wo, *q_norm,
        *k_norm, *ffn_norm, *gate_inp;
    const struct zaya_layer *zyl; /* ZAYA's own weights (model_zaya.c) */
    struct mla_layer *mla;        /* Ling 3.0's attention (model_mla.c) */
    const float *sinks;           /* Flint: a sink a query head (n_head) */
    /* gpt-oss (model_oai.c): the bias of the attention's output, of the
       router's scores (n_expert), and of each expert's gate, up (its
       width each) and down (d_model), expert after expert */
    const float *o_bias, *route_b, *eb_gate, *eb_up, *eb_down;
    /* Ling 3.0's recurrent layers (JANAS_REC_KDA): q, k and v each from a
       matrix of its own (d_inner rows), the decay's product (ssm_f;
       the output gate's is ssm_z) */
    const struct janas_jns_tensor *kda_q, *kda_k, *kda_v, *ssm_f;
    /* Qwen2: added to q, k and v after their products; NULL elsewhere */
    const struct janas_jns_tensor *q_bias, *k_bias, *v_bias;
    /* Muse-Glimmer: the attention's output gate, d_model -> heads * head */
    const struct janas_jns_tensor *wgate;
    /* K2-Horizon's routed values (model_mova.c; NULL: a value matrix as
       everywhere): the experts, n_vexp matrices of kvd rows one after the
       other, their router and its bias for the choice */
    const struct janas_jns_tensor *v_exps, *v_gate;
    const float *ve_bias;
    /* sandwich norms of attention's and the FFN's outputs, and the layer's
       output scale (1 if none) */
    const struct janas_jns_tensor *post_attn, *post_ffn;
    float out_scale;
    /* Gemma 4's mixture: the dense feed-forward (the shared expert, weight
       1, no gate) and the experts are two branches, each normalized on the
       way in and out; the router reads its own input, scaled per dimension,
       and each expert's output has a scale of its own */
    const struct janas_jns_tensor *pre_norm2, *post_norm1, *post_norm2;
    const float *router_scale, *exp_scale;
    /* Gemma 4's per-layer embeddings (E2B, E4B): after the FFN, the layer's
       own input of ple_dim numbers per token gates a branch of the
       residual, gelu(gate x) * input, projected back, normalized, added */
    const struct janas_jns_tensor *ple_gate, *ple_proj, *ple_post;
    /* Gated DeltaNet */
    const struct janas_jns_tensor *ssm_in, *ssm_ba, *conv, *dt_bias, *ssm_a,
        *ssm_norm, *ssm_out;
    /* LFM3's short convolution (model_sconv.c): the input's product (b, c
       and x, d_model rows each) and the output's; its taps in conv_t */
    const struct janas_jns_tensor *sc_in, *sc_out;
    /* qwen35: q|k|v (conv_ch rows), z (d_inner rows), alpha and beta
       (n_vh rows each, as f32: the file's, or made from its Q8_0) */
    const struct janas_jns_tensor *ssm_qkv, *ssm_z;
    /* qwen3next's fused ssm_in as q|k|v and z apart, the same rows in
       qwen35's order, for the whole token on the GPU (in m->qkvz_split;
       NULL until it is built) */
    const uint8_t *qkv_split, *z_split;
    const float *ssm_alpha, *ssm_beta;
    float *alpha_own, *beta_own;
    /* shared expert: gate, up, down as matrices of a slot at offset 0 */
    const uint8_t *sh_w[3];
    struct janas_jns_matrix sh_mx[3];
    float *sh_gate;           /* d_model weights of the sigmoid gate, as f32 */
    const uint16_t *router16; /* router weights, f16 (in place of the f32) */
    const float *router32;    /* or f32, kept (Inkling: as its reference) */
    uint16_t *router_own;     /* the zero router of a dense layer, if any */
    float *conv_t;            /* conv weights transposed: d_conv x conv_ch */
    /* qwen4exp (model_hc.c): the hyper-connections before the token mixer
       (0) and before the feed-forward (1) - the streams' norms (f32, hc_n
       x d_model), the gate's two matrices of low rank and the inject (bf16)
       - and the n-gram embeddings' at the layer that has them: the key and
       value projections, the norms of the keys, of the streams as queries
       and of the conv's inputs, the conv's weights (kernel x channels, as
       f32) */
    const struct janas_jns_tensor *hc_norm[2], *hc_down[2], *hc_up[2],
        *hc_inject[2];
    const struct janas_jns_tensor *ng_key, *ng_value, *ng_nkey, *ng_nquery,
        *ng_nconv;
    float *ng_conv;
    /* qwen4exp's sparse attention (model_qsa.c): the indexer's query and key
       projections (bf16) and their norms */
    const struct janas_jns_tensor *ix_q, *ix_k, *ix_qn, *ix_kn;
    /* NemoChonk's indexer: its norms' biases, the heads' weights' product */
    const struct janas_jns_tensor *ix_qnb, *ix_knb, *ix_proj;
    /* Nemotron-H (model_nh.c): what the layer is (JANAS_NH_*); a Mamba-2
       mixer's conv bias, D, and its projections' scales (the file's
       per-tensor ones of NVFP4); a mixture's experts (the router's rows),
       their choice's bias, the latent projections, its shared expert
       (up, down: relu^2, no gate) */
    int nh_kind;
    /* Dory 2.0: the loop's condition as this layer uses it - 1 + gamma,
       beta, 1 + gate (d_model each), the adapter's gate - and its adapter;
       NULL in an input layer */
    float *dy_vec;
    const struct janas_jns_tensor *dy_down, *dy_up;
    const float *conv_b, *ssm_dd;
    float in_scale, out_scale2;
    uint32_t n_exp;
    const float *exp_bias;
    int dense; /* MiniCPM5's leading layers: a dense feed-forward in a
                  model of mixtures, held as the shared expert, no router */
    const struct janas_jns_tensor *lat_down, *lat_up, *sh_up, *sh_down;
    /* NemoChonk (model_nc.c): the layer's feed-forward (JANAS_NC_*); how
       the mixer, the feed-forward and the experts' shortcut read the three
       streams (3 weights each; the shortcut's NULL without a mixture), how
       the two outputs are written (3 weights) after the streams are mixed
       (3 x 3); the shortcut's norm, the norm of the experts' latent sum;
       a dense feed-forward's up and down; a recurrent layer's alpha and
       beta products (model_gdp.c) */
    int nc_ffn;
    const float *nc_read[3], *nc_write[2], *nc_mix[2];
    const struct janas_jns_tensor *pre_exp_norm, *routed_norm, *nc_up, *nc_down,
        *nc_alpha, *nc_beta;
    /* DeepSeek-V4 (model_ds4.c): the layer's own tensors there */
    struct ds4_layer *ds4l;
    /* Inkling-2-Mini (model_ink.c) */
    struct ink_layer *inkl;
};

/* (JANAS_NH_FFN: Dory 2.0's feed-forward alone, model_dory.c) */
enum { JANAS_NH_MAMBA, JANAS_NH_ATTN, JANAS_NH_MOE, JANAS_NH_FFN };
enum { JANAS_NC_NONE, JANAS_NC_DENSE, JANAS_NC_MOE };

_Static_assert(JANAS_ATTN_MAX_BLOCK == JANAS_LLM_MAX_BLOCK, "block size");

/* pictures in a sequence (model_media.c): where each begins, its grid of
   tokens and their embeddings; both: its tokens attend to one another both
   ways */
struct janas_media {
    uint32_t at, nx, ny;
    int both;
    float *embd;
};

/*
 * A conversation's state (A1: the model will hold several): what its
 * positions left behind - the keys and values of the attention layers, the
 * recurrent layers' state and log, the pictures in it. The weights, the
 * expert cache and the pass's scratch stay the model's. m->cur is the one
 * a pass reads and writes.
 */
struct janas_seq {
    /*
     * n_attn x n_head_kv x n_ctx x head_dim: the positions of one KV head
     * are contiguous, so attention streams them. Interleaving the heads of a
     * position (a 2 KiB stride between the rows one head reads) defeated the
     * hardware prefetcher, which does not cross 4 KiB pages: every position
     * cost a DRAM access and attention took 6.5 ms per token instead of ~1.
     * Rows of the formats of kv_format.h (eight bits unless asked
     * otherwise): attention at long context is bound by reading them.
     */
    int8_t *kcache, *vcache;
    float *kscale, *vscale; /* one per position and KV head */
    /* one past the last position written (Gemma 4's rings), and the first
       the rings hold for sure: a state loaded brings its last window alone,
       a shift what it could move; below ring_lo no window is served */
    uint32_t ring_hi, ring_lo;
    /*
     * Recurrent state in two buffers, a base and a tip, so that rolling back
     * costs no memory traffic. Each holds, per DeltaNet layer, the state
     * (n_vh x ds x ds, deltanet.h layout) and the last d_conv - 1 inputs of
     * every channel ((d_conv - 1) x conv_ch). The base holds positions
     * 0 .. base_pos - 1; the tip the log_n positions after them, run by the
     * last call, whose per-token inputs (conv inputs, decays, betas) are in
     * the log.
     *
     * A call starting where the last one ended (plain decoding, prefill, a
     * fully accepted draft) starts from the tip, which becomes the base. A
     * call starting earlier (rejected draft tokens) replays the accepted
     * logged tokens on the base in place. Either way the call's tokens leave
     * their state in the other buffer: the state is read and written once
     * per call, as with an in-place update.
     */
    /* two buffers each, back to back. The DeltaNet state, read and written
       in full for every call, in half precision: half the traffic; its
       rounding stays within the model's own numerical noise (an int16
       format with row scales, 7x more precise, changed nothing measurable) */
    uint16_t *ssm_buf;
    float *conv_buf;
    float *log_mixed, *log_beta, *log_decay;
    int base; /* buffer holding the base */
    int src;  /* this call: buffer the tokens start from */
    uint32_t base_pos, log_n, replay;
    struct janas_media *media;
    uint32_t n_media;
    /* DeepSeek-V4's (model_ds4.c), made when first used */
    struct janas_ds4_seq *ds4;
    struct janas_ink_seq *ink; /* Inkling-2-Mini's (model_ink.c) */
    struct janas_zaya_seq *zy; /* ZAYA's (model_zaya.c), made when used */
    /* qwen4exp's (model_hc.c, model_qsa.c): the n-gram rings - tokens and
       the conv's inputs by position, ng_cap of them, ng_hi one past the
       last written - and its sparse attention's raw keys of every position
       (f16, n_attn x n_ctx x ix_dim) and pooled keys of every block. The
       model's own sequence holds those the GPU is given (model_gpu.c) */
    int32_t *ng_tok;
    float *ng_hist;
    uint32_t ng_hi;
    uint16_t *ix_raw;
    float *ix_pool;
};

struct janas_llm_model {
    struct janas_jns j;
    uint8_t *resident; /* the resident region, read at load */
    /* its bytes [res_hole[0], res_hole[1]) never read there: the
       per-layer table, read a row at a time from the file (model_ple.c,
       model_hc.c), kept out of the GPU's imports, which would pin its
       untouched pages (28.8 GB on Qwen3.8-Flash-Next) */
    uint64_t res_hole[2];
    int ple_ram; /* that table read into memory all the same (ple_ram) */
    struct janas_pool *compute, *io;
    int own_compute; /* zero when the pool came from the caller */
    /* compute threads: the pool lists one CPU per performance core, their
       other threads, then the efficiency cores; the tuner picks a prefix
       (and whether the GPU helps) for each kind of pass */
    int p_cores, p_threads, all_threads;
    /* one thread per performance core and the efficiency cores (the
       siblings, listed between them, left out): their count, 0 where the
       machine has no such choice */
    int nosmt_threads;
    struct janas_tuner tuner;
    double last_pass_s; /* janas_llm_model_pass_seconds */
    char tune_key[768];
    int tune_forget;   /* janas_llm_model_retune: the saved choices left out */
    int calibrating;   /* janas_llm_model_calibrate at work */
    int cal_last_cand; /* the candidate of the last pass, for its reports */
    int gpu_use;       /* the current pass may use the GPU */
    struct janas_gpu *gpu;   /* optional, for products over blocks */
    struct janas_m_npu *npu; /* optional (JANAS_NPU=1), model_npu.c */
    /* the logits' language correction (JANAS_LANGFIX, langfix.h): NULL
       without a file */
    struct janas_langfix *lfx;
    /* LookAtMyQuant's weights (lamq.h): its blobs in place of the usual
       types, gate and up one matrix, no GPU or NPU yet */
    int lamq;
    /* experts in the types with a grid made over where they are used
       (model_iqt.c): the level (1 IQ1_M, 2 the IQ2 types too, 3 IQ3_XXS
       too, 0 none), the
       layers made over, and each one's three matrices as read and as made
       over */
    int iqt;
    uint8_t *iqt_layer;
    struct janas_jns_matrix *iqt_src, *iqt_dst;
    /* LookAtMyQuant's n-gram table (JANAS_LAMQ_PLE): its header, signs,
       rows' buckets and prefix counts in memory, its rows on the disk */
    struct janas_lamq_ple *ngl;
    uint8_t *ngl_sin, *ngl_bucket;
    uint32_t *ngl_prefix;
    int npu_use;       /* the current pass may use the NPU */
    char npu_why[160]; /* no NPU: why (janas_llm_model_npu_why) */
    int resident_gpu;  /* the resident region belongs to the GPU */
    int gpu_off;       /* weights not shared with it: CPU only */
    /* the user keeps prompts off the GPU (--prompt-on cpu, npu): its fast
       prompt, which reads them whatever the tuner chose, does not */
    int prompts_off_gpu;
    /* this pass a block the tuner gave the CPU alone: neither the fast
       prompt nor the whole pass on the GPU (janas_m_apply_candidate) */
    int prompt_cpu;
    /* a long prompt's blocks: the GPU's whole pass against the path
       without it, measured in turn every LP_BLOCKS blocks (model.c
       long_prompt_*); lp_cpu: this block without it */
    struct {
        uint32_t band;
        int state;       /* 0: none measured, 1: one, 2: both */
        int first;       /* which went first: 0 the GPU's */
        double gpu, cpu; /* seconds a token */
    } lp;
    int lp_cpu;
    /* the user's devices for prompts, drafts, replies (common/devices.h:
       janas_devices_vars' order), as this machine has them; 0 as the
       engine chooses */
    int dev_on[3];
    /* the experts' arena on the GPU (dense models, and mixtures whose
       every expert fits the cache): 0 not yet, 1 there, -1 not possible;
       arena_stale when a slot changed since - the GPU's copy no longer
       true, the experts' products stay on the CPU */
    int arena_gpu, arena_stale;
    uint64_t arena_loads;
    int arena_in_place; /* read by the GPU where it is: never stale */
    char gpu_why[160];  /* no GPU: why (janas_llm_model_gpu_why) */
    struct janas_expert_cache *cache;

    const struct janas_arch *a; /* what this architecture has (arch.h) */
    struct janas_hadamard hd;   /* weights in a rotated basis (hadamard.h) */
    /* 1 while a draft head's block runs: its weights are its own, not
       rotated (the model's embedding and output head still are) */
    int hd_off;
    /* Ling 3.0: the decay's lower bound in logs (kda.gate_lower_bound,
       negative), and its attention's sizes (model_mla.c): the latent's
       rank, the query's, the part of a head without positions, the
       values' width a head, and its scratch */
    /* ... and its mixtures' groups of experts: a token's experts come from
       route_groups_used of route_groups (0: no groups) */
    uint32_t route_groups, route_groups_used;
    /* a bias of the choice of zeros, for a mixture whose file has none
       (Flint), in memory the GPU reaches */
    float *zero_bias;
    size_t zero_bias_bytes;
    float kda_lb;
    uint32_t mla_rank, mla_qrank, mla_nope, mla_vd;
    float *mla_f;
    struct janas_block_q8k *mla_q;
    /* Granite: the attention's scores times this (the file's
       attention.scale); 0: 1 / sqrt(head), as everywhere else */
    float attn_scale;
    /* LFM3: each layer's KV heads, as the file has them (0: a short
       convolution); NULL elsewhere */
    const int32_t *kv_layer;
    /* the slices of a layer's norm (K2-Horizon's groups); 1: the whole */
    uint32_t norm_groups;
    /* K2-Horizon's routed values (model_mova.c): the value experts a
       layer and those a token takes; a block's router logits, its tokens'
       experts and weights, the experts' products before they are summed,
       their tasks, a bias of zeros for a layer without one */
    uint32_t n_vexp, k_vexp;
    float *mova_r, *mova_w, *mova_y, *mova_zero;
    uint32_t *mova_e;
    struct janas_matvec_task *mova_t;
    uint32_t n_layer, d_model, n_head, n_head_kv, head_dim, n_rot, n_expert, k,
        n_vocab, n_ctx, d_ff, n_attn, n_rec;
    uint32_t ff_buf; /* rows of a pair's buffers: d_ff, or a wider shared
                        feed-forward's (Gemma 4's 26B) */
    float eps, rope_base;
    /* Gemma 4: the sliding-window layers' geometry (head size and RoPE in
       head_swa, n_rot_swa, rope_base_swa; n_head_kv, head_dim and n_rot
       are the full layers'), the window, the full layers' RoPE factors
       (theta / factor per pair, NULL: none), the logits' soft cap (0:
       none), the widest head and KV row of any layer */
    uint32_t head_swa, n_rot_swa, n_kv_swa, window, hd_max, kvd_max;
    float rope_base_swa, softcap;
    /* the epsilon of the sandwich's output norms (eps, but Muse-Glimmer's
       1e-8) and the factor of the logits before their soft cap (1: none) */
    float post_eps, logit_scale;
    const float *rope_freqs;
    /* YaRN (arch.h yarn): its factors, which rope_freqs then points at,
       and what the full layers' cosines and sines are multiplied by (1
       elsewhere) */
    /* which layers see a window (the file's pattern, a byte a layer; NULL:
       none do), and how many it names */
    const uint8_t *swa_pat;
    uint32_t swa_pat_n;
    uint8_t *swa_own; /* a pattern the file does not name (gpt-oss) */
    /* Phi (load_phi_rope): the rotation's factors of a sequence past the
       original context (phi_orig positions) and of one within it; NULL
       elsewhere. rope_freqs is the one of the pass being run */
    const float *phi_long, *phi_short;
    uint32_t phi_orig;
    /* gpt-oss (model_oai.c): the layer whose experts are being run, and
       an expert's width */
    const struct layer *oai_ly;
    uint32_t oai_ff;
    int oai_rows; /* rows computed for a GPU's pass (janas_m_expert_rows) */
    float *yarn_ff;
    float rope_mscale;
    /* pictures in the sequence (model_media.c): where each begins, its
       grid of tokens and their embeddings; the multimodal RoPE's sections
       (rope.dimension_sections, Qwen3.5: 11, 11, 10; 0: none), which give
       a picture's tokens their row and column as positions; both: its
       tokens attend to one another both ways; att_last, a pass's last
       positions seen (blk) when one is; the pictures themselves are the
       sequence's (struct janas_seq) */
    uint32_t mrope[3];
    uint32_t *att_last;
    /* Gemma 4's per-layer embeddings (0: none): ple_dim numbers per layer
       and token, from a table of their own read a row at a time from the
       file (ple_tok, never in memory) and a projection of the embedding
       (ple_model, bf16), normalized by ple_norm; ple holds the block's,
       token after token, layer after layer, ple_g a branch's rows,
       ple_row a row of the table as floats, then as read (room for twice
       its numbers in floats) */
    uint32_t ple_dim;
    const struct janas_jns_tensor *ple_tok, *ple_model, *ple_norm;
    float *ple, *ple_g, *ple_row;
    struct janas_block_q8k *ple_q;
    /* layers from n_kv_layers on keep no keys and values of their own:
       they read those of the last earlier layer of their kind */
    uint32_t n_kv_layers;
    /* the KV cache of slot s (attention layer, then the MTP block's) starts
       at kv_off[s] bytes and its scales at ks_off[s] floats; kv_hd and
       kv_heads its geometry. Uniform unless the layers differ (Gemma 4) */
    size_t *kv_off, *ks_off;
    uint32_t *kv_hd, *kv_heads;
    /* the values' cache of slot s starts at vv_off[s] bytes: their rows
       may be narrower than the keys' (k8v4) */
    size_t *vv_off;
    /* the cache's numbers (kv_format.h): the mode, resolved (never AUTO:
       the caller's kv_mode or JANAS_KV, else janas_m_kv_auto's choice),
       and the formats of the keys' and the values' rows */
    int kv_mode, kt, vt;
    int kv_held_said; /* 1 once a half-float cache held a number (said) */
    /* positions a slot holds per KV head: n_ctx, or for a sliding-window
       layer a ring of fewer (kv_ring), position p in row p mod kv_cap */
    uint32_t *kv_cap;
    uint8_t *kv_ring, *kv_swa; /* and whether its layer is a sliding one */
    /* Gated DeltaNet geometry: ds = head size (keys and values), n_kh key
       heads, n_vh value heads (n_vh / n_kh per key head), conv over the
       q|k|v channels */
    uint32_t d_conv, ds, n_kh, n_vh, d_inner, conv_ch, qkvz_dim;
    /* the recurrent state of a layer, in uint16 units (each buffer of
       ssm_buf holds n_rec of them): DeltaNet's n_vh heads of ds x ds at
       sixteen bits; Mamba-2's (JANAS_REC_MAMBA2) n_vh heads of ssm_hd rows
       of ds, in float, two units each */
    size_t ssm_per;
    uint32_t ssm_hd;
    /* Nemotron-H's mixtures (model_nh.c, model_ffn.c): the latent width
       (0: none), the weights' scale, and per call the experts' input and
       where their weighted outputs go - d_model, xq and x, or the latent
       ones; lat the latent input, lat_acc the sum, latq either quantized;
       sh_h and sh_hq the shared expert's rows */
    uint32_t moe_lat, moe_w;
    float route_scale;
    /* the experts' SwiGLU clamped (DeepSeek-V4): gate below it, up within
       plus or minus it; 0: none */
    float swiglu_limit;
    /* DeepSeek-V4 (model_ds4.c): its tensors, mixes and scratch */
    struct janas_ds4 *ds4;
    struct janas_ink *ink;   /* Inkling-2-Mini's (model_ink.c) */
    struct janas_zaya *zaya; /* ZAYA's (model_zaya.c) */
    /* the layer's scale of each expert's gate and up, for the moe_block
       call under way (Inkling's NVFP4 files), or NULL */
    const float *moe_gu_scale;
    const struct janas_block_q8k *moe_xq;
    float *moe_out, *lat, *lat_acc, *sh_h;
    /* NemoChonk: relu^2's soft clamp (0: none: relu(c tanh(x / c))^2), the
       recurrent layers' lowest log-decay (0: none), the streams of a block
       (token, stream, d_model), the experts' shortcut kept across the
       mixer (floats and blocks), the feed-forward's own input's blocks
       while the experts read the shortcut, the last read's weights */
    float relu_clamp, decay_min;
    /* the gated delta product's layout (model_gdp.c): value heads a key
       group, and where q, k and v begin among the conv's channels */
    uint32_t gdp_vpg, gdp_qo, gdp_ko, gdp_vo;
    /* not NULL (Dory 2.0, model_dory.c): a layer's output times these
       d_model numbers before it joins the residual (janas_m_residual) */
    const float *res_gate;
    /* Dory 2.0 (model_dory.c): the file's input, looped and output layers,
       the loops run and the most a condition knows, the condition's and
       the adapters' widths, the pattern's letters a file layer; the loops'
       vectors, the block's buffers, the adapter's rows */
    uint32_t dy_in, dy_rec, dy_out, dy_loops, dy_max_loops, dy_cond, dy_rank;
    int dy_mix, dy_last_loop;
    char dy_pattern[256];
    float *dy_loop, *dy_buf, *dy_ad, *dy_xb, *dy_yb, *dy_gpu_loop;
    struct janas_block_q8k *dy_adq;
    const float *dy_entry_norm, *dy_update_b;
    const struct janas_jns_tensor *dy_update;
    float *nc_s, *nc_sc_xn;
    struct janas_block_q8k *nc_sc_xq, *nc_xq;
    const float *nc_head_read;
    struct janas_block_q8k *latq, *sh_hq;
    uint32_t sh_ff;
    int avx2; /* AVX2 and FMA: the vector kernels of this file */
    int f16c;
    int trace; /* JANAS_TRACE=1: print the state after every layer */
    /* which key head a value head shares: qwen3next repeats each key head
       for its consecutive value heads (h / rf), qwen35moe cycles through
       them (h % n_kh); JANAS_VMAP=div|mod overrides */
    int vmap_mod;
    struct layer *layers;
    const struct janas_jns_tensor *tok_embd, *out_norm, *output;
    /* a looped model (arch.h loops): the layers of one loop, and whether
       the output norm goes on the residual between two; 0: no loops */
    uint32_t loop_layers;
    int loop_norm;

    /* the keys' cache, the values' and each one's scales: allocations */
    size_t kv_bytes, vv_bytes, ks_bytes;
    /* the whole token on the GPU (gpu_token.h, JANAS_GPU_TOKEN=1): 0 not
       tried yet, 1 ready, -1 not for this model; loads: the experts' loads
       it was built with (a change and it is built again) */
    struct janas_gpu_tok *gtok;
    uint8_t *qkvz_split; /* the layers' qkv_split and z_split (aligned) */
    float *hd_gsg; /* the rotation's signs as floats, for the GPU (aligned) */
    struct janas_gpu_tok_model gtok_md;
    struct janas_gpu_tok_layer *gtok_layers;
    struct janas_gpu_tok_layer *gblk_layers; /* the weights as they are,
                                                 with a GPU copy */
    int gtok_state, gtok_kv;
    uint64_t gtok_loads;
    /* on a card with memory of its own (gtok_dev): the token's state - the
       KV rows of the layers it takes, the recurrent states and their log -
       is in two places, newer where gtok_where says (JANAS_GT_*), made the
       same when the passes change hands (janas_m_gtok_host) */
    int gtok_dev, gtok_where, gtok_rec_in;
    /* passes whole on the GPU by length (1, 2-16, more), the state's
       copies there and back (JANAS_GPU_VERBOSE prints them at the end) */
    uint64_t gtok_runs[3], gtok_push, gtok_pull;
    /* qwen4exp on the GPU: the pass's tokens (its n-gram embeddings), each
       attention layer's input at bf16 as the GPU made it (n_attn x blk x
       d_model, for the indexer's keys), the ring of the n-gram conv
       imported; the indexer's raw and pooled keys imported, the cos and
       sin of a piece's positions for it (janas_gpu_tok_model ix_rope) */
    const int32_t *gtok_tokens;
    float *gtok_att_in;
    int gtok_ng_in, gtok_ix_in;
    int gtok_zy_in;                       /* ZAYA's log imported */
    struct janas_gpu_tok_zaya *gtok_zaya; /* its layers' own, for the GPU */
    float *gtok_ix_rope;
    /* the aligned copy of its Q6_K weights for the GPU (JANAS_GPU_REPACK),
       in the GPU driver's memory, kept for a rebuild */
    uint8_t *gtok_repack;
    size_t gtok_repack_bytes;
    /* the call goes on from the one before it in the same pass (the NPU's
       second half of a block): the state and the convolution's inputs read
       where that one left them, in the other buffer */
    int rec_cont;
    uint32_t n_ctx_train; /* what the model was trained for, 0 if unsaid */
    /* a rope scaling the file asks for that the engine does not apply
       (YaRN, linear: rope.scaling.type), or "": the context is then held
       to the length before it (rope.scaling.original_context_length) */
    char rope_unread[16];
    /* the conversation's state: seq0, the model's own; cur, the one a
       single pass runs (janas_llm_model_forward) */
    struct janas_seq seq0, *cur;
    /* the pass's pieces: one on cur, or janas_llm_model_forward_parts's;
       piece i's rows start at part_row0[i] (part_row0[n_parts]: all of
       them), part_tok their tokens in a row */
    const struct janas_llm_part *parts;
    struct janas_llm_part one_part;
    uint32_t n_parts, *part_row0;
    int32_t *part_tok;

    /*
     * scratch for a pass of up to blk tokens (janas_llm_model_max_block):
     * a prefill block, larger than JANAS_LLM_MAX_BLOCK so that an expert is
     * read once for many tokens; attention takes it 64 at a time
     */
    uint32_t blk;
    uint32_t *tok_first, *tok_fill, *tok_list; /* moe_block's per token rows */
    float *x, *xn, *q, *kk, *vv, *att, *router, *rope_cos, *rope_sin;
    struct janas_attn *attn;
    /* Gemma 4: the sliding-window layers' RoPE table and attention, and the
       residual kept aside while the FFN's output is normalized */
    float *rope_cos_swa, *rope_sin_swa, *xres, *xbr; /* xbr: a branch */
    struct janas_attn *attn_swa;

    /*
     * Multi-token prediction block (optional, a second JNS file): the
     * embedding of token t_p and the final hidden state h_{p-1} of the main
     * model, each RMS-normalized, concatenated and projected, then one
     * decoder layer (attention with its own KV slot, routed and shared
     * experts through their own cache), a norm and the main LM head: a
     * guess at t_{p+1}. hid holds the main model's hidden states of the last
     * call, mtp_hid the MTP's own (to chain guesses).
     */
    struct janas_jns mtp_j;
    /* Gemma 4's assistant, in place of an MTP block (model_assist.c) */
    struct janas_assist *asst;
    /* a DFlash-2 drafter, in place of an MTP block (model_dflash.c) */
    struct janas_dflash *dfl;
    /* a ZAYA's draft heads, in their place (model_zaya_draft.c) */
    struct janas_zaya_draft *zdr;
    float draft_temp; /* the reply's temperature, for its drafts' chances */
    /* not 0: a drafter that can draws its drafts with its own
       probabilities, from this (janas_llm_mtp_seed) */
    uint64_t draft_seed;
    uint8_t *mtp_res;
    struct layer mtp_layer;
    struct janas_expert_cache *mtp_cache;
    int mtp;           /* an MTP block: its own file, or in the main one */
    int mtp_own_cache; /* mtp_cache belongs to the MTP file */
    const struct janas_jns_layer *mtp_jl; /* its experts: layer table entry */
    uint32_t mtp_cl;                      /* and layer index in mtp_cache */
    const struct janas_jns_tensor *eh_proj, *enorm, *hnorm, *mtp_norm;
    float *hid, *mtp_hid, *cat;
    /* an EAGLE-3 head in place of a block (model_eagle.c): its own parts */
    struct janas_eagle *eg;
    struct janas_block_q8k *catq;
    int mtp_open;
    /*
     * Draft head: the rows of the LM head for a subset of the vocabulary,
     * copied into one matrix. A draft only has to be likely, not exact (the
     * main model checks it), so it is chosen among the dh_base lowest token
     * ids (byte-pair merges in order: the most frequent tokens) plus every
     * token seen in the context, at a fraction of the full head's reads.
     */
    uint8_t *dh_w, *dh_in; /* rows; per token id: 1 if in the head */
    int dh_panels;         /* dh_src in PTQ1_P's panels: rows as PTQ1_0 */
    const uint8_t *dh_src; /* the full head the rows come from */
    int32_t *dh_ids;
    uint32_t dh_n, dh_cap;
    size_t dh_row;
    float *dh_logits;
    /* The vocabulary of the replies (janas_llm_model_set_vocab): the head's
       rows of those tokens alone, copied as the draft head's, computed in
       place of the whole head, the other logits -inf; vs_n 0: the whole */
    uint8_t *vs_w;
    int32_t *vs_ids;
    uint32_t vs_n;
    /* the session whose vocabulary vs_* holds (a chat's own, not the
       model's: janas_llm_session_vocab); NULL: none, or the model's */
    const void *vs_owner;
    float *vs_y; /* their logits, vs_cap vectors */
    uint32_t vs_cap;
    float *big, *qgate, *ba, *mixed, *conv_out, *beta, *decay;
    struct janas_block_q8k *xq, *attq;
    /* routed experts: one pair per (token, chosen expert), sorted by expert,
       then one pair per token for the shared expert */
    uint32_t *pair_tok, *pair_exp, *order, *count, *glist;
    float *pair_w, *gate, *up, *h, *dout;
    uint32_t *hlen; /* per pair row: the rows of its expert's gate */
    /* the Ana-Net probe (model_ana.c): its mode (0 off), the fraction of a
       pair's neurons switched off, each pair row's agreements (ff_buf floats
       a row), the layer being computed, a token's picture and where it goes */
    int ana_mode, ana_tok; /* ana_tok: the fraction is of a token's neurons */
    float ana_frac;
    float *ana_agree;
    /* each pair row's expert (n_expert: the shared one), and the norms of
       the columns of each layer's experts' down matrices, with whether
       computed yet */
    uint32_t *ana_exp;
    float *ana_coln;
    uint8_t *ana_coln_ok;
    /* JANAS_ANA_STATS: every pair's record, and the tokens done so far */
    FILE *ana_stats, *ana_xstats; /* ana_xstats: JANAS_ANA_XSTATS */
    uint64_t ana_base;
    /* the doubt probe (model_doubt.c, JANAS_DOUBT_STATS): its file, each
       pair row's features, the layers whose inputs it writes; recording
       while dbt_on, which the caller sets */
    FILE *dbt_file;
    float *dbt_feat;
    uint8_t *dbt_x;
    int dbt_on, dbt_res;
    int dbt_cut, dbt_cut_hit;
    /* the entrance gate (gate.c, model_gate.c): its readers, its layer,
       the last token's residual there when armed, and whether it came */
    struct janas_gate *egate;
    /* the monitor's look inside the layers (model_monitor.c), or NULL */
    struct janas_mwatch *watch;
    uint32_t gate_layer, gate_pos; /* the position kept (UINT32_MAX: the
                                      last of each forward call) */
    uint32_t fwd_pos0; /* the current forward call's first position */
    float *gate_x;
    int gate_armed, gate_got;
    /* the observers of the forward pass (observe.h, model_observe.c) and
       the pair rows the buffers hold */
    struct janas_observer obs[JANAS_MAX_OBSERVERS];
    uint32_t n_obs;
    size_t pairs_cap; /* the caller's: stop the forward after layer
                                 dbt_cut - 1 (0: never); set when it did */
    float *dbt_rbuf;  /* JANAS_DOUBT_RES: the last token's residual after
                         each layer, n_layer rows of d_model */
    /* JANAS_ANA_COARSE: each pair row's h from gate and up at two bits, the
       choice made on it; the neurons both choices keep, and the true one's */
    float *ana_coarse;
    uint64_t ana_both_kept, ana_true_kept;
    /* JANAS_ANA_GRADE: the fractions of a token's neurons kept at 6, 4 and 2
       bits of down, and each pair row's levels (3, 2, 1; 0 off) */
    float ana_grade[3];
    uint8_t *ana_level;
    /* JANAS_ANA_GULOW: the routed experts of least weight in a token whose
       gate and up are read at two bits, and each pair row's mark */
    int ana_gulow;
    uint8_t *ana_low;
    uint32_t ana_layer, ana_width;
    uint8_t *ana_frame;
    char ana_dir[512];
    int ana_frames, ana_frames_max;
    /* the experts' down matrix by neuron (model_neurons.c): whether a layer
       has it, whether a token's neurons are ranked into levels and the
       fractions read at 6, 4 and 2 bits, each pair row's levels, a pass's
       scores and its pair rows by token */
    int neuron_down, neuron_rank;
    float neuron_frac[3];
    uint8_t *nlevel;
    float *nscore;
    /* a token's chunks of neurons, each its sum, and its length; the pair
       rows whose h needs no eight-bit copy */
    float *npart;
    size_t npart_len;
    uint8_t *nskipq;
    uint32_t *ntok_first, *ntok_fill, *ntok_list;
    struct janas_block_q8k *xg, *hq;
    uint32_t k_use; /* experts used per token, at most k (see set_experts) */
    int exp_level;  /* planes of the experts' down matrix read: 1, 2 or 3 */
    int exp_planes; /* some layer keeps its down matrix in planes */
    int exp_auto;   /* the level was chosen from the memory available */
    int k_auto;     /* and so was the number of experts per token */
    /* an expert not in RAM that every token of the block weighs below this
       is left out, not read (see skip_misses); 0: never. And how many were */
    float miss_skip;
    uint64_t skip_asked, skip_left;
    /* the products' output buffers and the recurrent state and log, whole
       pages, shared with the GPU */
    struct janas_out_buf {
        float *p;
        size_t bytes;
    } out[40];
    int n_out;
    int warm_use;        /* preload the most used experts, and count them */
    uint32_t *use_count; /* experts used this session, n_layer * n_expert */
    time_t saved_at;     /* the profile and the tuner last written */
    uint64_t head_before, head_after; /* output head requantized (head_bits) */
    /* the head's type in the file (BF16 30, F16 1) when rewritten as Q8_0 at
       load (head16_to_q8_0), else 0; and the bytes before and after */
    int head16;
    uint64_t head16_before, head16_after;
    /* qwen4exp's mixes of the streams rewritten at load (JANAS_HC_MIX:
       "q8"; empty: as in the file), their bytes before and
       after (model_hc_quant.c) */
    char hc_quant[8];
    uint64_t hc_quant_before, hc_quant_after;
    /* the caller's CPUs before the load pinned it (a cpu_set_t), given
       back when the model is freed */
    unsigned char caller_cpus[128];
    int caller_pinned;
    janas_llm_route_fn route_fn; /* janas_llm_model_route_observer */
    void *route_ctx;
    janas_llm_route_fn pred_fn; /* janas_llm_model_route_predictor */
    void *pred_ctx;
    uint32_t pred_k;
    int pred_early; /* ahead of layer l's experts, not after layer l */
    /* reads ahead (janas_m_prefetch): the next layer's router applied
       before this layer's experts, of its first r experts at most b read
       ahead. pf_mode 0 never, 1 where it pays (pf_on, decided every
       PF_WINDOW tokens from the experts the cache would have missed), 2
       always (JANAS_PREFETCH=0, unset, =r,b) */
    uint32_t pf_rank, pf_max;
    float *ahead_x; /* janas_m_rank_ahead's input and scores */
    int pf_mode, pf_on;
    uint32_t pf_tokens;
    uint64_t pf_would;
    /* reads ahead in a prefill block (janas_m_prefetch_block): pfb_mode 0
       never, 1 after a block that missed many experts (pfb_on), 2 always
       (JANAS_PREFETCH_PREFILL=0, unset, =2) */
    int pfb_mode, pfb_on;
    uint64_t warm_experts; /* experts preloaded at open from the profile */
    double warm_seconds;

    /* qwen4exp (model_hc.c): hc_n streams of the residual (0: the usual
       one) and the rank of their gates; a block's streams (blk x hc_n x
       d_model), the same normalized and rounded to bf16, the gates' inner
       activations (blk x hc_rank) and outputs (blk x hc_n x d_model), the
       inject weights (blk x hc_n); the final mix's tensors */
    uint32_t hc_n, hc_rank;
    float *hc_res, *hc_xn, *hc_lo, *hc_gate, *hc_inj;
    const struct janas_jns_tensor *hco_norm, *hco_down, *hco_up;
    /* the inputs of the mixes' quantized matrices (an MTP block's), in Q8_K
       (blk x hc_n x d_model / 256); its MTP block's final mix */
    struct janas_block_q8k *hc_q;
    const struct janas_jns_tensor *mtp_hco_norm, *mtp_hco_down, *mtp_hco_up;
    /* its n-gram embeddings: the layer (n_layer: none), the longest n-gram,
       heads per length and a head's numbers (a row of the table), the
       conv's kernel (its dilation is the longest n-gram), the hash's
       multipliers, the heads' rows in the table, the token that cuts a
       context. Tokens and the conv's inputs kept by position in rings of
       ng_cap, in each sequence (struct janas_seq). A block's embeddings, keys
       (later the queries' norms), values, gated values and conv inputs, a
       row as read; the table read a row at a time from the file */
    uint32_t ng_layer, ng_len, ng_per, ng_dim, ng_kernel, ng_cap;
    uint64_t ng_mult[JANAS_NG_MAX_LEN];
    uint32_t ng_off[JANAS_NG_MAX_HEADS], ng_vocab[JANAS_NG_MAX_HEADS];
    int32_t ng_eos;
    const struct janas_jns_tensor *ng_tab;
    float *ng_emb, *ng_kq, *ng_val, *ng_gv;
    uint8_t *ng_raw;
    struct janas_block_q8k *ng_q;
    /* its sparse attention (model_qsa.c; ix_heads 0: none): the indexer's
       heads and their size, the positions a query keeps in whole blocks
       and the block (the raw keys of every position and the pooled keys of
       every block in each sequence: struct janas_seq), a block's queries and
       keys, its input at bf16, a query's blocks' scores, a selection, the
       positions chosen */
    uint32_t ix_heads, ix_dim, ix_top, ix_ratio;
    /* NemoChonk's indexer (model_qsa_nc.c): a key a position (ix_ratio 1),
       normalized when it is made and kept so, no RoPE; a query's heads
       weighted (ix_w, ix_heads a token of the block); its layer norms'
       epsilon */
    int ix_plain;
    float *ix_w, ix_eps;
    float *ix_qs, *ix_kb, *ix_xb, *ix_score;
    uint32_t *ix_sel, *ix_pos;
    /* a token's scores of each head, its heads' sums; each thread's scratch
       for a prompt's blocks (ix_nscr 0: not made yet, -1: none) */
    float *ix_sc, *ix_part; /* ... and its pieces' rows */
    double *ix_sum;
    struct janas_qsa_scr *ix_scr;
    int ix_nscr;

    double phase[JANAS_PH_COUNT];
};

/* a thread's scratch for qwen4exp's sparse attention in a prompt's block
   (model_qsa.c): blocks' scores, a copy of them, the positions chosen, the
   heads' scores and their sums; with JANAS_QSA_INT16 the queries at
   sixteen bits, their scales and a group's rows of weights */
struct janas_qsa_scr {
    float *score, *tmp;
    uint32_t *pos;
    float *sc, *part;
    double *sum;
    int16_t *qi;
    float *qs, *wb;
};

/* Shared by the files of the forward pass (model*.c). */

static inline double now(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}

/* The bytes of a resident tensor, from the main file or the MTP file. */
static inline const void *data(const struct janas_llm_model *m,
                               const struct janas_jns_tensor *t)
{
    if (m->mtp_res && t >= m->mtp_j.tensors &&
        t < m->mtp_j.tensors + m->mtp_j.h.n_tensor)
        return m->mtp_res + (t->offset - m->mtp_j.h.resident_offset);
    return m->resident + (t->offset - m->j.h.resident_offset);
}

static inline const float *f32(const struct janas_llm_model *m,
                               const struct janas_jns_tensor *t)
{
    return data(m, t);
}

/* The tensors of layer l of file j (attention or DeltaNet, then the FFN). */
/* JANAS_TRACE=2: a checkpoint of one row, to compare with another
   implementation, layer by layer. */
static inline void trace_row(const struct janas_llm_model *m, const char *label,
                             const float *v, uint32_t dim)
{
    if (m->trace < 2)
        return;
    double nn = 0;
    for (uint32_t i = 0; i < dim; i++)
        nn += (double)v[i] * v[i];
    fprintf(stderr, "  %-14s dim %5u norm %10.4f  %9.4f %9.4f %9.4f %9.4f\n",
            label, dim, sqrt(nn), v[0], v[1], v[2], v[3]);
}

static inline void rms_norm(float *out, const float *x, const float *w,
                            uint32_t n, float eps)
{
    float scale = janas_rms_scale(x, n, eps);
    for (uint32_t i = 0; i < n; i++)
        out[i] = x[i] * scale * w[i];
}

/* A layer's norm of d_model numbers: rms_norm, or with groups (K2-Horizon)
   each of m->norm_groups equal slices by its own root mean square. */
#define JANAS_LAYER_NORM(m, out, x, w)                                         \
    do {                                                                       \
        uint32_t g_ = (m)->norm_groups ? (m)->norm_groups : 1,                 \
                 n_ = (m)->d_model / g_;                                       \
        for (uint32_t s_ = 0; s_ < g_; s_++)                                   \
            rms_norm((out) + (size_t)s_ * n_, (x) + (size_t)s_ * n_,           \
                     (w) + (size_t)s_ * n_, n_, (m)->eps);                     \
    } while (0)

/* x times log2(1 + 2^g), K2-Horizon's output gate: the softplus of
   g ln 2 (jmath.h) over ln 2, as llama.cpp writes it. */
static inline float janas_gate_soft(float x, float g)
{
    float s = g * 0.6931471805599453f;
    float sp = s > 20.0f ? s : janas_softplusf(s);
    return x * (sp * 1.4426950408889634f);
}

static inline float sigmoid(float x)
{
    return 1.0f / (1.0f + janas_expf(-x));
}

/*
 * The per-token work of a block, spread over the pool: every token (or every
 * head of every token) is done by one thread with the same operations in the
 * same order as on its own, so the results are the same bits. A single
 * token stays on the caller: there is nothing to spread.
 */
struct tok_job {
    struct janas_llm_model *m;
    const struct layer *ly;
    const float *w; /* the norm's weights */
    uint32_t first, n, pos0;
    float *kc_scale, *vc_scale;
    int8_t *kc, *vc;
    uint32_t cap, ring; /* the slot's positions per head, and whether a ring */
    float *out;         /* rows the job rewrites (the soft-capped logits) */
};

void janas_m_init_tuner(struct janas_llm_model *m);
/* model_media.c: the embedding of a picture's token at sequence position
   pos (NULL: not a picture's), the three RoPE positions of any (time, row,
   column), and the pictures forgotten */
const float *janas_m_media_row(const struct janas_llm_model *m, uint32_t pos);
void janas_m_media_pos(const struct janas_llm_model *m, uint32_t pos,
                       float p3[3]);
void janas_m_media_free(struct janas_llm_model *m);
/* 1 when a picture whose tokens attend both ways is among the n tokens
   from pos0; then janas_m_media_last fills the last position each sees */
int janas_m_media_both(const struct janas_llm_model *m, uint32_t pos0,
                       uint32_t n);
void janas_m_media_last(const struct janas_llm_model *m, uint32_t pos0,
                        uint32_t n, uint32_t *last);
/* Memory the GPU will import collapsed into 2 MB pages (Linux; see
   model_load.c), before the import pins it. */
/* The Ana-Net probe (model_ana.c, JANAS_ANA_*): set up at load (0, or -1
   out of memory), each run's agreements after its gate and up products, a
   pair row's neurons switched off before its down product, a token's
   picture written once its layers are done, freed. */
int janas_m_ana_init(struct janas_llm_model *m, size_t pairs);
void janas_m_ana_agree(struct janas_llm_model *m, const uint8_t *wg,
                       const uint8_t *wu, const struct janas_jns_matrix *mx,
                       uint32_t a, uint32_t b);
void janas_m_ana_mask(struct janas_llm_model *m, size_t g, float *h,
                      uint32_t ff);
void janas_m_ana_coln(struct janas_llm_model *m, uint32_t e,
                      const uint8_t *down, const uint8_t *p1, const uint8_t *p0,
                      const struct janas_jns_matrix *mx);
void janas_m_ana_tok(struct janas_llm_model *m, uint32_t n);
/* The doubt probe (model_doubt.c): DBT_NF features a pair row. */
#define DBT_NF 10
int janas_m_dbt_init(struct janas_llm_model *m, size_t pairs);
void janas_m_dbt_free(struct janas_llm_model *m);
/* The entrance gate's model side (model_gate.c). */
void janas_m_gate_free(struct janas_llm_model *m);
/* The observers' hook points (observe.h): one test each when none. */
void janas_m_obs_ffn_input(struct janas_llm_model *m, uint32_t l,
                           const float *xn, uint32_t n, uint32_t d);
void janas_m_obs_ffn_pair(struct janas_llm_model *m, size_t g,
                          const float *gate, const float *up, const float *h,
                          uint32_t ff);
void janas_m_obs_ffn_done(struct janas_llm_model *m, uint32_t n_rows);
void janas_m_obs_route(struct janas_llm_model *m, uint32_t l, uint32_t e,
                       int in_memory);
int janas_m_obs_layer_out(struct janas_llm_model *m, uint32_t l, float *x,
                          uint32_t n, uint32_t d);
void janas_m_ana_lowmark(struct janas_llm_model *m, uint32_t n);
void janas_m_ana_grade(struct janas_llm_model *m, const uint8_t *down,
                       const uint8_t *p1, const uint8_t *p0,
                       const struct janas_jns_matrix *mx, uint32_t a,
                       uint32_t b);
void janas_m_ana_frame(struct janas_llm_model *m, uint32_t n);
void janas_m_ana_free(struct janas_llm_model *m);
/* The experts' down matrix by neuron (model_neurons.c): set up at load (0,
   or -1 out of memory), the levels of a pass's neurons, its experts' down
   products, freed. An expert whose down matrix is by neuron, applied to the
   pair rows [a, b): */
struct janas_neuron_run {
    const float *scale; /* each output channel's, after the sum */
    const struct janas_block_q6kp *base;
    const uint8_t *p1, *p0; /* the planes the cache holds, or NULL */
    uint32_t rows, cols;    /* neurons, outputs */
    uint32_t a, b;
};
int janas_m_neurons_init(struct janas_llm_model *m, size_t pairs);
void janas_m_neuron_levels(struct janas_llm_model *m, uint32_t ng);
void janas_m_neuron_down(struct janas_llm_model *m,
                         const struct janas_neuron_run *runs, uint32_t n);
void janas_m_neurons_free(struct janas_llm_model *m);
void janas_m_huge_pages(void *p, uint64_t bytes);
/* The longest region of memory the GPU imports (gpu.c janas_gpu_import): a
   page short of 4 GiB, which Mesa's Intel driver gave the kernel as 0 bytes
   (21 Oct 2026). */
#define JANAS_M_REGION_MAX (((uint64_t)4 << 30) - 4096)
/* The next region the GPU imports of bytes, from at: its first byte into
   *from (at, or the 2 MB boundary before it where huge: memory allocated on
   one), and its end, returned: bytes, or past at a multiple of unit (unit
   0: the farthest it may reach, for the caller to cut), never more than
   JANAS_M_REGION_MAX from *from. */
uint64_t janas_m_import_next(uint64_t at, uint64_t bytes, uint64_t unit,
                             int huge, uint64_t *from);
/* The bytes to import of the region [from, end) of bytes: whole pages, and
   for a piece of slots (unit not 0) that is not the last a guard page of
   the next piece, which the shaders' reads past a matrix fall in. */
uint64_t janas_m_import_len(uint64_t from, uint64_t end, uint64_t bytes,
                            uint64_t unit);
int janas_m_gpu_import(struct janas_llm_model *m, const uint8_t *p,
                       uint64_t bytes, uint64_t unit);
/* 1 when the GPU's whole pass may plan a model's feed-forwards from a
   cache of slots slots: a dense model's (n_expert 1) are all held at once,
   one a layer, where the plan found them; a mixture asks for its experts
   block by block. */
int janas_m_gpu_dense_room(uint32_t n_expert, uint32_t n_layer, size_t slots);
/* A buffer the products read or write, in whole pages, listed for the GPU
   to be given (model_load.c); janas_aligned_free releases it. */
float *janas_m_out_alloc(struct janas_llm_model *m, size_t bytes);
void janas_m_arena_to_gpu(struct janas_llm_model *m);
/* A block on the GPU whole (model_gpu.c): 0; -1, the CPU to run it; -2,
   the GPU failed after replaying on the base in place, the state lost. */
int janas_m_gpu_token(struct janas_llm_model *m, uint32_t pos, uint32_t n,
                      int all, float *logits);
/* A prompt of n tokens from pos0 layer by layer on the GPU whole, in the
   pieces its blocks of m->blk would take (janas_gpu_tok_group), to the
   same bits: prep(r0, c) gives
   the rows r0 .. r0 + c's embeddings (*x) and leaves their RoPE tables in
   m->rope_cos and m->rope_sin; the last token's logits into logits, every
   token's hidden states into hid (n x dm) where it is given. 0; 1 the
   whole pass does not take the prompt; 2 it takes it, not as a group
   (block by block then); nothing done for either; -1 failed, -2 failed
   with the state lost. */
int janas_m_gpu_group(struct janas_llm_model *m, uint32_t n, uint32_t pos0,
                      int (*prep)(void *ctx, uint32_t r0, uint32_t c,
                                  const float **x),
                      void *ctx, float *logits, float *hid);
void janas_m_apply_candidate(struct janas_llm_model *m, int cand, uint32_t nv);
/* The token's state for the CPU, on a card with memory of its own: what
   the GPU made newer copied back first; write: the CPU is about to change
   it (the GPU's copy older from then on). Nothing elsewhere. */
#define JANAS_GT_SAME 0
#define JANAS_GT_DEV 1
#define JANAS_GT_HOST 2
/* 0, or -1 when the card's newer state could not be read back (the host's
   is then no conversation's: the pass must fail) */
int janas_m_gtok_host(struct janas_llm_model *m, int write);
/* Whether the whole token is asked of the GPU (JANAS_GPU_TOKEN=1). */
int janas_m_gpu_token_asked(void);
/* model_npu.c: the NPU for the products of blocks (JANAS_NPU=1), opened
   once the resident region is read; janas_m_products runs a group of
   products as janas_gpu_matvec_group does, those the NPU takes there. */
void janas_m_npu_open(struct janas_llm_model *m);
void janas_m_npu_close(struct janas_llm_model *m);
/* Whether the NPU takes products of a pass of n tokens (its candidate has
   it, and n reaches JANAS_NPU_MIN_N). */
int janas_m_npu_takes(const struct janas_llm_model *m, uint32_t n);
/* Whether the tuner may give the NPU the blocks by itself: where its
   answers measured at par with the CPU's (janas_llm_model_npu_auto). */
int janas_m_npu_auto(const struct janas_llm_model *m);
/* The NPU kept awake through a pass of n tokens it takes products of
   (between them the CPU works long enough for it to be suspended), let
   sleep otherwise. */
void janas_m_npu_awake(struct janas_llm_model *m, uint32_t n);
/* A pass is over: a preparation of the NPU's graphs it began, too
   (janas_llm_model_npu_preparing). */
void janas_m_npu_pass_end(struct janas_llm_model *m);
/*
 * A feed-forward run (an expert, a shared expert, a dense model's) on the
 * NPU in one trip: gate, up, the activation and down, its n_vec rows of x
 * (Q8_K) in, n_vec rows of d_model floats out at dout once finished. w:
 * the slots of gate, up and down (each matrix at its mx offset in it),
 * plane: down's planes (Q6_K_P), mx their matrices. 0 with the run in flight
 * (the caller computes the others, then janas_m_npu_ffn_finish), -1 if it stays
 * on the CPU. One at a time.
 */
struct janas_m_npu_ffn {
    struct npu_entry *e;
    float *dout;
    size_t n_vec, d;
};
int janas_m_npu_ffn_begin(struct janas_llm_model *m, const uint8_t *const w[3],
                          const uint8_t *const plane[2],
                          const struct janas_jns_matrix *mx,
                          const struct janas_block_q8k *x, uint32_t n_vec,
                          float *dout, struct janas_m_npu_ffn *job);
/* Waits for it and stores its rows; -1 if the NPU failed (the run is then
   the caller's to compute). */
/*
 * y (nv rows of rows) = scale w x (nv rows of cols floats) for bf16 weights
 * in the resident region, on the NPU (its candidate has it, nv reaches
 * JANAS_NPU_MIN_N): the weights in FP16, the result close to the CPU's.
 * With rest, a share of the rows (JANAS_NPU_ROWS) on the NPU and
 * rest(ctx, r0) called meanwhile to write rows r0.. on the CPU.
 * 0, or -1 with nothing written (the caller computes it).
 */
int janas_m_npu_dense(struct janas_llm_model *m, const uint16_t *w,
                      const float *x, float *y, uint32_t rows, uint32_t cols,
                      uint32_t nv, float scale,
                      void (*rest)(void *ctx, uint32_t r0), void *ctx);
int janas_m_npu_ffn_finish(struct janas_llm_model *m,
                           struct janas_m_npu_ffn *job);
/*
 * The block's first layers on the NPU, a graph each (norms, projections,
 * the FFN, the residual), the attention or the recurrence between them on
 * the CPU: for dense models laid out as Qwen3, Qwen3.5 or Gemma 4, when at
 * least nine layers in ten fit the NPU (JANAS_NPU_LAYERS=2: the first ones
 * alone, however few; 0: never). The number of layers done
 * (m->n_layer: all), m->x their output, the caller's loop going on from
 * there; -1 if not done (nothing touched), -2 if the NPU failed halfway
 * (the block cannot be finished).
 */
int janas_m_npu_layers(struct janas_llm_model *m, uint32_t n, uint32_t pos0);
/*
 * qwen4exp's layers on the NPU (model_npu_hc.c; JANAS_NPU_HC=0 not): each layer
 * two graphs - the streams' sum and mix and the input products; the output
 * product, the sum, the mix before the FFN and the shared expert - the
 * recurrence or the attention and the routed experts on the CPU between
 * them, the block in two halves taking turns. 0 done (m->hc_res the
 * streams after the last layer), -1 not done (nothing touched), -2 failed
 * halfway.
 */
int janas_m_npu_hc(struct janas_llm_model *m, const int32_t *tokens, uint32_t n,
                   uint32_t pos0);
/*
 * ZAYA's layers on the NPU (model_npu_zaya.c; JANAS_NPU_LAYERS=0 not): each
 * layer two graphs - the residual, its norm and q, k, v; the output
 * product, the residual and the mixture's norm - the convolutions and the
 * attention, then the router and the experts, on the CPU between them, the
 * block in two halves taking turns. 0 done (m->x the residual after the
 * last layer), -1 not done: the CPU's path, from the block's embeddings.
 */
int janas_m_npu_zaya(struct janas_llm_model *m, uint32_t n, uint32_t pos0);
/* MiniCPM5's the same way (model_npu_cpm.c): 0 done, m->x the block's
   output; -1 the CPU's path */
int janas_m_npu_cpm(struct janas_llm_model *m, uint32_t n, uint32_t pos0);

/* LFM3's short convolution (model_sconv.c). janas_m_sconv_load: layer l's
   tensors into ly, 0 or -1 with err. janas_m_sconv_layer: the layer on the
   block normalized in m->xq, its output (through the layer's post norm)
   added to m->x. */
int janas_m_sconv_load(struct janas_llm_model *m, const struct janas_jns *j,
                       uint32_t l, struct layer *ly, char *err, size_t err_len);
void janas_m_sconv_layer(struct janas_llm_model *m, const struct layer *ly,
                         uint32_t n);
/* its middle alone, for a caller that made the input's product itself (the
   NPU's layers): b, c and x of n rows in m->big, the output before
   out_proj into m->att, on m->cur's state */
void janas_m_sconv_core(struct janas_llm_model *m, const struct layer *ly,
                        uint32_t n);

/* gpt-oss's own (model_oai.c). janas_m_oai_layer: layer l's biases - the
   router's, the experts' three - or -1 and err. janas_m_oai_act: expert
   e's biases on a pair's gate and up (ff each) and their activation into
   h. janas_m_oai_down_bias: expert e's bias on the outputs of its pairs
   a .. b of the pair buffers. */
int janas_m_oai_layer(struct janas_llm_model *m, const struct janas_jns *j,
                      uint32_t l, struct layer *ly, char *err, size_t err_len);
void janas_m_oai_act(const struct janas_llm_model *m, uint32_t e,
                     const float *gate, const float *up, float *h, uint32_t ff);
void janas_m_oai_down_bias(struct janas_llm_model *m, uint32_t e, uint32_t a,
                           uint32_t b);

/* K2-Horizon's routed values (model_mova.c). janas_m_mova_load: layer l's
   value experts, their router and bias into ly: 1 found, 0 the layer has
   none (a value matrix, as everywhere), -1 with err. janas_m_mova_alloc:
   the buffers for blocks of B tokens, 0 or -1. janas_m_mova_router: the
   task of the router's product for n tokens whose input in Q8_K is at in
   (cin wide). janas_m_mova_values: after that product, each token's
   experts chosen and its values, sum of w_k SiLU(W_k x), into m->vv;
   0, or -1. janas_m_mova_free frees the buffers. */
int janas_m_mova_load(struct janas_llm_model *m, const struct janas_jns *j,
                      uint32_t l, struct layer *ly, uint32_t kvd, char *err,
                      size_t err_len);
int janas_m_mova_alloc(struct janas_llm_model *m, size_t B, uint32_t kvd);
struct janas_matvec_task janas_m_mova_router(struct janas_llm_model *m,
                                             const struct layer *ly,
                                             const void *in, uint32_t cin,
                                             uint32_t n);
void janas_m_mova_values(struct janas_llm_model *m, const struct layer *ly,
                         const void *in, uint32_t cin, uint32_t n);
void janas_m_mova_free(struct janas_llm_model *m);
/* What it needs of model_zaya.c: the layer a pass is in, said; the
   router's state and the experts' sum of a block exchanged with the
   caller's buffers (and back, by the same call); layer l's residual
   vectors - the output's scale, the residual's, the bias - the
   attention's (ffn 0) or the mixture's (1); the router's width. */
void janas_m_zaya_at_layer(struct janas_llm_model *m, uint32_t l);
void janas_m_zaya_bufs(struct janas_llm_model *m, float **state, float **acc);
void janas_m_zaya_res(const struct janas_llm_model *m, uint32_t l, int ffn,
                      const float *v[3]);
uint32_t janas_m_zaya_rw(const struct janas_llm_model *m);
/* A prompt's group of nt tokens (embeddings X) layer by layer through the
   same graphs, its RoPE tables for all of them in m->rope_cos and
   m->rope_sin: the streams after the last layer into R (nt x hc_n x dm).
   0; -1 not taken, nothing done; -2 failed halfway. */
int janas_m_npu_hc_group(struct janas_llm_model *m, const int32_t *tokens,
                         uint32_t nt, uint32_t pos0, const float *X, float *R);
/* The calibration of the NPU's INT8 activations (JANAS_NPU_A8=1): rows of
   width values (stride apart) of an input of layer l's products, at site
   0 the attention's output (wo), 1 the FFN's norm (gate, up), 2 the FFN's
   intermediate (down), 3 the norm before the attention (q, k, v); their
   channel maxima kept. Nothing outside a calibration's pass. */
void janas_m_npu_calib(struct janas_llm_model *m, int site, uint32_t l,
                       const float *x, uint32_t rows, uint32_t width,
                       size_t stride);
/* model_iqt.c: whether the model's experts can be made over at a level
   (the slots' room set in m->j, before the cache is made: the level, or 0),
   their layers then given the new layout (after), the slots a request uses
   made over the first time, and the memory let go */
int janas_m_iqt_plan(struct janas_llm_model *m, int level);
void janas_m_iqt_apply(struct janas_llm_model *m);
/* the background filling makes over the experts it reads */
void janas_m_iqt_on_warm(struct janas_llm_model *m);
void janas_m_iqt_make(struct janas_llm_model *m,
                      struct janas_expert_cache *cache, uint32_t l,
                      const uint8_t *const *slots, size_t n);
void janas_m_iqt_free(struct janas_llm_model *m);
void janas_m_products(struct janas_llm_model *m, struct janas_gpu *g,
                      const struct janas_matvec_task *t, size_t n);
uint32_t *janas_m_profile_read(const struct janas_llm_model *m, size_t *used);
void janas_m_profile_write(const struct janas_llm_model *m);
/* the profile and the tuner written, now and then while in use */
void janas_m_save_state(struct janas_llm_model *m, int force);
/* nvec vectors of n values (xs floats apart) rotated and quantized as
   janas_hadamard_quantize does (y: ys groups apart), their blocks shared
   out among the threads; with gate (gs floats apart) each value is first
   multiplied in place by the sigmoid of its gate (qwen3next's attention
   output). The same bits as one thread. */
void janas_m_hd_quantize(struct janas_llm_model *m, float *x, size_t xs,
                         const float *gate, size_t gs,
                         struct janas_block_q8k *y, size_t ys, uint32_t n,
                         uint32_t nvec, int perm, int det);
void janas_m_norm_quant(struct janas_llm_model *m, const float *w,
                        uint32_t first, uint32_t n);
void janas_m_residual(struct janas_llm_model *m, uint32_t n);
void janas_m_post_norm(struct janas_llm_model *m, const float *w, uint32_t n);
void janas_m_attn_core(struct janas_llm_model *m, const struct layer *ly,
                       uint32_t n, uint32_t pos0, double ta);
/* The same with qwen4exp's sparse attention past its budget, as
   janas_m_attn_layer does it (the indexer reads m->xn). */
void janas_m_attn_core_qsa(struct janas_llm_model *m, const struct layer *ly,
                           uint32_t n, uint32_t pos0, double ta);
/* model_eagle.c: an EAGLE-3 head, its file in mtp_j (janas_m_eagle_is:
   whether a file is one); keep: layer l's input of the pass's n rows, if
   the head reads it; fc: the kept inputs fused into hid; forward and draft:
   janas_llm_mtp_forward's and _draft's */
int janas_m_eagle_is(const struct janas_jns *j);
int janas_m_eagle_load(struct janas_llm_model *m, char *err, size_t len);
/* its buffers for blocks of m->blk rows, once that is known; 0 or -1 */
int janas_m_eagle_buffers(struct janas_llm_model *m);
void janas_m_eagle_free(struct janas_llm_model *m);
void janas_m_eagle_keep(struct janas_llm_model *m, uint32_t l, uint32_t n);
void janas_m_eagle_fc(struct janas_llm_model *m, uint32_t n);
int janas_m_eagle_forward(struct janas_llm_model *m, const int32_t *tokens,
                          const float *hidden, uint32_t n, uint32_t pos0,
                          float *logits, int all_logits);
int janas_m_eagle_draft(struct janas_llm_model *m, const int32_t *tokens,
                        const float *hidden, uint32_t n, uint32_t pos0,
                        int32_t *token, float *conf);
/* the RoPE tables of a pass's n rows from pos0 (model.c) */
void janas_m_set_rope(struct janas_llm_model *m, uint32_t n, uint32_t pos0);
/* A looped model between two loops: the output norm on m->x's n rows. */
void janas_m_loop_norm(struct janas_llm_model *m, uint32_t n);
void janas_m_attn_layer(struct janas_llm_model *m, const struct layer *ly,
                        uint32_t n, uint32_t pos0);
void janas_m_rec_layer(struct janas_llm_model *m, const struct layer *ly,
                       uint32_t n);
/* Its recurrence on a block whose input products are in m->big and betas
   and alphas in m->ba: the convolution, the state, the gated norm, into
   m->att. ta: when the layer began (its products counted with it). */
void janas_m_rec_core(struct janas_llm_model *m, const struct layer *ly,
                      uint32_t n, double ta);
/* Qwen3.5's betas then alphas into m->ba, from n normalized rows of xn. */
void janas_m_rec_ba(struct janas_llm_model *m, const struct layer *ly,
                    const float *xn, uint32_t n);
void janas_m_embed(struct janas_llm_model *m, int32_t token, float *x);
/* the table's row as it is, without the scale or norm the model's own
   input gets (a drafter embeds with the table alone) */
void janas_m_embed_raw(struct janas_llm_model *m, int32_t token, float *x);
/* sum of exp(l[i] - mx), i < n, vectorized where the CPU can */
double janas_m_exp_sum(const float *l, uint32_t n, float mx);
/* the draft head: the first base rows of the head src (rows of row_bytes) */
int janas_m_init_draft_head(struct janas_llm_model *m, const uint8_t *src,
                            size_t row_bytes, uint32_t base, int panels);
/* A head's row t from src (row_bytes a row): copied, or out of PTQ1_P's
   panels (cols wide) as a PTQ1_0 row if panels */
void janas_m_head_row(const uint8_t *src, size_t row_bytes, int panels,
                      size_t cols, uint32_t t, uint8_t *dst);
/* model_dflash.c: a DFlash-2 drafter (a file of architecture "dflash"),
   behind the MTP block's calls. keep: the layers' inputs it reads, from
   std_layer; fc: those fused into the rows janas_llm_model_hidden gives;
   forward: n context rows at pos0 into its caches; draft: the same, then
   the block after tokens[n - 1] - or, chained (hidden not the model's own
   rows), the block's next token */
int janas_m_dflash_is(const char *path);
int janas_m_dflash_load(struct janas_llm_model *m, const char *path,
                        int attn_scores, char *err, size_t err_len);
void janas_m_dflash_free(struct janas_llm_model *m);
/* the drafts a block gives: its size less the token it starts from */
uint32_t janas_m_dflash_drafts(const struct janas_llm_model *m);
uint32_t janas_m_dflash_proposal(const struct janas_llm_model *m, uint32_t i,
                                 const int32_t **ids, const float **probs);
void janas_m_dflash_keep(struct janas_llm_model *m, uint32_t l, uint32_t n);
void janas_m_dflash_fc(struct janas_llm_model *m, uint32_t n);
int janas_m_dflash_forward(struct janas_llm_model *m, const float *hidden,
                           uint32_t n, uint32_t pos0);
int janas_m_dflash_draft(struct janas_llm_model *m, const int32_t *tokens,
                         const float *hidden, uint32_t n, uint32_t pos0,
                         int32_t *token, float *conf);
int janas_m_assist_is(const char *path);
int janas_m_assist_load(struct janas_llm_model *m, const char *path,
                        int attn_scores, char *err, size_t err_len);
void janas_m_assist_free(struct janas_llm_model *m);
int janas_m_assist_head(struct janas_llm_model *m, uint32_t base);
int janas_m_assist_draft(struct janas_llm_model *m, int32_t token,
                         const float *h, uint32_t p, float *hnext, int32_t *out,
                         float *conf);
int janas_m_ple_inputs(struct janas_llm_model *m, const int32_t *tokens,
                       uint32_t n, uint32_t pos0);
/* y (n rows of rows) = scale w x (n rows of cols): w bf16, rows of cols,
   x already at bf16 (janas_m_round_bf16), as llama.cpp meets a bf16 matrix;
   each row and token one thread's, the same bits whatever the threads
   (model_ple.c) */
void janas_m_bf16_product(struct janas_llm_model *m, const uint16_t *w,
                          const float *x, float *y, uint32_t rows,
                          uint32_t cols, uint32_t n, float scale);
/* the same for Q8_0 weights, x kept as it is (janas_q8w_dot): the CPU's,
   the same bits whatever the threads */
void janas_m_q8w_product(struct janas_llm_model *m, const void *w,
                         const float *x, float *y, uint32_t rows, uint32_t cols,
                         uint32_t n, float scale);
/* a tensor's reserved field, in memory: its products on float inputs
   (janas_m_q8w_product), a mix rewritten at load from BF16 */
#define JANAS_TENSOR_FLOAT_IN 1
float janas_m_round_bf16(float f);
void janas_m_ple_layer(struct janas_llm_model *m, const struct layer *ly,
                       uint32_t l, uint32_t n);
int janas_m_exp_tracing(void);
void janas_m_exp_report(void);
/* qwen4exp (model_hc.c): its tensors and buffers at load (0, or -1 with
   err), freed with the model; a block's layers on the embeddings in x,
   the final mix of the streams into xn and xq (tokens first .. n - 1) */
int janas_m_hc_load(struct janas_llm_model *m, char *err, size_t err_len);
/* layer l's tensors from file j: the main model's, or its MTP block's */
int janas_m_hc_layer_load(struct janas_llm_model *m, const struct janas_jns *j,
                          uint32_t l, struct layer *ly, char *err,
                          size_t err_len);
int janas_m_hc_alloc(struct janas_llm_model *m, char *err, size_t err_len);
/* a sequence's n-gram rings (the model's own: janas_m_hc_alloc), and
   their end: 0, or -1 out of memory */
int janas_m_hc_seq_alloc(struct janas_llm_model *m, struct janas_seq *s);
void janas_m_hc_seq_free(struct janas_seq *s);
/* the mixes' BF16 matrices quantized in place as JANAS_HC_MIX asks, once
   the resident region is read (model_hc_quant.c): 0, or -1 with err */
int janas_m_hc_requant(struct janas_llm_model *m, char *err, size_t err_len);
void janas_m_hc_free(struct janas_llm_model *m);
int janas_m_hc_layers(struct janas_llm_model *m, const int32_t *tokens,
                      uint32_t n, uint32_t pos0);
/* the same in parts (janas_llm_model_forward_group): the streams set to
   the embeddings in m->x, then layer l on them (0, or -1) */
void janas_m_hc_start(struct janas_llm_model *m, uint32_t n);
int janas_m_hc_layer(struct janas_llm_model *m, uint32_t l,
                     const int32_t *tokens, uint32_t n, uint32_t pos0);
void janas_m_hc_head(struct janas_llm_model *m, uint32_t first, uint32_t n);
/* The n-gram embeddings of the layer that has them added to the streams in
   m->hc_res, for n tokens from pos0 (tokens theirs). 0, or -1. */
int janas_m_hc_ng(struct janas_llm_model *m, const struct layer *ly,
                  const int32_t *tokens, uint32_t n, uint32_t pos0);
/* The MTP block of qwen4exp (janas_llm_mtp_forward): the tokens'
   embeddings in x and the rope set, hidden the trunk's residual after its
   last layer (hc_n x d_model a row, janas_llm_model_hidden); the block's
   own residual into mtp_hid, its final mix of rows first .. n - 1 into xn
   and xq. 0, or -1. */
int janas_m_hc_mtp(struct janas_llm_model *m, const float *hidden, uint32_t n,
                   uint32_t pos0, uint32_t first);
/* the n-gram layer's start for a block (the GPU's, model_gpu.c): its
   history checked, its tokens into the ring, their rows of the table into
   ng_emb (n x d_model); the caller sets ng_hi to pos0 + n once the block
   is done. 0, or -1 (the history is not there). */
int janas_m_hc_ng_begin(struct janas_llm_model *m, const int32_t *tokens,
                        uint32_t n, uint32_t pos0);
/* The cos and sin (n_rot floats a row: the cos, then the sin) of
   positions pos0 .. pos0 + n - 1, then of the first position of each block
   from pos0 / ix_ratio on (n / ix_ratio + 2 rows), as the indexer turns its
   queries and its blocks' keys: janas_gpu_tok_model's ix_rope */
void janas_m_qsa_rope(const struct janas_llm_model *m, float *out,
                      uint32_t pos0, uint32_t n);
/* the indexer's keys of n positions from pos0 of attention layer ly, from
   its input at bf16 (xb, n x d_model) - the CPU's own, after a block
   on the GPU (model_gpu.c; model_qsa.c) */
void janas_m_qsa_keys(struct janas_llm_model *m, const struct layer *ly,
                      const float *xb, uint32_t n, uint32_t pos0);
/* the n-gram rings when the context moves along (janas_llm_model_shift):
   0, or -1 if the history to move is no longer in them */
int janas_m_hc_shift(struct janas_llm_model *m, uint32_t keep, uint32_t drop,
                     uint32_t n_kv);
/* qwen4exp's sparse attention (model_qsa.c): its tensors and buffers once
   the layers are loaded (0, or -1 with err), freed; after a block's dense
   attention, the rows of the queries that see more than it keeps, again
   over the positions chosen */
int janas_m_qsa_load(struct janas_llm_model *m, char *err, size_t err_len);
void janas_m_qsa_free(struct janas_llm_model *m);
/* the buffers of the sizes in m->ix_*: 0, or -1 with why */
int janas_m_qsa_alloc(struct janas_llm_model *m, char *err, size_t err_len);
/* model_qsa_nc.c: NemoChonk's indexer - its sizes and tensors; a block's
   keys (ix_kb), queries (ix_qs) and heads' weights (ix_w) from the layer's
   normalized input */
int janas_m_qsa_nc_load(struct janas_llm_model *m, char *err, size_t err_len);
void janas_m_qsa_nc_prep(struct janas_llm_model *m, const struct layer *ly,
                         uint32_t n);
/* ... a layer's indexer tensors, layer l of file j (the model's, or its
   draft head's) */
int janas_m_qsa_nc_layer(struct janas_llm_model *m, const struct janas_jns *j,
                         uint32_t l, struct layer *ly, char *err,
                         size_t err_len);
/* The slots of indexer keys a sequence holds: the attention layers', and
   with NemoChonk's draft head one more for its layer. */
static inline uint32_t janas_m_ix_slots(const struct janas_llm_model *m)
{
    return m->n_attn + (m->ix_plain && m->mtp ? 1u : 0u);
}
/* a sequence's raw and pooled keys (the model's own: janas_m_qsa_load),
   and their end: 0, or -1 out of memory */
int janas_m_qsa_seq_alloc(struct janas_llm_model *m, struct janas_seq *s);
void janas_m_qsa_seq_free(struct janas_seq *s);
void janas_m_qsa(struct janas_llm_model *m, const struct layer *ly, uint32_t n,
                 uint32_t pos0);
/* The pooled keys of the blocks before n, from the raw keys put back (a
   state loaded) */
void janas_m_qsa_restore(struct janas_llm_model *m, uint32_t n);
/* the raw keys and the blocks when the context moves along */
void janas_m_qsa_shift(struct janas_llm_model *m, uint32_t keep, uint32_t drop,
                       uint32_t n_kv);
/* DeepSeek-V4 (model_ds4.c): its hyperparameters (0, or -1), layer l's
   tensors, its buffers once the block is known, freed; a sequence's state
   freed; a block's layers on the embeddings in x, the streams mixed back
   into x for the output norm; the mixture's choice of layer l for the n
   tokens normalized in xn (pair_tok, pair_exp, pair_w), from the tokens
   in gtok_tokens where the layer routes by table */
int janas_m_ds4_params(struct janas_llm_model *m);
int janas_m_ds4_layer_load(struct janas_llm_model *m, const struct janas_jns *j,
                           uint32_t l, struct layer *ly, char *err,
                           size_t err_len);
/* the MTP block's own (its final mix), once its layer is loaded from
   mtp_j; its pass on the main model's streams after the last layer
   (hidden, 4 x d_model a row), the tokens' embeddings in x: its rows first
   .. n - 1 normalized into xn and xq for the head */
int janas_m_ds4_mtp_load(struct janas_llm_model *m, char *err, size_t err_len);
int janas_m_ds4_mtp(struct janas_llm_model *m, const float *hidden, uint32_t n,
                    uint32_t pos0, uint32_t first);
int janas_m_ds4_alloc(struct janas_llm_model *m);
void janas_m_ds4_free(struct janas_llm_model *m);
void janas_m_ds4_seq_free(struct janas_llm_model *m, struct janas_seq *sq);
int janas_m_ds4_layers(struct janas_llm_model *m, uint32_t n, uint32_t pos0);
/* whether the current sequence can go back to position n: its rings still
   hold the window before it */
int janas_m_ds4_rewind_ok(const struct janas_llm_model *m, uint32_t n);
void janas_m_ds4_route(struct janas_llm_model *m, const struct layer *ly,
                       uint32_t l, uint32_t n);
/* Inkling-2-Mini (model_ink.c): as DeepSeek-V4's - its hyperparameters,
   layer l's tensors, its buffers, freed; a sequence's state freed; a
   block's 48 layer passes on the embeddings in x, the final depth mix into
   x for the output norm; whether the sequence can go back to n */
int janas_m_ink_params(struct janas_llm_model *m);
int janas_m_ink_layer_load(struct janas_llm_model *m, uint32_t l,
                           struct layer *ly, char *err, size_t err_len);
int janas_m_ink_alloc(struct janas_llm_model *m);
void janas_m_ink_free(struct janas_llm_model *m);
void janas_m_ink_seq_free(struct janas_llm_model *m, struct janas_seq *sq);
int janas_m_ink_layers(struct janas_llm_model *m, uint32_t n, uint32_t pos0);
int janas_m_ink_rewind_ok(const struct janas_llm_model *m, uint32_t n);

/* ZAYA1 (model_zaya.c). A layer's tensors; the model's buffers; a
   sequence's kept positions (begin: 0, or -1 without memory; check: 0
   where a pass from pos0 finds what it needs; end: the pass done; stand:
   the log at position pos, from now on called now_called, nothing after
   it; renumber: the same with what is kept left as it is); the log itself
   and the slot of a position in a layer's ring, for the GPU's whole pass,
   and a layer's and the model's own for it (gpu_token.h); the embedding's
   scale; in the attention, the queries, keys and
   values after their products made what the attention reads, and its
   residual; in the mixture, the zeroed sum the experts add to and the
   routing - the pairs written, their count returned, UINT32_MAX without
   memory (observed: the model's own experts, shown to a route observer:
   every token's best expert, taken or not); the layers of a pass. */
enum { JANAS_ZAYA_MAX_ROWS = 1024 };
/* Ling 3.0's attention (model_mla.c): a layer's tensors, the model's
   scratch, the layer itself on the normalized block */
int janas_m_mla_load(struct janas_llm_model *m, const struct janas_jns *j,
                     uint32_t l, struct layer *ly, char *err, size_t err_len);
int janas_m_mla_alloc(struct janas_llm_model *m, size_t block);
void janas_m_mla_free(struct janas_llm_model *m);
void janas_m_mla_layer(struct janas_llm_model *m, const struct layer *ly,
                       uint32_t n, uint32_t pos0);
/* Its middle, on m->q and m->vv as the products give them (model_mla.c):
   the heads laid, the attention, the outputs gated and cut into m->att, a
   token's n_head x mla_vd numbers after the other's. */
void janas_m_mla_core(struct janas_llm_model *m, const struct layer *ly,
                      uint32_t n, uint32_t pos0, const float *lat, size_t ls,
                      const float *kpe, size_t ks, const float *gt, double ta);
/* The layer's tensors for the NPU's graphs (model_npu_cpm.c): 0 the
   query's half, 1 its norm, 2 the queries', 3 the latent's with the
   positional part, 4 the latent's norm, 5 the values', 6 the gates' */
const struct janas_jns_tensor *janas_m_mla_tensor(const struct layer *ly,
                                                  int which);
struct janas_gpu_tok_layer;
void janas_m_mla_gpu_layer(const struct janas_llm_model *m,
                           const struct layer *ly,
                           struct janas_gpu_tok_layer *g);
int janas_m_zaya_layer_load(struct janas_llm_model *m, uint32_t l,
                            struct layer *ly, char *err, size_t err_len);
int janas_m_zaya_alloc(struct janas_llm_model *m);
void janas_m_zaya_free(struct janas_llm_model *m);
void janas_m_zaya_seq_free(struct janas_llm_model *m, struct janas_seq *s);
size_t janas_m_zaya_seq_bytes(const struct janas_llm_model *m);
int janas_m_zaya_check(const struct janas_seq *s, uint32_t pos0);
int janas_m_zaya_begin(struct janas_llm_model *m, struct janas_seq *s,
                       uint32_t pos0);
void janas_m_zaya_end(struct janas_seq *s, uint32_t pos0, uint32_t n);
void janas_m_zaya_stand(struct janas_llm_model *m, struct janas_seq *s,
                        uint32_t pos, uint32_t now_called);
void janas_m_zaya_renumber(struct janas_llm_model *m, struct janas_seq *s,
                           uint32_t pos, uint32_t now_called);
float *janas_m_zaya_log(const struct janas_llm_model *m,
                        const struct janas_seq *s, size_t *bytes);
uint32_t janas_m_zaya_slot(const struct janas_llm_model *m,
                           const struct janas_seq *s, uint32_t pos);
struct janas_gpu_tok_zaya;
struct janas_gpu_tok_model;
void janas_m_zaya_gpu_layer(const struct janas_llm_model *m,
                            const struct janas_seq *s, uint32_t l,
                            struct janas_gpu_tok_zaya *out);
void janas_m_zaya_gpu_model(const struct janas_llm_model *m,
                            struct janas_gpu_tok_model *md);
/* what a state of n positions keeps of them (the two before n, every
   layer's: state_floats numbers), copied out - -1 where the sequence does
   not hold them - and put back, the sequence then standing at n */
size_t janas_m_zaya_state_floats(const struct janas_llm_model *m);
int janas_m_zaya_state_get(const struct janas_llm_model *m,
                           const struct janas_seq *s, uint32_t n, float *out);
int janas_m_zaya_state_put(struct janas_llm_model *m, struct janas_seq *s,
                           uint32_t n, const float *in);
void janas_m_zaya_embed(const struct janas_llm_model *m, float *x);
void janas_m_zaya_cca(struct janas_llm_model *m, const struct layer *ly,
                      uint32_t n, uint32_t pos0);
void janas_m_zaya_attn_residual(struct janas_llm_model *m,
                                const struct layer *ly, uint32_t n);
float *janas_m_zaya_acc(struct janas_llm_model *m, uint32_t n);
uint32_t janas_m_zaya_route(struct janas_llm_model *m, const struct layer *ly,
                            uint32_t l, uint32_t n, int observed);
int janas_m_zaya_layers(struct janas_llm_model *m, uint32_t n, uint32_t pos0);
/* The mask rows of a pass (model_zaya_draft.c's drafts): canvas says how
   many ride the pass of n tokens from pos0 after its own rows - none
   unless it checks drafts and has the room - and their token; masks how
   many ride the pass being made; mask_attn, after the block's attention,
   their queries, keys and values and their attention, into rows n .. of
   the block's. */
uint32_t janas_m_zaya_canvas(struct janas_llm_model *m, uint32_t n,
                             uint32_t pos0, int all_logits, uint32_t *mask);
/* ... the same count, nothing set: what a pass will carry */
uint32_t janas_m_zaya_canvas_rows(const struct janas_llm_model *m, uint32_t n,
                                  uint32_t pos0, int all_logits,
                                  uint32_t *mask);
uint32_t janas_m_zaya_masks(const struct janas_llm_model *m);
void janas_m_zaya_mask_attn(struct janas_llm_model *m, const struct layer *ly,
                            uint32_t n);
/* model_attn.c: rows row0 .. row0 + n - 1 of the block (n <=
   JANAS_ATTN_MAX_BLOCK) as a span the cache does not keep, at positions
   pos0 .. of the model's current sequence: their queries and keys turned,
   their keys and values put at those positions for the span's attention -
   each row sees the cache before pos0 and the whole span - into m->att,
   and what the cache held there put back. */
void janas_m_attn_span(struct janas_llm_model *m, const struct layer *ly,
                       uint32_t row0, uint32_t n, uint32_t pos0);
/* model_zaya_draft.c: a ZAYA "Diffusion" model's draft heads (a file of
   their own, tools/hf2jns_zaya.c), behind the MTP block's calls. is: the
   file is one; want: whether the next passes that check drafts carry the
   mask rows; rows: how many they carry now and their token (0: none);
   none: the last pass's are no more; keep: their final states x (rows of
   d_model, before the output norm) of the pass anchored at position pos;
   count: the drafts a pass gives at most; draft and proposal as
   janas_m_dflash_draft and _proposal (a pass without mask rows: no draft,
   a chance of -1). */
int janas_m_zaya_draft_is(const char *path);
int janas_m_zaya_draft_load(struct janas_llm_model *m, const char *path,
                            uint32_t draft_vocab, char *err, size_t len);
/* tokens the conversation shows: drafted over from now on, beside the
   lowest draft_vocab ids */
void janas_m_zaya_draft_note(struct janas_llm_model *m, const int32_t *tokens,
                             uint32_t n);
void janas_m_zaya_draft_free(struct janas_llm_model *m);
/* (want: 1 when the rows will ride; rest: not for that many of the passes
   that ask for them) */
int janas_m_zaya_draft_want(struct janas_llm_model *m, int on);
void janas_m_zaya_draft_rest(struct janas_llm_model *m, uint32_t passes);
uint32_t janas_m_zaya_draft_rows(const struct janas_llm_model *m,
                                 uint32_t *mask);
void janas_m_zaya_draft_none(struct janas_llm_model *m);
void janas_m_zaya_draft_keep(struct janas_llm_model *m, const float *x,
                             uint32_t pos);
uint32_t janas_m_zaya_draft_count(const struct janas_llm_model *m);
uint32_t janas_m_zaya_draft_proposal(const struct janas_llm_model *m,
                                     uint32_t i, const int32_t **ids,
                                     const float **probs);
int janas_m_zaya_draft(struct janas_llm_model *m, const int32_t *tokens,
                       const float *hidden, uint32_t n, uint32_t pos0,
                       int32_t *token, float *conf);
/* which experts a moe_block call runs */
enum { MOE_ALL, MOE_SHARED, MOE_ROUTED };

/* Nemotron-H (model_nh.c, model_mamba.c) */
int janas_m_nh_kind(struct janas_llm_model *m, uint32_t l);
int janas_m_nh_params(struct janas_llm_model *m);
int janas_m_nh_layer_load(struct janas_llm_model *m, uint32_t l,
                          struct layer *ly, char *err, size_t err_len);
int janas_m_nh_alloc(struct janas_llm_model *m);
void janas_m_nh_free(struct janas_llm_model *m);
int janas_m_nh_layers(struct janas_llm_model *m, uint32_t n, uint32_t pos0);
/* up, relu^2 (with the model's clamp), down on the normalized block's
   blocks (xq), added to x: Nemotron-H's shared expert, NemoChonk's too and
   its dense feed-forwards */
void janas_m_nh_updown(struct janas_llm_model *m,
                       const struct janas_jns_tensor *up,
                       const struct janas_jns_tensor *down, uint32_t n);
/* model_nc.c: NemoChonk, behind model_nh.c's calls */
/* model_dory.c: NVIDIA's Dory 2.0 on the same frame. unroll: the handle
   made to show the layers as the model runs them, before they are counted;
   slot: a shown layer's place for its state (an attention of the block may
   share its first loop's) */
int janas_m_dory_unroll(struct janas_llm_model *m, uint32_t loops, int cache,
                        char *err, size_t err_len);
int janas_m_dory_kind(struct janas_llm_model *m, uint32_t l);
uint32_t janas_m_dory_slot(struct janas_llm_model *m, uint32_t l,
                           const struct layer *ly);
int janas_m_dory_params(struct janas_llm_model *m);
int janas_m_dory_layer_load(struct janas_llm_model *m, uint32_t l,
                            struct layer *ly, char *err, size_t err_len);
int janas_m_dory_alloc(struct janas_llm_model *m);
void janas_m_dory_free(struct janas_llm_model *m);
int janas_m_dory_layers(struct janas_llm_model *m, uint32_t n, uint32_t pos0);
/* model_npu_dory.c: its layers whole on the NPU. ready: 1 where a block of
   nt tokens may go that way (the graphs made the first time); layer: shown
   layer l done there, the residual updated - 0, or -1 (nothing done: the
   CPU takes the layer), -2 (its state moved and its output is lost) */
int janas_m_npu_dory_ready(struct janas_llm_model *m, uint32_t nt);
int janas_m_npu_dory_layer(struct janas_llm_model *m, uint32_t l, uint32_t nt,
                           uint32_t pos0);
/* model_gdp.c: the middle of a gated delta product layer on the block's
   rows of big, ba and att (its products made by the caller) */
void janas_m_gdp_core(struct janas_llm_model *m, const struct layer *ly,
                      uint32_t n, double ta);
/* ... for the GPU's whole pass (gpu_token_dory.c): why the file is not for
   it (NULL: it is), a layer's description, the model's */
struct janas_gpu_tok_layer;
struct janas_gpu_tok_model;
const char *janas_m_dory_gpu_why(const struct janas_llm_model *m);
void janas_m_dory_gpu_layer(const struct janas_llm_model *m, uint32_t l,
                            struct janas_gpu_tok_layer *g);
void janas_m_dory_gpu_model(struct janas_llm_model *m,
                            struct janas_gpu_tok_model *md);
/* One product of a Dory layer: y (n rows of rows numbers, ys floats apart;
   0: rows) = w xf, xf n rows of cols floats. BF16 weights read the floats
   rounded to bf16 (janas_m_bf16_product), other types their Q8_K. */
void janas_m_dory_product(struct janas_llm_model *m,
                          const struct janas_jns_tensor *w, const float *xf,
                          float *y, uint32_t rows, uint32_t cols, uint32_t n,
                          uint32_t ys);
int janas_m_nc_kind(struct janas_llm_model *m, uint32_t l);
int janas_m_nc_params(struct janas_llm_model *m);
int janas_m_nc_layer_load(struct janas_llm_model *m, uint32_t l,
                          struct layer *ly, char *err, size_t err_len);
int janas_m_nc_alloc(struct janas_llm_model *m);
void janas_m_nc_free(struct janas_llm_model *m);
int janas_m_nc_layers(struct janas_llm_model *m, uint32_t n, uint32_t pos0);
/* its draft head (MTP): the layer's tensors from the head's file; the
   experts' shortcut from x before the attention; the mixture on the
   normalized block, added to x */
int janas_m_nc_mtp_load(struct janas_llm_model *m, struct layer *ly, char *err,
                        size_t err_len);
void janas_m_nc_mtp_shortcut(struct janas_llm_model *m, const struct layer *ly,
                             uint32_t n);
int janas_m_nc_mtp_ffn(struct janas_llm_model *m, const struct layer *ly,
                       uint32_t n);
/* model_gdp.c: a recurrent layer of NemoChonk on the normalized block,
   added to x */
void janas_m_gdp_layer(struct janas_llm_model *m, const struct layer *ly,
                       uint32_t n);
void janas_m_mamba_layer(struct janas_llm_model *m, const struct layer *ly,
                         uint32_t n);
/* The router of layer l applied ahead to the state x (for the predictor
   probe, janas_llm_model_route_predictor): 0 or -1. */
int janas_m_route_predict(struct janas_llm_model *m, uint32_t l, uint32_t n);
/* Layer l + 1's k likeliest experts from layer l's normalized input xn of
   a single token, its norm undone and l + 1's applied (the GPU's token,
   which keeps the state on the card, reads ahead with them): 0, or -1. */
int janas_m_rank_ahead(struct janas_llm_model *m, uint32_t l, const float *xn,
                       uint32_t k, uint32_t *ids);
/* The router of layer l applied to the state x of n tokens: its first k
   experts for each token into ids (n x k), best first. 0, or -1 when the
   layer has no router to apply ahead. Uses xn, xq and router. */
int janas_m_route_rank(struct janas_llm_model *m, uint32_t l, uint32_t n,
                       uint32_t k, uint32_t *ids);
/* Reads ahead for layer l + 1 of a single token (JANAS_PREFETCH). */
void janas_m_prefetch(struct janas_llm_model *m, uint32_t l);
/* The same for a prefill block of n tokens (JANAS_PREFETCH_PREFILL). */
void janas_m_prefetch_block(struct janas_llm_model *m, uint32_t l, uint32_t n);
/* Whether a card with memory of its own runs every pass whole
   (JANAS_GPU_WHOLE, on unless 0), and whether a mixture's experts go
   through its tier there (JANAS_GPU_TIER=0: not), model_gpu.c. */
int janas_m_gpu_whole(void);
int janas_m_gpu_tier(const struct janas_llm_model *m);
/* Experts ids[0..nd) of layer l (their slots) on the pairs of rows
   [ra[i], rb[i]) of out, row r token tok[r] of xn (n tokens of d_model
   floats, normalized), on the CPU: their down products before the
   router's weights, for the GPU's tier (gpu_token.h cpu_rows). 0, or -1. */
int janas_m_expert_rows(struct janas_llm_model *m, uint32_t l, uint32_t n,
                        const float *xn, uint32_t nd, const uint32_t *ids,
                        const uint8_t *const *slots, const uint32_t *ra,
                        const uint32_t *rb, const uint32_t *tok, float *out);
int janas_m_moe_block(struct janas_llm_model *m, const struct layer *ly,
                      struct janas_expert_cache *cache,
                      const struct janas_jns_layer *jl, uint32_t l, uint32_t n,
                      int part);

/* The pass is on m->cur alone (janas_llm_model_forward, or a call outside
   a pass: the MTP block's): its pictures, its recurrent state, the GPU's
   and the NPU's copies are those of the pass. Not so for
   janas_llm_model_forward_parts, even with one piece. */
static inline int janas_m_on_cur(const struct janas_llm_model *m)
{
    return m->n_parts == 0 || (m->n_parts == 1 && m->parts[0].seq == m->cur);
}

/*
 * The GPU a product may use, or NULL: the tuner's choice for this pass
 * (gpu_use); with the fast prompt the GPU too where the tuner chose the
 * CPU alone, for the fast prompt's products only (janas_gpu_set_only_fast),
 * which must always run there to give the same results. arena: a product
 * of the experts' arena, kept off the GPU while its copy there is stale.
 */
static inline struct janas_gpu *janas_m_gpu(const struct janas_llm_model *m,
                                            int arena)
{
    /* JANAS_GPU_REPEATABLE=1: the experts' products never on the GPU - the
       memory it can read of the arena changes as the cache fills, and a
       product it could read went to the fast prompt's tiles, one it could
       not to the CPU (gpu.h) */
    if (!m->gpu || m->gpu_off || (arena && m->arena_stale) ||
        (arena && janas_gpu_repeatable()))
        return NULL;
    if (m->gpu_use || (m->tuner.allow_gpu && janas_gpu_fast_prompt() &&
                       !m->prompts_off_gpu && !m->prompt_cpu))
        return m->gpu;
    return NULL;
}

#endif
