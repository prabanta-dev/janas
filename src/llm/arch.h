/* SPDX-License-Identifier: GPL-3.0-or-later
   Copyright (C) 2026 Maurizio Cammalleri */
/*
 * arch.h - what sets one model architecture apart from another, as data.
 *
 * The forward pass is written once; each architecture says which of its
 * parts it has. A new family is a row of the table in arch.c, plus the code
 * of whatever it has that no other family had.
 */
#ifndef JANAS_LLM_ARCH_H
#define JANAS_LLM_ARCH_H

/* The recurrent layers, if any: Gated DeltaNet in two layouts. */
enum janas_rec {
    JANAS_REC_NONE,   /* attention in every layer */
    JANAS_REC_NEXT,   /* qwen3next: q|k|v|z and b|a from two fused matrices */
    JANAS_REC_Q35,    /* qwen35: q|k|v, z, alpha, beta from four */
    JANAS_REC_MAMBA2, /* nemotron_h_moe: Mamba-2 (model_mamba.c) */
    JANAS_REC_GDP,    /* nemochonk: gated delta product (model_gdp.c) */
    JANAS_REC_SCONV,  /* lfm3: a short causal convolution (model_sconv.c) */
    JANAS_REC_KDA     /* bailingmoe3: q, k and v from three matrices, each
                         through its convolution, a decay a key dimension */
};

struct janas_arch {
    const char *name;   /* general.architecture */
    enum janas_rec rec; /* DeltaNet layers, full_attention_interval apart */
    int attn_gate;      /* the query projection carries an output gate */
    int shared_expert;  /* a shared expert with a sigmoid gate, per layer */
    int post_attn_norm; /* the FFN norm is post_attention_norm, not ffn_norm */
    int vmap_mod;       /* value head h shares key head h % n_kh, else h / rf */
    int nextn_in_file;  /* the file's last layers are the MTP block */
    /* Gemma 4 */
    int gelu;     /* the feed-forward's activation is GELU, not SiLU: 1 its
                     tanh form (Gemma 4), 2 its exact one (Spark-X) */
    int sandwich; /* attention and FFN outputs normalized before the
                     residual (post_attention_norm, post_ffw_norm), the
                     embedding scaled by sqrt(d_model), each layer's output
                     by layer_output_scale if the file has it */
    int swa;      /* sliding-window layers beside full ones, each kind with
                     its head size, KV heads and RoPE; V normalized without
                     weights, V = K where attn_v is missing, scores not
                     scaled (the q and k norms do it) */
    int kv16;     /* keys and values kept at sixteen bits, not eight */
    /* Llama 3: no norm on the heads of q and k; the file's queries and keys
       in the checkpoint's row order (gguf2jns), rotated by halves */
    int no_qk_norm;
    /* Qwen2 and 2.5: Llama's layers with a bias added to the queries, the
       keys and the values after their products (attn_q.bias and such) */
    int qkv_bias;
    /* Qwen3.8-Flash-Next (qwen4exp, model_hc.c): hyper-connections - the
       residual in several streams, mixed into each sublayer's input by a
       gate of low rank, in place of its norm, and each sublayer's output
       added to every stream with a weight of its own - n-gram embeddings
       at the layers the file names, the DeltaNet's output gated by a
       sigmoid instead of SiLU, and the attention's sparse selection */
    int hc;
    /* Nemotron-H (nemotron_h_moe, model_nh.c): each layer one part, its
       norm and residual of its own - a Mamba-2 mixer, an attention without
       RoPE or a mixture - the mixture's experts in a latent space (down
       from d_model before them, up after), relu^2 without a gate, routed
       by sigmoids with a bias for the choice */
    int nh;
    /* DeepSeek-V4 (deepseek4, model_ds4.c): four streams of the residual
       mixed by Sinkhorn's hyper-connections, attention over one latent a
       position (a window of raw ones and compressed ones, an indexer
       choosing among them), experts chosen by sqrt(softplus) scores or by a
       table of token ids, SwiGLU clamped */
    int ds4;
    /* Inkling-2-Mini (inkling2_loop, model_ink.c): 24 layers run 48 times
       (6-17 three times, messages between the passes), depth mixes of
       block states before every sublayer, attention with no RoPE (a
       position bias of the query's own, sinks, an output gate), short
       convs, experts 4 tanh(g/4) sigmoid(g) 25 tanh(u/25) */
    int ink;
    /* Zyphra's ZAYA1 and ZAYA1.5 (zaya1, model_zaya.c): an attention whose
       queries and keys go through two causal convolutions over the
       positions, a second value head delayed by a token, a router that is
       a small network with a state from layer to layer and a class for
       "no expert", one expert a token, residuals scaled by vectors */
    int zaya;
    /* a chat with the model does better with its reasoning on (ZAYA1.5:
       with it off, a long system message draws an introduction of itself
       in place of the answer). Where nobody says, it is on
       (janas_llm_reasoning_advised); off stays a choice, with a warning */
    int think_chat;
    /* Nanbeige 4 (nanbeige): Llama's layers run num_loops times, one
       after the other with the same weights and keys and values of their
       own each time, the output norm on the residual between two loops
       (unless skip_loop_final_norm); RoPE on adjacent pairs */
    int loops;
    /* OpenBMB's MiniCPM5 mixtures (minicpm5_moe): Llama's attention with an
       output gate from a matrix of its own (gate_own), its first layers
       dense (leading_dense_block_count), the others a mixture routed by
       sigmoids with a bias for the choice (the weights the chosen scores
       normalized to one, times expert_weights_scale) beside a shared
       expert that has no gate */
    int cpm;
    /* NVIDIA's Dory 2.0 (model_dory.c), on Nemotron-H's frame (nh set
       too): input layers, a block run one to four times with a condition a
       loop, output layers; a layer a gated delta product, an attention or
       a feed-forward */
    int dory;
    int nc; /* Mistral's NemoChonk (model_nc.c), on Nemotron-H's frame (nh
               set too): three streams of the residual, a mixer and a
               feed-forward a layer, the recurrent layers model_gdp.c's */
    /* Meta's Muse-Glimmer (muse-glimmer): Gemma 4's sandwich norms and
       sliding windows with parts of its own */
    int gate_own; /* the attention's output gate from a matrix of its own
                     (attn_gate), sigmoid(gate) * output before attn_output */
    int swa_same; /* the sliding layers have the full layers' geometry
                     (heads, KV heads): V has a matrix in every layer and is
                     not normalized, the scores are scaled by 1/sqrt(head);
                     the sliding layers alone are rotated (RoPE), the full
                     ones see no positions */
    int rope_adj; /* RoPE turns the pairs (2i, 2i + 1), not (i, i + n/2) */
    /* Microsoft's Aion (aion): Qwen3's dense layers, most of them seeing a
       window of the last positions (swa, swa_same: one geometry). Every
       layer is rotated (swa_rot): the window layers plainly, the full ones
       with YaRN's frequencies and magnitude (rope.scaling, yarn; yarn 2:
       the window layers with them too, gpt-oss) */
    int swa_rot, yarn;
    /* XHToken's Spark-X 2.5 and 2.6 (spark2_5): Llama's dense layers with
       windows, each kind its own rotation (the full layers turn a part of
       the head), a feed-forward with GELU in its exact form (gelu 2), and
       an output gate of the attention that is one number a head
       (gate_own with head_gate: attn_gate has as many rows as heads). Its
       queries, keys and values come fused, read apart (jns_gguf.c) */
    int head_gate;
    /* IFM's K2-Horizon (k2-horizon): Llama's dense layers whose norms - a
       layer's two and the output's - are taken over equal slices of the
       width, each slice by its own root mean square
       (attention.group_norm_groups of them), then the weights */
    int group_norm;
    /* ... and its mixture (K2-Horizon-MoVA), the row a file of this
       architecture is read by when it has experts (mixture: that row's
       name, never a file's): MiniCPM5's feed-forwards (cpm) behind the
       norms by groups, an output gate that is log2(1 + 2^x) of its product
       (gate_own with gate_soft), and in the layers with experts the
       attention's values routed too (mova; model_mova.c) */
    const char *mixture;
    int gate_soft, mova;
    /* Liquid AI's LFM3 (lfm3): layers of two kinds, as the file's
       head_count_kv says one by one - 0, a short convolution with a state
       (rec JANAS_REC_SCONV, model_sconv.c), else an attention with Qwen3's
       head norms, a gate a head (gate_own, head_gate) and, by the file's
       pattern, a window with its own rotation (swa, swa_same, swa_rot) -
       each followed by a norm of its output, as the feed-forward is
       (post_norms: Gemma 4's sandwich without the rest of Gemma) */
    int post_norms;
    /* Liquid AI's LFM2 and LFM2.5 (lfm2): the short convolutions and
       Qwen3's attention without the rest of LFM3 (no gate, no windows, no
       norms after the parts); the output's norm is named after the
       embeddings, token_embd_norm (out_norm_embd) */
    int out_norm_embd;
    /* IBM's Granite (granite): Llama's layers with scales said in the
       file - the attention's scores times attention.scale in place of
       1 / sqrt(head) (scales_key); its embedding, residual and logit
       scales are 1 in the files there are, and a file with another is
       refused */
    int scales_key;
    /* Ant Group's Ling 3.0 (bailingmoe3): layers of two kinds, as the
       file's head_count_kv says one by one - 0, a Gated DeltaNet whose
       decay is a number a key dimension (rec JANAS_REC_KDA, model_rec.c);
       else an attention whose keys and values come from one latent vector
       a position, of low rank (mla, model_mla.c), with a gate a head - and
       MiniCPM5's feed-forwards (cpm) */
    int mla;
    /* RecursiveSI's Flint (flint): Qwen3's attention with a sink a head in
       its softmax (sinks: attn_sinks, a logit that takes weight and gives
       no value), windows in most layers with the rotation in those alone
       (swa, swa_same: Muse-Glimmer's, which the file's rope pattern must
       say), MiniCPM5's feed-forwards (cpm) with or without a bias for the
       choice */
    int sinks;
    /* Tencent's Hunyuan dense models (hunyuan-dense: Hy-MT2, Hy-MT3):
       Qwen3's layers, but the norms of the queries' and the keys' heads
       come after the rotation, not before */
    int qk_post_rope;
    /* experts whose width is no multiple of 256 (Mellum 2's 896; qwen4exp's
       640 goes by hc): their down matrix in a type of blocks of 32 or 64 */
    int ff_narrow;
    /* a mixture whose layers go on the NPU in two graphs a layer, the
       attention and the experts on the CPU between them (model_npu_cpm.c):
       MiniCPM5's, Mellum 2's */
    int npu_pair;
    /* Google's Gemma 3 (gemma3): Gemma 4's sandwich norms, scaled
       embeddings and GELU on one geometry of heads (swa, swa_same), every
       layer rotated (swa_rot) - the window layers plainly, on a base of
       their own (10,000 where the file says none), the full ones with
       their positions divided by the file's factor (rope.scaling.type
       "linear": rope_lin). Five layers of six see the window, the sixth
       the whole context: the file names no pattern (swa_period 6; 2 is
       gpt-oss's, its even layers) */
    int rope_lin, swa_period;
    /* the NPU takes the products of such a model, not its layers whole:
       its residual does not fit the half precision the NPU computes in.
       Gemma 3's grows to a norm of 77,000 by its last layers (gemma-3-4b),
       where what a layer adds falls below a half float's eleven bits: with
       its 34 layers whole on the NPU the most likely token agreed with
       llama.cpp at 209 of 256 positions in blocks of 64, with the products
       alone at 247, the CPU's count (2 Jan 2027) */
    int npu_products;
    /* Microsoft's Phi-3 and Phi-4 (phi3): Llama's dense layers whose
       rotation turns a part of the head (rope.dimension_count) by factors
       the file gives twice - rope_factors_long once a sequence is past
       the model's original context, rope_factors_short until then - with
       a magnitude on the rotated pairs (rope.scaling.attn_factor);
       the output's matrix is the embeddings'. Its queries, keys and values
       come fused, and so do its feed-forward's gate and up: read apart
       (jns_gguf.c) */
    int phi;
    /* OpenAI's gpt-oss (gpt-oss, model_oai.c): Llama's attention with a
       bias on its four products (qkv_bias, and the output's), a sink a
       head (sinks), a window in the even layers - the file names no
       pattern - with every layer rotated alike, YaRN included (yarn 2);
       a mixture whose router has a bias on its scores, whose experts have
       a bias on each of their three products, and whose activation is
       min(g, 7) sigmoid(1.702 min(g, 7)) (clamp(u, -7, 7) + 1) */
    int oai;
    int embd_norm; /* the embedding normalized without weights, not scaled;
                      the sandwich's output norms at epsilon 1e-8; the
                      logits times logit_scale before their soft cap */
};

/* The architecture called name - its first len bytes, or up to its end if
   that comes sooner - or NULL if Janas does not know it. */
const struct janas_arch *janas_arch_find(const char *name, unsigned len);

#endif
