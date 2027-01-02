/* SPDX-License-Identifier: GPL-3.0-or-later
   Copyright (C) 2026 Maurizio Cammalleri */
/*
 * gpu_token.h - a whole token on the GPU, with one submission: every layer's
 * norms, products, RoPE, KV cache and attention, the feed-forward and the
 * output head recorded in one command buffer, the logits back at the end
 * (private to the library).
 *
 * For now the dense attention models (qwen3's shape: q and k norms, NeoX
 * RoPE, an eight-bit KV cache, SiLU feed-forward), and qwen3.5's (Gated
 * DeltaNet layers between them, the query with an output gate) for blocks,
 * both with a mixture of experts too (qwen3moe, qwen35moe: a submission a
 * layer, the CPU sorting the router's choice in between),
 * on a GPU that shares the host's memory: the weights, the experts' arena and
 * the KV cache are the CPU's own memory, imported, so the CPU's passes (a
 * prompt in blocks) and the GPU's tokens read and write the same cache. The
 * products are the CPU's bit for bit (their shaders); the norms and the
 * attention sum in the GPU's order.
 */
#ifndef JANAS_LLM_GPU_TOKEN_H
#define JANAS_LLM_GPU_TOKEN_H

#include <stdint.h>

#include "gpu.h"
#include "matvec.h"

/* One of qwen4exp's mixes of the streams, as the CPU computes it
   (model_hc.c product): kind 1 bf16 (w) on the inputs at bf16; kind 2 a
   bf16 matrix rewritten as Q8_0 at load (JANAS_HC_MIX=q8, w), on the
   inputs at bf16 too; kind 0 quantized in the file (Q8_0, Q4_K...: q, a
   product task) on the inputs in Q8_K. */
struct janas_gpu_tok_mix {
    const void *w;
    int kind;
    struct janas_matvec_task q;
};

/* ZAYA's own of a layer (model_zaya.c), all f32 in regions the GPU holds:
   the convolution by channel (two taps a channel, n_qk of them) and its
   bias, the one by head (hd x hd a head, the heads of the tap before then
   this one's) and its bias, the key heads' temperatures; the attention's
   and the mixture's residuals, each three vectors of dm (the output's
   scale, the residual's, a bias); the router: its input product (rw x dm)
   and bias, the vector on the state of the layer before (NULL in the
   first), its norm, its two layers (rw x rw) and their biases, its scores
   ((n_expert + 1) x rw) and their biases; the layer's ring of kept
   positions (zaya_cap slots of zaya_entry floats, the sequence's: the
   CPU's passes read and write it too). */
struct janas_gpu_tok_zaya {
    const float *dw, *dw_b, *grp, *grp_b, *temp;
    const float *a_res[3], *f_res[3];
    const float *r_in, *r_in_b, *r_eda, *r_norm;
    const float *fc1, *fc1_b, *fc2, *fc2_b, *r_out, *r_bias;
    float *log;
};

/* One layer: host pointers, all in regions the GPU holds. The products'
   tasks give type, weights (and planes), rows and cols; their x, y and
   n_vec are the GPU's own. */
struct janas_gpu_tok_layer {
    const float *attn_norm, *q_norm, *k_norm, *ffn_norm;
    /* Flint: a sink a query head in the attention's softmax (n_head
       logits; NULL: none) */
    const float *sinks;
    /* Qwen2: added to q (all its heads), k and v after their products;
       NULL elsewhere. Only where the heads have no norms */
    const float *q_bias, *k_bias, *v_bias;
    struct janas_matvec_task wq, wk, wv, wo, gate, up, down;
    /* Muse-Glimmer: the attention's output gates from a matrix of their
       own (n_head hd x dm, on the layer's normalized input; type 0: none) */
    struct janas_matvec_task agate;
    /* LFM3's short convolution (a recurrent layer of a model with sconv):
       the input's product, 3 dm rows (b, c, x), and the output's */
    struct janas_matvec_task sc_in, sc_out;
    /* K2-Horizon's routed values (model_mova.c; vexps NULL: a value matrix
       as everywhere): the router's product on the layer's normalized
       input, the experts - the model's n_vexp matrices of n_kv hd rows one
       after the other, vexp_bytes each, of type vexp_type - and the bias
       of the choice */
    struct janas_matvec_task vgate;
    const void *vexps;
    size_t vexp_bytes;
    int vexp_type;
    const float *vbias;
    /* the attention's geometry, the model's or the layer's kind's (Gemma
       4: sliding-window layers and full ones): head size, KV heads, RoPE
       dimensions, the positions its cache holds (a ring of them where
       ring: position p in row p mod cap), the window a token sees (0: all
       of them); wv's type 0: V is K before its norm (Gemma 4's full
       layers). Gemma 4's sandwich norms of the attention's and the
       feed-forward's outputs (NULL: none) and the layer's output scale */
    uint32_t hd, n_kv, n_rot, cap, window;
    int ring, swa;
    const float *post_attn, *post_ffn;
    float out_scale;
    /* Gemma 4's per-layer embeddings (E2B, E4B; NULL: none): the branch's
       gate (ple_dim x dm) and projection (dm x ple_dim), f32, its norm; the
       layer's keys and values another's (n_kv_layers on: wk's type 0) */
    const float *ple_gate, *ple_proj, *ple_post;
    /* Gemma 4's mixture (26B; pre_norm2 NULL: none): its dense branch (the
       shared expert, weight 1, no gate: sh_gate_w's type 0), normalized by
       post_norm1; the experts' input by pre_norm2, the router's the
       residual without weights times rscale / sqrt(dm), each expert's
       output scale, the experts' sum normalized by post_norm2 */
    struct janas_matvec_task dn_gate, dn_up, dn_down;
    const float *pre_norm2, *post_norm1, *post_norm2, *rscale, *exp_scale;
    int8_t *kc, *vc; /* the layer's KV cache: n_kv x cap x hd bytes */
    float *ks, *vs;  /* its scales: n_kv x cap */
    /* a Gated DeltaNet layer (qwen3.5) in place of the attention: q|k|v and
       z products, beta then alpha (2 nv x dm, f32), the convolution
       (d_conv x conv_ch, transposed), dt and A (nv), the heads' norm (ds),
       the output product; its state slot (an attention layer's: its KV
       slot, its row of att_in) */
    int rec;
    struct janas_matvec_task ssm_qkv, ssm_z, ssm_out;
    /* Ling 3.0's recurrent layers (the model's kda): q, k and v each a
       product of d_inner rows, and the decays' (ssm_z the output gates');
       dt then d_inner numbers, ssm_alpha NULL */
    struct janas_matvec_task kda_q, kda_k, kda_v, kda_f;
    /* Ling 3.0's attention from a latent (the model's mla; model_mla.c):
       the query's half and its norm, the queries', the latent's with the
       key's positional part and the latent's norm, the values', and
       attn_k_b transposed as floats (n_head x (hd - n_rot) rows of
       mla_rank; NULL: a plain attention). wq, wk and wv are then the
       queries', the latent's and the values' too; agate the gate a head;
       wo reads n_head x mla_vd numbers */
    struct janas_matvec_task mla_qa, mla_qb, mla_kva, mla_vb;
    const float *mla_qn, *mla_kn, *mla_kbt;
    const float *ssm_beta, *ssm_alpha, *conv_w, *dt, *ssm_a, *ssm_norm;
    uint32_t slot;
    /* a mixture's layer (the model's n_expert > 1): the router (n_expert x
       dm, f16) and the shared expert's gate (dm floats, or NULL); gate, up
       and down the experts' types and shapes, with no weights - those come
       from the model's slots (janas_gpu_tok_model fetch): off, each
       matrix's bytes into a slot, poff the down matrix's two bare planes'
       (Q6_K_P: 0, a plane the cache does not hold); sh_gate_w, sh_up, sh_down
       the shared expert (type 0: none) */
    const uint16_t *router16;
    const float *sh_gate;
    /* MiniCPM5: the bias of a mixture's choice (n_expert floats; its
       routing by sigmoids, the model's route_scale on the weights), and a
       leading layer that is dense in a model of mixtures (dense: no
       router, no experts; its feed-forward in dn_gate, dn_up, dn_down) */
    const float *exp_bias;
    /* gpt-oss: the biases of the attention's output (d_model), of the
       router's scores (n_expert) and of each expert's gate, up (the
       model's oai_ff each) and down (d_model), expert after expert */
    const float *o_bias, *route_b, *eb_gate, *eb_up, *eb_down;
    int dense;
    size_t off[3], poff[2];
    struct janas_matvec_task sh_gate_w, sh_up, sh_down;
    /* qwen4exp (the model's hc): its mixes of the streams in place of the
       norms, [0] before the token mixer and [1] before the feed-forward:
       each stream's norm (hc x dm), down (rank x hc dm), up (hc dm x rank)
       and inject (hc x hc dm), each of its own kind; on its n-gram layer the
       key product (hc dm x dm), the value (dm x dm: bf16 in ng_value, or
       quantized in ng_value_q, its rows 0 where it is bf16), the key's, query's
       and conv's norms (hc dm each) and the conv's taps (hc dm x kernel,
       channel-major) */
    const float *hc_norm[2];
    struct janas_gpu_tok_mix hc_down[2], hc_up[2], hc_inject[2];
    struct janas_matvec_task ng_key;
    const uint16_t *ng_value;
    struct janas_matvec_task ng_value_q;
    const float *ng_nk, *ng_nq, *ng_nc, *ng_conv;
    /* qwen4exp's indexer on an attention layer (the model's ix_heads; or
       NULL): its query and key products (ix_heads ix_dim x dm and ix_dim x
       dm, bf16), their norms (ix_dim), the raw keys of every position
       (cap x ix_dim, half precision) and the pooled keys of every block
       (cap / ix_ratio x ix_dim), the model's: the CPU reads and writes
       them too */
    const uint16_t *ix_q, *ix_k;
    const float *ix_qn, *ix_kn;
    uint16_t *ix_raw;
    float *ix_pool;
    /* ZAYA's (the model's zaya_rw; NULL elsewhere): then no router16 */
    const struct janas_gpu_tok_zaya *zaya;
    /* NVIDIA's Dory 2.0 (the model's dory; gpu_token_dory.c): the layer's
       one part - 0 a gated delta product, 1 an attention, 2 a feed-forward
       - and its BF16 matrices where the file has them, in the part's order
       (q, k, v, the output's gate, the betas', the alphas', the output's;
       q, k, v, the output's; up, down); the loop's condition as the layer
       uses it (1 + gamma, shift, 1 + gate: dm each, then the adapter's gate
       of dy_rank; NULL: an input layer) and its adapter's two matrices.
       conv_w, dt, ssm_a and ssm_norm as a recurrent layer's, dt and ssm_a
       a number a value head */
    int dy_kind;
    const uint16_t *dy_w[7];
    const float *dy_vec;
    const uint16_t *dy_down, *dy_up;
};

struct janas_gpu_tok_model {
    /* n_kv, hd and n_rot the largest of any layer's, cap the full
       layers' */
    uint32_t n_layer, dm, n_head, n_kv, hd, n_rot, ff, n_vocab, cap;
    /* the slices a layer's norm and the output's are taken over
       (K2-Horizon's groups); 0 or 1: the whole width */
    uint32_t norm_groups;
    /* its value experts a layer and those a token takes (0: none); its
       attention's output gate is log2(1 + 2^x) of its product */
    uint32_t n_vexp, k_vexp;
    int gate_soft;
    /* Hunyuan: the heads' norms after the rotation */
    int qk_post_rope;
    /* LFM3: the recurrent layers are short convolutions (model_sconv.c;
       gpu_token_sconv.c), their products in the layers' sc_in and sc_out */
    int sconv;
    /* Ling 3.0: the recurrent layers' decay a number a key dimension
       (model_rec.c JANAS_REC_KDA), its bound in logs; conv_ch is then four
       times d_inner - q, k, v and the decays */
    int kda;
    float kda_lb;
    /* ... and its attention's sizes: the latent's rank, the query's, the
       values' width a head (0: no such attention) */
    uint32_t mla_rank, mla_qrank, mla_vd;
    float eps, attn_scale;
    /* Gemma 4: GELU in place of SiLU, V normalized without weights; kt
       and vt the formats of the cache's key and value rows (kv_format.h:
       eight bits, or sixteen with q left in float for them - Gemma 4's -
       or the others of the user's choice); the
       sliding-window layers' RoPE dimensions and their tables (n_rot_swa
       / 2 cos and sin a token, set before each run), the most tokens a
       block the rings leave room for (0: no ring) */
    int gelu, kt, vt, vnorm;
    /* Muse-Glimmer: RoPE on the pairs (2i, 2i + 1), not (i, i + n_rot / 2);
       the epsilon of the sandwich's output norms (eps elsewhere) */
    int rope_adj;
    /* a looped model (Nanbeige): the layers of one loop, and whether the
       output norm goes on the residual between two loops; 0: no loops */
    uint32_t loop_layers;
    int loop_norm;
    /* NVIDIA's Dory 2.0 (gpu_token_dory.c; 0: not): its input layers, its
       block's layers and the loops run (n_layer the layers as they are
       run), the adapters' rank, the feed-forwards' width; the delta
       product's value heads a key head (nkh key heads of ds = 64, nv betas
       a token, three a value head) and where the keys and the query begin
       among the convolution's channels (the values first); a loop's
       vectors (entry scale, entry shift, mix, exit gate: 4 dm a loop),
       the state's alphas, the entry's norm, the update's bias and its
       BF16 matrix (dm x dm) */
    int dory, dy_mix;
    uint32_t dy_in, dy_rec, dy_loops, dy_rank, dy_sf, dy_vpg, dy_ko, dy_qo;
    const float *dy_loopv, *dy_alpha, *dy_entry_norm, *dy_update_b;
    const uint16_t *dy_update;
    float route_scale; /* MiniCPM5's weights' scale (layers' exp_bias) */
    /* gpt-oss (model_oai.c): its biases in the layers, its experts' own
       width (their matrices may be wider, with rows of zeros) */
    int oai;
    uint32_t oai_ff;
    /* Ling 3.0: the experts in route_groups groups, a token's from
       route_groups_used of them (0: no groups; at most 64) */
    uint32_t route_groups, route_groups_used;
    float post_eps;
    uint32_t n_rot_swa, ring_room;
    const float *cs_swa, *sn_swa;
    /* Gemma 4's per-layer embeddings: ple_dim numbers a layer and token
       (0: none), the block's from the CPU (janas_m_ple_inputs, n_layer
       ple_dim a token), set before each run */
    uint32_t ple_dim;
    const float *ple_in;
    const struct janas_gpu_tok_layer *layers;
    const float *out_norm;
    struct janas_matvec_task output;
    /* for blocks of more than one token, where layers and output hold the
       GPU's single-vector copies (JANAS_GPU_REPACK): the weights as they
       are; NULL: layers and output */
    const struct janas_gpu_tok_layer *blayers;
    struct janas_matvec_task boutput;
    /* qwen3.5: wq's rows head by head, each head's q then its output gate;
       the recurrent layers' shapes and their states, two halves each (the
       model's double buffer): n_rec x nv x ds x ds sixteen-bit numbers and
       n_rec x (d_conv - 1) x conv_ch floats */
    int gated_q;
    /* weights in a rotated basis (prism.hadamard, hadamard.h): hd_block 0
       if not; else the activations of every product but the experts'
       turned before they are quantized (hd_rot.comp): blocks of hd_block,
       times hd_scale, the signs of width hd_w[i] at hd_sg[i] (+1 or -1
       floats where the GPU reads them; NULL: none), a Gated DeltaNet's
       output regrouped (hd_phd values a head, hd_pnk key groups, hd_prep
       heads a group; hd_prep < 2: as it is) */
    uint32_t hd_block, hd_w[4], hd_phd, hd_pnk, hd_prep;
    float hd_scale;
    const float *hd_sg[4];
    uint32_t n_rec, ds, nv, nkh, d_conv, conv_ch, d_inner;
    int vmap_mod;
    uint16_t *ssm_state;
    float *conv_state;
    /* their log (the model's, model_impl.h): per recurrent layer log_rows
       rows of conv_ch floats (the convolution's inputs) and of nv floats
       (betas, decays), what a call replays of the last one when that one's
       last tokens were taken back (rejected drafts); NULL: blocks short
       enough to be logged stay on the CPU */
    float *log_mixed, *log_beta, *log_decay;
    uint32_t log_rows;
    /* a mixture (n_expert > 1, 0 for a dense model): k experts a token, of
       eff rows each; ff above is the shared expert's (eff without one).
       Its layers run one at a time, the CPU between two of them: the
       router's choice read, its experts' slots asked of fetch (0, or -1:
       the block goes to the CPU), the pairs given to routed (or NULL) */
    uint32_t n_expert, k, eff;
    int (*fetch)(void *ctx, uint32_t layer, const uint32_t *ids, size_t n,
                 const uint8_t **slots);
    void (*routed)(void *ctx, uint32_t layer, uint32_t n, uint32_t k,
                   const uint32_t *ids);
    /* the experts just copied into the card's tier, which the cache may
       give up first (or NULL): the card's memory added to the machine's */
    void (*demote)(void *ctx, uint32_t layer, const uint32_t *ids, size_t n);
    /* reads the experts of the layer in ids (NULL: every one) that are not
       in the cache, while the caller goes on (or NULL): a block of many
       tokens chooses nearly all of them, so none is read for nothing - but
       those the card's tier holds are not asked (gpu_token_moe.c) */
    void (*prefetch)(void *ctx, uint32_t layer, const uint32_t *ids,
                     uint32_t n);
    /* a single token's next layer read ahead (or NULL), as the CPU's path
       does (model_ffn.c janas_m_prefetch): rank_ahead puts in ids the k
       experts layer + 1's router likes best from layer's normalized input
       xn (0, or -1 for none); read_ahead starts the reads of n of them
       (those the card's tier does not hold) while the caller goes on */
    int (*rank_ahead)(void *ctx, uint32_t layer, const float *xn, uint32_t k,
                      uint32_t *ids);
    void (*read_ahead)(void *ctx, uint32_t layer, const uint32_t *ids,
                       uint32_t n);
    uint32_t ahead_k;
    /* whether routed must see each layer's choice (or NULL): then a layer
       at a time even when the card holds every expert */
    int (*watched)(void *ctx);
    /* a card whose memory does not hold all the experts (tier_bytes > 0):
       a tier of slots of slot_bytes in its memory keeps those used most,
       read into it from the slots fetch gives; the others computed by
       cpu_rows, layer's experts ids[0..nd) of slots[], their rows
       [ra[i], rb[i]) of out (dm floats each, before their weights), row r
       a pair of token tok[r], from xn (n tokens of dm floats, the
       feed-forward's normalized input): 0, or -1 (the block goes to the
       CPU) */
    size_t tier_bytes, slot_bytes;
    int (*cpu_rows)(void *ctx, uint32_t layer, uint32_t n, const float *xn,
                    uint32_t nd, const uint32_t *ids,
                    const uint8_t *const *slots, const uint32_t *ra,
                    const uint32_t *rb, const uint32_t *tok, float *out);
    void *ctx;
    /* qwen4exp: hc streams of the residual (0: one, the others), the
       mixes' rank, the output's mix (no inject); ng_layer the n-gram
       layer (n_layer: none), its conv's kernel and dilation, its ring of
       inputs (ng_cap positions of hc dm floats, the model's: the CPU's
       passes read and write it too) and the block's embeddings, which the
       caller writes before each run (n x dm); att_in each attention
       layer's input as the GPU made it (n_attn x the block's n x dm), for
       the CPU's indexer keys (model_qsa.c) after the run, or NULL. The
       feed-forwards' widths (eff, ff) may end inside a group of 256: then
       their buffers are padded to whole groups of zeros. */
    uint32_t hc, hc_rank;
    /* some mix quantized in the file: its inputs in Q8_K, hc dm wide */
    int hc_qin;
    const float *hco_norm;
    struct janas_gpu_tok_mix hco_down, hco_up;
    uint32_t ng_layer, ng_kernel, ng_len, ng_cap;
    float *ng_hist;
    const float *ng_emb;
    float *att_in;
    /* qwen4exp's sparse attention (0 heads: none): the indexer's heads,
       their width, the positions a token keeps past the dense ones and the
       blocks' length; ix_rope the cos and sin (n_rot floats a row) of the
       block's n tokens' positions, then of the first position of each
       block from pos / ix_ratio on (n / ix_ratio + 2 rows), which the
       caller writes before each run as model_qsa.c turns them; it needs
       att_in */
    uint32_t ix_heads, ix_dim, ix_top, ix_ratio;
    const float *ix_rope;
    /* ZAYA (zaya_rw 0: not): its router's width, the floats a position
       keeps in a layer's ring (the queries and keys, then a value head)
       and the ring's slots. A run's src is then the slot of its first
       token (model_zaya.c janas_m_zaya_slot), token j in slot (src + j)
       mod zaya_cap; one expert a token, or none */
    uint32_t zaya_rw, zaya_entry, zaya_cap;
};

struct janas_gpu_tok;

/* The most tokens a run takes (janas_gpu_tok_max_block's), and the rows a
   layer has in att_in. */
#define JANAS_GPU_TOK_BLOCK 256

/* The most tokens of the last call a block replays before its own (see
   janas_gpu_tok_run): a chain of drafts is shorter. */
#define JANAS_GPU_TOK_MAX_REPLAY 16

/* Buffers and shaders for a model of that shape; NULL (the GPU cannot, or
   out of memory) with the reason in err. */
struct janas_gpu_tok *janas_gpu_tok_create(struct janas_gpu *g,
                                           const struct janas_gpu_tok_model *md,
                                           char *err, size_t err_len);
void janas_gpu_tok_destroy(struct janas_gpu *g, struct janas_gpu_tok *t);
/* What the whole token did on the card, for a report, into buf (len
   bytes, one line a fact, each ending in a newline): the tier of experts
   and how the experts asked for were found; with JANAS_GPU_TOKEN_PROFILE
   the time a pass took and its phases. Empty when there is nothing to
   say. */
void janas_gpu_tok_report(const struct janas_gpu_tok *t, char *buf, size_t len);

/* The tier's counts, for a monitor: the experts the card's passes found
   there, read into it and left to the CPU, its slots and their size; all
   0 without t. */
void janas_gpu_tok_counts(const struct janas_gpu_tok *t, uint64_t out[5]);

/* The most tokens janas_gpu_tok_run takes at once (0 without t). */
uint32_t janas_gpu_tok_max_block(const struct janas_gpu_tok *t);
/* ... starting at position pos: fewer as the context grows (the
   attention's runs take room). */
uint32_t janas_gpu_tok_block_at(const struct janas_gpu_tok *t,
                                const struct janas_gpu_tok_model *md,
                                uint32_t pos);

/*
 * A block of n tokens (1 .. janas_gpu_tok_max_block) whose embeddings are x
 * (n x dm floats), token j at position pos + j (its keys and values go to
 * row pos + j of the cache; positions 0 .. pos + j attended), cs and sn
 * their RoPE tables (n x n_rot / 2 each): the logits (n_vocab each) of
 * the last token (all 0), of every token (1) or of none (2) into logits;
 * with hidden, the final hidden states (n x dm: the last norm's output, an
 * MTP block's input) there. The recurrent layers read their state from
 * half src and write it to half dst (the same for a block's later pieces);
 * first they replay the first replay tokens (at most
 * JANAS_GPU_TOK_MAX_REPLAY) of the log on half src in place, as the CPU
 * does when a call starts before the end of the last one (src is then the
 * base); with log_row other than UINT32_MAX they log the block's tokens
 * from that row of the log on.
 * 0; -1 with nothing changed but the cache rows pos .. pos + n - 1 (the
 * caller runs the block on the CPU then); -2 the GPU failed after it had
 * started, with the state no longer what it was.
 */
int janas_gpu_tok_run(struct janas_gpu *g, struct janas_gpu_tok *t,
                      const struct janas_gpu_tok_model *md, const float *x,
                      const float *cs, const float *sn, uint32_t pos,
                      uint32_t n, int all, float *logits, float *hidden,
                      uint32_t src, uint32_t dst, uint32_t replay,
                      uint32_t log_row);

/* The most blocks of a group (janas_gpu_tok_group) */
#define JANAS_GT_GROUP_MAX 256

/*
 * A prompt layer by layer on the card (issue #93): nbk blocks (2 ..
 * JANAS_GT_GROUP_MAX) of len[b] tokens from position pos[b], one after the
 * other, a mixture's segments each over all the blocks before the next,
 * so that a layer's experts go to the card once for them all rather than
 * once a block - what a block carries between its segments kept on the
 * card meanwhile. prep(b) gives block b's embeddings and RoPE tables (as
 * janas_gpu_tok_run's x, cs, sn) before its first segment; done(b) is
 * called after its last, with its final hidden states where hidden asks
 * for them (len[b] x dm), and the last block's last logits are in logits.
 * The recurrent state as a block's pieces in janas_gpu_tok_run (src, dst,
 * replay before the first); each block as long as janas_gpu_tok_run
 * would take it there (janas_gpu_tok_block_at), its attention in the same
 * runs, so that it gives the same bits. 0; 1 not for this model or group,
 * nothing done; -1 failed, -2 failed after the replay changed the base.
 */
/* The most tokens janas_gpu_tok_group takes as one group from position
   pos, the CPU's blocks of blk tokens: as many as the room the tier leaves
   holds what they carry (janas_gt_stash_make), in JANAS_GT_GROUP_MAX
   pieces at most; 0 where it takes no group (the CPU's loop then). */
uint32_t janas_gpu_tok_group_tokens(const struct janas_gpu_tok *t,
                                    const struct janas_gpu_tok_model *md,
                                    uint32_t pos, uint32_t blk);

int janas_gpu_tok_group(struct janas_gpu *g, struct janas_gpu_tok *t,
                        const struct janas_gpu_tok_model *md, uint32_t nbk,
                        const uint32_t *pos, const uint32_t *len,
                        int (*prep)(void *ctx, uint32_t b, const float **x,
                                    const float **cs, const float **sn),
                        float *logits,
                        int (*done)(void *ctx, uint32_t b, const float *hidden),
                        int hidden, void *ctx, uint32_t src, uint32_t dst,
                        uint32_t replay);

#endif
