/* SPDX-License-Identifier: GPL-3.0-or-later
   Copyright (C) 2026 Maurizio Cammalleri */
/*
 * arch.c - the architectures Janas-LLM runs (see arch.h).
 */
#include "arch.h"

#include <string.h>

static const struct janas_arch archs[] = {
    {.name = "qwen3", .rec = JANAS_REC_NONE},
    /* Llama 3: Qwen3's dense layers without the heads' norms; its RoPE
       factors (rope_freqs, rope_scaling of type llama3) as Gemma 4's */
    {.name = "llama", .rec = JANAS_REC_NONE, .no_qk_norm = 1},
    /* Google's Gemma 3 (270M to 27B) */
    {.name = "gemma3",
     .rec = JANAS_REC_NONE,
     .gelu = 1,
     .sandwich = 1,
     .swa = 1,
     .swa_same = 1,
     .swa_rot = 1,
     .swa_period = 6,
     .kv16 = 1, /* as Gemma 4's */
     .rope_lin = 1,
     .npu_products = 1},
    /* Microsoft's Phi-3 and Phi-4 (Phi-4-mini) */
    /* (its keys and values at sixteen bits: 24 query heads on 8, and the
       rotation's magnitude sharpens the scores; against llama.cpp the mean
       logit difference is 0.14 at eight bits, 0.11 at sixteen) */
    {.name = "phi3",
     .rec = JANAS_REC_NONE,
     .no_qk_norm = 1,
     .kv16 = 1,
     .phi = 1},
    /* Liquid AI's LFM3 */
    {.name = "lfm3",
     .rec = JANAS_REC_SCONV,
     .swa = 1,
     .swa_same = 1,
     .swa_rot = 1,
     .gate_own = 1,
     .head_gate = 1,
     .post_norms = 1},
    /* OpenAI's gpt-oss (gpt-oss-20b, gpt-oss-120b) */
    {.name = "gpt-oss",
     .rec = JANAS_REC_NONE,
     .post_attn_norm = 1,
     .no_qk_norm = 1,
     .qkv_bias = 1,
     .swa = 1,
     .swa_same = 1,
     .swa_rot = 1,
     .yarn = 2,
     .sinks = 1,
     .kv16 = 1,
     .ff_narrow = 1,
     .npu_pair = 1,
     .swa_period = 2,
     .oai = 1},
    /* RecursiveSI's Flint */
    {.name = "flint",
     .rec = JANAS_REC_NONE,
     .swa = 1,
     .swa_same = 1,
     .cpm = 1,
     .npu_pair = 1,
     .sinks = 1},
    /* DeepSeek-V2's layers, as Z.ai's GLM-4.7-Flash has them: the attention
       from a latent in every layer (model_mla.c, with no gate a head), the
       rotation on adjacent pairs, MiniCPM5's feed-forwards */
    {.name = "deepseek2",
     .rec = JANAS_REC_NONE,
     .no_qk_norm = 1,
     .rope_adj = 1,
     .cpm = 1,
     .npu_pair = 1,
     .mla = 1},
    /* Ant Group's Ling 3.0 */
    {.name = "bailingmoe3",
     .rec = JANAS_REC_KDA,
     .no_qk_norm = 1,
     .rope_adj = 1,
     .cpm = 1,
     .npu_pair = 1,
     .mla = 1},
    /* IBM's Granite 4 */
    {.name = "granite",
     .rec = JANAS_REC_NONE,
     .no_qk_norm = 1,
     .rope_adj = 1,
     .scales_key = 1},
    /* Liquid AI's LFM2 and LFM2.5, the dense ones */
    {.name = "lfm2", .rec = JANAS_REC_SCONV, .out_norm_embd = 1},
    /* ... and their mixture (LFM2.5-24B-A2B): MiniCPM5's routing by
       sigmoids with a bias for the choice, no shared expert, leading dense
       layers; on the NPU the two graphs a layer of the other mixtures */
    {.name = "lfm2moe",
     .rec = JANAS_REC_SCONV,
     .out_norm_embd = 1,
     .cpm = 1,
     .npu_pair = 1},
    /* Tencent's Hunyuan v3 mixtures (Hy-MT2-30B-A3B): Qwen3's attention,
       MiniCPM5's feed-forwards */
    {.name = "hy_v3", .rec = JANAS_REC_NONE, .cpm = 1, .npu_pair = 1},
    /* Tencent's Hunyuan dense models (Hy-MT2, Hy-MT3) */
    {.name = "hunyuan-dense", .rec = JANAS_REC_NONE, .qk_post_rope = 1},
    /* IFM's K2-Horizon, the dense ones */
    {.name = "k2-horizon",
     .rec = JANAS_REC_NONE,
     .no_qk_norm = 1,
     .group_norm = 1,
     .mixture = "k2-horizon/mixture"},
    /* ... and its mixture, MoVA: this row for a file with experts */
    {.name = "k2-horizon/mixture",
     .rec = JANAS_REC_NONE,
     .no_qk_norm = 1,
     .group_norm = 1,
     .gate_own = 1,
     .gate_soft = 1,
     .npu_pair = 1,
     .cpm = 1,
     .mova = 1},
    /* XHToken's Spark-X 2.5 and 2.6 */
    {.name = "spark2_5",
     .rec = JANAS_REC_NONE,
     .no_qk_norm = 1,
     .gelu = 2,
     .swa = 1,
     .swa_same = 1,
     .swa_rot = 1,
     .gate_own = 1,
     .head_gate = 1},
    /* JetBrains' Mellum 2: Qwen3's mixture (softmax routing, no shared
       expert) with Aion's windows and YaRN, its MTP block in the file */
    {.name = "mellum",
     .rec = JANAS_REC_NONE,
     .swa = 1,
     .swa_same = 1,
     .swa_rot = 1,
     .yarn = 1,
     .ff_narrow = 1,
     .npu_pair = 1,
     .nextn_in_file = 1},
    /* Microsoft's Aion 1.0 */
    {.name = "aion",
     .rec = JANAS_REC_NONE,
     .swa = 1,
     .swa_same = 1,
     .swa_rot = 1,
     .yarn = 1},
    /* OpenBMB's MiniCPM5-15B-A2.5B. Its keys and values at sixteen bits:
       two key heads for 32 of queries, and at eight bits it agrees with
       llama.cpp at 289 of 300 most likely tokens (mean difference 0.31,
       largest 11.2), at sixteen at 296 (0.24, 6.6) */
    {.name = "minicpm5_moe",
     .rec = JANAS_REC_NONE,
     .no_qk_norm = 1,
     .gate_own = 1,
     .kv16 = 1,
     .npu_pair = 1,
     .cpm = 1},
    /* Nanbeige 4: Llama's layers, looped */
    {.name = "nanbeige",
     .rec = JANAS_REC_NONE,
     .no_qk_norm = 1,
     .rope_adj = 1,
     .loops = 1},
    /* Qwen2 and Qwen2.5 (and what is distilled into them): Llama's layers,
       a bias on q, k and v */
    /* its keys and values at sixteen bits: at eight Qwen2.5-1.5B agrees
       with llama.cpp at 180 of 200 most likely tokens (mean difference
       0.40, largest 15.5), at sixteen at 188 (0.14, 1.5) */
    {.name = "qwen2",
     .rec = JANAS_REC_NONE,
     .no_qk_norm = 1,
     .qkv_bias = 1,
     .kv16 = 1},
    {.name = "qwen3moe", .rec = JANAS_REC_NONE},
    {.name = "qwen3next",
     .rec = JANAS_REC_NEXT,
     .attn_gate = 1,
     .shared_expert = 1,
     .post_attn_norm = 1},
    {.name = "qwen35moe",
     .rec = JANAS_REC_Q35,
     .attn_gate = 1,
     .shared_expert = 1,
     .post_attn_norm = 1,
     .vmap_mod = 1,
     .nextn_in_file = 1},
    /* Qwen3.5, 3.6 and 3.8 dense: qwen35moe with a dense feed-forward */
    {.name = "qwen35",
     .rec = JANAS_REC_Q35,
     .attn_gate = 1,
     .post_attn_norm = 1,
     .vmap_mod = 1,
     .nextn_in_file = 1},
    /* Qwen3.8-Flash-Next: qwen35moe's layers inside hyper-connections */
    {.name = "qwen4exp",
     .rec = JANAS_REC_Q35,
     .attn_gate = 1,
     .shared_expert = 1,
     .vmap_mod = 1,
     .hc = 1},
    /* NVIDIA's Nemotron-H with LatentMoE (Nemotron 3.5 Bolt) */
    {.name = "nemotron_h_moe",
     .rec = JANAS_REC_MAMBA2,
     .no_qk_norm = 1,
     .nh = 1},
    /* Mistral's NemoChonk-Nano: Nemotron-H's frame with three streams */
    {.name = "nemochonk",
     .rec = JANAS_REC_GDP,
     .no_qk_norm = 1,
     .nh = 1,
     .nc = 1},
    /* NVIDIA's Dory 2.0: Nemotron-H's frame, a block of its layers looped */
    {.name = "dory2",
     .rec = JANAS_REC_GDP,
     .no_qk_norm = 1,
     .nh = 1,
     .dory = 1},
    /* DeepSeek-V4-Flash */
    {.name = "deepseek4", .rec = JANAS_REC_NONE, .ds4 = 1},
    /* Thinking Machines' Inkling-2-Mini */
    {.name = "inkling2_loop", .rec = JANAS_REC_NONE, .ink = 1},
    /* Zyphra's ZAYA1 and ZAYA1.5: keys of length sqrt(head) times a
       temperature, not scaled down: at sixteen bits, as its own engine's
       BF16 cache */
    {.name = "zaya1",
     .rec = JANAS_REC_NONE,
     .zaya = 1,
     .kv16 = 1,
     .think_chat = 1},
    /* its scores are not scaled down, and an eight-bit key moves them: at
       eight bits llama.cpp agrees with its own f16 cache at 169 of 200 most
       likely tokens */
    {.name = "gemma4",
     .rec = JANAS_REC_NONE,
     .gelu = 1,
     .sandwich = 1,
     .swa = 1,
     .kv16 = 1},
    /* Meta's Muse-Glimmer 1.5: dense, SiLU */
    {.name = "muse-glimmer",
     .rec = JANAS_REC_NONE,
     .sandwich = 1,
     .swa = 1,
     .gate_own = 1,
     .swa_same = 1,
     .rope_adj = 1,
     .embd_norm = 1},
};

/*
 * The whole name, not its beginning: compared over the length given, a
 * file's "gemma" (Gemma 1) was gemma4, "qwen" qwen3 and "deepseek"
 * deepseek4, and Brebus said of such a file that it was likely to run (28
 * Dec 2026; the loader, which gives the header's whole field, was right).
 */
const struct janas_arch *janas_arch_find(const char *name, unsigned len)
{
    size_t n = strnlen(name, len);
    for (size_t i = 0; i < sizeof(archs) / sizeof(archs[0]); i++)
        if (strlen(archs[i].name) == n && memcmp(name, archs[i].name, n) == 0)
            return &archs[i];
    return NULL;
}
