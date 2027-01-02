/* SPDX-License-Identifier: GPL-3.0-or-later
   Copyright (C) 2026 Maurizio Cammalleri */
/*
 * catalog.c - the models Janas knows (see catalog.h). Every SHA-256 here
 * is one of MODELS.md; a model added here is added there too, and to
 * janas-try.sh's levels through janas-get. A "fast" profile holds the
 * levers measured on that model, every combination of them, to make it
 * faster by 2% or more each (8 Oct 2026, README "The fast profiles, as
 * measured"; the models larger than the cache on the same text, since each
 * lever changes the text a greedy reply takes and with it the experts read from
 * disk). Not
 * --head 4 on Qwen3.5-0.8B, which then answered "3" to "2+3"; nothing on
 * Gemma 4, whose keys are sixteen-bit, heads not six-bit and experts not
 * in planes. Qwen3.5-0.8B is a test model: asked for actions on 8 Oct
 * 2026 it chose the right tool 7 times out of 15 and made facts up
 * ("Bologna founded in 1177"), where Qwen3.5-2B chose it 14 times.
 */
#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>

#include "common/catalog.h"
#include "common/sysinfo.h"

const struct janas_model_entry janas_catalog[] = {
    {.name = "qwen3-0.6b",
     .what = "Qwen3-0.6B, dense - also the draft of Qwen3-4B imatrix",
     .repo = "unsloth/Qwen3-0.6B-GGUF",
     .parts = {"Qwen3-0.6B-Q4_K_M.gguf"},
     .part_sha =
         {"ac2d97712095a558e31573f62f466a3f9d93990898b0ec79d7c974c1780d524a"},
     .gguf_gb = 0.40,
     .out = "qwen3-0.6b-q4km.jns",
     .jns_repo = "prabanta-dev/Qwen3-0.6B-JNS",
     .jns_gb = 0.40,
     .flat_sha =
         "9174da760919b16b9f3a4ae8738c2d53605412f40bb2c0fe68d60174bf8a4fb5",
     .ram_gb = 2,
     .fast = "--head 4 --attention fast"},
    {.name = "qwen3-4b",
     .what = "Qwen3-4B, dense - the quick start",
     .repo = "Qwen/Qwen3-4B-GGUF",
     .parts = {"Qwen3-4B-Q4_K_M.gguf"},
     .part_sha =
         {"7485fe6f11af29433bc51cab58009521f205840f5b4ae3a32fa7f92e8534fdf5"},
     .gguf_gb = 2.5,
     .out = "qwen3-4b-q4km.jns",
     .jns_repo = "prabanta-dev/Qwen3-4B-JNS",
     .jns_gb = 2.63,
     .flat_sha =
         "e8ed44bdd3c612ce3ec1204a4b9db671115efab4a2ada384c70cf6492d430291",
     .jns_sha =
         "1cbd8ebfdf14aee05777f5278e655382f040cdedc21d282e93806fc8cf279fc5",
     /* its drafts from AngelSlim's EAGLE-3 head (Tencent, Apache 2.0,
        revision fd331e59), converted by hf2jns_eagle3 on 15 December 2026:
        against Qwen3-0.6B drafting, at temperature 0, 1.30-1.41x against
        1.19-1.23x on the CPU in English and code (1.09x against 1.11x in
        Italian), 1.06-1.25x against 0.83-0.87x on the integrated GPU */
     .extra = JANAS_EXTRA_EAGLE3,
     .extra_src = "model.safetensors",
     .extra_repo = "AngelSlim/Qwen3-4B_eagle3",
     .extra_src_sha =
         "58ac5bbfdd71047ebaa5d5535b895c2af37004eb820ca2dda55bd7666658853e",
     .extra_cfg_sha =
         "1fc560b1fe78e79cd31255da282651f7802bb41a8dc42c7c79e7333f036c5195",
     .extra_out = "qwen3-4b-q4km-eagle3.jns",
     .extra_sha =
         "c5133fa8cd115bee2d046bf568bd80153c8ce43ff76e9a97575c33c2e2045f87",
     .ram_gb = 8,
     .fast = "--head 4 --attention fast"},
    /* the same weights types and size from bartowski, quantized with an
       importance matrix: against Qwen's own Q8_0 (400 tokens, most likely
       token agreeing) code 381 against 364, Italian 351 against 329, at the
       same speed (28.1 tokens/s against 27.6, 9 Oct 2026) */
    {.name = "qwen3-4b-imatrix",
     .what = "Qwen3-4B, bartowski's Q4_K_M: same size, nearer the original",
     .repo = "bartowski/Qwen_Qwen3-4B-GGUF",
     .parts = {"Qwen_Qwen3-4B-Q4_K_M.gguf"},
     .part_sha =
         {"fbe1d5edd4ce802ae3ae7c7e4ab7d09789d697fdac1fc7929f8df4ca3c41bae3"},
     .gguf_gb = 2.5,
     .out = "qwen3-4b-bq4km.jns",
     .jns_repo = "prabanta-dev/Qwen3-4B-JNS",
     .jns_gb = 2.50,
     .flat_sha =
         "aa4f0bc6033a206ba5ac51dcdd799299d369019d5614dc08a6baa0bda6123098",
     .jns_sha =
         "134ae0afbbd3e45b3cdbfd36fd205fb98c91df62a129541048e29370a42b835e",
     .ram_gb = 8,
     .draft = "qwen3-0.6b",
     .fast = "--head 4 --attention fast"},
    /* Qwen2.5 (qwen2): against llama.cpp on the same file the most likely
       token at 188 of 200 positions, mean difference 0.144 (30 Dec 2026) */
    {.name = "qwen2.5-1.5b",
     .what = "Qwen2.5-1.5B-Instruct, dense - small and quick",
     .repo = "Qwen/Qwen2.5-1.5B-Instruct-GGUF",
     .parts = {"qwen2.5-1.5b-instruct-q4_k_m.gguf"},
     .part_sha =
         {"6a1a2eb6d15622bf3c96857206351ba97e1af16c30d7a74ee38970e434e9407e"},
     .gguf_gb = 1.12,
     .out = "qwen2.5-1.5b-instruct-q4km.jns",
     .jns_repo = "prabanta-dev/Qwen2.5-1.5B-Instruct-JNS",
     .jns_gb = 1.12,
     .flat_sha =
         "9025ec47402d5569f23fb27d41683b6b9b18d0bcd030ced1d22325ac669805f8",
     .ram_gb = 4},
    /* 896 wide: its rows end inside a group of 256. Against llama.cpp the
       most likely token at 190 of 200 positions, mean difference 0.097 */
    {.name = "qwen2.5-0.5b",
     .what = "Qwen2.5-0.5B-Instruct, dense - the smallest that chats",
     .repo = "Qwen/Qwen2.5-0.5B-Instruct-GGUF",
     .parts = {"qwen2.5-0.5b-instruct-q4_k_m.gguf"},
     .part_sha =
         {"74a4da8c9fdbcd15bd1f6d01d621410d31c6fc00986f5eb687824e7b93d7a9db"},
     .gguf_gb = 0.49,
     .out = "qwen2.5-0.5b-instruct-q4km.jns",
     .jns_repo = "prabanta-dev/Qwen2.5-0.5B-Instruct-JNS",
     .jns_gb = 0.49,
     .flat_sha =
         "52a96a34da1ce69eea1f016362f68495e968ea270943b34d913dce30769a5631",
     .ram_gb = 2},
    /* Zyphra's ZAYA1.5 (zaya1): against llama.cpp over a conversation of
       300 tokens the most likely token at 296, the same perplexity (30 Dec
       2026); read token by token, its decoding by diffusion not yet */
    {.name = "zaya1.5-8b",
     .what = "ZAYA1.5-8B-Diffusion, 16 experts a layer, one a token - small, "
             "for code and tools",
     .repo = "Zyphra/ZAYA1.5-8B-Diffusion-GGUF",
     .parts = {"Zaya1.5-8B-Diffusion-Q4_K_M.gguf"},
     .part_sha =
         {"bc3200b06c84314d1cf08e03df7cd632cadee3c78572664b96a755ec3c87e0e1"},
     .gguf_gb = 5.61,
     .out = "zaya1.5-8b-diffusion-q4km.jns",
     .jns_repo = "prabanta-dev/ZAYA1.5-8B-Diffusion-JNS",
     .jns_gb = 5.62,
     .flat_sha =
         "6ab830961ceb3ef4fe01a0bd822250227795094403b85a2b9d8e7f848735ad51",
     .ram_gb = 8},
    /* JetBrains' Mellum 2.1 (mellum): 64 experts a layer, 8 a token,
       windows of 1,024 positions in three layers of four, its MTP block in
       the file. Against llama.cpp 298 of 300 (31 Dec 2026) */
    {.name = "mellum2.1-12b",
     .what = "Mellum2.1-12B-A2.5B-Thinking, 64 experts a layer, 8 a token - "
             "for code, with its own drafts",
     .repo = "JetBrains/Mellum2.1-12B-A2.5B-Thinking-GGUF",
     .parts = {"mtp/Mellum2.1-12B-A2.5B-Thinking-MTP-Q4_K_M.gguf"},
     .part_sha =
         {"51fe54045179ee755bcca8c18a7acdc2bc861203a67e129f20dcd80ff6fbaa4c"},
     .gguf_gb = 8.33,
     .out = "mellum2.1-12b-a2.5b-thinking-q4km.jns",
     .jns_repo = "prabanta-dev/Mellum2.1-12B-A2.5B-Thinking-JNS",
     .jns_gb = 9.42,
     .flat_sha =
         "a72cb12ec740c6a64864159af66518206884c9b3038d1f2e323220d651644448",
     .ram_gb = 16},
    /* Microsoft's Aion 1.0 (aion): Qwen3's layers, 20 of 28 behind a
       window of 2,048 positions, YaRN on the others. Against llama.cpp 293
       of 300 (31 Dec 2026). Xylolabs' quantization */
    {.name = "aion-1.0-2.3b",
     .what = "Aion-1.0-Instruct-2.3B, dense - small and quick, for "
             "summaries, rewriting and tools",
     .repo = "Xylolabs/Aion-1.0-Instruct-2.3B-GGUF",
     .parts = {"Aion-1.0-Instruct-2.3B-Q4_K_M.gguf"},
     .part_sha =
         {"4bb0c30555404517bd96e5f22ea758adf8e09a4fe02fc69a22b88de563353a97"},
     .gguf_gb = 1.57,
     .out = "aion-1.0-instruct-2.3b-q4km.jns",
     .jns_repo = "prabanta-dev/Aion-1.0-Instruct-2.3B-JNS",
     .jns_gb = 1.57,
     .flat_sha =
         "a078852eb64d15142e8c56ee8b6a66e7e6f5c091bab6342569b992540d4f1836",
     .ram_gb = 4},
    /* Ant Group's Ling 3.0 (bailingmoe3): a Gated DeltaNet with a decay a
       key dimension in 18 of 24 layers, an attention from a latent in the
       others, 128 experts in 8 groups. MIT. Against llama.cpp 297 of 300
       (1 Jan 2027) */
    {.name = "ling-3.0-tiny",
     .what = "Ling 3.0 tiny, 128 experts a layer, 8 a token, recurrent "
             "layers beside attention - reasoning on request, tools; MIT",
     .repo = "inclusionAI/Ling-3.0-tiny-GGUF",
     .parts = {"Ling-3.0-tiny-Q4_K_M.gguf"},
     .part_sha =
         {"246d67d45f5b0c7447ca0ce0bdb8b46b8a47b593c5068635dc16422c051d7be9"},
     .gguf_gb = 4.82,
     .out = "ling-3.0-tiny-q4km.jns",
     .jns_repo = "prabanta-dev/Ling-3.0-tiny-JNS",
     .jns_gb = 4.83,
     .flat_sha =
         "728a020e1f908df085b2239484eb20b9d534109296a6f887d29536c023f5e00c",
     .ram_gb = 8},
    /* IBM's Granite 4.2 (granite): Llama's layers, the attention's scale
       said in the file. Apache 2.0. Against llama.cpp 288 and 295 of 300
       (31 Dec 2026) */
    {.name = "granite-4.2-3b",
     .what = "Granite 4.2 3B, IBM's small dense model - reasoning on "
             "request, tools; Apache 2.0",
     .repo = "ibm-granite/granite-4.2-3b-GGUF",
     .parts = {"granite-4.2-3b-Q4_K_M.gguf"},
     .part_sha =
         {"e0406663965846ae22a403456eb826ccce5f450840491f71952f18a7cb78e7d5"},
     .gguf_gb = 2.24,
     .out = "granite-4.2-3b-q4km.jns",
     .jns_repo = "prabanta-dev/granite-4.2-3b-JNS",
     .jns_gb = 2.24,
     .flat_sha =
         "be3418e92b95b118b8a21957af71793854804dc57d8c6088988f9487a1bad686",
     .ram_gb = 4},
    {.name = "granite-4.2-8b",
     .what = "Granite 4.2 8B, IBM's dense model - reasoning on request, "
             "tools; Apache 2.0",
     .repo = "ibm-granite/granite-4.2-8b-GGUF",
     .parts = {"granite-4.2-8b-Q4_K_M.gguf"},
     .part_sha =
         {"16a9369d0805f80b7377d25d87f937a90c05dc04ad79173a52001e42c9aab311"},
     .gguf_gb = 5.35,
     .out = "granite-4.2-8b-q4km.jns",
     .jns_repo = "prabanta-dev/granite-4.2-8b-JNS",
     .jns_gb = 5.35,
     .flat_sha =
         "789181625c7251a0b8a88cc1072570de633b38708c0028371f83966eb59849d8",
     .ram_gb = 8},
    {.name = "granite-4.2-30b",
     .what = "Granite 4.2 30B, IBM's large dense model - reasoning on "
             "request, tools; Apache 2.0",
     .repo = "ibm-granite/granite-4.2-30b-GGUF",
     .parts = {"granite-4.2-30b-Q4_K_M.gguf"},
     .part_sha =
         {"f299dace85d77ee0e24ca0b6720bd211b1f4cd1f65b9c0a2111e79692e29c9be"},
     .gguf_gb = 17.72,
     .out = "granite-4.2-30b-q4km.jns",
     .jns_repo = "prabanta-dev/granite-4.2-30b-JNS",
     .jns_gb = 17.72,
     .flat_sha =
         "162b38dc746f8a4e35e2b7fb53f3b558f345e9f56836edf7ab4111569486f90d",
     .ram_gb = 32},
    /* Liquid AI's LFM2.5 (lfm2, lfm2moe): LFM3's short convolutions beside
       plain attention; the mixture, 64 experts a layer and 4 a token past
       two dense layers. Under Liquid's LFM Open License v1.0, as LFM3
       below. Against llama.cpp 291 and 288 of 300 (31 Dec 2026) */
    {.name = "lfm2.5-2.6b",
     .what = "LFM2.5-2.6B, dense with short convolutions - small and "
             "quick, always reasons, tools; Liquid's own licence",
     .repo = "LiquidAI/LFM2.5-2.6B-GGUF",
     .parts = {"LFM2.5-2.6B-Q4_K_M.gguf"},
     .part_sha =
         {"02a8b7e17487d326e46d68ce0ba24211e1b80a14c4cd0597fa73c1cd697f52ed"},
     .gguf_gb = 1.67,
     .out = "lfm2.5-2.6b-q4km.jns",
     .jns_repo = "prabanta-dev/LFM2.5-2.6B-JNS",
     .jns_gb = 1.67,
     .flat_sha =
         "d77a623d1da25ead03321476511f75794ce27d039f7201ff50d9634928917f46",
     .ram_gb = 4},
    {.name = "lfm2.5-24b-a2b",
     .what = "LFM2.5-24B-A2B, 64 experts a layer, 4 a token, with short "
             "convolutions - always reasons, tools; Liquid's own licence",
     .repo = "LiquidAI/LFM2.5-24B-A2B-GGUF",
     .parts = {"LFM2.5-24B-A2B-Q4_K_M.gguf"},
     .part_sha =
         {"d3334405b96228eb9908cdebb5c6194908f2da64282bda852afc3a3910c64e7d"},
     .gguf_gb = 14.53,
     .out = "lfm2.5-24b-a2b-q4km.jns",
     .jns_repo = "prabanta-dev/LFM2.5-24B-A2B-JNS",
     .jns_gb = 14.53,
     .flat_sha =
         "a2206380024886ee2ebab58e8eb4ba048e17c723d15e4ae665f427e8d1ba4935",
     .ram_gb = 16},
    /* Liquid AI's LFM3 (lfm3): short convolutions with a state in 13 of
       its 24 layers, attention in the others. Under Liquid's LFM Open
       License v1.0, which lets it be passed on with the licence and a
       notice of the changes; commercial use only under 10 million dollars
       of yearly revenue (MODELS.md). Against llama.cpp 289 of 300 (31 Dec
       2026) */
    {.name = "lfm3-1.7b",
     .what = "LFM3-1.7B, dense with short convolutions - small and quick, "
             "reasoning and tools; Liquid's own licence",
     .repo = "LiquidAI/LFM3-1.7B-GGUF",
     .parts = {"LFM3-1.7B-Q4_K_M.gguf"},
     .part_sha =
         {"3793e1e6e2266919d6e015287221b41100175a98eddaba92e111aed3b05c93c4"},
     .gguf_gb = 1.10,
     .out = "lfm3-1.7b-q4km.jns",
     .jns_repo = "prabanta-dev/LFM3-1.7B-JNS",
     .jns_gb = 1.10,
     .flat_sha =
         "04098085d9ca8c19a0eb7e23e5a43425863f8d1b3cb3ce2cd0db0d39c09d7802",
     .ram_gb = 4},
    /* Tencent's Hunyuan dense models for translation (hunyuan-dense):
       Qwen3's layers, the heads' norms after the rotation. Against
       llama.cpp 298 and 288 of 300, every difference in the text to
       translate, none in the translations (31 Dec 2026) */
    {.name = "hy-mt3-7b",
     .what = "Hy-MT3-7B, dense - translation between languages",
     .repo = "tencent/Hy-MT3-7B-GGUF",
     .parts = {"Hy-MT3-7B-Q4_K_M.gguf"},
     .part_sha =
         {"e08a5098918c6615e1a84fbe714637237bfdc832e17761bdde4bb65878eb17c9"},
     .gguf_gb = 5.15,
     .out = "hy-mt3-7b-q4km.jns",
     .jns_repo = "prabanta-dev/Hy-MT3-7B-JNS",
     .jns_gb = 5.15,
     .flat_sha =
         "b74906284e2b1cfe011c4848a3cf271c8ef48c858f774b6e95735128f5f65a8b",
     .ram_gb = 8},
    /* Tencent's Hunyuan v3 mixture (hy_v3): Qwen3's attention, 128 experts
       a layer and 8 a token past a dense first layer. Against llama.cpp
       293 of 300 (1 Jan 2027) */
    {.name = "hy-mt2-30b-a3b",
     .what = "Hy-MT2-30B-A3B, 128 experts a layer, 8 a token - translation "
             "between languages",
     .repo = "tencent/Hy-MT2-30B-A3B-GGUF",
     .parts = {"Hy-MT2-30B-A3B-Q4_K_M.gguf"},
     .part_sha =
         {"bb44b11bb0f7cd3d1321645b41e911cd3de2e473731227fc6bf37aa18b543f88"},
     .gguf_gb = 18.24,
     .out = "hy-mt2-30b-a3b-q4km.jns",
     .jns_repo = "prabanta-dev/Hy-MT2-30B-A3B-JNS",
     .jns_gb = 18.24,
     .flat_sha =
         "dce86cd77cabc3682bfae638a6ca1334cd4c25ed09e13bd300555e17d776d655",
     .ram_gb = 16},
    /* Google's Gemma 3 (gemma3): Gemma 4's norms and windows on one
       geometry of heads; ggml-org's Q4_K_M files, under the Gemma Terms of
       Use. Against llama.cpp 291 of 300 each (2 Jan 2027). The 4B reads
       pictures with its encoder beside it, gemma-3-4b-q4km.vision.jns of
       the same repository */
    {.name = "gemma-3-4b",
     .what = "Google Gemma-3-4b-it, dense - pictures with its encoder "
             "beside it",
     .repo = "ggml-org/gemma-3-4b-it-GGUF",
     .parts = {"gemma-3-4b-it-Q4_K_M.gguf"},
     .part_sha =
         {"882e8d2db44dc554fb0ea5077cb7e4bc49e7342a1f0da57901c0802ea21a0863"},
     .gguf_gb = 2.49,
     .out = "gemma-3-4b-q4km.jns",
     .jns_repo = "prabanta-dev/gemma-3-4b-it-JNS",
     .jns_gb = 2.49,
     .flat_sha =
         "59b8c2e8de7a561c05fd92923dfd00fedb58072b594c90d350132080a6e52c10",
     .ram_gb = 8},
    {.name = "gemma-3-1b",
     .what = "Google Gemma-3-1b-it, dense, text alone",
     .repo = "ggml-org/gemma-3-1b-it-GGUF",
     .parts = {"gemma-3-1b-it-Q4_K_M.gguf"},
     .part_sha =
         {"8ccc5cd1f1b3602548715ae25a66ed73fd5dc68a210412eea643eb20eb75a135"},
     .gguf_gb = 0.81,
     .out = "gemma-3-1b-q4km.jns",
     .jns_repo = "prabanta-dev/gemma-3-1b-it-JNS",
     .jns_gb = 0.81,
     .flat_sha =
         "55f24dce94dfc8af8c53b98be7de6f8e88ae57b581700d83c6b6ec39ffdcf114",
     .ram_gb = 4},
    /* Microsoft's Phi-4-mini (phi3): Llama's dense layers, the rotation
       by two sets of factors; Unsloth's Q4_K_M. Against llama.cpp 285 of
       300 (2 Jan 2027) */
    {.name = "phi-4-mini",
     .what = "Microsoft Phi-4-mini-instruct, dense, 3.8 billion weights - "
             "tools",
     .repo = "unsloth/Phi-4-mini-instruct-GGUF",
     .parts = {"Phi-4-mini-instruct-Q4_K_M.gguf"},
     .part_sha =
         {"88c00229914083cd112853aab84ed51b87bdf6b9ce42f532d8c85c7c63b1730a"},
     .gguf_gb = 2.49,
     .out = "phi-4-mini-q4km.jns",
     .jns_repo = "prabanta-dev/Phi-4-mini-instruct-JNS",
     .jns_gb = 2.49,
     .flat_sha =
         "bde9eb9096180c5ea168f9fd9a64df12be11147aebb4aa0162d25c946f58c3f9",
     .ram_gb = 8},
    /* OpenAI's gpt-oss-20b (gpt-oss): 24 layers, each a mixture of 32
       experts, 4 a token, with biases and an activation of its own; the
       experts in MXFP4 as OpenAI released them (ggml-org's file). Against
       llama.cpp 286 of 300 (2 Jan 2027) */
    {.name = "gpt-oss-20b",
     .what = "OpenAI gpt-oss-20b, 32 experts a layer, 4 a token - reasoning "
             "at three efforts, tools",
     .repo = "ggml-org/gpt-oss-20b-GGUF",
     .parts = {"gpt-oss-20b-MXFP4.gguf"},
     .part_sha =
         {"27cd6c432c7672cb812a92f611cf3ba7bbc35928262bb1e1253ff4ee6ae35901"},
     .gguf_gb = 12.11,
     .out = "gpt-oss-20b-mxfp4.jns",
     .jns_repo = "prabanta-dev/gpt-oss-20b-JNS",
     .jns_gb = 13.27,
     .flat_sha =
         "d8096b7127c7e72b617f3dce34339ac599859befa78f6923eed37449eb6af3c3",
     .ram_gb = 16},
    /* NVIDIA's Dory 2.0 (dory2): a block of its layers run one to four
       times, gated delta products, attentions and feed-forwards; NVIDIA's
       own BF16 file, under the OpenMDW-1.1 of the Nemotrons below. Against
       the llama.cpp branch its card names 295 of 300 at two loops (1 Jan
       2027) */
    {.name = "dory-2.0-4b",
     .what = "NVIDIA Nemotron Labs Dory2.0-4B, dense, its middle layers run "
             "one to four times - reasoning, tools",
     .repo = "nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-GGUF",
     .parts = {"NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16.gguf"},
     .part_sha =
         {"2639c877b28309e260f677b17e75cc6500ed64eefb7242d0e2e8ba3103dd6dcf"},
     .gguf_gb = 8.24,
     .out = "dory2.0-4b-bf16.jns",
     .jns_repo = "prabanta-dev/NVIDIA-Nemotron-Labs-Dory2.0-4B-JNS",
     .jns_gb = 8.24,
     .flat_sha =
         "b1e3c109d235c3bcafbbe97332376445218f3b32eaf8cca6eb66c9e359f77c6b",
     .ram_gb = 16},
    /* Z.ai's GLM-4.7-Flash (deepseek2): DeepSeek-V2's attention from a
       latent in every layer, 64 experts a layer and 4 a token past a dense
       first layer; Unsloth's Q4_K_M. Against llama.cpp 296 of 300 (1 Jan
       2027) */
    {.name = "glm-4.7-flash",
     .what = "GLM-4.7-Flash, 64 experts a layer, 4 a token - reasoning, "
             "tools, code",
     .repo = "unsloth/GLM-4.7-Flash-GGUF",
     .parts = {"GLM-4.7-Flash-Q4_K_M.gguf"},
     .part_sha =
         {"29837ed2c0fc5f51981adf8ac8083fcf80743c598381f13e9f06cbad0498b174"},
     .gguf_gb = 18.31,
     .out = "glm-4.7-flash-q4km.jns",
     .jns_repo = "prabanta-dev/GLM-4.7-Flash-JNS",
     .jns_gb = 18.31,
     .flat_sha =
         "e2241062e6c8766fd852605105bb6162a6e2a96757926d7212f6eb9a496b96fe",
     .ram_gb = 16},
    /* Recursive's Flint (flint): Qwen3's attention with a sink a head and
       windows in three layers of four, 256 experts a layer and 6 a token
       past two dense layers; Unsloth's three-bit file (experts in IQ2_S,
       IQ3_XXS, IQ3_S and IQ4_XS). Against llama.cpp 289 of 300 (1 Jan
       2027) */
    {.name = "flint",
     .what = "Flint Preview, 256 experts a layer, 6 a token - coding "
             "agents, reasoning",
     .repo = "unsloth/flint-GGUF",
     .parts = {"flint-UD-Q3_K_XL.gguf"},
     .part_sha =
         {"91b8d85ab6ff7fb095d9a972f9afa6f3fa2b9acb642867a079f3e013ea3c350c"},
     .gguf_gb = 18.49,
     .out = "flint-preview-q3kxl.jns",
     .jns_repo = "prabanta-dev/flint-JNS",
     .jns_gb = 18.50,
     .flat_sha =
         "aaaf2d3d29fdcd0b8e5849553dfebad337e56a4f04c6d89196059f95b75ac7fd",
     .ram_gb = 16},
    {.name = "hy-mt2-7b",
     .what = "Hy-MT2-7B, dense - translation between languages",
     .repo = "tencent/Hy-MT2-7B-GGUF",
     .parts = {"Hy-MT2-7B-Q4_K_M.gguf"},
     .part_sha =
         {"9f96256500f3fc1ab4d64336b58f52a949a95ad7516b0c229476eef782f9f77b"},
     .gguf_gb = 4.62,
     .out = "hy-mt2-7b-q4km.jns",
     .jns_repo = "prabanta-dev/Hy-MT2-7B-JNS",
     .jns_gb = 4.62,
     .flat_sha =
         "a3a036b2c93ce09ae99490d5c590286e41c6b56ab4c0ad4170fdcf0458cafc32",
     .ram_gb = 8},
    /* IFM's K2-Horizon (k2-horizon), the dense ones: norms by groups, 32
       heads of 128 on a width of 2560 or 4096, three kinds of reasoning.
       Against llama.cpp 281 and 285 of 300 on a model that leaves many
       ties (31 Dec 2026) */
    {.name = "k2-horizon-3.7b",
     .what = "K2-Horizon-3.7B, dense - reasoning at three levels, tools",
     .repo = "IFM/K2-Horizon-3.7B-GGUF",
     .parts = {"K2-Horizon-4B-Q4_K_M.gguf"},
     .part_sha =
         {"07773aed93890d4f5d08b421430000d5c8d73cefc74fbdc32e67d820f23207b2"},
     .gguf_gb = 3.16,
     .out = "k2-horizon-3.7b-q4km.jns",
     .jns_repo = "prabanta-dev/K2-Horizon-3.7B-JNS",
     .jns_gb = 3.16,
     .flat_sha =
         "263bec021f2cc363a654760ceddef740c8b01910aefc3ae98bd492c370773ce1",
     .ram_gb = 8},
    {.name = "k2-horizon-7b",
     .what = "K2-Horizon-7B, dense - reasoning at three levels, tools",
     .repo = "IFM/K2-Horizon-7B-GGUF",
     .parts = {"K2-Horizon-7B-Q4_K_M.gguf"},
     .part_sha =
         {"eb89c15a0ae9712be2ee462bf43802de14200f20f93b73da6eb68c2ebdd28e4e"},
     .gguf_gb = 5.59,
     .out = "k2-horizon-7b-q4km.jns",
     .jns_repo = "prabanta-dev/K2-Horizon-7B-JNS",
     .jns_gb = 5.59,
     .flat_sha =
         "bac8a712f0fe5561e6f62b6fce04ea5f3d1f23abeb47564017cf6bedbfef4f53",
     .ram_gb = 12},
    /* ... and the family's mixture, MoVA: 3 dense layers, then 45 of 100
       experts, 8 a token, beside a shared one, the attention's values
       routed among 64 experts, 4 a token. Against llama.cpp 288 of 300
       (31 Dec 2026) */
    {.name = "k2-horizon-mova-36b-a4b",
     .what = "K2-Horizon-MoVA-36B-A4B, 100 experts a layer, 8 a token, the "
             "attention's values routed too - reasoning at three levels, "
             "tools",
     .repo = "IFM/K2-Horizon-MoVA-36B-A4B-GGUF",
     .parts = {"K2-Horizon-MoVA-36B-A4B-Q4_K_M.gguf"},
     .part_sha =
         {"513dd78590ac29135a7cea5a99865d57d65291b1f857a8904fb9b1878d4f4cbd"},
     .gguf_gb = 22.37,
     .out = "k2-horizon-mova-36b-a4b-q4km.jns",
     .jns_repo = "prabanta-dev/K2-Horizon-MoVA-36B-A4B-JNS",
     .jns_gb = 22.37,
     .flat_sha =
         "782a3df8454dd4d2cc51a6fde0a7a85d2c41a6ef1c1eb51f324304344c2a0c72",
     .ram_gb = 16},
    /* XHToken's Spark-X 2.6 (spark2_5): dense, a window of 512 positions
       in three layers of four, a gate a head on the attention's output,
       GELU. Against llama.cpp 299 of 300 (31 Dec 2026) */
    {.name = "spark-x2.6-4b",
     .what = "Spark-X2.6-4B, dense - for extraction, reasoning and tools",
     .repo = "XHToken/Spark-X2.6-4B-GGUF",
     .parts = {"Spark-X2.6-4B-Q4_K_M.gguf"},
     .part_sha =
         {"91cb2811aebb47ac916aa619d27d4cdd7f4143106b7917accb8ead4cd7f5cbd9"},
     .gguf_gb = 3.54,
     .out = "spark-x2.6-4b-q4km.jns",
     .jns_repo = "prabanta-dev/Spark-X2.6-4B-JNS",
     .jns_gb = 3.54,
     .flat_sha =
         "97c3c23502b7360326d8f58684770e179d3bcf4a40de1d5bac3aace23468d454",
     .ram_gb = 8},
    /* OpenBMB's MiniCPM5-2B: dense, the llama architecture with MiniCPM5's
       tokenizer and template. Against llama.cpp 294 of 300 (31 Dec 2026) */
    {.name = "minicpm5-2b",
     .what = "MiniCPM5-2B, dense - small, for reasoning and tools",
     .repo = "openbmb/MiniCPM5-2B-GGUF",
     .parts = {"MiniCPM5-2B-Q4_K_M.gguf"},
     .part_sha =
         {"ec2d5801640099e97d8d7e8003ad4d81f336e757811f03a26173dddf386602fd"},
     .gguf_gb = 1.56,
     .out = "minicpm5-2b-q4km.jns",
     .jns_repo = "prabanta-dev/MiniCPM5-2B-JNS",
     .jns_gb = 1.56,
     .flat_sha =
         "832f8eab51f996a046ce74e214290d83862e005d6065be1e86f78c85acd6c95a",
     .ram_gb = 4},
    /* OpenBMB's MiniCPM5 mixture (minicpm5_moe): a dense layer, then 27
       of 160 experts, 16 a token, beside a shared one (31 Dec 2026) */
    {.name = "minicpm5-15b-a2.5b",
     .what = "MiniCPM5-15B-A2.5B, 160 experts a layer, 16 a token - for "
             "reasoning, tools and long contexts",
     .repo = "openbmb/MiniCPM5-15B-A2.5B-GGUF",
     .parts = {"MiniCPM5-15B-A2.5B-Q4_K_M.gguf"},
     .part_sha =
         {"658e7b698a9ad0a7bd061b9a676a48c5c6acc0cf8bb98e327d6b3c8b306cf523"},
     .gguf_gb = 9.12,
     .out = "minicpm5-15b-a2.5b-q4km.jns",
     .jns_repo = "prabanta-dev/MiniCPM5-15B-A2.5B-JNS",
     .jns_gb = 9.12,
     .flat_sha =
         "6d77edd5cbf251c6ae6ef35bef888c6e86155af6155abf646d28efc8d303b532",
     .ram_gb = 16},
    /* Nanbeige 4 (nanbeige): 22 layers run twice. Against llama.cpp over a
       conversation of 300 tokens the most likely token at 293 (31 Dec
       2026) */
    {.name = "nanbeige4.3-3b",
     .what = "Nanbeige4.3-3B, dense, its 22 layers run twice - small, for "
             "reasoning and tools",
     .repo = "Nanbeige/Nanbeige4.3-3B-GGUF",
     .parts = {"Nanbeige4.3-3B-Q4_K_M.gguf"},
     .part_sha =
         {"13e6af49c47760a4f05cb438ca6d0828ff351f937e9f3fd78ae87a54b23c67d8"},
     .gguf_gb = 2.79,
     .out = "nanbeige4.3-3b-q4km.jns",
     .jns_repo = "prabanta-dev/Nanbeige4.3-3B-JNS",
     .jns_gb = 2.79,
     .flat_sha =
         "9fc6100270b4b2eda9189d11a7b63b1ab677b2b5c4a65a884a99b58dd93b2221",
     .ram_gb = 8},
    {.name = "qwen3.5-0.8b",
     .what = "Qwen3.5-0.8B, dense - a test model of the Qwen3.5 architecture, "
             "not for chatting",
     .repo = "unsloth/Qwen3.5-0.8B-GGUF",
     .parts = {"Qwen3.5-0.8B-Q4_K_M.gguf"},
     .part_sha =
         {"bd258782e35f7f458f8aced1adc053e6e92e89bc735ba3be89d38a06121dc517"},
     .gguf_gb = 0.53,
     .out = "qwen3.5-0.8b-q4km.jns",
     .jns_repo = "prabanta-dev/Qwen3.5-0.8B-JNS",
     .jns_gb = 0.53,
     .flat_sha =
         "75a3b62c4a10cad87a7ce64bf89485cfcc564fa949f2c5af8c7051615dc26124",
     .ram_gb = 2,
     .fast = "--attention fast",
     .test_only = 1},
    {.name = "qwen3.5-2b",
     .what = "Qwen3.5-2B, dense, with its MTP block - the small one that "
             "calls tools well",
     .repo = "unsloth/Qwen3.5-2B-GGUF",
     .parts = {"Qwen3.5-2B-Q4_K_M.gguf"},
     .part_sha =
         {"aaf42c8b7c3cab2bf3d69c355048d4a0ee9973d48f16c731c0520ee914699223"},
     .gguf_gb = 1.28,
     .out = "qwen3.5-2b-q4km.jns",
     .jns_repo = "prabanta-dev/Qwen3.5-2B-JNS",
     .jns_gb = 1.33,
     .flat_sha =
         "286118ea3ad1903890a593582e22bed82859bf7c38b0ff9ed043050e5bd572a6",
     .extra = JANAS_EXTRA_HF2JNS,
     .extra_src = "hf:Qwen/Qwen3.5-2B@15852e8c16360a2fea060d615a32b45270f8a8fc",
     .extra_out = "qwen3.5-2b-mtp-q4k.jns",
     .extra_sha =
         "19c2d7eba1800acb10a06d7b38709ec92776e852cb2f25032ddd8977d17f2b05",
     .ram_gb = 4,
     .fast = "--head 4"},
    {.name = "qwen3.5-4b",
     .what = "Qwen3.5-4B, dense",
     .repo = "unsloth/Qwen3.5-4B-GGUF",
     .parts = {"Qwen3.5-4B-Q4_K_M.gguf"},
     .part_sha =
         {"00fe7986ff5f6b463e62455821146049db6f9313603938a70800d1fb69ef11a4"},
     .gguf_gb = 2.74,
     .out = "qwen3.5-4b-q4km.jns",
     .jns_repo = "prabanta-dev/Qwen3.5-4B-JNS",
     .jns_gb = 2.74,
     .flat_sha =
         "2793444ce1bc22c912bf8d0f1144269e245d767fe14f0b255b7328c67903bbef",
     .ram_gb = 8},
    {.name = "qwen3.5-9b",
     .what = "Qwen3.5-9B, dense, with its MTP block",
     .repo = "unsloth/Qwen3.5-9B-GGUF",
     .parts = {"Qwen3.5-9B-Q4_K_M.gguf"},
     .part_sha =
         {"03b74727a860a56338e042c4420bb3f04b2fec5734175f4cb9fa853daf52b7e8"},
     .gguf_gb = 5.68,
     .out = "qwen3.5-9b-q4km.jns",
     .jns_repo = "prabanta-dev/Qwen3.5-9B-JNS",
     .jns_gb = 5.83,
     .flat_sha =
         "e40ec6c58ef2390c7a4ce8c9b7b6b384ed4e55c9980f646d1c98e83e2c018115",
     .extra = JANAS_EXTRA_HF2JNS,
     .extra_src = "hf:Qwen/Qwen3.5-9B@c202236235762e1c871ad0ccb60c8ee5ba337b9a",
     .extra_out = "qwen3.5-9b-mtp-q4k.jns",
     .extra_sha =
         "67f31f57dbc78ca8c02ef5e3aa137c5df3836a3decda20b6ea057d004089c361",
     .ram_gb = 8,
     .fast = "--head 4"},
    /* unsloth's UD mix (Q4_K, Q5_K, Q6_K, Q8_0 with IQ4_XS, IQ3_S, IQ4_NL
       and Q3_K), its multi-token prediction block inside the GGUF; the
       Qwen team publishes no GGUF of its own (12 Oct 2026) */
    {.name = "qwen3.8-27b",
     .what = "Qwen3.8-27B, dense, unsloth's UD mix, with its MTP block",
     .repo = "unsloth/Qwen3.8-27B-GGUF",
     .parts = {"Qwen3.8-27B-UD-Q4_K_XL.gguf"},
     .part_sha =
         {"3f227079003add2511437e5b1e94812e363385225bf6a9b47b0054a72bc8b01e"},
     .gguf_gb = 17.56,
     .out = "qwen3.8-27b-ud-q4kxl.jns",
     .jns_repo = "prabanta-dev/Qwen3.8-27B-JNS",
     .jns_gb = 17.56,
     .flat_sha =
         "138d1db3af7e48d3bd36a428f7a81dfd8813434521aced84459c546e4830ab5b",
     .ram_gb = 32},
    /* PrismML's ternary Qwen3.8-27B (Apache 2.0), its PTQ1_0 in Janas'
       panels (PTQ1_P: gguf2jns --panels, the same bits); Qwen3.8-27B's own
       MTP block from unsloth's GGUF (Apache 2.0), copied by hf2jns_mtp with
       the converted model (its output head and embedding Bonsai's) */
    {.name = "bonsai-2-27b",
     .what = "Ternary-Bonsai-2-27B, PrismML's ternary Qwen3.8-27B, with "
             "Qwen3.8-27B's MTP block",
     .repo = "prism-ml/Ternary-Bonsai-2-27B-gguf",
     .parts = {"Ternary-Bonsai-2-27B-PTQ1_0.gguf"},
     .part_sha =
         {"53107f530aa52eb00912263ab1ee29bd199261c87cd7b4ad4ca1318c1fe33ee3"},
     .gguf_gb = 5.95,
     .out = "bonsai-2-27b-ptq1_p.jns",
     .jns_repo = "prabanta-dev/Ternary-Bonsai-2-27B-JNS",
     .jns_gb = 5.95,
     .flat_sha =
         "0b7e2c144d2cbc9aab131da09927011b00fcb24a3a1dea18077df00d161bea67",
     .extra = JANAS_EXTRA_BLOCK,
     .extra_repo = "unsloth/Qwen3.8-27B-GGUF",
     .extra_src = "MTP/mtp-Qwen3.8-27B-Q4_0.gguf",
     .extra_src_sha =
         "50d9ce5a6da381bbcfb31061cf73df94a90e6faf8efeddee379a9cb8f1501c6e",
     .extra_out = "bonsai-2-27b-mtp-qwen3.8.jns",
     .extra_sha =
         "545d3f8ec51764452f59f51391b081f278a41d97d3aa3908ac1e3c568e2b42a0",
     .ram_gb = 8,
     .panels = 1},
    /* its agentic release (Apache 2.0): the same architecture and ternary
       format, PrismML's own MTP block inside the file (blk.64, Q4_0, not
       rotated) */
    {.name = "bonsai-2.5-27b",
     .what = "Ternary-Bonsai-2.5-27B, PrismML's agentic ternary Qwen3.8-27B, "
             "with its own MTP block",
     .repo = "prism-ml/Ternary-Bonsai-2.5-27B-GGUF",
     .parts = {"Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf"},
     .part_sha =
         {"e0fc5f3d47b9c926d52677d303b19df356a2376614b3e1cb9973865fc04ca431"},
     .gguf_gb = 6.23,
     .out = "bonsai-2.5-27b-ptq1_p.jns",
     .jns_repo = "prabanta-dev/Ternary-Bonsai-2.5-27B-JNS",
     .jns_gb = 6.23,
     .flat_sha =
         "49d5ddddda13f5d5dba17f93faeadc04c8cf70849c9405f04fe11a54b5ac86dc",
     .ram_gb = 8,
     .panels = 1},
    /* Qwen Community License 1.0 (MODELS.md): converted files may be
       published with its notice, which the repository carries */
    {.name = "qwen3.8-flash-next",
     .what = "Qwen3.8-Flash-Next, 512 experts, ISTA's 2-bit GSQ, with its MTP "
             "block",
     .repo = "ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF",
     .parts = {"Q2_0/Qwen3.8-Flash-Next-GSQ-RCO-Q2_0-00001-of-00002.gguf",
               "Q2_0/Qwen3.8-Flash-Next-GSQ-RCO-Q2_0-00002-of-00002.gguf"},
     .part_sha =
         {"69820c02ec7d0b45ef2ebb19d6620299db749fe2aded7f39f93c6b88b199b720",
          "316b46f3a2dbd68c900f43136ab9449f9dcc3725dfd8c794847c204bc161e113"},
     .gguf_gb = 66.4,
     .out = "qwen3.8-flash-next-gsq-q20.jns",
     .jns_repo = "prabanta-dev/Qwen3.8-Flash-Next-JNS",
     .jns_gb = 68.38,
     .flat_sha =
         "b5b4dbe4e3ae01bffc41acefa0d1e62afdfe4b5b9bc24c2a3fab591a41f9087f",
     .extra = JANAS_EXTRA_BLOCK,
     .extra_repo = "unsloth/Qwen3.8-Flash-Next-GGUF",
     .extra_src = "MTP/mtp-Qwen3.8-Flash-Next-Q4_K_M.gguf",
     .extra_src_sha =
         "8087dbb39fc73f79ac069b1debe4069a44b73ada900c8bd761569d43a5a90231",
     .extra_out = "qwen3.8-flash-next-mtp-q4km.jns",
     .extra_sha =
         "d9c9dd94ef2e52391613db98c2e34c574341c48ab8752454696534d0f69a29ca",
     .ram_gb = 32},
    /* Apache 2.0: ggml-org's Q4_K_M as published now, three parts, no
       importance matrix, the n-gram table in IQ4_NL */
    {.name = "qwen4-35b-a3b",
     .what = "Qwen4-35B-A3B, 256 experts, Q4_K_M, with its MTP block",
     .repo = "ggml-org/Qwen4-35B-A3B-GGUF",
     .parts = {"Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf",
               "Qwen4-35B-A3B-Q4_K_M-00002-of-00003.gguf",
               "Qwen4-35B-A3B-Q4_K_M-00003-of-00003.gguf"},
     .part_sha =
         {"3541f3a49fa532033534566924d059f408365636fb0bb7e43743e3a1868e972c",
          "5adee87dac6970b651dae0221d822f8ffbe99f3dbd49b9f654c750ae091a0634",
          "70d8ede707bb6c36bdd91c3d728b76378e61a991177cdcc7b65bee70dde5f5e7"},
     .gguf_gb = 32.9,
     .out = "qwen4-35b-a3b-gq4km.jns",
     .jns_repo = "prabanta-dev/Qwen4-35B-A3B-JNS",
     .jns_gb = 33.82,
     .flat_sha =
         "c59db03ae920a349ddc801af5176e737d44d96e6f3659ad63fab181b886a20dc",
     .extra = JANAS_EXTRA_BLOCK,
     .extra_src = "mtp-Qwen4-35B-A3B-Q8_0.gguf",
     .extra_src_sha =
         "26cf4dec3de9cbca3ed3f5a72278b091f86ab90320d4eaffc2b1557b744f7eb2",
     .extra_out = "qwen4-35b-a3b-gq4km-mtp-q8.jns",
     .extra_sha =
         "03a192fc68b4f222f50a3fe57b1835b94953f7fe51978946a4d3dcb16b55bf11",
     .ram_gb = 32},
    /* Apache 2.0. Converted on 5 December 2026 from ggml-org's first
       Q4_K_M, a single file of 36.0 GB quantized with an importance matrix
       (SHA-256 064e8f1c...), which their repository no longer has:
       published converted only, so --from-gguf has no file to start
       from. The MTP blocks of both: from Qwen's updated block (7 Dec 2026,
       ggml-org's mtp-Qwen4-35B-A3B-Q8_0.gguf 26cf4dec...), issue #87 */
    {.name = "qwen4-35b-a3b-imatrix",
     .what = "Qwen4-35B-A3B, ggml-org's first Q4_K_M, with an importance "
             "matrix, and its MTP block",
     .repo = "ggml-org/Qwen4-35B-A3B-GGUF",
     .out = "qwen4-35b-a3b-q4km.jns",
     .jns_repo = "prabanta-dev/Qwen4-35B-A3B-JNS",
     .jns_gb = 36.93,
     .flat_sha =
         "c12b76778dbb75e7f09d3ad5ad7da3aea0d916cf495934b4afb67d12fcfe5bd1",
     .extra = JANAS_EXTRA_BLOCK,
     .extra_src = "mtp-Qwen4-35B-A3B-Q8_0.gguf",
     .extra_src_sha =
         "26cf4dec3de9cbca3ed3f5a72278b091f86ab90320d4eaffc2b1557b744f7eb2",
     .extra_out = "qwen4-35b-a3b-q4km-mtp-q8.jns",
     .extra_sha =
         "45eb35bbe3db136c40c9394421711f5ebcc8f975909b971668c0650ff637cf74",
     .ram_gb = 32},
    /* Apache 2.0 (Qwen's weights), MIT (LookAtMyQuant's quantization):
       LookAtMyQuant's packs, every weight in its own format (lamq.h),
       converted by lamq2jns from revisions db52dc24 and d81e9145 on 10
       December 2026; not GGUF, so published converted only */
    {.name = "qwen4-35b-a3b-lamq-14.7",
     .what = "Qwen4-35B-A3B, LookAtMyQuant's 14.7 GB quantization",
     .repo = "shinmegamiboson/Qwen4-35B-A3B-LookAtMyQuant-14.7GB",
     .out = "qwen4-35b-a3b-lamq-14.7.jns",
     .jns_repo = "prabanta-dev/Qwen4-35B-A3B-LookAtMyQuant-JNS",
     .jns_gb = 22.67,
     .flat_sha =
         "1bc63923a14e4c12e236c8627009b9855aa07bc96538882e1d08bb8d35fa901b",
     .extra = JANAS_EXTRA_BLOCK,
     .extra_src = "mtp-Qwen4-35B-A3B-Q8_0.gguf",
     .extra_repo = "ggml-org/Qwen4-35B-A3B-GGUF",
     .extra_src_sha =
         "26cf4dec3de9cbca3ed3f5a72278b091f86ab90320d4eaffc2b1557b744f7eb2",
     .extra_out = "qwen4-35b-a3b-lamq-mtp-q8.jns",
     .extra_sha =
         "03a192fc68b4f222f50a3fe57b1835b94953f7fe51978946a4d3dcb16b55bf11",
     .ram_gb = 16},
    {.name = "qwen4-35b-a3b-lamq-19.1",
     .what = "Qwen4-35B-A3B, LookAtMyQuant's 19.1 GB quantization",
     .repo = "shinmegamiboson/Qwen4-35B-A3B-LookAtMyQuant-19.1GB",
     .out = "qwen4-35b-a3b-lamq-19.1.jns",
     .jns_repo = "prabanta-dev/Qwen4-35B-A3B-LookAtMyQuant-JNS",
     .jns_gb = 27.11,
     .flat_sha =
         "0c3a6711529b34478751dab409e8cf41ebb913fe7dbd2082bfd60aaa547ab09a",
     .extra = JANAS_EXTRA_BLOCK,
     .extra_src = "mtp-Qwen4-35B-A3B-Q8_0.gguf",
     .extra_repo = "ggml-org/Qwen4-35B-A3B-GGUF",
     .extra_src_sha =
         "26cf4dec3de9cbca3ed3f5a72278b091f86ab90320d4eaffc2b1557b744f7eb2",
     .extra_out = "qwen4-35b-a3b-lamq-mtp-q8.jns",
     .extra_sha =
         "03a192fc68b4f222f50a3fe57b1835b94953f7fe51978946a4d3dcb16b55bf11",
     .ram_gb = 24},
    /* Apache 2.0 (Qwen's weights, the quantization the same): ISTA-DASLab's
       GSQ-RCO IQ3_XXS of revision 5ad37d06, a type chosen for each tensor
       (IQ1_M to IQ3_S experts, IQ4_XS to Q8_0 dense), its n-gram table the
       Q8_0 one beside it as the second part, converted by gguf2jns on 10
       December 2026 (the sparse attention's BF16 k and v as Q8_0); its own
       MTP block (Q4_K) in the GGUF, written beside it. Its GGUF's second part
       is named apart (ngram/), so published converted only */
    {.name = "qwen4-35b-a3b-gsq",
     .what = "Qwen4-35B-A3B, ISTA-DASLab's GSQ-RCO IQ3_XXS, with its MTP block",
     .repo = "ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF",
     .out = "qwen4-35b-a3b-gsq-iq3xxs.jns",
     .jns_repo = "prabanta-dev/Qwen4-35B-A3B-GSQ-RCO-JNS",
     .jns_gb = 37.29,
     .flat_sha =
         "efddf6ea77fe58d413a164954d78eaff8227ce0467bf5a750980a6d9ee5d1be2",
     .extra = JANAS_EXTRA_BLOCK,
     .extra_src = "Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf",
     .extra_repo = "ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF",
     .extra_src_sha =
         "6c9edd5ee7913f23bb57160408b0f9c7acf9d92354b84dcaba7bdbc0a0e5b033",
     .extra_out = "qwen4-35b-a3b-gsq-iq3xxs-mtp.jns",
     .extra_sha =
         "26482635847c0c904568fd7c5a4db78d719562116be3a676a5015f1428bca11c",
     .ram_gb = 16},
    /* Apache 2.0: unsloth's UD-IQ1_M (experts' gate and up IQ1_M, down
       IQ2_XXS), two parts, its built-in MTP block Qwen's updated one (part
       1 of 7 December 2026), converted by gguf2jns on 11 December 2026 */
    {.name = "qwen4-35b-a3b-iq1m",
     .what = "Qwen4-35B-A3B, unsloth's UD-IQ1_M, with its MTP block",
     .repo = "unsloth/Qwen4-35B-A3B-GGUF",
     .parts = {"UD-IQ1_M/Qwen4-35B-A3B-UD-IQ1_M-00001-of-00002.gguf",
               "UD-IQ1_M/Qwen4-35B-A3B-UD-IQ1_M-00002-of-00002.gguf"},
     .part_sha =
         {"0853d8fb30bf39283ae641ace1a882db3525618c7a3e08c0dd56c9d4655810fe",
          "419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4"},
     .gguf_gb = 22.35,
     .out = "qwen4-35b-a3b-unsloth-iq1m.jns",
     .jns_repo = "prabanta-dev/Qwen4-35B-A3B-UD-IQ1_M-JNS",
     .jns_gb = 22.36,
     .flat_sha =
         "b619e18bb335b476e30e23ce4d56ff981a38917c018a2c72505883c9a8d01ca3",
     .extra = JANAS_EXTRA_BLOCK,
     .extra_src = "UD-IQ1_M/Qwen4-35B-A3B-UD-IQ1_M-00001-of-00002.gguf",
     .extra_src_sha =
         "0853d8fb30bf39283ae641ace1a882db3525618c7a3e08c0dd56c9d4655810fe",
     .extra_out = "qwen4-35b-a3b-unsloth-iq1m-mtp.jns",
     .extra_sha =
         "b4f4b5e833d09b40cd89666e808cdabd474534b0f3dc20af8a52241b481374df",
     .ram_gb = 16},
    {.name = "qwen3-30b-a3b",
     .what = "Qwen3-30B-A3B, mixture of experts",
     .repo = "Qwen/Qwen3-30B-A3B-GGUF",
     .parts = {"Qwen3-30B-A3B-Q4_K_M.gguf"},
     .part_sha =
         {"0d003f6662faee786ed5da3e31b29c978de5ae5d275c8794c606a7f3c01aa8f5"},
     .gguf_gb = 18.6,
     .out = "qwen3-30b-a3b-q4km.jns",
     .jns_repo = "prabanta-dev/Qwen3-30B-A3B-JNS",
     .jns_gb = 18.56,
     .flat_sha =
         "6906de51f2923b3be3a83eb040eaaeb090cba3389e9217648abe08bd678376e9",
     .jns_sha =
         "3fa0185b7eecd43e222d420f68aae28a86b3b90392fd7e4052b5cd337318e895",
     .ram_gb = 16,
     .fast = "--head 4 --attention fast --bits 4"},
    /* the same model in unsloth's dynamic three-bit mix, quantized with an
       importance matrix: nearer Qwen's own Q8_0 than Qwen's Q4_K_M (400
       tokens, most likely token agreeing: code 386 against 376, Italian
       360 against 335) with 27% fewer bytes of experts; with a cache of
       2 GiB 19.8 tokens/s against 13.6, held whole in memory as fast
       (32.1, 9 Oct 2026). Fast profile: --head 4, 3.8% (bench_long
       1900 + 128); --attention fast added 1.3%, under the 2% a lever needs. */
    {.name = "qwen3-30b-a3b-q3",
     .what = "Qwen3-30B-A3B, unsloth's 3-bit mix: smaller, as good",
     .repo = "unsloth/Qwen3-30B-A3B-GGUF",
     .parts = {"Qwen3-30B-A3B-UD-Q3_K_XL.gguf"},
     .part_sha =
         {"f1b8111d3e49a0238fcaa77ec9ee24eb9805266b5e85bf8e54c12dedb02cf4ff"},
     .gguf_gb = 13.8,
     .out = "qwen3-30b-a3b-udq3kxl.jns",
     .jns_repo = "prabanta-dev/Qwen3-30B-A3B-JNS",
     .jns_gb = 13.83,
     .flat_sha =
         "7a77e62a3d6b1df321f455472e0b970a09eb3534ec76982a6e169087d4897656",
     .ram_gb = 8,
     .fast = "--head 4"},
    /* bartowski's Q4_K_M, quantized with an importance matrix: the nearest
       to Qwen's own Q8_0 of the three (400 tokens: code 388, Italian 367,
       against 376 and 335 for Qwen's Q4_K_M and 386 and 360 for the
       three-bit mix), 8-10% slower than Qwen's held in memory, since it
       keeps more matrices in Q6_K (9 Oct 2026) */
    {.name = "qwen3-30b-a3b-imatrix",
     .what = "Qwen3-30B-A3B, bartowski's Q4_K_M, nearest to the Q8_0",
     .repo = "bartowski/Qwen_Qwen3-30B-A3B-GGUF",
     .parts = {"Qwen_Qwen3-30B-A3B-Q4_K_M.gguf"},
     .part_sha =
         {"a015794bfb1d69cb03dbb86b185fb2b9b339f757df5f8f9dd9ebdab8f6ed5d32"},
     .gguf_gb = 18.6,
     .out = "qwen3-30b-a3b-bq4km.jns",
     .jns_repo = "prabanta-dev/Qwen3-30B-A3B-JNS",
     .jns_gb = 18.63,
     .flat_sha =
         "c2089d293f10d2e0fdabbb7ea6f17d6834f3027480de987fb6dd718e301eaa04",
     .jns_sha =
         "bee2aa5a9b5a33f19d9c153d2a0a7e8ac493a670b2d0084c195ce977cf3c83ea",
     .ram_gb = 16,
     .fast = "--head 4"},
    {.name = "qwen3.6-35b-a3b",
     .what = "Qwen3.6-35B-A3B, mixture of experts, MTP inside",
     .repo = "bartowski/Qwen_Qwen3.6-35B-A3B-GGUF",
     .parts = {"Qwen_Qwen3.6-35B-A3B-Q4_K_M.gguf"},
     .part_sha =
         {"b46fedd33e0bfb0cae308aa3c158d0a4b2c4a1d2185a1ed6f093cdaf39064772"},
     .gguf_gb = 22.3,
     .out = "qwen3.6-35b-a3b-q4km.jns",
     .jns_repo = "prabanta-dev/Qwen3.6-35B-A3B-JNS",
     .jns_gb = 22.29,
     .flat_sha =
         "31772037300f332d712f4ef8dd5e7251c7cd76cf6b9dab33b089394b7c079fb2",
     .jns_sha =
         "8feaeb66d93593b9876b564ca3878f2a9252e46b8d4e2d06caa4e19d43dc6464",
     .ram_gb = 16,
     .fast = "--head 4 --bits 4"},
    {.name = "qwen3-next-80b-a3b",
     .what = "Qwen3-Next-80B-A3B-Instruct, with its MTP block",
     .repo = "Qwen/Qwen3-Next-80B-A3B-Instruct-GGUF",
     .parts = {"Qwen3-Next-80B-A3B-Instruct-Q4_K_M.gguf"},
     .part_sha =
         {"d103b2733ec1012a52d01edda66b7e5c24ae50508c9f99f5297ea459ef3c061a"},
     .gguf_gb = 48.4,
     .out = "qwen3-next-80b-a3b-q4km.jns",
     .jns_repo = "prabanta-dev/Qwen3-Next-80B-A3B-Instruct-JNS",
     .jns_gb = 49.35,
     .flat_sha =
         "fa9a50dd910de4e78064ecff17aef43286694277eea3a89a57e9921ca2bfd2da",
     .jns_sha =
         "fa3255c73106391e9cb5a97efd30f77a928fb4518d40060f795a8cff6656daed",
     .extra = JANAS_EXTRA_HF2JNS,
     .extra_src = "hf:Qwen/Qwen3-Next-80B-A3B-Instruct",
     .extra_out = "qwen3-next-80b-a3b-mtp-q4k.jns",
     .extra_sha =
         "5c9bc4cb6f739193fac5e4daa30c922f73255acf41443ecfc0123ef084584559",
     .ram_gb = 32,
     .fast = "--head 4 --bits 4"},
    /* the model tried in the editor (docs/editor.md, code-completion.md):
       it fills in the middle and has no recurrent layers, so it completes
       at the cursor as well as writing code; held whole in memory for
       that */
    {.name = "qwen3-coder-30b-a3b",
     .what = "Qwen3-Coder-30B-A3B-Instruct, mixture of experts, for code "
             "and completion in the editor",
     .repo = "unsloth/Qwen3-Coder-30B-A3B-Instruct-GGUF",
     .parts = {"Qwen3-Coder-30B-A3B-Instruct-Q4_K_M.gguf"},
     .part_sha =
         {"fadc3e5f8d42bf7e894a785b05082e47daee4df26680389817e2093056f088ad"},
     .gguf_gb = 18.6,
     .out = "qwen3-coder-30b-a3b-q4km.jns",
     .jns_repo = "prabanta-dev/Qwen3-Coder-30B-A3B-Instruct-JNS",
     .jns_gb = 18.56,
     .flat_sha =
         "bee7d25509e911a195cbf05a157e69bb05a62d2241cca2c4fdcfef269dcb2bdd",
     .ram_gb = 32},
    {.name = "qwen3-coder-next",
     .what = "Qwen3-Coder-Next, mixture of experts, for code",
     .repo = "Qwen/Qwen3-Coder-Next-GGUF",
     .parts =
         {"Qwen3-Coder-Next-Q4_K_M/Qwen3-Coder-Next-Q4_K_M-00001-of-00004.gguf",
          "Qwen3-Coder-Next-Q4_K_M/Qwen3-Coder-Next-Q4_K_M-00002-of-00004.gguf",
          "Qwen3-Coder-Next-Q4_K_M/Qwen3-Coder-Next-Q4_K_M-00003-of-00004.gguf",
          "Qwen3-Coder-Next-Q4_K_M/Qwen3-Coder-Next-Q4_K_M-00004-of-00004.gguf"},
     .part_sha =
         {"6bcfc9f9c37901eeb92172e2ab871224dab36a453d263bcb2547f737409534da",
          "817def0691ee9d08bf3dc4444be7aed29c9e52091e8fa9d97901ce7e7f6f01d3",
          "23aa634d47dca9b4ca3ea249384e6f01951b24c83cdc076f37f6f43d6c99883f",
          "249c768cc5f130dc731567d6edcbdacc48e14dec9e02c5dbe2b2185d2c5bdb2b"},
     .gguf_gb = 48.4,
     .out = "qwen3-coder-next-q4km.jns",
     .jns_repo = "prabanta-dev/Qwen3-Coder-Next-JNS",
     .jns_gb = 48.41,
     .flat_sha =
         "5912d964247002473eff1811058b4ffadf7b9bb47ae336c486cdf2964de68382",
     .jns_sha =
         "0276b0697a05075fec8ab076a757205537804ff41dd7e9dadace7c6993763563",
     .ram_gb = 32,
     .fast = "--head 4 --bits 4"},
    /* DeepSeek's own checkpoint, by hf2jns_ds4 (there is no GGUF of the
       original weights): its experts MXFP4 bit for bit, the dense FP8
       matrices Q8_0; and its MTP block, hf2jns_ds4 --mtp. MIT: the
       converted files may be published (MODELS.md) */
    {.name = "deepseek-v4-flash",
     .what = "DeepSeek-V4-Flash, 284B, 13B active, from DeepSeek's own "
             "weights, with its MTP block",
     .repo = "deepseek-ai/DeepSeek-V4-Flash",
     .out = "deepseek-v4-flash.jns",
     .jns_repo = "prabanta-dev/DeepSeek-V4-Flash-JNS",
     .jns_gb = 159.09,
     .flat_sha =
         "37b0d0b9a74820d2f69886b14e663b363605ab0edb2a2249072ee7230223d87a",
     .extra = JANAS_EXTRA_HF2JNS,
     .extra_src = "hf:deepseek-ai/DeepSeek-V4-Flash",
     .extra_out = "deepseek-v4-flash-mtp.jns",
     .extra_sha =
         "8d46e88068b98e520b6ccc0f463d8b4cf53597dd16f72d8a5f665cfd92ec765c",
     .ram_gb = 32},
    /* Thinking Machines' looped mixture of experts, unsloth's GGUF (its
       experts NVFP4 with a scale an expert), in one step; Apache 2.0 with
       Thinking Machines' Model Acceptable Use Policy (MODELS.md) */
    {.name = "inkling-2-mini",
     .what = "Thinking Machines Inkling-2-Mini, 26.4B, 3.4B active, its "
             "middle layers run three times",
     .repo = "unsloth/Inkling-2-Mini-GGUF",
     .parts = {"Inkling-2-Mini-UD-Q4_K_M.gguf"},
     .part_sha =
         {"78fcedcf93c5d1bfe83e225513b71392bb52259be0eaa5f8899c856a2e5834ae"},
     .gguf_gb = 16.61,
     .out = "inkling-2-mini-ud-q4km.jns",
     .jns_repo = "prabanta-dev/Inkling-2-Mini-JNS",
     .jns_gb = 18.25,
     .flat_sha =
         "82456e0707c6e02b0a331a014de2fb53e0a6b57dae611116b81207ff9ac11a07",
     .ram_gb = 16},
    /* the small one of the family, on Gemma 4's architecture (a table for
       each layer, a shared KV cache); unsloth's UD-Q4_K_XL, under the same
       OpenMDW-1.1 as the 74B below */
    {.name = "nemotron-3.5-bolt-e4b",
     .what = "NVIDIA Nemotron-3.5-Bolt-E4B, dense",
     .repo = "unsloth/NVIDIA-Nemotron-3.5-Bolt-E4B-GGUF",
     .parts = {"NVIDIA-Nemotron-3.5-Bolt-E4B-UD-Q4_K_XL.gguf"},
     .part_sha =
         {"84ff34f5834b929043f5ae74799e8d562d4056998f6a5923ceb44831e8ad84d6"},
     .gguf_gb = 5.06,
     .out = "nemotron-3.5-bolt-e4b-udq4kxl.jns",
     .jns_repo = "prabanta-dev/NVIDIA-Nemotron-3.5-Bolt-E4B-JNS",
     .jns_gb = 5.06,
     .flat_sha =
         "7acc7db8482f3a74e89ed8365eefad426aed8154673e523d9203c37a6bba0730",
     .ram_gb = 8},
    /* NVIDIA's own 24GB GGUF, in one step (no planes: its experts are
       IQ2_XXS); under NVIDIA's OpenMDW-1.1, which lets it be passed on
       with the licence and NVIDIA's notices (MODELS.md) */
    {.name = "nemotron-3.5-bolt-74b",
     .what = "NVIDIA Nemotron-3.5-Bolt-74B-A9B, mixture of experts with "
             "Mamba-2 layers, its experts at two bits",
     .repo = "nvidia/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB-GGUF",
     .parts = {"NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB.gguf"},
     .part_sha =
         {"91d63363e782c8a3d5f4be42816eba8e0d42dd2530bd07a7d0d2dc440599af75"},
     .gguf_gb = 22.0,
     .out = "nemotron-3.5-bolt-74b-24gb.jns",
     .jns_repo = "prabanta-dev/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-JNS",
     .jns_gb = 22.02,
     .flat_sha =
         "5c67c321b7e4dd2397d990bb12cd4ae5cd08db2edd75dbbc71b7aeea139b54c1",
     .ram_gb = 32},
    {.name = "qwen3-embedding-0.6b",
     .what = "Qwen3-Embedding-0.6B, for janas-server --embedding-model",
     .repo = "Qwen/Qwen3-Embedding-0.6B-GGUF",
     .parts = {"Qwen3-Embedding-0.6B-Q8_0.gguf"},
     .part_sha =
         {"06507c7b42688469c4e7298b0a1e16deff06caf291cf0a5b278c308249c3e439"},
     .gguf_gb = 0.64,
     .out = "qwen3-embedding-0.6b-q8.jns",
     .jns_repo = "prabanta-dev/Qwen3-Embedding-0.6B-JNS",
     .jns_gb = 0.64,
     .flat_sha =
         "1e8eb8cbeba7a1a657354d259c5730bb79f6087160a9ca8da901bd08bdbe943f",
     .ram_gb = 2,
     .not_chat = 1},
    /* speech to text: OpenAI's checkpoints converted by hf2jns_whisper
       (half precision as released), so their JNS alone is downloaded */
    {.name = "whisper-small",
     .what = "Whisper small, speech to text (dictation), for janas-server "
             "--speech-model",
     .repo = "openai/whisper-small",
     .out = "whisper-small.jns",
     .jns_repo = "prabanta-dev/whisper-small-JNS",
     .jns_gb = 0.49,
     .flat_sha =
         "78401176c4abda8124188d429ac777ed79bd7e63b262d4f1f0075066b42b316a",
     .ram_gb = 4,
     .not_chat = 1,
     .speech = 1},
    {.name = "whisper-large-v3-turbo",
     .what = "Whisper large-v3-turbo, speech to text, more accurate, for "
             "janas-server --speech-model",
     .repo = "openai/whisper-large-v3-turbo",
     .out = "whisper-large-v3-turbo.jns",
     .jns_repo = "prabanta-dev/whisper-large-v3-turbo-JNS",
     .jns_gb = 1.63,
     .flat_sha =
         "b2396b2c413af93a471b3f14ff6f0076630cc27f2e8a181cc982ac0d23d91b34",
     .ram_gb = 8,
     .not_chat = 1,
     .speech = 1},
    {.name = "gemma-4-e2b",
     .what = "Gemma-4-E2B-it, with its assistant",
     .repo = "unsloth/gemma-4-E2B-it-GGUF",
     .parts = {"gemma-4-E2B-it-Q4_K_M.gguf"},
     .part_sha =
         {"740185b21d22ceb83a11c3aa62ad5842ef32c70f6096d756bbee85a1e4ec34b8"},
     .gguf_gb = 3.1,
     .out = "gemma-4-e2b-it-q4km.jns",
     .jns_repo = "prabanta-dev/gemma-4-E2B-it-JNS",
     .jns_gb = 3.21,
     .flat_sha =
         "1f18e08878df41f377d563b38048d41841c7973ddea845cd9672fcf23cbd864b",
     .extra = JANAS_EXTRA_GGUF,
     .extra_src = "mtp-gemma-4-E2B-it.gguf",
     .extra_src_sha =
         "9eba819938efccfd6044f8af84e3bbfddc639a2bcf32ebc36420e6a649191919",
     .extra_out = "gemma-4-e2b-it-mtp.jns",
     .extra_sha =
         "79df1f3c817542b3867a0940b1a5b7330d478bddb4102ec90ff817334877cd62",
     .ram_gb = 4},
    {.name = "gemma-4-e4b",
     .what = "Gemma-4-E4B-it, with its assistant",
     .repo = "unsloth/gemma-4-E4B-it-GGUF",
     .parts = {"gemma-4-E4B-it-Q4_K_M.gguf"},
     .part_sha =
         {"85a896a047553e842f25297ee5b031d64ff30147d9c4af17b1e4b394cd1fab87"},
     .gguf_gb = 5.0,
     .out = "gemma-4-e4b-it-q4km.jns",
     .jns_repo = "prabanta-dev/gemma-4-E4B-it-JNS",
     .jns_gb = 5.08,
     .flat_sha =
         "7ec828e9bdc1ada2eda907e93b87072f3180f2e8cba5ccedcd360d1a53858675",
     .extra = JANAS_EXTRA_GGUF,
     .extra_src = "mtp-gemma-4-E4B-it.gguf",
     .extra_src_sha =
         "b6a723115efa510d3b3215db1e26790dae84cd08c2134a764f3d194f1f0c3376",
     .extra_out = "gemma-4-e4b-it-mtp.jns",
     .extra_sha =
         "7c6fdb74ba1eb11f9d47b15097a09cce0142aea380a41f1986ba7b8ec4785b53",
     .ram_gb = 8},
    {.name = "gemma-4-12b",
     .what = "Gemma-4-12B-it, dense, with its assistant",
     .repo = "unsloth/gemma-4-12b-it-GGUF",
     .parts = {"gemma-4-12b-it-Q4_K_M.gguf"},
     .part_sha =
         {"0a270ec9fe6b34f4a0d33992b6135117b484ebc4766ab76b51d4ae8c457e4c42"},
     .gguf_gb = 7.1,
     .out = "gemma-4-12b-it-q4km.jns",
     .jns_repo = "prabanta-dev/gemma-4-12B-it-JNS",
     .jns_gb = 7.59,
     .flat_sha =
         "cae09e04598891dea6e9cd93fb496fbde08d822ac35de4ff45dbfab1ea25c4dd",
     .extra = JANAS_EXTRA_GGUF,
     .extra_src = "mtp-gemma-4-12b-it.gguf",
     .extra_src_sha =
         "145db9094bc0f85f1701e255a2ed216dcc9800fc8bc8631ad00905b456bd451b",
     .extra_out = "gemma-4-12b-it-mtp.jns",
     .extra_sha =
         "35e640f20dd74e862df9c1d949ad4edca9f58beef0cb29e99cccc6c99297826f",
     .ram_gb = 16},
    {.name = "gemma-4-26b-a4b",
     .what = "Gemma-4-26B-A4B-it, mixture of experts, with its assistant",
     .repo = "unsloth/gemma-4-26B-A4B-it-GGUF",
     .parts = {"gemma-4-26B-A4B-it-UD-Q4_K_M.gguf"},
     .part_sha =
         {"f2c28b3dc4776931ac6f879e11f203dec637ea0f14267a86ec8f6165f63f293f"},
     .gguf_gb = 16.9,
     .out = "gemma-4-26b-a4b-it-udq4km.jns",
     .jns_repo = "prabanta-dev/gemma-4-26B-A4B-it-JNS",
     .jns_gb = 18.76,
     .flat_sha =
         "35c3845bbc21de52bf630d3c7455b4bb5379c34487b5925e020ec2e573931666",
     .extra = JANAS_EXTRA_GGUF,
     .extra_src = "mtp-gemma-4-26B-A4B-it.gguf",
     .extra_src_sha =
         "6326fb9f5e487aa8dcdd313a091e3c67724cb2a666ec3b7d2895b5b26d93ed1b",
     .extra_out = "gemma-4-26b-it-mtp.jns",
     .extra_sha =
         "6ba24ee91fe6fe904b29919acbb654a66d9caa0aba67db1df9f921a76e5bcedf",
     .ram_gb = 16},
    /* the largest dense one: 19.2 GB in memory at a context of 4096 tokens
       (28 Dec 2026), so not for a machine of 16 GB */
    {.name = "gemma-4-31b",
     .what = "Gemma-4-31B-it, dense",
     .repo = "unsloth/gemma-4-31B-it-GGUF",
     .parts = {"gemma-4-31B-it-Q4_K_M.gguf"},
     .part_sha =
         {"38bd64c852c4b460434cc7162fa9bdcf242faf86502581a754cb72956bb17f84"},
     .gguf_gb = 18.32,
     .out = "gemma-4-31b-it-q4km.jns",
     .jns_repo = "prabanta-dev/gemma-4-31B-it-JNS",
     .jns_gb = 18.33,
     .flat_sha =
         "d3b4a06e2297a8d81704ced53f982c2857ed1be1a484e376c9720ff21ed6d31f",
     .ram_gb = 32},
};

const int janas_catalog_n =
    (int)(sizeof(janas_catalog) / sizeof(janas_catalog[0]));

const struct janas_model_entry *janas_catalog_find(const char *name)
{
    for (int i = 0; i < janas_catalog_n; i++)
        if (strcmp(janas_catalog[i].name, name) == 0)
            return &janas_catalog[i];
    return NULL;
}

int janas_models_dir(char *buf, size_t len)
{
    const char *e = getenv("JANAS_MODELS"), *x = getenv("XDG_DATA_HOME"),
               *h = getenv("HOME");
    int n;
    if (e && *e)
        n = snprintf(buf, len, "%s", e);
    else if (x && *x)
        n = snprintf(buf, len, "%s/janas/models", x);
    else if (h && *h)
        n = snprintf(buf, len, "%s/.local/share/janas/models", h);
    else
        return -1;
    return n > 0 && (size_t)n < len ? 0 : -1;
}

/* a separator of a path: on Windows the backslash too, which its own
   paths use (C:\Users\...\janas); only the slash was taken, and a
   folder whose parent was missing could not be made there */
static int is_sep(char c)
{
#ifdef _WIN32
    return c == '/' || c == '\\';
#else
    return c == '/';
#endif
}

int janas_mkdirs(const char *dir)
{
    char p[4096];
    int n = snprintf(p, sizeof(p), "%s", dir);
    if (n <= 0 || (size_t)n >= sizeof(p))
        return -1;
    /* without the separators it ends with ("dir/", a zip's folder): Windows's
       stat() finds no "C:/x/" even when C:/x is there */
    while (n > 1 && is_sep(p[n - 1]) && !(n == 3 && p[1] == ':'))
        p[--n] = 0;
    char *c = p + 1;
#ifdef _WIN32
    if (p[0] && p[1] == ':') /* a drive's root is there already */
        c = p + 2;
#endif
    for (; *c; c++)
        if (is_sep(*c) && !is_sep(c[-1])) {
            char sep = *c;
            *c = 0;
            /* a part that cannot be made may be one that is there and
               cannot be made again (a share's root): the end decides */
            mkdir(p, 0755);
            *c = sep;
        }
    if (mkdir(p, 0755) != 0 && errno != EEXIST)
        return -1;
    struct stat st;
    return stat(p, &st) == 0 && S_ISDIR(st.st_mode) ? 0 : -1;
}

int janas_catalog_gguf_fits(const struct janas_model_entry *m)
{
    if (!m || !m->parts[0] || m->speech || m->gguf_gb <= 0)
        return 0;
    uint64_t total = janas_mem_total(), reserve = total / 5;
    if (reserve < ((uint64_t)2 << 30))
        reserve = (uint64_t)2 << 30;
    double need = m->gguf_gb * 1e9 + (double)reserve + (double)(2ull << 30);
    return total && need <= (double)total;
}

int janas_catalog_has_gguf(const struct janas_model_entry *m)
{
    return m && m->parts[0] && !m->speech && m->gguf_gb > 0;
}

void janas_catalog_choice_text(const struct janas_model_entry *m, char *out,
                               size_t len)
{
    double mem = (double)janas_mem_total() / (1ull << 30),
           jgb = m->jns_gb > 0 ? m->jns_gb : m->gguf_gb;
    if (janas_catalog_gguf_fits(m))
        snprintf(out, len,
                 "%s fits whole in this machine's memory (%.0f GB), so it can "
                 "be kept in either form - the same answers from both:\n"
                 "  1  the converted file (.jns, %.1f GB): Janas's own; its "
                 "experts read in one piece and, where memory runs short, at "
                 "fewer bits - the better one to run several models at once, "
                 "each with less memory\n"
                 "  2  the original GGUF (%.1f GB): opened as it is, one file "
                 "other programs (llama.cpp and the like) read too\n",
                 m->name, mem, jgb, m->gguf_gb);
    else
        snprintf(out, len,
                 "%s does not fit whole in this machine's memory (%.0f GB): "
                 "part of it is read from the disk while it answers, and "
                 "there the converted file is faster - the same answers from "
                 "both:\n"
                 "  1  the converted file (.jns, %.1f GB), recommended: its "
                 "experts read in one piece and, where memory runs short, at "
                 "fewer bits\n"
                 "  2  the original GGUF (%.1f GB): opened as it is, one file "
                 "other programs (llama.cpp and the like) read too; slower "
                 "here\n",
                 m->name, mem, jgb, m->gguf_gb);
}

static int file_here(const char *path)
{
    struct stat st;
    return stat(path, &st) == 0 && S_ISREG(st.st_mode);
}

int janas_catalog_here(const struct janas_model_entry *m, const char *dir,
                       char *path, size_t len)
{
    snprintf(path, len, "%s/%s", dir, m->out);
    if (file_here(path))
        return 1;
    if (m->parts[0]) {
        const char *base = strrchr(m->parts[0], '/');
        snprintf(path, len, "%s/%s", dir, base ? base + 1 : m->parts[0]);
        if (file_here(path))
            return 2;
    }
    path[0] = 0;
    return 0;
}
