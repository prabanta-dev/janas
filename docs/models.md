# Getting a model

**The short way: `janas-get`.** One command downloads a model already converted, from the project's own repositories on Hugging Face ([prabanta-dev](https://huggingface.co/prabanta-dev)), with its prediction file (an MTP block, Gemma 4's assistant, or for Qwen3-4B the small Qwen3-0.6B that guesses its tokens), which the chat then finds by itself, and checks the SHA-256 of every file against [MODELS.md](../MODELS.md). The models go to `~/.local/share/janas/models`, or wherever `JANAS_MODELS` or `--dir` says:

```sh
bin/x86_64-linux/janas-get list                  # the models it knows
bin/x86_64-linux/janas-get gemma-4-e4b           # into ~/.local/share/janas/models
bin/x86_64-linux/janas-chat ~/.local/share/janas/models/gemma-4-e4b-it-q4km.jns
```

After installing a new release, `janas-get --check` says whether the catalog's models in the folder are still its files (a release may bring a model's file made otherwise, by a changed converter or a replaced original): each one up to date, or to be updated, with exit status 1 when some are not. It reads every file whole, some seconds a GB. `janas-get --update` replaces those that differ, or `janas-get --update <model>` that one alone; the old file is set aside meanwhile and comes back if the new one cannot be had.

A download stopped halfway resumes where it stopped, and a file already there is checked rather than fetched again. `--from-gguf` takes the other way: the original GGUF the catalog names, downloaded and converted on your machine to the very same fingerprints (the GGUF goes once converted, `--keep` keeps it); `janas-get` takes it by itself where a converted file is not on Hugging Face. Any other file: `janas-get hf:<owner>/<repo>/<file.jns|file.gguf>`, checked against the SHA-256 Hugging Face lists for it. Behind a proxy, `janas-get` takes it from the environment as curl does: `https_proxy` or `HTTPS_PROXY` (and `http_proxy` for plain http, `all_proxy` otherwise), an `http://[user:password@]host[:port]` one, and `no_proxy` for the names reached directly; Janas's services and the chat's MCP servers go through it too. The memory column of `janas-get list` is the smallest machine each model is meant for. The rest of this section is the same by hand.

Janas-LLM reads its own format, `.jns`, converted from a **Q4_K_M** GGUF (Q3_K, IQ3_S, IQ4_NL, IQ4_XS, Q4_0, Q4_1 and Q5_1 convert too, and so do unsloth's "UD" files made of them and the "MXFP4_MOE" files, whose experts are MXFP4; IQ2 and IQ1 types too, as in NVIDIA's Nemotron 3.5 Bolt file). Keep both in `models/` next to the sources — the tools take a path, so anywhere works, but that is where these examples put them, and where the project keeps its own.

| Model | GGUF converted here | GGUF | `.jns` | Memory it likes |
|---|---|---|---|---|
| **Qwen3-Next-80B-A3B-Instruct** — most of this engine was measured on it | [Qwen](https://huggingface.co/Qwen/Qwen3-Next-80B-A3B-Instruct-GGUF) | 48.4 GB | 48.4 GB | 32 GB |
| **Qwen3.6-35B-A3B** — the easiest to start with | [bartowski](https://huggingface.co/bartowski/Qwen_Qwen3.6-35B-A3B-GGUF) | 22.3 GB | 22.3 GB | 16-32 GB |
| **Qwen3-Coder-Next** | [Qwen](https://huggingface.co/Qwen/Qwen3-Coder-Next-GGUF) | 48.4 GB | 48.4 GB | 32 GB |
| **PrismML Ternary-Bonsai-2-27B** (`bonsai-2-27b`, with Qwen3.8-27B's MTP block) — Qwen3.8-27B with ternary weights (-1, 0, +1), 1.75 bits each; converted with `gguf2jns --panels`, the same trits in panels of eight rows; Apache 2.0 | [PrismML](https://huggingface.co/prism-ml/Ternary-Bonsai-2-27B-gguf) | 5.9 GB | 5.9 GB | 8 GB |
| **PrismML Ternary-Bonsai-2.5-27B** (`bonsai-2.5-27b`, with its own MTP block inside the file) — Bonsai's agentic release, the same format; Apache 2.0 | [PrismML](https://huggingface.co/prism-ml/Ternary-Bonsai-2.5-27B-GGUF) | 6.2 GB | 6.2 GB | 8 GB |
| **Thinking Machines Inkling-2-Mini** (`inkling-2-mini`) — 26.4B parameters, 3.4B active, its middle twelve layers run three times; text only here (its pictures not yet); Apache 2.0 with Thinking Machines' Model Acceptable Use Policy | [unsloth](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF) | 16.6 GB | 18.3 GB | 16-32 GB |
| **NVIDIA Nemotron-3.5-Bolt-74B-A9B** (`nemotron-3.5-bolt-74b`) — Mamba-2 layers and a mixture whose experts NVIDIA trained at two bits; under NVIDIA's OpenMDW-1.1 | [NVIDIA](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB-GGUF) | 22.0 GB | 22.0 GB | 32 GB |
| **DeepSeek-V4-Flash** (`deepseek-v4-flash`, with its MTP block) — 284B parameters, 13B active; converted from DeepSeek's own checkpoint by `hf2jns_ds4 hf:deepseek-ai/DeepSeek-V4-Flash deepseek-v4-flash.jns`, which reads it from Hugging Face and writes only the JNS; MIT | [DeepSeek](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash) (safetensors, 160 GB) | — | 155.5 GB | 32 GB and more |
| **Qwen3-Coder-30B-A3B-Instruct** (`qwen3-coder-30b-a3b`) — for code completion in the editor ([docs/code-completion.md](code-completion.md)) | [unsloth](https://huggingface.co/unsloth/Qwen3-Coder-30B-A3B-Instruct-GGUF) | 18.6 GB | 18.6 GB | 32 GB, to keep it whole in memory |
| **Qwen3-30B-A3B** | [Qwen](https://huggingface.co/Qwen/Qwen3-30B-A3B-GGUF) | 18.6 GB | 18.6 GB | 16 GB |
| **Qwen3-30B-A3B with an importance matrix** (`qwen3-30b-a3b-imatrix`) — bartowski's Q4_K_M: the nearest to Qwen's own Q8_0 of the three here (400 tokens: code 388, Italian 367, against 376 and 335 for the Q4_K_M above), 8-10% slower held in memory: it keeps more matrices in Q6_K | [bartowski](https://huggingface.co/bartowski/Qwen_Qwen3-30B-A3B-GGUF) | 18.6 GB | 18.6 GB | 16 GB |
| **Qwen3-30B-A3B in three bits** (`qwen3-30b-a3b-q3`) — unsloth's dynamic UD-Q3_K_XL: against Qwen's own Q8_0 it agrees more often than the Q4_K_M above (400 tokens: code 386 against 376, Italian 360 against 335), with 27% fewer bytes of experts; with the expert cache held at 2 GiB on this 32 GB machine, 19.8 tokens/s against 13.6; held whole in memory, as fast (32.0-32.2 tokens/s against 32.1-32.2) | [unsloth](https://huggingface.co/unsloth/Qwen3-30B-A3B-GGUF) | 13.8 GB | 13.8 GB | 8-16 GB |
| **Qwen3.5-9B** — dense; its prediction block from the checkpoint ([MODELS.md](../MODELS.md#the-fingerprints)) | [unsloth](https://huggingface.co/unsloth/Qwen3.5-9B-GGUF) | 5.7 GB | 5.7 GB | 16 GB |
| **Qwen3.5-2B** — dense, small and quick; a prediction block too | [unsloth](https://huggingface.co/unsloth/Qwen3.5-2B-GGUF) | 1.3 GB | 1.3 GB | 8 GB |
| **Qwen3.5-4B** (`qwen3.5-4b`) — dense, unsloth's Q4_K_M | [unsloth](https://huggingface.co/unsloth/Qwen3.5-4B-GGUF) | 2.7 GB | 2.7 GB | 8 GB |
| **NVIDIA Nemotron-3.5-Bolt-E4B** (`nemotron-3.5-bolt-e4b`) — NVIDIA's post-training of Gemma-4-E4B-it, unsloth's UD-Q4_K_XL; under NVIDIA's OpenMDW-1.1 | [unsloth](https://huggingface.co/unsloth/NVIDIA-Nemotron-3.5-Bolt-E4B-GGUF) | 5.1 GB | 5.1 GB | 8 GB |
| **Gemma-4-31B-it** (`gemma-4-31b`) — dense, unsloth's Q4_K_M: it wants the memory to hold all of it | [unsloth](https://huggingface.co/unsloth/gemma-4-31B-it-GGUF) | 18.3 GB | 18.3 GB | 32 GB |
| **Qwen3-4B** — dense, and the smallest here that answers well; its drafts from AngelSlim's EAGLE-3 head (0.13 GB) | [Qwen](https://huggingface.co/Qwen/Qwen3-4B-GGUF) | 2.5 GB | 2.6 GB | 8 GB |
| **Qwen3-4B with an importance matrix** (`qwen3-4b-imatrix`) — bartowski's Q4_K_M, the same weight types and size as Qwen's: against Qwen's own Q8_0 (400 tokens) code 381 against 364, Italian 351 against 329, at the same speed | [bartowski](https://huggingface.co/bartowski/Qwen_Qwen3-4B-GGUF) | 2.5 GB | 2.5 GB | 8 GB |
| **ZAYA1.5-8B-Diffusion** (`zaya1.5-8b`) — Zyphra's mixture of 16 experts a layer, one taken a token (8.8 billion weights, 1.3 active), Zyphra's own Q4_K_M; its decoding by diffusion with the draft heads converted apart (`hf2jns_zaya`), asked for with `--mtp` | [Zyphra](https://huggingface.co/Zyphra/ZAYA1.5-8B-Diffusion-GGUF) | 5.6 GB | 5.6 GB | 8 GB |
| **Mellum2.1-12B-A2.5B-Thinking** (`mellum2.1-12b`) — JetBrains' mixture for code, 64 experts a layer, 8 taken a token (12 billion weights, 2.5 active), JetBrains' own Q4_K_M with the MTP block in the file: its drafts come with it; reasons when asked to, calls tools | [JetBrains](https://huggingface.co/JetBrains/Mellum2.1-12B-A2.5B-Thinking-GGUF) | 8.3 GB | 9.4 GB | 16 GB |
| **Aion-1.0-Instruct-2.3B** (`aion-1.0-2.3b`) — Microsoft's small dense model for summaries, rewriting and chat, Xylolabs' Q4_K_M; most of its layers look at the last 2,048 positions only; calls tools | [Xylolabs](https://huggingface.co/Xylolabs/Aion-1.0-Instruct-2.3B-GGUF) | 1.6 GB | 1.6 GB | 4 GB |
| **Gemma-3-4b** (`gemma-3-4b`) — Google's Gemma 3, text and pictures (its encoder, `gemma-3-4b-q4km.vision.jns`, is in the same repository: put it beside the model); Gemma Terms of Use | [ggml-org](https://huggingface.co/ggml-org/gemma-3-4b-it-GGUF) | 2.5 GB | 2.5 GB | 8 GB |
| **Gemma-3-1b** (`gemma-3-1b`) — the smallest Gemma 3 with a chat template, text alone; Gemma Terms of Use | [ggml-org](https://huggingface.co/ggml-org/gemma-3-1b-it-GGUF) | 0.8 GB | 0.8 GB | 4 GB |
| **Phi-4-mini** (`phi-4-mini`) — Microsoft's small model, with tool calls: 3.8 billion weights; MIT | [Unsloth](https://huggingface.co/unsloth/Phi-4-mini-instruct-GGUF) | 2.5 GB | 2.5 GB | 8 GB |
| **gpt-oss-20b** (`gpt-oss-20b`) — OpenAI's open-weight model, a mixture of 32 experts a layer (4 a token), with reasoning at three efforts and tool calls: 21 billion weights, some 3.6 a token; its experts in MXFP4 as OpenAI released them; Apache 2.0 | [ggml-org](https://huggingface.co/ggml-org/gpt-oss-20b-GGUF) | 12.1 GB | 13.3 GB | 16 GB |
| **Dory2.0-4B** (`dory-2.0-4b`) — NVIDIA's Nemotron Labs model that runs its middle layers one to four times (`--loops`), with reasoning and tool calls: 4 billion weights, NVIDIA's own BF16 file; OpenMDW-1.1 | [NVIDIA](https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-GGUF) | 8.2 GB | 8.2 GB | 16 GB |
| **GLM-4.7-Flash** (`glm-4.7-flash`) — Z.ai's mixture with reasoning and tool calls, 64 experts a layer of which 4 are taken a token (30 billion weights, some 3 active), Unsloth's Q4_K_M; MIT | [Unsloth](https://huggingface.co/unsloth/GLM-4.7-Flash-GGUF) | 18.3 GB | 18.3 GB | 16 GB |
| **Flint Preview** (`flint`) — Recursive's mixture for coding agents, with reasoning and tool calls: 256 experts a layer of which 6 are taken a token (39.8 billion weights, some 2.5 active), Unsloth's three-bit Q3_K_XL; Apache 2.0 | [Unsloth](https://huggingface.co/unsloth/flint-GGUF) | 18.5 GB | 18.5 GB | 16 GB |
| **Hy-MT2-30B-A3B** (`hy-mt2-30b-a3b`) — Tencent's mixture for translation between languages, 128 experts a layer of which 8 are taken a token (30 billion weights, some 3 active), Tencent's own Q4_K_M; Apache 2.0 | [Tencent](https://huggingface.co/tencent/Hy-MT2-30B-A3B-GGUF) | 18.2 GB | 18.2 GB | 16 GB |
| **Ling 3.0 tiny** (`ling-3.0-tiny`) — Ant Group's small mixture, 128 experts a layer of which 8 are taken a token (7.9 billion weights, some 1.3 active), recurrent layers beside an attention from a latent, Ant Group's own Q4_K_M; reasons on request, calls tools; MIT | [Ant Group](https://huggingface.co/inclusionAI/Ling-3.0-tiny-GGUF) | 4.8 GB | 4.8 GB | 8 GB |
| **Granite 4.2 30B** (`granite-4.2-30b`) — IBM's large dense model, 64 layers, IBM's own Q4_K_M; reasons on request, calls tools; Apache 2.0 | [IBM](https://huggingface.co/ibm-granite/granite-4.2-30b-GGUF) | 17.7 GB | 17.7 GB | 32 GB |
| **Granite 4.2 8B** (`granite-4.2-8b`) — IBM's dense model, IBM's own Q4_K_M; reasons on request, calls tools; Apache 2.0 | [IBM](https://huggingface.co/ibm-granite/granite-4.2-8b-GGUF) | 5.3 GB | 5.3 GB | 8 GB |
| **Granite 4.2 3B** (`granite-4.2-3b`) — its small sibling, the same reasoning, tools and licence | [IBM](https://huggingface.co/ibm-granite/granite-4.2-3b-GGUF) | 2.2 GB | 2.2 GB | 4 GB |
| **LFM2.5-24B-A2B** (`lfm2.5-24b-a2b`) — Liquid AI's mixture, 64 experts a layer of which 4 are taken a token (24 billion weights, some 2 active), with short convolutions in 30 of its 40 layers, Liquid's own Q4_K_M; always reasons before it answers, calls tools; under Liquid's LFM Open License v1.0 (commercial use only under 10 million dollars of yearly revenue) | [Liquid AI](https://huggingface.co/LiquidAI/LFM2.5-24B-A2B-GGUF) | 14.5 GB | 14.5 GB | 16 GB |
| **LFM2.5-2.6B** (`lfm2.5-2.6b`) — its small dense sibling, short convolutions in 22 of 30 layers, Liquid's own Q4_K_M; the same reasoning, tools and licence | [Liquid AI](https://huggingface.co/LiquidAI/LFM2.5-2.6B-GGUF) | 1.7 GB | 1.7 GB | 4 GB |
| **LFM3-1.7B** (`lfm3-1.7b`) — Liquid AI's small model, short convolutions with a state in 13 of its 24 layers and attention in the others, Liquid's own Q4_K_M; reasons before it answers unless told not to, calls tools; under Liquid's LFM Open License v1.0 (commercial use only under 10 million dollars of yearly revenue) | [Liquid AI](https://huggingface.co/LiquidAI/LFM3-1.7B-GGUF) | 1.1 GB | 1.1 GB | 4 GB |
| **Hy-MT3-7B** (`hy-mt3-7b`) — Tencent's dense model for translation between languages (7.5 billion weights), Tencent's own Q4_K_M; it translates what it is given: no reasoning, no tools | [Tencent](https://huggingface.co/tencent/Hy-MT3-7B-GGUF) | 5.2 GB | 5.2 GB | 8 GB |
| **Hy-MT2-7B** (`hy-mt2-7b`) — the version before it, the same size and use, Tencent's own Q4_K_M | [Tencent](https://huggingface.co/tencent/Hy-MT2-7B-GGUF) | 4.6 GB | 4.6 GB | 8 GB |
| **K2-Horizon-MoVA-36B-A4B** (`k2-horizon-mova-36b-a4b`) — IFM's mixture, 100 experts a layer of which 8 are taken a token, the attention's values routed too among 64 experts a layer (37 billion weights, some 4 active), IFM's own Q4_K_M; reasons at three levels or not at all, calls tools | [IFM](https://huggingface.co/IFM/K2-Horizon-MoVA-36B-A4B-GGUF) | 22.4 GB | 22.4 GB | 16 GB |
| **K2-Horizon-3.7B** (`k2-horizon-3.7b`) — IFM's dense model (5.1 billion weights with its vocabulary of 250,624 tokens), IFM's own Q4_K_M; reasons at three levels (high, medium, low) or not at all, and calls tools in its own notation | [IFM](https://huggingface.co/IFM/K2-Horizon-3.7B-GGUF) | 3.2 GB | 3.2 GB | 8 GB |
| **K2-Horizon-7B** (`k2-horizon-7b`) — its larger sibling (9 billion weights), IFM's own Q4_K_M; the same reasoning and tools | [IFM](https://huggingface.co/IFM/K2-Horizon-7B-GGUF) | 5.6 GB | 5.6 GB | 12 GB |
| **Spark-X2.6-4B** (`spark-x2.6-4b`) — XHToken's dense model (4.4 billion weights) with a window of 512 positions in three layers of four, XHToken's own Q4_K_M; reasons before it answers when asked to, and calls tools in its own notation | [XHToken](https://huggingface.co/XHToken/Spark-X2.6-4B-GGUF) | 3.5 GB | 3.5 GB | 8 GB |
| **MiniCPM5-2B** (`minicpm5-2b`) — OpenBMB's small dense model (2.6 billion weights), OpenBMB's own Q4_K_M; reasons before it answers when asked to, and calls tools in MiniCPM5's notation | [OpenBMB](https://huggingface.co/openbmb/MiniCPM5-2B-GGUF) | 1.6 GB | 1.6 GB | 4 GB |
| **MiniCPM5-15B-A2.5B** (`minicpm5-15b-a2.5b`) — OpenBMB's mixture of 160 experts a layer, 16 taken a token beside a shared one (15 billion weights, 2.5 active), OpenBMB's own Q4_K_M; reasons before it answers when asked to, and calls tools in its own notation | [OpenBMB](https://huggingface.co/openbmb/MiniCPM5-15B-A2.5B-GGUF) | 9.1 GB | 9.1 GB | 16 GB |
| **Nanbeige4.3-3B** (`nanbeige4.3-3b`) — dense, Nanbeige's own Q4_K_M: 22 layers that the model runs twice over, so a token reads its weights twice; reasons before it answers unless told not to, and calls tools | [Nanbeige](https://huggingface.co/Nanbeige/Nanbeige4.3-3B-GGUF) | 2.8 GB | 2.8 GB | 8 GB |
| **Qwen2.5-1.5B-Instruct** (`qwen2.5-1.5b`) — dense, the Qwen team's own Q4_K_M; the other Qwen2.5 sizes (3B, 7B, 14B, 32B, 72B) run from their GGUF files, the 3B checked here | [Qwen](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF) | 1.1 GB | 1.1 GB | 4 GB |
| **Qwen2.5-0.5B-Instruct** (`qwen2.5-0.5b`) — dense, the Qwen team's own Q4_K_M; 896 wide, the first here whose width is no multiple of 256 | [Qwen](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF) | 0.5 GB | 0.5 GB | 2 GB |
| **Qwen3-0.6B** — not to talk to: to draft for a dense one (`--draft`) | [unsloth](https://huggingface.co/unsloth/Qwen3-0.6B-GGUF) | 0.40 GB | 0.40 GB | with the model above |
| **Qwen3-Embedding-0.6B** — not to talk to: for embeddings (`janas-server --embedding-model`); published in Q8_0 and converted as it is | [Qwen](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B-GGUF) | 0.64 GB | 0.64 GB | beside the chat model |

Qwen3 has other dense models - 1.7B, 8B, 14B, 32B - which declare the same architecture as the 4B and so should convert and run the same way. **None of them has been tried here**, and until one is, that is a reading of the file and not a claim. (Qwen3-30B-A3B is not one of them: the number is close but it is a mixture of experts, with an architecture of its own.)

Any other Q4_K_M of the same models converts and runs just as well, including the "dynamic" ones that give different tensors different types: the engine reads Q4_K, Q5_K, Q6_K and Q8_0, and refuses a file carrying anything else rather than guessing. The four above are the files the numbers in this repository were measured on, and the ones [MODELS.md](../MODELS.md) gives fingerprints for, so that a converted file can be checked against the one measured here without downloading anything.

All four models are published under the Apache 2.0 licence by Alibaba Cloud, and quantized into GGUF by them or by the people above. Their licence is theirs, not this project's: [MODELS.md](../MODELS.md) says what that means if you pass a converted file on to somebody else.

**Or open the GGUF as it is.** Janas-LLM also opens a `.gguf` directly, read as the `.jns` the converter would write from it, without writing it: a model kept for other programs too then takes its space once, and `janas-chat`, `janas-server` and the model lists take the `.gguf` beside the `.jns` files (a split model by its first part). The answers are the same: Qwen3.6-35B-A3B's GGUF gave the same logits to the bit as its `.jns` read at six bits, and Qwen3-4B's and Qwen3.5-9B's as the files `gguf2jns` writes from them. Two things stay the `.jns`'s. An expert lies in three places of a GGUF and in one of a `.jns`, so where the experts are read from the disk while a reply is written, a GGUF writes it some 10% slower (Qwen3.6-35B-A3B on the CPU with an expert cache of 3 GiB: 22.7-23.1 tokens/s against 25.4-25.6; a prompt's blocks and experts held in memory at the same speed). And only a `.jns` has its experts' down matrix in bit planes, which a machine short of memory reads at four bits or two (below). So: the GGUF where the memory holds the model or one file must serve several programs; the converted file where the memory is short, or where several models will run at once, each with less memory. `janas-get <model> --gguf` downloads the catalog's GGUF and keeps it as the model (checked against its SHA-256, nothing converted; a prediction file of its own comes converted, a block inside the GGUF is read from it), `--jns` the converted file; given neither, in a terminal, where the model fits whole in this machine's memory, it asks which, saying the difference - and so do `janas-chat` and `janas-bench` when they offer to download a model, and Brebus's Get. A GGUF that keeps an MTP block as its last block (unsloth's Qwen4) gives the engine that block too, as the file the converter writes beside the model: unsloth's UD-IQ1_M Qwen4-35B-A3B, opened from its two GGUF parts, drafted with its own block read from them exactly as with the converted block file (the same tokens, 29 of 34 drafts accepted either way, 27.8 tokens/s against 20.8 without drafts, CPU only).

**Download.** Nothing needs installing — one file, resumable:

```sh
mkdir -p models/gguf && cd models/gguf
curl -L -C - -O \
  https://huggingface.co/bartowski/Qwen_Qwen3.6-35B-A3B-GGUF/resolve/main/Qwen_Qwen3.6-35B-A3B-Q4_K_M.gguf
cd ../..
```

With `pip install huggingface_hub` you can instead fetch a whole quantization, which is handier when it is split into several files, as Qwen3-Coder-Next is:

```sh
huggingface-cli download Qwen/Qwen3-Coder-Next-GGUF \
    --include "Qwen3-Coder-Next-Q4_K_M/*" --local-dir models/gguf
```

**Convert**, with the converter the build made (nothing else to install). With a model split into several files, give the first one and the rest is found:

```sh
bin/x86_64-linux/gguf2jns models/gguf/Qwen_Qwen3.6-35B-A3B-Q4_K_M.gguf \
    models/qwen3.6-35b-a3b-flat.jns
```

It says what it is doing, and refuses a model it does not know with a clear message rather than half a conversion.

**Cut the experts into bit planes.** Worth it on any machine that cannot hold all the experts in memory, which is the case this engine is built for: the down matrix is stored as three planes of two bits, so the engine can read four bits of it, or two, instead of six, and decide which when the model is opened. Nothing is lost — all three planes give the weights the file came with, bit for bit. This is the form the models here are kept in:

```sh
bin/x86_64-linux/jns_planes models/qwen3.6-35b-a3b-flat.jns \
    models/qwen3.6-35b-a3b.jns
rm models/qwen3.6-35b-a3b-flat.jns
```

Afterwards:

```sh
bin/x86_64-linux/jns_check models/qwen3.6-35b-a3b.jns            # what is inside
bin/x86_64-linux/jns_check models/qwen3.6-35b-a3b.jns --verify   # and the checksums
```

Both steps are deterministic, so the file can be checked against the fingerprints in [MODELS.md](../MODELS.md).

Room needed: three copies of the model at the worst moment — the GGUF, the converted file and the one with the planes — so about 145 GB for the largest. The flat file goes as soon as the planes are written, and the GGUF can go too, though keeping it saves the download the day a new version of the converter is worth running.

**The vision encoder** (Qwen3.5 and Gemma 4: E2B, E4B, 12B and 26B-A4B; pictures in janas-chat with `/image`, in janas-server's messages, `janas_llm_chat_image` in the library). Like the MTP block it comes from the original checkpoint, which `hf2jns_vision` reads from the directory a download from Hugging Face makes (`config.json`, `preprocessor_config.json` or `processor_config.json`, and the safetensors; of Gemma's checkpoint, which holds the whole model, only the vision tower is read):

```
bin/x86_64-linux/hf2jns_vision models/hf/Qwen/Qwen3.5-0.8B \
    models/jns/qwen3.5-0.8b.vision.jns
bin/x86_64-linux/hf2jns_vision models/hf/google/gemma-4-E2B-it \
    models/jns/gemma-4-e2b-it.vision.jns
```

Gemma 3's encoder (4B and larger) comes from the `mmproj` file beside its GGUF instead, by `mmproj2jns`, as Muse-Glimmer's and Pixtral's do:

```
bin/x86_64-linux/mmproj2jns mmproj-model-f16.gguf models/jns/gemma-3-4b-q4km.vision.jns
```

It is 852 MB, its matrices in half precision as the file has them; a picture is stretched to the model's square of 896 pixels with Pillow's bilinear filter, as the model's own processor does, and becomes 256 tokens, which see one another in the language model. Against llama.cpp's encoder on two pictures of that size, the least cosine of a token is 0.99997 (llama.cpp keeps a picture's proportions and pads it to the square: on pictures of another shape the two engines show the model different pixels).

The engine finds it beside the model: the `.vision.jns` whose name is the longest beginning of the model's (`qwen3.5-0.8b.vision.jns` serves `qwen3.5-0.8b-q4km.jns` and every other quantization of it). For Qwen3.5-0.8B it is 202 MB, its matrices kept in bfloat16 as the checkpoint has them. Its output against llama.cpp's (an mmproj made from the same checkpoint): cosine 0.999997 on average. Gemma 4 E2B's is 338 MB; a picture is made at most 280 tokens, as its processor does, and its output against llama.cpp's is at a cosine of 0.999999 on average, 0.99999 at worst, on pictures of 256 and 252 tokens. E4B is converted the same way and answers the same questions about the same pictures. The 26B-A4B too (1.1 GB, 27 blocks; cosine 0.999998 on average against llama.cpp): in its language model a picture's tokens see one another, the later ones too, so the engine, finding its encoder beside it, reads prompts in blocks that hold a picture whole (320 tokens). The 12B's has no blocks - a patch of 48x48 pixels normed, through one dense layer, plus its positions - 100 MB, at a cosine of 1.000000 against llama.cpp's, its pictures attended both ways as the 26B's.

**Speech to text: Whisper** (`janas-server --speech-model`, `janas_llm_speech_*` in the library). OpenAI's models from their Hugging Face checkpoints (`openai/whisper-small`, `openai/whisper-large-v3-turbo` and the others: `config.json`, `generation_config.json`, `preprocessor_config.json`, `tokenizer.json` and the safetensors), converted by `hf2jns_whisper`:

```sh
bin/x86_64-linux/hf2jns_whisper models/hf/openai/whisper-small \
    models/jns/whisper-small.jns
```

The matrices are kept in half precision, as OpenAI released them (the checkpoints' floats are their exact copies), laid out as the engine reads them; whisper-small is 489 MB. Against whisper.cpp on the same weights and the same sound, the logits of every token of a transcription agree to a cosine of 1.000000 on average, 0.999996 at worst (whisper.cpp without its half-precision flash attention, which alone takes it to 0.99996), and the spectrograms are the same. On John F. Kennedy's 11 seconds, whisper-large-v3 (whose 128 mel filters `hf2jns_whisper` computes as librosa does, to the bit of whisper.cpp's), large-v3-turbo and small.en at a cosine of 0.999991, 0.999933 and 0.999990 on average, the most likely token the same at all of their 29, 30 and 28 positions; the tokenizer splits text as Hugging Face's does. The transcription goes window by window as OpenAI's does (language found, timestamps, temperatures raised where the text loops or is unlikely, silence skipped). A recording has no length limit: one whose decoded sound would take more than a quarter of the memory free is not kept whole but decoded again from its bytes for each pass over it (the spectrogram's largest value, the voice activity, the windows, the speakers), a few seconds of it in memory at a time, and gives the same result (`JANAS_SPEECH_STREAM=1` reads every recording so, `=0` none).

**Voice activity detection: Silero VAD** (chunking a recording, `chunking_strategy` in janas-server, `chunking` in the library), from its ONNX model (`onnx-community/silero-vad`, MIT, 2.2 MB), converted by `silero2jns` into a file beside the speech model, where it is found by itself:

```sh
bin/x86_64-linux/silero2jns models/hf/onnx-community/silero-vad/onnx/model.onnx \
    models/jns/silero-vad.jns
```

The weights of its 16 kHz model in single precision as the ONNX file holds them (read by Janas's own protobuf reader); its probability of speech in each 32 ms agrees with onnxruntime's on the same file to 1.7e-6 over 46 seconds of speech.

**Speaker embeddings: WeSpeaker ResNet34-LM** (who speaks when: `diarized_json` in janas-server, `diarize` in the library), from its ONNX model (`Wespeaker/wespeaker-voxceleb-resnet34-LM`, by the WeSpeaker project, trained on VoxCeleb2, CC-BY-4.0: credit to WeSpeaker, https://github.com/wenet-e2e/wespeaker), converted by `wespeaker2jns` into a file beside the speech model:

```sh
bin/x86_64-linux/wespeaker2jns models/hf/Wespeaker/wespeaker-voxceleb-resnet34-LM/voxceleb_resnet34_LM.onnx \
    models/jns/wespeaker-resnet34.jns
```

Its convolutions in half precision (13 MB); on the same filter banks its embedding agrees with onnxruntime's to a cosine of 0.9999993, and Janas's filter banks with Kaldi's (kaldi-native-fbank) to 1.6e-4.

**The multi-token prediction block** (Qwen3-Next and the dense Qwen3.5; optional, faster replies). Its own model carries it, GGUF files leave it out, so it comes from the original checkpoint. `hf2jns_mtp` can read just the block's tensors from Hugging Face, with range requests, instead of the shards that hold them:

```sh
bin/x86_64-linux/hf2jns_mtp models/qwen3-next.jns \
    hf:Qwen/Qwen3-Next-80B-A3B-Instruct models/qwen3-next-mtp.jns
```

For the dense Qwen3.5-9B that is 487 MB instead of 14 GB of shards, in under a minute. It also takes the shards themselves, when you have them on disk (`hf2jns_mtp <model.jns> <shard>... <out.jns>`). Qwen3.6-35B-A3B needs none of this: its GGUF keeps the block.

Qwen3.8-Flash-Next's block comes in a GGUF file of its own, which unsloth publishes beside its quantizations of the model ([`unsloth/Qwen3.8-Flash-Next-GGUF`](https://huggingface.co/unsloth/Qwen3.8-Flash-Next-GGUF), folder `MTP`). `hf2jns_mtp` copies the block as it is, in its own types, and leaves out the file's token embeddings and output head - the engine takes the model's own:

```sh
bin/x86_64-linux/hf2jns_mtp models/qwen3.8-flash-next.jns \
    mtp-Qwen3.8-Flash-Next-Q4_K_M.gguf models/qwen3.8-flash-next-mtp.jns
```

From the Q4_K_M file (2.8 GB) that is 1.9 GB, the same bytes on every run.

A GGUF that keeps the block inside the model as its last block (unsloth's Qwen4-35B-A3B: `block_count` 41, `nextn_predict_layers` 1) needs no second step: `gguf2jns` writes the model with its first 40 blocks, as the files that keep the block apart have it, and the block beside it as `<model>-mtp.jns`, the same file `hf2jns_mtp` writes from a GGUF of the block alone. `--no-mtp` leaves the block out. In the chat, on one reply of 64 tokens to a question on bread, 72.5% of its drafts were kept greedy and 80.5% sampled as the chat samples, and the reply was the one written without them.

**LookAtMyQuant's Qwen4-35B-A3B.** [LookAtMyQuant](https://github.com/ShinMegamiBoson/lookatmyquant) (MIT) quantizes every matrix in a rotated basis with a format of its own: trellis codes of 2 to 4 bits, Lloyd-Max levels of 4 to 8, NVFP4, the embedding and the output head split by the tokens' frequency. Its two packs of Qwen4-35B-A3B, of 14.7 and 19.1 GB in memory, are in the catalog converted (`janas-get qwen4-35b-a3b-lamq-14.7`, `qwen4-35b-a3b-lamq-19.1`), or `lamq2jns <pack directory> <metadata> <out.jns>` converts a downloaded pack, the metadata (hyperparameters and tokenizer, which the pack lacks) from a Qwen4-35B-A3B JNS. Janas keeps every weight in its format and decodes it with its own code; the dense matrices and the head are turned into Q8_0 in their rotated basis when the model opens (`JANAS_LAMQ_FAST=0`: not). Measured on the development laptop (Core Ultra 9 185H, 32 GB), CPU only, against llama.cpp's Q8_0 of the same model on 512 tokens: the most likely token agrees at 455 (14.7 GB) and 472 (19.1 GB) positions of C and at 407 and 434 of Italian prose, where Janas's Q4_K_M (`qwen4-35b-a3b`) agrees at 480 and 428; `janas-bench` reads a prompt at 30-35 tokens/s and writes at 9.2-9.4 tokens/s, 12.0-13.0 with Qwen's MTP block (`--mtp qwen4-35b-a3b-gq4km-mtp-q8.jns`), slower than the Q4_K_M, whose experts' integer products are faster than the trellis's lookups. Each expert is kept at its own size, on the disk and in the expert cache: the 14.7 GB pack is held whole in 14.9 GB of memory and the 19.1 GB one in 19.3 GB (21.7 and 26.2 GB with their n-gram tables, which stay on the disk). Their products run on the GPU too, bit for bit with the CPU's (Vulkan, and Metal by the same shaders), and their matrices on the NPU; on the development laptop's integrated Arc and NPU neither beats the CPU, so the tuner keeps it.

**ISTA-DASLab's GSQ-RCO Qwen4-35B-A3B.** [GSQ-RCO](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF) chooses a GGUF type for each tensor under a budget of size (IQ1_M to IQ3_S for the experts, IQ4_XS to Q8_0 for the dense matrices); its IQ3_XXS build is in the catalog converted (`janas-get qwen4-35b-a3b-gsq`), with its n-gram table at Q8_0 and its own MTP block. Measured on the development laptop (Core Ultra 9 185H, 32 GB), CPU only, against llama.cpp's Q8_0 of the same model on four texts of 512 tokens: the most likely token agrees at 445 and 467 positions of C and 387 and 396 of Italian prose; `janas-bench` reads a prompt at 88 tokens/s and writes at 20.3, 27.6 with its MTP drafts (26.1 sampled), its experts 13.8 GB, nearly the Q4_K_M's speed in less than half its memory.

**unsloth's UD-IQ1_M Qwen4-35B-A3B.** unsloth's dynamic UD-IQ1_M (the experts' gate and up IQ1_M, about 1.75 bits per weight, their down IQ2_XXS) is in the catalog (`janas-get qwen4-35b-a3b-iq1m`), with Qwen's updated MTP block that its GGUF keeps inside: 21.9 GB on the disk, 10.8 GB in memory with its n-gram table left on the disk. Measured on the development laptop (Core Ultra 9 185H, 32 GB), CPU only, against llama.cpp's Q8_0 of the same model on four texts of 512 tokens: the most likely token agrees at 450 and 452 positions of C and 371 and 373 of Italian prose (GSQ-RCO's IQ3_XXS: 445 and 467, 387 and 396; Janas's Q4_K_M on the first of each: 480 and 428); `janas-bench` reads a prompt at 95 tokens/s and writes at 23.4, 32.3 with its MTP drafts (27.5 sampled).

Qwen4-35B-A3B now and then writes a word of another language in the middle of a sentence (a `工具` in an Italian reply). [qwen4-langfix](https://github.com/yi-sudo/qwen4-langfix) (Apache-2.0) corrects it with no new training: from the input of the model's output head it estimates which of 30 languages is being written and lowers the tokens of the scripts and words that language does not use. Janas reads its file as it is published, `langfix_v4.pt`, with `--langfix <file>` in `janas-chat`, `janas-server` and `janas-bench`, or `JANAS_LANGFIX=<file>` (only its tensors and numbers are read, nothing in the file is run). It applies to every row of logits, drafts' verifications too; on the development laptop, CPU only, it costs 2-3% of a reply's speed, and the token passes stay on the CPU (not the GPU's whole pass). Without the file the logits are the model's, bit for bit.

**Gemma 4** comes from unsloth's GGUF files, converted in one step, and so does its assistant (the `mtp-gemma-4-*.gguf` file beside the model, under 0.5 GB), which serves as the multi-token prediction file:

```sh
huggingface-cli download unsloth/gemma-4-E4B-it-GGUF \
    --include "gemma-4-E4B-it-Q4_K_M.gguf" "mtp-gemma-4-E4B-it.gguf" \
    --local-dir models/gguf
bin/x86_64-linux/gguf2jns models/gguf/gemma-4-E4B-it-Q4_K_M.gguf \
    models/gemma-4-e4b.jns
bin/x86_64-linux/gguf2jns models/gguf/mtp-gemma-4-E4B-it.gguf \
    models/gemma-4-e4b-mtp.jns
```

The same for E2B, the 12B (`gemma-4-12b-it-Q4_K_M.gguf`) and the 26B (`gemma-4-26B-A4B-it-UD-Q4_K_M.gguf`); the fingerprints are in [MODELS.md](../MODELS.md#the-fingerprints). E2B's per-layer table, half of its file, is read from the file a token at a time and never loaded: E2B ran here in 1.5 GB of memory, E4B in 3.1 GB.

**And chat:**

```sh
bin/x86_64-linux/janas-chat models/qwen3-next.jns --stats
bin/x86_64-linux/janas-chat models/gemma-4-e4b.jns --stats
```

The chat finds the multi-token prediction file by itself: of the `.jns` files beside the model, the one whose header fits it (an MTP block of the same architecture and width, or Gemma 4's assistant for a model that wide and with its vocabulary), and says which it took. `--mtp <file>` names one; `--no-mtp` goes without. `janas-server` does the same, and programs can ask for it with `janas_llm_find_mtp()`.

The first start reads the model's resident weights (a couple of GB) and then fills the expert cache in the background, while you read and type. Where the whole model fits in memory, the filling reads every expert, and from then on the disk is not read while the model answers. The second reply of a session is the one that shows the machine's real speed.

[INSTALL.md](../INSTALL.md) has the details, including the other distributions and what to do when the GPU is not found.
