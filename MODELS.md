# Models, and what may be done with them

Janas reads models; it does not carry them. This file says what the licence of a converted model is, and what this project will and will not redistribute.

## The engine's licence does not reach the weights

`tools/gguf2jns` turns a GGUF file into the `.jns` file the engine reads. The tool is under the GPL; **the file it writes is not**. A converted model is a derivative of the model, not of Janas, and it keeps the licence its author gave it. Running GPL software over someone's data does not make that data GPL, and nothing in this project claims otherwise.

The other way round matters too: a model's licence may forbid things the GPL would allow. The model decides what may be done with the model.

## What conversion changes, and what it does not

Converting a GGUF into `.jns` does not retrain, re-quantize or prune anything. It rewrites the same numbers in another order:

- one slot per (layer, expert), so the experts a token needs can be read from disk without reading anything else;
- the experts laid out by co-activation, so the reads fall near each other;
- the model's metadata carried over byte for byte;
- a resident tensor in MXFP4 (unsloth's Qwen3-Coder-Next files have their shared experts so) written as Q8_0, which holds each of its weights exactly: the same values in another encoding, at twice the bytes; routed experts in MXFP4 (the "MXFP4_MOE" files) stay as they are, the engine reads MXFP4;
- optionally (`tools/jns_planes`) the experts' down matrix cut into three planes of two bits, which is a reordering of the same bits: with all three planes the weights are the ones the file came with, to the last bit.

One thing changes when a model is opened, in memory and not in the file: an output head in BF16 or F16 (the "MXFP4_MOE" files keep theirs in BF16) is read as Q8_0, rewritten once as llama.cpp's quantization makes Q8_0: about half the bytes, and the head is read whole at every token. That is a re-quantization, and the model's description says so. Its cost, measured on noctrex's Qwen3.6-35B-A3B-MXFP4_MOE against llama.cpp on the same file, which keeps the head in BF16: 199 of 200 most likely tokens agree, mean logit difference 0.105, closer than a Q4_K_M file to its own llama.cpp, where nothing is re-quantized (196, 0.146).

Anyone redistributing a converted file has to say this, because the licences that allow redistribution (Apache 2.0 among them) require that a modified work state that it was modified.

## Converting twice gives the same file

`tools/gguf2jns` and `tools/jns_planes` are deterministic. The layout of the file follows from the sizes in the source, nothing is timed, drawn at random or read from the environment, and the weights are copied, never recomputed (an MXFP4 tensor's re-encoded as Q8_0, exactly). The same GGUF, converted on another machine, gives the same bytes. The converter was a Python script until 25 September 2026; the C one that took its place writes the very same bytes, and the fingerprints below hold for both.

That is what this project publishes about its models: the recipe, and the fingerprint of what the recipe produces — not forty gigabytes. Convert your own copy, compare, and you know you are running the file the numbers in this repository were measured on.

Not a claim, a measurement: four of the Qwen models below were converted again from their GGUF and compared, byte for byte, with the files this project runs, and so were the eight Gemma 4 files. All of them matched.

### The recipe

```sh
huggingface-cli download Qwen/Qwen3-30B-A3B-GGUF \
    --include "Qwen3-30B-A3B-Q4_K_M.gguf" --local-dir models/gguf
bin/x86_64-linux/gguf2jns models/gguf/Qwen3-30B-A3B-Q4_K_M.gguf \
    models/qwen3-30b-a3b-q4km-flat.jns
bin/x86_64-linux/jns_planes models/qwen3-30b-a3b-q4km-flat.jns \
    models/qwen3-30b-a3b-q4km.jns
sha256sum models/qwen3-30b-a3b-q4km.jns
```

On the development laptop (a mobile Core Ultra, the models on NVMe) the two steps cost 47 s and 104 s for the 18.6 GB model, 153 s and 194 s for the 48.4 GB one, with the Python converter: less than the download either way. The C one took 51 s for the 18.6 GB model on a busy machine - the disk sets the pace, not the language.

### The fingerprints

Every GGUF below was checked against the SHA-256 that Hugging Face publishes for it, so the chain from the model's own repository to the converted file is unbroken. The `-flat.jns` line is what `gguf2jns` writes (JNS version 2), the line after it what `jns_planes` writes from that (version 3), which is the form these models are kept in here.

**Qwen3-Next-80B-A3B-Instruct**, from [`Qwen/Qwen3-Next-80B-A3B-Instruct-GGUF`](https://huggingface.co/Qwen/Qwen3-Next-80B-A3B-Instruct-GGUF):

```
d103b2733ec1012a52d01edda66b7e5c24ae50508c9f99f5297ea459ef3c061a  Qwen3-Next-80B-A3B-Instruct-Q4_K_M.gguf
fa9a50dd910de4e78064ecff17aef43286694277eea3a89a57e9921ca2bfd2da  qwen3-next-80b-a3b-q4km-flat.jns   (gguf2jns)
fa3255c73106391e9cb5a97efd30f77a928fb4518d40060f795a8cff6656daed  qwen3-next-80b-a3b-q4km.jns   (jns_planes)
```

**Qwen3.6-35B-A3B**, from [`bartowski/Qwen_Qwen3.6-35B-A3B-GGUF`](https://huggingface.co/bartowski/Qwen_Qwen3.6-35B-A3B-GGUF):

```
b46fedd33e0bfb0cae308aa3c158d0a4b2c4a1d2185a1ed6f093cdaf39064772  Qwen_Qwen3.6-35B-A3B-Q4_K_M.gguf
31772037300f332d712f4ef8dd5e7251c7cd76cf6b9dab33b089394b7c079fb2  qwen3.6-35b-a3b-q4km-flat.jns   (gguf2jns)
8feaeb66d93593b9876b564ca3878f2a9252e46b8d4e2d06caa4e19d43dc6464  qwen3.6-35b-a3b-q4km.jns   (jns_planes)
```

**Qwen3-Coder-Next**, from [`Qwen/Qwen3-Coder-Next-GGUF`](https://huggingface.co/Qwen/Qwen3-Coder-Next-GGUF):

```
6bcfc9f9c37901eeb92172e2ab871224dab36a453d263bcb2547f737409534da  Qwen3-Coder-Next-Q4_K_M-00001-of-00004.gguf
817def0691ee9d08bf3dc4444be7aed29c9e52091e8fa9d97901ce7e7f6f01d3  Qwen3-Coder-Next-Q4_K_M-00002-of-00004.gguf
23aa634d47dca9b4ca3ea249384e6f01951b24c83cdc076f37f6f43d6c99883f  Qwen3-Coder-Next-Q4_K_M-00003-of-00004.gguf
249c768cc5f130dc731567d6edcbdacc48e14dec9e02c5dbe2b2185d2c5bdb2b  Qwen3-Coder-Next-Q4_K_M-00004-of-00004.gguf
5912d964247002473eff1811058b4ffadf7b9bb47ae336c486cdf2964de68382  qwen3-coder-next-q4km-flat.jns   (gguf2jns)
0276b0697a05075fec8ab076a757205537804ff41dd7e9dadace7c6993763563  qwen3-coder-next-q4km.jns   (jns_planes)
```

**Qwen3-Coder-30B-A3B-Instruct**, for code completion, from [`unsloth/Qwen3-Coder-30B-A3B-Instruct-GGUF`](https://huggingface.co/unsloth/Qwen3-Coder-30B-A3B-Instruct-GGUF):

```
fadc3e5f8d42bf7e894a785b05082e47daee4df26680389817e2093056f088ad  Qwen3-Coder-30B-A3B-Instruct-Q4_K_M.gguf
bee7d25509e911a195cbf05a157e69bb05a62d2241cca2c4fdcfef269dcb2bdd  qwen3-coder-30b-a3b-q4km.jns   (gguf2jns)
```

**Qwen2.5-1.5B-Instruct**, from [`Qwen/Qwen2.5-1.5B-Instruct-GGUF`](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF) (revision `91cad511`), dense, the first of the `qwen2` architecture here. Converted in one step.

```
6a1a2eb6d15622bf3c96857206351ba97e1af16c30d7a74ee38970e434e9407e  qwen2.5-1.5b-instruct-q4_k_m.gguf
9025ec47402d5569f23fb27d41683b6b9b18d0bcd030ced1d22325ac669805f8  qwen2.5-1.5b-instruct-q4km.jns   (gguf2jns)
```

**ZAYA1.5-8B-Diffusion**, from [`Zyphra/ZAYA1.5-8B-Diffusion-GGUF`](https://huggingface.co/Zyphra/ZAYA1.5-8B-Diffusion-GGUF) (revision `6f93f2b4`), a mixture of 16 experts a layer, the first of the `zaya1` architecture here. Converted in one step: the fused gate and up matrices of the experts become two. Its draft heads (the decoding by diffusion: `draft-heads.safetensors` of [`Zyphra/ZAYA1.5-8B-Diffusion`](https://huggingface.co/Zyphra/ZAYA1.5-8B-Diffusion), revision `78515d40`, SHA-256 `d221afbb…adfe83`) are converted apart by `hf2jns_zaya` into `zaya1.5-8b-diffusion-draft.jns` (0.79 GB, SHA-256 `51e4bdf5…518989`).

```
bc3200b06c84314d1cf08e03df7cd632cadee3c78572664b96a755ec3c87e0e1  Zaya1.5-8B-Diffusion-Q4_K_M.gguf
6ab830961ceb3ef4fe01a0bd822250227795094403b85a2b9d8e7f848735ad51  zaya1.5-8b-diffusion-q4km.jns   (gguf2jns)
```

**Mellum2.1-12B-A2.5B-Thinking**, from [`JetBrains/Mellum2.1-12B-A2.5B-Thinking-GGUF`](https://huggingface.co/JetBrains/Mellum2.1-12B-A2.5B-Thinking-GGUF) (revision `42f68c5f`, the file with the MTP block in it, under `mtp/`), a mixture of 64 experts a layer, the first of the `mellum` architecture here. Converted in one step; the experts, 896 wide, are written 1,024 wide, the rest zeros, so the JNS is larger than the GGUF.

```
51fe54045179ee755bcca8c18a7acdc2bc861203a67e129f20dcd80ff6fbaa4c  mtp/Mellum2.1-12B-A2.5B-Thinking-MTP-Q4_K_M.gguf
a72cb12ec740c6a64864159af66518206884c9b3038d1f2e323220d651644448  mellum2.1-12b-a2.5b-thinking-q4km.jns   (gguf2jns)
```

**Aion-1.0-Instruct-2.3B**, from [`Xylolabs/Aion-1.0-Instruct-2.3B-GGUF`](https://huggingface.co/Xylolabs/Aion-1.0-Instruct-2.3B-GGUF) (revision `3c9f5460`; Xylolabs' quantization of [`microsoft/Aion-1.0-Instruct-2.3B`](https://huggingface.co/microsoft/Aion-1.0-Instruct-2.3B), with an importance matrix), dense, the first of the `aion` architecture here. Converted in one step.

```
4bb0c30555404517bd96e5f22ea758adf8e09a4fe02fc69a22b88de563353a97  Aion-1.0-Instruct-2.3B-Q4_K_M.gguf
a078852eb64d15142e8c56ee8b6a66e7e6f5c091bab6342569b992540d4f1836  aion-1.0-instruct-2.3b-q4km.jns   (gguf2jns)
```

**K2-Horizon-3.7B** and **K2-Horizon-7B**, from [`IFM/K2-Horizon-3.7B-GGUF`](https://huggingface.co/IFM/K2-Horizon-3.7B-GGUF) (revision `74c97de3`) and [`IFM/K2-Horizon-7B-GGUF`](https://huggingface.co/IFM/K2-Horizon-7B-GGUF) (revision `e8af51bf`), dense, the first of the `k2-horizon` architecture here. Converted in one step each.

```
07773aed93890d4f5d08b421430000d5c8d73cefc74fbdc32e67d820f23207b2  K2-Horizon-4B-Q4_K_M.gguf
263bec021f2cc363a654760ceddef740c8b01910aefc3ae98bd492c370773ce1  k2-horizon-3.7b-q4km.jns   (gguf2jns)
eb89c15a0ae9712be2ee462bf43802de14200f20f93b73da6eb68c2ebdd28e4e  K2-Horizon-7B-Q4_K_M.gguf
bac8a712f0fe5561e6f62b6fce04ea5f3d1f23abeb47564017cf6bedbfef4f53  k2-horizon-7b-q4km.jns   (gguf2jns)
```

**Gemma-3-4b and Gemma-3-1b**, from [`ggml-org/gemma-3-4b-it-GGUF`](https://huggingface.co/ggml-org/gemma-3-4b-it-GGUF) (revision `d0976223`) and [`ggml-org/gemma-3-1b-it-GGUF`](https://huggingface.co/ggml-org/gemma-3-1b-it-GGUF) (revision `f9c28bcd`), their Q4_K_M files, the first of the `gemma3` architecture here; under the Gemma Terms of Use, passed on with the models. Each converted in one step; the 4B's picture encoder from the `mmproj` file of the same repository, by `mmproj2jns`.

```
882e8d2db44dc554fb0ea5077cb7e4bc49e7342a1f0da57901c0802ea21a0863  gemma-3-4b-it-Q4_K_M.gguf
59b8c2e8de7a561c05fd92923dfd00fedb58072b594c90d350132080a6e52c10  gemma-3-4b-q4km.jns          (gguf2jns)
8c0fb064b019a6972856aaae2c7e4792858af3ca4561be2dbf649123ba6c40cb  mmproj-model-f16.gguf
6f62be156056fd4c601b666639c8b798b889dbe31895f4615aee07b72252fb38  gemma-3-4b-q4km.vision.jns   (mmproj2jns)
8ccc5cd1f1b3602548715ae25a66ed73fd5dc68a210412eea643eb20eb75a135  gemma-3-1b-it-Q4_K_M.gguf
55f24dce94dfc8af8c53b98be7de6f8e88ae57b581700d83c6b6ec39ffdcf114  gemma-3-1b-q4km.jns          (gguf2jns)
```

**Phi-4-mini**, from [`unsloth/Phi-4-mini-instruct-GGUF`](https://huggingface.co/unsloth/Phi-4-mini-instruct-GGUF) (revision `78eb92a4`), Unsloth's Q4_K_M, the first of the `phi3` architecture here; MIT. Converted in one step: the file's queries, keys and values, one matrix, are read apart, and so are its feed-forward's gate and up (the same bytes).

```
88c00229914083cd112853aab84ed51b87bdf6b9ce42f532d8c85c7c63b1730a  Phi-4-mini-instruct-Q4_K_M.gguf
bde9eb9096180c5ea168f9fd9a64df12be11147aebb4aa0162d25c946f58c3f9  phi-4-mini-q4km.jns   (gguf2jns)
```

**gpt-oss-20b**, from [`ggml-org/gpt-oss-20b-GGUF`](https://huggingface.co/ggml-org/gpt-oss-20b-GGUF) (revision `41e8a94d`), the file of OpenAI's own precisions (the experts in MXFP4, the other matrices in Q8_0), the first of the `gpt-oss` architecture here; Apache 2.0, with OpenAI's usage policy beside the licence. Converted in one step. The converted file is larger than the GGUF: the model is 2,880 wide, no multiple of 256, and each row of its experts' gate and up matrices is padded with zero weights to 3,072, so that a row begins on a 4-byte word for the GPU's shaders (a row of 2,880 MXFP4 weights is 1,530 bytes); the experts' own rows, 2,880 an expert, are padded to 3,072 with rows of zeros as Gemma 4's are.

```
27cd6c432c7672cb812a92f611cf3ba7bbc35928262bb1e1253ff4ee6ae35901  gpt-oss-20b-MXFP4.gguf
d8096b7127c7e72b617f3dce34339ac599859befa78f6923eed37449eb6af3c3  gpt-oss-20b-mxfp4.jns   (gguf2jns)
```

**Dory2.0-4B**, from [`nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-GGUF`](https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-GGUF) (revision `6bdd1322`), NVIDIA's own BF16 file, the first of the `dory2` architecture here; under the OpenMDW License Agreement 1.1, as the Nemotron 3.5 Bolt above, passed on with the licence and NVIDIA's model card and notes. Converted in one step: it has no feed-forward slots, every tensor stays where the file has it.

```
2639c877b28309e260f677b17e75cc6500ed64eefb7242d0e2e8ba3103dd6dcf  NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16.gguf
b1e3c109d235c3bcafbbe97332376445218f3b32eaf8cca6eb66c9e359f77c6b  dory2.0-4b-bf16.jns   (gguf2jns)
```

**GLM-4.7-Flash**, from [`unsloth/GLM-4.7-Flash-GGUF`](https://huggingface.co/unsloth/GLM-4.7-Flash-GGUF) (revision `0d32489e`), Unsloth's Q4_K_M of Z.ai's GLM-4.7-Flash (made with an importance matrix, its metadata says), the first of the `deepseek2` architecture here; MIT, as the original model's card says. Converted in one step; its first layer's dense feed-forward stays whole beside the experts' slots.

```
29837ed2c0fc5f51981adf8ac8083fcf80743c598381f13e9f06cbad0498b174  GLM-4.7-Flash-Q4_K_M.gguf
e2241062e6c8766fd852605105bb6162a6e2a96757926d7212f6eb9a496b96fe  glm-4.7-flash-q4km.jns   (gguf2jns)
```

**Flint Preview**, from [`unsloth/flint-GGUF`](https://huggingface.co/unsloth/flint-GGUF) (revision `20468edf`), Unsloth's dynamic Q3_K_XL of Recursive's Flint (made with an importance matrix, its metadata says: the experts in IQ2_S, IQ3_XXS, IQ3_S and IQ4_XS, the attention in Q8_0, Q5_K and Q6_K), the first of the `flint` architecture here; Apache 2.0. Converted in one step; its two first layers' dense feed-forwards stay whole beside the experts' slots.

```
91b8d85ab6ff7fb095d9a972f9afa6f3fa2b9acb642867a079f3e013ea3c350c  flint-UD-Q3_K_XL.gguf
aaaf2d3d29fdcd0b8e5849553dfebad337e56a4f04c6d89196059f95b75ac7fd  flint-preview-q3kxl.jns   (gguf2jns)
```

**Hy-MT2-30B-A3B**, from [`tencent/Hy-MT2-30B-A3B-GGUF`](https://huggingface.co/tencent/Hy-MT2-30B-A3B-GGUF) (revision `97f607ae`), Tencent's own Q4_K_M (made with an importance matrix, its metadata says), the first of the `hy_v3` architecture here; Apache 2.0. Converted in one step; its first layer's dense feed-forward stays whole beside the experts' slots.

```
bb44b11bb0f7cd3d1321645b41e911cd3de2e473731227fc6bf37aa18b543f88  Hy-MT2-30B-A3B-Q4_K_M.gguf
dce86cd77cabc3682bfae638a6ca1334cd4c25ed09e13bd300555e17d776d655  hy-mt2-30b-a3b-q4km.jns   (gguf2jns)
```

**Ling 3.0 tiny**, from [`inclusionAI/Ling-3.0-tiny-GGUF`](https://huggingface.co/inclusionAI/Ling-3.0-tiny-GGUF) (revision `01b850e2`), Ant Group's own Q4_K_M, the first of the `bailingmoe3` architecture here; MIT. Converted in one step; its first layer's dense feed-forward stays whole beside the experts' slots.

```
246d67d45f5b0c7447ca0ce0bdb8b46b8a47b593c5068635dc16422c051d7be9  Ling-3.0-tiny-Q4_K_M.gguf
728a020e1f908df085b2239484eb20b9d534109296a6f887d29536c023f5e00c  ling-3.0-tiny-q4km.jns   (gguf2jns)
```

**Granite 4.2 30B**, from [`ibm-granite/granite-4.2-30b-GGUF`](https://huggingface.co/ibm-granite/granite-4.2-30b-GGUF) (revision `b9528693`), IBM's own Q4_K_M; Apache 2.0. Converted in one step.

```
f299dace85d77ee0e24ca0b6720bd211b1f4cd1f65b9c0a2111e79692e29c9be  granite-4.2-30b-Q4_K_M.gguf
162b38dc746f8a4e35e2b7fb53f3b558f345e9f56836edf7ab4111569486f90d  granite-4.2-30b-q4km.jns   (gguf2jns)
```

**Granite 4.2 3B** and **Granite 4.2 8B**, from [`ibm-granite/granite-4.2-3b-GGUF`](https://huggingface.co/ibm-granite/granite-4.2-3b-GGUF) (revision `c40945d7`) and [`ibm-granite/granite-4.2-8b-GGUF`](https://huggingface.co/ibm-granite/granite-4.2-8b-GGUF) (revision `40810e10`), IBM's own Q4_K_M, the first of the `granite` architecture here; Apache 2.0. Converted in one step each.

```
e0406663965846ae22a403456eb826ccce5f450840491f71952f18a7cb78e7d5  granite-4.2-3b-Q4_K_M.gguf
be3418e92b95b118b8a21957af71793854804dc57d8c6088988f9487a1bad686  granite-4.2-3b-q4km.jns   (gguf2jns)
16a9369d0805f80b7377d25d87f937a90c05dc04ad79173a52001e42c9aab311  granite-4.2-8b-Q4_K_M.gguf
789181625c7251a0b8a88cc1072570de633b38708c0028371f83966eb59849d8  granite-4.2-8b-q4km.jns   (gguf2jns)
```

**LFM2.5-2.6B** and **LFM2.5-24B-A2B**, from [`LiquidAI/LFM2.5-2.6B-GGUF`](https://huggingface.co/LiquidAI/LFM2.5-2.6B-GGUF) (revision `e7caca5d`) and [`LiquidAI/LFM2.5-24B-A2B-GGUF`](https://huggingface.co/LiquidAI/LFM2.5-24B-A2B-GGUF) (revision `d790f111`), the first of the `lfm2` and `lfm2moe` architectures here. Converted in one step each; the mixture's two dense layers' feed-forwards stay whole beside the experts' slots. Both are under Liquid AI's **LFM Open License v1.0**, as LFM3 below (commercial use only under 10 million US dollars of yearly revenue), and their JNS are published under that same licence, with its text beside them.

```
02a8b7e17487d326e46d68ce0ba24211e1b80a14c4cd0597fa73c1cd697f52ed  LFM2.5-2.6B-Q4_K_M.gguf
d77a623d1da25ead03321476511f75794ce27d039f7201ff50d9634928917f46  lfm2.5-2.6b-q4km.jns   (gguf2jns)
d3334405b96228eb9908cdebb5c6194908f2da64282bda852afc3a3910c64e7d  LFM2.5-24B-A2B-Q4_K_M.gguf
a2206380024886ee2ebab58e8eb4ba048e17c723d15e4ae665f427e8d1ba4935  lfm2.5-24b-a2b-q4km.jns   (gguf2jns)
```

**LFM3-1.7B**, from [`LiquidAI/LFM3-1.7B-GGUF`](https://huggingface.co/LiquidAI/LFM3-1.7B-GGUF) (revision `cd0c74c5`), the first of the `lfm3` architecture here. Converted in one step. It is under Liquid AI's **LFM Open License v1.0**, not Apache 2.0: the licence lets the file be reproduced and passed on, changed or not, with a copy of the licence and a notice of the changes, and it grants commercial use only to those whose yearly revenue is under 10 million US dollars (its section 5). The JNS is published under the same licence, with its text beside it.

```
3793e1e6e2266919d6e015287221b41100175a98eddaba92e111aed3b05c93c4  LFM3-1.7B-Q4_K_M.gguf
04098085d9ca8c19a0eb7e23e5a43425863f8d1b3cb3ce2cd0db0d39c09d7802  lfm3-1.7b-q4km.jns   (gguf2jns)
```

**Hy-MT3-7B** and **Hy-MT2-7B**, from [`tencent/Hy-MT3-7B-GGUF`](https://huggingface.co/tencent/Hy-MT3-7B-GGUF) (revision `4447cb3f`) and [`tencent/Hy-MT2-7B-GGUF`](https://huggingface.co/tencent/Hy-MT2-7B-GGUF) (revision `0924f827`), dense models for translation, the first of the `hunyuan-dense` architecture here. Converted in one step each.

```
e08a5098918c6615e1a84fbe714637237bfdc832e17761bdde4bb65878eb17c9  Hy-MT3-7B-Q4_K_M.gguf
b74906284e2b1cfe011c4848a3cf271c8ef48c858f774b6e95735128f5f65a8b  hy-mt3-7b-q4km.jns   (gguf2jns)
9f96256500f3fc1ab4d64336b58f52a949a95ad7516b0c229476eef782f9f77b  Hy-MT2-7B-Q4_K_M.gguf
a3a036b2c93ce09ae99490d5c590286e41c6b56ab4c0ad4170fdcf0458cafc32  hy-mt2-7b-q4km.jns   (gguf2jns)
```

**K2-Horizon-MoVA-36B-A4B**, from [`IFM/K2-Horizon-MoVA-36B-A4B-GGUF`](https://huggingface.co/IFM/K2-Horizon-MoVA-36B-A4B-GGUF) (revision `0dcdc277`), the family's mixture: three dense layers, then 45 mixtures of 100 experts with a shared one, the attention's values routed among 64 experts a layer. Converted in one step; the dense layers' feed-forwards, the shared experts and the value experts stay whole beside the experts' slots.

```
513dd78590ac29135a7cea5a99865d57d65291b1f857a8904fb9b1878d4f4cbd  K2-Horizon-MoVA-36B-A4B-Q4_K_M.gguf
782a3df8454dd4d2cc51a6fde0a7a85d2c41a6ef1c1eb51f324304344c2a0c72  k2-horizon-mova-36b-a4b-q4km.jns   (gguf2jns)
```

**Spark-X2.6-4B**, from [`XHToken/Spark-X2.6-4B-GGUF`](https://huggingface.co/XHToken/Spark-X2.6-4B-GGUF) (revision `0a9d1b45`), dense, the first of the `spark2_5` architecture here. Converted in one step; the file's fused `attn_qkv` matrices are read as three, where they are.

```
91cb2811aebb47ac916aa619d27d4cdd7f4143106b7917accb8ead4cd7f5cbd9  Spark-X2.6-4B-Q4_K_M.gguf
97c3c23502b7360326d8f58684770e179d3bcf4a40de1d5bac3aace23468d454  spark-x2.6-4b-q4km.jns   (gguf2jns)
```

**MiniCPM5-2B**, from [`openbmb/MiniCPM5-2B-GGUF`](https://huggingface.co/openbmb/MiniCPM5-2B-GGUF) (revision `8ad02b78`), dense, of the `llama` architecture with MiniCPM5's tokenizer and template. Converted in one step.

```
ec2d5801640099e97d8d7e8003ad4d81f336e757811f03a26173dddf386602fd  MiniCPM5-2B-Q4_K_M.gguf
832f8eab51f996a046ce74e214290d83862e005d6065be1e86f78c85acd6c95a  minicpm5-2b-q4km.jns   (gguf2jns)
```

**MiniCPM5-15B-A2.5B**, from [`openbmb/MiniCPM5-15B-A2.5B-GGUF`](https://huggingface.co/openbmb/MiniCPM5-15B-A2.5B-GGUF) (revision `b88a7997`), the first of the `minicpm5_moe` architecture here: a dense layer, then 27 mixtures of 160 experts with a shared one. Converted in one step; the dense layer's feed-forward and the shared experts stay whole beside the experts' slots.

```
658e7b698a9ad0a7bd061b9a676a48c5c6acc0cf8bb98e327d6b3c8b306cf523  MiniCPM5-15B-A2.5B-Q4_K_M.gguf
6d77edd5cbf251c6ae6ef35bef888c6e86155af6155abf646d28efc8d303b532  minicpm5-15b-a2.5b-q4km.jns   (gguf2jns)
```

**Nanbeige4.3-3B**, from [`Nanbeige/Nanbeige4.3-3B-GGUF`](https://huggingface.co/Nanbeige/Nanbeige4.3-3B-GGUF) (revision `fe50591c`), dense, the first of the `nanbeige` architecture here: 22 layers that the model runs twice, with a SentencePiece tokenizer. Converted in one step; the file keeps the 22 layers once.

```
13e6af49c47760a4f05cb438ca6d0828ff351f937e9f3fd78ae87a54b23c67d8  Nanbeige4.3-3B-Q4_K_M.gguf
9fc6100270b4b2eda9189d11a7b63b1ab677b2b5c4a65a884a99b58dd93b2221  nanbeige4.3-3b-q4km.jns   (gguf2jns)
```

**Qwen2.5-0.5B-Instruct**, from [`Qwen/Qwen2.5-0.5B-Instruct-GGUF`](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF) (revision `9217f5db`), dense, 896 wide. Converted in one step.

```
74a4da8c9fdbcd15bd1f6d01d621410d31c6fc00986f5eb687824e7b93d7a9db  qwen2.5-0.5b-instruct-q4_k_m.gguf
52a96a34da1ce69eea1f016362f68495e968ea270943b34d913dce30769a5631  qwen2.5-0.5b-instruct-q4km.jns   (gguf2jns)
```

**Qwen3-0.6B**, from [`unsloth/Qwen3-0.6B-GGUF`](https://huggingface.co/unsloth/Qwen3-0.6B-GGUF) (the Qwen team's own repository no longer has a Q4_K_M), dense, and the model that guesses the tokens of Qwen3-4B with an importance matrix (`--draft`). Converted in one step; two conversions give the same bytes.

```
ac2d97712095a558e31573f62f466a3f9d93990898b0ec79d7c974c1780d524a  Qwen3-0.6B-Q4_K_M.gguf
9174da760919b16b9f3a4ae8738c2d53605412f40bb2c0fe68d60174bf8a4fb5  qwen3-0.6b-q4km.jns   (gguf2jns)
```

**Qwen3-4B**, from [`Qwen/Qwen3-4B-GGUF`](https://huggingface.co/Qwen/Qwen3-4B-GGUF). This one is dense: it has no experts to route, so its feed-forward becomes the single slot of each layer, and half its layers keep a `down` matrix in Q4_K, which has no planes to cut. Its drafts come from AngelSlim's EAGLE-3 head, [`AngelSlim/Qwen3-4B_eagle3`](https://huggingface.co/AngelSlim/Qwen3-4B_eagle3) (Tencent, Apache 2.0, revision `fd331e59`), converted by `hf2jns_eagle3` from its `config.json` and `model.safetensors` beside the converted model; two conversions give the same bytes.

```
7485fe6f11af29433bc51cab58009521f205840f5b4ae3a32fa7f92e8534fdf5  Qwen3-4B-Q4_K_M.gguf
e8ed44bdd3c612ce3ec1204a4b9db671115efab4a2ada384c70cf6492d430291  qwen3-4b-q4km-flat.jns   (gguf2jns)
1cbd8ebfdf14aee05777f5278e655382f040cdedc21d282e93806fc8cf279fc5  qwen3-4b-q4km.jns   (jns_planes)
1fc560b1fe78e79cd31255da282651f7802bb41a8dc42c7c79e7333f036c5195  config.json   (AngelSlim/Qwen3-4B_eagle3)
58ac5bbfdd71047ebaa5d5535b895c2af37004eb820ca2dda55bd7666658853e  model.safetensors   (AngelSlim/Qwen3-4B_eagle3)
c5133fa8cd115bee2d046bf568bd80153c8ce43ff76e9a97575c33c2e2045f87  qwen3-4b-q4km-eagle3.jns   (hf2jns_eagle3)
```

**Qwen3-4B with an importance matrix** (`qwen3-4b-imatrix`), from [`bartowski/Qwen_Qwen3-4B-GGUF`](https://huggingface.co/bartowski/Qwen_Qwen3-4B-GGUF): the same weight types as Qwen's Q4_K_M, quantized with an importance matrix.

```
fbe1d5edd4ce802ae3ae7c7e4ab7d09789d697fdac1fc7929f8df4ca3c41bae3  Qwen_Qwen3-4B-Q4_K_M.gguf
aa4f0bc6033a206ba5ac51dcdd799299d369019d5614dc08a6baa0bda6123098  qwen3-4b-bq4km-flat.jns   (gguf2jns)
134ae0afbbd3e45b3cdbfd36fd205fb98c91df62a129541048e29370a42b835e  qwen3-4b-bq4km.jns   (jns_planes)
```

**Qwen3.5-0.8B, Qwen3.5-2B and Qwen3.5-9B**, dense, from [`unsloth/Qwen3.5-0.8B-GGUF`](https://huggingface.co/unsloth/Qwen3.5-0.8B-GGUF), [`unsloth/Qwen3.5-2B-GGUF`](https://huggingface.co/unsloth/Qwen3.5-2B-GGUF) and [`unsloth/Qwen3.5-9B-GGUF`](https://huggingface.co/unsloth/Qwen3.5-9B-GGUF), GGUF conversions of the Qwen team's checkpoints. Converted in one step, as they are kept here: `jns_planes` could cut planes from their Q6_K `down` matrices, but a model this size has no need to read fewer bits.

```
bd258782e35f7f458f8aced1adc053e6e92e89bc735ba3be89d38a06121dc517  Qwen3.5-0.8B-Q4_K_M.gguf
75a3b62c4a10cad87a7ce64bf89485cfcc564fa949f2c5af8c7051615dc26124  qwen3.5-0.8b-q4km.jns   (gguf2jns)
aaf42c8b7c3cab2bf3d69c355048d4a0ee9973d48f16c731c0520ee914699223  Qwen3.5-2B-Q4_K_M.gguf
286118ea3ad1903890a593582e22bed82859bf7c38b0ff9ed043050e5bd572a6  qwen3.5-2b-q4km.jns   (gguf2jns)
03b74727a860a56338e042c4420bb3f04b2fec5734175f4cb9fa853daf52b7e8  Qwen3.5-9B-Q4_K_M.gguf
e40ec6c58ef2390c7a4ce8c9b7b6b384ed4e55c9980f646d1c98e83e2c018115  qwen3.5-9b-q4km.jns   (gguf2jns)
```

**Qwen3.8-27B**, dense, from [`unsloth/Qwen3.8-27B-GGUF`](https://huggingface.co/unsloth/Qwen3.8-27B-GGUF) at revision `4ca72078`, unsloth's UD-Q4_K_XL mix (Q4_K, Q5_K, Q6_K and Q8_0 with IQ4_XS, IQ3_S, IQ4_NL and Q3_K); its multi-token prediction block is in the GGUF, and so in the converted file. Converted in one step:

```
3f227079003add2511437e5b1e94812e363385225bf6a9b47b0054a72bc8b01e  Qwen3.8-27B-UD-Q4_K_XL.gguf
138d1db3af7e48d3bd36a428f7a81dfd8813434521aced84459c546e4830ab5b  qwen3.8-27b-ud-q4kxl.jns   (gguf2jns)
```

**Ternary-Bonsai-2-27B** (`bonsai-2-27b`), dense, from [`prism-ml/Ternary-Bonsai-2-27B-gguf`](https://huggingface.co/prism-ml/Ternary-Bonsai-2-27B-gguf) at revision `839bd570`, PrismML's ternary model derived from Qwen3.8-27B (its weights -1, 0 or +1 with a scale for every 128, in a basis turned by their Walsh-Hadamard rotation), Apache 2.0. Its PTQ1_0 file converted in one step with `gguf2jns --panels`, which writes every PTQ1_0 matrix but the token embedding as PTQ1_P, Janas' panels of eight rows: the same trits and scales, moved; two runs give the same bytes. Its multi-token prediction block is Qwen3.8-27B's own, from [`unsloth/Qwen3.8-27B-GGUF`](https://huggingface.co/unsloth/Qwen3.8-27B-GGUF) at `4af51b35` (folder `MTP`, Apache 2.0), copied by `hf2jns_mtp` with the converted model, whose embedding and output head it uses; the same bytes from the PTQ1_0 file or the PTQ1_P one. Both files are published in [`prabanta-dev/Ternary-Bonsai-2-27B-JNS`](https://huggingface.co/prabanta-dev/Ternary-Bonsai-2-27B-JNS) with the Apache 2.0 licence (`janas-get bonsai-2-27b`).

```
53107f530aa52eb00912263ab1ee29bd199261c87cd7b4ad4ca1318c1fe33ee3  Ternary-Bonsai-2-27B-PTQ1_0.gguf
0b7e2c144d2cbc9aab131da09927011b00fcb24a3a1dea18077df00d161bea67  bonsai-2-27b-ptq1_p.jns   (gguf2jns --panels)
50d9ce5a6da381bbcfb31061cf73df94a90e6faf8efeddee379a9cb8f1501c6e  mtp-Qwen3.8-27B-Q4_0.gguf
545d3f8ec51764452f59f51391b081f278a41d97d3aa3908ac1e3c568e2b42a0  bonsai-2-27b-mtp-qwen3.8.jns   (hf2jns_mtp)
```

**Ternary-Bonsai-2.5-27B** (`bonsai-2.5-27b`), PrismML's agentic release of the same model, from [`prism-ml/Ternary-Bonsai-2.5-27B-GGUF`](https://huggingface.co/prism-ml/Ternary-Bonsai-2.5-27B-GGUF) at revision `28a7093c`, Apache 2.0: the same architecture, ternary format and rotation, its own multi-token prediction block inside the file (`-mtp`: the model's 64 layers and the block as a 65th, in Q4_0, not rotated). Converted in one step with `gguf2jns --panels`, the block with it; two runs give the same bytes. The converted file is published in [`prabanta-dev/Ternary-Bonsai-2.5-27B-JNS`](https://huggingface.co/prabanta-dev/Ternary-Bonsai-2.5-27B-JNS) with the Apache 2.0 licence (`janas-get bonsai-2.5-27b`).

```
e0fc5f3d47b9c926d52677d303b19df356a2376614b3e1cb9973865fc04ca431  Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf
49d5ddddda13f5d5dba17f93faeadc04c8cf70849c9405f04fe11a54b5ac86dc  bonsai-2.5-27b-ptq1_p.jns   (gguf2jns --panels)
```

**Qwen3.8-Flash-Next**, a mixture of 512 experts, from [`ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF`](https://huggingface.co/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF) at revision `ed59f920`, ISTA's GSQ-RCO quantization in Q2_0 (folder `Q2_0`), a quantization of [`Qwen/Qwen3.8-Flash-Next`](https://huggingface.co/Qwen/Qwen3.8-Flash-Next) at `de4b8e4d`. Two parts, the first given to `gguf2jns`, which reads the second beside it; converted in one step. Its multi-token prediction block is a GGUF file of its own, from [`unsloth/Qwen3.8-Flash-Next-GGUF`](https://huggingface.co/unsloth/Qwen3.8-Flash-Next-GGUF) at `766911a6` (folder `MTP`), copied by `hf2jns_mtp` with the converted model ([how](docs/models.md)); two runs of it give the same bytes. Under the Qwen Community License 1.0, not Apache 2.0 ([below](#what-this-project-redistributes)).

```
69820c02ec7d0b45ef2ebb19d6620299db749fe2aded7f39f93c6b88b199b720  Qwen3.8-Flash-Next-GSQ-RCO-Q2_0-00001-of-00002.gguf
316b46f3a2dbd68c900f43136ab9449f9dcc3725dfd8c794847c204bc161e113  Qwen3.8-Flash-Next-GSQ-RCO-Q2_0-00002-of-00002.gguf
b5b4dbe4e3ae01bffc41acefa0d1e62afdfe4b5b9bc24c2a3fab591a41f9087f  qwen3.8-flash-next-gsq-q20.jns   (gguf2jns)
8087dbb39fc73f79ac069b1debe4069a44b73ada900c8bd761569d43a5a90231  mtp-Qwen3.8-Flash-Next-Q4_K_M.gguf
d9c9dd94ef2e52391613db98c2e34c574341c48ab8752454696534d0f69a29ca  qwen3.8-flash-next-mtp-q4km.jns   (hf2jns_mtp)
```

**Qwen4-35B-A3B**, a mixture of 256 experts, from [`ggml-org/Qwen4-35B-A3B-GGUF`](https://huggingface.co/ggml-org/Qwen4-35B-A3B-GGUF) at revision `d41263c4`, its Q4_K_M in three parts (no importance matrix, the n-gram table in IQ4_NL), a quantization of [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B) (Apache 2.0, on its page). The first part given to `gguf2jns`, which reads the others beside it; converted in one step on 7 December 2026. Its multi-token prediction block is ggml-org's `mtp-Qwen4-35B-A3B-Q8_0.gguf`, copied by `hf2jns_mtp` with the converted model, whose metadata its header takes. Both files are in [`prabanta-dev/Qwen4-35B-A3B-JNS`](https://huggingface.co/prabanta-dev/Qwen4-35B-A3B-JNS) with the Apache 2.0 licence (`janas-get qwen4-35b-a3b`).

```
3541f3a49fa532033534566924d059f408365636fb0bb7e43743e3a1868e972c  Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf
5adee87dac6970b651dae0221d822f8ffbe99f3dbd49b9f654c750ae091a0634  Qwen4-35B-A3B-Q4_K_M-00002-of-00003.gguf
70d8ede707bb6c36bdd91c3d728b76378e61a991177cdcc7b65bee70dde5f5e7  Qwen4-35B-A3B-Q4_K_M-00003-of-00003.gguf
c59db03ae920a349ddc801af5176e737d44d96e6f3659ad63fab181b886a20dc  qwen4-35b-a3b-gq4km.jns   (gguf2jns)
26cf4dec3de9cbca3ed3f5a72278b091f86ab90320d4eaffc2b1557b744f7eb2  mtp-Qwen4-35B-A3B-Q8_0.gguf
03a192fc68b4f222f50a3fe57b1835b94953f7fe51978946a4d3dcb16b55bf11  qwen4-35b-a3b-gq4km-mtp-q8.jns   (hf2jns_mtp)
```

**Qwen4-35B-A3B with an importance matrix** (`qwen4-35b-a3b-imatrix`), a quantization of [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B) (Apache 2.0, on its page), from the first Q4_K_M that [`ggml-org/Qwen4-35B-A3B-GGUF`](https://huggingface.co/ggml-org/Qwen4-35B-A3B-GGUF) published on 4 December 2026: a single file of 36,007,915,136 bytes, quantized with an importance matrix, downloaded that day and kept here. The repository no longer has it in any revision: its Q4_K_M is now three parts of 32.9 GB, without an importance matrix and with the n-gram table in IQ4_NL, a different file. So this one cannot be rebuilt from what is published, and is published converted, with the fingerprint of the GGUF it came from. Converted in one step on 5 December 2026. Its multi-token prediction block is ggml-org's `mtp-Qwen4-35B-A3B-Q8_0.gguf` (the same bytes in every revision of the repository), copied by `hf2jns_mtp` with the converted model. Both files are in [`prabanta-dev/Qwen4-35B-A3B-JNS`](https://huggingface.co/prabanta-dev/Qwen4-35B-A3B-JNS) with the Apache 2.0 licence (`janas-get qwen4-35b-a3b-imatrix`).

```
064e8f1ca0dd253ca8e6ee0120824aec43c005163654e69f7f770bf640197dea  Qwen4-35B-A3B-Q4_K_M.gguf   (no longer published)
c12b76778dbb75e7f09d3ad5ad7da3aea0d916cf495934b4afb67d12fcfe5bd1  qwen4-35b-a3b-q4km.jns   (gguf2jns)
26cf4dec3de9cbca3ed3f5a72278b091f86ab90320d4eaffc2b1557b744f7eb2  mtp-Qwen4-35B-A3B-Q8_0.gguf
45eb35bbe3db136c40c9394421711f5ebcc8f975909b971668c0650ff637cf74  qwen4-35b-a3b-q4km-mtp-q8.jns   (hf2jns_mtp)
```

**Qwen4-35B-A3B from LookAtMyQuant** (`qwen4-35b-a3b-lamq-14.7`, `qwen4-35b-a3b-lamq-19.1`), quantizations of [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B) (Apache 2.0, on its page) made with [LookAtMyQuant](https://github.com/ShinMegamiBoson/lookatmyquant) (MIT): [`shinmegamiboson/Qwen4-35B-A3B-LookAtMyQuant-14.7GB`](https://huggingface.co/shinmegamiboson/Qwen4-35B-A3B-LookAtMyQuant-14.7GB) at revision `db52dc24` and [`shinmegamiboson/Qwen4-35B-A3B-LookAtMyQuant-19.1GB`](https://huggingface.co/shinmegamiboson/Qwen4-35B-A3B-LookAtMyQuant-19.1GB) at revision `d81e9145`, both of 5 December 2026. Their files are not GGUF: `lamq2jns` converts a pack's directory into a JNS that keeps every weight in its own format (the trellis and Lloyd-Max codes, NVFP4 with its rotation, the 16-bit tensors), with the metadata of a Qwen4-35B-A3B JNS (hyperparameters and tokenizer, the pack has none). Converted on 10 December 2026 and published converted, in [`prabanta-dev/Qwen4-35B-A3B-LookAtMyQuant-JNS`](https://huggingface.co/prabanta-dev/Qwen4-35B-A3B-LookAtMyQuant-JNS). Their multi-token prediction block is Qwen's, ggml-org's `mtp-Qwen4-35B-A3B-Q8_0.gguf` as `hf2jns_mtp` writes it for `qwen4-35b-a3b`, under a name of its own beside them.

```
1bc63923a14e4c12e236c8627009b9855aa07bc96538882e1d08bb8d35fa901b  qwen4-35b-a3b-lamq-14.7.jns   (lamq2jns)
0c3a6711529b34478751dab409e8cf41ebb913fe7dbd2082bfd60aaa547ab09a  qwen4-35b-a3b-lamq-19.1.jns   (lamq2jns)
26cf4dec3de9cbca3ed3f5a72278b091f86ab90320d4eaffc2b1557b744f7eb2  mtp-Qwen4-35B-A3B-Q8_0.gguf
03a192fc68b4f222f50a3fe57b1835b94953f7fe51978946a4d3dcb16b55bf11  qwen4-35b-a3b-lamq-mtp-q8.jns   (hf2jns_mtp, the same bytes as qwen4-35b-a3b-gq4km-mtp-q8.jns)
```

**Qwen4-35B-A3B from GSQ-RCO** (`qwen4-35b-a3b-gsq`), a quantization of [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B) (Apache 2.0, on its page) made by ISTA-DASLab with [GSQ](https://github.com/IST-DASLab/GSQ) and [RCO](https://github.com/IST-DASLab/RCO) (Apache 2.0): [`ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF`](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF) at revision `5ad37d06`, its IQ3_XXS build (a type chosen for each tensor, 3.25 bits per weight) with the Q8_0 n-gram table of the same repository as its second part. Converted by `gguf2jns` on 10 December 2026, the sparse attention's k and v, BF16 in the GGUF, written as Q8_0; the build's own multi-token prediction block (Q4_K, blk.40) written beside it. The n-gram table sits in the repository's `ngram/` folder under a name of its own, so the model is published converted, in [`prabanta-dev/Qwen4-35B-A3B-GSQ-RCO-JNS`](https://huggingface.co/prabanta-dev/Qwen4-35B-A3B-GSQ-RCO-JNS).

```
6c9edd5ee7913f23bb57160408b0f9c7acf9d92354b84dcaba7bdbc0a0e5b033  Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf
537fac733dd303202d4d13e517fd27eb0726b4e6452a45ae6540fa5db067ba0e  ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf   (as -00002-of-00002)
efddf6ea77fe58d413a164954d78eaff8227ce0467bf5a750980a6d9ee5d1be2  qwen4-35b-a3b-gsq-iq3xxs.jns   (gguf2jns)
26482635847c0c904568fd7c5a4db78d719562116be3a676a5015f1428bca11c  qwen4-35b-a3b-gsq-iq3xxs-mtp.jns   (gguf2jns)
```

**Qwen4-35B-A3B in UD-IQ1_M** (`qwen4-35b-a3b-iq1m`), a quantization of [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B) (Apache 2.0, on its page) made by unsloth: [`unsloth/Qwen4-35B-A3B-GGUF`](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF), its dynamic UD-IQ1_M in two parts (the experts' gate and up IQ1_M, their down IQ2_XXS), the first part as updated on 7 December 2026 with Qwen's updated multi-token prediction block inside (blk.40). Converted by `gguf2jns` on 11 December 2026, the block written beside it; also in [`prabanta-dev/Qwen4-35B-A3B-UD-IQ1_M-JNS`](https://huggingface.co/prabanta-dev/Qwen4-35B-A3B-UD-IQ1_M-JNS).

```
0853d8fb30bf39283ae641ace1a882db3525618c7a3e08c0dd56c9d4655810fe  UD-IQ1_M/Qwen4-35B-A3B-UD-IQ1_M-00001-of-00002.gguf
419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4  UD-IQ1_M/Qwen4-35B-A3B-UD-IQ1_M-00002-of-00002.gguf
b619e18bb335b476e30e23ce4d56ff981a38917c018a2c72505883c9a8d01ca3  qwen4-35b-a3b-unsloth-iq1m.jns   (gguf2jns)
b4f4b5e833d09b40cd89666e808cdabd474534b0f3dc20af8a52241b481374df  qwen4-35b-a3b-unsloth-iq1m-mtp.jns   (gguf2jns)
```

**Qwen3-30B-A3B**, from [`Qwen/Qwen3-30B-A3B-GGUF`](https://huggingface.co/Qwen/Qwen3-30B-A3B-GGUF):

```
0d003f6662faee786ed5da3e31b29c978de5ae5d275c8794c606a7f3c01aa8f5  Qwen3-30B-A3B-Q4_K_M.gguf
6906de51f2923b3be3a83eb040eaaeb090cba3389e9217648abe08bd678376e9  qwen3-30b-a3b-q4km-flat.jns   (gguf2jns)
3fa0185b7eecd43e222d420f68aae28a86b3b90392fd7e4052b5cd337318e895  qwen3-30b-a3b-q4km.jns   (jns_planes)
```

**Qwen3-30B-A3B with an importance matrix** (`qwen3-30b-a3b-imatrix`), from [`bartowski/Qwen_Qwen3-30B-A3B-GGUF`](https://huggingface.co/bartowski/Qwen_Qwen3-30B-A3B-GGUF), bartowski's Q4_K_M.

```
a015794bfb1d69cb03dbb86b185fb2b9b339f757df5f8f9dd9ebdab8f6ed5d32  Qwen_Qwen3-30B-A3B-Q4_K_M.gguf
c2089d293f10d2e0fdabbb7ea6f17d6834f3027480de987fb6dd718e301eaa04  qwen3-30b-a3b-bq4km-flat.jns   (gguf2jns)
bee2aa5a9b5a33f19d9c153d2a0a7e8ac493a670b2d0084c195ce977cf3c83ea  qwen3-30b-a3b-bq4km.jns   (jns_planes)
```

**Qwen3-30B-A3B in three bits** (`qwen3-30b-a3b-q3`), from [`unsloth/Qwen3-30B-A3B-GGUF`](https://huggingface.co/unsloth/Qwen3-30B-A3B-GGUF), unsloth's dynamic UD-Q3_K_XL. Converted in one step: its down matrices are Q3_K and Q4_K, so there are no planes to cut.

```
f1b8111d3e49a0238fcaa77ec9ee24eb9805266b5e85bf8e54c12dedb02cf4ff  Qwen3-30B-A3B-UD-Q3_K_XL.gguf
7a77e62a3d6b1df321f455472e0b970a09eb3534ec76982a6e169087d4897656  qwen3-30b-a3b-udq3kxl.jns   (gguf2jns)
```

**Qwen3-Embedding-0.6B**, from [`Qwen/Qwen3-Embedding-0.6B-GGUF`](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B-GGUF), for `janas-server --embedding-model`. It is published in Q8_0 and converted as it is, in one step: its matrices are not Q6_K, so there are no planes to cut. Two conversions give the same bytes.

```
06507c7b42688469c4e7298b0a1e16deff06caf291cf0a5b278c308249c3e439  Qwen3-Embedding-0.6B-Q8_0.gguf
1e8eb8cbeba7a1a657354d259c5730bb79f6087160a9ca8da901bd08bdbe943f  qwen3-embedding-0.6b-q8.jns   (gguf2jns)
```

**Whisper small and large-v3-turbo**, speech to text, from [`openai/whisper-small`](https://huggingface.co/openai/whisper-small) (Apache-2.0) and [`openai/whisper-large-v3-turbo`](https://huggingface.co/openai/whisper-large-v3-turbo) (MIT), for `janas-server --speech-model`. There is no GGUF of them: `hf2jns_whisper` converts OpenAI's safetensors, their matrices kept in half precision as released, so only the converted files are published, in [`prabanta-dev/whisper-small-JNS`](https://huggingface.co/prabanta-dev/whisper-small-JNS) and [`prabanta-dev/whisper-large-v3-turbo-JNS`](https://huggingface.co/prabanta-dev/whisper-large-v3-turbo-JNS) (`janas-get whisper-small`). Converted on 29-30 October 2026 and again on 18 November 2026: the same bytes.

```
78401176c4abda8124188d429ac777ed79bd7e63b262d4f1f0075066b42b316a  whisper-small.jns            (hf2jns_whisper)
b2396b2c413af93a471b3f14ff6f0076630cc27f2e8a181cc982ac0d23d91b34  whisper-large-v3-turbo.jns   (hf2jns_whisper)
```

**Gemma 4: E2B, E4B, 12B and 26B-A4B, and their assistants**, from [`unsloth/gemma-4-E2B-it-GGUF`](https://huggingface.co/unsloth/gemma-4-E2B-it-GGUF), [`unsloth/gemma-4-E4B-it-GGUF`](https://huggingface.co/unsloth/gemma-4-E4B-it-GGUF), [`unsloth/gemma-4-12b-it-GGUF`](https://huggingface.co/unsloth/gemma-4-12b-it-GGUF) and [`unsloth/gemma-4-26B-A4B-it-GGUF`](https://huggingface.co/unsloth/gemma-4-26B-A4B-it-GGUF). Each converted in one step, as it is kept here, and each converted twice on 27 September 2026: the same bytes. The assistant, Gemma's drafting model (the `mtp-` file, given to the chat with `--mtp`), converts with `gguf2jns` like the model. The 26B's feed-forwards are widened with zeros to a multiple of 256, which is why its file is larger than its GGUF.

**Thinking Machines Inkling-2-Mini**, from [`unsloth/Inkling-2-Mini-GGUF`](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF) (revision `8078d149286eec7193795413b9e0643da6d11fa1`; the SHA-256 of the GGUF as published there), converted on 24 November 2026 by `gguf2jns` into an 18.3 GB file. Its experts stay NVFP4 as unsloth wrote them, each with its scale for gate and up and one for down; its small projections in BF16 are read as F32 rows. Its licence is Apache 2.0, with Thinking Machines' [Model Acceptable Use Policy](https://thinkingmachines.ai/model-acceptable-use-policy/) (both on [the model's page](https://huggingface.co/thinkingmachines/Inkling-2-Mini)): the converted file is published in [`prabanta-dev/Inkling-2-Mini-JNS`](https://huggingface.co/prabanta-dev/Inkling-2-Mini-JNS) with the licence and that policy named beside it (`janas-get inkling-2-mini`).

```
78fcedcf93c5d1bfe83e225513b71392bb52259be0eaa5f8899c856a2e5834ae  Inkling-2-Mini-UD-Q4_K_M.gguf
82456e0707c6e02b0a331a014de2fb53e0a6b57dae611116b81207ff9ac11a07  inkling-2-mini-ud-q4km.jns   (gguf2jns)
```

**Qwen3.5-4B, NVIDIA Nemotron-3.5-Bolt-E4B and Gemma-4-31B-it**, dense, added on 28 December 2026, from [`unsloth/Qwen3.5-4B-GGUF`](https://huggingface.co/unsloth/Qwen3.5-4B-GGUF) (revision `e87f176479d0855a907a41277aca2f8ee7a09523`), [`unsloth/NVIDIA-Nemotron-3.5-Bolt-E4B-GGUF`](https://huggingface.co/unsloth/NVIDIA-Nemotron-3.5-Bolt-E4B-GGUF) (revision `b738967d6da3441a7d1c71fcec15e49e32e16ecd`; unsloth's UD-Q4_K_XL mix, on Gemma 4's architecture, under NVIDIA's OpenMDW-1.1 as the 74B below) and [`unsloth/gemma-4-31B-it-GGUF`](https://huggingface.co/unsloth/gemma-4-31B-it-GGUF) (revision `c1ac76e99d5513b141e8adde7288b85c3f9c32ec`); the SHA-256 of each GGUF as published there. Each converted once, in one step, by `gguf2jns`; Janas-LLM gives the same logits from the JNS as from the GGUF it was converted from (200 tokens, no difference). Text only so far: their vision and their drafts have not been tried.

```
00fe7986ff5f6b463e62455821146049db6f9313603938a70800d1fb69ef11a4  Qwen3.5-4B-Q4_K_M.gguf
2793444ce1bc22c912bf8d0f1144269e245d767fe14f0b255b7328c67903bbef  qwen3.5-4b-q4km.jns   (gguf2jns)
84ff34f5834b929043f5ae74799e8d562d4056998f6a5923ceb44831e8ad84d6  NVIDIA-Nemotron-3.5-Bolt-E4B-UD-Q4_K_XL.gguf
7acc7db8482f3a74e89ed8365eefad426aed8154673e523d9203c37a6bba0730  nemotron-3.5-bolt-e4b-udq4kxl.jns   (gguf2jns)
38bd64c852c4b460434cc7162fa9bdcf242faf86502581a754cb72956bb17f84  gemma-4-31B-it-Q4_K_M.gguf
d3b4a06e2297a8d81704ced53f982c2857ed1be1a484e376c9720ff21ed6d31f  gemma-4-31b-it-q4km.jns   (gguf2jns)
```

**NVIDIA Nemotron-3.5-Bolt-74B-A9B (24GB)**, from [`nvidia/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB-GGUF`](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB-GGUF) (SHA-256 of the GGUF as published there, 91d63363...99af75), converted on 28 October 2026 by `gguf2jns` into a 22.0 GB file, and again on 14 November 2026: the same bytes. Its layers without experts (Mamba-2 and attention) get an empty slot, its experts no gate, and the table of experts is as wide as the layer with the most (496), the others' extra slots absent. Its licence is NVIDIA's OpenMDW-1.1 (on the model's page), which lets anyone pass the model on with a copy of the licence and NVIDIA's notices of origin: the converted file is published so, in [`prabanta-dev/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-JNS`](https://huggingface.co/prabanta-dev/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-JNS), with the licence and NVIDIA's model card beside it (`janas-get nemotron-3.5-bolt-74b`).

```
91d63363e782c8a3d5f4be42816eba8e0d42dd2530bd07a7d0d2dc440599af75  NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB.gguf
5c67c321b7e4dd2397d990bb12cd4ae5cd08db2edd75dbbc71b7aeea139b54c1  nemotron-3.5-bolt-74b-24gb.jns   (gguf2jns)
```

**DeepSeek-V4-Flash** (284B parameters, 13B active), from DeepSeek's own checkpoint [`deepseek-ai/DeepSeek-V4-Flash`](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash) (MIT), converted on 19 November 2026 by `hf2jns_ds4`, which reads the checkpoint from Hugging Face by ranges and checks each shard against the SHA-256 the Hub lists. There is no GGUF of the original weights: the conversion is the only way. It changes the weights in these ways, all of them stated:
- **The routed experts are the same weights to the bit.** They are FP4 (E2M1) with a power-of-two scale per 32, which is MXFP4: the same codes and scale bytes, the nibbles reordered.
- **The dense matrices are re-quantized.** These are FP8 E4M3 with a scale per 128 x 128 block, and they become Q8_0 (blocks of 32), from each weight's exact value, as llama.cpp's converter does: a re-quantization.
- **So are the token embeddings and the output head**, BF16 written as Q8_0.
- **The other tensors are kept or widened:** the router becomes F32, the norms F32, and the hash layers' token-to-expert tables I32 (from I64); the other BF16 and F32 tensors are kept.

The multi-token prediction block is a file of its own (`hf2jns_ds4 --mtp`), its `e_proj` and `h_proj` side by side as one Q8_0 matrix. Both files are published in [`prabanta-dev/DeepSeek-V4-Flash-JNS`](https://huggingface.co/prabanta-dev/DeepSeek-V4-Flash-JNS) with DeepSeek's licence (`janas-get deepseek-v4-flash`). They have been converted once so far.

```
37b0d0b9a74820d2f69886b14e663b363605ab0edb2a2249072ee7230223d87a  deepseek-v4-flash.jns       (hf2jns_ds4)
8d46e88068b98e520b6ccc0f463d8b4cf53597dd16f72d8a5f665cfd92ec765c  deepseek-v4-flash-mtp.jns   (hf2jns_ds4 --mtp)
```

```
740185b21d22ceb83a11c3aa62ad5842ef32c70f6096d756bbee85a1e4ec34b8  gemma-4-E2B-it-Q4_K_M.gguf
1f18e08878df41f377d563b38048d41841c7973ddea845cd9672fcf23cbd864b  gemma-4-e2b-it-q4km.jns   (gguf2jns)
9eba819938efccfd6044f8af84e3bbfddc639a2bcf32ebc36420e6a649191919  mtp-gemma-4-E2B-it.gguf
79df1f3c817542b3867a0940b1a5b7330d478bddb4102ec90ff817334877cd62  gemma-4-e2b-it-mtp.jns   (gguf2jns)
85a896a047553e842f25297ee5b031d64ff30147d9c4af17b1e4b394cd1fab87  gemma-4-E4B-it-Q4_K_M.gguf
7ec828e9bdc1ada2eda907e93b87072f3180f2e8cba5ccedcd360d1a53858675  gemma-4-e4b-it-q4km.jns   (gguf2jns)
b6a723115efa510d3b3215db1e26790dae84cd08c2134a764f3d194f1f0c3376  mtp-gemma-4-E4B-it.gguf
7c6fdb74ba1eb11f9d47b15097a09cce0142aea380a41f1986ba7b8ec4785b53  gemma-4-e4b-it-mtp.jns   (gguf2jns)
0a270ec9fe6b34f4a0d33992b6135117b484ebc4766ab76b51d4ae8c457e4c42  gemma-4-12b-it-Q4_K_M.gguf
cae09e04598891dea6e9cd93fb496fbde08d822ac35de4ff45dbfab1ea25c4dd  gemma-4-12b-it-q4km.jns   (gguf2jns)
145db9094bc0f85f1701e255a2ed216dcc9800fc8bc8631ad00905b456bd451b  mtp-gemma-4-12b-it.gguf
35e640f20dd74e862df9c1d949ad4edca9f58beef0cb29e99cccc6c99297826f  gemma-4-12b-it-mtp.jns   (gguf2jns)
f2c28b3dc4776931ac6f879e11f203dec637ea0f14267a86ec8f6165f63f293f  gemma-4-26B-A4B-it-UD-Q4_K_M.gguf
35c3845bbc21de52bf630d3c7455b4bb5379c34487b5925e020ec2e573931666  gemma-4-26b-a4b-it-udq4km.jns   (gguf2jns)
6326fb9f5e487aa8dcdd313a091e3c67724cb2a666ec3b7d2895b5b26d93ed1b  mtp-gemma-4-26B-A4B-it.gguf
6ba24ee91fe6fe904b29919acbb654a66d9caa0aba67db1df9f921a76e5bcedf  gemma-4-26b-it-mtp.jns   (gguf2jns)
```

The multi-token prediction block is not converted from a GGUF — GGUF files leave it out — but from the original checkpoint's last shard, quantized to Q4_K by `tools/hf2jns_mtp`, which also copies the metadata of the converted model handed to it:

```sh
bin/x86_64-linux/hf2jns_mtp models/qwen3-next-80b-a3b-q4km.jns \
    models/hf/model-00041-of-00041.safetensors \
    models/qwen3-next-80b-a3b-mtp-q4k.jns
```

Two runs of it give the same bytes, and it takes 75 s. **The shard**, from [`Qwen/Qwen3-Next-80B-A3B-Instruct`](https://huggingface.co/Qwen/Qwen3-Next-80B-A3B-Instruct), and what comes out:

```
1f3ac4d828f7e08dd14eb4dc6f282139ae1fa0d894e43f247da2539d2ef43826  model-00041-of-00041.safetensors
5c9bc4cb6f739193fac5e4daa30c922f73255acf41443ecfc0123ef084584559  qwen3-next-80b-a3b-mtp-q4k.jns   (hf2jns_mtp)
```

Until 25 September 2026 this line read `0dfd70d4…`: the fingerprint of a file whose levels `hf2jns_mtp` left at zero (issue #6). The engine now reads such a file as it was meant, and `jns_check` says what it is; the tool writes the levels, which is the file above.

**The dense Qwen3.5 models** keep their block in the checkpoint too, spread over several shards (three of the four of Qwen3.5-9B, 14 GB). `hf2jns_mtp` reads just the block's tensors from Hugging Face, with range requests - 487 MB for the 9B, under a minute - and deletes them once converted. Name the checkpoint's revision, so that the fingerprint below holds:

```sh
bin/x86_64-linux/hf2jns_mtp models/qwen3.5-9b-q4km.jns \
    hf:Qwen/Qwen3.5-9B@c202236235762e1c871ad0ccb60c8ee5ba337b9a \
    models/qwen3.5-9b-mtp-q4k.jns
```

From [`Qwen/Qwen3.5-9B`](https://huggingface.co/Qwen/Qwen3.5-9B) at `c2022362`, and [`Qwen/Qwen3.5-2B`](https://huggingface.co/Qwen/Qwen3.5-2B) at `15852e8c` (`hf:Qwen/Qwen3.5-2B@15852e8c16360a2fea060d615a32b45270f8a8fc`), each with the converted model above:

```
67f31f57dbc78ca8c02ef5e3aa137c5df3836a3decda20b6ea057d004089c361  qwen3.5-9b-mtp-q4k.jns   (hf2jns_mtp)
19c2d7eba1800acb10a06d7b38709ec92776e852cb2f25032ddd8977d17f2b05  qwen3.5-2b-mtp-q4k.jns   (hf2jns_mtp)
```

The same tensors from shards on disk give the same bytes. A private or gated repository wants `HF_TOKEN` in the environment; it is sent to huggingface.co only.

### If a fingerprint does not match

- **Check the GGUF first.** Another quantization of the same model is another file, and so is the same quantization from somebody else's repository. A `.jns` fingerprint says nothing on its own: it belongs to the GGUF above it.
- **The tools move.** A change to the layout changes every fingerprint here, and the ChangeLog says when that happened. These are the tools as this repository publishes them.
- **The file checks itself.** A `.jns` carries a checksum for every expert and for its metadata, so a damaged copy is caught without any of this:

  ```sh
  bin/x86_64-linux/jns_check model.jns --verify
  ```

## What this project redistributes

**The converter, always. The weights, only when their licence plainly allows it.** In order:

1. **Models under Apache 2.0, MIT or a similar licence.** Every model Janas supports but two is under **Apache 2.0** or **MIT** (DeepSeek-V4-Flash) and none is gated: Qwen3-Next (including Qwen3-Coder-Next), Qwen3.5, Qwen3.6, Qwen3.8-27B and Qwen4-35B-A3B, PrismML's Ternary-Bonsai-2-27B and 2.5-27B, Qwen3 MoE, Gemma 4 and Thinking Machines' Inkling-2-Mini (whose use Thinking Machines' Model Acceptable Use Policy governs besides: whoever uses it, or offers it to others in a product, answers for keeping to it) — checked on their pages, not in their files. NVIDIA's **Nemotron 3.5 Bolt** is under NVIDIA's **OpenMDW-1.1**, which allows anything with the model as long as a copy of the licence and NVIDIA's notices go with it: its converted file carries both. The other is **Qwen3.8-Flash-Next**, under the **Qwen Community License 1.0** (on [its page](https://huggingface.co/Qwen/Qwen3.8-Flash-Next)): use, copies, changes and redistribution are allowed with its notice, but a product above 100 million monthly users or US$ 20 million a month must show the model's name, and a business offering models as a service or an AI work assistant needs a separate licence from Qwen for commercial use. ISTA-DASLab's GGUF of it says Apache 2.0 in its card; the model's page is the licence. Its converted files are published with that notice: [`prabanta-dev/Qwen3.8-Flash-Next-JNS`](https://huggingface.co/prabanta-dev/Qwen3.8-Flash-Next-JNS) carries the Qwen Community License as the model's repository gives it, and `janas-get qwen3.8-flash-next --from-gguf` converts ISTA's GGUF on your machine instead. Converted files of all of them may be published, and when they are, they carry:
   - a link to the original model and to its licence;
   - the original `LICENSE` and, where there is one, the `NOTICE`;
   - a statement of what was changed (the list above) and which version of the tools did it;
   - the SHA-256 of every file;
   - no name, logo or wording that suggests the model's authors endorse this. Apache 2.0 grants no trademark rights: "converted from Qwen3-Next-80B-A3B, by Alibaba Cloud" is a fact; naming a repository after the model is not.

2. **Models whose file says nothing about a licence.** Nothing is published until the original page has been read. This is not a formality: of the four models converted here, two had lost the `general.license` field on the way, through somebody's re-quantization, although the models themselves are Apache 2.0. **The metadata is not the licence**; the model's page is.

   A GGUF that went through a third party has two hands on it: the model's authors and whoever quantized it. Apache 2.0 lets the second redistribute and lets this project redistribute in turn, but the attribution is owed to both. Where the chain is long — a checkpoint quantized to four bits, brought back to half precision and quantized again — the file is better left alone, not for the licence but because nobody can honestly say what is in it.

3. **Models under a community or research licence** (Llama, Gemma up to Gemma 3, and the like - Gemma 4 is Apache 2.0, on Google's page): **nothing is published, ever**. Their terms travel with the weights, and some of them forbid redistribution outright or attach conditions this project will not carry for its users. Convert them yourself, from the copy you downloaded under the terms you accepted.

Today there is nothing to fetch, and that is on purpose: the recipe above rebuilds every one of these files exactly, so publishing them would only move bytes that anyone can make. Should that change, converted models would live in the project's model repositories on Hugging Face, not in this one: a file of forty gigabytes has no business in a source tree, and GitHub will not take it — 100 MB a file, 2 GB with Git LFS, 2 GB an asset in a release.

## If you convert a model yourself

You are the one redistributing it, if you pass it on. Check the licence of the model **and** of the GGUF you converted (they may be different hands), keep the notices, say what you changed. The metadata Janas carries over can tell you where to start looking:

```sh
bin/x86_64-linux/jns_check model.jns
```
