/* SPDX-License-Identifier: GPL-3.0-or-later
   Copyright (C) 2026 Maurizio Cammalleri */
/*
 * janas/llm.h - the public C API of Janas-LLM.
 *
 * A model is opened once (weights stay on disk; experts are streamed from
 * it), then a chat holds a conversation with it: messages go in as UTF-8
 * text, the reply comes out piece by piece on request, with no callbacks.
 *
 * Conventions, chosen for foreign-function interfaces (BASIC MODERN, the
 * dialect Prabanta implements, among them):
 * - objects are opaque handles; no struct is passed or returned by value;
 * - fixed-width types only; strings are UTF-8, as a pointer and a byte
 *   length (a length of -1 means NUL-terminated);
 * - every call that can fail returns an int32_t code (JANAS_LLM_OK or a
 *   negative JANAS_LLM_E...); janas_llm_last_error() describes the last
 *   failure on the calling thread;
 * - parameter structs start with their own size: fill them with the
 *   _default function, change the fields needed, pass their address;
 * - memory the library returns (handles) is freed by the library; buffers
 *   are the caller's.
 * A model and its chat are used from one thread at a time.
 */
#ifndef JANAS_LLM_H
#define JANAS_LLM_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#if defined(_WIN32)
#define JANAS_LLM_API __declspec(dllexport)
#elif defined(__GNUC__)
#define JANAS_LLM_API __attribute__((visibility("default")))
#else
#define JANAS_LLM_API
#endif

#define JANAS_LLM_ABI_VERSION 1

#define JANAS_LLM_OK 0
#define JANAS_LLM_DONE 1      /* janas_llm_chat_next: the reply is over */
#define JANAS_LLM_EINVAL (-1) /* invalid argument */
#define JANAS_LLM_ENOMEM (-2) /* out of memory */
#define JANAS_LLM_EOPEN (-3)  /* model file missing, unreadable, invalid */
#define JANAS_LLM_EMODEL (-4) /* model not supported (architecture, chat) */
#define JANAS_LLM_EFULL (-5)  /* the context is full */
#define JANAS_LLM_EBUSY (-6)  /* the model already has a chat */
#define JANAS_LLM_ESMALL (-7) /* buffer too small */
#define JANAS_LLM_EFAIL (-8)  /* internal failure */
#define JANAS_LLM_ELIMIT (-9) /* the prompt is longer than max_input */

/* Power modes: eco never uses the GPU where it would only buy speed with
   power; max uses whatever is fastest; auto is max: the engine does not
   follow the power source, which would override the user's own energy
   settings (until December 2026 auto was eco on battery). */
#define JANAS_LLM_MODE_AUTO 0
#define JANAS_LLM_MODE_ECO 1
#define JANAS_LLM_MODE_MAX 2

/* The lowest quality the engine may choose on its own (min_quality) */
#define JANAS_LLM_QUALITY_LOWEST (-1)
#define JANAS_LLM_QUALITY_LOW 0
#define JANAS_LLM_QUALITY_MEDIUM 1
#define JANAS_LLM_QUALITY_HIGH 2

typedef struct janas_llm janas_llm;           /* an open model */
typedef struct janas_llm_chat janas_llm_chat; /* a conversation */

/* JANAS_LLM_ABI_VERSION of the library: check it against the header's. */
JANAS_LLM_API int32_t janas_llm_abi_version(void);

/* The last failure on this thread, as text (never NULL). */
JANAS_LLM_API const char *janas_llm_last_error(void);

struct janas_llm_params {
    uint32_t size;        /* sizeof(struct janas_llm_params) */
    uint32_t n_ctx;       /* context, in tokens (default 16384) */
    uint64_t cache_bytes; /* RAM for streamed experts; 0: the free memory
                             less what the model needs, leaving a fifth of
                             the machine's memory free (default) */
    const char *mtp_path; /* the model's multi-token prediction block, for
                             faster replies; NULL: none (default) */
    /*
     * A small model of the same family, sharing this one's vocabulary, to
     * guess the next tokens so that several can be verified in one pass.
     * NULL: none (default), and then the guesses are copied from the
     * conversation instead, which is free and much less often right. Worth
     * it on a dense model, where a second token in a pass costs about six
     * per cent; on a mixture of experts a second token costs nearer thirty,
     * because it routes to other experts, and a whole model guessing is too
     * dear. Qwen3-0.6B for Qwen3-4B gives about 1.14x.
     *
     * "self": the model's own file. For a model that runs a block of its
     * layers several times (NVIDIA's Dory 2.0) a drafting model runs it
     * once, so the model drafts at one loop the tokens it verifies at the
     * loops asked; it is opened a second time, with its weights in memory
     * a second time.
     */
    const char *draft_path;
    int32_t mode;        /* JANAS_LLM_MODE_* (default auto) */
    int32_t no_preload;  /* 1: do not fill the expert cache at open with the
                            experts this machine used most with this model
                            (a profile in ~/.cache/janas). Preloading costs
                            a few seconds once and saves the first replies
                            from finding their experts one token at a time */
    int32_t expert_bits; /* bits per weight of the experts' down matrix,
                            2, 4 or 6, for model files that hold it in bit
                            planes; 0 or 6: all of it, the weights as they
                            were quantized (default) */
    int32_t attn_scores; /* JANAS_LLM_ATTN_* (default auto) */
    /* memory left free for other programs when the expert cache takes the
       rest (cache_bytes 0); 0: a fifth of the machine's memory, at least
       2 GiB (default). More keeps a busy desktop out of swap, at the price
       of a smaller cache on a model larger than the memory */
    uint64_t reserve_bytes;
    /* bits per weight of the output head, the largest matrix read whole at
       every token. 4: when the file holds it at six bits (Q6_K), it is
       requantized to four (Q4_K) as the model opens - a second or two - for
       a few per cent more tokens a second and answers a little less close
       to the original weights. On 400 tokens against llama.cpp the most
       likely token agreed 372 times where 383 on Qwen3.5-9B (Italian prose;
       4.6% faster), 372 where 382 on Qwen3-Next-80B-A3B (Italian prose;
       2.8% faster), 387 where 392 on Qwen3-30B-A3B (C source). Where the
       head is the token embeddings, as in the small Qwen, the table is
       requantized for both: Qwen3.5-2B 9% faster, 352 where 376. 0 or 6:
       as in the file (default) */
    int32_t head_bits;
    /*
     * The lowest quality the engine may go down to on its own, where the
     * machine is short of memory for the experts and would wait for the disk
     * at every token: JANAS_LLM_QUALITY_*. LOW (default): the experts at four
     * bits when they do not all fit in memory (5 to 7 positions of 400 where
     * the most likely token differs from all six). LOWEST: that, and with
     * less than a fifth of them in memory the light ones not in RAM left out
     * (Nemotron 3.5 Bolt with 2.7 GB: 391 of 400 against llama.cpp where 396,
     * 6% faster); the reply then depends on what happens to be in memory, on
     * the block a token is computed in and on the drafts, so the same prompt
     * can give another text - which is why it is no longer the default
     * (until December 2026 LOW did it). MEDIUM: four bits. HIGH: every bit of
     * every expert the router chose. With the memory to hold them all, all
     * four read the same. The levers
     * a caller sets (expert_bits, head_bits, janas_llm_set_experts) are its
     * own choice and stand whatever this says.
     */
    int32_t min_quality;
    /* 1: no multi-token prediction at all, not even the block a model's
       own file carries (Ternary-Bonsai-2.5-27B's -mtp files, the Qwen3.5
       and Qwen3.6 mixtures), which is otherwise loaded with it; mtp_path
       is then left alone too. 0: mtp_path's block, or the file's own
       (default) */
    int32_t no_mtp;
    /*
     * The numbers of the KV cache, JANAS_LLM_KV_*. AUTO (default): the
     * engine's choice - sixteen-bit integers for Gemma 4, whose unscaled
     * scores feel an eight-bit key; eight bits for the others, or K8V4 where
     * the memory would not hold every expert beside an eight-bit cache. The
     * others are for whoever knows what they want: 8 and 16 (integers with a
     * scale per position and KV head), K8V4 (keys at eight bits, values at
     * four in groups of 32 after a fixed turn of the row: 22% fewer bytes
     * than 8, an error some 1.5 times its own), FP16 (half floats, as
     * llama.cpp keeps it: numbers past 65504 held there, and said), BF16
     * (bfloat16, as a model's PyTorch reference keeps it). A model whose
     * cache has a format of its own (DeepSeek-V4) keeps it and says so; K8V4
     * wants heads of a power of two numbers, 32 at least, and is 8 where
     * they are not (said too). The environment variable JANAS_KV (auto, 8,
     * 16, k8v4, fp16, bf16) overrides.
     */
    int32_t kv_mode;
    /*
     * For a model that runs a block of its layers several times (NVIDIA's
     * Dory 2.0: one to four loops, more loops for a better answer at more
     * computing a token): how many. 0 (default): the number its file says;
     * a number past the model's most is that most. A model without loops
     * takes no notice. The environment variable JANAS_DORY_LOOPS overrides.
     */
    int32_t loops;
    /*
     * ... and where such a model's looped attentions keep their keys and
     * values, JANAS_LLM_LOOP_CACHE_*. AUTO (default): as its file says.
     * PER_LOOP: a cache a loop. LAST_LOOP: one cache, each loop writing
     * over the loop before - the memory of one loop whatever their number,
     * answers close to PER_LOOP's, and a reply that depends on how many
     * tokens a pass holds. The environment variable JANAS_DORY_CACHE
     * (per_loop, last_loop) overrides.
     */
    int32_t loop_cache;
};

#define JANAS_LLM_LOOP_CACHE_AUTO 0
#define JANAS_LLM_LOOP_CACHE_PER_LOOP 1
#define JANAS_LLM_LOOP_CACHE_LAST_LOOP 2

#define JANAS_LLM_KV_AUTO 0
#define JANAS_LLM_KV_8 1
#define JANAS_LLM_KV_16 2
#define JANAS_LLM_KV_K8V4 3
#define JANAS_LLM_KV_FP16 4
#define JANAS_LLM_KV_BF16 5

/*
 * How the attention scores are computed. EXACT reads the query as it is and
 * sums in floating point. FAST reads it as sixteen-bit integers with a scale
 * of its own: the sum is then an exact integer one, which the machine does
 * about twice as fast, and the error it adds is the query's quantization - a
 * relative 3e-5, against the 4e-3 the eight-bit keys and values already
 * carry. FAST also weighs the values with sixteen-bit integers, whose
 * rounding adds at most a few 1e-4 to an output (no difference measured on
 * a model's logits). AUTO is FAST wherever the keys and values are
 * eight-bit integers and the heads' width a multiple of sixteen: the same
 * bits on every instruction set, for a token alone or in any block, and
 * faster than EXACT at every length measured (until 16 December 2026 the
 * engine timed the two and switched between them, so the same token could
 * take one way alone and the other in a block). EXACT is for comparison.
 * The environment variable JANAS_ATTN (float, int16, auto) overrides
 * whatever the program asks for.
 */
#define JANAS_LLM_ATTN_AUTO 0
#define JANAS_LLM_ATTN_EXACT 1
#define JANAS_LLM_ATTN_FAST 2

JANAS_LLM_API void janas_llm_params_default(struct janas_llm_params *p);

/* Opens a model file (.jns). p may be NULL for the defaults. */
JANAS_LLM_API int32_t janas_llm_open(const char *path,
                                     const struct janas_llm_params *p,
                                     janas_llm **out);
JANAS_LLM_API void janas_llm_close(janas_llm *llm);

/*
 * The memory a model would take, before opening it, with the parameters
 * janas_llm_open would get (n_ctx, mtp_path; p may be NULL): *fixed, what
 * it needs whatever its expert cache - the resident weights, the keys and
 * values of n_ctx tokens, the attention's partial results, a pass's
 * scratch, an MTP file - and *experts, an expert cache holding every expert
 * (a dense model needs all of it: its feed-forward weights are read at
 * every token, in order). The reckoning janas_llm_open makes for its
 * automatic cache_bytes. Either pointer may be NULL.
 */
JANAS_LLM_API int32_t janas_llm_estimate(const char *path,
                                         const struct janas_llm_params *p,
                                         uint64_t *fixed, uint64_t *experts);
/* The memory an open model holds: its resident weights, its expert cache
   (all of it allocated, filled as experts are read), and the keys and
   values of its context with their scales (allocated for all of n_ctx,
   filled as the context grows). Either pointer may be NULL. */
JANAS_LLM_API int32_t janas_llm_memory(const janas_llm *llm, uint64_t *resident,
                                       uint64_t *cache, uint64_t *kv);
/* The mode of an open model's KV cache (JANAS_LLM_KV_*, never AUTO: what
   the engine chose), or -1 without a model. */
JANAS_LLM_API int32_t janas_llm_kv_mode(const janas_llm *llm);
/* The loops an open model runs its block of layers (janas_llm_params.loops,
   resolved), and the most it may be asked for; 0 for a model that has no
   such block. */
JANAS_LLM_API int32_t janas_llm_loops(const janas_llm *llm);
JANAS_LLM_API int32_t janas_llm_max_loops(const janas_llm *llm);
/* A mode's name ("auto", "8", "16", "k8v4", "fp16", "bf16"), and the mode
   of a name ("f16" too), -1 for none. */
JANAS_LLM_API const char *janas_llm_kv_name(int32_t mode);
JANAS_LLM_API int32_t janas_llm_kv_parse(const char *name);

/*
 * The model's multi-token prediction file, looked for beside it: a .jns in
 * the same directory named for the model - the file the catalog names for
 * a model of the catalog, else the model's file name without ".jns" (or
 * without its quantization too) followed by "-mtp" or "-eagle3" - that
 * fits the model by its header and metadata - Gemma 4's assistant, an MTP
 * block made by hf2jns_mtp, an EAGLE-3 head made by hf2jns_eagle3 or a
 * DFlash-2 drafter (Muse-Glimmer's, converted by gguf2jns) - the
 * one sharing the longest start with the model's name
 * if several do. None for a model with its own MTP layer inside its file.
 * Writes its path (at most cap bytes, NUL-terminated) for
 * janas_llm_params.mtp_path; the model is not opened. JANAS_LLM_EOPEN when
 * there is none; JANAS_LLM_EMODEL when a file beside the model was not
 * taken, its name or its header not the model's, or the model having its
 * own block: janas_llm_last_error() says which file and why, in one line.
 * janas_llm_open never looks by itself: the caller decides.
 */
JANAS_LLM_API int32_t janas_llm_find_mtp(const char *model_path, char *out,
                                         int32_t cap);

/* The model's name from its metadata ("Qwen3 Next 80B A3B Instruct"; empty
   if the file has none). Writes at most cap bytes, NUL-terminated; *len gets
   the full length. */
/*
 * Whether the GPU may be given work at all. It is opened unless the mode is
 * eco, and the engine then decides pass by pass whether it helps; this says
 * no to the whole question. Fails where the machine has no usable GPU.
 */
JANAS_LLM_API int32_t janas_llm_set_gpu(janas_llm *llm, int32_t on);

JANAS_LLM_API int32_t janas_llm_name(const janas_llm *llm, char *buf,
                                     int32_t cap, int32_t *len);

/* The system message the programs of Janas give the model when none is
   asked for: its name is Janas, and it says which model it thinks with and
   which engine runs it. Text as for janas_llm_name. */
JANAS_LLM_API int32_t janas_llm_default_system(const janas_llm *llm, char *buf,
                                               int32_t cap, int32_t *len);

/*
 * The engine tunes itself while it runs: for each kind of pass (one token,
 * a few, a short block, a prompt's long blocks) it tries the configurations
 * the machine offers (thread counts, the GPU) and keeps the fastest,
 * remembering its choices per machine and model in ~/.cache/janas/.
 * janas_llm_set_mode changes the power mode; janas_llm_tuning describes the
 * current choices.
 */
JANAS_LLM_API int32_t janas_llm_set_mode(janas_llm *llm, int32_t mode);
JANAS_LLM_API int32_t janas_llm_tuning(const janas_llm *llm, char *buf,
                                       int32_t cap, int32_t *len);

/*
 * Calibration: for each kind of pass the engine tries the configurations
 * the machine offers - threads, GPU, NPU - and keeps the fastest; where a
 * GPU or an NPU only matches the CPU, that one, which draws less power. The
 * choices are saved per machine and model, and never revisited on the
 * engine's own: janas_llm_retune forgets them (a new GPU, a new driver).
 * Without a calibration the tries are made on the passes of use, each one
 * a pass slower than it needs to be, over a session or more.
 *
 * janas_llm_calibrate runs the tries now, on passes of its own over a text
 * of its own (prompts of 2,048 tokens or the context, then single tokens,
 * drafts' and short turns' passes), until every kind of pass has its
 * choice: from a few minutes on a small model to some tens on a large one
 * or a slow disk (janas_llm_calibrate_long). It needs the model's own
 * conversation free: call it before janas_llm_chat_create, after
 * janas_llm_chat_reset, or after janas_llm_chat_destroy (JANAS_LLM_EBUSY
 * otherwise). fn, which may be NULL,
 * is called after every pass with where it stands; returning nonzero stops
 * the calibration, which then returns JANAS_LLM_OK with the tries made so
 * far saved (the next one goes on from them).
 */
#define JANAS_LLM_CAL_LOADING 0 /* the expert cache still filling: waiting */
#define JANAS_LLM_CAL_TRYING 1  /* a pass has been run */
#define JANAS_LLM_CAL_DONE 2    /* every kind of pass has its choice */
struct janas_llm_calibration {
    int32_t size;     /* sizeof(struct janas_llm_calibration) */
    int32_t stage;    /* JANAS_LLM_CAL_* */
    int32_t kind;     /* the pass: 0 one token (replies), 1 two to sixteen
                         (drafts' checks), 2 a prompt's blocks, 3 a short
                         turn; -1 none */
    int32_t threads;  /* what it ran on: threads, 0 none */
    char devices[24]; /* "CPU", "CPU + GPU", "CPU + NPU", "CPU + GPU + NPU",
                         "CPU alone" (without the GPU's fast prompt) */
    double fraction;  /* of the tries, 0 to 1 */
    double seconds;   /* since the calibration began */
};
typedef int32_t (*janas_llm_calibrate_fn)(
    void *user, const struct janas_llm_calibration *where);
JANAS_LLM_API int32_t janas_llm_calibrate(janas_llm *llm,
                                          janas_llm_calibrate_fn fn,
                                          void *user);
/* 2 when every kind of pass has its choice (calibrated, or saved before),
   1 when some tries were made, 0 when none; a negative error. */
JANAS_LLM_API int32_t janas_llm_tuned(const janas_llm *llm);
/* This model's saved choices on this machine forgotten, the tries to be
   made again (janas_llm_calibrate, or the passes of use). */
JANAS_LLM_API int32_t janas_llm_retune(janas_llm *llm);
/* 1 when the calibration may well take some tens of minutes (a model
   larger than the memory, or a large one), 0 a few minutes: a guess for
   the user's warning, not a measure. */
JANAS_LLM_API int32_t janas_llm_calibrate_long(const janas_llm *llm);
/* What the energy-saving mode (JANAS_LLM_MODE_ECO: no GPU) costs, from the
   calibration's measures: *prompt and *reply get how much longer a
   prompt's blocks and a reply's tokens take, as a fraction (0.25: a
   quarter longer; 0: as fast), or -1 when not measured. So that a front
   end tells the user what the choice costs before it is made. */
JANAS_LLM_API int32_t janas_llm_eco_cost(const janas_llm *llm, double *prompt,
                                         double *reply);

/*
 * The hardware the choices depend on, a line each: "cpu: ...", "memory:
 * ...", "gpu: ..." (with its driver), "npu: ..." ("none", or "?" where this
 * start does not know: a device left off by a setting). The record of the
 * hardware the choices were made on is kept in ~/.cache/janas/hardware.txt:
 * janas_llm_hardware_check returns 0 when the machine is as recorded, 1
 * when it changed - a GPU, a driver, the memory: buf then has a line per
 * change, "gpu: before -> now", and the saved choices may no longer be the
 * best, so a front end offers to calibrate again (janas_llm_retune, then
 * janas_llm_calibrate) - and 2 when there is no record yet.
 * janas_llm_hardware_accept records the machine as it is now: after a
 * calibration, or when the user keeps the choices all the same. Text as for
 * janas_llm_name.
 */
JANAS_LLM_API int32_t janas_llm_hardware(const janas_llm *llm, char *buf,
                                         int32_t cap, int32_t *len);
JANAS_LLM_API int32_t janas_llm_hardware_check(const janas_llm *llm, char *buf,
                                               int32_t cap, int32_t *len);
JANAS_LLM_API int32_t janas_llm_hardware_accept(const janas_llm *llm);

/*
 * How many experts every token uses, of the count the model was trained with
 * (*used and *most, either may be NULL). Using fewer reads fewer bytes per
 * token, so replies come faster and lose a little quality: the experts left
 * out are those the router weights least. With Qwen3-Next-80B-A3B, eight of
 * its ten keep the most likely token in 387 positions of 400 against 394 for
 * all ten. n of 0 restores the model's own count; the change applies from the
 * next reply. Where the cache holds less than a fifth of the experts and the
 * caller asked for JANAS_LLM_QUALITY_LOWEST, the engine leaves out the light
 * experts that are not in RAM rather than read them; setting a number here,
 * 0 included, turns that off.
 */
JANAS_LLM_API int32_t janas_llm_experts(const janas_llm *llm, int32_t *used,
                                        int32_t *most);
JANAS_LLM_API int32_t janas_llm_set_experts(janas_llm *llm, int32_t n);

/*
 * Bits per weight the experts' down matrix is read with: 6 (all of it), 4 or
 * 2. A model file may hold that matrix as three planes of two bits, so the
 * engine can read a prefix of every expert - fewer bytes from disk and more
 * experts in the same memory - at some cost in quality. Chosen when the model
 * is opened (janas_llm_params.expert_bits); this tells what is in use, which
 * is 6 for a file without planes.
 */
JANAS_LLM_API int32_t janas_llm_expert_bits(const janas_llm *llm);

/* How the attention scores are being computed: JANAS_LLM_ATTN_EXACT or
   JANAS_LLM_ATTN_FAST, never AUTO. */
JANAS_LLM_API int32_t janas_llm_attn_scores(const janas_llm *llm);

/*
 * How the filling of the expert cache is going: *done of *total experts.
 * It runs while the machine is idle, so a front end can show it. Both are
 * zero when there was no profile of this machine to fill it from. Once it
 * is over *total is *done, also when it ended short of what it meant to
 * load: the conversation's own requests had filled the cache first.
 */
JANAS_LLM_API int32_t janas_llm_preload(const janas_llm *llm, int64_t *done,
                                        int64_t *total);

/*
 * The NPU's preparation. The first passes it takes in a session, the
 * blocks of a prompt, wait while it is made ready: the weights it reads
 * copied in eight bits and its graphs compiled, seconds to a minute (about
 * a minute for Qwen3-4B on a Core Ultra 9 185H). 1 while that goes on, with
 * *done of *total graphs made (*total 0 when not known ahead) and *seconds
 * since it began; 0 otherwise, *seconds then the time the session's
 * preparations took. Callable from another thread while the engine works,
 * as janas_llm_preload, so that a front end can show it; without an NPU 0
 * and zeros.
 */
JANAS_LLM_API int32_t janas_llm_npu_preparing(const janas_llm *llm,
                                              int32_t *done, int32_t *total,
                                              double *seconds);

/* A short description of the model ("qwen3next, 48 layers, ..."). Writes at
   most cap bytes, NUL-terminated; *len gets the full length. */
JANAS_LLM_API int32_t janas_llm_describe(const janas_llm *llm, char *buf,
                                         int32_t cap, int32_t *len);

/*
 * Embeddings, from models trained to give them (Qwen3-Embedding): the
 * model's metadata says how the states of a text's tokens make one vector.
 * janas_llm_embed_dim: the length of the vector, 0 for a model that gives
 * none. janas_llm_embed: the vector of a text, of unit length, into out
 * (room for dim numbers): all of it when dim is 0 or larger than the
 * model's, else its first dim numbers made unit length again - what models
 * trained for it (Matryoshka) allow; *n gets its length and *tokens (may be
 * NULL) how many tokens the text took. JANAS_LLM_EBUSY while the model has
 * a chat: the text would overwrite the conversation.
 */
JANAS_LLM_API int32_t janas_llm_embed_dim(const janas_llm *llm);
JANAS_LLM_API int32_t janas_llm_embed(janas_llm *llm, const char *text,
                                      int32_t len, int32_t dim, float *out,
                                      int32_t *n, int32_t *tokens);

/*
 * Tokens. janas_llm_tokenize: the ids of a text, at most max; *n gets the
 * full count (JANAS_LLM_ESMALL when above max). With special, the model's
 * special tokens written in the text become their ids. janas_llm_token_text:
 * the bytes of one token (it can end inside a UTF-8 character).
 */
JANAS_LLM_API int32_t janas_llm_tokenize(const janas_llm *llm, const char *text,
                                         int32_t len, int32_t special,
                                         int32_t *ids, int32_t max, int32_t *n);
JANAS_LLM_API int32_t janas_llm_token_text(const janas_llm *llm, int32_t id,
                                           char *buf, int32_t cap,
                                           int32_t *len);

/*
 * A conversation's parameters. The sampling's, where negative (the
 * default, -1), are the model's own: what its makers recommend, as its
 * file says (general.sampling.*, which llama.cpp's converter takes from
 * the model's generation_config.json), and Janas's where it says nothing
 * - temperature 0.7, top_k 20, top_p 0.8, min_p 0, no repetition penalty,
 * no mirostat. janas_llm_chat_sampling says what a chat samples with.
 */
struct janas_llm_chat_params {
    uint32_t size;     /* sizeof(struct janas_llm_chat_params) */
    float temperature; /* 0: always the most likely token */
    int32_t top_k;     /* 0: no limit */
    float top_p;       /* 1: no limit */
    float min_p;       /* 0: no limit */
    uint64_t seed;     /* 0: a new one each chat (default) */
    int32_t speculate; /* 1: draft tokens ahead when it pays, with the
                          MTP block if open, else from the context
                          (default); 0: never. The text is the same. */
    int32_t max_reply; /* tokens per reply; 0: no limit (default) */
    int32_t thinking;  /* models that reason before replying (Qwen3.5 and
                          later): 1 reasoning on, 0 off, -1 the model's own
                          default (default), which is on where
                          janas_llm_reasoning_advised says so */
    int32_t recap;     /* when the context fills and the oldest exchanges
                          have to go, first ask the model for a short recap
                          of them, which stays in the window: 1 yes
                          (default), 0 no - the oldest turns are simply
                          forgotten */
    /* OpenAI's penalties (default 0): a token's logit loses presence once
       it has appeared in the reply, and frequency for every time it has */
    float presence_penalty, frequency_penalty;
    int32_t logprobs;     /* 1: keep the log-probability of every token of
                             the reply (janas_llm_chat_token); 0: no (default) */
    int32_t top_logprobs; /* and that many of the most likely alternatives,
                             0..20 (default 0) */
    /* the longest prompt a reply is given, in tokens, below what the
       context holds: a conversation loaded (janas_llm_chat_load, _run) or
       a message sent whose prompt would be longer fails with
       JANAS_LLM_ELIMIT and nothing is computed; janas_llm_chat_stats then
       has its length in prompt_tokens, and how it is made up. Nothing is
       ever cut to fit. 0: no limit but the context (default) */
    uint32_t max_input;
    /* the longest answer, in tokens, the reasoning not counted (the text
       and the tool calls a reader gets): what a client means by a limit
       when it does not know the model reasons first. The reply ends with
       JANAS_LLM_FINISH_LENGTH there, like at max_reply, which counts the
       reasoning too and still applies. 0: no limit (default) */
    int32_t max_answer;
    /* the longest reasoning, in tokens, for the models that reason: one
       still reasoning there has it closed - the engine writes a sentence
       ("I have thought enough; now I give the answer.") and the closing
       mark as if the model had - and goes on with its answer, which
       max_answer and max_reply still limit; the sentence is reasoning, a
       dozen tokens past the limit. 0: no limit (default) */
    int32_t max_reasoning;
    /*
     * llama.cpp's sampling, with its names and meanings, all off unless
     * set (or the model's, where negative and its file says).
     * repeat_penalty: a token among the last repeat_last_n has its logit
     * divided by it when positive, multiplied when not (1: off);
     * repeat_last_n: that window, which presence_penalty and
     * frequency_penalty then count in too (0: the whole reply).
     */
    float repeat_penalty;
    int32_t repeat_last_n;
    float typical_p;   /* locally typical sampling (1: off) */
    float top_n_sigma; /* the logits within n standard deviations of the
                          best (0: off) */
    /* XTC: with this probability, every choice more likely than the
       threshold but the least likely of them is left out (0: off) */
    float xtc_probability, xtc_threshold; /* threshold: default 0.1 */
    /* DRY: a token that would go on repeating a run of the last
       dry_last_n tokens (0: the whole reply) longer than
       dry_allowed_length loses dry_multiplier x dry_base^(length -
       allowed) of its logit; runs stop at dry_breakers' tokens, a JSON
       array of strings ("": llama.cpp's ["\n", ":", "\"", "*"]) */
    float dry_multiplier;                   /* 0: off */
    float dry_base;                         /* default 1.75 */
    int32_t dry_allowed_length, dry_last_n; /* default 2, 0 */
    char dry_breakers[256];
    /* mirostat 1 or 2 in place of top_k, top_p...: the surprise tau
       aimed at, learned at the rate eta (0: off; default 5, 0.1) */
    int32_t mirostat;
    float mirostat_tau, mirostat_eta;
    /* the temperature +- dynatemp_range, hotter where the model is unsure
       (the entropy, to dynatemp_exponent: default 1); 0: off */
    float dynatemp_range, dynatemp_exponent;
    /* the order of the stages, llama.cpp's names separated by ';'
       ("penalties;dry;top_n_sigma;top_k;typ_p;top_p;min_p;xtc;temperature",
       llama.cpp's own order) or its letters ("edskypmxt"); penalties and
       dry change the whole row first wherever they stand. "": the model's
       (general.sampling.sequence), or Janas's, top_n_sigma, top_k, typ_p,
       temperature, top_p, min_p, xtc. */
    char samplers[128];
};

JANAS_LLM_API void
janas_llm_chat_params_default(struct janas_llm_chat_params *p);
/* What c samples with: its parameters with the model's own in place of
   the negative ones, and Janas's where the model says nothing; samplers
   holds the order in llama.cpp's names. */
JANAS_LLM_API int32_t janas_llm_chat_sampling(
    const janas_llm_chat *c, struct janas_llm_chat_params *out);
/* The same for parameters p of a chat on this model (NULL: the defaults,
   which are the model's recommendation itself). */
JANAS_LLM_API int32_t janas_llm_sampling(const janas_llm *llm,
                                         const struct janas_llm_chat_params *p,
                                         struct janas_llm_chat_params *out);

/* A conversation with the model (one at a time per model). p may be NULL. */
JANAS_LLM_API int32_t
janas_llm_chat_create(janas_llm *llm, const struct janas_llm_chat_params *p,
                      janas_llm_chat **out);
JANAS_LLM_API void janas_llm_chat_destroy(janas_llm_chat *c);

/*
 * Several conversations at once on one model, each with its own keys,
 * values and recurrent state: janas_llm_chat_create_parallel makes another
 * one beside the model's (the one janas_llm_chat_create makes), and
 * janas_llm_chats_step moves the n chats given on together - each one's
 * next block of prompt or its next token in one pass, every weight read
 * once for all of them - after which janas_llm_chat_next gives each its
 * piece as it would alone; a chat that needs a pass the step did not give
 * it runs one by itself. The replies are those each would write alone (no
 * drafts in such steps, and a chat that went through them drafts no more
 * from its MTP block until it starts again). janas_llm_parallel_ok: 1 when
 * the model takes several conversations (not DeepSeek-V4 nor Inkling yet,
 * nor in Nucleus mode). JANAS_LLM_EMODEL otherwise.
 */
JANAS_LLM_API int32_t janas_llm_parallel_ok(const janas_llm *llm);
/* The memory a parallel chat takes, in bytes: its keys and values for the
   whole context and its recurrent state. */
JANAS_LLM_API int64_t janas_llm_parallel_bytes(const janas_llm *llm);
JANAS_LLM_API int32_t janas_llm_chat_create_parallel(
    janas_llm *llm, const struct janas_llm_chat_params *p,
    janas_llm_chat **out);
JANAS_LLM_API int32_t janas_llm_chats_step(janas_llm_chat **chats, int32_t n);

/*
 * Several replies to one prompt, the prompt read once. After
 * janas_llm_chat_hold_input, the janas_llm_chat_next that finishes reading
 * the chat's prompt returns there, before the reply's first token (OK,
 * nothing written): the prompt is then all computed but its last token.
 * janas_llm_chat_copy gives dst - a parallel chat, or the model's - what
 * src has computed of its conversation, as if dst had read it itself; a
 * load of the same prompt on dst then reads only its last token, and the
 * two replies go on apart (each with its own seed). A copy taken while
 * src's reply is already under way may cost dst its prompt again on a
 * model with a recurrent state, which cannot go back into it. Both on the
 * same model, neither of them in the middle of a reply's step.
 */
JANAS_LLM_API int32_t janas_llm_chat_hold_input(janas_llm_chat *c);
JANAS_LLM_API int32_t janas_llm_chat_copy(janas_llm_chat *dst,
                                          janas_llm_chat *src);

/* New parameters, from the next reply on. */
JANAS_LLM_API int32_t janas_llm_chat_set_params(
    janas_llm_chat *c, const struct janas_llm_chat_params *p);

/* Sets the system message. Only before the first message (see reset). */
JANAS_LLM_API int32_t janas_llm_chat_system(janas_llm_chat *c, const char *text,
                                            int32_t len);

/*
 * Reads the system message and the tools now, before the first message, a
 * block at a time: 1 while more is left, 0 when they are read (or there is
 * nothing to read, or the conversation has started), or an error. done and
 * total (either may be NULL) say how many of their tokens are read. With
 * many tools the system message is thousands of tokens, tens of seconds of
 * a large model: a program reads it while its user writes, and the first
 * message finds it read. With janas_llm_chat_keep and _keep_disk on, a
 * system message read before - in this chat, or in one before it on the
 * same model - is taken as it was, and the one read here is kept for the
 * next. Setting the system message or the tools afterwards drops what was
 * read; janas_llm_chat_send, _send_results and _load are as without it.
 */
JANAS_LLM_API int32_t janas_llm_chat_prepare(janas_llm_chat *c, int32_t *done,
                                             int32_t *total);

/*
 * A picture (the n bytes of a PNG or a JPEG) for the next user message,
 * sent (janas_llm_chat_send) or added (janas_llm_chat_add): read now by the
 * model's vision encoder - a <model>.vision.jns beside the model, made by
 * tools/hf2jns_vision (Qwen3.5) - and placed before the message's text, in
 * the order given. JANAS_LLM_EMODEL when the model has no encoder,
 * JANAS_LLM_EINVAL when the bytes are not a picture this reads. A picture
 * of more than a megapixel is made smaller (JANAS_IMAGE_MAX_TOKENS: its
 * tokens at most, 1024 by default).
 */
JANAS_LLM_API int32_t janas_llm_chat_image(janas_llm_chat *c, const void *data,
                                           int64_t n);

/*
 * A video file (the n bytes of an MP4, MOV, Matroska or WebM file whose
 * pictures are H.264, HEVC or VP9)
 * for the next user message, for the same models: decoded by Janas itself,
 * its frames picked as the model's processor picks them - two a second of
 * the video, spread evenly from its first to its last, as many as the
 * model takes at most. Each pair of frames is read by the encoder as it is
 * decoded: a long video takes its time. JANAS_LLM_EINVAL for a file this
 * does not read (another container or codec, interlaced video, more than
 * eight bits) with the reason in janas_llm_last_error.
 */
JANAS_LLM_API int32_t janas_llm_chat_video(janas_llm_chat *c, const void *data,
                                           int64_t n);

/*
 * A video for the next user message, as its frames: count pictures (each
 * the sizes[i] bytes of a PNG or a JPEG at frames[i], all of one size) and
 * the time in seconds each was taken at, for the models whose encoder
 * reads frames two by two (Muse-Glimmer 1.5; an odd count has its last
 * frame twice). Read now, as a picture is; the model's chat template says
 * where the video goes, each pair headed by its first frame's time. The
 * frames are the caller's choice: the model was trained on two a second.
 * JANAS_LLM_EMODEL when the model or its encoder reads no video,
 * JANAS_LLM_EINVAL for a frame that is not a picture, of another size than
 * the first, or more frames than the model takes.
 */
JANAS_LLM_API int32_t janas_llm_chat_video_frames(janas_llm_chat *c,
                                                  const void *const *frames,
                                                  const int64_t *sizes,
                                                  const double *times,
                                                  int32_t count);

/*
 * Sends a user message; the reply follows through janas_llm_chat_next. A
 * reply still being read is cut where it is and closed first.
 */
JANAS_LLM_API int32_t janas_llm_chat_send(janas_llm_chat *c, const char *text,
                                          int32_t len);

/*
 * What the tools answered to the calls of the last reply (see
 * janas_llm_chat_calls), in the conversation kept here: n answers, in the
 * order of the calls, texts[i] of lens[i] bytes (lens NULL, or an entry of
 * -1: NUL-terminated). The model's reply to them follows through
 * janas_llm_chat_next, as after janas_llm_chat_send; a reply still being
 * read is closed first. A caller that keeps the conversation itself gives
 * them as JANAS_LLM_ROLE_TOOL messages to janas_llm_chat_load instead.
 */
JANAS_LLM_API int32_t janas_llm_chat_send_results(janas_llm_chat *c, int32_t n,
                                                  const char *const *texts,
                                                  const int32_t *lens);

/*
 * The next piece of the reply: whole UTF-8 characters, at most cap bytes
 * (cap >= 8), not NUL-terminated, length in *len. Returns JANAS_LLM_OK with
 * a piece (possibly empty while the model works), JANAS_LLM_DONE when the
 * reply is over (*len = 0), or an error (JANAS_LLM_EFULL: the context is
 * full, the reply ends there; start over with reset).
 *
 * The prompt is read here, not when it is sent or loaded: those only build
 * it and return at once. A long prompt is read a block of tokens at a time
 * (256; 512 on the models whose feed-forwards the GPU takes whole with the
 * fast prompt), and every block returns an empty piece, so the caller has
 * control between them - to say how far the reading has gone
 * (janas_llm_chat_stats: stage, input_done of input_tokens), or to stop. On a
 * slow machine a prompt of 260,000 tokens takes hours, and this is how a
 * program shows it is working and not stuck.
 */
JANAS_LLM_API int32_t janas_llm_chat_next(janas_llm_chat *c, char *buf,
                                          int32_t cap, int32_t *len);

/* Roles of the messages of janas_llm_chat_load. */
#define JANAS_LLM_ROLE_SYSTEM 0
#define JANAS_LLM_ROLE_USER 1
#define JANAS_LLM_ROLE_ASSISTANT 2
#define JANAS_LLM_ROLE_TOOL 3 /* what a tool the model called answered */

/*
 * A whole conversation in place of the current one, the reply to its last
 * message following through janas_llm_chat_next: n messages, roles[i] one
 * of JANAS_LLM_ROLE_..., texts[i] of lens[i] bytes (lens NULL, or an entry
 * of -1: NUL-terminated). Only the first may be a system message; the last
 * must be the user's or a tool's. This is how a caller that keeps the
 * conversation itself (an HTTP client) talks to the model.
 *
 * Whatever the new conversation shares with the one already computed is not
 * read again: sending the same messages plus a new one reads only the new
 * one. The last replies are remembered with their reasoning, so an
 * assistant message that is one of them, as its answer alone, counts as the
 * same turn. Models with a recurrent state (Qwen3-Next, Qwen3.5 and 3.6)
 * can only go forward: a conversation that differs from the computed one
 * before its end is read from the start. JANAS_LLM_EFULL when the messages
 * and a reply do not fit in the context: nothing slides here.
 */
JANAS_LLM_API int32_t janas_llm_chat_load(janas_llm_chat *c, int32_t n,
                                          const int32_t *roles,
                                          const char *const *texts,
                                          const int32_t *lens);

/*
 * The same, message by message, with what janas_llm_chat_load cannot say:
 * the tool calls of an assistant's message. janas_llm_chat_begin starts an
 * empty conversation, leaving a reply still being read where it is;
 * janas_llm_chat_add appends a message; janas_llm_chat_add_call appends a call
 * to the last message, which must be the assistant's (name, and the arguments
 * as a JSON object); and janas_llm_chat_run loads it all as janas_llm_chat_load
 * does, the reply following through janas_llm_chat_next.
 */
JANAS_LLM_API int32_t janas_llm_chat_begin(janas_llm_chat *c);
JANAS_LLM_API int32_t janas_llm_chat_add(janas_llm_chat *c, int32_t role,
                                         const char *text, int32_t len);
JANAS_LLM_API int32_t janas_llm_chat_add_call(janas_llm_chat *c,
                                              const char *name,
                                              int32_t name_len,
                                              const char *args,
                                              int32_t args_len);
JANAS_LLM_API int32_t janas_llm_chat_run(janas_llm_chat *c);
/* How many tokens the conversation built would be, with the tools and the
   start of the reply, in *n: nothing is computed and the conversation
   already computed is kept. */
JANAS_LLM_API int32_t janas_llm_chat_count(janas_llm_chat *c, int32_t *n);

/*
 * The conversation as it was said: every message of the chat, from the
 * system message to the last reply, written down as they come - what was
 * sent (janas_llm_chat_send, _send_results) and what the model replied
 * (with its reasoning and its tool calls, once the reply is over), or the
 * conversation loaded (janas_llm_chat_load, _run) and its reply. A reset
 * starts a new one. janas_llm_chat_messages says how many messages there
 * are (or an error, below 0); janas_llm_chat_message gives message i's
 * role in *role (NULL: not wanted) and, as text like janas_llm_name's, the
 * part asked for: JANAS_LLM_MESSAGE_TEXT, _REASONING (empty when none), or
 * _CALLS, the calls as a JSON array of {"name", "arguments"} ("[]" when
 * none; arguments as a string of JSON).
 */
#define JANAS_LLM_MESSAGE_TEXT 0
#define JANAS_LLM_MESSAGE_REASONING 1
#define JANAS_LLM_MESSAGE_CALLS 2
JANAS_LLM_API int32_t janas_llm_chat_messages(janas_llm_chat *c);
JANAS_LLM_API int32_t janas_llm_chat_message(janas_llm_chat *c, int32_t i,
                                             int32_t what, int32_t *role,
                                             char *buf, int32_t cap,
                                             int32_t *len);
/* Its title: the first line of the first question, at most 60 bytes,
   until one is given (empty text: from the first question again). */
JANAS_LLM_API int32_t janas_llm_chat_title(janas_llm_chat *c, char *buf,
                                           int32_t cap, int32_t *len);
JANAS_LLM_API int32_t janas_llm_chat_set_title(janas_llm_chat *c,
                                               const char *text, int32_t len);

/*
 * Conversations in files. janas_llm_chat_autosave saves the conversation as
 * it goes, at each message, in a file of its own in dir (made if missing;
 * "": the default, janas_llm_chats_dir; NULL: no longer), named after the
 * time it began; a reset starts the next file, and nothing is written
 * before the first question. janas_llm_chat_file gives that file's path
 * (empty: none yet). janas_llm_chat_save writes the conversation to a file
 * of the caller's, in the same form: JSON Lines, a first line with the
 * title, the time it began, the model and its settings, then a line a
 * message. A file is never left half written: each is written beside
 * itself, then renamed over.
 *
 * janas_llm_chat_restore takes a conversation up again: one saved, or one
 * exported (below) or written by hand in Markdown (by its "## User", "##
 * Assistant" headings) or in plain text. The conversation before is over,
 * as at a reset; the one read becomes the chat's, its system message too
 * (janas_llm_chat_system may give another before the next message), and is
 * loaded whole with the next message, the reply following as usual - with
 * the same model, and with janas_llm_chat_keep_disk, without reading again
 * what was computed before. When it does not fit in the context, the oldest
 * exchanges are left out of what is loaded (not of the record). Saved as it
 * goes, a conversation from the autosave folder goes on in its own file,
 * any other in a new one. Any model can take up any conversation.
 *
 * janas_llm_chat_export writes it for people: JANAS_LLM_EXPORT_MARKDOWN
 * (headings, the reasoning folded in <details>, the calls in code blocks,
 * a line before each message that does not show and that restore reads
 * back) or JANAS_LLM_EXPORT_TEXT (plain, without the reasoning).
 */
JANAS_LLM_API int32_t janas_llm_chat_autosave(janas_llm_chat *c,
                                              const char *dir);
JANAS_LLM_API int32_t janas_llm_chat_file(janas_llm_chat *c, char *buf,
                                          int32_t cap, int32_t *len);
JANAS_LLM_API int32_t janas_llm_chat_save(janas_llm_chat *c, const char *path);
JANAS_LLM_API int32_t janas_llm_chat_restore(janas_llm_chat *c,
                                             const char *path);
#define JANAS_LLM_EXPORT_MARKDOWN 0
#define JANAS_LLM_EXPORT_TEXT 1
JANAS_LLM_API int32_t janas_llm_chat_export(janas_llm_chat *c, const char *path,
                                            int32_t format);
/* The default folder of saved conversations: $XDG_DATA_HOME/janas/chats,
   otherwise ~/.local/share/janas/chats (%LOCALAPPDATA%\janas\chats on
   Windows). */
JANAS_LLM_API int32_t janas_llm_chats_dir(char *buf, int32_t cap, int32_t *len);
/* The saved conversations of dir (NULL or "": the default), the most
   recently written first: their paths, a line each. */
JANAS_LLM_API int32_t janas_llm_chats_list(const char *dir, char *buf,
                                           int32_t cap, int32_t *len);
/* What a saved conversation is, for a list to choose from: its title, its
   model's name and the model's file (each cut to its buffer, whole
   characters; NULL: not wanted), when it was last written (seconds since
   1970) and how many messages it has, the system message not counted. */
JANAS_LLM_API int32_t
janas_llm_chat_file_info(const char *path, char *title, int32_t title_cap,
                         char *model, int32_t model_cap, char *model_file,
                         int32_t file_cap, int64_t *updated, int32_t *messages);

/*
 * Conversations kept computed besides the current one, for a caller that
 * switches between several: an HTTP server with many clients, or a client
 * that asks on the side for titles and suggestions. When a conversation is
 * loaded (janas_llm_chat_load, _run, _prompt, _infill) and a kept one shares
 * more of it than the current one, the two change places; a current one
 * that would lose much of what it has computed is kept before it is cut.
 * At most n are kept, in at most bytes of memory (0: half of what the
 * expert cache and the margin left to other programs leave free at the time
 * of the call, at least 256 MiB); the least recently used go first.
 * n of 0 (the default) keeps none, and frees those kept. What is kept is
 * copied, not computed: memory is its only cost. Models with a recurrent
 * state (Qwen3-Next, Qwen3.5 and 3.6), which cannot go back from a reply to
 * its prompt, also keep the prompt, computed when the conversation is
 * loaded: a second reply to it does not read it again.
 */
JANAS_LLM_API int32_t janas_llm_chat_keep(janas_llm_chat *c, int32_t n,
                                          uint64_t bytes);
/* How many conversations are kept, and the memory they take (either may be
   NULL). */
JANAS_LLM_API int32_t janas_llm_chat_kept(const janas_llm_chat *c, int32_t *n,
                                          uint64_t *bytes);

/*
 * Below the memory, the disk: the conversations kept go there when they
 * leave the memory to make room, and when the chat ends, so that they
 * outlive the program - a long system message, tools included, is then
 * read once and never again. In ~/.cache/janas, in a directory of the
 * model's own, at most bytes of it (and never more than a quarter of the
 * space left on that disk); the least recently used go first. Only then,
 * not at every turn, and only where it pays, since a disk wears with what
 * is written to it: a copy of at least 1024 tokens (64 for a system message
 * read ahead) is written when reading it back spares at least 10 s and is
 * three times quicker than reading its tokens again, at the speed this
 * chat measured for its prompts (or than a file already there that holds
 * its start, and the rest read again), the file reckoned read at 1 GB/s;
 * JANAS_KEEP_DISK_MIN_SECONDS sets the 10 s, 0 turns the rule off. A copy
 * already there, the same tokens, is not written again. A file is used
 * only by a model that computes the same numbers: a file written with
 * fewer experts, or fewer of their bits, in use is deleted when found.
 * bytes of 0 (the default) turns it off; the files stay. It works with
 * janas_llm_chat_keep, not without it. janas_llm_chat_kept_disk: how many
 * files, and their bytes.
 *
 * janas_llm_chat_keep_disk_day: the bytes all the files may write in a
 * calendar day, together for every model and program using the same cache
 * directory (counted in ~/.cache/janas/keep-written.txt); past them
 * nothing more is written that day. 4 GiB by default, or
 * JANAS_KEEP_DISK_DAY in GiB; 0 never writes, the files there still read.
 * janas_llm_chat_keep_disk_flush writes now what the chat's end would
 * write (the conversation, and those kept), for a caller that wants to say
 * so before it ends the chat. janas_llm_chat_keep_disk_note: what was done
 * on the disk since the last call, as lines for the user (empty: nothing),
 * "kept on the disk for next time: 2 conversations, 1.3 GiB; 3.1 GiB
 * written today of 4 GiB", "1 conversation taken up from the disk: 4188
 * tokens, 0.24 GiB in 0.1 s; read again they would take ~37 s" (what the
 * file holds: a request may use only its start) and "not kept on the disk:
 * 1 conversation quicker read again than read back".
 */
JANAS_LLM_API int32_t janas_llm_chat_keep_disk(janas_llm_chat *c,
                                               uint64_t bytes);
JANAS_LLM_API int32_t janas_llm_chat_kept_disk(const janas_llm_chat *c,
                                               int32_t *n, uint64_t *bytes);
JANAS_LLM_API int32_t janas_llm_chat_keep_disk_day(janas_llm_chat *c,
                                                   uint64_t bytes);
JANAS_LLM_API int32_t janas_llm_chat_keep_disk_flush(janas_llm_chat *c);
JANAS_LLM_API int32_t janas_llm_chat_keep_disk_note(janas_llm_chat *c,
                                                    char *buf, int32_t cap,
                                                    int32_t *len);

/*
 * Tools the model may call: a JSON array as OpenAI's API has it, of
 * {"type": "function", "function": {"name", "description", "parameters"}}
 * (or of the functions alone); NULL or a length of 0 takes them away. They
 * are written into the system message, the way the model's chat template
 * does, so they take effect from the next conversation loaded (or from the
 * first message after a reset). JANAS_LLM_EMODEL where the model's template
 * has no tools.
 *
 * A call the model writes is held to a grammar of the functions and their
 * parameters from the moment it opens one, so its arguments are always a
 * JSON object valid against the function's schema (see
 * janas_llm_chat_format for what a schema can hold it to). The calls of a
 * reply are read with janas_llm_chat_calls and janas_llm_chat_call; they
 * are not part of the text janas_llm_chat_next returns.
 */
JANAS_LLM_API int32_t janas_llm_chat_tools(janas_llm_chat *c, const char *json,
                                           int32_t len);

/*
 * More tools the model may call, not written into the system message: the
 * program gives the model their definitions some other way - in a tool's
 * answer, as janas-chat does when the model opens one of Janas's services -
 * so that a long list need not be read before the first message. Their
 * calls are held to their grammar like the others'. Takes effect from the
 * next reply, at any point of the conversation; each call replaces what
 * the last one added (NULL or a length of 0: none). janas_llm_chat_tools
 * drops them.
 */
JANAS_LLM_API int32_t janas_llm_chat_tools_add(janas_llm_chat *c,
                                               const char *json, int32_t len);

/*
 * The chat template. Every conversation is written as the model's chat
 * template writes it (the one in its file, run by Janas's own Jinja
 * interpreter), its special tokens read only where the template writes
 * them; a model whose file has none is written in Janas's format for its
 * family.
 *
 * janas_llm_template: the template's text, the one in use
 * (JANAS_LLM_TEMPLATE_USED: the model's, or the one put in its place) or
 * the file's (JANAS_LLM_TEMPLATE_FILE); JANAS_LLM_EMODEL when there is
 * none, with why. janas_llm_set_template: a template of the caller's in
 * place of the model's for every chat (NULL: the model's again), before
 * the chats begin; JANAS_LLM_EINVAL, with the line, when it cannot be
 * read. janas_llm_chat_template: the same for one chat, over the model's.
 * janas_llm_chat_template_kwargs: what the template is given besides the
 * conversation (Hugging Face's chat_template_kwargs), a JSON object whose
 * members become its variables (NULL: none): {"enable_thinking": false},
 * {"reasoning_effort": "high"}... over Janas's own (add_generation_prompt,
 * bos_token, eos_token, and the reasoning's switch as the template names
 * it when the chat's thinking says on or off).
 *
 * janas_llm_reasoning_efforts: the reasoning efforts the template in use
 * lists, as it names them, apart by commas ("xhigh,high,low,off" for
 * Qwen4), empty when it lists none. Asked by reasoning_effort in
 * janas_llm_chat_template_kwargs, an effort the template does not list
 * becomes the nearest of those it does, by the usual names (none, minimal,
 * low, medium, high, xhigh, max; the higher of two as near: medium is
 * high on Qwen4), and a chat whose thinking is off is given its "off" or
 * "none": a template that refuses a name it does not list, or reasoning
 * at an effort of off, is never asked for either.
 */
/*
 * What Janas cannot do of what the model can, said rather than worked
 * around in silence: one line each (a file with no chat template, a
 * template that writes tool calls or reasoning in a form Janas does not
 * read in replies), empty when there is nothing; for a program to show,
 * and its user to report (Brebus does both).
 */
JANAS_LLM_API int32_t janas_llm_limits(const janas_llm *llm, char *buf,
                                       int32_t cap, int32_t *len);

#define JANAS_LLM_TEMPLATE_USED 0
#define JANAS_LLM_TEMPLATE_FILE 1
JANAS_LLM_API int32_t janas_llm_template(const janas_llm *llm, int32_t which,
                                         char *buf, int32_t cap, int32_t *len);
JANAS_LLM_API int32_t janas_llm_set_template(janas_llm *llm, const char *text,
                                             int32_t len);
JANAS_LLM_API int32_t janas_llm_chat_template(janas_llm_chat *c,
                                              const char *text, int32_t len);
JANAS_LLM_API int32_t janas_llm_chat_template_kwargs(janas_llm_chat *c,
                                                     const char *json,
                                                     int32_t len);
JANAS_LLM_API int32_t janas_llm_reasoning_efforts(const janas_llm *llm,
                                                  char *buf, int32_t cap,
                                                  int32_t *len);

/*
 * A request on the side, between two replies: a system message (NULL:
 * none) and a user message, answered greedily, with no reasoning, in at
 * most max_tokens, into buf (as the other texts: *len its length, and
 * JANAS_LLM_ESMALL when cap cannot hold it). The conversation is saved
 * first and put back after as it was: the next message continues it.
 * janas-chat asks this way for a service's layout in the user's language,
 * once. It costs the reading of the request and of the answer, and memory
 * for a copy of the conversation.
 */
JANAS_LLM_API int32_t janas_llm_chat_aside(
    janas_llm_chat *c, const char *system, int32_t system_len, const char *text,
    int32_t text_len, int32_t max_tokens, char *buf, int32_t cap, int32_t *len);

/* Whether the model calls a tool, from the next reply on: as it judges
   (AUTO, default), never (NONE), at least one (REQUIRED), or the function
   named (FUNCTION, name of len bytes). REQUIRED with a name (len bytes, or
   to its end with -1; NULL or "": any): the calls only to the functions
   whose names begin with it, where one does - janas-chat holds the reply
   after a service is opened to that service's tools. parallel 0 allows one
   call at most where calls are required. */
#define JANAS_LLM_TOOLS_AUTO 0
#define JANAS_LLM_TOOLS_NONE 1
#define JANAS_LLM_TOOLS_REQUIRED 2
#define JANAS_LLM_TOOLS_FUNCTION 3
JANAS_LLM_API int32_t janas_llm_chat_tool_choice(janas_llm_chat *c,
                                                 int32_t choice,
                                                 const char *name, int32_t len,
                                                 int32_t parallel);

/*
 * The form of the answer (the reasoning stays free), from the next reply
 * on: text (default); a JSON object; or JSON valid against a JSON Schema,
 * given as text. The answer is held to a grammar token by token, so it is
 * valid when the model ends it; a reply cut by max_reply or the context is
 * not. A grammar holds the types, the properties of an object in the
 * schema's order (the required ones always there, no others), array items
 * and bounds up to 32, string lengths up to 64, enum, const, anyOf, oneOf,
 * $ref within the schema, nullable; pattern, format and numeric bounds are
 * not enforced.
 */
#define JANAS_LLM_FORMAT_TEXT 0
#define JANAS_LLM_FORMAT_JSON 1
#define JANAS_LLM_FORMAT_SCHEMA 2
JANAS_LLM_API int32_t janas_llm_chat_format(janas_llm_chat *c, int32_t kind,
                                            const char *schema, int32_t len);

/* The tool calls of the reply so far (one is counted once it is closed),
   and call i: its name and its arguments (a JSON object), text as for
   janas_llm_name. */
JANAS_LLM_API int32_t janas_llm_chat_calls(const janas_llm_chat *c);
JANAS_LLM_API int32_t janas_llm_chat_call(const janas_llm_chat *c, int32_t i,
                                          char *name, int32_t name_cap,
                                          int32_t *name_len, char *args,
                                          int32_t args_cap, int32_t *args_len);

/* A bias added to the logits of these tokens, from the next reply on
   (OpenAI's logit_bias, -100..100); n of 0 clears it. */
JANAS_LLM_API int32_t janas_llm_chat_logit_bias(janas_llm_chat *c, int32_t n,
                                                const int32_t *ids,
                                                const float *bias);

/*
 * The tokens the replies may have, from the next token on, n of them; n of 0
 * gives back the whole vocabulary. The format's tokens that end a reply are
 * added. The model computes the logits of these tokens alone - their rows
 * of the output head copied into one matrix, the other logits -inf - so a
 * small vocabulary is also faster: the head is the model's largest matrix
 * read whole at every token (janas-nsm's --strict: the words of the Natural
 * Semantic Metalanguage). Text of tokens outside it cannot appear; words
 * made of tokens inside it can.
 */
JANAS_LLM_API int32_t janas_llm_chat_vocab(janas_llm_chat *c, int32_t n,
                                           const int32_t *ids);

/*
 * The tokens of the reply so far, one by one: janas_llm_chat_tokens counts
 * them; janas_llm_chat_token gives token i - its id, which part of the reply
 * it belongs to (JANAS_LLM_PART_...), its log-probability in the model's own
 * distribution (0 unless janas_llm_chat_params.logprobs) and its bytes
 * (text as for janas_llm_name; a token may end inside a UTF-8 character);
 * janas_llm_chat_token_top gives up to max of the most likely tokens in its
 * place (params.top_logprobs of them were kept).
 */
#define JANAS_LLM_PART_ANSWER 0
#define JANAS_LLM_PART_REASONING 1
#define JANAS_LLM_PART_CALL 2 /* inside a tool call */
#define JANAS_LLM_PART_MARK 3 /* a marker: reasoning or call opened, closed */
JANAS_LLM_API int32_t janas_llm_chat_tokens(const janas_llm_chat *c);
JANAS_LLM_API int32_t janas_llm_chat_token(const janas_llm_chat *c, int32_t i,
                                           int32_t *id, int32_t *part,
                                           float *logprob, char *buf,
                                           int32_t cap, int32_t *len);
JANAS_LLM_API int32_t janas_llm_chat_token_top(const janas_llm_chat *c,
                                               int32_t i, int32_t max,
                                               int32_t *ids, float *logprobs,
                                               int32_t *n);

/* Raw text to continue, with no chat format around it; the continuation
   follows through janas_llm_chat_next. Shared text is reused as above. The
   model's special tokens written in the text (<|im_start|>, <|fim_prefix|>,
   <|endoftext|>...) are those tokens, so that a prompt made in the model's
   own format reads as the model was trained on it. */
JANAS_LLM_API int32_t janas_llm_chat_prompt(janas_llm_chat *c, const char *text,
                                            int32_t len);

/*
 * Text to fill in between prefix and suffix, for models trained to do it
 * (their vocabulary has <|fim_prefix|>, <|fim_suffix|>, <|fim_middle|>): the
 * middle follows through janas_llm_chat_next. JANAS_LLM_EMODEL where the
 * model has no such tokens.
 */
JANAS_LLM_API int32_t janas_llm_chat_infill(janas_llm_chat *c,
                                            const char *prefix, int32_t len,
                                            const char *suffix,
                                            int32_t suffix_len);

/* 1 while the reply's pieces are the model's reasoning (between <think>
   and </think>), 0 for the answer itself. */
JANAS_LLM_API int32_t janas_llm_chat_thinking(const janas_llm_chat *c);

/* 1 where the model reasons before replying and can be told not to: its
   chat template carries the switch and its vocabulary both markers. Where
   this is 0, janas_llm_chat_params.thinking changes nothing. */
JANAS_LLM_API int32_t janas_llm_reasons(const janas_llm *llm);

/* 1 where the model answers better with its reasoning on than off
   (ZAYA1.5): a chat whose thinking is -1 reasons, and a program does well
   to start with it on and to warn whoever turns it off. Off stays a
   choice. 0 for every other model, and wherever janas_llm_reasons is 0. */
JANAS_LLM_API int32_t janas_llm_reasoning_advised(const janas_llm *llm);

/* 1 where the model's chat template takes tools (janas_llm_chat_tools). */
JANAS_LLM_API int32_t janas_llm_uses_tools(const janas_llm *llm);

/* 1 where the model reads pictures (janas_llm_chat_image): a chat format
   that places them and a vision encoder beside the model's file. */
JANAS_LLM_API int32_t janas_llm_sees(const janas_llm *llm);

/* Forgets the conversation (the system message too). */
JANAS_LLM_API int32_t janas_llm_chat_reset(janas_llm_chat *c);

struct janas_llm_chat_stats {
    uint32_t size;          /* sizeof(struct janas_llm_chat_stats) */
    uint32_t input_tokens;  /* last message, with the chat format's tokens */
    uint32_t output_tokens; /* last reply */
    uint32_t context_used, context_size; /* tokens */
    uint32_t drafted, accepted;          /* last reply, speculation */
    double input_seconds;                /* reading the message */
    double output_seconds;               /* writing the reply */
    double total_seconds;                /* from send to the end of the reply */
    /* the routed experts of message and reply: those used, those read from
       the file (not in the cache, or read ahead for them), the bytes read
       (reads ahead included, used or not), the time spent waiting */
    uint64_t experts_used, experts_read, bytes_read;
    double io_wait_seconds;
    /* passes of the reply the engine ran without drafting although drafts
       were asked for, because it judged they were not paying: when this is
       not zero the reply was slower than the drafts would have made it, and
       the engine, not the caller, decided so */
    uint32_t auto_off_passes;
    /* why the reply ended: JANAS_LLM_FINISH_... (0 while it runs) */
    int32_t finish;
    /* the whole prompt of the reply, and how much of it was already
       computed (janas_llm_chat_load, janas_llm_chat_prompt): input_tokens
       is the part read for this reply */
    uint32_t prompt_tokens, cached_tokens;
    /* --- from here on, added with ABI version 1 still (a caller that
       sets size to the older struct gets the older fields only) --- */
    /* what the reply is doing (JANAS_LLM_STAGE_...), and of input_tokens
       how many have been read: the progress while the stage is INPUT */
    int32_t stage;
    uint32_t input_done;
    /* seconds from the send (or load) to the first token of the reply, 0
       before it; seconds spent building the prompt before reading it (the
       chat format, the tokens, a kept conversation looked for) */
    double first_token_seconds, prepare_seconds;
    /* processor time the reading of the prompt took, every thread of the
       process summed: above input_seconds when several threads worked */
    double input_cpu_seconds;
    /* compute threads of the passes that read the prompt and of those that
       write the reply, as the engine chose them for this machine */
    int32_t input_threads, output_threads;
    /* memory of the conversation computed, bytes: attention's keys and
       values for context_used tokens (the recurrent state of the models
       that have one does not grow and is not counted) */
    uint64_t context_bytes;
    /* the most memory the process has held resident so far, bytes */
    uint64_t peak_rss_bytes;
    /* the prompt by where its tokens come from: the system message (the
       tools' descriptions included, which are prompt_tools of it), the
       conversation before the last message, and the last message with the
       start of the reply (the user's, or the tools' answers). The three sum
       to prompt_tokens */
    uint32_t prompt_system, prompt_tools, prompt_history, prompt_last;
    /* while the stage is INPUT: seconds left to read the prompt, an
       estimate (-1 while there is too little to go on). A token costs more
       the more context it follows, attention having more to look at, so
       the estimate follows that cost as it grows with the position rather
       than the latest speed, which would promise too little */
    double input_eta_seconds;
    /* of output_tokens, those of the reasoning; and 1 when max_reasoning
       closed it rather than the model */
    uint32_t reasoning_tokens;
    int32_t reasoning_cut;
    /* reserved: 0 and empty */
    int32_t route;
    char route_domain[32];
};

/* janas_llm_chat_stats.stage */
#define JANAS_LLM_STAGE_IDLE 0   /* no reply asked for yet */
#define JANAS_LLM_STAGE_INPUT 1  /* reading the prompt */
#define JANAS_LLM_STAGE_OUTPUT 2 /* writing the reply */
#define JANAS_LLM_STAGE_DONE 3   /* the reply is over */

/*
 * context_used counts every token the conversation holds, so after a reply
 * it is prompt_tokens + output_tokens + 1: the token that ended the reply
 * stays in the conversation (the next turn reads on from it) and is not
 * part of the reply's text or of output_tokens. A reply that ended because
 * the context was full (JANAS_LLM_FINISH_CONTEXT) leaves context_used at
 * context_size + 1: its last token was written, and there is no room left
 * to read it.
 *
 * Environment, for any program on the library, its own code unchanged:
 * JANAS_PROGRESS=s writes a line on standard error every s seconds while a
 * prompt is read (tokens read, rate, an estimate of the time left) and one
 * at the end of each reply; JANAS_METRICS=file appends the same as JSON
 * lines (events open, prompt, progress, first_token, reply), counters and
 * times only, never the text of a prompt or a reply. JANAS_METRICS_EVERY=s
 * sets how often a progress event is written (default 10).
 */

#define JANAS_LLM_FINISH_STOP 1    /* the model ended it */
#define JANAS_LLM_FINISH_LENGTH 2  /* max_reply tokens */
#define JANAS_LLM_FINISH_CONTEXT 3 /* the context is full */
#define JANAS_LLM_FINISH_ERROR 4
#define JANAS_LLM_FINISH_TOOLS 5 /* the model ended it after calling tools */

/* Counters of the last message and reply. s->size must be set. */
JANAS_LLM_API int32_t janas_llm_chat_stats(const janas_llm_chat *c,
                                           struct janas_llm_chat_stats *s);

/*
 * The engine at work, for a monitor (janas-server's /monitor): safe to
 * call from another thread than the one replying, at any time, and cheap:
 * a copy of counters the replies keep anyway.
 */
struct janas_llm_monitor {
    uint32_t size; /* sizeof(struct janas_llm_monitor) */
    /* replies since the model was opened (the one being written
       included), and the tokens they read and wrote */
    uint64_t replies, input_tokens, output_tokens;
    int32_t stage; /* the latest reply's: JANAS_LLM_STAGE_... */
    uint32_t context_size;
    /* the expert cache since the model was opened: experts asked for,
       found in memory, read from the file (missed, or read ahead and then
       used), bytes read for them and in the background, seconds the
       replies waited for them; its slots and their size (their mean where
       they differ: a model whose experts differ in size; all 0 without
       one: a dense model) */
    uint64_t experts_used, experts_hit, experts_read, bytes_read, warm_bytes;
    double io_wait_seconds;
    uint64_t cache_slots, slot_bytes;
    /* of experts_used, those missed and read for the reply; the experts
       read ahead (their bytes not in bytes_read) and those of them a layer
       then asked for; the time the reads took, in the background */
    uint64_t experts_missed, prefetch_reads, prefetch_used, prefetch_bytes;
    double io_seconds;
    /* a card with memory of its own holding experts (its tier): of the
       experts the card's passes asked for, those found there, those read
       into it and those the CPU computed; its slots and their size (all 0
       without one) */
    uint64_t tier_hits, tier_loads, tier_cpu, tier_slots, tier_slot_bytes;
    /* the process's resident memory now; the machine's, and how much of
       it is available */
    uint64_t rss_bytes, memory_bytes, memory_available;
    /* seconds the engine spent in each phase of its passes since the
       model was opened, the CPU's layer loop: computing queries, keys and
       values; attention; its output projection; the router; the experts
       or the dense feed-forward; the output head; the recurrent layers;
       the mixes of qwen4exp's streams (a pass whole on a GPU is not split
       here) */
    double phase_seconds[8];
    /* what the tuner chose for each kind of pass, its words */
    char choices[256];
    /* 1 while the look inside the layers is attached */
    int32_t layers_on;
};

/* The totals and the cache now. m->size must be set. */
JANAS_LLM_API int32_t janas_llm_monitor(janas_llm *llm,
                                        struct janas_llm_monitor *m);

/* The counters of a recent reply, as janas_llm_chat_stats gives them: k 0
   the latest (perhaps still being written), 1 the one before, up to 15.
   JANAS_LLM_DONE when there is no such reply. s->size must be set. */
JANAS_LLM_API int32_t janas_llm_monitor_reply(janas_llm *llm, int32_t k,
                                              struct janas_llm_chat_stats *s);

/*
 * A look inside the layers, for a monitor, which costs the engine while it
 * is on: each caller that wants it calls _on with 1, and with 0 when it no
 * longer does; it is gathered while one wants it, from the next step of a
 * reply, and only in the CPU's layer loop (a pass whole on a GPU is not
 * seen). Its shape: shape[0] layers, shape[1] bins of a layer's neurons and
 * of its residual, shape[2] routed experts a layer (0: a dense model).
 * janas_llm_monitor_layers gives what was gathered since the last call,
 * then starts anew: for each layer the bins' mean |activation| of the dense
 * feed-forward or a mixture's shared expert (ffn, layers * bins) and of the
 * residual after the layer at the last token of each pass (resid), and for
 * each routed expert the times it was chosen, read from the file rather
 * than found in memory, and its mean |activation| (chosen, read, strength:
 * layers * experts); the passes seen. NULL: not wanted. JANAS_LLM_DONE
 * while it is not gathering.
 */
JANAS_LLM_API int32_t janas_llm_monitor_layers_on(janas_llm *llm, int32_t on);
JANAS_LLM_API int32_t janas_llm_monitor_layers_shape(janas_llm *llm,
                                                     uint32_t shape[3]);
JANAS_LLM_API int32_t janas_llm_monitor_layers(janas_llm *llm, float *ffn,
                                               float *resid, uint32_t *chosen,
                                               uint32_t *read, float *strength,
                                               uint64_t *passes);

/*
 * Speech to text: a Whisper model (a .jns made by tools/hf2jns_whisper from
 * a Hugging Face checkpoint, openai/whisper-*), apart from the chat models.
 * A recording - the bytes of a WAV, FLAC, MP3 (or other MPEG audio), Ogg,
 * MP4/M4A, AAC or WebM file, any rate and channels - is
 * transcribed in the language it is spoken in, or translated into English;
 * then its text, its language and its segments with their times are read.
 * A speech model is used from one thread at a time.
 */
typedef struct janas_llm_speech janas_llm_speech;

struct janas_llm_speech_params {
    uint32_t size;             /* sizeof(struct janas_llm_speech_params) */
    int32_t threads;           /* 0: one a performance core (default) */
    const char *vad_model;     /* a voice activity detector (Silero VAD, made
                                  by tools/silero2jns) for chunking; NULL:
                                  silero-vad.jns beside the speech model, if
                                  there is one (default) */
    const char *speaker_model; /* speaker embeddings (WeSpeaker ResNet34,
                                  made by tools/wespeaker2jns) for
                                  diarization; NULL: wespeaker-resnet34.jns
                                  beside the speech model, if there is one
                                  (default) */
};
JANAS_LLM_API void
janas_llm_speech_params_default(struct janas_llm_speech_params *p);
/* p may be NULL; *out gets the model. JANAS_LLM_EOPEN when the file is not
   a Whisper model this reads. */
JANAS_LLM_API int32_t
janas_llm_speech_open(const char *path, const struct janas_llm_speech_params *p,
                      janas_llm_speech **out);
JANAS_LLM_API void janas_llm_speech_close(janas_llm_speech *s);

struct janas_llm_transcribe_params {
    uint32_t size;        /* sizeof(struct janas_llm_transcribe_params) */
    int32_t translate;    /* 1: into English (default 0) */
    const char *language; /* "it", or "italian"; NULL: found out (default) */
    const char *prompt;   /* text said before, or the words and spelling
                             expected (names, terms); NULL: none */
    uint64_t seed;        /* of the sampling */
    float temperature;    /* 0: the likeliest words, a higher temperature
                             only where they go round in a loop or are
                             unlikely (default); up to 1: sampled from the
                             start at that temperature */
    int32_t words;        /* 1: the words' times too, as OpenAI's finds
                             them (default 0) */
    /* called during the transcription with each segment once it is final
       (janas_llm_speech_segment and the others read it), in order; NULL:
       none */
    void (*on_segment)(void *user, int32_t segment);
    void *user;
    /* set to nonzero (from another thread) to stop it between windows;
       NULL: none */
    volatile int32_t *stop;
    /* how the recording is cut, as OpenAI's chunking_strategy: 0 whole
       (default); 1 auto (loudness normalized, then voice activity
       detection with the defaults below); 2 voice activity detection with
       vad_threshold, vad_prefix_ms and vad_silence_ms. Only the speech is
       read: stretches of it close together in one window of thirty seconds
       at most, the pauses between them included. */
    int32_t chunking;
    float vad_threshold;    /* 0.5 */
    int32_t vad_prefix_ms;  /* 300: kept before speech */
    int32_t vad_silence_ms; /* 200: that ends a stretch of speech */
    /* 1: who speaks when (janas_llm_speech_turns), as OpenAI's
       gpt-4o-transcribe-diarize; known speakers, at most 8: their names and
       a short recording of each (the bytes of a sound file, 2-10 s) */
    int32_t diarize;
    int32_t n_speakers;
    const char *const *speaker_names;
    const void *const *speaker_refs;
    const int64_t *speaker_ref_bytes;
};
JANAS_LLM_API void
janas_llm_transcribe_params_default(struct janas_llm_transcribe_params *p);
/* The n bytes of a sound file (WAV, FLAC, MP3, Ogg, M4A, WebM; any rate,
   channels and length: a sound too long for the memory free is decoded
   again a window at a time, the same result) transcribed; p may be NULL.
   JANAS_LLM_EINVAL when the bytes are not a sound this reads, or the
   language is unknown. */
JANAS_LLM_API int32_t
janas_llm_speech_transcribe(janas_llm_speech *s, const void *data, int64_t n,
                            const struct janas_llm_transcribe_params *p);
/* Of the last transcription: its text (as janas_llm_describe writes
   strings), its language's code ("it"), its length in seconds, its
   segments. */
JANAS_LLM_API int32_t janas_llm_speech_text(const janas_llm_speech *s,
                                            char *buf, int32_t cap,
                                            int32_t *len);
JANAS_LLM_API int32_t janas_llm_speech_language(const janas_llm_speech *s,
                                                char *buf, int32_t cap,
                                                int32_t *len);
/* The English name of a language, in lower case ("italian"), from its
   code; NULL for a code Whisper does not know. */
JANAS_LLM_API const char *janas_llm_speech_language_name(const char *code);
JANAS_LLM_API double janas_llm_speech_duration(const janas_llm_speech *s);
JANAS_LLM_API int32_t janas_llm_speech_segments(const janas_llm_speech *s);
/* Segment i: start and end in seconds, its text (beginning with a space,
   as the model writes it). */
JANAS_LLM_API int32_t janas_llm_speech_segment(const janas_llm_speech *s,
                                               int32_t i, double *start,
                                               double *end, char *buf,
                                               int32_t cap, int32_t *len);
/* How sure the model was of segment i: the mean log-probability of its
   tokens, the probability that its window held no speech, the
   temperature it was decoded at, its window's compression ratio (its
   text's bytes over their zlib-compressed bytes, as OpenAI's: high when it
   repeats itself); and its tokens (ids of the model's vocabulary, at most
   max into ids, *n the count; ids may be NULL). */
JANAS_LLM_API int32_t janas_llm_speech_segment_info(
    const janas_llm_speech *s, int32_t i, float *avg_logprob,
    float *no_speech_prob, float *temperature, float *compression_ratio,
    int32_t *ids, int32_t max, int32_t *n);
/* The words of the last transcription asked with words = 1, all segments'
   in order: their count, and word i's start and end in seconds, its
   probability and its text (with its leading space, punctuation joined,
   as OpenAI's word timestamps give them). */
/* The log-probability of each of segment i's tokens (at most max into
   lp, *n the count), as janas_llm_speech_segment_info gives its tokens. */
JANAS_LLM_API int32_t janas_llm_speech_segment_logprobs(
    const janas_llm_speech *s, int32_t i, float *lp, int32_t max, int32_t *n);
/* The bytes a token of the speech model stands for (as
   janas_llm_describe writes strings; a token may end inside a UTF-8
   character: join them before reading them as text). */
JANAS_LLM_API int32_t janas_llm_speech_token(const janas_llm_speech *s,
                                             int32_t id, char *buf, int32_t cap,
                                             int32_t *len);
/* 1 when the token is text, 0 when it is a special one (a timestamp, the
   end of text...). */
JANAS_LLM_API int32_t janas_llm_speech_token_is_text(const janas_llm_speech *s,
                                                     int32_t id);
JANAS_LLM_API int32_t janas_llm_speech_words(const janas_llm_speech *s);
/* The turns of the last transcription asked with diarize = 1: their count,
   and turn i's start and end in seconds, its speaker (a known speaker's
   name, or "A", "B"... in the order they first speak) and its text. */
JANAS_LLM_API int32_t janas_llm_speech_turns(const janas_llm_speech *s);
JANAS_LLM_API int32_t janas_llm_speech_turn(const janas_llm_speech *s,
                                            int32_t i, double *start,
                                            double *end, char *speaker,
                                            int32_t speaker_cap,
                                            int32_t *speaker_len, char *buf,
                                            int32_t cap, int32_t *len);
JANAS_LLM_API int32_t janas_llm_speech_word(const janas_llm_speech *s,
                                            int32_t i, double *start,
                                            double *end, float *probability,
                                            char *buf, int32_t cap,
                                            int32_t *len);

#ifdef __cplusplus
}
#endif

#endif
