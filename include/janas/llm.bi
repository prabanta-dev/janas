'' SPDX-License-Identifier: GPL-3.0-or-later
'' Copyright (C) 2026 Maurizio Cammalleri
'' llm.bi - Janas-LLM for FreeBASIC, and so for BASIC MODERN, the dialect
'' Prabanta implements.
''
'' The same library the C header include/janas/llm.h describes: handles are
'' opaque, nothing is passed by value that is not a number, every parameter
'' block starts with its own size, and text comes back on request as whole
'' UTF-8 characters. Keep this file and llm.h in step: a parameter block
'' carries its own size and the library refuses one it does not know.
''
'' Build:   fbc yours.bas -l janas_llm
'' Run:     the library must be found (LD_LIBRARY_PATH, or install it)

#pragma once
#inclib "janas_llm"

extern "c"

'' The C header calls this JANAS_LLM_ABI_VERSION; here it drops the last
'' word, because FreeBASIC does not tell names apart by their case and the
'' function janas_llm_abi_version() would be the same identifier.
const JANAS_LLM_ABI = 1

'' Results: 0 is success, DONE says a reply is over, the rest are failures.
const JANAS_LLM_OK      =  0
const JANAS_LLM_DONE    =  1
const JANAS_LLM_EINVAL  = -1   '' invalid argument
const JANAS_LLM_ENOMEM  = -2   '' out of memory
const JANAS_LLM_EOPEN   = -3   '' model file missing, unreadable, invalid
const JANAS_LLM_EMODEL  = -4   '' model not supported
const JANAS_LLM_EFULL   = -5   '' the context is full
const JANAS_LLM_EBUSY   = -6   '' the model already has a chat
const JANAS_LLM_ESMALL  = -7   '' buffer too small
const JANAS_LLM_EFAIL   = -8   '' internal failure
const JANAS_LLM_ELIMIT  = -9   '' the prompt is longer than max_input

'' Power modes: auto follows the power source, eco never uses the GPU for
'' speed alone, max takes the fastest configuration.
const JANAS_LLM_MODE_AUTO = 0
const JANAS_LLM_MODE_ECO  = 1
const JANAS_LLM_MODE_MAX  = 2

'' the lowest quality the engine may choose on its own to be faster where
'' memory is short (min_quality): low lowers the experts' bits, lowest also
'' leaves out light ones not in memory (the same prompt may then give
'' another text), medium only the bits, high neither
const JANAS_LLM_QUALITY_LOWEST = -1
const JANAS_LLM_QUALITY_LOW    = 0
const JANAS_LLM_QUALITY_MEDIUM = 1
const JANAS_LLM_QUALITY_HIGH   = 2

'' how the attention scores are computed: the query as it is, or to sixteen
'' bits with an exact integer sum (about twice as fast, an error of 3e-5)
const JANAS_LLM_ATTN_AUTO  = 0
const JANAS_LLM_ATTN_EXACT = 1
const JANAS_LLM_ATTN_FAST  = 2

'' the KV cache's numbers (janas_llm_params.kv_mode)
const JANAS_LLM_KV_AUTO = 0
const JANAS_LLM_KV_8    = 1
const JANAS_LLM_KV_16   = 2
const JANAS_LLM_KV_K8V4 = 3
const JANAS_LLM_KV_FP16 = 4
const JANAS_LLM_KV_BF16 = 5

'' a looped model's attention cache (janas_llm_params.loop_cache)
const JANAS_LLM_LOOP_CACHE_AUTO = 0
const JANAS_LLM_LOOP_CACHE_PER_LOOP = 1
const JANAS_LLM_LOOP_CACHE_LAST_LOOP = 2

type janas_llm as any       '' an open model
type janas_llm_chat as any  '' a conversation

type janas_llm_params
    size        as ulong     '' sizeof(janas_llm_params)
    n_ctx       as ulong     '' context in tokens (0: 16384)
    cache_bytes as ulongint  '' RAM for streamed experts (0: automatic)
    mtp_path    as const zstring ptr '' multi-token prediction block, or NULL
    draft_path  as const zstring ptr '' a small model of the same family to
                                      '' guess the next tokens, or NULL
    mode        as long      '' JANAS_LLM_MODE_*
    no_preload  as long      '' 1: do not fill the expert cache at open
    expert_bits as long      '' 2, 4 or 6; 0: the engine chooses
    attn_scores as long      '' JANAS_LLM_ATTN_*; 0: the engine chooses
    reserve_bytes as ulongint '' memory left to other programs (0: a fifth)
    head_bits   as long      '' 4: a six-bit output head read at four
                              '' (faster, less exact); 0 or 6: as in the file
    min_quality as long      '' JANAS_LLM_QUALITY_* (0: low, the engine's
                              '' choice); expert_bits and head_bits win
    no_mtp      as long      '' 1: no multi-token prediction, not even the
                              '' block inside the model's file
    kv_mode     as long      '' JANAS_LLM_KV_*: the KV cache's numbers
                              '' (0: the engine chooses)
    loops       as long      '' a looped model's loops (Dory 2.0: 1 to 4);
                              '' 0: as its file says
    loop_cache  as long      '' JANAS_LLM_LOOP_CACHE_*: a cache a loop, or
                              '' one the loops share (0: as the file says)
end type

type janas_llm_chat_params
    size        as ulong
    '' the sampling fields left negative (janas_llm_chat_params_default
    '' leaves temperature, top_k, top_p, min_p, repeat_penalty,
    '' repeat_last_n, xtc_probability, xtc_threshold, mirostat, mirostat_tau
    '' and mirostat_eta at -1): the model's own, as its file recommends, else
    '' Janas's 0.7, 20, 0.8, 0...; janas_llm_chat_sampling says the result
    temperature as single    '' 0: always the most likely token
    top_k       as long      '' 0: no limit
    top_p       as single    '' 1: no limit
    min_p       as single    '' 0: no limit
    seed        as ulongint  '' 0: a new one each chat
    speculate   as long      '' 1: draft ahead when it pays
    max_reply   as long      '' tokens per reply; 0: no limit
    thinking    as long      '' 1 on, 0 off, -1 the model's own default
    recap       as long      '' 1: sum up the oldest turns before they go
    presence_penalty  as single '' OpenAI's penalties (default 0)
    frequency_penalty as single
    logprobs     as long     '' 1: keep every token's log-probability
    top_logprobs as long     '' and that many alternatives, 0..20
    max_input    as ulong    '' the longest prompt, in tokens; above it
                             '' JANAS_LLM_ELIMIT, never a cut (0: none)
    max_answer   as long     '' the longest answer, reasoning not counted
                             '' (0: none); max_reply counts it too
    max_reasoning as long    '' the longest reasoning, closed for the model
                             '' there with a sentence and the mark, the
                             '' answer following (0: none)
    '' llama.cpp's sampling, with its names and meanings (llm.h), all off
    '' unless set, or the model's where negative and its file says
    repeat_penalty as single '' a token among the last repeat_last_n: its
                             '' logit divided by it when positive,
                             '' multiplied when not (1: off)
    repeat_last_n  as long   '' that window, the penalties' too (0: the reply)
    typical_p      as single '' locally typical sampling (1: off)
    top_n_sigma    as single '' within n standard deviations of the best
                             '' (0: off)
    xtc_probability as single '' XTC: with this probability the choices
    xtc_threshold   as single '' above the threshold but the least likely
                              '' left out (0: off; threshold 0.1)
    dry_multiplier as single '' DRY: a run repeated longer than
    dry_base       as single '' dry_allowed_length loses multiplier x
    dry_allowed_length as long '' base^(length - allowed) (0: off; 1.75, 2)
    dry_last_n     as long   '' tokens looked back at (0: the whole reply)
    dry_breakers   as zstring * 256 '' JSON array of strings ("": llama.cpp's)
    mirostat       as long   '' 1 or 2 in place of top_k, top_p... (0: off)
    mirostat_tau   as single '' the surprise aimed at (5)
    mirostat_eta   as single '' learned at this rate (0.1)
    dynatemp_range    as single '' temperature +- this where unsure (0: off)
    dynatemp_exponent as single '' the entropy to this power (1)
    samplers       as zstring * 128 '' the stages' order, llama.cpp's names
                                    '' by ';' or letters ("": the model's,
                                    '' else Janas's)
end type

type janas_llm_chat_stats
    size           as ulong
    input_tokens   as ulong
    output_tokens  as ulong
    context_used   as ulong
    context_size   as ulong
    drafted        as ulong
    accepted       as ulong
    input_seconds  as double
    output_seconds as double
    total_seconds  as double
    experts_used   as ulongint
    experts_read   as ulongint
    bytes_read     as ulongint
    io_wait_seconds as double
    '' passes run without drafting although drafts were asked for: the
    '' engine judged they were not paying, and the reply was slower for it
    auto_off_passes as ulong
    finish          as long  '' why the reply ended: JANAS_LLM_FINISH_*
    prompt_tokens   as ulong '' the whole prompt of the reply
    cached_tokens   as ulong '' of which already computed
    '' what the reply is doing (JANAS_LLM_STAGE_*), and of input_tokens how
    '' many are read: the progress of a long prompt, between the empty
    '' pieces janas_llm_chat_next returns while it reads it
    stage           as long
    input_done      as ulong
    first_token_seconds as double '' from the send to the first token
    prepare_seconds     as double '' building the prompt before reading it
    input_cpu_seconds   as double '' processor time of the reading
    input_threads   as long  '' compute threads of the reading and of the
    output_threads  as long  '' writing, as the engine chose them
    context_bytes   as ulongint '' keys and values of context_used tokens
    peak_rss_bytes  as ulongint '' the most memory the process held
    '' the prompt by source: system (tools included, prompt_tools of it),
    '' the conversation before the last message, the last message
    prompt_system   as ulong
    prompt_tools    as ulong
    prompt_history  as ulong
    prompt_last     as ulong
    '' seconds left to read the prompt (stage INPUT), an estimate; -1:
    '' not yet known
    input_eta_seconds as double
    '' of output_tokens, the reasoning's; 1 when max_reasoning closed it
    reasoning_tokens as ulong
    reasoning_cut    as long
    '' reserved: 0 and empty
    route            as long
    route_domain     as zstring * 32
end type


const JANAS_LLM_STAGE_IDLE = 0
const JANAS_LLM_STAGE_INPUT = 1
const JANAS_LLM_STAGE_OUTPUT = 2
const JANAS_LLM_STAGE_DONE = 3

const JANAS_LLM_FINISH_STOP = 1    '' the model ended it
const JANAS_LLM_FINISH_LENGTH = 2  '' max_reply tokens
const JANAS_LLM_FINISH_CONTEXT = 3 '' the context is full
const JANAS_LLM_FINISH_ERROR = 4
const JANAS_LLM_FINISH_TOOLS = 5   '' the model ended it after calling tools

'' tool_choice, the form of the answer, and the parts of a reply
const JANAS_LLM_TOOLS_AUTO = 0
const JANAS_LLM_TOOLS_NONE = 1
const JANAS_LLM_TOOLS_REQUIRED = 2
const JANAS_LLM_TOOLS_FUNCTION = 3
const JANAS_LLM_FORMAT_TEXT = 0
const JANAS_LLM_FORMAT_JSON = 1
const JANAS_LLM_FORMAT_SCHEMA = 2
const JANAS_LLM_PART_ANSWER = 0
const JANAS_LLM_PART_REASONING = 1
const JANAS_LLM_PART_CALL = 2
const JANAS_LLM_PART_MARK = 3

'' Roles of the messages of janas_llm_chat_load.
const JANAS_LLM_ROLE_SYSTEM = 0
const JANAS_LLM_ROLE_USER = 1
const JANAS_LLM_ROLE_ASSISTANT = 2
const JANAS_LLM_ROLE_TOOL = 3

'' The library's own ABI version, to check against the constant above, and
'' the last failure on this thread as text (never NULL).
declare function janas_llm_abi_version() as long
declare function janas_llm_last_error() as const zstring ptr

declare sub janas_llm_params_default(byval p as janas_llm_params ptr)
declare function janas_llm_open(byval path as const zstring ptr, _
                                byval p as const janas_llm_params ptr, _
                                byval out as janas_llm ptr ptr) as long
declare sub janas_llm_close(byval llm as janas_llm ptr)
'' The memory a model would take before opening it (see llm.h): fixed,
'' whatever its expert cache, and experts, a cache holding every expert;
'' either pointer may be 0.
declare function janas_llm_estimate(byval path as const zstring ptr, _
                                    byval p as const janas_llm_params ptr, _
                                    byval fixed as ulongint ptr, _
                                    byval experts as ulongint ptr) as long
'' The memory an open model holds: its resident weights, its expert cache,
'' the keys and values of its context; either pointer may be 0.
declare function janas_llm_memory(byval llm as const janas_llm ptr, _
                                  byval resident as ulongint ptr, _
                                  byval cache as ulongint ptr, _
                                  byval kv as ulongint ptr) as long
'' The mode of an open model's KV cache (JANAS_LLM_KV_*, never AUTO), -1
'' without a model; a mode's name, and the mode of a name (-1: none).
declare function janas_llm_kv_mode(byval llm as const janas_llm ptr) as long
declare function janas_llm_loops(byval llm as const janas_llm ptr) as long
declare function janas_llm_max_loops(byval llm as const janas_llm ptr) as long
declare function janas_llm_kv_name(byval mode as long) as const zstring ptr
declare function janas_llm_kv_parse(byval name_ as const zstring ptr) as long
'' The model's multi-token prediction file beside it (see llm.h), its path
'' in out (cap bytes); JANAS_LLM_EOPEN when there is none, JANAS_LLM_EMODEL
'' when a file beside it was not taken (janas_llm_last_error says why).
declare function janas_llm_find_mtp(byval model_path as const zstring ptr, _
                                    byval out as zstring ptr, _
                                    byval cap as long) as long

'' Text out of the library: at most cap bytes, NUL-terminated, with *len the
'' full length (JANAS_LLM_ESMALL when it did not fit).
'' Whether the GPU may be given work at all (0 or 1).
declare function janas_llm_set_gpu(byval llm as janas_llm ptr, _
                                   byval on_ as long) as long

declare function janas_llm_name(byval llm as const janas_llm ptr, _
                                byval buf as zstring ptr, byval cap as long, _
                                byval length as long ptr) as long
declare function janas_llm_default_system(byval llm as const janas_llm ptr, _
                                          byval buf as zstring ptr, _
                                          byval cap as long, _
                                          byval length as long ptr) as long
declare function janas_llm_describe(byval llm as const janas_llm ptr, _
                                    byval buf as zstring ptr, _
                                    byval cap as long, _
                                    byval length as long ptr) as long
declare function janas_llm_tuning(byval llm as const janas_llm ptr, _
                                  byval buf as zstring ptr, byval cap as long, _
                                  byval length as long ptr) as long
declare function janas_llm_set_mode(byval llm as janas_llm ptr, _
                                    byval mode as long) as long

'' The calibration (janas_llm_calibrate in llm.h): the tries of every
'' configuration run now, on passes of their own, the choices saved; fn,
'' which may be 0, is called after every pass, and stops it by returning
'' nonzero.
#define JANAS_LLM_CAL_LOADING 0
#define JANAS_LLM_CAL_TRYING 1
#define JANAS_LLM_CAL_DONE 2
type janas_llm_calibration
    size     as long  '' sizeof(janas_llm_calibration)
    stage    as long  '' JANAS_LLM_CAL_*
    kind     as long  '' 0 one token, 1 drafts, 2 prompts, 3 short turns; -1
    threads  as long
    devices  as zstring * 24 '' "CPU", "CPU + GPU", "CPU + NPU"...
    fraction as double '' of the tries, 0 to 1
    seconds  as double
end type
type janas_llm_calibrate_fn as function cdecl(byval user as any ptr, _
    byval where_ as const janas_llm_calibration ptr) as long
declare function janas_llm_calibrate(byval llm as janas_llm ptr, _
                                     byval fn as janas_llm_calibrate_fn, _
                                     byval user as any ptr) as long
declare function janas_llm_tuned(byval llm as const janas_llm ptr) as long
declare function janas_llm_retune(byval llm as janas_llm ptr) as long
declare function janas_llm_calibrate_long(byval llm as const janas_llm ptr) as long
declare function janas_llm_eco_cost(byval llm as const janas_llm ptr, _
                                    byval prompt as double ptr, _
                                    byval reply as double ptr) as long
'' The hardware the choices depend on, and whether it changed since they
'' were made (0 the same, 1 changed: buf says how, 2 no record yet).
declare function janas_llm_hardware(byval llm as const janas_llm ptr, _
                                    byval buf as zstring ptr, _
                                    byval cap as long, _
                                    byval length as long ptr) as long
declare function janas_llm_hardware_check(byval llm as const janas_llm ptr, _
                                          byval buf as zstring ptr, _
                                          byval cap as long, _
                                          byval length as long ptr) as long
declare function janas_llm_hardware_accept(byval llm as const janas_llm ptr) as long

'' How many experts a token uses, of the count the model was trained with,
'' and how many bits its down matrix is read with (6, 4 or 2).
declare function janas_llm_experts(byval llm as const janas_llm ptr, _
                                   byval used as long ptr, _
                                   byval most as long ptr) as long
declare function janas_llm_set_experts(byval llm as janas_llm ptr, _
                                       byval n as long) as long
declare function janas_llm_expert_bits(byval llm as const janas_llm ptr) as long
declare function janas_llm_attn_scores(byval llm as const janas_llm ptr) as long
declare function janas_llm_preload(byval llm as const janas_llm ptr, _
                                   byval done as longint ptr, _
                                   byval total as longint ptr) as long
'' The NPU's preparation: 1 while its graphs are made (done of total, total
'' 0 when not known ahead, seconds since it began), 0 otherwise (seconds the
'' session's preparations took); callable from another thread.
declare function janas_llm_npu_preparing(byval llm as const janas_llm ptr, _
                                         byval done as long ptr, _
                                         byval total as long ptr, _
                                         byval seconds as double ptr) as long

'' Embeddings (models such as Qwen3-Embedding): the vector's length (0: the
'' model gives none), and the vector of a text, of unit length.
declare function janas_llm_embed_dim(byval llm as const janas_llm ptr) as long
declare function janas_llm_embed(byval llm as janas_llm ptr, _
                                 byval text as const zstring ptr, _
                                 byval length as long, byval dim as long, _
                                 byval out as single ptr, byval n as long ptr, _
                                 byval tokens as long ptr) as long

'' Tokens: the ids of a text, and the bytes of one token.
declare function janas_llm_tokenize(byval llm as const janas_llm ptr, _
                                    byval text as const zstring ptr, _
                                    byval length as long, _
                                    byval special as long, _
                                    byval ids as long ptr, byval max as long, _
                                    byval n as long ptr) as long
declare function janas_llm_token_text(byval llm as const janas_llm ptr, _
                                      byval id as long, _
                                      byval buf as zstring ptr, _
                                      byval cap as long, _
                                      byval length as long ptr) as long

declare sub janas_llm_chat_params_default(byval p as janas_llm_chat_params ptr)
'' What c samples with: its parameters, the model's own in place of the
'' negative ones and Janas's where the model says nothing; samplers holds
'' the order in llama.cpp's names.
declare function janas_llm_chat_sampling(byval c as const janas_llm_chat ptr, _
                                         byval out as janas_llm_chat_params ptr) as long
'' the same for parameters p of a chat on this model (NULL: the defaults)
declare function janas_llm_sampling(byval llm as const janas_llm ptr, _
                                    byval p as const janas_llm_chat_params ptr, _
                                    byval out as janas_llm_chat_params ptr) as long
declare function janas_llm_chat_create(byval llm as janas_llm ptr, _
                                       byval p as const janas_llm_chat_params ptr, _
                                       byval out as janas_llm_chat ptr ptr) as long
declare sub janas_llm_chat_destroy(byval c as janas_llm_chat ptr)
'' Several conversations at once (llm.h): a chat beside the model's on a
'' sequence of its own, and a step that moves the chats given on together
'' before each one's janas_llm_chat_next.
declare function janas_llm_parallel_ok(byval llm as const janas_llm ptr) as long
declare function janas_llm_parallel_bytes(byval llm as const janas_llm ptr) as longint
declare function janas_llm_chat_create_parallel(byval llm as janas_llm ptr, _
                                                byval p as const janas_llm_chat_params ptr, _
                                                byval out as janas_llm_chat ptr ptr) as long
declare function janas_llm_chats_step(byval chats as janas_llm_chat ptr ptr, _
                                      byval n as long) as long
declare function janas_llm_chat_hold_input(byval c as janas_llm_chat ptr) as long
declare function janas_llm_chat_copy(byval dst as janas_llm_chat ptr, _
                                     byval src as janas_llm_chat ptr) as long
declare function janas_llm_chat_set_params(byval c as janas_llm_chat ptr, _
                                           byval p as const janas_llm_chat_params ptr) as long
declare function janas_llm_chat_system(byval c as janas_llm_chat ptr, _
                                       byval text as const zstring ptr, _
                                       byval length as long) as long
'' Reads the system message and the tools now, a block at a time, before
'' the first message: 1 while more is left, 0 when read, or an error; done
'' and total (may be NULL) count their tokens. With _keep and _keep_disk,
'' one read before on the same model is taken as it was.
declare function janas_llm_chat_prepare(byval c as janas_llm_chat ptr, _
                                        byval done as long ptr, _
                                        byval total as long ptr) as long
'' A picture (the bytes of a PNG or a JPEG) for the next user message, sent
'' or added: read now by the model's vision encoder (a <model>.vision.jns
'' beside the model), placed before the message's text.
declare function janas_llm_chat_image(byval c as janas_llm_chat ptr, _
                                      byval data_ as const any ptr, _
                                      byval n as longint) as long
'' A video for the next user message, as its frames: count pictures (PNG or
'' JPEG, all of one size) and the time in seconds each was taken at, for
'' the models whose encoder reads frames two by two (Muse-Glimmer 1.5).
'' A video file (MP4, MOV, Matroska or WebM; H.264, HEVC or VP9) for the next user message, decoded by
'' Janas itself, its frames picked as the model's processor picks them.
declare function janas_llm_chat_video(byval c as janas_llm_chat ptr, _
                                      byval data_ as const any ptr, _
                                      byval n as longint) as long
declare function janas_llm_chat_video_frames(byval c as janas_llm_chat ptr, _
                                             byval frames as const any ptr const ptr, _
                                             byval sizes as const longint ptr, _
                                             byval times as const double ptr, _
                                             byval count as long) as long
declare function janas_llm_chat_send(byval c as janas_llm_chat ptr, _
                                     byval text as const zstring ptr, _
                                     byval length as long) as long
'' What the tools answered to the calls of the last reply, in their order:
'' n texts (lens may be NULL: then they are NUL-terminated); the model's
'' reply to them follows as after janas_llm_chat_send.
declare function janas_llm_chat_send_results(byval c as janas_llm_chat ptr, _
                                             byval n as long, _
                                             byval texts as const zstring ptr ptr, _
                                             byval lens as const long ptr) as long
'' The reply as it is written: whole UTF-8 characters, JANAS_LLM_DONE at the
'' end. Call it until DONE, or leave it and send again to give up the reply.
declare function janas_llm_chat_next(byval c as janas_llm_chat ptr, _
                                     byval buf as zstring ptr, _
                                     byval cap as long, _
                                     byval length as long ptr) as long
declare function janas_llm_chat_thinking(byval c as const janas_llm_chat ptr) as long
'' A whole conversation in place of the current one (the last message the
'' user's or a tool's); what it shares with the computed one is not read
'' again. lens may be NULL: then the texts are NUL-terminated.
declare function janas_llm_chat_load(byval c as janas_llm_chat ptr, _
                                     byval n as long, _
                                     byval roles as const long ptr, _
                                     byval texts as const zstring ptr ptr, _
                                     byval lens as const long ptr) as long
'' Text to fill in between prefix and suffix (models with FIM tokens).
declare function janas_llm_chat_infill(byval c as janas_llm_chat ptr, _
                                       byval prefix as const zstring ptr, _
                                       byval length as long, _
                                       byval suffix as const zstring ptr, _
                                       byval suffix_len as long) as long
'' Raw text to continue, with no chat format around it.
declare function janas_llm_chat_prompt(byval c as janas_llm_chat ptr, _
                                       byval text as const zstring ptr, _
                                       byval length as long) as long

'' The same, message by message, with the tool calls of an assistant's
'' message (name, and the arguments as a JSON object).
declare function janas_llm_chat_begin(byval c as janas_llm_chat ptr) as long
declare function janas_llm_chat_add(byval c as janas_llm_chat ptr, _
                                    byval role as long, _
                                    byval text as const zstring ptr, _
                                    byval length as long) as long
declare function janas_llm_chat_add_call(byval c as janas_llm_chat ptr, _
                                         byval name_ as const zstring ptr, _
                                         byval name_len as long, _
                                         byval args as const zstring ptr, _
                                         byval args_len as long) as long
declare function janas_llm_chat_run(byval c as janas_llm_chat ptr) as long
'' How many tokens the conversation built would be (nothing computed).
declare function janas_llm_chat_count(byval c as janas_llm_chat ptr, _
                                      byval n as long ptr) as long

'' The conversation as it was said: how many messages, and message i's role
'' and part (text, reasoning, or the calls as a JSON array).
const JANAS_LLM_MESSAGE_TEXT = 0
const JANAS_LLM_MESSAGE_REASONING = 1
const JANAS_LLM_MESSAGE_CALLS = 2
declare function janas_llm_chat_messages(byval c as janas_llm_chat ptr) as long
declare function janas_llm_chat_message(byval c as janas_llm_chat ptr, _
                                        byval i as long, byval what as long, _
                                        byval role as long ptr, _
                                        byval buf as zstring ptr, _
                                        byval cap as long, _
                                        byval length as long ptr) as long
'' Its title: from the first question until one is given.
declare function janas_llm_chat_title(byval c as janas_llm_chat ptr, _
                                      byval buf as zstring ptr, _
                                      byval cap as long, _
                                      byval length as long ptr) as long
declare function janas_llm_chat_set_title(byval c as janas_llm_chat ptr, _
                                          byval text as const zstring ptr, _
                                          byval length as long) as long

'' Conversations in files: saved as they go in a folder ("": the default,
'' NULL: no longer), saved to a file, taken up from one (saved, Markdown
'' or plain text), exported for people.
declare function janas_llm_chat_autosave(byval c as janas_llm_chat ptr, _
                                         byval dir_ as const zstring ptr) as long
declare function janas_llm_chat_file(byval c as janas_llm_chat ptr, _
                                     byval buf as zstring ptr, _
                                     byval cap as long, _
                                     byval length as long ptr) as long
declare function janas_llm_chat_save(byval c as janas_llm_chat ptr, _
                                     byval path as const zstring ptr) as long
declare function janas_llm_chat_restore(byval c as janas_llm_chat ptr, _
                                        byval path as const zstring ptr) as long
const JANAS_LLM_EXPORT_MARKDOWN = 0
const JANAS_LLM_EXPORT_TEXT = 1
declare function janas_llm_chat_export(byval c as janas_llm_chat ptr, _
                                       byval path as const zstring ptr, _
                                       byval format_ as long) as long
'' The default folder; a folder's saved conversations, a path a line, the
'' most recent first; what one of them is.
declare function janas_llm_chats_dir(byval buf as zstring ptr, _
                                     byval cap as long, _
                                     byval length as long ptr) as long
declare function janas_llm_chats_list(byval dir_ as const zstring ptr, _
                                      byval buf as zstring ptr, _
                                      byval cap as long, _
                                      byval length as long ptr) as long
declare function janas_llm_chat_file_info(byval path as const zstring ptr, _
                                          byval title as zstring ptr, _
                                          byval title_cap as long, _
                                          byval model as zstring ptr, _
                                          byval model_cap as long, _
                                          byval model_file as zstring ptr, _
                                          byval file_cap as long, _
                                          byval updated as longint ptr, _
                                          byval messages as long ptr) as long

'' Conversations kept computed besides the current one: at most n, in at
'' most bytes (0: automatic, see llm.h); n of 0 keeps none.
declare function janas_llm_chat_keep(byval c as janas_llm_chat ptr, _
                                     byval n as long, _
                                     byval bytes as ulongint) as long
declare function janas_llm_chat_kept(byval c as const janas_llm_chat ptr, _
                                     byval n as long ptr, _
                                     byval bytes as ulongint ptr) as long
'' And on disk, below the memory, so that they outlive the program: at most
'' bytes (0: off, the default).
declare function janas_llm_chat_keep_disk(byval c as janas_llm_chat ptr, _
                                          byval bytes as ulongint) as long
declare function janas_llm_chat_kept_disk(byval c as const janas_llm_chat ptr, _
                                          byval n as long ptr, _
                                          byval bytes as ulongint ptr) as long
'' Written only where reading back pays; at most bytes a day for every model
'' (4 GiB by default, 0: never); flush: written now; note: what was done on
'' the disk since the last call, as lines for the user (see llm.h).
declare function janas_llm_chat_keep_disk_day(byval c as janas_llm_chat ptr, _
                                              byval bytes as ulongint) as long
declare function janas_llm_chat_keep_disk_flush(byval c as janas_llm_chat ptr) as long
declare function janas_llm_chat_keep_disk_note(byval c as janas_llm_chat ptr, _
                                               byval buf as zstring ptr, _
                                               byval cap as long, _
                                               byval length as long ptr) as long

'' The chat template (see llm.h): the one in use or the file's, one in the
'' model's place for every chat, one for a chat, the keywords it is given.
#define JANAS_LLM_TEMPLATE_USED 0
#define JANAS_LLM_TEMPLATE_FILE 1
declare function janas_llm_template(byval llm as const janas_llm ptr, _
                                    byval which as long, _
                                    byval buf as zstring ptr, _
                                    byval cap as long, _
                                    byval length as long ptr) as long
'' The reasoning efforts the template lists ("xhigh,high,low,off"), or "".
declare function janas_llm_reasoning_efforts(byval llm as const janas_llm ptr, _
                                             byval buf as zstring ptr, _
                                             byval cap as long, _
                                             byval length as long ptr) as long
declare function janas_llm_set_template(byval llm as janas_llm ptr, _
                                        byval text as const zstring ptr, _
                                        byval length as long) as long
declare function janas_llm_chat_template(byval c as janas_llm_chat ptr, _
                                         byval text as const zstring ptr, _
                                         byval length as long) as long
declare function janas_llm_chat_template_kwargs(byval c as janas_llm_chat ptr, _
                                                byval json as const zstring ptr, _
                                                byval length as long) as long

'' Tools as OpenAI's JSON array (NULL: none), whether the model calls them,
'' and the form of the answer (text, a JSON object, or a JSON Schema).
declare function janas_llm_chat_tools(byval c as janas_llm_chat ptr, _
                                      byval json as const zstring ptr, _
                                      byval length as long) as long
'' More tools the model may call, not written into the system message (their
'' definitions reach the model another way): from the next reply on; each
'' call replaces the last one's; NULL or 0: none.
declare function janas_llm_chat_tools_add(byval c as janas_llm_chat ptr, _
                                          byval json as const zstring ptr, _
                                          byval length as long) as long
'' A request on the side, between two replies: system (may be NULL) and
'' text answered greedily in at most max_tokens into buf; the conversation
'' is put back as it was.
declare function janas_llm_chat_aside(byval c as janas_llm_chat ptr, _
                                      byval system as const zstring ptr, _
                                      byval system_len as long, _
                                      byval text as const zstring ptr, _
                                      byval text_len as long, _
                                      byval max_tokens as long, _
                                      byval buf as zstring ptr, _
                                      byval cap as long, _
                                      byval length as long ptr) as long
declare function janas_llm_chat_tool_choice(byval c as janas_llm_chat ptr, _
                                            byval choice as long, _
                                            byval name_ as const zstring ptr, _
                                            byval length as long, _
                                            byval parallel as long) as long
declare function janas_llm_chat_format(byval c as janas_llm_chat ptr, _
                                       byval kind as long, _
                                       byval schema as const zstring ptr, _
                                       byval length as long) as long
'' The tool calls of the reply, and call i: name and arguments.
declare function janas_llm_chat_calls(byval c as const janas_llm_chat ptr) as long
declare function janas_llm_chat_call(byval c as const janas_llm_chat ptr, _
                                     byval i as long, _
                                     byval name_ as zstring ptr, _
                                     byval name_cap as long, _
                                     byval name_len as long ptr, _
                                     byval args as zstring ptr, _
                                     byval args_cap as long, _
                                     byval args_len as long ptr) as long
declare function janas_llm_chat_logit_bias(byval c as janas_llm_chat ptr, _
                                           byval n as long, _
                                           byval ids as const long ptr, _
                                           byval bias as const single ptr) as long
'' The tokens the replies may have (n 0: all of them again); the model
'' computes their logits alone.
declare function janas_llm_chat_vocab(byval c as janas_llm_chat ptr, _
                                      byval n as long, _
                                      byval ids as const long ptr) as long
'' The tokens of the reply: id, part (JANAS_LLM_PART_*), log-probability,
'' bytes; and the most likely alternatives in each one's place.
declare function janas_llm_chat_tokens(byval c as const janas_llm_chat ptr) as long
declare function janas_llm_chat_token(byval c as const janas_llm_chat ptr, _
                                      byval i as long, byval id as long ptr, _
                                      byval part as long ptr, _
                                      byval logprob as single ptr, _
                                      byval buf as zstring ptr, _
                                      byval cap as long, _
                                      byval length as long ptr) as long
declare function janas_llm_chat_token_top(byval c as const janas_llm_chat ptr, _
                                          byval i as long, byval max as long, _
                                          byval ids as long ptr, _
                                          byval logprobs as single ptr, _
                                          byval n as long ptr) as long

declare function janas_llm_reasons(byval llm as const janas_llm ptr) as long
declare function janas_llm_reasoning_advised(byval llm as const janas_llm ptr) as long
declare function janas_llm_uses_tools(byval llm as const janas_llm ptr) as long
declare function janas_llm_sees(byval llm as const janas_llm ptr) as long
declare function janas_llm_chat_reset(byval c as janas_llm_chat ptr) as long
declare function janas_llm_chat_stats(byval c as const janas_llm_chat ptr, _
                                      byval s as janas_llm_chat_stats ptr) as long

'' The engine at work, for a monitor (janas_llm_monitor in llm.h)
type janas_llm_monitor
    size             as ulong
    replies          as ulongint
    input_tokens     as ulongint
    output_tokens    as ulongint
    stage            as long
    context_size     as ulong
    experts_used     as ulongint
    experts_hit      as ulongint
    experts_read     as ulongint
    bytes_read       as ulongint
    warm_bytes       as ulongint
    io_wait_seconds  as double
    cache_slots      as ulongint
    slot_bytes       as ulongint
    experts_missed   as ulongint
    prefetch_reads   as ulongint
    prefetch_used    as ulongint
    prefetch_bytes   as ulongint
    io_seconds       as double
    tier_hits        as ulongint
    tier_loads       as ulongint
    tier_cpu         as ulongint
    tier_slots       as ulongint
    tier_slot_bytes  as ulongint
    rss_bytes        as ulongint
    memory_bytes     as ulongint
    memory_available as ulongint
    phase_seconds(0 to 7) as double
    choices          as zstring * 256
    layers_on        as long
end type

declare function janas_llm_monitor(byval llm as janas_llm ptr, _
                                   byval m as janas_llm_monitor ptr) as long
declare function janas_llm_monitor_reply(byval llm as janas_llm ptr, _
                                         byval k as long, _
                                         byval s as janas_llm_chat_stats ptr) as long
declare function janas_llm_monitor_layers_on(byval llm as janas_llm ptr, _
                                             byval on_ as long) as long
declare function janas_llm_monitor_layers_shape(byval llm as janas_llm ptr, _
                                                byval shape as ulong ptr) as long
declare function janas_llm_monitor_layers(byval llm as janas_llm ptr, _
                                          byval ffn as single ptr, _
                                          byval resid as single ptr, _
                                          byval chosen as ulong ptr, _
                                          byval read_ as ulong ptr, _
                                          byval strength as single ptr, _
                                          byval passes as ulongint ptr) as long


'' Speech to text: a Whisper model (a .jns made by tools/hf2jns_whisper),
'' apart from the chat models. A recording - the bytes of a WAV, FLAC,
'' MP3, Ogg, M4A, AAC or WebM file - is transcribed, or translated into
'' English; then its text, language and segments are read. One thread at
'' a time.
type janas_llm_speech as any

type janas_llm_speech_params
    size      as ulong   '' sizeof(janas_llm_speech_params)
    threads   as long    '' 0: one a performance core
    vad_model as const zstring ptr '' Silero VAD for chunking; NULL:
                                   '' silero-vad.jns beside the model
    speaker_model as const zstring ptr '' WeSpeaker for diarization; NULL:
                                       '' wespeaker-resnet34.jns beside it
end type

type janas_llm_transcribe_params
    size        as ulong   '' sizeof(janas_llm_transcribe_params)
    translate   as long    '' 1: into English
    language    as const zstring ptr '' "it" or "italian"; NULL: found out
    prompt      as const zstring ptr '' text said before, names; or NULL
    seed        as ulongint '' of the sampling
    temperature as single  '' 0: the likeliest words (a higher one only
                           '' where they loop or are unlikely); up to 1
    words       as long    '' 1: the words' times too
    on_segment  as sub cdecl(byval user as any ptr, byval segment as long)
                           '' each segment once final; or NULL
    user        as any ptr
    stop        as long ptr '' nonzero stops it between windows; or NULL
    chunking    as long    '' 0 whole, 1 auto, 2 the voice activity below
    vad_threshold  as single '' 0.5
    vad_prefix_ms  as long   '' 300
    vad_silence_ms as long   '' 200
    diarize        as long   '' 1: who speaks when (turns)
    n_speakers     as long   '' known speakers, at most 8
    speaker_names     as const zstring const ptr ptr
    speaker_refs      as const any const ptr ptr '' their recordings
    speaker_ref_bytes as const longint ptr
end type

declare sub janas_llm_speech_params_default(byval p as janas_llm_speech_params ptr)
declare function janas_llm_speech_open(byval path as const zstring ptr, _
                                       byval p as const janas_llm_speech_params ptr, _
                                       byval out as janas_llm_speech ptr ptr) as long
declare sub janas_llm_speech_close(byval s as janas_llm_speech ptr)
declare sub janas_llm_transcribe_params_default(byval p as janas_llm_transcribe_params ptr)
declare function janas_llm_speech_transcribe(byval s as janas_llm_speech ptr, _
                                             byval dat as const any ptr, _
                                             byval n as longint, _
                                             byval p as const janas_llm_transcribe_params ptr) as long
declare function janas_llm_speech_text(byval s as const janas_llm_speech ptr, _
                                       byval buf as zstring ptr, _
                                       byval cap as long, _
                                       byval length as long ptr) as long
declare function janas_llm_speech_language(byval s as const janas_llm_speech ptr, _
                                           byval buf as zstring ptr, _
                                           byval cap as long, _
                                           byval length as long ptr) as long
declare function janas_llm_speech_language_name(byval code as const zstring ptr) _
    as const zstring ptr
declare function janas_llm_speech_duration(byval s as const janas_llm_speech ptr) as double
declare function janas_llm_speech_segments(byval s as const janas_llm_speech ptr) as long
declare function janas_llm_speech_segment(byval s as const janas_llm_speech ptr, _
                                          byval i as long, _
                                          byval start as double ptr, _
                                          byval end_ as double ptr, _
                                          byval buf as zstring ptr, _
                                          byval cap as long, _
                                          byval length as long ptr) as long
declare function janas_llm_speech_segment_info(byval s as const janas_llm_speech ptr, _
                                               byval i as long, _
                                               byval avg_logprob as single ptr, _
                                               byval no_speech_prob as single ptr, _
                                               byval temperature as single ptr, _
                                               byval compression_ratio as single ptr, _
                                               byval ids as long ptr, _
                                               byval max as long, _
                                               byval n as long ptr) as long
declare function janas_llm_speech_segment_logprobs(byval s as const janas_llm_speech ptr, _
                                                   byval i as long, _
                                                   byval lp as single ptr, _
                                                   byval max as long, _
                                                   byval n as long ptr) as long
declare function janas_llm_speech_token(byval s as const janas_llm_speech ptr, _
                                        byval id as long, _
                                        byval buf as zstring ptr, _
                                        byval cap as long, _
                                        byval length as long ptr) as long
declare function janas_llm_speech_token_is_text(byval s as const janas_llm_speech ptr, _
                                                byval id as long) as long
declare function janas_llm_speech_words(byval s as const janas_llm_speech ptr) as long
declare function janas_llm_speech_turns(byval s as const janas_llm_speech ptr) as long
declare function janas_llm_speech_turn(byval s as const janas_llm_speech ptr, _
                                       byval i as long, _
                                       byval start as double ptr, _
                                       byval end_ as double ptr, _
                                       byval speaker as zstring ptr, _
                                       byval speaker_cap as long, _
                                       byval speaker_len as long ptr, _
                                       byval buf as zstring ptr, _
                                       byval cap as long, _
                                       byval length as long ptr) as long
declare function janas_llm_speech_word(byval s as const janas_llm_speech ptr, _
                                       byval i as long, _
                                       byval start as double ptr, _
                                       byval end_ as double ptr, _
                                       byval probability as single ptr, _
                                       byval buf as zstring ptr, _
                                       byval cap as long, _
                                       byval length as long ptr) as long

end extern

'' The parameter blocks carry their own size, and every call checks it, so a
'' header out of step with the library is refused instead of misread. On
'' x86-64 the sizes are 64, 80 and 192 bytes (22 Oct 2026), 24 and 112 for
'' speech's (29 Oct 2026), the C header's field for field; a program can see
'' for itself with sizeof() and with janas_llm_abi_version().
