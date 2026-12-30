# Using it from a program

The library is shaped for foreign-function interfaces from the start: opaque handles, fixed-width types, nothing passed by value that is not a number, parameter blocks that carry their own size, error codes as `int32`, and reply text returned on request as whole UTF-8 characters. It is declared for **C** and for **FreeBASIC**, and it is a module for **Node.js** too, with its types for TypeScript.

## From C

[`include/janas/llm.h`](../include/janas/llm.h).

```c
janas_llm *llm;
janas_llm_chat *chat;
struct janas_llm_params p;
janas_llm_params_default(&p);
janas_llm_open("qwen3-next.jns", &p, &llm);
janas_llm_chat_create(llm, NULL, &chat);
janas_llm_chat_send(chat, "Hello! Introduce yourself.", -1);

char piece[256];
int32_t len;
while (janas_llm_chat_next(chat, piece, sizeof(piece), &len) == JANAS_LLM_OK)
    fwrite(piece, 1, (size_t)len, stdout);
```

```sh
cc yours.c -Iinclude -Lbin/x86_64-linux -ljanas_llm -o yours
```

A program that keeps the conversation itself - an HTTP client does, and sends it whole every time - hands it over with `janas_llm_chat_load`: the messages with their roles, the last one the user's. Whatever the new conversation shares with the one already computed is not read again, so the same messages plus a new one cost only the new one. `janas_llm_chat_prompt` continues raw text, with no chat format around it, and `janas_llm_default_system` gives the system message Janas's own programs use. `janas_llm_chat_stats` says why a reply ended and how much of its prompt was already computed. `janas_llm_chat_keep` keeps a few conversations computed besides the current one, for a program that switches between them: the one that shares most of the next request is copied back instead of being read again. `janas_llm_chat_prepare` reads the system message and the tools before the first message, a block at a time, so that a program can read them while its user writes; with `janas_llm_chat_keep_disk` a system message read once on a model is found on the disk by the next chat. Only what pays is written, since an SSD wears with every byte written to it: a conversation (at least 1024 tokens, a system message read ahead at least 64) goes to the disk only when reading it back spares at least 10 s and is at least three times quicker than reading its tokens again, at the speed the model has read prompts on this machine (or than a file already there that holds its start, the rest read again), the file reckoned read at 1 GB/s; a short conversation, or a small model's, is never written. One already there with the same tokens is not written again. All of them together write at most 4 GiB a calendar day (`janas_llm_chat_keep_disk_day`, or `JANAS_KEEP_DISK_DAY` in GiB; 0 never writes, the files there are still read), counted for every model and program in `~/.cache/janas/keep-written.txt`: 1.5 TB a year at most, half a per cent of the 300 TB a small consumer NVMe drive is rated for. `JANAS_KEEP_DISK_MIN_SECONDS` sets the 10 s (0 writes whatever is long enough, as before). `janas_llm_chat_keep_disk_note` gives what was written and read back since the last call, as lines for the user, and `janas_llm_chat_keep_disk_flush` writes at once what the chat's end would write, so that a program can say so before it ends.

`janas_llm_calibrate(llm, fn, user)` calibrates the model on this machine: for each kind of pass the engine tries the CPU, the GPU and the NPU and the thread counts, on passes of its own, and saves what is fastest (where a GPU or an NPU only matches the CPU, that one); `fn` is told after every pass where it stands (`struct janas_llm_calibration`: the fraction done, the pass, its devices and threads) and stops it by returning nonzero. `janas_llm_tuned` says whether the model has its choices, `janas_llm_retune` forgets them, `janas_llm_calibrate_long` guesses whether it takes some tens of minutes rather than a few, and `janas_llm_eco_cost` says what `JANAS_LLM_MODE_ECO` costs, as measured. `janas_llm_hardware_check` compares the machine with the one the choices were made on - 1 with a line per change, a GPU, a driver, the memory - for a program to offer a new calibration, and `janas_llm_hardware_accept` records it. Without a calibration the engine makes its tries on the passes of use.

The chat writes the conversation down as it goes - what was sent, and each reply once it is over, with its reasoning and its tool calls - and `janas_llm_chat_messages` and `janas_llm_chat_message` read it back; `janas_llm_chat_title` gives its title (the first line of the first question, until `janas_llm_chat_set_title`). `janas_llm_chat_autosave(chat, "")` saves it as it goes, a file a conversation in `janas_llm_chats_dir` (JSON Lines: a line about the conversation, then one a message), `janas_llm_chat_save` writes it to a file of the program's, `janas_llm_chat_export` writes it in Markdown or plain text, and `janas_llm_chat_restore` takes a conversation up from any of them, loaded whole with the next message, its oldest exchanges left out of what is loaded when it does not fit. `janas_llm_chats_list` and `janas_llm_chat_file_info` list the saved ones with their titles, models and dates, for a program to offer a choice. These are what `janas-chat`'s `--continue`, `--resume`, `/export` and `/import` use ([chat.md](chat.md#saved-conversations)).

A model that sees (Qwen3.5 or Gemma 4, with its `.vision.jns` beside it: [models.md](models.md)) takes pictures: `janas_llm_chat_image(chat, bytes, n)` reads a PNG or a JPEG and queues it for the next user message, sent with `janas_llm_chat_send` or added with `janas_llm_chat_add`, before its text. `JANAS_LLM_EMODEL` says the model has no encoder.

A model that reads video (Muse-Glimmer 1.5) takes a video file the same way: `janas_llm_chat_video(chat, bytes, n)` reads an MP4, MOV, Matroska or WebM file whose pictures are H.264, HEVC or VP9 - decoded by Janas's own code, no other program or library - and queues its frames, picked as the model's processor picks them (two a second of the video, spread evenly, as many as the model takes); `janas_llm_chat_video_frames` takes frames a program decoded itself, as PNG or JPEG with their times. HEVC is read in its Main and Main 10 profiles (4:2:0 at 8 to 10 bits, with tiles and wavefronts), VP9 in profiles 0 and 2 (4:2:0 at 8, 10 or 12 bits), H.264 in Baseline, Main and High without fields. A frame asked for is decoded from the key frame before it, so a long video costs what lies near the frames picked.

Speech to text has a handle of its own, apart from the chat models: `janas_llm_speech_open(path, params, &s)` opens a Whisper model (made by `hf2jns_whisper`: [models.md](models.md)), `janas_llm_speech_transcribe(s, bytes, n, params)` reads a sound file (WAV, FLAC, MP3 and the other MPEG audio, Ogg, MP4/M4A with AAC or ALAC, AAC, WebM/Matroska; any rate and channels) and writes down what is said - in the language it is said in, found out or given (`language`), or translated into English (`translate`), with a `prompt` of names and terms to expect - and then `janas_llm_speech_text`, `janas_llm_speech_language`, `janas_llm_speech_duration`, `janas_llm_speech_segments` and `janas_llm_speech_segment` (each with its start and end in seconds) read it; `janas_llm_speech_segment_info` says how sure the model was; with `words = 1` in the transcription's parameters, `janas_llm_speech_words` and `janas_llm_speech_word` give every word with its start, end and probability, as OpenAI's word timestamps give them; `on_segment` in the parameters is called with each segment as soon as it is final (to show the text while the recording is still being read), `stop` ends a transcription between windows, `janas_llm_speech_segment_logprobs` and `janas_llm_speech_token` give each token's log-probability and bytes. With `chunking` only the speech that Silero VAD finds is read (`silero-vad.jns` beside the model, or `vad_model`); with `diarize`, `janas_llm_speech_turns` and `janas_llm_speech_turn` say who speaks when - each turn's speaker a known one's name (`speaker_names` and a few seconds of each in `speaker_refs`) or `A`, `B`... (`wespeaker-resnet34.jns` beside the model, or `speaker_model`). Opened after a chat model on the same thread, it gets that thread's CPUs, which the chat model pins to one: open it first, or from another thread.

## From FreeBASIC and BASIC MODERN

[`include/janas/llm.bi`](../include/janas/llm.bi) declares the same library for FreeBASIC, and so for **BASIC MODERN**, the dialect implemented by Prabanta — the platform Janas is meant to sit inside. The same conversation as above:

```basic
#include once "janas/llm.bi"

dim as janas_llm ptr llm
dim as janas_llm_chat ptr chat
dim as janas_llm_params p
janas_llm_params_default(@p)
janas_llm_open("qwen3-next.jns", @p, @llm)
janas_llm_chat_create(llm, NULL, @chat)
janas_llm_chat_send(chat, "Hello! Introduce yourself.", -1)

dim as zstring * 256 piece
dim as long n
do
    '' the piece is not closed by a NUL: one byte is left for it
    dim as long r = janas_llm_chat_next(chat, @piece, sizeof(piece) - 1, @n)
    if r <> JANAS_LLM_OK then exit do
    piece[n] = 0
    print piece;
loop
```

[`examples/fb-chat/chat.bas`](../examples/fb-chat/chat.bas) is a whole chat in a hundred lines, sampling and counters included:

```sh
fbc examples/fb-chat/chat.bas -i include -p bin/x86_64-linux -x janas-chat-fb
LD_LIBRARY_PATH=bin/x86_64-linux ./janas-chat-fb qwen3-next.jns
echo "Hello! Introduce yourself." | LD_LIBRARY_PATH=bin/x86_64-linux ./janas-chat-fb qwen3-next.jns
```

[`include/janas/janas.bi`](../include/janas/janas.bi) takes the two libraries in one include: `llm.bi`, and `mcp.bi`, the MCP client's.

Two things to know. FreeBASIC does not tell names apart by their case, so the constant the C header calls `JANAS_LLM_ABI_VERSION` is `JANAS_LLM_ABI` there — it would otherwise collide with the function `janas_llm_abi_version()`. And its `line input` reads the terminal, not the standard input: to work in a pipe too, `chat.bas` asks `isatty` and reads a pipe through the `CONS` device.

### With objects, in FreeBASIC

[`include/janas/janas_oop.bi`](../include/janas/janas_oop.bi) builds classes on the two libraries, for FreeBASIC (BASIC MODERN keeps to `llm.bi`): `Janas.Model` and `Janas.Chat`, their options (`Janas.OpenOptions`, `Janas.ChatOptions`), a reply's counters (`Janas.ReplyStats`), a conversation kept by the program (`Janas.Conversation`), a handler that receives a reply as it is written (`Janas.ReplyHandler`, and `Janas.Printer` ready made), and an MCP server's tools (`Janas.McpServer`). The same conversation:

```basic
#include once "janas/janas_oop.bi"

dim as Janas.Model model = Janas.Model("qwen3-next.jns")
if model.IsOpen = false then print model.ErrorText : end 1
dim as Janas.Chat chat = Janas.Chat(model)
if chat.Send("Hello! Introduce yourself.") then
    dim as string piece
    while chat.NextPiece(piece)
        if chat.Reasoning = false then print piece;
    wend
end if
```

`model.Calibrate` calibrates the model, its progress told to a procedure if one is given (`model.Tuned` says whether it has its choices, `model.CalibrateLong` whether it may take some tens of minutes), and `model.Hardware` and `model.AcceptHardware` check and record the machine, as the C functions do.

Or the reply whole, `print chat.Ask("Hello!")`, or through a handler: a type that extends `Janas.ReplyHandler` and overrides `OnPiece` (False stops the reply), `OnProgress` while a long prompt is read and `OnEnd` with the counters, which `chat.ReadReply(handler)` calls. The objects close what they hold when they go out of scope, and cannot be copied; a Chat lives on its Model, and closing the Model closes it too. Nothing raises an error: a method returns False, or an empty text, and the object says why in `ErrorCode` and `ErrorText`. The options are the library's own parameter blocks, so their fields have the C names, in any case: `options.Temperature = 0`, `options.max_reply = 400`. A Chat's conversation as it was said is in `chat.Messages()` and `chat.Message(i, role, text)` (with `MessageReasoning` and `MessageCalls`), its title in `chat.Title()`; `chat.AutoSave()`, `chat.SaveTo(path)`, `chat.RestoreFrom(path)` and `chat.ExportTo(path)` keep it in files and take it up (`Export` and `Restore` are FreeBASIC's own words). The bodies of the methods are in the same file: a program of one module includes it and is done; in a program of several, every module but one defines `JANAS_DECLARE_ONLY` before including it. [`examples/fb-chat/chat_oop.bas`](../examples/fb-chat/chat_oop.bas) is the chat of `chat.bas` with the classes.

What has been run, with FreeBASIC 1.10.1: `tests/test_fb`, among the tests `./build.sh test` runs when it finds the compiler (`FBC`, or `fbc` in the PATH): every class without a model, the fake MCP server's tools listed and called, a program of two modules, and a Model that does not compile when copied; and `tests/fb_check` on Qwen3-0.6B: the replies through the classes the same text, byte for byte, as the library's own in C, read piece by piece, whole, through a handler, after a reset and in a new chat; the conversation written down, titled, saved, taken up and exported.

## From Node.js

`janas.node` is the library as a module for Node.js, made by `./build.sh` on Linux beside the programs (`bin/x86_64-linux/janas.node`), with its types for TypeScript beside it (`janas.d.ts`); the Linux package carries the two in `node/`. It is written in C against Node-API, version 8, whose functions it declares itself: building it needs nothing of Node's. It was tried with Node 20. Each model runs on a thread of its own, so JavaScript's thread never waits for it, and a reply is read as it is written:

```ts
import { createRequire } from "node:module";
import type * as Janas from "./janas.js"; // janas.d.ts

const janas = createRequire(import.meta.url)("./janas.node") as typeof Janas;
const model = await janas.open("qwen3-next.jns", { context: 8192 });
const chat = await model.chat({ thinking: false });
for await (const piece of chat.send("Hello! Introduce yourself."))
    if (piece.type === "text") process.stdout.write(piece.text);
await model.close();
```

A piece is the model's text (`reasoning` says whether it is its reasoning or its answer), or, while a long prompt is read, how much of it is (`type: "progress"`, `read` of `total` tokens). `chat.load(messages)` takes a whole conversation, as a server gets it from its client; what it shares with the conversation already computed is not read again. A reply stops when the loop is left (`break`, `return`, an exception), with `reply.stop()`, or with an `AbortSignal` given as `{ signal }` - the client of a request gone. `reply.text()` gives the whole answer, its reasoning left out, and `reply.stats()` the counters (tokens, seconds, how much of the prompt was already read, why it ended). A model holds one conversation, and one chat: replies asked for while another is written wait for it, in order. `model.status()` says, without waiting for the engine, how the expert cache fills and the NPU is made ready, and where the model's calibration stands (`calibration`); `model.calibrate()` calibrates it, as `janas_llm_calibrate` does (rejected while its chat holds a conversation; `{ retune: true }` forgets the saved choices first), `model.hardware()` says whether the machine changed since, and `model.acceptHardware()` records it. `chat.messages()` gives the conversation as it was said, and `chat.autosave()`, `chat.save(path)`, `chat.restore(path)` and `chat.export(path, "markdown" | "text")` keep it in files and take it up, as the library does; `janas.listChats()` lists the saved ones. `chat.image(bytes)` gives the next message a picture (a PNG or a JPEG, as a `Buffer`, a `Uint8Array` or an `ArrayBuffer`), for a model that sees. `janas.openSpeech(path)` opens a Whisper model on a thread of its own, and `speech.transcribe(bytes, options)` gives a recording's text, language, length and segments, with `words`, `chunking`, `diarize` and `speakers` as the library has them, and a `signal` that stops it between windows. Wrong arguments throw a `TypeError` that names them; what fails in the engine rejects with an `Error` whose `code` says what (`EOPEN`, `EBUSY`, `EFULL`, ...: the suffixes of the library's `JANAS_LLM_E...`). An idle model does not keep Node running, and a model left open is closed when Node leaves.

What has been run: `tests/test_node`, among the tests `./build.sh test` runs (the module without a model: its classes, its errors, engine threads started and ended), and `tests/node_check` on Qwen3-0.6B: the replies through Node the same text, byte for byte, as the library's own in C, streamed and read whole, after a reset and in a new chat; a reply stopped by leaving the loop, by a signal fired and by one aborted before; two replies asked at once; a prompt of several blocks; reasoning on and off; closing twice; a model left open when Node leaves. Speech and pictures by hand, with whisper-small and Qwen3.5-0.8B: a transcription with its words, the same text from a `Buffer`, a `Uint8Array` with an offset and an `ArrayBuffer`, chunked, stopped by a signal aborted before, two asked at once, after a close (`ECLOSED`), and a picture answered about. Both also under AddressSanitizer and ThreadSanitizer, the sanitizer's runtime preloaded into node. The module is not built for Windows yet.

[`examples/node-chat`](../examples/node-chat/README.md) is a chat in TypeScript on it, server and page: the model inside the server's process, its replies streamed to the browser as they are written, the types of what goes between the two shared by both sides.

## MCP servers from a program

[`include/janas/mcp.h`](../include/janas/mcp.h) is the MCP client the chat uses, as a library of its own, `libjanas_mcp`, which needs nothing of `libjanas_llm`; [`include/janas/mcp.bi`](../include/janas/mcp.bi) declares it for FreeBASIC. It fits the model's side of the tools: `janas_mcp_tools` gives a server's tools as the JSON `janas_llm_chat_tools` takes, the calls the model writes go to `janas_mcp_call`, and what `janas_mcp_result` returns goes back with `janas_llm_chat_send_results`.

```c
janas_mcp *files;
janas_mcp_open(NULL, "files", 0, &files); /* from ~/.config/janas/mcp.json */
char tools[65536];
int32_t len;
janas_mcp_tools(files, "files__", -1, tools, sizeof(tools), &len);
janas_llm_chat_tools(chat, tools, len);
/* ... a reply that ends with calls: for each, name without "files__" */
janas_mcp_call(files, name + 7, -1, args, -1, 60);
janas_mcp_result(files, answer, sizeof(answer), &len);
/* ... then janas_llm_chat_send_results(chat, n, answers, NULL) */
```

```sh
cc yours.c -Iinclude -Lbin/x86_64-linux -ljanas_llm -ljanas_mcp -o yours
```
