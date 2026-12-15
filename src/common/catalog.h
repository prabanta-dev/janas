/* SPDX-License-Identifier: GPL-3.0-or-later
   Copyright (C) 2026 Maurizio Cammalleri */
/*
 * catalog.h - the models Janas knows: where each comes from, the SHA-256 of
 * every file on the way, as MODELS.md lists them, and how janas-chat runs
 * it fastest. janas-get downloads and converts them; janas-chat lists them,
 * takes one by name and starts it with its profile.
 */
#ifndef JANAS_COMMON_CATALOG_H
#define JANAS_COMMON_CATALOG_H

#include <stddef.h>

#define JANAS_CATALOG_PARTS 4

/* how the model's multi-token prediction file is made, if it has one */
enum janas_model_extra {
    JANAS_EXTRA_NONE,
    JANAS_EXTRA_GGUF,   /* a GGUF of its own (Gemma 4's assistant), gguf2jns */
    JANAS_EXTRA_HF2JNS, /* the block of the original checkpoint, hf2jns_mtp
                           hf: */
    JANAS_EXTRA_BLOCK,  /* a GGUF of the block alone (unsloth's of
                           Qwen3.8-Flash-Next), perhaps from another
                           repository, copied by hf2jns_mtp */
    JANAS_EXTRA_EAGLE3  /* an EAGLE-3 head: extra_repo's config.json
                           (extra_cfg_sha) and safetensors (extra_src),
                           converted by hf2jns_eagle3 */
};

struct janas_model_entry {
    const char *name;                       /* what janas-get takes */
    const char *what;                       /* a line for the list */
    const char *repo;                       /* the GGUF's repository */
    const char *parts[JANAS_CATALOG_PARTS]; /* its file(s), the first given to
                                         gguf2jns */
    const char *part_sha[JANAS_CATALOG_PARTS];
    double gguf_gb;  /* download */
    const char *out; /* the .jns, beside the downloads */
    /* the same .jns (and the extra file), converted and checked, on
       Hugging Face: what janas-get downloads unless --from-gguf; its
       size with the extra file */
    const char *jns_repo;
    double jns_gb;
    const char *flat_sha; /* what gguf2jns writes (the .jns itself when
                             there are no planes) */
    const char *jns_sha;  /* what jns_planes writes, NULL: one step */
    enum janas_model_extra extra;
    const char *extra_src; /* GGUF file of repo (of extra_repo, if
                              given), or hf:repo[@rev] */
    const char *extra_repo;
    const char *extra_src_sha; /* of that GGUF (JANAS_EXTRA_GGUF, _BLOCK) */
    const char *extra_out;
    const char *extra_sha;
    const char *extra_cfg_sha; /* JANAS_EXTRA_EAGLE3: of its config.json */
    int ram_gb;        /* the smallest machine it is meant for */
    int panels;        /* 1: converted with gguf2jns --panels (PTQ1_0's
                          products as PTQ1_P) */
    int not_chat;      /* 1: not a chat model (embeddings) */
    int speech;        /* 1: speech to text (Whisper), for the server's
                          --speech-model; converted from safetensors, so
                          only its JNS is downloaded */
    int test_only;     /* 1: for testing the engine, not for chatting: left
                          out of janas-chat's list, opened by name with a
                          word of warning */
    const char *draft; /* the catalog model that guesses its tokens, when
                          that beats its own prediction file */
    /* janas-chat's options for the "fast" profile, on top of the default
       ("quality") one: the levers measured to make this model faster at a
       small, measured cost to its answers (README, ChangeLog) */
    const char *fast;
};

extern const struct janas_model_entry janas_catalog[];
extern const int janas_catalog_n;

const struct janas_model_entry *janas_catalog_find(const char *name);

/*
 * Where the models are: JANAS_MODELS if set, otherwise
 * $XDG_DATA_HOME/janas/models, otherwise ~/.local/share/janas/models.
 * Returns 0, or -1 if there is no home to put it in.
 */
int janas_models_dir(char *buf, size_t len);

/* Makes dir and its parents (mode 0755). 0 if it is there afterwards. */
int janas_mkdirs(const char *dir);

/*
 * The GGUF or the converted file (discussion #89): the engine opens either
 * with the same answers. A model whose GGUF, beside the margin the engine
 * leaves to the system (a fifth of the memory, 2 GiB at least) and 2 GiB
 * for its context, fits in this machine's memory is held whole either way:
 * then the user is asked which to keep (janas_catalog_choice_text). Where
 * it does not, the converted file: its experts read in one piece, and the
 * down matrix in bit planes that a machine short of memory reads at fewer
 * bits. 1 when the GGUF is a choice for this machine (it fits, and the
 * catalog names it), 0 when not.
 */
int janas_catalog_gguf_fits(const struct janas_model_entry *m);
/* Whether the catalog names a GGUF the model can be kept as: then the
   user is asked, wherever it fits (with the converted file recommended
   where it does not). */
int janas_catalog_has_gguf(const struct janas_model_entry *m);
/* The text asking it (lines ending in a newline), for a terminal or a
   page: the two choices, 1 the converted file, 2 the GGUF; worded by
   whether the model fits in memory. */
void janas_catalog_choice_text(const struct janas_model_entry *m, char *out,
                               size_t len);
/* The model's file in dir, the converted one or the GGUF's first part,
   into path: 1 the converted, 2 the GGUF, 0 neither. */
int janas_catalog_here(const struct janas_model_entry *m, const char *dir,
                       char *path, size_t len);

#endif
