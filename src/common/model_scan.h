/* SPDX-License-Identifier: GPL-3.0-or-later
   Copyright (C) 2026 Maurizio Cammalleri */
/*
 * model_scan.h - the models installed here, as janas-setup offers them to
 * an editor and janas-chat lists them (model_scan.c): what each can do,
 * read from its own file - a model that fills in the middle has
 * <|fim_prefix|> in its vocabulary, and one with recurrent layers cannot go
 * back to a point of a sequence, so every keystroke would read its window
 * again from the start.
 */
#ifndef JANAS_COMMON_MODEL_SCAN_H
#define JANAS_COMMON_MODEL_SCAN_H

#include <stddef.h>
#include <stdint.h>

#define JANAS_MODELS_MAX 64

struct janas_model_file {
    char path[4400];
    char name[128]; /* the file's name without .jns: what clients ask for */
    char arch[32];
    uint64_t bytes;
    uint32_t ctx;      /* the context it was trained for, 0: not said */
    int fim;           /* fills in the middle */
    int recurrent;     /* has recurrent layers */
    int coder;         /* made for code (its name says so) */
    int thinks;        /* can reason before answering, as the engine reads it
                          (src/llm/api.c, find_format_in) */
    int think_advised; /* and answers better reasoning than not (arch.h's
                          think_chat): on unless the user says off */
    char efforts[100]; /* its reasoning efforts, as its template lists
                          them, apart by commas ("xhigh,high,low,off");
                          "" none */
    /* the sampling its makers recommend, as its file says it
       (general.sampling.*), a JSON object of the server's names:
       {"temperature": 1, "top_k": 20, "top_p": 0.95}; {} none */
    char sampling[256];
};

/* The chat models of dir (the .jns files, not the prediction files,
   vision encoders, embedding, speech or voice models), sorted by name:
   their number, at most max. */
int janas_models_scan(const char *dir, struct janas_model_file *out, int max);

/* 1 when it can complete code at the cursor: made for code, it fills in
   the middle and has no recurrent layers. */
int janas_model_completes(const struct janas_model_file *m);

/* 1 for a file that lies beside the models and is no chat model of its
   own, by its name: an MTP block, draft heads, a vision part, an embedding
   or a speech model. */
int janas_model_file_not_chat(const char *file);

#endif
