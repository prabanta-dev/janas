/* SPDX-License-Identifier: GPL-3.0-or-later
   Copyright (C) 2026 Maurizio Cammalleri */
/*
 * vision.h - a model's vision encoder (vision.c), from the JNS file
 * tools/hf2jns_vision.c or tools/mmproj2jns.c writes: a picture in, the
 * embeddings of its tokens out, as wide as the language model's.
 */
#ifndef JANAS_LLM_VISION_H
#define JANAS_LLM_VISION_H

#include <stddef.h>
#include <stdint.h>

struct janas_image;
struct janas_pool;
struct janas_vision;

/* NULL with the reason in err. */
struct janas_vision *janas_vision_open(const char *path, char *err,
                                       size_t err_len);
void janas_vision_close(struct janas_vision *v);

/* The width of an embedding, and the tokens that frame a picture. */
uint32_t janas_vision_dim(const struct janas_vision *v);
/* 1 when a picture's tokens attend to one another both ways in the
   language model (Gemma 4 12B and 26B) */
int janas_vision_both_ways(const struct janas_vision *v);
void janas_vision_tokens(const struct janas_vision *v, int32_t *image,
                         int32_t *start, int32_t *end);

/* A file made from a GGUF names those tokens by their text, for the
   model's vocabulary to number: the text of which (0 the picture's, 1 the
   start, 2 the end), NULL when the file numbers it or the model has none;
   and the numbers, once looked up (-1: none). */
const char *janas_vision_token_text(const struct janas_vision *v, int which);
/* A template that marks a picture's place with another token than the
   picture's own (Gemma 3's: the start mark): that token's text (NULL:
   none), its number once the caller has looked it up (-1: none), and the
   text the model's processor writes before the picture's start mark and
   after its end one ("" where it writes none). */
const char *janas_vision_place_text(const struct janas_vision *v);
void janas_vision_set_place(struct janas_vision *v, int32_t token);
int32_t janas_vision_place(const struct janas_vision *v);
const char *janas_vision_frame_text(const struct janas_vision *v);
void janas_vision_set_tokens(struct janas_vision *v, int32_t image,
                             int32_t start, int32_t end);
/* A video's tokens, named the same way (which 3 .. 6: where the template
   puts a video, its start, its end, what stands between its groups of
   frames), and their numbers in that order once looked up. */
void janas_vision_set_video_tokens(struct janas_vision *v, const int32_t id[4]);
/* The frames a video may have at most, 0 when the encoder or the model's
   vocabulary takes none; id (NULL: not wanted) gets the four numbers. */
uint32_t janas_vision_video(const struct janas_vision *v, int32_t id[4]);

/* The size a picture of w x h is resized to (multiples of the patch and the
   merge, its pixels within the model's bounds and max_tokens tokens when
   that is not 0), and the grid of tokens it gives. */
void janas_vision_size(const struct janas_vision *v, int w, int h,
                       int max_tokens, int *rw, int *rh, int *nx, int *ny);

/* The picture's embeddings: *out (malloc'd) nx * ny rows of
   janas_vision_dim floats, row-major over the token grid. 0, or -1 with
   the reason. pool may be NULL (one thread). */
int janas_vision_encode(struct janas_vision *v, const struct janas_image *im,
                        int max_tokens, struct janas_pool *pool, float **out,
                        int *nx, int *ny, char *err, size_t err_len);

/* Two frames of a video (of one size) as one group of tokens, for the
   encoders that take them so (Muse-Glimmer's): as janas_vision_encode;
   -1 with the reason for the others. */
int janas_vision_encode_pair(struct janas_vision *v,
                             const struct janas_image *a,
                             const struct janas_image *b,
                             struct janas_pool *pool, float **out, int *nx,
                             int *ny, char *err, size_t err_len);

#endif
