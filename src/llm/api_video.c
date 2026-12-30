/* SPDX-License-Identifier: GPL-3.0-or-later
   Copyright (C) 2026 Maurizio Cammalleri */
/*
 * api_video.c - a video for the next user message (llm.h), for the models
 * whose encoder reads frames two by two (Muse-Glimmer 1.5): given as its
 * frames, or as a file - decoded by Janas's own code (common/video.h),
 * its frames picked as the model's processor picks them: two a second of
 * the video, an even number, spread evenly from the first to the last.
 * Each pair becomes one group of tokens (vision.h), headed in the prompt
 * by the time its first frame is shown at (api_template.c).
 */
#include "chat.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "common/image.h"
#include "common/video.h"
#include "model.h"
#include "vision.h"

/* a video being read: its groups' tokens so far */
struct groups {
    janas_llm_chat *c;
    float *embd, *times;
    uint32_t n, cap, nx, ny;
    struct janas_image first; /* of the pair being made */
    double first_time;
    int have_first;
    int32_t rc;
};

/* a pair of frames as one more group: 0, or the error */
static int32_t add_pair(struct groups *g, const struct janas_image *a,
                        const struct janas_image *b, double time)
{
    janas_llm_chat *c = g->c;
    char why[200];
    float *e = NULL;
    int gx = 0, gy = 0;
    if (janas_vision_encode_pair(c->llm->vis, a, b,
                                 janas_llm_model_pool(c->llm->m), &e, &gx, &gy,
                                 why, sizeof why) != 0)
        return janas_api_fail(JANAS_LLM_EINVAL, "frame %u: %s",
                              (unsigned)(2 * g->n), why);
    if (g->n && ((uint32_t)gx != g->nx || (uint32_t)gy != g->ny)) {
        free(e);
        return janas_api_fail(JANAS_LLM_EINVAL,
                              "frame %u: of another size than the first",
                              (unsigned)(2 * g->n));
    }
    g->nx = (uint32_t)gx;
    g->ny = (uint32_t)gy;
    size_t row = (size_t)gx * (size_t)gy * janas_vision_dim(c->llm->vis);
    if (g->n == g->cap) {
        uint32_t cap = g->cap ? g->cap * 2 : 8;
        float *t = realloc(g->embd, sizeof(float) * row * cap);
        float *u = t ? realloc(g->times, sizeof(float) * cap) : NULL;
        if (t)
            g->embd = t;
        if (u)
            g->times = u;
        if (!t || !u) {
            free(e);
            return janas_api_fail(JANAS_LLM_ENOMEM, "out of memory");
        }
        g->cap = cap;
    }
    memcpy(g->embd + row * g->n, e, sizeof(float) * row);
    g->times[g->n++] = (float)time;
    free(e);
    return JANAS_LLM_OK;
}

/* the model takes video: its template in use, its encoder open and able;
   how many frames at most, or 0 with the library's error set */
static uint32_t video_ready(janas_llm_chat *c)
{
    if (!janas_api_template_on(c)) {
        janas_api_fail(JANAS_LLM_EMODEL,
                       "a video is read with a model's own chat template, "
                       "which says where it goes");
        return 0;
    }
    if (janas_api_vision(c->llm) != 0)
        return 0;
    uint32_t most = janas_vision_video(c->llm->vis, NULL);
    if (!most)
        janas_api_fail(JANAS_LLM_EMODEL, "this model's encoder reads no video");
    return most;
}

/* the groups made, queued as one video for the next message */
static int32_t queue(struct groups *g)
{
    janas_llm_chat *c = g->c;
    struct cpic *t = realloc(c->pics, sizeof(*t) * (c->n_pics + 1));
    if (!t || !g->n) {
        free(g->embd);
        free(g->times);
        return t ? janas_api_fail(JANAS_LLM_EINVAL, "a video without frames")
                 : janas_api_fail(JANAS_LLM_ENOMEM, "out of memory");
    }
    c->pics = t;
    c->pics[c->n_pics++] = (struct cpic){.embd = g->embd,
                                         .nx = g->nx,
                                         .ny = g->ny,
                                         .groups = g->n,
                                         .times = g->times};
    return JANAS_LLM_OK;
}

int32_t janas_llm_chat_video_frames(janas_llm_chat *c,
                                    const void *const *frames,
                                    const int64_t *sizes, const double *times,
                                    int32_t count)
{
    if (!c || !frames || !sizes || !times || count <= 0)
        return janas_api_fail(JANAS_LLM_EINVAL, "invalid argument");
    for (int32_t i = 0; i < count; i++)
        if (!frames[i] || sizes[i] <= 0)
            return janas_api_fail(JANAS_LLM_EINVAL, "frame %d is empty",
                                  (int)i);
    uint32_t most = video_ready(c);
    if (!most)
        return JANAS_LLM_EMODEL;
    if ((uint32_t)count > most)
        return janas_api_fail(JANAS_LLM_EINVAL,
                              "%d frames, the model reads %u of a video at "
                              "most",
                              (int)count, (unsigned)most);
    struct groups g = {.c = c};
    int32_t rc = JANAS_LLM_OK;
    for (int32_t i = 0; rc == JANAS_LLM_OK && i < count; i += 2) {
        /* an odd count: the last frame is both of its pair */
        int32_t j = i + 1 < count ? i + 1 : i;
        struct janas_image a = {0}, b = {0};
        char why[200];
        if (janas_image_decode(frames[i], (size_t)sizes[i], &a, why,
                               sizeof why) != 0 ||
            janas_image_decode(frames[j], (size_t)sizes[j], &b, why,
                               sizeof why) != 0)
            rc = janas_api_fail(JANAS_LLM_EINVAL, "frame %d: %s", (int)i, why);
        else
            rc = add_pair(&g, &a, &b, times[i]);
        janas_image_free(&a);
        janas_image_free(&b);
    }
    if (rc != JANAS_LLM_OK) {
        free(g.embd);
        free(g.times);
        return rc;
    }
    return queue(&g);
}

/* a frame of the file: the first of a pair is kept, the second makes the
   group */
static int file_frame(void *ctx, int which, const struct janas_image *im,
                      double time)
{
    struct groups *g = ctx;
    (void)which;
    if (!g->have_first) {
        size_t n = (size_t)im->w * (size_t)im->h * 3;
        g->first = (struct janas_image){im->w, im->h, malloc(n)};
        if (!g->first.rgb) {
            g->rc = janas_api_fail(JANAS_LLM_ENOMEM, "out of memory");
            return -1;
        }
        memcpy(g->first.rgb, im->rgb, n);
        g->first_time = time;
        g->have_first = 1;
        return 0;
    }
    g->rc = add_pair(g, &g->first, im, g->first_time);
    janas_image_free(&g->first);
    g->have_first = 0;
    return g->rc == JANAS_LLM_OK ? 0 : -1;
}

/* The frames of a video of `frames` pictures at fps a second, as the
   model's processor picks them: two a second, `most` at most, an even
   count of two at least; the i-th of n evenly from the first to the last,
   computed from the nearer end in single precision as the processor's
   linspace does. Returns how many, their numbers in want. */
static int pick_frames(int frames, double fps, uint32_t most, int *want)
{
    int n = (int)((double)frames * 2.0 / fps);
    if (n > (int)most)
        n = (int)most;
    if (n > frames)
        n = frames;
    n = n / 2 * 2;
    if (n < 2)
        n = 2;
    if (n > frames)
        n = frames;
    int last = n > 1 && frames > 1 ? frames - 1 : 0;
    float step = n > 1 ? (float)last / (float)(n - 1) : 0.0f;
    for (int i = 0; i < n - 1; i++)
        want[i] = i < n / 2 ? (int)((float)i * step)
                            : (int)fmaf(-step, (float)(n - 1 - i), (float)last);
    want[n - 1] = last;
    return n;
}

int32_t janas_llm_chat_video(janas_llm_chat *c, const void *data, int64_t n)
{
    if (!c || !data || n <= 0)
        return janas_api_fail(JANAS_LLM_EINVAL, "invalid argument");
    uint32_t most = video_ready(c);
    if (!most)
        return JANAS_LLM_EMODEL;
    struct janas_video_info vi;
    char why[200];
    if (janas_video_info(data, (size_t)n, &vi, why, sizeof why) != 0)
        return janas_api_fail(JANAS_LLM_EINVAL, "%s", why);
    if (vi.frames < 1 || !(vi.fps > 0))
        return janas_api_fail(JANAS_LLM_EINVAL,
                              "a video of one frame or none: give it as a "
                              "picture");
    int *want = malloc(sizeof(int) * (size_t)(most > 2 ? most : 2));
    if (!want)
        return janas_api_fail(JANAS_LLM_ENOMEM, "out of memory");
    int count = pick_frames(vi.frames, vi.fps, most, want);
    struct groups g = {.c = c, .rc = JANAS_LLM_OK};
    int rc = janas_video_frames(data, (size_t)n, want, count, file_frame, &g,
                                why, sizeof why);
    /* a frame asked twice comes once: the last pair may lack its second */
    if (rc == 0 && g.have_first)
        g.rc = add_pair(&g, &g.first, &g.first, g.first_time);
    janas_image_free(&g.first);
    /* the times as the processor writes them: the frame's number over the
       frames a second */
    for (uint32_t i = 0; i < g.n && 2 * i < (uint32_t)count; i++)
        g.times[i] = (float)((double)want[2 * i] / vi.fps);
    free(want);
    if (rc != 0 || g.rc != JANAS_LLM_OK) {
        free(g.embd);
        free(g.times);
        return g.rc != JANAS_LLM_OK
                   ? g.rc
                   : janas_api_fail(JANAS_LLM_EINVAL, "%s", why);
    }
    return queue(&g);
}
