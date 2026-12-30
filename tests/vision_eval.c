/* SPDX-License-Identifier: GPL-3.0-or-later
   Copyright (C) 2026 Maurizio Cammalleri */
/*
 * vision_eval.c - a picture through a vision encoder (src/llm/vision.h),
 * against the embeddings another engine gave for it: the grids compared,
 * then each token's cosine with its reference and the largest difference.
 *
 * Usage: vision_eval <model.vision.jns> <picture> <ref.bin|-> [max tokens]
 *                    [threads] [second frame]
 *   ref.bin: three int32 (tokens across, tokens down, width) then the
 *   floats, row by row; "-": only encode and say the grid and the time.
 *   A second frame makes the two a video's pair.
 * Exit 0 when every token's cosine is at least 0.999 (or no reference).
 */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "common/image.h"
#include "common/pool.h"
#include "llm/vision.h"

static uint8_t *slurp(const char *path, size_t *n)
{
    FILE *f = fopen(path, "rb");
    if (!f)
        return NULL;
    fseek(f, 0, SEEK_END);
    long len = ftell(f);
    fseek(f, 0, SEEK_SET);
    uint8_t *p = len > 0 ? malloc((size_t)len) : NULL;
    if (p && fread(p, 1, (size_t)len, f) != (size_t)len) {
        free(p);
        p = NULL;
    }
    fclose(f);
    *n = p ? (size_t)len : 0;
    return p;
}

static int picture(const char *path, struct janas_image *im)
{
    size_t n;
    char why[200];
    uint8_t *raw = slurp(path, &n);
    if (!raw) {
        fprintf(stderr, "vision_eval: cannot read %s\n", path);
        return -1;
    }
    int rc = janas_image_decode(raw, n, im, why, sizeof why);
    free(raw);
    if (rc != 0)
        fprintf(stderr, "vision_eval: %s: %s\n", path, why);
    return rc;
}

/* 0 when the tokens agree with the reference's */
static int compare(const char *ref, const float *e, int nx, int ny,
                   uint32_t dim)
{
    size_t n;
    uint8_t *raw = slurp(ref, &n);
    int32_t hdr[3];
    if (!raw || n < sizeof hdr) {
        fprintf(stderr, "vision_eval: cannot read %s\n", ref);
        free(raw);
        return 1;
    }
    memcpy(hdr, raw, sizeof hdr);
    printf("reference: %d x %d tokens, %d wide\n", hdr[0], hdr[1], hdr[2]);
    size_t count = (size_t)nx * (size_t)ny;
    /* a reference may give its tokens as one row */
    if ((size_t)hdr[0] * (size_t)hdr[1] != count || (uint32_t)hdr[2] != dim ||
        n != sizeof hdr + count * dim * sizeof(float)) {
        printf("FAIL: another grid or width\n");
        free(raw);
        return 1;
    }
    const float *r = (const float *)(raw + sizeof hdr);
    double worst = 1, mean = 0, maxd = 0, wa = 0, wb = 0;
    size_t at = 0, low = 0;
    for (size_t t = 0; t < count; t++) {
        double ab = 0, aa = 0, bb = 0;
        for (uint32_t k = 0; k < dim; k++) {
            double a = e[t * dim + k], b = r[t * dim + k];
            ab += a * b, aa += a * a, bb += b * b;
            if (fabs(a - b) > maxd)
                maxd = fabs(a - b);
        }
        double c = ab / sqrt(aa * bb + 1e-30);
        mean += c;
        if (c < 0.999)
            low++;
        if (c < worst)
            worst = c, at = t, wa = sqrt(aa), wb = sqrt(bb);
    }
    mean /= (double)count;
    printf("cosine: least %.6f, mean %.6f; largest difference %.4g\n", worst,
           mean, maxd);
    printf("the least at token %zu (norm %.4g, the reference's %.4g); %zu "
           "of %zu below 0.999\n",
           at, wa, wb, low, count);
    free(raw);
    printf(worst >= 0.999 ? "ok\n" : "FAIL\n");
    return worst >= 0.999 ? 0 : 1;
}

int main(int argc, char **argv)
{
    if (argc < 4) {
        fprintf(stderr, "usage: vision_eval <model.vision.jns> <picture> "
                        "<ref.bin|-> [max tokens] [threads] [second frame]\n");
        return 2;
    }
    int max_tokens = argc > 4 ? atoi(argv[4]) : 0;
    int threads = argc > 5 ? atoi(argv[5]) : 6;
    char err[300];
    struct janas_vision *v = janas_vision_open(argv[1], err, sizeof err);
    if (!v) {
        fprintf(stderr, "vision_eval: %s\n", err);
        return 1;
    }
    struct janas_image im, second = {0};
    if (picture(argv[2], &im) != 0 ||
        (argc > 6 && picture(argv[6], &second) != 0))
        return 1;
    struct janas_pool *pool =
        janas_pool_create(threads > 0 ? threads : 1, NULL);
    float *e = NULL;
    int nx = 0, ny = 0;
    struct timespec t0, t1;
    clock_gettime(CLOCK_MONOTONIC, &t0);
    int rc = argc > 6 ? janas_vision_encode_pair(v, &im, &second, pool, &e, &nx,
                                                 &ny, err, sizeof err)
                      : janas_vision_encode(v, &im, max_tokens, pool, &e, &nx,
                                            &ny, err, sizeof err);
    clock_gettime(CLOCK_MONOTONIC, &t1);
    if (rc != 0) {
        fprintf(stderr, "vision_eval: %s\n", err);
        return 1;
    }
    printf("picture %d x %d: %d x %d tokens, %u wide, %.2f s\n", im.w, im.h, nx,
           ny, janas_vision_dim(v),
           (double)(t1.tv_sec - t0.tv_sec) + (t1.tv_nsec - t0.tv_nsec) / 1e9);
    int bad = strcmp(argv[3], "-")
                  ? compare(argv[3], e, nx, ny, janas_vision_dim(v))
                  : 0;
    free(e);
    janas_image_free(&im);
    janas_image_free(&second);
    janas_pool_destroy(pool);
    janas_vision_close(v);
    return bad;
}
