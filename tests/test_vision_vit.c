/* SPDX-License-Identifier: GPL-3.0-or-later
   Copyright (C) 2026 Maurizio Cammalleri */
/*
 * test_vision_vit.c - the picture encoders made from an mmproj
 * (src/llm/vision_glim.c, vision_pixtral.c, on vision_vit.c; Gemma 3's
 * SigLIP, vision_g3.c), on tiny
 * encoders written here with numbers from a generator: the grid a picture
 * is taken to, the same tokens with one thread and with four, a video's
 * pair of frames, the row breaks of Pixtral's sequence, Gemma 3's square
 * whatever the picture's shape and the marks its template and processor
 * put around a picture, and a few numbers
 * of each result against those the code gave when the real encoders
 * agreed with llama.cpp's (tests/vision_eval.c, 29 December 2026): within
 * a part in five hundred, so a change of the computation shows and a
 * compiler's rounding does not. "print" as the argument prints the
 * numbers instead.
 */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "common/image.h"
#include "common/pool.h"
#include "llm/jns_write.h"
#include "llm/quant.h" /* janas_fp32_to_fp16 */
#include "llm/vision.h"

static int failures;
static int print;

#define CHECK(c, ...)                                                          \
    do {                                                                       \
        if (!(c)) {                                                            \
            fprintf(stderr, "test_vision_vit: " __VA_ARGS__);                  \
            fputc('\n', stderr);                                               \
            failures++;                                                        \
        }                                                                      \
    } while (0)

/* ---- numbers ---- */

static uint64_t seed;

static float rnd(void) /* in [-0.5, 0.5) */
{
    seed = seed * 6364136223846793005ULL + 1442695040888963407ULL;
    return (float)((seed >> 40) & 0xffff) / 65536.0f - 0.5f;
}

static struct janas_jw W;

static void vec(const char *name, uint64_t n, float base)
{
    float *x = malloc(sizeof(float) * n);
    for (uint64_t i = 0; x && i < n; i++)
        x[i] = base + 0.2f * rnd();
    if (!x || janas_jw_tensor(&W, name, 0, 1, &n, x, 4 * n) != 0)
        exit(1);
}

/* a matrix of rows outputs and cols inputs, bfloat16 */
static void mat(const char *name, uint64_t rows, uint64_t cols)
{
    uint64_t n = rows * cols, dims[2] = {cols, rows};
    uint16_t *x = malloc(2 * n);
    float scale = 2.0f / sqrtf((float)cols);
    for (uint64_t i = 0; x && i < n; i++) {
        float f = rnd() * scale;
        uint32_t u;
        memcpy(&u, &f, 4);
        x[i] = (uint16_t)(u >> 16);
    }
    if (!x || janas_jw_tensor(&W, name, 30, 2, dims, x, 2 * n) != 0)
        exit(1);
}

static void table(const char *name, uint64_t row, uint64_t count)
{
    uint64_t n = row * count, dims[2] = {row, count};
    float *x = malloc(sizeof(float) * n);
    for (uint64_t i = 0; x && i < n; i++)
        x[i] = rnd();
    if (!x || janas_jw_tensor(&W, name, 0, 2, dims, x, 4 * n) != 0)
        exit(1);
}

/* ---- the two encoders ---- */

enum { DIM = 16, HEADS = 2, PATCH = 2, PROJ = 12 };

static void blocks(uint32_t n, uint32_t ff, int gate, int biases)
{
    static const char *const M[] = {"attn_q", "attn_k",   "attn_v",  "attn_out",
                                    "ffn_up", "ffn_down", "ffn_gate"};
    char s[64];
    for (uint32_t l = 0; l < n; l++) {
        for (int i = 0; i < 7; i++) {
            if (i == 6 && !gate)
                continue;
            uint64_t rows = i == 4 || i == 6 ? ff : DIM;
            snprintf(s, sizeof s, "v.blk.%u.%s", l, M[i]);
            mat(s, rows, i == 5 ? ff : DIM);
            snprintf(s, sizeof s, "v.blk.%u.%s.bias", l, M[i]);
            if (biases && i < 6)
                vec(s, rows, 0);
        }
        for (int k = 1; k <= 2; k++) {
            snprintf(s, sizeof s, "v.blk.%u.ln%d.weight", l, k);
            vec(s, DIM, 1);
            snprintf(s, sizeof s, "v.blk.%u.ln%d.bias", l, k);
            if (biases)
                vec(s, DIM, 0);
        }
    }
}

static void common_meta(const char *arch, uint32_t n_block, uint32_t ff)
{
    janas_jw_str(&W, "general.architecture", arch);
    janas_jw_u32(&W, "vision.block_count", n_block);
    janas_jw_u32(&W, "vision.embedding_length", DIM);
    janas_jw_u32(&W, "vision.feed_forward_length", ff);
    janas_jw_u32(&W, "vision.attention.head_count", HEADS);
    janas_jw_f32(&W, "vision.attention.layer_norm_epsilon", 1e-5f);
    janas_jw_u32(&W, "vision.patch_size", PATCH);
    janas_jw_u32(&W, "vision.spatial_merge_size", 2);
    janas_jw_u32(&W, "vision.projection_dim", PROJ);
    janas_jw_f32(&W, "vision.rope.freq_base", 10000.0f);
    for (int i = 0; i < 3; i++) {
        char k[40];
        snprintf(k, sizeof k, "vision.image_mean.%d", i);
        janas_jw_f32(&W, k, 0.5f);
        snprintf(k, sizeof k, "vision.image_std.%d", i);
        janas_jw_f32(&W, k, 0.5f);
    }
}

static void finish(const char *path, const char *arch)
{
    uint64_t bytes;
    char err[300];
    if (janas_jw_write(&W, path, arch, DIM, &bytes, err, sizeof err) != 0) {
        fprintf(stderr, "test_vision_vit: %s\n", err);
        exit(1);
    }
    janas_jw_free(&W);
    memset(&W, 0, sizeof W);
}

/* Muse-Glimmer's shape: positions on a 2x2 grid, so a window is 2x2
   patches; five blocks, the fourth and the last attending to all */
static void write_glimmer(const char *path)
{
    seed = 20261229;
    common_meta("muse_glimmer_vision", 5, 32);
    janas_jw_u32(&W, "vision.position_count", 4);
    janas_jw_u32(&W, "vision.projection_hidden", 8);
    janas_jw_u32(&W, "vision.global_every", 4);
    janas_jw_u32(&W, "vision.max_tokens", 64);
    janas_jw_u32(&W, "vision.default_tokens", 16);
    janas_jw_u32(&W, "vision.video.pool", 2);
    janas_jw_u32(&W, "vision.video.max_frame_tokens", 4);
    janas_jw_u32(&W, "vision.video.max_frames", 8);
    janas_jw_str(&W, "vision.token.image_text", "<|patch|>");
    mat("v.patch_embd.0", DIM, 3 * PATCH * PATCH);
    mat("v.patch_embd.1", DIM, 3 * PATCH * PATCH);
    table("v.pos_embd", DIM, 4);
    vec("v.pre_ln.weight", DIM, 1);
    vec("v.pre_ln.bias", DIM, 0);
    vec("v.post_ln.weight", DIM, 1);
    vec("v.post_ln.bias", DIM, 0);
    blocks(5, 32, 0, 1);
    mat("mm.0", 8, DIM * 4);
    mat("mm.1", 8, 8);
    mat("mm.2", PROJ, 8);
    finish(path, "muse_glimmer_vision");
}

static void write_pixtral(const char *path)
{
    seed = 19;
    common_meta("pixtral_vision", 2, 24);
    janas_jw_u32(&W, "vision.longest_edge", 32);
    janas_jw_str(&W, "vision.resize", "bicubic_opencv");
    janas_jw_u32(&W, "vision.row_break", 1);
    janas_jw_str(&W, "vision.token.image_text", "[IMG]");
    janas_jw_str(&W, "vision.token.end_text", "[IMG_END]");
    mat("v.patch_embd", DIM, 3 * PATCH * PATCH);
    vec("v.pre_ln.weight", DIM, 1);
    blocks(2, 24, 1, 0);
    mat("mm.patch_merger", DIM, DIM * 4);
    vec("mm.input_norm.weight", DIM, 1);
    mat("mm.1", PROJ, DIM);
    mat("mm.2", PROJ, PROJ);
    vec("v.img_break", PROJ, 0);
    finish(path, "pixtral_vision");
}

/* a matrix of rows outputs and cols inputs in half precision, transposed
   (an input's weights together), as tools/mmproj2jns.c writes Gemma 3's */
static void mat16(const char *name, uint64_t rows, uint64_t cols)
{
    uint64_t n = rows * cols, dims[2] = {rows, cols};
    uint16_t *x = malloc(2 * n);
    float scale = 2.0f / sqrtf((float)cols);
    for (uint64_t i = 0; x && i < n; i++)
        x[i] = janas_fp32_to_fp16(rnd() * scale);
    if (!x || janas_jw_tensor(&W, name, 1, 2, dims, x, 2 * n) != 0)
        exit(1);
}

/* Gemma 3's shape: a square of 8 pixels, patches of 2 (4 x 4 of them, each
   with its learned position), two blocks with biases, the patches averaged
   2 x 2 into 4 tokens */
static void write_g3(const char *path)
{
    seed = 23;
    enum { FF3 = 24, SIDE = 8 };
    common_meta("gemma3_vision", 2, FF3);
    janas_jw_u32(&W, "vision.image_size", SIDE);
    janas_jw_u32(&W, "vision.pool", 2);
    janas_jw_str(&W, "vision.resize", "bilinear_pillow");
    janas_jw_str(&W, "vision.token.image_text", "[multimodal]");
    janas_jw_str(&W, "vision.token.start_text", "<start_of_image>");
    janas_jw_str(&W, "vision.token.end_text", "<end_of_image>");
    janas_jw_str(&W, "vision.token.place_text", "<start_of_image>");
    janas_jw_str(&W, "vision.frame_text", "\n\n");
    table("v.patch_embd", 3 * PATCH * PATCH, DIM);
    vec("v.patch_embd.bias", DIM, 0);
    table("v.position_embd", DIM, (SIDE / PATCH) * (SIDE / PATCH));
    char s[64];
    static const char *const A[] = {"attn_q", "attn_k", "attn_v", "attn_out"};
    for (uint32_t l = 0; l < 2; l++) {
        for (int i = 0; i < 4; i++) {
            snprintf(s, sizeof s, "v.blk.%u.%s", l, A[i]);
            mat16(s, DIM, DIM);
            snprintf(s, sizeof s, "v.blk.%u.%s.bias", l, A[i]);
            vec(s, DIM, 0);
        }
        snprintf(s, sizeof s, "v.blk.%u.fc1", l);
        mat16(s, FF3, DIM);
        snprintf(s, sizeof s, "v.blk.%u.fc1.bias", l);
        vec(s, FF3, 0);
        snprintf(s, sizeof s, "v.blk.%u.fc2", l);
        mat16(s, DIM, FF3);
        snprintf(s, sizeof s, "v.blk.%u.fc2.bias", l);
        vec(s, DIM, 0);
        for (int k = 1; k <= 2; k++) {
            snprintf(s, sizeof s, "v.blk.%u.ln%d.weight", l, k);
            vec(s, DIM, 1);
            snprintf(s, sizeof s, "v.blk.%u.ln%d.bias", l, k);
            vec(s, DIM, 0);
        }
    }
    vec("v.post_ln.weight", DIM, 1);
    vec("v.post_ln.bias", DIM, 0);
    vec("mm.soft_emb_norm.weight", DIM, 1);
    mat16("mm.input_projection", PROJ, DIM);
    finish(path, "gemma3_vision");
}

/* ---- pictures ---- */

static struct janas_image picture(int w, int h, unsigned salt)
{
    struct janas_image im = {.w = w, .h = h, .rgb = malloc((size_t)w * h * 3)};
    for (int i = 0; im.rgb && i < w * h * 3; i++)
        im.rgb[i] =
            (uint8_t)((unsigned)i * 37u + (unsigned)(i / 7) * 11u + salt * 53u);
    return im;
}

/* the tokens of a picture (of a pair when second is given) with n threads */
static float *encode(struct janas_vision *v, const struct janas_image *im,
                     const struct janas_image *second, int threads, int *nx,
                     int *ny)
{
    struct janas_pool *pool = janas_pool_create(threads, NULL);
    float *e = NULL;
    char err[200] = "";
    int rc = second ? janas_vision_encode_pair(v, im, second, pool, &e, nx, ny,
                                               err, sizeof err)
                    : janas_vision_encode(v, im, 0, pool, &e, nx, ny, err,
                                          sizeof err);
    CHECK(rc == 0, "not encoded: %s", err);
    janas_pool_destroy(pool);
    return rc == 0 ? e : NULL;
}

/* numbers of a result against the kept ones: every step-th */
static void golden(const char *what, const float *e, size_t n, size_t step,
                   const float *want, size_t n_want)
{
    if (print)
        printf("/* %s */ {", what);
    size_t k = 0;
    for (size_t i = 0; i < n; i += step, k++) {
        if (print) {
            printf("%.6ff, ", e[i]);
            continue;
        }
        if (k >= n_want)
            break;
        float tol = 2e-3f * fabsf(want[k]) + 2e-4f;
        CHECK(fabsf(e[i] - want[k]) <= tol, "%s: number %zu is %.6f, not %.6f",
              what, i, e[i], want[k]);
    }
    if (print)
        printf("}\n");
    else
        CHECK(k == n_want, "%s: %zu numbers, not %zu", what, k, n_want);
}

static void test_glimmer(const char *path)
{
    static const float STILL[] = {
        0.058675f,  -0.016280f, 0.047372f,  -0.066336f, -0.021240f, 0.009530f,
        -0.033877f, 0.048972f,  0.022157f,  -0.059508f, -0.024881f, -0.007149f,
        0.044148f,  0.000061f,  0.009450f,  -0.109638f, -0.037027f, -0.004507f,
        0.027749f,  0.003023f,  -0.011003f, 0.052006f,  0.014462f,  -0.020202f,
        0.000187f,  -0.056416f};
    static const float PAIR[] = {-0.022784f, -0.044478f, -0.045262f,
                                 -0.025026f, -0.030733f, 0.008801f,
                                 -0.024632f, -0.003428f};
    char err[300];
    write_glimmer(path);
    struct janas_vision *v = janas_vision_open(path, err, sizeof err);
    CHECK(v != NULL, "glimmer: %s", err);
    if (!v)
        return;
    CHECK(janas_vision_dim(v) == PROJ, "glimmer: another width");
    CHECK(janas_vision_token_text(v, 0) &&
              !strcmp(janas_vision_token_text(v, 0), "<|patch|>") &&
              !janas_vision_token_text(v, 1),
          "glimmer: the tokens' texts");
    /* cells of 4 pixels: 22 x 13 is nearest 5 x 3 of the grids around
       5.5 x 3.25, and a picture over the 16 tokens allowed is shrunk */
    int rw, rh, nx, ny;
    janas_vision_size(v, 22, 13, 0, &rw, &rh, &nx, &ny);
    CHECK(nx == 5 && ny == 3 && rw == 20 && rh == 12,
          "glimmer: 22x13 to %dx%d cells", nx, ny);
    janas_vision_size(v, 400, 100, 0, &rw, &rh, &nx, &ny);
    CHECK(nx == 8 && ny == 2, "glimmer: 400x100 to %dx%d cells", nx, ny);
    janas_vision_size(v, 400, 100, 4, &rw, &rh, &nx, &ny);
    CHECK(nx == 4 && ny == 1, "glimmer: 400x100 within 4 to %dx%d", nx, ny);
    /* 5 x 3 cells: 10 x 6 patches in windows of 2 x 2 */
    struct janas_image im = picture(22, 13, 1), a = picture(16, 8, 2),
                       b = picture(16, 8, 3);
    float *e1 = encode(v, &im, NULL, 1, &nx, &ny);
    float *e4 = encode(v, &im, NULL, 4, &nx, &ny);
    CHECK(nx == 5 && ny == 3, "glimmer: %dx%d tokens", nx, ny);
    if (e1 && e4) {
        CHECK(!memcmp(e1, e4, sizeof(float) * 15 * PROJ),
              "glimmer: four threads give other tokens than one");
        golden("glimmer still", e1, 15 * PROJ, 7, STILL,
               sizeof STILL / sizeof STILL[0]);
    }
    /* a video's pair: cells of 8 pixels, pooled 2 x 2: 2 x 1 tokens */
    float *ep = encode(v, &a, &b, 2, &nx, &ny);
    float *es = encode(v, &a, &a, 2, &nx, &ny);
    CHECK(nx == 2 && ny == 1, "glimmer: a pair gives %dx%d tokens", nx, ny);
    if (ep && es) {
        CHECK(memcmp(ep, es, sizeof(float) * 2 * PROJ) != 0,
              "glimmer: the second frame does not count");
        golden("glimmer pair", ep, 2 * PROJ, 3, PAIR,
               sizeof PAIR / sizeof PAIR[0]);
    }
    free(e1);
    free(e4);
    free(ep);
    free(es);
    janas_image_free(&im);
    janas_image_free(&a);
    janas_image_free(&b);
    janas_vision_close(v);
}

static void test_pixtral(const char *path)
{
    static const float SEQ[] = {
        -0.119588f, -0.083102f, 0.144418f,  0.137413f,  -0.003363f, -0.036872f,
        0.086818f,  0.050934f,  -0.071136f, -0.090390f, 0.083860f,  0.147860f,
        0.159701f,  0.178422f,  -0.110144f, -0.010967f, 0.016620f,  -0.003781f,
        0.049767f,  -0.058321f, 0.060803f,  -0.027624f, -0.200716f, -0.010279f};
    char err[300];
    write_pixtral(path);
    struct janas_vision *v = janas_vision_open(path, err, sizeof err);
    CHECK(v != NULL, "pixtral: %s", err);
    if (!v)
        return;
    CHECK(!janas_vision_token_text(v, 1) && janas_vision_token_text(v, 2) &&
              !strcmp(janas_vision_token_text(v, 2), "[IMG_END]"),
          "pixtral: the tokens' texts");
    /* 13 x 9 pixels: 4 x 3 cells of 4, with the breaks 4 + 1 + 4 + 1 + 4;
       64 x 20 has its longer side taken to 32: 8 x 3 cells */
    int rw, rh, nx, ny;
    janas_vision_size(v, 13, 9, 0, &rw, &rh, &nx, &ny);
    CHECK(rw == 16 && rh == 12 && nx == 14 && ny == 1,
          "pixtral: 13x9 to %dx%d pixels, %d tokens", rw, rh, nx);
    janas_vision_size(v, 64, 20, 0, &rw, &rh, &nx, &ny);
    CHECK(rw == 32 && rh == 12 && nx == 26, "pixtral: 64x20 to %dx%d", rw, rh);
    janas_vision_size(v, 64, 20, 6, &rw, &rh, &nx, &ny);
    CHECK(rw * rh / 16 <= 6, "pixtral: 64x20 within 6 to %dx%d", rw, rh);
    struct janas_image im = picture(13, 9, 4);
    float *e1 = encode(v, &im, NULL, 1, &nx, &ny);
    float *e4 = encode(v, &im, NULL, 4, &nx, &ny);
    CHECK(nx == 14 && ny == 1, "pixtral: %d tokens", nx);
    if (e1 && e4) {
        CHECK(!memcmp(e1, e4, sizeof(float) * 14 * PROJ),
              "pixtral: four threads give other tokens than one");
        /* the fifth and the tenth are the same row break, no other is */
        CHECK(!memcmp(e1 + 4 * PROJ, e1 + 9 * PROJ, sizeof(float) * PROJ) &&
                  memcmp(e1 + 3 * PROJ, e1 + 4 * PROJ, sizeof(float) * PROJ),
              "pixtral: the row breaks are not where the rows end");
        golden("pixtral", e1, 14 * PROJ, 7, SEQ, sizeof SEQ / sizeof SEQ[0]);
    }
    free(e1);
    free(e4);
    janas_image_free(&im);
    janas_vision_close(v);
}

static void test_g3(const char *path)
{
    /* (kept on 2 January 2027, when the real encoder's tokens had a least
       cosine of 0.99997 with llama.cpp's on two pictures) */
    static const float TOK[] = {-0.630873f, -0.186896f, 1.383002f, 0.035727f,
                                -0.473056f, -0.851587f, 1.706406f, 0.184200f,
                                -0.218103f, -0.848223f, 1.268488f, -0.056581f,
                                0.180833f,  0.467624f,  1.279240f, 0.512159f};
    char err[300];
    write_g3(path);
    struct janas_vision *v = janas_vision_open(path, err, sizeof err);
    CHECK(v != NULL, "gemma 3: %s", err);
    if (!v)
        return;
    CHECK(janas_vision_place_text(v) &&
              !strcmp(janas_vision_place_text(v), "<start_of_image>") &&
              !strcmp(janas_vision_frame_text(v), "\n\n") &&
              janas_vision_place(v) == -1,
          "gemma 3: the mark of a picture's place, or the text around it");
    CHECK(janas_vision_both_ways(v),
          "gemma 3: a picture's tokens do not see one another");
    /* whatever the picture, the model's square and its 2 x 2 tokens */
    int rw, rh, nx, ny;
    janas_vision_size(v, 13, 9, 0, &rw, &rh, &nx, &ny);
    CHECK(rw == 8 && rh == 8 && nx == 2 && ny == 2,
          "gemma 3: 13x9 to %dx%d pixels, %dx%d tokens", rw, rh, nx, ny);
    janas_vision_size(v, 8, 8, 1, &rw, &rh, &nx, &ny);
    CHECK(rw == 8 && rh == 8 && nx == 2 && ny == 2,
          "gemma 3: a bound on the tokens changed the square");
    struct janas_image im = picture(13, 9, 6), sq = picture(8, 8, 6);
    float *e1 = encode(v, &im, NULL, 1, &nx, &ny);
    float *e4 = encode(v, &im, NULL, 4, &nx, &ny);
    float *es = encode(v, &sq, NULL, 1, &nx, &ny);
    CHECK(nx == 2 && ny == 2, "gemma 3: %dx%d tokens", nx, ny);
    if (e1 && e4 && es) {
        CHECK(!memcmp(e1, e4, sizeof(float) * 4 * PROJ),
              "gemma 3: four threads give other tokens than one");
        CHECK(memcmp(e1, es, sizeof(float) * 4 * PROJ),
              "gemma 3: two pictures give the same tokens");
        int finite = 1;
        for (int i = 0; i < 4 * PROJ; i++)
            finite &= isfinite(e1[i]) != 0;
        CHECK(finite, "gemma 3: a token that is no number");
        golden("gemma 3", e1, 4 * PROJ, 3, TOK, sizeof TOK / sizeof TOK[0]);
    }
    free(e1);
    free(e4);
    free(es);
    janas_image_free(&im);
    janas_image_free(&sq);
    janas_vision_close(v);
}

int main(int argc, char **argv)
{
    print = argc > 1 && !strcmp(argv[1], "print");
    const char *tmp = getenv("TMPDIR");
    char dir[4096], path[4200];
    snprintf(dir, sizeof dir, "%s/janas-test-vision-vit-XXXXXX",
             tmp && *tmp ? tmp : "/tmp");
    if (!mkdtemp(dir)) {
        fprintf(stderr, "test_vision_vit: no scratch folder\n");
        return 1;
    }
    snprintf(path, sizeof path, "%s/glimmer.vision.jns", dir);
    test_glimmer(path);
    unlink(path);
    snprintf(path, sizeof path, "%s/pixtral.vision.jns", dir);
    test_pixtral(path);
    unlink(path);
    snprintf(path, sizeof path, "%s/g3.vision.jns", dir);
    test_g3(path);
    unlink(path);
    rmdir(dir);
    if (failures) {
        fprintf(stderr, "test_vision_vit: %d failures\n", failures);
        return 1;
    }
    if (!print)
        printf("test_vision_vit: ok\n");
    return 0;
}
