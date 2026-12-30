/* SPDX-License-Identifier: GPL-3.0-or-later
   Copyright (C) 2026 Maurizio Cammalleri */
/*
 * vision_vit.c - the blocks of a plain ViT (vision_vit.h).
 */
#include "vision_vit.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "common/pool.h"
#include "vision_impl.h"

const void *janas_vit_tensor(struct janas_vision *v, const char *name,
                             uint64_t rows, uint64_t cols, int as_float)
{
    for (uint64_t i = 0; i < v->j.h.n_tensor; i++) {
        const struct janas_jns_tensor *t = &v->j.tensors[i];
        if (strncmp(t->name, name, sizeof t->name))
            continue;
        uint32_t type = !cols || as_float ? 0 : 30;
        uint64_t n = cols ? rows * cols : rows;
        if (t->type != type || t->bytes != n * (type ? 2 : 4) ||
            t->n_dims != (cols ? 2u : 1u) ||
            t->dims[0] != (cols ? cols : rows) || (cols && t->dims[1] != rows))
            return NULL;
        return v->data + (t->offset - v->j.h.resident_offset);
    }
    return NULL;
}

const char *janas_vit_load(struct janas_vision *v, struct janas_vit *t)
{
    if (t->n_block < 1 || t->n_block > VIT_MAX_BLOCKS || !t->heads ||
        t->dim % t->heads || (t->dim / t->heads) % 4 ||
        t->dim / t->heads > 512 || !t->ff)
        return "the encoder's sizes are out of range";
    uint32_t D = t->dim, F = t->ff;
    for (uint32_t l = 0; l < t->n_block; l++) {
        struct vit_layer *L = &t->l[l];
        char n[64];
        int ok = 1;
#define VEC(field, part, len, need)                                            \
    snprintf(n, sizeof n, "v.blk.%u." part, l);                                \
    L->field = janas_vit_tensor(v, n, len, 0, 0);                              \
    ok = ok && (L->field || !(need))
#define MAT(field, part, r, c, need)                                           \
    snprintf(n, sizeof n, "v.blk.%u." part, l);                                \
    L->field = janas_vit_tensor(v, n, r, c, 0);                                \
    ok = ok && (L->field || !(need))
        VEC(ln1_w, "ln1.weight", D, 1);
        VEC(ln1_b, "ln1.bias", D, !t->rms);
        VEC(ln2_w, "ln2.weight", D, 1);
        VEC(ln2_b, "ln2.bias", D, !t->rms);
        MAT(q, "attn_q", D, D, 1);
        MAT(k, "attn_k", D, D, 1);
        MAT(v, "attn_v", D, D, 1);
        MAT(o, "attn_out", D, D, 1);
        MAT(up, "ffn_up", F, D, 1);
        MAT(down, "ffn_down", D, F, 1);
        MAT(gate, "ffn_gate", F, D, t->act == VIT_SWIGLU);
        VEC(q_b, "attn_q.bias", D, t->biases);
        VEC(k_b, "attn_k.bias", D, t->biases);
        VEC(v_b, "attn_v.bias", D, t->biases);
        VEC(o_b, "attn_out.bias", D, t->biases);
        VEC(up_b, "ffn_up.bias", F, t->biases);
        VEC(down_b, "ffn_down.bias", D, t->biases);
#undef VEC
#undef MAT
        if (!ok)
            return "a tensor of the encoder's blocks is missing or of "
                   "another shape";
    }
    return NULL;
}

void janas_vit_rope(float *rot, uint32_t hd, float pos_a, float pos_b,
                    float base, float scale_b)
{
    uint32_t half = hd / 2;
    float step = powf(base, -2.0f / (float)half);
    float ta = pos_a, tb = pos_b;
    for (uint32_t p = 0; p < half / 2; p++) {
        rot[2 * p] = cosf(ta);
        rot[2 * p + 1] = sinf(ta);
        rot[half + 2 * p] = cosf(tb * scale_b);
        rot[half + 2 * p + 1] = sinf(tb * scale_b);
        ta *= step;
        tb *= step;
    }
}

void janas_vit_norm(const struct janas_vit *t, float *y, const float *x,
                    const float *w, const float *b, uint32_t n)
{
    for (uint32_t i = 0; i < n; i++) {
        const float *xi = x + (size_t)i * t->dim;
        float *yi = y + (size_t)i * t->dim;
        if (t->rms)
            vk_rms_norm(yi, xi, w, t->dim, t->eps);
        else
            vk_layer_norm(yi, xi, w, b, t->dim, t->eps);
    }
}

/* ---- a block's steps between its products, token by token on the pool ----
 */

enum {
    ST_NORM,     /* b = norm(a), rounded */
    ST_TURN,     /* q and k of a (rows of 3 dim) turned by the tables */
    ST_ROUND,    /* a rounded */
    ST_ADD_NORM, /* a += c; b = norm(a), rounded */
    ST_ACT,      /* a (rows of ff) = gelu(a), or silu(c) * a; rounded */
    ST_ADD       /* a += c */
};

struct stage {
    const struct janas_vit *t;
    int op;
    float *a, *b;
    const float *c, *w, *bias, *rot;
    uint32_t n;
};

/* q and k of a token turned by its table, head by head */
static void turn(float *row, const float *r, uint32_t dim, uint32_t heads)
{
    uint32_t hd = dim / heads;
    for (uint32_t h = 0; h < 2 * heads; h++) { /* q's heads, then k's */
        float *x = row + (size_t)h * hd;
        for (uint32_t p = 0; p < hd; p += 2) {
            float a = x[p], b = x[p + 1];
            x[p] = a * r[p] - b * r[p + 1];
            x[p + 1] = a * r[p + 1] + b * r[p];
        }
    }
}

static void activate(float *u, const float *g, uint32_t n)
{
    if (g)
        for (uint32_t i = 0; i < n; i++)
            u[i] *= g[i] / (1.0f + expf(-g[i]));
    else
        for (uint32_t i = 0; i < n; i++)
            u[i] = vk_gelu_erf(u[i]);
}

static void stage_worker(void *arg, int tid, int nt)
{
    const struct stage *s = arg;
    const struct janas_vit *t = s->t;
    uint32_t D = t->dim, F = t->ff;
    uint32_t i0 = (uint32_t)((uint64_t)s->n * (uint32_t)tid / (uint32_t)nt);
    uint32_t i1 =
        (uint32_t)((uint64_t)s->n * ((uint32_t)tid + 1) / (uint32_t)nt);
    for (uint32_t i = i0; i < i1; i++) {
        float *a = s->a + (size_t)i * D, *b = s->b + (size_t)i * D;
        switch (s->op) {
        case ST_ADD_NORM:
            for (uint32_t k = 0; k < D; k++)
                a[k] += s->c[(size_t)i * D + k];
            /* fall through */
        case ST_NORM:
            janas_vit_norm(t, b, a, s->w, s->bias, 1);
            vk_round_bf(b, D);
            break;
        case ST_TURN:
            turn(s->a + (size_t)i * 3 * D, s->rot + (size_t)i * (D / t->heads),
                 D, t->heads);
            break;
        case ST_ROUND:
            vk_round_bf(a, D);
            break;
        case ST_ACT:
            activate(s->a + (size_t)i * F, s->c ? s->c + (size_t)i * F : NULL,
                     F);
            vk_round_bf(s->a + (size_t)i * F, F);
            break;
        default: /* ST_ADD */
            for (uint32_t k = 0; k < D; k++)
                a[k] += s->c[(size_t)i * D + k];
        }
    }
}

int janas_vit_run(const struct janas_vit *t, struct janas_pool *pool, float *x,
                  uint32_t n, const float *rot, const uint32_t *runs,
                  uint32_t n_runs, uint32_t global_every)
{
    uint32_t D = t->dim, F = t->ff;
    float scale = 1.0f / sqrtf((float)(D / t->heads));
    float *y = malloc(sizeof(float) * (size_t)n * D);
    float *qkv = malloc(sizeof(float) * (size_t)n * 3 * D);
    float *kt = malloc(sizeof(float) * (size_t)n * 2 * D);
    float *up = malloc(sizeof(float) * (size_t)n * F);
    float *gate =
        t->act == VIT_SWIGLU ? malloc(sizeof(float) * (size_t)n * F) : NULL;
    struct vk_rows_ws *ws = vk_rows_ws_new();
    int rc = -1;
    if (!y || !qkv || !kt || !up || !ws || (t->act == VIT_SWIGLU && !gate))
        goto done;
    struct stage s = {.t = t, .n = n, .rot = rot};
#define STAGE(o, pa, pb, pc, pw, pbias)                                        \
    s.op = o, s.a = pa, s.b = pb, s.c = pc, s.w = pw, s.bias = pbias;          \
    janas_pool_run(pool, stage_worker, &s)
    for (uint32_t l = 0; l < t->n_block; l++) {
        const struct vit_layer *L = &t->l[l];
        size_t q3 = 3 * (size_t)D;
        STAGE(ST_NORM, x, y, NULL, L->ln1_w, L->ln1_b);
        vk_matmul_rows(pool, ws, L->q, L->q_b, y, qkv, D, D, n, q3);
        vk_matmul_rows(pool, ws, L->k, L->k_b, y, qkv + D, D, D, n, q3);
        vk_matmul_rows(pool, ws, L->v, L->v_b, y, qkv + 2 * D, D, D, n, q3);
        STAGE(ST_TURN, qkv, NULL, NULL, NULL, NULL);
        int global = !runs || l == t->n_block - 1 ||
                     (global_every && (l + 1) % global_every == 0);
        if (global) {
            vk_attention(pool, qkv, kt, y, n, D, t->heads, scale);
        } else {
            uint32_t off = 0;
            for (uint32_t r = 0; r < n_runs; off += runs[r++])
                vk_attention(pool, qkv + (size_t)off * 3 * D, kt,
                             y + (size_t)off * D, runs[r], D, t->heads, scale);
        }
        STAGE(ST_ROUND, y, y, NULL, NULL, NULL);
        vk_matmul_rows(pool, ws, L->o, L->o_b, y, qkv, D, D, n, 0);
        STAGE(ST_ADD_NORM, x, y, qkv, L->ln2_w, L->ln2_b);
        vk_matmul_rows(pool, ws, L->up, L->up_b, y, up, F, D, n, 0);
        if (gate)
            vk_matmul_rows(pool, ws, L->gate, NULL, y, gate, F, D, n, 0);
        STAGE(ST_ACT, up, NULL, gate, NULL, NULL);
        vk_matmul_rows(pool, ws, L->down, L->down_b, up, y, D, F, n, 0);
        STAGE(ST_ADD, x, x, y, NULL, NULL);
    }
#undef STAGE
    rc = 0;
done:
    vk_rows_ws_free(ws);
    free(y);
    free(qkv);
    free(kt);
    free(up);
    free(gate);
    return rc;
}
