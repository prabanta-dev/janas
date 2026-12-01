/*
 * Rotated weights (prism.hadamard): see hadamard.h.
 */
#include "hadamard.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if defined(__x86_64__)
#include <immintrin.h>
#endif

#define PFX "prism.hadamard."

static int str_is(const struct janas_jns *j, const char *key, const char *v)
{
    char s[64];
    return janas_jns_meta_str(j, key, s, sizeof(s)) == 0 && strcmp(s, v) == 0;
}

/* blk.<l>.<kind>.weight with l < n_layer and kind one whose input this
   engine turns, or output.weight */
static int foldable(const char *name, size_t len, uint32_t n_layer)
{
    static const char *const kinds[] = {
        "attn_q",      "attn_k",   "attn_v", "attn_qkv", "attn_gate",
        "attn_output", "ffn_gate", "ffn_up", "ffn_down", "ssm_out"};
    if (len == 13 && memcmp(name, "output.weight", 13) == 0)
        return 1;
    if (len < 5 || memcmp(name, "blk.", 4) != 0)
        return 0;
    size_t p = 4;
    uint32_t l = 0;
    while (p < len && name[p] >= '0' && name[p] <= '9' && l < 100000)
        l = l * 10 + (uint32_t)(name[p++] - '0');
    if (p == 4 || p >= len || name[p] != '.' || l >= n_layer)
        return 0;
    p++;
    for (size_t k = 0; k < sizeof(kinds) / sizeof(kinds[0]); k++) {
        size_t kl = strlen(kinds[k]);
        if (len - p == kl + 7 && memcmp(name + p, kinds[k], kl) == 0 &&
            memcmp(name + p + kl, ".weight", 7) == 0)
            return 1;
    }
    return 0;
}

static uint64_t rd64(const uint8_t *p)
{
    uint64_t v;
    memcpy(&v, p, 8);
    return v;
}

int janas_hadamard_open(struct janas_hadamard *h, const struct janas_jns *j,
                        uint32_t n_layer, uint32_t n_folded, char *err,
                        size_t err_len)
{
    memset(h, 0, sizeof(*h));
    uint32_t version = 0, block = 0;
    if (janas_jns_meta_u32(j, PFX "version", &version) != 0)
        return 0;
    uint32_t tied = 0;
    if (version != 1 ||
        (janas_jns_meta_u32(j, PFX "tied_output", &tied) == 0 && tied)) {
        snprintf(err, err_len, "prism.hadamard version %u not supported",
                 version);
        return -1;
    }
    if (janas_jns_meta_u32(j, PFX "block_size", &block) != 0 || block < 256 ||
        block > JANAS_HD_MAX_BLOCK || (block & (block - 1))) {
        snprintf(err, err_len, "prism.hadamard block size %u not supported",
                 block);
        return -1;
    }
    if (!str_is(j, PFX "transform", "normalized-sylvester-walsh-hadamard") ||
        !str_is(j, PFX "axis", "input-last-dimension")) {
        snprintf(err, err_len, "prism.hadamard transform not supported");
        return -1;
    }
    int explicit_signs = str_is(j, PFX "sign_mode", "explicit");
    if (!explicit_signs && !str_is(j, PFX "sign_mode", "identity")) {
        snprintf(err, err_len, "prism.hadamard sign mode not supported");
        return -1;
    }

    /* the folded weights: exactly the model's products, each once */
    uint64_t nw = 0;
    const uint8_t *s = NULL;
    if (janas_jns_meta_strings(j, PFX "weight_names", &nw, &s) != 0 ||
        nw != n_folded) {
        snprintf(err, err_len,
                 "prism.hadamard folds %llu weights, the model has %u "
                 "products",
                 (unsigned long long)nw, n_folded);
        return -1;
    }
    const uint8_t **names = malloc(nw * sizeof(*names));
    if (!names) {
        snprintf(err, err_len, "out of memory");
        return -1;
    }
    for (uint64_t i = 0; i < nw; i++) {
        names[i] = s;
        uint64_t len = rd64(s);
        if (!foldable((const char *)s + 8, len, n_layer)) {
            snprintf(err, err_len,
                     "prism.hadamard folds %.*s, whose input this engine "
                     "does not turn",
                     (int)(len < 64 ? len : 64), (const char *)s + 8);
            free(names);
            return -1;
        }
        for (uint64_t k = 0; k < i; k++)
            if (rd64(names[k]) == len && !memcmp(names[k] + 8, s + 8, len)) {
                snprintf(err, err_len, "prism.hadamard names %.*s twice",
                         (int)(len < 64 ? len : 64), (const char *)s + 8);
                free(names);
                return -1;
            }
        s += 8 + len;
    }
    free(names);

    uint64_t ni = 0;
    const uint8_t *si = NULL;
    if (janas_jns_meta_strings(j, PFX "inverse_weight_names", &ni, &si) == 0 &&
        ni) {
        if (ni != 1 || rd64(si) != 17 ||
            memcmp(si + 8, "token_embd.weight", 17) != 0) {
            snprintf(err, err_len,
                     "prism.hadamard: only the token embedding can be "
                     "rotated back");
            return -1;
        }
        h->inverse_embd = 1;
    }

    if (explicit_signs) {
        uint64_t nwid = 0, nval = 0;
        const int32_t *wid = NULL, *val = NULL;
        if (janas_jns_meta_ints(j, PFX "sign_widths", &nwid, &wid) != 0 ||
            janas_jns_meta_ints(j, PFX "sign_values", &nval, &val) != 0 ||
            nwid == 0 || nwid > JANAS_HD_WIDTHS) {
            snprintf(err, err_len, "prism.hadamard signs missing");
            return -1;
        }
        uint64_t off = 0;
        for (uint64_t w = 0; w < nwid; w++) {
            int32_t width;
            memcpy(&width, wid + w, 4);
            int bad = width <= 0 || (uint32_t)width % block ||
                      off + (uint64_t)width > nval;
            for (uint64_t k = 0; k < w && !bad; k++)
                bad = h->width[k] == (uint32_t)width;
            int8_t *sg = bad ? NULL : malloc((size_t)width);
            for (int32_t i = 0; sg && i < width; i++) {
                int32_t v;
                memcpy(&v, val + off + (uint64_t)i, 4);
                if (v != 1 && v != -1) {
                    free(sg);
                    sg = NULL;
                    bad = 1;
                    break;
                }
                sg[i] = (int8_t)v;
            }
            if (!sg) {
                snprintf(err, err_len, "prism.hadamard signs of width %d %s",
                         width, bad ? "invalid" : "out of memory");
                janas_hadamard_close(h);
                return -1;
            }
            h->width[w] = (uint32_t)width;
            h->sign[w] = sg;
            h->n_width = (uint32_t)w + 1;
            off += (uint64_t)width;
        }
        if (off != nval) {
            snprintf(err, err_len, "prism.hadamard sign values: length");
            janas_hadamard_close(h);
            return -1;
        }
    }
    uint32_t grouped = 0;
    if (janas_jns_meta_u32(j, PFX "gdn_v_grouped", &grouped) == 0 && grouped)
        h->perm_rep = 1; /* the geometry comes with janas_hadamard_gdn */
    h->explicit_signs = explicit_signs;
    h->block = block;
    h->scale = 1.0f / sqrtf((float)block);
    return 0;
}

void janas_hadamard_close(struct janas_hadamard *h)
{
    for (uint32_t w = 0; w < JANAS_HD_WIDTHS; w++)
        free(h->sign[w]);
    memset(h, 0, sizeof(*h));
}

int janas_hadamard_gdn(struct janas_hadamard *h, uint32_t n, uint32_t n_v,
                       uint32_t n_k)
{
    if (!h->block || !h->perm_rep)
        return 0;
    if (!n_k || !n_v || n_v % n_k || n % n_v)
        return -1;
    h->perm_hd = n / n_v;
    h->perm_nk = n_k;
    h->perm_rep = n_v / n_k;
    return 0;
}

int janas_hadamard_width_ok(const struct janas_hadamard *h, uint32_t n)
{
    if (!h->block)
        return 0;
    if (!n || n % h->block)
        return -1;
    for (uint32_t w = 0; w < h->n_width; w++)
        if (h->width[w] == n)
            return 0;
    return h->explicit_signs ? -1 : 0;
}

static const int8_t *signs_of(const struct janas_hadamard *h, uint32_t n)
{
    for (uint32_t w = 0; w < h->n_width; w++)
        if (h->width[w] == n)
            return h->sign[w];
    return NULL;
}

/* the fast transform of b values in place, unnormalized: pass after pass of
   sums and differences of pairs len apart (Sylvester's order) */
static void fwht_ref(float *v, uint32_t b)
{
    for (uint32_t len = 1; len < b; len <<= 1)
        for (uint32_t i = 0; i < b; i += len << 1)
            for (uint32_t k = i; k < i + len; k++) {
                float a = v[k], c = v[k + len];
                v[k] = a + c;
                v[k + len] = a - c;
            }
}

#if defined(__x86_64__)
/* The same on eight lanes, the same bits: every value of a pass is the sum
   or the difference of the same two values of the pass before (a + c is c +
   a). The passes 1, 2 and 4 apart inside each register - the pair swapped
   into place, the sum kept in the lower lane of each pair and the
   difference, the partner less this one, in the upper - then the others
   register against register. A pass over values of other registers waits
   for nothing of this one's later passes, so the order changes nothing. */
__attribute__((target("avx2"))) static void fwht_avx2(float *v, uint32_t b)
{
    const __m256 hi1 = _mm256_castsi256_ps(
                     _mm256_setr_epi32(0, -1, 0, -1, 0, -1, 0, -1)),
                 hi2 = _mm256_castsi256_ps(
                     _mm256_setr_epi32(0, 0, -1, -1, 0, 0, -1, -1)),
                 hi4 = _mm256_castsi256_ps(
                     _mm256_setr_epi32(0, 0, 0, 0, -1, -1, -1, -1));
    for (uint32_t k = 0; k < b; k += 8) {
        __m256 x = _mm256_loadu_ps(v + k);
        __m256 s = _mm256_permute_ps(x, 0xb1); /* 1 0 3 2 */
        x = _mm256_blendv_ps(_mm256_add_ps(x, s), _mm256_sub_ps(s, x), hi1);
        s = _mm256_permute_ps(x, 0x4e); /* 2 3 0 1 */
        x = _mm256_blendv_ps(_mm256_add_ps(x, s), _mm256_sub_ps(s, x), hi2);
        s = _mm256_permute2f128_ps(x, x, 1);
        x = _mm256_blendv_ps(_mm256_add_ps(x, s), _mm256_sub_ps(s, x), hi4);
        _mm256_storeu_ps(v + k, x);
    }
    for (uint32_t len = 8; len < b; len <<= 1)
        for (uint32_t i = 0; i < b; i += len << 1)
            for (uint32_t k = i; k < i + len; k += 8) {
                __m256 a = _mm256_loadu_ps(v + k),
                       c = _mm256_loadu_ps(v + k + len);
                _mm256_storeu_ps(v + k, _mm256_add_ps(a, c));
                _mm256_storeu_ps(v + k + len, _mm256_sub_ps(a, c));
            }
}
#endif

static void fwht(float *v, uint32_t b)
{
#if defined(__x86_64__)
    if (b >= 8 && __builtin_cpu_supports("avx2")) {
        fwht_avx2(v, b);
        return;
    }
#endif
    fwht_ref(v, b);
}

void janas_hadamard_quantize(const struct janas_hadamard *h, const float *x,
                             struct janas_block_q8k *y, uint32_t n, int perm,
                             int det)
{
    janas_hadamard_quantize_part(h, x, y, n, perm, det, 0, n);
}

void janas_hadamard_quantize_part(const struct janas_hadamard *h,
                                  const float *x, struct janas_block_q8k *y,
                                  uint32_t n, int perm, int det, uint32_t o0,
                                  uint32_t o1)
{
    float v[JANAS_HD_MAX_BLOCK];
    uint32_t b = h->block;
    const int8_t *sg = signs_of(h, n);
    int regroup = perm && h->perm_rep > 1 && h->perm_hd;
    for (uint32_t o = o0; o < o1; o += b) {
        if (regroup) { /* grouped [hd, rep, nk] from tiled [hd, nk, rep] */
            uint32_t e = o % h->perm_hd, t = o / h->perm_hd;
            uint32_t r = t % h->perm_rep, g = t / h->perm_rep;
            for (uint32_t i = 0; i < b; i++) {
                v[i] = x[e + h->perm_hd * (g + h->perm_nk * r)];
                if (++e == h->perm_hd) { /* the next value's place */
                    e = 0;
                    if (++r == h->perm_rep) {
                        r = 0;
                        g++;
                    }
                }
            }
        } else {
            memcpy(v, x + o, b * sizeof(float));
        }
        if (sg)
            for (uint32_t i = 0; i < b; i++)
                v[i] = sg[o + i] < 0 ? -v[i] : v[i];
        fwht(v, b);
        for (uint32_t i = 0; i < b; i++)
            v[i] *= h->scale;
        if (det)
            janas_q8k_quantize_det(v, y + o / JANAS_QK, b);
        else
            janas_q8k_quantize(v, y + o / JANAS_QK, b);
    }
}

void janas_hadamard_unfold(const struct janas_hadamard *h, float *w,
                           size_t rows, uint32_t n, int perm)
{
    uint32_t b = h->block;
    const int8_t *sg = signs_of(h, n);
    int regroup = perm && h->perm_rep > 1 && h->perm_hd;
    float *v = regroup ? malloc(sizeof(float) * n) : NULL;
    if (regroup && !v)
        abort(); /* a few KB */
    for (size_t r = 0; r < rows; r++) {
        float *row = w + r * n;
        for (uint32_t o = 0; o < n; o += b) {
            fwht(row + o, b);
            for (uint32_t i = 0; i < b; i++) {
                float t = row[o + i] * h->scale;
                row[o + i] = sg && sg[o + i] < 0 ? -t : t;
            }
        }
        if (!regroup)
            continue;
        /* column q of the folded product read the activation src(q) */
        for (uint32_t q = 0; q < n; q++) {
            uint32_t e = q % h->perm_hd, t = q / h->perm_hd;
            uint32_t rr = t % h->perm_rep, g = t / h->perm_rep;
            v[e + h->perm_hd * (g + h->perm_nk * rr)] = row[q];
        }
        memcpy(row, v, sizeof(float) * n);
    }
    free(v);
}

void janas_hadamard_inverse(const struct janas_hadamard *h, float *x,
                            uint32_t n)
{
    uint32_t b = h->block;
    const int8_t *sg = signs_of(h, n);
    for (uint32_t o = 0; o < n; o += b) {
        fwht(x + o, b);
        for (uint32_t i = 0; i < b; i++) {
            float t = x[o + i] * h->scale;
            x[o + i] = sg && sg[o + i] < 0 ? -t : t;
        }
    }
}
