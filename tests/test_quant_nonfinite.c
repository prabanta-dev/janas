/* SPDX-License-Identifier: GPL-3.0-or-later
   Copyright (C) 2026 Maurizio Cammalleri */
/*
 * test_quant_nonfinite.c - blocks of activations holding a NaN or an
 * infinity quantized to Q8_K by the reference and by the AVX2 path: the
 * same bytes - the reference wrote 0 where AVX2 wrote -127, and a NaN in
 * a vector's last lanes became AVX2's scale (review of 15 Dec 2026, CPU
 * kernels #5). The sources are compiled in, for their two paths. x86-64
 * with AVX2 and FMA.
 */
#include "llm/quant.c"

#include <math.h>
#include <stdio.h>

int main(void)
{
#if defined(__x86_64__)
    if (!__builtin_cpu_supports("avx2") || !__builtin_cpu_supports("fma")) {
        printf("test_quant_nonfinite: no AVX2, skipped\n");
        return 0;
    }
    int fail = 0;
    float x[JANAS_QK];
    for (int c = 0; c < 4; c++) {
        for (int i = 0; i < JANAS_QK; i++)
            x[i] = sinf((float)i * 0.37f) * 3.0f;
        /* a NaN early, a NaN in a vector's last lane, +inf, -inf */
        static const int at[4] = {3, 255, 40, 128};
        x[at[c]] = c < 2 ? NAN : c == 2 ? INFINITY : -INFINITY;
        struct janas_block_q8k r, a;
        memset(&r, 0, sizeof r);
        memset(&a, 0, sizeof a);
        q8k_quantize_ref(x, &r, JANAS_QK);
        q8k_quantize_avx2(x, &a, JANAS_QK);
        int same = !memcmp(r.qs, a.qs, sizeof r.qs) &&
                   !memcmp(r.bsums, a.bsums, sizeof r.bsums) &&
                   (r.d == a.d || (isnan(r.d) && isnan(a.d)));
        if (!same) {
            printf("FAIL: case %d: the reference and AVX2 differ "
                   "(d %g / %g)\n",
                   c, r.d, a.d);
            fail = 1;
        }
    }
    printf("test_quant_nonfinite: %s\n", fail ? "FAIL" : "ok");
    return fail;
#else
    printf("test_quant_nonfinite: skipped (x86-64 only)\n");
    return 0;
#endif
}
