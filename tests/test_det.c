/* SPDX-License-Identifier: GPL-3.0-or-later
   Copyright (C) 2026 Maurizio Cammalleri */
/*
 * test_det.c - the shaders' correctly rounded division and square root
 * (div_cr and sqrt_cr in attn_decode.comp, attn_merge.comp, attn_tile.comp,
 * norm_quant.comp and qk_rope.comp), transcribed operation by operation
 * into C, against the CPU's own division and sqrtf: every mantissa of the
 * divisor for the numerators the engine divides (1, 127, 32767) and two
 * others, a wide sample of exponents, and every mantissa of the square
 * root's argument at an even and an odd exponent. The shaders' fused
 * multiply-adds are fmaf here, their frexp and ldexp the C ones: what the GPU
 * computes when its fma is exact (the _xfma variants where the driver's is
 * not). The transcription of the earlier div_cr fails here: 1 / b one ulp off
 * for b of the largest mantissa.
 */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include "llm/vmath.h"

static int failures;

static float u2f(uint32_t u)
{
    float f;
    memcpy(&f, &u, 4);
    return f;
}

static uint32_t f2u(float f)
{
    uint32_t u;
    memcpy(&u, &f, 4);
    return u;
}

/* the shaders' recip_det, as vmath.h janas_recip_det */
static float recip_det(float d)
{
    float y = u2f(0x7EF311C3u - f2u(d));
    for (int i = 0; i < 3; i++)
        y = fmaf(y, fmaf(-d, y, 1.0f), y);
    return y;
}

static float div_cr(float a, float b)
{
    int ea, eb;
    float ma = frexpf(a, &ea), mb = frexpf(b, &eb);
    float r = recip_det(mb);
    float q = ma * r;
    float e = fmaf(-q, mb, ma);
    float d = fmaf(e, r, q);
    float e2 = fmaf(-d, mb, ma);
    float dn = u2f(f2u(d) + (e2 > 0.0f ? 1u : 0xffffffffu));
    float en = fmaf(-dn, mb, ma);
    float c = e2 != 0.0f && fabsf(en) < fabsf(e2) ? dn : d;
    return ldexpf(c, ea - eb);
}

static float rsqrt_det(float a)
{
    float y = u2f(0x5f3759dfu - (f2u(a) >> 1));
    for (int i = 0; i < 4; i++) {
        float h = 0.5f * a;
        float t = fmaf(-h * y, y, 1.5f);
        y = y * t;
    }
    return y;
}

static float sqrt_cr(float a)
{
    int e;
    float m = frexpf(a, &e);
    if (e & 1) {
        m = m * 2.0f;
        e = e - 1;
    }
    float y = rsqrt_det(m);
    float s0 = m * y;
    float h = 0.5f * y;
    float r = fmaf(-s0, s0, m);
    float s = fmaf(r, h, s0);
    float e2 = fmaf(-s, s, m);
    float sn = u2f(f2u(s) + (e2 > 0.0f ? 1u : 0xffffffffu));
    float en = fmaf(-sn, sn, m);
    float c = e2 != 0.0f && fabsf(en) < fabsf(e2) ? sn : s;
    return ldexpf(c, e / 2);
}

static void check(const char *what, long bad, long n)
{
    printf("%s: %ld of %ld wrong\n", what, bad, n);
    failures += bad != 0;
}

int main(void)
{
    /* janas_erfc_det against the library's erfc: relative, the tail too,
       down to 1e-36 (x = 9: in single precision x^2 itself is rounded to
       4e-6 of the exponent there: 5e-6 asked); past it nothing to a router's sum */
    {
        long bad = 0, n = 0;
        double worst = 0;
        for (int i = -60000; i <= 90000; i++, n++) {
            float x = (float)i * 1e-4f;
            double want = erfc((double)x);
            double d = fabs((double)janas_erfc_det(x) - want) / want;
            worst = d > worst ? d : worst;
            bad += d > 5e-6;
        }
        bad += janas_erfc_det(20.0f) > 1e-36f || janas_erfc_det(-20.0f) != 2.0f;
        printf("erfc_det: worst relative error %.2e\n", worst);
        check("janas_erfc_det within a relative 5e-6 of erfc", bad, n);
    }

    /* every mantissa of the divisor (frexp leaves only the mantissas to
       the arithmetic: one exponent stands for all) */
    static const float nums[] = {1.0f, 127.0f, 32767.0f, 0.7f, 3.0e30f};
    for (size_t k = 0; k < sizeof nums / sizeof nums[0]; k++) {
        long bad = 0, n = 0;
        for (uint32_t m = 0; m < (1u << 23); m++)
            for (int ex = 0; ex <= 0; ex++, n++) {
                float b = u2f((uint32_t)(127 + ex) << 23 | m);
                float c = nums[k] / b, d = div_cr(nums[k], b);
                if (f2u(c) != f2u(d)) {
                    if (!bad)
                        printf("  %a / %a: %a, div_cr %a\n", nums[k], b, c, d);
                    bad++;
                }
            }
        char what[64];
        snprintf(what, sizeof what, "%g / every mantissa", (double)nums[k]);
        check(what, bad, n);
    }
    /* numerators and divisors over the exponents, normal quotients */
    long bad = 0, n = 0;
    for (int ea = -125; ea <= 126; ea += 5)
        for (int eb = -125; eb <= 126; eb += 3)
            for (uint32_t m = 0; m < (1u << 23); m += 4999) {
                float a = ldexpf(
                    1.0f + (float)((m * 7919u) & 0x7fffffu) / 8388608.0f, ea);
                float b = u2f((uint32_t)(127 + eb) << 23 | m), c = a / b;
                if (!isnormal(c))
                    continue;
                n++;
                if (f2u(c) != f2u(div_cr(a, b)))
                    bad++;
            }
    check("wide exponents", bad, n);
    if (div_cr(0.0f, 3.0f) != 0.0f || sqrt_cr(0.0f) != 0.0f) {
        printf("zero: div_cr %a, sqrt_cr %a\n", div_cr(0.0f, 3.0f),
               sqrt_cr(0.0f));
        failures++;
    }
    /* every mantissa of the square root's argument at an even and an odd
       exponent, and a sample of the whole normal range */
    bad = n = 0;
    static const int exps[] = {-1, 0};
    for (size_t k = 0; k < 2; k++)
        for (uint32_t m = 0; m < (1u << 23); m++, n++) {
            float a = u2f((uint32_t)(127 + exps[k]) << 23 | m);
            if (f2u(sqrtf(a)) != f2u(sqrt_cr(a))) {
                if (!bad)
                    printf("  sqrt %a: %a, sqrt_cr %a\n", a, sqrtf(a),
                           sqrt_cr(a));
                bad++;
            }
        }
    for (uint32_t u = 0x00800000u; u < 0x7f800000u; u += 997, n++) {
        float a = u2f(u);
        if (f2u(sqrtf(a)) != f2u(sqrt_cr(a)))
            bad++;
    }
    check("square roots", bad, n);
    if (failures) {
        printf("test_det: %d FAILED\n", failures);
        return 1;
    }
    printf("test_det: ok\n");
    return 0;
}
