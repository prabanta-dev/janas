/* SPDX-License-Identifier: GPL-3.0-or-later
   Copyright (C) 2026 Maurizio Cammalleri */
/*
 * hevc_cabac.c - HEVC's arithmetic decoder (9.3, hevc.h): the engine - a
 * range, an offset - and the contexts' probability states with the values
 * they start from (Tables 9-5 to 9-31, typed here from the
 * Recommendation), by the slice's type and quantizer. Read a bit at a
 * time from the slice's reader: simple before fast.
 */
#include "hevc.h"

#include "hevc_tables.h"

/* a syntax element's contexts: where they are, how many, and initValue
   for the initialization types 0, 1 and 2 (Table 9-4). 154 where a type
   never reads them */
struct init {
    uint8_t at, n;
    uint8_t v[3][42];
};

#define N154 154, 154, 154, 154, 154
static const struct init INIT[] = {
    {CTX_SAO_MERGE, 1, {{153}, {153}, {153}}},
    {CTX_SAO_TYPE, 1, {{200}, {185}, {160}}},
    {CTX_SPLIT_CU, 3, {{139, 141, 157}, {107, 139, 126}, {107, 139, 126}}},
    {CTX_BYPASS_FLAG, 1, {{154}, {154}, {154}}},
    {CTX_SKIP, 3, {{N154}, {197, 185, 201}, {197, 185, 201}}},
    {CTX_PRED_MODE, 1, {{154}, {149}, {134}}},
    {CTX_PART_MODE,
     4,
     {{184, 154, 154, 154}, {154, 139, 154, 154}, {154, 139, 154, 154}}},
    {CTX_PREV_INTRA, 1, {{184}, {154}, {183}}},
    {CTX_CHROMA_MODE, 1, {{63}, {152}, {152}}},
    {CTX_ROOT_CBF, 1, {{154}, {79}, {79}}},
    {CTX_MERGE_FLAG, 1, {{154}, {110}, {154}}},
    {CTX_MERGE_IDX, 1, {{154}, {122}, {137}}},
    {CTX_INTER_DIR, 5, {{N154}, {95, 79, 63, 31, 31}, {95, 79, 63, 31, 31}}},
    {CTX_REF_IDX, 2, {{N154}, {153, 153}, {153, 153}}},
    {CTX_MVP, 1, {{154}, {168}, {168}}},
    {CTX_SPLIT_TU, 3, {{153, 138, 138}, {124, 138, 94}, {224, 167, 122}}},
    {CTX_CBF_LUMA, 2, {{111, 141}, {153, 111}, {153, 111}}},
    {CTX_CBF_CHROMA,
     4,
     {{94, 138, 182, 154}, {149, 107, 167, 154}, {149, 92, 167, 154}}},
    {CTX_MVD0, 1, {{154}, {140}, {169}}},
    {CTX_MVD1, 1, {{154}, {198}, {198}}},
    {CTX_QP_DELTA, 2, {{154, 154}, {154, 154}, {154, 154}}},
    {CTX_TS_FLAG, 2, {{139, 139}, {139, 139}, {139, 139}}},
#define LAST                                                                   \
    {{110, 110, 124, 125, 140, 153, 125, 127, 140, 109, 111, 143, 127, 111,    \
      79, 108, 123, 63},                                                       \
     {125, 110, 94, 110, 95, 79, 125, 111, 110, 78, 110, 111, 111, 95, 94,     \
      108, 123, 108},                                                          \
     {125, 110, 124, 110, 95, 94, 125, 111, 111, 79, 125, 126, 111, 111, 79,   \
      108, 123, 93}}
    {CTX_LAST_X, 18, LAST},
    {CTX_LAST_Y, 18, LAST},
    {CTX_CSBF,
     4,
     {{91, 171, 134, 141}, {121, 140, 61, 154}, {121, 140, 61, 154}}},
    {CTX_SIG,
     42,
     {{111, 111, 125, 110, 110, 94,  124, 108, 124, 107, 125, 141, 179, 153,
       125, 107, 125, 141, 179, 153, 125, 107, 125, 141, 179, 153, 125, 140,
       139, 182, 182, 152, 136, 152, 136, 153, 136, 139, 111, 136, 139, 111},
      {155, 154, 139, 153, 139, 123, 123, 63,  153, 166, 183, 140, 136, 153,
       154, 166, 183, 140, 136, 153, 154, 166, 183, 140, 136, 153, 154, 170,
       153, 123, 123, 107, 121, 107, 121, 167, 151, 183, 140, 151, 183, 140},
      {170, 154, 139, 153, 139, 123, 123, 63,  124, 166, 183, 140, 136, 153,
       154, 166, 183, 140, 136, 153, 154, 166, 183, 140, 136, 153, 154, 170,
       153, 138, 138, 122, 121, 122, 121, 167, 151, 183, 140, 151, 183, 140}}},
    {CTX_GT1,
     24,
     {{140, 92,  137, 138, 140, 152, 138, 139, 153, 74,  149, 92,
       139, 107, 122, 152, 140, 179, 166, 182, 140, 227, 122, 197},
      {154, 196, 196, 167, 154, 152, 167, 182, 182, 134, 149, 136,
       153, 121, 136, 137, 169, 194, 166, 167, 154, 167, 137, 182},
      {154, 196, 167, 167, 154, 152, 167, 182, 182, 134, 149, 136,
       153, 121, 136, 122, 169, 208, 166, 167, 154, 152, 167, 182}}},
    {CTX_GT2,
     6,
     {{138, 153, 136, 167, 152, 152},
      {107, 167, 91, 122, 107, 167},
      {107, 167, 91, 107, 107, 167}}},
};

void hevc_cabac_contexts(struct hevc_dec *d)
{
    const struct hevc_slice *sl = &d->sl;
    /* 9-7: a P slice and a B slice exchange their tables on cabac_init */
    int type = sl->type == 2   ? 0
               : sl->type == 1 ? 1 + sl->cabac_init
                               : 2 - sl->cabac_init;
    int qp = hevc_clip(sl->qp, 0, 51);
    for (size_t e = 0; e < sizeof INIT / sizeof INIT[0]; e++)
        for (int i = 0; i < INIT[e].n; i++) {
            int v = INIT[e].v[type][i];
            int m = (v >> 4) * 5 - 45, n = ((v & 15) << 3) - 16;
            int pre = hevc_clip(((m * qp) >> 4) + n, 1, 126);
            d->cabac.state[INIT[e].at + i] =
                (uint8_t)(pre <= 63 ? (63 - pre) << 1 : (pre - 64) << 1 | 1);
        }
}

void hevc_cabac_start(struct hevc_dec *d)
{
    d->cabac.range = 510;
    d->cabac.offset = br_bits(&d->br, 9);
}

static inline void renorm(struct hevc_dec *d)
{
    struct hevc_cabac *c = &d->cabac;
    while (c->range < 256) {
        c->range <<= 1;
        c->offset = c->offset << 1 | br_bit(&d->br);
    }
}

int hevc_bin(struct hevc_dec *d, int ctx)
{
    struct hevc_cabac *c = &d->cabac;
    int st = c->state[ctx] >> 1, mps = c->state[ctx] & 1, bin;
    uint32_t lps = hevc_range_lps[st][c->range >> 6 & 3];
    c->range -= lps;
    if (c->offset >= c->range) {
        bin = !mps;
        c->offset -= c->range;
        c->range = lps;
        if (st == 0)
            mps = !mps;
        st = hevc_trans_lps[st];
    } else {
        bin = mps;
        if (st < 62)
            st++;
    }
    c->state[ctx] = (uint8_t)(st << 1 | mps);
    renorm(d);
    return bin;
}

int hevc_bypass(struct hevc_dec *d)
{
    struct hevc_cabac *c = &d->cabac;
    c->offset = c->offset << 1 | br_bit(&d->br);
    if (c->offset >= c->range) {
        c->offset -= c->range;
        return 1;
    }
    return 0;
}

uint32_t hevc_bypass_bits(struct hevc_dec *d, int n)
{
    uint32_t v = 0;
    while (n-- > 0)
        v = v << 1 | (uint32_t)hevc_bypass(d);
    return v;
}

int hevc_terminate(struct hevc_dec *d)
{
    struct hevc_cabac *c = &d->cabac;
    c->range -= 2;
    if (c->offset >= c->range)
        return 1;
    renorm(d);
    return 0;
}
