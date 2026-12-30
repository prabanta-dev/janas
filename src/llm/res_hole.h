/* SPDX-License-Identifier: GPL-3.0-or-later
   Copyright (C) 2026 Maurizio Cammalleri */
/*
 * res_hole.h - the part of the resident region left unread when the
 * per-layer embeddings' table stays on the disk (model_load.c): the whole
 * 4096-byte pages that hold nothing but the table. A table that begins or
 * ends inside a page shares that page with the tensor beside it, which is
 * read: the page stays.
 */
#ifndef JANAS_LLM_RES_HOLE_H
#define JANAS_LLM_RES_HOLE_H

#include <stdint.h>

/* start and bytes: the table's place in the region; hole[0] .. hole[1]: the
   bytes to leave out, hole[0] == hole[1] when no whole page is the
   table's alone */
static inline void janas_res_hole(uint64_t start, uint64_t bytes,
                                  uint64_t hole[2])
{
    hole[0] = (start + 4095) & ~4095ull;
    hole[1] = (start + bytes) & ~4095ull;
    if (hole[1] < hole[0])
        hole[1] = hole[0];
}

#endif
