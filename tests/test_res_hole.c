/* SPDX-License-Identifier: GPL-3.0-or-later
   Copyright (C) 2026 Maurizio Cammalleri */
/*
 * test_res_hole.c - the pages of the resident region left unread for a
 * per-layer embeddings' table kept on the disk (src/llm/res_hole.h): never
 * a byte outside the table, whole pages only, and every whole page of the
 * table. Issue #110: a table beginning inside a page had its start rounded
 * down, and the tensor before it lost the bytes it had in that page.
 */
#include <stdint.h>
#include <stdio.h>

#include "llm/res_hole.h"

static int failures;

static void check(uint64_t start, uint64_t bytes)
{
    uint64_t h[2];
    janas_res_hole(start, bytes, h);
    uint64_t end = start + bytes;
    int ok = h[0] <= h[1] && h[0] % 4096 == 0 && h[1] % 4096 == 0;
    if (h[1] > h[0]) /* inside the table, and no whole page of it left */
        ok = ok && h[0] >= start && h[1] <= end && h[0] - start < 4096 &&
             end - h[1] < 4096;
    else /* no hole: the table holds no whole page */
        ok = ok && ((start + 4095) / 4096 * 4096 + 4096 > end);
    if (!ok) {
        fprintf(stderr,
                "test_res_hole: a table at %llu of %llu bytes: hole %llu to "
                "%llu\n",
                (unsigned long long)start, (unsigned long long)bytes,
                (unsigned long long)h[0], (unsigned long long)h[1]);
        failures++;
    }
}

int main(void)
{
    /* the issue's layout: a tensor of 2,048 bytes ends at 2,398,208, where
       the table begins, 2,048 bytes into a page */
    uint64_t h[2];
    janas_res_hole(2398208, 64ull << 20, h);
    if (h[0] < 2398208) {
        fprintf(stderr,
                "test_res_hole: the hole begins at %llu, before the "
                "table: the tensor before it is not read\n",
                (unsigned long long)h[0]);
        failures++;
    }
    static const uint64_t STARTS[] = {
        0, 1, 2048, 4095, 4096, 4097, 2398208, 1ull << 32, (1ull << 32) + 173};
    static const uint64_t SIZES[] = {
        0, 1, 173, 4095, 4096, 4097, 8191, 8192, 12288, (64ull << 20) + 173};
    for (unsigned i = 0; i < sizeof STARTS / sizeof *STARTS; i++)
        for (unsigned j = 0; j < sizeof SIZES / sizeof *SIZES; j++)
            check(STARTS[i], SIZES[j]);
    if (failures)
        return 1;
    printf("test_res_hole: ok\n");
    return 0;
}
