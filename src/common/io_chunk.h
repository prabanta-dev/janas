/* SPDX-License-Identifier: GPL-3.0-or-later
   Copyright (C) 2026 Maurizio Cammalleri */
/*
 * io_chunk.h - how much one read asks for. macOS's pread refuses more
 * than INT_MAX bytes at once (EINVAL), where Linux returns a part of
 * them: a Qwen4-35B-A3B's resident region, 26 GB, could not be read on a
 * Mac (10 Dec 2026). Every large read asks for at most 1 GiB, its loop
 * taking the rest.
 */
#ifndef JANAS_COMMON_IO_CHUNK_H
#define JANAS_COMMON_IO_CHUNK_H

#include <stddef.h>
#include <stdint.h>

#define JANAS_IO_CHUNK ((size_t)1 << 30)

static inline size_t janas_io_len(uint64_t n)
{
    return n < JANAS_IO_CHUNK ? (size_t)n : JANAS_IO_CHUNK;
}

#endif
