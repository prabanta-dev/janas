/* SPDX-License-Identifier: GPL-3.0-or-later
   Copyright (C) 2026 Maurizio Cammalleri */
/*
 * sparse_probe.h - a probe of the activations' sparsity, for measuring only
 * (sparse_probe.c: JANAS_SPARSE, JANAS_SPARSE_STATS; off unless asked).
 */
#ifndef JANAS_LLM_SPARSE_PROBE_H
#define JANAS_LLM_SPARSE_PROBE_H

#include <stddef.h>

/* x itself when the probe is off; else a copy of it (this thread's, valid
   until the next call) with its smallest values set to zero, the vector
   counted first when statistics are asked. */
const float *janas_sparse_probe(const float *x, size_t n);

#endif
