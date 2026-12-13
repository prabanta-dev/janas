/* SPDX-License-Identifier: GPL-3.0-or-later
   Copyright (C) 2026 Maurizio Cammalleri */
/*
 * kv_sim.h - a probe of fewer bits for the KV cache, for measuring only:
 * each key and value row is rounded to the given bits before it enters the
 * cache, then stored as usual (with JANAS_KV=16 the cache adds next to no
 * error of its own). Off unless asked:
 *
 *   JANAS_KV_SIM=k4,v4,g32,hk,hv
 *     kB / vB  the keys' / values' bits (2-8; none: left alone)
 *     gN       a scale per group of N numbers (a power of two dividing the
 *              head; none: one per row, as the cache keeps them)
 *     hk / hv  the keys / values turned by a Walsh-Hadamard rotation with
 *              fixed signs before rounding, and turned back after: the
 *              rounding then happens where an outlier is spread over the
 *              whole row
 */
#ifndef JANAS_LLM_KV_SIM_H
#define JANAS_LLM_KV_SIM_H

#include <stdint.h>

/* 1 when JANAS_KV_SIM asks for anything (read once). */
int janas_kv_sim_on(void);
/* Rounds a key row (is_v 0) or a value row (1) of n numbers in place. */
void janas_kv_sim_row(float *x, uint32_t n, int is_v);

#endif
