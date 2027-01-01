/* SPDX-License-Identifier: GPL-3.0-or-later
   Copyright (C) 2026 Maurizio Cammalleri */
/*
 * route.h - a mixture's routing of one token, as the CPU and the GPU's
 * moe_topk.comp compute it, bit for bit.
 */
#ifndef JANAS_LLM_ROUTE_H
#define JANAS_LLM_ROUTE_H

#include <stdint.h>

/*
 * The k experts of the largest of ne router logits r (the first of equals,
 * in the order chosen) and their weights: each e^(logit - the largest) by
 * janas_exp_det, their sum in that order, each weight times the sum's
 * reciprocal by janas_recip_det - the softmax normalized over the k, whose
 * sum over every expert cancels. r is left as it was.
 */
/*
 * MiniCPM5's choice for one token: each expert's score the sigmoid of its
 * logit, the k best by score plus the layer's bias (the first of equals),
 * their scores the weights, normalized to one (the sum at least 2^-14, as
 * llama.cpp) and times scale. Deterministic (janas_sigmoid_det, one
 * correctly rounded division a weight): moe_topk.comp computes the same.
 */
/* The same among the experts of the groups_used best of groups equal
   groups of experts (Ling 3.0; DeepSeek-V3's rule): a group's score is the
   sum of its two largest choices. groups 1: every expert. ne a multiple of
   groups, two experts a group at least, k no more than the experts of
   the groups used. */
void janas_route_sigmoid_groups(const float *r, const float *bias, uint32_t ne,
                                uint32_t k, float scale, uint32_t groups,
                                uint32_t groups_used, uint32_t *ids, float *w);
void janas_route_sigmoid(const float *r, const float *bias, uint32_t ne,
                         uint32_t k, float scale, uint32_t *ids, float *w);

void janas_route_topk(const float *r, uint32_t ne, uint32_t k, uint32_t *ids,
                      float *w);

#endif
