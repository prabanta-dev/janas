/* SPDX-License-Identifier: GPL-3.0-or-later
   Copyright (C) 2026 Maurizio Cammalleri */
/*
 * proof.h - a program started by another proves, on a port anyone could
 * have taken, that it is the one started: the starter gives it a secret in
 * its environment, then asks a fresh challenge, and the answer is
 * SHA-256(secret ":" challenge). Nobody else knows the secret, and an
 * answer seen once is no answer to the next challenge. Before any key or
 * token goes to the port (review of 15 Dec 2026, Brebus I12: outside
 * Linux nothing checked who listened there).
 */
#ifndef JANAS_COMMON_PROOF_H
#define JANAS_COMMON_PROOF_H

#include <stddef.h>

/* 64 hex digits of randomness, for a secret or a challenge: 0, or -1 */
int janas_proof_random(char out[65]);
/* the answer to challenge for secret, 64 hex digits */
void janas_proof_answer(const char *secret, const char *challenge,
                        char out[65]);

#endif
