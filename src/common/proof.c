/* SPDX-License-Identifier: GPL-3.0-or-later
   Copyright (C) 2026 Maurizio Cammalleri */
/*
 * proof.c - a started program's proof of who it is (proof.h).
 */
#include "proof.h"

#include <stdint.h>
#include <string.h>
#include <sys/random.h>

#include "common/sha256.h"

int janas_proof_random(char out[65])
{
    uint8_t r[32];
    if (getrandom(r, sizeof r, 0) != (ssize_t)sizeof r)
        return -1;
    static const char d[] = "0123456789abcdef";
    for (int i = 0; i < 32; i++)
        out[2 * i] = d[r[i] >> 4], out[2 * i + 1] = d[r[i] & 15];
    out[64] = 0;
    return 0;
}

void janas_proof_answer(const char *secret, const char *challenge, char out[65])
{
    struct janas_sha256 s;
    janas_sha256_init(&s);
    janas_sha256_update(&s, secret, strlen(secret));
    janas_sha256_update(&s, ":", 1);
    janas_sha256_update(&s, challenge, strlen(challenge));
    janas_sha256_hex(&s, out);
}
