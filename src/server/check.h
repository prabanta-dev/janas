/* SPDX-License-Identifier: GPL-3.0-or-later
   Copyright (C) 2026 Maurizio Cammalleri */
/*
 * check.h - a request's own check of its replies (check.c).
 */
#ifndef JANAS_SERVER_CHECK_H
#define JANAS_SERVER_CHECK_H

#include <yyjson.h>

#include "server.h"

/* A request's janas_check (NULL: none) into the job: 0, or -1 with why. */
int srv_check_read(yyjson_val *v, struct srv_job *j, char *why, size_t cap);

/* Choice k of the job, just ended, checked on a thread of its own; the job
   is done when its last check has answered (j->engine_over). */
void srv_check_start(struct srv_job *j, int k);

#endif
