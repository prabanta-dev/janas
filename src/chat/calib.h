/* SPDX-License-Identifier: GPL-3.0-or-later
   Copyright (C) 2026 Maurizio Cammalleri */
/*
 * calib.h - janas-chat's side of the calibration (include/janas/llm.h,
 * janas_llm_calibrate): the user's choice per model - automatic, the
 * recommended one, or manual - asked once and kept in
 * ~/.cache/janas/calib-<key>.txt; the calibration run with its progress on
 * the terminal; the hardware checked against the record of the one the
 * choices were made on, and a new calibration offered when it changed.
 */
#ifndef JANAS_CHAT_CALIB_H
#define JANAS_CHAT_CALIB_H

#include "janas/llm.h"

enum { CALIB_NONE = 0, CALIB_AUTO = 1, CALIB_MANUAL = 2 };

/* The choice kept for the model of catalog key key: CALIB_* */
int chat_calib_choice(const char *key);
void chat_calib_set(const char *key, int choice);

/* Asks the user (a terminal on stdin and stderr): CALIB_AUTO, CALIB_MANUAL,
   or CALIB_NONE for "not now". path: the model's file, for the guess of
   how long it takes. */
int chat_calib_ask(const char *path);

/* After the model has opened, before its conversation: the calibration
   when the choice is automatic and the model has none yet (or tune is 1:
   --tune, measured again), a new one offered when the hardware changed
   (interactive: ask), the hardware recorded. tune -1 (--no-tune): none of
   it. */
void chat_calib_engine(janas_llm *llm, int choice, int tune, int interactive);

#endif
