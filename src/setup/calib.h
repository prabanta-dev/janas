/* SPDX-License-Identifier: GPL-3.0-or-later
   Copyright (C) 2026 Maurizio Cammalleri */
/*
 * calib.h - whether the servers janas-setup starts calibrate their models
 * (calib.c): asked once, the answer kept in the plan (plan.h).
 */
#ifndef JANAS_SETUP_CALIB_H
#define JANAS_SETUP_CALIB_H

/* Asks whether the models (complete: NULL or "" none) are calibrated when
   their servers first start, recommending it; the guess of how long from
   their files. 1 yes, 0 no. */
int setup_calib_ask(const char *code, const char *complete);

#endif
