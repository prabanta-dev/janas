/* SPDX-License-Identifier: GPL-3.0-or-later
   Copyright (C) 2026 Maurizio Cammalleri */
/*
 * cache_dir.h - the directory where Janas keeps its cache: what the engine
 * learns about this machine and each model, the chat's measures, the MCP
 * servers' logs, the skills' runs, Brebus's map tiles. JANAS_CACHE_DIR
 * when set and not empty (the directory itself), else
 * $XDG_CACHE_HOME/janas, else ~/.cache/janas (on Windows
 * %LOCALAPPDATA%\janas, through win_compat's getenv).
 */
#ifndef JANAS_COMMON_CACHE_DIR_H
#define JANAS_COMMON_CACHE_DIR_H

#include <stddef.h>

/* The cache's directory into path, without a separator at its end. With
   create every level that is missing is made. 0, or -1 if there is no
   place for it or it does not fit with 32 bytes to spare (for a file's
   name after it). */
int janas_cache_dir(char *path, size_t len, int create);

/* The same with "/" and sub after it (sub may hold more levels), made
   with create. 0, or -1. */
int janas_cache_sub(char *path, size_t len, const char *sub, int create);

/* JANAS_CACHE_DIR set to dir for this process and the programs it starts
   (a --cache-dir option): a relative dir is made absolute from the
   current directory, so that a child started elsewhere finds the same.
   0, or -1 with errno. */
int janas_cache_dir_set(const char *dir);

#endif
