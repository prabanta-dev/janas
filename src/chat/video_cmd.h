/* SPDX-License-Identifier: GPL-3.0-or-later
   Copyright (C) 2026 Maurizio Cammalleri */
/*
 * video_cmd.h - the chat's /video command (video_cmd.c): a video file, or
 * a folder of frames, given to the model as a video.
 */
#ifndef JANAS_CHAT_VIDEO_CMD_H
#define JANAS_CHAT_VIDEO_CMD_H

#include <stddef.h>

#include "janas/llm.h"

/* "/video <file>": a video file for the next message. "/video <folder>
   [frames a second]": the PNG and JPEG files of the folder, in the order
   of their names, as the frames of a video taken that many a second (2
   when not given). What to tell the user is written to say. 0, or -1 when
   no video was given. */
int chat_video_run(janas_llm_chat *c, const char *arg, char *say, size_t len);

#endif
