/* SPDX-License-Identifier: GPL-3.0-or-later
   Copyright (C) 2026 Maurizio Cammalleri */
/* mcp_hide.h - the credentials of a request's MCP tools, out of an echo */
#ifndef JANAS_SERVER_MCP_HIDE_H
#define JANAS_SERVER_MCP_HIDE_H

#include <yyjson.h>

/* tools (an array, or NULL): each of type "mcp" without "authorization",
   the values of its "headers" replaced by "(hidden)" */
void srv_mcp_hide(yyjson_mut_val *tools);

#endif
