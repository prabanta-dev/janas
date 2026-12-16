/* SPDX-License-Identifier: GPL-3.0-or-later
   Copyright (C) 2026 Maurizio Cammalleri */
/*
 * test_oauth_policy.c - where signing in to an MCP server may go (review
 * of 15 Dec 2026): the addresses a remote server names - its metadata,
 * its authorization server, their endpoints - only on the Internet unless
 * they are its own host; a server on this computer names local ones. And
 * the policy that then holds refuses this computer, the local network and
 * the cloud's metadata address.
 */
#ifndef __linux__
#include <stdio.h>
int main(void)
{
    printf("test_oauth_policy: skipped, written for Linux\n");
    return 0;
}
#else
#include <arpa/inet.h>
#include <netinet/in.h>
#include <stdio.h>
#include <string.h>

#include "common/mcp_oauth.h"
#include "common/mcp_policy.h"

static int failures;

#define CHECK(c, ...)                                                          \
    do {                                                                       \
        if (!(c)) {                                                            \
            printf(__VA_ARGS__);                                               \
            printf("\n");                                                      \
            failures++;                                                        \
        }                                                                      \
    } while (0)

static int allowed(const char *ip)
{
    static const struct janas_net_policy p = {.public_only = 1};
    struct sockaddr_in a = {.sin_family = AF_INET};
    inet_pton(AF_INET, ip, &a.sin_addr);
    return janas_net_allowed(&p, ip, "443", (const struct sockaddr *)&a);
}

int main(void)
{
    static const struct {
        const char *server, *url;
        int public_only;
    } c[] = {
        {"https://mcp.example.com/mcp", "https://mcp.example.com/.well-known/x",
         0},
        {"https://mcp.example.com/mcp", "https://auth.example.org/token", 1},
        {"https://mcp.example.com/mcp", "http://127.0.0.1:8080/token", 1},
        {"https://mcp.example.com/mcp", "http://localhost/token", 1},
        {"https://MCP.example.com/mcp", "https://mcp.example.com/token", 0},
        {"http://127.0.0.1:9000/mcp", "http://127.0.0.1:9001/token", 0},
        {"http://localhost:9000/mcp", "http://localhost:9001/token", 0},
        {NULL, "https://auth.example.org/token", 1},
        {"https://mcp.example.com/mcp", "not a url", 1},
    };
    for (size_t i = 0; i < sizeof c / sizeof *c; i++)
        CHECK(janas_oauth_public_only(c[i].server, c[i].url) ==
                  c[i].public_only,
              "%s naming %s: public only %d, want %d",
              c[i].server ? c[i].server : "(none)", c[i].url, !c[i].public_only,
              c[i].public_only);
    CHECK(!allowed("127.0.0.1"), "public only: 127.0.0.1 allowed");
    CHECK(!allowed("192.168.1.10"), "public only: 192.168.1.10 allowed");
    CHECK(!allowed("169.254.169.254"), "public only: 169.254.169.254 allowed");
    CHECK(allowed("93.184.216.34"), "public only: 93.184.216.34 refused");
    printf("test_oauth_policy: %s\n", failures ? "FAILED" : "ok");
    return failures ? 1 : 0;
}
#endif
