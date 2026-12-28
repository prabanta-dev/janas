/* SPDX-License-Identifier: GPL-3.0-or-later
   Copyright (C) 2026 Maurizio Cammalleri */
/*
 * http.c - Brebus's daemon, on 127.0.0.1 alone: its page at /, the
 * answers of api.c at /brebus/<what>. A web page of any site could make
 * the browser send requests to the loopback address, and a site whose name
 * resolves to 127.0.0.1 could read the answers: the Host must name this
 * daemon, and an Origin, when a browser sends one, must be its own page's.
 *
 * Served (brebus --serve), it listens where it is told, over HTTPS when
 * it has a certificate (mhd_tls.c), and asks for a login (auth.c): every
 * request but the login's own needs a session; an Origin must be the page
 * of the Host asked.
 */
#include <stdio.h>
#include <stdlib.h>
#include <stdatomic.h>
#include <string.h>
#include <strings.h>
#include <sys/utsname.h>
#include <sys/socket.h>

#include <microhttpd.h>
#include <netinet/in.h>
#ifdef _WIN32
#include <ws2tcpip.h>
#else
#include <arpa/inet.h>
#endif

#include "brebus.h"
#include "brebus_app_html.h"     /* made by build.sh from app.html */
#include "brebus_frame_html.h"   /* and from frame.html */
#include "brebus_login_html.h"   /* and from login.html */
#include "server_monitor_html.h" /* janas-server's monitor page */
#include "common/proof.h"
#include "common/mhd_tls.h"

static const char CSP[] =
    "default-src 'none'; script-src 'unsafe-inline' 'self'; style-src "
    "'unsafe-inline' 'self'; font-src 'self'; img-src 'self' data:; "
    "connect-src 'self'; frame-src 'self'; base-uri 'none'; form-action "
    "'none'; frame-ancestors 'none'";

static int hsts; /* served over HTTPS: browsers told to keep to it */

/* served: a name a site cannot make its own by rebinding it to this
   machine - an address, localhost, this machine's name, one given with
   --host-name */
static int served_name(const struct brebus *b, const char *host)
{
    char h[256];
    size_t n;
    if (host[0] == '[') {
        const char *e = strchr(host, ']');
        return e && (e[1] == 0 || e[1] == ':');
    }
    n = strcspn(host, ":");
    if (!n || n >= sizeof h)
        return 0;
    memcpy(h, host, n);
    h[n] = 0;
    if (strspn(h, "0123456789.") == n || !strcasecmp(h, "localhost"))
        return 1;
    struct utsname u;
    if (uname(&u) == 0) {
        size_t m = strlen(u.nodename);
        if (!strcasecmp(h, u.nodename) ||
            (n == m + 6 && !strncasecmp(h, u.nodename, m) &&
             !strcasecmp(h + m, ".local")))
            return 1;
    }
    for (const char *s = b->names; *s;) {
        size_t k = strcspn(s, ",");
        if (k == n && !strncasecmp(s, h, n))
            return 1;
        s += k + (s[k] == ',');
    }
    return 0;
}

/* "127.0.0.1:port" or "localhost:port"; served, a name of the machine
   (the login guards it, served_name the name) */
static int ours(const struct brebus *b, const char *host)
{
    if (b->serve)
        return host && *host && strlen(host) < 256 &&
               !strpbrk(host, " /\\;,\"'<>") && served_name(b, host);
    char a[64], c[64];
    snprintf(a, sizeof a, "127.0.0.1:%u", b->port);
    snprintf(c, sizeof c, "localhost:%u", b->port);
    return host && (!strcmp(host, a) || !strcmp(host, c));
}

/* what a user's own Brebus may ask of the models' server: the models,
   their answers, their state - not what the server keeps (its files,
   stored replies, conversations, shared by every user) nor stopping a
   model others use */
static int child_route(const char *method, const char *url)
{
    static const char *const get[] = {
        "/v1/models",        "/api/tags",      "/api/ps",
        "/api/version",      "/monitor",       "/monitor/",
        "/monitor/events",   "/brebus/server", "/brebus/server/choices",
        "/janas/calibration"};
    static const char *const post[] = {"/v1/chat/completions",
                                       "/v1/completions",
                                       "/v1/embeddings",
                                       "/v1/messages",
                                       "/v1/responses",
                                       "/v1/audio/transcriptions",
                                       "/v1/audio/translations",
                                       "/v1/audio/speech",
                                       "/api/chat",
                                       "/api/generate",
                                       "/api/embed",
                                       "/api/embeddings",
                                       "/api/show",
                                       "/brebus/server/start"};
    int g = !strcmp(method, "GET");
    const char *const *l = g ? get : post;
    size_t n = g ? sizeof get / sizeof *get : sizeof post / sizeof *post;
    if (!g && strcmp(method, "POST"))
        return 0;
    for (size_t i = 0; i < n; i++)
        if (!strcmp(url, l[i]))
            return 1;
    return 0;
}

static enum MHD_Result reply(struct MHD_Connection *conn, unsigned status,
                             const char *type, const char *body, size_t n,
                             int is_static)
{
    struct MHD_Response *r =
        is_static ? MHD_create_response_from_buffer_static(n, body)
                  : MHD_create_response_from_buffer_copy(n, body);
    if (!r)
        return MHD_NO;
    MHD_add_response_header(r, "Content-Type", type);
    MHD_add_response_header(r, "X-Content-Type-Options", "nosniff");
    MHD_add_response_header(r, "Cache-Control", "no-store");
    MHD_add_response_header(r, "Referrer-Policy", "no-referrer");
    if (!strncmp(type, "text/html", 9))
        MHD_add_response_header(r, "Content-Security-Policy", CSP);
    if (hsts)
        MHD_add_response_header(r, "Strict-Transport-Security",
                                "max-age=31536000");
    enum MHD_Result ret = MHD_queue_response(conn, status, r);
    MHD_destroy_response(r);
    return ret;
}

#define MAX_BODY (32u << 20)
#define MAX_UPLOAD (512u << 20) /* a file sent from a browser */

/* a request's body, gathered as it comes */
struct req {
    struct janas_buf body;
    int too_big; /* 1: past cap; 2: past what all requests may hold */
    size_t cap;  /* the most of a body taken */
    /* an upload: written to its file as it comes, never held whole in
       memory - 512 MiB a connection, 64 of them (review of 15 Dec 2026,
       M13) */
    int fd;
    size_t wrote;
    char path[4600];
    struct janas_buf err; /* its file's opening failed: the answer */
};

/* the bodies held in memory by every connection, MAX_HELD at most */
#define MAX_HELD ((size_t)256 << 20)
static _Atomic size_t held;

/* before a login, a body as large as a login's (a request of no one is
   not kept in memory by the megabyte) */
#define MAX_ANON (64 << 10)

static void completed(void *cls, struct MHD_Connection *conn, void **state,
                      enum MHD_RequestTerminationCode why)
{
    (void)cls, (void)conn, (void)why;
    struct req *r = *state;
    if (r) {
        atomic_fetch_sub(&held, r->body.n);
        if (r->fd >= 0) { /* an upload left half: not kept */
            close(r->fd);
            remove(r->path);
        }
        janas_buf_free(&r->body);
        janas_buf_free(&r->err);
        free(r);
        *state = NULL;
    }
}

static char desk_key[65];

const char *brebus_desk_key(void)
{
    return desk_key;
}

void brebus_desk_key_set(const char *key)
{
    snprintf(desk_key, sizeof desk_key, "%s", key ? key : "");
}

/* s is the desktop's key, compared in constant time */
static int desk_is(const struct brebus *b, const char *s)
{
    if (!s || strlen(s) != 64 || strlen(b->desk_key) != 64)
        return 0;
    uint8_t d = 0;
    for (int k = 0; k < 64; k++)
        d |= (uint8_t)(s[k] ^ b->desk_key[k]);
    return !d;
}

/* the key in the request's cookie brebus_desk, or its X-Brebus-Key */
static int desk_carried(const struct brebus *b, struct MHD_Connection *conn)
{
    if (desk_is(b, MHD_lookup_connection_value(conn, MHD_HEADER_KIND,
                                               "X-Brebus-Key")))
        return 1;
    const char *c =
        MHD_lookup_connection_value(conn, MHD_HEADER_KIND, "Cookie");
    while (c && *c) {
        while (*c == ' ' || *c == ';')
            c++;
        const char *e = strchr(c, ';');
        size_t n = e ? (size_t)(e - c) : strlen(c);
        if (n == 12 + 64 && !strncmp(c, "brebus_desk=", 12)) {
            char k[65];
            memcpy(k, c + 12, 64);
            k[64] = 0;
            if (desk_is(b, k))
                return 1;
        }
        c = e;
    }
    return 0;
}

static enum MHD_Result json(struct MHD_Connection *conn, unsigned status,
                            struct janas_buf *o)
{
    static const char oom[] = "{\"error\": \"out of memory\"}";
    enum MHD_Result r =
        o->oom ? reply(conn, 500, "application/json", oom, sizeof oom - 1, 1)
               : reply(conn, status, "application/json", o->p ? o->p : "", o->n,
                       0);
    janas_buf_free(o);
    return r;
}

static enum MHD_Result handler(void *cls, struct MHD_Connection *conn,
                               const char *url, const char *method,
                               const char *version, const char *upload,
                               size_t *upload_n, void **state)
{
    (void)version;
    struct brebus *b = cls;
    if (!*state) { /* the first call: the head, and room for the body */
        const char *host =
            MHD_lookup_connection_value(conn, MHD_HEADER_KIND, "Host");
        const char *origin =
            MHD_lookup_connection_value(conn, MHD_HEADER_KIND, "Origin");
        char own[2][300];
        snprintf(own[0], sizeof own[0], "http://127.0.0.1:%u", b->port);
        snprintf(own[1], sizeof own[1], "http://localhost:%u", b->port);
        if (b->serve && host) /* served: the page of the Host asked */
            snprintf(own[0], sizeof own[0], "%s://%.250s",
                     b->tls ? "https" : "http", host),
                snprintf(own[1], sizeof own[1], "%s", own[0]);
        /* the libraries are anyone's: an artifact's frame, of no origin,
           asks for them too (its fonts with an Origin: null); so are
           OpenStreetMap's tiles, which a view's map asks for from its
           sandbox (Origin: null): public pictures, nothing of the user's */
        int lib =
            !strcmp(method, "GET") && (!strncmp(url, "/brebus/lib/", 12) ||
                                       !strncmp(url, "/brebus/tile/", 13));
        /* a user's own Brebus: its front's requests alone, by its token
           (the front checked the Host, the Origin and the session) */
        const char *ct = MHD_lookup_connection_value(conn, MHD_HEADER_KIND,
                                                     "X-Brebus-Child");
        int child_ok = 0;
        if (b->child && ct && strlen(ct) == 64) {
            uint8_t d = 0;
            for (int k = 0; k < 64; k++)
                d |= (uint8_t)(ct[k] ^ b->child_token[k]);
            child_ok = !d;
        }
        /* who answers on this port proves it knows the token, before the
           front sends it (proof.h; review of 15 Dec 2026, I12) */
        if (b->child && !strcmp(method, "GET") &&
            !strcmp(url, "/brebus/proof")) {
            const char *ch =
                MHD_lookup_connection_value(conn, MHD_GET_ARGUMENT_KIND, "c");
            struct janas_buf o = {0};
            if (ch && strlen(ch) == 64) {
                char ans[65];
                janas_proof_answer(b->child_token, ch, ans);
                janas_buf_printf(&o, "{\"proof\": \"%s\"}", ans);
            }
            return o.n ? json(conn, 200, &o)
                       : reply(conn, 400, "application/json", "{}", 2, 1);
        }
        if (b->child && !child_ok) {
            static const char no[] = "{\"error\": \"not this Brebus's\"}";
            return reply(conn, 403, "application/json", no, sizeof no - 1, 1);
        }
        if (!b->child &&
            (!ours(b, host) || (!lib && origin && strcmp(origin, own[0]) &&
                                strcmp(origin, own[1])))) {
            static const char no[] = "{\"error\": \"not this page's\"}";
            return reply(conn, 403, "application/json", no, sizeof no - 1, 1);
        }
        /* a GET carries no Origin from another site (a picture, a frame, a
           link followed), and some of Brebus's start servers or fetch
           (/brebus/view starts the MCP server it names, /brebus/hf/ and
           /brebus/ext/ fetch and keep): a browser's request another site
           made is refused, as its POST is (review of 15 Dec 2026, I10).
           The page's own and a typed address pass; the libraries and the
           tiles (their key) are asked from the sandboxes */
        const char *sfs = MHD_lookup_connection_value(conn, MHD_HEADER_KIND,
                                                      "Sec-Fetch-Site");
        if (!b->child && !strcmp(method, "GET") &&
            !strncmp(url, "/brebus/", 8) && !lib &&
            strcmp(url, "/brebus/lang.js") && sfs &&
            strcmp(sfs, "same-origin") && strcmp(sfs, "none")) {
            static const char no[] = "{\"error\": \"asked by another site\"}";
            return reply(conn, 403, "application/json", no, sizeof no - 1, 1);
        }
        struct req *r = calloc(1, sizeof(*r));
        if (!r)
            return MHD_NO;
        r->fd = -1;
        r->cap = !strcmp(url, "/brebus/upload") ? MAX_UPLOAD : MAX_BODY;
        if (b->serve && !b->child) {
            char who[128];
            int adm = 0;
            if (!(ct && brebus_child_token_ok(ct)) &&
                !brebus_auth_user(conn, who, sizeof who, &adm))
                r->cap = MAX_ANON;
        }
        *state = r;
        return MHD_YES;
    }
    struct req *r = *state;
    if (*upload_n) { /* more of the body */
        size_t got = *upload_n;
        *upload_n = 0;
        if (r->too_big || r->err.n)
            return MHD_YES;
        if (r->body.n + r->wrote + got > r->cap) {
            r->too_big = 1;
        } else if (!strcmp(method, "POST") && !strcmp(url, "/brebus/upload")) {
            if (r->fd < 0 && !r->wrote) {
                const char *nm = MHD_lookup_connection_value(
                    conn, MHD_GET_ARGUMENT_KIND, "name");
                r->fd =
                    brebus_upload_open(b, nm, r->path, sizeof r->path, &r->err);
            }
            for (size_t at = 0; r->fd >= 0 && at < got;) {
                ssize_t w = write(r->fd, upload + at, got - at);
                if (w <= 0) {
                    close(r->fd);
                    remove(r->path);
                    r->fd = -1;
                    janas_buf_puts(&r->err, "{\"error\": \"it could not be "
                                            "written (disk full?)\"}");
                    break;
                }
                at += (size_t)w;
            }
            r->wrote += got;
        } else if (atomic_fetch_add(&held, got) + got > MAX_HELD) {
            atomic_fetch_sub(&held, got);
            r->too_big = 2; /* the others' bodies fill the room */
        } else {
            size_t before = r->body.n;
            janas_buf_put(&r->body, upload, got);
            atomic_fetch_sub(&held, got - (r->body.n - before));
        }
        return MHD_YES;
    }
    if (r->too_big) {
        static const char no[] = "{\"error\": \"the body is too large\"}",
                          busy[] = "{\"error\": \"too much being sent at "
                                   "once: try again\"}";
        return r->too_big == 2
                   ? reply(conn, 503, "application/json", busy, sizeof busy - 1,
                           1)
                   : reply(conn, 413, "application/json", no, sizeof no - 1, 1);
    }
    int get = !strcmp(method, "GET"), post = !strcmp(method, "POST");
    /* the page's language (lang.c), anyone's: the login's page asks for
       it too */
    if (get && !strcmp(url, "/brebus/lang.js")) {
        struct janas_buf o = {0};
        const char *want =
            MHD_lookup_connection_value(conn, MHD_GET_ARGUMENT_KIND, "want");
        if (brebus_lang_js(b->bin_dir, want, &o) != 0) {
            janas_buf_free(&o);
            return MHD_NO;
        }
        enum MHD_Result ret =
            reply(conn, 200, "text/javascript; charset=utf-8", o.p, o.n, 0);
        janas_buf_free(&o);
        return ret;
    }
    int models_api =
        !strncmp(url, "/v1/", 4) || !strncmp(url, "/api/", 5) ||
        (get && (!strcmp(url, "/monitor") || !strcmp(url, "/monitor/") ||
                 !strcmp(url, "/monitor/events"))) ||
        !strncmp(url, "/janas/calibration", 18) ||
        !strcmp(url, "/brebus/server") || !strncmp(url, "/brebus/server/", 15);
    /* Brebus on this computer: its page opened with its key (which the
       cookie then carries), and every route of Brebus's own with it; the
       models' API (/v1/, /api/, the monitor), the libraries, the map's
       tiles and the page's language stay anyone's on this computer, as
       janas-server's are */
    if (!b->serve && !b->child && b->desk_key[0]) {
        int page = get && (!strcmp(url, "/") || !strcmp(url, "/index.html"));
        int open =
            (!strncmp(url, "/v1/", 4) || !strncmp(url, "/api/", 5) ||
             (get && (!strcmp(url, "/monitor") || !strcmp(url, "/monitor/") ||
                      !strcmp(url, "/monitor/events"))) ||
             !strncmp(url, "/janas/calibration", 18)) ||
            (get && (!strncmp(url, "/brebus/lib/", 12) ||
                     !strncmp(url, "/brebus/tile/", 13) ||
                     !strcmp(url, "/brebus/lang.js")));
        if (page && desk_is(b, MHD_lookup_connection_value(
                                   conn, MHD_GET_ARGUMENT_KIND, "key"))) {
            struct MHD_Response *rs = MHD_create_response_from_buffer_static(
                sizeof janas_brebus_app_html - 1, janas_brebus_app_html);
            if (!rs)
                return MHD_NO;
            char ck[160];
            snprintf(ck, sizeof ck,
                     "brebus_desk=%s; Path=/; HttpOnly; SameSite=Strict",
                     b->desk_key);
            MHD_add_response_header(rs, "Content-Type",
                                    "text/html; charset=utf-8");
            MHD_add_response_header(rs, "X-Content-Type-Options", "nosniff");
            MHD_add_response_header(rs, "Cache-Control", "no-store");
            MHD_add_response_header(rs, "Referrer-Policy", "no-referrer");
            MHD_add_response_header(rs, "Content-Security-Policy", CSP);
            MHD_add_response_header(rs, "Set-Cookie", ck);
            enum MHD_Result ret = MHD_queue_response(conn, 200, rs);
            MHD_destroy_response(rs);
            return ret;
        }
        if (!open && !desk_carried(b, conn)) {
            if (page) {
                static const char no[] =
                    "<!DOCTYPE html><meta charset=\"utf-8\"><title>Brebus</title>"
                    "<p>Open Brebus from its menu entry, or start it again: "
                    "this page needs the key it opens with.</p>";
                return reply(conn, 403, "text/html; charset=utf-8", no,
                             sizeof no - 1, 1);
            }
            static const char no[] = "{\"error\": \"not Brebus's own page\"}";
            return reply(conn, 403, "application/json", no, sizeof no - 1, 1);
        }
    }
    if (b->child) {
        /* the models are the front's: there, with this Brebus's token */
        if (models_api) {
            char hv[128];
            snprintf(hv, sizeof hv, "X-Brebus-Child: %s", b->child_token);
            struct MHD_Response *resp = NULL;
            unsigned status = 0;
            if (brebus_proxy_to(b, conn, method, url, r->body.p, r->body.n,
                                b->front_port, b->front_tls, NULL, hv, &resp,
                                &status) != 0) {
                static const char no[] =
                    "{\"error\": \"the models' Brebus does not answer\"}";
                return reply(conn, 502, "application/json", no, sizeof no - 1,
                             1);
            }
            enum MHD_Result ret = MHD_queue_response(conn, status, resp);
            MHD_destroy_response(resp);
            return ret;
        }
        /* what touches the machine itself, an administrator's alone */
        static const char *const NO[] = {"/brebus/open",
                                         "/brebus/pick",
                                         "/brebus/connectors/install",
                                         "/brebus/connectors/inspect",
                                         "/brebus/models/remove",
                                         "/brebus/get/start",
                                         "/brebus/get/stop",
                                         "/brebus/get/clean",
                                         "/brebus/python/install",
                                         "/brebus/python/remove",
                                         "/brebus/autostart",
                                         "/brebus/cache-dir",
                                         "/brebus/update"};
        for (size_t i = 0; i < sizeof NO / sizeof *NO; i++)
            if (!strcmp(url, NO[i]) &&
                (post || !strcmp(url, "/brebus/autostart"))) {
                static const char no[] =
                    "{\"error\": \"an administrator's to do on this "
                    "Brebus\"}";
                return reply(conn, 403, "application/json", no, sizeof no - 1,
                             1);
            }
    }
    if (b->serve) {
        /* a user's own Brebus asking for the models: its token, those
           routes alone */
        const char *ct = MHD_lookup_connection_value(conn, MHD_HEADER_KIND,
                                                     "X-Brebus-Child");
        if (ct) {
            if (!models_api || !child_route(method, url) ||
                !brebus_child_token_ok(ct)) {
                static const char no[] = "{\"error\": \"not allowed\"}";
                return reply(conn, 403, "application/json", no, sizeof no - 1,
                             1);
            }
            goto routes;
        }
        /* the login, the one thing served without a session */
        if (get && !strcmp(url, "/login"))
            return reply(conn, 200, "text/html; charset=utf-8",
                         janas_brebus_login_html,
                         sizeof janas_brebus_login_html - 1, 1);
        int login = post && !strcmp(url, "/brebus/auth/login"),
            setup = post && !strcmp(url, "/brebus/auth/setup");
        if (login || setup) {
            struct janas_buf o = {0};
            char ck[256];
            int st = login ? brebus_auth_login(b, conn, r->body.p, r->body.n,
                                               &o, ck, sizeof ck)
                           : brebus_auth_setup(b, conn, r->body.p, r->body.n,
                                               &o, ck, sizeof ck);
            struct MHD_Response *rs =
                MHD_create_response_from_buffer_copy(o.n, o.p ? o.p : "");
            janas_buf_free(&o);
            if (!rs)
                return MHD_NO;
            MHD_add_response_header(rs, "Content-Type", "application/json");
            MHD_add_response_header(rs, "Cache-Control", "no-store");
            if (ck[0])
                MHD_add_response_header(rs, "Set-Cookie", ck);
            if (hsts)
                MHD_add_response_header(rs, "Strict-Transport-Security",
                                        "max-age=31536000");
            enum MHD_Result ret = MHD_queue_response(conn, (unsigned)st, rs);
            MHD_destroy_response(rs);
            return ret;
        }
        /* a tile of OpenStreetMap for a view's map: asked from the view's
           sandbox, which carries no session; public pictures, nothing of
           the user's */
        if (get && !strncmp(url, "/brebus/tile/", 13))
            goto routes;
        char user[64];
        int admin = 0;
        if (!brebus_auth_user(conn, user, sizeof user, &admin)) {
            if (get && (!strcmp(url, "/") || !strcmp(url, "/index.html"))) {
                struct MHD_Response *rs =
                    MHD_create_response_from_buffer_static(0, "");
                if (!rs)
                    return MHD_NO;
                MHD_add_response_header(rs, "Location", "/login");
                enum MHD_Result ret = MHD_queue_response(conn, 302, rs);
                MHD_destroy_response(rs);
                return ret;
            }
            static const char no[] = "{\"error\": \"log in first\"}";
            return reply(conn, 401, "application/json", no, sizeof no - 1, 1);
        }
        /* the role as it is now: an account removed, demoted or taken out
           of its group is so at once, not at its next login */
        int role = brebus_user_role(b, user);
        if (role < 0) {
            static const char no[] =
                "{\"error\": \"this account may no longer use Brebus\"}";
            return reply(conn, 401, "application/json", no, sizeof no - 1, 1);
        }
        admin = role == 1;
        if (post && !strcmp(url, "/brebus/auth/logout")) {
            brebus_auth_logout(b, conn);
            char ck[256];
            brebus_auth_cookie(b, NULL, ck, sizeof ck);
            struct MHD_Response *rs =
                MHD_create_response_from_buffer_static(2, "{}");
            if (!rs)
                return MHD_NO;
            MHD_add_response_header(rs, "Content-Type", "application/json");
            MHD_add_response_header(rs, "Set-Cookie", ck);
            enum MHD_Result ret = MHD_queue_response(conn, 200, rs);
            MHD_destroy_response(rs);
            return ret;
        }
        if (post && !strcmp(url, "/brebus/auth/password")) {
            struct janas_buf o = {0};
            int st =
                brebus_auth_password(b, conn, user, r->body.p, r->body.n, &o);
            return json(conn, (unsigned)st, &o);
        }
        if (post && !strcmp(url, "/brebus/auth/end")) {
            struct janas_buf o = {0};
            int st = brebus_auth_end_all(b, conn, user, admin, r->body.p,
                                         r->body.n, &o);
            return json(conn, (unsigned)st, &o);
        }
        if (get && !strcmp(url, "/brebus/auth/logins")) {
            struct janas_buf o = {0};
            brebus_auth_logins(b, user, admin, &o);
            return json(conn, 200, &o);
        }
        if (get && !strcmp(url, "/brebus/auth/me")) {
            struct janas_buf o = {0};
            janas_buf_puts(&o, "{\"user\": ");
            janas_json_write_str(&o, user, strlen(user));
            janas_buf_printf(&o, ", \"admin\": %s}", admin ? "true" : "false");
            return json(conn, 200, &o);
        }
        /* a user who is not an administrator: their own Brebus */
        if (!admin) {
            unsigned short port;
            char tok[65], why[300];
            if (brebus_child_for(b, user, &port, tok, why, sizeof why) != 0) {
                struct janas_buf o = {0};
                janas_buf_puts(&o, "{\"error\": ");
                janas_json_write_str(&o, why, strlen(why));
                janas_buf_puts(&o, "}");
                return json(conn, 503, &o);
            }
            /* the page's own name, for the frame's policy there */
            const char *host =
                MHD_lookup_connection_value(conn, MHD_HEADER_KIND, "Host");
            char hx[512];
            snprintf(hx, sizeof hx,
                     "X-Brebus-Child: %s\nX-Forwarded-Host: %.250s", tok,
                     host ? host : "");
            struct MHD_Response *resp = NULL;
            unsigned status = 0;
            if (brebus_proxy_to(b, conn, method, url, r->body.p, r->body.n,
                                port, 0, NULL, hx, &resp, &status) != 0) {
                static const char no[] =
                    "{\"error\": \"your Brebus does not answer\"}";
                return reply(conn, 502, "application/json", no, sizeof no - 1,
                             1);
            }
            enum MHD_Result ret = MHD_queue_response(conn, status, resp);
            MHD_destroy_response(resp);
            return ret;
        }
    }
routes:
    if (get && (!strcmp(url, "/") || !strcmp(url, "/index.html")))
        return reply(conn, 200, "text/html; charset=utf-8",
                     janas_brebus_app_html, sizeof janas_brebus_app_html - 1,
                     1);
    if (get && !strcmp(url, "/brebus/frame")) {
        /* an artifact's frame: its own policy, no network, scripts inline
           and from the libraries, the page of this Brebus its only parent */
        const char *host =
            MHD_lookup_connection_value(conn, MHD_HEADER_KIND, "Host");
        /* a user's own Brebus: the page's name, as its front was asked */
        const char *fh =
            b->child ? MHD_lookup_connection_value(conn, MHD_HEADER_KIND,
                                                   "X-Forwarded-Host")
                     : NULL;
        if (fh && *fh && strlen(fh) < 256 && !strpbrk(fh, " /\\;,\"'<>"))
            host = fh;
        char csp[2048];
        const char *sc =
            b->tls || (b->child && b->front_tls) ? "https" : "http";
        snprintf(csp, sizeof csp,
                 "default-src 'none'; script-src 'unsafe-inline' "
                 "'unsafe-eval' %s://%s/brebus/lib/; style-src "
                 "'unsafe-inline' %s://%s/brebus/lib/; font-src data: "
                 "%s://%s/brebus/lib/; img-src data: blob:; media-src data: "
                 "blob:; worker-src blob:; connect-src 'none'; form-action "
                 "'none'; base-uri 'none'; frame-ancestors %s://%s; "
                 "sandbox allow-scripts allow-forms allow-modals "
                 "allow-downloads",
                 sc, host, sc, host, sc, host, sc, host);
        struct MHD_Response *rs = MHD_create_response_from_buffer_static(
            sizeof janas_brebus_frame_html - 1, janas_brebus_frame_html);
        if (!rs)
            return MHD_NO;
        MHD_add_response_header(rs, "Content-Type", "text/html; charset=utf-8");
        MHD_add_response_header(rs, "X-Content-Type-Options", "nosniff");
        MHD_add_response_header(rs, "Cache-Control", "no-store");
        MHD_add_response_header(rs, "Content-Security-Policy", csp);
        enum MHD_Result ret = MHD_queue_response(conn, 200, rs);
        MHD_destroy_response(rs);
        return ret;
    }
    if (get && !strncmp(url, "/brebus/lib/", 12)) {
        struct janas_buf o = {0};
        const char *mime = NULL;
        char err[400];
        if (brebus_lib(b, url + 12, &o, &mime, err, sizeof err) != 0) {
            janas_buf_free(&o);
            struct janas_buf e = {0};
            janas_buf_puts(&e, "{\"error\": ");
            janas_json_write_str(&e, err, strlen(err));
            janas_buf_puts(&e, "}");
            return json(conn, 404, &e);
        }
        struct MHD_Response *rs =
            MHD_create_response_from_buffer_copy(o.n, o.p);
        janas_buf_free(&o);
        if (!rs)
            return MHD_NO;
        MHD_add_response_header(rs, "Content-Type", mime);
        MHD_add_response_header(rs, "X-Content-Type-Options", "nosniff");
        /* the same file under the same path, always */
        MHD_add_response_header(rs, "Cache-Control",
                                "public, max-age=31536000, immutable");
        MHD_add_response_header(rs, "Access-Control-Allow-Origin", "*");
        enum MHD_Result ret = MHD_queue_response(conn, 200, rs);
        MHD_destroy_response(rs);
        return ret;
    }
    if (get && !strcmp(url, "/prabanta.png")) {
        const struct brebus_icon *i = brebus_icon(64);
        return reply(conn, 200, "image/png", (const char *)i->png, i->len, 1);
    }
    if (!strncmp(url, "/v1/", 4) || !strncmp(url, "/api/", 5) ||
        !strncmp(url, "/janas/calibration", 18) ||
        (get && (!strcmp(url, "/monitor") || !strcmp(url, "/monitor/") ||
                 !strcmp(url, "/monitor/events")))) {
        struct MHD_Response *resp = NULL;
        unsigned status = 0;
        if (brebus_proxy(b, conn, method, url, r->body.p, r->body.n, &resp,
                         &status) != 0) {
            /* the monitor's page with no model loaded: the page itself,
               which says so and follows the model once one starts, not
               the bare error below (a white page with braces) */
            if (strcmp(url, "/monitor/events") != 0 &&
                !strncmp(url, "/monitor", 8))
                return reply(conn, 200, "text/html; charset=utf-8",
                             janas_server_monitor_html,
                             sizeof janas_server_monitor_html - 1, 1);
            static const char no[] =
                "{\"error\": \"no model is loaded: start one in My "
                "models\"}";
            return reply(conn, 503, "application/json", no, sizeof no - 1, 1);
        }
        enum MHD_Result ret = MHD_queue_response(conn, status, resp);
        MHD_destroy_response(resp);
        return ret;
    }
    struct janas_buf o = {0};
    if (post && !strcmp(url, "/brebus/server/start")) {
        int rc = brebus_server_start(b, r->body.p, r->body.n, &o);
        return json(conn, rc ? 400 : 200, &o);
    }
    if (post && !strcmp(url, "/brebus/server/stop")) {
        brebus_server_stop(b, r->body.p, r->body.n, &o);
        return json(conn, 200, &o);
    }
    if (get && !strcmp(url, "/brebus/chats/search")) {
        /* the filters of the page's search, all optional */
        const char *since = MHD_lookup_connection_value(
                       conn, MHD_GET_ARGUMENT_KIND, "since"),
                   *arch = MHD_lookup_connection_value(
                       conn, MHD_GET_ARGUMENT_KIND, "archived");
        struct brebus_find f = {.in = MHD_lookup_connection_value(
                                    conn, MHD_GET_ARGUMENT_KIND, "in"),
                                .where = MHD_lookup_connection_value(
                                    conn, MHD_GET_ARGUMENT_KIND, "where"),
                                .model = MHD_lookup_connection_value(
                                    conn, MHD_GET_ARGUMENT_KIND, "model"),
                                .since = since ? atof(since) : 0,
                                .archived = !arch || strcmp(arch, "0")};
        brebus_chats_find(
            b, MHD_lookup_connection_value(conn, MHD_GET_ARGUMENT_KIND, "q"),
            &f, &o);
        return json(conn, 200, &o);
    }
    /* before /brebus/chats/<id>, which would take "move" for an id */
    if (post && !strcmp(url, "/brebus/chats/move")) {
        char why[300];
        int rc = brebus_chat_move_to(b, r->body.p, r->body.n, why, sizeof why);
        if (rc) {
            janas_buf_puts(&o, "{\"error\": ");
            janas_json_write_str(&o, why, strlen(why));
            janas_buf_puts(&o, "}");
        } else
            janas_buf_puts(&o, "{\"ok\": true}");
        return json(conn, rc ? 400 : 200, &o);
    }
    if (!strncmp(url, "/brebus/chats/", 14)) {
        const char *id = url + 14;
        /* ?ws=: a chat of another project (or of the free chats), from
           the side bar's menu, without opening it */
        const char *in =
            MHD_lookup_connection_value(conn, MHD_GET_ARGUMENT_KIND, "ws");
        char real[4096];
        int rc = -1;
        if (in && brebus_ws_known(b, in, real, sizeof real) != 0)
            rc = -1;
        else if (in && get)
            rc = brebus_chat_get_in(real, id, &o);
        else if (in && post)
            rc = brebus_chat_put_in(real, id, r->body.p, r->body.n);
        else if (in && !strcmp(method, "DELETE"))
            rc = brebus_chat_delete_in(real, id);
        else if (get)
            rc = brebus_chat_get(b, id, &o);
        else if (post)
            rc = brebus_chat_put(b, id, r->body.p, r->body.n);
        else if (!strcmp(method, "DELETE"))
            rc = brebus_chat_delete(b, id);
        if (rc == 0) {
            if (!get)
                janas_buf_puts(&o, "{\"ok\": true}");
            return json(conn, 200, &o);
        }
        janas_buf_free(&o);
        static const char no[] =
            "{\"error\": \"no such conversation, or not a JSON object\"}";
        return reply(conn, get ? 404 : 400, "application/json", no,
                     sizeof no - 1, 1);
    }
    if (post && !strcmp(url, "/brebus/upload")) {
        if (r->err.n) { /* its file could not be opened or written */
            janas_buf_put(&o, r->err.p, r->err.n);
            return json(conn, 400, &o);
        }
        if (r->fd < 0) { /* an empty file */
            const char *nm = MHD_lookup_connection_value(
                conn, MHD_GET_ARGUMENT_KIND, "name");
            int rc = brebus_upload(b, nm, "", 0, &o);
            return json(conn, rc ? 400 : 200, &o);
        }
        int ok = close(r->fd) == 0;
        r->fd = -1;
        int rc = brebus_upload_done(b, r->path, ok, &o);
        return json(conn, rc ? 400 : 200, &o);
    }
    if (get && !strcmp(url, "/brebus/dirs")) {
        const char *p =
            MHD_lookup_connection_value(conn, MHD_GET_ARGUMENT_KIND, "path");
        const char *f =
            MHD_lookup_connection_value(conn, MHD_GET_ARGUMENT_KIND, "files");
        brebus_dirs(b, p, f && *f == '1', &o);
        return json(conn, 200, &o);
    }
    if (post && !strcmp(url, "/brebus/attach")) {
        int rc = brebus_attach(b, r->body.p, r->body.n, &o);
        return json(conn, rc ? 400 : 200, &o);
    }
    if (get && !strcmp(url, "/brebus/file")) {
        const char *path =
            MHD_lookup_connection_value(conn, MHD_GET_ARGUMENT_KIND, "path");
        const char *mime = NULL;
        if (brebus_file(b, path, &o, &mime) == 0) {
            enum MHD_Result ret = reply(conn, 200, mime, o.p, o.n, 0);
            janas_buf_free(&o);
            return ret;
        }
        janas_buf_free(&o);
        static const char no[] =
            "{\"error\": \"not a file of the workspace or of its folders\"}";
        return reply(conn, 404, "application/json", no, sizeof no - 1, 1);
    }
    if (post && !strcmp(url, "/brebus/pick")) {
        /* {"file": true|false, "title"} - the window's dialog */
        char err[160], path[4096];
        struct janas_json_doc *d =
            r->body.n ? janas_json_parse(r->body.p, r->body.n, err, sizeof err)
                      : NULL;
        const struct janas_json *v = d ? janas_json_root(d) : NULL;
        const struct janas_json *f = v ? janas_json_get(v, "file") : NULL;
        const char *t = v ? janas_json_str(janas_json_get(v, "title")) : NULL;
        int rc = brebus_pick(f && f->type == JANAS_JSON_TRUE, t ? t : "Brebus",
                             path, sizeof path);
        janas_json_free(d);
        if (rc != 0) {
            static const char no[] = "{\"error\": \"no window\"}";
            return reply(conn, 501, "application/json", no, sizeof no - 1, 1);
        }
        janas_buf_puts(&o, "{\"path\": ");
        janas_json_write_str(&o, path, strlen(path));
        janas_buf_puts(&o, "}");
        return json(conn, 200, &o);
    }
    if (post && !strcmp(url, "/brebus/zoom")) {
        /* {"zoom": 1.1} - the window's page drawn larger or smaller */
        char err[160];
        struct janas_json_doc *d =
            r->body.n ? janas_json_parse(r->body.p, r->body.n, err, sizeof err)
                      : NULL;
        double z =
            d ? janas_json_num(janas_json_get(janas_json_root(d), "zoom"), 0)
              : 0;
        janas_json_free(d);
        if (brebus_window_zoom(z) != 0) {
            static const char no[] =
                "{\"error\": \"no window, or no such zoom\"}";
            return reply(conn, 501, "application/json", no, sizeof no - 1, 1);
        }
        return reply(conn, 200, "application/json", "{}", 2, 1);
    }
    if (get && !strcmp(url, "/brebus/hf/check")) {
        int rc = brebus_hf_check(
            b, MHD_lookup_connection_value(conn, MHD_GET_ARGUMENT_KIND, "repo"),
            MHD_lookup_connection_value(conn, MHD_GET_ARGUMENT_KIND, "file"),
            &o);
        return json(conn, rc ? 400 : 200, &o);
    }
    if (get && (!strcmp(url, "/brebus/hf/search") ||
                !strcmp(url, "/brebus/hf/files"))) {
        const char *q = MHD_lookup_connection_value(
            conn, MHD_GET_ARGUMENT_KIND, url[11] == 's' ? "q" : "repo");
        int rc =
            url[11] == 's'
                ? brebus_hf_search(b, q,
                                   MHD_lookup_connection_value(
                                       conn, MHD_GET_ARGUMENT_KIND, "sort"),
                                   &o)
                : brebus_hf_files(b, q, &o);
        return json(conn, rc ? 400 : 200, &o);
    }
    if (post && (!strcmp(url, "/brebus/models-dir") ||
                 !strcmp(url, "/brebus/autostart"))) {
        char err[160];
        /* a user's own Brebus: the models' folder is the front's, its
           administrator's to choose (review of 15 Dec 2026, M2: a user
           pointed it at any folder the service could read) */
        if (b->child) {
            static const char no[] =
                "{\"error\": \"an administrator's to choose\"}";
            return reply(conn, 403, "application/json", no, sizeof no - 1, 1);
        }
        struct janas_json_doc *d =
            r->body.n ? janas_json_parse(r->body.p, r->body.n, err, sizeof err)
                      : NULL;
        const struct janas_json *v = d ? janas_json_root(d) : NULL;
        int rc;
        if (url[8] == 'm')
            rc = brebus_models_dir_set(
                b, v ? janas_json_str(janas_json_get(v, "path")) : NULL, 1);
        else {
            const struct janas_json *on = v ? janas_json_get(v, "on") : NULL;
            rc = brebus_autostart(on && on->type == JANAS_JSON_TRUE);
        }
        janas_json_free(d);
        janas_buf_printf(&o, "{\"ok\": %s, \"autostart\": %s}",
                         rc ? "false" : "true",
                         brebus_autostart_on() ? "true" : "false");
        return json(conn, rc ? 400 : 200, &o);
    }
    if (post && !strcmp(url, "/brebus/cache-dir")) {
        /* {"path": "..."}: the cache's folder; "" for the default */
        char err[160];
        struct janas_json_doc *d =
            r->body.n ? janas_json_parse(r->body.p, r->body.n, err, sizeof err)
                      : NULL;
        const struct janas_json *v = d ? janas_json_root(d) : NULL;
        const char *p = v ? janas_json_str(janas_json_get(v, "path")) : NULL;
        int rc = d && p ? brebus_cache_dir_set(b, p, 1) : -1;
        janas_json_free(d);
        janas_buf_printf(&o, "{\"ok\": %s", rc ? "false" : "true");
        brebus_cache_dir_json(b, &o);
        janas_buf_puts(&o, "}");
        return json(conn, rc ? 400 : 200, &o);
    }
    if (get && !strcmp(url, "/brebus/update")) {
        brebus_update_status(b, &o);
        return json(conn, 200, &o);
    }
    if (post && !strcmp(url, "/brebus/update")) {
        int rc = brebus_update_action(b, r->body.p, r->body.n, &o);
        return json(conn, rc ? 400 : 200, &o);
    }
    if (get && !strcmp(url, "/brebus/python")) {
        brebus_python_status(&o);
        return json(conn, 200, &o);
    }
    if (post && (!strcmp(url, "/brebus/python/install") ||
                 !strcmp(url, "/brebus/python/remove"))) {
        int install = url[15] == 'i', rc;
        if (install)
            rc = brebus_python_install();
        else {
            /* the session running on it ended first */
            pthread_mutex_lock(&b->tools_mu);
            brebus_python_stop();
            pthread_mutex_unlock(&b->tools_mu);
            rc = brebus_python_remove();
        }
        brebus_python_status(&o);
        return json(conn, rc ? 400 : 200, &o);
    }
    if (post && !strcmp(url, "/brebus/oauth/begin")) {
        int rc = brebus_oauth_begin(b, r->body.p, r->body.n, &o);
        return json(conn, rc ? 400 : 200, &o);
    }
    if (post && !strcmp(url, "/brebus/oauth/forget")) {
        int rc = brebus_oauth_forget(b, r->body.p, r->body.n, &o);
        return json(conn, rc ? 400 : 200, &o);
    }
    if (get && !strcmp(url, "/brebus/oauth/callback")) {
        /* the browser sent back by the authorization server */
        brebus_oauth_callback(
            b,
            MHD_lookup_connection_value(conn, MHD_GET_ARGUMENT_KIND, "state"),
            MHD_lookup_connection_value(conn, MHD_GET_ARGUMENT_KIND, "code"),
            MHD_lookup_connection_value(conn, MHD_GET_ARGUMENT_KIND, "error"),
            &o);
        enum MHD_Result ret = reply(conn, 200, "text/html; charset=utf-8",
                                    o.p ? o.p : "", o.n, 0);
        janas_buf_free(&o);
        return ret;
    }
    if (get && !strcmp(url, "/brebus/connectors/catalog")) {
        brebus_connectors_catalog(b, &o);
        return json(conn, 200, &o);
    }
    if (post && !strcmp(url, "/brebus/connectors/add")) {
        int rc = brebus_connector_add_remote(b, r->body.p, r->body.n, &o);
        return json(conn, rc ? 400 : 200, &o);
    }
    if (post && !strcmp(url, "/brebus/connectors/drop")) {
        int rc = brebus_connector_drop(b, r->body.p, r->body.n, &o);
        return json(conn, rc ? 400 : 200, &o);
    }
    if (get && !strcmp(url, "/brebus/connectors")) {
        brebus_connectors_get(b, &o);
        return json(conn, 200, &o);
    }
    if (post && !strcmp(url, "/brebus/connectors/inspect")) {
        int rc = brebus_connector_inspect(b, r->body.p, r->body.n, &o);
        return json(conn, rc ? 400 : 200, &o);
    }
    if (post && !strcmp(url, "/brebus/connectors/install")) {
        int rc = brebus_connector_install(b, r->body.p, r->body.n, &o);
        return json(conn, rc ? 400 : 200, &o);
    }
    if (post && !strcmp(url, "/brebus/connectors/remove")) {
        int rc = brebus_connector_remove(b, r->body.p, r->body.n, &o);
        return json(conn, rc ? 400 : 200, &o);
    }
    if (get && !strcmp(url, "/brebus/ext/catalog")) {
        const char *k =
            MHD_lookup_connection_value(conn, MHD_GET_ARGUMENT_KIND, "kind");
        int rc = brebus_ext_catalog(b, k, &o);
        if (rc)
            janas_buf_puts(&o, "{\"error\": \"no list\"}");
        return json(conn, rc ? 404 : 200, &o);
    }
    if (get && !strcmp(url, "/brebus/ext/registry")) {
        const char *q =
            MHD_lookup_connection_value(conn, MHD_GET_ARGUMENT_KIND, "q");
        const char *c =
            MHD_lookup_connection_value(conn, MHD_GET_ARGUMENT_KIND, "cursor");
        int rc = brebus_ext_registry(b, q, c, &o);
        return json(conn, rc ? 502 : 200, &o);
    }
    if (post && !strcmp(url, "/brebus/mcp/get")) {
        int rc = brebus_mcp_entry_get(b, r->body.p, r->body.n, &o);
        return json(conn, rc ? 404 : 200, &o);
    }
    if (post && !strcmp(url, "/brebus/mcp/set")) {
        int rc = brebus_mcp_entry_set(b, r->body.p, r->body.n, &o);
        return json(conn, rc ? 400 : 200, &o);
    }
    if (post && !strcmp(url, "/brebus/mcp/remove")) {
        int rc = brebus_mcp_entry_remove(b, r->body.p, r->body.n, &o);
        return json(conn, rc ? 400 : 200, &o);
    }
    if (post && !strcmp(url, "/brebus/skills/scan")) {
        int rc = brebus_skills_scan(b, r->body.p, r->body.n, &o);
        return json(conn, rc ? 400 : 200, &o);
    }
    if (post && !strcmp(url, "/brebus/skills/fetch")) {
        int rc = brebus_skills_fetch(b, r->body.p, r->body.n, &o);
        return json(conn, rc ? 400 : 200, &o);
    }
    if (get && !strcmp(url, "/brebus/skills")) {
        brebus_skills_get(b, &o);
        return json(conn, 200, &o);
    }
    if (post && !strcmp(url, "/brebus/skills/add")) {
        int rc = brebus_skills_add(b, r->body.p, r->body.n, &o);
        return json(conn, rc ? 400 : 200, &o);
    }
    if (post && !strcmp(url, "/brebus/skills/remove")) {
        int rc = brebus_skills_remove(b, r->body.p, r->body.n, &o);
        return json(conn, rc ? 400 : 200, &o);
    }
    if (get && !strcmp(url, "/brebus/server/choices")) {
        brebus_server_choices(b, &o);
        return json(conn, 200, &o);
    }
    if (get && !strcmp(url, "/brebus/services")) {
        brebus_services_get(b, &o);
        return json(conn, 200, &o);
    }
    if (get && !strcmp(url, "/brebus/tools")) {
        brebus_tools_list(b, &o);
        return json(conn, 200, &o);
    }
    if (post && !strcmp(url, "/brebus/tools/restart")) {
        brebus_tools_start(b); /* the settings changed: the embedding */
        brebus_tools_list(b, &o);
        return json(conn, 200, &o);
    }
    if (post && !strcmp(url, "/brebus/tools/call")) {
        int rc = brebus_tools_call(b, r->body.p, r->body.n, &o);
        return json(conn, rc ? 400 : 200, &o);
    }
    if (!strcmp(url, "/brebus/folders") && (get || post)) {
        if (get) {
            brebus_folders_get(b, &o);
            return json(conn, 200, &o);
        }
        int rc = brebus_folders_set(b, r->body.p, r->body.n, &o);
        return json(conn, rc ? 400 : 200, &o);
    }
    if (get && !strcmp(url, "/brebus/workspace")) {
        brebus_ws_status(b, &o);
        return json(conn, 200, &o);
    }
    if (get && !strcmp(url, "/brebus/projects")) {
        brebus_projects(b, &o);
        return json(conn, 200, &o);
    }
    if (post && !strcmp(url, "/brebus/workspace/forget")) {
        char why[600];
        if (brebus_ws_forget(b, r->body.p, r->body.n, why, sizeof why)) {
            janas_buf_puts(&o, "{\"error\": ");
            janas_json_write_str(&o, why, strlen(why));
            janas_buf_puts(&o, "}");
            return json(conn, 400, &o);
        }
        brebus_ws_status(b, &o);
        return json(conn, 200, &o);
    }
    if (post && !strcmp(url, "/brebus/workspace/free")) {
        char why[600];
        int rc = brebus_ws_free(b, why, sizeof why);
        if (rc) {
            janas_buf_puts(&o, "{\"error\": ");
            janas_json_write_str(&o, why, strlen(why));
            janas_buf_puts(&o, "}");
            return json(conn, 400, &o);
        }
        brebus_ws_status(b, &o);
        return json(conn, 200, &o);
    }
    if (post && (!strcmp(url, "/brebus/workspace/open") ||
                 !strcmp(url, "/brebus/workspace/new"))) {
        char why[600], err[160];
        int rc;
        if (url[18] == 'n')
            rc = brebus_ws_new(b, why, sizeof why);
        else {
            struct janas_json_doc *d =
                r->body.n
                    ? janas_json_parse(r->body.p, r->body.n, err, sizeof err)
                    : NULL;
            const struct janas_json *v = d ? janas_json_root(d) : NULL;
            const char *path =
                v ? janas_json_str(janas_json_get(v, "path")) : NULL;
            const struct janas_json *c = v ? janas_json_get(v, "create") : NULL;
            rc = brebus_ws_open(b, path, c && c->type == JANAS_JSON_TRUE, why,
                                sizeof why);
            janas_json_free(d);
        }
        if (rc != 0) {
            janas_buf_puts(&o, "{\"error\": ");
            janas_json_write_str(&o, why, strlen(why));
            janas_buf_puts(&o, "}");
            return json(conn, 400, &o);
        }
        brebus_ws_status(b, &o);
        return json(conn, 200, &o);
    }
    if (post && !strcmp(url, "/brebus/open")) {
        char err[160];
        struct janas_json_doc *d =
            r->body.n ? janas_json_parse(r->body.p, r->body.n, err, sizeof err)
                      : NULL;
        const char *path =
            d ? janas_json_str(janas_json_get(janas_json_root(d), "path"))
              : NULL;
        int rc = brebus_open_path(b, path);
        janas_json_free(d);
        janas_buf_puts(&o, rc ? "{\"error\": \"not a file of the workspace\"}"
                              : "{\"ok\": true}");
        return json(conn, rc ? 400 : 200, &o);
    }
    if (post && !strcmp(url, "/brebus/artifact-store/rewind")) {
        int rc = brebus_artifact_store_rewind(b, r->body.p, r->body.n, &o);
        return json(conn, rc ? 400 : 200, &o);
    }
    if (post && !strcmp(url, "/brebus/artifact-store/copy")) {
        int rc = brebus_artifact_store_copy(b, r->body.p, r->body.n, &o);
        return json(conn, rc ? 400 : 200, &o);
    }
    if (post && !strcmp(url, "/brebus/artifact-store")) {
        int rc = brebus_artifact_store(b, r->body.p, r->body.n, &o);
        return json(conn, rc ? 400 : 200, &o);
    }
    if (post && !strcmp(url, "/brebus/artifacts/rename")) {
        int rc = brebus_artifact_rename(b, r->body.p, r->body.n, &o);
        return json(conn, rc ? 400 : 200, &o);
    }
    if (post && !strcmp(url, "/brebus/artifacts")) {
        int rc = brebus_artifact_save(b, r->body.p, r->body.n, &o);
        return json(conn, rc ? 400 : 200, &o);
    }
    if (post && !strcmp(url, "/brebus/export")) {
        int rc = brebus_export(b, r->body.p, r->body.n, &o);
        return json(conn, rc ? 400 : 200, &o);
    }
    if (get && !strcmp(url, "/brebus/chats")) {
        brebus_chats_list(b, &o);
        return json(conn, 200, &o);
    }
    if (!strcmp(url, "/brebus/settings") && (get || post)) {
        if (get) {
            brebus_settings_get(b, &o);
            return json(conn, 200, &o);
        }
        if (brebus_settings_put(b, r->body.p, r->body.n) == 0) {
            janas_buf_puts(&o, "{\"ok\": true}");
            return json(conn, 200, &o);
        }
        static const char no[] = "{\"error\": \"not a JSON object\"}";
        return reply(conn, 400, "application/json", no, sizeof no - 1, 1);
    }
    if (get && !strncmp(url, "/brebus/tile/", 13)) {
        char why[200], path[160];
        /* its key first (brebus.h tile_key): this Brebus's, or a user's
           Brebus's that this front started */
        const char *k = url + 13, *rest = strchr(k, '/');
        char key[33] = "";
        if (rest && rest - k == 32) {
            memcpy(key, k, 32);
            key[32] = 0;
        }
        uint8_t d = 0;
        for (int i = 0; i < 32; i++)
            d |= (uint8_t)(key[i] ^ b->tile_key[i]);
        int ok = key[0] && (!d || (b->serve && brebus_child_tile_ok(key)));
        if (!ok || strlen(rest) >= sizeof path - 14) {
            static const char no[] = "not this Brebus's tiles";
            return reply(conn, 403, "text/plain; charset=utf-8", no,
                         sizeof no - 1, 1);
        }
        snprintf(path, sizeof path, "/brebus/tile%s", rest);
        if (brebus_tile(b, path, &o, why, sizeof why) != 0) {
            janas_buf_free(&o);
            return reply(conn, 404, "text/plain; charset=utf-8", why,
                         strlen(why), 0);
        }
        struct MHD_Response *rs =
            MHD_create_response_from_buffer_copy(o.n, o.p);
        janas_buf_free(&o);
        if (!rs)
            return MHD_NO;
        MHD_add_response_header(rs, "Content-Type", "image/png");
        MHD_add_response_header(rs, "X-Content-Type-Options", "nosniff");
        MHD_add_response_header(rs, "Cache-Control", "max-age=86400");
        /* public pictures: the view (of no origin) may read them back, to
           save its map */
        MHD_add_response_header(rs, "Access-Control-Allow-Origin", "*");
        enum MHD_Result ret = MHD_queue_response(conn, 200, rs);
        MHD_destroy_response(rs);
        return ret;
    }
    if (get && !strcmp(url, "/brebus/view")) {
        /* a view of MCP Apps: its own policy, a sandbox of its own, this
           page its only parent */
        struct janas_buf h = {0}, c = {0};
        char why[400], tiles[400] = "";
        /* this Brebus's own tiles of OpenStreetMap, by the name the page
           asked it by (a user's Brebus: its front's) */
        const char *host =
            MHD_lookup_connection_value(conn, MHD_HEADER_KIND, "Host");
        const char *fh =
            b->child ? MHD_lookup_connection_value(conn, MHD_HEADER_KIND,
                                                   "X-Forwarded-Host")
                     : NULL;
        if (fh && *fh && strlen(fh) < 256 && !strpbrk(fh, " /\\;,\"'<>"))
            host = fh;
        if (host && strlen(host) < 256 && !strpbrk(host, " /\\;,\"'<>"))
            snprintf(tiles, sizeof tiles, "%s://%s/brebus/tile/%s/",
                     b->tls || (b->child && b->front_tls) ? "https" : "http",
                     host, b->tile_key);
        if (brebus_view(
                b,
                MHD_lookup_connection_value(conn, MHD_GET_ARGUMENT_KIND,
                                            "server"),
                MHD_lookup_connection_value(conn, MHD_GET_ARGUMENT_KIND, "uri"),
                tiles, &h, &c, why, sizeof why) != 0) {
            janas_buf_free(&h);
            janas_buf_free(&c);
            return reply(conn, 404, "text/plain; charset=utf-8", why,
                         strlen(why), 0);
        }
        janas_buf_put(&c, "", 1);
        struct MHD_Response *rs =
            MHD_create_response_from_buffer_copy(h.n, h.p ? h.p : "");
        janas_buf_free(&h);
        if (!rs) {
            janas_buf_free(&c);
            return MHD_NO;
        }
        MHD_add_response_header(rs, "Content-Type", "text/html; charset=utf-8");
        MHD_add_response_header(rs, "X-Content-Type-Options", "nosniff");
        MHD_add_response_header(rs, "Cache-Control", "no-store");
        MHD_add_response_header(rs, "Referrer-Policy", "no-referrer");
        MHD_add_response_header(rs, "Content-Security-Policy", c.p);
        janas_buf_free(&c);
        enum MHD_Result ret = MHD_queue_response(conn, 200, rs);
        MHD_destroy_response(rs);
        return ret;
    }
    if (get && !strcmp(url, "/brebus/models/card")) {
        int st = brebus_model_card(
            b, MHD_lookup_connection_value(conn, MHD_GET_ARGUMENT_KIND, "name"),
            &o);
        return json(conn, st, &o);
    }
    if (get && !strcmp(url, "/brebus/models/template")) {
        int st = brebus_model_template(
            b, MHD_lookup_connection_value(conn, MHD_GET_ARGUMENT_KIND, "name"),
            &o);
        return json(conn, st, &o);
    }
    if (post && !strcmp(url, "/brebus/models/remove")) {
        char err[160], why[300] = "";
        struct janas_json_doc *d =
            r->body.n ? janas_json_parse(r->body.p, r->body.n, err, sizeof err)
                      : NULL;
        const char *name =
            d ? janas_json_str(janas_json_get(janas_json_root(d), "name"))
              : NULL;
        int rc = brebus_model_remove(b, name, why, sizeof why);
        janas_json_free(d);
        if (rc) {
            janas_buf_puts(&o, "{\"error\": ");
            janas_json_write_str(&o, why, strlen(why));
            janas_buf_puts(&o, "}");
        } else
            janas_buf_puts(&o, "{\"ok\": true}");
        return json(conn, rc ? 400 : 200, &o);
    }
    if (post && !strcmp(url, "/brebus/get/start")) {
        int rc = brebus_get_start(b, r->body.p, r->body.n, &o);
        return json(conn, rc ? 400 : 200, &o);
    }
    if (post && !strcmp(url, "/brebus/get/stop")) {
        char err[160];
        struct janas_json_doc *d =
            r->body.n ? janas_json_parse(r->body.p, r->body.n, err, sizeof err)
                      : NULL;
        brebus_get_stop(
            b, d ? janas_json_str(janas_json_get(janas_json_root(d), "model"))
                 : NULL);
        janas_json_free(d);
        brebus_get_status(b, &o);
        return json(conn, 200, &o);
    }
    if (post && !strcmp(url, "/brebus/get/clean")) {
        char err[160];
        struct janas_json_doc *d =
            r->body.n ? janas_json_parse(r->body.p, r->body.n, err, sizeof err)
                      : NULL;
        int rc = brebus_get_clean(
            b,
            d ? janas_json_str(janas_json_get(janas_json_root(d), "model"))
              : NULL,
            &o);
        janas_json_free(d);
        return json(conn, rc ? 400 : 200, &o);
    }
    if (get && !strcmp(url, "/brebus/get")) {
        brebus_get_status(b, &o);
        return json(conn, 200, &o);
    }
    if (get && !strcmp(url, "/brebus/server")) {
        brebus_server_status_for(
            b, &o,
            b->serve && MHD_lookup_connection_value(conn, MHD_HEADER_KIND,
                                                    "X-Brebus-Child") != NULL);
        return json(conn, 200, &o);
    }
    if (get && !strncmp(url, "/brebus/", 8)) {
        if (brebus_api(b, url + 8, &o) == 0)
            return json(conn, 200, &o);
        janas_buf_free(&o);
        static const char no[] = "{\"error\": \"no such question\"}";
        return reply(conn, 404, "application/json", no, sizeof no - 1, 1);
    }
    static const char no[] = "not here";
    return reply(conn, 404, "text/plain", no, sizeof no - 1, 1);
}

int brebus_http_start(struct brebus *b, char *why, size_t wn)
{
    /* where: 127.0.0.1, or the address --listen gave (IPv4 or IPv6) */
    struct sockaddr_in a = {.sin_family = AF_INET,
                            .sin_port = htons(b->port),
                            .sin_addr.s_addr = htonl(INADDR_LOOPBACK)};
    struct sockaddr_in6 a6 = {.sin6_family = AF_INET6,
                              .sin6_port = htons(b->port)};
    struct sockaddr *sa = (struct sockaddr *)&a;
    int v6 = 0;
    if (b->listen[0] && inet_pton(AF_INET, b->listen, &a.sin_addr) != 1) {
        if (inet_pton(AF_INET6, b->listen, &a6.sin6_addr) != 1) {
            snprintf(why, wn, "%s is not an IP address to listen on",
                     b->listen);
            return -1;
        }
        sa = (struct sockaddr *)&a6;
        v6 = 1;
    }
    char where[96];
    snprintf(where, sizeof where, v6 ? "[%s]:%u" : "%s:%u",
             b->listen[0] ? b->listen : "127.0.0.1", b->port);
    unsigned flags = MHD_USE_INTERNAL_POLLING_THREAD |
                     MHD_USE_THREAD_PER_CONNECTION | MHD_USE_ERROR_LOG |
                     (v6 ? MHD_USE_IPv6 : 0);
    /* served beyond this computer: no one address takes every connection
       (its users' Brebus, at 127.0.0.1, are not counted so) */
    unsigned per_ip = b->serve && b->need_2fa ? 16u : 0u;
    if (b->tls) /* no socket of its own: mhd_tls.c hands it connections */
        b->mhd = MHD_start_daemon(
            flags | MHD_USE_NO_LISTEN_SOCKET | MHD_USE_ITC, 0, NULL, NULL,
            handler, b, MHD_OPTION_NOTIFY_COMPLETED, completed, NULL,
            MHD_OPTION_CONNECTION_LIMIT, 64u, MHD_OPTION_CONNECTION_TIMEOUT,
            600u, MHD_OPTION_PER_IP_CONNECTION_LIMIT, per_ip, MHD_OPTION_END);
    else
        b->mhd = MHD_start_daemon(
            flags, b->port, NULL, NULL, handler, b, MHD_OPTION_SOCK_ADDR, sa,
            MHD_OPTION_NOTIFY_COMPLETED, completed, NULL,
            MHD_OPTION_CONNECTION_LIMIT, 64u, MHD_OPTION_CONNECTION_TIMEOUT,
            600u, MHD_OPTION_PER_IP_CONNECTION_LIMIT, per_ip, MHD_OPTION_END);
    if (!b->mhd) {
        snprintf(why, wn, "%s is taken, or cannot be listened on", where);
        return -1;
    }
    if (b->tls && janas_mhd_tls_start(b->mhd, sa, where, why, wn) != 0) {
        MHD_stop_daemon(b->mhd);
        b->mhd = NULL;
        return -1;
    }
    hsts = b->tls;
    return 0;
}

void brebus_http_stop(struct brebus *b)
{
    if (b->tls)
        janas_mhd_tls_stop();
    if (b->mhd)
        MHD_stop_daemon(b->mhd);
    b->mhd = NULL;
}
