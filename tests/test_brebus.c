/* SPDX-License-Identifier: GPL-3.0-or-later
   Copyright (C) 2026 Maurizio Cammalleri */
/*
 * test_brebus.c - Brebus (src/brebus/) as the page uses it, without a
 * model: brebus, the one beside this program, started on a free port with
 * an empty models' folder and a data folder of its own; its page, the
 * machine, the models (none) and the catalog; another site's page refused;
 * a model that is not there refused, to load or to download;
 * conversations saved, listed, read and deleted, and the settings, with
 * bad ids and what is not a JSON object refused; exports, never over a
 * file; the logo; /v1 answered 503 while no model is loaded; and brebus
 * ending on SIGTERM. Linux only: its folders, links and signals are
 * POSIX's (Brebus on Windows is tried by hand).
 */
#ifndef __linux__
#include <stdio.h>
int main(void)
{
    printf("test_brebus: skipped, written for Linux\n");
    return 0;
}
#else
#include <arpa/inet.h>
#include <errno.h>
#include <ftw.h>
#include <sys/stat.h>
#include <netinet/in.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/wait.h>
#include <unistd.h>

#include "common/catalog.h"
#include "common/mcp_http.h"
#include "common/proc.h"
#include "common/sysinfo.h"

static int failures;

#define CHECK(c, ...)                                                          \
    do {                                                                       \
        if (!(c)) {                                                            \
            printf(__VA_ARGS__);                                               \
            printf("\n");                                                      \
            failures++;                                                        \
        }                                                                      \
    } while (0)

static int port;

static int rm_one(const char *p, const struct stat *st, int kind, struct FTW *f)
{
    (void)st, (void)kind, (void)f;
    return remove(p) != 0 && errno != ENOENT ? -1 : 0;
}

static int free_port(void)
{
    int fd = socket(AF_INET, SOCK_STREAM, 0);
    struct sockaddr_in a = {.sin_family = AF_INET,
                            .sin_addr.s_addr = htonl(INADDR_LOOPBACK)};
    socklen_t al = sizeof a;
    int p = -1;
    if (fd >= 0 && bind(fd, (struct sockaddr *)&a, sizeof a) == 0 &&
        getsockname(fd, (struct sockaddr *)&a, &al) == 0)
        p = ntohs(a.sin_port);
    if (fd >= 0)
        close(fd);
    return p;
}

/* the page's key (data/janas/brebus/desk.key), carried by every question
   but those that try without it; or a cookie that carries it instead */
static char key[65];
static int no_key;
static const char *cookie_hdr;

/* status of method path, its body in out; -1 when nothing answered */
static int ask(const char *method, const char *path, const char *body,
               const char *origin, struct janas_buf *out)
{
    char url[256], err[160], hdr[300], kh[100];
    snprintf(url, sizeof url, "http://127.0.0.1:%d%s", port, path);
    struct janas_url u;
    if (janas_url_parse(url, &u, err, sizeof err) != 0)
        return -1;
    const char *h[4] = {"Content-Type: application/json"};
    size_t nh = 1;
    snprintf(hdr, sizeof hdr, "Origin: %s", origin ? origin : "");
    if (origin)
        h[nh++] = hdr;
    snprintf(kh, sizeof kh, "X-Brebus-Key: %s", key);
    if (!no_key && key[0])
        h[nh++] = kh;
    if (cookie_hdr)
        h[nh++] = cookie_hdr;
    struct janas_http c;
    if (janas_http_request(&c, &u, method, h, nh, body, body ? strlen(body) : 0,
                           10000, NULL, err, sizeof err) != 0)
        return -1;
    out->n = 0;
    while (janas_http_body(&c, out, 10000) == 1)
        ;
    janas_buf_put(out, "", 1);
    int st = c.head.status;
    janas_http_close(&c);
    return st;
}

int main(void)
{
    char exe[4096], dir[4096];
    if (janas_exe_path(exe, sizeof exe) <= 0) {
        printf("test_brebus: where am I?\n");
        return 1;
    }
    /* test_brebus-asan beside brebus-asan */
    char *slash = strrchr(exe, '/'), *dash = strchr(slash, '-');
    char suffix[16] = "";
    if (dash)
        snprintf(suffix, sizeof suffix, "%s", dash);
    *slash = 0;
    char brebus[4200];
    snprintf(brebus, sizeof brebus, "%s/brebus%s", exe, suffix);
    if (access(brebus, X_OK) != 0) {
        printf("test_brebus: %s is not there\n", brebus);
        return 1;
    }
    const char *home = getenv("HOME");
    snprintf(dir, sizeof dir, "%s/tmp/janas-test-brebus-%d", home ? home : ".",
             (int)getpid());
    char models[4200], data[4200], env_m[4300], env_d[4300], port_s[8];
    snprintf(models, sizeof models, "%s/models", dir);
    snprintf(data, sizeof data, "%s/data", dir);
    janas_mkdirs(models);
    janas_mkdirs(data);
    snprintf(env_m, sizeof env_m, "JANAS_MODELS=%s", models);
    snprintf(env_d, sizeof env_d, "XDG_DATA_HOME=%s", data);
    /* under ThreadSanitizer: the races libmicrohttpd has of its own (its
       daemon stopped while its thread polls, as with janas-server) are not
       Brebus's; any other one still fails */
    char supp[4300], env_t[4400], env_h[4300], env_c[4300];
    /* languages of its own (lang.c): two of the same language, one
       written to harm the page */
    char langs[4200], env_l[4300], lf[4300];
    snprintf(langs, sizeof langs, "%s/lang", dir);
    janas_mkdirs(langs);
    snprintf(env_l, sizeof env_l, "BREBUS_LANG_DIR=%s", langs);
    static const char *const LF[][2] = {
        {"pt", "{\"name\": \"Português\", \"locale\": \"pt-PT\", "
               "\"texts\": {\"Settings\": \"Definições\"}}"},
        {"pt-BR", "{\"name\": \"Português (Brasil)\", \"locale\": "
                  "\"pt-BR\", \"texts\": {\"Settings\": "
                  "\"Configurações\"}}"},
        {"zz", "{\"name\": \"Zz\", \"locale\": \"zz\", \"texts\": {"
               "\"Settings\": \"Zettings\", "
               "\"New chat\": \"<img src=x onerror=alert(1)>\", "
               "\"Search\": \"S\\\" onmouseover=\\\"alert(1)\", "
               "\"<b>Hi</b> {v}\": \"<b onclick=alert(1)>Zi</b> {v}\", "
               "\"<b>Ho</b> {v}\": \"{v} <b>Zo</b>\", "
               "\"{n} chats found\": [\"{n} zat\", \"{n} zats {secret}\"], "
               "\"__proto__\": \"x\"}}"},
        {"evil", "{\"name\": \"Evil\", \"texts\": {}}"},
        {"yy", "{\"name\": \"<script>\", \"texts\": {}}"},
    };
    for (size_t i = 0; i < sizeof LF / sizeof *LF; i++) {
        snprintf(lf, sizeof lf, "%s/%s.json", langs, LF[i][0]);
        FILE *f = fopen(lf, "w");
        if (f) {
            fputs(LF[i][1], f);
            fclose(f);
        }
    }
    /* a home of its own: an export goes to its home, which has no
       Downloads folder, and not to the user's */
    snprintf(env_h, sizeof env_h, "HOME=%s", dir);
    snprintf(env_c, sizeof env_c, "XDG_CONFIG_HOME=%s/none", dir);
    /* an MCP server of the user's: the tests' fake one, beside brebus */
    {
        char cdir[4400], cfg[4500];
        snprintf(cdir, sizeof cdir, "%s/none/janas", dir);
        janas_mkdirs(cdir);
        snprintf(cfg, sizeof cfg, "%s/mcp.json", cdir);
        FILE *cf = fopen(cfg, "w");
        if (cf) {
            fprintf(cf,
                    "{\"mcpServers\": {\"fake\": {\"command\": "
                    "\"%s/mcp_fake_server%s\", \"args\": [\"legacy\"]}}}\n",
                    exe, suffix);
            fclose(cf);
        }
    }
    snprintf(supp, sizeof supp, "%s/tsan.supp", dir);
    FILE *sf = fopen(supp, "w");
    if (sf) {
        fputs("race:src/third_party/libmicrohttpd/\n", sf);
        fclose(sf);
    }
    snprintf(env_t, sizeof env_t, "TSAN_OPTIONS=suppressions=%s", supp);
    port = free_port();
    snprintf(port_s, sizeof port_s, "%d", port);
    const char *argv[] = {brebus, "--no-open", "--port", port_s, NULL};
    const char *env[] = {env_m, env_d, env_t, env_h, env_c, env_l, NULL};
    int quiet = janas_null_fd(1);
    struct janas_proc p;
    char err[256];
    if (port < 0 || janas_proc_start(&p, argv, env, NULL, -1, quiet, quiet, 0,
                                     err, sizeof err) != 0) {
        printf("test_brebus: brebus did not start: %s\n", err);
        return 1;
    }
    close(quiet);
    struct janas_buf o = {0};
    int st = -1;
    for (int i = 0; i < 100 && st < 0; i++) {
        st = ask("GET", "/brebus/lang.js", NULL, NULL, &o);
        if (st < 0)
            usleep(50000);
    }
    /* the page's key, which Brebus leaves for a second start's window */
    char kp[4400];
    snprintf(kp, sizeof kp, "%s/janas/brebus/desk.key", data);
    FILE *kf = fopen(kp, "r");
    struct stat ks;
    CHECK(kf && fgets(key, sizeof key, kf) && strlen(key) == 64 &&
              stat(kp, &ks) == 0 && (ks.st_mode & 077) == 0,
          "the page's key not left in %s, or readable by others", kp);
    if (kf)
        fclose(kf);
    /* without it: neither the page nor Brebus's own routes; the models'
       API and the libraries are anyone's on this computer */
    no_key = 1;
    st = ask("GET", "/", NULL, NULL, &o);
    CHECK(st == 403, "the page without its key: %d", st);
    st = ask("GET", "/brebus/models", NULL, NULL, &o);
    CHECK(st == 403, "a route without the page's key: %d", st);
    st = ask("POST", "/brebus/settings", "{}", NULL, &o);
    CHECK(st == 403, "the settings written without the page's key: %d", st);
    char wrong[100];
    snprintf(wrong, sizeof wrong, "Cookie: brebus_desk=%064d", 0);
    cookie_hdr = wrong;
    st = ask("GET", "/brebus/models", NULL, NULL, &o);
    CHECK(st == 403, "a wrong key let in: %d", st);
    char path_k[120], ck[100];
    snprintf(path_k, sizeof path_k, "/?window&key=%s", key);
    cookie_hdr = NULL;
    st = ask("GET", path_k, NULL, NULL, &o);
    CHECK(st == 200 && strstr(o.p, "<title>Brebus</title>"),
          "the page with its key: %d", st);
    snprintf(ck, sizeof ck, "Cookie: other=1; brebus_desk=%s", key);
    cookie_hdr = ck;
    st = ask("GET", "/brebus/models", NULL, NULL, &o);
    CHECK(st == 200, "the page's cookie refused: %d", st);
    cookie_hdr = NULL;
    no_key = 0;
    st = ask("GET", "/", NULL, NULL, &o);
    CHECK(st == 200 && strstr(o.p, "<title>Brebus</title>"), "the page: %d",
          st);
    st = ask("GET", "/brebus/machine", NULL, NULL, &o);
    CHECK(st == 200 && strstr(o.p, "\"memory_total\""), "machine: %d %s", st,
          o.p);
    st = ask("GET", "/brebus/models", NULL, NULL, &o);
    CHECK(st == 200 && strstr(o.p, "\"models\": []"), "models: %d %s", st, o.p);
    /* the map's tiles only with the key Brebus gives its views, in their
       path: without it anyone reaching Brebus used it as a proxy to
       OpenStreetMap and filled its cache (review of 15 Dec 2026, I10) */
    st = ask("GET", "/brebus/tile/xx/0/0/0.png", NULL, NULL, &o);
    CHECK(st == 403, "a tile without its key: %d", st);
    st = ask("GET",
             "/brebus/tile/0123456789abcdef0123456789abcdef/osm/0/0/0.png",
             NULL, NULL, &o);
    CHECK(st == 403, "a tile with a wrong key: %d", st);
    /* a GET another site's page made (a picture, a frame) refused: some
       start servers or fetch (/brebus/view starts its MCP server) */
    cookie_hdr = "Sec-Fetch-Site: cross-site";
    st = ask("GET", "/brebus/view?server=x&uri=ui://y", NULL, NULL, &o);
    CHECK(st == 403, "a view asked by another site: %d", st);
    st = ask("GET", "/brebus/models", NULL, NULL, &o);
    CHECK(st == 403, "a route asked by another site: %d", st);
    cookie_hdr = "Sec-Fetch-Site: same-origin";
    st = ask("GET", "/brebus/models", NULL, NULL, &o);
    CHECK(st == 200, "a route asked by the page itself: %d", st);
    cookie_hdr = NULL;
    /* the page's language: the first of those asked there is, its texts
       as safe as their English alone */
    st = ask("GET", "/brebus/lang.js?want=pt-AO,en", NULL, NULL, &o);
    CHECK(st == 200 && strstr(o.p, "LANG = \"pt\";") &&
              strstr(o.p, "LOCALE = \"pt-PT\";") &&
              strstr(o.p, "\"Definições\"") &&
              strstr(o.p, "[\"pt-BR\", \"Português (Brasil)\"]") &&
              strstr(o.p, "[\"zz\", \"Zz\"]") && !strstr(o.p, "Evil") &&
              !strstr(o.p, "\"yy\""),
          "language pt-AO: %d %s", st, o.p);
    st = ask("GET", "/brebus/lang.js?want=pt_BR.UTF-8", NULL, NULL, &o);
    CHECK(st == 200 && strstr(o.p, "LANG = \"pt-BR\";") &&
              strstr(o.p, "\"Configurações\""),
          "language pt_BR: %d %s", st, o.p);
    st = ask("GET", "/brebus/lang.js?want=de-DE,en-US,zz", NULL, NULL, &o);
    CHECK(st == 200 && strstr(o.p, "LANG = LOCALE = \"en\";") &&
              !strstr(o.p, "Zettings"),
          "language de, en: %d %s", st, o.p);
    st = ask("GET", "/brebus/lang.js?want=zz", NULL, NULL, &o);
    CHECK(st == 200 && strstr(o.p, "\"Zettings\"") &&
              strstr(o.p, "\"{v} <b>Zo</b>\"") &&
              strstr(o.p, "\"{n} chats found\"") == NULL &&
              !strstr(o.p, "onerror") && !strstr(o.p, "onmouseover") &&
              !strstr(o.p, "onclick") && !strstr(o.p, "__proto__"),
          "language zz, its harm left out: %d %s", st, o.p);
    st = ask("GET", "/brebus/catalog", NULL, NULL, &o);
    CHECK(st == 200 && strstr(o.p, "\"fits\""), "catalog: %d", st);
    st = ask("GET", "/brebus/nothing", NULL, NULL, &o);
    CHECK(st == 404, "an unknown question: %d", st);
    /* another site's page, and Brebus's own */
    char own[64];
    snprintf(own, sizeof own, "http://127.0.0.1:%d", port);
    st = ask("POST", "/brebus/server/start", "{\"model\": \"x\"}",
             "https://evil.example", &o);
    CHECK(st == 403, "another site's page let in: %d", st);
    st = ask("GET", "/brebus/models", NULL, "http://localhost:1", &o);
    CHECK(st == 403, "another port's page let in: %d", st);
    st = ask("POST", "/brebus/server/start", "{\"model\": \"x\"}", own, &o);
    CHECK(st == 400 && strstr(o.p, "no such model"),
          "a model that is not there: %d %s", st, o.p);
    st = ask("POST", "/brebus/server/start", "{}", own, &o);
    CHECK(st == 400, "no model named: %d", st);
    /* a real model loaded: its server proves who it is before the key goes
       to its port (review of 15 Dec 2026, I12), then answers - Qwen3-0.6B
       from the models' folder when it is there */
    {
        char real[4400], link_to[4400], mdir[4096];
        if (janas_models_dir(mdir, sizeof mdir) != 0)
            mdir[0] = 0;
        snprintf(real, sizeof real, "%s/qwen3-0.6b-q4km.jns", mdir);
        snprintf(link_to, sizeof link_to, "%s/tiny.jns", models);
        if (mdir[0] && access(real, R_OK) == 0 && symlink(real, link_to) == 0) {
            st = ask("POST", "/brebus/server/start", "{\"model\": \"tiny\"}",
                     own, &o);
            int loaded = 0;
            for (int i = 0; i < 600 && !loaded; i++) {
                if (ask("GET", "/brebus/server", NULL, own, &o) == 200 &&
                    strstr(o.p, "\"loaded\": [{\"model\": \"tiny\""))
                    loaded = 1;
                else
                    usleep(200000);
            }
            CHECK(loaded, "a real model not loaded: %d %s", st, o.p);
            ask("POST", "/brebus/server/stop", "{}", own, &o);
        } else {
            printf("test_brebus: no Qwen3-0.6B in the models' folder, a "
                   "real model's loading skipped\n");
        }
    }
    /* the cache's folder: one chosen, made, said in the machine's answer;
       a relative one refused; empty, the default again */
    char cdir[4400], cbody[4500];
    struct stat cst;
    snprintf(cdir, sizeof cdir, "%s/cache/chosen", dir);
    snprintf(cbody, sizeof cbody, "{\"path\": \"%s\"}", cdir);
    st = ask("POST", "/brebus/cache-dir", cbody, own, &o);
    CHECK(st == 200 && strstr(o.p, "/cache/chosen\", \"cache_dir_set\": \"") &&
              stat(cdir, &cst) == 0 && S_ISDIR(cst.st_mode),
          "the cache's folder chosen: %d %s", st, o.p);
    st = ask("GET", "/brebus/machine", NULL, NULL, &o);
    CHECK(st == 200 && strstr(o.p, "/cache/chosen\"}"),
          "the cache's folder in the machine's answer: %d %s", st, o.p);
    st = ask("POST", "/brebus/cache-dir", "{\"path\": \"relative\"}", own, &o);
    CHECK(st == 400, "a relative cache's folder taken: %d %s", st, o.p);
    st = ask("POST", "/brebus/cache-dir", "{\"path\": \"\"}", own, &o);
    CHECK(st == 200 && strstr(o.p, "\"cache_dir_set\": \"\"}"),
          "the cache's folder back to the default: %d %s", st, o.p);
    st = ask("GET", "/brebus/server", NULL, NULL, &o);
    CHECK(st == 200 && strstr(o.p, "\"running\": false"), "server: %d %s", st,
          o.p);
    st = ask("POST", "/brebus/get/start", "{\"model\": \"x\"}", own, &o);
    CHECK(st == 400 && strstr(o.p, "no such model"),
          "a download of a model not in the catalog: %d %s", st, o.p);
    /* files of Hugging Face: only hf:<owner>/<repo>/<file>.gguf or .jns,
       never a path out of the models' folder nor an option */
    static const char *const bad_hf[] = {
        "hf:a/b/../../x.gguf", "hf:a/b/x.txt",   "hf:a/x.gguf",
        "hf:-a/b/x.gguf",      "hf:a/b/./x.jns", "hf:a/b c/x.gguf",
        "hf:a//b/x.gguf"};
    for (size_t i = 0; i < sizeof bad_hf / sizeof *bad_hf; i++) {
        char body[160];
        snprintf(body, sizeof body, "{\"model\": \"%s\"}", bad_hf[i]);
        st = ask("POST", "/brebus/get/start", body, own, &o);
        CHECK(st == 400 && strstr(o.p, "not a file of Hugging Face"),
              "%s taken: %d %s", bad_hf[i], st, o.p);
    }
    /* none started: the downloads' list is empty */
    st = ask("GET", "/brebus/get", NULL, NULL, &o);
    CHECK(st == 200 && strstr(o.p, "\"downloads\": []"), "get: %d %s", st, o.p);
    /* a model that is not there is not removed, nor anything else */
    st = ask("POST", "/brebus/models/remove", "{\"name\": \"../x\"}", own, &o);
    CHECK(st == 400 && strstr(o.p, "no model named so"),
          "a model not there removed: %d %s", st, o.p);
    /* no project given (not started from a terminal): the free chats,
       in Brebus's data folder, where a chat is kept; too wide folders
       refused; a project opened */
    st = ask("GET", "/brebus/workspace", NULL, NULL, &o);
    CHECK(st == 200 && strstr(o.p, "/free-chats\"") &&
              strstr(o.p, "\"free\": true"),
          "the free chats at the start: %s", o.p);
    st = ask("POST", "/brebus/chats/a-1", "{\"title\": \"free one\"}", own, &o);
    CHECK(st == 200, "a free chat kept: %d %s", st, o.p);
    st = ask("POST", "/brebus/workspace/open", "{\"path\": \"/\"}", own, &o);
    CHECK(st == 400 && strstr(o.p, "too wide"), "/ taken: %d %s", st, o.p);
    char body[4600], want[4600];
    snprintf(body, sizeof body, "{\"path\": \"%s\"}", dir);
    st = ask("POST", "/brebus/workspace/open", body, own, &o);
    CHECK(st == 400 && strstr(o.p, "too wide"), "the home taken: %d %s", st,
          o.p);
    st =
        ask("POST", "/brebus/workspace/open", "{\"path\": \"rel/x\"}", own, &o);
    CHECK(st == 400, "a relative path taken: %d", st);
    st = ask("POST", "/brebus/workspace/new", "{}", own, &o);
    snprintf(want, sizeof want, "\"path\": \"%s/Documents/Brebus/", dir);
    CHECK(st == 200 && strstr(o.p, want), "a new workspace: %d %s", st, o.p);
    snprintf(body, sizeof body, "{\"path\": \"%s/work\", \"create\": true}",
             dir);
    st = ask("POST", "/brebus/workspace/open", body, own, &o);
    snprintf(want, sizeof want, "\"path\": \"%s/work\"", dir);
    CHECK(st == 200 && strstr(o.p, want) && strstr(o.p, "\"recent\": [\""),
          "a workspace opened: %d %s", st, o.p);
    /* a file sent from the page: written as it comes into sources/, never
       held whole (review of 15 Dec 2026, M13) - 3 MiB, all of it there */
    {
        size_t big = (size_t)3 << 20;
        char *data = malloc(big + 1);
        if (data) {
            for (size_t k = 0; k < big; k++)
                data[k] = (char)('a' + k % 26);
            data[big] = 0;
            st = ask("POST", "/brebus/upload?name=big.txt", data, own, &o);
            char up[4700];
            struct stat us;
            snprintf(up, sizeof up, "%s/work/sources/big.txt", dir);
            CHECK(st == 200 && stat(up, &us) == 0 && (size_t)us.st_size == big,
                  "an upload of 3 MiB: %d, %lld bytes kept", st,
                  stat(up, &us) == 0 ? (long long)us.st_size : -1LL);
            free(data);
        }
    }
    snprintf(want, sizeof want, "%s/work/.brebus/chats", dir);
    CHECK(access(want, W_OK) == 0, "no %s", want);
    /* the side bar's list: the free chats with theirs, the projects (never
       the free chats' own place among them); a chat moved there and back */
    st = ask("GET", "/brebus/projects", NULL, NULL, &o);
    snprintf(want, sizeof want, "\"path\": \"%s/work\"", dir);
    CHECK(st == 200 && strstr(o.p, "\"free one\"") && strstr(o.p, want) &&
              !strstr(o.p, "\"name\": \"free-chats\""),
          "the projects: %d %s", st, o.p);
    st = ask("POST", "/brebus/chats/w-1", "{\"title\": \"work one\"}", own, &o);
    st = ask("POST", "/brebus/chats/move", "{\"id\": \"w-1\", \"to\": \"\"}",
             own, &o);
    CHECK(st == 200, "a chat moved to the free chats: %d %s", st, o.p);
    st = ask("POST", "/brebus/chats/move",
             "{\"id\": \"w-1\", \"to\": \"/etc\"}", own, &o);
    CHECK(st == 400, "a chat moved out of Brebus's projects: %d %s", st, o.p);
    st = ask("GET", "/brebus/projects", NULL, NULL, &o);
    CHECK(st == 200 && strstr(o.p, "\"work one\""), "moved, listed: %s", o.p);
    /* the search with its filters: the free chats only, titles only */
    st = ask("GET", "/brebus/chats/search?q=one&where=free&in=titles", NULL,
             NULL, &o);
    CHECK(st == 200 && strstr(o.p, "\"free one\"") &&
              strstr(o.p, "\"work one\"") && strstr(o.p, "\"free\": true"),
          "found in the free chats: %s", o.p);
    snprintf(body, sizeof body, "/brebus/chats/search?q=one&where=%s/work",
             dir);
    st = ask("GET", body, NULL, NULL, &o);
    CHECK(st == 200 && strstr(o.p, "\"chats\": []"),
          "a project with no such chat: %s", o.p);

    /* the workspace's tools (janas-docs and janas-files beside brebus),
       a folder read only, a file attached */
    st = ask("GET", "/brebus/tools", NULL, NULL, &o);
    CHECK(st == 200 && strstr(o.p, "\"docs_search\"") &&
              strstr(o.p, "\"files_write\"") &&
              strstr(o.p, "\"read_only\": [\""),
          "the tools: %d %.300s", st, o.p);
    char ro[4300], note[4400];
    snprintf(ro, sizeof ro, "%s/ro", dir);
    janas_mkdirs(ro);
    snprintf(note, sizeof note, "%s/note.txt", ro);
    FILE *nf = fopen(note, "w");
    if (nf) {
        fputs("a note of the folder read only\n", nf);
        fclose(nf);
    }
    snprintf(body, sizeof body, "{\"read_only\": [\"%s\", \"/nowhere\"]}", ro);
    st = ask("POST", "/brebus/folders", body, own, &o);
    CHECK(st == 200 && strstr(o.p, ro) && strstr(o.p, "\"refused\": true"),
          "a folder read only: %d %s", st, o.p);
    snprintf(body, sizeof body,
             "{\"name\": \"files_write\", \"arguments\": {\"path\": "
             "\"%s/x.txt\", \"content\": \"x\"}}",
             ro);
    st = ask("POST", "/brebus/tools/call", body, own, &o);
    CHECK(st == 200 && strstr(o.p, "read only") &&
              strstr(o.p, "\"is_error\": true"),
          "written where it may only be read: %d %s", st, o.p);
    st = ask("POST", "/brebus/tools/call",
             "{\"name\": \"files_write\", \"arguments\": {\"path\": "
             "\"w.txt\", \"content\": \"ok\"}}",
             own, &o);
    snprintf(want, sizeof want, "%s/work/w.txt", dir);
    CHECK(st == 200 && access(want, F_OK) == 0,
          "written in the workspace: %d %s", st, o.p);
    snprintf(body, sizeof body, "{\"source\": \"%s\", \"mode\": \"copy\"}",
             note);
    st = ask("POST", "/brebus/attach", body, own, &o);
    snprintf(want, sizeof want, "%s/work/sources/note.txt", dir);
    CHECK(st == 200 && strstr(o.p, want) &&
              strstr(o.p, "\"text\": \"a note of the folder read only\""),
          "a file attached: %d %s", st, o.p);
    /* python in the cage, where one can be built: the workspace written,
       the folder read only not */
    st = ask("GET", "/brebus/tools", NULL, NULL, &o);
    if (st == 200 && strstr(o.p, "\"python\"")) {
        st = ask("POST", "/brebus/tools/call",
                 "{\"name\": \"python\", \"arguments\": {\"code\": "
                 "\"open('py.txt', 'w').write('from the cage'); 6 * 7\"}}",
                 own, &o);
        snprintf(want, sizeof want, "%s/work/py.txt", dir);
        CHECK(st == 200 && strstr(o.p, "42") && access(want, F_OK) == 0,
              "python in the workspace: %d %s", st, o.p);
        snprintf(body, sizeof body,
                 "{\"name\": \"python\", \"arguments\": {\"code\": "
                 "\"open('%s/x.txt', 'w')\"}}",
                 ro);
        st = ask("POST", "/brebus/tools/call", body, own, &o);
        CHECK(st == 200 && strstr(o.p, "Read-only file system"),
              "python writing where it may only read: %d %s", st, o.p);
    } else
        printf("test_brebus: no cage here, python not tried\n");
    /* artifacts: saved with their versions, the same one not twice */
    static const char *const arts[] = {
        "{\"title\": \"My page!\", \"type\": \"html\", \"content\": \"<p>1</p>\"}",
        "{\"title\": \"My page!\", \"type\": \"html\", \"content\": \"<p>1</p>\"}",
        "{\"title\": \"My page!\", \"type\": \"html\", \"content\": \"<p>2</p>\"}",
        "{\"title\": \"../x\", \"type\": \"code\", \"lang\": \"python\", "
        "\"content\": \"print(1)\"}"};
    static const char *const wants[] = {
        "artifact/My page/v1.html\", \"version\": 1",
        "artifact/My page/v1.html\", \"version\": 1, \"same\": true",
        "artifact/My page/v2.html\", \"version\": 2", "artifact/x/v1.py\""};
    for (int i = 0; i < 4; i++) {
        st = ask("POST", "/brebus/artifacts", arts[i], own, &o);
        CHECK(st == 200 && strstr(o.p, wants[i]), "artifact %d: %d %s", i, st,
              o.p);
    }
    /* an artifact's storage: set, read, listed, deleted */
    static const char *const store[][2] = {
        {"{\"title\": \"My page!\", \"chat\": \"c1\", \"act\": \"set\", \"key\": \"n\", "
         "\"value\": 41}",
         "{\"key\": \"n\", \"value\": 41}"},
        {"{\"title\": \"My page!\", \"chat\": \"c1\", \"act\": \"set\", \"key\": \"s\", "
         "\"value\": \"x\"}",
         "\"value\": \"x\""},
        {"{\"title\": \"My page!\", \"chat\": \"c1\", \"act\": \"get\", \"key\": \"n\"}",
         "{\"key\": \"n\", \"value\": 41}"},
        {"{\"title\": \"My page!\", \"chat\": \"c1\", \"act\": \"list\"}",
         "{\"keys\": [\"n\", \"s\"]}"},
        {"{\"title\": \"My page!\", \"chat\": \"c1\", \"act\": \"delete\", \"key\": "
         "\"n\"}",
         "\"deleted\": true"},
        {"{\"title\": \"My page!\", \"chat\": \"c1\", \"act\": \"get\", \"key\": \"n\"}",
         "null"}};
    for (int i = 0; i < 6; i++) {
        st = ask("POST", "/brebus/artifact-store", store[i][0], own, &o);
        CHECK(st == 200 && strstr(o.p, store[i][1]), "storage %d: %d %s", i, st,
              o.p);
    }
    snprintf(want, sizeof want, "%s/work/artifact/My page/storage-c1.json",
             dir);
    CHECK(access(want, F_OK) == 0, "the storage not in artifact/: %s", want);
    /* another conversation's artifact of the same title: nothing of it */
    st = ask("POST", "/brebus/artifact-store",
             "{\"title\": \"My page!\", \"chat\": \"c2\", \"act\": "
             "\"get\", \"key\": \"s\"}",
             own, &o);
    CHECK(st == 200 && strstr(o.p, "null"),
          "another chat read this one's storage: %d %s", st, o.p);
    /* the data's history: s set again at the chat's point 5; a branch, or
       a rewind, at point 3 gets s as it was then, at 10 as it is now; an
       artifact the branch does not take gives it nothing */
    st = ask("POST", "/brebus/artifact-store",
             "{\"title\": \"My page!\", \"chat\": \"c1\", \"act\": \"set\", "
             "\"key\": \"s\", \"value\": \"y\", \"at\": 5}",
             own, &o);
    CHECK(st == 200, "storage at a point: %d %s", st, o.p);
    static const char *const branch[][3] = {
        {"{\"from\": \"c1\", \"to\": \"c3\", \"titles\": [\"Another\"], "
         "\"upto\": 3}",
         "\"copied\": 0", NULL},
        {"{\"from\": \"c1\", \"to\": \"c3\", \"titles\": [\"My page!\"], "
         "\"upto\": 3}",
         "\"copied\": 1", "c3\", \"act\": \"get\", \"key\": \"s\"}"},
        {"{\"from\": \"c1\", \"to\": \"c4\", \"titles\": [\"My page!\"], "
         "\"upto\": 10}",
         "\"copied\": 1", "c4\", \"act\": \"get\", \"key\": \"s\"}"}};
    static const char *const want_s[] = {NULL, "\"value\": \"x\"",
                                         "\"value\": \"y\""};
    for (int i = 0; i < 3; i++) {
        st = ask("POST", "/brebus/artifact-store/copy", branch[i][0], own, &o);
        CHECK(st == 200 && strstr(o.p, branch[i][1]), "branch %d: %d %s", i, st,
              o.p);
        if (!branch[i][2])
            continue;
        char q[200];
        snprintf(q, sizeof q, "{\"title\": \"My page!\", \"chat\": \"%s",
                 branch[i][2]);
        st = ask("POST", "/brebus/artifact-store", q, own, &o);
        CHECK(st == 200 && strstr(o.p, want_s[i]),
              "branch %d does not read the data of its point: %d %s", i, st,
              o.p);
    }
    st = ask("POST", "/brebus/artifact-store/rewind",
             "{\"chat\": \"c1\", \"upto\": 3}", own, &o);
    CHECK(st == 200 && strstr(o.p, "\"rewound\": 1"), "rewind: %d %s", st, o.p);
    st = ask("POST", "/brebus/artifact-store",
             "{\"title\": \"My page!\", \"chat\": \"c1\", \"act\": \"get\", "
             "\"key\": \"s\"}",
             own, &o);
    CHECK(st == 200 && strstr(o.p, "\"value\": \"x\""),
          "a rewind kept the later data: %d %s", st, o.p);
    st =
        ask("POST", "/brebus/artifact-store/copy",
            "{\"from\": \"c1\", \"to\": \"../x\", \"titles\": [], \"upto\": 1}",
            own, &o);
    CHECK(st == 400, "a copy to a chat name not an id taken: %d", st);
    st = ask("POST", "/brebus/artifact-store/rewind",
             "{\"chat\": \"../c1\", \"upto\": 1}", own, &o);
    CHECK(st == 400, "a rewind of a chat name not an id taken: %d", st);
    st = ask("POST", "/brebus/artifact-store",
             "{\"title\": \"My page!\", \"act\": \"get\", \"key\": "
             "\"s\"}",
             own, &o);
    CHECK(st == 400, "a storage without its chat taken: %d", st);
    st = ask("POST", "/brebus/artifact-store",
             "{\"title\": \"x\", \"act\": \"drop\", \"key\": \"n\"}", own, &o);
    CHECK(st == 400, "a storage act not known taken: %d", st);
    /* the artifact's frame, and the libraries: anyone's to ask, an
       Origin: null too, but only those of the list */
    st = ask("GET", "/brebus/frame", NULL, NULL, &o);
    CHECK(st == 200 && strstr(o.p, "janasArtifact"), "the frame: %d", st);
    st = ask("GET", "/brebus/lib/../../etc/passwd", NULL, "null", &o);
    CHECK(st == 404, "a path not a library served: %d", st);
    st = ask("GET", "/brebus/lib/evil@1.0.0/x.js", NULL, "null", &o);
    CHECK(st == 404 && strstr(o.p, "not a library"),
          "a library not in the list: %d %s", st, o.p);
    st = ask("GET", "/brebus/models", NULL, "null", &o);
    CHECK(st == 403, "Origin: null let in beyond the libraries: %d", st);
    st = ask("POST", "/brebus/open", "{\"path\": \"/etc/passwd\"}", own, &o);
    CHECK(st == 400, "a file outside the workspace opened: %d", st);
    /* in the workspace, a kind no document is (Windows' pythonw, a
       macro-enabled document) not handed to the system's opener */
    {
        static const char *const runs[] = {"report.pyw", "sheet.docm", "noext"};
        for (size_t i = 0; i < sizeof runs / sizeof *runs; i++) {
            char fpath[4500];
            snprintf(fpath, sizeof fpath, "%s/work/%s", dir, runs[i]);
            FILE *rf = fopen(fpath, "w");
            if (rf)
                fclose(rf);
            snprintf(body, sizeof body, "{\"path\": \"%s\"}", fpath);
            st = ask("POST", "/brebus/open", body, own, &o);
            CHECK(st == 400, "%s opened by the system: %d", runs[i], st);
        }
    }
    /* Brebus's data folder and its settings, the user's alone */
    {
        char dpath[4600], spath[4700];
        snprintf(dpath, sizeof dpath, "%s/janas/brebus", data);
        snprintf(spath, sizeof spath, "%s/settings.json", dpath);
        struct stat ds, ss;
        CHECK(stat(dpath, &ds) == 0 && (ds.st_mode & 077) == 0,
              "Brebus's data folder open to others: %o", ds.st_mode & 0777);
        CHECK(stat(spath, &ss) != 0 || (ss.st_mode & 077) == 0,
              "settings.json readable by others: %o", ss.st_mode & 0777);
    }
    /* the models' folder changed, one that is not there refused; Brebus
       started at login, then not (in the test's own configuration) */
    snprintf(body, sizeof body, "{\"path\": \"%s\"}", ro);
    st = ask("POST", "/brebus/models-dir", body, own, &o);
    CHECK(st == 200, "the models' folder changed: %d %s", st, o.p);
    st = ask("GET", "/brebus/models", NULL, NULL, &o);
    snprintf(want, sizeof want, "\"dir\": \"%s\"", ro);
    CHECK(st == 200 && strstr(o.p, want), "the models' folder: %s", o.p);
    st = ask("POST", "/brebus/models-dir", "{\"path\": \"/nowhere\"}", own, &o);
    CHECK(st == 400, "a folder not there taken for the models: %d", st);
    /* two settings changed at once, fifty times each, by two clients: both
       there at the end - a read-change-write lost the other's change, and
       one ".new" was the other's too (review of 15 Dec 2026, M15) */
    {
        char cb[4500];
        snprintf(cb, sizeof cb, "{\"path\": \"%s/cache/chosen\"}", dir);
        pid_t kid = fork();
        if (kid == 0) {
            struct janas_buf ko = {0};
            for (int i = 0; i < 50; i++)
                ask("POST", "/brebus/cache-dir", cb, own, &ko);
            _exit(0);
        }
        for (int i = 0; i < 50; i++)
            ask("POST", "/brebus/models-dir", body, own, &o);
        int kst;
        if (kid > 0)
            waitpid(kid, &kst, 0);
        st = ask("GET", "/brebus/settings", NULL, NULL, &o);
        CHECK(st == 200 && strstr(o.p, "\"_models_dir\"") &&
                  strstr(o.p, "\"_cache_dir\""),
              "a setting lost to another's change: %s", o.p);
    }
    st = ask("POST", "/brebus/autostart", "{\"on\": true}", own, &o);
    snprintf(want, sizeof want, "%s/none/autostart/brebus.desktop", dir);
    CHECK(st == 200 && strstr(o.p, "\"autostart\": true") &&
              access(want, F_OK) == 0,
          "started at login: %d %s", st, o.p);
    st = ask("POST", "/brebus/autostart", "{\"on\": false}", own, &o);
    CHECK(st == 200 && access(want, F_OK) != 0, "not started at login: %d", st);
    st = ask("POST", "/brebus/attach", "{\"source\": \"relative.txt\"}", own,
             &o);
    CHECK(st == 400, "a relative path attached: %d", st);

    /* conversations and settings, on disk */
    st = ask("POST", "/brebus/chats/a-1",
             "{\"title\": \"one\", \"updated\": 1, \"messages\": []}", own, &o);
    CHECK(st == 200, "a conversation saved: %d %s", st, o.p);
    st = ask("POST", "/brebus/chats/b_2",
             "{\"title\": \"two\", \"updated\": 2, \"model\": \"m\", "
             "\"messages\": [{\"role\": \"user\", \"content\": \"hi\"}]}",
             own, &o);
    CHECK(st == 200, "another saved: %d", st);
    st = ask("GET", "/brebus/chats", NULL, NULL, &o);
    CHECK(st == 200 && strstr(o.p, "\"id\": \"b_2\"") &&
              strstr(o.p, "\"messages\": 1") &&
              strstr(o.p, "b_2") < strstr(o.p, "a-1"),
          "the list, newest first: %d %s", st, o.p);
    st = ask("GET", "/brebus/chats/a-1", NULL, NULL, &o);
    CHECK(st == 200 && strstr(o.p, "\"title\": \"one\""), "one read: %d %s", st,
          o.p);
    st = ask("POST", "/brebus/chats/a-1", "[1, 2]", own, &o);
    CHECK(st == 400, "an array taken for a conversation: %d", st);
    st = ask("POST", "/brebus/chats/a-1", "{\"title\": ", own, &o);
    CHECK(st == 400, "broken JSON taken: %d", st);
    st = ask("GET", "/brebus/chats/a-1", NULL, NULL, &o);
    CHECK(st == 200 && strstr(o.p, "\"title\": \"one\""),
          "a refused save touched the file: %s", o.p);
    static const char *const bad[] = {"/brebus/chats/..%2fx",
                                      "/brebus/chats/a.b", "/brebus/chats/",
                                      "/brebus/chats/a%00"};
    for (size_t i = 0; i < sizeof bad / sizeof *bad; i++) {
        st = ask("POST", bad[i], "{}", own, &o);
        CHECK(st == 400, "%s taken: %d", bad[i], st);
    }
    /* searched, in every workspace: by title, by a message, any case */
    st = ask("GET", "/brebus/chats/search?q=TWO", NULL, NULL, &o);
    CHECK(st == 200 && strstr(o.p, "\"id\": \"b_2\"") &&
              !strstr(o.p, "\"id\": \"a-1\""),
          "searched by title: %d %s", st, o.p);
    st = ask("GET", "/brebus/chats/search?q=hi", NULL, NULL, &o);
    CHECK(st == 200 && strstr(o.p, "\"snippet\": \"hi\"") &&
              strstr(o.p, "\"workspace_name\": \"work\""),
          "searched by a message: %d %s", st, o.p);
    st = ask("GET", "/brebus/chats/search?q=nowhere-at-all", NULL, NULL, &o);
    CHECK(st == 200 && strstr(o.p, "\"chats\": []"), "nothing found: %s", o.p);
    st = ask("DELETE", "/brebus/chats/a-1", NULL, own, &o);
    CHECK(st == 200, "a conversation deleted: %d", st);
    st = ask("GET", "/brebus/chats/a-1", NULL, NULL, &o);
    CHECK(st == 404, "a deleted conversation read: %d", st);
    st = ask("DELETE", "/brebus/chats/b_2", NULL, "https://evil.example", &o);
    CHECK(st == 403, "another site's page deleted one: %d", st);
    st = ask("GET", "/brebus/settings", NULL, NULL, &o);
    CHECK(st == 200 && !strstr(o.p, "\"m\""), "no settings yet: %s", o.p);
    st = ask("POST", "/brebus/settings", "{\"m\": {\"context\": 8192}}", own,
             &o);
    st = ask("GET", "/brebus/settings", NULL, NULL, &o);
    CHECK(st == 200 && strstr(o.p, "8192"), "settings kept: %s", o.p);
    {
        char spath[4700];
        struct stat ss;
        snprintf(spath, sizeof spath, "%s/janas/brebus/settings.json", data);
        CHECK(stat(spath, &ss) == 0 && (ss.st_mode & 077) == 0,
              "settings.json (the servers' key) readable by others: %o",
              ss.st_mode & 0777);
    }
    /* an export: a name of its own, never over a file */
    st = ask("POST", "/brebus/export",
             "{\"name\": \"../a/b..x\", \"text\": \"# hi\"}", own, &o);
    snprintf(want, sizeof want, "\"path\": \"%s/work/exports/abx.md\"", dir);
    CHECK(st == 200 && strstr(o.p, want), "an export: %d %s", st, o.p);
    st = ask("POST", "/brebus/export", "{\"name\": \"abx\", \"text\": \"2\"}",
             own, &o);
    snprintf(want, sizeof want, "\"path\": \"%s/work/exports/abx (2).md\"",
             dir);
    CHECK(st == 200 && strstr(o.p, want), "a second export: %d %s", st, o.p);
    st = ask("POST", "/brebus/export", "{\"name\": \"x\"}", own, &o);
    CHECK(st == 400, "an export of nothing: %d", st);
    st = ask("GET", "/prabanta.png", NULL, NULL, &o);
    CHECK(st == 200 && o.n > 8 && !memcmp(o.p, "\x89PNG", 4), "the logo: %d",
          st);
    st = ask("POST", "/v1/chat/completions", "{\"messages\": []}", own, &o);
    CHECK(st == 503, "/v1 with no model: %d", st);
    st = ask("GET", "/api/tags", NULL, NULL, &o);
    CHECK(st == 503, "/api with no model: %d", st);
    /* the monitor's page all the same, which says no model is loaded and
       follows the one started (a white page with the error in braces
       before); its events say so as an error, as /v1's */
    st = ask("GET", "/monitor", NULL, NULL, &o);
    CHECK(st == 200 && o.n > 100 && !memcmp(o.p, "<!doctype html>", 15),
          "/monitor with no model: %d", st);
    st = ask("GET", "/monitor/events", NULL, NULL, &o);
    CHECK(st == 503, "/monitor/events with no model: %d", st);
    st = ask("GET", "/janas/calibration", NULL, NULL, &o);
    CHECK(st == 503, "/janas/calibration with no model: %d", st);
    st = ask("GET", "/api/tags", NULL, NULL, &o);
    CHECK(st == 503, "/api with no model: %d", st);
    /* an MCP tool's answer longer than the buffer it was copied into
       (1 MiB), read whole past its end before 16 Dec 2026: given back
       whole now */
    st = ask("POST", "/brebus/tools/call",
             "{\"name\": \"janas__open_service\", \"arguments\": "
             "{\"service\": \"fake\"}}",
             NULL, &o);
    st = ask("GET", "/brebus/tools", NULL, NULL, &o);
    const char *echo = o.p ? strstr(o.p, "echo\"") : NULL;
    if (st == 200 && echo) {
        const char *q = echo;
        while (q > o.p && q[-1] != '"')
            q--;
        char tool[128];
        snprintf(tool, sizeof tool, "%.*s", (int)(echo + 4 - q), q);
        size_t big = (3u << 20) / 2;
        char *body = malloc(big + 200);
        if (body) {
            int k = snprintf(body, 200,
                             "{\"name\": \"%s\", \"arguments\": {\"text\": \"",
                             tool);
            memset(body + k, 'x', big);
            strcpy(body + k + big, "\"}}");
            st = ask("POST", "/brebus/tools/call", body, NULL, &o);
            size_t run = 0, best = 0;
            for (size_t i = 0; o.p && i < o.n; i++)
                if (o.p[i] == 'x') {
                    if (++run > best)
                        best = run;
                } else
                    run = 0;
            CHECK(st == 200 && best == big,
                  "an MCP answer of 1.5 MiB: %d, %zu of its bytes", st, best);
            free(body);
        }
    } else
        CHECK(0, "the fake MCP server's echo not listed: %d %s", st,
              o.p ? o.p : "");

    janas_proc_kill(&p, 0);
    int code = -2;
    int ended = janas_proc_wait(&p, 10000, &code);
    if (ended != 1) {
        janas_proc_kill(&p, 1);
        janas_proc_wait(&p, -1, NULL);
    }
    CHECK(ended == 1 && code == 0, "brebus did not end well: %d %d", ended,
          code);
    janas_buf_free(&o);
    /* what it wrote, all of it: the test's own folder */
    nftw(dir, rm_one, 16, FTW_DEPTH | FTW_PHYS);
    if (!failures)
        printf("test_brebus: ok\n");
    return failures != 0;
}
#endif
