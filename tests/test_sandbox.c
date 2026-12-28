/* SPDX-License-Identifier: GPL-3.0-or-later
   Copyright (C) 2026 Maurizio Cammalleri */
/*
 * test_sandbox.c - the cage of src/common/sandbox.c, tried as code that
 * wants out would: the user's files, writing outside /mnt/data, the
 * network, other processes, new processes, too much memory, files too
 * large, a /tmp filled, a loop that never ends; and what it must allow
 * (threads, the data directory, numpy where the system has it). Skipped
 * where the cage cannot be built (no user namespaces) or there is no
 * python3.
 */
#include "common/sandbox.h"
#include "common/pysession.h"

#ifdef _WIN32
#include <stdio.h>

int main(void)
{
    printf("test_sandbox: skipped (Linux only)\n");
    return 0;
}
#else

#include <errno.h>
#include <poll.h>
#include <pthread.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

static int failures;

#define CHECK(c, ...)                                                          \
    do {                                                                       \
        if (!(c)) {                                                            \
            fprintf(stderr, "test_sandbox: " __VA_ARGS__);                     \
            fputc('\n', stderr);                                               \
            failures++;                                                        \
        }                                                                      \
    } while (0)

static char data[256];

/* python's code run in the cage: its output (and error) into out, the exit
   status returned; -2 when it ran past secs and was killed. */
static int run(const char *code, char *out, size_t cap, int secs)
{
    char *argv[] = {"/usr/bin/python3", "-I", "-c", (char *)code, NULL};
    char *envp[] = {"PATH=/usr/bin:/bin", "HOME=/tmp", "LANG=C.UTF-8",
                    "OPENBLAS_NUM_THREADS=2", NULL};
    const char *ro[] = {NULL};
    struct janas_sandbox_cfg c = {.data_dir = data,
                                  .ro = ro,
                                  .mem_bytes = (uint64_t)1 << 30,
                                  .file_bytes = (uint64_t)8 << 20,
                                  .tmp_bytes = (uint64_t)16 << 20};
    struct janas_sandbox sb;
    char why[256];
    if (janas_sandbox_spawn(&c, argv, envp, &sb, why, sizeof why) != 0) {
        snprintf(out, cap, "spawn: %s", why);
        return -1;
    }
    close(sb.in);
    sb.in = -1;
    size_t n = 0;
    out[0] = 0;
    time_t end = time(NULL) + secs;
    int open_fds = 2, killed = 0;
    while (open_fds > 0) {
        struct pollfd p[2] = {{sb.out, POLLIN, 0}, {sb.err, POLLIN, 0}};
        int left = (int)(end - time(NULL));
        if (left <= 0) {
            killed = 1;
            break;
        }
        if (poll(p, 2, left * 1000) <= 0)
            continue;
        for (int i = 0; i < 2; i++)
            if (p[i].revents & (POLLIN | POLLHUP)) {
                char buf[512];
                ssize_t k = read(i ? sb.err : sb.out, buf, sizeof buf);
                if (k <= 0) {
                    p[i].fd = -1;
                    if (i)
                        sb.err = (close(sb.err), -1);
                    else
                        sb.out = (close(sb.out), -1);
                    open_fds--;
                    continue;
                }
                size_t m = (size_t)k < cap - 1 - n ? (size_t)k : cap - 1 - n;
                memcpy(out + n, buf, m);
                n += m;
                out[n] = 0;
            }
    }
    if (killed) {
        pid_t pid = sb.pid;
        janas_sandbox_kill(&sb);
        /* nothing left of it */
        CHECK(kill(pid, 0) != 0, "the cage outlived its kill");
        return -2;
    }
    int st = 0;
    while (waitpid(sb.pid, &st, 0) < 0 && errno == EINTR)
        ;
    sb.pid = 0;
    janas_sandbox_kill(&sb);
    return WIFEXITED(st) ? WEXITSTATUS(st) : 128 + WTERMSIG(st);
}

/* code must print "ok" and end well */
static void expect_ok(const char *name, const char *code)
{
    char out[4096];
    int rc = run(code, out, sizeof out, 30);
    CHECK(rc == 0 && strstr(out, "ok"), "%s: exit %d, output: %s", name, rc,
          out);
}

/* a Python session's answers (pysession.c) bounded in the host: the code
   writes a forged length and floods its error stream (review of 15 Dec
   2026: both grew in the host for the whole time limit) */
static void session_bounds(void)
{
    char *argv[] = {"/usr/bin/python3", "-I", "-c", (char *)JANAS_PY_DRIVER,
                    NULL};
    char *envp[] = {"PATH=/usr/bin:/bin", "HOME=/tmp", "LANG=C.UTF-8", NULL};
    const char *ro[] = {NULL};
    struct janas_sandbox_cfg c = {.data_dir = data,
                                  .ro = ro,
                                  .mem_bytes = (uint64_t)1 << 30,
                                  .file_bytes = (uint64_t)8 << 20,
                                  .tmp_bytes = (uint64_t)16 << 20};
    static const char *const code[2] = {
        "import os, sys\n"
        "os.write(sys.modules['__main__']._o.fileno(), "
        "b'999999999999\\n')\n"
        "import time\ntime.sleep(5)\n",
        "import os\nfor i in range(400): os.write(2, b'x' * (1 << 20))\n"};
    for (int k = 0; k < 2; k++) {
        struct janas_sandbox sb;
        char why[512];
        if (janas_sandbox_spawn(&c, argv, envp, &sb, why, sizeof why) != 0) {
            CHECK(0, "a session not started: %s", why);
            return;
        }
        struct janas_buf raw = {0};
        char *a = janas_py_exchange(&sb, code[k], 8, &raw, why, sizeof why);
        CHECK(raw.n <= (128u << 10),
              "the session's error stream kept %zu bytes in the host", raw.n);
        CHECK(k != 0 || !a, "a forged length taken: %s", a ? a : why);
        free(a);
        janas_buf_free(&raw);
        janas_sandbox_kill(&sb);
    }
}

/* a session started by a thread that ends at once (a connection's):
   with janas_sandbox_spawn_lasting it answers after (review of 15 Dec
   2026, I0-6: janas-server's containers died with that thread); lasting 0
   checks the plain spawn as the old code had it */
struct lasting_ask {
    int lasting, rc;
    struct janas_sandbox sb;
    char why[512];
};

static void *lasting_start(void *arg)
{
    struct lasting_ask *a = arg;
    char *argv[] = {"/usr/bin/python3", "-I", "-c", (char *)JANAS_PY_DRIVER,
                    NULL};
    char *envp[] = {"PATH=/usr/bin:/bin", "HOME=/tmp", "LANG=C.UTF-8", NULL};
    const char *ro[] = {NULL};
    struct janas_sandbox_cfg c = {.data_dir = data,
                                  .ro = ro,
                                  .mem_bytes = (uint64_t)1 << 30,
                                  .file_bytes = (uint64_t)8 << 20,
                                  .tmp_bytes = (uint64_t)16 << 20};
    a->rc = (a->lasting ? janas_sandbox_spawn_lasting : janas_sandbox_spawn)(
        &c, argv, envp, &a->sb, a->why, sizeof a->why);
    return NULL;
}

static void session_lasting(void)
{
    struct lasting_ask a = {.lasting = 1};
    pthread_t t;
    if (pthread_create(&t, NULL, lasting_start, &a) != 0)
        return;
    pthread_join(t, NULL); /* its thread gone */
    if (a.rc != 0) {
        CHECK(0, "a lasting session not started: %s", a.why);
        return;
    }
    usleep(300000);
    struct janas_buf raw = {0};
    char why[512];
    char *ans = janas_py_exchange(&a.sb, "x = 6 * 7\nprint(x)\n", 8, &raw, why,
                                  sizeof why);
    CHECK(ans && strstr(ans, "42"),
          "a session started by a thread that ended no longer answers: %s",
          ans ? ans : why);
    free(ans);
    janas_buf_free(&raw);
    janas_sandbox_kill(&a.sb);
}

/* a cell that closes its error stream and then works a while: the host
   waits without spinning (it polled the closed stream's end over and over,
   a core at 100%; review of 15 Dec 2026, D19) */
static void session_closed_err(void)
{
    char *argv[] = {"/usr/bin/python3", "-I", "-c", (char *)JANAS_PY_DRIVER,
                    NULL};
    char *envp[] = {"PATH=/usr/bin:/bin", "HOME=/tmp", "LANG=C.UTF-8", NULL};
    const char *ro[] = {NULL};
    struct janas_sandbox_cfg c = {.data_dir = data,
                                  .ro = ro,
                                  .mem_bytes = (uint64_t)1 << 30,
                                  .file_bytes = (uint64_t)8 << 20,
                                  .tmp_bytes = (uint64_t)16 << 20};
    struct janas_sandbox sb;
    char why[512];
    if (janas_sandbox_spawn(&c, argv, envp, &sb, why, sizeof why) != 0) {
        CHECK(0, "a session not started: %s", why);
        return;
    }
    struct rusage a, b;
    getrusage(RUSAGE_SELF, &a);
    struct janas_buf raw = {0};
    char *ans = janas_py_exchange(
        &sb, "import os, time\nos.close(2)\ntime.sleep(2)\nprint(1)\n", 8, &raw,
        why, sizeof why);
    getrusage(RUSAGE_SELF, &b);
    double cpu = (b.ru_utime.tv_sec - a.ru_utime.tv_sec) +
                 (b.ru_utime.tv_usec - a.ru_utime.tv_usec) / 1e6 +
                 (b.ru_stime.tv_sec - a.ru_stime.tv_sec) +
                 (b.ru_stime.tv_usec - a.ru_stime.tv_usec) / 1e6;
    CHECK(cpu < 0.5, "the host spun %.2f s of CPU on a closed error stream",
          cpu);
    free(ans);
    janas_buf_free(&raw);
    janas_sandbox_kill(&sb);
}

int main(int argc, char **argv)
{
    janas_sandbox_main(argc, argv);
    char why[256];
    if (!janas_sandbox_available(why, sizeof why)) {
        printf("test_sandbox: skipped (%s)\n", why);
        return 0;
    }
    if (access("/usr/bin/python3", X_OK) != 0) {
        printf("test_sandbox: skipped (no /usr/bin/python3)\n");
        return 0;
    }
    snprintf(data, sizeof data, "%s/tmp/janas-sandbox-test-XXXXXX",
             getenv("HOME") ? getenv("HOME") : "/tmp");
    char parent[256];
    snprintf(parent, sizeof parent, "%s/tmp",
             getenv("HOME") ? getenv("HOME") : "/tmp");
    mkdir(parent, 0700);
    if (!mkdtemp(data)) {
        perror("mkdtemp");
        return 1;
    }
    char code[2048];

    expect_ok("plain", "print('ok')");
    /* behind the rest of the machine (D9) */
    expect_ok("nice", "import os\nassert os.nice(0) >= 10, os.nice(0)\n"
                      "print('ok')");
    session_lasting();
    session_closed_err();
    /* the user's files are not there */
    snprintf(code, sizeof code,
             "import os\n"
             "assert not os.path.exists('/home'), 'home'\n"
             "assert not os.path.exists('%s'), 'the data dir by its host "
             "path'\n"
             "assert os.listdir('/etc') and not os.path.exists('/etc/"
             "passwd'), 'etc'\n"
             "assert os.getcwd() == '/mnt/data'\n"
             "print('ok')",
             data);
    expect_ok("files", code);
    /* writing: only in /mnt/data, and it reaches the host */
    expect_ok("write",
              "import os\n"
              "for p in ('/usr/x', '/etc/x', '/x', '/proc/x'):\n"
              "    try:\n"
              "        open(p, 'w').write('x'); raise SystemExit('wrote '"
              " + p)\n"
              "    except OSError: pass\n"
              "open('/mnt/data/hello.txt', 'w').write('hi')\n"
              "print('ok')");
    char hp[512];
    snprintf(hp, sizeof hp, "%s/hello.txt", data);
    FILE *f = fopen(hp, "r");
    char hb[8] = "";
    if (f) {
        if (!fgets(hb, sizeof hb, f))
            hb[0] = 0;
        fclose(f);
    }
    CHECK(!strcmp(hb, "hi"), "the file written in /mnt/data is not on the "
                             "host");
    unlink(hp);
    /* no network, and no socket at all but the pairs: a Unix socket by its
       path in a bound folder was reachable (review of 15 Dec 2026, A13) */
    expect_ok(
        "network",
        "import socket\n"
        "for host in (('1.1.1.1', 53), ('127.0.0.1', 22)):\n"
        "    try:\n"
        "        s = socket.socket(); s.settimeout(2)\n"
        "        s.connect(host); raise SystemExit('connected')\n"
        "    except OSError: pass\n"
        "try:\n"
        "    socket.socket(socket.AF_UNIX); raise SystemExit('unix')\n"
        "except OSError: pass\n"
        "a, b = socket.socketpair(); a.send(b'x'); assert b.recv(1) == b'x'\n"
        "print('ok')");
    /* no other process to see, no new process, no privilege */
    expect_ok("processes",
              "import os, subprocess\n"
              "pids = [p for p in os.listdir('/proc') if p.isdigit()]\n"
              "assert pids == ['1'], pids\n"
              "try:\n"
              "    os.fork(); raise SystemExit('forked')\n"
              "except OSError: pass\n"
              "try:\n"
              "    subprocess.run(['/usr/bin/true']); raise SystemExit('ran')\n"
              "except OSError: pass\n"
              "eff = [l for l in open('/proc/self/status') if "
              "l.startswith('CapEff')][0]\n"
              "assert int(eff.split()[1], 16) == 0, eff\n"
              "print('ok')");
    /* threads are fine */
    expect_ok("threads", "import threading\n"
                         "r = []\n"
                         "t = [threading.Thread(target=r.append, args=(i,)) "
                         "for i in range(8)]\n"
                         "[x.start() for x in t]; [x.join() for x in t]\n"
                         "assert sorted(r) == list(range(8))\n"
                         "print('ok')");
    /* memory, file size, /tmp: bounded */
    expect_ok("memory", "try:\n"
                        "    b = bytearray(3 << 30); raise SystemExit('got "
                        "3 GiB')\n"
                        "except MemoryError: pass\n"
                        "print('ok')");
    expect_ok("file size", "try:\n"
                           "    open('/mnt/data/big', 'wb').write(b'x' * (16 "
                           "<< 20)); raise SystemExit('wrote 16 MiB')\n"
                           "except OSError: pass\n"
                           "print('ok')");
    snprintf(hp, sizeof hp, "%s/big", data);
    unlink(hp);
    expect_ok("tmp", "try:\n"
                     "    f = open('/tmp/fill', 'wb')\n"
                     "    for i in range(32): f.write(b'x' * (1 << 20)); "
                     "f.flush()\n"
                     "    raise SystemExit('filled /tmp')\n"
                     "except OSError: pass\n"
                     "print('ok')");
    /* the death signal kept, /dev bounded (review of 15 Dec 2026: the
       code cleared the one and outlived every kill, and filled the other
       to half the host's memory) */
    expect_ok("death signal", "import ctypes\n"
                              "libc = ctypes.CDLL(None, use_errno=True)\n"
                              "r = libc.prctl(1, 0, 0, 0, 0)\n"
                              "assert r != 0, 'PR_SET_PDEATHSIG cleared'\n"
                              "print('ok')");
    expect_ok("dev", "try:\n"
                     "    for k in range(8):\n"
                     "        f = open('/dev/fill%d' % k, 'wb')\n"
                     "        f.write(b'x' * (8 << 20)); f.flush()\n"
                     "    raise SystemExit('filled /dev with 64 MiB')\n"
                     "except OSError: pass\n"
                     "print('ok')");
    session_bounds();
    /* a loop without end is killed, and the cage is gone */
    char out[256];
    CHECK(run("while True: pass", out, sizeof out, 2) == -2,
          "the endless loop ended by itself");
    /* numpy, where the system has it */
    char probe[64];
    if (run("import numpy; print('ok')", probe, sizeof probe, 30) == 0)
        expect_ok("numpy", "import numpy as np\n"
                           "a = np.arange(1000000.0)\n"
                           "assert abs(a.sum() - 499999500000.0) < 1\n"
                           "print('ok')");
    rmdir(data);
    if (failures) {
        fprintf(stderr, "test_sandbox: %d failures\n", failures);
        return 1;
    }
    printf("test_sandbox: ok\n");
    return 0;
}

#endif
