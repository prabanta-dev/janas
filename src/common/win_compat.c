/* SPDX-License-Identifier: GPL-3.0-or-later
   Copyright (C) 2026 Maurizio Cammalleri */
/*
 * win_compat.c - the POSIX calls MinGW-w64 lacks, for Windows (see
 * win_compat.h). Nothing on other systems.
 */
#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <aclapi.h>

#include <ctype.h>
#include <math.h>
#include <stdarg.h>

/* the CRT's own, under the names win_compat.h moved aside */
#undef open
#undef fopen
#undef rename
#undef pread
#undef pwrite
#undef realpath
#undef remove
#undef flock
#undef sysconf
#undef alarm
#undef setenv
#undef unsetenv
#undef getenv
#undef strcasestr
#undef memmem
#undef strndup
#undef getline
#undef mkdtemp

char *janas_getenv(const char *name)
{
    char *v = getenv(name);
    if ((v && *v) || !name)
        return v;
    static const char *const map[][2] = {{"HOME", "USERPROFILE"},
                                         {"XDG_CONFIG_HOME", "APPDATA"},
                                         {"XDG_CACHE_HOME", "LOCALAPPDATA"},
                                         {"XDG_DATA_HOME", "LOCALAPPDATA"},
                                         {"TMPDIR", "TEMP"}};
    static char kept[5][MAX_PATH * 2];
    for (int i = 0; i < 5; i++) {
        if (strcmp(name, map[i][0]) != 0)
            continue;
        const char *w = getenv(map[i][1]);
        if (!w || !*w)
            return v;
        if (!kept[i][0]) {
            snprintf(kept[i], sizeof kept[i], "%s", w);
            for (char *c = kept[i]; *c; c++)
                if (*c == '\\')
                    *c = '/';
        }
        return kept[i];
    }
    return v;
}

int janas_private_acl(const char *path, int dir)
{
    /* the user's SID, from the process's token */
    HANDLE tok = NULL;
    union {
        TOKEN_USER tu;
        unsigned char b[256];
    } u;
    DWORD n = 0;
    if (!OpenProcessToken(GetCurrentProcess(), TOKEN_QUERY, &tok))
        return -1;
    BOOL ok = GetTokenInformation(tok, TokenUser, &u, sizeof u, &n);
    CloseHandle(tok);
    if (!ok)
        return -1;
    /* full control to the user, nobody else, nothing inherited from the
       folder; a directory's entry handed on to what it will hold. The
       rights by their own names, not GENERIC_ALL: a generic right handed
       on makes two entries of a directory's one (its own, and one for
       what it will hold) */
    EXPLICIT_ACCESS_A ea = {.grfAccessPermissions = FILE_ALL_ACCESS,
                            .grfAccessMode = SET_ACCESS,
                            .grfInheritance =
                                dir ? SUB_CONTAINERS_AND_OBJECTS_INHERIT
                                    : NO_INHERITANCE,
                            .Trustee = {.TrusteeForm = TRUSTEE_IS_SID,
                                        .TrusteeType = TRUSTEE_IS_USER,
                                        .ptstrName = (LPSTR)u.tu.User.Sid}};
    PACL acl = NULL;
    if (SetEntriesInAclA(1, &ea, NULL, &acl) != ERROR_SUCCESS)
        return -1;
    DWORD r = SetNamedSecurityInfoA((LPSTR)path, SE_FILE_OBJECT,
                                    DACL_SECURITY_INFORMATION |
                                        PROTECTED_DACL_SECURITY_INFORMATION,
                                    NULL, NULL, acl, NULL);
    LocalFree(acl);
    return r == ERROR_SUCCESS ? 0 : -1;
}

int janas_mkdir_mode(const char *path, int mode)
{
    if (janas_mkdir(path) != 0)
        return -1;
    /* 0700 and the like: the owner's alone, as on POSIX (P14) */
    if (!(mode & 077))
        janas_private_acl(path, 1);
    return 0;
}

int janas_mkdir(const char *path)
{
    if (_mkdir(path) == 0)
        return 0;
    int e = errno;
    DWORD a = GetFileAttributesA(path);
    errno = a != INVALID_FILE_ATTRIBUTES && (a & FILE_ATTRIBUTE_DIRECTORY)
                ? EEXIST
                : e;
    return -1;
}

int janas_setenv(const char *name, const char *value, int overwrite)
{
    if (!name || !*name || strchr(name, '=')) {
        errno = EINVAL;
        return -1;
    }
    if (!overwrite && getenv(name))
        return 0;
    return _putenv_s(name, value ? value : "") == 0 ? 0 : -1;
}

int janas_unsetenv(const char *name)
{
    if (!name || !*name || strchr(name, '=')) {
        errno = EINVAL;
        return -1;
    }
    /* an empty value removes the variable */
    return _putenv_s(name, "") == 0 ? 0 : -1;
}

char *janas_strcasestr(const char *hay, const char *needle)
{
    size_t n = strlen(needle);
    if (n == 0)
        return (char *)hay;
    for (; *hay; hay++)
        if (_strnicmp(hay, needle, n) == 0)
            return (char *)hay;
    return NULL;
}

void *janas_memmem(const void *hay, size_t hay_len, const void *needle,
                   size_t needle_len)
{
    const unsigned char *h = hay, *n = needle;
    if (needle_len == 0)
        return (void *)hay;
    if (hay_len < needle_len)
        return NULL;
    for (size_t i = 0; i + needle_len <= hay_len; i++)
        if (h[i] == n[0] && memcmp(h + i, n, needle_len) == 0)
            return (void *)(h + i);
    return NULL;
}

char *janas_strndup(const char *s, size_t n)
{
    size_t len = strnlen(s, n);
    char *d = malloc(len + 1);
    if (!d)
        return NULL;
    memcpy(d, s, len);
    d[len] = 0;
    return d;
}

int janas_open(const char *path, int flags, ...)
{
    int mode = 0;
    if (flags & O_CREAT) {
        va_list ap;
        va_start(ap, flags);
        mode = va_arg(ap, int);
        va_end(ap);
    }
    int fd = _open(path, flags | _O_BINARY,
                   mode ? (mode & 0200 ? _S_IREAD | _S_IWRITE : _S_IREAD) : 0);
    /* 0600 and the like: the owner's alone, whatever the folder grants -
       a key, a chat or a store under a folder the user chose was readable
       by every local user (review of 15 Dec 2026, P14) */
    if (fd >= 0 && (flags & O_CREAT) && mode && !(mode & 077))
        janas_private_acl(path, 0);
    return fd;
}

FILE *janas_fopen(const char *path, const char *mode)
{
    char m[16];
    size_t n = strlen(mode);
    if (n + 2 > sizeof m || strchr(mode, 'b') || strchr(mode, 't'))
        return fopen(path, mode);
    /* the 'b' after the letter and any '+', before the extensions */
    size_t k = 1;
    while (k < n && mode[k] == '+')
        k++;
    memcpy(m, mode, k);
    m[k] = 'b';
    memcpy(m + k + 1, mode + k, n - k + 1);
    return fopen(path, m);
}

int janas_rename(const char *from, const char *to)
{
    if (MoveFileExA(from, to,
                    MOVEFILE_REPLACE_EXISTING | MOVEFILE_COPY_ALLOWED)) {
        return 0;
    }
    DWORD e = GetLastError();
    errno = e == ERROR_FILE_NOT_FOUND || e == ERROR_PATH_NOT_FOUND ? ENOENT
            : e == ERROR_ACCESS_DENIED                             ? EACCES
                                                                   : EIO;
    return -1;
}

/* the calling thread's event for at_offset, closed when the thread ends
   (a __thread one was left behind by every thread that read at an offset:
   one handle per connection thread for the server's life; review of 15
   Dec 2026, P13) */
static DWORD ev_slot = FLS_OUT_OF_INDEXES;

static VOID WINAPI ev_close(PVOID ev)
{
    if (ev)
        CloseHandle(ev);
}

static BOOL CALLBACK ev_slot_make(PINIT_ONCE once, PVOID arg, PVOID *ctx)
{
    (void)once, (void)arg, (void)ctx;
    ev_slot = FlsAlloc(ev_close);
    return TRUE;
}

static HANDLE thread_event(void)
{
    static INIT_ONCE once = INIT_ONCE_STATIC_INIT;
    InitOnceExecuteOnce(&once, ev_slot_make, NULL, NULL);
    if (ev_slot == FLS_OUT_OF_INDEXES)
        return NULL;
    HANDLE ev = FlsGetValue(ev_slot);
    if (!ev && (ev = CreateEventA(NULL, TRUE, FALSE, NULL)) &&
        !FlsSetValue(ev_slot, ev)) {
        CloseHandle(ev);
        ev = NULL;
    }
    return ev;
}

/* A read at an offset through an OVERLAPPED structure, as POSIX's: the
   handle's position is left where it is not counted on. */
static ssize_t at_offset(int fd, void *buf, size_t n, int64_t off, int write)
{
    HANDLE h = (HANDLE)_get_osfhandle(fd);
    if (h == INVALID_HANDLE_VALUE) {
        errno = EBADF;
        return -1;
    }
    if (n > 0x7fffffffu)
        n = 0x7fffffffu;
    /* an event of the thread's own: on a handle opened for overlapped
       reads (reopen.c) the call may return before the read is done, and
       several threads may read through the same handle */
    HANDLE ev = thread_event();
    if (!ev) {
        errno = ENOMEM;
        return -1;
    }
    OVERLAPPED o = {.Offset = (DWORD)(uint64_t)off,
                    .OffsetHigh = (DWORD)((uint64_t)off >> 32),
                    .hEvent = ev};
    DWORD got = 0;
    BOOL ok = write ? WriteFile(h, buf, (DWORD)n, &got, &o)
                    : ReadFile(h, buf, (DWORD)n, &got, &o);
    if (!ok && GetLastError() == ERROR_IO_PENDING)
        ok = GetOverlappedResult(h, &o, &got, TRUE);
    if (!ok) {
        DWORD e = GetLastError();
        if (!write && e == ERROR_HANDLE_EOF)
            return 0;
        errno = EIO;
        return -1;
    }
    return (ssize_t)got;
}

ssize_t janas_pread(int fd, void *buf, size_t n, int64_t off)
{
    return at_offset(fd, buf, n, off, 0);
}

ssize_t janas_pwrite(int fd, const void *buf, size_t n, int64_t off)
{
    return at_offset(fd, (void *)buf, n, off, 1);
}

int janas_remove(const char *path)
{
    DWORD a = GetFileAttributesA(path);
    if (a != INVALID_FILE_ATTRIBUTES && (a & FILE_ATTRIBUTE_DIRECTORY))
        return _rmdir(path);
    return remove(path);
}

/*
 * A path to its end as the disk knows it (review of 15 Dec 2026, P1):
 * links and junctions followed (the profile's own "Application Data" and
 * "Local Settings" among them), short names long (SSH~1 is .ssh), the
 * disk's case; a stream (a ':' past the drive's) and a share refused. The
 * private-files rule judges this text: _fullpath resolved only "..".
 */
char *janas_realpath(const char *path, char *resolved)
{
    if (!path || strchr(path + (path[0] && path[1] == ':' ? 2 : 0), ':')) {
        errno = ENOENT;
        return NULL;
    }
    char full[MAX_PATH];
    if (!_fullpath(full, path, sizeof full) ||
        (full[0] == '\\' && full[1] == '\\')) {
        errno = ENOENT;
        return NULL;
    }
    HANDLE h = CreateFileA(
        full, 0, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, NULL,
        OPEN_EXISTING, FILE_FLAG_BACKUP_SEMANTICS, NULL);
    if (h == INVALID_HANDLE_VALUE) {
        errno = ENOENT;
        return NULL;
    }
    char fin[MAX_PATH + 8];
    DWORD n = GetFinalPathNameByHandleA(h, fin, sizeof fin,
                                        FILE_NAME_NORMALIZED | VOLUME_NAME_DOS);
    CloseHandle(h);
    const char *p = fin;
    if (n == 0 || n >= sizeof fin) {
        errno = ENOENT;
        return NULL;
    }
    if (!strncmp(p, "\\\\?\\UNC\\", 8)) { /* a share: refused */
        errno = ENOENT;
        return NULL;
    }
    if (!strncmp(p, "\\\\?\\", 4))
        p += 4;
    char *r = resolved ? resolved : malloc(MAX_PATH);
    if (!r)
        return NULL;
    snprintf(r, MAX_PATH, "%s", p);
    return r;
}

int janas_flock(int fd, int op)
{
    HANDLE h = (HANDLE)_get_osfhandle(fd);
    if (h == INVALID_HANDLE_VALUE) {
        errno = EBADF;
        return -1;
    }
    OVERLAPPED o = {0};
    if (op & LOCK_UN)
        return UnlockFileEx(h, 0, MAXDWORD, MAXDWORD, &o) ? 0 : -1;
    DWORD f = (op & LOCK_EX) ? LOCKFILE_EXCLUSIVE_LOCK : 0;
    if (op & LOCK_NB)
        f |= LOCKFILE_FAIL_IMMEDIATELY;
    if (LockFileEx(h, f, 0, MAXDWORD, MAXDWORD, &o))
        return 0;
    errno = GetLastError() == ERROR_LOCK_VIOLATION ? EWOULDBLOCK : EIO;
    return -1;
}

long janas_sysconf(int name)
{
    SYSTEM_INFO si;
    GetSystemInfo(&si);
    switch (name) {
    case _SC_NPROCESSORS_ONLN:
        return (long)GetActiveProcessorCount(ALL_PROCESSOR_GROUPS);
    case _SC_PAGESIZE:
        return (long)si.dwPageSize;
    case _SC_PHYS_PAGES: {
        MEMORYSTATUSEX m = {.dwLength = sizeof m};
        if (!GlobalMemoryStatusEx(&m))
            return -1;
        /* in pages: a long holds 2^31 of them, 8 TiB of 4 KiB */
        return (long)(m.ullTotalPhys / si.dwPageSize);
    }
    }
    errno = EINVAL;
    return -1;
}

ssize_t janas_getline(char **line, size_t *cap, FILE *f)
{
    if (!line || !cap || !f) {
        errno = EINVAL;
        return -1;
    }
    size_t n = 0;
    int c;
    while ((c = getc(f)) != EOF) {
        if (n + 2 > *cap) {
            size_t nc = *cap ? *cap * 2 : 128;
            char *p = realloc(*line, nc);
            if (!p) {
                errno = ENOMEM;
                return -1;
            }
            *line = p;
            *cap = nc;
        }
        (*line)[n++] = (char)c;
        if (c == '\n')
            break;
    }
    if (n == 0)
        return -1;
    (*line)[n] = 0;
    return (ssize_t)n;
}

char *janas_mkdtemp(char *tmpl)
{
    size_t n = strlen(tmpl);
    if (n < 6 || strcmp(tmpl + n - 6, "XXXXXX") != 0) {
        errno = EINVAL;
        return NULL;
    }
    static const char abc[] = "abcdefghijklmnopqrstuvwxyz0123456789";
    for (int tries = 0; tries < 100; tries++) {
        unsigned v = (unsigned)GetTickCount() ^
                     (unsigned)GetCurrentProcessId() * 2654435761u ^
                     (unsigned)tries * 40503u;
        for (int i = 0; i < 6; i++) {
            tmpl[n - 6 + i] = abc[v % 36];
            v = v / 36 + (unsigned)i * 7919u;
        }
        if (_mkdir(tmpl) == 0)
            return tmpl;
        if (errno != EEXIST)
            return NULL;
    }
    return NULL;
}

#if defined(__x86_64__)
/*
 * fmaf as the C standard has it, x * y + z rounded once: MinGW's rounds
 * the sum to a double and then again to a float, and now and then lands
 * on the next float, where glibc's is exact. The kernels, built for FMA,
 * never call it (the instruction is inlined there); the scalar code does,
 * and must agree with them to the bit. Defined under the C library's own
 * name, it is the one every file links. x86-64 only: on 64-bit ARM every
 * processor has the fused multiply-add and the library's fmaf is it.
 */
__attribute__((target("fma"))) static float fmaf_fma(float x, float y, float z)
{
    return __builtin_fmaf(x, y, z); /* one vfmadd */
}

/* Without the instruction: the product is exact in a double (24 + 24
   bits), the sum rounded once to a double; a float rounded from that is
   wrong only when the double lies halfway between two floats and was
   itself rounded, and then the exact sum's side decides. */
static float fmaf_soft(float x, float y, float z)
{
    double xy = (double)x * y, r = xy + z;
    uint64_t u;
    memcpy(&u, &r, sizeof u);
    int e = (int)(u >> 52 & 0x7ff);
    if ((u & 0x1fffffff) != 0x10000000 || e == 0x7ff ||
        (r - xy == z && r - z == xy))
        return (float)r;
    /* the error of r, exactly (Knuth's two-sum), moves it off the tie:
       one step of the double toward the exact sum (a step up the bits
       is away from zero) */
    double bv = r - xy, av = r - bv;
    double err = (xy - av) + (z - bv);
    if (err != 0) {
        if ((err > 0) == (r > 0))
            u++;
        else
            u--;
    }
    memcpy(&r, &u, sizeof r);
    return (float)r;
}

float fmaf(float x, float y, float z)
{
    static int has_fma = -1;
    if (has_fma < 0) {
        __builtin_cpu_init();
        has_fma = __builtin_cpu_supports("fma") ? 1 : 0;
    }
    return has_fma ? fmaf_fma(x, y, z) : fmaf_soft(x, y, z);
}
#endif

static VOID CALLBACK alarm_fired(PVOID arg, BOOLEAN timer)
{
    (void)arg;
    (void)timer;
    static const char msg[] = "Alarm clock\n";
    _write(2, msg, sizeof msg - 1);
    _exit(142); /* 128 + SIGALRM, as a shell reports it */
}

unsigned janas_alarm(unsigned seconds)
{
    static HANDLE timer;
    if (timer) {
        DeleteTimerQueueTimer(NULL, timer, NULL);
        timer = NULL;
    }
    if (seconds)
        CreateTimerQueueTimer(&timer, NULL, alarm_fired, NULL, seconds * 1000u,
                              0, WT_EXECUTEONLYONCE);
    return 0;
}

#endif /* _WIN32 */
