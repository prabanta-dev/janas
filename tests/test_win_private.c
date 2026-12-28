/* SPDX-License-Identifier: GPL-3.0-or-later
   Copyright (C) 2026 Maurizio Cammalleri */
/*
 * test_win_private.c - files and folders made with an owner-only mode on
 * Windows (review of 15 Dec 2026, P14): a file opened with O_CREAT and
 * 0600, a folder made with 0700, each with an access list of its own -
 * protected from the folder's, every entry the user's. A mode of 0644
 * keeps what the folder hands on. Windows only, and not under wine,
 * which takes access lists and keeps none.
 */
#include <stdio.h>
#ifndef _WIN32
int main(void)
{
    printf("test_win_private: skipped, written for Windows\n");
    return 0;
}
#else
#include <fcntl.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#include <windows.h>
#include <aclapi.h>

#include "common/win_compat.h"

/* 1 when path's access list is protected and every entry of it allows
   this user and no one else (a folder may hold two: its own, and one for
   what it will hold); say: what was found printed when it is not so */
static int owner_only(const char *path, int say)
{
    HANDLE tok = NULL;
    union {
        TOKEN_USER tu;
        unsigned char b[256];
    } u;
    DWORD n = 0;
    if (!OpenProcessToken(GetCurrentProcess(), TOKEN_QUERY, &tok))
        return -1;
    BOOL got = GetTokenInformation(tok, TokenUser, &u, sizeof u, &n);
    CloseHandle(tok);
    PACL acl = NULL;
    PSECURITY_DESCRIPTOR sd = NULL;
    if (!got || GetNamedSecurityInfoA((LPSTR)path, SE_FILE_OBJECT,
                                      DACL_SECURITY_INFORMATION, NULL, NULL,
                                      &acl, NULL, &sd) != ERROR_SUCCESS)
        return -1;
    SECURITY_DESCRIPTOR_CONTROL ctl = 0;
    DWORD rev = 0;
    GetSecurityDescriptorControl(sd, &ctl, &rev);
    int mine = acl && acl->AceCount >= 1 && (ctl & SE_DACL_PROTECTED);
    for (DWORD i = 0; mine && i < acl->AceCount; i++) {
        ACCESS_ALLOWED_ACE *ace = NULL;
        if (!GetAce(acl, i, (LPVOID *)&ace) ||
            ace->Header.AceType != ACCESS_ALLOWED_ACE_TYPE ||
            !EqualSid((PSID)&ace->SidStart, u.tu.User.Sid))
            mine = 0;
    }
    if (!mine && acl && say)
        printf("  %s: %lu entries, %sprotected\n", path,
               (unsigned long)acl->AceCount,
               (ctl & SE_DACL_PROTECTED) ? "" : "not ");
    LocalFree(sd);
    return mine;
}

int main(void)
{
    /* wine takes an access list and keeps none: nothing to see there */
    HMODULE nt = GetModuleHandleA("ntdll.dll");
    if (nt && GetProcAddress(nt, "wine_get_version")) {
        printf("test_win_private: skipped under wine (it keeps no access "
               "lists)\n");
        return 0;
    }
    char dir[4096], file[4200], open_[4200];
    const char *t = getenv("TEMP");
    snprintf(dir, sizeof dir, "%s\\janas-test-private-%lu", t ? t : ".",
             (unsigned long)GetCurrentProcessId());
    int fail = 0;
    if (mkdir(dir, 0700) != 0) {
        printf("FAIL: no folder %s\n", dir);
        return 1;
    }
    if (owner_only(dir, 1) != 1)
        printf("FAIL: a 0700 folder open to others\n"), fail = 1;
    snprintf(file, sizeof file, "%s\\key", dir);
    int fd = open(file, O_WRONLY | O_CREAT | O_EXCL, 0600);
    if (fd < 0 || owner_only(file, 1) != 1)
        printf("FAIL: a 0600 file open to others\n"), fail = 1;
    if (fd >= 0)
        close(fd);
    snprintf(open_, sizeof open_, "%s\\shared", dir);
    fd = open(open_, O_WRONLY | O_CREAT | O_EXCL, 0644);
    if (fd < 0 || owner_only(open_, 0) == 1)
        printf("FAIL: a 0644 file made private\n"), fail = 1;
    if (fd >= 0)
        close(fd);
    remove(file);
    remove(open_);
    remove(dir);
    printf("test_win_private: %s\n", fail ? "FAIL" : "ok");
    return fail;
}
#endif
