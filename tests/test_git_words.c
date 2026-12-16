/* SPDX-License-Identifier: GPL-3.0-or-later
   Copyright (C) 2026 Maurizio Cammalleri */
/*
 * test_git_words.c - janas-git's words() (src/services/git/write.c), git's
 * output cut for a commit, a pull, a push or a switch: longer than the
 * buffer (a hook's or a remote's messages), cut there, nothing past it
 * touched. It counted what snprintf would have written and zeroed the
 * spaces and line ends past the array (review of 15 Dec 2026). The rest of
 * janas-git is not linked: its helpers stubbed below.
 */
#include <stdarg.h>

#include "services/git/write.c"

int gt_run(const char *dir, const char *const *argv, int timeout_ms,
           struct janas_buf *out, struct janas_buf *err, char *why,
           size_t why_len)
{
    (void)dir, (void)argv, (void)timeout_ms, (void)out, (void)err, (void)why,
        (void)why_len;
    return -1;
}
int gt_repo_find(const char *q, char *top, size_t cap, char *why,
                 size_t why_len)
{
    (void)q, (void)top, (void)cap, (void)why, (void)why_len;
    return -1;
}
void gt_done_data(struct janas_buf *b, const char *top, const char *what,
                  const char *branch, const char *sha, const char *message,
                  const char *output)
{
    (void)b, (void)top, (void)what, (void)branch, (void)sha, (void)message,
        (void)output;
}
const char *gt_arg_str(const struct janas_json *args, const char *name)
{
    (void)args, (void)name;
    return NULL;
}
int gt_arg_bool(const struct janas_json *args, const char *name)
{
    (void)args, (void)name;
    return 0;
}
int gt_fail(struct janas_buf *b, const char *fmt, ...)
{
    (void)b, (void)fmt;
    return 1;
}
int gt_answer(struct janas_buf *b, const char *name, struct janas_buf *d,
              const char *layout, const char *brief)
{
    (void)b, (void)name, (void)d, (void)layout, (void)brief;
    return 0;
}
int gt_plain_arg(const char *s)
{
    (void)s;
    return 0;
}

int main(void)
{
    static struct {
        char to[OUTPUT_MAX];
        char after[8192];
    } w;
    memset(w.after, ' ', sizeof w.after);
    struct janas_buf err = {0}, out = {0};
    for (int i = 0; i < 400; i++)
        janas_buf_puts(&err, "remote: x \n");
    janas_buf_puts(&out, "done\n");
    words(w.to, sizeof w.to, &out, &err);
    int touched = 0;
    for (size_t i = 0; i < sizeof w.after; i++)
        touched |= w.after[i] != ' ';
    janas_buf_free(&err);
    janas_buf_free(&out);
    if (touched || strlen(w.to) >= sizeof w.to) {
        printf("FAIL: words past the buffer: %zu bytes, after it %s\n",
               strlen(w.to), touched ? "changed" : "as it was");
        return 1;
    }
    printf("test_git_words: ok\n");
    return 0;
}
