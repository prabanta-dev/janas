/* SPDX-License-Identifier: GPL-3.0-or-later
   Copyright (C) 2026 Maurizio Cammalleri */
/*
 * markdown.h - the marks a model writes, shown instead of printed.
 *
 * Models mark their replies up: **bold**, `code`, fenced blocks, headings,
 * bullets. Printed as they come the marks are noise; dropped, the reply
 * loses what they meant - a block of code is worth telling from prose. So
 * they are read and turned into what the terminal can do.
 *
 * The text arrives a piece at a time and a mark can be cut in half by the
 * end of a piece, so a few bytes are held back until they are either a mark
 * or ordinary text. What is held is never lost: the end of the reply flushes
 * it.
 *
 * An underscore is italic only where a word begins or ends, never inside
 * one, and only alone. In a conversation about code snake_case is
 * everywhere, and so are __init__ and friends: a renderer that treats every
 * _ as italic turns half of it into slanted nonsense. So a_b stays text, and
 * so does any run of two or more; _this_ and **_this_** are marks.
 */
#ifndef JANAS_CHAT_MARKDOWN_H
#define JANAS_CHAT_MARKDOWN_H

#include <string.h>

#include "term.h"
#include "tex.h"

#define T_ITAL(t) ((t)->colour ? "\033[3m" : "")
#define T_NOBOLD(t) ((t)->colour ? "\033[22m" : "")
#define T_NOITAL(t) ((t)->colour ? "\033[23m" : "")
#define T_CODE(t) ((t)->colour ? "\033[38;5;109m" : "") /* as a command */

struct janas_md {
    struct janas_term *t;
    const char *base; /* the colour the reply is written in */
    int on;           /* marks are read, not printed */
    int fence;        /* inside a fenced block */
    int fence_info;   /* swallowing the language written after the fence */
    int bold, ital, mono;
    int bol;      /* the next byte starts a line */
    int pend_bol; /* what is held back was at the start of one */
    char last;    /* the last byte of text let through */
    int heading;  /* bold until the end of this line */
    char pend[8]; /* bytes held back: they may yet be a mark */
    int pn;
    /*
     * The spaces a line begins with, held until it is known whether a fence
     * opens after them. A fence that opens is swallowed whole, its line with
     * it, and a model that puts a code block inside a numbered list indents
     * it: printed, that indent stayed behind on a line whose end had been
     * swallowed, and the first line of code came out with its own indent
     * added to it.
     */
    char indent[16];
    int in;
    /*
     * A formula between dollars, held until its closing dollar: then
     * written as Unicode (tex.h) when it is plainly one, or as it came -
     * "$5 and $10" is money. A line's end, or a formula too long to be
     * one, lets it out as it came.
     */
    int math;     /* 1: after $, 2: after $$ */
    int math_end; /* $$...: one closing dollar seen */
    char tex[192];
    int tn;
};

static void md_init(struct janas_md *m, struct janas_term *t, int on)
{
    memset(m, 0, sizeof(*m));
    m->t = t;
    m->on = on;
    m->base = "";
    m->bol = 1;
}

/* The colour the text goes back to when a mark ends. */
static void md_plain(struct janas_md *m)
{
    term_printf(m->t, "%s%s", m->t->colour ? "\033[39m" : "", m->base);
}

static void md_flush_indent(struct janas_md *m)
{
    if (m->in) {
        term_write(m->t, m->indent, (size_t)m->in);
        m->in = 0;
    }
}

static void md_flush_pend(struct janas_md *m)
{
    md_flush_indent(m);
    if (m->pn) {
        term_write(m->t, m->pend, (size_t)m->pn);
        m->pn = 0;
    }
}

/* Where a line ends, whatever was open on it closes. */
static void md_end_line(struct janas_md *m)
{
    if (m->heading) {
        term_printf(m->t, "%s", T_NOBOLD(m->t));
        m->heading = 0;
    }
    if (m->ital) {
        term_printf(m->t, "%s", T_NOITAL(m->t));
        m->ital = 0;
    }
    if (m->bold) {
        term_printf(m->t, "%s", T_NOBOLD(m->t));
        m->bold = 0;
    }
    if (m->mono) {
        md_plain(m);
        m->mono = 0;
    }
}

/*
 * One byte through the machine. Returns the bytes it wants held back: the
 * caller passes them again with what follows.
 */
static void md_byte(struct janas_md *m, char c);

static int md_alnum(char c);

/* what was held as a formula, let out as it came, then c */
static void md_math_raw(struct janas_md *m, char c)
{
    md_byte(m, '$');
    if (m->math == 2)
        md_byte(m, '$');
    for (int i = 0; i < m->tn; i++)
        md_byte(m, m->tex[i]);
    if (m->math_end)
        md_byte(m, '$');
    m->math = m->math_end = m->tn = 0;
    if (c)
        md_byte(m, c);
}

/* a formula, plainly one: a backslash, ^, _, braces or = in it, no space
   at its edges */
static int md_math_is(const char *s, int n)
{
    if (n < 1 || s[0] == ' ' || s[n - 1] == ' ')
        return 0;
    for (int i = 0; i < n; i++)
        if (strchr("\\^_{}=", s[i]))
            return 1;
    return 0;
}

static void md_math_done(struct janas_md *m)
{
    if (m->math == 1 && !md_math_is(m->tex, m->tn)) {
        m->math_end = 1;
        md_math_raw(m, 0);
        return;
    }
    char b[640];
    struct tex_out o = {b, 0, sizeof b};
    b[0] = 0;
    tex_conv(m->tex, (size_t)m->tn, &o);
    m->math = m->math_end = m->tn = 0;
    md_flush_pend(m);
    if (o.n) {
        term_write(m->t, b, o.n);
        m->last = b[o.n - 1];
        m->bol = 0;
    }
}

/* one byte, a formula's dollars read before the marks */
static void md_feed(struct janas_md *m, char c)
{
    if (m->math) {
        if (m->math == 2 && m->math_end) {
            if (c == '$')
                return md_math_done(m);
            m->math_end = 0; /* one dollar inside: kept */
            if (m->tn < (int)sizeof m->tex - 1)
                m->tex[m->tn++] = '$';
        }
        if (c == '$' && m->math == 1 && m->tn == 0) {
            m->math = 2; /* $$: a formula of its own */
            return;
        }
        if (c == '$') {
            if (m->math == 2)
                m->math_end = 1;
            else
                md_math_done(m);
            return;
        }
        if (!c || (c == '\n' && m->math == 1) ||
            m->tn >= (int)sizeof m->tex - 1 ||
            (m->math == 1 && m->tn == 0 && c == ' '))
            return md_math_raw(m, c);
        m->tex[m->tn++] = c == '\n' ? ' ' : c;
        return;
    }
    if (c == '$' && !m->fence && !m->mono && !m->fence_info && !m->pn &&
        !md_alnum(m->last) && m->last != '\\' && m->last != '$') {
        m->math = 1;
        return;
    }
    md_byte(m, c);
}

static void md_write(struct janas_md *m, const char *s, size_t n)
{
    if (!m->on) {
        term_write(m->t, s, n);
        return;
    }
    term_hold(m->t); /* the piece drawn once, not a byte at a time (C6) */
    for (size_t i = 0; i < n; i++)
        md_feed(m, s[i]);
    term_release(m->t);
}

/* The reply is over. What was held back is decided as if the text ended
   there: a mark that closes is closed, not printed - a reply that ends in
   **bold** or `code` showed the last two stars or the last backtick. */
static void md_end_held(struct janas_md *m);

static void md_end(struct janas_md *m)
{
    if (!m->on)
        return;
    term_hold(m->t);
    md_end_held(m);
    term_release(m->t);
}

static void md_end_held(struct janas_md *m)
{
    if (m->math)
        md_math_raw(m, 0); /* an open formula: as it came */
    if (m->pn)
        md_byte(m, 0); /* 0: the end, decided but never printed */
    md_flush_indent(m);
    md_end_line(m);
    if (m->fence) {
        md_plain(m);
        m->fence = 0;
    }
}

static int md_alnum(char c)
{
    return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'z') ||
           (c >= 'A' && c <= 'Z');
}

static void md_byte(struct janas_md *m, char c)
{
    struct janas_term *t = m->t;
    if (c == '\n' && m->fence_info) { /* the rest of the fence line goes */
        m->fence_info = 0;
        m->bol = 1;
        m->last = 0;
        return;
    }
    if (m->fence_info)
        return;
    /*
     * What is being held is decided first, the newline included: a mark
     * that closes at the end of a line - and ** at the end of a line is
     * where a model puts most of them - arrives with the newline behind
     * it, and reading the newline first printed the two stars as text.
     */
    /* what is being held: decide it now that one more byte is known */
    if (m->pn) {
        m->pend[m->pn++] = c;
        if (m->pend[0] == '`') {
            if (m->pn == 2 && c == '`')
                return;                   /* two: it may still be three */
            if (m->pn == 3 && c == '`') { /* a fence */
                m->pn = 0;
                m->in = 0; /* the fence's own indent goes with it */
                m->fence = !m->fence;
                if (m->fence) {
                    term_printf(t, "%s", T_CODE(t));
                    m->fence_info = 1; /* the language named after it */
                } else
                    md_plain(m);
                return;
            }
            /* one or two backticks and then something else */
            int ticks = m->pn - 1;
            char last = c;
            m->pn = 0;
            for (int k = 0; k < ticks; k++) {
                m->mono = !m->mono;
                if (m->mono)
                    term_printf(t, "%s", T_CODE(t));
                else
                    md_plain(m);
            }
            if (last)
                md_byte(m, last);
            return;
        }
        if (m->pend[0] == '_') { /* see the comment at the top */
            m->pn = 0;
            if (c == '_') { /* a run of them: text, all of it */
                term_write(t, "__", 2);
                m->last = '_';
                return;
            }
            int opens = !m->ital && c && c != ' ' && c != '\t' && c != '\n' &&
                        !md_alnum(m->last);
            int closes = m->ital && m->last && m->last != ' ' &&
                         m->last != '\t' && !md_alnum(c);
            if (opens || closes) {
                m->ital = opens;
                term_printf(t, "%s", opens ? T_ITAL(t) : T_NOITAL(t));
            } else {
                term_write(t, "_", 1);
                m->last = '_';
            }
            if (c)
                md_byte(m, c);
            return;
        }
        if (m->pend[0] == '*') {
            if (m->pend_bol && m->pn == 2 && c == ' ') { /* a bullet */
                m->pn = 0;
                term_write(t, "\342\200\242 ", strlen("\342\200\242 "));
                return;
            }
            if (m->pn == 2 && c == '*')
                return; /* two stars: what follows says what they are */
            /*
             * A mark is attached to the text it marks: it opens only when
             * something follows it and closes only when something came
             * before. Without that rule a lone star in the prose - 2*3, a
             * footnote - turned the rest of the line slanted.
             */
            int stars = m->pn - 1;
            /* and never inside a word: 2*3 is a product, not emphasis,
               and a model writing prose about code writes it often */
            int opens = c && c != ' ' && c != '\t' && !md_alnum(m->last);
            int closes = m->last && m->last != ' ' && m->last != '\t';
            m->pn = 0;
            int *flag = stars == 2 ? &m->bold : &m->ital;
            if (!*flag && opens) {
                *flag = 1;
                term_printf(t, "%s", stars == 2 ? T_BOLD(t) : T_ITAL(t));
            } else if (*flag && closes) {
                *flag = 0;
                term_printf(t, "%s", stars == 2 ? T_NOBOLD(t) : T_NOITAL(t));
            } else { /* not a mark after all: the stars are text */
                for (int k = 0; k < stars; k++)
                    term_write(t, "*", 1);
                m->last = '*';
            }
            if (c)
                md_byte(m, c);
            return;
        }
        if (m->pend[0] == '#') { /* a heading, or a hash in the text */
            if (c == '#' && m->pn < 7)
                return;
            int hashes = m->pn - 1;
            m->pn = 0;
            if (c == ' ') {
                m->heading = 1;
                term_printf(t, "%s", T_BOLD(t));
                return;
            }
            term_write(t, "#######", (size_t)hashes); /* all of them */
            if (c)
                md_byte(m, c);
            return;
        }
        if (m->pend[0] == '-' || m->pend[0] == '+') { /* a bullet */
            char lead = m->pend[0];
            m->pn = 0;
            if (c == ' ') {
                term_write(t, "• ", strlen("• "));
                return;
            }
            term_write(t, &lead, 1);
            if (c)
                md_byte(m, c);
            return;
        }
        md_flush_pend(m);
        if (!c)
            return;
    }
    if (c == '\n') {
        md_end_line(m);
        m->in = 0; /* spaces at the end of a line are not worth keeping */
        term_write(t, "\n", 1);
        m->bol = 1;
        m->last = 0;
        return;
    }
    if (m->fence) { /* inside a block only the closing fence is a mark */
        if (m->bol && c == '`') {
            m->pend[m->pn++] = c;
            m->pend_bol = 1;
            m->bol = 0;
            return;
        }
        /*
         * Spaces do not end the start of a line, here as everywhere else.
         * A model that puts a code block inside a numbered list indents the
         * fence that closes it, and closing only on a backtick in the first
         * column left the rest of the reply inside the block: its stars and
         * its bullets came out as written, because inside a block nothing
         * else is a mark.
         */
        if (c == ' ' || c == '\t') {
            if (m->bol && m->in < (int)sizeof(m->indent)) {
                m->indent[m->in++] = c;
                m->last = c;
                return;
            }
        } else
            m->bol = 0;
        md_flush_indent(m);
        m->last = c;
        term_write(t, &c, 1);
        return;
    }
    if (m->bol && (c == '#' || c == '-' || c == '+' || c == '*')) {
        md_flush_indent(m); /* only a fence may still swallow its indent */
        m->pend[m->pn++] = c;
        m->pend_bol = 1;
        m->bol = 0;
        return;
    }
    if (c == '*' || c == '`' || (c == '_' && m->last != '_')) {
        if (c != '`')
            md_flush_indent(m);
        m->pend[m->pn++] = c;
        m->pend_bol = 0;
        m->bol = 0;
        return;
    }
    if (c == ' ' || c == '\t') {
        if (m->bol && m->in < (int)sizeof(m->indent)) {
            m->indent[m->in++] = c; /* it may be a fence's indent */
            m->last = c;
            return;
        }
    } else
        m->bol = 0;
    md_flush_indent(m);
    m->last = c;
    term_write(t, &c, 1);
}

#endif
