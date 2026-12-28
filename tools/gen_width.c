/* SPDX-License-Identifier: GPL-3.0-or-later
   Copyright (C) 2026 Maurizio Cammalleri */
/*
 * gen_width.c - generates src/chat/term_width.h: the code points a
 * terminal draws in two columns and those it draws in none, for
 * janas-chat's layout (src/chat/term.h term_char_cols). The chat asked
 * the C library's wcwidth(), which answers only where wchar_t is Unicode
 * and says so (__STDC_ISO_10646__): macOS does not, every ideogram counted
 * one column there, and a reply in Japanese was redrawn over the wrong
 * lines (issue #105); Windows has no wcwidth() at all.
 *
 * Two columns: East_Asian_Width W or F (EastAsianWidth.txt), and the
 * ranges that file gives to code points not yet assigned (its header: the
 * CJK blocks and planes 2 and 3). None: the non-spacing and enclosing
 * marks (Mn, Me), the format characters (Cf) but the soft hyphen and the
 * signs drawn before an Arabic or Syriac number, the zero
 * width space, and the Hangul medial vowels and final consonants that
 * join the syllable before them. Everything else one.
 *
 * It reads the Unicode Character Database, as tools/gen_unicode.c does
 * (/usr/share/unicode on Debian and its kin).
 *
 * Usage: gen_width <ucd-directory> > src/chat/term_width.h
 */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define N_CP 0x110000

/* each code point's columns: 0, 1 or 2 */
static uint8_t cols[N_CP];

static FILE *open_in(const char *dir, const char *name)
{
    char path[4096];
    snprintf(path, sizeof path, "%s/%s", dir, name);
    FILE *f = fopen(path, "r");
    if (!f)
        perror(path);
    return f;
}

static void fill(long a, long b, uint8_t v)
{
    for (long cp = a; cp <= b && cp < N_CP; cp++)
        cols[cp] = v;
}

/* The wide ones: lines "4E00..9FFF ; W # ..." of EastAsianWidth.txt. */
static int read_wide(const char *dir)
{
    FILE *f = open_in(dir, "EastAsianWidth.txt");
    if (!f)
        return -1;
    /* the file's defaults for what is not assigned yet */
    fill(0x3400, 0x4DBF, 2);
    fill(0x4E00, 0x9FFF, 2);
    fill(0xF900, 0xFAFF, 2);
    fill(0x20000, 0x2FFFD, 2);
    fill(0x30000, 0x3FFFD, 2);
    char line[1024];
    long lines = 0;
    while (fgets(line, sizeof line, f)) {
        if (line[0] == '#' || line[0] == '\n')
            continue;
        char *end;
        long a = strtol(line, &end, 16), b = a;
        if (end[0] == '.' && end[1] == '.')
            b = strtol(end + 2, &end, 16);
        char *semi = strchr(end, ';');
        if (!semi || a < 0 || b < a || b >= N_CP) {
            fprintf(stderr, "EastAsianWidth.txt: bad line: %s", line);
            fclose(f);
            return -1;
        }
        semi++;
        while (*semi == ' ')
            semi++;
        int wide = (semi[0] == 'W' || semi[0] == 'F') &&
                   (semi[1] == ' ' || semi[1] == '#' || semi[1] == '\n');
        fill(a, b, wide ? 2 : 1);
        lines++;
    }
    fclose(f);
    if (lines == 0) {
        fprintf(stderr, "EastAsianWidth.txt: empty\n");
        return -1;
    }
    return 0;
}

/* The ones of no column: general categories Mn, Me and Cf of
   UnicodeData.txt (its third field), ranges given as First> and Last>. */
static int read_zero(const char *dir)
{
    FILE *f = open_in(dir, "UnicodeData.txt");
    if (!f)
        return -1;
    char line[1024];
    long first = -1, lines = 0;
    while (fgets(line, sizeof line, f)) {
        char *name = strchr(line, ';');
        char *cat = name ? strchr(name + 1, ';') : NULL;
        char *end;
        long cp = strtol(line, &end, 16);
        if (!cat || end != name || cp < 0 || cp >= N_CP) {
            fprintf(stderr, "UnicodeData.txt: bad line: %s", line);
            fclose(f);
            return -1;
        }
        int zero = !strncmp(cat + 1, "Mn;", 3) || !strncmp(cat + 1, "Me;", 3) ||
                   !strncmp(cat + 1, "Cf;", 3);
        size_t name_n = (size_t)(cat - name - 1);
        long from = cp;
        if (name_n >= 7 && !memcmp(cat - 7, ", Last>", 7) && first >= 0)
            from = first;
        first = name_n >= 8 && !memcmp(cat - 8, ", First>", 8) ? cp : -1;
        if (zero)
            fill(from, cp, 0);
        lines++;
    }
    fclose(f);
    if (lines == 0) {
        fprintf(stderr, "UnicodeData.txt: empty\n");
        return -1;
    }
    cols[0x00AD] = 1; /* the soft hyphen, drawn where it breaks */
    /* the Arabic and Syriac signs that span the number after them
       (Prepended_Concatenation_Mark): format characters, but drawn */
    fill(0x0600, 0x0605, 1);
    cols[0x06DD] = cols[0x070F] = cols[0x08E2] = 1;
    fill(0x0890, 0x0891, 1);
    cols[0x200B] = 0;        /* the zero width space */
    fill(0x1160, 0x11FF, 0); /* Hangul's medials and finals */
    fill(0xD7B0, 0xD7FF, 0); /* and their extension */
    return 0;
}

/* The version from "# EastAsianWidth-15.1.0.txt". */
static int read_version(const char *dir, char *out, size_t out_n)
{
    FILE *f = open_in(dir, "EastAsianWidth.txt");
    if (!f)
        return -1;
    char line[256];
    int ok = fgets(line, sizeof line, f) != NULL;
    fclose(f);
    char *dash = ok ? strchr(line, '-') : NULL;
    char *dot = dash ? strstr(dash, ".txt") : NULL;
    if (!dot || (size_t)(dot - dash) > out_n) {
        fprintf(stderr, "EastAsianWidth.txt: no version in its first line\n");
        return -1;
    }
    memcpy(out, dash + 1, (size_t)(dot - dash - 1));
    out[dot - dash - 1] = 0;
    return 0;
}

/* The ranges of the code points of v columns, from 0x80 on: ASCII is the
   chat's own business. */
static void emit(const char *name, uint8_t v)
{
    printf("static const uint32_t %s[][2] = {\n", name);
    int n = 0;
    for (long cp = 0x80; cp < N_CP;) {
        if (cols[cp] != v) {
            cp++;
            continue;
        }
        long b = cp;
        while (b + 1 < N_CP && cols[b + 1] == v)
            b++;
        printf("%s{0x%lX, 0x%lX},", n % 4 ? " " : "    ", cp, b);
        if (++n % 4 == 0)
            printf("\n");
        cp = b + 1;
    }
    printf("%s};\n\n", n % 4 ? "\n" : "");
}

int main(int argc, char **argv)
{
    if (argc != 2) {
        fprintf(stderr, "usage: %s <ucd-directory> > term_width.h\n", argv[0]);
        return 2;
    }
    char version[32];
    memset(cols, 1, sizeof cols);
    if (read_version(argv[1], version, sizeof version) != 0 ||
        read_wide(argv[1]) != 0 || read_zero(argv[1]) != 0)
        return 1;
    printf("/* SPDX-License-Identifier: GPL-3.0-or-later\n"
           "   Copyright (C) 2026 Maurizio Cammalleri */\n"
           "/* Generated by tools/gen_width.c from Unicode %s. Do not edit. "
           "*/\n"
           "/* term_width.h - the code points a terminal draws in two "
           "columns\n"
           "   (TERM_WIDE) and in none (TERM_ZERO), in rising order, for\n"
           "   term.h's term_char_cols. */\n"
           "#ifndef JANAS_CHAT_TERM_WIDTH_H\n"
           "#define JANAS_CHAT_TERM_WIDTH_H\n\n"
           "#include <stdint.h>\n\n",
           version);
    emit("TERM_WIDE", 2);
    emit("TERM_ZERO", 0);
    printf("#endif\n");
    return 0;
}
