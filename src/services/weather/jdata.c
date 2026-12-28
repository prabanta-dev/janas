/* SPDX-License-Identifier: GPL-3.0-or-later
   Copyright (C) 2026 Maurizio Cammalleri */
/*
 * jdata.c - the members of the data janas-weather hands to its layouts:
 * strings escaped, numbers only when finite, times and dates checked, so
 * that a source's null, 1e999 or odd date cannot make the data something
 * other than JSON (review of 15 Dec 2026, X1). Points checked too (X5).
 */
#define _GNU_SOURCE /* timegm */
#include <math.h>
#include <stdio.h>
#include <string.h>
#include <time.h>

#include "llm/json.h"
#include "weather.h"

void wx_jstr(struct janas_buf *b, const char *key, const char *v)
{
    janas_buf_printf(b, ", \"%s\": ", key);
    janas_json_write_str(b, v, strlen(v));
}

/* a number, when there is one */
void wx_jnum(struct janas_buf *b, const char *key, double v, int decimals)
{
    if (isfinite(v))
        janas_buf_printf(b, ", \"%s\": %.*f", key, decimals, v);
}

int wx_point_ok(double lat, double lon)
{
    return isfinite(lat) && isfinite(lon) && fabs(lat) <= 90 &&
           fabs(lon) <= 180;
}

int wx_code_of(double v)
{
    return v >= 0 && v <= 99 && v == floor(v) ? (int)v : -1;
}

void wx_jval(struct janas_buf *b, double v, int decimals)
{
    if (isfinite(v))
        janas_buf_printf(b, "%.*f", decimals, v);
    else
        janas_buf_puts(b, "null");
}

void wx_jtime(struct janas_buf *b, const char *iso)
{
    const char *T = strchr(iso, 'T');
    const char *hm = T ? T + 1 : iso;
    janas_buf_puts(b, "\"time\": ");
    janas_json_write_str(b, hm, strnlen(hm, 5));
}

/* "2026-10-02": its weekday (0 Sunday), day and month */
void wx_jdate(struct janas_buf *b, const char *date)
{
    struct tm tm = {0};
    /* a date that does not scan, or out of 1970-2100: written as it came,
       a member all the same (nothing, and the next member began with a
       comma; X1) */
    if (sscanf(date, "%d-%d-%d", &tm.tm_year, &tm.tm_mon, &tm.tm_mday) != 3 ||
        tm.tm_year < 1970 || tm.tm_year > 2100 || tm.tm_mon < 1 ||
        tm.tm_mon > 12 || tm.tm_mday < 1 || tm.tm_mday > 31) {
        janas_buf_puts(b, "\"date\": ");
        janas_json_write_str(b, date, strnlen(date, 32));
        return;
    }
    int day = tm.tm_mday, mon = tm.tm_mon;
    tm.tm_year -= 1900;
    tm.tm_mon -= 1;
    tm.tm_hour = 12;
    time_t t = timegm(&tm);
    struct tm g;
    gmtime_r(&t, &g);
    janas_buf_printf(b, "\"wd\": %d, \"day\": %d, \"mon\": %d", g.tm_wday, day,
                     mon);
}
