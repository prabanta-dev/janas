/* SPDX-License-Identifier: GPL-3.0-or-later
   Copyright (C) 2026 Maurizio Cammalleri */
/*
 * model_hw.c - what the machine a model runs on is made of, as the choices
 * of its calibration depend on it (model.h, janas_llm_model_hardware): the
 * processor and its cores, the memory, the GPU and the NPU with their
 * drivers. Kept per model in ~/.cache/janas/hardware.txt (each model's
 * choices are of the hardware of their time), so that a start on changed
 * hardware - a new GPU, a driver updated, memory added - can say what
 * changed and offer to measure again.
 */
#define _GNU_SOURCE
#include "model.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "common/npu.h"
#include "common/sysinfo.h"
#include "gpu.h"
#include "model_impl.h"
#include "tuner.h"

#define HW_LINES 4
static const char *const HW_KEYS[HW_LINES] = {"cpu", "memory", "gpu", "npu"};

/* the value of each line: "?" where not known on this start (a device
   left off by a setting is not a device gone) */
static void hw_values(const struct janas_llm_model *m, char v[HW_LINES][256])
{
    char cpu[128];
    janas_cpu_name(cpu, sizeof cpu);
    snprintf(v[0], 256,
             "%s, %d performance cores, %d threads on them, %d in "
             "all",
             cpu[0] ? cpu : "unknown", m->p_cores, m->p_threads,
             m->all_threads);
    snprintf(v[1], 256, "%.0f GiB",
             (double)janas_mem_total() / (1024.0 * 1024 * 1024));
    if (m->gpu) {
        /* its name, kind and driver: the report's words up to the
           vendor's numbers */
        const char *a = janas_gpu_about(m->gpu), *e = strstr(a, "; vendor");
        int n = e ? (int)(e - a) : (int)strlen(a);
        snprintf(v[2], 256, "%.*s", n > 250 ? 250 : n, a);
    } else
        snprintf(v[2], 256, "%s",
                 strstr(m->gpu_why, "JANAS_GPU") ? "?" : "none");
    if (m->npu) {
        snprintf(v[3], 256, "%s, driver %#x", janas_llm_model_npu_name(m),
                 (unsigned)janas_llm_model_npu_driver(m));
    } else
        snprintf(v[3], 256, "%s",
                 strstr(m->npu_why, "left off") ||
                         strstr(m->npu_why, "JANAS_NPU") ||
                         janas_npu_available() /* Level Zero: the last */
                     ? "?"
                     : "none");
}

static int hw_path(char *path, size_t len, int create)
{
    if (janas_cache_dir(path, len, create) != 0)
        return -1;
    strcat(path, "/hardware.txt");
    return 0;
}

/* the model a record is of: its name and its file's bytes, as the tuner's
   key has them - each model's choices were made on hardware of their own
   time (a driver updated, one model calibrated again: the others' choices
   are still the old hardware's) */
static void hw_model(const struct janas_llm_model *m, char *id, size_t len)
{
    char name[128] = "";
    janas_jns_meta_str(&m->j, "general.name", name, sizeof name);
    snprintf(id, len, "%s %llu", name, (unsigned long long)m->j.h.file_bytes);
}

/* the model's record, "" where it has none; 0, or -1 without one. A line
   is "<model>\t<key>: <value>". */
static int hw_read(const struct janas_llm_model *m, char v[HW_LINES][256])
{
    char path[1100], line[1024], id[256];
    hw_model(m, id, sizeof id);
    size_t il = strlen(id);
    int found = 0;
    for (int i = 0; i < HW_LINES; i++)
        v[i][0] = 0;
    if (hw_path(path, sizeof path, 0) != 0)
        return -1;
    FILE *f = fopen(path, "r");
    if (!f)
        return -1;
    while (fgets(line, sizeof line, f)) {
        line[strcspn(line, "\r\n")] = 0;
        if (strncmp(line, id, il) || line[il] != '\t')
            continue;
        const char *l = line + il + 1;
        for (int i = 0; i < HW_LINES; i++) {
            size_t k = strlen(HW_KEYS[i]);
            if (!strncmp(l, HW_KEYS[i], k) && l[k] == ':' && l[k + 1] == ' ') {
                snprintf(v[i], 256, "%s", l + k + 2);
                found = 1;
            }
        }
    }
    fclose(f);
    return found ? 0 : -1;
}

void janas_llm_model_hardware(const struct janas_llm_model *m, char *buf,
                              size_t len)
{
    char v[HW_LINES][256];
    hw_values(m, v);
    size_t w = 0;
    buf[0] = 0;
    for (int i = 0; i < HW_LINES && w < len; i++)
        w += (size_t)snprintf(buf + w, len - w, "%s: %s\n", HW_KEYS[i], v[i]);
}

int janas_llm_model_hardware_check(const struct janas_llm_model *m, char *buf,
                                   size_t len)
{
    char now[HW_LINES][256], was[HW_LINES][256];
    hw_values(m, now);
    if (len)
        buf[0] = 0;
    if (hw_read(m, was) != 0)
        return 2;
    size_t w = 0;
    int changed = 0;
    for (int i = 0; i < HW_LINES; i++) {
        if (!strcmp(now[i], "?") || !was[i][0] || !strcmp(now[i], was[i]))
            continue;
        changed = 1;
        if (w < len)
            w += (size_t)snprintf(buf + w, len - w, "%s: %s -> %s\n",
                                  HW_KEYS[i], was[i], now[i]);
    }
    return changed;
}

int janas_llm_model_hardware_accept(const struct janas_llm_model *m)
{
    char now[HW_LINES][256], was[HW_LINES][256], path[1100], tmp[1200], id[256],
        line[1024];
    hw_values(m, now);
    hw_read(m, was);
    hw_model(m, id, sizeof id);
    size_t il = strlen(id);
    if (hw_path(path, sizeof path, 1) != 0)
        return -1;
    snprintf(tmp, sizeof tmp, "%s.%d", path, (int)getpid());
    FILE *f = fopen(tmp, "w");
    if (!f)
        return -1;
    /* the other models' records as they are */
    FILE *in = fopen(path, "r");
    int head = 0;
    while (in && fgets(line, sizeof line, in)) {
        head |= line[0] == '#';
        if (line[0] == '#' || strncmp(line, id, il) || line[il] != '\t')
            fputs(line, f);
    }
    if (in)
        fclose(in);
    if (!head)
        fprintf(f, "# Janas: the hardware each model's saved choices were "
                   "measured on; a start on other hardware offers to "
                   "measure them again\n");
    for (int i = 0; i < HW_LINES; i++) {
        /* what this start does not know, as the record had it */
        const char *v = strcmp(now[i], "?") ? now[i] : was[i];
        if (v[0])
            fprintf(f, "%s\t%s: %s\n", id, HW_KEYS[i], v);
    }
    if (fclose(f) != 0 || rename(tmp, path) != 0) {
        unlink(tmp);
        return -1;
    }
    return 0;
}
