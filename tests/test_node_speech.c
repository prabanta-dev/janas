/* SPDX-License-Identifier: GPL-3.0-or-later
   Copyright (C) 2026 Maurizio Cammalleri */
/*
 * test_node_speech.c - the Node module (janas.node beside this program)
 * when a worker thread ends while its speech model transcribes: ten
 * minutes of a sound made here (a tone that wanders, and noise), whisper-
 * small from the models' folder, the worker terminated three seconds in.
 * The transcription is stopped and the worker ends at once; it ended only
 * when the whole recording was done, near a minute here (review of 15 Dec
 * 2026, N4). Skipped without node or the model. Linux.
 */
#ifndef __linux__
#include <stdio.h>
int main(void)
{
    printf("test_node_speech: skipped (Linux only)\n");
    return 0;
}
#else
#include "common/catalog.h"
#include "node_run.h"

static const char script[] =
    "'use strict';\n"
    "const { Worker } = require('worker_threads');\n"
    "const [addon, model] = process.argv.slice(1);\n"
    "const body = `\n"
    "const { workerData, parentPort } = require('worker_threads');\n"
    "const janas = require(workerData.addon);\n"
    "(async () => {\n"
    "  const sec = 600, rate = 16000, n = sec * rate;\n"
    "  const b = Buffer.alloc(44 + n * 2);\n"
    "  b.write('RIFF', 0); b.writeUInt32LE(36 + n * 2, 4);\n"
    "  b.write('WAVEfmt ', 8); b.writeUInt32LE(16, 16);\n"
    "  b.writeUInt16LE(1, 20); b.writeUInt16LE(1, 22);\n"
    "  b.writeUInt32LE(rate, 24); b.writeUInt32LE(rate * 2, 28);\n"
    "  b.writeUInt16LE(2, 32); b.writeUInt16LE(16, 34);\n"
    "  b.write('data', 36); b.writeUInt32LE(n * 2, 40);\n"
    "  let x = 1;\n"
    "  for (let i = 0; i < n; i++) {\n"
    "    x = (x * 1103515245 + 12345) & 0x7fffffff;\n"
    "    const f = 200 + 100 * Math.sin(i / 4000);\n"
    "    b.writeInt16LE(Math.round(8000 * Math.sin(i * 2 * Math.PI * f / "
    "rate) + ((x >> 16) % 2000) - 1000), 44 + i * 2);\n"
    "  }\n"
    "  const s = await janas.openSpeech(workerData.model);\n"
    "  const p = s.transcribe(b);\n"
    "  parentPort.postMessage('started');\n"
    "  await p;\n"
    "})();\n"
    "`;\n"
    "const w = new Worker(body, { eval: true, workerData: { addon, model } "
    "});\n"
    "w.on('message', async () => {\n"
    "  await new Promise((r) => setTimeout(r, 3000));\n"
    "  const t0 = Date.now();\n"
    "  await w.terminate();\n"
    "  console.log('ended ' + ((Date.now() - t0) / 1000).toFixed(1));\n"
    "});\n";

int main(void)
{
    char node[4096], addon[4096], out[4096], dir[4096], model[4200];
    if (!node_find(node, sizeof node)) {
        printf("test_node_speech: skipped, no node in the PATH\n");
        return 0;
    }
    if (!node_addon(addon, sizeof addon)) {
        printf("test_node_speech: FAIL, no janas.node beside the test\n");
        return 1;
    }
    if (janas_models_dir(dir, sizeof dir) != 0) {
        printf("test_node_speech: no models' folder, skipped\n");
        return 0;
    }
    snprintf(model, sizeof model, "%s/whisper-small.jns", dir);
    if (access(model, R_OK) != 0) {
        printf("test_node_speech: %s not found, skipped\n", model);
        return 0;
    }
    const char *args[] = {addon, model, NULL};
    int st = node_run(node, NULL, script, args, NULL, 300, out, sizeof out);
    const char *e = strstr(out, "ended ");
    double s = e ? atof(e + 6) : -1;
    int ok = st == 0 && e && s < 10;
    printf("test_node_speech: %s (exit %d, the worker ended in %.1f s)\n",
           ok ? "ok" : "FAIL", st, s);
    return ok ? 0 : 1;
}
#endif
