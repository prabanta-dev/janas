/* SPDX-License-Identifier: GPL-3.0-or-later
   Copyright (C) 2026 Maurizio Cammalleri */
/*
 * test_audio.c - the sound decoder and the resampler (src/common/audio*.c):
 * WAV files made here of every kind it reads (PCM of 8, 16, 24 and 32 bits,
 * float of 32 and 64, stereo, WAVE_FORMAT_EXTENSIBLE, a chunk of odd length
 * before the samples, a data chunk longer than the file) give back the
 * sound written into them; the kinds it does not read are refused with a
 * reason; small clips of FLAC, MP3, MPEG Layers I and II, Ogg Vorbis, Ogg
 * FLAC, Opus (SILK, CELT, hybrid), AAC in M4A and in ADTS frames, ALAC,
 * Opus in WebM and Vorbis in Matroska made by FFmpeg (audio_clips.h) give
 * back FFmpeg's decoding of them, sample for sample; a tone resampled from
 * 44.1 and 8 kHz to 16 kHz is the same tone, one above the new Nyquist
 * frequency is gone; every clip read as a stream (audio_stream.c) gives
 * the samples decoding it whole and resampling it does, read in pieces of
 * any size, and a stream closed before its end lets its thread go; the
 * configurations of AAC-LD, AAC-ELD and USAC read, or refused where they
 * need what is not read (low-delay SBR, error protection, USAC's SBR and
 * time-warped MDCT); then
 * truncations and thousands of corrupted copies of
 * every file must be read or refused, never crash (the sanitizer builds
 * watch).
 */
#include "audio_clips.h"
#include "common/audio.h"
#include "common/audio_aac.h"
#include "common/audio_fft.h"
#include "common/audio_ogg.h"
#include "llm/api_speech.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static int failures;

#define CHECK(c, ...)                                                          \
    do {                                                                       \
        if (!(c)) {                                                            \
            fprintf(stderr, "test_audio: " __VA_ARGS__);                       \
            fputc('\n', stderr);                                               \
            failures++;                                                        \
        }                                                                      \
    } while (0)

struct buf {
    unsigned char *p;
    size_t n, cap;
};

static void put(struct buf *b, const void *s, size_t n)
{
    if (b->n + n > b->cap) {
        b->cap = (b->n + n) * 2;
        b->p = realloc(b->p, b->cap);
        if (!b->p)
            exit(1);
    }
    memcpy(b->p + b->n, s, n);
    b->n += n;
}

static void u16(struct buf *b, unsigned v)
{
    unsigned char c[2] = {(unsigned char)v, (unsigned char)(v >> 8)};
    put(b, c, 2);
}

static void u32(struct buf *b, unsigned long v)
{
    u16(b, (unsigned)(v & 0xffff));
    u16(b, (unsigned)(v >> 16));
}

static double tone(size_t i, double rate, double hz)
{
    return 0.5 * sin(2 * M_PI * hz * (double)i / rate);
}

/* a WAV of frames samples of the tone in every channel (the second, when
   there is one, its negative plus the tone twice: the mix is the tone);
   fmt 1 PCM, 3 float; ext: WAVE_FORMAT_EXTENSIBLE; odd: a chunk of odd
   length before the data; long_data: a data length past the file */
static struct buf wav(unsigned fmt, unsigned bits, unsigned ch, unsigned rate,
                      size_t frames, int ext, int odd, int long_data)
{
    struct buf b = {0};
    unsigned align = ch * bits / 8;
    put(&b, "RIFF", 4);
    u32(&b, 0); /* a size nobody checks */
    put(&b, "WAVE", 4);
    put(&b, "fmt ", 4);
    u32(&b, ext ? 40 : 16);
    u16(&b, ext ? 0xFFFE : fmt);
    u16(&b, ch);
    u32(&b, rate);
    u32(&b, (unsigned long)rate * align);
    u16(&b, align);
    u16(&b, bits);
    if (ext) {
        u16(&b, 22);
        u16(&b, bits);
        u32(&b, 0);
        u16(&b, fmt); /* the subformat's GUID, its first two bytes */
        put(&b, "\x00\x00\x00\x00\x10\x00\x80\x00\x00\xAA\x00\x38\x9B\x71", 14);
    }
    if (odd) {
        put(&b, "LIST", 4);
        u32(&b, 3);
        put(&b, "abc\0", 4); /* and its pad byte */
    }
    put(&b, "data", 4);
    u32(&b, long_data ? 0xFFFFFFF0ul : (unsigned long)(frames * align));
    for (size_t i = 0; i < frames; i++)
        for (unsigned c = 0; c < ch; c++) {
            double s = tone(i, rate, 440);
            if (c == 1)
                s = -s;
            if (c == 2)
                s = 2 * s;
            if (fmt == 3 && bits == 32) {
                float f = (float)s;
                put(&b, &f, 4);
            } else if (fmt == 3) {
                put(&b, &s, 8);
            } else if (bits == 8) {
                unsigned char v = (unsigned char)lround(s * 127 + 128);
                put(&b, &v, 1);
            } else if (bits == 16) {
                u16(&b, (unsigned)(long)lround(s * 32767) & 0xffff);
            } else if (bits == 24) {
                long v = lround(s * 8388607);
                unsigned char c3[3] = {(unsigned char)v,
                                       (unsigned char)(v >> 8),
                                       (unsigned char)(v >> 16)};
                put(&b, c3, 3);
            } else {
                u32(&b, (unsigned long)lround(s * 2147483647.0) & 0xffffffffu);
            }
        }
    return b;
}

static void kinds(void)
{
    static const struct {
        unsigned fmt, bits, ch;
        int ext, odd, long_data;
        double tol;
    } K[] = {
        {1, 8, 1, 0, 0, 0, 1.0 / 100}, {1, 16, 1, 0, 0, 0, 1e-4},
        {1, 24, 1, 0, 0, 0, 1e-6},     {1, 32, 1, 0, 0, 0, 1e-6},
        {3, 32, 1, 0, 0, 0, 1e-7},     {3, 64, 1, 0, 0, 0, 1e-7},
        {1, 16, 3, 0, 0, 0, 1e-4},     {1, 16, 1, 1, 0, 0, 1e-4},
        {3, 32, 2, 1, 0, 0, 1e-7},     {1, 16, 1, 0, 1, 0, 1e-4},
        {1, 16, 1, 0, 0, 1, 1e-4},
    };
    char why[200];
    for (size_t k = 0; k < sizeof K / sizeof *K; k++) {
        size_t frames = 2205;
        struct buf b = wav(K[k].fmt, K[k].bits, K[k].ch, 22050, frames,
                           K[k].ext, K[k].odd, K[k].long_data);
        struct janas_audio a;
        int rc = janas_audio_decode(b.p, b.n, &a, why, sizeof why);
        CHECK(rc == 0, "kind %zu (%u bits, %u channels) refused: %s", k,
              K[k].bits, K[k].ch, why);
        if (rc == 0) {
            CHECK(a.rate == 22050 && a.n == frames,
                  "kind %zu: %u Hz, %zu samples", k, a.rate, a.n);
            double err = 0;
            /* the channels' mean: s; s and -s; s, -s and 2 s */
            double gain = K[k].ch == 1 ? 1 : K[k].ch == 2 ? 0 : 2.0 / 3;
            for (size_t i = 0; i < a.n && i < frames; i++) {
                double e = fabs(a.pcm[i] - gain * tone(i, 22050, 440));
                if (e > err)
                    err = e;
            }
            CHECK(err <= K[k].tol, "kind %zu: off by %g", k, err);
            janas_audio_free(&a);
        }
        free(b.p);
    }
    /* refused, with a reason */
    struct buf b = wav(2, 4, 1, 8000, 100, 0, 0, 0); /* ADPCM */
    struct janas_audio a;
    CHECK(janas_audio_decode(b.p, b.n, &a, why, sizeof why) != 0 && why[0],
          "ADPCM read");
    free(b.p);
    b = wav(1, 12, 1, 8000, 100, 0, 0, 0); /* 12 bits */
    CHECK(janas_audio_decode(b.p, b.n, &a, why, sizeof why) != 0,
          "12-bit read");
    free(b.p);
    static const char *const NOT[] = {"fLaC....", "ID3.....", "OggS....",
                                      "hello, world"};
    for (size_t i = 0; i < sizeof NOT / sizeof *NOT; i++)
        CHECK(janas_audio_decode(NOT[i], strlen(NOT[i]), &a, why, sizeof why) !=
                      0 &&
                  why[0],
              "'%s' read", NOT[i]);
}

static void formats(void)
{
    char why[200];
    for (size_t k = 0; k < sizeof CLIPS / sizeof *CLIPS; k++) {
        const struct clip *c = &CLIPS[k];
        struct janas_audio a;
        int rc = janas_audio_decode(c->data, c->size, &a, why, sizeof why);
        CHECK(rc == 0, "%s refused: %s", c->what, why);
        if (rc != 0)
            continue;
        CHECK(a.rate == c->rate && a.n == c->n, "%s: %u Hz, %zu samples",
              c->what, a.rate, a.n);
        double err = 0;
        for (size_t i = 0; i * 4 < a.n && i < c->nref; i++) {
            double e = fabs(a.pcm[i * 4] * 32768.0 - c->ref[i]);
            if (e > err)
                err = e;
        }
        CHECK(err <= c->tol, "%s: off by %g / 32768", c->what, err);
        janas_audio_free(&a);
    }
}

/* the stream of a file at rate against janas_audio_decode and
   janas_audio_resample, read piece pieces at a time */
static void stream_same(const char *what, const void *data, size_t n,
                        uint32_t rate, size_t piece)
{
    char why[200];
    struct janas_audio a;
    struct janas_audio_info info;
    if (janas_audio_decode(data, n, &a, why, sizeof why) != 0) {
        CHECK(janas_audio_scan(data, n, &info, why, sizeof why) != 0,
              "%s: scanned, not decoded", what);
        return;
    }
    if (janas_audio_resample(&a, rate) != 0)
        exit(1);
    CHECK(janas_audio_scan(data, n, &info, why, sizeof why) == 0,
          "%s: not scanned: %s", what, why);
    CHECK(janas_audio_stream_length(&info, rate) == a.n,
          "%s: a stream of %llu samples, %zu decoded", what,
          (unsigned long long)janas_audio_stream_length(&info, rate), a.n);
    struct janas_audio_stream *st =
        janas_audio_stream_open(data, n, &info, rate);
    float *buf = malloc(sizeof(float) * piece);
    if (!st || !buf)
        exit(1);
    size_t at = 0;
    int same = 1;
    long k;
    while ((k = janas_audio_stream_read(st, buf, piece, why, sizeof why)) > 0) {
        if (at + (size_t)k > a.n ||
            memcmp(buf, a.pcm + at, sizeof(float) * (size_t)k))
            same = 0;
        at += (size_t)k;
    }
    CHECK(k == 0 && same && at == a.n,
          "%s at %u Hz in pieces of %zu: %zu samples streamed of %zu%s", what,
          rate, piece, at, a.n, same ? "" : ", not the same");
    janas_audio_stream_close(st);
    /* closed before its end: its thread waiting for room goes */
    st = janas_audio_stream_open(data, n, &info, rate);
    if (!st)
        exit(1);
    janas_audio_stream_read(st, buf, 1, why, sizeof why);
    janas_audio_stream_close(st);
    free(buf);
    janas_audio_free(&a);
}

/* an AudioSpecificConfig written bit by bit: its fields as "value:bits" */
static size_t asc(uint8_t *p, const char *fields)
{
    size_t pos = 0;
    memset(p, 0, 16);
    for (const char *f = fields; *f;) {
        unsigned v = 0, n = 0;
        while (*f == ' ')
            f++;
        if (!*f)
            break;
        v = (unsigned)strtoul(f, (char **)&f, 0);
        n = (unsigned)strtoul(f + 1, (char **)&f, 10);
        for (unsigned i = n; i-- > 0; pos++)
            if (v >> i & 1)
                p[pos / 8] |= (uint8_t)(0x80 >> (pos % 8));
    }
    return (pos + 7) / 8;
}

/* the configurations of AAC's low-delay kinds and of USAC: read, or
   refused for the reason that is theirs */
static void configs(void)
{
    static const struct {
        const char *what, *fields, *refused;
        int frame, channels;
    } C[] = {
        {"AAC-ELD, frames of 480", "31:5 7:6 3:4 2:4 1:1 0:3 0:1 0:4 0:2", NULL,
         480, 2},
        {"AAC-ELD with low-delay SBR", "31:5 7:6 3:4 2:4 0:1 0:3 1:1 0:8",
         "low-delay SBR", 0, 0},
        {"AAC-LD, 5.1", "23:5 4:4 6:4 0:1 0:1 1:1 0:3 0:1 0:2", NULL, 512, 6},
        {"AAC-LD with error protection", "23:5 4:4 2:4 0:1 0:1 1:1 0:3 0:1 1:2",
         "error protection", 0, 0},
        {"AAC-LD at 96 kHz", "23:5 0:4 1:4 0:1 0:1 1:1 0:3 0:1 0:2", "no bands",
         0, 0},
        {"USAC, a pair", "31:5 10:6 3:4 2:4 3:5 1:3 2:5 0:4 1:2 0:1 1:1 0:1",
         NULL, 1024, 2},
        {"USAC with SBR", "31:5 10:6 3:4 2:4 3:5 3:3 2:5 0:4 1:2 0:1 1:1 0:1",
         "SBR", 0, 0},
        {"USAC with the time-warped MDCT",
         "31:5 10:6 3:4 2:4 3:5 1:3 2:5 0:4 1:2 1:1 1:1 0:1", "time-warped", 0,
         0},
    };
    for (size_t k = 0; k < sizeof C / sizeof *C; k++) {
        uint8_t p[16];
        size_t n = asc(p, C[k].fields);
        struct aac_cfg c;
        char why[200] = "";
        int rc = aac_config(p, n, &c, why, sizeof why);
        if (C[k].refused)
            CHECK(rc != 0 && strstr(why, C[k].refused),
                  "%s: read, or refused as \"%s\"", C[k].what, why);
        else
            CHECK(rc == 0 && c.frame == C[k].frame &&
                      c.channels == C[k].channels,
                  "%s: %s (frames of %d, %d channels)", C[k].what,
                  rc ? why : "read", c.frame, c.channels);
    }
}

static void streams(void)
{
    static const size_t PIECES[] = {1, 777, 1 << 17};
    for (size_t k = 0; k < sizeof CLIPS / sizeof *CLIPS; k++)
        for (size_t i = 0; i < 3; i++)
            stream_same(CLIPS[k].what, CLIPS[k].data, CLIPS[k].size,
                        i == 1 ? CLIPS[k].rate : 16000, PIECES[i]);
    struct buf b = wav(1, 16, 2, 44100, 3 * 44100, 0, 0, 0);
    stream_same("a WAV of three seconds", b.p, b.n, 16000, 4096);
    free(b.p);
}

/* the largest gap to the tone at the new rate, away from the ends */
static double resampled(unsigned from, unsigned to, double hz, double *rms)
{
    size_t n = (size_t)from; /* a second */
    struct janas_audio a = {
        .pcm = malloc(sizeof(float) * n), .n = n, .rate = from};
    if (!a.pcm)
        exit(1);
    for (size_t i = 0; i < n; i++)
        a.pcm[i] = (float)tone(i, from, hz);
    if (janas_audio_resample(&a, to) != 0)
        exit(1);
    double err = 0, sq = 0;
    size_t edge = to / 50, cnt = 0;
    for (size_t i = edge; i + edge < a.n; i++) {
        double e = fabs(a.pcm[i] - tone(i, to, hz));
        if (e > err)
            err = e;
        sq += (double)a.pcm[i] * a.pcm[i];
        cnt++;
    }
    *rms = sqrt(sq / (cnt ? cnt : 1));
    CHECK(a.n == (size_t)to, "%u -> %u: %zu samples", from, to, a.n);
    janas_audio_free(&a);
    return err;
}

static void resampling(void)
{
    double rms;
    double e = resampled(44100, 16000, 1000, &rms);
    CHECK(e < 2e-3, "44100 -> 16000, 1 kHz: off by %g", e);
    e = resampled(8000, 16000, 1000, &rms);
    CHECK(e < 2e-3, "8000 -> 16000, 1 kHz: off by %g", e);
    e = resampled(48000, 16000, 3000, &rms);
    CHECK(e < 2e-3, "48000 -> 16000, 3 kHz: off by %g", e);
    resampled(44100, 16000, 10000, &rms);
    CHECK(rms < 1e-3, "44100 -> 16000, 10 kHz: left at %g", rms);
}

/* ---- processor time on hostile sound (review of 15 Dec 2026) ---- */

static double now_s(void)
{
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (double)t.tv_sec + t.tv_nsec * 1e-9;
}

struct bwm {
    uint8_t *p;
    size_t n, bit;
};

static void put_bits(struct bwm *w, uint32_t v, int k)
{
    for (int i = k - 1; i >= 0; i--) {
        if (w->bit % 8 == 0)
            w->p[w->n++] = 0;
        if ((v >> i) & 1)
            w->p[w->n - 1] |= (uint8_t)(0x80 >> (w->bit % 8));
        w->bit++;
    }
}

static uint8_t crc8(const uint8_t *p, size_t n)
{
    uint8_t c = 0;
    for (size_t i = 0; i < n; i++) {
        c ^= p[i];
        for (int k = 0; k < 8; k++)
            c = (uint8_t)(c & 0x80 ? (c << 1) ^ 0x07 : c << 1);
    }
    return c;
}

/* FLAC: frames of 32768 samples, LPC of order 32, residuals of 0 bits,
   each with a good CRC-8 and a wrong CRC-16: each decoded whole, then
   thrown away, and the next tried a byte on */
static void flac_bad_frames(void)
{
    size_t frames = 20000;
    uint8_t *f = calloc(1, 42 + frames * 128);
    if (!f)
        exit(1);
    memcpy(f, "fLaC", 4);
    struct bwm w = {.p = f, .n = 4, .bit = 32};
    put_bits(&w, 0x80, 8); /* the last block, STREAMINFO */
    put_bits(&w, 34, 24);
    put_bits(&w, 32768, 16), put_bits(&w, 32768, 16);
    put_bits(&w, 0, 24), put_bits(&w, 0, 24);
    put_bits(&w, 16000, 20), put_bits(&w, 0, 3), put_bits(&w, 15, 5);
    put_bits(&w, 0, 32), put_bits(&w, 0, 4);
    for (int i = 0; i < 16; i++)
        put_bits(&w, 0, 8);
    for (size_t k = 0; k < frames; k++) {
        size_t h = w.n;
        put_bits(&w, 0xFFF8, 16);
        put_bits(&w, 7, 4), put_bits(&w, 0, 4); /* 16-bit size; STREAMINFO */
        put_bits(&w, 0, 4), put_bits(&w, 4, 3), put_bits(&w, 0, 1);
        put_bits(&w, 0, 8);      /* frame 0 */
        put_bits(&w, 32767, 16); /* the size less one */
        put_bits(&w, crc8(f + h, w.n - h), 8);
        put_bits(&w, 0, 1), put_bits(&w, 0x20 | 31, 6), put_bits(&w, 0, 1);
        for (int i = 0; i < 32; i++)
            put_bits(&w, 0, 16);                /* warm-up */
        put_bits(&w, 0, 4), put_bits(&w, 0, 5); /* precision 1, shift 0 */
        for (int i = 0; i < 32; i++)
            put_bits(&w, 0, 1);
        put_bits(&w, 0, 2), put_bits(&w, 0, 4);  /* Rice, one partition */
        put_bits(&w, 15, 4), put_bits(&w, 0, 5); /* escaped: 0 bits */
        while (w.bit % 8)
            put_bits(&w, 0, 1);
        put_bits(&w, 0xDEAD, 16); /* a wrong CRC-16 */
    }
    struct janas_audio a = {0};
    char why[200];
    double t0 = now_s();
    janas_audio_decode(f, w.n, &a, why, sizeof why);
    double t = now_s() - t0;
    janas_audio_free(&a);
    free(f);
    CHECK(t < 2, "FLAC, %zu frames of a wrong CRC-16 (%zu KB): %.1f s", frames,
          w.n / 1024, t);
}

/* a rate coprime with 16000 whose phases do not fit a table: each tap
   computed a sine and two Bessel series */
static void resample_coprime(void)
{
    /* against 384000, whose one phase is a table of the same taps: the
       time of the machine it runs on, not a number of seconds (a slower
       runner took 0.7 s) */
    double t0 = now_s(), rms;
    resampled(384000, 16000, 1000, &rms);
    double ref = now_s() - t0;
    t0 = now_s();
    double e = resampled(383999, 16000, 1000, &rms);
    double t = now_s() - t0;
    if (getenv("JANAS_TEST_VERBOSE"))
        printf("resampling: %.3f s against %.3f s\n", t, ref);
    CHECK(e < 2e-3, "383999 -> 16000, 1 kHz: off by %g", e);
    CHECK(t < 4 * ref + 0.05,
          "383999 -> 16000, one second: %.2f s, against %.2f s at 384000", t,
          ref);
}

/* a known speaker's recording: whole when short, its first 32 s when
   long (each was decoded whole, up to four hours) */
static void speaker_refs(void)
{
    char why[200] = "";
    struct janas_audio a = {0};
    struct buf b = wav(1, 16, 1, 16000, 5 * 16000, 0, 0, 0);
    CHECK(janas_speech_decode_ref(b.p, b.n, &a, why, sizeof why) == 0 &&
              a.n == 5 * 16000 && a.rate == 16000,
          "a reference of 5 s: %zu samples (%s)", a.n, why);
    janas_audio_free(&a);
    free(b.p);
    b = wav(1, 16, 1, 8000, (size_t)8000 * 1700, 0, 0, 0);
    CHECK(janas_speech_decode_ref(b.p, b.n, &a, why, sizeof why) == 0 &&
              a.n == (size_t)8000 * 32 && a.rate == 8000,
          "a reference of 1700 s: %zu samples kept (%s)", a.n, why);
    janas_audio_free(&a);
    free(b.p);
}

static unsigned long long rng = 0x9e3779b97f4a7c15ULL;

static unsigned next(void)
{
    rng ^= rng << 13;
    rng ^= rng >> 7;
    rng ^= rng << 17;
    return (unsigned)(rng >> 32);
}

/* ---- hostile files (review of 15 Dec 2026): each refused, or read
   within its bounds (the sanitizer builds watch the reads), where the
   decoder crashed, read megabytes past a buffer or took gigabytes ---- */

static int h_rate(void *u, uint32_t r)
{
    (void)u, (void)r;
    return 0;
}
static int h_put(void *u, const float *x, size_t n)
{
    (void)x;
    *(size_t *)u += n;
    return 0;
}

/* bits written least significant first, as Vorbis reads them */
struct bw {
    uint8_t p[2048];
    size_t bit;
};
static void bw(struct bw *b, uint32_t v, int n)
{
    for (int i = 0; i < n; i++, b->bit++)
        if (v >> i & 1)
            b->p[b->bit / 8] |= (uint8_t)(1u << (b->bit % 8));
}

/* a Vorbis setup of one codebook of entries entries (all of length 1 when
   there are two), one floor 1 whose third X is x2 (the first two are 0 and
   16), one residue, one mapping, one mode */
static size_t vorbis_setup(uint8_t *out, int entries, int x2)
{
    struct bw b = {.bit = 56};
    memcpy(b.p, "\x05vorbis", 7);
    bw(&b, 0, 8);                  /* one codebook */
    bw(&b, 0x564342, 24);          /* its sync */
    bw(&b, 1, 16);                 /* dim 1 */
    bw(&b, (uint32_t)entries, 24); /* entries */
    bw(&b, 0, 1);                  /* not ordered */
    bw(&b, 0, 1);                  /* not sparse */
    for (int e = 0; e < entries && e < 2; e++)
        bw(&b, 0, 5);            /* length 1 */
    bw(&b, 0, 4);                /* no lookup */
    bw(&b, 0, 6), bw(&b, 0, 16); /* one time, 0 */
    bw(&b, 0, 6);                /* one floor */
    bw(&b, 1, 16), bw(&b, 1, 5); /* type 1, one partition */
    bw(&b, 0, 4);                /* of class 0 */
    bw(&b, 0, 3), bw(&b, 0, 2);  /* class 0: one value, no subclasses */
    bw(&b, 1, 8);                /* its book: 0 */
    bw(&b, 0, 2), bw(&b, 4, 4);  /* mult 1, X of 4 bits: x[1] 16 */
    bw(&b, (uint32_t)x2, 4);     /* the partition's X */
    bw(&b, 0, 6);                /* one residue */
    bw(&b, 0, 16), bw(&b, 0, 24), bw(&b, 0, 24), bw(&b, 0, 24);
    bw(&b, 0, 6), bw(&b, 0, 8), bw(&b, 0, 3), bw(&b, 0, 1);
    bw(&b, 0, 6); /* one mapping */
    bw(&b, 0, 16), bw(&b, 0, 1), bw(&b, 0, 1), bw(&b, 0, 2);
    bw(&b, 0, 8), bw(&b, 0, 8), bw(&b, 0, 8);
    bw(&b, 0, 6); /* one mode */
    bw(&b, 0, 1), bw(&b, 0, 16), bw(&b, 0, 16), bw(&b, 0, 8);
    bw(&b, 1, 1); /* framing */
    size_t n = (b.bit + 7) / 8;
    memcpy(out, b.p, n);
    return n;
}

/* Vorbis's headers with that setup, channels ch; rc and why */
static int vorbis_try(int ch, int entries, int x2, char *why, size_t wn)
{
    uint8_t id[30] = {1, 'v', 'o', 'r', 'b', 'i', 's'};
    id[11] = (uint8_t)ch;
    id[12] = 0x80, id[13] = 0x3E; /* 16000 Hz */
    id[28] = 8 | 11 << 4;         /* blocks of 256 and 2048 */
    id[29] = 1;
    static const uint8_t comment[] = {3, 'v', 'o', 'r', 'b', 'i', 's', 0,
                                      0, 0,   0,   0,   0,   0,   0,   1};
    uint8_t setup[2048];
    size_t sn = vorbis_setup(setup, entries, x2);
    struct ogg_packets o = {.codec = 1, .pre_skip = -1};
    ogg_add_packet(&o, id, sizeof id, -1);
    ogg_add_packet(&o, comment, sizeof comment, -1);
    ogg_add_packet(&o, setup, sn, -1);
    size_t got = 0;
    struct janas_audio_sink sk = {h_rate, h_put, &got};
    struct audio_out ao = {.sink = &sk, .total = UINT64_MAX};
    int rc = janas_vorbis_stream(&o, &ao, why, wn);
    ogg_packets_free(&o);
    return rc;
}

/* an OpusHead of family fam, ch channels, streams and coupled, map; then
   the packets of the Opus clip c: rc, samples in *got */
static int opus_try(int fam, int ch, int streams, int coupled,
                    const uint8_t *map, size_t *got, char *why, size_t wn)
{
    struct ogg_packets clip = {0};
    if (ogg_read(CLIP7, sizeof CLIP7, &clip, why, wn) != 0)
        return -2;
    uint8_t head[64] = {'O', 'p', 'u', 's', 'H', 'e', 'a', 'd', 1};
    head[9] = (uint8_t)ch;
    memcpy(head + 10, clip.data + clip.off[0] + 10, 8); /* skip, rate, gain */
    head[18] = (uint8_t)fam;
    size_t hn = 19;
    if (fam) {
        head[19] = (uint8_t)streams, head[20] = (uint8_t)coupled;
        memcpy(head + 21, map, (size_t)ch);
        hn = 21 + (size_t)ch;
    }
    struct ogg_packets o = {.codec = 2, .pre_skip = -1};
    ogg_add_packet(&o, head, hn, -1);
    for (size_t i = 1; i < clip.count; i++)
        ogg_add_packet(&o, clip.data + clip.off[i], clip.len[i],
                       clip.granule ? clip.granule[i] : -1);
    *got = 0;
    struct janas_audio_sink sk = {h_rate, h_put, got};
    struct audio_out ao = {.sink = &sk, .total = UINT64_MAX};
    int rc = janas_opus_stream(&o, &ao, why, wn);
    ogg_packets_free(&o);
    ogg_packets_free(&clip);
    return rc;
}

/* an EBML element: id (its bytes as written), an 8-byte size, the body */
static void ebml(struct buf *b, uint32_t id, const void *body, size_t n)
{
    uint8_t h[12];
    int k = 0;
    for (int s = 24; s >= 0; s -= 8)
        if (id >> s || k)
            h[k++] = (uint8_t)(id >> s);
    h[k++] = 0x01;
    for (int s = 48; s >= 0; s -= 8)
        h[k++] = (uint8_t)((uint64_t)n >> s);
    put(b, h, (size_t)k);
    put(b, body, n);
}

static void hostile(void)
{
    char why[200];
    /* Vorbis: the setup that reads, then equal X values, a book of more
       entries than are taken, more channels than taken */
    int rc = vorbis_try(1, 2, 5, why, sizeof why);
    CHECK(rc == 0 || !strstr(why, "setup"),
          "a Vorbis setup that reads refused: %s", why);
    rc = vorbis_try(1, 2, 0, why, sizeof why);
    CHECK(rc != 0 && strstr(why, "setup"),
          "a Vorbis floor of two equal X values taken (%d: %s)", rc, why);
    rc = vorbis_try(1, 40000, 5, why, sizeof why);
    CHECK(rc != 0 && strstr(why, "setup"),
          "a Vorbis codebook of 40000 entries taken (%d: %s)", rc, why);
    rc = vorbis_try(9, 2, 5, why, sizeof why);
    CHECK(rc != 0, "a Vorbis stream of 9 channels taken");
    /* Opus: a mapping of family 1 as the clip's, then one naming a stream
       the file has not, then 9 streams */
    size_t got = 0;
    uint8_t map[16] = {0};
    rc = opus_try(1, 1, 1, 0, map, &got, why, sizeof why);
    CHECK(rc == 0 && got > 0, "an Opus mapping of family 1 refused: %s", why);
    map[0] = 254;
    rc = opus_try(1, 1, 1, 0, map, &got, why, sizeof why);
    CHECK(rc != 0 && strstr(why, "mapping"),
          "an Opus mapping naming stream 254 of 1 taken (%d: %s)", rc, why);
    for (int c = 0; c < 9; c++)
        map[c] = (uint8_t)c;
    rc = opus_try(255, 9, 9, 0, map, &got, why, sizeof why);
    CHECK(rc != 0, "an Opus stream of 9 streams taken");
    /* ADTS: the clip, then a header of protected blocks cut at its 7
       bytes, its length saying 100: their positions are past the file */
    {
        size_t n = sizeof CLIP12 + 7;
        uint8_t *d = malloc(n);
        if (d) {
            memcpy(d, CLIP12, sizeof CLIP12);
            uint8_t *h = d + sizeof CLIP12;
            h[0] = 0xFF, h[1] = 0xF0, h[2] = CLIP12[2];
            h[3] = (uint8_t)((CLIP12[3] & 0xFC) | (100 >> 11 & 3));
            h[4] = (uint8_t)(100 >> 3 & 0xFF);
            h[5] = (uint8_t)((100 & 7) << 5 | 0x1F);
            h[6] = 0xFC | 3; /* 4 blocks */
            struct janas_audio a;
            if (janas_audio_decode(d, n, &a, why, sizeof why) == 0)
                janas_audio_free(&a);
            free(d);
        }
    }
    /* an FFT whose length has a prime factor above 64 refused: its radix
       read past the 64 inputs it keeps (review of 15 Dec 2026, O3); the
       lengths the codecs use made */
    {
        struct afft *f67 = afft_new(67 * 4), *f960 = afft_new(960);
        CHECK(!f67 && f960, "FFT lengths: 268 %s, 960 %s",
              f67 ? "made" : "refused", f960 ? "made" : "refused");
        afft_free(f67);
        afft_free(f960);
    }
    /* ADTS: the clip, then 100000 bare 7-byte headers: no frames, not
       100 million samples of silence (review of 15 Dec 2026, AAC-1) */
    {
        size_t heads = 100000, n = sizeof CLIP12 + 7 * heads;
        uint8_t *d = malloc(n);
        if (d) {
            memcpy(d, CLIP12, sizeof CLIP12);
            for (size_t k = 0; k < heads; k++) {
                uint8_t *h = d + sizeof CLIP12 + 7 * k;
                h[0] = 0xFF, h[1] = 0xF1, h[2] = CLIP12[2];
                h[3] = (uint8_t)(CLIP12[3] & 0xFC);
                h[4] = 7 >> 3;
                h[5] = (uint8_t)((7 & 7) << 5 | 0x1F);
                h[6] = 0xFC;
            }
            struct janas_audio a = {0};
            int r2 = janas_audio_decode(d, n, &a, why, sizeof why);
            CHECK(r2 != 0 || a.n < 10 * 48000,
                  "bare ADTS headers made %zu samples", r2 == 0 ? a.n : 0);
            if (r2 == 0)
                janas_audio_free(&a);
            free(d);
        }
    }
    /* Matroska: blocks of 255 empty laced frames, then one of sound: the
       empty ones take nothing, the sound is read */
    {
        struct buf track = {0}, audio = {0}, tracks = {0}, cl = {0}, seg = {0},
                   file = {0};
        static const uint8_t one = 1, two = 2, bits = 16;
        static const uint8_t rate[4] = {0x45, 0xFA, 0, 0}; /* 8000.0f */
        ebml(&audio, 0xB5, rate, 4);
        ebml(&audio, 0x9F, &one, 1);
        ebml(&audio, 0x6264, &bits, 1);
        ebml(&track, 0xD7, &one, 1);
        ebml(&track, 0x83, &two, 1);
        ebml(&track, 0x86, "A_PCM/INT/LIT", 13);
        ebml(&track, 0xE1, audio.p, audio.n);
        ebml(&tracks, 0xAE, track.p, track.n);
        static const uint8_t zero = 0;
        ebml(&cl, 0xE7, &zero, 1);
        static const uint8_t laced[5] = {0x81, 0, 0, 0x04, 254};
        for (int i = 0; i < 2000; i++)
            ebml(&cl, 0xA3, laced, sizeof laced);
        uint8_t blk[4 + 160] = {0x81, 0, 0, 0x80};
        for (int i = 0; i < 80; i++)
            blk[4 + 2 * i] = (uint8_t)i;
        ebml(&cl, 0xA3, blk, sizeof blk);
        ebml(&seg, 0x1654AE6B, tracks.p, tracks.n);
        ebml(&seg, 0x1F43B675, cl.p, cl.n);
        ebml(&file, 0x1A45DFA3, "\x42\x82\x88matroska", 11);
        ebml(&file, 0x18538067, seg.p, seg.n);
        struct janas_audio a;
        rc = janas_audio_decode(file.p, file.n, &a, why, sizeof why);
        CHECK(rc == 0 && a.n == 80,
              "a Matroska file of empty laced frames and 80 samples: %d, %s",
              rc, rc ? why : "");
        if (rc == 0)
            janas_audio_free(&a);
        free(track.p), free(audio.p), free(tracks.p), free(cl.p);
        free(seg.p), free(file.p);
    }
    /* the sink: rates from 8 kHz, four hours at most */
    {
        size_t n = 0;
        float x[16] = {0};
        struct janas_audio_sink sk = {h_rate, h_put, &n};
        struct audio_out o = {.sink = &sk, .rate = 4000, .total = UINT64_MAX};
        CHECK(audio_put(&o, x, 16, why, sizeof why) != 0,
              "a sound of 4 kHz taken");
        o = (struct audio_out){.sink = &sk, .rate = 8000, .total = UINT64_MAX};
        CHECK(audio_put(&o, x, 16, why, sizeof why) == 0,
              "a sound of 8 kHz refused: %s", why);
        o.got = (uint64_t)8000 * 3600 * 4 - 10;
        CHECK(audio_put(&o, x, 16, why, sizeof why) != 0,
              "a sound past four hours taken");
    }
}

int main(void)
{
    hostile();
    flac_bad_frames();
    resample_coprime();
    speaker_refs();
    kinds();
    configs();
    formats();
    resampling();
    streams();
    long read = 0, refused = 0;
    char why[200];
    struct buf w[3] = {wav(1, 16, 2, 8000, 300, 0, 1, 0),
                       wav(3, 32, 1, 8000, 300, 1, 0, 0),
                       wav(1, 24, 1, 8000, 300, 0, 0, 1)};
    for (int k = 0; k < 3; k++) {
        unsigned char *b = malloc(w[k].n);
        if (!b)
            return 1;
        for (size_t cut = 0; cut <= w[k].n; cut++) {
            memcpy(b, w[k].p, cut);
            struct janas_audio a;
            if (janas_audio_decode(b, cut, &a, why, sizeof why) == 0) {
                read++;
                janas_audio_free(&a);
            } else {
                refused++;
            }
        }
        for (int i = 0; i < 3000; i++) {
            memcpy(b, w[k].p, w[k].n);
            int flips = 1 + (int)(next() % 8);
            for (int f = 0; f < flips; f++)
                b[next() % 80 % w[k].n] = (unsigned char)next();
            struct janas_audio a;
            if (janas_audio_decode(b, w[k].n, &a, why, sizeof why) == 0) {
                read++;
                janas_audio_free(&a);
            } else {
                refused++;
            }
        }
        free(b);
        free(w[k].p);
    }
    for (size_t k = 0; k < sizeof CLIPS / sizeof *CLIPS; k++) {
        const struct clip *c = &CLIPS[k];
        unsigned char *b = malloc(c->size);
        if (!b)
            return 1;
        for (size_t cut = 0; cut <= c->size; cut += 1 + cut / 16) {
            memcpy(b, c->data, cut);
            struct janas_audio a;
            if (janas_audio_decode(b, cut, &a, why, sizeof why) == 0) {
                read++;
                janas_audio_free(&a);
            } else {
                refused++;
            }
        }
        for (int i = 0; i < 400; i++) {
            memcpy(b, c->data, c->size);
            int flips = 1 + (int)(next() % 8);
            for (int f = 0; f < flips; f++) {
                /* the headers half of the time, anywhere the rest */
                size_t at = i & 1 ? next() % 200 : next();
                b[at % c->size] = (unsigned char)next();
            }
            struct janas_audio a;
            if (janas_audio_decode(b, c->size, &a, why, sizeof why) == 0) {
                read++;
                janas_audio_free(&a);
            } else {
                refused++;
            }
        }
        free(b);
    }
    if (failures) {
        fprintf(stderr, "test_audio: %d failures\n", failures);
        return 1;
    }
    printf("test_audio: ok (WAV of 11 kinds, %zu clips of other formats, "
           "resampling; broken copies: %ld read, %ld refused)\n",
           sizeof CLIPS / sizeof *CLIPS, read, refused);
    return 0;
}
