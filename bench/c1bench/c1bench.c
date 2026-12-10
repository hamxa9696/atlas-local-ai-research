/* c1bench: does "preview-then-skip neurons" (idea C1) save real time on THIS laptop?
 *
 * It builds knowledge layers (MLP) of exactly Qwen3-8B's size (4096 -> 12288 -> 4096, 4.5 bits per weight,
 * 85 MB per layer) filled with random numbers, and runs one pass over them the way the engine does, with
 * AVX2 kernels of the same shape as llama.cpp's 4-bit kernel. No model, no GPU. Variants:
 *
 *   stock   today's layout: gate rows, up rows, down rows; everything is read.
 *   noskip  the C1 file layout (2-bit preview plane + rest record per neuron) but nothing skipped.
 *           Shows what the new layout and the "add a column" kernel cost by themselves.
 *   lite    preview decides; skipped neurons skip the rest of their gate/up rows; down stays in stock layout
 *           (so its bytes are all read). Smallest engine change.
 *   full    preview decides; skipped neurons skip the rest of gate/up AND their down column
 *           (down is stored per neuron, right behind the neuron's other bits). Skipped neurons are scattered.
 *   block   as "full" but the skipped neurons are one contiguous block (best case for the memory prefetcher).
 *   gate1   NOT what Colab (f) tested: the preview looks at the gate row only (half the preview work and
 *           bytes); kept neurons read gate-lo, the whole 4-bit up row and their down column. Timing only:
 *           whether a gate-only preview can skip the same share at the same quality is an open question.
 *
 * The down column kernel ("add x_j times column j to the result") works on two kept neurons at a time in
 * 16-bit integers (one maddubs per 32 weights) and widens to 32 bits every 8 pairs. A first version in
 * floating point was 3x more processor work and made every C1 variant slower than stock (see C1-LAPTOP.md).
 *
 * Layout per 256 weights ("superblock"):
 *   4-bit: 8 scale bytes + 8 spare bytes + 128 bytes of nibbles = 144 bytes (4.5 bits per weight, as Q4_K)
 *   2-bit plane: 8 scale bytes + 64 bytes = 72 bytes (2.25 bits per weight)
 * A weight is scale * (q - 8), q = 4*hi + lo, so  row.h = 4*(hi.h) + (lo.h) - 8*sum(h): the kept neurons
 * never re-read the preview plane.
 *   preview record of neuron j: gate-hi row, up-hi row      (2 x 1152 bytes)
 *   rest record of neuron j   : gate-lo row, up-lo row      (2 x 1152 bytes)
 *   column record of neuron j : its down column, 4-bit      (2304 bytes)   three separate arrays
 *
 * Build (MSVC):  cl /O2 /arch:AVX2 /openmp /fp:fast c1bench.c
 * Run:           c1bench [threads=4] [layers=2] [K=1 tokens per pass] [skip=0.48] [reps=15] [incache=0] [highprio=0] [prefetch=1]
 *                incache=1: every row points at the same few KB, so nothing is fetched from RAM and the
 *                time left is pure processor work.
 */
#include <immintrin.h>
#include <windows.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdint.h>
#include <omp.h>

#define D 4096
#define F 12288
#define SB4 144
#define SB2 72
#define ROW4 (D / 256 * SB4)      /* 2304: one gate/up row, or one down column, 4-bit */
#define ROW2 (D / 256 * SB2)      /* 1152: one 2-bit plane of a gate/up row */
#define DROW4 (F / 256 * SB4)     /* 6912: one stock down row */
#define PREC (2 * ROW2)           /* preview record */
#define RREC (2 * ROW2 + ROW4)    /* rest record */
#define RREC1 (ROW2 + 2 * ROW4)   /* rest record, gate-only preview */
#define RSTR (2 * ROW2)           /* stride of the gate-lo/up-lo array; the down columns sit in their own array, */
#define RSTR1 (ROW2 + ROW4)       /* because one array with both made each pass step over the other's bytes     */
#define MAXT 16
#define MAXK 64
#define NV 6

static uint64_t rng = 0x9E3779B97F4A7C15ull;
static inline uint64_t rnd(void) { rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17; return rng; }

static double now(void) {
    static LARGE_INTEGER f; LARGE_INTEGER c;
    if (!f.QuadPart) QueryPerformanceFrequency(&f);
    QueryPerformanceCounter(&c);
    return (double)c.QuadPart / (double)f.QuadPart;
}

static void *big(size_t n) {
    void *p = VirtualAlloc(NULL, n, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
    if (!p) { fprintf(stderr, "out of memory (%zu MB)\n", n >> 20); exit(2); }
    return p;
}

/* random bytes; every superblock's 8 scale bytes forced into 1..63 */
static void fill(uint8_t *p, size_t n, int sb) {
    size_t i;
    for (i = 0; i + 8 <= n; i += 8) { uint64_t r = rnd(); memcpy(p + i, &r, 8); }
    for (i = 0; i + sb <= n; i += sb) { int k; for (k = 0; k < 8; k++) p[i + k] = (uint8_t)(1 + (p[i + k] % 63)); }
}

static inline int hsum256(__m256i v) {
    __m128i s = _mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0x4E));
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0xB1));
    return _mm_cvtsi128_si32(s);
}
static inline int hsum128(__m128i s) {
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0x4E));
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0xB1));
    return _mm_cvtsi128_si32(s);
}

/* 4-bit row (nsb superblocks) . 8-bit vector h; bs = sums of h per 32. Same shape as ggml's Q4_K x Q8_K kernel. */
static inline int dot4(const uint8_t *row, int nsb, const int8_t *h, const int16_t *bs) {
    const __m256i m4 = _mm256_set1_epi8(0xF);
    __m256i acc = _mm256_setzero_si256();
    __m128i accb = _mm_setzero_si128();
    int s, half;
    for (s = 0; s < nsb; s++) {
        const int8_t *sc = (const int8_t *)row;
        const uint8_t *q = row + 16;
        accb = _mm_add_epi32(accb, _mm_madd_epi16(_mm_cvtepi8_epi16(_mm_loadl_epi64((const __m128i *)sc)),
                                                  _mm_loadu_si128((const __m128i *)bs)));
        for (half = 0; half < 4; half++) {
            __m256i v = _mm256_loadu_si256((const __m256i *)(q + 32 * half));
            __m256i lo = _mm256_and_si256(v, m4), hi = _mm256_and_si256(_mm256_srli_epi16(v, 4), m4);
            __m256i pl = _mm256_maddubs_epi16(lo, _mm256_loadu_si256((const __m256i *)(h + 64 * half)));
            __m256i ph = _mm256_maddubs_epi16(hi, _mm256_loadu_si256((const __m256i *)(h + 64 * half + 32)));
            pl = _mm256_madd_epi16(pl, _mm256_set1_epi16(sc[2 * half]));
            ph = _mm256_madd_epi16(ph, _mm256_set1_epi16(sc[2 * half + 1]));
            acc = _mm256_add_epi32(acc, _mm256_add_epi32(pl, ph));
        }
        row += SB4; h += 256; bs += 8;
    }
    return hsum256(acc) - 8 * hsum128(accb);
}

/* 2-bit plane row . h   (no offset term) */
static inline int dot2(const uint8_t *row, int nsb, const int8_t *h) {
    const __m256i m3 = _mm256_set1_epi8(3);
    __m256i acc = _mm256_setzero_si256();
    int s, half;
    for (s = 0; s < nsb; s++) {
        const int8_t *sc = (const int8_t *)row;
        const uint8_t *q = row + 8;
        for (half = 0; half < 2; half++) {
            __m256i v = _mm256_loadu_si256((const __m256i *)(q + 32 * half));
            const int8_t *hh = h + 128 * half;
            __m256i p0 = _mm256_maddubs_epi16(_mm256_and_si256(v, m3), _mm256_loadu_si256((const __m256i *)hh));
            __m256i p1 = _mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(v, 2), m3), _mm256_loadu_si256((const __m256i *)(hh + 32)));
            __m256i p2 = _mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(v, 4), m3), _mm256_loadu_si256((const __m256i *)(hh + 64)));
            __m256i p3 = _mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(v, 6), m3), _mm256_loadu_si256((const __m256i *)(hh + 96)));
            p0 = _mm256_madd_epi16(p0, _mm256_set1_epi16(sc[4 * half]));
            p1 = _mm256_madd_epi16(p1, _mm256_set1_epi16(sc[4 * half + 1]));
            p2 = _mm256_madd_epi16(p2, _mm256_set1_epi16(sc[4 * half + 2]));
            p3 = _mm256_madd_epi16(p3, _mm256_set1_epi16(sc[4 * half + 3]));
            acc = _mm256_add_epi32(acc, _mm256_add_epi32(_mm256_add_epi32(p0, p1), _mm256_add_epi32(p2, p3)));
        }
        row += SB2; h += 256;
    }
    return hsum256(acc);
}

/* sum over superblocks of scale . block sums of h  (the "-8" offset term of a plane row) */
static inline int scsum(const uint8_t *row, int nsb, const int16_t *bs) {
    __m128i accb = _mm_setzero_si128();
    int s;
    for (s = 0; s < nsb; s++) {
        accb = _mm_add_epi32(accb, _mm_madd_epi16(_mm_cvtepi8_epi16(_mm_loadl_epi64((const __m128i *)row)),
                                                  _mm_loadu_si128((const __m128i *)bs)));
        row += SB2; bs += 8;
    }
    return hsum128(accb);
}

/* ---- down column kernel, two neurons at a time ----
   Column record: 16 superblocks of [8 scale bytes, 8 spare, 128 nibble bytes]. For 32 nibble bytes (chunk c of
   superblock s), byte p: lane = p/16, i = p%16; low nibble and high nibble are two different outputs.
   Result slot of (s, c, nibble n, lane, i) = s*256 + c*64 + (2n + (i>=8))*16 + lane*8 + i%8   (a fixed order
   of the 4096 outputs: the file writer simply stores the weights in this order).
   Scale index of a slot = s*8 + c*2 + lane (32 outputs share a scale, as in Q4_K). */
static inline int slot_of(int s, int c, int n, int lane, int i) { return s * 256 + c * 64 + (2 * n + (i >= 8)) * 16 + lane * 8 + (i & 7); }

/* interleave the nibbles of two columns into tmp (8192 bytes): done once per pair, reused for every token */
static inline void pair_unpack(const uint8_t *ca, const uint8_t *cb, uint8_t *tmp) {
    const __m256i m4 = _mm256_set1_epi8(0xF);
    int s, c;
    for (s = 0; s < D / 256; s++) {
        const uint8_t *qa = ca + 16, *qb = cb + 16;
        for (c = 0; c < 4; c++) {
            __m256i va = _mm256_loadu_si256((const __m256i *)(qa + 32 * c)), vb = _mm256_loadu_si256((const __m256i *)(qb + 32 * c));
            __m256i la = _mm256_and_si256(va, m4), lb = _mm256_and_si256(vb, m4);
            __m256i ha = _mm256_and_si256(_mm256_srli_epi16(va, 4), m4), hb = _mm256_and_si256(_mm256_srli_epi16(vb, 4), m4);
            _mm256_storeu_si256((__m256i *)(tmp), _mm256_unpacklo_epi8(la, lb));
            _mm256_storeu_si256((__m256i *)(tmp + 32), _mm256_unpackhi_epi8(la, lb));
            _mm256_storeu_si256((__m256i *)(tmp + 64), _mm256_unpacklo_epi8(ha, hb));
            _mm256_storeu_si256((__m256i *)(tmp + 96), _mm256_unpackhi_epi8(ha, hb));
            tmp += 128;
        }
        ca += SB4; cb += SB4;
    }
}

/* xs[b] = round(x * scale_b * q) as 8-bit, for the 128 scale blocks of a column; adds them into off[] */
static inline void col_scales(const uint8_t *col, float xq, int8_t *xs, int32_t *off) {
    int s;
    __m256 m = _mm256_set1_ps(xq);
    for (s = 0; s < D / 256; s++) {
        __m256i v = _mm256_cvtps_epi32(_mm256_mul_ps(m, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i *)col)))));
        __m128i w = _mm_packs_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
        _mm256_storeu_si256((__m256i *)(off + 8 * s), _mm256_add_epi32(_mm256_loadu_si256((const __m256i *)(off + 8 * s)), v));
        _mm_storel_epi64((__m128i *)(xs + 8 * s), _mm_packs_epi16(w, w));
        col += SB4;
    }
}

/* acc16[slot] += xsa[block]*wa[slot] + xsb[block]*wb[slot]   (weights 0..15, offset handled by off[]) */
static inline void pair_axpy(const uint8_t *tmp, const int8_t *xsa, const int8_t *xsb, int16_t *acc) {
    int g;
    for (g = 0; g < D / 64; g++) {      /* g = s*4 + c ; scale blocks 2g (lane 0) and 2g+1 (lane 1) */
        __m128i p0 = _mm_set1_epi16((short)(((uint8_t)xsa[2 * g]) | ((uint16_t)(uint8_t)xsb[2 * g] << 8)));
        __m128i p1 = _mm_set1_epi16((short)(((uint8_t)xsa[2 * g + 1]) | ((uint16_t)(uint8_t)xsb[2 * g + 1] << 8)));
        __m256i xp = _mm256_set_m128i(p1, p0);
        __m256i a0 = _mm256_loadu_si256((const __m256i *)(acc)), a1 = _mm256_loadu_si256((const __m256i *)(acc + 16));
        __m256i a2 = _mm256_loadu_si256((const __m256i *)(acc + 32)), a3 = _mm256_loadu_si256((const __m256i *)(acc + 48));
        a0 = _mm256_add_epi16(a0, _mm256_maddubs_epi16(_mm256_loadu_si256((const __m256i *)(tmp)), xp));
        a1 = _mm256_add_epi16(a1, _mm256_maddubs_epi16(_mm256_loadu_si256((const __m256i *)(tmp + 32)), xp));
        a2 = _mm256_add_epi16(a2, _mm256_maddubs_epi16(_mm256_loadu_si256((const __m256i *)(tmp + 64)), xp));
        a3 = _mm256_add_epi16(a3, _mm256_maddubs_epi16(_mm256_loadu_si256((const __m256i *)(tmp + 96)), xp));
        _mm256_storeu_si256((__m256i *)(acc), a0); _mm256_storeu_si256((__m256i *)(acc + 16), a1);
        _mm256_storeu_si256((__m256i *)(acc + 32), a2); _mm256_storeu_si256((__m256i *)(acc + 48), a3);
        tmp += 128; acc += 64;
    }
}

/* acc32 += acc16 ; acc16 = 0   (every 8 pairs: 8 x 2 x 15 x 127 = 30480 still fits 16 bits) */
static inline void flush16(int16_t *a16, int32_t *a32) {
    int i;
    for (i = 0; i < D; i += 16) {
        __m256i v = _mm256_loadu_si256((const __m256i *)(a16 + i));
        _mm256_storeu_si256((__m256i *)(a32 + i), _mm256_add_epi32(_mm256_loadu_si256((const __m256i *)(a32 + i)), _mm256_cvtepi16_epi32(_mm256_castsi256_si128(v))));
        _mm256_storeu_si256((__m256i *)(a32 + i + 8), _mm256_add_epi32(_mm256_loadu_si256((const __m256i *)(a32 + i + 8)), _mm256_cvtepi16_epi32(_mm256_extracti128_si256(v, 1))));
        _mm256_storeu_si256((__m256i *)(a16 + i), _mm256_setzero_si256());
    }
}

/* stand-in for silu (same cost in every variant; the real one is vectorised in the engine) */
static inline float act(float x) { return x * (0.5f + 0.5f * x / (1.0f + fabsf(x))); }

typedef struct {
    uint8_t *gate, *up, *down;     /* stock layout */
    uint8_t *prev, *rest;          /* C1 layout */
    uint8_t *col;                  /* down columns, one 4-bit record per neuron (its own array: see RSTR) */
    uint8_t *prev1, *rest1;        /* gate-only preview layout: [gate-hi] and [gate-lo, up 4-bit] */
    float thr, thr1;               /* skip when preview score < thr */
} Layer;

static int T = 4, NL = 2, K = 1, REPS = 15;
static double SKIP = 0.48;
static Layer *LY;
static int8_t (*H)[D];             /* K input vectors, 8-bit */
static int16_t (*HB)[D / 32];
static float (*X)[F];              /* neuron outputs (stock / lite) */
static int8_t (*XQ)[F];
static int16_t (*XB)[F / 32];
static float (*YOUT)[D];
typedef struct { int32_t a32[D]; int16_t a16[D]; int32_t off[D / 32]; int8_t xsa[D / 32], xsb[D / 32]; } Acc;   /* per thread, per token */
static Acc *ACC;                   /* T x K */
static int *LIST;                  /* neurons kept by at least one token */
static uint8_t *ANY;
static int INCACHE = 0;
#define RJ(j) (INCACHE ? ((j) & 31) : (j))     /* in-cache mode: 32 rows, about 150 KB */
#define RI(i) (INCACHE ? ((i) & 7) : (i))
static float *SCORE;               /* F x K preview scores (calibration only) */
static uint8_t *KEEPBLK;           /* F x K: block-pattern keep table */
static const float GS = 1e-5f;     /* row scale: keeps dot products in a sane range for act() */

static void quantize_x(void) {     /* 12288 floats -> 8-bit + block sums, as the engine does before "down" */
    int k, j;
    for (k = 0; k < K; k++) {
        float mx = 1e-9f;
        for (j = 0; j < F; j++) { float a = fabsf(X[k][j]); if (a > mx) mx = a; }
        for (j = 0; j < F; j++) XQ[k][j] = (int8_t)lrintf(X[k][j] * (127.0f / mx));
        for (j = 0; j < F / 32; j++) { int s = 0, i; for (i = 0; i < 32; i++) s += XQ[k][32 * j + i]; XB[k][j] = (int16_t)s; }
    }
}

static void down_stock(const Layer *L) {
    int i;
#pragma omp parallel for schedule(static) num_threads(T)
    for (i = 0; i < D; i++) {
        const uint8_t *row = L->down + (size_t)RI(i) * DROW4;
        int k;
        for (k = 0; k < K; k++) YOUT[k][i] = GS * (float)dot4(row, F / 256, XQ[k], XB[k]);
    }
}

static void pass_stock(const Layer *L) {
    int j;
#pragma omp parallel for schedule(static) num_threads(T)
    for (j = 0; j < F; j++) {
        const uint8_t *g = L->gate + (size_t)RJ(j) * ROW4, *u = L->up + (size_t)RJ(j) * ROW4;
        int k;
        for (k = 0; k < K; k++)
            X[k][j] = act(GS * (float)dot4(g, D / 256, H[k], HB[k])) * (GS * (float)dot4(u, D / 256, H[k], HB[k]));
    }
    quantize_x();
    down_stock(L);
}

typedef struct { float g4[MAXK], u4[MAXK]; uint64_t keep; } NSt;
static int PF = 1;                 /* software prefetch + look-ahead on/off */
#define MB 8                       /* neurons previewed ahead before their kept rows are read */

static inline void fetch(const uint8_t *p, int len) { int o; if (PF) for (o = 0; o < len; o += 64) _mm_prefetch((const char *)p + o, _MM_HINT_T0); }

/* preview neuron j for every token; decide; ask the memory for the rest of the kept neuron's rows */
static inline void stage_a(const Layer *L, int mode, int pattern, int score, int j, NSt *st) {
    const uint8_t *p = mode == 2 ? L->prev1 + (size_t)RJ(j) * ROW2 : L->prev + (size_t)RJ(j) * PREC;
    int kk;
    st->keep = 0;
    for (kk = 0; kk < K; kk++) {
        int bg = scsum(p, D / 256, HB[kk]), keep;
        float g4 = (float)(4 * dot2(p, D / 256, H[kk]) - 8 * bg), u4 = 0.0f, sc;
        if (mode == 2) sc = fabsf(act(GS * (g4 + 1.5f * (float)bg)));
        else {
            int bu = scsum(p + ROW2, D / 256, HB[kk]);
            u4 = (float)(4 * dot2(p + ROW2, D / 256, H[kk]) - 8 * bu);
            sc = fabsf(act(GS * (g4 + 1.5f * (float)bg)) * (GS * (u4 + 1.5f * (float)bu)));
        }
        st->g4[kk] = g4; st->u4[kk] = u4;
        if (score) { SCORE[(size_t)j * K + kk] = sc; continue; }
        keep = pattern == 2 ? 1 : pattern == 1 ? KEEPBLK[(size_t)j * K + kk] : sc >= (mode == 2 ? L->thr1 : L->thr);
        if (keep) st->keep |= 1ull << kk;
    }
    if (st->keep) {
        if (mode == 2) fetch(L->rest1 + (size_t)RJ(j) * RSTR1, RSTR1); else fetch(L->rest + (size_t)RJ(j) * RSTR, RSTR);
    }
}

/* kept tokens of neuron j: read the rest of its rows, compute the exact neuron output */
static inline void stage_b(const Layer *L, int mode, int j, const NSt *st) {
    const uint8_t *r = mode == 2 ? L->rest1 + (size_t)RJ(j) * RSTR1 : L->rest + (size_t)RJ(j) * RSTR;
    int kk;
    for (kk = 0; kk < K; kk++) {
        if (!((st->keep >> kk) & 1)) { X[kk][j] = 0.0f; continue; }
        if (mode == 2) X[kk][j] = act(GS * (st->g4[kk] + (float)dot2(r, D / 256, H[kk]))) * (GS * (float)dot4(r + ROW2, D / 256, H[kk], HB[kk]));
        else X[kk][j] = act(GS * (st->g4[kk] + (float)dot2(r, D / 256, H[kk]))) * (GS * (st->u4[kk] + (float)dot2(r + ROW2, D / 256, H[kk])));
    }
    ANY[j] = (uint8_t)(st->keep != 0);
}

/* mode 0 = lite (down stays stock), 1 = full (down column per neuron), 2 = gate-only preview + column.
   pattern 0 = threshold, 1 = block table, 2 = keep all.
   score != 0: only record preview scores (calibration). Returns rest records touched. */
static long pass_c1(const Layer *L, int mode, int pattern, int score) {
    long touched = 0;
    int c, j, t, k, i, n = 0, npairs, pi;
    /* phase 1: preview every neuron (8 ahead); kept ones read the rest of their gate/up rows */
#pragma omp parallel for schedule(dynamic, 1) num_threads(T)
    for (c = 0; c < F / 128; c++) {
        NSt st[2][MB];
        int nb = 128 / MB, bb, q;
        for (bb = 0; bb <= nb; bb++) {
            if (bb < nb) for (q = 0; q < MB; q++) stage_a(L, mode, pattern, score, c * 128 + bb * MB + q, &st[bb & 1][q]);
            if (bb > 0 && !score) for (q = 0; q < MB; q++) stage_b(L, mode, c * 128 + (bb - 1) * MB + q, &st[(bb - 1) & 1][q]);
        }
    }
    if (score) return 0;
    for (j = 0; j < F; j++) if (ANY[j]) LIST[n++] = j;
    touched = n;
    if (mode == 0) { quantize_x(); down_stock(L); return touched; }
    /* phase 2: 8-bit scale of the neuron outputs per token */
    {
        static float xq[MAXK];
        const uint8_t *cbase = L->col;
        size_t cstride = ROW4;
        for (k = 0; k < K; k++) {
            float mx = 1e-9f;
            for (j = 0; j < F; j++) { float a = fabsf(X[k][j]); if (a > mx) mx = a; }
            xq[k] = 127.0f / (mx * 63.0f);
        }
        memset(ACC, 0, sizeof(Acc) * (size_t)T * K);
        npairs = (n + 1) / 2;
        /* phase 3: add the kept columns, two neurons at a time */
#pragma omp parallel num_threads(T)
        {
            __declspec(align(32)) uint8_t tmp[2 * D];
            Acc *A = ACC + (size_t)omp_get_thread_num() * K;
            int cnt = 0, kk;
#pragma omp for schedule(static)
            for (pi = 0; pi < npairs; pi++) {
                int ja = LIST[2 * pi], jb = (2 * pi + 1 < n) ? LIST[2 * pi + 1] : -1;
                const uint8_t *ca = cbase + (size_t)RJ(ja) * cstride;
                const uint8_t *cb = jb >= 0 ? cbase + (size_t)RJ(jb) * cstride : ca;
                if (pi + 1 < npairs) {      /* ask the memory for the next pair's columns while this pair is worked on */
                    fetch(cbase + (size_t)RJ(LIST[2 * pi + 2]) * cstride, ROW4);
                    if (2 * pi + 3 < n) fetch(cbase + (size_t)RJ(LIST[2 * pi + 3]) * cstride, ROW4);
                }
                pair_unpack(ca, cb, tmp);
                for (kk = 0; kk < K; kk++) {
                    float xa = X[kk][ja], xb = jb >= 0 ? X[kk][jb] : 0.0f;
                    if (xa == 0.0f && xb == 0.0f) continue;
                    col_scales(ca, xa * xq[kk], A[kk].xsa, A[kk].off);
                    col_scales(cb, xb * xq[kk], A[kk].xsb, A[kk].off);
                    pair_axpy(tmp, A[kk].xsa, A[kk].xsb, A[kk].a16);
                }
                if (++cnt == 8) { for (kk = 0; kk < K; kk++) flush16(A[kk].a16, A[kk].a32); cnt = 0; }
            }
            for (kk = 0; kk < K; kk++) flush16(A[kk].a16, A[kk].a32);
        }
        for (k = 0; k < K; k++) for (i = 0; i < D; i++) {
            int blk = (i / 256) * 8 + ((i % 256) / 64) * 2 + ((i % 16) / 8), sum = 0;
            for (t = 0; t < T; t++) sum += ACC[(size_t)t * K + k].a32[i] - 8 * ACC[(size_t)t * K + k].off[blk];
            YOUT[k][i] = GS * (float)sum / xq[k];
        }
    }
    return touched;
}

static int cmpf(const void *a, const void *b) { float x = *(const float *)a, y = *(const float *)b; return (x > y) - (x < y); }
static int cmpd(const void *a, const void *b) { double x = *(const double *)a, y = *(const double *)b; return (x > y) - (x < y); }

static int selfcheck(void) {
    /* 1. plane kernels reproduce the 4-bit kernel exactly on the same weights */
    static uint8_t w[D], r4[ROW4], hi[ROW2], lo[ROW2];
    int i, s, ok = 1, a, b;
    for (i = 0; i < D; i++) w[i] = (uint8_t)(rnd() & 15);
    for (s = 0; s < D / 256; s++) {
        uint8_t *q4 = r4 + s * SB4, *qh = hi + s * SB2, *ql = lo + s * SB2;
        const uint8_t *ww = w + 256 * s;
        memset(q4, 0, SB4); memset(qh, 0, SB2); memset(ql, 0, SB2);
        for (i = 0; i < 8; i++) { uint8_t sc = (uint8_t)(1 + rnd() % 63); q4[i] = qh[i] = ql[i] = sc; }
        for (a = 0; a < 4; a++) for (i = 0; i < 32; i++) q4[16 + 32 * a + i] = (uint8_t)(ww[64 * a + i] | (ww[64 * a + 32 + i] << 4));
        for (a = 0; a < 2; a++) for (i = 0; i < 32; i++) for (b = 0; b < 4; b++) {
            uint8_t v = ww[128 * a + 32 * b + i];
            qh[8 + 32 * a + i] |= (uint8_t)((v >> 2) << (2 * b));
            ql[8 + 32 * a + i] |= (uint8_t)((v & 3) << (2 * b));
        }
    }
    a = dot4(r4, D / 256, H[0], HB[0]);
    b = 4 * dot2(hi, D / 256, H[0]) + dot2(lo, D / 256, H[0]) - 8 * scsum(hi, D / 256, HB[0]);
    {   /* scalar reference */
        long long sr = 0;
        for (i = 0; i < D; i++) sr += (long long)r4[(i / 256) * SB4 + (i % 256) / 32] * ((int)w[i] - 8) * H[0][i];
        printf("selfcheck dot: 4-bit kernel %d, planes %d, scalar %lld -> %s\n", a, b, sr, (a == b && a == sr) ? "ok" : "MISMATCH");
        if (!(a == b && a == sr)) ok = 0;
    }
    /* 2. pair column kernel against scalar: two columns (r4 and a shifted copy), fixed 8-bit multipliers */
    {
        static uint8_t cb[ROW4], tmp[2 * D];
        static Acc A;
        int c, n, lane, bad = 0;
        memcpy(cb, r4, ROW4);
        for (i = 16; i < ROW4; i++) if ((i % SB4) >= 16) cb[i] = (uint8_t)(r4[i] * 7 + 3);
        memset(&A, 0, sizeof A);
        col_scales(r4, 1.9f, A.xsa, A.off);
        col_scales(cb, -1.7f, A.xsb, A.off);
        pair_unpack(r4, cb, tmp);
        pair_axpy(tmp, A.xsa, A.xsb, A.a16);
        flush16(A.a16, A.a32);
        for (s = 0; s < D / 256; s++) for (c = 0; c < 4; c++) for (n = 0; n < 2; n++) for (lane = 0; lane < 2; lane++) for (i = 0; i < 16; i++) {
            int blk = s * 8 + c * 2 + lane;
            uint8_t ba = r4[s * SB4 + 16 + 32 * c + 16 * lane + i], bb = cb[s * SB4 + 16 + 32 * c + 16 * lane + i];
            int wa = n ? ba >> 4 : ba & 15, wb = n ? bb >> 4 : bb & 15;
            int xa = (int)lrintf(1.9f * (float)(int8_t)r4[s * SB4 + c * 2 + lane]), xb = (int)lrintf(-1.7f * (float)(int8_t)cb[s * SB4 + c * 2 + lane]);
            int want = xa * (wa - 8) + xb * (wb - 8);
            int got = A.a32[slot_of(s, c, n, lane, i)] - 8 * A.off[blk];
            if (want != got) bad++;
        }
        printf("selfcheck column kernel: %d of %d outputs differ from scalar -> %s\n", bad, D, bad ? "MISMATCH" : "ok");
        if (bad) ok = 0;
    }
    return ok;
}

int main(int argc, char **argv) {
    int l, k, i, j, rep, v;
    size_t stock_bytes = (size_t)2 * F * ROW4 + (size_t)D * DROW4;
    const char *names[NV] = {"stock", "noskip", "lite", "full", "block", "gate1"};
    double *tm[NV], best[NV], med[NV];
    long touched[NV] = {0};
    if (argc > 1) T = atoi(argv[1]);
    if (argc > 2) NL = atoi(argv[2]);
    if (argc > 3) K = atoi(argv[3]);
    if (argc > 4) SKIP = atof(argv[4]);
    if (argc > 5) REPS = atoi(argv[5]);
    if (argc > 6) INCACHE = atoi(argv[6]);
    if (argc > 8) PF = atoi(argv[8]);
    if (argc > 7 && atoi(argv[7])) SetPriorityClass(GetCurrentProcess(), HIGH_PRIORITY_CLASS);   /* measure through background load */
    if (T < 1 || T > MAXT || K < 1 || K > MAXK || NL < 1 || REPS < 3) { fprintf(stderr, "bad arguments\n"); return 2; }
    omp_set_num_threads(T);

    H = big(sizeof(*H) * K); HB = big(sizeof(*HB) * K); X = big(sizeof(*X) * K); XQ = big(sizeof(*XQ) * K);
    XB = big(sizeof(*XB) * K); YOUT = big(sizeof(*YOUT) * K); ACC = big(sizeof(Acc) * (size_t)T * K);
    LIST = big(sizeof(int) * F); ANY = big(F);
    SCORE = big(sizeof(float) * (size_t)F * K); KEEPBLK = big((size_t)F * K);
    for (k = 0; k < K; k++) {
        for (i = 0; i < D; i++) H[k][i] = (int8_t)((int)(rnd() % 255) - 127);
        for (j = 0; j < D / 32; j++) { int s = 0; for (i = 0; i < 32; i++) s += H[k][32 * j + i]; HB[k][j] = (int16_t)s; }
    }
    if (!selfcheck()) return 1;

    LY = calloc(NL, sizeof(Layer));
    for (l = 0; l < NL; l++) {
        LY[l].gate = big((size_t)F * ROW4); LY[l].up = big((size_t)F * ROW4); LY[l].down = big((size_t)D * DROW4);
        LY[l].prev = big((size_t)F * PREC); LY[l].rest = big((size_t)F * RSTR); LY[l].col = big((size_t)F * ROW4);
        fill(LY[l].gate, (size_t)F * ROW4, SB4); fill(LY[l].up, (size_t)F * ROW4, SB4); fill(LY[l].down, (size_t)D * DROW4, SB4);
        fill(LY[l].prev, (size_t)F * PREC, SB2);
        fill(LY[l].rest, (size_t)F * RSTR, SB2); fill(LY[l].col, (size_t)F * ROW4, SB4);
        /* threshold = the SKIP quantile of this layer's preview scores (the real decision path, exact rate) */
        pass_c1(&LY[l], 1, 0, 1);
        qsort(SCORE, (size_t)F * K, sizeof(float), cmpf);
        LY[l].thr = SCORE[(size_t)((double)F * K * SKIP)];
        LY[l].prev1 = big((size_t)F * ROW2); LY[l].rest1 = big((size_t)F * RSTR1);
        fill(LY[l].prev1, (size_t)F * ROW2, SB2);
        for (j = 0; j < F; j++) {
            uint8_t *r = LY[l].rest1 + (size_t)j * RSTR1;
            fill(r, ROW2, SB2); fill(r + ROW2, ROW4, SB4);
        }
        pass_c1(&LY[l], 2, 0, 1);
        qsort(SCORE, (size_t)F * K, sizeof(float), cmpf);
        LY[l].thr1 = SCORE[(size_t)((double)F * K * SKIP)];
    }
    /* block pattern: the same neurons are skipped for every token, as one contiguous run */
    for (j = 0; j < F; j++) for (k = 0; k < K; k++) KEEPBLK[(size_t)j * K + k] = (uint8_t)(j < (int)(F * (1.0 - SKIP) + 0.5));

    for (v = 0; v < NV; v++) tm[v] = malloc(sizeof(double) * REPS);
    for (rep = -1; rep < REPS; rep++) {            /* rep -1 = warm-up; variants interleaved so background load hits all alike */
        for (v = 0; v < NV; v++) {
            long tc = 0;
            double t0 = now();
            for (l = 0; l < NL; l++) {
                if (v == 0) pass_stock(&LY[l]);
                else if (v == 1) tc += pass_c1(&LY[l], 1, 2, 0);
                else if (v == 2) tc += pass_c1(&LY[l], 0, 0, 0);
                else if (v == 3) tc += pass_c1(&LY[l], 1, 0, 0);
                else if (v == 4) tc += pass_c1(&LY[l], 1, 1, 0);
                else tc += pass_c1(&LY[l], 2, 0, 0);
            }
            if (rep >= 0) tm[v][rep] = (now() - t0) / NL;
            touched[v] = tc / NL;
        }
    }
    printf("config: threads=%d layers=%d tokens_per_pass=%d skip=%.2f reps=%d incache=%d prefetch=%d  (layer = %.1f MB stock)\n",
           T, NL, K, SKIP, REPS, INCACHE, PF, stock_bytes / 1e6);
    printf("%-7s %10s %10s %9s %9s %9s %9s\n", "variant", "best ms", "median ms", "MB read", "GB/s", "x best", "x median");
    for (v = 0; v < NV; v++) {
        qsort(tm[v], REPS, sizeof(double), cmpd);
        best[v] = tm[v][0]; med[v] = tm[v][REPS / 2];
    }
    for (v = 0; v < NV; v++) {
        double bytes = (double)stock_bytes;
        if (v == 1 || v == 3 || v == 4) bytes = (double)F * PREC + (double)touched[v] * RREC;
        if (v == 2) bytes = (double)F * PREC + (double)touched[v] * 2 * ROW2 + (double)D * DROW4;
        if (v == 5) bytes = (double)F * ROW2 + (double)touched[v] * RREC1;
        printf("%-7s %10.3f %10.3f %9.1f %9.2f %9.3f %9.3f\n", names[v], best[v] * 1e3, med[v] * 1e3, bytes / 1e6,
               bytes / 1e9 / best[v], best[0] / best[v], med[0] / med[v]);
        printf("JSON {\"variant\":\"%s\",\"threads\":%d,\"k\":%d,\"skip\":%.2f,\"incache\":%d,\"best_ms\":%.4f,\"median_ms\":%.4f,\"mb\":%.2f,\"speedup_best\":%.4f,\"speedup_median\":%.4f}\n",
               names[v], T, K, SKIP, INCACHE, best[v] * 1e3, med[v] * 1e3, bytes / 1e6, best[0] / best[v], med[0] / med[v]);
    }
    printf("checksum %g\n", (double)YOUT[0][0] + YOUT[K - 1][D - 1]);
    return 0;
}
