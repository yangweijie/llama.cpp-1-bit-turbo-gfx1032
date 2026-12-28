// test-fitq-t3.cpp: checks the FITQ 1.0 t3 SyAv mirror type (cluaiz: fork-only).
//
// Verifies the type traits, the normative 24-word tail-biting SyAv decoder against the
// 32-tile golden digest from scratch/pack-of-pups/tools/fitq_t3.py, and the CPU
// dequantizer (Hadamard-256 + per-row fp16 scale + shared fp32 unit) against an
// independent reference.

#include "ggml.h"

#define GGML_COMMON_DECL_CPP
#include "../ggml/src/ggml-common.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>

extern "C" {
void dequantize_row_fitq_t3(const block_fitq_t3 * GGML_RESTRICT x, float * GGML_RESTRICT y, int64_t k);
}

static int g_fails = 0;

static void check(bool ok, const char * what) {
    if (!ok) {
        fprintf(stderr, "FAIL: %s\n", what);
        g_fails++;
    }
}

static uint32_t next_rng(uint64_t & s) {
    s = s * 6364136223846793005ull + 1442695040888963407ull;
    return (uint32_t) (s >> 32);
}

static uint32_t extract_msb(const uint32_t * w, int start, int count) {
    const int wi = start >> 5;
    const int bo = start & 31;
    const uint64_t hi = w[wi];
    const uint64_t lo = (bo + count > 32) ? w[wi + 1] : 0;
    const uint64_t pair = (hi << 32) | lo;
    const uint64_t mask = (count == 32) ? 0xFFFFFFFFull : ((1ull << count) - 1);
    return (uint32_t) ((pair >> (64 - bo - count)) & mask);
}

static uint32_t circular_window(const uint32_t * w, int total_bits, int end_bit, int L) {
    if (end_bit >= L) {
        return extract_msb(w, end_bit - L, L);
    }
    const int wrap = L - end_bit;
    return (extract_msb(w, total_bits - wrap, wrap) << end_bit) | extract_msb(w, 0, end_bit);
}

static void decode_t3(const uint32_t * w, uint8_t q[256]) {
    static const uint32_t K[4] = { 0x229C08B7u, 0x1721C301u, 0x1CBE79B1u, 0xEF93FDEDu };
    for (int t = 0; t < 64; ++t) {
        const uint32_t x = circular_window(w, 768, (t + 1) * 12, 32);
        const uint32_t p = x * K[t & 3];
        const uint32_t r = ((p & 0x87878787u) * 0x11u) + p;
        q[4 * t + 0] = (uint8_t) (r & 0xFF);
        q[4 * t + 1] = (uint8_t) ((r >> 8) & 0xFF);
        q[4 * t + 2] = (uint8_t) ((r >> 16) & 0xFF);
        q[4 * t + 3] = (uint8_t) ((r >> 24) & 0xFF);
    }
}

int main() {
    check((int) GGML_TYPE_FITQ_T3 == 46, "GGML_TYPE_FITQ_T3 is 46");
    check(ggml_blck_size(GGML_TYPE_FITQ_T3) == 256, "fitq_t3 blck_size");
    check(ggml_type_size(GGML_TYPE_FITQ_T3) == 100, "fitq_t3 type_size");
    check(ggml_type_size(GGML_TYPE_FITQ_T3) == sizeof(block_fitq_t3), "fitq_t3 sizeof");
    check(ggml_row_size(GGML_TYPE_FITQ_T3, 512) == 200, "fitq_t3 row_size 512");
    check(strcmp(ggml_type_name(GGML_TYPE_FITQ_T3), "fitq_t3") == 0, "fitq_t3 type_name");
    check(ggml_is_quantized(GGML_TYPE_FITQ_T3), "fitq_t3 is_quantized");

    // Golden digest from fitq_t3.py (32 deterministic rings)
    static const uint8_t FIRST16[16] = {
        0x64, 0x22, 0x6b, 0x6d, 0xd4, 0x81, 0xb4, 0x9f,
        0x9c, 0x7b, 0x61, 0xae, 0x00, 0x61, 0x5e, 0x44,
    };
    uint64_t rng = 0x9E3779B97F4A7C15ull;
    uint32_t h = 2166136261u;
    uint8_t first16[16] = {};
    for (int tile = 0; tile < 32; ++tile) {
        uint32_t words[24];
        for (int i = 0; i < 24; ++i) {
            words[i] = next_rng(rng);
        }
        uint8_t q[256];
        decode_t3(words, q);
        if (tile == 0) {
            memcpy(first16, q, 16);
        }
        for (int i = 0; i < 256; ++i) {
            h ^= q[i];
            h = h * 16777619u;
        }
    }
    check(memcmp(first16, FIRST16, 16) == 0, "fitq_t3 golden first 16 bytes");
    check(h == 0x635b1a87u, "fitq_t3 golden fnv1a digest");

    // CPU dequantizer: compare against an independent reference for one ring
    block_fitq_t3 blk = {};
    rng = 0x9E3779B97F4A7C15ull;
    for (int i = 0; i < 24; ++i) {
        blk.qs[i] = next_rng(rng);
    }
    blk.s_row = ggml_fp32_to_fp16(0.012345f);

    uint8_t q[256];
    decode_t3(blk.qs, q);
    float ref[256];
    const float scale = ggml_fp16_to_fp32(blk.s_row) * GGML_FITQ_T3_UNIT;
    for (int i = 0; i < 256; ++i) {
        ref[i] = ((float) q[i] - GGML_FITQ_T3_CENTRE) * scale;
    }
    for (int hh = 1; hh < 256; hh <<= 1) {
        for (int b = 0; b < 256; b += 2 * hh) {
            for (int j = 0; j < hh; ++j) {
                const float u = ref[b + j];
                const float v = ref[b + j + hh];
                ref[b + j] = u + v;
                ref[b + j + hh] = u - v;
            }
        }
    }
    for (int i = 0; i < 256; ++i) {
        ref[i] *= (1.0f / 16.0f);
    }
    float got[256];
    dequantize_row_fitq_t3(&blk, got, 256);
    double max_err = 0.0;
    for (int i = 0; i < 256; ++i) {
        max_err = std::max(max_err, (double) std::fabs(got[i] - ref[i]));
    }
    check(max_err < 1e-7, "fitq_t3 CPU dequantizer matches reference");

    if (g_fails == 0) {
        printf("test-fitq-t3: PASS\n");
    } else {
        printf("test-fitq-t3: %d failure(s)\n", g_fails);
    }
    return g_fails != 0;
}
