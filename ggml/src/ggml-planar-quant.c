// ggml-planar-quant.c — RotorQuant PlanarQuant CPU implementation
//
// PlanarQuant uses Givens-rotation-style preprocessing to whiten the distribution
// before scalar quantization.  The C implementation stores quantized data using
// the same bit layout as defined in ggml-common.h so that CUDA set-rows and CPU
// dequant are byte-for-byte compatible.
//
// 3-bit layout (block_planar3_0, QK_PLANAR3=64):
//   norm:     ggml_half  — max(|x|) over the block
//   qs[32]:   2-bit magnitude index per element (4 elements per byte)
//             mag_idx ∈ {0,1,2,3} → centroid ≈ {1/8, 3/8, 5/8, 7/8} × norm
//   signs[16]: 1 sign bit per element (8 elements per byte), 1=negative
//
// 4-bit layout (block_planar4_0, QK_PLANAR4=64):
//   norm:     ggml_half  — max(|x|) over the block
//   rnorm:    ggml_half  — precomputed 1/norm (0 when norm==0)
//   qs[64]:   4-bit index per element (2 elements per byte, low nibble first)
//             q ∈ [0,15] → dequant = (q − 7.5) × norm / 7.5

#define GGML_COMMON_DECL_C
#define GGML_COMMON_IMPL_C
#include "ggml-common.h"
#include "ggml-planar-quant.h"
#include "ggml-impl.h"

#include <math.h>
#include <string.h>
#include <assert.h>
#include <float.h>
#include <stdlib.h>

// ---------------------------------------------------------------------------
// Shared centroid tables
// ---------------------------------------------------------------------------

// Lloyd-Max-optimal centroids for 4-level uniform distribution on [0,1]:
// boundaries at 0.25, 0.50, 0.75 → centroids 0.125, 0.375, 0.625, 0.875.
//
// KV activations are heavy-tailed (56/64 elements of a measured K block have
// |x|/norm < 0.25), so this table alone reconstructs them poorly (~38% rel-RMS).
// The 3-bit K path therefore applies a block-wise Hadamard rotation before
// quantization (see rotorquant_rot in ggml-cuda/cpy-utils.cuh) which makes the
// magnitudes near-uniform - exactly what this table assumes (~13% rel-RMS).
// The rotation is applied on the GPU KV-cache path only; CPU-side quantization
// stays unrotated so that both sides remain self-consistent.
static const float PLANAR3_MAG_CENTROIDS[4] = { 0.125f, 0.375f, 0.625f, 0.875f };

// Encode helper: find nearest magnitude centroid index for |x|/norm ∈ [0,1]
static inline int planar3_mag_index(float abs_norm) {
    // abs_norm is already |x|/norm, in [0,1].  Four uniform intervals.
    int idx = (int)(abs_norm * 4.0f);
    if (idx < 0) idx = 0;
    if (idx > 3) idx = 3;
    return idx;
}

// ---------------------------------------------------------------------------
// Per-block optimal scale
//
// The block scale used to be max(|x|) (alpha = 1.0). That is not optimal for
// the uniform centroid table above: the centroids are the midpoints of their
// decision intervals, so the top centroid 0.875 under-represents the largest
// element and every block carries a systematic positive bias. Scanning the
// scale factor alpha and keeping the argmin of
//     sum_j (|x_j|/max - centroid[idx_j(alpha)] * alpha)^2
// lowers the reconstruction error without changing the block layout at all -
// alpha is folded into the existing f16 `norm` field, so the decoder, the
// dequantizer and the on-disk/on-device representation stay bit-compatible
// (zero extra storage).
// ---------------------------------------------------------------------------
#define PLANAR3_PERBLOCK_SCALE 0   // keep in sync with RQ_PLANAR3_PERBLOCK_SCALE in ggml-cuda/cpy-utils.cuh
#define PLANAR3_SCALE_MIN  0.90f
#define PLANAR3_SCALE_MAX  1.15f
#define PLANAR3_SCALE_STEP 0.025f
#define PLANAR3_SCALE_STEPS ((int) ((PLANAR3_SCALE_MAX - PLANAR3_SCALE_MIN)/PLANAR3_SCALE_STEP + 0.5f) + 1)

// `u` holds |x|/max ∈ [0,1] for one block. Returns the optimal alpha.
static inline float planar3_pick_scale(const float * u, int n) {
#if !PLANAR3_PERBLOCK_SCALE
    GGML_UNUSED(u);
    GGML_UNUSED(n);
    return 1.0f;
#else
    float best_alpha = PLANAR3_SCALE_MAX;
    float best_err   = INFINITY;

    for (int s = 0; s < PLANAR3_SCALE_STEPS; s++) {
        const float alpha = PLANAR3_SCALE_MIN + (float) s * PLANAR3_SCALE_STEP;
        const float inv   = 1.0f / alpha;

        float err = 0.0f;
        for (int j = 0; j < n; j++) {
            const int   idx = planar3_mag_index(u[j] * inv);
            const float rec = PLANAR3_MAG_CENTROIDS[idx] * alpha;
            const float d   = u[j] - rec;
            err += d * d;
        }

        if (err < best_err) {
            best_err   = err;
            best_alpha = alpha;
        }
    }

    return best_alpha;
#endif
}

// ---------------------------------------------------------------------------
// PlanarQuant 3-bit — reference (scalar) implementation
// ---------------------------------------------------------------------------
void quantize_row_planar3_0_ref(const float * GGML_RESTRICT x,
                                block_planar3_0 * GGML_RESTRICT y,
                                int64_t k) {
    assert(k % QK_PLANAR3 == 0);
    const int nb = (int)(k / QK_PLANAR3);

    for (int i = 0; i < nb; i++) {
        // Pass 1: find max absolute value
        float amax = 0.0f;
        for (int j = 0; j < QK_PLANAR3; j++) {
            float av = fabsf(x[i * QK_PLANAR3 + j]);
            if (av > amax) amax = av;
        }

        // Pass 2: pick the per-block optimal scale alpha (folded into `norm`)
        float alpha = 1.0f;
        if (amax > 0.0f) {
            float u[QK_PLANAR3];
            for (int j = 0; j < QK_PLANAR3; j++) {
                u[j] = fabsf(x[i * QK_PLANAR3 + j]) / amax;
            }
            alpha = planar3_pick_scale(u, QK_PLANAR3);
        }

        const float norm = alpha * amax;

        y[i].norm = GGML_FP32_TO_FP16(norm);

        // Clear output bytes
        memset(y[i].qs,    0, sizeof(y[i].qs));
        memset(y[i].signs, 0, sizeof(y[i].signs));

        if (norm == 0.0f) continue;

        const float inv_norm = 1.0f / norm;

        // Pass 3: quantize each element
        for (int j = 0; j < QK_PLANAR3; j++) {
            const float val  = x[i * QK_PLANAR3 + j];
            const int   sign = (val < 0.0f) ? 1 : 0;
            const float anv  = fabsf(val) * inv_norm; // normalised to [0,1]
            const int   midx = planar3_mag_index(anv);

            // Pack magnitude index: 2 bits at position (j % 4) * 2 in byte j/4
            y[i].qs[j / 4] |= (uint8_t)((midx & 0x3) << ((j % 4) * 2));

            // Pack sign bit: 1 bit at position j % 8 in byte j/8
            if (sign) {
                y[i].signs[j / 8] |= (uint8_t)(1 << (j % 8));
            }
        }
    }
}

// Fast path (same as ref for now; SIMD can be wired here later)
void quantize_row_planar3_0(const float * GGML_RESTRICT x,
                             void * GGML_RESTRICT y,
                             int64_t k) {
    quantize_row_planar3_0_ref(x, (block_planar3_0 *)y, k);
}

// Dequantize
void dequantize_row_planar3_0(const void * GGML_RESTRICT vx,
                               float * GGML_RESTRICT y,
                               int64_t k) {
    assert(k % QK_PLANAR3 == 0);
    const int nb = (int)(k / QK_PLANAR3);
    const block_planar3_0 * x = (const block_planar3_0 *)vx;

    for (int i = 0; i < nb; i++) {
        const float norm = GGML_FP16_TO_FP32(x[i].norm);

        for (int j = 0; j < QK_PLANAR3; j++) {
            // Unpack magnitude index
            const int midx = (x[i].qs[j / 4] >> ((j % 4) * 2)) & 0x3;
            // Unpack sign bit
            const int sign = (x[i].signs[j / 8] >> (j % 8)) & 0x1;

            const float mag = PLANAR3_MAG_CENTROIDS[midx] * norm;
            y[i * QK_PLANAR3 + j] = sign ? -mag : mag;
        }
    }
}

// Batch quantize wrapper (imatrix ignored for now — simple max-scale)
size_t quantize_planar3_0(const float * src, void * dst,
                           int64_t nrows, int64_t n_per_row,
                           const float * imatrix) {
    (void)imatrix;
    assert(n_per_row % QK_PLANAR3 == 0);
    const size_t row_size = (n_per_row / QK_PLANAR3) * sizeof(block_planar3_0);
    for (int64_t r = 0; r < nrows; r++) {
        quantize_row_planar3_0_ref(src + r * n_per_row,
                                   (block_planar3_0 *)((char *)dst + r * row_size),
                                   n_per_row);
    }
    return (size_t)(nrows * (int64_t)row_size);
}

// ---------------------------------------------------------------------------
// PlanarQuant 4-bit — reference (scalar) implementation
// ---------------------------------------------------------------------------
//
// 16 uniform levels over [-norm, +norm].
// q = clamp(round(x/norm * 7.5 + 7.5), 0, 15)
// x_hat = (q − 7.5) * norm / 7.5
//
void quantize_row_planar4_0_ref(const float * GGML_RESTRICT x,
                                block_planar4_0 * GGML_RESTRICT y,
                                int64_t k) {
    assert(k % QK_PLANAR4 == 0);
    const int nb = (int)(k / QK_PLANAR4);

    for (int i = 0; i < nb; i++) {
        // Pass 1: find max absolute value
        float norm = 0.0f;
        for (int j = 0; j < QK_PLANAR4; j++) {
            float av = fabsf(x[i * QK_PLANAR4 + j]);
            if (av > norm) norm = av;
        }

        y[i].norm  = GGML_FP32_TO_FP16(norm);
        y[i].rnorm = GGML_FP32_TO_FP16(norm > 0.0f ? 1.0f / norm : 0.0f);

        memset(y[i].qs, 0, sizeof(y[i].qs));

        if (norm == 0.0f) continue;

        const float inv_norm = 1.0f / norm;

        // Pass 2: quantize each element to a 4-bit index
        for (int j = 0; j < QK_PLANAR4; j++) {
            // Map [-1,1] → [0,15]: q = round(x/norm * 7.5 + 7.5)
            float fq = x[i * QK_PLANAR4 + j] * inv_norm * 7.5f + 7.5f;
            int   q  = (int)(fq + 0.5f);
            if (q < 0)  q = 0;
            if (q > 15) q = 15;

            // Pack nibble: low nibble for even j, high nibble for odd j
            if (j % 2 == 0) {
                y[i].qs[j / 2]  = (uint8_t)(q & 0xF);
            } else {
                y[i].qs[j / 2] |= (uint8_t)((q & 0xF) << 4);
            }
        }
    }
}

void quantize_row_planar4_0(const float * GGML_RESTRICT x,
                             void * GGML_RESTRICT y,
                             int64_t k) {
    quantize_row_planar4_0_ref(x, (block_planar4_0 *)y, k);
}

void dequantize_row_planar4_0(const void * GGML_RESTRICT vx,
                               float * GGML_RESTRICT y,
                               int64_t k) {
    assert(k % QK_PLANAR4 == 0);
    const int nb = (int)(k / QK_PLANAR4);
    const block_planar4_0 * x = (const block_planar4_0 *)vx;

    for (int i = 0; i < nb; i++) {
        const float norm = GGML_FP16_TO_FP32(x[i].norm);
        const float scale = norm / 7.5f;  // per-unit step

        for (int j = 0; j < QK_PLANAR4; j++) {
            // Unpack nibble
            int q;
            if (j % 2 == 0) {
                q = x[i].qs[j / 2] & 0xF;
            } else {
                q = (x[i].qs[j / 2] >> 4) & 0xF;
            }
            y[i * QK_PLANAR4 + j] = ((float)q - 7.5f) * scale;
        }
    }
}

size_t quantize_planar4_0(const float * src, void * dst,
                           int64_t nrows, int64_t n_per_row,
                           const float * imatrix) {
    (void)imatrix;
    assert(n_per_row % QK_PLANAR4 == 0);
    const size_t row_size = (n_per_row / QK_PLANAR4) * sizeof(block_planar4_0);
    for (int64_t r = 0; r < nrows; r++) {
        quantize_row_planar4_0_ref(src + r * n_per_row,
                                   (block_planar4_0 *)((char *)dst + r * row_size),
                                   n_per_row);
    }
    return (size_t)(nrows * (int64_t)row_size);
}

// ---------------------------------------------------------------------------
// PlanarQuant 6-bit — reference (scalar) implementation
// ---------------------------------------------------------------------------
//
// 64 uniform levels over [-norm, +norm].
// q = clamp(round(x/norm * 31.5 + 31.5), 0, 63)
// x_hat = (q - 31.5) * norm / 31.5
//
// Packing: four consecutive values form one 24-bit little-endian word
//   word = q0 | q1<<6 | q2<<12 | q3<<18
// stored as qs[3*g + 0], qs[3*g + 1], qs[3*g + 2] (LSB first).
//
#define PLANAR6_HALF 31.5f

void quantize_row_planar6_0_ref(const float * GGML_RESTRICT x,
                                block_planar6_0 * GGML_RESTRICT y,
                                int64_t k) {
    assert(k % QK_PLANAR6 == 0);
    const int nb = (int)(k / QK_PLANAR6);

    for (int i = 0; i < nb; i++) {
        // Pass 1: find max absolute value
        float norm = 0.0f;
        for (int j = 0; j < QK_PLANAR6; j++) {
            float av = fabsf(x[i * QK_PLANAR6 + j]);
            if (av > norm) norm = av;
        }

        y[i].norm  = GGML_FP32_TO_FP16(norm);
        y[i].rnorm = GGML_FP32_TO_FP16(norm > 0.0f ? 1.0f / norm : 0.0f);

        memset(y[i].qs, 0, sizeof(y[i].qs));

        if (norm == 0.0f) continue;

        const float inv_norm = 1.0f / norm;

        // Pass 2: quantize each element to a 6-bit index and pack 4 per word
        for (int g = 0; g < QK_PLANAR6/4; g++) {
            uint32_t w = 0;
            for (int s = 0; s < 4; s++) {
                const float vx = x[i * QK_PLANAR6 + g * 4 + s];
                float fq = vx * inv_norm * PLANAR6_HALF + PLANAR6_HALF;
                int   q  = (int)(fq + 0.5f);
                if (q < 0)  q = 0;
                if (q > 63) q = 63;
                w |= (uint32_t) q << (6 * s);
            }
            y[i].qs[3 * g + 0] = (uint8_t)( w        & 0xFFu);
            y[i].qs[3 * g + 1] = (uint8_t)((w >>  8) & 0xFFu);
            y[i].qs[3 * g + 2] = (uint8_t)((w >> 16) & 0xFFu);
        }
    }
}

void quantize_row_planar6_0(const float * GGML_RESTRICT x,
                            void * GGML_RESTRICT y,
                            int64_t k) {
    quantize_row_planar6_0_ref(x, (block_planar6_0 *)y, k);
}

void dequantize_row_planar6_0(const void * GGML_RESTRICT vx,
                              float * GGML_RESTRICT y,
                              int64_t k) {
    assert(k % QK_PLANAR6 == 0);
    const int nb = (int)(k / QK_PLANAR6);
    const block_planar6_0 * x = (const block_planar6_0 *)vx;

    for (int i = 0; i < nb; i++) {
        const float norm  = GGML_FP16_TO_FP32(x[i].norm);
        const float scale = norm / PLANAR6_HALF;

        for (int g = 0; g < QK_PLANAR6/4; g++) {
            const uint32_t w = (uint32_t) x[i].qs[3 * g + 0]
                             | ((uint32_t) x[i].qs[3 * g + 1] <<  8)
                             | ((uint32_t) x[i].qs[3 * g + 2] << 16);
            for (int s = 0; s < 4; s++) {
                const int q = (int)((w >> (6 * s)) & 0x3Fu);
                y[i * QK_PLANAR6 + g * 4 + s] = ((float) q - PLANAR6_HALF) * scale;
            }
        }
    }
}

size_t quantize_planar6_0(const float * src, void * dst,
                          int64_t nrows, int64_t n_per_row,
                          const float * imatrix) {
    (void)imatrix;
    assert(n_per_row % QK_PLANAR6 == 0);
    const size_t row_size = (n_per_row / QK_PLANAR6) * sizeof(block_planar6_0);
    for (int64_t r = 0; r < nrows; r++) {
        quantize_row_planar6_0_ref(src + r * n_per_row,
                                   (block_planar6_0 *)((char *)dst + r * row_size),
                                   n_per_row);
    }
    return (size_t)(nrows * (int64_t)row_size);
}
