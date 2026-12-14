#pragma once

#include "ggml-common.h"
#include "convert.cuh"

static __device__ __forceinline__ int best_index_int8(int n, const int8_t * val, float x) {
    if (x <= val[0]) return 0;
    if (x >= val[n-1]) return n-1;
    int ml = 0, mu = n-1;
    while (mu-ml > 1) {
        int mav = (ml+mu)/2;
        if (x < val[mav]) mu = mav; else ml = mav;
    }
    return x - val[mu-1] < val[mu] - x ? mu-1 : mu;
}

// ---------------------------------------------------------------------------
// RotorQuant K-side Hadamard rotation (KV cache only)
// ---------------------------------------------------------------------------
// A 3-bit-per-element K block only has 4 magnitude levels, so it can only resolve
// K well when the |K| distribution is close to uniform within the block. Measured
// Qwen2.5-0.5B K blocks are strongly heavy-tailed (56 of 64 elements have
// |x|/norm < 0.25), so plain 3-bit quantization reconstructs them with ~38% relative
// RMS error and the attention output degrades to garbage at D=64.
//
// Rotating K by an orthonormal Hadamard matrix spreads the energy evenly over the
// block (measured p50 |x|/norm goes from 0.06 to 0.42) and the same rotation is
// applied to Q in the FA vec kernel, so Q·K is unchanged mathematically.
//
// Block size 32 was picked from an offline sweep over one-hot block sizes
// (rel-RMS against the original K, uniform 4-level table):
//    no rotation 38.3%,  H8 29.3%,  H16 19.2%,  H32 13.2%,  H64 16.0%
// H32 also lands exactly on the lane layout of the FA vec kernel: with
// cpy_nb = 16 (HIP) each lane holds 8 consecutive elements, so a 32-element
// Hadamard lands on 4 lanes and needs only two shfl_xor steps.
//
// IMPORTANT: the rotation is applied on the GPU KV-cache write path only. Model
// weights stored as planar3/iso3 are never rotated and stay compatible with the
// CPU reference quantizer.

#define ROTORQUANT_ROT_BLK 64

// In-place normalized Sylvester Hadamard transform of ROTORQUANT_ROT_BLK floats.
// The rotation block is chosen equal to the quantizer block size (QK as of now),
// so one quantizer block is rotated as a single unit and the 3-bit magnitude
// distribution becomes near-uniform (relRMS 0.383 -> 0.160 on real K blocks).
static __device__ __forceinline__ void rotorquant_rot_h64_inplace(float * GGML_RESTRICT x) {
    for (int h = 1; h < ROTORQUANT_ROT_BLK; h <<= 1) {
        for (int i = 0; i < ROTORQUANT_ROT_BLK; i++) {
            if ((i & h) == 0) {
                const float a = x[i];
                const float b = x[i + h];
                x[i]     = a + b;
                x[i + h] = a - b;
            }
        }
    }
    // Unnormalized Sylvester Hadamard: W^T W = 64 I. Keeping the raw W (no 1/8
    // scaling) keeps |W k| in the same magnitude range as |k|, so block.norm stays
    // well inside the f16 normal range. Q is scaled by 1/64 on the dot side.
    (void) 0;
}

// Rotate a whole K block (QK elements, QK must be a multiple of ROTORQUANT_ROT_BLK).
static __device__ __forceinline__ void rotorquant_rot_inplace(float * GGML_RESTRICT x, const int n) {
    for (int b = 0; b < n; b += ROTORQUANT_ROT_BLK) {
        rotorquant_rot_h64_inplace(x + b);
    }
}

static __device__ void quantize_f32_q4_0_block(const float * __restrict__ x, block_q4_0 * __restrict__ y) {
    float amax = 0.0f;
    float vmax = 0.0f;

    for (int j = 0; j < QK4_0; ++j) {
        const float v = x[j];
        if (amax < fabsf(v)) {
            amax = fabsf(v);
            vmax = v;
        }
    }

    const float d  = vmax / -8;
    const float id = d ? 1.0f/d : 0.0f;

    y->d = d;

    for (int j = 0; j < QK4_0/2; ++j) {
        const float x0 = x[0       + j]*id;
        const float x1 = x[QK4_0/2 + j]*id;

        const uint8_t xi0 = min(15, (int8_t)(x0 + 8.5f));
        const uint8_t xi1 = min(15, (int8_t)(x1 + 8.5f));

        y->qs[j]  = xi0;
        y->qs[j] |= xi1 << 4;
    }
}

static __device__ void quantize_f32_q4_1_block(const float * __restrict__ x, block_q4_1 * __restrict__ y) {
    float vmin = FLT_MAX;
    float vmax = -FLT_MAX;

    for (int j = 0; j < QK4_1; ++j) {
        const float v = x[j];
        if (v < vmin) vmin = v;
        if (v > vmax) vmax = v;
    }

    const float d  = (vmax - vmin) / ((1 << 4) - 1);
    const float id = d ? 1.0f/d : 0.0f;

    y->dm.x = d;
    y->dm.y = vmin;

    for (int j = 0; j < QK4_1/2; ++j) {
        const float x0 = (x[0       + j] - vmin)*id;
        const float x1 = (x[QK4_1/2 + j] - vmin)*id;

        const uint8_t xi0 = min(15, (int8_t)(x0 + 0.5f));
        const uint8_t xi1 = min(15, (int8_t)(x1 + 0.5f));

        y->qs[j]  = xi0;
        y->qs[j] |= xi1 << 4;
    }
}

static __device__ void quantize_f32_q5_0_block(const float * __restrict__ x, block_q5_0 * __restrict__ y) {
    float amax = 0.0f;
    float vmax = 0.0f;

    for (int j = 0; j < QK5_0; ++j) {
        const float v = x[j];
        if (amax < fabsf(v)) {
            amax = fabsf(v);
            vmax = v;
        }
    }

    const float d  = vmax / -16;
    const float id = d ? 1.0f/d : 0.0f;

    y->d = d;

    uint32_t qh = 0;
    for (int j = 0; j < QK5_0/2; ++j) {
        const float x0 = x[0       + j]*id;
        const float x1 = x[QK5_0/2 + j]*id;

        const uint8_t xi0 = min(31, (int8_t)(x0 + 16.5f));
        const uint8_t xi1 = min(31, (int8_t)(x1 + 16.5f));

        y->qs[j]  = (xi0 & 0xf) | ((xi1 & 0xf) << 4);
        qh |= ((xi0 & 0x10u) >> 4) << (j + 0);
        qh |= ((xi1 & 0x10u) >> 4) << (j + QK5_0/2);
    }
    memcpy(y->qh, &qh, sizeof(qh));
}

static __device__ void quantize_f32_q5_1_block(const float * __restrict__ x, block_q5_1 * __restrict__ y) {
    float min = x[0];
    float max = x[0];

    for (int j = 1; j < QK5_1; ++j) {
        const float v = x[j];
        min = v < min ? v : min;
        max = v > max ? v : max;
    }

    const float d  = (max - min) / 31;
    const float id = d ? 1.0f/d : 0.0f;

    y->dm.x = d;
    y->dm.y = min;

    uint32_t qh = 0;
    for (int j = 0; j < QK5_1/2; ++j) {
        const float x0 = (x[0       + j] - min)*id;
        const float x1 = (x[QK5_1/2 + j] - min)*id;

        const uint8_t xi0 = (uint8_t)(x0 + 0.5f);
        const uint8_t xi1 = (uint8_t)(x1 + 0.5f);

        y->qs[j]  = (xi0 & 0xf) | ((xi1 & 0xf) << 4);
        qh |= ((xi0 & 0x10u) >> 4) << (j + 0);
        qh |= ((xi1 & 0x10u) >> 4) << (j + QK5_1/2);
    }
    memcpy(y->qh, &qh, sizeof(qh));
}

static __device__ void quantize_f32_q8_0_block(const float * __restrict__ x, block_q8_0 * __restrict__ y) {
    float amax = 0.0f; // absolute max

    for (int j = 0; j < QK8_0; j++) {
        const float v = x[j];
        amax = fmaxf(amax, fabsf(v));
    }

    const float d = amax / ((1 << 7) - 1);
    const float id = d ? 1.0f/d : 0.0f;

    y->d = d;

    for (int j = 0; j < QK8_0; ++j) {
        const float x0 = x[j]*id;
        y->qs[j] = roundf(x0);
    }
}

static __device__ void quantize_f32_iq4_nl_block(const float * __restrict__ x, block_iq4_nl * __restrict__ y) {
    float amax = 0.0f;
    float vmax = 0.0f;

    for (int j = 0; j < QK4_NL; ++j) {
        const float v = x[j];
        if (amax < fabsf(v)) {
            amax = fabsf(v);
            vmax = v;
        }
    }

    float d = vmax / kvalues_iq4nl[0];
    const float id = d ? 1.0f/d : 0.0f;

    float sumqx = 0, sumq2 = 0;
    for (int j = 0; j < QK4_NL/2; ++j) {
        const float x0 = x[0        + j]*id;
        const float x1 = x[QK4_NL/2 + j]*id;
        const uint8_t xi0 = best_index_int8(16, kvalues_iq4nl, x0);
        const uint8_t xi1 = best_index_int8(16, kvalues_iq4nl, x1);
        y->qs[j] = xi0 | (xi1 << 4);
        const float v0 = kvalues_iq4nl[xi0];
        const float v1 = kvalues_iq4nl[xi1];
        const float w0 = x[0        + j]*x[0        + j];
        const float w1 = x[QK4_NL/2 + j]*x[QK4_NL/2 + j];
        sumqx += w0*v0*x[j] + w1*v1*x[QK4_NL/2 + j];
        sumq2 += w0*v0*v0 + w1*v1*v1;
    }

    y->d = sumq2 > 0 ? sumqx/sumq2 : d;
}

// RotorQuant PlanarQuant 3-bit per-block optimal scale.
// Mirrors planar3_pick_scale() in ggml-planar-quant.c: the scale factor alpha is
// folded into the existing f16 `norm` field, so the block layout, the dequantizer
// and the FA vec kernels stay untouched (zero extra storage).
#define RQ_PLANAR3_PERBLOCK_SCALE 0   // 0 = legacy max-norm (alpha == 1); A/B showed <=1.8% relRMS gain, no PPL gain
#define RQ_PLANAR3_SCALE_MIN   0.90f
#define RQ_PLANAR3_SCALE_MAX   1.15f
#define RQ_PLANAR3_SCALE_STEP  0.025f
#define RQ_PLANAR3_SCALE_STEPS 11

static __device__ __forceinline__ float rotorquant_planar3_centroid(int idx) {
    return idx == 0 ? 0.125f : (idx == 1 ? 0.375f : (idx == 2 ? 0.625f : 0.875f));
}

static __device__ __forceinline__ float rotorquant_planar3_pick_scale(const float * __restrict__ xr, float amax) {
#if !RQ_PLANAR3_PERBLOCK_SCALE
    GGML_UNUSED(xr);
    GGML_UNUSED(amax);
    return 1.0f;
#else
    const float inv_amax = 1.0f / amax;

    float best_alpha = RQ_PLANAR3_SCALE_MAX;
    float best_err   = 3.4e38f;

    for (int s = 0; s < RQ_PLANAR3_SCALE_STEPS; ++s) {
        const float alpha = RQ_PLANAR3_SCALE_MIN + (float) s * RQ_PLANAR3_SCALE_STEP;
        const float inv   = inv_amax / alpha;

        float err = 0.0f;
        #pragma unroll
        for (int j = 0; j < QK_PLANAR3; ++j) {
            const float u   = fabsf(xr[j]) * inv;
            int         idx = (int) (u * 4.0f);
            if (idx > 3) idx = 3;
            const float d = u - rotorquant_planar3_centroid(idx) * alpha;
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

// RotorQuant PlanarQuant 3-bit block quantizer
// Block: 128 floats → norm(f16) + qs[32](2-bit magnitude) + signs[16](1-bit sign)
// NOTE: no in-block Hadamard rotation here. The KV cache path already rotates K/V
// with the orthonormal Walsh-Hadamard matrix in llama-graph (attn_rot_k/attn_rot_v),
// so rotating again inside the block would undo it (raw W^2 == 64 I) and desync the
// graph-side inverse rotation (see llama-kv-cache.cpp / self_v_rot). The data reaching
// this quantizer is already in the Hadamard domain, which is what the near-uniform
// 3-bit centroid table assumes.
static __device__ void quantize_f32_planar3_0_block(const float * __restrict__ x, block_planar3_0 * __restrict__ y) {
    const float * xr = x;

    float amax = 0.0f;
    for (int j = 0; j < QK_PLANAR3; ++j) {
        const float av = fabsf(xr[j]);
        if (av > amax) amax = av;
    }

    const float alpha = amax > 0.0f ? rotorquant_planar3_pick_scale(xr, amax) : 1.0f;
    const float norm  = alpha * amax;

    y->norm = __float2half(norm);
    #pragma unroll
    for (int j = 0; j < QK_PLANAR3/4; ++j) y->qs[j]    = 0;
    #pragma unroll
    for (int j = 0; j < QK_PLANAR3/8; ++j) y->signs[j] = 0;

    if (norm == 0.0f) return;
    const float inv_norm = 1.0f / norm;
    for (int j = 0; j < QK_PLANAR3; ++j) {
        const float val  = xr[j];
        const int   sign = (val < 0.0f) ? 1 : 0;
        const float anv  = fabsf(val) * inv_norm;
        int midx = (int)(anv * 4.0f);
        if (midx > 3) midx = 3;
        y->qs[j / 4]    |= (uint8_t)((midx & 0x3) << ((j % 4) * 2));
        if (sign) y->signs[j / 8] |= (uint8_t)(1 << (j % 8));
    }
}

// RotorQuant PlanarQuant 4-bit block quantizer
// Block: 128 floats → norm(f16) + rnorm(f16) + qs[64](4-bit nibble-packed)
static __device__ void quantize_f32_planar4_0_block(const float * __restrict__ x, block_planar4_0 * __restrict__ y) {
    float norm = 0.0f;
    for (int j = 0; j < QK_PLANAR4; ++j) {
        const float av = fabsf(x[j]);
        if (av > norm) norm = av;
    }
    y->norm  = __float2half(norm);
    y->rnorm = __float2half(norm > 0.0f ? 1.0f / norm : 0.0f);
    #pragma unroll
    for (int j = 0; j < QK_PLANAR4/2; ++j) y->qs[j] = 0;

    if (norm == 0.0f) return;
    const float inv_norm = 1.0f / norm;
    for (int j = 0; j < QK_PLANAR4; ++j) {
        float fq = x[j] * inv_norm * 7.5f + 7.5f;
        int q = __float2int_rn(fq);
        if (q < 0) q = 0; if (q > 15) q = 15;
        if (j % 2 == 0) y->qs[j / 2]  = (uint8_t)(q & 0xF);
        else             y->qs[j / 2] |= (uint8_t)((q & 0xF) << 4);
    }
}

// RotorQuant IsoQuant 3-bit block quantizer (identical layout to planar3)
// NOTE: no in-block rotation, see quantize_f32_planar3_0_block.
static __device__ void quantize_f32_iso3_0_block(const float * __restrict__ x, block_iso3_0 * __restrict__ y) {
    const float * xr = x;

    float norm = 0.0f;
    for (int j = 0; j < QK_ISO3; ++j) {
        const float av = fabsf(xr[j]);
        if (av > norm) norm = av;
    }
    y->norm = __float2half(norm);
    #pragma unroll
    for (int j = 0; j < QK_ISO3/4; ++j) y->qs[j]    = 0;
    #pragma unroll
    for (int j = 0; j < QK_ISO3/8; ++j) y->signs[j] = 0;

    if (norm == 0.0f) return;
    const float inv_norm = 1.0f / norm;
    for (int j = 0; j < QK_ISO3; ++j) {
        const float val  = xr[j];
        const int   sign = (val < 0.0f) ? 1 : 0;
        const float anv  = fabsf(val) * inv_norm;
        int midx = (int)(anv * 4.0f);
        if (midx > 3) midx = 3;
        y->qs[j / 4]    |= (uint8_t)((midx & 0x3) << ((j % 4) * 2));
        if (sign) y->signs[j / 8] |= (uint8_t)(1 << (j % 8));
    }
}

// RotorQuant IsoQuant 4-bit block quantizer (identical layout to planar4)
static __device__ void quantize_f32_iso4_0_block(const float * __restrict__ x, block_iso4_0 * __restrict__ y) {
    float norm = 0.0f;
    for (int j = 0; j < QK_ISO4; ++j) {
        const float av = fabsf(x[j]);
        if (av > norm) norm = av;
    }
    y->norm  = __float2half(norm);
    y->rnorm = __float2half(norm > 0.0f ? 1.0f / norm : 0.0f);
    #pragma unroll
    for (int j = 0; j < QK_ISO4/2; ++j) y->qs[j] = 0;

    if (norm == 0.0f) return;
    const float inv_norm = 1.0f / norm;
    for (int j = 0; j < QK_ISO4; ++j) {
        float fq = x[j] * inv_norm * 7.5f + 7.5f;
        int q = __float2int_rn(fq);
        if (q < 0) q = 0; if (q > 15) q = 15;
        if (j % 2 == 0) y->qs[j / 2]  = (uint8_t)(q & 0xF);
        else             y->qs[j / 2] |= (uint8_t)((q & 0xF) << 4);
    }
}

// RotorQuant PlanarQuant 6-bit block quantizer
// Block: 64 floats → norm(f16) + rnorm(f16) + qs[48](6-bit, 4 values per 3 bytes)
// NOTE: no in-block rotation, see quantize_f32_planar3_0_block.
static __device__ void quantize_f32_planar6_0_block(const float * __restrict__ x, block_planar6_0 * __restrict__ y) {
    float norm = 0.0f;
    for (int j = 0; j < QK_PLANAR6; ++j) {
        const float av = fabsf(x[j]);
        if (av > norm) norm = av;
    }
    y->norm  = __float2half(norm);
    y->rnorm = __float2half(norm > 0.0f ? 1.0f / norm : 0.0f);
    #pragma unroll
    for (int j = 0; j < QK_PLANAR6*3/4; ++j) y->qs[j] = 0;

    if (norm == 0.0f) return;
    const float inv_norm = 1.0f / norm;
    for (int g = 0; g < QK_PLANAR6/4; ++g) {
        uint32_t w = 0;
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            float fq = x[g*4 + s] * inv_norm * 31.5f + 31.5f;
            int q = __float2int_rn(fq);
            if (q < 0) q = 0; if (q > 63) q = 63;
            w |= (uint32_t) q << (6*s);
        }
        y->qs[3*g + 0] = (uint8_t)( w        & 0xFFu);
        y->qs[3*g + 1] = (uint8_t)((w >>  8) & 0xFFu);
        y->qs[3*g + 2] = (uint8_t)((w >> 16) & 0xFFu);
    }
}

// Wrapper functions for cpy.cu compatibility
static __device__ void cpy_blck_f32_q4_0(const char * cxi, char * cdsti) {
    quantize_f32_q4_0_block((const float *)cxi, (block_q4_0 *)cdsti);
}

static __device__ void cpy_blck_f32_q4_1(const char * cxi, char * cdsti) {
    quantize_f32_q4_1_block((const float *)cxi, (block_q4_1 *)cdsti);
}

static __device__ void cpy_blck_f32_q5_0(const char * cxi, char * cdsti) {
    quantize_f32_q5_0_block((const float *)cxi, (block_q5_0 *)cdsti);
}

static __device__ void cpy_blck_f32_q5_1(const char * cxi, char * cdsti) {
    quantize_f32_q5_1_block((const float *)cxi, (block_q5_1 *)cdsti);
}

static __device__ void cpy_blck_f32_q8_0(const char * cxi, char * cdsti) {
    quantize_f32_q8_0_block((const float *)cxi, (block_q8_0 *)cdsti);
}

static __device__ void cpy_blck_f32_iq4_nl(const char * cxi, char * cdsti) {
    quantize_f32_iq4_nl_block((const float *)cxi, (block_iq4_nl *)cdsti);
}

// TQ3_0: Device-side Walsh-Hadamard Transform (WHT32) for rotation
// Same sign pattern as CPU (must match for consistency)
static __device__ __forceinline__ void tq3_wht32_forward_device(float * x) {
    const int8_t signs[32] = {
        +1, -1, +1, +1, -1, -1, +1, -1, +1, +1, -1, +1, -1, +1, -1, -1,
        +1, -1, -1, +1, +1, -1, +1, -1, -1, +1, +1, +1, -1, -1, +1, -1
    };
    for (int j = 0; j < 32; j++) x[j] *= signs[j];
    for (int step = 1; step < 32; step <<= 1) {
        for (int i = 0; i < 32; i += step * 2) {
            for (int j = i; j < i + step; j++) {
                float a = x[j], b = x[j + step];
                x[j] = a + b; x[j + step] = a - b;
            }
        }
    }
    const float s = 0.17677669529663688f;  // 1/sqrt(32)
    for (int j = 0; j < 32; j++) x[j] *= s;
}

static __device__ __forceinline__ void tq3_wht32_inverse_device(float * x) {
    for (int step = 1; step < 32; step <<= 1) {
        for (int i = 0; i < 32; i += step * 2) {
            for (int j = i; j < i + step; j++) {
                float a = x[j], b = x[j + step];
                x[j] = a + b; x[j + step] = a - b;
            }
        }
    }
    const int8_t signs[32] = {
        +1, -1, +1, +1, -1, -1, +1, -1, +1, +1, -1, +1, -1, +1, -1, -1,
        +1, -1, -1, +1, +1, -1, +1, -1, -1, +1, +1, +1, -1, -1, +1, -1
    };
    const float s = 0.17677669529663688f;
    for (int j = 0; j < 32; j++) x[j] *= s * signs[j];
}

// TQ3_0: GPU-side 2-bit scalar codebook quantization with WHT rotation
static __device__ void quantize_f32_tq3_0_block(const float * __restrict__ x, block_tq3_0 * __restrict__ y) {
    const float centroids[4] = { -1.510f, -0.4528f, 0.4528f, 1.510f };

    // Copy and apply WHT rotation
    float rotated[QK_TQ3_0];
    for (int j = 0; j < QK_TQ3_0; j++) rotated[j] = x[j];
    tq3_wht32_forward_device(rotated);

    memset(y, 0, sizeof(block_tq3_0));

    float amax = 0.0f;
    for (int j = 0; j < QK_TQ3_0; j++) {
        float av = fabsf(rotated[j]);
        if (av > amax) amax = av;
    }

    const float d = amax / 1.510f;
    const float id = d > 0.0f ? 1.0f / d : 0.0f;
    y->gamma = __float2half(d);

    for (int j = 0; j < QK_TQ3_0; j++) {
        float xn = rotated[j] * id;
        int idx;
        if (xn < 0.0f) { idx = (xn < -0.9814f) ? 0 : 1; }
        else            { idx = (xn < 0.9814f) ? 2 : 3; }
        y->qs[j / 4] |= (idx << (2 * (j % 4)));
        float residual = rotated[j] - d * centroids[idx];
        if (residual >= 0.0f) { y->qr[j / 8] |= (1 << (j % 8)); }
    }
}

static __device__ void cpy_blck_f32_tq3_0(const char * cxi, char * cdsti) {
    quantize_f32_tq3_0_block((const float *)cxi, (block_tq3_0 *)cdsti);
}

template<typename src_t, typename dst_t>
static __device__ void cpy_1_scalar(const char * cxi, char * cdsti) {
    *(dst_t *) cdsti = ggml_cuda_cast<dst_t>(*(const src_t *) cxi);
}
