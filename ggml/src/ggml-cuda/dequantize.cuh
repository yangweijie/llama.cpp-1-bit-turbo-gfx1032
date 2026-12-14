#include "common.cuh"

static __device__ __forceinline__ void dequantize_q1_0(const void * vx, const int64_t ib, const int iqs, float2 & v){
    const block_q1_0 * x = (const block_q1_0 *) vx;

    const float d = x[ib].d;
    const float neg_d = -d;

    const int bit_index_0 = iqs;
    const int bit_index_1 = iqs + 1;

    const int byte_index_0 = bit_index_0 / 8;
    const int bit_offset_0 = bit_index_0 % 8;

    const int byte_index_1 = bit_index_1 / 8;
    const int bit_offset_1 = bit_index_1 % 8;

    // Extract bits: 1 = +d, 0 = -d
    const uint8_t bit_0 = (x[ib].qs[byte_index_0] >> bit_offset_0) & 1;
    const uint8_t bit_1 = (x[ib].qs[byte_index_1] >> bit_offset_1) & 1;

    v.x = bit_0 ? d : neg_d;
    v.y = bit_1 ? d : neg_d;
}

static __device__ __forceinline__ void dequantize_q1_0_g128(const void * vx, const int64_t ib, const int iqs, float2 & v){
    const block_q1_0_g128 * x = (const block_q1_0_g128 *) vx;

    const float d = x[ib].d;
    const float neg_d = -d;

    const int bit_index_0 = iqs;
    const int bit_index_1 = iqs + 1;

    const int byte_index_0 = bit_index_0 / 8;
    const int bit_offset_0 = bit_index_0 % 8;

    const int byte_index_1 = bit_index_1 / 8;
    const int bit_offset_1 = bit_index_1 % 8;

    // Extract bits: 1 = +d, 0 = -d
    const uint8_t bit_0 = (x[ib].qs[byte_index_0] >> bit_offset_0) & 1;
    const uint8_t bit_1 = (x[ib].qs[byte_index_1] >> bit_offset_1) & 1;

    v.x = bit_0 ? d : neg_d;
    v.y = bit_1 ? d : neg_d;
}

static __device__ __forceinline__ void dequantize_q4_0(const void * vx, const int64_t ib, const int iqs, float2 & v){
    const block_q4_0 * x = (const block_q4_0 *) vx;

    const float d = x[ib].d;

    const int vui = x[ib].qs[iqs];

    v.x = vui & 0xF;
    v.y = vui >> 4;

    v.x = (v.x - 8.0f) * d;
    v.y = (v.y - 8.0f) * d;
}

static __device__ __forceinline__ void dequantize_q4_1(const void * vx, const int64_t ib, const int iqs, float2 & v){
    const block_q4_1 * x = (const block_q4_1 *) vx;

    const float2 dm = __half22float2(x[ib].dm);

    const int vui = x[ib].qs[iqs];

    v.x = vui & 0xF;
    v.y = vui >> 4;

    v.x = (v.x * dm.x) + dm.y;
    v.y = (v.y * dm.x) + dm.y;
}

static __device__ __forceinline__ void dequantize_q5_0(const void * vx, const int64_t ib, const int iqs, float2 & v){
    const block_q5_0 * x = (const block_q5_0 *) vx;

    const float d = x[ib].d;

    uint32_t qh;
    memcpy(&qh, x[ib].qh, sizeof(qh));

    const int xh_0 = ((qh >> (iqs +  0)) << 4) & 0x10;
    const int xh_1 = ((qh >> (iqs + 12))     ) & 0x10;

    v.x = ((x[ib].qs[iqs] & 0xf) | xh_0);
    v.y = ((x[ib].qs[iqs] >>  4) | xh_1);

    v.x = (v.x - 16.0f) * d;
    v.y = (v.y - 16.0f) * d;
}

static __device__ __forceinline__ void dequantize_q5_1(const void * vx, const int64_t ib, const int iqs, float2 & v){
    const block_q5_1 * x = (const block_q5_1 *) vx;

    const float2 dm = __half22float2(x[ib].dm);

    uint32_t qh;
    memcpy(&qh, x[ib].qh, sizeof(qh));

    const int xh_0 = ((qh >> (iqs +  0)) << 4) & 0x10;
    const int xh_1 = ((qh >> (iqs + 12))     ) & 0x10;

    v.x = ((x[ib].qs[iqs] & 0xf) | xh_0);
    v.y = ((x[ib].qs[iqs] >>  4) | xh_1);

    v.x = (v.x * dm.x) + dm.y;
    v.y = (v.y * dm.x) + dm.y;
}

static __device__ __forceinline__ void dequantize_q8_0(const void * vx, const int64_t ib, const int iqs, float2 & v){
    const block_q8_0 * x = (const block_q8_0 *) vx;

    const float d = x[ib].d;

    v.x = x[ib].qs[iqs + 0];
    v.y = x[ib].qs[iqs + 1];

    v.x *= d;
    v.y *= d;
}

// RotorQuant dequantize functions
// The GPU KV-cache path applies a block Hadamard rotation to K before quantization
// (see rotorquant_rot_inplace in cpy-utils.cuh), which makes the block magnitudes
// much more uniform; the 3-bit sign/magnitude table is the uniform
// {0.125, 0.375, 0.625, 0.875} one, max-normalized per block. Q is rotated
// identically in the FA vec kernel, so Q·K is preserved.
// Model weights quantized to planar3/iso3 are never rotated.
static __device__ __forceinline__ float rotorquant_mag3(const int m) {
    return (m == 0) ? 0.125f : ((m == 1) ? 0.375f : ((m == 2) ? 0.625f : 0.875f));
}
// planar3_0: norm(f16) + qs[32](2-bit mag) + signs[16](1-bit sign), 64 elements
static __device__ __forceinline__ void dequantize_planar3_0(const void * vx, const int64_t ib, const int iqs, float2 & v) {
    const block_planar3_0 * x = (const block_planar3_0 *) vx;
    const float norm = __half2float(x[ib].norm);
    // iqs is element index (0, 2, 4, ...) — returns pair at iqs and iqs+1
    const int j0 = iqs;
    const int j1 = iqs + 1;

    // Centroids 0.125/0.375/0.625/0.875 written as arithmetic (avoid dynamically
    // indexed local array, which miscompiles on some HIP targets).
    const int midx0 = (x[ib].qs[j0 / 4] >> ((j0 % 4) * 2)) & 0x3;
    const int sign0 = (x[ib].signs[j0 / 8] >> (j0 % 8)) & 0x1;
    const float mag0 = rotorquant_mag3(midx0) * norm;
    v.x = sign0 ? -mag0 : mag0;

    const int midx1 = (x[ib].qs[j1 / 4] >> ((j1 % 4) * 2)) & 0x3;
    const int sign1 = (x[ib].signs[j1 / 8] >> (j1 % 8)) & 0x1;
    const float mag1 = rotorquant_mag3(midx1) * norm;
    v.y = sign1 ? -mag1 : mag1;
}

// planar4_0: norm(f16) + rnorm(f16) + qs[64](4-bit nibble-packed), 64 elements
static __device__ __forceinline__ void dequantize_planar4_0(const void * vx, const int64_t ib, const int iqs, float2 & v) {
    const block_planar4_0 * x = (const block_planar4_0 *) vx;
    const float norm  = __half2float(x[ib].norm);
    const float scale = norm / 7.5f;
    const int j0 = iqs;
    const int j1 = iqs + 1;

    const int q0 = (j0 % 2 == 0) ? (x[ib].qs[j0 / 2] & 0xF) : ((x[ib].qs[j0 / 2] >> 4) & 0xF);
    const int q1 = (j1 % 2 == 0) ? (x[ib].qs[j1 / 2] & 0xF) : ((x[ib].qs[j1 / 2] >> 4) & 0xF);

    v.x = ((float)q0 - 7.5f) * scale;
    v.y = ((float)q1 - 7.5f) * scale;
}

// planar6_0: norm(f16) + rnorm(f16) + qs[48](6-bit, 4 values per 3 bytes), 64 elements
//
// Values are packed as little-endian 24-bit words: word = q0 | q1<<6 | q2<<12 | q3<<18,
// with the word for elements [4g, 4g+4) stored at qs[3g..3g+2].
static __device__ __forceinline__ void dequantize_planar6_0(const void * vx, const int64_t ib, const int iqs, float2 & v) {
    const block_planar6_0 * x = (const block_planar6_0 *) vx;
    const float norm  = __half2float(x[ib].norm);
    const float scale = norm / 31.5f;
    const int j0 = iqs;
    const int j1 = iqs + 1;

    const int g0 = j0 / 4, s0 = j0 % 4;
    const int g1 = j1 / 4, s1 = j1 % 4;

    const uint32_t w0 = (uint32_t) x[ib].qs[3*g0 + 0] | ((uint32_t) x[ib].qs[3*g0 + 1] << 8) | ((uint32_t) x[ib].qs[3*g0 + 2] << 16);
    const uint32_t w1 = (uint32_t) x[ib].qs[3*g1 + 0] | ((uint32_t) x[ib].qs[3*g1 + 1] << 8) | ((uint32_t) x[ib].qs[3*g1 + 2] << 16);

    const int q0 = (int)((w0 >> (6*s0)) & 0x3Fu);
    const int q1 = (int)((w1 >> (6*s1)) & 0x3Fu);

    v.x = ((float)q0 - 31.5f) * scale;
    v.y = ((float)q1 - 31.5f) * scale;
}

// iso3_0: identical layout to planar3_0
static __device__ __forceinline__ void dequantize_iso3_0(const void * vx, const int64_t ib, const int iqs, float2 & v) {
    const block_iso3_0 * x = (const block_iso3_0 *) vx;
    const float norm = __half2float(x[ib].norm);
    const int j0 = iqs;
    const int j1 = iqs + 1;

    const int midx0 = (x[ib].qs[j0 / 4] >> ((j0 % 4) * 2)) & 0x3;
    const int sign0 = (x[ib].signs[j0 / 8] >> (j0 % 8)) & 0x1;
    const float mag0 = rotorquant_mag3(midx0) * norm;
    v.x = sign0 ? -mag0 : mag0;

    const int midx1 = (x[ib].qs[j1 / 4] >> ((j1 % 4) * 2)) & 0x3;
    const int sign1 = (x[ib].signs[j1 / 8] >> (j1 % 8)) & 0x1;
    const float mag1 = rotorquant_mag3(midx1) * norm;
    v.y = sign1 ? -mag1 : mag1;
}

// iso4_0: identical layout to planar4_0
static __device__ __forceinline__ void dequantize_iso4_0(const void * vx, const int64_t ib, const int iqs, float2 & v) {
    const block_iso4_0 * x = (const block_iso4_0 *) vx;
    const float norm  = __half2float(x[ib].norm);
    const float scale = norm / 7.5f;
    const int j0 = iqs;
    const int j1 = iqs + 1;

    const int q0 = (j0 % 2 == 0) ? (x[ib].qs[j0 / 2] & 0xF) : ((x[ib].qs[j0 / 2] >> 4) & 0xF);
    const int q1 = (j1 % 2 == 0) ? (x[ib].qs[j1 / 2] & 0xF) : ((x[ib].qs[j1 / 2] >> 4) & 0xF);

    v.x = ((float)q0 - 7.5f) * scale;
    v.y = ((float)q1 - 7.5f) * scale;
}
