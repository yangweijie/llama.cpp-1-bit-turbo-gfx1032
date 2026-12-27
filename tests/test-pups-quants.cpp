// test-pups-quants.cpp: checks the two Pack-of-Pups ternary types.
//
// Covers the block sizes, the dequantization of both types, the expert dot product against
// dequantized weights, GET_ROWS on the lookup table, row validation and the process-wide step levels.
// The block structs come from ggml/src/ggml-common.h, which is not on the public include path, so it is
// included by relative path. The dequantize functions are declared here for the same reason; the dot product
// is taken from ggml_get_type_traits_cpu(), the same pointer the matrix multiply uses.

#include "ggml.h"
#include "ggml-cpu.h"
#include "ggml-backend.h"

#define GGML_COMMON_DECL_CPP
#include "../ggml/src/ggml-common.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>

extern "C" {
void dequantize_row_pups_e(const block_pups_e * GGML_RESTRICT x, float * GGML_RESTRICT y, int64_t k);
void dequantize_row_pups_l(const block_pups_l * GGML_RESTRICT x, float * GGML_RESTRICT y, int64_t k);
const float * ggml_pups_levels_data(void);
}

// levels of the Pack-of-Pups pack (pack.json, float32)
static const float PUP_LEVELS[4] = {
    -0.478715181350708f, -0.10835796594619751f, 0.3102559745311737f, 0.83894282579422f,
};

static int g_fails = 0;

static void check(bool ok, const char * what) {
    if (!ok) {
        fprintf(stderr, "FAIL: %s\n", what);
        g_fails++;
    }
}

static bool same_f32(float a, float b) {
    return memcmp(&a, &b, sizeof(float)) == 0;
}

static block_pups_e make_pups_e_block(uint8_t qs_fill, uint8_t code, ggml_fp16_t d) {
    block_pups_e b;
    memset(&b, 0, sizeof(b));
    memset(b.qs, qs_fill, sizeof(b.qs));
    b.d = d;
    for (int j = 0; j < 16; ++j) {
        b.steps[j] = (uint8_t) (code * 0x55); // the same 2-bit code in all four groups
    }
    return b;
}

static block_pups_l make_pups_l_block(uint8_t qs_fill, ggml_fp16_t d) {
    block_pups_l b;
    memset(&b, 0, sizeof(b));
    memset(b.qs, qs_fill, sizeof(b.qs));
    b.d = d;
    return b;
}

// types 0..43 must keep the names, block sizes and bytes per block they had before the pups types
struct type_expect {
    enum ggml_type type;
    const char *   name;
    int64_t        blck_size;
    size_t         type_size;
};

static const type_expect TYPE_TABLE[] = {
    { GGML_TYPE_F32,     "f32",      1,   4   },
    { GGML_TYPE_F16,     "f16",      1,   2   },
    { GGML_TYPE_Q4_0,    "q4_0",     32,  18  },
    { GGML_TYPE_Q4_1,    "q4_1",     32,  20  },
    { (enum ggml_type) 4, "REMOVED", 0,   0   },
    { (enum ggml_type) 5, "REMOVED", 0,   0   },
    { GGML_TYPE_Q5_0,    "q5_0",     32,  22  },
    { GGML_TYPE_Q5_1,    "q5_1",     32,  24  },
    { GGML_TYPE_Q8_0,    "q8_0",     32,  34  },
    { GGML_TYPE_Q8_1,    "q8_1",     32,  36  },
    { GGML_TYPE_Q2_K,    "q2_K",     256, 84  },
    { GGML_TYPE_Q3_K,    "q3_K",     256, 110 },
    { GGML_TYPE_Q4_K,    "q4_K",     256, 144 },
    { GGML_TYPE_Q5_K,    "q5_K",     256, 176 },
    { GGML_TYPE_Q6_K,    "q6_K",     256, 210 },
    { GGML_TYPE_Q8_K,    "q8_K",     256, 292 },
    { GGML_TYPE_IQ2_XXS, "iq2_xxs",  256, 66  },
    { GGML_TYPE_IQ2_XS,  "iq2_xs",   256, 74  },
    { GGML_TYPE_IQ3_XXS, "iq3_xxs",  256, 98  },
    { GGML_TYPE_IQ1_S,   "iq1_s",    256, 50  },
    { GGML_TYPE_IQ4_NL,  "iq4_nl",   32,  18  },
    { GGML_TYPE_IQ3_S,   "iq3_s",    256, 110 },
    { GGML_TYPE_IQ2_S,   "iq2_s",    256, 82  },
    { GGML_TYPE_IQ4_XS,  "iq4_xs",   256, 136 },
    { GGML_TYPE_I8,      "i8",       1,   1   },
    { GGML_TYPE_I16,     "i16",      1,   2   },
    { GGML_TYPE_I32,     "i32",      1,   4   },
    { GGML_TYPE_I64,     "i64",      1,   8   },
    { GGML_TYPE_F64,     "f64",      1,   8   },
    { GGML_TYPE_IQ1_M,   "iq1_m",    256, 56  },
    { GGML_TYPE_BF16,    "bf16",     1,   2   },
    { (enum ggml_type) 31, "TYPE_Q4_0_4_4 REMOVED, use Q4_0 with runtime repacking", 0, 0 },
    { (enum ggml_type) 32, "TYPE_Q4_0_4_8 REMOVED, use Q4_0 with runtime repacking", 0, 0 },
    { (enum ggml_type) 33, "TYPE_Q4_0_8_8 REMOVED, use Q4_0 with runtime repacking", 0, 0 },
    { GGML_TYPE_TQ1_0,   "tq1_0",    256, 54  },
    { GGML_TYPE_TQ2_0,   "tq2_0",    256, 66  },
    { (enum ggml_type) 36, "TYPE_IQ4_NL_4_4 REMOVED, use IQ4_NL with runtime repacking", 0, 0 },
    { (enum ggml_type) 37, "TYPE_IQ4_NL_4_8 REMOVED, use IQ4_NL with runtime repacking", 0, 0 },
    { (enum ggml_type) 38, "TYPE_IQ4_NL_8_8 REMOVED, use IQ4_NL with runtime repacking", 0, 0 },
    { GGML_TYPE_MXFP4,   "mxfp4",    32,  17  },
    { GGML_TYPE_NVFP4,   "nvfp4",    64,  36  },
    { GGML_TYPE_Q1_0,    "q1_0",     128, 18  },
    { GGML_TYPE_Q2_0,    "q2_0",     64,  18  },
    { GGML_TYPE_F8_E4M3, "f8_e4m3",  1,   1   },
};

static void test_existing_types(void) {
    check((int) GGML_TYPE_PUPS_E == 44, "GGML_TYPE_PUPS_E is 44");
    check((int) GGML_TYPE_PUPS_L == 45, "GGML_TYPE_PUPS_L is 45");
    check((int) GGML_TYPE_COUNT   == 46, "GGML_TYPE_COUNT is 46");

    for (const type_expect & e : TYPE_TABLE) {
        char what[160];
        snprintf(what, sizeof(what), "type %d name", (int) e.type);
        check(strcmp(ggml_type_name(e.type), e.name) == 0, what);
        snprintf(what, sizeof(what), "type %d blck_size", (int) e.type);
        check(ggml_blck_size(e.type) == e.blck_size, what);
        snprintf(what, sizeof(what), "type %d type_size", (int) e.type);
        check(ggml_type_size(e.type) == e.type_size, what);
    }
}

static void test_pups_e_sizes(void) {
    check(ggml_blck_size(GGML_TYPE_PUPS_E) == 256, "pups_e blck_size");
    check(ggml_type_size(GGML_TYPE_PUPS_E) == 70, "pups_e type_size");
    check(ggml_type_size(GGML_TYPE_PUPS_E) == sizeof(block_pups_e), "pups_e type_size is sizeof(block_pups_e)");
    check(ggml_row_size(GGML_TYPE_PUPS_E, 512) == 140, "pups_e row_size 512");
    check(ggml_row_size(GGML_TYPE_PUPS_E, 2048) == 560, "pups_e row_size 2048");
    check(strcmp(ggml_type_name(GGML_TYPE_PUPS_E), "pups_e") == 0, "pups_e type_name");
    check(ggml_is_quantized(GGML_TYPE_PUPS_E), "pups_e is_quantized");
}

static void test_pups_l_sizes(void) {
    check(ggml_blck_size(GGML_TYPE_PUPS_L) == 128, "pups_l blck_size");
    check(ggml_type_size(GGML_TYPE_PUPS_L) == 28, "pups_l type_size");
    check(ggml_type_size(GGML_TYPE_PUPS_L) == sizeof(block_pups_l), "pups_l type_size is sizeof(block_pups_l)");
    check(ggml_row_size(GGML_TYPE_PUPS_L, 128) == 28, "pups_l row_size 128");
    check(ggml_row_size(GGML_TYPE_PUPS_L, 256) == 56, "pups_l row_size 256");
    check(strcmp(ggml_type_name(GGML_TYPE_PUPS_L), "pups_l") == 0, "pups_l type_name");
    check(ggml_is_quantized(GGML_TYPE_PUPS_L), "pups_l is_quantized");
}

static void test_pups_e_dequant(void) {
    // 0xAA has the base-3 digits 2,2,0,0,2, so the trits are +1,+1,-1,-1,+1 and no group has a zero trit
    const block_pups_e blk = make_pups_e_block(0xAA, 0, ggml_fp32_to_fp16(1.0f));
    float y[256];
    dequantize_row_pups_e(&blk, y, 256);

    // used = 4, sqrt(4) = 2, step = 1 + levels[0] / 2
    const float step = 1.0f + PUP_LEVELS[0] / 2.0f;
    check(same_f32(step, 0.7606424f), "pups_e step value");

    static const int trit[5] = { 1, 1, -1, -1, 1 };
    bool ok = true;
    for (int i = 0; i < 256; ++i) {
        if (!same_f32(y[i], (float) trit[i % 5] * step)) {
            fprintf(stderr, "FAIL: pups_e dequant value at %d\n", i);
            ok = false;
            break;
        }
    }
    check(ok, "pups_e dequant of the 0xAA block");

    // 0x7A has the base-3 digits 2,1,1,1,1, so one trit is +1 and four are 0: used = 1, step = 1 + levels[0]
    const block_pups_e one = make_pups_e_block(0x7A, 0, ggml_fp32_to_fp16(1.0f));
    dequantize_row_pups_e(&one, y, 256);
    check(same_f32(y[0], 1.0f + PUP_LEVELS[0]) && same_f32(y[1], 0.0f), "pups_e used is the nonzero trit count");

    // 0x79 is five base-3 ones, so all trits are 0 and used is clamped from 0 to 1
    const block_pups_e zero = make_pups_e_block(0x79, 0, ggml_fp32_to_fp16(1.0f));
    dequantize_row_pups_e(&zero, y, 256);
    check(same_f32(y[0], 0.0f), "pups_e all-zero trits dequantize to 0");
}

static void test_pups_l_dequant(void) {
    block_pups_l blk = make_pups_l_block(0xAA, ggml_fp32_to_fp16(1.0f));
    float y[128];
    dequantize_row_pups_l(&blk, y, 128);

    static const int trit[5] = { 1, 1, -1, -1, 1 };
    bool ok = true;
    for (int i = 0; i < 128; ++i) {
        if (!same_f32(y[i], (float) trit[i % 5])) {
            fprintf(stderr, "FAIL: pups_l dequant value at %d\n", i);
            ok = false;
            break;
        }
    }
    check(ok, "pups_l dequant of the 0xAA block");

    // a zero scale becomes 1e-8
    blk = make_pups_l_block(0xAA, ggml_fp32_to_fp16(0.0f));
    dequantize_row_pups_l(&blk, y, 128);
    check(same_f32(y[0], 1e-8f), "pups_l scale floor is 1e-8");
    check(same_f32(y[2], -1e-8f), "pups_l negative value with the scale floor");
}

static void pups_e_reference(const block_pups_e * x, const block_q8_K * y, int nb, double * ref, double * mag);

static void test_pups_e_vec_dot(void) {
    const struct ggml_type_traits_cpu * tr = ggml_get_type_traits_cpu(GGML_TYPE_PUPS_E);
    check(tr->vec_dot != NULL, "pups_e has a vec_dot");
    check(tr->vec_dot_type == GGML_TYPE_Q8_K, "pups_e vec_dot_type is Q8_K");
    check(tr->nrows == 1, "pups_e nrows is 1");
    if (tr->vec_dot == NULL) {
        return;
    }

    block_pups_e x[2] = {
        make_pups_e_block(0xAA, 1, ggml_fp32_to_fp16(1.0f)),
        make_pups_e_block(0x79, 0, ggml_fp32_to_fp16(0.5f)), // all trits 0, the used floor applies
    };
    block_q8_K y[2];
    memset(y, 0, sizeof(y));
    for (int b = 0; b < 2; ++b) {
        y[b].d = 0.0125f;
        for (int i = 0; i < 256; ++i) {
            y[b].qs[i] = (int8_t) ((i * 37) % 255 - 127);
        }
    }

    float dot = 0.0f;
    tr->vec_dot(512, &dot, 0, x, 0, y, 0, 1);

    float w[512];
    dequantize_row_pups_e(x, w, 512);
    double ref = 0.0;
    for (int i = 0; i < 512; ++i) {
        ref += (double) w[i] * ((double) y[i / 256].qs[i % 256] * (double) y[i / 256].d);
    }
    const double rel = std::fabs((double) dot - ref) / (std::fabs(ref) + 1e-12);
    char what[160];
    snprintf(what, sizeof(what), "pups_e vec_dot %.9g vs dequantized dot %.9g, relative error %.3e", (double) dot, ref, rel);
    check(rel < 1e-5, what);

    // random blocks against the generic kernel's formula, which the SIMD kernel of an AVX2 build
    // may only leave in the order of its float additions
    enum { NB = 64 };
    static block_pups_e xr[NB];
    static block_q8_K   yr[NB];
    uint32_t rng = 0x9E3779B9u;
    auto next = [&rng]() {
        rng = rng * 1664525u + 1013904223u;
        return rng >> 8;
    };
    for (int b = 0; b < NB; ++b) {
        for (int j = 0; j < 52; ++j) {
            xr[b].qs[j] = (uint8_t) (next() % 243); // every base-3 code below 3^5
        }
        for (int j = 0; j < 16; ++j) {
            xr[b].steps[j] = (uint8_t) (next() & 0xFF);
        }
        xr[b].d = ggml_fp32_to_fp16(0.25f + (next() % 1000) / 333.0f);
        yr[b].d = 0.001f + (next() % 1000) / 20000.0f;
        for (int j = 0; j < 256; ++j) {
            yr[b].qs[j] = (int8_t) ((int) (next() % 255) - 127);
        }
        memset(yr[b].bsums, 0, sizeof(yr[b].bsums));
    }
    double worst = 0.0;
    for (int pass = 0; pass < 2; ++pass) {
        // pass 0: one block per call; pass 1: the whole row
        const int nb = pass == 0 ? NB : 1;
        const int per = pass == 0 ? 1 : NB;
        for (int b = 0; b < nb; ++b) {
            float dot = 0.0f;
            tr->vec_dot(256 * per, &dot, 0, xr + b * per, 0, yr + b * per, 0, 1);
            double ref = 0.0;
            double mag = 0.0;
            pups_e_reference(xr + b * per, yr + b * per, per, &ref, &mag);
            worst = std::max(worst, std::fabs((double) dot - ref) / (mag + 1e-30));
        }
    }
    snprintf(what, sizeof(what), "pups_e vec_dot on %d random blocks, worst error %.3e of the terms' size", NB, worst);
    check(worst < 1e-5, what);
}

// The generic kernel's formula: trits, the step of each group of 4 values and the dot product.
// `ref` is the same sum in double, `mag` the sum of the terms' absolute values (a cancelled sum
// has a small `ref` and is still compared on that scale).
static void pups_e_reference(const block_pups_e * x, const block_q8_K * y, int nb, double * ref, double * mag) {
    static const uint8_t pow3[5] = { 1, 3, 9, 27, 81 };
    static const float no_levels[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    const float * levels = ggml_pups_levels_data();
    if (levels == NULL) {
        levels = no_levels;
    }
    double acc = 0.0;
    double sum_mag = 0.0;
    for (int i = 0; i < nb; ++i) {
        const float d = ggml_fp16_to_fp32(x[i].d);
        for (int g = 0; g < 64; ++g) {
            int sum = 0;
            int used = 0;
            for (int m = 0; m < 4; ++m) {
                const int j = 4 * g + m;
                const int trit = ((x[i].qs[j / 5] / pow3[j % 5]) % 3) - 1;
                used += trit != 0;
                sum += trit * y[i].qs[j];
            }
            const int code = (x[i].steps[g / 4] >> (2 * (g % 4))) & 3;
            const float su = sqrtf((float) (used > 0 ? used : 1));
            float step = 1.0f + levels[code] / su;
            step = step < 0.125f ? 0.125f : (step > 2.0f ? 2.0f : step);
            const double term = (double) sum * ((double) d * (double) step) * (double) y[i].d;
            acc += term;
            sum_mag += std::fabs(term);
        }
    }
    *ref = acc;
    *mag = sum_mag;
}

static void test_pups_l_get_rows(void) {
    struct ggml_init_params params = {
        /* .mem_size   = */ 1u << 20,
        /* .mem_buffer = */ NULL,
        /* .no_alloc   = */ false,
    };
    struct ggml_context * ctx = ggml_init(params);
    check(ctx != NULL, "ggml_init for GET_ROWS");
    if (!ctx) {
        return;
    }

    struct ggml_tensor * w = ggml_new_tensor_2d(ctx, GGML_TYPE_PUPS_L, 128, 3);
    block_pups_l rows[3];
    for (int r = 0; r < 3; ++r) {
        rows[r] = make_pups_l_block(r == 1 ? 0x00 : 0xAA, ggml_fp32_to_fp16(0.25f * (float) (r + 1)));
    }
    memcpy(w->data, rows, sizeof(rows));

    struct ggml_tensor * idx = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 3);
    ((int32_t *) idx->data)[0] = 2;
    ((int32_t *) idx->data)[1] = 0;
    ((int32_t *) idx->data)[2] = 1;

    struct ggml_tensor * out = ggml_get_rows(ctx, w, idx);
    struct ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, out);
    ggml_graph_compute_with_ctx(ctx, gf, 1);

    float ref[3][128];
    for (int r = 0; r < 3; ++r) {
        dequantize_row_pups_l(&rows[r], ref[r], 128);
    }
    static const int order[3] = { 2, 0, 1 };
    const float * got = (const float *) out->data;
    bool ok = out->type == GGML_TYPE_F32 && out->ne[0] == 128 && out->ne[1] == 3;
    for (int r = 0; ok && r < 3; ++r) {
        for (int i = 0; i < 128; ++i) {
            if (!same_f32(got[r * 128 + i], ref[order[r]][i])) {
                fprintf(stderr, "FAIL: pups_l GET_ROWS value at row %d, column %d\n", r, i);
                ok = false;
                break;
            }
        }
    }
    check(ok, "pups_l GET_ROWS equals dequantize_row_pups_l");

    ggml_free(ctx);
}

static void test_pups_l_traits(void) {
    const struct ggml_type_traits_cpu * tr = ggml_get_type_traits_cpu(GGML_TYPE_PUPS_L);
    check(tr->vec_dot == NULL, "pups_l has no vec_dot");
    check(tr->nrows == 1, "pups_l nrows is 1");

    // the CPU backend must refuse a matrix multiply with a pups_l weight, its only reader is GET_ROWS
    struct ggml_init_params params = {
        /* .mem_size   = */ 1u << 20,
        /* .mem_buffer = */ NULL,
        /* .no_alloc   = */ false,
    };
    struct ggml_context * ctx = ggml_init(params);
    if (!ctx) {
        check(false, "ggml_init for supports_op");
        return;
    }
    ggml_backend_dev_t dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    check(dev != NULL, "CPU device found");

    struct ggml_tensor * wl = ggml_new_tensor_2d(ctx, GGML_TYPE_PUPS_L, 128, 2);
    struct ggml_tensor * xl = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 128, 1);
    struct ggml_tensor * ml = ggml_mul_mat(ctx, wl, xl);
    check(dev != NULL && !ggml_backend_dev_supports_op(dev, ml), "CPU refuses MUL_MAT on pups_l");

    struct ggml_tensor * we = ggml_new_tensor_2d(ctx, GGML_TYPE_PUPS_E, 256, 2);
    struct ggml_tensor * xe = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 256, 1);
    struct ggml_tensor * me = ggml_mul_mat(ctx, we, xe);
    check(dev != NULL && ggml_backend_dev_supports_op(dev, me), "CPU accepts MUL_MAT on pups_e");

    ggml_free(ctx);
}

static void test_pups_validate(void) {
    block_pups_e e[2] = {
        make_pups_e_block(0xAA, 0, ggml_fp32_to_fp16(1.0f)),
        make_pups_e_block(0x00, 3, ggml_fp32_to_fp16(0.5f)),
    };
    check(ggml_validate_row_data(GGML_TYPE_PUPS_E, e, sizeof(e)), "pups_e validate accepts finite scales");
    e[1].d = 0x7E00; // fp16 NaN
    check(!ggml_validate_row_data(GGML_TYPE_PUPS_E, e, sizeof(e)), "pups_e validate rejects a NaN scale");

    block_pups_l l[2] = {
        make_pups_l_block(0xAA, ggml_fp32_to_fp16(1.0f)),
        make_pups_l_block(0x00, ggml_fp32_to_fp16(0.25f)),
    };
    check(ggml_validate_row_data(GGML_TYPE_PUPS_L, l, sizeof(l)), "pups_l validate accepts finite scales");
    l[0].d = 0xFC00; // fp16 -inf
    check(!ggml_validate_row_data(GGML_TYPE_PUPS_L, l, sizeof(l)), "pups_l validate rejects an infinite scale");
}

static void test_pups_levels(void) {
    check(ggml_pups_levels_set(), "levels are set");
    check(ggml_pups_set_levels(PUP_LEVELS), "the same levels are accepted again");

    const float other[4] = { 0.1f, 0.2f, 0.3f, 0.4f };
    check(!ggml_pups_set_levels(other), "different levels are refused");

    const float * data = ggml_pups_levels_data();
    check(data != NULL && memcmp(data, PUP_LEVELS, sizeof(PUP_LEVELS)) == 0, "the first levels are kept");

    // 0x7A has one trit +1 and four 0: used = 1, so the step uses the first levels
    const block_pups_e blk = make_pups_e_block(0x7A, 1, ggml_fp32_to_fp16(1.0f));
    float y[256];
    dequantize_row_pups_e(&blk, y, 256);
    char what[128];
    snprintf(what, sizeof(what), "dequantization still uses the first levels (got %.9g)", (double) y[0]);
    check(same_f32(y[0], 1.0f + PUP_LEVELS[1]), what);
}

int main(void) {
    if (!ggml_pups_set_levels(PUP_LEVELS)) {
        fprintf(stderr, "FAIL: the first ggml_pups_set_levels call was refused\n");
        return 1;
    }
    // fills the FP16 conversion table used by the CPU kernels
    ggml_cpu_init();

    test_existing_types();
    test_pups_e_sizes();
    test_pups_l_sizes();
    test_pups_e_dequant();
    test_pups_l_dequant();
    test_pups_e_vec_dot();
    test_pups_l_get_rows();
    test_pups_l_traits();
    test_pups_validate();
    test_pups_levels();

    if (g_fails != 0) {
        fprintf(stderr, "%d check(s) failed\n", g_fails);
        return 1;
    }
    printf("test-pups-quants: all checks passed\n");
    return 0;
}
