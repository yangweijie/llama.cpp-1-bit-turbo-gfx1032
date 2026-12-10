#include "common.cuh"

#define MMVQ_MAX_BATCH_SIZE 8 // Max. batch size for which to use MMVQ kernels.

// Wider ncols_dst kernels. Only instantiated for quantization types that have no MMQ kernel
// (Q1_0 / Q1_0_g128), where MMVQ is the only available path and per-launch weight re-reads
// dominate prompt processing throughput.
#define MMVQ_MAX_BATCH_SIZE_WIDE 32

// Whether the type has 16- and 32-column MMVQ kernels in addition to the 1-8 range above.
constexpr bool ggml_cuda_mmvq_has_wide_ncols(ggml_type type) {
    return type == GGML_TYPE_Q1_0 || type == GGML_TYPE_Q1_0_g128;
}

// Returns the maximum batch size for which MMVQ should be used for MUL_MAT_ID,
// based on the quantization type and GPU architecture (compute capability).
int get_mmvq_mmid_max_batch(ggml_type type, int cc);

void ggml_cuda_mul_mat_vec_q(ggml_backend_cuda_context & ctx,
    const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids, ggml_tensor * dst, const ggml_cuda_mm_fusion_args_host * fusion = nullptr);

void ggml_cuda_op_mul_mat_vec_q(
    ggml_backend_cuda_context & ctx,
    const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst, const char * src0_dd_i, const float * src1_ddf_i,
    const char * src1_ddq_i, float * dst_dd_i, const int64_t row_low, const int64_t row_high, const int64_t src1_ncols,
    const int64_t src1_padded_row_size, cudaStream_t stream);
