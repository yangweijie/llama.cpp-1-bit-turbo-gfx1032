// Mixed-precision KV cache: q8_0 K (quality-preserving) + RotorQuant 3-bit V.
// K stays on the stock q8_0 vec_dot path, V uses the planar dequantizer.

#include "../fattn-vec.cuh"

DECL_FATTN_VEC_CASE( 64, GGML_TYPE_Q8_0, GGML_TYPE_PLANAR3_0);
DECL_FATTN_VEC_CASE(128, GGML_TYPE_Q8_0, GGML_TYPE_PLANAR3_0);
DECL_FATTN_VEC_CASE(256, GGML_TYPE_Q8_0, GGML_TYPE_PLANAR3_0);
