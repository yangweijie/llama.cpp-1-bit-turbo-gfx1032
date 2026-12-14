// RotorQuant: quantized K (IsoQuant 4-bit). Instances only for D == 128/256.

#include "../fattn-vec.cuh"

DECL_FATTN_VEC_CASE( 64, GGML_TYPE_ISO4_0, GGML_TYPE_ISO4_0);
DECL_FATTN_VEC_CASE(128, GGML_TYPE_ISO4_0, GGML_TYPE_ISO4_0);
DECL_FATTN_VEC_CASE(256, GGML_TYPE_ISO4_0, GGML_TYPE_ISO4_0);
