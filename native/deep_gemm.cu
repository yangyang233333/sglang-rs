#include <deep_gemm/impls/sm90_fp8_gemm_1d2d.cuh>

// Each plan is a separate image, with a single entry point enumerated by
// the driver. Keep M dynamic so one kernel serves an entire batch class.
using namespace deep_gemm;
static void materialize() {
    auto function = &sm90_fp8_gemm_1d2d_impl<0, DG_N, DG_K, 1, DG_BM, DG_BN, 128, DG_SWIZZLE, DG_STAGES,
                                             (DG_K / 128) % DG_STAGES, 128, DG_BM * 2, 1, false, DG_GRID,
                                             GemmType::Normal, EpilogueIdentity, false>;
}
