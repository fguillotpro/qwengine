// Shared-expert down [2048,512] scaled by sigmoid(shared gate logit) -> FP32.
#include "kernels/linear/fp8/fp8_a8_schedule.cuh"
#include "kernels/linear/fp8/fp8_launch.cuh"

namespace qwengine::kernels::detail {
namespace {
using Geometry       = Fp8Geometry<2048, 512>;
constexpr auto kKind = LinearEpilogue::SharedScale;
// K = 512 = 4 phases of 128 (4 values per lane, identical FP32 K-order to baseline);
// 2 row warps x 2 rows = 512 CTAs saturating all 170 SMs.
using Gemv = Fp8GemvSchedule<2, 2, 4, 1, Fp8CodeCache::Default, 4, 4, 1>;
using C2   = Fp8SimtSchedule<2, 2, 4, 2, 1, Fp8SimtActivationAccess::TokenPacked,
                             Fp8CodeCache::Default, 1, Fp8SimtBlockOrder::RowsContiguous, 4, 1>;
using C3   = Fp8SimtSchedule<2, 2, 4, 3, 1, Fp8SimtActivationAccess::TokenPacked,
                             Fp8CodeCache::Default, 1, Fp8SimtBlockOrder::RowsContiguous, 4, 1>;
using C4   = Fp8SimtSchedule<2, 2, 4, 4, 1, Fp8SimtActivationAccess::TokenPacked,
                             Fp8CodeCache::Default, 1, Fp8SimtBlockOrder::RowsContiguous, 4, 1>;
using C5   = Fp8SimtSchedule<2, 2, 4, 5, 1, Fp8SimtActivationAccess::TokenPacked,
                             Fp8CodeCache::Default, 1, Fp8SimtBlockOrder::RowsContiguous, 4, 1>;
using C6   = Fp8SimtSchedule<2, 2, 4, 6, 1, Fp8SimtActivationAccess::TokenPacked,
                             Fp8CodeCache::Default, 1, Fp8SimtBlockOrder::RowsContiguous, 4, 1>;
using C7   = Fp8SimtSchedule<2, 2, 4, 7, 1, Fp8SimtActivationAccess::TokenPacked,
                             Fp8CodeCache::Default, 1, Fp8SimtBlockOrder::RowsContiguous, 4, 1>;
using C8   = Fp8SimtSchedule<2, 2, 4, 8, 1, Fp8SimtActivationAccess::TokenPacked,
                             Fp8CodeCache::Default, 1, Fp8SimtBlockOrder::RowsContiguous, 4, 1>;
using C16  = Fp8SimtSchedule<2, 2, 4, 16, 1, Fp8SimtActivationAccess::TokenPacked,
                             Fp8CodeCache::Default, 1, Fp8SimtBlockOrder::RowsContiguous, 2, 1>;

template <bool Int8 = false, bool H64 = false>
Fp8LaunchFn select_a16(std::int32_t tokens) {
    if (tokens == 1) return launch_fp8_gemv<Geometry, kKind, Gemv, Int8, H64>;
    if (tokens <= 2) return launch_fp8_simt<Geometry, kKind, 2, C2, false, Int8, H64>;
    if (tokens == 3) return launch_fp8_simt<Geometry, kKind, 3, C3, true, Int8, H64>;
    if (tokens == 4) return launch_fp8_simt<Geometry, kKind, 4, C4, true, Int8, H64>;
    if (tokens == 5) return launch_fp8_simt<Geometry, kKind, 5, C5, true, Int8, H64>;
    if (tokens == 6) return launch_fp8_simt<Geometry, kKind, 6, C6, true, Int8, H64>;
    if (tokens == 7) return launch_fp8_simt<Geometry, kKind, 7, C7, true, Int8, H64>;
    if (tokens <= 8) return launch_fp8_simt<Geometry, kKind, 8, C8, true, Int8, H64>;
    return launch_fp8_simt<Geometry, kKind, 16, C16, false, Int8>;
}
} // namespace

const Fp8ShapeEntry kFp8N2048K512{
    2048, 512, kKind,
    launch_fp8_a16_narrow<Geometry, kKind, launch_fp8_a16_chunks<16, select_a16<false>, Geometry>>,
    launch_fp8_a8<Geometry, kKind, Fp8A8SmallTokenK128Schedule, 128, Fp8A8GroupedSchedule, Fp8MmaMode::Fp8Block64>,
    256,
    launch_fp8_a16_narrow<Geometry, kKind, launch_fp8_a16_chunks<16, select_a16<true>, Geometry>, true>,
    launch_fp8_a8<Geometry, kKind, Fp8A8SmallTokenK128Schedule, 128, Fp8A8GroupedSchedule, Fp8MmaMode::Int8Block64>,
    256,
    launch_fp8_a16_chunks<8, select_a16<true, true>, Geometry>,
    launch_fp8_a8<Geometry, kKind, Fp8A8SmallTokenK128Schedule, 128, Fp8A8GroupedSchedule, Fp8MmaMode::Int8Token>,
    // Batched steps: 9..32 rows, 2.7-2.8 us vs 3.1-5.0 us (SIMT C16 at 9..16).
    launch_fp8_a16_batched<
        launch_fp8_a16_narrow<Geometry, kKind, launch_fp8_a16_chunks<16, select_a16<false>, Geometry>>,
        launch_fp8_a16_gemm_pdl<Geometry, kKind, Fp8A16GemmTile32x16K128>,
        launch_fp8_a16_gemm_pdl<Geometry, kKind, Fp8A16GemmTile32x16K128>,
        launch_fp8_a16_gemm_pdl<Geometry, kKind, Fp8A16GemmTile32x16K128>,
        launch_fp8_a16_narrow<Geometry, kKind, launch_fp8_a16_chunks<16, select_a16<false>, Geometry>>>};
} // namespace qwengine::kernels::detail
