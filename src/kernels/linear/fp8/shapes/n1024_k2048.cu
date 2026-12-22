// Shared-expert gate|up [1024,2048] with the SwiGLU pair epilogue -> h bf16 [T][512].
#include "kernels/linear/fp8/fp8_a8_schedule.cuh"
#include "kernels/linear/fp8/fp8_launch.cuh"

namespace qwengine::kernels::detail {
namespace {
using Geometry       = Fp8Geometry<1024, 2048>;
constexpr auto kKind = LinearEpilogue::SwiGlu;
using Gemv = Fp8GemvSchedule<2, 2, 16, 1, Fp8CodeCache::Default, 2, 4, 1>;
using C2   = Fp8SimtSchedule<2, 2, 16, 2, 1, Fp8SimtActivationAccess::TokenPacked,
                             Fp8CodeCache::Default, 1, Fp8SimtBlockOrder::RowsContiguous, 4, 1>;
using C3   = Fp8SimtSchedule<2, 2, 16, 3, 1, Fp8SimtActivationAccess::TokenPacked,
                             Fp8CodeCache::Default, 1, Fp8SimtBlockOrder::RowsContiguous, 4, 1>;
using C4   = Fp8SimtSchedule<2, 2, 16, 4, 1, Fp8SimtActivationAccess::TokenPacked,
                             Fp8CodeCache::Default, 1, Fp8SimtBlockOrder::RowsContiguous, 4, 1>;
using C5   = Fp8SimtSchedule<2, 2, 16, 5, 1, Fp8SimtActivationAccess::TokenPacked,
                             Fp8CodeCache::Default, 1, Fp8SimtBlockOrder::RowsContiguous, 4, 1>;
using C6   = Fp8SimtSchedule<2, 2, 16, 6, 1, Fp8SimtActivationAccess::TokenPacked,
                             Fp8CodeCache::Default, 1, Fp8SimtBlockOrder::RowsContiguous, 4, 1>;
using C7   = Fp8SimtSchedule<2, 2, 16, 7, 1, Fp8SimtActivationAccess::TokenPacked,
                             Fp8CodeCache::Default, 1, Fp8SimtBlockOrder::RowsContiguous, 4, 1>;
using C8   = Fp8SimtSchedule<2, 2, 16, 8, 1, Fp8SimtActivationAccess::TokenPacked,
                             Fp8CodeCache::Default, 1, Fp8SimtBlockOrder::RowsContiguous, 4, 1>;
using C16  = Fp8SimtSchedule<2, 2, 16, 8, 1, Fp8SimtActivationAccess::TokenPacked,
                             Fp8CodeCache::Default, 1, Fp8SimtBlockOrder::TokenTilesContiguous, 2, 1>;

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

const Fp8ShapeEntry kFp8N1024K2048{
    1024, 2048, kKind,
    launch_fp8_a16_narrow<Geometry, kKind, launch_fp8_a16_chunks<16, select_a16<false>, Geometry>>,
    launch_fp8_a8<Geometry, kKind, Fp8A8SmallTokenSchedule, 256, Fp8A8GroupedSchedule, Fp8MmaMode::Fp8Block64>,
    256,
    launch_fp8_a16_narrow<Geometry, kKind, launch_fp8_a16_chunks<16, select_a16<true>, Geometry>, true>,
    launch_fp8_a8<Geometry, kKind, Fp8A8SmallTokenSchedule, 256, Fp8A8GroupedSchedule, Fp8MmaMode::Int8Block64>,
    256,
    launch_fp8_a16_chunks<8, select_a16<true, true>, Geometry>,
    launch_fp8_a8<Geometry, kKind, Fp8A8SmallTokenSchedule, 256, Fp8A8GroupedSchedule, Fp8MmaMode::Int8Token>,
    // Batched steps: 9..32 rows split K over a 4-CTA cluster (16 rows 8.4 -> 3.4 us, 32 rows
    // 7.5 -> 5.3-5.9 us in a verify graph), 33..64 rows the 32x16 GEMM.
    launch_fp8_a16_batched<
        launch_fp8_a16_narrow<Geometry, kKind, launch_fp8_a16_chunks<16, select_a16<false>, Geometry>>,
        launch_fp8_ksplit<Geometry, kKind, 16, Fp8A16KSplitBatched<8, 16, 2, 4>>,
        launch_fp8_ksplit<Geometry, kKind, 32, Fp8A16KSplitBatched<8, 32, 1, 4>>,
        launch_fp8_ksplit<Geometry, kKind, 32, Fp8A16KSplitBatched<8, 32, 1, 4>>,
        launch_fp8_a16_gemm_pdl<Geometry, kKind, Fp8A16GemmTile32x16K128>>};
} // namespace qwengine::kernels::detail
