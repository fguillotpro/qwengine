// Permuted GR up [8192,256] with the 4-row-group GR mix epilogue -> mix bf16 [T][2048].
#include "kernels/linear/fp8/fp8_a8_schedule.cuh"
#include "kernels/linear/fp8/fp8_launch.cuh"

namespace qwengine::kernels::detail {
namespace {
using Geometry       = Fp8Geometry<8192, 256>;
constexpr auto kKind = LinearEpilogue::GrMix;
// K = 256 = 1 single phase of 256 (8 values per lane); 2 warps/CTA = 8 rows/CTA -> 1024 CTAs
// (6.02 CTAs/SM on 170-SM RTX 5090, eliminating the 2x SM load imbalance of 256 CTAs).
using Gemv = Fp8GemvSchedule<2, 4, 8, 1, Fp8CodeCache::Default, 1, 8>;
using C2   = Fp8SimtSchedule<2, 4, 8, 2, 1, Fp8SimtActivationAccess::TokenPacked,
                             Fp8CodeCache::Default, 1, Fp8SimtBlockOrder::RowsContiguous, 8>;
using C3   = Fp8SimtSchedule<2, 4, 8, 3, 1, Fp8SimtActivationAccess::TokenPacked,
                             Fp8CodeCache::Default, 1, Fp8SimtBlockOrder::RowsContiguous, 8>;
using C4   = Fp8SimtSchedule<2, 4, 8, 4, 1, Fp8SimtActivationAccess::TokenPacked,
                             Fp8CodeCache::Default, 1, Fp8SimtBlockOrder::RowsContiguous, 8>;
using C5   = Fp8SimtSchedule<2, 4, 8, 5, 1, Fp8SimtActivationAccess::TokenPacked,
                             Fp8CodeCache::Default, 1, Fp8SimtBlockOrder::RowsContiguous, 6>;
using C6   = Fp8SimtSchedule<2, 4, 8, 6, 1, Fp8SimtActivationAccess::TokenPacked,
                             Fp8CodeCache::Default, 1, Fp8SimtBlockOrder::RowsContiguous, 6>;
using C7   = Fp8SimtSchedule<2, 4, 8, 7, 1, Fp8SimtActivationAccess::TokenPacked,
                             Fp8CodeCache::Default, 1, Fp8SimtBlockOrder::RowsContiguous, 4>;
using C8   = Fp8SimtSchedule<2, 4, 8, 8, 1, Fp8SimtActivationAccess::TokenPacked,
                             Fp8CodeCache::Default, 1, Fp8SimtBlockOrder::RowsContiguous, 4>;
using C16  = Fp8SimtSchedule<8, 8, 8, 16, 1, Fp8SimtActivationAccess::SharedPhase,
                             Fp8CodeCache::Default, 1, Fp8SimtBlockOrder::RowsContiguous, 1>;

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

const Fp8ShapeEntry kFp8N8192K256{
    8192, 256, kKind,
    launch_fp8_a16_any<Geometry, kKind, launch_fp8_a16_chunks<16, select_a16<false>, Geometry>>,
    launch_fp8_a8<Geometry, kKind, Fp8A8SmallTokenK128Schedule, 64, Fp8A8GroupedSchedule, Fp8MmaMode::Fp8Block64>,
    kFp8AutoNeverA8,
    launch_fp8_a16_any<Geometry, kKind, launch_fp8_a16_chunks<16, select_a16<true>, Geometry>,
                       Fp8A16GemmTile64, Fp8A16GemmTile128, Fp8A16GemmTile64::kBlockTokens, true>,
    launch_fp8_a8<Geometry, kKind, Fp8A8SmallTokenK128Schedule, 64, Fp8A8DefaultSchedule, Fp8MmaMode::Int8Block64>,
    256,
    launch_fp8_a16_chunks<8, select_a16<true, true>, Geometry>,
    launch_fp8_a8<Geometry, kKind, Fp8A8SmallTokenK128Schedule, 64, Fp8A8DefaultSchedule, Fp8MmaMode::Int8Token>,
    // Batched steps: 9..64 rows, 3.1-4.5 us vs 4.7-7.7 us (SIMT C16 at 9..16).
    launch_fp8_a16_batched<
        launch_fp8_a16_any<Geometry, kKind, launch_fp8_a16_chunks<16, select_a16<false>, Geometry>>,
        launch_fp8_a16_gemm_pdl<Geometry, kKind, Fp8A16GemmTile64x16K128>,
        launch_fp8_a16_gemm_pdl<Geometry, kKind, Fp8A16GemmTile64x16K128>,
        launch_fp8_a16_gemm_pdl<Geometry, kKind, Fp8A16GemmTile64x16K128>,
        launch_fp8_a16_gemm_pdl<Geometry, kKind, Fp8A16GemmTile64x32>>};
} // namespace qwengine::kernels::detail
