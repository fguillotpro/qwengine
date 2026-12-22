// [2048,4096] with the GR residual-stream write (gdn.out / qsa.o).
// 256-CTA SIMT/GEMV (8 rows/CTA, KSplit=4) saturates all 170 SMs on RTX 5090 (vs 128-CTA KSplit
// MMA) with identical per-token FP32 accumulation across T=1..8 and OutGrWrite preload.
#include "kernels/linear/fp8/fp8_a8_schedule.cuh"
#include "kernels/linear/fp8/fp8_launch.cuh"

namespace qwengine::kernels::detail {
namespace {
using Geometry       = Fp8Geometry<2048, 4096>;
constexpr auto kKind = LinearEpilogue::GrWrite;

using Gemv = Fp8GemvSchedule<2, 4, 16, 1, Fp8CodeCache::Streaming, 2, 2, 4>;
// On pre-sm_90 GPUs (e.g. 82-SM RTX 3090), 512 CTAs (128 threads/CTA, MinBlocks=4) eliminates
// the 10-CTA tail wave of 256 CTAs @ 3 CTAs/SM.
using GemvPreSm90 = Fp8GemvSchedule<1, 4, 16, 1, Fp8CodeCache::Streaming, 2, 4, 4>;
using C2   = Fp8SimtSchedule<2, 4, 16, 2, 1, Fp8SimtActivationAccess::TokenPacked,
                             Fp8CodeCache::Streaming, 1, Fp8SimtBlockOrder::RowsContiguous, 2, 4>;
using C3   = Fp8SimtSchedule<2, 4, 16, 3, 1, Fp8SimtActivationAccess::TokenPacked,
                             Fp8CodeCache::Streaming, 1, Fp8SimtBlockOrder::RowsContiguous, 2, 4>;
using C4   = Fp8SimtSchedule<2, 4, 16, 4, 1, Fp8SimtActivationAccess::TokenPacked,
                             Fp8CodeCache::Streaming, 1, Fp8SimtBlockOrder::RowsContiguous, 2, 4>;
using C5   = Fp8SimtSchedule<2, 4, 16, 5, 1, Fp8SimtActivationAccess::TokenPacked,
                             Fp8CodeCache::Streaming, 1, Fp8SimtBlockOrder::RowsContiguous, 2, 4>;
using C6   = Fp8SimtSchedule<2, 4, 16, 6, 1, Fp8SimtActivationAccess::TokenPacked,
                             Fp8CodeCache::Streaming, 1, Fp8SimtBlockOrder::RowsContiguous, 2, 4>;
using C7   = Fp8SimtSchedule<2, 4, 16, 7, 1, Fp8SimtActivationAccess::TokenPacked,
                             Fp8CodeCache::Streaming, 1, Fp8SimtBlockOrder::RowsContiguous, 2, 4>;
using C8   = Fp8SimtSchedule<2, 4, 16, 8, 1, Fp8SimtActivationAccess::TokenPacked,
                             Fp8CodeCache::Streaming, 1, Fp8SimtBlockOrder::RowsContiguous, 2, 4>;
using Tile8  = Fp8A16KSplitSchedule<8, 8, 2, Fp8A16KSplitCache::Default,
                                    Fp8A16KSplitCache::Streaming,
                                    Fp8A16KSplitActivationStage::ActiveOnly, 2>;
using Tile16 = Fp8A16KSplitSchedule<8, 16, 1, Fp8A16KSplitCache::Default,
                                    Fp8A16KSplitCache::Streaming,
                                    Fp8A16KSplitActivationStage::ActiveOnly, 2>;

template <bool Int8 = false, bool H64 = false>
Fp8LaunchFn select_a16(std::int32_t tokens) {
    if (tokens == 1) {
        return current_device_supports_cluster()
                   ? launch_fp8_gemv<Geometry, kKind, Gemv, Int8, H64>
                   : launch_fp8_gemv<Geometry, kKind, GemvPreSm90, Int8, H64>;
    }
    if (tokens <= 2) return launch_fp8_simt<Geometry, kKind, 2, C2, false, Int8, H64>;
    if (tokens == 3) return launch_fp8_simt<Geometry, kKind, 3, C3, true, Int8, H64>;
    if (tokens == 4) return launch_fp8_simt<Geometry, kKind, 4, C4, true, Int8, H64>;
    if (tokens == 5) return launch_fp8_simt<Geometry, kKind, 5, C5, true, Int8, H64>;
    if (tokens == 6) return launch_fp8_simt<Geometry, kKind, 6, C6, true, Int8, H64>;
    if (tokens == 7) return launch_fp8_simt<Geometry, kKind, 7, C7, true, Int8, H64>;
    if (tokens <= 8) return launch_fp8_simt<Geometry, kKind, 8, C8, true, Int8, H64>;
    return launch_fp8_ksplit<Geometry, kKind, 16, Tile16, Int8>;
}
} // namespace

const Fp8ShapeEntry kFp8N2048K4096{
    2048, 4096, kKind,
    launch_fp8_a16_narrow<Geometry, kKind, launch_fp8_a16_chunks<16, select_a16<false>, Geometry>>,
    launch_fp8_a8<Geometry, kKind, Fp8A8SmallTokenSchedule, 128, Fp8A8GroupedSchedule, Fp8MmaMode::Fp8Block64>,
    256,
    launch_fp8_a16_narrow<Geometry, kKind, launch_fp8_a16_chunks<16, select_a16<true>, Geometry>, true>,
    launch_fp8_a8<Geometry, kKind, Fp8A8SmallTokenSchedule, 128, Fp8A8GroupedSchedule, Fp8MmaMode::Int8Block64>,
    256,
    launch_fp8_a16_chunks<8, select_a16<true, true>, Geometry>,
    launch_fp8_a8<Geometry, kKind, Fp8A8SmallTokenSchedule, 128, Fp8A8GroupedSchedule, Fp8MmaMode::Int8Token>,
    // Batched steps: 128 row tiles leave this one-wave K-split latency-bound (16 groups of K in
    // sequence per CTA); 2-CTA clusters halve each CTA's K walk. In-model (CUPTI) at 16 / 32 rows:
    // 9.4-10.0 / 20.7-21.6 us vs 11.1 / 23.3-23.9 us unclustered. 33..64 rows: Tile32K128 GEMM.
    launch_fp8_a16_batched<
        launch_fp8_a16_narrow<Geometry, kKind, launch_fp8_a16_chunks<16, select_a16<false>, Geometry>>,
        launch_fp8_ksplit<Geometry, kKind, 16, Fp8A16KSplitBatched<8, 16, 2, 2>>,
        launch_fp8_ksplit<Geometry, kKind, 32, Fp8A16KSplitBatched<4, 32, 2, 2>>,
        launch_fp8_ksplit<Geometry, kKind, 32, Fp8A16KSplitBatched<4, 32, 2, 2>>,
        launch_fp8_a16_gemm_pdl<Geometry, kKind, Fp8A16GemmTile32x16K128>>};
} // namespace qwengine::kernels::detail
