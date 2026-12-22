// [2048,10240] BF16-store projection (DFlash2 target feature fusion fc).
#include "kernels/linear/fp8/fp8_a8_schedule.cuh"
#include "kernels/linear/fp8/fp8_launch.cuh"

namespace qwengine::kernels::detail {
namespace {
using Geometry       = Fp8Geometry<2048, 10240>;
constexpr auto kKind = LinearEpilogue::StoreBf16;

using Gemv = Fp8GemvSchedule<2, 4, 16, 1, Fp8CodeCache::Streaming, 2, 2, 4>;
using C2   = Fp8SimtSchedule<2, 4, 16, 2, 1, Fp8SimtActivationAccess::TokenPacked,
                             Fp8CodeCache::Streaming, 1, Fp8SimtBlockOrder::RowsContiguous, 2, 4>;
using C4   = Fp8SimtSchedule<2, 4, 16, 4, 1, Fp8SimtActivationAccess::TokenPacked,
                             Fp8CodeCache::Streaming, 1, Fp8SimtBlockOrder::RowsContiguous, 2, 4>;
using C8   = Fp8SimtSchedule<2, 4, 16, 8, 1, Fp8SimtActivationAccess::TokenPacked,
                             Fp8CodeCache::Streaming, 1, Fp8SimtBlockOrder::RowsContiguous, 1, 4>;
using Tile8  = Fp8A16KSplitSchedule<8, 8, 2, Fp8A16KSplitCache::Default,
                                    Fp8A16KSplitCache::Streaming,
                                    Fp8A16KSplitActivationStage::ActiveOnly, 2>;
using Tile16 = Fp8A16KSplitSchedule<8, 16, 1, Fp8A16KSplitCache::Default,
                                    Fp8A16KSplitCache::Streaming,
                                    Fp8A16KSplitActivationStage::ActiveOnly, 2>;

Fp8LaunchFn select_a16(std::int32_t tokens) {
    if (tokens == 1) return launch_fp8_gemv<Geometry, kKind, Gemv>;
    if (tokens <= 2) return launch_fp8_simt<Geometry, kKind, 2, C2>;
    if (tokens <= 4) return launch_fp8_simt<Geometry, kKind, 4, C4>;
    if (tokens <= 8) return launch_fp8_ksplit<Geometry, kKind, 8, Tile8>;
    return launch_fp8_ksplit<Geometry, kKind, 16, Tile16>;
}

void launch_a16(const Fp8Call& call) {
    launch_fp8_a16_narrow<Geometry, kKind, launch_fp8_a16_chunks<16, select_a16, Geometry>>(call);
}
} // namespace

const Fp8ShapeEntry kFp8N2048K10240{
    2048, 10240, kKind, launch_a16,
    launch_fp8_a8<Geometry, kKind, Fp8A8SmallTokenSchedule, 128, Fp8A8GroupedSchedule, Fp8MmaMode::Fp8Block64>,
    256, nullptr, nullptr, kFp8AutoNeverA8, nullptr, nullptr,
    // Batched verify steps (the context fc of B x W rows): 2-CTA cluster K-splits halve each
    // CTA's 20-group K walk. In-model (CUPTI) at 16 / 32 rows: 17.6 / 27.9 us vs 25.0-25.7 us
    // (16-row K-split) / 105.5-106.1 us (32 x 32 GEMM tiles, 64 CTAs).
    launch_fp8_a16_batched<launch_a16,
                           launch_fp8_ksplit<Geometry, kKind, 16, Fp8A16KSplitBatched<8, 16, 2, 2>>,
                           launch_fp8_ksplit<Geometry, kKind, 32, Fp8A16KSplitBatched<8, 32, 1, 2>>,
                           launch_fp8_ksplit<Geometry, kKind, 32, Fp8A16KSplitBatched<8, 32, 1, 2>>,
                           launch_a16>};
} // namespace qwengine::kernels::detail
