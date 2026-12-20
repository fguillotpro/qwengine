// [512,2048] BF16-store projection (DFlash2 conv kernel_projection & context kv_proj).
// Narrow N=512: 2 rows/CTA (RowWarps=1, RowsPerWarp=2) x KSplit=4 -> 256 CTAs (128 threads, 1 phase)
// saturating all 170 SMs on RTX 5090 instead of 32-CTA Tile8.
#include "kernels/linear/fp8/fp8_a8_schedule.cuh"
#include "kernels/linear/fp8/fp8_launch.cuh"

namespace qwengine::kernels::detail {
namespace {
using Geometry       = Fp8Geometry<512, 2048>;
constexpr auto kKind = LinearEpilogue::StoreBf16;

using Gemv = Fp8GemvSchedule<1, 2, 16, 1, Fp8CodeCache::Default, 1, 4, 4>;
using C2   = Fp8SimtSchedule<1, 2, 16, 2, 1, Fp8SimtActivationAccess::TokenPacked,
                             Fp8CodeCache::Default, 1, Fp8SimtBlockOrder::RowsContiguous, 4, 4>;
using C4   = Fp8SimtSchedule<1, 2, 16, 4, 1, Fp8SimtActivationAccess::TokenPacked,
                             Fp8CodeCache::Default, 1, Fp8SimtBlockOrder::RowsContiguous, 4, 4>;
using C8   = Fp8SimtSchedule<1, 2, 16, 8, 1, Fp8SimtActivationAccess::TokenPacked,
                             Fp8CodeCache::Default, 1, Fp8SimtBlockOrder::RowsContiguous, 4, 4>;
using Tile16 = Fp8A16KSplitSchedule<8, 16, 2>;

void launch_tile(const Fp8Call& call) {
    if (call.tokens == 1) return launch_fp8_gemv<Geometry, kKind, Gemv>(call);
    if (call.tokens <= 2) return launch_fp8_simt<Geometry, kKind, 2, C2>(call);
    if (call.tokens <= 4) return launch_fp8_simt<Geometry, kKind, 4, C4>(call);
    if (call.tokens <= 8) return launch_fp8_simt<Geometry, kKind, 8, C8>(call);
    return launch_fp8_ksplit<Geometry, kKind, 16, Tile16>(call);
}

void launch_a16(const Fp8Call& call) {
    launch_fp8_a16_narrow<Geometry, kKind, launch_tile>(call);
}
} // namespace

const Fp8ShapeEntry kFp8N512K2048{
    512, 2048, kKind, launch_a16,
    launch_fp8_a8<Geometry, kKind, Fp8A8SmallTokenSchedule, 128, Fp8A8GroupedSchedule, Fp8MmaMode::Fp8Block64>,
    256, nullptr, nullptr, kFp8AutoNeverA8, nullptr, nullptr,
    // Batched verify steps (the context kv_proj of B x W rows): at 17..32 rows a 4-CTA cluster
    // K-split, 128 CTAs instead of 16 32 x 32 GEMM tiles. In-model (CUPTI) at 32 rows: 5.6 us vs
    // 17.6-17.9 us; at 9..16 rows the 32-CTA K-split stays (6.1-6.4 us vs 9.3 us clustered).
    launch_fp8_a16_batched<launch_a16, launch_a16,
                           launch_fp8_ksplit<Geometry, kKind, 32, Fp8A16KSplitBatched<8, 32, 1, 4>>,
                           launch_fp8_ksplit<Geometry, kKind, 32, Fp8A16KSplitBatched<8, 32, 1, 4>>,
                           launch_a16>};
} // namespace qwengine::kernels::detail
