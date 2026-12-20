// Batched DFlash2 FP8 projections (model::BatchRunner drafting): one launch covers several draft
// blocks and reproduces, token by token, the per-block A16 kernel linear_fp8 picks for that shape
// at T = 8 (T = 7 for the draft head): the same kernel template, geometry, schedule and K split,
// with a wider token capacity. A token's output depends only on its own activation row (SIMT: one
// 8-token tile per CTA; K-split MMA: MMA columns are independent and every column takes the same
// K-group and split-reduction order), so each block's rows are bit-identical to its own launch.
//
// The schedules mirror src/kernels/linear/fp8/shapes/n512_k2048.cu (C8), k2048_store.cuh (Tile8)
// and n32768_k2048.cu (KSplit8); test_batching checks every launcher against linear_fp8.
//
// Measured 2026-12-20 (qwengine-batch-check --profile, drafting alone): B=8 W=3 1034 ->
// 996 us, B=4 W=4 634 -> 613 us. The per-block launches already overlapped on the drafter lanes,
// so the gain is launch count, not kernel time. 2- and 4-row-warp SIMT CTAs and 16-token K-split
// tiles (2 stages) were bit-exact too but no faster (1012-1029 us at B=8); one block keeps its
// own launches (the 32-token tile is slower for 8 rows).
#include "kernels/dflash/dflash.h"
#include "kernels/linear/fp8/fp8_launch.cuh"

#include <algorithm>

namespace qwengine::kernels {
namespace {

using detail::Fp8A16KSplitActivationStage;
using detail::Fp8A16KSplitCache;
using detail::Fp8A16KSplitSchedule;
using detail::Fp8CodeCache;
using detail::Fp8Geometry;
using detail::Fp8SimtActivationAccess;
using detail::Fp8SimtBlockOrder;
using detail::Fp8SimtSchedule;
using detail::OutBf16;
using detail::OutF32;

constexpr int kK         = 2048;
constexpr int kBlockRows = kDflashBlockSize;   // 8 rows per draft block
constexpr int kHeadRows  = kDflashDraftSlots;  // 7 draft-head rows per draft block

// [512,2048] conv kernel_projection: n512_k2048.cu's T = 8 SIMT schedule (2 rows per warp, K split
// 4, one 8-token tile). Capacity kDflashMaxBatchEntries tiles; the grid launches nb of them
// (RowsContiguous: token tile = block / row blocks), so every launched token is live.
using ConvGeometry = Fp8Geometry<512, kK>;
using ConvTile     = Fp8SimtSchedule<1, 2, 16, 8, 1, Fp8SimtActivationAccess::TokenPacked,
                                     Fp8CodeCache::Default, 1, Fp8SimtBlockOrder::RowsContiguous, 4, 4>;
static_assert(ConvTile::kTokenTile == kBlockRows);
constexpr int kConvCapacity = kBlockRows * kDflashMaxBatchEntries;

// K-split MMA with a 32-token activation tile: 4 blocks per launch. The static shared memory
// (codes 16 x 512 B + activations 8 warps x 32 tokens x 64 x 2 B = 40 KiB) fits one stage only,
// which changes the copy pipelining, not the arithmetic.
constexpr int kTileTokens = 32;
// [2560,2048] fused qkv_proj: k2048_store.cuh's Tile8 (K split 8, 2 CTAs/SM, streamed codes).
using QkvGeometry = Fp8Geometry<2560, kK>;
using QkvTile     = Fp8A16KSplitSchedule<8, kTileTokens, 2, Fp8A16KSplitCache::Default,
                                         Fp8A16KSplitCache::Streaming,
                                         Fp8A16KSplitActivationStage::ActiveOnly, 1>;
// [N,2048] draft head -> FP32 logits: n32768_k2048.cu's KSplit8 (K split 8, 1 CTA/SM).
using HeadTile = Fp8A16KSplitSchedule<8, kTileTokens, 1>;

// Splits nb blocks into launches of at most `per_launch`, balanced (5 -> 3 + 2).
template <class Fn>
void for_each_group(std::int32_t nb, std::int32_t per_launch, Fn&& fn) {
    const std::int32_t launches = (nb + per_launch - 1) / per_launch;
    const std::int32_t size     = (nb + launches - 1) / launches;
    for (std::int32_t e0 = 0; e0 < nb; e0 += size) fn(e0, std::min(size, nb - e0));
}

template <class Geometry, class Schedule, class Output, class Out>
void launch_ksplit_groups(const __nv_bfloat16* x, const std::uint8_t* codes,
                          const __nv_bfloat16* scales, std::int32_t nb, std::int32_t rows,
                          Out* out, cudaStream_t stream) {
    constexpr int kBlocks = Geometry::kOutputRows / Schedule::kRowsPerCta;
    for_each_group(nb, kTileTokens / rows, [&](std::int32_t e0, std::int32_t count) {
        const std::int64_t row0 = std::int64_t(e0) * rows;
        const Output output{out + row0 * Geometry::kOutputRows, Geometry::kOutputRows};
        CUDA_CHECK(pdl_launch(detail::fp8_a16_ksplit_mma_kernel<Geometry, kTileTokens, Schedule,
                                                                Output, true, false, false>,
                              dim3(kBlocks), dim3(Schedule::kThreads), 0, stream,
                              x + row0 * Geometry::kInputRows, codes, scales, output,
                              int(count * rows)));
    });
}

bool valid(const __nv_bfloat16* x, const std::uint8_t* codes, const __nv_bfloat16* scales,
           std::int32_t nb, const void* out) {
    return x != nullptr && codes != nullptr && scales != nullptr && out != nullptr && nb >= 1 &&
           nb <= kDflashMaxBatchEntries;
}

} // namespace

bool dflash_fp8_conv_proj_batched(const __nv_bfloat16* x, const std::uint8_t* codes,
                                  const __nv_bfloat16* scales, std::int32_t n, std::int32_t k,
                                  std::int32_t nb, __nv_bfloat16* out, cudaStream_t stream) {
    if (n != ConvGeometry::kOutputRows || k != kK || !valid(x, codes, scales, nb, out)) return false;
    constexpr int kRowBlocks = ConvGeometry::kOutputRows / ConvTile::kRowsPerCta;
    const OutBf16 output{out, ConvGeometry::kOutputRows};
    CUDA_CHECK(pdl_launch(detail::fp8_simt_kernel<ConvGeometry, kConvCapacity, ConvTile, OutBf16,
                                                  detail::Fp8GemvIdentityRows, false, false,
                                                  false, false>,
                          dim3(kRowBlocks * nb), dim3(ConvTile::kThreads), 0, stream, x, codes,
                          scales, output, detail::Fp8GemvIdentityRows{}, kConvCapacity));
    return true;
}

bool dflash_fp8_qkv_batched(const __nv_bfloat16* x, const std::uint8_t* codes,
                            const __nv_bfloat16* scales, std::int32_t n, std::int32_t k,
                            std::int32_t nb, __nv_bfloat16* out, cudaStream_t stream) {
    if (n != QkvGeometry::kOutputRows || k != kK || !valid(x, codes, scales, nb, out)) return false;
    launch_ksplit_groups<QkvGeometry, QkvTile, OutBf16>(x, codes, scales, nb, kBlockRows, out,
                                                        stream);
    return true;
}

bool dflash_fp8_draft_head_batched(const __nv_bfloat16* x, const std::uint8_t* codes,
                                   const __nv_bfloat16* scales, std::int32_t n, std::int32_t k,
                                   std::int32_t nb, float* logits, cudaStream_t stream) {
    if (k != kK || !valid(x, codes, scales, nb, logits)) return false;
    switch (n) {
    case 8192:
        launch_ksplit_groups<Fp8Geometry<8192, kK>, HeadTile, OutF32>(x, codes, scales, nb,
                                                                      kHeadRows, logits, stream);
        return true;
    case 16384:
        launch_ksplit_groups<Fp8Geometry<16384, kK>, HeadTile, OutF32>(x, codes, scales, nb,
                                                                       kHeadRows, logits, stream);
        return true;
    case 32768:
        launch_ksplit_groups<Fp8Geometry<32768, kK>, HeadTile, OutF32>(x, codes, scales, nb,
                                                                       kHeadRows, logits, stream);
        return true;
    case 49152:
        launch_ksplit_groups<Fp8Geometry<49152, kK>, HeadTile, OutF32>(x, codes, scales, nb,
                                                                       kHeadRows, logits, stream);
        return true;
    default: return false;
    }
}

} // namespace qwengine::kernels
