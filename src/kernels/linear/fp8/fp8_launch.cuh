// Modified for qwengine from cinference:src/ops/linear/fp8/fp8_launch.cuh @ 383e5db. See NOTICE.
// qwengine: launches are parameterized by the epilogue kind (output policy + SwiGLU row policy) and
// take raw pointers; adds the K-split MMA and tiled A16 MMA launches used by lm_head.

#pragma once

#include "core/device.h"
#include "kernels/common/math.h"
#include "kernels/linear/fp8/fp8_a16_gemm_mma.cuh"
#include "kernels/linear/fp8/fp8_a16_ksplit_mma.cuh"
#include "kernels/linear/fp8/fp8_a8.h"
#include "kernels/linear/fp8/fp8_a8_mma.cuh"
#include "kernels/linear/fp8/fp8_gemv.cuh"
#include "kernels/linear/fp8/fp8_shapes.h"
#include "kernels/linear/fp8/fp8_simt.cuh"
#include "kernels/linear/linear_output.cuh"

#include <algorithm>
#include <stdexcept>

namespace qwengine::kernels::detail {

// Decode-width launches (GEMV, SIMT, K-split) are programmatic dependents of the preceding kernel
// (kernels/common/pdl.cuh): their first weight codes stream in while that kernel finishes.
template <class Geometry, LinearEpilogue Kind, class Schedule, bool Int8 = false, bool H64 = false>
void launch_fp8_gemv(const Fp8Call& call) {
    using Traits                 = EpilogueTraits<Kind>;
    constexpr bool kPair         = Traits::kPair;
    constexpr int kStoredPerWarp = kPair ? Schedule::kRowsPerWarp / 2 : Schedule::kRowsPerWarp;
    using Rows = std::conditional_t<kPair, Fp8SwiGluRows<kStoredPerWarp, Geometry::kOutputRows / 2>,
                                    Fp8GemvIdentityRows>;
    const auto output = Traits::make(*call.epilogue, Geometry::kOutputRows);
    CUDA_CHECK(pdl_launch(
        fp8_gemv_kernel<Geometry, Schedule, typename Traits::Output, Rows, kPair, Int8, H64>,
        dim3(Geometry::kOutputRows / Schedule::kRowsPerCta), dim3(Schedule::kThreads), 0,
        call.stream, call.x, call.codes, call.scales, output, Rows{}));
}

template <class Geometry, LinearEpilogue Kind, int Capacity, class Schedule,
          bool FullColumns = false, bool Int8 = false, bool H64 = false>
void launch_fp8_simt(const Fp8Call& call) {
    using Traits                 = EpilogueTraits<Kind>;
    constexpr bool kPair         = Traits::kPair;
    constexpr int kStoredPerWarp = kPair ? Schedule::kRowsPerWarp / 2 : Schedule::kRowsPerWarp;
    using Rows = std::conditional_t<kPair, Fp8SwiGluRows<kStoredPerWarp, Geometry::kOutputRows / 2>,
                                    Fp8GemvIdentityRows>;
    constexpr int blocks = Geometry::kOutputRows / Schedule::kRowsPerCta *
                           ((Capacity + Schedule::kTokenTile - 1) / Schedule::kTokenTile);
    const auto output = Traits::make(*call.epilogue, Geometry::kOutputRows);
    if constexpr (FullColumns) {
        CUDA_CHECK(pdl_launch(fp8_simt_kernel<Geometry, Capacity, Schedule, typename Traits::Output,
                                              Rows, kPair, false, Int8, H64>,
                              dim3(blocks), dim3(Schedule::kThreads), 0, call.stream, call.x,
                              call.codes, call.scales, output, Rows{}, Capacity));
    } else if (call.tokens == Capacity) {
        CUDA_CHECK(pdl_launch(fp8_simt_kernel<Geometry, Capacity, Schedule, typename Traits::Output,
                                              Rows, kPair, false, Int8, H64>,
                              dim3(blocks), dim3(Schedule::kThreads), 0, call.stream, call.x,
                              call.codes, call.scales, output, Rows{}, Capacity));
    } else {
        CUDA_CHECK(pdl_launch(fp8_simt_kernel<Geometry, Capacity, Schedule, typename Traits::Output,
                                              Rows, kPair, true, Int8, H64>,
                              dim3(blocks), dim3(Schedule::kThreads), 0, call.stream, call.x,
                              call.codes, call.scales, output, Rows{}, int(call.tokens)));
    }
}

// Splits T into launches of at most Chunk tokens; Select(count) picks each launch.
template <int Chunk, Fp8LaunchFn (*Select)(std::int32_t), class Geometry>
void launch_fp8_a16_chunks(const Fp8Call& call) {
    for (std::int32_t offset = 0; offset < call.tokens; offset += Chunk) {
        const std::int32_t count = std::min<std::int32_t>(Chunk, call.tokens - offset);
        const LinearEpilogueParams epilogue =
            offset_epilogue_tokens(*call.epilogue, offset, Geometry::kOutputRows);
        Fp8Call slice  = call;
        slice.x        = call.x + static_cast<std::int64_t>(offset) * Geometry::kInputRows;
        slice.tokens   = count;
        slice.epilogue = &epilogue;
        Select(count)(slice);
    }
}

// K-split BF16 MMA over sixteen-row CTAs (elementwise and SwiGLU pair outputs); T <= TileTokens.
template <class Geometry, LinearEpilogue Kind, int TileTokens, class Schedule, bool Int8 = false>
void launch_fp8_ksplit(const Fp8Call& call) {
    using Traits = EpilogueTraits<Kind>;
    static_assert(output_row_group<typename Traits::Output>() == 1);
    static_assert((Geometry::kInputRows % Schedule::kGroupK) == 0);
    constexpr int kBlocks = Geometry::kOutputRows / Schedule::kRowsPerCta;
    const auto output     = Traits::make(*call.epilogue, Geometry::kOutputRows);
    constexpr auto kernel = fp8_a16_ksplit_mma_kernel<Geometry, TileTokens, Schedule,
                                                      typename Traits::Output, true, Traits::kPair, Int8>;
    if constexpr (Schedule::kClusterK > 1) {
        // Clusters of kClusterK consecutive CTAs (one row tile), programmatic dependent; GPUs
        // without thread-block clusters run the same schedule unclustered.
        if (!current_device_supports_cluster()) {
            return launch_fp8_ksplit<Geometry, Kind, TileTokens, typename Schedule::Unclustered,
                                     Int8>(call);
        }
        cudaLaunchConfig_t cfg{};
        cfg.gridDim  = dim3(kBlocks * Schedule::kClusterK);
        cfg.blockDim = dim3(Schedule::kThreads);
        cfg.stream   = call.stream;
        cudaLaunchAttribute attrs[2];
        attrs[0].id               = cudaLaunchAttributeClusterDimension;
        attrs[0].val.clusterDim.x = Schedule::kClusterK;
        attrs[0].val.clusterDim.y = 1;
        attrs[0].val.clusterDim.z = 1;
        attrs[1].id = cudaLaunchAttributeProgrammaticStreamSerialization;
        attrs[1].val.programmaticStreamSerializationAllowed = 1;
        cfg.attrs    = attrs;
        cfg.numAttrs = current_device_supports_pdl() ? 2 : 1;
        CUDA_CHECK(cudaLaunchKernelEx(&cfg, kernel, call.x, call.codes, call.scales, output,
                                      int(call.tokens)));
    } else {
        CUDA_CHECK(pdl_launch(kernel, dim3(kBlocks), dim3(Schedule::kThreads), 0, call.stream,
                              call.x, call.codes, call.scales, output, int(call.tokens)));
    }
}

// Tiled A16 BF16 MMA for any epilogue (pairs, 4-row groups, elementwise). Pdl: a programmatic
// dependent launch (batched decode/verify steps).
template <class Geometry, LinearEpilogue Kind, class Schedule, bool FullTokens, bool Int8 = false,
          bool Pdl = false>
void launch_fp8_a16_gemm_tiles(const Fp8Call& call) {
    using Traits         = EpilogueTraits<Kind>;
    constexpr bool kPair = Traits::kPair;
    using Rows = std::conditional_t<kPair,
                                    Fp8SwiGluRows<Schedule::kBlockRows / 2, Geometry::kOutputRows / 2>,
                                    Fp8GemvIdentityRows>;
    using Output          = typename Traits::Output;
    constexpr auto kernel =
        fp8_a16_gemm_mma_kernel<Geometry, Schedule, FullTokens, Output, Rows, kPair, Int8, Pdl>;
    constexpr int row_tiles = Geometry::kOutputRows / Schedule::kBlockRows;
    static_assert(Schedule::kRowFast || row_tiles <= 65535);
    if constexpr (Schedule::kSharedBytes > 48 * 1024) {
        static const cudaError_t attribute = cudaFuncSetAttribute(
            kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, Schedule::kSharedBytes);
        CUDA_CHECK(attribute);
    }
    // The fast tile index is grid.x (no practical limit).
    const unsigned token_tiles = static_cast<unsigned>(div_up(call.tokens, Schedule::kBlockTokens));
    const dim3 grid = Schedule::kRowFast ? dim3(row_tiles, token_tiles, 1U)
                                         : dim3(token_tiles, row_tiles, 1U);
    if constexpr (Pdl) {
        CUDA_CHECK(pdl_launch(kernel, grid, dim3(Schedule::kThreads), Schedule::kSharedBytes,
                              call.stream, call.x, call.codes, call.scales,
                              Traits::make(*call.epilogue, Geometry::kOutputRows), call.tokens,
                              Rows{}));
    } else {
        kernel<<<grid, Schedule::kThreads, Schedule::kSharedBytes, call.stream>>>(
            call.x, call.codes, call.scales, Traits::make(*call.epilogue, Geometry::kOutputRows),
            call.tokens, Rows{});
        CUDA_CHECK(cudaGetLastError());
    }
}

template <class Geometry, LinearEpilogue Kind, class Schedule, bool Int8 = false>
void launch_fp8_a16_gemm(const Fp8Call& call) {
    static_assert((Geometry::kOutputRows % Schedule::kBlockRows) == 0);
    static_assert((Geometry::kInputRows % Schedule::kBlockK) == 0);
    if ((call.tokens % Schedule::kBlockTokens) == 0) {
        launch_fp8_a16_gemm_tiles<Geometry, Kind, Schedule, true, Int8>(call);
    } else {
        launch_fp8_a16_gemm_tiles<Geometry, Kind, Schedule, false, Int8>(call);
    }
}

// Schedule with weight codes two K tiles ahead in registers (same shared stages, MMA order and
// results as the depth-1 schedule).
template <class Schedule>
struct Fp8A16WeightPrefetch2;
template <int BM, int BN, int BK, int WM, int WN, int Stages, int MinBlocks, Cache WeightCache,
          Cache ActivationCache, bool RowFast, int WeightPrefetch>
struct Fp8A16WeightPrefetch2<Fp8A16GemmSchedule<BM, BN, BK, WM, WN, Stages, MinBlocks, WeightCache,
                                                ActivationCache, RowFast, WeightPrefetch>> {
    using type = Fp8A16GemmSchedule<BM, BN, BK, WM, WN, Stages, MinBlocks, WeightCache,
                                    ActivationCache, RowFast, 2>;
};

// launch_fp8_a16_gemm as a programmatic dependent launch: the batched decode/verify slots, whose
// neighbours in the step are PDL kernels too (so the GEMM's first weights overlap the previous
// kernel's tail and the next kernel launches behind the GEMM). At 9..64 rows the tiles walk K
// latency-bound, so weight codes are fetched two K tiles ahead (in-model, CUPTI, 16 / 32 rows:
// GR up 8192x256 3.0 -> 2.0-2.2 / 2.9-3.5 -> 2.5 us, shared down 2048x512 12.0-13.2 ->
// 10.5-11.1 / 13.8-14.4 -> 11.6-12.1 us; bit-identical).
template <class Geometry, LinearEpilogue Kind, class Schedule>
void launch_fp8_a16_gemm_pdl(const Fp8Call& call) {
    using Prefetched = typename Fp8A16WeightPrefetch2<Schedule>::type;
    static_assert((Geometry::kOutputRows % Schedule::kBlockRows) == 0);
    static_assert((Geometry::kInputRows % Schedule::kBlockK) == 0);
    if ((call.tokens % Schedule::kBlockTokens) == 0) {
        launch_fp8_a16_gemm_tiles<Geometry, Kind, Prefetched, true, false, true>(call);
    } else {
        launch_fp8_a16_gemm_tiles<Geometry, Kind, Prefetched, false, false, true>(call);
    }
}

// Prefill A16 GEMM schedules (64-row tiles divide every registered N, incl. 320 and the SwiGLU
// half 640): 64-token tiles up to T = 64, 128-token tiles above.
using Fp8A16GemmTile64  = Fp8A16GemmSchedule<64, 64, 64, 64, 16, 2, 2>;
using Fp8A16GemmTile128 = Fp8A16GemmSchedule<64, 128, 64, 64, 16, 2, 2>;
// Narrow-N shapes (N <= 2560) at medium T: 32 x 32 tiles multiply the CTA count (a 64 x 64 grid
// leaves most SMs idle below T = 256); the 128-wide K step halves the per-tile latency chain when
// the grid is smallest (T <= 64).
using Fp8A16GemmTile32     = Fp8A16GemmSchedule<32, 32, 64, 32, 8, 2, 4>;
using Fp8A16GemmTile32K128 = Fp8A16GemmSchedule<32, 32, 128, 32, 8, 2, 4>;

// A16 for any T: Small (GEMV / SIMT / K-split, decode-verify widths) for T <= 16, the tiled A16
// GEMM above.
template <class Geometry, LinearEpilogue Kind, Fp8LaunchFn Small,
          class Medium = Fp8A16GemmTile64, class Large = Fp8A16GemmTile128,
          int MediumMaxTokens = Medium::kBlockTokens, bool Int8 = false>
void launch_fp8_a16_any(const Fp8Call& call) {
    if (call.tokens <= kFp8A16MaxVerifyTokens) return Small(call);
    if (call.tokens <= MediumMaxTokens)
        return launch_fp8_a16_gemm<Geometry, Kind, Medium, Int8>(call);
    launch_fp8_a16_gemm<Geometry, Kind, Large, Int8>(call);
}

// launch_fp8_a16_any for narrow-N shapes: 32 x 32 tiles up to T = 256, 64 x 128 above.
template <class Geometry, LinearEpilogue Kind, Fp8LaunchFn Small, bool Int8 = false>
void launch_fp8_a16_narrow(const Fp8Call& call) {
    if (call.tokens > kFp8A16MaxVerifyTokens && call.tokens <= 64) {
        return launch_fp8_a16_gemm<Geometry, Kind, Fp8A16GemmTile32K128, Int8>(call);
    }
    launch_fp8_a16_any<Geometry, Kind, Small, Fp8A16GemmTile32, Fp8A16GemmTile128, 256, Int8>(call);
}

// Batched decode/verify steps (BatchRunner: rows of several sequences, T = 9..64): one launcher
// per row range, picked per shape from measured timings with weights streamed from DRAM; A16
// (the shape's ordinary a16) at T <= 8 and above 64.
template <Fp8LaunchFn A16, Fp8LaunchFn To16, Fp8LaunchFn To24, Fp8LaunchFn To32, Fp8LaunchFn To64>
void launch_fp8_a16_batched(const Fp8Call& call) {
    const std::int32_t t = call.tokens;
    if (t <= 8 || t > 64) return A16(call);
    if (t <= 16) return To16(call);
    if (t <= 24) return To24(call);
    if (t <= 32) return To32(call);
    To64(call);
}

// Batched-step tiles: 16- and 32-token GEMM tiles with a 128-wide K step (weight-streaming bound
// at these widths, so the smallest token tile that still feeds the MMAs wins), and the K-split
// MMA with 24/32-token activation tiles for the narrow-N shapes.
using Fp8A16GemmTile32x16K128 = Fp8A16GemmSchedule<32, 16, 128, 16, 8, 2, 4>;
using Fp8A16GemmTile64x16K128 = Fp8A16GemmSchedule<64, 16, 128, 32, 8, 2, 4>;
using Fp8A16GemmTile64x32K128 = Fp8A16GemmSchedule<64, 32, 128, 32, 16, 2, 2>;
using Fp8A16GemmTile64x32     = Fp8A16GemmSchedule<64, 32, 64, 32, 16, 2, 2>;
template <int KW, int TileTokens, int Stages, int ClusterK = 1>
using Fp8A16KSplitBatched =
    Fp8A16KSplitSchedule<KW, TileTokens, 1, Fp8A16KSplitCache::Default,
                         Fp8A16KSplitCache::Streaming, Fp8A16KSplitActivationStage::ActiveOnly,
                         Stages, ClusterK, true>;

template <class Geometry, LinearEpilogue Kind, class Schedule, bool FullTokens,
          Fp8MmaMode Mode = Fp8MmaMode::Fp8>
void launch_fp8_a8_mma(const Fp8Call& call) {
    using Traits         = EpilogueTraits<Kind>;
    constexpr bool kPair = Traits::kPair;
    using Rows = std::conditional_t<kPair,
                                    Fp8SwiGluRows<Schedule::kBlockRows / 2, Geometry::kOutputRows / 2>,
                                    Fp8MmaIdentityRows>;
    using Output = typename Traits::Output;
    static_assert((Geometry::kOutputRows % Schedule::kBlockRows) == 0);
    static_assert((Geometry::kInputRows % Schedule::kBlockK) == 0);
    constexpr auto kernel =
        fp8_mma_kernel<Geometry, Schedule, FullTokens, Output, Rows, kPair, Mode>;
    const int row_tiles   = Geometry::kOutputRows / Schedule::kBlockRows;
    const int token_tiles = div_up(call.tokens, Schedule::kBlockTokens);
    if constexpr (Schedule::kSharedBytes > 48 * 1024) {
        static const cudaError_t attribute = cudaFuncSetAttribute(
            kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, Schedule::kSharedBytes);
        CUDA_CHECK(attribute);
    }
    kernel<<<row_tiles * token_tiles, Schedule::kThreads, Schedule::kSharedBytes, call.stream>>>(
        call.a8.codes, call.a8.scales, call.codes, call.scales, call.tokens,
        Traits::make(*call.epilogue, Geometry::kOutputRows), Rows{});
    CUDA_CHECK(cudaGetLastError());
}

// Quantizes the activations, then runs Small for T <= SmallLimit and Large otherwise.
template <class Geometry, LinearEpilogue Kind, class Small, int SmallLimit, class Large,
          Fp8MmaMode Mode = Fp8MmaMode::Fp8>
void launch_fp8_a8(const Fp8Call& call) {
    if constexpr (Mode == Fp8MmaMode::Int8Token) {
        launch_int8_a8_quantize_h64_token(call.x, call.tokens, Geometry::kInputRows, call.a8,
                                          call.stream);
    } else if constexpr (Mode == Fp8MmaMode::Int8Block64) {
        launch_int8_a8_quantize_block64(call.x, call.tokens, Geometry::kInputRows, call.a8,
                                        call.stream);
    } else if constexpr (Mode == Fp8MmaMode::Fp8Block64) {
        launch_fp8_a8_quantize_block64(call.x, call.tokens, Geometry::kInputRows, call.a8,
                                       call.stream);
    } else {
        launch_fp8_a8_quantize(call.x, call.tokens, Geometry::kInputRows, call.a8, call.stream);
    }
    const auto run = [&]<class Schedule>() {
        if ((call.tokens % Schedule::kBlockTokens) == 0) {
            launch_fp8_a8_mma<Geometry, Kind, Schedule, true, Mode>(call);
        } else {
            launch_fp8_a8_mma<Geometry, Kind, Schedule, false, Mode>(call);
        }
    };
    if (call.tokens <= SmallLimit) {
        run.template operator()<Small>();
    } else {
        run.template operator()<Large>();
    }
}

} // namespace qwengine::kernels::detail
