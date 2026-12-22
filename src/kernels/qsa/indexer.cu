// QSA indexer: query/block-key preparation with a raw-key ring, block scoring (bf16 MMA; f16 for
// the opt-in FP8 / NVFP4 block keys) and exact top-512 block selection (radix select, ties -> lower
// id).
#include "kernels/qsa/qsa.h"

#include "core/device.h"
#include "kernels/common/memory.cuh"
#include "kernels/common/pdl.cuh"
#include "kernels/common/mma.cuh"
#include "kernels/common/nvfp4_codec.cuh"
#include "kernels/common/score_id_order.cuh"
#include "kernels/common/warp.cuh"
#include "kernels/qsa/qsa_common.cuh"

#include <cuda_bf16.h>
#include <cuda_fp8.h>

#include <algorithm>
#include <cstdlib>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace qwengine::kernels {
namespace {

// ---------------------------------------------------------------------------------------------
// Prepare
// ---------------------------------------------------------------------------------------------
constexpr int kPrepareWarps        = 8;
constexpr int kSingleCtaMaxTokens  = 16;
constexpr int kIdxRotaryPairs      = 16;                // lanes 0..15: dims 0..31; 16..31: 32..63

// RMSNorm (eps 1e-6, FP32 multiplier) of one 128-wide row held as pairs (lane, lane + 32), BF16
// rounding, then NeoX RoPE of dims [0, 64) (the step-0 pairs) at `position`, BF16 rounding.
__device__ __forceinline__ void idx_norm_rope_row(float2 (&x)[2], const float2* weight,
                                                  std::int32_t position, int mrope_idx,
                                                  const std::int32_t* __restrict__ mrope_pos,
                                                  std::int32_t mrope_ld, std::int32_t rope_delta,
                                                  int lane, __nv_bfloat162 (&out)[2]) {
    float sum = 0.0f;
#pragma unroll
    for (int s = 0; s < 2; ++s) sum = __fadd_rn(sum, __fmaf_rn(x[s].x, x[s].x, __fmul_rn(x[s].y, x[s].y)));
    sum             = warp_sum(sum);
    const float inv = rsqrtf(sum / static_cast<float>(qsa::kIdxDim) + qsa::kEps);
#pragma unroll
    for (int s = 0; s < 2; ++s) {
        const float2 w = weight[lane + 32 * s];
        out[s]         = __floats2bfloat162_rn(x[s].x * inv * w.x, x[s].y * inv * w.y);
    }
    const int frequency = 2 * (lane & (kIdxRotaryPairs - 1));
    float s0, c0, s1, c1;
    qsa_rope_sincos(
        qsa_rope_position(position, mrope_idx, frequency, mrope_pos, mrope_ld, rope_delta),
        frequency, &s0, &c0);
    qsa_rope_sincos(
        qsa_rope_position(position, mrope_idx, frequency + 1, mrope_pos, mrope_ld, rope_delta),
        frequency + 1, &s1, &c1);
    const float2 own     = __bfloat1622float2(out[0]);
    const float2 partner = make_float2(__shfl_xor_sync(kFullWarpMask, own.x, kIdxRotaryPairs),
                                       __shfl_xor_sync(kFullWarpMask, own.y, kIdxRotaryPairs));
    const bool first_half = lane < kIdxRotaryPairs;
    const float2 rx =
        rope_rotate_pair(first_half ? own.x : partner.x, first_half ? partner.x : own.x, c0, s0);
    const float2 ry =
        rope_rotate_pair(first_half ? own.y : partner.y, first_half ? partner.y : own.y, c1, s1);
    out[0] = first_half ? __floats2bfloat162_rn(rx.x, ry.x) : __floats2bfloat162_rn(rx.y, ry.y);
}

// Row `row` of the prepare work list: rows [0, 4T) are query rows (token-major, head-minor), rows
// [4T, 4T + blocks) are the batch's completed blocks starting at block p0 / 4.
__device__ __forceinline__ void prepare_row(int row, const __nv_bfloat16* __restrict__ idx,
                                            std::int32_t p0, std::int32_t tokens,
                                            const std::int32_t* __restrict__ mrope_pos,
                                            std::int32_t mrope_ld, std::int32_t rope_delta,
                                            const float2* __restrict__ q_norm,
                                            const float2* __restrict__ k_norm,
                                            const __nv_bfloat16* __restrict__ ring,
                                            __nv_bfloat16* __restrict__ block_keys,
                                            __nv_bfloat16* __restrict__ q_idx, int lane,
                                            IdxKeys keys) {
    const int query_rows = tokens * qsa::kIdxHeads;
    if (row < query_rows) {
        const int token = row / qsa::kIdxHeads;
        const int head  = row % qsa::kIdxHeads;
        const auto* src = reinterpret_cast<const __nv_bfloat162*>(
            idx + static_cast<std::int64_t>(token) * qsa::kIdxLd + head * qsa::kIdxDim);
        float2 x[2] = {__bfloat1622float2(src[lane]), __bfloat1622float2(src[lane + 32])};
        __nv_bfloat162 out[2];
        idx_norm_rope_row(x, q_norm, p0 + token, token, mrope_pos, mrope_ld, rope_delta, lane, out);
        auto* dst = reinterpret_cast<__nv_bfloat162*>(q_idx + static_cast<std::int64_t>(row) *
                                                                  qsa::kIdxDim);
        dst[lane]      = out[0];
        dst[lane + 32] = out[1];
        return;
    }
    const int block       = p0 / qsa::kBlock + (row - query_rows);
    const int block_end   = (p0 + tokens) / qsa::kBlock;
    if (block >= block_end) return;
    float2 sum[2] = {make_float2(0.0f, 0.0f), make_float2(0.0f, 0.0f)};
#pragma unroll
    for (int j = 0; j < qsa::kBlock; ++j) {
        const int position = block * qsa::kBlock + j;
        const __nv_bfloat16* raw =
            position >= p0 ? idx + static_cast<std::int64_t>(position - p0) * qsa::kIdxLd +
                                 qsa::kIdxHeads * qsa::kIdxDim
                           : ring + (position % qsa::kRing) * qsa::kIdxDim;
        const auto* raw2 = reinterpret_cast<const __nv_bfloat162*>(raw);
#pragma unroll
        for (int s = 0; s < 2; ++s) {
            const float2 v = __bfloat1622float2(raw2[lane + 32 * s]);
            sum[s].x       = __fadd_rn(sum[s].x, v.x);
            sum[s].y       = __fadd_rn(sum[s].y, v.y);
        }
    }
    // mean in FP32, rounded to BF16 (HF: key_groups.float().mean(1).to(bf16)).
    float2 x[2];
#pragma unroll
    for (int s = 0; s < 2; ++s) {
        x[s] = __bfloat1622float2(__floats2bfloat162_rn(sum[s].x * 0.25f, sum[s].y * 0.25f));
    }
    __nv_bfloat162 out[2];
    const int blk_pos       = block * qsa::kBlock;
    const int blk_mrope_idx = (blk_pos >= p0) ? (blk_pos - p0) : tokens;
    idx_norm_rope_row(x, k_norm, blk_pos, blk_mrope_idx, mrope_pos, mrope_ld, rope_delta, lane,
                      out);
    if (keys == IdxKeys::FP4) {
        // NVFP4: lanes 8s..8s+7 hold dims [16s, 16s + 16) in out[0] (s = 0..3) and
        // [64 + 16s, 64 + 16s + 16) in out[1]. Scale = E4M3(amax / 6) (RN), code = E2M1(x / scale)
        // (RN, saturating); an all-zero group (or one whose scale underflows) stores zero codes.
        auto* grp = reinterpret_cast<unsigned char*>(block_keys) +
                    static_cast<std::int64_t>(block / kIdxFp4GroupBlocks) * kIdxFp4GroupBytes;
        const int j = block % kIdxFp4GroupBlocks;
#pragma unroll
        for (int s = 0; s < 2; ++s) {
            const float2 v = __bfloat1622float2(out[s]);
            float amax     = fmaxf(fabsf(v.x), fabsf(v.y));
            amax           = fmaxf(amax, __shfl_xor_sync(kFullWarpMask, amax, 1));
            amax           = fmaxf(amax, __shfl_xor_sync(kFullWarpMask, amax, 2));
            amax           = fmaxf(amax, __shfl_xor_sync(kFullWarpMask, amax, 4));
            const __nv_fp8_storage_t sc =
                __nv_cvt_float_to_fp8(__fdiv_rn(amax, 6.0f), __NV_SATFINITE, __NV_E4M3);
            const float sf = __half2float(__half(__nv_cvt_fp8_to_halfraw(sc, __NV_E4M3)));
            const float x0 = sf > 0.0f ? __fdiv_rn(v.x, sf) : 0.0f;
            const float x1 = sf > 0.0f ? __fdiv_rn(v.y, sf) : 0.0f;
            grp[j * kIdxFp4CodeBytes + 32 * s + lane] = quant_e2m1_pair(x0, x1);
            if ((lane & 7) == 0) {
                grp[kIdxFp4GroupBlocks * kIdxFp4CodeBytes + j * kIdxFp4ScaleBytes +
                    4 * s + lane / 8] = sc;
            }
        }
        return;
    }
    if (keys == IdxKeys::FP8) {
        auto* dst = reinterpret_cast<std::uint16_t*>(block_keys) +
                    static_cast<std::int64_t>(block) * (qsa::kIdxDim / 2);
#pragma unroll
        for (int s = 0; s < 2; ++s) {
            dst[lane + 32 * s] =
                __nv_cvt_float2_to_fp8x2(__bfloat1622float2(out[s]), __NV_SATFINITE, __NV_E4M3);
        }
        return;
    }
    auto* dst = reinterpret_cast<__nv_bfloat162*>(block_keys +
                                                  static_cast<std::int64_t>(block) * qsa::kIdxDim);
    dst[lane]      = out[0];
    dst[lane + 32] = out[1];
}

// Ring update: slot p % 16 <- raw key of p for the batch's last min(T, 16) positions.
// 16 threads copy one 256-byte row.
__device__ __forceinline__ void ring_update(const __nv_bfloat16* __restrict__ idx, std::int32_t p0,
                                            std::int32_t tokens, __nv_bfloat16* __restrict__ ring,
                                            int thread, int threads) {
    const int first = max(0, tokens - qsa::kRing);
    const int units = (tokens - first) * 16;
    for (int u = thread; u < units; u += threads) {
        const int token = first + u / 16;
        const int chunk = u % 16;
        const int4 value = load_vec<int4>(idx + static_cast<std::int64_t>(token) * qsa::kIdxLd +
                                          qsa::kIdxHeads * qsa::kIdxDim + chunk * 8);
        store_vec(ring + ((p0 + token) % qsa::kRing) * qsa::kIdxDim + chunk * 8, value);
    }
}

// SingleCta: one CTA processes every row, then (after a barrier that orders the ring reads before
// the writes) updates the ring. Otherwise every CTA processes kPrepareWarps rows and the ring is
// updated by indexer_ring_update_kernel afterwards. Programmatic dependents (pdl.cuh): they wait
// before touching anything, and read idx through coherent loads.
template <bool SingleCta>
__global__ __launch_bounds__(kPrepareWarps * 32) void indexer_prepare_kernel(
    const __nv_bfloat16* __restrict__ idx, const std::int32_t* __restrict__ positions,
    std::int32_t tokens, const std::int32_t* __restrict__ mrope_pos, std::int32_t mrope_ld,
    const std::int32_t* __restrict__ rope_delta_dev, const float2* __restrict__ q_norm,
    const float2* __restrict__ k_norm, __nv_bfloat16* __restrict__ ring,
    __nv_bfloat16* __restrict__ block_keys, __nv_bfloat16* __restrict__ q_idx, IdxKeys keys) {
    pdl_trigger();
    pdl_wait();
    idx                           = pdl_coherent(idx);
    const int warp                = static_cast<int>(threadIdx.x) >> 5;
    const int lane                = static_cast<int>(threadIdx.x) & 31;
    const std::int32_t p0         = positions[0];
    const std::int32_t rope_delta = rope_delta_dev != nullptr ? *rope_delta_dev : 0;
    const int rows                = tokens * qsa::kIdxHeads + (p0 + tokens) / qsa::kBlock - p0 / qsa::kBlock;
    if constexpr (SingleCta) {
        for (int row = warp; row < rows; row += kPrepareWarps) {
            prepare_row(row, idx, p0, tokens, mrope_pos, mrope_ld, rope_delta, q_norm, k_norm, ring,
                        block_keys, q_idx, lane, keys);
        }
        __syncthreads();
        ring_update(idx, p0, tokens, ring, static_cast<int>(threadIdx.x), kPrepareWarps * 32);
    } else {
        const int row = static_cast<int>(blockIdx.x) * kPrepareWarps + warp;
        if (row < rows) {
            prepare_row(row, idx, p0, tokens, mrope_pos, mrope_ld, rope_delta, q_norm, k_norm, ring,
                        block_keys, q_idx, lane, keys);
        }
    }
}

__global__ __launch_bounds__(256) void indexer_ring_update_kernel(
    const __nv_bfloat16* __restrict__ idx, const std::int32_t* __restrict__ positions,
    std::int32_t tokens, __nv_bfloat16* __restrict__ ring) {
    pdl_trigger();
    pdl_wait();
    ring_update(pdl_coherent(idx), positions[0], tokens, ring, static_cast<int>(threadIdx.x), 256);
}

// ---------------------------------------------------------------------------------------------
// Score: scores[t][b] = sum_h relu(q[t][h] . k[b]) / sqrt(128), FP32 from bf16 m16n8k16 MMA.
// One CTA = 4 or 8 warps = 16 or 32 query tokens (warp w: tokens 4w..4w+3, its 16 MMA rows are the 16
// contiguous q_idx rows token*4 + head) x `tiles_per_cta` tiles of 64 blocks, double buffered.
// ---------------------------------------------------------------------------------------------
constexpr int kScoreWarpsSmall  = 4;
constexpr int kScoreTokensSmall = kScoreWarpsSmall * 4;  // 16 (decode/verify)
constexpr int kScoreWarpsLarge  = 8;
constexpr int kScoreTokensLarge = kScoreWarpsLarge * 4;  // 32 (prefill: 2x block_keys SMEM reuse)
constexpr int kScoreTileBlocks  = 64;
constexpr int kScoreStride      = qsa::kIdxDim + 8;  // halves; 272-byte rows avoid ldmatrix conflicts
constexpr int kQueryChunk       = 256;

// Scores workspace row stride: padded to 4 floats so the select kernel can load float4.
constexpr int score_ld(int max_blocks) { return (max_blocks + 3) & ~3; }

// FP8 block keys (opt-in): block b is 128 E4M3 bytes, the bf16 key rounded to nearest
// (saturating). Keys are RMS-normalized, so no scale is stored; scores are only ranked. They use
// the f16 m16n8k16 MMA (E4M3 -> f16 and bf16 q -> f16 are exact over the keys' and queries' range)
// with the k order permuted so that each lane reads 32 contiguous key bytes: lane (g, c) supplies
// dims 32c + 4ks + {0, 1} (b0 / a0, a1) and 32c + 4ks + {2, 3} (b1 / a2, a3) at k-step ks.
constexpr int kFp8KeyStride  = qsa::kIdxDim + 16;  // bytes; 144-byte rows: conflict-free 16B loads
constexpr int kTileBytesBf16 = kScoreTileBlocks * kScoreStride * 2;
constexpr int kTileBytesFp8  = kScoreTileBlocks * kFp8KeyStride;
// FP4 block keys (opt-in): the shared tile holds the 64 blocks' codes [64][64 bytes] (unpadded:
// lane (g, c) reads 16 bytes at row g, offset 16c, so 8 lanes cover 32 banks) and then their E4M3
// scales [64][8]. Same f16 MMA and permuted k order as FP8: lane (g, c) dequantizes dims
// [32c, 32c + 32) of its key (codes bytes 16c .. 16c + 15, scales 2c and 2c + 1) exactly to f16.
constexpr int kTileBytesFp4  = kScoreTileBlocks * (kIdxFp4CodeBytes + kIdxFp4ScaleBytes);
constexpr int score_tile_bytes(IdxKeys keys) {
    return keys == IdxKeys::FP8 ? kTileBytesFp8 : keys == IdxKeys::FP4 ? kTileBytesFp4 : kTileBytesBf16;
}
static_assert(kScoreTileBlocks % kIdxFp4GroupBlocks == 0, "a score tile is whole FP4 groups");

// The tile's 4 groups are contiguous in global memory (tile_begin is a multiple of 64): group k's
// 64 code chunks land at codes rows 16k.., its 8 scale chunks at scale rows 16k... A chunk is
// loaded when its first block is valid (the rest of its 64-token group is mapped with it).
template <int Threads>
__device__ __forceinline__ void score_load_tile_fp4(unsigned char* tile,
                                                    const unsigned char* __restrict__ keys,
                                                    int tile_begin, int valid_blocks, int thread) {
    constexpr int kGroupChunks = kIdxFp4GroupBytes / 16;                                  // 72
    constexpr int kCodeChunks  = kIdxFp4GroupBlocks * kIdxFp4CodeBytes / 16;               // 64
    constexpr int kChunks      = kScoreTileBlocks / kIdxFp4GroupBlocks * kGroupChunks;    // 288
    const unsigned char* base =
        keys + static_cast<std::int64_t>(tile_begin / kIdxFp4GroupBlocks) * kIdxFp4GroupBytes;
#pragma unroll
    for (int i = 0; i < (kChunks + Threads - 1) / Threads; ++i) {
        const int chunk = thread + i * Threads;
        if (kChunks % Threads == 0 || chunk < kChunks) {
            const int grp = chunk / kGroupChunks;
            const int r   = chunk % kGroupChunks;
            const bool code = r < kCodeChunks;
            const int first = grp * kIdxFp4GroupBlocks +
                              (code ? r * 16 / kIdxFp4CodeBytes : (r - kCodeChunks) * 16 / kIdxFp4ScaleBytes);
            const int dst = code ? grp * kIdxFp4GroupBlocks * kIdxFp4CodeBytes + r * 16
                                 : kScoreTileBlocks * kIdxFp4CodeBytes +
                                       grp * kIdxFp4GroupBlocks * kIdxFp4ScaleBytes + (r - kCodeChunks) * 16;
            const bool ok = tile_begin + first < valid_blocks;
            cp_async_zfill<16, Cache::cg>(tile + dst, ok ? base + chunk * 16 : keys, ok ? 16 : 0);
        }
    }
}

// B fragments of the FP4 path for tile row `key`: E2M1 -> f16 times the E4M3 scale (exact in f16).
__device__ __forceinline__ void score_load_b_fp4(const unsigned char* tile, int key, int c,
                                                 unsigned (&b)[8][2]) {
    const uint4 w = *reinterpret_cast<const uint4*>(tile + key * kIdxFp4CodeBytes + 16 * c);
    const std::uint16_t sc = *reinterpret_cast<const std::uint16_t*>(
        tile + kScoreTileBlocks * kIdxFp4CodeBytes + key * kIdxFp4ScaleBytes + 2 * c);
    const __half2 s2  = half2_from_e4m3x2(sc);
    const __half2 slo = __low2half2(s2);
    const __half2 shi = __high2half2(s2);
    const unsigned words[4] = {w.x, w.y, w.z, w.w};
#pragma unroll
    for (int ks = 0; ks < 8; ++ks) {
        const unsigned word = words[ks / 2] >> (16 * (ks & 1));
        const __half2 h0 = __hmul2(half2_from_e2m1x2(static_cast<std::uint8_t>(word & 0xffu)), ks < 4 ? slo : shi);
        const __half2 h1 = __hmul2(half2_from_e2m1x2(static_cast<std::uint8_t>((word >> 8) & 0xffu)), ks < 4 ? slo : shi);
        b[ks][0] = *reinterpret_cast<const unsigned*>(&h0);
        b[ks][1] = *reinterpret_cast<const unsigned*>(&h1);
    }
}

template <int Threads>
__device__ __forceinline__ void score_load_tile_fp8(unsigned char* tile,
                                                    const unsigned char* __restrict__ keys,
                                                    int tile_begin, int valid_blocks, int thread) {
    constexpr int kChunks = kScoreTileBlocks * qsa::kIdxDim / 16;  // 512 16-byte chunks
#pragma unroll
    for (int i = 0; i < kChunks / Threads; ++i) {
        const int chunk = thread + i * Threads;
        const int row   = chunk / (qsa::kIdxDim / 16);
        const int col   = (chunk % (qsa::kIdxDim / 16)) * 16;
        const int block = tile_begin + row;
        const bool ok   = block < valid_blocks;
        const unsigned char* src =
            keys + static_cast<std::int64_t>(ok ? block : 0) * qsa::kIdxDim + col;
        cp_async_zfill<16, Cache::cg>(tile + row * kFp8KeyStride + col, src, ok ? 16 : 0);
    }
}

__device__ __forceinline__ unsigned f16x2_from_bf16x2(unsigned v) {
    const float2 f  = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v));
    const __half2 h = __float22half2_rn(f);
    return *reinterpret_cast<const unsigned*>(&h);
}

// A fragments of the FP8 path for q rows g (q0) and g + 8 (q1), f16, permuted k order.
__device__ __forceinline__ void score_load_a_fp8(const __nv_bfloat16* q0, const __nv_bfloat16* q1,
                                                 bool ok0, bool ok1, int c, unsigned (&a)[8][4]) {
    const auto* p0 = reinterpret_cast<const unsigned*>(q0) + 16 * c;
    const auto* p1 = reinterpret_cast<const unsigned*>(q1) + 16 * c;
#pragma unroll
    for (int ks = 0; ks < 8; ++ks) {
        a[ks][0] = ok0 ? f16x2_from_bf16x2(p0[2 * ks]) : 0u;
        a[ks][1] = ok1 ? f16x2_from_bf16x2(p1[2 * ks]) : 0u;
        a[ks][2] = ok0 ? f16x2_from_bf16x2(p0[2 * ks + 1]) : 0u;
        a[ks][3] = ok1 ? f16x2_from_bf16x2(p1[2 * ks + 1]) : 0u;
    }
}

// B fragments of the FP8 path for one key (lane g's key row in the shared tile).
__device__ __forceinline__ void score_load_b_fp8(const unsigned char* key_row, int c,
                                                 unsigned (&b)[8][2]) {
    const uint4 lo = *reinterpret_cast<const uint4*>(key_row + 32 * c);
    const uint4 hi = *reinterpret_cast<const uint4*>(key_row + 32 * c + 16);
    const unsigned w[8] = {lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w};
#pragma unroll
    for (int ks = 0; ks < 8; ++ks) {
        b[ks][0] = f16x2_from_e4m3x2(static_cast<std::uint16_t>(w[ks] & 0xffffu));
        b[ks][1] = f16x2_from_e4m3x2(static_cast<std::uint16_t>(w[ks] >> 16));
    }
}

template <int ScoreWarps>
__device__ __forceinline__ void score_load_tile(__nv_bfloat16* tile,
                                                const __nv_bfloat16* __restrict__ block_keys,
                                                int tile_begin, int valid_blocks, int thread) {
    constexpr int kChunks = kScoreTileBlocks * qsa::kIdxDim / 8;  // 16-byte chunks
#pragma unroll
    for (int i = 0; i < kChunks / (ScoreWarps * 32); ++i) {
        const int chunk = thread + i * ScoreWarps * 32;
        const int row   = chunk / (qsa::kIdxDim / 8);
        const int col   = (chunk % (qsa::kIdxDim / 8)) * 8;
        const int block = tile_begin + row;
        const bool ok   = block < valid_blocks;
        const __nv_bfloat16* src =
            block_keys + static_cast<std::int64_t>(ok ? block : 0) * qsa::kIdxDim + col;
        cp_async_zfill<16, Cache::cg>(tile + row * kScoreStride + col, src, ok ? 16 : 0);
    }
}

template <int ScoreWarps, IdxKeys Keys>
__global__ __launch_bounds__(ScoreWarps * 32) void indexer_score_kernel(
    const __nv_bfloat16* __restrict__ q_idx, const __nv_bfloat16* __restrict__ block_keys,
    const std::int32_t* __restrict__ positions, std::int32_t tokens, std::int32_t max_blocks,
    std::int32_t tiles_per_cta, float* __restrict__ scores, std::int32_t ld) {
    constexpr int kScoreTokens = ScoreWarps * 4;
    __shared__ alignas(16) unsigned char tile_bytes[2][score_tile_bytes(Keys)];
    pdl_trigger();
    pdl_wait();
    q_idx                = pdl_coherent(q_idx);
    block_keys           = pdl_coherent(block_keys);
    const int thread     = static_cast<int>(threadIdx.x);
    const int warp       = thread >> 5;
    const int lane       = thread & 31;
    const int token_base = static_cast<int>(blockIdx.y) * kScoreTokens;

    // Highest block count among this CTA's queries; all-dense CTAs have nothing to score.
    const int last_token = min(tokens, token_base + kScoreTokens) - 1;
    const int nb_max     = min(max_blocks, (positions[last_token] + 1) / qsa::kBlock);
    if (nb_max <= qsa::kTopBlocks) return;
    const int tile_first = static_cast<int>(blockIdx.x) * tiles_per_cta;
    const int tile_last  = min(tile_first + tiles_per_cta, (nb_max + kScoreTileBlocks - 1) /
                                                                kScoreTileBlocks);
    if (tile_first >= tile_last) return;

    // A fragments (16 rows x 128) straight from global: rows token*4 + head are contiguous.
    const int warp_token = token_base + warp * 4;
    const bool warp_active = warp_token < tokens;
    const int g = lane >> 2;
    const int c = lane & 3;
    unsigned a[8][4];
    {
        const int row0   = warp_token * qsa::kIdxHeads + g;
        const int row1   = row0 + 8;
        const bool ok0   = row0 < tokens * qsa::kIdxHeads;
        const bool ok1   = row1 < tokens * qsa::kIdxHeads;
        if constexpr (Keys != IdxKeys::BF16) {
            score_load_a_fp8(q_idx + static_cast<std::int64_t>(row0) * qsa::kIdxDim,
                             q_idx + static_cast<std::int64_t>(row1) * qsa::kIdxDim, ok0, ok1, c, a);
        } else {
            const auto* q0 = reinterpret_cast<const unsigned*>(q_idx + static_cast<std::int64_t>(row0) * qsa::kIdxDim);
            const auto* q1 = reinterpret_cast<const unsigned*>(q_idx + static_cast<std::int64_t>(row1) * qsa::kIdxDim);
#pragma unroll
            for (int ks = 0; ks < 8; ++ks) {
                const int col = ks * 8 + c;  // in bf16 pairs
                a[ks][0] = ok0 ? q0[col] : 0u;
                a[ks][1] = ok1 ? q1[col] : 0u;
                a[ks][2] = ok0 ? q0[col + 4] : 0u;
                a[ks][3] = ok1 ? q1[col + 4] : 0u;
            }
        }
    }

    const auto load_tile = [&](int stage, int tile) {
        if constexpr (Keys == IdxKeys::FP8) {
            score_load_tile_fp8<ScoreWarps * 32>(tile_bytes[stage],
                                                 reinterpret_cast<const unsigned char*>(block_keys),
                                                 tile * kScoreTileBlocks, nb_max, thread);
        } else if constexpr (Keys == IdxKeys::FP4) {
            score_load_tile_fp4<ScoreWarps * 32>(tile_bytes[stage],
                                                 reinterpret_cast<const unsigned char*>(block_keys),
                                                 tile * kScoreTileBlocks, nb_max, thread);
        } else {
            score_load_tile<ScoreWarps>(reinterpret_cast<__nv_bfloat16*>(tile_bytes[stage]),
                                        block_keys, tile * kScoreTileBlocks, nb_max, thread);
        }
    };
    load_tile(0, tile_first);
    cp_commit();
    for (int tile = tile_first; tile < tile_last; ++tile) {
        const int stage = (tile - tile_first) & 1;
        if (tile + 1 < tile_last) load_tile(stage ^ 1, tile + 1);
        cp_commit();
        cp_wait<1>();
        __syncthreads();
        if (warp_active) {
#pragma unroll
            for (int np = 0; np < kScoreTileBlocks / 16; ++np) {  // pairs of n-tiles
                float acc[2][4] = {};
                if constexpr (Keys != IdxKeys::BF16) {
#pragma unroll
                    for (int h = 0; h < 2; ++h) {
                        unsigned bk[8][2];
                        const int key = np * 16 + h * 8 + g;
                        if constexpr (Keys == IdxKeys::FP4) {
                            score_load_b_fp4(tile_bytes[stage], key, c, bk);
                        } else {
                            score_load_b_fp8(tile_bytes[stage] + key * kFp8KeyStride, c, bk);
                        }
#pragma unroll
                        for (int ks = 0; ks < 8; ++ks) {
                            mma_f16(acc[h][0], acc[h][1], acc[h][2], acc[h][3], a[ks][0], a[ks][1],
                                    a[ks][2], a[ks][3], bk[ks][0], bk[ks][1]);
                        }
                    }
                } else {
                    const __nv_bfloat16* t = reinterpret_cast<const __nv_bfloat16*>(tile_bytes[stage]);
#pragma unroll
                    for (int ks = 0; ks < 8; ++ks) {
                        const int key = np * 16 + (lane & 7) + ((lane >> 4) << 3);
                        const int col = ks * 16 + ((lane >> 3) & 1) * 8;
                        unsigned b0, b1, b2, b3;
                        ldmatrix_x4(b0, b1, b2, b3, smem_addr(t + key * kScoreStride + col));
                        mma_bf16(acc[0][0], acc[0][1], acc[0][2], acc[0][3], a[ks][0], a[ks][1],
                                 a[ks][2], a[ks][3], b0, b1);
                        mma_bf16(acc[1][0], acc[1][1], acc[1][2], acc[1][3], a[ks][0], a[ks][1],
                                 a[ks][2], a[ks][3], b2, b3);
                    }
                }
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    float v[4];
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        v[i] = fmaxf(acc[h][i], 0.0f);
                        v[i] += __shfl_xor_sync(kFullWarpMask, v[i], 4);
                        v[i] += __shfl_xor_sync(kFullWarpMask, v[i], 8);
                    }
                    if ((lane & 12) == 0) {
                        const int block = tile * kScoreTileBlocks + np * 16 + h * 8 + 2 * c;
                        const int t0    = warp_token + (lane >> 4);
                        const int t1    = t0 + 2;
                        if (block < nb_max) {  // nb_max is even-safe: guard each column
                            const bool two = block + 1 < nb_max;
                            // Scores are non-negative and consumed only by top-k ordering, so the
                            // constant positive 1/sqrt(128) factor preserves rank and is omitted.
                            // `block` is even and `ld` is 4-aligned, so `dst` is 8-byte aligned.
                            if (t0 < tokens) {
                                float* dst = scores + static_cast<std::int64_t>(t0) * ld + block;
                                if (two) *reinterpret_cast<float2*>(dst) = make_float2(v[0], v[1]);
                                else dst[0] = v[0];
                            }
                            if (t1 < tokens) {
                                float* dst = scores + static_cast<std::int64_t>(t1) * ld + block;
                                if (two) *reinterpret_cast<float2*>(dst) = make_float2(v[2], v[3]);
                                else dst[0] = v[2];
                            }
                        }
                    }
                }
            }
        }
        __syncthreads();
    }
}

// ---------------------------------------------------------------------------------------------
// Fast decode score (T <= 8): 8 warps/CTA split the 64 blocks of each tile (8 blocks per warp),
// keeping 100% of warps active for T = 1..8 (vs 50-75% idle in the 16-token prefill kernel).
// Bit-exact to indexer_score_kernel (same MMA, ReLU, head sum, and sqrt(128) division).
// ---------------------------------------------------------------------------------------------
constexpr int kDecodeScoreWarps = 8;

__device__ __forceinline__ void score_load_tile_8w(__nv_bfloat16* tile,
                                                   const __nv_bfloat16* __restrict__ block_keys,
                                                   int tile_begin, int valid_blocks, int thread) {
    constexpr int kChunks = kScoreTileBlocks * qsa::kIdxDim / 8;  // 1024 16-byte chunks
#pragma unroll
    for (int i = 0; i < kChunks / (kDecodeScoreWarps * 32); ++i) {
        const int chunk = thread + i * (kDecodeScoreWarps * 32);
        const int row   = chunk / (qsa::kIdxDim / 8);
        const int col   = (chunk % (qsa::kIdxDim / 8)) * 8;
        const int block = tile_begin + row;
        const bool ok   = block < valid_blocks;
        const __nv_bfloat16* src =
            block_keys + static_cast<std::int64_t>(ok ? block : 0) * qsa::kIdxDim + col;
        cp_async_zfill<16, Cache::cg>(tile + row * kScoreStride + col, src, ok ? 16 : 0);
    }
}

template <int kM16Tiles, IdxKeys Keys>
__global__ __launch_bounds__(kDecodeScoreWarps * 32) void indexer_score_decode_kernel(
    const __nv_bfloat16* __restrict__ q_idx, const __nv_bfloat16* __restrict__ block_keys,
    const std::int32_t* __restrict__ positions, std::int32_t tokens, std::int32_t max_blocks,
    std::int32_t tiles_per_cta, float* __restrict__ scores, std::int32_t ld) {
    __shared__ alignas(16) unsigned char tile_bytes[2][score_tile_bytes(Keys)];
    pdl_trigger();
    pdl_wait();
    q_idx            = pdl_coherent(q_idx);
    block_keys       = pdl_coherent(block_keys);
    const int thread = static_cast<int>(threadIdx.x);
    const int warp   = thread >> 5;
    const int lane   = thread & 31;

    const int nb_max = min(max_blocks, (positions[tokens - 1] + 1) / qsa::kBlock);
    if (nb_max <= qsa::kTopBlocks) return;
    const int tile_first = static_cast<int>(blockIdx.x) * tiles_per_cta;
    const int tile_last =
        min(tile_first + tiles_per_cta, (nb_max + kScoreTileBlocks - 1) / kScoreTileBlocks);
    if (tile_first >= tile_last) return;

    const int g = lane >> 2;
    const int c = lane & 3;
    unsigned a[kM16Tiles][8][4];
#pragma unroll
    for (int m = 0; m < kM16Tiles; ++m) {
        const int row0 = m * 16 + g;
        const int row1 = row0 + 8;
        const bool ok0 = row0 < tokens * qsa::kIdxHeads;
        const bool ok1 = row1 < tokens * qsa::kIdxHeads;
        const __nv_bfloat16* q0 = q_idx + static_cast<std::int64_t>(ok0 ? row0 : 0) * qsa::kIdxDim;
        const __nv_bfloat16* q1 = q_idx + static_cast<std::int64_t>(ok1 ? row1 : 0) * qsa::kIdxDim;
        if constexpr (Keys != IdxKeys::BF16) {
            score_load_a_fp8(q0, q1, ok0, ok1, c, a[m]);
        } else {
            const auto* q0w = reinterpret_cast<const unsigned*>(q0);
            const auto* q1w = reinterpret_cast<const unsigned*>(q1);
#pragma unroll
            for (int ks = 0; ks < 8; ++ks) {
                const int col = ks * 8 + c;
                a[m][ks][0]   = ok0 ? q0w[col] : 0u;
                a[m][ks][1]   = ok1 ? q1w[col] : 0u;
                a[m][ks][2]   = ok0 ? q0w[col + 4] : 0u;
                a[m][ks][3]   = ok1 ? q1w[col + 4] : 0u;
            }
        }
    }

    const auto load_tile = [&](int stage, int tile) {
        if constexpr (Keys == IdxKeys::FP8) {
            score_load_tile_fp8<kDecodeScoreWarps * 32>(
                tile_bytes[stage], reinterpret_cast<const unsigned char*>(block_keys),
                tile * kScoreTileBlocks, nb_max, thread);
        } else if constexpr (Keys == IdxKeys::FP4) {
            score_load_tile_fp4<kDecodeScoreWarps * 32>(
                tile_bytes[stage], reinterpret_cast<const unsigned char*>(block_keys),
                tile * kScoreTileBlocks, nb_max, thread);
        } else {
            score_load_tile_8w(reinterpret_cast<__nv_bfloat16*>(tile_bytes[stage]), block_keys,
                               tile * kScoreTileBlocks, nb_max, thread);
        }
    };
    load_tile(0, tile_first);
    cp_commit();
    for (int tile = tile_first; tile < tile_last; ++tile) {
        const int stage = (tile - tile_first) & 1;
        if (tile + 1 < tile_last) load_tile(stage ^ 1, tile + 1);
        cp_commit();
        cp_wait<1>();
        __syncthreads();
        float acc[kM16Tiles][4] = {};
        if constexpr (Keys != IdxKeys::BF16) {
            unsigned bk[8][2];
            if constexpr (Keys == IdxKeys::FP4) {
                score_load_b_fp4(tile_bytes[stage], warp * 8 + g, c, bk);
            } else {
                score_load_b_fp8(tile_bytes[stage] + (warp * 8 + g) * kFp8KeyStride, c, bk);
            }
#pragma unroll
            for (int ks = 0; ks < 8; ++ks) {
#pragma unroll
                for (int m = 0; m < kM16Tiles; ++m) {
                    mma_f16(acc[m][0], acc[m][1], acc[m][2], acc[m][3], a[m][ks][0], a[m][ks][1],
                            a[m][ks][2], a[m][ks][3], bk[ks][0], bk[ks][1]);
                }
            }
        } else {
            const __nv_bfloat16* t = reinterpret_cast<const __nv_bfloat16*>(tile_bytes[stage]);
            const int key_row = warp * 8 + (lane & 7);
            const int b_col0  = (lane >> 3) * 8;
#pragma unroll
            for (int ks = 0; ks < 8; ks += 2) {
                unsigned b0, b1, b2, b3;
                ldmatrix_x4(b0, b1, b2, b3,
                            smem_addr(t + key_row * kScoreStride + ks * 16 + b_col0));
#pragma unroll
                for (int m = 0; m < kM16Tiles; ++m) {
                    mma_bf16(acc[m][0], acc[m][1], acc[m][2], acc[m][3], a[m][ks][0], a[m][ks][1],
                             a[m][ks][2], a[m][ks][3], b0, b1);
                    mma_bf16(acc[m][0], acc[m][1], acc[m][2], acc[m][3], a[m][ks + 1][0],
                             a[m][ks + 1][1], a[m][ks + 1][2], a[m][ks + 1][3], b2, b3);
                }
            }
        }
        const int block = tile * kScoreTileBlocks + warp * 8 + 2 * c;
        const bool in_b = block < nb_max;
        const bool two  = block + 1 < nb_max;
#pragma unroll
        for (int m = 0; m < kM16Tiles; ++m) {
            float v[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                v[i] = fmaxf(acc[m][i], 0.0f);
                v[i] += __shfl_xor_sync(kFullWarpMask, v[i], 4);
                v[i] += __shfl_xor_sync(kFullWarpMask, v[i], 8);
            }
            if ((lane & 12) == 0 && in_b) {
                const int t0 = m * 4 + (lane >> 4);
                const int t1 = t0 + 2;
                if (t0 < tokens) {
                    float* dst = scores + static_cast<std::int64_t>(t0) * ld + block;
                    if (two) store_vec(dst, make_float2(v[0], v[1])); else dst[0] = v[0];
                }
                if (t1 < tokens) {
                    float* dst = scores + static_cast<std::int64_t>(t1) * ld + block;
                    if (two) store_vec(dst, make_float2(v[2], v[3])); else dst[0] = v[2];
                }
            }
        }
        __syncthreads();
    }
}

// ---------------------------------------------------------------------------------------------
// Select: one CTA per query; exact top-512 of the (score, -block id) keys, emitted ascending.
// A single CTA walking ~25K scores several times is instruction bound, so the common path touches
// every score once: 512 evenly spaced samples give a conservative threshold t (the r-th largest
// sample, r sized so ~2x512 scores are expected at or above it), one pass compacts the scores >= t
// into one shared candidate list (each warp reserves its slots with one shared atomic per step, so
// candidates land in arbitrary order and nothing below depends on it), and the exact radix select,
// tie-break and ascending emission run on those candidates. Whenever at least 512 scores are >= t
// the top 512 are all candidates, so the result is exact. Emission walks the block ids in windows
// of 65536 (one shared bitmap each). If fewer than 512 or more than 4096 scores are >= t, the CTA
// falls back to a radix select over all scores with an order-preserving emission.
// ---------------------------------------------------------------------------------------------
constexpr int kSelectThreads = 512;
constexpr int kSelectWarps   = kSelectThreads / 32;
constexpr int kCandidates    = 4096;
constexpr int kSelectBatch   = 4;  // independent float4 loads/thread; keeps <=64 regs for 2 CTAs/SM

constexpr int kBitmapWords      = 2048;  // ascending emission: one window = 65536 block ids
constexpr int kCandPerThread   = kCandidates / kSelectThreads;

struct SelectShared {
    int histogram[256];
    int digit[3];
    int cand_count;
    union {
        std::uint32_t cand_key[kCandidates];  // [0, cand_count)
        unsigned bitmap[kBitmapWords];        // aliased after cand_key is dead (post-take[])
    };
    union {
        int cand_id[kCandidates];             // [0, cand_count)
        std::uint32_t sample[kSelectThreads]; // aliased before compaction writes cand_id
    };
    union {
        int warp_count[kSelectWarps + 1];
        struct {
            int warp_gt[kSelectWarps];
            int warp_eq[kSelectWarps];
        };
    };
};

// Result of an MSB-first radix select for the `want`-th largest of n keys: keys whose masked value
// exceeds `prefix` are above it; `want` of the `bucket` keys whose masked value equals `prefix`
// complete the top set (want == bucket when the bucket is taken whole and the select stopped early).
struct RadixResult {
    std::uint32_t prefix;
    std::uint32_t mask;
    int want;
    int bucket;
};

// `visit(fn)` must call fn(key, valid) for every key assigned to the calling thread, the same
// number of times on every lane of a warp (the histogram update uses warp collectives).
template <class Visit>
__device__ RadixResult radix_select(int want, Visit visit, SelectShared& sh) {
    const int thread = static_cast<int>(threadIdx.x);
    const int lane   = thread & 31;
    RadixResult r{0u, 0u, want, 0};
    for (int i = thread; i < 256; i += kSelectThreads) sh.histogram[i] = 0;
    __syncthreads();
    for (int shift = 24; shift >= 0; shift -= 8) {
        visit([&](std::uint32_t key, bool valid) {
            const bool match      = valid && (key & r.mask) == r.prefix;
            const unsigned active = __ballot_sync(kFullWarpMask, match);
            if (match) {
                const int digit      = static_cast<int>((key >> shift) & 255u);
                const unsigned peers = __match_any_sync(active, digit);
                if ((__ffs(peers) - 1) == lane) atomicAdd(&sh.histogram[digit], __popc(peers));
            }
        });
        __syncthreads();
        // Warp 0 finds the digit holding the want-th largest key (lane l owns digits 255-8l ..
        // 248-8l, so its exclusive prefix counts the keys in larger digits) and clears the
        // histogram for the next pass.
        if (thread < 32) {
            int h[8];
            int local = 0;
#pragma unroll
            for (int b = 0; b < 8; ++b) {
                h[b] = sh.histogram[255 - (lane * 8 + b)];
                local += h[b];
            }
            int inclusive = local;
#pragma unroll
            for (int offset = 1; offset < 32; offset <<= 1) {
                const int v = __shfl_up_sync(kFullWarpMask, inclusive, offset);
                if (lane >= offset) inclusive += v;
            }
            int greater = inclusive - local;
#pragma unroll
            for (int b = 0; b < 8; ++b) {
                if (greater < r.want && greater + h[b] >= r.want) {
                    sh.digit[0] = 255 - (lane * 8 + b);
                    sh.digit[1] = greater;
                    sh.digit[2] = h[b];
                }
                greater += h[b];
            }
#pragma unroll
            for (int b = 0; b < 8; ++b) sh.histogram[255 - (lane * 8 + b)] = 0;
        }
        __syncthreads();
        const int digit = sh.digit[0];
        r.want -= sh.digit[1];
        r.bucket = sh.digit[2];
        r.prefix |= static_cast<std::uint32_t>(digit) << shift;
        r.mask |= 255u << shift;
        if (r.bucket == r.want) break;  // the whole bucket is taken
    }
    return r;
}

__global__ __launch_bounds__(kSelectThreads, 2) void indexer_select_kernel(
    const float* __restrict__ scores, std::int32_t max_blocks, std::int32_t ld,
    const std::int32_t* __restrict__ positions, std::int32_t* __restrict__ selected,
    std::int32_t* __restrict__ counts) {
    static_assert(kSelectThreads * 4 == kBitmapWords, "four bitmap words per thread");
    static_assert(kCandPerThread * kSelectThreads == kCandidates, "whole candidates per thread");
    __shared__ SelectShared sh;
    pdl_trigger();
    pdl_wait();
    scores           = pdl_coherent(scores);
    const int thread = static_cast<int>(threadIdx.x);
    const int lane   = thread & 31;
    const int warp   = thread >> 5;
    const int token  = static_cast<int>(blockIdx.x);
    const int nb     = min(max_blocks, (positions[token] + 1) / qsa::kBlock);
    std::int32_t* out = selected + static_cast<std::int64_t>(token) * qsa::kTopBlocks;
    if (nb <= qsa::kTopBlocks) {
        for (int i = thread; i < nb; i += kSelectThreads) out[i] = i;
        if (thread == 0) counts[token] = nb;
        return;
    }
    if (thread == 0) counts[token] = qsa::kTopBlocks;
    const float* row  = scores + static_cast<std::int64_t>(token) * ld;  // 16-byte aligned rows
    auto global_key   = [&](int i) -> std::uint32_t { return ordered_score_bits(row[i]); };
    const unsigned lower_lanes = (1u << lane) - 1u;

    // ---- Fast direct path when all scores fit in shared memory (nb <= kCandidates):
    // Fuse 12-bit MSB pass (4096 bins aliased in unused cand_id[]) directly into the float4 load,
    // then finish with at most two 10-bit passes (12 + 10 + 10 = 32 bits exact) and 16-warp
    // parallel descending scans.
    const int vectors = (nb + 3) / 4;
    if (nb <= kCandidates) {
        int* hist = sh.cand_id;
#pragma unroll
        for (int i = thread; i < 4096; i += kSelectThreads) hist[i] = 0;
        __syncthreads();
        for (int vbase = 0; vbase < vectors; vbase += kSelectThreads) {
            const int vi   = vbase + thread;
            const float4 v = vi < vectors ? load_vec<float4>(row + 4 * vi)
                                          : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            const int i0   = 4 * vi;
            const std::uint32_t ks[4] = {
                i0 < nb ? ordered_score_bits(v.x) : 0u,
                i0 + 1 < nb ? ordered_score_bits(v.y) : 0u,
                i0 + 2 < nb ? ordered_score_bits(v.z) : 0u,
                i0 + 3 < nb ? ordered_score_bits(v.w) : 0u,
            };
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const bool ok = (i0 + e) < nb;
                if (ok) sh.cand_key[i0 + e] = ks[e];
                const unsigned active = __ballot_sync(kFullWarpMask, ok);
                if (ok) {
                    const int bin        = static_cast<int>(ks[e] >> 20);
                    const unsigned peers = __match_any_sync(active, bin);
                    if ((__ffs(peers) - 1) == lane) atomicAdd(&hist[bin], __popc(peers));
                }
            }
        }
        __syncthreads();

        // 16-warp descending prefix scan over 4096 bins (8 bins/thread).
        RadixResult r{0u, 0u, qsa::kTopBlocks, 0};
        {
            int h[8];
            int local = 0;
#pragma unroll
            for (int b = 0; b < 8; ++b) {
                const int bin = 4095 - (thread * 8 + b);
                h[b]          = hist[bin];
                local += h[b];
            }
            int inclusive = local;
#pragma unroll
            for (int offset = 1; offset < 32; offset <<= 1) {
                const int prev = __shfl_up_sync(kFullWarpMask, inclusive, offset);
                if (lane >= offset) inclusive += prev;
            }
            if (lane == 31) sh.warp_count[warp] = inclusive;
            __syncthreads();
            int greater = inclusive - local;
#pragma unroll
            for (int w = 0; w < kSelectWarps; ++w) {
                if (w < warp) greater += sh.warp_count[w];
            }
#pragma unroll
            for (int b = 0; b < 8; ++b) {
                if (greater < r.want && greater + h[b] >= r.want) {
                    sh.digit[0] = 4095 - (thread * 8 + b);
                    sh.digit[1] = greater;
                    sh.digit[2] = h[b];
                }
                greater += h[b];
            }
            // Clear lower 1024 bins for the upcoming 10-bit pass(es).
            hist[thread]                  = 0;
            hist[thread + kSelectThreads] = 0;
            __syncthreads();
            r.want -= sh.digit[1];
            r.bucket = sh.digit[2];
            r.prefix = static_cast<std::uint32_t>(sh.digit[0]) << 20;
            r.mask   = 0xfff00000u;
        }

        // At most two 10-bit refinement passes (shift = 10, then shift = 0 if exact 22-bit tie).
        if (r.bucket != r.want) {
            for (int shift = 10; shift >= 0; shift -= 10) {
                for (int base = 0; base < nb; base += kSelectThreads) {
                    const int i           = base + thread;
                    const std::uint32_t k = i < nb ? sh.cand_key[i] : 0u;
                    const bool match      = i < nb && (k & r.mask) == r.prefix;
                    const unsigned active = __ballot_sync(kFullWarpMask, match);
                    if (match) {
                        const int bin        = static_cast<int>((k >> shift) & 1023u);
                        const unsigned peers = __match_any_sync(active, bin);
                        if ((__ffs(peers) - 1) == lane) atomicAdd(&hist[bin], __popc(peers));
                    }
                }
                __syncthreads();
                const int b0 = 1023 - (thread * 2);
                const int b1 = b0 - 1;
                const int h0 = hist[b0];
                const int h1 = hist[b1];
                const int local = h0 + h1;
                int inclusive   = local;
#pragma unroll
                for (int offset = 1; offset < 32; offset <<= 1) {
                    const int prev = __shfl_up_sync(kFullWarpMask, inclusive, offset);
                    if (lane >= offset) inclusive += prev;
                }
                if (lane == 31) sh.warp_count[warp] = inclusive;
                __syncthreads();
                int greater = inclusive - local;
#pragma unroll
                for (int w = 0; w < kSelectWarps; ++w) {
                    if (w < warp) greater += sh.warp_count[w];
                }
                if (greater < r.want && greater + h0 >= r.want) {
                    sh.digit[0] = b0;
                    sh.digit[1] = greater;
                    sh.digit[2] = h0;
                } else if (greater + h0 < r.want && greater + local >= r.want) {
                    sh.digit[0] = b1;
                    sh.digit[1] = greater + h0;
                    sh.digit[2] = h1;
                }
                hist[b0] = 0;
                hist[b1] = 0;
                __syncthreads();
                r.want -= sh.digit[1];
                r.bucket = sh.digit[2];
                r.prefix |= static_cast<std::uint32_t>(sh.digit[0]) << shift;
                r.mask |= 1023u << shift;
                if (r.bucket == r.want) break;
            }
        }
        const int segment = (((nb + kSelectWarps - 1) / kSelectWarps) + 31) & ~31;
        const int begin   = warp * segment;
        const int end     = min(nb, begin + segment);
        unsigned gt_mask = 0u, eq_mask = 0u;
        int gt = 0, eq = 0;
        for (int step = 0, base = begin; base < end; ++step, base += 32) {
            const int i           = base + lane;
            const std::uint32_t k = i < end ? (sh.cand_key[i] & r.mask) : 0u;
            const bool is_gt      = i < end && k > r.prefix;
            const bool is_eq      = i < end && k == r.prefix;
            if (is_gt) gt_mask |= 1u << step;
            if (is_eq) eq_mask |= 1u << step;
            gt += __popc(__ballot_sync(kFullWarpMask, is_gt));
            eq += __popc(__ballot_sync(kFullWarpMask, is_eq));
        }
        if (lane == 0) {
            sh.warp_gt[warp] = gt;
            sh.warp_eq[warp] = eq;
        }
        __syncthreads();
        int eq_rank = 0, slot = 0;
        for (int w = 0; w < warp; ++w) {
            slot += sh.warp_gt[w] + min(sh.warp_eq[w], max(0, r.want - eq_rank));
            eq_rank += sh.warp_eq[w];
        }
        for (int step = 0, base = begin; base < end; ++step, base += 32) {
            const int i            = base + lane;
            const bool is_gt       = (gt_mask >> step) & 1u;
            const bool is_eq       = (eq_mask >> step) & 1u;
            const unsigned eq_bits = __ballot_sync(kFullWarpMask, is_eq);
            const bool take =
                is_gt || (is_eq && eq_rank + __popc(eq_bits & lower_lanes) < r.want);
            const unsigned bits = __ballot_sync(kFullWarpMask, take);
            if (take) out[slot + __popc(bits & lower_lanes)] = i;
            slot += __popc(bits);
            eq_rank += __popc(eq_bits);
        }
        return;
    }

    // ---- Threshold from samples for nb > kCandidates.
    sh.sample[thread] =
        global_key(static_cast<int>((static_cast<std::int64_t>(thread) * nb) / kSelectThreads));
    __syncthreads();
    const int rank =
        min(kSelectThreads, static_cast<int>((2LL * qsa::kTopBlocks * kSelectThreads + nb - 1) / nb) + 8);
    const std::uint32_t threshold =
        radix_select(rank, [&](auto&& fn) { fn(sh.sample[thread], true); }, sh).prefix;

    // ---- Compact the candidates (key >= threshold) into the shared list using per-lane bitmask
    // + single warp prefix sum (replaces 64 ballot_syncs/batch with 5 shfl_up + sparse scatter).
    if (thread == 0) sh.cand_count = 0;
    __syncthreads();
    for (int base = warp * 32; base < vectors; base += kSelectThreads * kSelectBatch) {
        float4 v[kSelectBatch];
        unsigned take_mask = 0u;
#pragma unroll
        for (int j = 0; j < kSelectBatch; ++j) {
            const int vi = base + j * kSelectThreads + lane;
            v[j]         = vi < vectors ? load_vec<float4>(row + 4 * vi) : make_float4(0.f, 0.f, 0.f, 0.f);
            const int i0 = 4 * vi;
            if (i0 < nb && ordered_score_bits(v[j].x) >= threshold) take_mask |= 1u << (4 * j + 0);
            if (i0 + 1 < nb && ordered_score_bits(v[j].y) >= threshold) take_mask |= 1u << (4 * j + 1);
            if (i0 + 2 < nb && ordered_score_bits(v[j].z) >= threshold) take_mask |= 1u << (4 * j + 2);
            if (i0 + 3 < nb && ordered_score_bits(v[j].w) >= threshold) take_mask |= 1u << (4 * j + 3);
        }
        const int my_cnt = __popc(take_mask);
        int inclusive    = my_cnt;
#pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const int prev = __shfl_up_sync(kFullWarpMask, inclusive, off);
            if (lane >= off) inclusive += prev;
        }
        const int warp_total = __shfl_sync(kFullWarpMask, inclusive, 31);
        if (warp_total == 0) continue;
        int warp_base = 0;
        if (lane == 31) warp_base = atomicAdd(&sh.cand_count, warp_total);
        warp_base = __shfl_sync(kFullWarpMask, warp_base, 31);
        int own   = warp_base + inclusive - my_cnt;
        if (take_mask != 0u && own < kCandidates) {
#pragma unroll
            for (int j = 0; j < kSelectBatch; ++j) {
                const unsigned m = (take_mask >> (4 * j)) & 0xFu;
                if (m != 0u) {
                    const int i0 = 4 * (base + j * kSelectThreads + lane);
                    if ((m & 1u) && own < kCandidates) {
                        sh.cand_key[own] = ordered_score_bits(v[j].x);
                        sh.cand_id[own]  = i0;
                        ++own;
                    }
                    if ((m & 2u) && own < kCandidates) {
                        sh.cand_key[own] = ordered_score_bits(v[j].y);
                        sh.cand_id[own]  = i0 + 1;
                        ++own;
                    }
                    if ((m & 4u) && own < kCandidates) {
                        sh.cand_key[own] = ordered_score_bits(v[j].z);
                        sh.cand_id[own]  = i0 + 2;
                        ++own;
                    }
                    if ((m & 8u) && own < kCandidates) {
                        sh.cand_key[own] = ordered_score_bits(v[j].w);
                        sh.cand_id[own]  = i0 + 3;
                        ++own;
                    }
                }
            }
        }
    }
    __syncthreads();
    const int candidates = sh.cand_count;

    if (candidates >= qsa::kTopBlocks && candidates <= kCandidates) {
        const RadixResult r = radix_select(
            qsa::kTopBlocks,
            [&](auto&& fn) {
                for (int base = 0; base < candidates; base += kSelectThreads) {
                    const int i = base + thread;
                    fn(i < candidates ? sh.cand_key[i] : 0u, i < candidates);
                }
            },
            sh);
        bool take[kCandPerThread];
#pragma unroll
        for (int k = 0; k < kCandPerThread; ++k) {
            const int c = thread + k * kSelectThreads;
            take[k]     = false;
            if (c < candidates) {
                const std::uint32_t key = sh.cand_key[c] & r.mask;
                take[k]                 = key > r.prefix;
                if (key == r.prefix) {
                    if (r.want == r.bucket) {
                        take[k] = true;
                    } else {  // exact score ties: the lowest block ids win
                        const int id = sh.cand_id[c];
                        int rank     = 0;
                        for (int o = 0; o < candidates; ++o) {
                            rank += (sh.cand_key[o] & r.mask) == r.prefix && sh.cand_id[o] < id;
                        }
                        take[k] = rank < r.want;
                    }
                }
            }
        }
        __syncthreads();  // every tie rank read the ids before they are cleared
#pragma unroll
        for (int k = 0; k < kCandPerThread; ++k) {
            const int c = thread + k * kSelectThreads;
            if (c < candidates && !take[k]) sh.cand_id[c] = -1;
        }
        // Ascending emission, one window of 65536 block ids at a time: thread t owns bitmap words
        // [4t, 4t + 4); an exclusive scan of the per-thread bit counts gives its first output slot.
        constexpr int kWordsPerThread = kBitmapWords / kSelectThreads;
        constexpr int kWindow         = kBitmapWords * 32;
        int emitted = 0;
        for (int window = 0; window < nb && emitted < qsa::kTopBlocks; window += kWindow) {
            const int win_words = min(kBitmapWords, (nb - window + 31) >> 5);
            for (int i = thread; i < win_words; i += kSelectThreads) sh.bitmap[i] = 0u;
            __syncthreads();
            for (int c = thread; c < candidates; c += kSelectThreads) {
                const int id = sh.cand_id[c] - window;
                if (sh.cand_id[c] >= window && id < kWindow) atomicOr(&sh.bitmap[id >> 5], 1u << (id & 31));
            }
            __syncthreads();
            unsigned words[kWordsPerThread];
            int bits        = 0;
            const int wbase = thread * kWordsPerThread;
#pragma unroll
            for (int k = 0; k < kWordsPerThread; ++k) {
                const int wi = wbase + k;
                words[k]     = wi < win_words ? sh.bitmap[wi] : 0u;
                bits += __popc(words[k]);
            }
            int inclusive = bits;
#pragma unroll
            for (int offset = 1; offset < 32; offset <<= 1) {
                const int v = __shfl_up_sync(kFullWarpMask, inclusive, offset);
                if (lane >= offset) inclusive += v;
            }
            if (lane == 31) sh.warp_count[warp] = inclusive;
            __syncthreads();
            int slot = emitted + inclusive - bits;
            for (int w = 0; w < warp; ++w) slot += sh.warp_count[w];
#pragma unroll
            for (int k = 0; k < kWordsPerThread; ++k) {
                unsigned word = words[k];
                while (word != 0u) {
                    const int b = __ffs(word) - 1;
                    out[slot++] = window + (wbase + k) * 32 + b;
                    word &= word - 1u;
                }
            }
            for (int w = 0; w < kSelectWarps; ++w) emitted += sh.warp_count[w];
            if (emitted < qsa::kTopBlocks && window + kWindow < nb) __syncthreads();
        }
        return;
    }

    // ---- Fallback: radix select over every score, then an order-preserving emission. Warp w owns
    // the contiguous range [w*segment, (w+1)*segment); per-warp totals give each warp its output
    // offset and equal-rank base, then warps emit with ballots only.
    const RadixResult r = radix_select(
        qsa::kTopBlocks,
        [&](auto&& fn) {
            for (int base = 0; base < nb; base += kSelectThreads * kSelectBatch) {
                std::uint32_t keys[kSelectBatch];
#pragma unroll
                for (int j = 0; j < kSelectBatch; ++j) {
                    const int i = base + j * kSelectThreads + thread;
                    keys[j]     = i < nb ? global_key(i) : 0u;
                }
#pragma unroll
                for (int j = 0; j < kSelectBatch; ++j) fn(keys[j], base + j * kSelectThreads + thread < nb);
            }
        },
        sh);
    const int segment = (((nb + kSelectWarps - 1) / kSelectWarps) + 31) & ~31;
    const int begin   = warp * segment;
    const int end     = min(nb, begin + segment);
    int gt = 0, eq = 0;
    for (int base = begin; base < end; base += 32 * kSelectBatch) {
        std::uint32_t keys[kSelectBatch];
#pragma unroll
        for (int j = 0; j < kSelectBatch; ++j) {
            const int i = base + 32 * j + lane;
            keys[j]     = i < end ? (global_key(i) & r.mask) : 0u;
        }
#pragma unroll
        for (int j = 0; j < kSelectBatch; ++j) {
            const int i = base + 32 * j + lane;
            gt += __popc(__ballot_sync(kFullWarpMask, i < end && keys[j] > r.prefix));
            eq += __popc(__ballot_sync(kFullWarpMask, i < end && keys[j] == r.prefix));
        }
    }
    if (lane == 0) {
        sh.warp_gt[warp] = gt;
        sh.warp_eq[warp] = eq;
    }
    __syncthreads();
    int eq_rank = 0, slot = 0;
    for (int w = 0; w < warp; ++w) {
        slot += sh.warp_gt[w] + min(sh.warp_eq[w], max(0, r.want - eq_rank));
        eq_rank += sh.warp_eq[w];
    }
    for (int base = begin; base < end; base += 32 * kSelectBatch) {
        std::uint32_t keys[kSelectBatch];
#pragma unroll
        for (int j = 0; j < kSelectBatch; ++j) {
            const int i = base + 32 * j + lane;
            keys[j]     = i < end ? (global_key(i) & r.mask) : 0u;
        }
#pragma unroll
        for (int j = 0; j < kSelectBatch; ++j) {
            const int i              = base + 32 * j + lane;
            const bool is_eq         = i < end && keys[j] == r.prefix;
            const unsigned eq_bits   = __ballot_sync(kFullWarpMask, is_eq);
            const bool take          = i < end && (keys[j] > r.prefix ||
                                          (is_eq && eq_rank + __popc(eq_bits & lower_lanes) < r.want));
            const unsigned take_bits = __ballot_sync(kFullWarpMask, take);
            if (take) out[slot + __popc(take_bits & lower_lanes)] = i;
            eq_rank += __popc(eq_bits);
            slot += __popc(take_bits);
        }
    }
}

}  // namespace

const char* idx_keys_name(IdxKeys keys) {
    return keys == IdxKeys::FP8 ? "fp8" : keys == IdxKeys::FP4 ? "fp4" : "bf16";
}

size_t indexer_state_bytes(int32_t capacity_tokens, IdxKeys keys) {
    std::size_t blocks = static_cast<std::size_t>(capacity_tokens) / qsa::kBlock;
    if (keys == IdxKeys::FP4) blocks = (blocks + kIdxFp4GroupBlocks - 1) / kIdxFp4GroupBlocks * kIdxFp4GroupBlocks;
    return qsa::kRing * qsa::kIdxDim * sizeof(__nv_bfloat16) + blocks * indexer_key_bytes(keys);
}

void indexer_prepare(const __nv_bfloat16* idx, const int32_t* positions, int32_t tokens,
                     const float* q_norm, const float* k_norm, __nv_bfloat16* ring,
                     __nv_bfloat16* block_keys, __nv_bfloat16* q_idx, cudaStream_t stream,
                     const int32_t* mrope_pos, int32_t mrope_ld, const int32_t* rope_delta_dev,
                     IdxKeys keys) {
    if (tokens <= 0) return;
    const auto* qn = reinterpret_cast<const float2*>(q_norm);
    const auto* kn = reinterpret_cast<const float2*>(k_norm);
    if (tokens <= kSingleCtaMaxTokens) {
        CUDA_CHECK(pdl_launch(indexer_prepare_kernel<true>, dim3(1), dim3(kPrepareWarps * 32), 0, stream,
                              idx, positions, tokens, mrope_pos, mrope_ld, rope_delta_dev, qn, kn,
                              ring, block_keys, q_idx, keys));
    } else {
        const int max_rows = tokens * qsa::kIdxHeads + tokens / qsa::kBlock + 1;
        const int grid     = (max_rows + kPrepareWarps - 1) / kPrepareWarps;
        CUDA_CHECK(pdl_launch(indexer_prepare_kernel<false>, dim3(grid), dim3(kPrepareWarps * 32), 0,
                              stream, idx, positions, tokens, mrope_pos, mrope_ld, rope_delta_dev,
                              qn, kn, ring, block_keys, q_idx, keys));
        CUDA_CHECK(pdl_launch(indexer_ring_update_kernel, dim3(1), dim3(256), 0, stream, idx,
                              positions, tokens, ring));
    }
    CUDA_CHECK(cudaGetLastError());
}

size_t indexer_score_workspace_bytes(int32_t tokens, int32_t max_blocks) {
    const std::size_t rows = static_cast<std::size_t>(std::min(tokens, kQueryChunk));
    return rows * static_cast<std::size_t>(score_ld(std::max(max_blocks, 0))) * sizeof(float);
}

void indexer_score_topk(const __nv_bfloat16* q_idx, const __nv_bfloat16* block_keys,
                        const int32_t* positions, int32_t tokens, int32_t max_blocks,
                        void* workspace, size_t workspace_bytes, int32_t* selected,
                        int32_t* counts, cudaStream_t stream, IdxKeys keys) {
    if (tokens <= 0) return;
    if (max_blocks < 0) throw std::invalid_argument("indexer_score_topk: negative max_blocks");
    const bool need_scores = max_blocks > qsa::kTopBlocks;
    if (need_scores && workspace_bytes < indexer_score_workspace_bytes(tokens, max_blocks)) {
        throw std::invalid_argument("indexer_score_topk: workspace too small");
    }
    auto* scores          = static_cast<float*>(workspace);
    const int ld          = score_ld(max_blocks);
    const int total_tiles = (max_blocks + kScoreTileBlocks - 1) / kScoreTileBlocks;
    int query_chunk       = kQueryChunk;
    if (need_scores && ld > 0) {
        const std::size_t row_bytes = static_cast<std::size_t>(ld) * sizeof(float);
        const int fit               = static_cast<int>(std::min<std::size_t>(workspace_bytes / row_bytes, 1024));
        if (fit >= kQueryChunk) query_chunk = (fit / kScoreTokensLarge) * kScoreTokensLarge;
    }
    for (int begin = 0; begin < tokens; begin += query_chunk) {
        const int chunk = std::min(query_chunk, tokens - begin);
        if (need_scores) {
            const auto* q_ptr = static_cast<const __nv_bfloat16*>(
                q_idx + static_cast<std::int64_t>(begin) * qsa::kIdxHeads * qsa::kIdxDim);
            static const bool idx_fast = [] {
                const char* e = std::getenv("QWENGINE_IDX_FAST");
                return e == nullptr || e[0] != '0';
            }();
            if (idx_fast && chunk <= 8) {
                const int tiles_per_cta = std::max(2, (total_tiles + 339) / 340);
                const dim3 grid(static_cast<unsigned>((total_tiles + tiles_per_cta - 1) / tiles_per_cta));
                if (chunk <= 4) {
                    CUDA_CHECK(pdl_launch(keys == IdxKeys::FP8   ? indexer_score_decode_kernel<1, IdxKeys::FP8>
                                          : keys == IdxKeys::FP4 ? indexer_score_decode_kernel<1, IdxKeys::FP4>
                                                                 : indexer_score_decode_kernel<1, IdxKeys::BF16>,
                                          grid, dim3(kDecodeScoreWarps * 32), 0, stream, q_ptr,
                                          static_cast<const __nv_bfloat16*>(block_keys),
                                          positions + begin, chunk, max_blocks, tiles_per_cta, scores,
                                          ld));
                } else {
                    CUDA_CHECK(pdl_launch(keys == IdxKeys::FP8   ? indexer_score_decode_kernel<2, IdxKeys::FP8>
                                          : keys == IdxKeys::FP4 ? indexer_score_decode_kernel<2, IdxKeys::FP4>
                                                                 : indexer_score_decode_kernel<2, IdxKeys::BF16>,
                                          grid, dim3(kDecodeScoreWarps * 32), 0, stream, q_ptr,
                                          static_cast<const __nv_bfloat16*>(block_keys),
                                          positions + begin, chunk, max_blocks, tiles_per_cta, scores,
                                          ld));
                }
            } else if (chunk <= kScoreTokensSmall) {
                const int tiles_per_cta = 2;
                const dim3 grid(
                    static_cast<unsigned>((total_tiles + tiles_per_cta - 1) / tiles_per_cta),
                    static_cast<unsigned>((chunk + kScoreTokensSmall - 1) / kScoreTokensSmall));
                CUDA_CHECK(pdl_launch(keys == IdxKeys::FP8   ? indexer_score_kernel<kScoreWarpsSmall, IdxKeys::FP8>
                                      : keys == IdxKeys::FP4 ? indexer_score_kernel<kScoreWarpsSmall, IdxKeys::FP4>
                                                             : indexer_score_kernel<kScoreWarpsSmall, IdxKeys::BF16>,
                                      grid, dim3(kScoreWarpsSmall * 32), 0, stream, q_ptr,
                                      static_cast<const __nv_bfloat16*>(block_keys),
                                      positions + begin, chunk, max_blocks, tiles_per_cta, scores,
                                      ld));
            } else {
                const int tiles_per_cta = total_tiles <= 128 ? 2 : (total_tiles <= 256 ? 4 : 8);
                const dim3 grid(
                    static_cast<unsigned>((total_tiles + tiles_per_cta - 1) / tiles_per_cta),
                    static_cast<unsigned>((chunk + kScoreTokensLarge - 1) / kScoreTokensLarge));
                CUDA_CHECK(pdl_launch(keys == IdxKeys::FP8   ? indexer_score_kernel<kScoreWarpsLarge, IdxKeys::FP8>
                                      : keys == IdxKeys::FP4 ? indexer_score_kernel<kScoreWarpsLarge, IdxKeys::FP4>
                                                             : indexer_score_kernel<kScoreWarpsLarge, IdxKeys::BF16>,
                                      grid, dim3(kScoreWarpsLarge * 32), 0, stream, q_ptr,
                                      static_cast<const __nv_bfloat16*>(block_keys),
                                      positions + begin, chunk, max_blocks, tiles_per_cta, scores,
                                      ld));
            }
            CUDA_CHECK(cudaGetLastError());
        }
        CUDA_CHECK(pdl_launch(indexer_select_kernel, dim3(chunk), dim3(kSelectThreads), 0, stream,
                              static_cast<const float*>(scores), max_blocks, ld, positions + begin,
                              selected + static_cast<std::int64_t>(begin) * qsa::kTopBlocks, counts + begin));
        CUDA_CHECK(cudaGetLastError());
    }
}

// ============================================================================================
// Batched (multi-sequence) entry points. indexer_prepare_kernel<true> and
// indexer_score_decode_kernel with each sequence's rows, positions, RoPE delta and indexer state
// taken from its descriptor and slot view; 2.1's indexer_select_kernel runs unchanged over all
// rows. The single-sequence kernels above and their launch configurations are unchanged.
// ============================================================================================
namespace {

// indexer_prepare_kernel<true> for sequence b = blockIdx.x.
__global__ __launch_bounds__(kPrepareWarps * 32) void indexer_prepare_batched_kernel(
    const __nv_bfloat16* __restrict__ idx, const QsaSlotView* __restrict__ views,
    const BatchSeq* __restrict__ seqs, std::int32_t tokens, const float2* __restrict__ q_norm,
    const float2* __restrict__ k_norm, __nv_bfloat16* __restrict__ q_idx, IdxKeys keys) {
    pdl_trigger();
    pdl_wait();
    const int b        = static_cast<int>(blockIdx.x);
    const BatchSeq seq = pdl_coherent(seqs)[b];
    if (seq.valid <= 0) return;
    const QsaSlotView view = views[seq.slot];
    __nv_bfloat16* const ring       = view.ring;
    __nv_bfloat16* const block_keys = view.block_keys;
    const __nv_bfloat16* seq_idx =
        pdl_coherent(idx) + static_cast<std::int64_t>(b) * tokens * qsa::kIdxLd;
    __nv_bfloat16* seq_q_idx =
        q_idx + static_cast<std::int64_t>(b) * tokens * qsa::kIdxHeads * qsa::kIdxDim;
    const int warp                = static_cast<int>(threadIdx.x) >> 5;
    const int lane                = static_cast<int>(threadIdx.x) & 31;
    const std::int32_t p0         = seq.position;
    const std::int32_t rope_delta = seq.rope_delta;
    const int rows = tokens * qsa::kIdxHeads + (p0 + tokens) / qsa::kBlock - p0 / qsa::kBlock;
    for (int row = warp; row < rows; row += kPrepareWarps) {
        prepare_row(row, seq_idx, p0, tokens, nullptr, 0, rope_delta, q_norm, k_norm, ring,
                    block_keys, seq_q_idx, lane, keys);
    }
    __syncthreads();
    ring_update(seq_idx, p0, tokens, ring, static_cast<int>(threadIdx.x), kPrepareWarps * 32);
}

template <int kM16Tiles, IdxKeys Keys>
__global__ __launch_bounds__(kDecodeScoreWarps * 32) void indexer_score_decode_batched_kernel(
    const __nv_bfloat16* __restrict__ q_idx, const QsaSlotView* __restrict__ views,
    const BatchSeq* __restrict__ seqs, std::int32_t tokens, std::int32_t max_blocks,
    std::int32_t tiles_per_cta, float* __restrict__ scores, std::int32_t ld) {
    __shared__ alignas(16) unsigned char tile_bytes[2][score_tile_bytes(Keys)];
    pdl_trigger();
    pdl_wait();
    // Sequence b = blockIdx.y: its `tokens` (= W) query rows, its slot's block keys, its rows of
    // the scores workspace.
    const int b        = static_cast<int>(blockIdx.y);
    const BatchSeq seq = pdl_coherent(seqs)[b];
    if (seq.valid <= 0) return;
    q_idx = pdl_coherent(q_idx) + static_cast<std::int64_t>(b) * tokens * qsa::kIdxHeads * qsa::kIdxDim;
    const __nv_bfloat16* block_keys = pdl_coherent(views[seq.slot].block_keys);
    scores += static_cast<std::int64_t>(b) * tokens * ld;
    const int thread = static_cast<int>(threadIdx.x);
    const int warp   = thread >> 5;
    const int lane   = thread & 31;

    const int nb_max = min(max_blocks, (seq.position + tokens - 1 + 1) / qsa::kBlock);
    if (nb_max <= qsa::kTopBlocks) return;
    const int tile_first = static_cast<int>(blockIdx.x) * tiles_per_cta;
    const int tile_last =
        min(tile_first + tiles_per_cta, (nb_max + kScoreTileBlocks - 1) / kScoreTileBlocks);
    if (tile_first >= tile_last) return;

    const int g = lane >> 2;
    const int c = lane & 3;
    unsigned a[kM16Tiles][8][4];
#pragma unroll
    for (int m = 0; m < kM16Tiles; ++m) {
        const int row0 = m * 16 + g;
        const int row1 = row0 + 8;
        const bool ok0 = row0 < tokens * qsa::kIdxHeads;
        const bool ok1 = row1 < tokens * qsa::kIdxHeads;
        const __nv_bfloat16* q0 = q_idx + static_cast<std::int64_t>(ok0 ? row0 : 0) * qsa::kIdxDim;
        const __nv_bfloat16* q1 = q_idx + static_cast<std::int64_t>(ok1 ? row1 : 0) * qsa::kIdxDim;
        if constexpr (Keys != IdxKeys::BF16) {
            score_load_a_fp8(q0, q1, ok0, ok1, c, a[m]);
        } else {
            const auto* q0w = reinterpret_cast<const unsigned*>(q0);
            const auto* q1w = reinterpret_cast<const unsigned*>(q1);
#pragma unroll
            for (int ks = 0; ks < 8; ++ks) {
                const int col = ks * 8 + c;
                a[m][ks][0]   = ok0 ? q0w[col] : 0u;
                a[m][ks][1]   = ok1 ? q1w[col] : 0u;
                a[m][ks][2]   = ok0 ? q0w[col + 4] : 0u;
                a[m][ks][3]   = ok1 ? q1w[col + 4] : 0u;
            }
        }
    }

    const auto load_tile = [&](int stage, int tile) {
        if constexpr (Keys == IdxKeys::FP8) {
            score_load_tile_fp8<kDecodeScoreWarps * 32>(
                tile_bytes[stage], reinterpret_cast<const unsigned char*>(block_keys),
                tile * kScoreTileBlocks, nb_max, thread);
        } else if constexpr (Keys == IdxKeys::FP4) {
            score_load_tile_fp4<kDecodeScoreWarps * 32>(
                tile_bytes[stage], reinterpret_cast<const unsigned char*>(block_keys),
                tile * kScoreTileBlocks, nb_max, thread);
        } else {
            score_load_tile_8w(reinterpret_cast<__nv_bfloat16*>(tile_bytes[stage]), block_keys,
                               tile * kScoreTileBlocks, nb_max, thread);
        }
    };
    load_tile(0, tile_first);
    cp_commit();
    for (int tile = tile_first; tile < tile_last; ++tile) {
        const int stage = (tile - tile_first) & 1;
        if (tile + 1 < tile_last) load_tile(stage ^ 1, tile + 1);
        cp_commit();
        cp_wait<1>();
        __syncthreads();
        float acc[kM16Tiles][4] = {};
        if constexpr (Keys != IdxKeys::BF16) {
            unsigned bk[8][2];
            if constexpr (Keys == IdxKeys::FP4) {
                score_load_b_fp4(tile_bytes[stage], warp * 8 + g, c, bk);
            } else {
                score_load_b_fp8(tile_bytes[stage] + (warp * 8 + g) * kFp8KeyStride, c, bk);
            }
#pragma unroll
            for (int ks = 0; ks < 8; ++ks) {
#pragma unroll
                for (int m = 0; m < kM16Tiles; ++m) {
                    mma_f16(acc[m][0], acc[m][1], acc[m][2], acc[m][3], a[m][ks][0], a[m][ks][1],
                            a[m][ks][2], a[m][ks][3], bk[ks][0], bk[ks][1]);
                }
            }
        } else {
            const __nv_bfloat16* t = reinterpret_cast<const __nv_bfloat16*>(tile_bytes[stage]);
            const int key_row = warp * 8 + (lane & 7);
            const int b_col0  = (lane >> 3) * 8;
#pragma unroll
            for (int ks = 0; ks < 8; ks += 2) {
                unsigned b0, b1, b2, b3;
                ldmatrix_x4(b0, b1, b2, b3,
                            smem_addr(t + key_row * kScoreStride + ks * 16 + b_col0));
#pragma unroll
                for (int m = 0; m < kM16Tiles; ++m) {
                    mma_bf16(acc[m][0], acc[m][1], acc[m][2], acc[m][3], a[m][ks][0], a[m][ks][1],
                             a[m][ks][2], a[m][ks][3], b0, b1);
                    mma_bf16(acc[m][0], acc[m][1], acc[m][2], acc[m][3], a[m][ks + 1][0],
                             a[m][ks + 1][1], a[m][ks + 1][2], a[m][ks + 1][3], b2, b3);
                }
            }
        }
        const int block = tile * kScoreTileBlocks + warp * 8 + 2 * c;
        const bool in_b = block < nb_max;
        const bool two  = block + 1 < nb_max;
#pragma unroll
        for (int m = 0; m < kM16Tiles; ++m) {
            float v[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                v[i] = fmaxf(acc[m][i], 0.0f);
                v[i] += __shfl_xor_sync(kFullWarpMask, v[i], 4);
                v[i] += __shfl_xor_sync(kFullWarpMask, v[i], 8);
            }
            if ((lane & 12) == 0 && in_b) {
                const int t0 = m * 4 + (lane >> 4);
                const int t1 = t0 + 2;
                if (t0 < tokens) {
                    float* dst = scores + static_cast<std::int64_t>(t0) * ld + block;
                    if (two) store_vec(dst, make_float2(v[0], v[1])); else dst[0] = v[0];
                }
                if (t1 < tokens) {
                    float* dst = scores + static_cast<std::int64_t>(t1) * ld + block;
                    if (two) store_vec(dst, make_float2(v[2], v[3])); else dst[0] = v[2];
                }
            }
        }
        __syncthreads();
    }
}

__global__ void batch_row_positions_kernel(const BatchSeq* __restrict__ seqs, std::int32_t rows,
                                           std::int32_t width, std::int32_t* row_positions) {
    const int r = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (r >= rows) return;
    const int b        = r / width;
    const BatchSeq seq = seqs[b];
    row_positions[r]   = seq.valid > 0 ? seq.position + (r - b * width) : -1;
}

void require_batch(const void* views, const void* seqs, std::int32_t B, std::int32_t W,
                   const char* op) {
    if (views == nullptr || seqs == nullptr || B < 1 || B > 65535 || W < 1 || W > kMaxBatchWidth) {
        throw std::invalid_argument(std::string(op) +
                                    ": need views, seqs, 1 <= B <= 65535, 1 <= W <= kMaxBatchWidth");
    }
}

}  // namespace

void batch_row_positions(const BatchSeq* seqs, int32_t B, int32_t W, int32_t* row_positions,
                         cudaStream_t stream) {
    require_batch(row_positions, seqs, B, W, "batch_row_positions");
    const int rows    = B * W;
    const int threads = 256;
    batch_row_positions_kernel<<<(rows + threads - 1) / threads, threads, 0, stream>>>(
        seqs, rows, W, row_positions);
    CUDA_CHECK(cudaGetLastError());
}

void indexer_prepare_batched(const __nv_bfloat16* idx, const QsaSlotView* views,
                             const BatchSeq* seqs, int32_t B, int32_t W, const float* q_norm,
                             const float* k_norm, __nv_bfloat16* q_idx, cudaStream_t stream,
                             IdxKeys keys) {
    require_batch(views, seqs, B, W, "indexer_prepare_batched");
    static_assert(kMaxBatchWidth <= kSingleCtaMaxTokens, "one CTA per sequence");
    CUDA_CHECK(pdl_launch(indexer_prepare_batched_kernel, dim3(static_cast<unsigned>(B)),
                          dim3(kPrepareWarps * 32), 0, stream, idx, views, seqs, W,
                          reinterpret_cast<const float2*>(q_norm),
                          reinterpret_cast<const float2*>(k_norm), q_idx, keys));
    CUDA_CHECK(cudaGetLastError());
}

size_t indexer_score_batched_workspace_bytes(int32_t B, int32_t W, int32_t max_blocks) {
    return static_cast<std::size_t>(std::max(B, 0)) * static_cast<std::size_t>(std::max(W, 0)) *
           static_cast<std::size_t>(score_ld(std::max(max_blocks, 0))) * sizeof(float);
}

void indexer_score_topk_batched(const __nv_bfloat16* q_idx, const QsaSlotView* views,
                                const BatchSeq* seqs, const int32_t* row_positions, int32_t B,
                                int32_t W, int32_t max_blocks, void* workspace,
                                size_t workspace_bytes, int32_t* selected, int32_t* counts,
                                cudaStream_t stream, IdxKeys keys) {
    constexpr const char* kOp = "indexer_score_topk_batched";
    require_batch(views, seqs, B, W, kOp);
    if (row_positions == nullptr) throw std::invalid_argument(std::string(kOp) + ": null row_positions");
    if (max_blocks < 0) throw std::invalid_argument(std::string(kOp) + ": negative max_blocks");
    const bool need_scores = max_blocks > qsa::kTopBlocks;
    if (need_scores && workspace_bytes < indexer_score_batched_workspace_bytes(B, W, max_blocks)) {
        throw std::invalid_argument(std::string(kOp) + ": workspace too small");
    }
    auto* scores = static_cast<float*>(workspace);
    const int ld = score_ld(max_blocks);
    if (need_scores) {
        // 2.1's decode-score grid per sequence (blockIdx.y = sequence).
        const int total_tiles   = (max_blocks + kScoreTileBlocks - 1) / kScoreTileBlocks;
        const int tiles_per_cta = std::max(2, (total_tiles + 339) / 340);
        const dim3 grid(static_cast<unsigned>((total_tiles + tiles_per_cta - 1) / tiles_per_cta),
                        static_cast<unsigned>(B));
        if (W <= 4) {
            CUDA_CHECK(pdl_launch(keys == IdxKeys::FP8   ? indexer_score_decode_batched_kernel<1, IdxKeys::FP8>
                                  : keys == IdxKeys::FP4 ? indexer_score_decode_batched_kernel<1, IdxKeys::FP4>
                                                         : indexer_score_decode_batched_kernel<1, IdxKeys::BF16>,
                                  grid, dim3(kDecodeScoreWarps * 32), 0, stream, q_idx, views,
                                  seqs, W, max_blocks, tiles_per_cta, scores, ld));
        } else {
            CUDA_CHECK(pdl_launch(keys == IdxKeys::FP8   ? indexer_score_decode_batched_kernel<2, IdxKeys::FP8>
                                  : keys == IdxKeys::FP4 ? indexer_score_decode_batched_kernel<2, IdxKeys::FP4>
                                                         : indexer_score_decode_batched_kernel<2, IdxKeys::BF16>,
                                  grid, dim3(kDecodeScoreWarps * 32), 0, stream, q_idx, views,
                                  seqs, W, max_blocks, tiles_per_cta, scores, ld));
        }
        CUDA_CHECK(cudaGetLastError());
    }
    // Selection is per row (scores row r, positions[r]): 2.1's kernel over all B*W rows.
    CUDA_CHECK(pdl_launch(indexer_select_kernel, dim3(static_cast<unsigned>(B * W)),
                          dim3(kSelectThreads), 0, stream, static_cast<const float*>(scores),
                          max_blocks, ld, row_positions, selected, counts));
    CUDA_CHECK(cudaGetLastError());
}

}  // namespace qwengine::kernels
