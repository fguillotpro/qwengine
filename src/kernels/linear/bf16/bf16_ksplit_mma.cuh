#pragma once
// BF16 weight x BF16 activation tensor-core K-split for the small BF16 projections (router,
// gdn.ab, idx_qk) of batched verify steps (9..64 rows), where the CUDA-core GEMV is latency-bound
// and cuBLASLt adds a split-K reduce kernel. A CTA owns 16 output rows over K / ClusterK; its
// KWarps warps split that slice further. Lane (g, t) loads 16 bytes of weight rows g and g + 8 and
// of activation row (token) g at the same K offset 8t of each 32-wide K chunk and feeds them to two
// m16n8k16 MMAs (the MMA's k index is a permutation of K, identical for both operands), so no
// shared-memory staging or shuffles are needed. Warp sums are added in warp order, then cluster
// rank 0 adds the other ranks' sums in rank order over DSMEM: deterministic, no workspace.
#include "kernels/common/mma.cuh"
#include "kernels/common/memory.cuh"
#include "kernels/common/pdl.cuh"
#include "kernels/linear/bf16/bf16_gemv.cuh"
#include "kernels/linear/linear_output.cuh"

#include <cooperative_groups.h>
#include <cuda_bf16.h>

#include <cstdint>

namespace qwengine::kernels::detail {

template <int K, int TileTokens, int KWarps, int ClusterK, class Output>
__global__ __launch_bounds__(KWarps * 32) void bf16_ksplit_mma_kernel(
    const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ weight, int n,
    int tokens, Output output) {
    constexpr int kTokenMmas = TileTokens / 8;
    constexpr int kWarpK     = K / (ClusterK * KWarps);
    constexpr int kChunks    = kWarpK / 32;
    static_assert(TileTokens % 8 == 0 && kWarpK % 32 == 0 && kChunks >= 1);
    __shared__ float4 red[KWarps][kTokenMmas][32];
    pdl_trigger();

    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int g    = lane >> 2;
    const int t    = lane & 3;
    const int tile = static_cast<int>(blockIdx.x) / ClusterK;
    const int rank = static_cast<int>(blockIdx.x) % ClusterK;  // cluster rank (x-major)
    const int r0   = tile * 16 + g;
    const int r1   = r0 + 8;
    const int k0   = rank * (K / ClusterK) + warp * kWarpK + 8 * t;

    // Weights are immutable: in flight before pdl_wait(). Rows >= n read as zero.
    uint4 wa[kChunks], wb[kChunks];
    const __nv_bfloat16* p0 = weight + static_cast<std::int64_t>(r0) * K + k0;
    const __nv_bfloat16* p1 = weight + static_cast<std::int64_t>(r1) * K + k0;
#pragma unroll
    for (int c = 0; c < kChunks; ++c) {
        wa[c] = r0 < n ? load_bf16_weight_cg(p0 + 32 * c) : make_uint4(0, 0, 0, 0);
        wb[c] = r1 < n ? load_bf16_weight_cg(p1 + 32 * c) : make_uint4(0, 0, 0, 0);
    }
    pdl_wait();
    const __nv_bfloat16* xs = pdl_coherent(x);

    float acc[kTokenMmas][4];
#pragma unroll
    for (int tm = 0; tm < kTokenMmas; ++tm) acc[tm][0] = acc[tm][1] = acc[tm][2] = acc[tm][3] = 0.f;
#pragma unroll
    for (int c = 0; c < kChunks; ++c) {
#pragma unroll
        for (int tm = 0; tm < kTokenMmas; ++tm) {
            if (tm * 8 >= tokens) break;  // warp-uniform
            const int tok = tm * 8 + g;
            uint4 xb      = make_uint4(0, 0, 0, 0);
            if (tok < tokens) xb = load_vec<uint4>(xs + static_cast<std::int64_t>(tok) * K + k0 + 32 * c);
            mma_bf16(acc[tm][0], acc[tm][1], acc[tm][2], acc[tm][3], wa[c].x, wb[c].x, wa[c].y,
                     wb[c].y, xb.x, xb.y);
            mma_bf16(acc[tm][0], acc[tm][1], acc[tm][2], acc[tm][3], wa[c].z, wb[c].z, wa[c].w,
                     wb[c].w, xb.z, xb.w);
        }
    }
#pragma unroll
    for (int tm = 0; tm < kTokenMmas; ++tm)
        red[warp][tm][lane] = make_float4(acc[tm][0], acc[tm][1], acc[tm][2], acc[tm][3]);
    __syncthreads();

    // Element i = (token MMA, lane) of the C fragments; thread i adds the warps in warp order.
    constexpr int kElems = kTokenMmas * 32;
    static_assert(kElems <= KWarps * 32 * 2);
    float4 sum[2];
    const int tid = static_cast<int>(threadIdx.x);
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        const int i = tid + j * KWarps * 32;
        if (i < kElems) {
            float4 s = red[0][i / 32][i % 32];
#pragma unroll
            for (int w = 1; w < KWarps; ++w) {
                const float4 v = red[w][i / 32][i % 32];
                s.x += v.x, s.y += v.y, s.z += v.z, s.w += v.w;
            }
            sum[j] = s;
        }
    }
    if constexpr (ClusterK > 1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
        namespace cg = cooperative_groups;
        const cg::cluster_group cluster = cg::this_cluster();
        // red[0] doubles as this CTA's sum slot once every warp's partial has been read.
        __syncthreads();
        float4* mine = &red[0][0][0];
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int i = tid + j * KWarps * 32;
            if (i < kElems) mine[i] = sum[j];
        }
        cluster.sync();
        if (rank == 0) {
#pragma unroll
            for (int r = 1; r < ClusterK; ++r) {
                const float4* remote = cluster.map_shared_rank(mine, r);
#pragma unroll
                for (int j = 0; j < 2; ++j) {
                    const int i = tid + j * KWarps * 32;
                    if (i < kElems) {
                        const float4 v = remote[i];
                        sum[j].x += v.x, sum[j].y += v.y, sum[j].z += v.z, sum[j].w += v.w;
                    }
                }
            }
        }
        // Ranks > 0 keep their shared memory alive until rank 0 has read it.
        cluster.sync();
#endif
        if (rank != 0) return;
    }
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        const int i = tid + j * KWarps * 32;
        if (i >= kElems) continue;
        const int tm   = i / 32;
        const int l    = i % 32;
        const int row  = tile * 16 + (l >> 2);
        const int tok  = tm * 8 + 2 * (l & 3);
        const float4 v = sum[j];
        if (row < n) {
            if (tok < tokens) output.store(row, tok, v.x);
            if (tok + 1 < tokens) output.store(row, tok + 1, v.y);
        }
        if (row + 8 < n) {
            if (tok < tokens) output.store(row + 8, tok, v.z);
            if (tok + 1 < tokens) output.store(row + 8, tok + 1, v.w);
        }
    }
}

} // namespace qwengine::kernels::detail
