#include "kernels/dflash/dflash.h"
#include "kernels/common/mma.cuh"

#include "core/device.h"
#include "kernels/common/math.h"
#include "kernels/common/nvfp4_codec.cuh"
#include "kernels/common/score_id_order.cuh"
#include "kernels/common/warp.cuh"
#include "kernels/head/sampling_device.cuh"

#include <cuda_fp8.h>

#include <cmath>
#include <cstdint>
#include <stdexcept>

namespace qwengine::kernels {
namespace {

// D=128 full-head 1-D RoPE inverse frequencies for theta=1e7: 1 / 1e7^(2*i/128).
__device__ __constant__ double kDflashRopeInvFreq[64] = {
    1.00000000000000000e+00, 7.77365030238775789e-01, 6.04296390238132863e-01,
    4.69758881670649164e-01, 3.65174127254837722e-01, 2.83873596475875456e-01,
    2.20673406908458991e-01, 1.71543789634287902e-01, 1.33352143216332403e-01,
    1.03663292843769794e-01, 8.05842187761481865e-02, 6.26433536656885587e-02,
    4.86967525165863113e-02, 3.78551524925863012e-02, 2.94272717620928173e-02,
    2.28757320031839559e-02, 1.77827941003892293e-02, 1.38237222735789964e-02,
    1.07460782832131743e-02, 8.35362546957826163e-03, 6.49381631576211298e-03,
    5.04806571666747105e-03, 3.92418975848453627e-03, 3.05052789026702539e-03,
    2.37137370566165538e-03, 1.84342299240911056e-03, 1.43301257023696268e-03,
    1.11397385999480246e-03, 8.65964323360065387e-04, 6.73170382414498242e-04,
    5.23299114681494734e-04, 4.06794432108304740e-04, 3.16227766016837939e-04,
    2.45824406892019762e-04, 1.91095297497044048e-04, 1.48550801717277505e-04,
    1.15478198468945822e-04, 8.97687132447314224e-05, 6.97830584859866353e-05,
    5.42469093701132573e-05, 4.21696503428582224e-05, 3.27812115139345850e-05,
    2.54829674797934641e-05, 1.98095677855033870e-05, 1.53992652605949185e-05,
    1.19708503049572999e-05, 9.30572040929699043e-06, 7.23394162736674728e-06,
    5.62341325190349121e-06, 4.37144481261108992e-06, 3.39820832894255927e-06,
    2.64164832038609264e-06, 2.05352502645714607e-06, 1.59633854428794220e-06,
    1.24093776075171953e-06, 9.64661619911199141e-07, 7.49894209332455848e-07,
    5.82941534713607427e-07, 4.53158363760081793e-07, 3.52269465147310129e-07,
    2.73841963426436139e-07, 2.12875166179637264e-07, 1.65481709994318135e-07,
    1.28639694493697462e-07,
};

__device__ __forceinline__ void rope_sincos(std::int32_t pos, int pair, float& sine,
                                            float& cosine) {
    constexpr double kInvTwoPi = 1.59154943091895336e-01;
    constexpr double kTwoPi    = 6.28318530717958648e+00;
    const double angle         = static_cast<double>(pos) * kDflashRopeInvFreq[pair];
    const double turns         = angle * kInvTwoPi;
    const float reduced        = static_cast<float>(angle - nearbyint(turns) * kTwoPi);
    sincosf(reduced, &sine, &cosine);
}

__device__ __forceinline__ float df_warp_sum(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, off);
    }
    return v;
}

__device__ __forceinline__ float block_sum_256(float v, float* warp_smem) {
    v              = df_warp_sum(v);
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    if (lane == 0) warp_smem[warp] = v;
    __syncthreads();
    float tot = (lane < 8) ? warp_smem[lane] : 0.0f;
#pragma unroll
    for (int off = 4; off > 0; off >>= 1) {
        tot += __shfl_xor_sync(0xffffffffu, tot, off);
    }
    return __shfl_sync(0xffffffffu, tot, 0);
}

// ---------------------------------------------------------------------------
// 1. Target tap capture: mix[row_offset + out_t][0..2047] -> feat[out_t][slot*2048..]

__global__ void dflash_capture_tap_kernel(const __nv_bfloat16* __restrict__ mix,
                                          std::int32_t row_offset, std::int32_t slot,
                                          __nv_bfloat16* __restrict__ feat_out) {
    const int out_t = static_cast<int>(blockIdx.x);
    const int in_t  = row_offset + out_t;
    const int tid   = static_cast<int>(threadIdx.x);  // 0..255, 8 BF16/thread = 2048
    const auto* src = reinterpret_cast<const uint4*>(
        mix + static_cast<std::int64_t>(in_t) * kDflashHidden);
    auto* dst = reinterpret_cast<uint4*>(
        feat_out + static_cast<std::int64_t>(out_t) * (kDflashNumTaps * kDflashHidden) +
        static_cast<std::int64_t>(slot) * kDflashHidden);
    dst[tid] = src[tid];
}

// ---------------------------------------------------------------------------
// 2. Plain BF16 RMSNorm over [T][2048]

__global__ void dflash_rmsnorm_bf16_kernel(const __nv_bfloat16* __restrict__ x,
                                           const __nv_bfloat16* __restrict__ w, float eps,
                                           __nv_bfloat16* __restrict__ out) {
    const int t   = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);  // 0..255 -> 8 BF16 per thread
    __shared__ float smem[8];

    const uint4 xv = reinterpret_cast<const uint4*>(
        x + static_cast<std::int64_t>(t) * kDflashHidden)[tid];
    const uint4 wv = reinterpret_cast<const uint4*>(w)[tid];
    const auto* xb = reinterpret_cast<const __nv_bfloat16*>(&xv);
    const auto* wb = reinterpret_cast<const __nv_bfloat16*>(&wv);

    float vals[8];
    float ss = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        vals[i] = __bfloat162float(xb[i]);
        ss += vals[i] * vals[i];
    }
    const float rstd = rsqrtf(block_sum_256(ss, smem) * (1.0f / float(kDflashHidden)) + eps);

    uint4 ov;
    auto* ob = reinterpret_cast<__nv_bfloat16*>(&ov);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        ob[i] = __float2bfloat16(vals[i] * rstd * __bfloat162float(wb[i]));
    }
    reinterpret_cast<uint4*>(out + static_cast<std::int64_t>(t) * kDflashHidden)[tid] = ov;
}

// ---------------------------------------------------------------------------
// 3. Context KV ring write: K plain head RMSNorm + NeoX 1D RoPE + V copy

__global__ void dflash_context_kv_write_kernel(const __nv_bfloat16* __restrict__ kv_raw,
                                               const __nv_bfloat16* __restrict__ k_norm_w,
                                               const std::int32_t* __restrict__ pos0_dev,
                                               const std::int32_t* __restrict__ valid_count_dev,
                                               std::int32_t pos0_host, std::int32_t ring_mask,
                                               float eps, __nv_bfloat16* __restrict__ k_ring,
                                               __nv_bfloat16* __restrict__ v_ring) {
    const int t = static_cast<int>(blockIdx.x);
    if (valid_count_dev && t >= *valid_count_dev) return;

    const std::int32_t pos  = (pos0_dev ? *pos0_dev : pos0_host) + t;
    const std::int32_t slot = pos & ring_mask;
    const int head          = static_cast<int>(blockIdx.y);  // 0,1 = K heads; 2,3 = V heads
    const int tid           = static_cast<int>(threadIdx.x); // 0..63 (2 warps = 64 pairs)

    const __nv_bfloat16* row = kv_raw + static_cast<std::int64_t>(t) * (2 * kDflashKvDim);
    if (head >= kDflashKvHeads) {
        const int vh          = head - kDflashKvHeads;
        const __nv_bfloat16* src = row + kDflashKvDim + vh * kDflashHeadDim;
        __nv_bfloat16* dst       = v_ring + static_cast<std::int64_t>(slot) * kDflashKvDim +
                             vh * kDflashHeadDim;
        dst[tid]      = src[tid];
        dst[tid + 64] = src[tid + 64];
        return;
    }

    __shared__ float warp_ss[2];
    const __nv_bfloat16* src = row + head * kDflashHeadDim;
    const float x0           = __bfloat162float(src[tid]);
    const float x1           = __bfloat162float(src[tid + 64]);
    float ss                 = warp_sum(x0 * x0 + x1 * x1);
    const int lane           = tid & 31;
    const int warp           = tid >> 5;
    if (lane == 0) warp_ss[warp] = ss;
    __syncthreads();
    const float total_ss = warp_ss[0] + warp_ss[1];
    const float rstd     = rsqrtf(total_ss * (1.0f / float(kDflashHeadDim)) + eps);

    const float n0 = x0 * rstd * __bfloat162float(k_norm_w[tid]);
    const float n1 = x1 * rstd * __bfloat162float(k_norm_w[tid + 64]);
    float s, c;
    rope_sincos(pos, tid, s, c);

    __nv_bfloat16* dst = k_ring + static_cast<std::int64_t>(slot) * kDflashKvDim +
                         head * kDflashHeadDim;
    dst[tid]      = __float2bfloat16(n0 * c - n1 * s);
    dst[tid + 64] = __float2bfloat16(n1 * c + n0 * s);
}

// ---------------------------------------------------------------------------
// 4. Fused block embed + layer-0 input_layernorm + frontier update

__global__ void dflash_embed_block_kernel(const __nv_bfloat16* __restrict__ embed_table,
                                          const std::int32_t* __restrict__ anchor_dev,
                                          std::int32_t mask_token_id,
                                          const __nv_bfloat16* __restrict__ ln0_w, float eps,
                                          __nv_bfloat16* __restrict__ x_out,
                                          __nv_bfloat16* __restrict__ norm0_out,
                                          const std::int32_t* __restrict__ pos0_dev,
                                          const std::int32_t* __restrict__ add_count_dev,
                                          std::int32_t* __restrict__ frontier_out) {
    const int t   = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    if (t == 0 && tid == 0 && frontier_out != nullptr) {
        const std::int32_t p0  = pos0_dev ? *pos0_dev : 0;
        const std::int32_t add = add_count_dev ? *add_count_dev : 0;
        *frontier_out          = p0 + add;
    }

    __shared__ float smem[8];
    const std::int32_t tok = (t == 0) ? *anchor_dev : mask_token_id;
    const uint4 xv         = reinterpret_cast<const uint4*>(
        embed_table + static_cast<std::int64_t>(tok) * kDflashHidden)[tid];
    reinterpret_cast<uint4*>(x_out + static_cast<std::int64_t>(t) * kDflashHidden)[tid] = xv;

    const uint4 wv = reinterpret_cast<const uint4*>(ln0_w)[tid];
    const auto* xb = reinterpret_cast<const __nv_bfloat16*>(&xv);
    const auto* wb = reinterpret_cast<const __nv_bfloat16*>(&wv);
    float vals[8];
    float ss = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        vals[i] = __bfloat162float(xb[i]);
        ss += vals[i] * vals[i];
    }
    const float rstd = rsqrtf(block_sum_256(ss, smem) * (1.0f / float(kDflashHidden)) + eps);
    uint4 ov;
    auto* ob = reinterpret_cast<__nv_bfloat16*>(&ov);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        ob[i] = __float2bfloat16(vals[i] * rstd * __bfloat162float(wb[i]));
    }
    reinterpret_cast<uint4*>(norm0_out + static_cast<std::int64_t>(t) * kDflashHidden)[tid] = ov;
}

// ---------------------------------------------------------------------------
// 5. Dynamic grouped 2-tap convolution: prepare & fused finish+add+RMSNorm

__global__ void dflash_conv_prepare_kernel(const __nv_bfloat16* __restrict__ x,
                                           const __nv_bfloat16* __restrict__ proj_out,
                                           const __nv_bfloat16* __restrict__ base_kernel,
                                           __nv_bfloat16* __restrict__ y_out) {
    const int t   = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);  // 0..255, 8 contiguous channels in group g
    const int g   = tid >> 1;                       // group_size = 16 -> 2 threads per group

    const __nv_bfloat16* proj_row = proj_out + static_cast<std::int64_t>(t) * 512;
    const float d0                = __bfloat162float(proj_row[0 * kDflashConvGroups + g]);
    const float d1                = __bfloat162float(proj_row[1 * kDflashConvGroups + g]);

    const uint4 b0v = reinterpret_cast<const uint4*>(base_kernel + 0 * kDflashHidden)[tid];
    const uint4 b1v = reinterpret_cast<const uint4*>(base_kernel + 1 * kDflashHidden)[tid];
    const uint4 x0v = reinterpret_cast<const uint4*>(
        x + static_cast<std::int64_t>(t) * kDflashHidden)[tid];
    const auto* b0 = reinterpret_cast<const __nv_bfloat16*>(&b0v);
    const auto* b1 = reinterpret_cast<const __nv_bfloat16*>(&b1v);
    const auto* x0 = reinterpret_cast<const __nv_bfloat16*>(&x0v);

    uint4 x1v{};
    const auto* x1 = reinterpret_cast<const __nv_bfloat16*>(&x1v);
    if (t >= 1) {
        x1v = reinterpret_cast<const uint4*>(
            x + static_cast<std::int64_t>(t - 1) * kDflashHidden)[tid];
    }

    uint4 ov;
    auto* ob = reinterpret_cast<__nv_bfloat16*>(&ov);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        float acc = (__bfloat162float(b0[i]) + d0) * __bfloat162float(x0[i]);
        if (t >= 1) acc += (__bfloat162float(b1[i]) + d1) * __bfloat162float(x1[i]);
        ob[i] = __float2bfloat16(acc);
    }
    reinterpret_cast<uint4*>(y_out + static_cast<std::int64_t>(t) * kDflashHidden)[tid] = ov;
}

__global__ void dflash_conv_finish_add_rmsnorm_kernel(
    const __nv_bfloat16* __restrict__ sub_out, const __nv_bfloat16* __restrict__ proj_out,
    const __nv_bfloat16* __restrict__ base_kernel, __nv_bfloat16* __restrict__ residual_inout,
    const __nv_bfloat16* __restrict__ norm_w, std::int32_t norm_start_row, float eps,
    __nv_bfloat16* __restrict__ norm_out) {
    const int t   = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int g   = tid >> 1;
    __shared__ float smem[8];

    const __nv_bfloat16* proj_row = proj_out + static_cast<std::int64_t>(t) * 512;
    const float d0                = __bfloat162float(proj_row[2 * kDflashConvGroups + g]);
    const float d1                = __bfloat162float(proj_row[3 * kDflashConvGroups + g]);

    const uint4 b0v = reinterpret_cast<const uint4*>(base_kernel + 2 * kDflashHidden)[tid];
    const uint4 b1v = reinterpret_cast<const uint4*>(base_kernel + 3 * kDflashHidden)[tid];
    const uint4 x0v = reinterpret_cast<const uint4*>(
        sub_out + static_cast<std::int64_t>(t) * kDflashHidden)[tid];
    const uint4 rv = reinterpret_cast<const uint4*>(
        residual_inout + static_cast<std::int64_t>(t) * kDflashHidden)[tid];
    const auto* b0 = reinterpret_cast<const __nv_bfloat16*>(&b0v);
    const auto* b1 = reinterpret_cast<const __nv_bfloat16*>(&b1v);
    const auto* x0 = reinterpret_cast<const __nv_bfloat16*>(&x0v);
    const auto* rb = reinterpret_cast<const __nv_bfloat16*>(&rv);

    uint4 x1v{};
    const auto* x1 = reinterpret_cast<const __nv_bfloat16*>(&x1v);
    if (t >= 1) {
        x1v = reinterpret_cast<const uint4*>(
            sub_out + static_cast<std::int64_t>(t - 1) * kDflashHidden)[tid];
    }

    float svals[8];
    float ss = 0.0f;
    uint4 rnewv;
    auto* rnewb = reinterpret_cast<__nv_bfloat16*>(&rnewv);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        float acc = (__bfloat162float(b0[i]) + d0) * __bfloat162float(x0[i]);
        if (t >= 1) acc += (__bfloat162float(b1[i]) + d1) * __bfloat162float(x1[i]);
        // Round conv output to BF16 before residual add to match SGLang reference.
        const float conv_bf16 = __bfloat162float(__float2bfloat16(acc));
        const float sum       = conv_bf16 + __bfloat162float(rb[i]);
        const __nv_bfloat16 sb = __float2bfloat16(sum);
        rnewb[i]              = sb;
        // Match plain RMSNorm reading the BF16 residual tensor.
        svals[i]              = __bfloat162float(sb);
        ss += svals[i] * svals[i];
    }
    reinterpret_cast<uint4*>(residual_inout + static_cast<std::int64_t>(t) * kDflashHidden)[tid] =
        rnewv;

    if (t < norm_start_row) return;
    const float rstd = rsqrtf(block_sum_256(ss, smem) * (1.0f / float(kDflashHidden)) + eps);
    const uint4 wv   = reinterpret_cast<const uint4*>(norm_w)[tid];
    const auto* wb   = reinterpret_cast<const __nv_bfloat16*>(&wv);
    uint4 nov;
    auto* nob = reinterpret_cast<__nv_bfloat16*>(&nov);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        nob[i] = __float2bfloat16(svals[i] * rstd * __bfloat162float(wb[i]));
    }
    reinterpret_cast<uint4*>(
        norm_out + static_cast<std::int64_t>(t - norm_start_row) * kDflashHidden)[tid] = nov;
}

// ---------------------------------------------------------------------------
// 6. Block Q/K head RMSNorm + NeoX 1D RoPE + V split

__global__ void dflash_qk_norm_rope_kernel(const __nv_bfloat16* __restrict__ qkv,
                                           const __nv_bfloat16* __restrict__ q_norm_w,
                                           const __nv_bfloat16* __restrict__ k_norm_w,
                                           const std::int32_t* __restrict__ frontier_dev, float eps,
                                           __nv_bfloat16* __restrict__ q_out,
                                           __nv_bfloat16* __restrict__ k_out,
                                           __nv_bfloat16* __restrict__ v_out) {
    const int t    = static_cast<int>(blockIdx.x);
    const int head = static_cast<int>(blockIdx.y);  // 0..15: Q, 16..17: K, 18..19: V
    const int tid  = static_cast<int>(threadIdx.x); // 0..63
    const __nv_bfloat16* row =
        qkv + static_cast<std::int64_t>(t) * (kDflashHidden + 2 * kDflashKvDim);

    if (head >= kDflashQHeads + kDflashKvHeads) {
        const int vh             = head - (kDflashQHeads + kDflashKvHeads);
        const __nv_bfloat16* src = row + kDflashHidden + kDflashKvDim + vh * kDflashHeadDim;
        __nv_bfloat16* dst       = v_out + static_cast<std::int64_t>(t) * kDflashKvDim +
                             vh * kDflashHeadDim;
        dst[tid]      = src[tid];
        dst[tid + 64] = src[tid + 64];
        return;
    }

    __shared__ float warp_ss[2];
    const bool is_q          = head < kDflashQHeads;
    const __nv_bfloat16* src = is_q ? (row + head * kDflashHeadDim)
                                    : (row + kDflashHidden + (head - kDflashQHeads) * kDflashHeadDim);
    const __nv_bfloat16* nw  = is_q ? q_norm_w : k_norm_w;

    const float x0 = __bfloat162float(src[tid]);
    const float x1 = __bfloat162float(src[tid + 64]);
    float ss       = warp_sum(x0 * x0 + x1 * x1);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    if (lane == 0) warp_ss[warp] = ss;
    __syncthreads();
    const float rstd = rsqrtf((warp_ss[0] + warp_ss[1]) * (1.0f / float(kDflashHeadDim)) + eps);

    const float n0 = x0 * rstd * __bfloat162float(nw[tid]);
    const float n1 = x1 * rstd * __bfloat162float(nw[tid + 64]);
    float s, c;
    rope_sincos(*frontier_dev + t, tid, s, c);

    __nv_bfloat16* dst =
        is_q ? (q_out + static_cast<std::int64_t>(t) * kDflashHidden + head * kDflashHeadDim)
             : (k_out + static_cast<std::int64_t>(t) * kDflashKvDim +
                (head - kDflashQHeads) * kDflashHeadDim);
    dst[tid]      = __float2bfloat16(n0 * c - n1 * s);
    dst[tid + 64] = __float2bfloat16(n1 * c + n0 * s);
}

// ---------------------------------------------------------------------------
// 7. Split-K Causal Sliding-Window GQA Attention (16 Q / 2 KV, GQA=8, D=128)
// Tensor-Core (BF16 m16n8k16) split-K sliding-window attention for DFlash2.
// Grid: (kDflashAttnSplits=32, kDflashKvHeads=2, 2) = 128 CTAs (1 wave on 170 SMs).
// Block: 2 warps (64 threads); warp w owns 2 block queries (q_half*4 + 2w, +2w+1) x all 8 GQA
// query heads = 16 contiguous MMA rows kept in registers. S->P maps directly from the m16n8k16
// D-fragment to the A-fragment in registers with zero SMEM round-trip for Q, S, P, or O.

constexpr int kAttnTileKeys   = 16;
constexpr int kAttnSmemStride = kDflashHeadDim + 8;  // 272 B rows avoid ldmatrix bank conflicts

__device__ __forceinline__ void df_cp_async16_z(void* smem_dst, const void* gmem_src, int bytes) {
    const unsigned addr = static_cast<unsigned>(__cvta_generic_to_shared(smem_dst));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                 : : "r"(addr), "l"(gmem_src), "r"(bytes));
}

__device__ __forceinline__ float df_exp2(float x) {
    float y;
    asm("ex2.approx.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

__device__ __forceinline__ unsigned df_pack_bf2(float lo, float hi) {
    const __nv_bfloat162 v = __floats2bfloat162_rn(lo, hi);
    return *reinterpret_cast<const unsigned*>(&v);
}

__launch_bounds__(64, 4) __global__
    void dflash_swa_split_kernel(const __nv_bfloat16* __restrict__ q,
                                 const __nv_bfloat16* __restrict__ k_block,
                                 const __nv_bfloat16* __restrict__ v_block,
                                 const __nv_bfloat16* __restrict__ k_ring,
                                 const __nv_bfloat16* __restrict__ v_ring,
                                 const std::int32_t* __restrict__ frontier_dev, std::int32_t B,
                                 std::int32_t sliding_window, std::int32_t ring_mask,
                                 bool is_causal, float* __restrict__ split_ws) {
    const int split_id = static_cast<int>(blockIdx.x);   // 0..31
    const int kv_h     = static_cast<int>(blockIdx.y);   // 0..1
    const int q_half   = static_cast<int>(blockIdx.z);   // 0..1 (4 block queries per CTA)
    const int tid      = static_cast<int>(threadIdx.x);  // 0..63
    const int warp     = tid >> 5;                       // 0..1 (2 block queries x 8 Q heads = 16 rows)
    const int lane     = tid & 31;
    const int g        = lane >> 2;  // 0..7 (Q head within kv_h group)
    const int c        = lane & 3;   // 0..3 (pair index)

    const int q_base = q_half * 4;
    if (q_base >= B) return;
    const int q0 = q_base + warp * 2;
    const int q1 = q0 + 1;
    const bool has_q0 = q0 < B;
    const bool has_q1 = q1 < B;
    const int qh = kv_h * 8 + g;

    const std::int32_t frontier = *frontier_dev;
    const std::int32_t lo_all   = max(0, frontier - (sliding_window - 1));
    const std::int32_t hi_all   = frontier + B - 1;
    const std::int32_t total_k  = hi_all - lo_all + 1;
    const std::int32_t per      = (total_k + kDflashAttnSplits - 1) / kDflashAttnSplits;
    const std::int32_t k_begin  = lo_all + split_id * per;
    const std::int32_t k_end    = min(hi_all + 1, k_begin + per);

    auto out_ptr = [&](int qi) -> float* {
        return split_ws +
               ((static_cast<std::int64_t>(qi) * kDflashQHeads + qh) * kDflashAttnSplits +
                split_id) *
                   kDflashAttnSplitStride;
    };

    if (k_begin >= k_end) {
        if (c == 0) {
            if (has_q0) {
                float* p0 = out_ptr(q0);
                p0[kDflashHeadDim]     = -INFINITY;
                p0[kDflashHeadDim + 1] = 0.0f;
            }
            if (has_q1) {
                float* p1 = out_ptr(q1);
                p1[kDflashHeadDim]     = -INFINITY;
                p1[kDflashHeadDim + 1] = 0.0f;
            }
        }
        return;
    }

    // Load 16 Q rows (rows 0..7 = q0, rows 8..15 = q1) directly into m16n8k16 A-fragments.
    unsigned qa[8][4];
    const auto* qp0 = has_q0
        ? reinterpret_cast<const unsigned*>(
              q + (static_cast<std::int64_t>(q0) * kDflashQHeads + qh) * kDflashHeadDim)
        : nullptr;
    const auto* qp1 = has_q1
        ? reinterpret_cast<const unsigned*>(
              q + (static_cast<std::int64_t>(q1) * kDflashQHeads + qh) * kDflashHeadDim)
        : nullptr;
#pragma unroll
    for (int ks = 0; ks < 8; ++ks) {
        const int col = ks * 8 + c;  // in bf16x2 words
        qa[ks][0] = has_q0 ? qp0[col] : 0u;
        qa[ks][1] = has_q1 ? qp1[col] : 0u;
        qa[ks][2] = has_q0 ? qp0[col + 4] : 0u;
        qa[ks][3] = has_q1 ? qp1[col + 4] : 0u;
    }

    const std::int32_t pq0 = frontier + q0;
    const std::int32_t pq1 = frontier + q1;
    const std::int32_t lo0 = max(0, pq0 - (sliding_window - 1));
    const std::int32_t hi0 = is_causal ? pq0 : (frontier + B - 1);
    const std::int32_t lo1 = max(0, pq1 - (sliding_window - 1));
    const std::int32_t hi1 = is_causal ? pq1 : (frontier + B - 1);

    constexpr float kScaleLog2 = 0.08838834764831844f * 1.4426950408889634f;
    constexpr float kLn2       = 0.6931471805599453f;

    float o[16][4] = {};
    float m0 = -INFINITY, l0 = 0.0f;
    float m1 = -INFINITY, l1 = 0.0f;

    __shared__ alignas(16) __nv_bfloat16 s_k[2][kAttnTileKeys * kAttnSmemStride];
    __shared__ alignas(16) __nv_bfloat16 s_v[2][kAttnTileKeys * kAttnSmemStride];

    const int load_r0  = tid >> 4;        // 0..3
    const int load_dim = (tid & 15) * 8;  // 0, 8, ..., 120
    auto issue_tile = [&](int stage, std::int32_t p0) {
        const int count = min(kAttnTileKeys, k_end - p0);
#pragma unroll
        for (int it = 0; it < 4; ++it) {
            const int tk = load_r0 + it * 4;
            const bool ok = tk < count;
            const std::int32_t p = p0 + (ok ? tk : 0);
            const __nv_bfloat16* kp;
            const __nv_bfloat16* vp;
            if (p < frontier) {
                const std::int32_t slot = p & ring_mask;
                kp = k_ring + static_cast<std::int64_t>(slot) * kDflashKvDim +
                     kv_h * kDflashHeadDim + load_dim;
                vp = v_ring + static_cast<std::int64_t>(slot) * kDflashKvDim +
                     kv_h * kDflashHeadDim + load_dim;
            } else {
                const std::int32_t b = p - frontier;
                kp = k_block + static_cast<std::int64_t>(b) * kDflashKvDim +
                     kv_h * kDflashHeadDim + load_dim;
                vp = v_block + static_cast<std::int64_t>(b) * kDflashKvDim +
                     kv_h * kDflashHeadDim + load_dim;
            }
            df_cp_async16_z(s_k[stage] + tk * kAttnSmemStride + load_dim, kp, ok ? 16 : 0);
            df_cp_async16_z(s_v[stage] + tk * kAttnSmemStride + load_dim, vp, ok ? 16 : 0);
        }
        asm volatile("cp.async.commit_group;\n");
    };

    const int num_tiles = (k_end - k_begin + kAttnTileKeys - 1) / kAttnTileKeys;
    issue_tile(0, k_begin);
    for (int t = 0; t < num_tiles; ++t) {
        const int stage       = t & 1;
        const std::int32_t p0 = k_begin + t * kAttnTileKeys;
        if (t + 1 < num_tiles) {
            issue_tile(stage ^ 1, p0 + kAttnTileKeys);
            asm volatile("cp.async.wait_group 1;\n");
        } else {
            asm volatile("cp.async.wait_group 0;\n");
        }
        __syncthreads();

        if (has_q0) {
            const __nv_bfloat16* sk = s_k[stage];
            const __nv_bfloat16* sv = s_v[stage];

            // QK^T: [16 x 128] * [16 x 128]^T -> [16 x 16] via 16 bf16 m16n8k16 MMAs.
            float s00 = 0.f, s01 = 0.f, s02 = 0.f, s03 = 0.f;
            float s10 = 0.f, s11 = 0.f, s12 = 0.f, s13 = 0.f;
            const int k_row = (lane & 7) + ((lane >> 4) << 3);
            const int k_sub = ((lane >> 3) & 1) * 8;
#pragma unroll
            for (int ks = 0; ks < 8; ++ks) {
                unsigned b0, b1, b2, b3;
                ldmatrix_x4(b0, b1, b2, b3, smem_addr(sk + k_row * kAttnSmemStride + ks * 16 + k_sub));
                mma_bf16(s00, s01, s02, s03, qa[ks][0], qa[ks][1], qa[ks][2], qa[ks][3], b0, b1);
                mma_bf16(s10, s11, s12, s13, qa[ks][0], qa[ks][1], qa[ks][2], qa[ks][3], b2, b3);
            }

            // Mask causal + sliding window + tile end; apply scale * log2(e).
            const int count = min(kAttnTileKeys, k_end - p0);
            const int k0a = 2 * c, k0b = 2 * c + 1;
            const int k1a = 8 + 2 * c, k1b = 9 + 2 * c;
            const int p0a = p0 + k0a, p0b = p0 + k0b;
            const int p1a = p0 + k1a, p1b = p0 + k1b;
            auto mask_s = [&](float v, int k_off, int pos, int lo, int hi) {
                return (k_off < count && pos >= lo && pos <= hi) ? (v * kScaleLog2) : -INFINITY;
            };
            s00 = mask_s(s00, k0a, p0a, lo0, hi0);
            s01 = mask_s(s01, k0b, p0b, lo0, hi0);
            s10 = mask_s(s10, k1a, p1a, lo0, hi0);
            s11 = mask_s(s11, k1b, p1b, lo0, hi0);
            s02 = has_q1 ? mask_s(s02, k0a, p0a, lo1, hi1) : -INFINITY;
            s03 = has_q1 ? mask_s(s03, k0b, p0b, lo1, hi1) : -INFINITY;
            s12 = has_q1 ? mask_s(s12, k1a, p1a, lo1, hi1) : -INFINITY;
            s13 = has_q1 ? mask_s(s13, k1b, p1b, lo1, hi1) : -INFINITY;

            // In-register 4-lane row softmax (zero SMEM, 2 shuffles per row).
            float tm0 = fmaxf(fmaxf(s00, s01), fmaxf(s10, s11));
            tm0 = fmaxf(tm0, __shfl_xor_sync(0xffffffffu, tm0, 1, 4));
            tm0 = fmaxf(tm0, __shfl_xor_sync(0xffffffffu, tm0, 2, 4));
            const float mn0 = fmaxf(m0, tm0);
            const float a0  = (m0 == -INFINITY) ? 0.0f : df_exp2(m0 - mn0);
            const float p00 = (s00 == -INFINITY) ? 0.0f : df_exp2(s00 - mn0);
            const float p01 = (s01 == -INFINITY) ? 0.0f : df_exp2(s01 - mn0);
            const float p10 = (s10 == -INFINITY) ? 0.0f : df_exp2(s10 - mn0);
            const float p11 = (s11 == -INFINITY) ? 0.0f : df_exp2(s11 - mn0);
            float ws0 = (p00 + p01) + (p10 + p11);
            ws0 += __shfl_xor_sync(0xffffffffu, ws0, 1, 4);
            ws0 += __shfl_xor_sync(0xffffffffu, ws0, 2, 4);
            l0 = fmaf(l0, a0, ws0);
            m0 = mn0;

            float tm1 = fmaxf(fmaxf(s02, s03), fmaxf(s12, s13));
            tm1 = fmaxf(tm1, __shfl_xor_sync(0xffffffffu, tm1, 1, 4));
            tm1 = fmaxf(tm1, __shfl_xor_sync(0xffffffffu, tm1, 2, 4));
            const float mn1 = fmaxf(m1, tm1);
            const float a1  = (m1 == -INFINITY) ? 0.0f : df_exp2(m1 - mn1);
            const float p02 = (s02 == -INFINITY) ? 0.0f : df_exp2(s02 - mn1);
            const float p03 = (s03 == -INFINITY) ? 0.0f : df_exp2(s03 - mn1);
            const float p12 = (s12 == -INFINITY) ? 0.0f : df_exp2(s12 - mn1);
            const float p13 = (s13 == -INFINITY) ? 0.0f : df_exp2(s13 - mn1);
            float ws1 = (p02 + p03) + (p12 + p13);
            ws1 += __shfl_xor_sync(0xffffffffu, ws1, 1, 4);
            ws1 += __shfl_xor_sync(0xffffffffu, ws1, 2, 4);
            l1 = fmaf(l1, a1, ws1);
            m1 = mn1;

            // Pack P straight into m16n8k16 A-fragment layout (matches D-fragment layout exactly).
            const unsigned pa0 = df_pack_bf2(p00, p01);
            const unsigned pa1 = df_pack_bf2(p02, p03);
            const unsigned pa2 = df_pack_bf2(p10, p11);
            const unsigned pa3 = df_pack_bf2(p12, p13);

            const int vk = (lane & 7) + (((lane >> 3) & 1) << 3);
            const int vd_sub = (lane >> 4) << 3;
#pragma unroll
            for (int np = 0; np < 8; ++np) {
                o[2 * np][0] *= a0;     o[2 * np][1] *= a0;
                o[2 * np][2] *= a1;     o[2 * np][3] *= a1;
                o[2 * np + 1][0] *= a0; o[2 * np + 1][1] *= a0;
                o[2 * np + 1][2] *= a1; o[2 * np + 1][3] *= a1;
                unsigned b0, b1, b2, b3;
                ldmatrix_x4_t(b0, b1, b2, b3,
                              smem_addr(sv + vk * kAttnSmemStride + np * 16 + vd_sub));
                mma_bf16(o[2 * np][0], o[2 * np][1], o[2 * np][2], o[2 * np][3],
                         pa0, pa1, pa2, pa3, b0, b1);
                mma_bf16(o[2 * np + 1][0], o[2 * np + 1][1], o[2 * np + 1][2], o[2 * np + 1][3],
                         pa0, pa1, pa2, pa3, b2, b3);
            }
        }
        __syncthreads();
    }

    if (has_q0) {
        float* p0 = out_ptr(q0);
#pragma unroll
        for (int nt = 0; nt < 16; ++nt) {
            *reinterpret_cast<float2*>(p0 + nt * 8 + 2 * c) = make_float2(o[nt][0], o[nt][1]);
        }
        if (c == 0) {
            p0[kDflashHeadDim]     = (m0 == -INFINITY) ? -INFINITY : (m0 * kLn2);
            p0[kDflashHeadDim + 1] = l0;
        }
    }
    if (has_q1) {
        float* p1 = out_ptr(q1);
#pragma unroll
        for (int nt = 0; nt < 16; ++nt) {
            *reinterpret_cast<float2*>(p1 + nt * 8 + 2 * c) = make_float2(o[nt][2], o[nt][3]);
        }
        if (c == 0) {
            p1[kDflashHeadDim]     = (m1 == -INFINITY) ? -INFINITY : (m1 * kLn2);
            p1[kDflashHeadDim + 1] = l1;
        }
    }
}

__launch_bounds__(128, 4) __global__
    void dflash_swa_merge_kernel(const float* __restrict__ split_ws,
                                 __nv_bfloat16* __restrict__ attn_out) {
    static_assert(kDflashAttnSplits == 32);
    __shared__ float s_w[kDflashAttnSplits];
    __shared__ unsigned s_active;
    __shared__ float s_inv_l;
    __shared__ float4 s_part[3][32];  // warps 1..3 reduce into warp 0

    const int qh    = static_cast<int>(blockIdx.x);       // 0..15
    const int q_idx = static_cast<int>(blockIdx.y);       // 0..B-1
    const int tid   = static_cast<int>(threadIdx.x);      // 0..127
    const int warp  = tid >> 5;                           // 0..3 (8 splits per warp)
    const int lane  = tid & 31;                           // 0..31 (4 dims per lane)

    const float* base =
        split_ws + (static_cast<std::int64_t>(q_idx) * kDflashQHeads + qh) * kDflashAttnSplits *
                       kDflashAttnSplitStride;

    if (warp == 0) {
        const float* my_p = base + lane * kDflashAttnSplitStride;
        const float my_m  = my_p[kDflashHeadDim];
        const float my_l  = my_p[kDflashHeadDim + 1];
        const float m_max = warp_max(my_l > 0.0f ? my_m : -INFINITY);
        const float my_w  = (my_l > 0.0f) ? __expf(my_m - m_max) : 0.0f;
        const float l_tot = df_warp_sum(my_l * my_w);
        const unsigned am = __ballot_sync(0xffffffffu, my_l > 0.0f);
        s_w[lane]         = my_w;
        if (lane == 0) {
            s_active = am;
            s_inv_l  = 1.0f / l_tot;
        }
    }
    __syncthreads();

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    unsigned m = (s_active >> (warp * 8)) & 0xffu;
    const int s0 = warp * 8;
    while (m) {
        const int bit = __ffs(m) - 1;
        m &= m - 1;
        const int s    = s0 + bit;
        const float w  = s_w[s];
        const float4 v = *reinterpret_cast<const float4*>(base + s * kDflashAttnSplitStride + lane * 4);
        acc0 = fmaf(v.x, w, acc0);
        acc1 = fmaf(v.y, w, acc1);
        acc2 = fmaf(v.z, w, acc2);
        acc3 = fmaf(v.w, w, acc3);
    }

    if (warp > 0) {
        s_part[warp - 1][lane] = make_float4(acc0, acc1, acc2, acc3);
    }
    __syncthreads();
    if (warp == 0) {
#pragma unroll
        for (int p = 0; p < 3; ++p) {
            const float4 pv = s_part[p][lane];
            acc0 += pv.x;
            acc1 += pv.y;
            acc2 += pv.z;
            acc3 += pv.w;
        }
        const float inv_l = s_inv_l;
        uint2 ov;
        auto* ob = reinterpret_cast<__nv_bfloat16*>(&ov);
        ob[0]    = __float2bfloat16(acc0 * inv_l);
        ob[1]    = __float2bfloat16(acc1 * inv_l);
        ob[2]    = __float2bfloat16(acc2 * inv_l);
        ob[3]    = __float2bfloat16(acc3 * inv_l);
        *reinterpret_cast<uint2*>(
            attn_out + (static_cast<std::int64_t>(q_idx) * kDflashQHeads + qh) * kDflashHeadDim +
            lane * 4) = ov;
    }
}

// ---------------------------------------------------------------------------
// 8. Exact 2-stage top-16 extraction via 32-lane descending bitonic merge

__device__ __forceinline__ unsigned long long warp_sort32_desc(unsigned long long v, int lane) {
#pragma unroll
    for (int size = 2; size <= 32; size <<= 1) {
        const bool asc = ((lane & size) != 0);
#pragma unroll
        for (int stride = size >> 1; stride > 0; stride >>= 1) {
            const unsigned long long o = __shfl_xor_sync(0xffffffffu, v, stride);
            const bool lo_lane         = ((lane & stride) == 0);
            const bool take_max        = (lo_lane != asc);
            v                          = take_max ? (v > o ? v : o) : (v < o ? v : o);
        }
    }
    return v;
}

// Merge 16 incoming keys (held in lanes 0..15) into sorted top16 (held in lanes 0..15).
__device__ __forceinline__ unsigned long long warp_merge_top16(unsigned long long top16,
                                                               unsigned long long in16, int lane) {
    const unsigned long long from_lo = __shfl_xor_sync(0xffffffffu, in16, 16);
    const unsigned long long v       = (lane < 16) ? top16 : from_lo;
    return warp_sort32_desc(v, lane);
}

__launch_bounds__(256) __global__
    void dflash_topk16_stage1_kernel(const float* __restrict__ logits, std::int32_t vocab,
                                     unsigned long long* __restrict__ tile_ws) {
    const int tile = static_cast<int>(blockIdx.x);  // 0..kDflashTopkTiles-1
    const int row  = static_cast<int>(blockIdx.y);  // 0..rows-1
    const int warp = static_cast<int>(threadIdx.x) >> 5;  // 0..7
    const int lane = static_cast<int>(threadIdx.x) & 31;

    const float* row_ptr = logits + static_cast<std::int64_t>(row) * vocab;
    const int tile_len   = (vocab + kDflashTopkTiles - 1) / kDflashTopkTiles;
    const int t_begin    = tile * tile_len;
    const int t_end      = min(vocab, t_begin + tile_len);

    // Each warp scans strided 32-element chunks of [t_begin, t_end).
    unsigned long long top16 = 0ull;  // lanes 0..15 hold sorted top-16
    for (int base = t_begin + warp * 32; base < t_end; base += 256) {
        const int v                  = base + lane;
        const unsigned long long key = (v < t_end) ? score_id_order_key(row_ptr[v], v) : 0ull;
        const unsigned long long thresh = __shfl_sync(0xffffffffu, top16, 15);
        if (__any_sync(0xffffffffu, key > thresh)) {
            // Merge lower 16 incoming keys (lanes 0..15)
            const bool any_lo = (__ballot_sync(0xffffffffu, key > thresh) & 0xFFFFu) != 0u;
            if (any_lo) top16 = warp_merge_top16(top16, key, lane);
            // Merge upper 16 incoming keys (lanes 16..31)
            const unsigned long long hi_key = __shfl_xor_sync(0xffffffffu, key, 16);
            const unsigned long long thresh2 = __shfl_sync(0xffffffffu, top16, 15);
            const bool any_hi = (__ballot_sync(0xffffffffu, hi_key > thresh2) & 0xFFFFu) != 0u;
            if (any_hi) top16 = warp_merge_top16(top16, hi_key, lane);
        }
    }

    // Reduce 8 warps' top-16 into 1 tile top-16 in shared memory.
    __shared__ unsigned long long smem[8][16];
    if (lane < 16) smem[warp][lane] = top16;
    __syncthreads();

    if (warp == 0) {
        unsigned long long merged = (lane < 16) ? smem[0][lane] : 0ull;
#pragma unroll
        for (int w = 1; w < 8; ++w) {
            const unsigned long long cand = (lane < 16) ? smem[w][lane] : 0ull;
            merged                        = warp_merge_top16(merged, cand, lane);
        }
        if (lane < 16) {
            tile_ws[(static_cast<std::int64_t>(row) * kDflashTopkTiles + tile) *
                        kDflashSelectorTopK +
                    lane] = merged;
        }
    }
}

__launch_bounds__(256) __global__
    void dflash_topk16_stage2_kernel(const unsigned long long* __restrict__ tile_ws,
                                     const std::int32_t* __restrict__ id_map,
                                     const float* __restrict__ supp_logits,
                                     const std::int32_t* __restrict__ supp_ids,
                                     const std::int32_t* __restrict__ supp_count_dev,
                                     float* __restrict__ out_vals,
                                     std::int32_t* __restrict__ out_ids) {
    const int row  = static_cast<int>(blockIdx.x);
    const int warp = static_cast<int>(threadIdx.x) >> 5;  // 0..7, each warp reduces 8 tiles
    const int lane = static_cast<int>(threadIdx.x) & 31;

    const unsigned long long* row_tiles =
        tile_ws + static_cast<std::int64_t>(row) * kDflashTopkTiles * kDflashSelectorTopK;

    unsigned long long top16 = 0ull;
    for (int t = warp; t < kDflashTopkTiles; t += 8) {
        const unsigned long long cand =
            (lane < 16) ? row_tiles[t * kDflashSelectorTopK + lane] : 0ull;
        top16 = warp_merge_top16(top16, cand, lane);
    }

    __shared__ unsigned long long smem[8][16];
    if (lane < 16) smem[warp][lane] = top16;
    __syncthreads();

    unsigned long long merged = 0ull;
    if (warp == 0) {
        merged = (lane < 16) ? smem[0][lane] : 0ull;
#pragma unroll
        for (int w = 1; w < 8; ++w) {
            const unsigned long long cand = (lane < 16) ? smem[w][lane] : 0ull;
            merged                        = warp_merge_top16(merged, cand, lane);
        }
        if (id_map && lane < 16 && merged != 0ull) {
            const int local_id = id_from_order_key(merged);
            const float score  = score_from_order_key(merged);
            merged             = score_id_order_key(score, id_map[local_id]);
        }
        if (id_map) {
            // Re-sort in global token-id tie-break order in case id_map is non-monotonic.
            merged = warp_merge_top16(merged, 0ull, lane);
        }
    }

    if (supp_logits != nullptr && supp_ids != nullptr && supp_count_dev != nullptr) {
        const int n_supp = min(*supp_count_dev, kDflashMaxSupplement);
        if (n_supp > 0) {
            const float* srow          = supp_logits + static_cast<std::int64_t>(row) * kDflashMaxSupplement;
            unsigned long long stop16  = 0ull;
            for (int base = warp * 32; base < n_supp; base += 256) {
                const int j = base + lane;
                const unsigned long long key =
                    (j < n_supp) ? score_id_order_key(srow[j], supp_ids[j]) : 0ull;
                const unsigned long long thresh = __shfl_sync(0xffffffffu, stop16, 15);
                if (__any_sync(0xffffffffu, key > thresh)) {
                    const bool any_lo = (__ballot_sync(0xffffffffu, key > thresh) & 0xFFFFu) != 0u;
                    if (any_lo) stop16 = warp_merge_top16(stop16, key, lane);
                    const unsigned long long hi_key = __shfl_xor_sync(0xffffffffu, key, 16);
                    const unsigned long long thresh2 = __shfl_sync(0xffffffffu, stop16, 15);
                    const bool any_hi =
                        (__ballot_sync(0xffffffffu, hi_key > thresh2) & 0xFFFFu) != 0u;
                    if (any_hi) stop16 = warp_merge_top16(stop16, hi_key, lane);
                }
            }
            __syncthreads();
            if (lane < 16) smem[warp][lane] = stop16;
            __syncthreads();
            if (warp == 0) {
#pragma unroll
                for (int w = 0; w < 8; ++w) {
                    const unsigned long long cand = (lane < 16) ? smem[w][lane] : 0ull;
                    merged                        = warp_merge_top16(merged, cand, lane);
                }
            }
        }
    }

    if (warp == 0 && lane < 16) {
        out_vals[row * kDflashSelectorTopK + lane] = score_from_order_key(merged);
        out_ids[row * kDflashSelectorTopK + lane]  = id_from_order_key(merged);
    }
}

// ---------------------------------------------------------------------------
// 8b. Supplement row scorer (<= 512 out-of-draft-vocab rows of full lm_head)

template <int MaxRows>
__launch_bounds__(128) __global__
    void dflash_score_supplement_fp8_kernel(const __nv_bfloat16* __restrict__ x, std::int32_t rows,
                                            const std::uint8_t* __restrict__ lm_codes,
                                            const __nv_bfloat16* __restrict__ lm_scales,
                                            const std::int32_t* __restrict__ supp_ids,
                                            const std::int32_t* __restrict__ supp_count_dev,
                                            float* __restrict__ supp_logits) {
    const int n_supp = min(*supp_count_dev, kDflashMaxSupplement);
    const int warp   = static_cast<int>(threadIdx.x) >> 5;  // 0..3
    const int lane   = static_cast<int>(threadIdx.x) & 31;
    const int r      = static_cast<int>(blockIdx.x) * 4 + warp;
    if (r >= n_supp) return;

    const std::int32_t tok   = supp_ids[r];
    const std::uint8_t* wrow = lm_codes + static_cast<std::int64_t>(tok) * kDflashHidden;
    const float scale        = __bfloat162float(lm_scales[tok]);

    float acc[MaxRows];
#pragma unroll
    for (int s = 0; s < MaxRows; ++s) acc[s] = 0.0f;

    // K = 2048 = 4 chunks * 32 lanes * 16 elements/lane.
    for (int c = 0; c < 4; ++c) {
        const int col = (c * 32 + lane) * 16;
        const uint4 wq = *reinterpret_cast<const uint4*>(wrow + col);
        const std::uint32_t words[4] = {wq.x, wq.y, wq.z, wq.w};
        float wf[16];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float4 f = float4_from_e4m3x4(words[i]);
            wf[4 * i + 0] = f.x;
            wf[4 * i + 1] = f.y;
            wf[4 * i + 2] = f.z;
            wf[4 * i + 3] = f.w;
        }
#pragma unroll
        for (int s = 0; s < MaxRows; ++s) {
            if (s < rows) {
                const __nv_bfloat16* xp = x + static_cast<std::int64_t>(s) * kDflashHidden + col;
                const uint4 xv0         = *reinterpret_cast<const uint4*>(xp);
                const uint4 xv1         = *reinterpret_cast<const uint4*>(xp + 8);
                const auto* xb0         = reinterpret_cast<const __nv_bfloat16*>(&xv0);
                const auto* xb1         = reinterpret_cast<const __nv_bfloat16*>(&xv1);
                float a                 = acc[s];
#pragma unroll
                for (int j = 0; j < 8; ++j) a = fmaf(wf[j], __bfloat162float(xb0[j]), a);
#pragma unroll
                for (int j = 0; j < 8; ++j) a = fmaf(wf[8 + j], __bfloat162float(xb1[j]), a);
                acc[s] = a;
            }
        }
    }

    if constexpr (MaxRows == 7) {
        const float s0 = warp_sum4(acc[0], acc[1], acc[2], acc[3], lane);
        const float s1 = warp_sum4(acc[4], acc[5], acc[6], 0.0f, lane);
        if ((lane & 7) == 0) {
            const int g = lane >> 3;
            if (g < rows) supp_logits[static_cast<std::int64_t>(g) * kDflashMaxSupplement + r] = s0 * scale;
            if (g < 3 && (4 + g) < rows) {
                supp_logits[static_cast<std::int64_t>(4 + g) * kDflashMaxSupplement + r] = s1 * scale;
            }
        }
    } else {
        for (int s = 0; s < rows; ++s) {
            const float tot = df_warp_sum(acc[s]);
            if (lane == 0) {
                supp_logits[static_cast<std::int64_t>(s) * kDflashMaxSupplement + r] = tot * scale;
            }
        }
    }
}

__launch_bounds__(128) __global__
    void dflash_score_supplement_bf16_kernel(const __nv_bfloat16* __restrict__ x, std::int32_t rows,
                                             const __nv_bfloat16* __restrict__ lm_weight,
                                             const std::int32_t* __restrict__ supp_ids,
                                             const std::int32_t* __restrict__ supp_count_dev,
                                             float* __restrict__ supp_logits) {
    const int n_supp = min(*supp_count_dev, kDflashMaxSupplement);
    const int warp   = static_cast<int>(threadIdx.x) >> 5;
    const int lane   = static_cast<int>(threadIdx.x) & 31;
    const int r      = static_cast<int>(blockIdx.x) * 4 + warp;
    if (r >= n_supp) return;

    const std::int32_t tok     = supp_ids[r];
    const __nv_bfloat16* wrow  = lm_weight + static_cast<std::int64_t>(tok) * kDflashHidden;
    for (int s = 0; s < rows; ++s) {
        const __nv_bfloat16* xrow = x + static_cast<std::int64_t>(s) * kDflashHidden;
        float acc                 = 0.0f;
        for (int col = lane * 8; col < kDflashHidden; col += 256) {
            const uint4 wv = *reinterpret_cast<const uint4*>(wrow + col);
            const uint4 xv = *reinterpret_cast<const uint4*>(xrow + col);
            const auto* wb = reinterpret_cast<const __nv_bfloat16*>(&wv);
            const auto* xb = reinterpret_cast<const __nv_bfloat16*>(&xv);
#pragma unroll
            for (int j = 0; j < 8; ++j) acc = fmaf(__bfloat162float(wb[j]), __bfloat162float(xb[j]), acc);
        }
        const float tot = df_warp_sum(acc);
        if (lane == 0) {
            supp_logits[static_cast<std::int64_t>(s) * kDflashMaxSupplement + r] = tot;
        }
    }
}

// ---------------------------------------------------------------------------
// 9. Lazy Sequential DFlash2 Candidate Selector Walk (1 CTA, 256 threads)

__launch_bounds__(256) __global__ void dflash_select_candidates_kernel(
    const float* __restrict__ topk_vals, const std::int32_t* __restrict__ topk_ids,
    const float* __restrict__ g_proj, const __nv_bfloat16* __restrict__ pred_cb,
    const __nv_bfloat16* __restrict__ succ_cb, const std::int32_t* __restrict__ anchor_dev,
    const std::int32_t* __restrict__ frontier_dev, const std::uint32_t* __restrict__ seq_dev,
    const SamplingConfig* __restrict__ cfg_ptr, std::int32_t slots,
    std::int32_t* __restrict__ drafts_out, DraftDistribution* __restrict__ dists_out) {
    const int r = static_cast<int>(threadIdx.x);  // 0..255 (full selector rank = 256)

    __shared__ float warp_smem[8];
    __shared__ float scores[kDflashSelectorTopK];
    __shared__ std::int32_t s_pred;
    __shared__ std::int32_t s_cids[kDflashSelectorTopK];

    const SamplingConfig cfg   = *cfg_ptr;
    const bool greedy          = !(cfg.temperature > 0.0f);
    const std::int32_t frontier = *frontier_dev;
    const std::uint32_t seq     = seq_dev ? *seq_dev : 0u;

    if (r == 0) s_pred = *anchor_dev;
    __syncthreads();

    for (int i = 0; i < slots; ++i) {
        const std::int32_t pred = s_pred;
        if (r < kDflashSelectorTopK) {
            s_cids[r] = topk_ids[i * kDflashSelectorTopK + r];
        }
        __syncthreads();

        const float p_g = __bfloat162float(
                              pred_cb[static_cast<std::int64_t>(pred) * kDflashSelectorRank + r]) *
                          g_proj[i * kDflashSelectorRank + r];

        for (int c = 0; c < kDflashSelectorTopK; ++c) {
            const std::int32_t cid = s_cids[c];
            const float prod =
                p_g * __bfloat162float(
                          succ_cb[static_cast<std::int64_t>(cid) * kDflashSelectorRank + r]);
            const float dot = block_sum_256(prod, warp_smem);
            if (r == 0) {
                scores[c] = topk_vals[i * kDflashSelectorTopK + c] + dot;
            }
            __syncthreads();
        }

        if (r == 0) {
            int best = 0;
            if (greedy) {
                float best_s = scores[0];
                for (int c = 1; c < kDflashSelectorTopK; ++c) {
                    if (scores[c] > best_s) {
                        best_s = scores[c];
                        best   = c;
                    }
                }
                if (dists_out) dists_out[i].n = 0;
            } else {
                float max_s = scores[0];
                for (int c = 1; c < kDflashSelectorTopK; ++c) {
                    if (scores[c] > max_s) max_s = scores[c];
                }
                const float inv_t = 1.0f / cfg.temperature;
                float probs[kDflashSelectorTopK];
                float z = 0.0f;
                for (int c = 0; c < kDflashSelectorTopK; ++c) {
                    probs[c] = expf((scores[c] - max_s) * inv_t);
                    z += probs[c];
                }
                const float inv_z = 1.0f / z;
                for (int c = 0; c < kDflashSelectorTopK; ++c) probs[c] *= inv_z;

                if (dists_out) {
                    dists_out[i].n = kDflashSelectorTopK;
                    for (int c = 0; c < kDflashSelectorTopK; ++c) {
                        dists_out[i].ids[c]   = s_cids[c];
                        dists_out[i].probs[c] = probs[c];
                    }
                }
                const float u =
                    sampling_uniform(cfg.seed, frontier + 1 + i, kSamplePurposeDraft, seq);
                float cdf = 0.0f;
                best      = kDflashSelectorTopK - 1;
                for (int c = 0; c < kDflashSelectorTopK; ++c) {
                    cdf += probs[c];
                    if (u < cdf) {
                        best = c;
                        break;
                    }
                }
            }
            const std::int32_t chosen = s_cids[best];
            drafts_out[i]             = chosen;
            s_pred                    = chosen;
        }
        __syncthreads();
    }
}

}  // namespace

void dflash_capture_tap(const __nv_bfloat16* mix, std::int32_t T, std::int32_t row_offset,
                        std::int32_t slot, __nv_bfloat16* feat_out, cudaStream_t stream) {
    const std::int32_t count = T - row_offset;
    if (count <= 0) return;
    dflash_capture_tap_kernel<<<dim3(unsigned(count)), 256, 0, stream>>>(mix, row_offset, slot,
                                                                         feat_out);
    CUDA_CHECK(cudaGetLastError());
}

void dflash_rmsnorm_bf16(const __nv_bfloat16* x, const __nv_bfloat16* w, std::int32_t T, float eps,
                         __nv_bfloat16* out, cudaStream_t stream) {
    if (T <= 0) return;
    dflash_rmsnorm_bf16_kernel<<<dim3(unsigned(T)), 256, 0, stream>>>(x, w, eps, out);
    CUDA_CHECK(cudaGetLastError());
}

void dflash_context_kv_write(const __nv_bfloat16* kv_raw, const __nv_bfloat16* k_norm_w,
                             const std::int32_t* pos0_dev, const std::int32_t* valid_count_dev,
                             std::int32_t T, std::int32_t pos0_host, std::int32_t ring_cap,
                             float eps, __nv_bfloat16* k_ring, __nv_bfloat16* v_ring,
                             cudaStream_t stream) {
    if (T <= 0) return;
    if ((ring_cap & (ring_cap - 1)) != 0) {
        throw std::invalid_argument("dflash_context_kv_write: ring_cap must be power of 2");
    }
    dflash_context_kv_write_kernel<<<dim3(unsigned(T), 2 * kDflashKvHeads), 64, 0, stream>>>(
        kv_raw, k_norm_w, pos0_dev, valid_count_dev, pos0_host, ring_cap - 1, eps, k_ring, v_ring);
    CUDA_CHECK(cudaGetLastError());
}

void dflash_embed_block(const __nv_bfloat16* embed_table, const std::int32_t* anchor_dev,
                        std::int32_t mask_token_id, const __nv_bfloat16* ln0_w, std::int32_t B,
                        float eps, __nv_bfloat16* x_out, __nv_bfloat16* norm0_out,
                        const std::int32_t* pos0_dev, const std::int32_t* add_count_dev,
                        std::int32_t* frontier_out, cudaStream_t stream) {
    dflash_embed_block_kernel<<<dim3(unsigned(B)), 256, 0, stream>>>(
        embed_table, anchor_dev, mask_token_id, ln0_w, eps, x_out, norm0_out, pos0_dev,
        add_count_dev, frontier_out);
    CUDA_CHECK(cudaGetLastError());
}

void dflash_conv_prepare(const __nv_bfloat16* x, const __nv_bfloat16* proj_out,
                         const __nv_bfloat16* base_kernel, std::int32_t B, __nv_bfloat16* y_out,
                         cudaStream_t stream) {
    dflash_conv_prepare_kernel<<<dim3(unsigned(B)), 256, 0, stream>>>(x, proj_out, base_kernel,
                                                                      y_out);
    CUDA_CHECK(cudaGetLastError());
}

void dflash_conv_finish_add_rmsnorm(const __nv_bfloat16* sub_out, const __nv_bfloat16* proj_out,
                                    const __nv_bfloat16* base_kernel,
                                    __nv_bfloat16* residual_inout, const __nv_bfloat16* norm_w,
                                    std::int32_t B, std::int32_t norm_start_row, float eps,
                                    __nv_bfloat16* norm_out, cudaStream_t stream) {
    dflash_conv_finish_add_rmsnorm_kernel<<<dim3(unsigned(B)), 256, 0, stream>>>(
        sub_out, proj_out, base_kernel, residual_inout, norm_w, norm_start_row, eps, norm_out);
    CUDA_CHECK(cudaGetLastError());
}

void dflash_qk_norm_rope(const __nv_bfloat16* qkv, const __nv_bfloat16* q_norm_w,
                         const __nv_bfloat16* k_norm_w, const std::int32_t* frontier_dev,
                         std::int32_t B, float eps, __nv_bfloat16* q_out, __nv_bfloat16* k_out,
                         __nv_bfloat16* v_out, cudaStream_t stream) {
    dflash_qk_norm_rope_kernel<<<dim3(unsigned(B), kDflashQHeads + 2 * kDflashKvHeads), 64, 0,
                                 stream>>>(qkv, q_norm_w, k_norm_w, frontier_dev, eps, q_out,
                                           k_out, v_out);
    CUDA_CHECK(cudaGetLastError());
}

void dflash_swa_attention(const __nv_bfloat16* q, const __nv_bfloat16* k_block,
                          const __nv_bfloat16* v_block, const __nv_bfloat16* k_ring,
                          const __nv_bfloat16* v_ring, const std::int32_t* frontier_dev,
                          std::int32_t B, std::int32_t sliding_window, std::int32_t ring_cap,
                          bool is_causal, __nv_bfloat16* attn_out, float* split_ws,
                          cudaStream_t stream) {
    if ((ring_cap & (ring_cap - 1)) != 0) {
        throw std::invalid_argument("dflash_swa_attention: ring_cap must be power of 2");
    }
    dflash_swa_split_kernel<<<dim3(kDflashAttnSplits, kDflashKvHeads, 2), 64, 0, stream>>>(
        q, k_block, v_block, k_ring, v_ring, frontier_dev, B, sliding_window, ring_cap - 1,
        is_causal, split_ws);
    CUDA_CHECK(cudaGetLastError());
    dflash_swa_merge_kernel<<<dim3(kDflashQHeads, unsigned(B)), 128, 0, stream>>>(split_ws,
                                                                                 attn_out);
    CUDA_CHECK(cudaGetLastError());
}

void dflash_score_supplement_fp8(const __nv_bfloat16* x, std::int32_t rows,
                                 const std::uint8_t* lm_codes, const __nv_bfloat16* lm_scales,
                                 const std::int32_t* supp_ids, const std::int32_t* supp_count_dev,
                                 float* supp_logits, cudaStream_t stream) {
    if (rows <= 0) return;
    constexpr unsigned kBlocks = unsigned(kDflashMaxSupplement / 4);  // 128 CTAs x 4 warps = 512
    if (rows <= 7) {
        dflash_score_supplement_fp8_kernel<7><<<dim3(kBlocks), 128, 0, stream>>>(
            x, rows, lm_codes, lm_scales, supp_ids, supp_count_dev, supp_logits);
    } else {
        dflash_score_supplement_fp8_kernel<8><<<dim3(kBlocks), 128, 0, stream>>>(
            x, rows, lm_codes, lm_scales, supp_ids, supp_count_dev, supp_logits);
    }
    CUDA_CHECK(cudaGetLastError());
}

void dflash_score_supplement_bf16(const __nv_bfloat16* x, std::int32_t rows,
                                  const __nv_bfloat16* lm_weight, const std::int32_t* supp_ids,
                                  const std::int32_t* supp_count_dev, float* supp_logits,
                                  cudaStream_t stream) {
    if (rows <= 0) return;
    constexpr unsigned kBlocks = unsigned(kDflashMaxSupplement / 4);
    dflash_score_supplement_bf16_kernel<<<dim3(kBlocks), 128, 0, stream>>>(
        x, rows, lm_weight, supp_ids, supp_count_dev, supp_logits);
    CUDA_CHECK(cudaGetLastError());
}

void dflash_topk16(const float* logits, std::int32_t rows, std::int32_t vocab,
                   const std::int32_t* id_map, unsigned long long* tile_ws, float* out_vals,
                   std::int32_t* out_ids, cudaStream_t stream, const float* supp_logits,
                   const std::int32_t* supp_ids, const std::int32_t* supp_count_dev) {
    dflash_topk16_stage1_kernel<<<dim3(kDflashTopkTiles, unsigned(rows)), 256, 0, stream>>>(
        logits, vocab, tile_ws);
    CUDA_CHECK(cudaGetLastError());
    dflash_topk16_stage2_kernel<<<dim3(unsigned(rows)), 256, 0, stream>>>(
        tile_ws, id_map, supp_logits, supp_ids, supp_count_dev, out_vals, out_ids);
    CUDA_CHECK(cudaGetLastError());
}

void dflash_select_candidates(const float* topk_vals, const std::int32_t* topk_ids,
                              const float* g_proj, const __nv_bfloat16* pred_cb,
                              const __nv_bfloat16* succ_cb, const std::int32_t* anchor_dev,
                              const std::int32_t* frontier_dev, const std::uint32_t* seq_dev,
                              const SamplingConfig* config, std::int32_t slots,
                              std::int32_t* drafts_out, DraftDistribution* dists_out,
                              cudaStream_t stream) {
    dflash_select_candidates_kernel<<<1, 256, 0, stream>>>(
        topk_vals, topk_ids, g_proj, pred_cb, succ_cb, anchor_dev, frontier_dev, seq_dev, config,
        slots, drafts_out, dists_out);
    CUDA_CHECK(cudaGetLastError());
}

}  // namespace qwengine::kernels
