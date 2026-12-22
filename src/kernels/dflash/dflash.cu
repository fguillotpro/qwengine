#include "kernels/dflash/dflash.h"
#include "kernels/common/mma.cuh"
#include "kernels/common/pdl.cuh"

#include "core/device.h"
#include "kernels/common/math.h"
#include "kernels/common/nvfp4_codec.cuh"
#include "kernels/common/score_id_order.cuh"
#include "kernels/common/warp.cuh"
#include "kernels/head/sampling_device.cuh"

#include <cuda_fp8.h>

#include <cmath>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <cstdlib>
#include <string>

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

__device__ __forceinline__ float2 rope_sincos(std::int32_t pos, int pair) {
    constexpr double kInvTwoPi = 1.59154943091895336e-01;
    constexpr double kTwoPi    = 6.28318530717958648e+00;
    const double angle         = static_cast<double>(pos) * kDflashRopeInvFreq[pair];
    const double turns         = angle * kInvTwoPi;
    const float reduced        = static_cast<float>(angle - nearbyint(turns) * kTwoPi);
    float sine, cosine;
    sincosf(reduced, &sine, &cosine);
    return make_float2(sine, cosine);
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
    pdl_trigger();
    const int out_t = static_cast<int>(blockIdx.x);
    const int in_t  = row_offset + out_t;
    const int tid   = static_cast<int>(threadIdx.x);  // 0..255, 8 BF16/thread = 2048
    pdl_wait();
    const auto* src = reinterpret_cast<const uint4*>(
        pdl_coherent(mix) + static_cast<std::int64_t>(in_t) * kDflashHidden);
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
    pdl_trigger();
    const int t   = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);  // 0..255 -> 8 BF16 per thread
    __shared__ float smem[8];

    const uint4 wv = reinterpret_cast<const uint4*>(w)[tid];
    pdl_wait();
    const uint4 xv = reinterpret_cast<const uint4*>(
        pdl_coherent(x) + static_cast<std::int64_t>(t) * kDflashHidden)[tid];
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

// One context row `row` (K[2][128] | V[2][128]) at position `pos`; head blockIdx.y.
__device__ __forceinline__ void dflash_kv_write_row(
    const __nv_bfloat16* __restrict__ row, const __nv_bfloat16* __restrict__ k_norm_w,
    std::int32_t pos, std::int32_t ring_mask, float eps, __nv_bfloat16* __restrict__ k_ring,
    __nv_bfloat16* __restrict__ v_ring) {
    const std::int32_t slot = pos & ring_mask;
    const int head          = static_cast<int>(blockIdx.y);  // 0,1 = K heads; 2,3 = V heads
    const int tid           = static_cast<int>(threadIdx.x); // 0..63 (2 warps = 64 pairs)

    if (head >= kDflashKvHeads) {
        if (tid < 32) {
            const int vh = head - kDflashKvHeads;
            const auto* src = reinterpret_cast<const uint2*>(
                row + kDflashKvDim + vh * kDflashHeadDim);
            auto* dst = reinterpret_cast<uint2*>(
                v_ring + static_cast<std::int64_t>(slot) * kDflashKvDim + vh * kDflashHeadDim);
            dst[tid] = src[tid];
        }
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
    const float2 sc = rope_sincos(pos, tid);
    const float s   = sc.x;
    const float c   = sc.y;

    __nv_bfloat16* dst = k_ring + static_cast<std::int64_t>(slot) * kDflashKvDim +
                         head * kDflashHeadDim;
    dst[tid]      = __float2bfloat16(n0 * c - n1 * s);
    dst[tid + 64] = __float2bfloat16(n1 * c + n0 * s);
}

__device__ __forceinline__ void dflash_kv_write_block(
    const __nv_bfloat16* __restrict__ kv_raw, const __nv_bfloat16* __restrict__ k_norm_w,
    const std::int32_t* __restrict__ pos0_dev, const std::int32_t* __restrict__ valid_count_dev,
    std::int32_t pos0_host, std::int32_t ring_mask, float eps, __nv_bfloat16* __restrict__ k_ring,
    __nv_bfloat16* __restrict__ v_ring) {
    const int t = static_cast<int>(blockIdx.x);
    if (valid_count_dev && t >= *valid_count_dev) return;
    const std::int32_t pos   = (pos0_dev ? *pos0_dev : pos0_host) + t;
    const __nv_bfloat16* row = kv_raw + static_cast<std::int64_t>(t) * (2 * kDflashKvDim);
    dflash_kv_write_row(row, k_norm_w, pos, ring_mask, eps, k_ring, v_ring);
}

__global__ void dflash_context_kv_write_kernel(const __nv_bfloat16* __restrict__ kv_raw,
                                               const __nv_bfloat16* __restrict__ k_norm_w,
                                               const std::int32_t* __restrict__ pos0_dev,
                                               const std::int32_t* __restrict__ valid_count_dev,
                                               std::int32_t pos0_host, std::int32_t ring_mask,
                                               float eps, __nv_bfloat16* __restrict__ k_ring,
                                               __nv_bfloat16* __restrict__ v_ring) {
    dflash_kv_write_block(kv_raw, k_norm_w, pos0_dev, valid_count_dev, pos0_host, ring_mask, eps,
                          k_ring, v_ring);
}

__global__ void dflash_context_kv_write_all_kernel(
    const __nv_bfloat16* __restrict__ kv_raw_all, DFlashKvWriteAllTargets targets,
    const std::int32_t* __restrict__ pos0_dev, const std::int32_t* __restrict__ valid_count_dev,
    std::int32_t T, std::int32_t pos0_host, std::int32_t ring_mask, float eps) {
    static_assert(kDflashLayers == 5);
    pdl_trigger();
    const int layer = static_cast<int>(blockIdx.z);
    // Constant-index select keeps by-value `targets` in param cmem (eliminating 152 B stack spill).
    const __nv_bfloat16* k_norm_w = targets.k_norm_w[0];
    __nv_bfloat16* k_ring         = targets.k_ring[0];
    __nv_bfloat16* v_ring         = targets.v_ring[0];
    switch (layer) {
    case 1:
        k_norm_w = targets.k_norm_w[1];
        k_ring   = targets.k_ring[1];
        v_ring   = targets.v_ring[1];
        break;
    case 2:
        k_norm_w = targets.k_norm_w[2];
        k_ring   = targets.k_ring[2];
        v_ring   = targets.v_ring[2];
        break;
    case 3:
        k_norm_w = targets.k_norm_w[3];
        k_ring   = targets.k_ring[3];
        v_ring   = targets.v_ring[3];
        break;
    case 4:
        k_norm_w = targets.k_norm_w[4];
        k_ring   = targets.k_ring[4];
        v_ring   = targets.v_ring[4];
        break;
    default: break;
    }
    pdl_wait();
    const __nv_bfloat16* kv_raw =
        pdl_coherent(kv_raw_all) + static_cast<std::int64_t>(layer) * T * (2 * kDflashKvDim);
    const std::int32_t* vc = valid_count_dev ? pdl_coherent(valid_count_dev) : nullptr;
    dflash_kv_write_block(kv_raw, k_norm_w, pos0_dev, vc, pos0_host, ring_mask, eps,
                          k_ring, v_ring);
}

// Batched form: row r = b*W + j of every layer slice goes to sequence b's slot rings.
__global__ void dflash_context_kv_write_all_batched_kernel(
    const __nv_bfloat16* __restrict__ kv_raw_all, DFlashKvNorms norms,
    const DflashSlotView* views, const BatchSeq* seqs, std::int32_t W, std::int32_t rows,
    const std::int32_t* n_commit, std::int32_t n_commit_stride, std::int32_t ring_mask,
    float eps) {
    static_assert(kDflashLayers == 5);
    pdl_trigger();
    const int layer = static_cast<int>(blockIdx.z);
    const __nv_bfloat16* k_norm_w = norms.k_norm_w[0];
    switch (layer) {
    case 1: k_norm_w = norms.k_norm_w[1]; break;
    case 2: k_norm_w = norms.k_norm_w[2]; break;
    case 3: k_norm_w = norms.k_norm_w[3]; break;
    case 4: k_norm_w = norms.k_norm_w[4]; break;
    default: break;
    }
    pdl_wait();
    const int r = static_cast<int>(blockIdx.x);
    const int b = r / W;
    const int j = r - b * W;
    const BatchSeq seq = pdl_coherent(seqs)[b];
    if (seq.valid <= 0 || j >= seq.valid) return;
    if (n_commit != nullptr && j >= pdl_coherent(n_commit)[std::int64_t(b) * n_commit_stride]) {
        return;
    }
    const DflashSlotView* view = pdl_coherent(views) + seq.slot;
    __nv_bfloat16* k_ring      = view->k_ring[layer];
    __nv_bfloat16* v_ring      = view->v_ring[layer];
    const __nv_bfloat16* row   = pdl_coherent(kv_raw_all) +
                               (static_cast<std::int64_t>(layer) * rows + r) * (2 * kDflashKvDim);
    dflash_kv_write_row(row, k_norm_w, seq.position + j, ring_mask, eps, k_ring, v_ring);
}

// ---------------------------------------------------------------------------
// 4. Fused block embed + layer-0 input_layernorm + frontier update

// kBatched: block t is row t % 8 of draft block (entry) t / 8; the entry's anchor, pos0 and
// add_count advance by their strides per entry and its frontier is frontier_out[entry]. Every row's
// arithmetic is the single-block kernel's.
template <bool kBatched>
__global__ void dflash_embed_block_kernel(const __nv_bfloat16* __restrict__ embed_table,
                                          const std::int32_t* __restrict__ anchor_dev,
                                          std::int32_t mask_token_id,
                                          const __nv_bfloat16* __restrict__ ln0_w, float eps,
                                          __nv_bfloat16* __restrict__ x_out,
                                          __nv_bfloat16* __restrict__ norm0_out,
                                          const std::int32_t* __restrict__ pos0_dev,
                                          const std::int32_t* __restrict__ add_count_dev,
                                          std::int32_t* __restrict__ frontier_out,
                                          std::int32_t anchor_stride, std::int32_t pos0_stride,
                                          std::int32_t add_stride) {
    const int t   = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int lt  = kBatched ? t % kDflashBlockSize : t;
    if constexpr (kBatched) {
        const int e = t / kDflashBlockSize;
        anchor_dev += e * anchor_stride;
        if (pos0_dev != nullptr) pos0_dev += e * pos0_stride;
        if (add_count_dev != nullptr) add_count_dev += e * add_stride;
        if (frontier_out != nullptr) frontier_out += e;
    }
    const uint4 wv = reinterpret_cast<const uint4*>(ln0_w)[tid];
    pdl_wait();
    // Do NOT call pdl_trigger() here: downstream dflash_qk_norm_rope / dflash_swa_split read
    // *frontier_out via pdl_load_settled before their own pdl_wait(), so this grid must exit
    // before the draft-layer PDL chain launches.
    const std::int32_t* anchor_c = pdl_coherent(anchor_dev);
    const std::int32_t* add_c    = add_count_dev ? pdl_coherent(add_count_dev) : nullptr;
    if (lt == 0 && tid == 0 && frontier_out != nullptr) {
        const std::int32_t p0  = pos0_dev ? *pos0_dev : 0;
        const std::int32_t add = add_c ? *add_c : 0;
        *frontier_out          = p0 + add;
    }

    __shared__ float smem[8];
    const std::int32_t tok = (lt == 0) ? *anchor_c : mask_token_id;
    const uint4 xv         = reinterpret_cast<const uint4*>(
        embed_table + static_cast<std::int64_t>(tok) * kDflashHidden)[tid];
    reinterpret_cast<uint4*>(x_out + static_cast<std::int64_t>(t) * kDflashHidden)[tid] = xv;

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

// kBatched (conv prepare / finish): block t is row t % 8 of draft block t / 8 (the 2-tap
// convolution never reaches into the previous block).
template <bool kBatched>
__global__ void dflash_conv_prepare_kernel(const __nv_bfloat16* __restrict__ x,
                                           const __nv_bfloat16* __restrict__ proj_out,
                                           const __nv_bfloat16* __restrict__ base_kernel,
                                           __nv_bfloat16* __restrict__ y_out) {
    pdl_trigger();
    const int t   = static_cast<int>(blockIdx.x);
    const int lt  = kBatched ? t % kDflashBlockSize : t;
    const int tid = static_cast<int>(threadIdx.x);  // 0..255, 8 contiguous channels in group g
    const int g   = tid >> 1;                       // group_size = 16 -> 2 threads per group

    const uint4 b0v = reinterpret_cast<const uint4*>(base_kernel + 0 * kDflashHidden)[tid];
    const uint4 b1v = reinterpret_cast<const uint4*>(base_kernel + 1 * kDflashHidden)[tid];
    pdl_wait();
    const __nv_bfloat16* xc   = pdl_coherent(x);
    const __nv_bfloat16* prjc = pdl_coherent(proj_out);

    const __nv_bfloat16* proj_row = prjc + static_cast<std::int64_t>(t) * 512;
    const float d0                = __bfloat162float(proj_row[0 * kDflashConvGroups + g]);
    const float d1                = __bfloat162float(proj_row[1 * kDflashConvGroups + g]);

    const uint4 x0v = reinterpret_cast<const uint4*>(
        xc + static_cast<std::int64_t>(t) * kDflashHidden)[tid];
    const auto* b0 = reinterpret_cast<const __nv_bfloat16*>(&b0v);
    const auto* b1 = reinterpret_cast<const __nv_bfloat16*>(&b1v);
    const auto* x0 = reinterpret_cast<const __nv_bfloat16*>(&x0v);

    uint4 x1v{};
    const auto* x1 = reinterpret_cast<const __nv_bfloat16*>(&x1v);
    if (lt >= 1) {
        x1v = reinterpret_cast<const uint4*>(
            xc + static_cast<std::int64_t>(t - 1) * kDflashHidden)[tid];
    }

    uint4 ov;
    auto* ob = reinterpret_cast<__nv_bfloat16*>(&ov);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        float acc = (__bfloat162float(b0[i]) + d0) * __bfloat162float(x0[i]);
        if (lt >= 1) acc += (__bfloat162float(b1[i]) + d1) * __bfloat162float(x1[i]);
        ob[i] = __float2bfloat16(acc);
    }
    reinterpret_cast<uint4*>(y_out + static_cast<std::int64_t>(t) * kDflashHidden)[tid] = ov;
}

// kBatched: block t's normalized row (row t % 8 >= norm_start_row of block e = t / 8) lands at
// norm_out row e * (8 - norm_start_row) + (t % 8 - norm_start_row): each block's rows stay
// contiguous.
template <bool kBatched>
__global__ void dflash_conv_finish_add_rmsnorm_kernel(
    const __nv_bfloat16* __restrict__ sub_out, const __nv_bfloat16* __restrict__ proj_out,
    const __nv_bfloat16* __restrict__ base_kernel, __nv_bfloat16* __restrict__ residual_inout,
    const __nv_bfloat16* __restrict__ norm_w, std::int32_t norm_start_row, float eps,
    __nv_bfloat16* __restrict__ norm_out) {
    pdl_trigger();
    const int t   = static_cast<int>(blockIdx.x);
    const int lt  = kBatched ? t % kDflashBlockSize : t;
    const int tid = static_cast<int>(threadIdx.x);
    const int g   = tid >> 1;
    __shared__ float smem[8];

    const uint4 b0v = reinterpret_cast<const uint4*>(base_kernel + 2 * kDflashHidden)[tid];
    const uint4 b1v = reinterpret_cast<const uint4*>(base_kernel + 3 * kDflashHidden)[tid];
    const uint4 wv  = (lt >= norm_start_row) ? reinterpret_cast<const uint4*>(norm_w)[tid] : uint4{};
    pdl_wait();
    const __nv_bfloat16* subc = pdl_coherent(sub_out);
    const __nv_bfloat16* prjc = pdl_coherent(proj_out);
    const __nv_bfloat16* resc = pdl_coherent(residual_inout);

    const __nv_bfloat16* proj_row = prjc + static_cast<std::int64_t>(t) * 512;
    const float d0                = __bfloat162float(proj_row[2 * kDflashConvGroups + g]);
    const float d1                = __bfloat162float(proj_row[3 * kDflashConvGroups + g]);

    const uint4 x0v = reinterpret_cast<const uint4*>(
        subc + static_cast<std::int64_t>(t) * kDflashHidden)[tid];
    const uint4 rv = reinterpret_cast<const uint4*>(
        resc + static_cast<std::int64_t>(t) * kDflashHidden)[tid];
    const auto* b0 = reinterpret_cast<const __nv_bfloat16*>(&b0v);
    const auto* b1 = reinterpret_cast<const __nv_bfloat16*>(&b1v);
    const auto* x0 = reinterpret_cast<const __nv_bfloat16*>(&x0v);
    const auto* rb = reinterpret_cast<const __nv_bfloat16*>(&rv);

    uint4 x1v{};
    const auto* x1 = reinterpret_cast<const __nv_bfloat16*>(&x1v);
    if (lt >= 1) {
        x1v = reinterpret_cast<const uint4*>(
            subc + static_cast<std::int64_t>(t - 1) * kDflashHidden)[tid];
    }

    float svals[8];
    float ss = 0.0f;
    uint4 rnewv;
    auto* rnewb = reinterpret_cast<__nv_bfloat16*>(&rnewv);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        float acc = (__bfloat162float(b0[i]) + d0) * __bfloat162float(x0[i]);
        if (lt >= 1) acc += (__bfloat162float(b1[i]) + d1) * __bfloat162float(x1[i]);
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

    if (lt < norm_start_row) return;
    const float rstd = rsqrtf(block_sum_256(ss, smem) * (1.0f / float(kDflashHidden)) + eps);
    const auto* wb   = reinterpret_cast<const __nv_bfloat16*>(&wv);
    uint4 nov;
    auto* nob = reinterpret_cast<__nv_bfloat16*>(&nov);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        nob[i] = __float2bfloat16(svals[i] * rstd * __bfloat162float(wb[i]));
    }
    const int out_row = kBatched ? (t / kDflashBlockSize) * (kDflashBlockSize - norm_start_row) +
                                       (lt - norm_start_row)
                                 : t - norm_start_row;
    reinterpret_cast<uint4*>(
        norm_out + static_cast<std::int64_t>(out_row) * kDflashHidden)[tid] = nov;
}

// ---------------------------------------------------------------------------
// 6. Block Q/K head RMSNorm + NeoX 1D RoPE + V split

// kBatched: block row t is row t % 8 of draft block t / 8, roped at frontier_dev[t / 8] + t % 8.
template <bool kBatched>
__global__ void dflash_qk_norm_rope_kernel(const __nv_bfloat16* __restrict__ qkv,
                                           const __nv_bfloat16* __restrict__ q_norm_w,
                                           const __nv_bfloat16* __restrict__ k_norm_w,
                                           const std::int32_t* __restrict__ frontier_dev, float eps,
                                           __nv_bfloat16* __restrict__ q_out,
                                           __nv_bfloat16* __restrict__ k_out,
                                           __nv_bfloat16* __restrict__ v_out) {
    pdl_trigger();
    const int t    = static_cast<int>(blockIdx.x);
    const int head = static_cast<int>(blockIdx.y);  // 0..15: Q, 16..17: K, 18..19: V
    const int tid  = static_cast<int>(threadIdx.x); // 0..63

    if (head >= kDflashQHeads + kDflashKvHeads) {
        pdl_wait();
        const __nv_bfloat16* row =
            pdl_coherent(qkv) + static_cast<std::int64_t>(t) * (kDflashHidden + 2 * kDflashKvDim);
        const int vh             = head - (kDflashQHeads + kDflashKvHeads);
        const __nv_bfloat16* src = row + kDflashHidden + kDflashKvDim + vh * kDflashHeadDim;
        __nv_bfloat16* dst       = v_out + static_cast<std::int64_t>(t) * kDflashKvDim +
                             vh * kDflashHeadDim;
        dst[tid]      = src[tid];
        dst[tid + 64] = src[tid + 64];
        return;
    }

    __shared__ float warp_ss[2];
    const bool is_q         = head < kDflashQHeads;
    const __nv_bfloat16* nw = is_q ? q_norm_w : k_norm_w;
    const float w0          = __bfloat162float(nw[tid]);
    const float w1          = __bfloat162float(nw[tid + 64]);
    const int lt            = kBatched ? t % kDflashBlockSize : t;
    if constexpr (kBatched) frontier_dev += t / kDflashBlockSize;
    const float2 sc         = rope_sincos(pdl_load_settled(frontier_dev) + lt, tid);
    const float s           = sc.x;
    const float c           = sc.y;
    pdl_wait();

    const __nv_bfloat16* row =
        pdl_coherent(qkv) + static_cast<std::int64_t>(t) * (kDflashHidden + 2 * kDflashKvDim);
    const __nv_bfloat16* src = is_q ? (row + head * kDflashHeadDim)
                                    : (row + kDflashHidden + (head - kDflashQHeads) * kDflashHeadDim);

    const float x0 = __bfloat162float(src[tid]);
    const float x1 = __bfloat162float(src[tid + 64]);
    float ss       = warp_sum(x0 * x0 + x1 * x1);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    if (lane == 0) warp_ss[warp] = ss;
    __syncthreads();
    const float rstd = rsqrtf((warp_ss[0] + warp_ss[1]) * (1.0f / float(kDflashHeadDim)) + eps);

    const float n0 = x0 * rstd * w0;
    const float n1 = x1 * rstd * w1;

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

// kView: the rings are resolved from views[seqs[entry].slot] (layer `layer`) at kernel start;
// seqs is a step descriptor written at chain start (and the view table before the step), so both
// are read before pdl_wait like the ring pointers of the plain variant, through settled loads (a
// const __restrict__ load could be served from a line an earlier replay left in L1). The
// arithmetic is identical.
// kBatched (with kView): blockIdx.z = 2 * entry + q_half; entry e's block rows are e * B ..
// e * B + B - 1 of q / k_block / v_block, its frontier is frontier_dev[e] and its partials start at
// split_ws + e * B * 16 * 32 * 132 (so the merge kernel runs over all entries' rows at once).
template <bool kView, bool kBatched = false>
__launch_bounds__(64, 4) __global__
    void dflash_swa_split_kernel(const __nv_bfloat16* __restrict__ q,
                                 const __nv_bfloat16* __restrict__ k_block,
                                 const __nv_bfloat16* __restrict__ v_block,
                                 const __nv_bfloat16* __restrict__ k_ring,
                                 const __nv_bfloat16* __restrict__ v_ring,
                                 const std::int32_t* __restrict__ frontier_dev, std::int32_t B,
                                 std::int32_t sliding_window, std::int32_t ring_mask,
                                 bool is_causal, float* __restrict__ split_ws,
                                 const DflashSlotView* __restrict__ views,
                                 const BatchSeq* __restrict__ seqs, std::int32_t entry,
                                 std::int32_t layer) {
    static_assert(kView || !kBatched);
    if constexpr (kBatched) {
        entry = static_cast<std::int32_t>(blockIdx.z) >> 1;
        q += static_cast<std::int64_t>(entry) * B * kDflashHidden;
        k_block += static_cast<std::int64_t>(entry) * B * kDflashKvDim;
        v_block += static_cast<std::int64_t>(entry) * B * kDflashKvDim;
        frontier_dev += entry;
        split_ws += static_cast<std::int64_t>(entry) * B * kDflashQHeads * kDflashAttnSplits *
                    kDflashAttnSplitStride;
    }
    if constexpr (kView) {
        const DflashSlotView* view = views + pdl_load_settled(&seqs[entry].slot);
        k_ring                     = pdl_load_settled_ptr(&view->k_ring[layer]);
        v_ring                     = pdl_load_settled_ptr(&view->v_ring[layer]);
    }
    const int split_id = static_cast<int>(blockIdx.x);   // 0..31
    const int kv_h     = static_cast<int>(blockIdx.y);   // 0..1
    // 0..1 (4 block queries per CTA)
    const int q_half   = kBatched ? static_cast<int>(blockIdx.z & 1u) : static_cast<int>(blockIdx.z);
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

    pdl_trigger();
    const std::int32_t frontier = pdl_load_settled(frontier_dev);
    const std::int32_t lo_all   = max(0, frontier - (sliding_window - 1));
    const std::int32_t hi_all   = frontier + B - 1;
    const std::int32_t total_k  = hi_all - lo_all + 1;
    const std::int32_t per      = (total_k + kDflashAttnSplits - 1) / kDflashAttnSplits;
    const std::int32_t k_begin  = lo_all + split_id * per;
    const std::int32_t k_end    = min(hi_all + 1, k_begin + per);
    pdl_wait();
    q       = pdl_coherent(q);
    k_block = pdl_coherent(k_block);
    v_block = pdl_coherent(v_block);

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

    pdl_trigger();
    pdl_wait();
    split_ws = pdl_coherent(split_ws);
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

// Merge two descending-sorted 16-element sequences (each held in lanes 0..15) in 5 bitonic stages.
__device__ __forceinline__ unsigned long long warp_merge_sorted16(unsigned long long a_desc,
                                                                  unsigned long long b_desc,
                                                                  int lane) {
    const unsigned long long a_min = __shfl_sync(0xffffffffu, a_desc, 15);
    const unsigned long long b_max = __shfl_sync(0xffffffffu, b_desc, 0);
    if (b_max <= a_min) return a_desc;
    const unsigned long long b_asc = __shfl_sync(0xffffffffu, b_desc, 31 - lane);
    unsigned long long v           = (lane < 16) ? a_desc : b_asc;
#pragma unroll
    for (int stride = 16; stride > 0; stride >>= 1) {
        const unsigned long long o = __shfl_xor_sync(0xffffffffu, v, stride);
        const bool lo_lane         = ((lane & stride) == 0);
        v                          = lo_lane ? (v > o ? v : o) : (v < o ? v : o);
    }
    return v;
}

// Merge 16 incoming unsorted keys (held in lanes 0..15) into sorted top16 (held in lanes 0..15).
__device__ __forceinline__ unsigned long long warp_merge_top16(unsigned long long top16,
                                                               unsigned long long in16, int lane) {
    const unsigned long long from_lo = __shfl_xor_sync(0xffffffffu, in16, 16);
    const unsigned long long v       = (lane < 16) ? top16 : from_lo;
    return warp_sort32_desc(v, lane);
}

// 3-step parallel tree reduction of 8 warps' sorted top-16 lists into warp 0's lanes 0..15.
__device__ __forceinline__ unsigned long long block_reduce_top16_8warps(
    unsigned long long smem[8][16], unsigned long long top16, int warp, int lane) {
    if (lane < 16) smem[warp][lane] = top16;
    __syncthreads();
    if (warp < 4) {
        const unsigned long long cand = (lane < 16) ? smem[warp + 4][lane] : 0ull;
        top16                         = warp_merge_sorted16(top16, cand, lane);
        if (lane < 16) smem[warp][lane] = top16;
    }
    __syncthreads();
    if (warp < 2) {
        const unsigned long long cand = (lane < 16) ? smem[warp + 2][lane] : 0ull;
        top16                         = warp_merge_sorted16(top16, cand, lane);
        if (lane < 16) smem[warp][lane] = top16;
    }
    __syncthreads();
    if (warp == 0) {
        const unsigned long long cand = (lane < 16) ? smem[1][lane] : 0ull;
        top16                         = warp_merge_sorted16(top16, cand, lane);
    }
    return top16;
}

__launch_bounds__(256) __global__
    void dflash_topk16_stage1_kernel(const float* __restrict__ logits, std::int32_t vocab,
                                     unsigned long long* __restrict__ tile_ws) {
    pdl_trigger();
    const int tile = static_cast<int>(blockIdx.x);  // 0..kDflashTopkTiles-1
    const int row  = static_cast<int>(blockIdx.y);  // 0..rows-1
    const int warp = static_cast<int>(threadIdx.x) >> 5;  // 0..7
    const int lane = static_cast<int>(threadIdx.x) & 31;
    pdl_wait();

    const float* row_ptr = pdl_coherent(logits) + static_cast<std::int64_t>(row) * vocab;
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

    // Reduce 8 warps' sorted top-16 into 1 tile top-16 via 3-step parallel bitonic merge.
    __shared__ unsigned long long smem[8][16];
    const unsigned long long merged = block_reduce_top16_8warps(smem, top16, warp, lane);
    if (warp == 0 && lane < 16) {
        tile_ws[(static_cast<std::int64_t>(row) * kDflashTopkTiles + tile) *
                    kDflashSelectorTopK +
                lane] = merged;
    }
}

// kBatched: row r belongs to draft block r / rows_per_entry, whose supplement ids / count are
// at supp_ids / supp_count_dev + block * supp_stride (supp_logits rows stay global).
template <bool kBatched = false>
__launch_bounds__(256) __global__
    void dflash_topk16_stage2_kernel(const unsigned long long* __restrict__ tile_ws,
                                     const std::int32_t* __restrict__ id_map,
                                     const float* __restrict__ supp_logits,
                                     const std::int32_t* __restrict__ supp_ids,
                                     const std::int32_t* __restrict__ supp_count_dev,
                                     float* __restrict__ out_vals,
                                     std::int32_t* __restrict__ out_ids,
                                     std::int32_t rows_per_entry, std::int32_t supp_stride) {
    pdl_trigger();
    const int row  = static_cast<int>(blockIdx.x);
    if constexpr (kBatched) {
        const int e = row / rows_per_entry;
        if (supp_ids != nullptr) supp_ids += e * supp_stride;
        if (supp_count_dev != nullptr) supp_count_dev += e * supp_stride;
    }
    const int warp = static_cast<int>(threadIdx.x) >> 5;  // 0..7
    const int lane = static_cast<int>(threadIdx.x) & 31;
    pdl_wait();
    tile_ws = pdl_coherent(tile_ws);
    if (supp_logits != nullptr) supp_logits = pdl_coherent(supp_logits);

    const unsigned long long* row_tiles =
        tile_ws + static_cast<std::int64_t>(row) * kDflashTopkTiles * kDflashSelectorTopK;

    unsigned long long top16 = (lane < 16) ? row_tiles[warp * kDflashSelectorTopK + lane] : 0ull;
    for (int t = warp + 8; t < kDflashTopkTiles; t += 8) {
        const unsigned long long thresh = __shfl_sync(0xffffffffu, top16, 15);
        // Tile t is already sorted descending; if its max <= our 16th-best, skip the whole tile.
        if (row_tiles[t * kDflashSelectorTopK] <= thresh) continue;
        const unsigned long long cand =
            (lane < 16) ? row_tiles[t * kDflashSelectorTopK + lane] : 0ull;
        top16 = warp_merge_sorted16(top16, cand, lane);
    }

    __shared__ unsigned long long smem[8][16];
    unsigned long long merged = block_reduce_top16_8warps(smem, top16, warp, lane);
    __shared__ unsigned long long base_thresh;
    if (warp == 0) {
        if (id_map && lane < 16 && merged != 0ull) {
            const int local_id = id_from_order_key(merged);
            const float score  = score_from_order_key(merged);
            merged             = score_id_order_key(score, id_map[local_id]);
        }
        if (id_map) {
            // Re-sort in global token-id tie-break order in case id_map is non-monotonic.
            merged = warp_merge_top16(merged, 0ull, lane);
        }
        if (lane == 15) base_thresh = merged;
    }

    if (supp_logits != nullptr && supp_ids != nullptr && supp_count_dev != nullptr) {
        const int n_supp = min(*supp_count_dev, kDflashMaxSupplement);
        if (n_supp > 0) {
            __syncthreads();
            const unsigned long long floor_key = base_thresh;
            const float* srow          = supp_logits + static_cast<std::int64_t>(row) * kDflashMaxSupplement;
            unsigned long long stop16  = 0ull;
            for (int base = warp * 32; base < n_supp; base += 256) {
                const int j = base + lane;
                const unsigned long long key =
                    (j < n_supp) ? score_id_order_key(srow[j], supp_ids[j]) : 0ull;
                const unsigned long long cur_thresh = __shfl_sync(0xffffffffu, stop16, 15);
                const unsigned long long thresh     = cur_thresh > floor_key ? cur_thresh : floor_key;
                if (__any_sync(0xffffffffu, key > thresh)) {
                    const bool any_lo = (__ballot_sync(0xffffffffu, key > thresh) & 0xFFFFu) != 0u;
                    if (any_lo) stop16 = warp_merge_top16(stop16, key, lane);
                    const unsigned long long hi_key      = __shfl_xor_sync(0xffffffffu, key, 16);
                    const unsigned long long cur_thresh2 = __shfl_sync(0xffffffffu, stop16, 15);
                    const unsigned long long thresh2 =
                        cur_thresh2 > floor_key ? cur_thresh2 : floor_key;
                    const bool any_hi =
                        (__ballot_sync(0xffffffffu, hi_key > thresh2) & 0xFFFFu) != 0u;
                    if (any_hi) stop16 = warp_merge_top16(stop16, hi_key, lane);
                }
            }
            const unsigned long long supp_merged =
                block_reduce_top16_8warps(smem, stop16, warp, lane);
            if (warp == 0) {
                merged = warp_merge_sorted16(merged, supp_merged, lane);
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

// kBatched: blockIdx.y is the draft block e: x rows e * rows.., supp ids / count at
// + e * supp_stride, logits rows e * rows...
template <int MaxRows, bool kBatched = false>
__launch_bounds__(128) __global__
    void dflash_score_supplement_fp8_kernel(const __nv_bfloat16* __restrict__ x, std::int32_t rows,
                                            const std::uint8_t* __restrict__ lm_codes,
                                            const __nv_bfloat16* __restrict__ lm_scales,
                                            const std::int32_t* __restrict__ supp_ids,
                                            const std::int32_t* __restrict__ supp_count_dev,
                                            float* __restrict__ supp_logits,
                                            std::int32_t supp_stride) {
    pdl_trigger();
    if constexpr (kBatched) {
        const int e = static_cast<int>(blockIdx.y);
        x += static_cast<std::int64_t>(e) * rows * kDflashHidden;
        supp_ids += e * supp_stride;
        supp_count_dev += e * supp_stride;
        supp_logits += static_cast<std::int64_t>(e) * rows * kDflashMaxSupplement;
    }
    const int n_supp = min(*supp_count_dev, kDflashMaxSupplement);
    const int warp   = static_cast<int>(threadIdx.x) >> 5;  // 0..3
    const int lane   = static_cast<int>(threadIdx.x) & 31;
    const int r      = static_cast<int>(blockIdx.x) * 4 + warp;
    if (r >= n_supp) return;

    const std::int32_t tok   = supp_ids[r];
    const std::uint8_t* wrow = lm_codes + static_cast<std::int64_t>(tok) * kDflashHidden;
    const float scale        = __bfloat162float(lm_scales[tok]);
    uint4 wq_next            = *reinterpret_cast<const uint4*>(wrow + lane * 16);
    pdl_wait();
    const __nv_bfloat16* xc  = pdl_coherent(x);

    float acc[MaxRows];
#pragma unroll
    for (int s = 0; s < MaxRows; ++s) acc[s] = 0.0f;

    // K = 2048 = 4 chunks * 32 lanes * 16 elements/lane.
    for (int c = 0; c < 4; ++c) {
        const int col = (c * 32 + lane) * 16;
        const uint4 wq = wq_next;
        if (c + 1 < 4) {
            wq_next = *reinterpret_cast<const uint4*>(wrow + ((c + 1) * 32 + lane) * 16);
        }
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
                const __nv_bfloat16* xp = xc + static_cast<std::int64_t>(s) * kDflashHidden + col;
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

    if constexpr (MaxRows == 7 || MaxRows == 8) {
        const float s0 = warp_sum4(acc[0], acc[1], acc[2], acc[3], lane);
        const float s1 =
            warp_sum4(acc[4], acc[5], acc[6], MaxRows >= 8 ? acc[7] : 0.0f, lane);
        if ((lane & 7) == 0) {
            const int g = lane >> 3;
            if (g < rows) supp_logits[static_cast<std::int64_t>(g) * kDflashMaxSupplement + r] = s0 * scale;
            if ((MaxRows >= 8 || g < 3) && (4 + g) < rows) {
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
// 9. Lazy Sequential DFlash2 Candidate Selector Walk (1 CTA, 512 threads = 16 warps)
// Warp w (0..15) owns candidate w and loads all 256 BF16 rank dims via 32 coalesced 16-byte
// uint4 loads in parallel with the other 15 candidates AND prefetches slot i+1's successor rows
// while slot i's predecessor codebook row loads. Cuts 112 serialized DRAM misses + 224 barriers
// down to 7 serialized pred_cb misses + 21 barriers.

// kSettledConfig: `cfg_ptr` is rewritten for every step (the batched verify's per-entry config
// copies), so temperature is read with a settled load before pdl_wait and the rest coherently
// after it. Otherwise (StepRunner: the slot's config, fixed while it decodes) 2.1's loads.
// kBatched: blockIdx.x is the draft block e: its top-k / g rows start at row e * slots, anchor
// and drafts advance by their strides, frontier / seq / config / dists by one entry (dists by
// `slots` distributions).
template <bool kSettledConfig, bool kBatched = false>
__launch_bounds__(512) __global__ void dflash_select_candidates_kernel(
    const float* __restrict__ topk_vals, const std::int32_t* __restrict__ topk_ids,
    const float* __restrict__ g_proj, const __nv_bfloat16* __restrict__ pred_cb,
    const __nv_bfloat16* __restrict__ succ_cb, const std::int32_t* __restrict__ anchor_dev,
    const std::int32_t* __restrict__ frontier_dev, const std::uint32_t* __restrict__ seq_dev,
    const SamplingConfig* __restrict__ cfg_ptr, std::int32_t slots,
    std::int32_t* __restrict__ drafts_out, DraftDistribution* __restrict__ dists_out,
    std::int32_t slot_base, std::int32_t anchor_stride, std::int32_t drafts_stride) {
    static_assert(kDflashSelectorTopK == 16 && kDflashSelectorRank == 256);
    if (slots <= 0) return;
    if constexpr (kBatched) {
        const int e = static_cast<int>(blockIdx.x);
        topk_vals += static_cast<std::int64_t>(e) * slots * kDflashSelectorTopK;
        topk_ids += static_cast<std::int64_t>(e) * slots * kDflashSelectorTopK;
        g_proj += static_cast<std::int64_t>(e) * slots * kDflashSelectorRank;
        anchor_dev += e * anchor_stride;
        frontier_dev += e;
        if (seq_dev != nullptr) seq_dev += e;
        cfg_ptr += e;
        drafts_out += e * drafts_stride;
        if (dists_out != nullptr) dists_out += static_cast<std::int64_t>(e) * slots;
    }

    const int tid  = static_cast<int>(threadIdx.x);  // 0..511
    const int w    = tid >> 5;                       // 0..15 (candidate index)
    const int lane = tid & 31;                       // 0..31 (8 contiguous rank dims per lane)

    __shared__ __align__(16) float s_pg[kDflashSelectorRank];
    __shared__ float scores[kDflashSelectorTopK];
    __shared__ float s_probs[kDflashSelectorTopK];
    __shared__ std::int32_t s_pred;
    __shared__ std::int32_t s_cids[kDflashSelectorTopK];

    pdl_trigger();
    float temperature_in;
    if constexpr (kSettledConfig) {
        temperature_in = pdl_load_settled_f32(&cfg_ptr->temperature);
    } else {
        temperature_in = cfg_ptr->temperature;
    }
    const float temperature     = temperature_in;
    const bool greedy           = !(temperature > 0.0f);
    const std::int32_t frontier = pdl_load_settled(frontier_dev);
    const std::uint32_t seq =
        seq_dev ? static_cast<std::uint32_t>(
                      pdl_load_settled(reinterpret_cast<const std::int32_t*>(seq_dev)))
                : 0u;
    if (tid == 0) s_pred = pdl_load_settled(anchor_dev);
    pdl_wait();

    const float* topk_vals_c       = pdl_coherent(topk_vals);
    const std::int32_t* topk_ids_c = pdl_coherent(topk_ids);
    const float* g_proj_c          = pdl_coherent(g_proj);
    const SamplingConfig* cfg_c    = cfg_ptr;
    if constexpr (kSettledConfig) cfg_c = pdl_coherent(cfg_ptr);

    // Issue all 16 candidates' slot-0 successor loads simultaneously across 16 warps.
    std::int32_t cid_cur = topk_ids_c[w];
    uint4 succ_cur       = *reinterpret_cast<const uint4*>(
        succ_cb + static_cast<std::int64_t>(cid_cur) * kDflashSelectorRank + lane * 8);
    float tv_cur = (lane == 0) ? topk_vals_c[w] : 0.0f;
    __syncthreads();

    for (int i = 0; i < slots; ++i) {
        const std::int32_t pred = s_pred;
        if (lane == 0) s_cids[w] = cid_cur;

        // Prefetch slot i+1's 16 successor rows in parallel with slot i's pred_cb row load.
        std::int32_t cid_next = 0;
        uint4 succ_next{};
        float tv_next = 0.0f;
        if (i + 1 < slots) {
            cid_next  = topk_ids_c[(i + 1) * kDflashSelectorTopK + w];
            succ_next = *reinterpret_cast<const uint4*>(
                succ_cb + static_cast<std::int64_t>(cid_next) * kDflashSelectorRank + lane * 8);
            if (lane == 0) tv_next = topk_vals_c[(i + 1) * kDflashSelectorTopK + w];
        }
        if (tid < 32) {
            const uint4 pv = *reinterpret_cast<const uint4*>(
                pred_cb + static_cast<std::int64_t>(pred) * kDflashSelectorRank + tid * 8);
            const float4 g0 = *reinterpret_cast<const float4*>(
                g_proj_c + i * kDflashSelectorRank + tid * 8);
            const float4 g1 = *reinterpret_cast<const float4*>(
                g_proj_c + i * kDflashSelectorRank + tid * 8 + 4);
            const auto* pb = reinterpret_cast<const __nv_bfloat16*>(&pv);
            *reinterpret_cast<float4*>(&s_pg[tid * 8 + 0]) = make_float4(
                __bfloat162float(pb[0]) * g0.x, __bfloat162float(pb[1]) * g0.y,
                __bfloat162float(pb[2]) * g0.z, __bfloat162float(pb[3]) * g0.w);
            *reinterpret_cast<float4*>(&s_pg[tid * 8 + 4]) = make_float4(
                __bfloat162float(pb[4]) * g1.x, __bfloat162float(pb[5]) * g1.y,
                __bfloat162float(pb[6]) * g1.z, __bfloat162float(pb[7]) * g1.w);
        }
        __syncthreads();

        const float4 pg0 = *reinterpret_cast<const float4*>(&s_pg[lane * 8 + 0]);
        const float4 pg1 = *reinterpret_cast<const float4*>(&s_pg[lane * 8 + 4]);
        const auto* sb   = reinterpret_cast<const __nv_bfloat16*>(&succ_cur);
        float acc        = 0.0f;
        acc              = fmaf(pg0.x, __bfloat162float(sb[0]), acc);
        acc              = fmaf(pg0.y, __bfloat162float(sb[1]), acc);
        acc              = fmaf(pg0.z, __bfloat162float(sb[2]), acc);
        acc              = fmaf(pg0.w, __bfloat162float(sb[3]), acc);
        acc              = fmaf(pg1.x, __bfloat162float(sb[4]), acc);
        acc              = fmaf(pg1.y, __bfloat162float(sb[5]), acc);
        acc              = fmaf(pg1.z, __bfloat162float(sb[6]), acc);
        acc              = fmaf(pg1.w, __bfloat162float(sb[7]), acc);
        const float dot  = df_warp_sum(acc);
        if (lane == 0) scores[w] = tv_cur + dot;
        __syncthreads();

        if (tid == 0) {
            int best = 0;
            if (greedy) {
                float best_s = scores[0];
                for (int c = 1; c < kDflashSelectorTopK; ++c) {
                    if (scores[c] > best_s) {
                        best_s = scores[c];
                        best   = c;
                    }
                }
                if (dists_out) {
                    // Store greedy softmax confidence in sentinel n=-1 (speculative_accept treats
                    // n <= 0 as one-hot, while step_draft_confidence reads p_max for width trim).
                    float z = 0.0f;
                    for (int c = 0; c < kDflashSelectorTopK; ++c) z += expf(scores[c] - best_s);
                    const float p_max     = (z > 0.0f) ? (1.0f / z) : 1.0f;
                    dists_out[i].n        = -1;
                    dists_out[i].ids[0]   = s_cids[best];
                    dists_out[i].probs[0] = p_max;
                }
            } else {
                const int slot = min(slot_base + i, 7);
                const float u =
                    sampling_uniform(cfg_c->seed, frontier + 1 + i, kSamplePurposeDraft, seq);
                best = draft_shaped_sample<kDflashSelectorTopK>(
                    scores, temperature, cfg_c->draft_temp_scale[slot], cfg_c->draft_cut[slot],
                    u, s_probs);
                if (dists_out) {
                    dists_out[i].n = kDflashSelectorTopK;
                    for (int c = 0; c < kDflashSelectorTopK; ++c) {
                        dists_out[i].ids[c]   = s_cids[c];
                        dists_out[i].probs[c] = s_probs[c];
                    }
                }
            }
            const std::int32_t chosen = s_cids[best];
            drafts_out[i]             = chosen;
            s_pred                    = chosen;
        }
        if (i + 1 < slots) {
            __syncthreads();
            cid_cur  = cid_next;
            succ_cur = succ_next;
            tv_cur   = tv_next;
        }
    }
}

}  // namespace

void dflash_capture_tap(const __nv_bfloat16* mix, std::int32_t T, std::int32_t row_offset,
                        std::int32_t slot, __nv_bfloat16* feat_out, cudaStream_t stream) {
    const std::int32_t count = T - row_offset;
    if (count <= 0) return;
    CUDA_CHECK(pdl_launch(dflash_capture_tap_kernel, dim3(unsigned(count)), dim3(256), 0, stream,
                          mix, row_offset, slot, feat_out));
}

void dflash_rmsnorm_bf16(const __nv_bfloat16* x, const __nv_bfloat16* w, std::int32_t T, float eps,
                         __nv_bfloat16* out, cudaStream_t stream) {
    if (T <= 0) return;
    CUDA_CHECK(pdl_launch(dflash_rmsnorm_bf16_kernel, dim3(unsigned(T)), dim3(256), 0, stream, x, w,
                          eps, out));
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

void dflash_context_kv_write_all(const __nv_bfloat16* kv_raw_all,
                                 const DFlashKvWriteAllTargets& targets,
                                 const std::int32_t* pos0_dev, const std::int32_t* valid_count_dev,
                                 std::int32_t T, std::int32_t pos0_host, std::int32_t ring_cap,
                                 float eps, cudaStream_t stream) {
    if (T <= 0) return;
    if ((ring_cap & (ring_cap - 1)) != 0) {
        throw std::invalid_argument("dflash_context_kv_write_all: ring_cap must be power of 2");
    }
    CUDA_CHECK(pdl_launch(dflash_context_kv_write_all_kernel,
                          dim3(unsigned(T), 2 * kDflashKvHeads, kDflashLayers), dim3(64), 0, stream,
                          kv_raw_all, targets, pos0_dev, valid_count_dev, T, pos0_host,
                          ring_cap - 1, eps));
}

void dflash_context_kv_write_all_batched(const __nv_bfloat16* kv_raw_all,
                                         const DFlashKvNorms& norms, const DflashSlotView* views,
                                         const BatchSeq* seqs, std::int32_t B, std::int32_t W,
                                         const std::int32_t* n_commit,
                                         std::int32_t n_commit_stride, std::int32_t ring_cap,
                                         float eps, cudaStream_t stream) {
    if (B <= 0) return;
    if (W < 1 || W > kMaxBatchWidth) {
        throw std::invalid_argument("dflash_context_kv_write_all_batched: W must be in [1, 8]");
    }
    if ((ring_cap & (ring_cap - 1)) != 0) {
        throw std::invalid_argument("dflash_context_kv_write_all_batched: ring_cap must be power of 2");
    }
    const std::int32_t rows = B * W;
    CUDA_CHECK(pdl_launch(dflash_context_kv_write_all_batched_kernel,
                          dim3(unsigned(rows), 2 * kDflashKvHeads, kDflashLayers), dim3(64), 0,
                          stream, kv_raw_all, norms, views, seqs, W, rows, n_commit,
                          n_commit_stride, ring_cap - 1, eps));
}

void dflash_embed_block(const __nv_bfloat16* embed_table, const std::int32_t* anchor_dev,
                        std::int32_t mask_token_id, const __nv_bfloat16* ln0_w, std::int32_t B,
                        float eps, __nv_bfloat16* x_out, __nv_bfloat16* norm0_out,
                        const std::int32_t* pos0_dev, const std::int32_t* add_count_dev,
                        std::int32_t* frontier_out, cudaStream_t stream) {
    CUDA_CHECK(pdl_launch(dflash_embed_block_kernel<false>, dim3(unsigned(B)), dim3(256), 0,
                          stream, embed_table, anchor_dev, mask_token_id, ln0_w, eps, x_out,
                          norm0_out, pos0_dev, add_count_dev, frontier_out, 0, 0, 0));
}

void dflash_conv_prepare(const __nv_bfloat16* x, const __nv_bfloat16* proj_out,
                         const __nv_bfloat16* base_kernel, std::int32_t B, __nv_bfloat16* y_out,
                         cudaStream_t stream) {
    CUDA_CHECK(pdl_launch(dflash_conv_prepare_kernel<false>, dim3(unsigned(B)), dim3(256), 0,
                          stream, x, proj_out, base_kernel, y_out));
}

void dflash_conv_finish_add_rmsnorm(const __nv_bfloat16* sub_out, const __nv_bfloat16* proj_out,
                                    const __nv_bfloat16* base_kernel,
                                    __nv_bfloat16* residual_inout, const __nv_bfloat16* norm_w,
                                    std::int32_t B, std::int32_t norm_start_row, float eps,
                                    __nv_bfloat16* norm_out, cudaStream_t stream) {
    CUDA_CHECK(pdl_launch(dflash_conv_finish_add_rmsnorm_kernel<false>, dim3(unsigned(B)),
                          dim3(256), 0, stream, sub_out, proj_out, base_kernel, residual_inout,
                          norm_w, norm_start_row, eps, norm_out));
}

void dflash_qk_norm_rope(const __nv_bfloat16* qkv, const __nv_bfloat16* q_norm_w,
                         const __nv_bfloat16* k_norm_w, const std::int32_t* frontier_dev,
                         std::int32_t B, float eps, __nv_bfloat16* q_out, __nv_bfloat16* k_out,
                         __nv_bfloat16* v_out, cudaStream_t stream) {
    CUDA_CHECK(pdl_launch(dflash_qk_norm_rope_kernel<false>,
                          dim3(unsigned(B), kDflashQHeads + 2 * kDflashKvHeads), dim3(64), 0,
                          stream, qkv, q_norm_w, k_norm_w, frontier_dev, eps, q_out, k_out, v_out));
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
    CUDA_CHECK(pdl_launch(dflash_swa_split_kernel<false>,
                          dim3(kDflashAttnSplits, kDflashKvHeads, 2), dim3(64), 0, stream, q,
                          k_block, v_block, k_ring, v_ring, frontier_dev, B, sliding_window,
                          ring_cap - 1, is_causal, split_ws,
                          static_cast<const DflashSlotView*>(nullptr),
                          static_cast<const BatchSeq*>(nullptr), 0, 0));
    CUDA_CHECK(pdl_launch(dflash_swa_merge_kernel, dim3(kDflashQHeads, unsigned(B)), dim3(128), 0,
                          stream, split_ws, attn_out));
}

void dflash_swa_attention_view(const __nv_bfloat16* q, const __nv_bfloat16* k_block,
                               const __nv_bfloat16* v_block, const DflashSlotView* views,
                               const BatchSeq* seqs, std::int32_t entry, std::int32_t layer,
                               const std::int32_t* frontier_dev, std::int32_t B,
                               std::int32_t sliding_window, std::int32_t ring_cap, bool is_causal,
                               __nv_bfloat16* attn_out, float* split_ws, cudaStream_t stream) {
    if ((ring_cap & (ring_cap - 1)) != 0) {
        throw std::invalid_argument("dflash_swa_attention_view: ring_cap must be power of 2");
    }
    if (views == nullptr || seqs == nullptr || layer < 0 || layer >= kDflashLayers || entry < 0) {
        throw std::invalid_argument("dflash_swa_attention_view: bad view arguments");
    }
    CUDA_CHECK(pdl_launch(dflash_swa_split_kernel<true>,
                          dim3(kDflashAttnSplits, kDflashKvHeads, 2), dim3(64), 0, stream, q,
                          k_block, v_block, static_cast<const __nv_bfloat16*>(nullptr),
                          static_cast<const __nv_bfloat16*>(nullptr), frontier_dev, B,
                          sliding_window, ring_cap - 1, is_causal, split_ws, views, seqs, entry,
                          layer));
    CUDA_CHECK(pdl_launch(dflash_swa_merge_kernel, dim3(kDflashQHeads, unsigned(B)), dim3(128), 0,
                          stream, split_ws, attn_out));
}

void dflash_score_supplement_fp8(const __nv_bfloat16* x, std::int32_t rows,
                                 const std::uint8_t* lm_codes, const __nv_bfloat16* lm_scales,
                                 const std::int32_t* supp_ids, const std::int32_t* supp_count_dev,
                                 float* supp_logits, cudaStream_t stream) {
    if (rows <= 0) return;
    constexpr unsigned kBlocks = unsigned(kDflashMaxSupplement / 4);  // 128 CTAs x 4 warps = 512
    if (rows <= 7) {
        CUDA_CHECK(pdl_launch(dflash_score_supplement_fp8_kernel<7>, dim3(kBlocks), dim3(128), 0,
                              stream, x, rows, lm_codes, lm_scales, supp_ids, supp_count_dev,
                              supp_logits, 0));
    } else {
        CUDA_CHECK(pdl_launch(dflash_score_supplement_fp8_kernel<8>, dim3(kBlocks), dim3(128), 0,
                              stream, x, rows, lm_codes, lm_scales, supp_ids, supp_count_dev,
                              supp_logits, 0));
    }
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

void dflash_topk16_stage1(const float* logits, std::int32_t rows, std::int32_t vocab,
                          unsigned long long* tile_ws, cudaStream_t stream) {
    CUDA_CHECK(pdl_launch(dflash_topk16_stage1_kernel, dim3(kDflashTopkTiles, unsigned(rows)),
                          dim3(256), 0, stream, logits, vocab, tile_ws));
}

void dflash_topk16_stage2(const unsigned long long* tile_ws, std::int32_t rows,
                          const std::int32_t* id_map, float* out_vals, std::int32_t* out_ids,
                          cudaStream_t stream, const float* supp_logits,
                          const std::int32_t* supp_ids, const std::int32_t* supp_count_dev) {
    CUDA_CHECK(pdl_launch(dflash_topk16_stage2_kernel<false>, dim3(unsigned(rows)), dim3(256), 0,
                          stream, tile_ws, id_map, supp_logits, supp_ids, supp_count_dev, out_vals,
                          out_ids, 1, 0));
}

void dflash_topk16(const float* logits, std::int32_t rows, std::int32_t vocab,
                   const std::int32_t* id_map, unsigned long long* tile_ws, float* out_vals,
                   std::int32_t* out_ids, cudaStream_t stream, const float* supp_logits,
                   const std::int32_t* supp_ids, const std::int32_t* supp_count_dev) {
    dflash_topk16_stage1(logits, rows, vocab, tile_ws, stream);
    dflash_topk16_stage2(tile_ws, rows, id_map, out_vals, out_ids, stream, supp_logits, supp_ids,
                         supp_count_dev);
}

void dflash_select_candidates(const float* topk_vals, const std::int32_t* topk_ids,
                              const float* g_proj, const __nv_bfloat16* pred_cb,
                              const __nv_bfloat16* succ_cb, const std::int32_t* anchor_dev,
                              const std::int32_t* frontier_dev, const std::uint32_t* seq_dev,
                              const SamplingConfig* config, std::int32_t slots,
                              std::int32_t* drafts_out, DraftDistribution* dists_out,
                              cudaStream_t stream, std::int32_t slot_base,
                              bool config_per_step) {
    if (config_per_step) {
        CUDA_CHECK(pdl_launch(dflash_select_candidates_kernel<true>, dim3(1), dim3(512), 0, stream,
                              topk_vals, topk_ids, g_proj, pred_cb, succ_cb, anchor_dev,
                              frontier_dev, seq_dev, config, slots, drafts_out, dists_out,
                              slot_base, 0, 0));
    } else {
        CUDA_CHECK(pdl_launch(dflash_select_candidates_kernel<false>, dim3(1), dim3(512), 0,
                              stream, topk_vals, topk_ids, g_proj, pred_cb, succ_cb, anchor_dev,
                              frontier_dev, seq_dev, config, slots, drafts_out, dists_out,
                              slot_base, 0, 0));
    }
}

// ---------------------------------------------------------------------------
// Batched drafting launchers (nb draft blocks per launch; see dflash.h)

namespace {
void check_batched_nb(std::int32_t nb, const char* what) {
    if (nb < 1 || nb > kDflashMaxBatchEntries) {
        throw std::invalid_argument(std::string(what) + ": nb must be in [1, kDflashMaxBatchEntries]");
    }
}
}  // namespace

void dflash_embed_block_batched(const __nv_bfloat16* embed_table, const std::int32_t* anchor_dev,
                                std::int32_t anchor_stride, std::int32_t mask_token_id,
                                const __nv_bfloat16* ln0_w, std::int32_t nb, float eps,
                                __nv_bfloat16* x_out, __nv_bfloat16* norm0_out,
                                const std::int32_t* pos0_dev, std::int32_t pos0_stride,
                                const std::int32_t* add_count_dev, std::int32_t add_stride,
                                std::int32_t* frontier_out, cudaStream_t stream) {
    check_batched_nb(nb, "dflash_embed_block_batched");
    CUDA_CHECK(pdl_launch(dflash_embed_block_kernel<true>, dim3(unsigned(nb * kDflashBlockSize)),
                          dim3(256), 0, stream, embed_table, anchor_dev, mask_token_id, ln0_w, eps,
                          x_out, norm0_out, pos0_dev, add_count_dev, frontier_out, anchor_stride,
                          pos0_stride, add_stride));
}

void dflash_conv_prepare_batched(const __nv_bfloat16* x, const __nv_bfloat16* proj_out,
                                 const __nv_bfloat16* base_kernel, std::int32_t nb,
                                 __nv_bfloat16* y_out, cudaStream_t stream) {
    check_batched_nb(nb, "dflash_conv_prepare_batched");
    CUDA_CHECK(pdl_launch(dflash_conv_prepare_kernel<true>, dim3(unsigned(nb * kDflashBlockSize)),
                          dim3(256), 0, stream, x, proj_out, base_kernel, y_out));
}

void dflash_conv_finish_add_rmsnorm_batched(const __nv_bfloat16* sub_out,
                                            const __nv_bfloat16* proj_out,
                                            const __nv_bfloat16* base_kernel,
                                            __nv_bfloat16* residual_inout,
                                            const __nv_bfloat16* norm_w, std::int32_t nb,
                                            std::int32_t norm_start_row, float eps,
                                            __nv_bfloat16* norm_out, cudaStream_t stream) {
    check_batched_nb(nb, "dflash_conv_finish_add_rmsnorm_batched");
    if (norm_start_row < 0 || norm_start_row >= kDflashBlockSize) {
        throw std::invalid_argument("dflash_conv_finish_add_rmsnorm_batched: bad norm_start_row");
    }
    CUDA_CHECK(pdl_launch(dflash_conv_finish_add_rmsnorm_kernel<true>,
                          dim3(unsigned(nb * kDflashBlockSize)), dim3(256), 0, stream, sub_out,
                          proj_out, base_kernel, residual_inout, norm_w, norm_start_row, eps,
                          norm_out));
}

void dflash_qk_norm_rope_batched(const __nv_bfloat16* qkv, const __nv_bfloat16* q_norm_w,
                                 const __nv_bfloat16* k_norm_w, const std::int32_t* frontier_dev,
                                 std::int32_t nb, float eps, __nv_bfloat16* q_out,
                                 __nv_bfloat16* k_out, __nv_bfloat16* v_out, cudaStream_t stream) {
    check_batched_nb(nb, "dflash_qk_norm_rope_batched");
    CUDA_CHECK(pdl_launch(dflash_qk_norm_rope_kernel<true>,
                          dim3(unsigned(nb * kDflashBlockSize),
                               kDflashQHeads + 2 * kDflashKvHeads),
                          dim3(64), 0, stream, qkv, q_norm_w, k_norm_w, frontier_dev, eps, q_out,
                          k_out, v_out));
}

void dflash_swa_attention_batched(const __nv_bfloat16* q, const __nv_bfloat16* k_block,
                                  const __nv_bfloat16* v_block, const DflashSlotView* views,
                                  const BatchSeq* seqs, std::int32_t layer,
                                  const std::int32_t* frontier_dev, std::int32_t nb,
                                  std::int32_t sliding_window, std::int32_t ring_cap,
                                  bool is_causal, __nv_bfloat16* attn_out, float* split_ws,
                                  cudaStream_t stream) {
    check_batched_nb(nb, "dflash_swa_attention_batched");
    if ((ring_cap & (ring_cap - 1)) != 0) {
        throw std::invalid_argument("dflash_swa_attention_batched: ring_cap must be power of 2");
    }
    if (views == nullptr || seqs == nullptr || layer < 0 || layer >= kDflashLayers) {
        throw std::invalid_argument("dflash_swa_attention_batched: bad view arguments");
    }
    constexpr std::int32_t B = kDflashBlockSize;
    CUDA_CHECK(pdl_launch(dflash_swa_split_kernel<true, true>,
                          dim3(kDflashAttnSplits, kDflashKvHeads, unsigned(2 * nb)), dim3(64), 0,
                          stream, q, k_block, v_block, static_cast<const __nv_bfloat16*>(nullptr),
                          static_cast<const __nv_bfloat16*>(nullptr), frontier_dev, B,
                          sliding_window, ring_cap - 1, is_causal, split_ws, views, seqs, 0,
                          layer));
    CUDA_CHECK(pdl_launch(dflash_swa_merge_kernel, dim3(kDflashQHeads, unsigned(nb * B)),
                          dim3(128), 0, stream, split_ws, attn_out));
}

void dflash_score_supplement_fp8_batched(const __nv_bfloat16* x, std::int32_t nb,
                                         const std::uint8_t* lm_codes,
                                         const __nv_bfloat16* lm_scales,
                                         const std::int32_t* supp_ids,
                                         const std::int32_t* supp_count_dev,
                                         std::int32_t supp_stride, float* supp_logits,
                                         cudaStream_t stream) {
    check_batched_nb(nb, "dflash_score_supplement_fp8_batched");
    constexpr unsigned kBlocks = unsigned(kDflashMaxSupplement / 4);
    CUDA_CHECK(pdl_launch(dflash_score_supplement_fp8_kernel<7, true>, dim3(kBlocks, unsigned(nb)),
                          dim3(128), 0, stream, x, kDflashDraftSlots, lm_codes, lm_scales,
                          supp_ids, supp_count_dev, supp_logits, supp_stride));
}

void dflash_topk16_stage2_batched(const unsigned long long* tile_ws, std::int32_t nb,
                                  const std::int32_t* id_map, float* out_vals,
                                  std::int32_t* out_ids, const float* supp_logits,
                                  const std::int32_t* supp_ids, const std::int32_t* supp_count_dev,
                                  std::int32_t supp_stride, cudaStream_t stream) {
    check_batched_nb(nb, "dflash_topk16_stage2_batched");
    CUDA_CHECK(pdl_launch(dflash_topk16_stage2_kernel<true>,
                          dim3(unsigned(nb * kDflashDraftSlots)), dim3(256), 0, stream, tile_ws,
                          id_map, supp_logits, supp_ids, supp_count_dev, out_vals, out_ids,
                          kDflashDraftSlots, supp_stride));
}

void dflash_select_candidates_batched(const float* topk_vals, const std::int32_t* topk_ids,
                                      const float* g_proj, const __nv_bfloat16* pred_cb,
                                      const __nv_bfloat16* succ_cb, const std::int32_t* anchor_dev,
                                      std::int32_t anchor_stride, const std::int32_t* frontier_dev,
                                      const std::uint32_t* seq_dev, const SamplingConfig* config,
                                      std::int32_t nb, std::int32_t* drafts_out,
                                      std::int32_t drafts_stride, DraftDistribution* dists_out,
                                      cudaStream_t stream) {
    check_batched_nb(nb, "dflash_select_candidates_batched");
    CUDA_CHECK(pdl_launch(dflash_select_candidates_kernel<true, true>, dim3(unsigned(nb)),
                          dim3(512), 0, stream, topk_vals, topk_ids, g_proj, pred_cb, succ_cb,
                          anchor_dev, frontier_dev, seq_dev, config, kDflashDraftSlots, drafts_out,
                          dists_out, 0, anchor_stride, drafts_stride));
}

// ---------------------------------------------------------------------------
// 9. Per-row-scale2 NVFP4 quantization + register-direct B=8 DFlash2 MLP

namespace {

template <bool InterleaveHalf>
__global__ void dflash_quant_nvfp4_row_kernel(const __nv_bfloat16* __restrict__ src, int N, int K,
                                              std::uint8_t* __restrict__ codes,
                                              std::uint8_t* __restrict__ scales,
                                              float* __restrict__ row_scale2) {
    const int dst_row = static_cast<int>(blockIdx.x);
    if (dst_row >= N) return;
    const int src_row = InterleaveHalf ? ((dst_row & 1) ? (N / 2 + (dst_row >> 1)) : (dst_row >> 1))
                                       : dst_row;
    const int tid             = static_cast<int>(threadIdx.x);
    const int nblk            = K / 16;
    const __nv_bfloat16* srow = src + static_cast<std::size_t>(src_row) * K;

    float rmax = 0.0f;
    for (int b = tid; b < nblk; b += static_cast<int>(blockDim.x)) {
        const uint4 q0           = *reinterpret_cast<const uint4*>(srow + b * 16 + 0);
        const uint4 q1           = *reinterpret_cast<const uint4*>(srow + b * 16 + 8);
        const std::uint32_t w[8] = {q0.x, q0.y, q0.z, q0.w, q1.x, q1.y, q1.z, q1.w};
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float2 f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w[i]));
            rmax           = fmaxf(rmax, fmaxf(fabsf(f.x), fabsf(f.y)));
        }
    }
    __shared__ float smax[4];
    const int warp = tid >> 5;
    const int lane = tid & 31;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, o));
    if (lane == 0) smax[warp] = rmax;
    __syncthreads();
    const float row_max = fmaxf(fmaxf(smax[0], smax[1]), fmaxf(smax[2], smax[3]));
    const float s2      = row_max > 0.0f ? (row_max / (6.0f * 448.0f)) : 0.0f;
    if (tid == 0) row_scale2[dst_row] = s2;

    std::uint8_t* crow  = codes + static_cast<std::size_t>(dst_row) * (K / 2);
    std::uint8_t* scrow = scales + static_cast<std::size_t>(dst_row) * (K / 16);
    for (int b = tid; b < nblk; b += static_cast<int>(blockDim.x)) {
        const uint4 q0           = *reinterpret_cast<const uint4*>(srow + b * 16 + 0);
        const uint4 q1           = *reinterpret_cast<const uint4*>(srow + b * 16 + 8);
        const std::uint32_t w[8] = {q0.x, q0.y, q0.z, q0.w, q1.x, q1.y, q1.z, q1.w};
        float v[16];
        float bmax = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float2 f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w[i]));
            v[2 * i]       = f.x;
            v[2 * i + 1]   = f.y;
            bmax           = fmaxf(bmax, fmaxf(fabsf(f.x), fabsf(f.y)));
        }
        const float raw_sc       = (s2 > 0.0f) ? (bmax / (6.0f * s2)) : 0.0f;
        const std::uint8_t sc_u8 = __nv_cvt_float_to_fp8(raw_sc, __NV_SATFINITE, __NV_E4M3);
        scrow[b]                 = sc_u8;
        __nv_fp8_e4m3 sc_fp8;
        sc_fp8.__x      = sc_u8;
        const float eff = static_cast<float>(sc_fp8) * s2;
        const float inv = eff > 0.0f ? (1.0f / eff) : 0.0f;
        std::uint8_t packed[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            packed[i] = quant_e2m1_pair(v[2 * i] * inv, v[2 * i + 1] * inv);
        }
        uint2 out2;
        std::memcpy(&out2, packed, 8);
        *reinterpret_cast<uint2*>(crow + b * 8) = out2;
    }
}

__device__ __forceinline__ uint4 df_ld_nvfp4_u4(const void* p) {
    uint4 v;
    asm volatile("ld.global.nc.L1::no_allocate.L2::256B.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(p));
    return v;
}

__device__ __forceinline__ std::uint16_t df_ld_nvfp4_s2(const void* p) {
    std::uint16_t v;
    asm volatile("ld.global.nc.u16 %0, [%1];" : "=h"(v) : "l"(p));
    return v;
}

struct DfNvfp4Chunk {
    uint4 q;
    std::uint16_t s;
};

struct DfNvfp4Frag {
    DfNvfp4Chunk r0, r1;
    std::uint32_t x[16];
};

__device__ __forceinline__ void df_decode_and_mma(const DfNvfp4Frag& f, float (&d)[4]) {
    const std::uint32_t s0_raw = f16x2_from_e4m3x2(f.r0.s);
    const float2 s0f           = __half22float2(*reinterpret_cast<const __half2*>(&s0_raw));
    const __nv_bfloat162 s0_lo = __float2bfloat162_rn(s0f.x);
    const __nv_bfloat162 s0_hi = __float2bfloat162_rn(s0f.y);

    const std::uint32_t s1_raw = f16x2_from_e4m3x2(f.r1.s);
    const float2 s1f           = __half22float2(*reinterpret_cast<const __half2*>(&s1_raw));
    const __nv_bfloat162 s1_lo = __float2bfloat162_rn(s1f.x);
    const __nv_bfloat162 s1_hi = __float2bfloat162_rn(s1f.y);

    const std::uint32_t w0[4] = {f.r0.q.x, f.r0.q.y, f.r0.q.z, f.r0.q.w};
    const std::uint32_t w1[4] = {f.r1.q.x, f.r1.q.y, f.r1.q.z, f.r1.q.w};
#pragma unroll
    for (int w = 0; w < 4; ++w) {
        std::uint32_t a[4], b[4];
        bf16x2_from_e2m1x4(w0[w], a);
        bf16x2_from_e2m1x4(w1[w], b);
        const __nv_bfloat162 sc0 = w < 2 ? s0_lo : s0_hi;
        const __nv_bfloat162 sc1 = w < 2 ? s1_lo : s1_hi;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const __nv_bfloat162 ca = __hmul2(*reinterpret_cast<const __nv_bfloat162*>(&a[i]), sc0);
            const __nv_bfloat162 cb = __hmul2(*reinterpret_cast<const __nv_bfloat162*>(&b[i]), sc1);
            a[i]                    = *reinterpret_cast<const std::uint32_t*>(&ca);
            b[i]                    = *reinterpret_cast<const std::uint32_t*>(&cb);
        }
        mma_bf16(d[0], d[1], d[2], d[3], a[0], b[0], a[1], b[1], f.x[4 * w + 0], f.x[4 * w + 1]);
        mma_bf16(d[0], d[1], d[2], d[3], a[2], b[2], a[3], b[3], f.x[4 * w + 2], f.x[4 * w + 3]);
    }
}

// kBatched: blockIdx.x is the draft block e (x rows e * 8.., out rows e * 8..) and blockIdx.y the
// 16-row weight tile, so the blocks sharing a weight tile run back to back (one DRAM read).
template <int K, int WARPS, bool SwiGlu, bool kBatched = false>
__global__ __launch_bounds__(WARPS * 32, 6) void dflash_nvfp4_b8_kernel(
    const __nv_bfloat16* __restrict__ x, const std::uint8_t* __restrict__ codes,
    const std::uint8_t* __restrict__ scales, const float* __restrict__ row_scale2, int N,
    __nv_bfloat16* __restrict__ out) {
    constexpr int CB    = K / 2;
    constexpr int SB    = K / 16;
    constexpr int ITERS = (K / 128) / WARPS;
    static_assert((K / 128) % WARPS == 0);

    // Transposed [WARPS][4][32] layout eliminates 4-way SMEM bank conflicts on store and load.
    __shared__ float red[WARPS][4][32];
    const int tile = kBatched ? static_cast<int>(blockIdx.y) : static_cast<int>(blockIdx.x);
    if constexpr (kBatched) {
        const int e = static_cast<int>(blockIdx.x);
        x += static_cast<std::size_t>(e) * kDflashBlockSize * K;
        out += static_cast<std::size_t>(e) * kDflashBlockSize * (SwiGlu ? N / 2 : N);
    }
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int g    = lane >> 2;
    const int t    = lane & 3;

    const int row0          = tile * 16 + g;
    const std::uint8_t* w0  = codes + static_cast<std::size_t>(row0) * CB;
    const std::uint8_t* ws0 = scales + static_cast<std::size_t>(row0) * SB;

    auto load_w = [&](DfNvfp4Frag& f, int c) {
        f.r0.q = df_ld_nvfp4_u4(w0 + 16 * c);
        f.r0.s = df_ld_nvfp4_s2(ws0 + 2 * c);
        f.r1.q = df_ld_nvfp4_u4(w0 + 8 * CB + 16 * c);
        f.r1.s = df_ld_nvfp4_s2(ws0 + 8 * SB + 2 * c);
    };
    auto load_x = [&](DfNvfp4Frag& f, const __nv_bfloat16* xrow, int c) {
        const uint4* xp = reinterpret_cast<const uint4*>(xrow + 32 * c);
#pragma unroll
        for (int v = 0; v < 4; ++v) {
            const uint4 q  = xp[v];
            f.x[4 * v + 0] = q.x;
            f.x[4 * v + 1] = q.y;
            f.x[4 * v + 2] = q.z;
            f.x[4 * v + 3] = q.w;
        }
    };

    pdl_trigger();
    DfNvfp4Frag nxt;
    load_w(nxt, 4 * warp + t);
    pdl_wait();
    const __nv_bfloat16* xrow = pdl_coherent(x) + static_cast<std::size_t>(g) * K;
    load_x(nxt, xrow, 4 * warp + t);
    float d[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int it = 0; it < ITERS; ++it) {
        const DfNvfp4Frag cur = nxt;
        if (it + 1 < ITERS) {
            const int nc = 4 * (warp + (it + 1) * WARPS) + t;
            load_w(nxt, nc);
            load_x(nxt, xrow, nc);
        }
        df_decode_and_mma(cur, d);
    }

    const int ep_row0  = tile * 16 + g;
    const float sc0    = __ldg(row_scale2 + ep_row0);
    const float sc1    = __ldg(row_scale2 + ep_row0 + 8);
    red[warp][0][lane] = d[0] * sc0;
    red[warp][1][lane] = d[1] * sc0;
    red[warp][2][lane] = d[2] * sc1;
    red[warp][3][lane] = d[3] * sc1;
    __syncthreads();

    if (warp != 0) return;
    float s[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int w = 0; w < WARPS; ++w) {
        s[0] += red[w][0][lane];
        s[1] += red[w][1][lane];
        s[2] += red[w][2][lane];
        s[3] += red[w][3][lane];
    }

    if constexpr (SwiGlu) {
        const float u0 = __shfl_xor_sync(0xffffffffu, s[0], 4);
        const float u1 = __shfl_xor_sync(0xffffffffu, s[1], 4);
        const float u2 = __shfl_xor_sync(0xffffffffu, s[2], 4);
        const float u3 = __shfl_xor_sync(0xffffffffu, s[3], 4);
        if ((g & 1) == 0) {
            const int out_n = N >> 1;
            const int col0  = tile * 8 + (g >> 1);
            const int col1  = col0 + 4;
            const int tok0  = 2 * t;
            const int tok1  = tok0 + 1;
            auto swiglu     = [](float gate, float up) {
                return __float2bfloat16_rn((gate / (1.0f + expf(-gate))) * up);
            };
            out[static_cast<std::size_t>(tok0) * out_n + col0] = swiglu(s[0], u0);
            out[static_cast<std::size_t>(tok1) * out_n + col0] = swiglu(s[1], u1);
            out[static_cast<std::size_t>(tok0) * out_n + col1] = swiglu(s[2], u2);
            out[static_cast<std::size_t>(tok1) * out_n + col1] = swiglu(s[3], u3);
        }
    } else {
        const int tok0                                        = 2 * t;
        const int tok1                                        = tok0 + 1;
        out[static_cast<std::size_t>(tok0) * N + ep_row0]     = __float2bfloat16_rn(s[0]);
        out[static_cast<std::size_t>(tok1) * N + ep_row0]     = __float2bfloat16_rn(s[1]);
        out[static_cast<std::size_t>(tok0) * N + ep_row0 + 8] = __float2bfloat16_rn(s[2]);
        out[static_cast<std::size_t>(tok1) * N + ep_row0 + 8] = __float2bfloat16_rn(s[3]);
    }
}

// Batched dflash_nvfp4_b8_kernel for K = 2048: block (e, y) runs draft block e (x rows e * 8..,
// out rows e * 8..) through the TILES consecutive 16-row weight tiles y * TILES.. . Each thread
// holds its x fragments for the whole K in registers, so x is read once per block instead of once
// per tile. Per tile, every warp's MMA sequence, row scaling and the cross-warp sum are
// dflash_nvfp4_b8_kernel's, so every output equals the single-block kernel's bit for bit.
template <int WARPS, bool SwiGlu, int TILES>
__global__ __launch_bounds__(WARPS * 32, 4) void dflash_nvfp4_xr_kernel(
    const __nv_bfloat16* __restrict__ x, const std::uint8_t* __restrict__ codes,
    const std::uint8_t* __restrict__ scales, const float* __restrict__ row_scale2, int N,
    __nv_bfloat16* __restrict__ out) {
    constexpr int K     = kDflashHidden;
    constexpr int CB    = K / 2;
    constexpr int SB    = K / 16;
    constexpr int ITERS = (K / 128) / WARPS;
    static_assert((K / 128) % WARPS == 0);

    __shared__ float red[2][WARPS][4][32];
    const int e     = static_cast<int>(blockIdx.x);
    const int tile0 = static_cast<int>(blockIdx.y) * TILES;
    x += static_cast<std::size_t>(e) * kDflashBlockSize * K;
    out += static_cast<std::size_t>(e) * kDflashBlockSize * (SwiGlu ? N / 2 : N);
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int g    = lane >> 2;
    const int t    = lane & 3;

    auto load_w = [&](DfNvfp4Chunk& r0, DfNvfp4Chunk& r1, int tile, int c) {
        const std::uint8_t* w0  = codes + static_cast<std::size_t>(tile * 16 + g) * CB;
        const std::uint8_t* ws0 = scales + static_cast<std::size_t>(tile * 16 + g) * SB;
        r0.q = df_ld_nvfp4_u4(w0 + 16 * c);
        r0.s = df_ld_nvfp4_s2(ws0 + 2 * c);
        r1.q = df_ld_nvfp4_u4(w0 + 8 * CB + 16 * c);
        r1.s = df_ld_nvfp4_s2(ws0 + 8 * SB + 2 * c);
    };

    pdl_trigger();
    DfNvfp4Frag cur;
    load_w(cur.r0, cur.r1, tile0, 4 * warp + t);
    pdl_wait();
    const __nv_bfloat16* xrow = pdl_coherent(x) + static_cast<std::size_t>(g) * K;
    std::uint32_t xf[ITERS][16];
#pragma unroll
    for (int it = 0; it < ITERS; ++it) {
        const uint4* xp = reinterpret_cast<const uint4*>(xrow + 32 * (4 * (warp + it * WARPS) + t));
#pragma unroll
        for (int v = 0; v < 4; ++v) {
            const uint4 q      = xp[v];
            xf[it][4 * v + 0] = q.x;
            xf[it][4 * v + 1] = q.y;
            xf[it][4 * v + 2] = q.z;
            xf[it][4 * v + 3] = q.w;
        }
    }

#pragma unroll 1
    for (int j = 0; j < TILES; ++j) {
        const int tile = tile0 + j;
        float d[4]     = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int it = 0; it < ITERS; ++it) {
            DfNvfp4Frag f;
            f.r0 = cur.r0;
            f.r1 = cur.r1;
            if (it + 1 < ITERS) {
                load_w(cur.r0, cur.r1, tile, 4 * (warp + (it + 1) * WARPS) + t);
            } else if (j + 1 < TILES) {
                load_w(cur.r0, cur.r1, tile + 1, 4 * warp + t);
            }
#pragma unroll
            for (int i = 0; i < 16; ++i) f.x[i] = xf[it][i];
            df_decode_and_mma(f, d);
        }
        const int ep_row0 = tile * 16 + g;
        const float sc0   = __ldg(row_scale2 + ep_row0);
        const float sc1   = __ldg(row_scale2 + ep_row0 + 8);
        float(&rb)[WARPS][4][32] = red[j & 1];
        rb[warp][0][lane] = d[0] * sc0;
        rb[warp][1][lane] = d[1] * sc0;
        rb[warp][2][lane] = d[2] * sc1;
        rb[warp][3][lane] = d[3] * sc1;
        __syncthreads();
        if (warp != 0) continue;
        float s4[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int w = 0; w < WARPS; ++w) {
            s4[0] += rb[w][0][lane];
            s4[1] += rb[w][1][lane];
            s4[2] += rb[w][2][lane];
            s4[3] += rb[w][3][lane];
        }
        if constexpr (SwiGlu) {
            const float u0 = __shfl_xor_sync(0xffffffffu, s4[0], 4);
            const float u1 = __shfl_xor_sync(0xffffffffu, s4[1], 4);
            const float u2 = __shfl_xor_sync(0xffffffffu, s4[2], 4);
            const float u3 = __shfl_xor_sync(0xffffffffu, s4[3], 4);
            if ((g & 1) == 0) {
                const int out_n = N >> 1;
                const int col0  = tile * 8 + (g >> 1);
                const int col1  = col0 + 4;
                const int tok0  = 2 * t;
                const int tok1  = tok0 + 1;
                auto swiglu     = [](float gate, float up) {
                    return __float2bfloat16_rn((gate / (1.0f + expf(-gate))) * up);
                };
                out[static_cast<std::size_t>(tok0) * out_n + col0] = swiglu(s4[0], u0);
                out[static_cast<std::size_t>(tok1) * out_n + col0] = swiglu(s4[1], u1);
                out[static_cast<std::size_t>(tok0) * out_n + col1] = swiglu(s4[2], u2);
                out[static_cast<std::size_t>(tok1) * out_n + col1] = swiglu(s4[3], u3);
            }
        } else {
            const int tok0 = 2 * t;
            const int tok1 = tok0 + 1;
            out[static_cast<std::size_t>(tok0) * N + ep_row0]     = __float2bfloat16_rn(s4[0]);
            out[static_cast<std::size_t>(tok1) * N + ep_row0]     = __float2bfloat16_rn(s4[1]);
            out[static_cast<std::size_t>(tok0) * N + ep_row0 + 8] = __float2bfloat16_rn(s4[2]);
            out[static_cast<std::size_t>(tok1) * N + ep_row0 + 8] = __float2bfloat16_rn(s4[3]);
        }
    }
}

// Batched dflash_nvfp4_b8_kernel without SwiGLU for any K: block (e, y) runs draft block e (x rows
// e * 8.., out rows e * 8..) through the TILES consecutive 16-row weight tiles y * TILES.. at once.
// Each warp walks dflash_nvfp4_b8_kernel's K slices in its order and applies every x fragment it
// loads to all TILES tiles, so x is read once per block instead of once per tile. Each tile keeps
// its own accumulator, MMA order, row scaling and cross-warp sum, so every output equals the
// single-block kernel's bit for bit.
template <int K, int WARPS, int TILES>
__global__ __launch_bounds__(WARPS * 32, 3) void dflash_nvfp4_mt_kernel(
    const __nv_bfloat16* __restrict__ x, const std::uint8_t* __restrict__ codes,
    const std::uint8_t* __restrict__ scales, const float* __restrict__ row_scale2, int N,
    __nv_bfloat16* __restrict__ out) {
    constexpr int CB    = K / 2;
    constexpr int SB    = K / 16;
    constexpr int ITERS = (K / 128) / WARPS;
    static_assert((K / 128) % WARPS == 0);
    static_assert(TILES % WARPS == 0 || WARPS % TILES == 0);

    __shared__ float red[TILES][WARPS][4][32];
    const int e     = static_cast<int>(blockIdx.x);
    const int tile0 = static_cast<int>(blockIdx.y) * TILES;
    x += static_cast<std::size_t>(e) * kDflashBlockSize * K;
    out += static_cast<std::size_t>(e) * kDflashBlockSize * N;
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int g    = lane >> 2;
    const int t    = lane & 3;

    const std::uint8_t* w0  = codes + static_cast<std::size_t>(tile0 * 16 + g) * CB;
    const std::uint8_t* ws0 = scales + static_cast<std::size_t>(tile0 * 16 + g) * SB;
    auto load_w = [&](DfNvfp4Chunk (&r)[TILES][2], int c) {
#pragma unroll
        for (int j = 0; j < TILES; ++j) {
            const std::uint8_t* wj  = w0 + static_cast<std::size_t>(j) * 16 * CB;
            const std::uint8_t* wsj = ws0 + static_cast<std::size_t>(j) * 16 * SB;
            r[j][0].q = df_ld_nvfp4_u4(wj + 16 * c);
            r[j][0].s = df_ld_nvfp4_s2(wsj + 2 * c);
            r[j][1].q = df_ld_nvfp4_u4(wj + 8 * CB + 16 * c);
            r[j][1].s = df_ld_nvfp4_s2(wsj + 8 * SB + 2 * c);
        }
    };
    auto load_x = [&](std::uint32_t (&xv)[16], const __nv_bfloat16* xrow, int c) {
        const uint4* xp = reinterpret_cast<const uint4*>(xrow + 32 * c);
#pragma unroll
        for (int v = 0; v < 4; ++v) {
            const uint4 q  = xp[v];
            xv[4 * v + 0] = q.x;
            xv[4 * v + 1] = q.y;
            xv[4 * v + 2] = q.z;
            xv[4 * v + 3] = q.w;
        }
    };

    pdl_trigger();
    DfNvfp4Chunk wn[TILES][2];
    load_w(wn, 4 * warp + t);
    pdl_wait();
    const __nv_bfloat16* xrow = pdl_coherent(x) + static_cast<std::size_t>(g) * K;
    std::uint32_t xn[16];
    load_x(xn, xrow, 4 * warp + t);
    float d[TILES][4];
#pragma unroll
    for (int j = 0; j < TILES; ++j) d[j][0] = d[j][1] = d[j][2] = d[j][3] = 0.f;
#pragma unroll 1
    for (int it = 0; it < ITERS; ++it) {
        DfNvfp4Frag f[TILES];
#pragma unroll
        for (int j = 0; j < TILES; ++j) {
            f[j].r0 = wn[j][0];
            f[j].r1 = wn[j][1];
#pragma unroll
            for (int i = 0; i < 16; ++i) f[j].x[i] = xn[i];
        }
        if (it + 1 < ITERS) {
            const int nc = 4 * (warp + (it + 1) * WARPS) + t;
            load_w(wn, nc);
            load_x(xn, xrow, nc);
        }
#pragma unroll
        for (int j = 0; j < TILES; ++j) df_decode_and_mma(f[j], d[j]);
    }

#pragma unroll
    for (int j = 0; j < TILES; ++j) {
        const int ep_row0     = (tile0 + j) * 16 + g;
        const float sc0       = __ldg(row_scale2 + ep_row0);
        const float sc1       = __ldg(row_scale2 + ep_row0 + 8);
        red[j][warp][0][lane] = d[j][0] * sc0;
        red[j][warp][1][lane] = d[j][1] * sc0;
        red[j][warp][2][lane] = d[j][2] * sc1;
        red[j][warp][3][lane] = d[j][3] * sc1;
    }
    __syncthreads();
    for (int j = warp; j < TILES; j += WARPS) {
        float s4[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int w = 0; w < WARPS; ++w) {
            s4[0] += red[j][w][0][lane];
            s4[1] += red[j][w][1][lane];
            s4[2] += red[j][w][2][lane];
            s4[3] += red[j][w][3][lane];
        }
        const int ep_row0 = (tile0 + j) * 16 + g;
        const int tok0    = 2 * t;
        const int tok1    = tok0 + 1;
        out[static_cast<std::size_t>(tok0) * N + ep_row0]     = __float2bfloat16_rn(s4[0]);
        out[static_cast<std::size_t>(tok1) * N + ep_row0]     = __float2bfloat16_rn(s4[1]);
        out[static_cast<std::size_t>(tok0) * N + ep_row0 + 8] = __float2bfloat16_rn(s4[2]);
        out[static_cast<std::size_t>(tok1) * N + ep_row0 + 8] = __float2bfloat16_rn(s4[3]);
    }
}

// Weight tiles per block of the down projection (K = 6144) for nb draft blocks: 1 (the
// one-tile-per-block dflash_nvfp4_b8_kernel) for one block, else dflash_nvfp4_mt_kernel with 2
// (drafting B=8 1037 -> 997 us; 4 tiles gave 1012 us; measured 2026-12-19).
// QWENGINE_DFLASH_DOWN_TILES (1, 2, 4) overrides.
int dflash_down_tiles(int nb) {
    static const int forced = [] {
        const char* v = std::getenv("QWENGINE_DFLASH_DOWN_TILES");
        const int n   = v != nullptr ? std::atoi(v) : 0;
        return n == 1 || n == 2 || n == 4 ? n : 0;
    }();
    if (forced != 0) return forced;
    return nb <= 1 ? 1 : 2;
}

void launch_nvfp4_down(const __nv_bfloat16* x, const std::uint8_t* codes, const std::uint8_t* scales,
                       const float* row_scale2, int n, int nb, __nv_bfloat16* out,
                       cudaStream_t stream) {
    constexpr int K   = 6144;
    const int tiles   = dflash_down_tiles(nb);
    const dim3 grid(unsigned(nb), unsigned(n / 16 / tiles));
    switch (tiles) {
    case 1:
        CUDA_CHECK(pdl_launch(dflash_nvfp4_b8_kernel<K, 4, false, true>, grid, dim3(128), 0, stream,
                              x, codes, scales, row_scale2, n, out));
        break;
    case 2:
        CUDA_CHECK(pdl_launch(dflash_nvfp4_mt_kernel<K, 4, 2>, grid, dim3(128), 0, stream, x, codes,
                              scales, row_scale2, n, out));
        break;
    default:
        CUDA_CHECK(pdl_launch(dflash_nvfp4_mt_kernel<K, 4, 4>, grid, dim3(128), 0, stream, x, codes,
                              scales, row_scale2, n, out));
        break;
    }
}

// Weight tiles per block of dflash_nvfp4_xr_kernel for nb draft blocks: 1 (the one-tile-per-block
// layout) for one block, then 2, and 4 from 5 blocks (fewer x re-reads against enough blocks to
// fill the GPU; measured 2026-12-19). QWENGINE_DFLASH_XR_TILES (1, 2, 4, 8) overrides.
int dflash_xr_tiles(int nb) {
    static const int forced = [] {
        const char* v = std::getenv("QWENGINE_DFLASH_XR_TILES");
        const int n   = v != nullptr ? std::atoi(v) : 0;
        return (n == 1 || n == 2 || n == 4 || n == 8) ? n : 0;
    }();
    if (forced != 0) return forced;
    return nb <= 1 ? 1 : nb <= 4 ? 2 : 4;
}

template <bool SwiGlu>
void launch_nvfp4_xr(const __nv_bfloat16* x, const std::uint8_t* codes, const std::uint8_t* scales,
                     const float* row_scale2, int n, int nb, __nv_bfloat16* out,
                     cudaStream_t stream) {
    const int tiles = dflash_xr_tiles(nb);
    const dim3 grid(unsigned(nb), unsigned(n / 16 / tiles));
    switch (tiles) {
    case 1:
        CUDA_CHECK(pdl_launch(dflash_nvfp4_b8_kernel<kDflashHidden, 4, SwiGlu, true>, grid,
                              dim3(128), 0, stream, x, codes, scales, row_scale2, n, out));
        break;
    case 2:
        CUDA_CHECK(pdl_launch(dflash_nvfp4_xr_kernel<4, SwiGlu, 2>, grid, dim3(128), 0, stream, x,
                              codes, scales, row_scale2, n, out));
        break;
    case 4:
        CUDA_CHECK(pdl_launch(dflash_nvfp4_xr_kernel<4, SwiGlu, 4>, grid, dim3(128), 0, stream, x,
                              codes, scales, row_scale2, n, out));
        break;
    default:
        CUDA_CHECK(pdl_launch(dflash_nvfp4_xr_kernel<4, SwiGlu, 8>, grid, dim3(128), 0, stream, x,
                              codes, scales, row_scale2, n, out));
        break;
    }
}

}  // namespace

void dflash_quantize_bf16_to_nvfp4(const __nv_bfloat16* src, std::int32_t n, std::int32_t k,
                                   bool interleave_half, std::uint8_t* codes,
                                   std::uint8_t* scales, float* row_scale2, cudaStream_t stream) {
    if (n <= 0 || k <= 0 || (k % 16) != 0) {
        throw std::invalid_argument("dflash_quantize_bf16_to_nvfp4: invalid dimensions");
    }
    if (interleave_half) {
        if ((n % 2) != 0) throw std::invalid_argument("dflash_quantize_bf16_to_nvfp4: odd N");
        dflash_quant_nvfp4_row_kernel<true><<<dim3(unsigned(n)), 128, 0, stream>>>(
            src, n, k, codes, scales, row_scale2);
    } else {
        dflash_quant_nvfp4_row_kernel<false><<<dim3(unsigned(n)), 128, 0, stream>>>(
            src, n, k, codes, scales, row_scale2);
    }
    CUDA_CHECK(cudaGetLastError());
}

void dflash_mlp_nvfp4(const __nv_bfloat16* x, const std::uint8_t* gu_codes,
                      const std::uint8_t* gu_scales, const float* gu_s2,
                      const std::uint8_t* dn_codes, const std::uint8_t* dn_scales,
                      const float* dn_s2, __nv_bfloat16* mid_h, __nv_bfloat16* out,
                      cudaStream_t stream) {
    constexpr int H = kDflashHidden;  // 2048
    constexpr int I = 6144;
    CUDA_CHECK(pdl_launch(dflash_nvfp4_b8_kernel<H, 4, true>, dim3(unsigned((2 * I) / 16)),
                          dim3(128), 0, stream, x, gu_codes, gu_scales, gu_s2, 2 * I, mid_h));
    CUDA_CHECK(pdl_launch(dflash_nvfp4_b8_kernel<I, 4, false>, dim3(unsigned(H / 16)), dim3(128),
                          0, stream, mid_h, dn_codes, dn_scales, dn_s2, H, out));
}

void dflash_mlp_nvfp4_batched(const __nv_bfloat16* x, const std::uint8_t* gu_codes,
                              const std::uint8_t* gu_scales, const float* gu_s2,
                              const std::uint8_t* dn_codes, const std::uint8_t* dn_scales,
                              const float* dn_s2, std::int32_t nb, __nv_bfloat16* mid_h,
                              __nv_bfloat16* out, cudaStream_t stream) {
    if (nb < 1 || nb > kDflashMaxBatchEntries) {
        throw std::invalid_argument("dflash_mlp_nvfp4_batched: bad nb");
    }
    constexpr int H = kDflashHidden;  // 2048
    constexpr int I = 6144;
    launch_nvfp4_xr<true>(x, gu_codes, gu_scales, gu_s2, 2 * I, nb, mid_h, stream);
    launch_nvfp4_down(mid_h, dn_codes, dn_scales, dn_s2, H, nb, out, stream);
}

void dflash_linear_nvfp4_b8_batched(const __nv_bfloat16* x, const std::uint8_t* codes,
                                    const std::uint8_t* scales, const float* row_scale2,
                                    std::int32_t n, std::int32_t nb, __nv_bfloat16* out,
                                    cudaStream_t stream) {
    if (n <= 0 || (n % 16) != 0 || nb < 1 || nb > kDflashMaxBatchEntries) {
        throw std::invalid_argument("dflash_linear_nvfp4_b8_batched: bad n or nb");
    }
    if ((n / 16) % 8 != 0) {
        throw std::invalid_argument("dflash_linear_nvfp4_b8_batched: n must be a multiple of 128");
    }
    launch_nvfp4_xr<false>(x, codes, scales, row_scale2, n, nb, out, stream);
}

void dflash_linear_nvfp4_b8(const __nv_bfloat16* x, const std::uint8_t* codes,
                            const std::uint8_t* scales, const float* row_scale2, std::int32_t n,
                            __nv_bfloat16* out, cudaStream_t stream) {
    if (n <= 0 || (n % 16) != 0) {
        throw std::invalid_argument("dflash_linear_nvfp4_b8: n must be a positive multiple of 16");
    }
    CUDA_CHECK(pdl_launch(dflash_nvfp4_b8_kernel<kDflashHidden, 4, false>, dim3(unsigned(n / 16)),
                          dim3(128), 0, stream, x, codes, scales, row_scale2, n, out));
}

}  // namespace qwengine::kernels
