// Modified for qwengine from cinference:src/ops/kv_cache/append/k8v4_kernel.cuh @ 383e5db. See NOTICE.
// qwengine: single sequence (identity page table), per-token positions, two KV heads, V read in
// place from the fused qkv projection, plus a BF16 cache with a plain copy append.
#include "kernels/qsa/qsa.h"

#include "core/device.h"
#include "kernels/common/memory.cuh"
#include "kernels/common/pdl.cuh"
#include "kernels/common/warp.cuh"
#include "kernels/qsa/fp8_e4m3_row_codec.cuh"
#include "kernels/qsa/hadamard_d256.cuh"
#include "kernels/qsa/nvfp4_group16_codec.cuh"
#include "kernels/qsa/paged_kv_address.cuh"
#include "kernels/qsa/qsa_common.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <cstdint>
#include <stdexcept>

namespace qwengine::kernels {
namespace {

using Geometry = qsa::KvGeometry;
constexpr int kWarps = 8;

// Row-256 E4M3 codec with an FP16 per-(token, head) scale, after the fixed FP32 normalized
// Hadamard rotation: K of K8V4 and K8V8, and V of K8V8.
__device__ __forceinline__ void append_fp8_row(const __nv_bfloat16* __restrict__ row,
                                               std::uint8_t* __restrict__ codes,
                                               __half* __restrict__ scales, int kv_head,
                                               int physical_page, int page_offset, int lane) {
    float values[8];
    float local_absmax = 0.0F;
#pragma unroll
    for (int r = 0; r < 8; ++r) values[r] = __bfloat162float(row[lane + 32 * r]);
    normalized_hadamard_d256_inplace(values, lane);
#pragma unroll
    for (float value : values) local_absmax = fmaxf(local_absmax, fabsf(value));
    const auto quant = kv_cache_fp8_quant_params(warp_max(local_absmax));
#pragma unroll
    for (int r = 0; r < 8; ++r) {
        const int d = lane + 32 * r;
        codes[kv_cache_fp8_code_index<Geometry>(physical_page, kv_head, d, page_offset)] =
            kv_cache_fp8_quant_code(values[r], quant.inverse_scale);
    }
    if (lane == 0) {
        scales[kv_cache_fp8_scale_index<Geometry>(physical_page, kv_head, page_offset)] =
            quant.scale;
    }
}

__device__ __forceinline__ void append_nvfp4_row(const __nv_bfloat16* __restrict__ row,
                                                 std::uint8_t* __restrict__ cache_codes,
                                                 std::uint8_t* __restrict__ cache_scales,
                                                 int kv_head, int physical_page, int page_offset,
                                                 int lane, float* scratch) {
    float values[8];
#pragma unroll
    for (int r = 0; r < 8; ++r) values[r] = __bfloat162float(row[lane + 32 * r]);
    normalized_hadamard_d256_inplace(values, lane);
#pragma unroll
    for (int r = 0; r < 8; ++r) scratch[lane + 32 * r] = values[r];
    __syncwarp();
    if (lane < kKVCacheNvfp4Groups) {
        const auto quantized = kv_cache_nvfp4_quantize_group16(scratch + lane * kKVCacheNvfp4Group);
        const std::int64_t code_offset = kv_cache_nvfp4_code_index<Geometry>(
            physical_page, kv_head, lane * kKVCacheNvfp4Group, page_offset);
        store_vec(cache_codes + code_offset, make_uint2(quantized.codes_lo, quantized.codes_hi));
        cache_scales[kv_cache_nvfp4_scale_index<Geometry>(physical_page, kv_head, lane, page_offset)] =
            quantized.scale;
    }
    __syncwarp();
}

// Asymmetric K8V4 row: K uses the row-256 E4M3 codec, V the group-16 packed E2M1 codec; both
// operands receive the fixed FP32 normalized Hadamard rotation first.
__device__ __forceinline__ void append_k8v4_row(const __nv_bfloat16* __restrict__ k_row,
                                                const __nv_bfloat16* __restrict__ v_row,
                                                std::uint8_t* __restrict__ cache_k,
                                                std::uint8_t* __restrict__ cache_v,
                                                __half* __restrict__ scale_k,
                                                std::uint8_t* __restrict__ scale_v, int kv_head,
                                                int physical_page, int page_offset, int lane,
                                                float* scratch) {
    append_fp8_row(k_row, cache_k, scale_k, kv_head, physical_page, page_offset, lane);
    append_nvfp4_row(v_row, cache_v, scale_v, kv_head, physical_page, page_offset, lane, scratch);
}

// Symmetric K4V4: both K and V use Hadamard-rotated group-16 NVFP4 (288 B/head = 5.625 GiB @ 1M ctx).
__launch_bounds__(kWarps * 32) __global__
    void qsa_kv_append_k4v4_kernel(const __nv_bfloat16* __restrict__ k,
                                   const __nv_bfloat16* __restrict__ v, std::int64_t v_ld,
                                   const std::int32_t* __restrict__ positions,
                                   std::uint8_t* __restrict__ cache_k,
                                   std::uint8_t* __restrict__ cache_v,
                                   std::uint8_t* __restrict__ scale_k,
                                   std::uint8_t* __restrict__ scale_v, std::int32_t tokens) {
    __shared__ float scratch[kWarps][qsa::kHeadDim];
    pdl_trigger();
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int unit = static_cast<int>(blockIdx.x) * kWarps + warp;
    if (unit >= tokens * qsa::kKvHeads) return;
    const int kv_head  = unit % qsa::kKvHeads;
    const int token    = unit / qsa::kKvHeads;
    const int position = positions[token];
    const int page     = paged_kv_physical_page(position);
    const int offset   = position & kPagedKVPageMask;
    pdl_wait();
    append_nvfp4_row(pdl_coherent(k) + (static_cast<std::int64_t>(token) * qsa::kKvHeads + kv_head) *
                                           qsa::kHeadDim,
                     cache_k, scale_k, kv_head, page, offset, lane, scratch[warp]);
    append_nvfp4_row(pdl_coherent(v) + static_cast<std::int64_t>(token) * v_ld + kv_head * qsa::kHeadDim,
                     cache_v, scale_v, kv_head, page, offset, lane, scratch[warp]);
}

// Programmatic dependents (pdl.cuh): K and V are read after pdl_wait() through coherent loads.
__launch_bounds__(kWarps * 32) __global__
    void qsa_kv_append_k8v4_kernel(const __nv_bfloat16* __restrict__ k,
                                   const __nv_bfloat16* __restrict__ v, std::int64_t v_ld,
                                   const std::int32_t* __restrict__ positions,
                                   std::uint8_t* __restrict__ cache_k,
                                   std::uint8_t* __restrict__ cache_v,
                                   __half* __restrict__ scale_k,
                                   std::uint8_t* __restrict__ scale_v, std::int32_t tokens) {
    __shared__ float scratch[kWarps][qsa::kHeadDim];
    pdl_trigger();
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int unit = static_cast<int>(blockIdx.x) * kWarps + warp;
    if (unit >= tokens * qsa::kKvHeads) return;
    const int kv_head  = unit % qsa::kKvHeads;
    const int token    = unit / qsa::kKvHeads;
    const int position = positions[token];
    pdl_wait();
    append_k8v4_row(pdl_coherent(k) + (static_cast<std::int64_t>(token) * qsa::kKvHeads + kv_head) *
                                          qsa::kHeadDim,
                    pdl_coherent(v) + static_cast<std::int64_t>(token) * v_ld + kv_head * qsa::kHeadDim,
                    cache_k, cache_v, scale_k, scale_v, kv_head, paged_kv_physical_page(position),
                    position & kPagedKVPageMask, lane, scratch[warp]);
}

// K8V8: K and V both use the row-256 E4M3 codec (one warp per (token, KV head)).
__launch_bounds__(kWarps * 32) __global__
    void qsa_kv_append_k8v8_kernel(const __nv_bfloat16* __restrict__ k,
                                   const __nv_bfloat16* __restrict__ v, std::int64_t v_ld,
                                   const std::int32_t* __restrict__ positions,
                                   std::uint8_t* __restrict__ cache_k,
                                   std::uint8_t* __restrict__ cache_v,
                                   __half* __restrict__ scale_k, __half* __restrict__ scale_v,
                                   std::int32_t tokens) {
    pdl_trigger();
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int unit = static_cast<int>(blockIdx.x) * kWarps + warp;
    if (unit >= tokens * qsa::kKvHeads) return;
    const int kv_head  = unit % qsa::kKvHeads;
    const int token    = unit / qsa::kKvHeads;
    const int position = positions[token];
    const int page     = paged_kv_physical_page(position);
    const int offset   = position & kPagedKVPageMask;
    pdl_wait();
    append_fp8_row(pdl_coherent(k) + (static_cast<std::int64_t>(token) * qsa::kKvHeads + kv_head) *
                                         qsa::kHeadDim,
                   cache_k, scale_k, kv_head, page, offset, lane);
    append_fp8_row(pdl_coherent(v) + static_cast<std::int64_t>(token) * v_ld + kv_head * qsa::kHeadDim,
                   cache_v, scale_v, kv_head, page, offset, lane);
}

// One warp copies one (token, KV head) row of K and of V: 512 bytes each, 16 bytes per lane.
__launch_bounds__(kWarps * 32) __global__
    void qsa_kv_append_bf16_kernel(const __nv_bfloat16* __restrict__ k,
                                   const __nv_bfloat16* __restrict__ v, std::int64_t v_ld,
                                   const std::int32_t* __restrict__ positions,
                                   __nv_bfloat16* __restrict__ cache_k,
                                   __nv_bfloat16* __restrict__ cache_v, std::int32_t tokens) {
    pdl_trigger();
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int unit = static_cast<int>(blockIdx.x) * kWarps + warp;
    if (unit >= tokens * qsa::kKvHeads) return;
    const int kv_head  = unit % qsa::kKvHeads;
    const int token    = unit / qsa::kKvHeads;
    const int position = positions[token];
    const std::int64_t dst =
        paged_kv_position_offset<qsa::kHeadDim, qsa::kKvHeads>(kv_head, position, lane * 8);
    pdl_wait();
    const __nv_bfloat16* k_row =
        pdl_coherent(k) + (static_cast<std::int64_t>(token) * qsa::kKvHeads + kv_head) * qsa::kHeadDim;
    const __nv_bfloat16* v_row =
        pdl_coherent(v) + static_cast<std::int64_t>(token) * v_ld + kv_head * qsa::kHeadDim;
    store_vec(cache_k + dst, load_vec<int4>(k_row + lane * 8));
    store_vec(cache_v + dst, load_vec<int4>(v_row + lane * 8));
}

// Fused Q/K RMSNorm + RoPE + K8V8 KV-cache append: one warp (1 CTA) per unit,
// 20 units per token = 16 Q heads + 2 K heads (norm+rope -> smem -> FP8 Hadamard append)
// + 2 V heads (FP8 Hadamard append directly from qkv). Eliminates ws.k roundtrip & 1 launch/layer.
constexpr int kFusedUnitsPerToken = qsa::kHeads + 2 * qsa::kKvHeads;  // 20
constexpr int kFusedHeadPairs     = qsa::kHeadDim / 2;                // 128
constexpr int kFusedRotaryPairs   = 16;

__global__ __launch_bounds__(32, 8) void qsa_qk_norm_rope_kv_append_k8v8_kernel(
    const __nv_bfloat16* __restrict__ qkv, const float* __restrict__ q_weight,
    const float* __restrict__ k_weight, const std::int32_t* __restrict__ positions,
    const std::int32_t* __restrict__ mrope_pos, std::int32_t mrope_ld,
    const std::int32_t* __restrict__ rope_delta_dev, __nv_bfloat162* __restrict__ q_out,
    std::uint8_t* __restrict__ cache_k, std::uint8_t* __restrict__ cache_v,
    __half* __restrict__ scale_k, __half* __restrict__ scale_v) {
    __shared__ __nv_bfloat162 s_k[kFusedHeadPairs];
    pdl_trigger();
    const int lane  = static_cast<int>(threadIdx.x);
    const int unit  = static_cast<int>(blockIdx.x);
    const int token = unit / kFusedUnitsPerToken;
    const int sub   = unit - token * kFusedUnitsPerToken;

    if (sub >= qsa::kHeads + qsa::kKvHeads) {
        // V head: directly quantize and store V from qkv into cache_v.
        const int kv_head  = sub - (qsa::kHeads + qsa::kKvHeads);
        const int position = pdl_load_settled(&positions[token]);
        const int page     = paged_kv_physical_page(position);
        const int offset   = position & kPagedKVPageMask;
        pdl_wait();
        const __nv_bfloat16* v_row = pdl_coherent(qkv) +
                                     static_cast<std::int64_t>(token) * qsa::kQkvLd +
                                     qsa::kValueCol + kv_head * qsa::kHeadDim;
        append_fp8_row(v_row, cache_v, scale_v, kv_head, page, offset, lane);
        return;
    }

    const bool query = sub < qsa::kHeads;
    const auto* weight = reinterpret_cast<const float2*>(query ? q_weight : k_weight);
    float2 weights[4];
#pragma unroll
    for (int step = 0; step < 4; ++step) weights[step] = weight[lane + step * kWarpSize];
    const std::int32_t position   = pdl_load_settled(&positions[token]);
    const std::int32_t rope_delta = rope_delta_dev != nullptr ? pdl_load_settled(rope_delta_dev) : 0;
    const int frequency           = 2 * (lane & (kFusedRotaryPairs - 1));
    float s0, c0, s1, c1;
    qsa_rope_sincos(qsa_rope_position(position, token, frequency, mrope_pos, mrope_ld, rope_delta),
                    frequency, &s0, &c0);
    qsa_rope_sincos(
        qsa_rope_position(position, token, frequency + 1, mrope_pos, mrope_ld, rope_delta),
        frequency + 1, &s1, &c1);
    pdl_wait();
    const std::int64_t in_offset =
        static_cast<std::int64_t>(token) * qsa::kQkvLd +
        (query ? sub * 2 * qsa::kHeadDim : qsa::kKeyCol + (sub - qsa::kHeads) * qsa::kHeadDim);
    const auto* x = reinterpret_cast<const __nv_bfloat162*>(pdl_coherent(qkv) + in_offset);
    float2 values[4];
    float sum = 0.0f;
#pragma unroll
    for (int step = 0; step < 4; ++step) {
        const int pair = lane + step * kWarpSize;
        values[step]   = __bfloat1622float2(x[pair]);
        sum = __fadd_rn(sum, __fmaf_rn(values[step].x, values[step].x,
                                       __fmul_rn(values[step].y, values[step].y)));
    }
    sum             = warp_sum(sum);
    const float inv = rsqrtf(sum / static_cast<float>(qsa::kHeadDim) + qsa::kEps);

    __nv_bfloat162 out[4];
#pragma unroll
    for (int step = 0; step < 4; ++step) {
        out[step] = __floats2bfloat162_rn(values[step].x * inv * weights[step].x,
                                          values[step].y * inv * weights[step].y);
    }
    const float2 own     = __bfloat1622float2(out[0]);
    const float2 partner = make_float2(__shfl_xor_sync(kFullWarpMask, own.x, kFusedRotaryPairs),
                                       __shfl_xor_sync(kFullWarpMask, own.y, kFusedRotaryPairs));
    const bool first_half = lane < kFusedRotaryPairs;
    const float2 rotated_x =
        rope_rotate_pair(first_half ? own.x : partner.x, first_half ? partner.x : own.x, c0, s0);
    const float2 rotated_y =
        rope_rotate_pair(first_half ? own.y : partner.y, first_half ? partner.y : own.y, c1, s1);
    out[0] = first_half ? __floats2bfloat162_rn(rotated_x.x, rotated_y.x)
                        : __floats2bfloat162_rn(rotated_x.y, rotated_y.y);

    if (query) {
        __nv_bfloat162* dst =
            q_out + (static_cast<std::int64_t>(token) * qsa::kHeads + sub) * kFusedHeadPairs;
#pragma unroll
        for (int step = 0; step < 4; ++step) dst[lane + step * kWarpSize] = out[step];
    } else {
        const int kv_head = sub - qsa::kHeads;
#pragma unroll
        for (int step = 0; step < 4; ++step) s_k[lane + step * kWarpSize] = out[step];
        __syncwarp();
        append_fp8_row(reinterpret_cast<const __nv_bfloat16*>(s_k), cache_k, scale_k, kv_head,
                       paged_kv_physical_page(position), position & kPagedKVPageMask, lane);
    }
}

std::size_t pages_for(std::int32_t capacity_tokens) {
    if (capacity_tokens < 0) throw std::invalid_argument("qsa kv: negative capacity");
    return static_cast<std::size_t>((capacity_tokens + kQsaKvPageTokens - 1) / kQsaKvPageTokens);
}

}  // namespace

size_t qsa_kv_bytes_per_token(QsaKvFormat format) {
    switch (format) {
    case QsaKvFormat::K8V4: return 2u * 402u;  // per head: K 256 + 2 B scale, V 128 + 16 scales
    case QsaKvFormat::K8V8: return 2u * 516u;  // per head: K 256 + 2 B scale, V 256 + 2 B scale
    case QsaKvFormat::K4V4: return 2u * 288u;  // per head: K 128 + 16 scales, V 128 + 16 scales
    case QsaKvFormat::BF16: return 2u * 2u * 256u * 2u;
    }
    throw std::invalid_argument("qsa kv: unknown format");
}

size_t qsa_kv_layer_bytes(QsaKvFormat format, int32_t capacity_tokens) {
    // Every plane is a whole number of 256-byte units per page, so plane offsets stay aligned.
    return pages_for(capacity_tokens) * kQsaKvPageTokens * qsa_kv_bytes_per_token(format);
}

std::array<QsaKvPlane, 4> qsa_kv_planes(QsaKvFormat format, int32_t capacity_tokens) {
    const std::size_t heads_tokens = pages_for(capacity_tokens) * kQsaKvPageTokens * qsa::kKvHeads;
    // Bytes per (token, head) of k, k_scale, v, v_scale.
    std::array<std::size_t, 4> unit{};
    if (format == QsaKvFormat::K8V4) unit = {256, 2, 128, 16};
    else if (format == QsaKvFormat::K8V8) unit = {256, 2, 256, 2};
    else if (format == QsaKvFormat::K4V4) unit = {128, 16, 128, 16};
    else unit = {qsa::kHeadDim * 2, qsa::kHeadDim * 2, 0, 0};
    std::array<QsaKvPlane, 4> planes{};
    std::size_t offset = 0;
    for (std::size_t i = 0; i < 4; ++i) {
        planes[i] = {offset, heads_tokens * unit[i]};
        offset += planes[i].bytes;
    }
    return planes;
}

QsaKvCache qsa_kv_cache_view(QsaKvFormat format, void* base, int32_t capacity_tokens) {
    const auto planes = qsa_kv_planes(format, capacity_tokens);
    auto* bytes       = static_cast<std::uint8_t*>(base);
    QsaKvCache cache;
    cache.format          = format;
    cache.capacity_tokens = static_cast<int32_t>(pages_for(capacity_tokens) * kQsaKvPageTokens);
    cache.k               = bytes + planes[0].offset;
    if (format == QsaKvFormat::BF16) {
        cache.v       = bytes + planes[1].offset;
        cache.k_scale = nullptr;
        cache.v_scale = nullptr;
    } else {
        cache.k_scale = bytes + planes[1].offset;
        cache.v       = bytes + planes[2].offset;
        cache.v_scale = bytes + planes[3].offset;
    }
    return cache;
}

void qsa_kv_append(const QsaKvCache& cache, const __nv_bfloat16* k, const __nv_bfloat16* v,
                   int64_t v_ld, const int32_t* positions, int32_t tokens, cudaStream_t stream) {
    if (tokens <= 0) return;
    const int units = tokens * qsa::kKvHeads;
    const int grid  = (units + kWarps - 1) / kWarps;
    if (cache.format == QsaKvFormat::K8V4) {
        CUDA_CHECK(pdl_launch(qsa_kv_append_k8v4_kernel, dim3(grid), dim3(kWarps * 32), 0, stream, k, v,
                              v_ld, positions, static_cast<std::uint8_t*>(cache.k),
                              static_cast<std::uint8_t*>(cache.v), static_cast<__half*>(cache.k_scale),
                              static_cast<std::uint8_t*>(cache.v_scale), tokens));
    } else if (cache.format == QsaKvFormat::K8V8) {
        CUDA_CHECK(pdl_launch(qsa_kv_append_k8v8_kernel, dim3(grid), dim3(kWarps * 32), 0, stream, k, v,
                              v_ld, positions, static_cast<std::uint8_t*>(cache.k),
                              static_cast<std::uint8_t*>(cache.v), static_cast<__half*>(cache.k_scale),
                              static_cast<__half*>(cache.v_scale), tokens));
    } else if (cache.format == QsaKvFormat::K4V4) {
        CUDA_CHECK(pdl_launch(qsa_kv_append_k4v4_kernel, dim3(grid), dim3(kWarps * 32), 0, stream, k, v,
                              v_ld, positions, static_cast<std::uint8_t*>(cache.k),
                              static_cast<std::uint8_t*>(cache.v),
                              static_cast<std::uint8_t*>(cache.k_scale),
                              static_cast<std::uint8_t*>(cache.v_scale), tokens));
    } else {
        CUDA_CHECK(pdl_launch(qsa_kv_append_bf16_kernel, dim3(grid), dim3(kWarps * 32), 0, stream, k, v,
                              v_ld, positions, static_cast<__nv_bfloat16*>(cache.k),
                              static_cast<__nv_bfloat16*>(cache.v), tokens));
    }
}

void qsa_qk_norm_rope_kv_append(const QsaKvCache& cache, const __nv_bfloat16* qkv,
                                const float* q_norm, const float* k_norm, const int32_t* positions,
                                int32_t tokens, __nv_bfloat16* q_out, __nv_bfloat16* k_scratch,
                                cudaStream_t stream, const int32_t* mrope_pos, int32_t mrope_ld,
                                const int32_t* rope_delta_dev) {
    if (tokens <= 0) return;
    if (cache.format == QsaKvFormat::K8V8) {
        CUDA_CHECK(pdl_launch(qsa_qk_norm_rope_kv_append_k8v8_kernel,
                              dim3(static_cast<unsigned>(tokens * kFusedUnitsPerToken)), dim3(32),
                              0, stream, qkv, q_norm, k_norm, positions, mrope_pos, mrope_ld,
                              rope_delta_dev, reinterpret_cast<__nv_bfloat162*>(q_out),
                              static_cast<std::uint8_t*>(cache.k),
                              static_cast<std::uint8_t*>(cache.v),
                              static_cast<__half*>(cache.k_scale),
                              static_cast<__half*>(cache.v_scale)));
        return;
    }
    qsa_qk_norm_rope(qkv, q_norm, k_norm, positions, tokens, q_out, k_scratch, stream, mrope_pos,
                     mrope_ld, rope_delta_dev);
    qsa_kv_append(cache, k_scratch, qkv + qsa::kValueCol, qsa::kQkvLd, positions, tokens, stream);
}

}  // namespace qwengine::kernels
