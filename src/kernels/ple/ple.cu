// PLE kernels for Qwen4-35B-A3B: FP8 E4M3 n-gram row dequantization, the gated value / dilated
// conv mixer, and the conv-state fold used by speculative rollback.
#include "kernels/ple/ple.h"

#include "core/device.h"
#include "core/model_dims.h"
#include "kernels/common/math.h"
#include "kernels/common/pdl.cuh"

#include <cuda_fp8.h>

#include <cstdint>
#include <stdexcept>

namespace qwengine::kernels {
namespace {

using dims::kHidden;
using dims::kPleConvState;
using dims::kStreamHidden;

inline constexpr int kTokenRawBytes  = dims::kPleHeads * dims::kPleRowBytes;  // 16 * 128 = 2048
inline constexpr int kDequantThreads = kHidden / 8;                           // 256
static_assert(kTokenRawBytes == kHidden);
static_assert(dims::kPleHeadDim * dims::kPleHeads == kHidden);

__device__ __forceinline__ uint2 load_relaxed_sys_u2(const void* p) {
    uint2 v;
    asm volatile("ld.relaxed.sys.global.v2.u32 {%0,%1}, [%2];"
                 : "=r"(v.x), "=r"(v.y)
                 : "l"(p)
                 : "memory");
    return v;
}

__device__ __forceinline__ std::uint32_t load_relaxed_sys_u32(const void* p) {
    std::uint32_t v;
    asm volatile("ld.relaxed.sys.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
}

__device__ __forceinline__ std::uint8_t load_relaxed_sys_u8(const void* p) {
    std::uint32_t v;
    asm volatile("ld.relaxed.sys.global.u8 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return static_cast<std::uint8_t>(v);
}

inline constexpr int kInt4RowBytes      = 72;
inline constexpr int kTokenInt4RawBytes = dims::kPleHeads * kInt4RowBytes;  // 16 * 72 = 1152

// One CTA per token: 256 threads = 16 heads x 16 threads/head.
// Each thread reads 4 packed bytes (8 nibbles) + 1 FP8-E4M3 group-16 scale byte and writes 8 BF16s.
__launch_bounds__(kDequantThreads) __global__
    void ple_dequant_int4_kernel(const std::uint8_t* rows, float scale_div_7_5, __nv_bfloat16* E) {
    pdl_trigger();
    const int t    = static_cast<int>(blockIdx.x);
    const int tid  = static_cast<int>(threadIdx.x);
    const int head = tid >> 4;  // 0..15
    const int sub  = tid & 15;  // 0..15 (8 elements per thread, 2 threads per group-16)
    const std::uint8_t* hrow =
        rows + static_cast<std::int64_t>(t) * kTokenInt4RawBytes + head * kInt4RowBytes;
    const std::uint32_t packed = load_relaxed_sys_u32(hrow + sub * 4);
    const std::uint8_t sb      = load_relaxed_sys_u8(hrow + 64 + (sub >> 1));
    pdl_wait();

    __nv_fp8_e4m3 f8;
    f8.__x         = sb;
    const float sc = static_cast<float>(f8) * scale_div_7_5;

    __align__(16) __nv_bfloat16 out[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int u = static_cast<int>((packed >> (4 * i)) & 0xFu);
        out[i]      = __float2bfloat16_rn((static_cast<float>(u) - 7.5f) * sc);
    }
    *reinterpret_cast<uint4*>(E + static_cast<std::int64_t>(t) * kHidden + tid * 8) =
        *reinterpret_cast<const uint4*>(out);
}

// One CTA per token: 256 threads x 8 FP8 elements = 2048 BF16 outputs.
__launch_bounds__(kDequantThreads) __global__
    void ple_dequant_fp8_kernel(const std::uint8_t* rows, float scale, __nv_bfloat16* E) {
    pdl_trigger();
    const int t   = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const std::uint8_t* src = rows + static_cast<std::int64_t>(t) * kTokenRawBytes + tid * 8;
    const uint2 q           = load_relaxed_sys_u2(src);
    pdl_wait();

    const std::uint32_t words[2] = {q.x, q.y};
    __align__(16) __nv_bfloat16 out[8];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        __nv_fp8x2_e4m3 lo, hi;
        lo.__x         = static_cast<__nv_fp8x2_storage_t>(words[i] & 0xffffu);
        hi.__x         = static_cast<__nv_fp8x2_storage_t>(words[i] >> 16);
        const float2 a = static_cast<float2>(lo);
        const float2 b = static_cast<float2>(hi);
        out[4 * i + 0] = __float2bfloat16_rn(a.x * scale);
        out[4 * i + 1] = __float2bfloat16_rn(a.y * scale);
        out[4 * i + 2] = __float2bfloat16_rn(b.x * scale);
        out[4 * i + 3] = __float2bfloat16_rn(b.y * scale);
    }
    *reinterpret_cast<uint4*>(E + static_cast<std::int64_t>(t) * kHidden + tid * 8) =
        *reinterpret_cast<const uint4*>(out);
}

// One CTA per token: 256 threads = 16 heads x 16 threads/head (each thread loads 8 FP8 bytes =
// 128 B coalesced per half-warp directly from VRAM-resident PLE table and writes 8 BF16 outputs).
__launch_bounds__(kDequantThreads) __global__ void ple_gather_dequant_fp8_kernel(
    PleDeviceTable table, const std::int32_t* __restrict__ tokens,
    const std::int32_t* __restrict__ history_dev, std::int32_t prev1_host, std::int32_t prev2_host,
    __nv_bfloat16* __restrict__ E) {
    pdl_wait();
    pdl_trigger();
    tokens = pdl_coherent(tokens);
    if (history_dev != nullptr) { history_dev = pdl_coherent(history_dev); }

    const int t    = static_cast<int>(blockIdx.x);
    const int tid  = static_cast<int>(threadIdx.x);
    const int head = tid >> 4;  // 0..15
    const int sub  = tid & 15;  // 0..15 (8 bytes per thread -> 128 B row)

    const std::int32_t p1 = history_dev != nullptr ? history_dev[0] : prev1_host;
    const std::int32_t p2 = history_dev != nullptr ? history_dev[1] : prev2_host;

    const std::int32_t x0     = tokens[t];
    const std::int32_t h1     = (t == 0) ? p1 : tokens[t - 1];
    const std::int32_t h2_raw = (t == 0) ? p2 : (t == 1 ? p1 : tokens[t - 2]);
    const std::int32_t h2     = (h1 == table.eos) ? table.eos : h2_raw;

    const std::int64_t mixed2 = (static_cast<std::int64_t>(x0) * table.multipliers[0]) ^
                                (static_cast<std::int64_t>(h1) * table.multipliers[1]);
    const std::int64_t mixed  = (head < 8)
                                    ? mixed2
                                    : (mixed2 ^ (static_cast<std::int64_t>(h2) * table.multipliers[2]));
    const std::uint64_t row =
        static_cast<std::uint64_t>(mixed % table.head_sizes[head] + table.head_offsets[head]);

    const std::uint8_t* src =
        table.data + row * static_cast<std::uint64_t>(dims::kPleRowBytes) + sub * 8;
    const uint2 q = *reinterpret_cast<const uint2*>(src);

    const float scale            = table.weight_scale;
    const std::uint32_t words[2] = {q.x, q.y};
    __align__(16) __nv_bfloat16 out[8];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        __nv_fp8x2_e4m3 lo, hi;
        lo.__x         = static_cast<__nv_fp8x2_storage_t>(words[i] & 0xffffu);
        hi.__x         = static_cast<__nv_fp8x2_storage_t>(words[i] >> 16);
        const float2 a = static_cast<float2>(lo);
        const float2 b = static_cast<float2>(hi);
        out[4 * i + 0] = __float2bfloat16_rn(a.x * scale);
        out[4 * i + 1] = __float2bfloat16_rn(a.y * scale);
        out[4 * i + 2] = __float2bfloat16_rn(b.x * scale);
        out[4 * i + 3] = __float2bfloat16_rn(b.y * scale);
    }
    *reinterpret_cast<uint4*>(E + static_cast<std::int64_t>(t) * kHidden + tid * 8) =
        *reinterpret_cast<const uint4*>(out);
}

// ---------------------------------------------------------------- ple_mix

inline constexpr int kMixThreads   = 256;
inline constexpr int kMixPerThread = kHidden / kMixThreads;  // 8
static_assert(kMixPerThread * kMixThreads == kHidden);

// Deterministic block sum (fixed shuffle tree, warps summed in order); result in every thread.
__device__ __forceinline__ float ple_block_sum(float v, float* red) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) { v += __shfl_xor_sync(0xffffffffu, v, offset); }
    __syncthreads();
    if ((threadIdx.x & 31) == 0) { red[threadIdx.x >> 5] = v; }
    __syncthreads();
    float s = 0.0f;
#pragma unroll
    for (int w = 0; w < kMixThreads / 32; ++w) { s += red[w]; }
    return s;
}

__device__ __forceinline__ float round_bf16(float x) {
    return __bfloat162float(__float2bfloat16_rn(x));
}

// Phase 1, one CTA per (stream s, token t): Kn, Qn, the gate, GV and c of one 2048 group.
__launch_bounds__(kMixThreads) __global__
    void ple_gate_kernel(const float* X, const __nv_bfloat16* K, const __nv_bfloat16* V,
                         PleMixWeights w, __nv_bfloat16* c_record, float* gate_sig) {
    __shared__ float red[kMixThreads / 32];
    pdl_wait();
    pdl_trigger();
    X             = pdl_coherent(X);
    K             = pdl_coherent(K);
    V             = pdl_coherent(V);
    const int s   = static_cast<int>(blockIdx.x);
    const int t   = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    // K, X and c share the [T][8192] = [T][4][2048] indexing.
    const std::int64_t group = static_cast<std::int64_t>(t) * kStreamHidden + s * kHidden;
    const float* nk          = w.norm_key + s * kHidden;
    const float* nq          = w.norm_query + s * kHidden;
    const float* nc          = w.norm_conv + s * kHidden;

    float kv[kMixPerThread], xv[kMixPerThread];
    float sk = 0.0f, sx = 0.0f;
#pragma unroll
    for (int i = 0; i < kMixPerThread; ++i) {
        const int d = tid + i * kMixThreads;
        kv[i]       = __bfloat162float(K[group + d]);
        xv[i]       = X[group + d];
        sk += kv[i] * kv[i];
        sx += xv[i] * xv[i];
    }
    sk             = ple_block_sum(sk, red);
    sx             = ple_block_sum(sx, red);
    const float rk = 1.0f / sqrtf(sk / static_cast<float>(kHidden) + dims::kRmsEps);
    const float rx = 1.0f / sqrtf(sx / static_cast<float>(kHidden) + dims::kRmsEps);

    float dot = 0.0f;
#pragma unroll
    for (int i = 0; i < kMixPerThread; ++i) {
        const int d    = tid + i * kMixThreads;
        const float kn = round_bf16(kv[i] * rk * nk[d]);
        const float qn = round_bf16(xv[i] * rx * nq[d]);
        dot += kn * qn;
    }
    dot = ple_block_sum(dot, red);

    float g = dot / 45.254833995939045f;  // sqrt(2048)
    g       = g == 0.0f ? 0.0f : copysignf(sqrtf(fmaxf(fabsf(g), 1e-6f)), g);
    const float sig = 1.0f / (1.0f + expf(-g));

    const __nv_bfloat16* v = V + static_cast<std::int64_t>(t) * kHidden;
    float gv[kMixPerThread];
    float sg = 0.0f;
#pragma unroll
    for (int i = 0; i < kMixPerThread; ++i) {
        const int d = tid + i * kMixThreads;
        gv[i]       = round_bf16(sig * __bfloat162float(v[d]));
        sg += gv[i] * gv[i];
    }
    sg             = ple_block_sum(sg, red);
    const float rc = 1.0f / sqrtf(sg / static_cast<float>(kHidden) + dims::kRmsEps);
#pragma unroll
    for (int i = 0; i < kMixPerThread; ++i) {
        const int d         = tid + i * kMixThreads;
        c_record[group + d] = __float2bfloat16_rn(gv[i] * rc * nc[d]);
    }
    if (tid == 0) { gate_sig[t * dims::kStreams + s] = sig; }
}

inline constexpr int kConvThreads    = 256;
inline constexpr int kChunksPerToken = kStreamHidden / 8;  // 1024

__device__ __forceinline__ void bf16x8_to_float(const uint4& packed, float (&out)[8]) {
    const __nv_bfloat162* pairs = reinterpret_cast<const __nv_bfloat162*>(&packed);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 f = __bfloat1622float2(pairs[i]);
        out[2 * i]     = f.x;
        out[2 * i + 1] = f.y;
    }
}

// Phase 2, one thread per (token, 8 channels): GV + silu(dilated conv over c), added to X.
__launch_bounds__(kConvThreads) __global__
    void ple_conv_kernel(float* X, const __nv_bfloat16* V, const float* conv_weight,
                         const __nv_bfloat16* conv_state, const __nv_bfloat16* c_record,
                         const float* gate_sig, std::int32_t T) {
    pdl_wait();
    pdl_trigger();
    V        = pdl_coherent(V);
    c_record = pdl_coherent(c_record);
    gate_sig = pdl_coherent(gate_sig);
    const std::int64_t idx = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= static_cast<std::int64_t>(T) * kChunksPerToken) { return; }
    const int t     = static_cast<int>(idx / kChunksPerToken);
    const int chunk = static_cast<int>(idx - static_cast<std::int64_t>(t) * kChunksPerToken);
    const int ch0   = chunk * 8;
    const int s     = ch0 / kHidden;
    const int d0    = ch0 - s * kHidden;

    const float sig = gate_sig[t * dims::kStreams + s];
    float v[8];
    bf16x8_to_float(*reinterpret_cast<const uint4*>(V + static_cast<std::int64_t>(t) * kHidden + d0),
                    v);

    float taps[dims::kPleConvTaps][8];
#pragma unroll
    for (int j = 0; j < dims::kPleConvTaps; ++j) {
        const int p              = t - kPleConvState + j * dims::kPleConvDilation;
        const __nv_bfloat16* src = p >= 0
                                       ? c_record + static_cast<std::int64_t>(p) * kStreamHidden
                                       : conv_state + (kPleConvState + p) * kStreamHidden;
        bf16x8_to_float(*reinterpret_cast<const uint4*>(src + ch0), taps[j]);
    }

    float* x         = X + static_cast<std::int64_t>(t) * kStreamHidden + ch0;
    const float4* wv = reinterpret_cast<const float4*>(conv_weight) + ch0;
#pragma unroll
    for (int e = 0; e < 8; ++e) {
        const float4 wt = wv[e];
        float acc       = 0.0f;
        acc             = fmaf(wt.x, taps[0][e], acc);
        acc             = fmaf(wt.y, taps[1][e], acc);
        acc             = fmaf(wt.z, taps[2][e], acc);
        acc             = fmaf(wt.w, taps[3][e], acc);
        const float gv  = round_bf16(sig * v[e]);
        const float act = acc / (1.0f + expf(-acc));
        x[e] += gv + act;
    }
}

template <bool kDeviceCount>
__global__ void ple_fold_kernel(__nv_bfloat16* conv_state, const __nv_bfloat16* c_record,
                                const std::int32_t* n_commit, std::int32_t n_scalar,
                                std::int32_t max_commit) {
    pdl_wait();
    pdl_trigger();
    c_record = pdl_coherent(c_record);
    if constexpr (kDeviceCount) n_commit = pdl_coherent(n_commit);
    const int chunk = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (chunk >= kChunksPerToken) { return; }
    int n = kDeviceCount ? *n_commit : n_scalar;
    n     = n < 0 ? 0 : (n > max_commit ? max_commit : n);
    if (n == 0) { return; }
    const int ch0 = chunk * 8;
#pragma unroll
    for (int i = 0; i < kPleConvState; ++i) {
        const int j     = n + i;
        const uint4 val = j < kPleConvState
                              ? *reinterpret_cast<const uint4*>(conv_state + j * kStreamHidden + ch0)
                              : *reinterpret_cast<const uint4*>(
                                    c_record + static_cast<std::int64_t>(j - kPleConvState) *
                                                   kStreamHidden +
                                    ch0);
        *reinterpret_cast<uint4*>(conv_state + i * kStreamHidden + ch0) = val;
    }
}

inline constexpr int kFoldThreads = 128;

} // namespace

void ple_dequant(const std::uint8_t* rows, std::int32_t T, float weight_scale, __nv_bfloat16* E,
                 cudaStream_t stream) {
    if (T == 0) { return; }
    if (reinterpret_cast<std::uintptr_t>(rows) % 16 != 0 ||
        reinterpret_cast<std::uintptr_t>(E) % 16 != 0) {
        throw std::invalid_argument("ple_dequant: rows and E must be 16-byte aligned");
    }
    CUDA_CHECK(pdl_launch(ple_dequant_fp8_kernel, dim3(static_cast<unsigned int>(T)),
                          dim3(kDequantThreads), 0, stream, rows, weight_scale, E));
    CUDA_CHECK(cudaGetLastError());
}

void ple_dequant_int4(const std::uint8_t* rows, std::int32_t T, float weight_scale, __nv_bfloat16* E,
                      cudaStream_t stream) {
    if (T == 0) { return; }
    if (reinterpret_cast<std::uintptr_t>(rows) % 16 != 0 ||
        reinterpret_cast<std::uintptr_t>(E) % 16 != 0) {
        throw std::invalid_argument("ple_dequant_int4: rows and E must be 16-byte aligned");
    }
    CUDA_CHECK(pdl_launch(ple_dequant_int4_kernel, dim3(static_cast<unsigned int>(T)),
                          dim3(kDequantThreads), 0, stream, rows, weight_scale * (1.0f / 7.5f), E));
    CUDA_CHECK(cudaGetLastError());
}

void ple_gather_dequant(const PleDeviceTable& table, const std::int32_t* tokens, std::int32_t T,
                        const std::int32_t* history_dev, std::int32_t prev1_host,
                        std::int32_t prev2_host, __nv_bfloat16* E, cudaStream_t stream) {
    if (T == 0) { return; }
    if (table.data == nullptr || tokens == nullptr || E == nullptr) {
        throw std::invalid_argument("ple_gather_dequant: null table, tokens, or E");
    }
    if (reinterpret_cast<std::uintptr_t>(table.data) % 16 != 0 ||
        reinterpret_cast<std::uintptr_t>(E) % 16 != 0) {
        throw std::invalid_argument("ple_gather_dequant: table.data and E must be 16-byte aligned");
    }
    CUDA_CHECK(pdl_launch(ple_gather_dequant_fp8_kernel, dim3(static_cast<unsigned int>(T)),
                          dim3(kDequantThreads), 0, stream, table, tokens, history_dev, prev1_host,
                          prev2_host, E));
    CUDA_CHECK(cudaGetLastError());
}

std::size_t ple_mix_workspace_bytes(std::int32_t T) {
    return align_up<256>(static_cast<std::size_t>(T) * dims::kStreams * sizeof(float));
}

void ple_mix(float* X, const __nv_bfloat16* K, const __nv_bfloat16* V, const PleMixWeights& w,
             __nv_bfloat16* conv_state, __nv_bfloat16* c_record, std::int32_t T,
             bool commit_state, void* workspace, std::size_t workspace_bytes,
             cudaStream_t stream) {
    if (T == 0) { return; }
    if (T < 0 || T > 65535) { throw std::invalid_argument("ple_mix: T must be in [0, 65535]"); }
    if (!commit_state && T > dims::kMaxStepTokens) {
        throw std::invalid_argument("ple_mix: record-only (decode/verify) mode needs T <= kMaxStepTokens");
    }
    if (workspace_bytes < ple_mix_workspace_bytes(T)) {
        throw std::invalid_argument("ple_mix: workspace too small");
    }
    auto* gate_sig = static_cast<float*>(workspace);
    CUDA_CHECK(pdl_launch(ple_gate_kernel, dim3(dims::kStreams, static_cast<unsigned int>(T)),
                          dim3(kMixThreads), 0, stream, X, K, V, w, c_record, gate_sig));
    CUDA_CHECK(cudaGetLastError());
    const std::int64_t items = static_cast<std::int64_t>(T) * kChunksPerToken;
    CUDA_CHECK(pdl_launch(ple_conv_kernel,
                          dim3(static_cast<unsigned int>(div_up<std::int64_t>(items, kConvThreads))),
                          dim3(kConvThreads), 0, stream, X, V, w.conv_weight, conv_state, c_record,
                          gate_sig, T));
    CUDA_CHECK(cudaGetLastError());
    if (commit_state) {
        CUDA_CHECK(pdl_launch(ple_fold_kernel<false>, dim3(div_up(kChunksPerToken, kFoldThreads)),
                              dim3(kFoldThreads), 0, stream, conv_state, c_record,
                              static_cast<const std::int32_t*>(nullptr), T, T));
        CUDA_CHECK(cudaGetLastError());
    }
}

void ple_fold(__nv_bfloat16* conv_state, const __nv_bfloat16* c_record,
              const std::int32_t* n_commit, std::int32_t max_commit, cudaStream_t stream) {
    CUDA_CHECK(pdl_launch(ple_fold_kernel<true>, dim3(div_up(kChunksPerToken, kFoldThreads)),
                          dim3(kFoldThreads), 0, stream, conv_state, c_record, n_commit, 0,
                          max_commit));
    CUDA_CHECK(cudaGetLastError());
}

} // namespace qwengine::kernels
