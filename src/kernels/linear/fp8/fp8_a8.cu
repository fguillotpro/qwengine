// Modified for qwengine from cinference:src/ops/linear/fp8/fp8_a8.cu @ 383e5db. See NOTICE.
// qwengine: per-block-64 dynamic E4M3 activation quantization (1 half-warp = 16 lanes per 64-elem
// K block, 8B BF16 load -> 4B E4M3 store), isolating channel outliers across wide K (256..10240).

#include "kernels/linear/fp8/fp8_a8.h"

#include "core/device.h"
#include "kernels/common/math.cuh"
#include "kernels/common/memory.cuh"
#include "kernels/linear/fp8/fp8_a8_quantize.cuh"

#include <cuda_bf16.h>
#include <cuda_fp8.h>

#include <cstdint>
#include <stdexcept>

namespace qwengine::kernels::detail {
namespace {

constexpr int kBlocksPerCta = 32;   // 32 quarter-warps (8 lanes/block) = 256 threads
constexpr int kQuantThreads = kBlocksPerCta * 8;

// Guarantee |sum_{k=0..63} x_q[k] * w_q[k]| < 65504 (FP16 max) for any |w_q[k]| <= 448 via
// Holder's inequality: E4M3 RN rounding scales |x_q| by at most 17/16 plus 2^-10 subnormal
// rounding (<= 28 across 64 elements), so 60000 * 17/16 + 28 = 63778 < 65504.
constexpr float kInvFp8Max    = 1.0F / 448.0F;
constexpr float kHolderFactor = 448.0F / 60000.0F;

__global__ __launch_bounds__(kQuantThreads) void fp8_a8_quantize_block64_kernel(
    const __nv_bfloat16* __restrict__ input, std::uint8_t* __restrict__ codes,
    float* __restrict__ scales, std::int32_t tokens, std::int32_t k_blocks) {
    const std::int64_t blk_id =
        static_cast<std::int64_t>(blockIdx.x) * kBlocksPerCta + (threadIdx.x >> 3);
    const std::int64_t total = static_cast<std::int64_t>(tokens) * k_blocks;
    if (blk_id >= total) return;

    const int qlane         = static_cast<int>(threadIdx.x) & 7;
    const std::int32_t tok  = static_cast<std::int32_t>(blk_id / k_blocks);
    const std::int32_t kb   = static_cast<std::int32_t>(blk_id - static_cast<std::int64_t>(tok) * k_blocks);
    const std::int64_t base = (static_cast<std::int64_t>(tok) * k_blocks + kb) * kFp8A8ScaleBlock + qlane * 8;

    const uint4 raw = load_vec<uint4>(input + base);
    const float2 v0 = bf16x2_bits_to_float2(raw.x);
    const float2 v1 = bf16x2_bits_to_float2(raw.y);
    const float2 v2 = bf16x2_bits_to_float2(raw.z);
    const float2 v3 = bf16x2_bits_to_float2(raw.w);
    const float a0x = fabsf(v0.x), a0y = fabsf(v0.y);
    const float a1x = fabsf(v1.x), a1y = fabsf(v1.y);
    const float a2x = fabsf(v2.x), a2y = fabsf(v2.y);
    const float a3x = fabsf(v3.x), a3y = fabsf(v3.y);
    float maximum = fmaxf(fmaxf(fmaxf(a0x, a0y), fmaxf(a1x, a1y)),
                          fmaxf(fmaxf(a2x, a2y), fmaxf(a3x, a3y)));
    float l1      = ((a0x + a0y) + (a1x + a1y)) + ((a2x + a2y) + (a3x + a3y));
    const unsigned qmask = 0xffu << (static_cast<unsigned>(threadIdx.x) & 24u);
#pragma unroll
    for (int off = 4; off >= 1; off >>= 1) {
        maximum = fmaxf(maximum, __shfl_xor_sync(qmask, maximum, off, 8));
        l1 += __shfl_xor_sync(qmask, l1, off, 8);
    }

    const float scale   = maximum > 0.0F ? fmaxf(maximum * kInvFp8Max, l1 * kHolderFactor) : 0.0F;
    const float inverse = fp8_a8_inverse_scale(scale);
    const std::uint16_t p0 = fp8_a8_encode_pair(v0, inverse);
    const std::uint16_t p1 = fp8_a8_encode_pair(v1, inverse);
    const std::uint16_t p2 = fp8_a8_encode_pair(v2, inverse);
    const std::uint16_t p3 = fp8_a8_encode_pair(v3, inverse);
    const uint2 packed = make_uint2(
        static_cast<std::uint32_t>(p0) | (static_cast<std::uint32_t>(p1) << 16),
        static_cast<std::uint32_t>(p2) | (static_cast<std::uint32_t>(p3) << 16));
    store_vec(codes + base, packed);
    if (qlane == 0) {
        scales[static_cast<std::int64_t>(kb) * tokens + tok] = scale;
    }
}

constexpr std::size_t align256(std::size_t v) { return (v + 255) & ~std::size_t{255}; }

} // namespace

std::size_t fp8_a8_workspace_bytes(std::int32_t tokens, std::int32_t input_rows) {
    if (tokens <= 0 || input_rows <= 0 || (input_rows % kFp8A8ScaleBlock) != 0) {
        throw std::invalid_argument("fp8 A8 workspace: T must be positive and K divisible by 64");
    }
    const std::size_t k_blocks = static_cast<std::size_t>(input_rows / kFp8A8ScaleBlock);
    return align256(static_cast<std::size_t>(tokens) * static_cast<std::size_t>(input_rows)) +
           align256(static_cast<std::size_t>(tokens) * k_blocks * sizeof(float));
}

Fp8A8Workspace fp8_a8_workspace(void* base, std::size_t bytes, std::int32_t tokens,
                                std::int32_t input_rows) {
    const std::size_t need = fp8_a8_workspace_bytes(tokens, input_rows);
    if (base == nullptr || bytes < need) {
        throw std::invalid_argument("fp8 A8 linear: workspace is missing or too small");
    }
    if ((reinterpret_cast<std::uintptr_t>(base) & 255) != 0) {
        throw std::invalid_argument("fp8 A8 linear: workspace must be 256-byte aligned");
    }
    auto* bytes_base = static_cast<std::uint8_t*>(base);
    return {bytes_base,
            reinterpret_cast<float*>(bytes_base + align256(static_cast<std::size_t>(tokens) *
                                                           static_cast<std::size_t>(input_rows)))};
}

void launch_fp8_a8_quantize(const __nv_bfloat16* x, std::int32_t tokens, std::int32_t input_rows,
                            Fp8A8Workspace workspace, cudaStream_t stream) {
    if ((input_rows % kFp8A8ScaleBlock) != 0) {
        throw std::invalid_argument("fp8 A8 quantize: K must be divisible by 64");
    }
    const std::int32_t k_blocks = input_rows / kFp8A8ScaleBlock;
    const std::int64_t total    = static_cast<std::int64_t>(tokens) * k_blocks;
    const unsigned grid         = static_cast<unsigned>((total + kBlocksPerCta - 1) / kBlocksPerCta);
    fp8_a8_quantize_block64_kernel<<<grid, kQuantThreads, 0, stream>>>(
        x, workspace.codes, workspace.scales, tokens, k_blocks);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace qwengine::kernels::detail
