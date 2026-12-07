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

constexpr int kBlocksPerCta = 16;   // 16 half-warps = 256 threads
constexpr int kQuantThreads = kBlocksPerCta * 16;

__global__ __launch_bounds__(kQuantThreads) void fp8_a8_quantize_block64_kernel(
    const __nv_bfloat16* __restrict__ input, std::uint8_t* __restrict__ codes,
    float* __restrict__ scales, std::int32_t tokens, std::int32_t k_blocks) {
    const std::int64_t blk_id =
        static_cast<std::int64_t>(blockIdx.x) * kBlocksPerCta + (threadIdx.x >> 4);
    const std::int64_t total = static_cast<std::int64_t>(tokens) * k_blocks;
    if (blk_id >= total) return;

    const int hlane         = static_cast<int>(threadIdx.x) & 15;
    const std::int32_t tok  = static_cast<std::int32_t>(blk_id / k_blocks);
    const std::int32_t kb   = static_cast<std::int32_t>(blk_id - static_cast<std::int64_t>(tok) * k_blocks);
    const std::int64_t base = (static_cast<std::int64_t>(tok) * k_blocks + kb) * kFp8A8ScaleBlock + hlane * 4;

    const uint2 raw = load_vec<uint2>(input + base);
    const float2 v0 = bf16x2_bits_to_float2(raw.x);
    const float2 v1 = bf16x2_bits_to_float2(raw.y);
    float maximum   = fmaxf(fmaxf(fabsf(v0.x), fabsf(v0.y)), fmaxf(fabsf(v1.x), fabsf(v1.y)));
    const unsigned hmask = (threadIdx.x & 16) ? 0xffff0000u : 0x0000ffffu;
#pragma unroll
    for (int off = 8; off >= 1; off >>= 1) {
        maximum = fmaxf(maximum, __shfl_xor_sync(hmask, maximum, off, 16));
    }

    const float scale          = fp8_a8_token_scale(maximum);
    const float inverse        = fp8_a8_inverse_scale(scale);
    const std::uint16_t p0     = fp8_a8_encode_pair(v0, inverse);
    const std::uint16_t p1     = fp8_a8_encode_pair(v1, inverse);
    const std::uint32_t packed = static_cast<std::uint32_t>(p0) | (static_cast<std::uint32_t>(p1) << 16);
    store_vec(codes + base, packed);
    if (hlane == 0) {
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
