// Modified for qwengine from cinference:src/ops/linear/fp8/fp8_a8_plan.h @ 383e5db. See NOTICE.
// qwengine: raw-pointer workspace carving with per-block-64 E4M3 activation quantization.

#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace qwengine::kernels::detail {

inline constexpr std::int32_t kFp8A8ScaleBlock = 64;
inline constexpr std::int32_t kInt8A8ScaleBlock = 64;

struct Fp8A8Workspace {
    std::uint8_t* codes = nullptr;  // E4M3 [T][K]
    float* scales       = nullptr;  // per-block-64 FP32 scale [K/64][T]
};

// Bytes for T tokens of width K (K % 64 == 0): codes (256-aligned) then scales.
std::size_t fp8_a8_workspace_bytes(std::int32_t tokens, std::int32_t input_rows);

// Carves the workspace from `base` (256-byte aligned), checking `bytes`.
Fp8A8Workspace fp8_a8_workspace(void* base, std::size_t bytes, std::int32_t tokens,
                                std::int32_t input_rows);

// Per-block-64 E4M3 quantization of x BF16 [T][K]: for each 64-element K block,
// scale = max|x| / 448, codes = e4m3(x / scale) (RNE, saturating). Any K % 64 == 0.
void launch_fp8_a8_quantize(const __nv_bfloat16* x, std::int32_t tokens, std::int32_t input_rows,
                            Fp8A8Workspace workspace, cudaStream_t stream);

// Per-block-64 symmetric INT8 quantization of x BF16 [T][K]: for each 64-element K block,
// scale = max|x| / 127, codes = s8(round(x / scale)) in [-127, 127], scales [K/64][T].
void launch_int8_a8_quantize_block64(const __nv_bfloat16* x, std::int32_t tokens,
                                     std::int32_t input_rows, Fp8A8Workspace workspace,
                                     cudaStream_t stream);

// Single-pass in-register H64 + per-token symmetric INT8 quantization: codes [T][K], scales [T].
void launch_int8_a8_quantize_h64_token(const __nv_bfloat16* x, std::int32_t tokens,
                                       std::int32_t input_rows, Fp8A8Workspace workspace,
                                       cudaStream_t stream);

// Out-of-place BF16 H64 rotation (used for rare 9 <= T < 256 ksplit / A16 GEMM tail slices).
void launch_h64_bf16(const __nv_bfloat16* x, __nv_bfloat16* dst, std::int32_t tokens,
                     std::int32_t input_rows, cudaStream_t stream);

} // namespace qwengine::kernels::detail
