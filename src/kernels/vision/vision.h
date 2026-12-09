#pragma once

// CUDA kernels for the Qwen4-VL ViT vision encoder (27-layer ViT, hidden=1152, 16 heads x 72,
// bilinear 48x48 pos_embed, 2D axial RoPE, tiled BF16 FlashAttention, 2x2 patch merger -> 2048)
// and multimodal residual-stream embedding injection.

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace qwengine::kernels {

enum class VisionGemmEpilogue : uint8_t {
    None,
    Bias,
    GeluTanhBias,
};

// Lightweight cuBLASLt BF16 GEMM context for arbitrary ViT shapes:
//   D[M][N] = epilogue(X[M][K] @ W[N][K]^T + bias)  (all row-major BF16, FP32 accumulation).
// Caches MatmulDesc, MatrixLayouts, and heuristic Algo per (M, N, K, epilogue).
class VisionCublas {
public:
    VisionCublas();
    ~VisionCublas();
    VisionCublas(const VisionCublas&)            = delete;
    VisionCublas& operator=(const VisionCublas&) = delete;

    // Returns true if the requested epilogue was fused inside cuBLASLt; returns false if it fell
    // back to a plain GEMM (caller must apply bias/GELU separately).
    bool gemm_bf16(const __nv_bfloat16* x, const __nv_bfloat16* w, __nv_bfloat16* out,
                   int32_t m, int32_t n, int32_t k, void* workspace, std::size_t workspace_bytes,
                   cudaStream_t stream, const __nv_bfloat16* bias = nullptr,
                   VisionGemmEpilogue epilogue = VisionGemmEpilogue::None);

private:
    struct Impl;
    Impl* impl_ = nullptr;
};

inline constexpr std::size_t kVisionCublasWorkspaceBytes = 32ULL << 20;

// Adds patch_embed bias + bilinearly interpolated 48x48 pos_embed (align_corners=true)
// in spatial-merge (2x2) patch order directly onto x[grid_h * grid_w, 1152].
void vision_pos_embed_add(__nv_bfloat16* x, const __nv_bfloat16* patch_bias,
                          const __nv_bfloat16* pos_embed, int32_t grid_h, int32_t grid_w,
                          cudaStream_t stream);

// Standard LayerNorm (mean + variance, eps=1e-6) over [rows, 1152] BF16 -> BF16.
void vision_layernorm(const __nv_bfloat16* x, const __nv_bfloat16* weight,
                      const __nv_bfloat16* bias, __nv_bfloat16* out, int32_t rows,
                      cudaStream_t stream);

// Fused residual add + LayerNorm (eps=1e-6) over [rows, 1152] BF16 -> updates residual in-place
// and writes normalized output to `norm_out`. Optional `bias` (pass nullptr when already fused).
void vision_residual_add_layernorm(__nv_bfloat16* residual, const __nv_bfloat16* delta,
                                   const __nv_bfloat16* delta_bias, const __nv_bfloat16* norm_w,
                                   const __nv_bfloat16* norm_b, __nv_bfloat16* norm_out,
                                   int32_t rows, cudaStream_t stream);

// Adds optional qkv_bias[3456] (nullptr if fused), splits qkv[N, 3, 16, 72] into head-major
// Q/K/V[16, N, 72], and applies exact 2D axial NeoX RoPE (theta=10000, spatial_dim=36) to Q and K.
void vision_qkv_rope_split(const __nv_bfloat16* qkv, const __nv_bfloat16* qkv_bias,
                           __nv_bfloat16* q_out, __nv_bfloat16* k_out, __nv_bfloat16* v_out,
                           int32_t grid_h, int32_t grid_w, cudaStream_t stream);

// Bidirectional tiled BF16 FlashAttention (m16n8k16 MMA, FP32 online softmax, O(N) memory).
// Q, K, V: [16, N, 72] BF16 -> out: [N, 1152] BF16 (token-major).
void vision_flash_attention_bf16(const __nv_bfloat16* q, const __nv_bfloat16* k,
                                 const __nv_bfloat16* v, __nv_bfloat16* out, int32_t n_patches,
                                 cudaStream_t stream);

// residual[i] = bf16(float(residual[i]) + float(x[i]) + float(bias[i % cols])).
void vision_bias_residual_add(__nv_bfloat16* residual, const __nv_bfloat16* x,
                              const __nv_bfloat16* bias, int32_t rows, int32_t cols,
                              cudaStream_t stream);

// out[i] = bf16(gelu(float(x[i]) + float(bias[i % cols]))).
// tanh_approx=true: gelu_pytorch_tanh (ViT MLP); tanh_approx=false: exact erf GELU (Merger).
void vision_bias_gelu(const __nv_bfloat16* x, const __nv_bfloat16* bias, __nv_bfloat16* out,
                      int32_t rows, int32_t cols, bool tanh_approx, cudaStream_t stream);

// out[i] = bf16(float(x[i]) + float(bias[i % cols])).
void vision_bias_add(const __nv_bfloat16* x, const __nv_bfloat16* bias, __nv_bfloat16* out,
                     int32_t rows, int32_t cols, cudaStream_t stream);

// Overwrites the 4 FP32 residual streams of X[chunk_tokens][4][2048] at positions where
// token_indices[i] maps chunk-local token `chunk_pos[i]` to vision embedding row `i` in `embeds`.
// `embeds`: BF16 [count][2048]; `chunk_pos`: int32 [count] (indices in [0, chunk_tokens)).
void vision_embed_scatter(const __nv_bfloat16* embeds, const int32_t* chunk_pos, int32_t count,
                          float* X, cudaStream_t stream);

}  // namespace qwengine::kernels
