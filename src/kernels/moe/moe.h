#pragma once

// GPU-resident NVFP4 Mixture-of-Experts kernels for Qwen4-35B-A3B:
//   256 routed experts, top-8 softmax-renormalized routing, hidden=2048, inter=512.
//
// Model semantics (per token t, MoE input x = mix bf16 [T][2048]):
//   p_e  = softmax(router_logits[t][0..255])          (FP32, stride 257: col 256 is shared gate)
//   top-8 over router_logits[t][0..255]               (ties -> lower expert id)
//   w_k  = p_{e_k} / sum_{j=0..7} p_{e_j}             (norm_topk_prob = true, FP32)
//   y[t] = sum_k w_k * down_{e_k}(silu(gate_{e_k} x) * (up_{e_k} x)) + y_shared[t]
//   X[t][s] += inj[t][s] * y[t]                       (4-stream GR residual write)
//
// NVFP4 expert weight storage (per layer, 100% GPU-resident):
//   w13           u8   [256][1024][1024]  interleaved: row 2i = gate i, row 2i+1 = up i (E2M1x2)
//   w13_scale     u8   [256][1024][128]   E4M3 block scales per 16 elements
//   w13_gate_fac  f32  [256]              gate_proj.weight_scale_2 per expert
//   w13_up_fac    f32  [256]              up_proj.weight_scale_2 per expert
//   w2            u8   [256][2048][256]   down_proj packed E2M1x2
//   w2_scale      u8   [256][2048][32]    E4M3 block scales per 16 elements
//   w2_fac        f32  [256]              down_proj.weight_scale_2 per expert

#include "core/model_dims.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace qwengine::kernels {

struct Nvfp4Experts {
    const std::uint8_t* w13           = nullptr;  // [256][1024][1024]
    const std::uint8_t* w13_scale     = nullptr;  // [256][1024][128]
    const float* w13_gate_factor      = nullptr;  // [256]
    const float* w13_up_factor        = nullptr;  // [256]
    const std::uint8_t* w2            = nullptr;  // [256][2048][256]
    const std::uint8_t* w2_scale      = nullptr;  // [256][2048][32]
    const float* w2_factor            = nullptr;  // [256]
};

// ------------------------------------------------------------------------------------- decode
// Decode/verify (1 <= M <= 8, CUDA-graph capturable, deterministic, PDL-capable).

struct MoeDecodeWorkspace {
    std::int32_t* idx   = nullptr;  // [8][8]
    float* wts          = nullptr;  // [8][8]
    __nv_bfloat16* act  = nullptr;  // [8][8][512]
};

std::size_t moe_decode_workspace_bytes();
MoeDecodeWorkspace make_moe_decode_workspace(void* base);  // 256-byte aligned

// Softmax + top-8 + renormalize over router_logits [M][router_ld] (router_ld = 257).
void moe_route_decode(const float* router_logits, std::int32_t router_ld, std::int32_t M,
                      std::int32_t* idx, float* wts, cudaStream_t stream);

// Routed expert gate/up + SwiGLU: x bf16 [M][2048] -> act bf16 [M][8][512].
void moe_up_decode(const __nv_bfloat16* x, std::int32_t M, const std::int32_t* idx,
                   const Nvfp4Experts& experts, __nv_bfloat16* act, bool pdl, cudaStream_t stream);

// Routed expert down + weighted sum + y_shared + 4-stream GR write into X FP32 [M][4][2048].
void moe_down_combine_decode(const __nv_bfloat16* act, std::int32_t M, const std::int32_t* idx,
                             const float* wts, const Nvfp4Experts& experts, const float* y_shared,
                             const float* inj, float* X, bool pdl, cudaStream_t stream);

// ------------------------------------------------------------------------------ expert-grouped
// Batched verify steps of up to 64 rows (CUDA-graph capturable, deterministic, PDL-capable). The
// router CTA sorts the T x 8 routing slots by expert into work items of <= 8 slots; moe_up and
// moe_down then read each used expert's weights once per item instead of once per 8-row chunk.
// Every row's idx, wts, act and X update are bitwise those of the decode kernels above.

inline constexpr std::int32_t kMoeGroupedMaxTokens = 64;

struct MoeGroupedWorkspace {
    std::int32_t* idx     = nullptr;  // [64][8]
    float* wts            = nullptr;  // [64][8]
    std::int32_t* pairs   = nullptr;  // [64 * 8] slot ids (t * 8 + k), sorted by expert then slot
    std::int32_t* items   = nullptr;  // [64 * 8] expert | first pair << 8 | count << 20
    std::int32_t* n_items = nullptr;  // [1]
    __nv_bfloat16* act    = nullptr;  // [64 * 8][512] by slot
};

std::size_t moe_grouped_workspace_bytes();
MoeGroupedWorkspace make_moe_grouped_workspace(void* base);  // 256-byte aligned

void moe_route_grouped(const float* router_logits, std::int32_t router_ld, std::int32_t T,
                       const MoeGroupedWorkspace& ws, cudaStream_t stream);
void moe_up_grouped(const __nv_bfloat16* x, std::int32_t T, const Nvfp4Experts& experts,
                    const MoeGroupedWorkspace& ws, cudaStream_t stream);
void moe_down_combine_grouped(std::int32_t T, const Nvfp4Experts& experts,
                              const MoeGroupedWorkspace& ws, const float* y_shared,
                              const float* inj, float* X, bool pdl, cudaStream_t stream);

// ------------------------------------------------------------------------------------- prefill
// Prefill (eager, any T >= 1): expert-grouped BF16 tensor-core GEMMs over on-the-fly decoded NVFP4.

struct MoePrefillWorkspace {
    std::int32_t* idx        = nullptr;  // [T * 8]
    float* wts               = nullptr;  // [T * 8]
    std::int32_t* counts     = nullptr;  // [256]
    std::int32_t* tiles_n    = nullptr;  // [1]
    int4* tiles              = nullptr;  // [max_tiles]: {expert, pair_begin, count, 0}
    std::int32_t* pair_token = nullptr;  // [T * 8]
    std::int32_t* pair_dst   = nullptr;  // [T * 8]
    __nv_bfloat16* act       = nullptr;  // [T * 8][512]
    __nv_bfloat16* down      = nullptr;  // [T * 8][2048]
    std::uint8_t* fp4_buf    = nullptr;  // dynamic 2-term NVFP4 activation scratch
};

std::size_t moe_prefill_workspace_bytes(std::int32_t max_tokens);
MoePrefillWorkspace make_moe_prefill_workspace(void* base, std::int32_t max_tokens);

// Optional fused next-layer GR norm: computes Xn and inj_out straight from the updated X
// registers inside the MoE combine kernel, avoiding the 128 MiB DRAM re-read of X between layers.
struct MoeNextGrNorm {
    const float* hc_norm        = nullptr;  // FP32 [4 * kHidden]
    const __nv_bfloat16* inject = nullptr;  // BF16 [4][4 * kHidden]
    __nv_bfloat16* Xn           = nullptr;  // BF16 [T][4 * kHidden]
    float* inj_out              = nullptr;  // FP32 [T][4] (may alias `inj`)
};

void moe_prefill_experts(const __nv_bfloat16* x, const float* router_logits,
                         std::int32_t router_ld, std::int32_t T, const Nvfp4Experts& experts,
                         const MoePrefillWorkspace& ws, cudaStream_t stream);

void moe_prefill_combine(std::int32_t T, const float* y_shared, const float* inj, float* X,
                         const MoePrefillWorkspace& ws, cudaStream_t stream,
                         const MoeNextGrNorm* next_gr = nullptr);

void moe_prefill(const __nv_bfloat16* x, const float* router_logits, std::int32_t router_ld,
                 std::int32_t T, const Nvfp4Experts& experts, const float* y_shared,
                 const float* inj, float* X, const MoePrefillWorkspace& ws, cudaStream_t stream,
                 cudaEvent_t y_shared_ready = nullptr,
                 const MoeNextGrNorm* next_gr = nullptr);

}  // namespace qwengine::kernels
