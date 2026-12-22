#pragma once

// CUDA kernels for DFlash2 block-diffusion speculative decoding (Qwen4-35B-A3B):
//   - Target hidden-state tap capture (attn_gr mix at layers target_layer_ids[s] + 1)
//   - Plain BF16 RMSNorm (hidden_norm / block input_layernorm)
//   - Context KV ring materialization (per-head plain RMSNorm + NeoX 1D RoPE theta=1e7)
//   - Fused block embedding + layer-0 RMSNorm
//   - Dynamic grouped 2-tap convolution (prepare + fused finish-add-RMSNorm)
//   - Q/K head RMSNorm + NeoX 1D RoPE for the draft block
//   - Split-K causal sliding-window GQA attention over context KV ring + block KV
//   - Exact 2-stage top-16 extraction + lazy sequential candidate-selector walk
//
// All launchers are CUDA-graph capturable (no allocations, no host synchronizations).

#include "kernels/common/batch.h"
#include "kernels/head/head.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace qwengine::kernels {

inline constexpr std::int32_t kDflashHidden        = 2048;
inline constexpr std::int32_t kDflashLayers        = 5;
inline constexpr std::int32_t kDflashNumTaps       = 5;
inline constexpr std::int32_t kDflashQHeads        = 16;
inline constexpr std::int32_t kDflashKvHeads       = 2;
inline constexpr std::int32_t kDflashHeadDim       = 128;
inline constexpr std::int32_t kDflashKvDim         = kDflashKvHeads * kDflashHeadDim;  // 256
inline constexpr std::int32_t kDflashBlockSize     = 8;
inline constexpr std::int32_t kDflashDraftSlots    = kDflashBlockSize - 1;             // 7
inline constexpr std::int32_t kDflashConvGroups    = 128;  // 2048 / 16
inline constexpr std::int32_t kDflashConvGroupSize = 16;
inline constexpr std::int32_t kDflashConvTaps      = 2;
inline constexpr std::int32_t kDflashSelectorRank  = 256;
inline constexpr std::int32_t kDflashSelectorTopK  = 16;
inline constexpr std::int32_t kDflashSlidingWindow = 2048;
inline constexpr std::int32_t kDflashRingCapacity  = 2048;  // power of 2 >= sliding window
inline constexpr std::int32_t kDflashAttnSplits      = 32;
inline constexpr std::int32_t kDflashAttnSplitStride = kDflashHeadDim + 4;  // 16B aligned for float4
inline constexpr std::int32_t kDflashTopkTiles       = 64;
inline constexpr std::int32_t kDflashMaxSupplement   = 512;

// Workspace bytes for split-K sliding-window attention partials (FP32 [B][16][32][132]).
[[nodiscard]] constexpr std::size_t dflash_attn_workspace_bytes() noexcept {
    return std::size_t(kDflashBlockSize) * kDflashQHeads * kDflashAttnSplits *
           kDflashAttnSplitStride * sizeof(float);
}

// Workspace bytes for 2-stage top-16 extraction (uint64_t [7][64][16]).
[[nodiscard]] constexpr std::size_t dflash_topk_workspace_bytes() noexcept {
    return std::size_t(kDflashDraftSlots) * kDflashTopkTiles * kDflashSelectorTopK *
           sizeof(unsigned long long);
}

// Copies target `mix` BF16 [T][2048] into slice `slot` (0..4) of `feat_out` BF16 [T][10240].
// When `row_offset > 0`, copies only rows `[row_offset, T)` into `feat_out[0 .. T - row_offset)`.
void dflash_capture_tap(const __nv_bfloat16* mix, std::int32_t T, std::int32_t row_offset,
                        std::int32_t slot, __nv_bfloat16* feat_out, cudaStream_t stream);

// Plain BF16 RMSNorm over rows [T][2048]: out[t, d] = bf16(x[t, d] * rstd * w[d]).
void dflash_rmsnorm_bf16(const __nv_bfloat16* x, const __nv_bfloat16* w, std::int32_t T, float eps,
                         __nv_bfloat16* out, cudaStream_t stream);

// Materializes context K/V rows from `kv_raw` BF16 [T][512] (K[2][128] | V[2][128]) into the
// layer's ring buffers `k_ring` / `v_ring` BF16 [ring_cap][256]:
//   - Prefill (`pos0_dev == nullptr`): writes all T rows at positions `pos0_host + t`.
//   - Decode/Verify (`pos0_dev != nullptr`): writes rows `t < *valid_count_dev` at `*pos0_dev + t`.
void dflash_context_kv_write(const __nv_bfloat16* kv_raw, const __nv_bfloat16* k_norm_w,
                             const std::int32_t* pos0_dev, const std::int32_t* valid_count_dev,
                             std::int32_t T, std::int32_t pos0_host, std::int32_t ring_cap,
                             float eps, __nv_bfloat16* k_ring, __nv_bfloat16* v_ring,
                             cudaStream_t stream);

struct DFlashKvWriteAllTargets {
    const __nv_bfloat16* k_norm_w[kDflashLayers];
    __nv_bfloat16* k_ring[kDflashLayers];
    __nv_bfloat16* v_ring[kDflashLayers];
};

// Single-launch multi-layer context KV ring write for decode/verify: writes all kDflashLayers
// layers from packed `kv_raw_all` BF16 [kDflashLayers][T][512] in one grid launch.
void dflash_context_kv_write_all(const __nv_bfloat16* kv_raw_all,
                                 const DFlashKvWriteAllTargets& targets,
                                 const std::int32_t* pos0_dev, const std::int32_t* valid_count_dev,
                                 std::int32_t T, std::int32_t pos0_host, std::int32_t ring_cap,
                                 float eps, cudaStream_t stream);

// Batched (multi-sequence) context ring write; see kernels/common/batch.h. `views[s]` holds slot
// s's rings (ModelState::dflash_k_ring / dflash_v_ring of each drafter layer), indexed by
// BatchSeq::slot. kv_raw_all is BF16 [kDflashLayers][B*W][512] with row r = b*W + j. Row j of
// sequence b is written at position seqs[b].position + j when j < seqs[b].valid and, with
// n_commit non-null, j < n_commit[b * n_commit_stride] (verify: the licensed count). Padding
// entries write nothing. Every written ring row equals the single-sequence
// dflash_context_kv_write_all's for that sequence.
struct alignas(16) DflashSlotView {
    __nv_bfloat16* k_ring[kDflashLayers];
    __nv_bfloat16* v_ring[kDflashLayers];
};
struct DFlashKvNorms {
    const __nv_bfloat16* k_norm_w[kDflashLayers];
};
void dflash_context_kv_write_all_batched(const __nv_bfloat16* kv_raw_all,
                                         const DFlashKvNorms& norms, const DflashSlotView* views,
                                         const BatchSeq* seqs, std::int32_t B, std::int32_t W,
                                         const std::int32_t* n_commit,
                                         std::int32_t n_commit_stride, std::int32_t ring_cap,
                                         float eps, cudaStream_t stream);

// Builds block embeddings BF16 [B][2048]: row 0 = embed[*anchor_dev], rows 1..B-1 = embed[mask_id],
// and computes layer-0 plain RMSNorm into `norm0_out` BF16 [B][2048].
// Also computes `*frontier_out = (pos0_dev ? *pos0_dev : 0) + (add_count_dev ? *add_count_dev : 0)`
// when `frontier_out != nullptr`.
void dflash_embed_block(const __nv_bfloat16* embed_table, const std::int32_t* anchor_dev,
                        std::int32_t mask_token_id, const __nv_bfloat16* ln0_w, std::int32_t B,
                        float eps, __nv_bfloat16* x_out, __nv_bfloat16* norm0_out,
                        const std::int32_t* pos0_dev, const std::int32_t* add_count_dev,
                        std::int32_t* frontier_out, cudaStream_t stream);

// Side-0 dynamic grouped 2-tap convolution (group size 16, B <= 8):
//   x: BF16 [B][2048], proj_out: BF16 [B][512] ([side=2][tap=2][G=128]),
//   base_kernel: BF16 [2][2][2048], y_out: BF16 [B][2048].
void dflash_conv_prepare(const __nv_bfloat16* x, const __nv_bfloat16* proj_out,
                         const __nv_bfloat16* base_kernel, std::int32_t B, __nv_bfloat16* y_out,
                         cudaStream_t stream);

// Fused side-1 dynamic grouped 2-tap convolution + residual add + plain RMSNorm:
//   res_new[t] = bf16(conv_side1(sub_out)[t]) + residual_inout[t]
//   residual_inout[t] = res_new[t]
//   if (t >= norm_start_row) norm_out[t - norm_start_row] = plain_rmsnorm(res_new[t], norm_w, eps).
void dflash_conv_finish_add_rmsnorm(const __nv_bfloat16* sub_out, const __nv_bfloat16* proj_out,
                                    const __nv_bfloat16* base_kernel,
                                    __nv_bfloat16* residual_inout, const __nv_bfloat16* norm_w,
                                    std::int32_t B, std::int32_t norm_start_row, float eps,
                                    __nv_bfloat16* norm_out, cudaStream_t stream);

// Block Q/K per-head plain RMSNorm + NeoX 1D RoPE (theta=1e7) at positions `*frontier_dev + t`
// and V split from fused `qkv` BF16 [B][2560] -> q [B][16][128], k [B][2][128], v [B][2][128].
void dflash_qk_norm_rope(const __nv_bfloat16* qkv, const __nv_bfloat16* q_norm_w,
                         const __nv_bfloat16* k_norm_w, const std::int32_t* frontier_dev,
                         std::int32_t B, float eps, __nv_bfloat16* q_out, __nv_bfloat16* k_out,
                         __nv_bfloat16* v_out, cudaStream_t stream);

// Split-K causal sliding-window GQA attention for B=8 block queries against context KV ring
// `[max(0, p_q - (S - 1)), F)` plus block KV `[F, p_q]` (causal when `is_causal == true`,
// bidirectional within block when `is_causal == false`).
void dflash_swa_attention(const __nv_bfloat16* q, const __nv_bfloat16* k_block,
                          const __nv_bfloat16* v_block, const __nv_bfloat16* k_ring,
                          const __nv_bfloat16* v_ring, const std::int32_t* frontier_dev,
                          std::int32_t B, std::int32_t sliding_window, std::int32_t ring_cap,
                          bool is_causal, __nv_bfloat16* attn_out, float* split_ws,
                          cudaStream_t stream);

// dflash_swa_attention with the context rings of layer `layer` taken from
// views[seqs[entry].slot] on the device (batched drafting inside one graph whose slot assignment
// changes between launches). Same results as dflash_swa_attention on those rings.
void dflash_swa_attention_view(const __nv_bfloat16* q, const __nv_bfloat16* k_block,
                               const __nv_bfloat16* v_block, const DflashSlotView* views,
                               const BatchSeq* seqs, std::int32_t entry, std::int32_t layer,
                               const std::int32_t* frontier_dev, std::int32_t B,
                               std::int32_t sliding_window, std::int32_t ring_cap, bool is_causal,
                               __nv_bfloat16* attn_out, float* split_ws, cudaStream_t stream);

// Scores up to kDflashMaxSupplement (512) out-of-draft-vocab token rows from full FP8 lm_head
// against BF16 x [rows][2048] -> FP32 supp_logits [rows][kDflashMaxSupplement].
// Reads `*supp_count_dev` on device (CUDA-graph capturable; exits immediately when 0).
void dflash_score_supplement_fp8(const __nv_bfloat16* x, std::int32_t rows,
                                 const std::uint8_t* lm_codes, const __nv_bfloat16* lm_scales,
                                 const std::int32_t* supp_ids, const std::int32_t* supp_count_dev,
                                 float* supp_logits, cudaStream_t stream);

// BF16 validation-mode counterpart to dflash_score_supplement_fp8.
void dflash_score_supplement_bf16(const __nv_bfloat16* x, std::int32_t rows,
                                  const __nv_bfloat16* lm_weight, const std::int32_t* supp_ids,
                                  const std::int32_t* supp_count_dev, float* supp_logits,
                                  cudaStream_t stream);

// Exact 2-stage top-16 extraction over FP32 `logits` [rows][vocab] (descending, lower id wins ties).
// If `id_map != nullptr`, remaps output ids via `id_map[v]`.
// If `supp_logits != nullptr`, also merges the `*supp_count_dev` supplement candidates
// `(supp_logits[row][j], supp_ids[j])` into the exact global-ID top-16.
void dflash_topk16_stage1(const float* logits, std::int32_t rows, std::int32_t vocab,
                          unsigned long long* tile_ws, cudaStream_t stream);
void dflash_topk16_stage2(const unsigned long long* tile_ws, std::int32_t rows,
                          const std::int32_t* id_map, float* out_vals, std::int32_t* out_ids,
                          cudaStream_t stream, const float* supp_logits = nullptr,
                          const std::int32_t* supp_ids = nullptr,
                          const std::int32_t* supp_count_dev = nullptr);
void dflash_topk16(const float* logits, std::int32_t rows, std::int32_t vocab,
                   const std::int32_t* id_map, unsigned long long* tile_ws, float* out_vals,
                   std::int32_t* out_ids, cudaStream_t stream,
                   const float* supp_logits = nullptr, const std::int32_t* supp_ids = nullptr,
                   const std::int32_t* supp_count_dev = nullptr);

// Lazy sequential DFlash2 candidate-selector walk (1 CTA, 256 threads, rank=256, top_k=16):
//   - Greedy (`config->temperature <= 0`): argmax per slot, `dists_out[i].n = 0`.
//   - Sampled (`config->temperature > 0`): softmax(score / temperature), draws with counter RNG,
//     and populates `dists_out[i]` (`n = 16`, sorted/exact ids & probs) for exact target verification.
//     Slot i uses config->draft_temp_scale / draft_cut[slot_base + i].
//   - `config_per_step`: `config` is rewritten by an earlier kernel of every step (batched verify);
//     it is then read with settled / coherent loads.
void dflash_select_candidates(const float* topk_vals, const std::int32_t* topk_ids,
                              const float* g_proj, const __nv_bfloat16* pred_cb,
                              const __nv_bfloat16* succ_cb, const std::int32_t* anchor_dev,
                              const std::int32_t* frontier_dev, const std::uint32_t* seq_dev,
                              const SamplingConfig* config, std::int32_t slots,
                              std::int32_t* drafts_out, DraftDistribution* dists_out,
                              cudaStream_t stream, std::int32_t slot_base = 0,
                              bool config_per_step = false);

// On-the-fly BF16 -> per-row-scale2 NVFP4 (E2M1 + block-16 E4M3 scales) quantization for
// DFlash2 drafter weights. When `interleave_half` is true, output rows 2*j and 2*j+1 pack
// src[j] (gate) and src[n/2 + j] (up) for fused SwiGLU.
void dflash_quantize_bf16_to_nvfp4(const __nv_bfloat16* src, std::int32_t n, std::int32_t k,
                                   bool interleave_half, std::uint8_t* codes,
                                   std::uint8_t* scales, float* row_scale2, cudaStream_t stream);

// Register-direct NVFP4 B=8 DFlash2 MLP: fused interleaved gate|up + SwiGLU [8, 2048]->[8, 6144]
// followed by down_proj [8, 6144]->[8, 2048]. Target model output remains 100% lossless via exact
// speculative rejection sampling.
void dflash_mlp_nvfp4(const __nv_bfloat16* x, const std::uint8_t* gu_codes,
                      const std::uint8_t* gu_scales, const float* gu_s2,
                      const std::uint8_t* dn_codes, const std::uint8_t* dn_scales,
                      const float* dn_s2, __nv_bfloat16* mid_h, __nv_bfloat16* out,
                      cudaStream_t stream);

// Register-direct NVFP4 B=8 DFlash2 linear [8, 2048] -> [8, n] BF16 (e.g. o_proj [2048, 2048]).
void dflash_linear_nvfp4_b8(const __nv_bfloat16* x, const std::uint8_t* codes,
                            const std::uint8_t* scales, const float* row_scale2, std::int32_t n,
                            __nv_bfloat16* out, cudaStream_t stream);

// ---------------------------------------------------------------------------
// Batched drafting (model::BatchRunner): nb <= kDflashMaxBatchEntries draft blocks per launch.
// Block (entry) e's 8 rows are rows e*8 .. e*8+7 of every [rows][...] buffer, its 7 final
// normalized rows (norm_start_row 1) rows e*7 .. e*7+6, its frontier frontier[e]; per-entry
// inputs and outputs advance by the given stride per entry. Each entry's results are bit-identical
// to the single-block launcher's on that entry's data.
inline constexpr std::int32_t kDflashMaxBatchEntries = 8;

void dflash_embed_block_batched(const __nv_bfloat16* embed_table, const std::int32_t* anchor_dev,
                                std::int32_t anchor_stride, std::int32_t mask_token_id,
                                const __nv_bfloat16* ln0_w, std::int32_t nb, float eps,
                                __nv_bfloat16* x_out, __nv_bfloat16* norm0_out,
                                const std::int32_t* pos0_dev, std::int32_t pos0_stride,
                                const std::int32_t* add_count_dev, std::int32_t add_stride,
                                std::int32_t* frontier_out, cudaStream_t stream);
void dflash_conv_prepare_batched(const __nv_bfloat16* x, const __nv_bfloat16* proj_out,
                                 const __nv_bfloat16* base_kernel, std::int32_t nb,
                                 __nv_bfloat16* y_out, cudaStream_t stream);
void dflash_conv_finish_add_rmsnorm_batched(const __nv_bfloat16* sub_out,
                                            const __nv_bfloat16* proj_out,
                                            const __nv_bfloat16* base_kernel,
                                            __nv_bfloat16* residual_inout,
                                            const __nv_bfloat16* norm_w, std::int32_t nb,
                                            std::int32_t norm_start_row, float eps,
                                            __nv_bfloat16* norm_out, cudaStream_t stream);
void dflash_qk_norm_rope_batched(const __nv_bfloat16* qkv, const __nv_bfloat16* q_norm_w,
                                 const __nv_bfloat16* k_norm_w, const std::int32_t* frontier_dev,
                                 std::int32_t nb, float eps, __nv_bfloat16* q_out,
                                 __nv_bfloat16* k_out, __nv_bfloat16* v_out, cudaStream_t stream);
// Entry e reads the rings of views[seqs[e].slot] (layer `layer`); split_ws holds nb *
// dflash_attn_workspace_bytes().
void dflash_swa_attention_batched(const __nv_bfloat16* q, const __nv_bfloat16* k_block,
                                  const __nv_bfloat16* v_block, const DflashSlotView* views,
                                  const BatchSeq* seqs, std::int32_t layer,
                                  const std::int32_t* frontier_dev, std::int32_t nb,
                                  std::int32_t sliding_window, std::int32_t ring_cap,
                                  bool is_causal, __nv_bfloat16* attn_out, float* split_ws,
                                  cudaStream_t stream);
void dflash_mlp_nvfp4_batched(const __nv_bfloat16* x, const std::uint8_t* gu_codes,
                              const std::uint8_t* gu_scales, const float* gu_s2,
                              const std::uint8_t* dn_codes, const std::uint8_t* dn_scales,
                              const float* dn_s2, std::int32_t nb, __nv_bfloat16* mid_h,
                              __nv_bfloat16* out, cudaStream_t stream);
void dflash_linear_nvfp4_b8_batched(const __nv_bfloat16* x, const std::uint8_t* codes,
                                    const std::uint8_t* scales, const float* row_scale2,
                                    std::int32_t n, std::int32_t nb, __nv_bfloat16* out,
                                    cudaStream_t stream);
// FP8 (E4M3, BF16 row scales, A16) projections of nb blocks, each block's rows bit-identical to
// linear_fp8's launch for that block alone: conv kernel_projection [512,2048] and fused qkv_proj
// [2560,2048] on 8 rows per block (BF16 out), the draft head [n,2048] (n = 8192, 16384, 32768 or
// 49152) on 7 rows per block (FP32 logits). Return false, launching nothing, for another shape.
// The caller keeps linear_fp8 for INT8 / H64 weights and any setting that moves T <= 8 off A16.
bool dflash_fp8_conv_proj_batched(const __nv_bfloat16* x, const std::uint8_t* codes,
                                  const __nv_bfloat16* scales, std::int32_t n, std::int32_t k,
                                  std::int32_t nb, __nv_bfloat16* out, cudaStream_t stream);
bool dflash_fp8_qkv_batched(const __nv_bfloat16* x, const std::uint8_t* codes,
                            const __nv_bfloat16* scales, std::int32_t n, std::int32_t k,
                            std::int32_t nb, __nv_bfloat16* out, cudaStream_t stream);
bool dflash_fp8_draft_head_batched(const __nv_bfloat16* x, const std::uint8_t* codes,
                                   const __nv_bfloat16* scales, std::int32_t n, std::int32_t k,
                                   std::int32_t nb, float* logits, cudaStream_t stream);
// x: the 7 normalized rows of each entry; entry e's ids / count at + e * supp_stride; logits
// [nb * 7][kDflashMaxSupplement].
void dflash_score_supplement_fp8_batched(const __nv_bfloat16* x, std::int32_t nb,
                                         const std::uint8_t* lm_codes,
                                         const __nv_bfloat16* lm_scales,
                                         const std::int32_t* supp_ids,
                                         const std::int32_t* supp_count_dev,
                                         std::int32_t supp_stride, float* supp_logits,
                                         cudaStream_t stream);
// Stage 2 over nb * 7 rows (stage 1 is row-local: dflash_topk16_stage1 with rows = nb * 7).
void dflash_topk16_stage2_batched(const unsigned long long* tile_ws, std::int32_t nb,
                                  const std::int32_t* id_map, float* out_vals,
                                  std::int32_t* out_ids, const float* supp_logits,
                                  const std::int32_t* supp_ids, const std::int32_t* supp_count_dev,
                                  std::int32_t supp_stride, cudaStream_t stream);
// dflash_select_candidates (slots = 7, config_per_step) per entry: config / seq / frontier
// [nb], dists [nb][7].
void dflash_select_candidates_batched(const float* topk_vals, const std::int32_t* topk_ids,
                                      const float* g_proj, const __nv_bfloat16* pred_cb,
                                      const __nv_bfloat16* succ_cb, const std::int32_t* anchor_dev,
                                      std::int32_t anchor_stride, const std::int32_t* frontier_dev,
                                      const std::uint32_t* seq_dev, const SamplingConfig* config,
                                      std::int32_t nb, std::int32_t* drafts_out,
                                      std::int32_t drafts_stride, DraftDistribution* dists_out,
                                      cudaStream_t stream);

}  // namespace qwengine::kernels
