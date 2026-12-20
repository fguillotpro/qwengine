#pragma once

// Per-layer n-gram embedding (PLE), applied before layer 1's attention GR.
//
//   E   = 16 FP8-E4M3 rows x 128 scaled by weight_scale (ple_dequant) -> bf16 [T][2048]
//   K   = key(E) bf16 [T][8192], V = value(E) bf16 [T][2048]          (linear area)
//   Kn  = bf16(rmsnorm_2048-groups(K) * norm_key)
//   Qn  = bf16(rmsnorm_2048-groups(X) * norm_query)
//   g_s = sum_d Kn_s * Qn_s / sqrt(2048);  g_s = sign(g_s) * sqrt(max(|g_s|, 1e-6))
//   GV_s = bf16(sigmoid(g_s) * V)
//   c   = bf16(rmsnorm_2048-groups(GV) * norm_conv)
//   out = GV + silu(w0*c[t-9] + w1*c[t-6] + w2*c[t-3] + w3*c[t])   (depthwise, 8192 channels)
//   X  += out
// All norms use eps 1e-6 with FP32 effective multipliers (1+w). The conv state is the last 9 c
// vectors, BF16 [9][8192] oldest first (zero at sequence start).
#include "kernels/common/batch.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace qwengine::kernels {

// E[t][i] = bf16(e4m3(rows[t*2048 + i]) * weight_scale) from raw FP8 E4M3 rows [T][16][128].
// `rows` may live in host-mapped pinned memory or device memory and must be 16-byte aligned.
// When `ready_flag` and `expected_seq` are non-null, each CTA waits with acquire-sys semantics for
// `*ready_flag >= *expected_seq` before reading `rows`, letting the CPU gather PLE rows in parallel
// with Layer 0 GPU execution. E is BF16 [T][2048].
void ple_dequant(const std::uint8_t* rows, std::int32_t T, float weight_scale, __nv_bfloat16* E,
                 cudaStream_t stream, const std::uint32_t* ready_flag = nullptr,
                 const std::uint32_t* expected_seq = nullptr);

// Dequantizes 72-byte INT4-mid group-16 PLE rows [T][16][72] (1152 B/token) into BF16 E [T][2048].
void ple_dequant_int4(const std::uint8_t* rows, std::int32_t T, float weight_scale, __nv_bfloat16* E,
                      cudaStream_t stream, const std::uint32_t* ready_flag = nullptr,
                      const std::uint32_t* expected_seq = nullptr);

// Device-resident contiguous FP8-E4M3 PLE table ([total_rows][128]) + hash parameters.
struct PleDeviceTable {
    const std::uint8_t* data       = nullptr;
    std::int64_t multipliers[3]    = {};
    std::int64_t head_sizes[16]    = {};
    std::int64_t head_offsets[16]  = {};
    std::int32_t eos               = 248046;
    float weight_scale             = 1.0f;
};

// Fused device-side n-gram hash + gather from VRAM-resident FP8 PLE table + BF16 dequant into
// E [T][2048]. When `history_dev` is non-null (CUDA-graph decode/verify), reads {prev1, prev2}
// from device memory; otherwise uses {prev1_host, prev2_host} directly (eager prefill).
void ple_gather_dequant(const PleDeviceTable& table, const std::int32_t* tokens, std::int32_t T,
                        const std::int32_t* history_dev, std::int32_t prev1_host,
                        std::int32_t prev2_host, __nv_bfloat16* E, cudaStream_t stream);

struct PleMixWeights {
    const float* norm_key    = nullptr; // [8192] (1+w)
    const float* norm_query  = nullptr; // [8192] (1+w)
    const float* norm_conv   = nullptr; // [8192] (1+w)
    const float* conv_weight = nullptr; // [8192][4], tap 3 multiplies c[t]
};

// Workspace for ple_mix over T tokens (per-(token, stream) gate values).
[[nodiscard]] std::size_t ple_mix_workspace_bytes(std::int32_t T);

/**
 * X FP32 [T][4][2048] += out (see above). K bf16 [T][8192], V bf16 [T][2048]. c_record
 * receives c, BF16 [T][8192]; column t's conv reads c_record for t-9+3j >= 0 and
 * conv_state[9 + t-9+3j] otherwise.
 *   commit_state == false (decode/verify, T <= kMaxStepTokens): conv_state is read only;
 *     ple_fold later commits the accepted prefix of c_record.
 *   commit_state == true (prefill chunk, any T): afterwards conv_state = last 9 of
 *     (conv_state || c[0:T]).
 */
void ple_mix(float* X, const __nv_bfloat16* K, const __nv_bfloat16* V, const PleMixWeights& w,
             __nv_bfloat16* conv_state, __nv_bfloat16* c_record, std::int32_t T,
             bool commit_state, void* workspace, std::size_t workspace_bytes,
             cudaStream_t stream);

// conv_state = last 9 of (conv_state || c_record[0:n]) with n = clamp(*n_commit, 0, max_commit)
// read from device memory (accepted drafts + 1). c_record is BF16 [>= max_commit][8192].
void ple_fold(__nv_bfloat16* conv_state, const __nv_bfloat16* c_record,
              const std::int32_t* n_commit, std::int32_t max_commit, cudaStream_t stream);

// ---------------------------------------------------------------------------------------------
// Batched (multi-sequence) entry points; see kernels/common/batch.h. B sequences x W rows
// (1 <= W <= kMaxBatchWidth), row r = b*W + j. X, K, V, E, c_record and `tokens` use the row
// layout of the single-sequence calls with T = B*W. `conv_states[s]` is slot s's PLE conv state
// (ModelState::ple_conv_state()); `seqs` (device, B entries) picks each sequence's slot. Every
// active sequence gets exactly the single-sequence result for T = W on its own conv state.
// ---------------------------------------------------------------------------------------------

// ple_gather_dequant per sequence: row j of sequence b hashes tokens[b*W + j] with its two
// predecessors, rows j < 2 taking them from history[2b] (prev1) and history[2b + 1] (prev2)
// (device int32 [B][2], indexed by batch entry). Padding entries (valid == 0) get zero rows.
void ple_gather_dequant_batched(const PleDeviceTable& table, const std::int32_t* tokens,
                                const std::int32_t* history, const BatchSeq* seqs, std::int32_t B,
                                std::int32_t W, __nv_bfloat16* E, cudaStream_t stream);

// ple_mix per sequence (workspace: ple_mix_workspace_bytes(B * W)). commit_state == true commits
// all W rows of every active sequence to its conv state (decode, W = 1); false leaves the states
// for ple_fold_batched (verify). Padding entries leave their X rows unchanged.
void ple_mix_batched(float* X, const __nv_bfloat16* K, const __nv_bfloat16* V,
                     const PleMixWeights& w, __nv_bfloat16* const* conv_states,
                     const BatchSeq* seqs, std::int32_t B, std::int32_t W,
                     __nv_bfloat16* c_record, bool commit_state, void* workspace,
                     std::size_t workspace_bytes, cudaStream_t stream);

// ple_fold per sequence: conv_states[slot_b] = last 9 of (state || c_record rows b*W .. b*W+n-1)
// with n = clamp(n_commit[b * n_commit_stride], 0, W) read from device memory.
void ple_fold_batched(__nv_bfloat16* const* conv_states, const BatchSeq* seqs,
                      const __nv_bfloat16* c_record, const std::int32_t* n_commit,
                      std::int32_t n_commit_stride, std::int32_t B, std::int32_t W,
                      cudaStream_t stream);

} // namespace qwengine::kernels
