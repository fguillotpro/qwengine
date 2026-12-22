#pragma once

// Small device-side glue for decode/verify steps: round transition after acceptance, selection of
// the accepted column's MTP state, and single-token step bookkeeping.
#include "core/model_dims.h"
#include "kernels/common/batch.h"
#include "kernels/gdn/gdn.h"
#include "kernels/head/head.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace qwengine::model {

inline constexpr int32_t kStepMaxTokens = dims::kMaxStepTokens;
inline constexpr int32_t kMtpDrafts = 3;

// Device-resident step inputs, refreshed from device-mapped host memory at the start of every graph.
struct alignas(16) StepInDev {
  int32_t tokens[kStepMaxTokens];     // [anchor, d1..dk]
  int32_t positions[kStepMaxTokens];  // base + j
  int32_t drafts[kStepMaxTokens];     // d1..dk (tokens[1..k])
  int32_t k;                          // drafts in this step (T = k + 1)
  int32_t length;                     // committed length (RNG position base)
  uint32_t seq;                       // exchange sequence number
  int32_t draft_kind;                 // 1: drafts are the previous step's MTP drafts d1..dk
  int32_t ple_history[2];             // {prev1, prev2} for VRAM-resident PLE hashing inside graphs
  uint32_t ple_seq;                   // async host PLE ready sequence (waited before Layer 1)
  int32_t rope_delta;                 // 3D mRoPE delta for decode after vision (0 for text-only)
};

// Device-resident step outputs, stored to device-mapped host memory at the end of every graph.
struct alignas(16) StepOutDev {
  int32_t licensed[kStepMaxTokens];  // accepted drafts then the correction/bonus token
  int32_t licensed_count;            // accepted + 1
  int32_t accepted;
  int32_t anchor;                    // last licensed token (next step's anchor)
  int32_t length;
  int32_t mtp_drafts[kStepMaxTokens];  // next model drafts (3 for MTP, 7 for DFlash2)
  int32_t target[kStepMaxTokens];    // per-column argmax of the verify logits (diagnostics)
  float target_gap[kStepMaxTokens];  // optional diagnostics: top-1 minus top-2 before MTP
  float draft_conf[kStepMaxTokens];           // q of each next draft under its proposal
  float draft_conf_expected[kStepMaxTokens];  // sum_x q(x)^2 of each proposal
};

// Device scratch of the step (MTP bridge/AR bookkeeping).
struct alignas(16) StepScratch {
  int32_t alignment_ids[kStepMaxTokens];  // MTP bridge input tokens
  int32_t mtp_token[kStepMaxTokens];      // per-column MTP draft
  int32_t ar_positions[4];
  int32_t ar_token[4];
  int32_t bridge_pos;                     // in->positions[0] + out->accepted
  int32_t accept_done;                    // fused greedy verify column barrier (reset to 0)
  int32_t argmax_done[kStepMaxTokens];    // fused greedy argmax CTA barrier (reset to 0)
  unsigned long long argmax_key[kStepMaxTokens];  // fused greedy argmax winning key (reset to 0)
};

// Device-resident distributions the MTP drafts were drawn from. next[i] belongs to
// out.mtp_drafts[i] and is read by the following step's acceptance; bridge[c] is the bridge
// column c's (the column of the accepted count becomes next[0]).
struct alignas(16) StepDraftDists {
  kernels::DraftDistribution bridge[kStepMaxTokens];
  kernels::DraftDistribution next[kStepMaxTokens];
};

// ---------------------------------------------------------------------------------------------
// Batched decode step (model::BatchRunner, W = 1): row b is sequence b's anchor.
inline constexpr int32_t kBatchMaxRows = dims::kMaxStepTokens;

// Device-resident inputs of one batched decode step, refreshed from device-mapped host memory at
// the start of the step like StepInDev.
struct alignas(16) BatchStepInDev {
  kernels::BatchSeq seqs[kBatchMaxRows];
  int32_t tokens[kBatchMaxRows];          // anchors
  int32_t positions[kBatchMaxRows];       // seqs[b].position: row positions and RNG positions
  int32_t ple_history[kBatchMaxRows][2];  // {prev1, prev2} per row (VRAM-resident PLE)
  const kernels::SamplingConfig* configs[kBatchMaxRows];  // the row's slot config and counts
  int32_t greedy[kBatchMaxRows];          // 1: raw greedy row (step_batch_greedy), 0: sample()
  int32_t B;
  uint32_t ple_seq;                       // async host PLE ready sequence (waited before Layer 1)
  int32_t reserved[2];
};
static_assert(sizeof(BatchStepInDev) % 16 == 0);

struct alignas(16) BatchStepOutDev {
  int32_t tokens[kBatchMaxRows];  // sampled token of each row
};
static_assert(sizeof(BatchStepOutDev) % 16 == 0);

struct alignas(16) BatchStepScratch {
  unsigned long long argmax_key[kBatchMaxRows];  // reset to 0 by the last CTA of each row
  int32_t argmax_done[kBatchMaxRows];
};

// Raw-greedy rows of a batched decode step: for every b < B with in->greedy[b],
// out->tokens[b] = argmax of logits row b (lower id wins ties) and configs[b]->token_counts of it
// += 1, exactly as step_greedy_decode_1 picks and counts a single row. Other rows are untouched.
// `scratch` must start zeroed; every launch leaves it zeroed.
void step_batch_greedy(const float* logits, int32_t vocab, int32_t B, const BatchStepInDev* in,
                       BatchStepOutDev* out, BatchStepScratch* scratch, cudaStream_t s);

// ---------------------------------------------------------------------------------------------
// Batched verify step (model::BatchRunner::verify, B sequences x W rows). Entry b's rows are
// b*W .. b*W+W-1: its anchor, its live drafts, then padding (the anchor repeated at the last live
// position; never committed). Entry b's results land in StepOutDev out[b] exactly where a 2.1
// StepRunner step of that sequence leaves them.
inline constexpr int32_t kBatchMaxVerifyRows = 64;

struct alignas(16) BatchVerifyInDev {
  kernels::BatchSeq seqs[kBatchMaxRows];
  int32_t tokens[kBatchMaxVerifyRows];          // row b*W + j
  int32_t positions[kBatchMaxVerifyRows];       // row positions (padding repeats the last live)
  int32_t ple_history[kBatchMaxRows][2];        // {prev1, prev2} before entry b's anchor
  int32_t drafts[kBatchMaxRows][kStepMaxTokens];  // entry b's live drafts d1..dk
  int32_t k[kBatchMaxRows];                     // live drafts of entry b (<= W - 1)
  int32_t length[kBatchMaxRows];                // committed length (RNG position base)
  uint32_t draft_seq[kBatchMaxRows];            // exchange sequence number of entry b's slot
  int32_t draft_kind[kBatchMaxRows];            // 1: drafts are the slot's last DFlash2 drafts
  int32_t greedy[kBatchMaxRows];                // 1: raw greedy entry (argmax verify)
  const kernels::SamplingConfig* configs[kBatchMaxRows];  // the slot's config and counts
  kernels::DraftDistribution* dists[kBatchMaxRows];       // the slot's StepDraftDists::next
  int32_t B;
  int32_t W;
  uint32_t ple_seq;                             // async host PLE ready sequence
  int32_t reserved;
};
static_assert(sizeof(BatchVerifyInDev) % 16 == 0);

struct alignas(16) BatchVerifyOutDev {
  StepOutDev out[kBatchMaxRows];
};
static_assert(sizeof(BatchVerifyOutDev) % 16 == 0);
static_assert(sizeof(StepOutDev) % sizeof(int32_t) == 0);
inline constexpr int32_t kStepOutStride = int32_t(sizeof(StepOutDev) / sizeof(int32_t));

struct alignas(16) BatchVerifyScratch {
  unsigned long long argmax_key[kBatchMaxVerifyRows];  // reset to 0 by the last CTA of each row
  int32_t argmax_done[kBatchMaxVerifyRows];
  int32_t accept_done[kBatchMaxRows];
  int32_t reserved[kBatchMaxRows];
};

// Raw-greedy entries of a batched verify (in->greedy[b]): entry b's live columns 0..k_b of the
// logits (rows b*W + j) are reduced to their argmax and the drafts are accepted exactly as
// step_greedy_verify_accept / step_greedy_decode_1 accept them (target, licensed, count, accepted,
// anchor, length = in.length + produced, token counts). Other entries are untouched. `scratch`
// must start zeroed; every launch leaves it zeroed.
void step_batch_greedy_verify(const float* logits, int32_t vocab, int32_t B, int32_t W,
                              const BatchVerifyInDev* in, BatchVerifyOutDev* out,
                              BatchVerifyScratch* scratch, cudaStream_t s);

// cfg_out[b] = *in->configs[b] for b < B (per-entry config copies at stable addresses, for
// kernels whose config pointer is fixed when a graph is captured).
void step_batch_gather_configs(const BatchVerifyInDev* in, int32_t B,
                               kernels::SamplingConfig* cfg_out, cudaStream_t s);

// in->dists[b][0..slots) = src[b * slots .. b * slots + slots) for b < B.
void step_batch_scatter_dists(const kernels::DraftDistribution* src, int32_t slots,
                              const BatchVerifyInDev* in, int32_t B, cudaStream_t s);

// step_draft_confidence for entry b: dists[b * slots ..) against out->out[b].mtp_drafts.
void step_batch_draft_confidence(const kernels::DraftDistribution* dists, int32_t slots,
                                 BatchVerifyOutDev* out, int32_t B, cudaStream_t s);

// dst <- src, `bytes` a multiple of 16: step inputs/outputs between device memory and
// device-mapped host memory. A kernel moves them, not a memcpy: copy engines serve the expert-swap
// transfers, behind which a small upload waits 30-50 µs.
void step_copy(void* dst, const void* src, std::size_t bytes, cudaStream_t s);

// T = 1 bookkeeping after sample(): licensed = {sampled}, count 1, accepted 0, anchor = sampled,
// length += 1.
void step_finish_single(const StepInDev* in, StepOutDev* out, cudaStream_t s);

// Optional verification diagnostics. No launch on the production path.
void step_logit_gaps(const float* logits, int32_t rows, StepOutDev* out, cudaStream_t s);

// out.draft_conf[j] = probability of out.mtp_drafts[j] in dists[j] (j < slots) and
// out.draft_conf_expected[j] = sum_x dists[j](x)^2 (its expectation before the draft is drawn); both
// 1 when the distribution is empty (greedy drafting). Read on the host to size the next verify.
void step_draft_confidence(const kernels::DraftDistribution* dists, StepOutDev* out, int32_t slots,
                           cudaStream_t s);

// After speculative_accept (verify, T = k + 1): GDN fold commit count = accepted + 1.
void step_set_gdn_commit(const StepOutDev* out, kernels::GdnStepControl* control, cudaStream_t s);

// Double-buffered deferred GDN fold bookkeeping (1-thread kernel, no HBM state pass).
void step_record_gdn_pending(const StepOutDev* out, kernels::GdnPendingFold* pending,
                             cudaStream_t s);
void step_clear_gdn_pending(kernels::GdnPendingFold* pending, cudaStream_t s);

// MTP round transition: alignment_ids[j] = j < A ? in.tokens[j+1] : out.anchor (j < T);
// ar_positions[i] = in.positions[0] + A + 1 + i.
void step_mtp_transition(const StepInDev* in, const StepOutDev* out, int32_t T,
                         StepScratch* scratch, cudaStream_t s);

// dst[0] = src[A] for an FP32 [T][8192] stream tensor (A = out->accepted).
void step_select_hidden(const float* src, const StepOutDev* out, float* dst, cudaStream_t s);

// Select accepted row A of MTP QSA state (X_mtp -> x_ar, plus q/qkv/q_idx/inj row A -> row 0)
// so MTP indexer_score_topk, qsa_attention, and w.o run at T = 1 instead of T = 4.
void step_select_mtp_qsa(__nv_bfloat16* q, __nv_bfloat16* qkv, __nv_bfloat16* q_idx, float* inj,
                         const float* x_mtp, const StepOutDev* out, float* x_ar, cudaStream_t s);

// Record MTP draft slot `slot` (0..kMtpDrafts-1): out->mtp_drafts[slot] = scratch->ar_token[slot] =
// scratch->mtp_token[0]. When dst != nullptr and src != nullptr, also copies src row 0 -> dst.
void step_ar_advance(const float* src, float* dst, StepOutDev* out, StepScratch* scratch,
                     int32_t slot, cudaStream_t s);

// Fused raw-greedy (temperature <= 0, no penalties) T=1 argmax + finish_single (+ optional MTP
// transition) in one vectorized float4 launch (replaces 2-launch sample + finish_single + mtp_trans).
void step_greedy_decode_1(const float* logits, int32_t vocab, const StepInDev* in, StepOutDev* out,
                          StepScratch* scratch, const kernels::SamplingConfig* config,
                          bool do_mtp_transition, cudaStream_t s);

// Fused raw-greedy verify argmax + greedy accept + length + GDN commit (+ optional MTP transition)
// in one vectorized float4 launch (replaces memset + argmax + memcpy + 2-launch accept + commit + trans).
void step_greedy_verify_accept(const float* logits, int32_t T, int32_t vocab, const StepInDev* in,
                               StepOutDev* out, StepScratch* scratch,
                               kernels::GdnStepControl* gdn_control,
                               const kernels::SamplingConfig* config, bool do_mtp_transition,
                               cudaStream_t s);

// Fused raw-greedy draft argmax + optional hidden copy (src -> dst) + ar_advance in one launch
// (replaces 2-launch sample_drafts + step_ar_advance).
void step_greedy_draft_advance(const float* logits, int32_t vocab, const int32_t* id_map,
                               const float* src_hidden, float* dst_hidden, StepOutDev* out,
                               StepScratch* scratch, kernels::DraftDistribution* dist,
                               int32_t slot, cudaStream_t s);

// Draft head construction: dst row i = src row vocab[i] (FP8 codes of k bytes + BF16 scale).
void gather_fp8_rows(const uint8_t* src_codes, const __nv_bfloat16* src_scales, const int32_t* vocab,
                     int32_t rows, int32_t k, uint8_t* dst_codes, __nv_bfloat16* dst_scales,
                     cudaStream_t s);

// Runtime directional ablation (rank-1 or rank-2 when dir2/weight2 non-null) on a 4-stream GR delta:
//   X[t][s] += delta[t][s] - (*w1) * dot(d1, delta) * d1 - (*w2) * dot(d2, delta) * d2
void step_ablate_delta_add(float* X, const float* delta, const float* dir, const float* weight,
                           int32_t T, cudaStream_t s, const float* dir2 = nullptr,
                           const float* weight2 = nullptr);

// Exact FP32 log-softmax top-K extraction per row (out_vals FP32 [rows][K], out_ids I32 [rows][K]).
void step_log_softmax_topk(const float* logits, int32_t rows, int32_t vocab, int32_t K,
                           float* out_vals, int32_t* out_ids, cudaStream_t s);

// Exact FP32 log-softmax gathered at ref_ids [rows][K] plus row argmax [rows].
void step_log_softmax_gather(const float* logits, int32_t rows, int32_t vocab,
                             const int32_t* ref_ids, int32_t K, float* out_logprobs,
                             int32_t* out_argmax, cudaStream_t s);

}  // namespace qwengine::model
