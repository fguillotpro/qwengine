#pragma once

// Gated DeltaNet (GDN) kernels for the 36 linear-attention layers of Qwen3.8-Flash-Next.
//
// Per-layer data flow (T = tokens in the step/chunk, all buffers token-major):
//   qkvz  BF16 [T][16384] = q(2048) | k(2048) | v(6144) | z(6144)        (Linear agent output)
//   ab    FP32 [T][96]    = a(48) | b(48)                                (BF16 GEMV output)
//   conv:     conv_out BF16 [T][10240] = silu(causal depthwise conv4(qkvz[:, 0:10240]))
//             weight F32 [10240][4] channel-major, tap 3 multiplies x[t]; history BF16 [3][10240]
//             oldest first.
//   gating:   g[t][h] = -exp(A_log[h]) * softplus(a[t][h] + dt_bias[h]), beta[t][h] = sigmoid(b)
//             (FP32 [T][48] each).
//   core:     q = conv_out[:, 0:2048], k = conv_out[:, 2048:4096], v = conv_out[:, 4096:10240]
//             are read in place (row stride 10240, no copies); q/k are L2-normalized
//             (x * rsqrt(sum x^2 + 1e-6)) per 128-wide head, value head h uses q/k head h/3,
//             S = S*exp(g); delta = beta*(v - S k); S += delta k^T; o = (S q) / sqrt(128).
//             Output core BF16 [T][6144]; state FP32 [48][128 v][128 k] per layer.
//   out_norm: out[t][h*128+d] = bf16(bf16(core*rsqrt(mean_h(core^2)+1e-6)) * w[d] * sigmoid(z)).
//
// Decode paths (CUDA-graph capturable; kernels never allocate or synchronize):
//   * plain T=1 step:   gdn_conv_decode + gdn_recurrent_decode update the state of
//                       control->source_slot in place.
//   * verify step T<=16: gdn_conv_record + gdn_recurrent_record leave every state untouched and
//                       write per-column records; after acceptance, gdn_fold (one launch, all 36
//                       layers) replays control->commit records from control->source_slot into
//                       control->destination_slot. Records + fold are bit-identical to `commit`
//                       sequential plain T=1 steps (state, conv history and outputs).
//   * gdn_swap_slots flips source/destination for ping-pong state slots (optional; the fold is
//     also correct with source == destination).
// Capture-time constants: tensor pointers, `layer`, `tokens` (the graph width) and the pool
// geometry. Dynamic per-replay values are read from the device-resident GdnStepControl
// (source/destination slot, commit count).
//
// Prefill paths (eager; host scalars are read at launch): gdn_conv_prefill and gdn_prefill
// (chunked for the leading T - T%64 tokens, chunk 64, then a recurrent tail; any T >= 1).

#include "kernels/common/batch.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace qwengine::kernels {

namespace gdn_dims {
inline constexpr std::int32_t kLayers         = 30;
inline constexpr std::int32_t kQkHeads        = 16;
inline constexpr std::int32_t kValueHeads     = 32;
inline constexpr std::int32_t kHeadDim        = 128;
inline constexpr std::int32_t kKeyDim         = kQkHeads * kHeadDim;               // 2048
inline constexpr std::int32_t kValueDim       = kValueHeads * kHeadDim;            // 4096
inline constexpr std::int32_t kConvChannels   = 2 * kKeyDim + kValueDim;           // 8192
inline constexpr std::int32_t kConvHistory    = 3;                                 // width 4 - 1
inline constexpr std::int32_t kQkvzLd         = kConvChannels + kValueDim;         // 12288
inline constexpr std::int32_t kZOffset        = kConvChannels;                     // z columns
inline constexpr std::int32_t kAbLd           = 2 * kValueHeads;                   // 64
inline constexpr std::int32_t kMaxRecordWidth = 16;                                // verify width
inline constexpr std::int32_t kChunk          = 64;
inline constexpr std::size_t kRecurrentLayerElems =
    static_cast<std::size_t>(kValueHeads) * kHeadDim * kHeadDim;                   // 524288
inline constexpr std::size_t kConvLayerElems =
    static_cast<std::size_t>(kConvHistory) * kConvChannels;                        // 24576
} // namespace gdn_dims

// ---------------------------------------------------------------------------------------------
// State pool: `slots` complete GDN state images (all 36 layers). Slot-major so one slot is two
// contiguous ranges (session snapshots copy a slot with two memcpys):
//   recurrent FP32 [slots][36][48][128 v][128 k]   (3 MiB per layer, 108 MiB per slot)
//   conv      BF16 [slots][36][3][10240]           (60 KiB per layer)
struct GdnStatePool {
    float* recurrent         = nullptr;
    __nv_bfloat16* conv      = nullptr;
    std::int32_t slots       = 0;
};

// Total backing bytes for a pool of `slots` (>= 1) slots; regions are 256-byte aligned.
std::size_t gdn_state_pool_bytes(std::int32_t slots);
// Bytes of one slot's recurrent / conv image (all 36 layers).
std::size_t gdn_state_slot_recurrent_bytes();
std::size_t gdn_state_slot_conv_bytes();
// Binds caller-owned device memory (>= gdn_state_pool_bytes(slots), 256-byte aligned).
GdnStatePool gdn_state_pool_bind(void* backing, std::size_t backing_bytes, std::int32_t slots);
// Per-(slot, layer) pointers; layer is the dense GDN index 0..35.
float* gdn_recurrent_state(const GdnStatePool& pool, std::int32_t slot, std::int32_t layer);
__nv_bfloat16* gdn_conv_state(const GdnStatePool& pool, std::int32_t slot, std::int32_t layer);

// Device-resident per-step control, read by decode kernels at graph replay.
struct alignas(16) GdnStepControl {
    std::int32_t source_slot;       // committed state at the start of the step
    std::int32_t destination_slot;  // fold output (may equal source_slot)
    std::int32_t commit;            // columns the fold commits (clamped to [0, record width])
    std::int32_t reserved;
};

// Per-slot deferred-fold state: when commit > 0, record bank `bank` (0 -> cols 0..7, 1 -> cols
// 8..15) holds `commit` un-folded columns from the previous verify step. The next step's
// gdn_conv/gdn_recurrent folds them in-register before processing its own tokens (zero extra HBM
// reads of the 60 MiB/slot recurrent state) and writes its new records to `bank ^ 1`.
struct alignas(8) GdnPendingFold {
    std::int32_t commit;
    std::int32_t bank;
};

// ---------------------------------------------------------------------------------------------
// Verify records for all 30 layers, width capacity 16 (two 8-column banks per (slot, layer)):
//   conv    BF16 [slots][30][16][8192]   raw conv inputs x[t]
//   key     BF16 [slots][30][16][16][128] raw (unnormalized) keys
//   value   BF16 [slots][30][16][32][128]
//   gate    FP32 [slots][30][16][32][2]  {g, beta}
//   pending [slots]                      deferred-fold state {commit, bank}
struct GdnRecords {
    __nv_bfloat16* conv     = nullptr;
    __nv_bfloat16* key      = nullptr;
    __nv_bfloat16* value    = nullptr;
    float* gate             = nullptr;
    GdnPendingFold* pending = nullptr;
    std::int32_t slots      = 1;
};

std::size_t gdn_records_bytes(std::int32_t slots = 1);
GdnRecords gdn_records_bind(void* backing, std::size_t backing_bytes, std::int32_t slots = 1);

// ---------------------------------------------------------------------------------------------
// Convolution. `qkvz` points at row 0 of the projection output (row stride 16384); only columns
// 0..10239 are read. conv_out is BF16 [T][10240]. conv_w is F32 [10240][4].

// T = 1, in place on the conv history of (control[b].source_slot, layer) for b < batch.
// When `records != nullptr`, folds any pending deferred conv columns before the T=1 step.
void gdn_conv_decode(const __nv_bfloat16* qkvz, const float* conv_w, const GdnStatePool& pool,
                     std::int32_t layer, const GdnStepControl* control, __nv_bfloat16* conv_out,
                     cudaStream_t stream, std::int32_t batch = 1,
                     const GdnRecords* records = nullptr);

// T = 1..16 verify columns per sequence starting from (control[b].source_slot, layer); no state write.
void gdn_conv_record(const __nv_bfloat16* qkvz, const float* conv_w, const GdnStatePool& pool,
                     std::int32_t layer, const GdnStepControl* control, const GdnRecords& records,
                     std::int32_t tokens, __nv_bfloat16* conv_out, cudaStream_t stream,
                     std::int32_t batch = 1);

// Prefill (eager), any T >= 1: reads history `state_in`, writes conv_out and the trailing
// history to `state_out` (may alias state_in).
void gdn_conv_prefill(const __nv_bfloat16* qkvz, const float* conv_w,
                      const __nv_bfloat16* state_in, __nv_bfloat16* state_out,
                      __nv_bfloat16* conv_out, std::int32_t tokens, cudaStream_t stream);

// ---------------------------------------------------------------------------------------------
// Gating: ab FP32 [T][96] -> g, beta FP32 [T][48]. A_log, dt_bias F32 [48].
void gdn_gating(const float* ab, const float* A_log, const float* dt_bias, float* g, float* beta,
                std::int32_t tokens, cudaStream_t stream);

// ---------------------------------------------------------------------------------------------
// Optional fused-gating inputs passed directly to gdn_recurrent_decode / gdn_recurrent_record,
// eliminating the standalone gdn_gating launch and ws.g/ws.beta round-trip.
struct GdnFusedGate {
    const float* ab      = nullptr;  // FP32 [T][64] = a(32) | b(32)
    const float* A_log   = nullptr;  // FP32 [32]
    const float* dt_bias = nullptr;  // FP32 [32]
};

// Recurrence. conv_out BF16 [T][10240] supplies q/k/v; g/beta FP32 [T][48] (or fused_gate);
// core BF16 [T][6144].

// T = 1, in place on (control[b].source_slot, layer) for b < batch.
// When `records != nullptr`, folds any pending deferred recurrent columns in-register first.
void gdn_recurrent_decode(const __nv_bfloat16* conv_out, const float* g, const float* beta,
                          const GdnStatePool& pool, std::int32_t layer,
                          const GdnStepControl* control, __nv_bfloat16* core,
                          cudaStream_t stream, std::int32_t batch = 1,
                          const GdnRecords* records = nullptr,
                          const GdnFusedGate* fused_gate = nullptr);

// T = 1..16 verify columns per sequence from (control[b].source_slot, layer); folds any pending
// deferred columns from the previous verify step in-register before running the new columns.
void gdn_recurrent_record(const __nv_bfloat16* conv_out, const float* g, const float* beta,
                          const GdnStatePool& pool, std::int32_t layer,
                          const GdnStepControl* control, const GdnRecords& records,
                          std::int32_t tokens, __nv_bfloat16* core, cudaStream_t stream,
                          std::int32_t batch = 1,
                          const GdnFusedGate* fused_gate = nullptr);

// One launch for layers [layer_begin, layer_end) (and all `batch` sequences): replays record
// columns [0, commit[b]) from source_slot into destination_slot.
void gdn_fold(const GdnStatePool& pool, const GdnRecords& records, const GdnStepControl* control,
              std::int32_t width, cudaStream_t stream, std::int32_t ctas = 0,
              std::int32_t layer_begin = 0, std::int32_t layer_end = gdn_dims::kLayers,
              std::int32_t batch = 1);

// Flushes any pending deferred fold on `slot` for layers [layer_begin, layer_end) into `pool` and
// clears `records.pending[slot]` (no-op on GPU if `records.pending[slot].commit == 0`).
void gdn_flush_pending(const GdnStatePool& pool, const GdnRecords& records, std::int32_t slot,
                       cudaStream_t stream, std::int32_t layer_begin = 0,
                       std::int32_t layer_end = gdn_dims::kLayers);

// Swaps control->source_slot and control->destination_slot (single-thread kernel).
void gdn_swap_slots(GdnStepControl* control, cudaStream_t stream);

// Prefill recurrence (eager), any T >= 1: chunked WY form (chunk 64) over the leading T - T%64
// tokens with FP32 intermediates and FP32 FMA throughout, recurrent kernel for the tail.
// state_in/state_out are one layer's FP32 [48][128][128] (may alias). Workspace (FP32
// normalized q/k, U, W, intra-chunk Q.K, decays) is ~74.5 KiB per token, 0 for T < 64.
std::size_t gdn_prefill_workspace_bytes(std::int32_t tokens);
void gdn_prefill(const __nv_bfloat16* conv_out, const float* g, const float* beta,
                 const float* state_in, float* state_out, __nv_bfloat16* core,
                 std::int32_t tokens, void* workspace, std::size_t workspace_bytes,
                 cudaStream_t stream);

// ---------------------------------------------------------------------------------------------
// Gated output norm. core BF16 [T][6144]; z = qkvz + 10240 with row stride z_ld (16384);
// w F32 [128] (plain weight); out BF16 [T][6144] (may not alias core).
void gdn_out_norm(const __nv_bfloat16* core, const __nv_bfloat16* z, std::int32_t z_ld,
                  const float* w, __nv_bfloat16* out, std::int32_t tokens, cudaStream_t stream);

// ---------------------------------------------------------------------------------------------
// Batched (multi-sequence) decode/verify; see kernels/common/batch.h. B sequences x W rows
// (1 <= W <= kMaxBatchWidth), row r = b*W + j; qkvz, ab, g, beta, conv_out and core use the row
// layout of the single-sequence calls with T = B*W. Each slot keeps its own state pool, records
// and step control (its ModelState's, one image each); `views` is the table for one loop pass,
// indexed by BatchSeq::slot. Every active sequence gets exactly the result of the corresponding
// single-sequence call (batch = 1, tokens = W) on its own pool/records/control, including the
// deferred fold of pending verify columns. Padding entries (valid == 0) touch no state and get
// zero core rows.

struct alignas(16) GdnSlotView {
    float* recurrent           = nullptr;  // GdnStatePool::recurrent of the slot (pass)
    __nv_bfloat16* conv        = nullptr;  // GdnStatePool::conv
    __nv_bfloat16* rec_conv    = nullptr;  // GdnRecords::conv
    __nv_bfloat16* rec_key     = nullptr;  // GdnRecords::key
    __nv_bfloat16* rec_value   = nullptr;  // GdnRecords::value
    float* rec_gate            = nullptr;  // GdnRecords::gate
    GdnPendingFold* pending    = nullptr;  // GdnRecords::pending (indexed by control->source_slot)
    const GdnStepControl* control = nullptr;  // the slot's step control (ModelState: slot 0 -> 0)
};
static_assert(sizeof(GdnSlotView) == 64);

// gdn_conv_decode (W = 1) per sequence, with the deferred fold of pending conv columns.
void gdn_conv_decode_batched(const __nv_bfloat16* qkvz, const float* conv_w,
                             const GdnSlotView* views, std::int32_t layer, const BatchSeq* seqs,
                             std::int32_t B, __nv_bfloat16* conv_out, cudaStream_t stream);

// gdn_conv_record per sequence (W columns each).
void gdn_conv_record_batched(const __nv_bfloat16* qkvz, const float* conv_w,
                             const GdnSlotView* views, std::int32_t layer, const BatchSeq* seqs,
                             std::int32_t B, std::int32_t W, __nv_bfloat16* conv_out,
                             cudaStream_t stream);

// gdn_recurrent_decode (W = 1, records attached) per sequence. Either g/beta or fused_gate.
void gdn_recurrent_decode_batched(const __nv_bfloat16* conv_out, const float* g,
                                  const float* beta, const GdnSlotView* views, std::int32_t layer,
                                  const BatchSeq* seqs, std::int32_t B, __nv_bfloat16* core,
                                  cudaStream_t stream, const GdnFusedGate* fused_gate = nullptr);

// gdn_recurrent_record per sequence (W columns each). Either g/beta or fused_gate.
void gdn_recurrent_record_batched(const __nv_bfloat16* conv_out, const float* g,
                                  const float* beta, const GdnSlotView* views, std::int32_t layer,
                                  const BatchSeq* seqs, std::int32_t B, std::int32_t W,
                                  __nv_bfloat16* core, cudaStream_t stream,
                                  const GdnFusedGate* fused_gate = nullptr);

// After a verify step (per pass): every active sequence's pending fold becomes
// {commit[b * commit_stride] clamped to [0, 8], bank its records were just written to}, exactly as
// the single-sequence step's record_gdn_pending does with licensed_count.
void gdn_pending_record_batched(const GdnSlotView* views, const BatchSeq* seqs, std::int32_t B,
                                const std::int32_t* commit, std::int32_t commit_stride,
                                cudaStream_t stream);

// After a decode step (per pass): clears every active sequence's pending fold (the decode kernels
// folded it in place), as the single-sequence step's clear_gdn_pending does.
void gdn_pending_clear_batched(const GdnSlotView* views, const BatchSeq* seqs, std::int32_t B,
                               cudaStream_t stream);

} // namespace qwengine::kernels
