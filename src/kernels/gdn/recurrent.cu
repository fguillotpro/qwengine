// Modified for qwengine from cinference:src/ops/linear_attention/gated_delta_net/recurrent.cu and
// cinference:src/ops/linear_attention/gated_delta_net/replay.cpp @ 383e5db. See NOTICE.

#include "kernels/gdn/gdn.h"
#include "kernels/gdn/recurrent.cuh"

#include "core/device.h"

#include <cstdint>
#include <stdexcept>
#include <string>

namespace qwengine::kernels {
namespace {

using gdn::StagedMode;
using gdn::StagedParams;

constexpr dim3 kBlock(kWarpSize, gdn::kNumWarps, 1);

void require(bool condition, const char* op, const char* message) {
    if (!condition) { throw std::invalid_argument(std::string(op) + ": " + message); }
}

bool aligned(const void* pointer, std::uintptr_t alignment) {
    return pointer != nullptr && (reinterpret_cast<std::uintptr_t>(pointer) & (alignment - 1)) == 0;
}

void require_pool(const GdnStatePool& pool, std::int32_t layer, const GdnStepControl* control,
                  const char* op) {
    require(aligned(pool.recurrent, 16) && pool.slots > 0, op, "invalid state pool");
    require(layer >= 0 && layer < gdn_dims::kLayers, op, "layer out of range");
    require(aligned(control, 16), op, "control must be a 16-byte aligned device pointer");
}

void require_records(const GdnRecords& records, const char* op) {
    require(aligned(records.conv, 16) && aligned(records.key, 16) && aligned(records.value, 16) &&
                aligned(records.gate, 16),
            op, "invalid record storage");
}

StagedParams source_params(const __nv_bfloat16* conv_out, const float* g, const float* beta,
                           const GdnFusedGate* fused_gate, const GdnStatePool& pool,
                           std::int32_t layer, const GdnStepControl* control, __nv_bfloat16* core,
                           std::int32_t width, const char* op) {
    require_pool(pool, layer, control, op);
    require(aligned(conv_out, 16) && aligned(core, 2), op, "invalid tensor pointer");
    if (fused_gate != nullptr) {
        require(aligned(fused_gate->ab, 4) && aligned(fused_gate->A_log, 4) &&
                    aligned(fused_gate->dt_bias, 4),
                op, "invalid fused gate pointer");
    } else {
        require(aligned(g, 4) && aligned(beta, 4), op, "invalid tensor pointer");
    }
    StagedParams p{};
    p.q         = conv_out;
    p.k         = conv_out + gdn_dims::kKeyDim;
    p.v         = conv_out + 2 * gdn_dims::kKeyDim;
    p.qkv_ld    = gdn_dims::kConvChannels;
    p.g         = g;
    p.beta      = beta;
    if (fused_gate != nullptr) {
        p.ab      = fused_gate->ab;
        p.A_log   = fused_gate->A_log;
        p.dt_bias = fused_gate->dt_bias;
    }
    p.recurrent = pool.recurrent;
    p.control   = control;
    p.out       = core;
    p.layer     = layer;
    p.width     = width;
    return p;
}

__global__ void gdn_swap_slots_kernel(GdnStepControl* control) {
    const std::int32_t source  = control->source_slot;
    control->source_slot      = control->destination_slot;
    control->destination_slot = source;
}

} // namespace

void gdn_recurrent_decode(const __nv_bfloat16* conv_out, const float* g, const float* beta,
                          const GdnStatePool& pool, std::int32_t layer,
                          const GdnStepControl* control, __nv_bfloat16* core,
                          cudaStream_t stream, std::int32_t batch, const GdnRecords* records,
                          const GdnFusedGate* fused_gate) {
    require(batch >= 1, "gdn_recurrent_decode", "batch must be positive");
    StagedParams p = source_params(conv_out, g, beta, fused_gate, pool, layer, control, core, 1,
                                   "gdn_recurrent_decode");
    if (records != nullptr) {
        p.key_record   = records->key;
        p.value_record = records->value;
        p.gate_record  = reinterpret_cast<uint2*>(records->gate);
        p.pending      = records->pending;
    }
    const dim3 grid(gdn::kValueHeadCount, static_cast<unsigned>(batch), gdn::kStateTiles);
    if (fused_gate != nullptr) {
        CUDA_CHECK(pdl_launch(gdn::gdn_staged_kernel<StagedMode::Decode, true>, grid, kBlock, 0,
                              stream, p));
    } else {
        CUDA_CHECK(pdl_launch(gdn::gdn_staged_kernel<StagedMode::Decode, false>, grid, kBlock, 0,
                              stream, p));
    }
}

void gdn_recurrent_record(const __nv_bfloat16* conv_out, const float* g, const float* beta,
                          const GdnStatePool& pool, std::int32_t layer,
                          const GdnStepControl* control, const GdnRecords& records,
                          std::int32_t tokens, __nv_bfloat16* core, cudaStream_t stream,
                          std::int32_t batch, const GdnFusedGate* fused_gate) {
    constexpr const char* kOp = "gdn_recurrent_record";
    require(tokens >= 1 && tokens <= gdn_dims::kMaxRecordWidth, kOp, "tokens must be 1..16");
    require(batch >= 1 && batch <= records.slots, kOp, "batch out of range");
    require_records(records, kOp);
    StagedParams p =
        source_params(conv_out, g, beta, fused_gate, pool, layer, control, core, tokens, kOp);
    p.key_record   = records.key;
    p.value_record = records.value;
    p.gate_record  = reinterpret_cast<uint2*>(records.gate);
    p.pending      = records.pending;
    const dim3 grid(gdn::kValueHeadCount, static_cast<unsigned>(batch), gdn::kStateTiles);
    if (fused_gate != nullptr) {
        CUDA_CHECK(pdl_launch(gdn::gdn_staged_kernel<StagedMode::Record, true>, grid, kBlock, 0,
                              stream, p));
    } else {
        CUDA_CHECK(pdl_launch(gdn::gdn_staged_kernel<StagedMode::Record, false>, grid, kBlock, 0,
                              stream, p));
    }
}

void gdn_fold(const GdnStatePool& pool, const GdnRecords& records, const GdnStepControl* control,
              std::int32_t width, cudaStream_t stream, std::int32_t ctas,
              std::int32_t layer_begin, std::int32_t layer_end, std::int32_t batch) {
    constexpr const char* kOp = "gdn_fold";
    require_pool(pool, 0, control, kOp);
    require(aligned(pool.conv, 16), kOp, "invalid conv state pool");
    require_records(records, kOp);
    require(width >= 1 && width <= gdn_dims::kMaxRecordWidth, kOp, "width must be 1..16");
    require(ctas >= 0, kOp, "ctas must be non-negative");
    require(layer_begin >= 0 && layer_begin <= layer_end && layer_end <= gdn_dims::kLayers, kOp,
            "invalid layer range");
    require(batch >= 1 && batch <= records.slots, kOp, "batch out of range");
    if (layer_begin == layer_end) return;
    StagedParams p{};
    p.key_record   = records.key;
    p.value_record = records.value;
    p.gate_record  = reinterpret_cast<uint2*>(records.gate);
    p.conv_record  = records.conv;
    p.pending      = records.pending;
    p.recurrent    = pool.recurrent;
    p.conv_state   = pool.conv;
    p.control      = control;
    p.layer        = layer_begin;
    p.layer_end    = layer_end;
    p.width        = width;
    const int n_layers = layer_end - layer_begin;
    const dim3 grid    = ctas > 0
                             ? dim3(static_cast<unsigned>(ctas), static_cast<unsigned>(batch), 1)
                             : dim3(gdn::kValueHeadCount, static_cast<unsigned>(batch),
                                    static_cast<unsigned>(n_layers * gdn::kStateTiles));
    CUDA_CHECK(pdl_launch(gdn::gdn_staged_kernel<StagedMode::Fold>, grid, kBlock, 0, stream, p));
}

void gdn_flush_pending(const GdnStatePool& pool, const GdnRecords& records, std::int32_t slot,
                       cudaStream_t stream, std::int32_t layer_begin, std::int32_t layer_end) {
    if (records.pending == nullptr || slot < 0 || slot >= records.slots) return;
    if (layer_begin >= layer_end) return;
    StagedParams p{};
    p.key_record   = records.key;
    p.value_record = records.value;
    p.gate_record  = reinterpret_cast<uint2*>(records.gate);
    p.conv_record  = records.conv;
    p.pending      = records.pending;
    p.recurrent    = pool.recurrent;
    p.conv_state   = pool.conv;
    p.layer        = layer_begin;
    p.layer_end    = layer_end;
    const int n_layers = layer_end - layer_begin;
    const dim3 grid(gdn::kValueHeadCount, 1u, static_cast<unsigned>(n_layers * gdn::kStateTiles));
    gdn::gdn_flush_pending_kernel<<<grid, kBlock, 0, stream>>>(p, slot);
    CUDA_CHECK(cudaGetLastError());
    gdn::gdn_clear_pending_slot_kernel<<<1, 1, 0, stream>>>(records.pending, slot);
    CUDA_CHECK(cudaGetLastError());
}

void gdn_swap_slots(GdnStepControl* control, cudaStream_t stream) {
    require(aligned(control, 16), "gdn_swap_slots", "invalid control pointer");
    gdn_swap_slots_kernel<<<1, 1, 0, stream>>>(control);
    CUDA_CHECK(cudaGetLastError());
}

// ============================================================================================
// Batched (multi-sequence) entry points. Each CTA builds the single-sequence StagedParams of its
// sequence (rows offset to b*W, pool/records/control from the slot view) and runs the same
// staged_decode_fast / staged_record_fast device code as gdn_staged_kernel with b = 0; the
// kernels above and their launch configurations are unchanged.
// ============================================================================================
namespace {

void require_batched(const GdnSlotView* views, std::int32_t layer, const BatchSeq* seqs,
                     std::int32_t B, std::int32_t W, const char* op) {
    require(aligned(views, 16) && aligned(seqs, 16), op, "invalid views or seqs pointer");
    require(layer >= 0 && layer < gdn_dims::kLayers, op, "layer out of range");
    require(B >= 1 && B <= 65535, op, "B must be 1..65535");
    require(W >= 1 && W <= kMaxBatchWidth, op, "W must be 1..kMaxBatchWidth");
}

StagedParams batched_params(const __nv_bfloat16* conv_out, const float* g, const float* beta,
                            const GdnFusedGate* fused_gate, std::int32_t layer,
                            __nv_bfloat16* core, std::int32_t width, const char* op) {
    require(aligned(conv_out, 16) && aligned(core, 2), op, "invalid tensor pointer");
    if (fused_gate != nullptr) {
        require(aligned(fused_gate->ab, 4) && aligned(fused_gate->A_log, 4) &&
                    aligned(fused_gate->dt_bias, 4),
                op, "invalid fused gate pointer");
    } else {
        require(aligned(g, 4) && aligned(beta, 4), op, "invalid tensor pointer");
    }
    StagedParams p{};
    p.q      = conv_out;
    p.k      = conv_out + gdn_dims::kKeyDim;
    p.v      = conv_out + 2 * gdn_dims::kKeyDim;
    p.qkv_ld = gdn_dims::kConvChannels;
    p.g      = g;
    p.beta   = beta;
    if (fused_gate != nullptr) {
        p.ab      = fused_gate->ab;
        p.A_log   = fused_gate->A_log;
        p.dt_bias = fused_gate->dt_bias;
    }
    p.out   = core;
    p.layer = layer;
    p.width = width;
    return p;
}

// grid (32 value heads, B, 8 state tiles) like gdn_staged_kernel; `base` holds the B*W-row
// tensors and base.width = W.
template <StagedMode Mode, bool FusedGate>
__global__ void __launch_bounds__(kWarpSize* gdn::kNumWarps, 4)
    gdn_staged_batched_kernel(const __grid_constant__ StagedParams base,
                              const GdnSlotView* __restrict__ views,
                              const BatchSeq* __restrict__ seqs) {
    static_assert(Mode != StagedMode::Fold);
    const int b             = static_cast<int>(blockIdx.y);
    const int tile          = static_cast<int>(blockIdx.z * gridDim.x + blockIdx.x);
    const std::int64_t row0 = static_cast<std::int64_t>(b) * base.width;
    if (pdl_load_settled(&seqs[b].valid) <= 0) {
        // Padding entry: zero this CTA's core rows (one value head, one 16-row state tile).
        pdl_trigger();
        pdl_wait();
        const int thread     = static_cast<int>(threadIdx.y) * kWarpSize + static_cast<int>(threadIdx.x);
        const int value_head = tile % gdn::kValueHeadCount;
        const int tile_dv    = (tile / gdn::kValueHeadCount) * gdn::kBlockDv;
        for (int i = thread; i < base.width * gdn::kBlockDv; i += kWarpSize * gdn::kNumWarps) {
            const int t = i / gdn::kBlockDv;
            const int d = i - t * gdn::kBlockDv;
            base.out[(row0 + t) * gdn_dims::kValueDim +
                     static_cast<std::int64_t>(value_head) * gdn::kStateDim + tile_dv + d] =
                __float2bfloat16(0.0f);
        }
        return;
    }
    const GdnSlotView view = views[pdl_load_settled(&seqs[b].slot)];
    StagedParams p  = base;
    p.q             = base.q + row0 * base.qkv_ld;
    p.k             = base.k + row0 * base.qkv_ld;
    p.v             = base.v + row0 * base.qkv_ld;
    p.g             = base.g != nullptr ? base.g + row0 * gdn::kValueHeadCount : nullptr;
    p.beta          = base.beta != nullptr ? base.beta + row0 * gdn::kValueHeadCount : nullptr;
    p.ab            = base.ab != nullptr ? base.ab + row0 * gdn_dims::kAbLd : nullptr;
    p.out           = base.out + row0 * gdn_dims::kValueDim;
    p.key_record    = view.rec_key;
    p.value_record  = view.rec_value;
    p.gate_record   = reinterpret_cast<uint2*>(view.rec_gate);
    p.pending       = view.pending;
    p.recurrent     = view.recurrent;
    p.control       = view.control;
    if constexpr (Mode == StagedMode::Decode) {
        gdn::staged_decode_fast<FusedGate>(p, tile, 0);
    } else {
        gdn::staged_record_fast<FusedGate>(p, tile, 0);
    }
}

// record_gdn_pending_kernel / clear_gdn_pending_kernel (model/step_kernels.cu) per sequence.
__global__ void gdn_pending_record_batched_kernel(const GdnSlotView* __restrict__ views,
                                                  const BatchSeq* __restrict__ seqs,
                                                  std::int32_t B, const std::int32_t* commit,
                                                  std::int32_t commit_stride) {
    pdl_trigger();
    const int b = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (b >= B || pdl_load_settled(&seqs[b].valid) <= 0) return;
    const GdnSlotView view  = views[pdl_load_settled(&seqs[b].slot)];
    GdnPendingFold* pending = view.pending + pdl_load_settled(&view.control->source_slot);
    const std::int32_t prev_commit = pdl_load_settled(&pending->commit);
    const std::int32_t prev_bank   = pdl_load_settled(&pending->bank);
    const std::int32_t write_bank  = (prev_commit > 0) ? (prev_bank ^ 1) : 0;
    pdl_wait();
    const std::int32_t c = pdl_coherent(commit)[static_cast<std::int64_t>(b) * commit_stride];
    pending->commit      = min(max(c, 0), gdn::kBankStride);
    pending->bank        = write_bank;
}

__global__ void gdn_pending_clear_batched_kernel(const GdnSlotView* __restrict__ views,
                                                 const BatchSeq* __restrict__ seqs,
                                                 std::int32_t B) {
    const int b = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (b >= B || seqs[b].valid <= 0) return;
    const GdnSlotView view = views[seqs[b].slot];
    view.pending[view.control->source_slot] = {0, 0};
}

template <StagedMode Mode>
void launch_staged_batched(const StagedParams& p, const GdnSlotView* views, const BatchSeq* seqs,
                           std::int32_t B, bool fused, cudaStream_t stream) {
    const dim3 grid(gdn::kValueHeadCount, static_cast<unsigned>(B), gdn::kStateTiles);
    if (fused) {
        CUDA_CHECK(pdl_launch(gdn_staged_batched_kernel<Mode, true>, grid, kBlock, 0, stream, p,
                              views, seqs));
    } else {
        CUDA_CHECK(pdl_launch(gdn_staged_batched_kernel<Mode, false>, grid, kBlock, 0, stream, p,
                              views, seqs));
    }
}

} // namespace

void gdn_recurrent_decode_batched(const __nv_bfloat16* conv_out, const float* g,
                                  const float* beta, const GdnSlotView* views, std::int32_t layer,
                                  const BatchSeq* seqs, std::int32_t B, __nv_bfloat16* core,
                                  cudaStream_t stream, const GdnFusedGate* fused_gate) {
    constexpr const char* kOp = "gdn_recurrent_decode_batched";
    require_batched(views, layer, seqs, B, 1, kOp);
    const StagedParams p = batched_params(conv_out, g, beta, fused_gate, layer, core, 1, kOp);
    launch_staged_batched<StagedMode::Decode>(p, views, seqs, B, fused_gate != nullptr, stream);
}

void gdn_recurrent_record_batched(const __nv_bfloat16* conv_out, const float* g,
                                  const float* beta, const GdnSlotView* views, std::int32_t layer,
                                  const BatchSeq* seqs, std::int32_t B, std::int32_t W,
                                  __nv_bfloat16* core, cudaStream_t stream,
                                  const GdnFusedGate* fused_gate) {
    constexpr const char* kOp = "gdn_recurrent_record_batched";
    require_batched(views, layer, seqs, B, W, kOp);
    const StagedParams p = batched_params(conv_out, g, beta, fused_gate, layer, core, W, kOp);
    launch_staged_batched<StagedMode::Record>(p, views, seqs, B, fused_gate != nullptr, stream);
}

void gdn_pending_record_batched(const GdnSlotView* views, const BatchSeq* seqs, std::int32_t B,
                                const std::int32_t* commit, std::int32_t commit_stride,
                                cudaStream_t stream) {
    constexpr const char* kOp = "gdn_pending_record_batched";
    require_batched(views, 0, seqs, B, 1, kOp);
    require(aligned(commit, 4), kOp, "invalid commit pointer");
    const int threads = 128;
    CUDA_CHECK(pdl_launch(gdn_pending_record_batched_kernel,
                          dim3(static_cast<unsigned>((B + threads - 1) / threads)),
                          dim3(threads), 0, stream, views, seqs, B, commit, commit_stride));
}

void gdn_pending_clear_batched(const GdnSlotView* views, const BatchSeq* seqs, std::int32_t B,
                               cudaStream_t stream) {
    require_batched(views, 0, seqs, B, 1, "gdn_pending_clear_batched");
    const int threads = 128;
    gdn_pending_clear_batched_kernel<<<(B + threads - 1) / threads, threads, 0, stream>>>(views,
                                                                                         seqs, B);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace qwengine::kernels
