#pragma once

// Continuous batching: the batch descriptor shared by the batched (multi-sequence) kernels.
//
// One batched decode/verify step runs B sequences of W rows each. Row-local layers (linears, MoE,
// norms, the PLE gate) see B*W rows; row r = b*W + j is row j of sequence b. The kernels that touch
// per-sequence state (PLE conv state, GDN recurrent/conv state and verify records, QSA KV cache and
// indexer state) take a BatchSeq array plus a per-slot view table (PLE: conv-state pointers,
// GdnSlotView in gdn.h, QsaSlotView in qsa.h), built once per slot set by model::BatchStateViews.
// For every active sequence they compute exactly what the single-sequence kernel computes when
// called with T = W on that sequence's own state (bit for bit; tests/test_batching.cu).
//
// CUDA graphs: the descriptor array and the view tables live in device memory at stable addresses;
// a captured graph bakes in those pointers and the host scalars B and W, and replays read the
// current contents. Like the single-sequence kernels with GdnStepControl and `positions`, batched
// kernels read the descriptor ahead of pdl_wait() to prefetch state, so it must be written before
// the step's kernel chain starts: a host memcpy into the graph's input buffer before the launch,
// or a kernel launched without programmatic dependent launch.
#include <cstdint>

namespace qwengine::kernels {

// Rows per sequence in one batched step (the verify graph width bound; W = 1 is plain decode).
inline constexpr std::int32_t kMaxBatchWidth = 8;

struct alignas(16) BatchSeq {
    // Index into the per-slot view tables. Ignored when valid == 0.
    std::int32_t slot;
    // Absolute position of row 0, i.e. the sequence's committed length; row j sits at
    // position + j. The caller must have mapped positions [0, position + W) of the slot's state
    // (ModelState::ensure_capacity) before the step runs.
    std::int32_t position;
    // Added to the text position for RoPE (the mRoPE delta after images; 0 for plain text).
    std::int32_t rope_delta;
    // 0: padding entry. No kernel reads or writes any slot state for it; its rows' attention and
    // GDN core outputs are zero, other per-row outputs are unspecified.
    // >= 1: active entry. All W rows are processed; rows [valid, W) are padding the caller never
    // commits (they behave like rejected drafts).
    std::int32_t valid;
};
static_assert(sizeof(BatchSeq) == 16);

}  // namespace qwengine::kernels
