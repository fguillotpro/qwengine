// Modified for qwengine from cinference:src/ops/launcher/causal_conv1d.cu @ 383e5db. See NOTICE.

#include "kernels/gdn/causal_conv1d.cuh"
#include "kernels/gdn/gdn.h"

#include "core/device.h"

#include <cstdint>
#include <stdexcept>
#include <string>

namespace qwengine::kernels {
namespace {

void require(bool condition, const char* op, const char* message) {
    if (!condition) { throw std::invalid_argument(std::string(op) + ": " + message); }
}

bool aligned(const void* pointer, std::uintptr_t alignment) {
    return pointer != nullptr && (reinterpret_cast<std::uintptr_t>(pointer) & (alignment - 1)) == 0;
}

void require_common(const __nv_bfloat16* qkvz, const float* conv_w, const __nv_bfloat16* conv_out,
                    const char* op) {
    require(aligned(qkvz, 4) && aligned(conv_w, 16) && aligned(conv_out, 4), op,
            "invalid tensor pointer");
}

void require_pool(const GdnStatePool& pool, std::int32_t layer, const GdnStepControl* control,
                  const char* op) {
    require(aligned(pool.conv, 4) && pool.slots > 0, op, "invalid state pool");
    require(layer >= 0 && layer < gdn_dims::kLayers, op, "layer out of range");
    require(aligned(control, 16), op, "invalid control pointer");
}

constexpr int kThreads       = 256;
constexpr int kDecodeThreads = 64;

} // namespace

void gdn_conv_decode(const __nv_bfloat16* qkvz, const float* conv_w, const GdnStatePool& pool,
                     std::int32_t layer, const GdnStepControl* control, __nv_bfloat16* conv_out,
                     cudaStream_t stream, std::int32_t batch, const GdnRecords* records) {
    constexpr const char* kOp = "gdn_conv_decode";
    require_common(qkvz, conv_w, conv_out, kOp);
    require_pool(pool, layer, control, kOp);
    require(batch >= 1, kOp, "batch must be positive");
    const __nv_bfloat16* rec_conv  = records ? records->conv : nullptr;
    const GdnPendingFold* rec_pend = records ? records->pending : nullptr;
    constexpr int kPairs = gdn_dims::kConvChannels / 2;
    const int threads    = (batch == 1) ? 32 : kDecodeThreads;
    CUDA_CHECK(pdl_launch(gdn::conv_decode_kernel,
                          dim3(static_cast<unsigned>(kPairs / threads), static_cast<unsigned>(batch)),
                          dim3(static_cast<unsigned>(threads)), 0, stream, qkvz, conv_w, pool.conv,
                          layer, control, rec_conv, rec_pend, conv_out));
}

void gdn_conv_record(const __nv_bfloat16* qkvz, const float* conv_w, const GdnStatePool& pool,
                     std::int32_t layer, const GdnStepControl* control, const GdnRecords& records,
                     std::int32_t tokens, __nv_bfloat16* conv_out, cudaStream_t stream,
                     std::int32_t batch) {
    constexpr const char* kOp = "gdn_conv_record";
    require_common(qkvz, conv_w, conv_out, kOp);
    require_pool(pool, layer, control, kOp);
    require(aligned(records.conv, 4), kOp, "invalid conv record");
    require(tokens >= 1 && tokens <= gdn_dims::kMaxRecordWidth, kOp, "tokens must be 1..16");
    require(batch >= 1 && batch <= records.slots, kOp, "batch out of range");
    constexpr int kPairs = gdn_dims::kConvChannels / 2;
    const int threads    = (batch == 1) ? 32 : kDecodeThreads;
    const dim3 grid(static_cast<unsigned>(kPairs / threads), static_cast<unsigned>(batch));
    const dim3 block(static_cast<unsigned>(threads));
    auto launch = [&](auto tag) {
        constexpr int ExactT = decltype(tag)::value;
        CUDA_CHECK(pdl_launch(gdn::conv_record_kernel<ExactT>, grid, block, 0, stream, qkvz, conv_w,
                              pool.conv, layer, control, records.conv, records.pending, conv_out,
                              tokens));
    };
    switch (tokens) {
    case 1: launch(std::integral_constant<int, 1>{}); break;
    case 2: launch(std::integral_constant<int, 2>{}); break;
    case 3: launch(std::integral_constant<int, 3>{}); break;
    case 4: launch(std::integral_constant<int, 4>{}); break;
    case 5: launch(std::integral_constant<int, 5>{}); break;
    case 6: launch(std::integral_constant<int, 6>{}); break;
    case 7: launch(std::integral_constant<int, 7>{}); break;
    case 8: launch(std::integral_constant<int, 8>{}); break;
    default: launch(std::integral_constant<int, 0>{}); break;
    }
}

void gdn_conv_prefill(const __nv_bfloat16* qkvz, const float* conv_w,
                      const __nv_bfloat16* state_in, __nv_bfloat16* state_out,
                      __nv_bfloat16* conv_out, std::int32_t tokens, cudaStream_t stream) {
    constexpr const char* kOp = "gdn_conv_prefill";
    require_common(qkvz, conv_w, conv_out, kOp);
    require(aligned(state_in, 4) && aligned(state_out, 4), kOp, "invalid state pointer");
    require(tokens >= 1, kOp, "tokens must be positive");
    if (tokens >= 16 && aligned(qkvz, 8) && aligned(state_in, 8) && aligned(conv_out, 8) &&
        (gdn_dims::kConvChannels % 4) == 0 && (gdn_dims::kQkvzLd % 4) == 0) {
        constexpr int kTokTile = 32;
        constexpr unsigned gx  = static_cast<unsigned>((gdn_dims::kConvChannels / 4 + kThreads - 1) / kThreads);
        const unsigned gy      = static_cast<unsigned>((tokens + kTokTile - 1) / kTokTile);
        gdn::conv_prefill_vec4_kernel<kTokTile><<<dim3(gx, gy), kThreads, 0, stream>>>(
            qkvz, conv_w, state_in, conv_out, tokens);
    } else {
        constexpr std::int64_t pair_blocks = (gdn_dims::kConvChannels / 2 + kThreads - 1) / kThreads;
        const std::int64_t blocks          = pair_blocks * tokens;
        require(blocks <= 0x7fffffff, kOp, "grid too large");
        gdn::conv_prefill_kernel<<<static_cast<unsigned>(blocks), kThreads, 0, stream>>>(
            qkvz, conv_w, state_in, conv_out, tokens);
    }
    CUDA_CHECK(cudaGetLastError());
    gdn::conv_prefill_state_kernel<<<gdn_dims::kConvChannels / kThreads, kThreads, 0, stream>>>(
        qkvz, state_in, state_out, tokens);
    CUDA_CHECK(cudaGetLastError());
}


// ============================================================================================
// Batched (multi-sequence) entry points. conv_decode_kernel / conv_record_kernel with each
// sequence's history, records and control taken from its slot view; the kernels above and their
// launch configurations are unchanged.
// ============================================================================================
namespace {

void require_batched(const GdnSlotView* views, std::int32_t layer, const BatchSeq* seqs,
                     std::int32_t B, std::int32_t W, const char* op) {
    require(aligned(views, 16) && aligned(seqs, 16), op, "invalid views or seqs pointer");
    require(layer >= 0 && layer < gdn_dims::kLayers, op, "layer out of range");
    require(B >= 1 && B <= 65535, op, "B must be 1..65535");
    require(W >= 1 && W <= kMaxBatchWidth, op, "W must be 1..kMaxBatchWidth");
}

__global__ void conv_decode_batched_kernel(const __nv_bfloat16* __restrict__ x,
                                           const float* __restrict__ weight,
                                           const GdnSlotView* __restrict__ views,
                                           std::int32_t layer, const BatchSeq* __restrict__ seqs,
                                           __nv_bfloat16* __restrict__ out) {
    using namespace gdn;
    pdl_trigger();
    const std::int64_t p  = blockIdx.x * static_cast<std::int64_t>(blockDim.x) + threadIdx.x;
    const std::int64_t c2 = 2 * p;
    if (c2 >= kConvC) { return; }
    const int b = static_cast<int>(blockIdx.y);
    if (pdl_load_settled(&seqs[b].valid) <= 0) { return; }
    const GdnSlotView view = views[pdl_load_settled(&seqs[b].slot)];
    const std::int32_t sl  = pdl_load_settled(&view.control->source_slot);
    const float4 w0        = conv_weight(weight, c2);
    const float4 w1        = conv_weight(weight, c2 + 1);
    __nv_bfloat16* history = view.conv + conv_history_offset(sl, layer);
    GdnPendingFold pf{0, 0};
    if (view.pending != nullptr && view.rec_conv != nullptr) {
        pf = {pdl_load_settled(&view.pending[sl].commit), pdl_load_settled(&view.pending[sl].bank)};
    }
    __nv_bfloat162 s0, s1, s2;
    load_conv_history2(s0, s1, s2, history, view.rec_conv, sl, layer, c2, pf);
    pdl_wait();
    const __nv_bfloat162 x0 =
        load_vec<__nv_bfloat162>(pdl_coherent(x) + static_cast<std::int64_t>(b) * kXLd + c2);
    store_vec(out + static_cast<std::int64_t>(b) * kConvC + c2,
              conv4_silu_pair(w0, w1, s0, s1, s2, x0));
    store_vec(history + c2, s1);
    store_vec(history + kConvC + c2, s2);
    store_vec(history + 2 * kConvC + c2, x0);
}

template <int ExactT>
__global__ void conv_record_batched_kernel(const __nv_bfloat16* __restrict__ x,
                                           const float* __restrict__ weight,
                                           const GdnSlotView* __restrict__ views,
                                           std::int32_t layer, const BatchSeq* __restrict__ seqs,
                                           __nv_bfloat16* __restrict__ out) {
    using namespace gdn;
    pdl_trigger();
    const std::int64_t p  = blockIdx.x * static_cast<std::int64_t>(blockDim.x) + threadIdx.x;
    const std::int64_t c2 = 2 * p;
    if (c2 >= kConvC) { return; }
    const int b = static_cast<int>(blockIdx.y);
    if (pdl_load_settled(&seqs[b].valid) <= 0) { return; }
    const GdnSlotView view = views[pdl_load_settled(&seqs[b].slot)];
    const std::int32_t sl  = pdl_load_settled(&view.control->source_slot);
    const float4 w0        = conv_weight(weight, c2);
    const float4 w1        = conv_weight(weight, c2 + 1);
    __nv_bfloat16* history = view.conv + conv_history_offset(sl, layer);
    GdnPendingFold pf{0, 0};
    if (view.pending != nullptr) {
        pf = {pdl_load_settled(&view.pending[sl].commit), pdl_load_settled(&view.pending[sl].bank)};
    }
    __nv_bfloat162 s0, s1, s2;
    load_conv_history2(s0, s1, s2, history, view.rec_conv, sl, layer, c2, pf);
    std::int32_t write_bank = 0;
    if (pf.commit > 0) {
        store_vec(history + c2, s0);
        store_vec(history + kConvC + c2, s1);
        store_vec(history + 2 * kConvC + c2, s2);
        write_bank = pf.bank ^ 1;
    }
    pdl_wait();
    const __nv_bfloat16* xs = pdl_coherent(x) + static_cast<std::int64_t>(b * ExactT) * kXLd + c2;
    __nv_bfloat16* out_b    = out + static_cast<std::int64_t>(b * ExactT) * kConvC + c2;
    __nv_bfloat16* rec_base =
        view.rec_conv + conv_record_col(sl, layer, write_bank, 0) * kConvC + c2;
    __nv_bfloat162 xv[ExactT];
#pragma unroll
    for (int t = 0; t < ExactT; ++t) {
        xv[t] = load_vec<__nv_bfloat162>(xs + static_cast<std::int64_t>(t) * kXLd);
    }
#pragma unroll
    for (int t = 0; t < ExactT; ++t) {
        const __nv_bfloat162 x3 = xv[t];
        store_vec(out_b + static_cast<std::int64_t>(t) * kConvC,
                  conv4_silu_pair(w0, w1, s0, s1, s2, x3));
        store_vec(rec_base + static_cast<std::int64_t>(t) * kConvC, x3);
        s0 = s1;
        s1 = s2;
        s2 = x3;
    }
}

} // namespace

void gdn_conv_decode_batched(const __nv_bfloat16* qkvz, const float* conv_w,
                             const GdnSlotView* views, std::int32_t layer, const BatchSeq* seqs,
                             std::int32_t B, __nv_bfloat16* conv_out, cudaStream_t stream) {
    constexpr const char* kOp = "gdn_conv_decode_batched";
    require_common(qkvz, conv_w, conv_out, kOp);
    require_batched(views, layer, seqs, B, 1, kOp);
    constexpr int kPairs = gdn_dims::kConvChannels / 2;
    const int threads    = (B == 1) ? 32 : kDecodeThreads;
    CUDA_CHECK(pdl_launch(conv_decode_batched_kernel,
                          dim3(static_cast<unsigned>(kPairs / threads), static_cast<unsigned>(B)),
                          dim3(static_cast<unsigned>(threads)), 0, stream, qkvz, conv_w, views,
                          layer, seqs, conv_out));
}

void gdn_conv_record_batched(const __nv_bfloat16* qkvz, const float* conv_w,
                             const GdnSlotView* views, std::int32_t layer, const BatchSeq* seqs,
                             std::int32_t B, std::int32_t W, __nv_bfloat16* conv_out,
                             cudaStream_t stream) {
    constexpr const char* kOp = "gdn_conv_record_batched";
    require_common(qkvz, conv_w, conv_out, kOp);
    require_batched(views, layer, seqs, B, W, kOp);
    static_assert(kMaxBatchWidth == 8, "one conv_record_batched_kernel instance per width");
    constexpr int kPairs = gdn_dims::kConvChannels / 2;
    const int threads    = (B == 1) ? 32 : kDecodeThreads;
    const dim3 grid(static_cast<unsigned>(kPairs / threads), static_cast<unsigned>(B));
    const dim3 block(static_cast<unsigned>(threads));
    auto launch = [&](auto tag) {
        constexpr int ExactT = decltype(tag)::value;
        CUDA_CHECK(pdl_launch(conv_record_batched_kernel<ExactT>, grid, block, 0, stream, qkvz,
                              conv_w, views, layer, seqs, conv_out));
    };
    switch (W) {
    case 1: launch(std::integral_constant<int, 1>{}); break;
    case 2: launch(std::integral_constant<int, 2>{}); break;
    case 3: launch(std::integral_constant<int, 3>{}); break;
    case 4: launch(std::integral_constant<int, 4>{}); break;
    case 5: launch(std::integral_constant<int, 5>{}); break;
    case 6: launch(std::integral_constant<int, 6>{}); break;
    case 7: launch(std::integral_constant<int, 7>{}); break;
    default: launch(std::integral_constant<int, 8>{}); break;
    }
}

} // namespace qwengine::kernels
