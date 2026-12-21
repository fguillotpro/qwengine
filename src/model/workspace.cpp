#include "model/workspace.h"

#include "core/device.h"
#include "core/model_dims.h"
#include "kernels/dflash/dflash.h"
#include "kernels/dflash/dmtp.h"
#include "kernels/gdn/gdn.h"
#include "kernels/gr/gr.h"
#include "kernels/head/head.h"
#include "kernels/ple/ple.h"
#include "kernels/qsa/qsa.h"

#include <algorithm>
#include <stdexcept>

namespace qwengine::model {
namespace {

constexpr std::size_t kAlign = 256;
constexpr std::size_t align_up(std::size_t v) { return (v + kAlign - 1) / kAlign * kAlign; }

// Bump carver: with base == nullptr it only measures.
struct Carver {
  unsigned char* base = nullptr;
  std::size_t off = 0;
  template <class T>
  T* take(std::size_t count) {
    const std::size_t at = off;
    off = align_up(off + count * sizeof(T));
    return base ? reinterpret_cast<T*>(base + at) : nullptr;
  }
  void* bytes(std::size_t n) { return take<unsigned char>(n); }
};

using kernels::LinearEpilogue;

struct LinearShape {
  int32_t n, k;
  LinearEpilogue ep;
  int32_t rows;  // tokens the projection runs over
};

std::size_t linear_ws_bytes(const WorkspaceOptions& o) {
  const int32_t T = o.max_tokens;
  const LinearShape fp8[] = {
      {12288, 2048, LinearEpilogue::StoreBf16, T},  {9216, 2048, LinearEpilogue::StoreBf16, T},
      {2048, 4096, LinearEpilogue::GrWrite, T},      {1024, 2048, LinearEpilogue::SwiGlu, T},
      {2048, 512, LinearEpilogue::SharedScale, T},   {256, 8192, LinearEpilogue::SiluQuarter, T},
      {8192, 256, LinearEpilogue::GrMix, T},         {8192, 2048, LinearEpilogue::StoreBf16, T},
      {2048, 2048, LinearEpilogue::StoreBf16, 4 * T}, {248320, 2048, LinearEpilogue::StoreF32, o.logit_rows},
  };
  const LinearShape bf16_always[] = {
      {dims::kRouterStride, 2048, LinearEpilogue::StoreF32, T},
      {64, 2048, LinearEpilogue::StoreF32, T},
      {640, 2048, LinearEpilogue::StoreBf16, T},
  };
  std::size_t best = 0;
  for (const auto& s : fp8) {
    best = std::max(best, kernels::linear_fp8_workspace_bytes(s.n, s.k, s.rows));
    if (o.dense_bf16) best = std::max(best, kernels::linear_bf16_workspace_bytes(s.n, s.k, s.ep, s.rows));
  }
  for (const auto& s : bf16_always)
    best = std::max(best, kernels::linear_bf16_workspace_bytes(s.n, s.k, s.ep, s.rows));
  if (o.has_dflash) {
    const int32_t df_ctx = std::min(T, kernels::kDflashRingCapacity);
    const LinearShape df_fp8[] = {
        {2048, 10240, LinearEpilogue::StoreBf16, df_ctx},
        {512, 2048, LinearEpilogue::StoreBf16, df_ctx},
        {2560, 2048, LinearEpilogue::StoreBf16, kernels::kDflashBlockSize},
        {12288, 2048, LinearEpilogue::SwiGlu, kernels::kDflashBlockSize},
        {2048, 6144, LinearEpilogue::StoreBf16, kernels::kDflashBlockSize},
    };
    for (const auto& s : df_fp8) {
      best = std::max(best, kernels::linear_fp8_workspace_bytes(s.n, s.k, s.rows));
      if (o.dense_bf16) best = std::max(best, kernels::linear_bf16_workspace_bytes(s.n, s.k, s.ep, s.rows));
    }
    best = std::max(best, kernels::linear_bf16_workspace_bytes(
                              256, 2048, LinearEpilogue::StoreF32, kernels::kDflashDraftSlots));
  }
  if (o.has_dmtp) {
    const LinearShape dm_fp8[] = {
        {2048, 10240, LinearEpilogue::StoreBf16, T},
        {1024, 2048, LinearEpilogue::StoreBf16, T},
        {512, 2048, LinearEpilogue::StoreBf16, kernels::kDmtpBlock},
        {9216, 2048, LinearEpilogue::StoreBf16, kernels::kDmtpBlock},
        {2048, 4096, LinearEpilogue::StoreBf16, kernels::kDmtpBlock},
        {1024, 2048, LinearEpilogue::SwiGlu, kernels::kDmtpBlock},
        {2048, 512, LinearEpilogue::StoreBf16, kernels::kDmtpBlock},
    };
    for (const auto& s : dm_fp8) best = std::max(best, kernels::linear_fp8_workspace_bytes(s.n, s.k, s.rows));
    best = std::max(best, kernels::linear_bf16_workspace_bytes(256, 2048, LinearEpilogue::StoreF32,
                                                               kernels::kDmtpScored));
    best = std::max(best, kernels::linear_bf16_workspace_bytes(256, 2048, LinearEpilogue::StoreBf16, 1));
    best = std::max(best, kernels::linear_bf16_workspace_bytes(2048, 256, LinearEpilogue::StoreBf16, 1));
  }
  if (o.has_loop) {
    const int32_t r = std::max<int32_t>(16, o.loop_rank);
    const LinearShape loop_bf16[] = {
        {r, 2 * dims::kStreamHidden, LinearEpilogue::StoreBf16, T},
        {dims::kStreamHidden, r, LinearEpilogue::StoreBf16, T},
        {r, dims::kStreamHidden, LinearEpilogue::StoreBf16, T},
    };
    for (const auto& s : loop_bf16) {
      best = std::max(best, kernels::linear_bf16_workspace_bytes(s.n, s.k, s.ep, s.rows));
    }
  }
  // Reserve 2 x 2 MiB disjoint tail slices for aux_stream / bg_stream (slice_linear_ws)
  // so main-stream linear_bf16 retains its full >= 32 MiB cuBLASLt workspace for 17 <= T <= 64.
  return best ? (align_up(best) + (std::size_t(4) << 20)) : 0;
}

Workspace carve(const WorkspaceOptions& o, unsigned char* base, std::size_t* total) {
  if (o.max_tokens < dims::kMaxStepTokens) throw std::invalid_argument("workspace max_tokens < 16");
  if (o.logit_rows < dims::kMaxStepTokens) throw std::invalid_argument("workspace logit_rows < 16");
  const std::size_t T = std::size_t(o.max_tokens);
  Carver c{base};
  Workspace w;
  w.options = o;
  w.tokens = c.take<int32_t>(T + 1);
  w.positions = c.take<int32_t>(T);
  w.mrope_pos = c.take<int32_t>(3 * (T + 4));
  w.vision_chunk_pos = c.take<int32_t>(T);
  w.seq = c.take<uint32_t>(4);

  w.X = c.take<float>(T * dims::kStreamHidden);
  w.Xn = c.take<__nv_bfloat16>(T * dims::kStreamHidden);
  w.inj = c.take<float>(T * dims::kStreams);
  w.r = c.take<__nv_bfloat16>(T * dims::kGrLowRankPadded);
  w.mix = c.take<__nv_bfloat16>(T * dims::kHidden);
  w.emb = c.take<__nv_bfloat16>(T * dims::kHidden);

  // Mutually exclusive phase scratch (PLE, GDN, QSA, MoE prefill, Loop) share one region.
  // c_record stays outside because ple_fold reads it on bg_stream at the end of a Verify step.
  const std::size_t phase_base = c.off;
  // Phase 1: PLE
  w.E = c.take<__nv_bfloat16>(T * dims::kHidden);
  w.K = c.take<__nv_bfloat16>(T * dims::kStreamHidden);
  w.V = c.take<__nv_bfloat16>(T * dims::kHidden);
  w.ple_ws_bytes = kernels::ple_mix_workspace_bytes(o.max_tokens);
  w.ple_ws = w.ple_ws_bytes ? c.bytes(w.ple_ws_bytes) : nullptr;
  const std::size_t ple_end = c.off;

  // Phase 2: GDN
  c.off = phase_base;
  w.qkvz = c.take<__nv_bfloat16>(T * dims::kGdnQkvzRows);
  w.ab = c.take<float>(T * 2 * dims::kGdnValueHeads);
  w.conv_out = c.take<__nv_bfloat16>(T * dims::kGdnConvChannels);
  w.g = c.take<float>(T * dims::kGdnValueHeads);
  w.beta = c.take<float>(T * dims::kGdnValueHeads);
  w.core = c.take<__nv_bfloat16>(T * dims::kGdnValueDim);
  w.normed = c.take<__nv_bfloat16>(T * dims::kGdnValueDim);
  w.gdn_ws_bytes = kernels::gdn_prefill_workspace_bytes(o.max_tokens);
  w.gdn_ws = w.gdn_ws_bytes ? c.bytes(w.gdn_ws_bytes) : nullptr;
  const std::size_t gdn_end = c.off;

  // Phase 3: QSA (indexer_score_topk finishes before qsa_attention starts, so score_ws and attn_ws overlay too)
  c.off = phase_base;
  w.qkv = c.take<__nv_bfloat16>(T * dims::kQsaQkvRows);
  w.q = c.take<__nv_bfloat16>(T * dims::kQsaAttnOut);
  w.k = c.take<__nv_bfloat16>(T * dims::kQsaKvHeads * dims::kQsaHeadDim);
  w.idx = c.take<__nv_bfloat16>(T * dims::kIndexerRows);
  w.q_idx = c.take<__nv_bfloat16>(T * dims::kIndexerHeads * dims::kIndexerHeadDim);
  w.selected = c.take<int32_t>(T * dims::kIndexerTopBlocks);
  w.counts = c.take<int32_t>(T);
  w.attn = c.take<__nv_bfloat16>(T * dims::kQsaAttnOut);
  const std::size_t qsa_ws_base = c.off;
  w.score_ws_bytes = kernels::indexer_score_workspace_bytes(o.max_tokens, o.max_blocks);
  w.score_ws = w.score_ws_bytes ? c.bytes(w.score_ws_bytes) : nullptr;
  const std::size_t qsa_score_end = c.off;
  c.off = qsa_ws_base;
  w.attn_ws_bytes = kernels::qsa_attention_workspace_bytes(o.max_tokens);
  // Batched steps run B <= kMaxBatchSeqs sequences x W rows with B * W <= batch_rows.
  for (int32_t W = 1; o.batch_rows > 0 && W <= std::min<int32_t>(o.batch_rows, kernels::kMaxBatchWidth);
       ++W) {
    const int32_t B = std::min<int32_t>(WorkspaceOptions::kMaxBatchSeqs, o.batch_rows / W);
    if (B < 1) break;
    w.attn_ws_bytes = std::max(w.attn_ws_bytes, kernels::qsa_attention_batched_workspace_bytes(B, W));
  }
  w.attn_ws = w.attn_ws_bytes ? c.bytes(w.attn_ws_bytes) : nullptr;
  const std::size_t qsa_end = std::max(qsa_score_end, c.off);

  // Phase 4: MoE prefill
  c.off = phase_base;
  {
    void* p = c.bytes(kernels::moe_prefill_workspace_bytes(o.max_tokens));
    if (base) w.moe_prefill = kernels::make_moe_prefill_workspace(p, o.max_tokens);
  }
  const std::size_t moe_end = c.off;

  // Phase 5: Loop (if enabled)
  if (o.has_loop) {
    c.off = phase_base;
    w.loop_cat = c.take<__nv_bfloat16>(T * 2 * dims::kStreamHidden);
    w.loop_mid = c.take<__nv_bfloat16>(T * std::size_t(std::max<int32_t>(16, o.loop_rank)));
    w.loop_delta = c.take<__nv_bfloat16>(T * dims::kStreamHidden);
  }
  c.off = std::max({c.off, ple_end, gdn_end, qsa_end, moe_end});

  w.router = c.take<float>(T * dims::kRouterStride);
  w.shared_h = c.take<__nv_bfloat16>(T * dims::kSharedInter);
  w.y_shared = c.take<float>(T * dims::kHidden);
  {
    void* p = c.bytes(kernels::moe_decode_workspace_bytes());
    if (base) w.moe_decode = kernels::make_moe_decode_workspace(p);
  }
  if (o.batch_rows > dims::kMaxStepTokens) {
    void* p = c.bytes(kernels::moe_grouped_workspace_bytes());
    if (base) w.moe_grouped = kernels::make_moe_grouped_workspace(p);
    w.gr_down_ws = c.bytes(kernels::gr_down_ksplit_workspace_bytes(
        std::min<int32_t>(o.batch_rows, kernels::kGrDownKSplitMaxTokens)));
  }

  w.c_record = c.take<__nv_bfloat16>(T * dims::kStreamHidden);

  w.X_mtp = c.take<float>(T * dims::kStreamHidden);
  w.hid_n = c.take<__nv_bfloat16>(T * dims::kStreamHidden);
  w.h = c.take<__nv_bfloat16>(T * dims::kStreamHidden);
  w.e = c.take<__nv_bfloat16>(T * dims::kHidden);
  w.emb_n = c.take<__nv_bfloat16>(T * dims::kHidden);

  w.logits = c.take<float>(std::size_t(o.logit_rows) * dims::kVocab);

  if (o.has_dflash || o.has_dmtp) {
    const int32_t df_ctx = o.has_dmtp ? o.max_tokens : std::min(o.max_tokens, kernels::kDflashRingCapacity);
    w.dflash_max_ctx_rows = df_ctx;
    w.dflash_feat =
        c.take<__nv_bfloat16>(std::size_t(df_ctx) * kernels::kDflashNumTaps * kernels::kDflashHidden);
    w.dflash_ctx = c.take<__nv_bfloat16>(std::size_t(df_ctx) * kernels::kDflashHidden);
    // dflash_context_proj writes every drafter layer's K/V rows of one step at once: the layers x
    // the rows of a decode/verify step (a batched verify step has up to batch_rows).
    const std::size_t proj_rows =
        std::size_t(std::max<int32_t>(dims::kMaxGraphWidth, o.batch_rows));
    const std::size_t df_ctx_kv_rows =
        std::max<std::size_t>(std::size_t(df_ctx), std::size_t(kernels::kDflashLayers) * proj_rows);
    w.dflash_ctx_kv_rows = static_cast<int32_t>(df_ctx_kv_rows);
    w.dflash_ctx_kv = c.take<__nv_bfloat16>(df_ctx_kv_rows * 2 * kernels::kDflashKvDim);
    constexpr std::size_t B = kernels::kDflashBlockSize;
    constexpr std::size_t S = kernels::kDflashDraftSlots;
    w.dflash_x = c.take<__nv_bfloat16>(B * kernels::kDflashHidden);
    w.dflash_n = c.take<__nv_bfloat16>(B * kernels::kDflashHidden);
    w.dflash_conv_proj = c.take<__nv_bfloat16>(B * 512);
    w.dflash_conv_in = c.take<__nv_bfloat16>(B * kernels::kDflashHidden);
    w.dflash_qkv =
        c.take<__nv_bfloat16>(B * (kernels::kDflashHidden + 2 * kernels::kDflashKvDim));
    w.dflash_q = c.take<__nv_bfloat16>(B * kernels::kDflashHidden);
    w.dflash_k = c.take<__nv_bfloat16>(B * kernels::kDflashKvDim);
    w.dflash_v = c.take<__nv_bfloat16>(B * kernels::kDflashKvDim);
    w.dflash_attn_out = c.take<__nv_bfloat16>(B * kernels::kDflashHidden);
    w.dflash_sub_out = c.take<__nv_bfloat16>(B * kernels::kDflashHidden);
    w.dflash_mlp_h = c.take<__nv_bfloat16>(B * 6144);
    w.dflash_attn_ws =
        static_cast<float*>(c.bytes(kernels::dflash_attn_workspace_bytes()));
    w.dflash_topk_ws =
        static_cast<unsigned long long*>(c.bytes(kernels::dflash_topk_workspace_bytes()));
    w.dflash_topk_vals = c.take<float>(S * kernels::kDflashSelectorTopK);
    w.dflash_topk_ids = c.take<int32_t>(S * kernels::kDflashSelectorTopK);
    w.dflash_g = c.take<float>(S * kernels::kDflashSelectorRank);
    w.dflash_frontier = c.take<int32_t>(4);
    w.dflash_supp_ids = c.take<int32_t>(kernels::kDflashMaxSupplement);
    w.dflash_supp_count = c.take<int32_t>(4);
    w.dflash_supp_logits = c.take<float>(S * kernels::kDflashMaxSupplement);
  }
  if (o.has_dmtp) {
    constexpr std::size_t B = kernels::kDmtpBlock;
    w.dmtp_ctx_n = c.take<__nv_bfloat16>(T * kernels::kDmtpHidden);
    w.dmtp_ctx_kv = c.take<__nv_bfloat16>(T * 2 * kernels::kDmtpKvDim);
    w.dmtp_S = c.take<float>(B * dims::kStreamHidden);
    w.dmtp_m = c.take<__nv_bfloat16>(B * kernels::kDmtpHidden);
    w.dmtp_qkvg = c.take<__nv_bfloat16>(B * kernels::kDmtpQkvgRows);
    w.dmtp_q = c.take<__nv_bfloat16>(B * kernels::kDmtpQDim);
    w.dmtp_k = c.take<__nv_bfloat16>(B * kernels::kDmtpKvDim);
    w.dmtp_v = c.take<__nv_bfloat16>(B * kernels::kDmtpKvDim);
    w.dmtp_attn = c.take<__nv_bfloat16>(B * kernels::kDmtpQDim);
    w.dmtp_mlp_h = c.take<__nv_bfloat16>(B * kernels::kDmtpInter);
    w.dmtp_out = c.take<__nv_bfloat16>(B * kernels::kDmtpHidden);
    w.dmtp_attn_ws = static_cast<float*>(c.bytes(kernels::dmtp_attn_workspace_bytes()));
    w.dmtp_topk_vals = c.take<float>(std::size_t(kernels::kDmtpScored + 1) * 16);
    w.dmtp_topk_ids = c.take<int32_t>(std::size_t(kernels::kDmtpScored + 1) * 16);
    w.dmtp_g = c.take<float>(std::size_t(kernels::kDmtpScored) * 256);
    w.dmtp_t1 = c.take<int32_t>(4);
    w.dmtp_frontier = c.take<int32_t>(4);
    w.dmtp_cond_n = c.take<__nv_bfloat16>(kernels::kDmtpHidden);
    w.dmtp_cond_r = c.take<__nv_bfloat16>(256);
    w.dmtp_cond_delta = c.take<__nv_bfloat16>(kernels::kDmtpHidden);
  }

  if (o.has_loop) {
    w.loop_anchor = c.take<float>(T * dims::kStreamHidden);
    w.loop_s_prev = c.take<float>(T * dims::kStreamHidden);
    w.loop_s_ref = c.take<float>(T * dims::kStreamHidden);
  }

  w.linear_ws_bytes = linear_ws_bytes(o);
  w.linear_ws = w.linear_ws_bytes ? c.bytes(w.linear_ws_bytes) : nullptr;
  w.sample_ws_bytes = kernels::sampling_workspace_bytes(dims::kVocab, dims::kMaxStepTokens);
  w.sample_ws = w.sample_ws_bytes ? c.bytes(w.sample_ws_bytes) : nullptr;
  w.accept_ws_bytes = kernels::speculative_accept_workspace_bytes(dims::kVocab, dims::kMaxStepTokens - 1);
  // Batched verify acceptance shares it (never in flight together with a single-sequence step).
  for (int32_t W = 1; o.batch_rows > 0 && W <= std::min<int32_t>(o.batch_rows, dims::kMaxStepTokens);
       ++W) {
    const int32_t B = std::min<int32_t>(WorkspaceOptions::kMaxBatchSeqs, o.batch_rows / W);
    if (B < 1) break;
    w.accept_ws_bytes = std::max(
        w.accept_ws_bytes, kernels::speculative_accept_batched_workspace_bytes(dims::kVocab, B, W));
  }
  w.accept_ws = w.accept_ws_bytes ? c.bytes(w.accept_ws_bytes) : nullptr;

  *total = c.off;
  return w;
}

}  // namespace

std::size_t WorkspaceBuffer::device_bytes(const WorkspaceOptions& options) {
  std::size_t total = 0;
  carve(options, nullptr, &total);
  return total;
}

Workspace WorkspaceBuffer::view(const WorkspaceOptions& options, void* memory, std::size_t bytes) {
  if (!memory || bytes < device_bytes(options)) throw std::invalid_argument("workspace loan too small");
  std::size_t total = 0;
  return carve(options, static_cast<unsigned char*>(memory), &total);
}

void WorkspaceBuffer::initialize(const Workspace& w, cudaStream_t stream) {
  CUDA_CHECK(cudaMemsetAsync(w.r, 0, std::size_t(w.options.max_tokens) *
                            dims::kGrLowRankPadded * sizeof(__nv_bfloat16), stream));
  // gr_down_ksplit's tile counters (the first 256 bytes) must start at zero.
  if (w.gr_down_ws != nullptr) CUDA_CHECK(cudaMemsetAsync(w.gr_down_ws, 0, 256, stream));
}

WorkspaceBuffer::WorkspaceBuffer(const WorkspaceOptions& options) {
  std::size_t total = 0;
  carve(options, nullptr, &total);
  buffer_ = DeviceBuffer(total);
  // Zero once: the padded GR low-rank columns (320..383) must stay zero forever.
  buffer_.fill(0);
  ws_ = carve(options, static_cast<unsigned char*>(buffer_.p), &total);
}

}  // namespace qwengine::model
