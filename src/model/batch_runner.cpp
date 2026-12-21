#include "model/batch_runner.h"

#include "core/device.h"
#include "core/model_dims.h"
#include "kernels/dflash/dflash.h"
#include "kernels/gdn/gdn.h"
#include "kernels/head/head.h"
#include "kernels/ple/ple.h"
#include "kernels/qsa/qsa.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace qwengine::model {
namespace k = qwengine::kernels;

namespace {

constexpr std::size_t kAlign = 256;
constexpr std::size_t align_up(std::size_t v) { return (v + kAlign - 1) / kAlign * kAlign; }
constexpr std::size_t align_up16(std::size_t v) { return (v + 15) / 16 * 16; }

constexpr std::size_t kInOff      = 0;
constexpr std::size_t kOutOff     = align_up(sizeof(BatchStepInDev));
constexpr std::size_t kScratchOff = kOutOff + align_up(sizeof(BatchStepOutDev));
constexpr std::size_t kDevBytes   = kScratchOff + align_up(sizeof(BatchStepScratch));
constexpr std::size_t kFlagOff    = kOutOff + align_up(sizeof(BatchStepOutDev));
constexpr std::size_t kHostBytes  = kFlagOff + 64;

// Verify step buffers.
constexpr int32_t kSuppStride      = 4 + k::kDflashMaxSupplement;  // {count, pad x3, ids}
constexpr std::size_t kVInOff      = 0;
constexpr std::size_t kVOutOff     = align_up(sizeof(BatchVerifyInDev));
constexpr std::size_t kVScratchOff = kVOutOff + align_up(sizeof(BatchVerifyOutDev));
constexpr std::size_t kVCfgOff     = kVScratchOff + align_up(sizeof(BatchVerifyScratch));
constexpr std::size_t kVDistOff    = kVCfgOff + align_up(sizeof(k::SamplingConfig) * kBatchMaxRows);
constexpr std::size_t kVSuppOff =
    kVDistOff + align_up(sizeof(k::DraftDistribution) * kBatchMaxRows * k::kDflashDraftSlots);
constexpr std::size_t kVDevBytes =
    kVSuppOff + align_up(sizeof(int32_t) * kSuppStride * kBatchMaxRows);
constexpr std::size_t kVFlagOff  = kVOutOff + align_up(sizeof(BatchVerifyOutDev));
constexpr std::size_t kVHSuppOff = kVFlagOff + 256;
constexpr std::size_t kVHostBytes =
    kVHSuppOff + align_up(sizeof(int32_t) * kSuppStride * kBatchMaxRows);

BatchStateViews all_slot_views(ModelRuntime& rt) {
  std::vector<const ModelState*> states;
  states.reserve(static_cast<std::size_t>(rt.slot_count()));
  for (int32_t i = 0; i < rt.slot_count(); ++i) states.push_back(&rt.slot_state(i));
  return BatchStateViews(states);
}

}  // namespace

bool BatchRunner::supported(const ModelRuntime& rt, std::string* why) {
  const auto no = [&](const char* reason) {
    if (why != nullptr) *why = reason;
    return false;
  };
  if (rt.slot_count() < 2) return no("needs --slots >= 2");
  if (rt.options().mtp) return no("the MTP head is not batched");
  if (rt.has_dmtp()) return no("the DMTP drafter is not batched");
  if (rt.has_loop()) return no("the recurrent-depth loop adapter is not batched");
  if (rt.options().dense_bf16) return no("BF16 dense validation mode is not batched");
  return true;
}

BatchRunner::BatchRunner(ModelRuntime& rt, StepRunner& steps, bool use_graphs)
    : rt_(rt), steps_(steps), views_(all_slot_views(rt)), use_graphs_(use_graphs) {
  std::string why;
  if (!supported(rt, &why)) throw std::invalid_argument("BatchRunner: " + why);
  dflash_ = rt.has_dflash();
  if (dflash_ && views_.dflash() == nullptr) {
    throw std::logic_error("BatchRunner: DFlash2 is loaded but the slots have no rings");
  }
  const Workspace& ws = rt.ws();
  // Decode steps: B <= 8 rows. Verify steps (with the drafter): B <= 8 entries x W <= 8 rows,
  // B * W <= kMaxVerifyRows.
  const int32_t max_rows = dflash_ ? kMaxVerifyRows : kBatchMaxRows;
  bool fits = ws.options.max_tokens >= max_rows && ws.options.logit_rows >= max_rows &&
              ws.ple_ws_bytes >= k::ple_mix_workspace_bytes(max_rows) &&
              (!dflash_ || (ws.dflash_max_ctx_rows >= max_rows &&
                            ws.dflash_ctx_kv_rows >= k::kDflashLayers * max_rows));
  for (int32_t W = 1; W <= (dflash_ ? kStepMaxTokens : 1); ++W) {
    const int32_t B = std::min(kBatchMaxRows, max_rows / W);
    fits = fits &&
           ws.score_ws_bytes >= k::indexer_score_batched_workspace_bytes(B, W, views_.max_blocks()) &&
           ws.attn_ws_bytes >= k::qsa_attention_batched_workspace_bytes(B, W);
  }
  if (!fits) {
    throw std::invalid_argument("BatchRunner: workspace too small for " + std::to_string(max_rows) +
                                " batched rows");
  }
  dev_ = DeviceBuffer(kDevBytes);
  dev_.fill(0);
  host_ = MappedHostBuffer(kHostBytes);
  std::memset(host_.data(), 0, kHostBytes);
  auto* d          = static_cast<unsigned char*>(dev_.p);
  auto* h          = static_cast<unsigned char*>(host_.data());
  auto* m          = static_cast<unsigned char*>(host_.device_ptr());
  in_dev_          = reinterpret_cast<BatchStepInDev*>(d + kInOff);
  out_dev_         = reinterpret_cast<BatchStepOutDev*>(d + kOutOff);
  scratch_         = reinterpret_cast<BatchStepScratch*>(d + kScratchOff);
  in_host_         = reinterpret_cast<BatchStepInDev*>(h + kInOff);
  out_host_        = reinterpret_cast<BatchStepOutDev*>(h + kOutOff);
  ple_ready_host_  = reinterpret_cast<volatile uint32_t*>(h + kFlagOff);
  in_mapped_       = reinterpret_cast<const BatchStepInDev*>(m + kInOff);
  out_mapped_      = reinterpret_cast<BatchStepOutDev*>(m + kOutOff);
  ple_ready_mapped_ = reinterpret_cast<const uint32_t*>(m + kFlagOff);

  if (dflash_) {
    if (ws.accept_ws_bytes < max_verify_accept_ws_bytes()) {
      throw std::invalid_argument("BatchRunner: acceptance workspace too small for B x W rows");
    }
    use_draft_head_ = rt.options().dflash_use_draft_head;
    const char* bd  = std::getenv("QWENGINE_BATCH_DRAFT");
    // The batched drafter needs the FP8 draft head (not --dense bf16).
    batch_draft_ok_ = use_draft_head_ && !rt.options().dense_bf16 &&
                      rt.weights().draft_head().codes != nullptr;
    batched_draft_  = batch_draft_ok_ && !(bd != nullptr && std::string_view(bd) == "0");
    if (use_draft_head_) {
      ddev_ = DeviceBuffer(dflash_batch_scratch_bytes());
      ddev_.fill(0);
      dflash_batch_scratch_carve(ddev_.p, dscratch_);
      const char* lv  = std::getenv("QWENGINE_DRAFT_LANES");
      const int lanes = std::clamp(lv != nullptr ? std::atoi(lv) : kDefaultDraftLanes, 0,
                                   int(DflashBatchDraft::kMaxLanes));
      if (lanes >= 2) {
        int lo = 0, hi = 0, prio = 0;
        CUDA_CHECK(cudaDeviceGetStreamPriorityRange(&lo, &hi));
        if (cudaStreamGetPriority(rt.stream(), &prio) != cudaSuccess) prio = lo;
        for (int l = 0; l < lanes; ++l) {
          CUDA_CHECK(cudaStreamCreateWithPriority(&lanes_.streams[std::size_t(l)],
                                                  cudaStreamNonBlocking, prio));
          dscratch_.lane[l] = lanes_.streams[std::size_t(l)];
        }
        for (auto& e : lanes_.events) CUDA_CHECK(cudaEventCreateWithFlags(&e, cudaEventDisableTiming));
        dscratch_.lane_fork = lanes_.events[0];
        for (int l = 0; l < lanes; ++l) dscratch_.lane_join[l] = lanes_.events[std::size_t(l) + 1];
        dscratch_.lanes = lanes;
      }
    }
    vdev_ = DeviceBuffer(kVDevBytes);
    vdev_.fill(0);
    vhost_ = MappedHostBuffer(kVHostBytes);
    std::memset(vhost_.data(), 0, kVHostBytes);
    auto* vd           = static_cast<unsigned char*>(vdev_.p);
    auto* vh           = static_cast<unsigned char*>(vhost_.data());
    auto* vm           = static_cast<unsigned char*>(vhost_.device_ptr());
    vin_dev_           = reinterpret_cast<BatchVerifyInDev*>(vd + kVInOff);
    vout_dev_          = reinterpret_cast<BatchVerifyOutDev*>(vd + kVOutOff);
    vscratch_          = reinterpret_cast<BatchVerifyScratch*>(vd + kVScratchOff);
    cfg_local_         = reinterpret_cast<k::SamplingConfig*>(vd + kVCfgOff);
    dists_local_       = reinterpret_cast<k::DraftDistribution*>(vd + kVDistOff);
    supp_dev_          = reinterpret_cast<int32_t*>(vd + kVSuppOff);
    vin_host_          = reinterpret_cast<BatchVerifyInDev*>(vh + kVInOff);
    vout_host_         = reinterpret_cast<BatchVerifyOutDev*>(vh + kVOutOff);
    vple_ready_host_   = reinterpret_cast<volatile uint32_t*>(vh + kVFlagOff);
    supp_host_         = reinterpret_cast<int32_t*>(vh + kVHSuppOff);
    vin_mapped_        = reinterpret_cast<const BatchVerifyInDev*>(vm + kVInOff);
    vout_mapped_       = reinterpret_cast<BatchVerifyOutDev*>(vm + kVOutOff);
    vple_ready_mapped_ = reinterpret_cast<const uint32_t*>(vm + kVFlagOff);
    supp_mapped_       = reinterpret_cast<const int32_t*>(vm + kVHSuppOff);
    supp_uploaded_.assign(kBatchMaxRows, {});
    supp_valid_.assign(kBatchMaxRows, true);  // vdev_ is zeroed: every entry holds count 0
  }
}

std::size_t BatchRunner::max_verify_accept_ws_bytes() {
  std::size_t bytes = 0;
  for (int32_t W = 1; W <= kStepMaxTokens; ++W) {
    const int32_t B = std::min(kBatchMaxRows, kMaxVerifyRows / W);
    bytes = std::max(bytes, k::speculative_accept_batched_workspace_bytes(dims::kVocab, B, W));
  }
  return bytes;
}

void BatchRunner::enqueue(int32_t B, cudaStream_t s, bool host_ple,
                          const std::function<void()>& ple_ready) {
  Forward& fwd  = rt_.forward();
  Workspace& ws = rt_.ws();
  step_copy(in_dev_, in_mapped_, sizeof(BatchStepInDev), s);
  BatchStepIo bio;
  bio.seqs          = in_dev_->seqs;
  bio.row_positions = in_dev_->positions;
  bio.ple_history   = &in_dev_->ple_history[0][0];
  bio.views         = &views_;
  bio.B             = B;
  bio.W             = 1;
  StepIo io;
  io.T         = B;
  io.tokens    = in_dev_->tokens;
  io.positions = in_dev_->positions;
  io.pass      = Pass::Decode;
  io.batch     = &bio;
  if (host_ple) {
    io.ple_ready_flag   = ple_ready_mapped_;
    io.ple_expected_seq = &in_dev_->ple_seq;
  }
  fwd.embed(io, s);
  // As in StepRunner: the DFlash2 context projection of the taps (fc + hidden norm + 5 kv_proj)
  // runs on the background stream behind the last layers once the last tap layer captured its tap.
  cudaStream_t df_bg = nullptr;
  bool df_proj       = false;
  fwd.all_layers(io, s, [&](int32_t l) {
    if (l == 0 && host_ple) ple_ready();
    if (dflash_ && !df_proj &&
        rt_.dflash_weights().tap_slot_for_layer(l) == k::kDflashNumTaps - 1) {
      df_bg   = fwd.fork_background(s);
      df_proj = true;
      fwd.dflash_context_proj(B, df_bg ? df_bg : s);
    }
  });
  if (dflash_ && !df_proj) fwd.dflash_context_proj(B, s);
  fwd.final_mixer(rt_.weights().mixer(), ws.X, B, ws.mix, s);
  fwd.lm_head(ws.mix, B, ws.logits, s);
  bool any_greedy = false;
  for (int32_t b = 0; b < B; ++b) any_greedy = any_greedy || in_host_->greedy[b] != 0;
  if (any_greedy) step_batch_greedy(ws.logits, dims::kVocab, B, in_dev_, out_dev_, scratch_, s);
  for (int32_t b = 0; b < B; ++b) {
    if (in_host_->greedy[b] != 0) continue;
    k::sample(ws.logits + std::size_t(b) * dims::kVocab, 1, dims::kVocab, in_host_->configs[b],
              &in_dev_->positions[b], k::kSamplePurposeDecode, &out_dev_->tokens[b], ws.sample_ws,
              ws.sample_ws_bytes, s);
  }
  // The decode kernels folded every slot's pending verify columns in place.
  for (int32_t p = 0; p < views_.num_loop_passes(); ++p) {
    k::gdn_pending_clear_batched(views_.gdn(p), in_dev_->seqs, B, s);
  }
  if (dflash_) {
    if (df_bg) fwd.join_background(s);
    fwd.dflash_context_kv_write_all_batched(bio, nullptr, 0, s);
  }
  fwd.join_background(s);
  step_copy(out_mapped_, out_dev_, sizeof(BatchStepOutDev), s);
}

BatchStepResult BatchRunner::step(std::span<const BatchRow> rows) {
  const auto B = static_cast<int32_t>(rows.size());
  if (B < 1 || B > kBatchMaxRows) throw std::invalid_argument("BatchRunner::step: 1..8 rows");
  for (int32_t b = 0; b < B; ++b) {
    const int32_t slot = rows[std::size_t(b)].slot;
    if (slot < 0 || slot >= rt_.slot_count()) {
      throw std::out_of_range("BatchRunner::step: slot out of range");
    }
    for (int32_t c = 0; c < b; ++c) {
      if (rows[std::size_t(c)].slot == slot) {
        throw std::invalid_argument("BatchRunner::step: duplicate slot");
      }
    }
  }
  cudaStream_t s = rt_.stream();
  std::memset(in_host_, 0, sizeof(BatchStepInDev));
  io::NgramHistory hist[kBatchMaxRows];
  for (int32_t b = 0; b < B; ++b) {
    const BatchRow& row = rows[std::size_t(b)];
    rt_.bind_slot(row.slot);
    const int32_t p0 = rt_.position();
    if (p0 + 1 > rt_.options().max_context) {
      throw std::length_error("batched step exceeds the context capacity");
    }
    rt_.state().ensure_capacity(std::min(rt_.state().capacity(), p0 + 1));
    in_host_->seqs[b]           = k::BatchSeq{row.slot, p0, rt_.rope_delta(), 1};
    in_host_->tokens[b]         = row.anchor;
    in_host_->positions[b]      = p0;
    hist[b]                     = rt_.ngram_history();
    in_host_->ple_history[b][0] = hist[b].prev1;
    in_host_->ple_history[b][1] = hist[b].prev2;
    in_host_->configs[b]        = steps_.sampling_config(row.slot);
    in_host_->greedy[b]         = steps_.raw_greedy(row.slot) ? 1 : 0;
  }
  in_host_->B             = B;
  const uint32_t ple_seq  = ++ple_seq_;
  in_host_->ple_seq       = ple_seq;
  const bool host_ple     = !rt_.ple_in_vram();

  // The host PLE gather of the B rows overlaps the launch of the embedding and layer 0; layer 1's
  // dequant waits for the ready flag, which is set right after layer 0 is enqueued.
  struct PleAsyncGuard {
    io::PleStore* store     = nullptr;
    volatile uint32_t* flag = nullptr;
    uint32_t seq            = 0;
    bool started            = false;
    void release() {
      if (started) store->gather_tokens_finish();
      started = false;
      std::atomic_thread_fence(std::memory_order_release);
      *flag = seq;
    }
    ~PleAsyncGuard() { release(); }
  } ple_guard{&rt_.ple_store(), ple_ready_host_, ple_seq, false};

  const auto t0 = std::chrono::steady_clock::now();
  if (host_ple) {
    rt_.ple_store().gather_rows_begin(in_host_->tokens, hist, B, rt_.ple_staging_host());
    ple_guard.started = true;
  } else {
    rt_.ple_store().note_lookups(static_cast<std::uint64_t>(B) * io::kNgramHeads);
  }
  enqueue(B, s, host_ple, [&] {
    (void)cudaStreamQuery(s);
    ple_guard.release();
  });
  ple_guard.release();
  CUDA_CHECK(cudaStreamSynchronize(s));
  const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();

  BatchStepResult r;
  r.count   = B;
  r.seconds = secs;
  for (int32_t b = 0; b < B; ++b) {
    const int32_t tok = out_host_->tokens[b];
    if (tok < 0 || tok >= dims::kVocab) throw std::runtime_error("batched step produced an invalid token");
    r.tokens[b] = tok;
  }
  for (int32_t b = 0; b < B; ++b) {
    const BatchRow& row = rows[std::size_t(b)];
    rt_.bind_slot(row.slot);
    rt_.commit(std::span<const int32_t>(&row.anchor, 1));
  }
  return r;
}

void BatchRunner::enqueue_verify(int32_t B, int32_t W, cudaStream_t s, bool host_ple,
                                 const std::function<void()>& ple_ready) {
  Forward& fwd   = rt_.forward();
  Workspace& ws  = rt_.ws();
  const int32_t rows = B * W;
  step_copy(vin_dev_, vin_mapped_, sizeof(BatchVerifyInDev), s);
  // Per-entry config copies at fixed addresses for the drafter (its config pointer is captured).
  step_batch_gather_configs(vin_dev_, B, cfg_local_, s);
  BatchStepIo bio;
  bio.seqs          = vin_dev_->seqs;
  bio.row_positions = vin_dev_->positions;
  bio.ple_history   = &vin_dev_->ple_history[0][0];
  bio.views         = &views_;
  bio.B             = B;
  bio.W             = W;
  StepIo io;
  io.T         = rows;
  io.tokens    = vin_dev_->tokens;
  io.positions = vin_dev_->positions;
  io.pass      = W == 1 ? Pass::Decode : Pass::Verify;
  io.batch     = &bio;
  if (host_ple) {
    io.ple_ready_flag   = vple_ready_mapped_;
    io.ple_expected_seq = &vin_dev_->ple_seq;
  }
  fwd.embed(io, s);
  // DFlash2 context projection of the B*W taps on the background stream behind the last layers.
  cudaStream_t df_bg = nullptr;
  bool df_proj       = false;
  fwd.all_layers(io, s, [&](int32_t l) {
    if (l == 0 && host_ple && ple_ready) ple_ready();
    if (!df_proj && rt_.dflash_weights().tap_slot_for_layer(l) == k::kDflashNumTaps - 1) {
      df_bg   = fwd.fork_background(s);
      df_proj = true;
      fwd.dflash_context_proj(rows, df_bg ? df_bg : s, /*batched=*/true);
    }
  });
  if (!df_proj) fwd.dflash_context_proj(rows, s, /*batched=*/true);
  fwd.final_mixer(rt_.weights().mixer(), ws.X, rows, ws.mix, s, /*batched=*/true);
  fwd.lm_head(ws.mix, rows, ws.logits, s, /*batched=*/true);

  // Acceptance: raw greedy entries by argmax, all others by 2.1's speculative acceptance.
  step_batch_greedy_verify(ws.logits, dims::kVocab, B, W, vin_dev_, vout_dev_, vscratch_, s);
  k::SpecAcceptBatchArgs a;
  a.drafts           = &vin_dev_->drafts[0][0];
  a.drafts_stride    = kStepMaxTokens;
  a.extent           = vin_dev_->k;
  a.in_length        = vin_dev_->length;
  a.configs          = vin_dev_->configs;
  a.dists            = vin_dev_->dists;
  a.draft_kind       = vin_dev_->draft_kind;
  a.skip             = vin_dev_->greedy;
  a.positions        = vin_dev_->positions;
  a.positions_stride = W;
  a.licensed         = vout_dev_->out[0].licensed;
  a.licensed_count   = &vout_dev_->out[0].licensed_count;
  a.accepted         = &vout_dev_->out[0].accepted;
  a.anchor           = &vout_dev_->out[0].anchor;
  a.length           = &vout_dev_->out[0].length;
  a.out_stride       = kStepOutStride;
  k::speculative_accept_batched(ws.logits, B, W, dims::kVocab, a, ws.accept_ws, ws.accept_ws_bytes,
                                s);
  const int32_t* n_commit = &vout_dev_->out[0].licensed_count;

  if (df_bg) fwd.join_background(s);
  // GDN deferred folds and PLE conv fold of the committed rows overlap the drafting on bg.
  const cudaStream_t bg     = fwd.fork_background(s);
  const cudaStream_t fold_s = bg ? bg : s;
  if (W == 1) {
    // The decode kernels folded every slot's pending verify columns in place (and PLE committed).
    for (int32_t p = 0; p < views_.num_loop_passes(); ++p) {
      k::gdn_pending_clear_batched(views_.gdn(p), vin_dev_->seqs, B, fold_s);
    }
  } else {
    for (int32_t p = 0; p < views_.num_loop_passes(); ++p) {
      k::gdn_pending_record_batched(views_.gdn(p), vin_dev_->seqs, B, n_commit, kStepOutStride,
                                    fold_s);
    }
    k::ple_fold_batched(views_.ple(), vin_dev_->seqs, ws.c_record, n_commit, kStepOutStride, B, W,
                        fold_s);
  }
  fwd.dflash_context_kv_write_all_batched(bio, n_commit, kStepOutStride, s);
  enqueue_drafting(bio, B, W, batched_draft_, s);
  step_batch_draft_confidence(dists_local_, k::kDflashDraftSlots, vout_dev_, B, s);
  step_batch_scatter_dists(dists_local_, k::kDflashDraftSlots, vin_dev_, B, s);
  fwd.join_background(s);
  step_copy(vout_mapped_, vout_dev_, sizeof(BatchVerifyOutDev), s);
}

BatchRunner::DraftLanes::~DraftLanes() {
  for (cudaEvent_t e : events) {
    if (e != nullptr) cudaEventDestroy(e);
  }
  for (cudaStream_t st : streams) {
    if (st != nullptr) cudaStreamDestroy(st);
  }
}

void BatchRunner::enqueue_drafting(const BatchStepIo& bio, int32_t B, int32_t W, bool batched,
                                   cudaStream_t s) {
  Forward& fwd = rt_.forward();
  if (batched) {
    DflashBatchDraft d = dscratch_;
    d.anchor           = &vout_dev_->out[0].anchor;
    d.anchor_stride    = kStepOutStride;
    d.pos0             = &vin_dev_->positions[0];
    d.pos0_stride      = W;
    d.add_count        = &vout_dev_->out[0].licensed_count;
    d.add_stride       = kStepOutStride;
    d.seq              = vin_dev_->draft_seq;
    d.cfg              = cfg_local_;
    d.drafts           = vout_dev_->out[0].mtp_drafts;
    d.drafts_stride    = kStepOutStride;
    d.dists            = dists_local_;
    d.supp_ids         = supp_dev_ + 4;
    d.supp_count       = supp_dev_;
    d.supp_stride      = kSuppStride;
    fwd.dflash_draft_block_batched(bio, d, s);
    return;
  }
  for (int32_t b = 0; b < B; ++b) {
    StepOutDev* o = &vout_dev_->out[b];
    fwd.dflash_draft_block_entry(bio, b, supp_dev_ + std::size_t(b) * kSuppStride + 4,
                                 supp_dev_ + std::size_t(b) * kSuppStride, &o->anchor,
                                 &vin_dev_->positions[b * W], &o->licensed_count,
                                 &vin_dev_->draft_seq[b], &cfg_local_[b], o->mtp_drafts,
                                 dists_local_ + std::size_t(b) * k::kDflashDraftSlots,
                                 use_draft_head_, s);
  }
}

DecodeGraphExecutable& BatchRunner::verify_graph(int32_t B, int32_t W, bool host_ple) {
  auto& g = graphs_[host_ple ? 1u : 0u][std::size_t(B)][std::size_t(W)];
  if (!g) {
    cudaStream_t s = rt_.stream();
    DecodeGraphDefinition def;
    // Nothing runs during capture: the host PLE flag is set after each launch instead.
    def.capture(s, [&] { enqueue_verify(B, W, s, host_ple, {}); });
    auto exec = std::make_unique<DecodeGraphExecutable>();
    exec->instantiate(def);
    exec->upload(s);
    CUDA_CHECK(cudaStreamSynchronize(s));
    g = std::move(exec);
  }
  return *g;
}

int64_t BatchRunner::warmup_verify_graphs(int32_t max_batch, std::span<const int> widths) {
  if (!dflash_ || !use_graphs_) return 0;
  const bool host_ple = !rt_.ple_in_vram();
  std::size_t free_before = 0, free_after = 0, total = 0;
  CUDA_CHECK(cudaStreamSynchronize(rt_.stream()));
  CUDA_CHECK(cudaMemGetInfo(&free_before, &total));
  for (int32_t B = 2; B <= std::min(max_batch, kBatchMaxRows); ++B) {
    const int32_t wmax = std::size_t(B) < widths.size() ? widths[std::size_t(B)] : 1;
    if (wmax <= 1) continue;  // W(B) = 1: the engine runs plain batched steps (step())
    for (int32_t W = 1; W <= std::min(wmax, kStepMaxTokens) && B * W <= kMaxVerifyRows; ++W) {
      verify_graph(B, W, host_ple);
    }
  }
  CUDA_CHECK(cudaMemGetInfo(&free_after, &total));
  return int64_t(free_before) - int64_t(free_after);
}

BatchVerifyResult BatchRunner::verify(std::span<const BatchVerifyEntry> entries, int32_t W) {
  if (!dflash_) throw std::logic_error("BatchRunner::verify: needs the DFlash2 drafter");
  const auto B = static_cast<int32_t>(entries.size());
  if (B < 1 || B > kBatchMaxRows || W < 1 || W > kStepMaxTokens || B * W > kMaxVerifyRows) {
    throw std::invalid_argument("BatchRunner::verify: B or W out of range");
  }
  for (int32_t b = 0; b < B; ++b) {
    const BatchVerifyEntry& e = entries[std::size_t(b)];
    if (e.slot < 0 || e.slot >= rt_.slot_count()) {
      throw std::out_of_range("BatchRunner::verify: slot out of range");
    }
    if (e.k < 0 || e.k > W - 1) throw std::invalid_argument("BatchRunner::verify: k > W - 1");
    for (int32_t c = 0; c < b; ++c) {
      if (entries[std::size_t(c)].slot == e.slot) {
        throw std::invalid_argument("BatchRunner::verify: duplicate slot");
      }
    }
  }
  cudaStream_t s = rt_.stream();
  std::memset(vin_host_, 0, sizeof(BatchVerifyInDev));
  io::NgramHistory hist[kBatchMaxRows];
  for (int32_t b = 0; b < B; ++b) {
    const BatchVerifyEntry& e = entries[std::size_t(b)];
    rt_.bind_slot(e.slot);
    const int32_t p0 = rt_.position();
    if (p0 + W + 1 > rt_.options().max_context) {
      throw std::length_error("batched verify exceeds the context capacity");
    }
    rt_.state().ensure_capacity(std::min(rt_.state().capacity(), p0 + W));
    vin_host_->seqs[b] = k::BatchSeq{e.slot, p0, rt_.rope_delta(), e.k + 1};
    for (int32_t j = 0; j < W; ++j) {
      vin_host_->tokens[b * W + j]    = j == 0 ? e.anchor : (j <= e.k ? e.drafts[j - 1] : e.anchor);
      vin_host_->positions[b * W + j] = p0 + j;
    }
    for (int32_t j = 0; j < e.k; ++j) vin_host_->drafts[b][j] = e.drafts[j];
    vin_host_->k[b]      = e.k;
    vin_host_->length[b] = p0;
    hist[b]              = rt_.ngram_history();
    vin_host_->ple_history[b][0] = hist[b].prev1;
    vin_host_->ple_history[b][1] = hist[b].prev2;
    vin_host_->draft_seq[b]      = rt_.next_seq();
    const std::span<const int32_t> last = steps_.last_drafts(e.slot);
    vin_host_->draft_kind[b] = e.dflash_drafts && e.k > 0 && std::size_t(e.k) <= last.size() &&
                               std::equal(e.drafts, e.drafts + e.k, last.begin());
    vin_host_->greedy[b]  = steps_.raw_greedy(e.slot) ? 1 : 0;
    vin_host_->configs[b] = steps_.sampling_config(e.slot);
    vin_host_->dists[b]   = steps_.next_draft_dists(e.slot);
    // The slot's out-of-vocabulary supplement as StepRunner::step would upload it (the anchor
    // noted first), into entry b's buffers when it changed.
    rt_.note_dflash_tokens(std::span<const int32_t>(&e.anchor, 1));
    const std::span<const int32_t> supp = rt_.dflash_supplement();
    auto& up = supp_uploaded_[std::size_t(b)];
    if (!supp_valid_[std::size_t(b)] || up.size() != supp.size() ||
        !std::equal(supp.begin(), supp.end(), up.begin())) {
      int32_t* stage = supp_host_ + std::size_t(b) * kSuppStride;
      stage[0]       = int32_t(supp.size());
      std::copy(supp.begin(), supp.end(), stage + 4);
      const std::size_t bytes = align_up16(sizeof(int32_t) * (4 + supp.size()));
      step_copy(supp_dev_ + std::size_t(b) * kSuppStride,
                supp_mapped_ + std::size_t(b) * kSuppStride, bytes, s);
      up.assign(supp.begin(), supp.end());
      supp_valid_[std::size_t(b)] = true;
    }
  }
  vin_host_->B           = B;
  vin_host_->W           = W;
  const uint32_t ple_seq = ++ple_seq_;
  vin_host_->ple_seq     = ple_seq;
  const bool host_ple    = !rt_.ple_in_vram();
  DecodeGraphExecutable* graph = use_graphs_ ? &verify_graph(B, W, host_ple) : nullptr;

  struct PleAsyncGuard {
    io::PleStore* store     = nullptr;
    volatile uint32_t* flag = nullptr;
    uint32_t seq            = 0;
    bool started            = false;
    void release() {
      if (started) store->gather_tokens_finish();
      started = false;
      std::atomic_thread_fence(std::memory_order_release);
      *flag = seq;
    }
    ~PleAsyncGuard() { release(); }
  } ple_guard{&rt_.ple_store(), vple_ready_host_, ple_seq, false};

  const auto t0 = std::chrono::steady_clock::now();
  if (host_ple) {
    rt_.ple_store().gather_seqs_begin(vin_host_->tokens, W, hist, B, rt_.ple_staging_host());
    ple_guard.started = true;
  } else {
    rt_.ple_store().note_lookups(static_cast<std::uint64_t>(B) * W * io::kNgramHeads);
  }
  double launch_secs = 0;
  if (graph != nullptr) {
    const auto tl = std::chrono::steady_clock::now();
    graph->launch(s);
    launch_secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - tl).count();
    (void)cudaStreamQuery(s);
    ple_guard.release();
  } else {
    enqueue_verify(B, W, s, host_ple, [&] {
      (void)cudaStreamQuery(s);
      ple_guard.release();
    });
  }
  ple_guard.release();
  const double ple_secs =
      host_ple ? std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() : 0.0;
  CUDA_CHECK(cudaStreamSynchronize(s));
  const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();

  BatchVerifyResult res;
  res.B       = B;
  res.W       = W;
  res.seconds = secs;
  res.launch_seconds = launch_secs;
  res.ple_seconds    = ple_secs;
  constexpr int32_t S = k::kDflashDraftSlots;
  // Every entry is checked before any is committed: a bad result throws with no slot's host
  // state (position, n-gram history, last drafts) advanced. The device side of every entry has
  // advanced by then; the caller fails all of them, and a failed slot is reset (or restored from
  // a snapshot) before it serves again.
  for (int32_t b = 0; b < B; ++b) {
    const BatchVerifyEntry& e = entries[std::size_t(b)];
    const StepOutDev& o       = vout_host_->out[b];
    StepResult& r             = res.results[b];
    r.count    = o.licensed_count;
    r.accepted = o.accepted;
    if (r.count < 1 || r.count > e.k + 1 || r.accepted != r.count - 1) {
      throw std::runtime_error("batched verify produced an invalid token count");
    }
    std::memcpy(r.licensed, o.licensed, sizeof(int32_t) * std::size_t(r.count));
    for (int32_t i = 0; i < r.count; ++i) {
      if (r.licensed[i] < 0 || r.licensed[i] >= dims::kVocab) {
        throw std::runtime_error("batched verify produced an invalid token");
      }
    }
  }
  for (int32_t b = 0; b < B; ++b) {
    const BatchVerifyEntry& e = entries[std::size_t(b)];
    const StepOutDev& o       = vout_host_->out[b];
    StepResult& r             = res.results[b];
    r.mtp_count = S;
    std::memcpy(r.mtp_drafts, o.mtp_drafts, sizeof(int32_t) * S);
    std::memcpy(r.mtp_conf, o.draft_conf, sizeof(float) * S);
    std::memcpy(r.mtp_conf_expected, o.draft_conf_expected, sizeof(float) * S);
    r.seconds = secs;
    int32_t processed[kStepMaxTokens];
    processed[0] = e.anchor;
    for (int32_t j = 0; j < r.accepted; ++j) processed[j + 1] = r.licensed[j];
    rt_.bind_slot(e.slot);
    rt_.commit(std::span<const int32_t>(processed, std::size_t(r.accepted + 1)));
    steps_.set_last_drafts(e.slot, std::span<const int32_t>(r.mtp_drafts, std::size_t(S)));
  }
  return res;
}

double BatchRunner::time_drafting(int32_t B, int32_t W, int32_t iters, bool batched) {
  if (!dflash_ || B < 1 || B > kBatchMaxRows || W < 1 || B * W > kMaxVerifyRows || iters < 1 ||
      (batched && !batch_draft_ok_)) {
    throw std::invalid_argument("BatchRunner::time_drafting: bad arguments");
  }
  Forward& fwd   = rt_.forward();
  cudaStream_t s = rt_.stream();
  BatchStepIo bio;
  bio.seqs          = vin_dev_->seqs;
  bio.row_positions = vin_dev_->positions;
  bio.ple_history   = &vin_dev_->ple_history[0][0];
  bio.views         = &views_;
  bio.B             = B;
  bio.W             = W;
  DecodeGraphDefinition def;
  def.capture(s, [&] {
    enqueue_drafting(bio, B, W, batched, s);
    fwd.join_background(s);
  });
  DecodeGraphExecutable exec;
  exec.instantiate(def);
  exec.upload(s);
  exec.launch(s);
  CUDA_CHECK(cudaStreamSynchronize(s));
  cudaEvent_t e0 = nullptr, e1 = nullptr;
  CUDA_CHECK(cudaEventCreate(&e0));
  CUDA_CHECK(cudaEventCreate(&e1));
  CUDA_CHECK(cudaEventRecord(e0, s));
  for (int32_t i = 0; i < iters; ++i) exec.launch(s);
  CUDA_CHECK(cudaEventRecord(e1, s));
  CUDA_CHECK(cudaEventSynchronize(e1));
  float ms = 0;
  CUDA_CHECK(cudaEventElapsedTime(&ms, e0, e1));
  CUDA_CHECK(cudaEventDestroy(e0));
  CUDA_CHECK(cudaEventDestroy(e1));
  return double(ms) / iters;
}

int64_t BatchRunner::compare_drafting(int32_t B, int32_t W) {
  if (!dflash_ || !batch_draft_ok_ || B < 1 || B > kBatchMaxRows || W < 1 ||
      B * W > kMaxVerifyRows) {
    throw std::invalid_argument("BatchRunner::compare_drafting: bad arguments");
  }
  cudaStream_t s = rt_.stream();
  BatchStepIo bio;
  bio.seqs          = vin_dev_->seqs;
  bio.row_positions = vin_dev_->positions;
  bio.ple_history   = &vin_dev_->ple_history[0][0];
  bio.views         = &views_;
  bio.B             = B;
  bio.W             = W;
  const std::size_t dist_bytes = sizeof(k::DraftDistribution) * std::size_t(B) * k::kDflashDraftSlots;
  auto run = [&](bool batched, std::vector<unsigned char>& out) {
    // Poison the outputs so that a skipped or partial write shows up as a difference.
    CUDA_CHECK(cudaMemsetAsync(dists_local_, 0xA5, dist_bytes, s));
    for (int32_t b = 0; b < B; ++b) {
      CUDA_CHECK(cudaMemsetAsync(vout_dev_->out[b].mtp_drafts, 0xA5,
                                 sizeof(vout_dev_->out[b].mtp_drafts), s));
    }
    enqueue_drafting(bio, B, W, batched, s);
    CUDA_CHECK(cudaStreamSynchronize(s));
    out.resize(dist_bytes + std::size_t(B) * sizeof(StepOutDev::mtp_drafts));
    CUDA_CHECK(cudaMemcpy(out.data(), dists_local_, dist_bytes, cudaMemcpyDeviceToHost));
    for (int32_t b = 0; b < B; ++b) {
      CUDA_CHECK(cudaMemcpy(out.data() + dist_bytes + std::size_t(b) * sizeof(StepOutDev::mtp_drafts),
                            vout_dev_->out[b].mtp_drafts, sizeof(StepOutDev::mtp_drafts),
                            cudaMemcpyDeviceToHost));
    }
  };
  std::vector<unsigned char> entry_wise, batched;
  run(false, entry_wise);
  run(true, batched);
  int64_t diff = 0;
  for (std::size_t i = 0; i < entry_wise.size(); ++i) diff += entry_wise[i] != batched[i];
  return diff;
}

}  // namespace qwengine::model
