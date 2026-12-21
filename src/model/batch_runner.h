#pragma once

// Batched decode steps (continuous batching). One target forward runs B <= 8 sequences, each
// in its own runtime slot: row b is sequence b's anchor at its committed length. Row-local layers
// (embedding, dense, MoE, final mixer, lm_head) run 2.1's kernels at T = B rows; PLE conv, GDN and
// QSA state is reached through per-slot view tables (model/batch_state.h, kernels/common/batch.h).
//
// Each row is sampled with its slot's StepRunner config (seed, penalties, token counts) and 2.1's
// semantics: raw greedy rows take the argmax (lower id wins ties) and sampled rows sample() at the
// row's position, as StepRunner::step does for k = 0. Every slot's side state ends where a k = 0
// StepRunner::step would leave it, so a request can go back to StepRunner at full speed:
//   - position, PLE n-gram history and the DFlash2 out-of-vocabulary supplement (ModelRuntime::
//     commit of the anchor);
//   - the DFlash2 context: the target taps of the B rows go through fc + hidden norm + kv_proj and
//     each row's K/V lands in its own slot's rings at its position;
//   - the deferred GDN folds (the decode kernels fold pending verify columns; then cleared).
// step() makes no drafts (the next StepRunner step of a slot starts with k = 0 or lookup drafts)
// and runs eagerly. verify() is the speculative form (B x W rows, 2.1's acceptance, a DFlash2
// block per entry) and replays one CUDA graph per (B, W).
#include "core/arena.h"
#include "core/host_memory.h"
#include "model/batch_state.h"
#include "model/runtime.h"
#include "model/step_graph.h"
#include "model/step_kernels.h"

#include "core/decode_graph.h"

#include <array>
#include <cstdint>
#include <functional>
#include <memory>
#include <span>
#include <string>
#include <vector>

namespace qwengine::model {

struct BatchRow {
  int32_t slot   = 0;
  int32_t anchor = 0;
};

// One sequence of a batched verify step (BatchRunner::verify).
struct BatchVerifyEntry {
  int32_t slot   = 0;
  int32_t anchor = 0;
  int32_t k      = 0;                    // live drafts (<= W - 1)
  int32_t drafts[kStepMaxTokens] = {};   // d1..dk
  // The drafts are the first k DFlash2 drafts of the slot's previous result, in order (2.1's
  // StepRunner::step `mtp_drafts`): sampled acceptance then uses their proposal distributions.
  bool dflash_drafts = false;
};

struct BatchVerifyResult {
  StepResult results[kBatchMaxRows];  // per entry, as StepRunner::step returns them
  int32_t B         = 0;
  int32_t W         = 0;
  double seconds    = 0;              // launch -> outputs available
  double launch_seconds = 0;          // host time of the graph launch call (0 without graphs)
  double ple_seconds    = 0;          // launch start -> host PLE rows staged (0 with PLE in VRAM)
};

struct BatchStepResult {
  int32_t tokens[kBatchMaxRows] = {};  // next token of each row
  int32_t count                 = 0;
  double seconds                = 0;  // launch -> outputs available
};

class BatchRunner {
 public:
  // `steps` owns the per-slot sampling configs and counts; both runners share them.
  BatchRunner(ModelRuntime& rt, StepRunner& steps, bool use_graphs = true);
  BatchRunner(const BatchRunner&) = delete;
  BatchRunner& operator=(const BatchRunner&) = delete;

  // Whether the runtime's configuration has a batched path: at least 2 slots and no MTP head,
  // DMTP drafter, recurrent-depth loop adapter or BF16 dense validation mode. `why` gets the
  // reason when not.
  static bool supported(const ModelRuntime& rt, std::string* why = nullptr);

  // One decode step over `rows` (1..kBatchMaxRows rows, distinct slots, each slot prefilled and
  // its anchor not yet processed): processes every anchor at its slot's position, samples each
  // row's next token and commits the anchors. Leaves the runtime bound to the last row's slot.
  BatchStepResult step(std::span<const BatchRow> rows);

  // Whether verify() is available: the DFlash2 drafter is loaded.
  [[nodiscard]] bool can_verify() const noexcept { return dflash_; }
  // Largest B * W of one verify step (B <= 8 entries, W <= 8). Row-local work runs 2.1's kernels
  // at T = B * W: dense and LM head through linear_fp8's T dispatch (SIMT/GEMV T <= 4, K-split
  // MMA T <= 16, tiled A16 GEMM above), the MoE decode kernels in 8-row chunks.
  static constexpr int32_t kMaxVerifyRows = WorkspaceOptions::kBatchRows;
  // Streams the batched drafter spreads its per-entry projections over (QWENGINE_DRAFT_LANES
  // overrides; 0 or 1 keeps them on the drafting stream).
  static constexpr int kDefaultDraftLanes = 4;
  static_assert(kMaxVerifyRows <= kBatchMaxVerifyRows);

  // One batched speculative round over `entries` (distinct slots, B * W <= kMaxVerifyRows): every
  // entry's anchor and live drafts are verified in one target forward of B x W rows (rows past an
  // entry's k + 1 are padding), accepted with 2.1's rules (StepRunner::step's acceptance for that
  // slot: greedy exact match, sampled speculative acceptance with residual resampling, k = 0 as a
  // decode step), committed (position, PLE history, GDN deferred folds, PLE conv fold, DFlash2
  // rings) and followed by a fresh DFlash2 block draft per entry. Each result is what
  // StepRunner::step(anchor, drafts, dflash_drafts) would return for that slot, so the slot can
  // continue on either runner. Requires p0 + W + 1 <= max_context for every entry.
  BatchVerifyResult verify(std::span<const BatchVerifyEntry> entries, int32_t W);

  // Captures the verify graphs the engine can use: (B, W) for 2 <= B <= max_batch and
  // 1 <= W <= widths[B] (its W(B) table; B * W <= kMaxVerifyRows). Other shapes are captured on
  // first use. Returns the device memory the captures took (cudaMemGetInfo delta, bytes).
  int64_t warmup_verify_graphs(int32_t max_batch, std::span<const int> widths);

  // Measurement aid (qwengine-batch-check): mean milliseconds of the per-entry DFlash2 drafting
  // of the last verify step's B entries alone, replayed `iters` times as one graph. Rewrites
  // only drafter scratch and the device copies of that step's drafts.
  // GPU time of one drafting pass over B entries of width W (graph replay, the last verify
  // step's inputs): batched (one drafter pass) or entry by entry.
  double time_drafting(int32_t B, int32_t W, int32_t iters, bool batched);
  // Runs the entry-by-entry and the batched drafter on the last verify step's inputs (B entries,
  // width W, eagerly) and returns the number of differing bytes of their drafts and draft
  // distributions (0: bit-identical).
  int64_t compare_drafting(int32_t B, int32_t W);
  [[nodiscard]] bool batched_drafting() const noexcept { return batched_draft_; }

 private:
  static std::size_t max_verify_accept_ws_bytes();
  void enqueue(int32_t B, cudaStream_t s, bool host_ple, const std::function<void()>& ple_ready);
  void enqueue_verify(int32_t B, int32_t W, cudaStream_t s, bool host_ple,
                      const std::function<void()>& ple_ready);
  DecodeGraphExecutable& verify_graph(int32_t B, int32_t W, bool host_ple);
  void enqueue_drafting(const BatchStepIo& bio, int32_t B, int32_t W, bool batched, cudaStream_t s);

  ModelRuntime& rt_;
  StepRunner& steps_;
  BatchStateViews views_;
  bool dflash_ = false;
  DeviceBuffer dev_;
  MappedHostBuffer host_;
  BatchStepInDev* in_dev_                 = nullptr;
  BatchStepOutDev* out_dev_               = nullptr;
  BatchStepScratch* scratch_              = nullptr;
  BatchStepInDev* in_host_                = nullptr;
  BatchStepOutDev* out_host_              = nullptr;
  volatile uint32_t* ple_ready_host_      = nullptr;
  const BatchStepInDev* in_mapped_        = nullptr;  // device aliases of the host buffers
  BatchStepOutDev* out_mapped_            = nullptr;
  const uint32_t* ple_ready_mapped_       = nullptr;
  uint32_t ple_seq_                       = 0;

  // Verify steps.
  bool use_graphs_ = true;
  bool use_draft_head_ = false;
  bool batched_draft_  = false;  // one drafter pass over all entries (QWENGINE_BATCH_DRAFT=0: off)
  bool batch_draft_ok_ = false;  // the batched drafter can run (FP8 draft head)
  DeviceBuffer ddev_;            // batched drafter scratch
  DflashBatchDraft dscratch_;
  // Streams and events of the batched drafter's per-entry projections (QWENGINE_DRAFT_LANES).
  struct DraftLanes {
    std::array<cudaStream_t, DflashBatchDraft::kMaxLanes> streams{};
    std::array<cudaEvent_t, DflashBatchDraft::kMaxLanes + 1> events{};
    DraftLanes() = default;
    DraftLanes(const DraftLanes&) = delete;
    DraftLanes& operator=(const DraftLanes&) = delete;
    ~DraftLanes();
  } lanes_;
  DeviceBuffer vdev_;
  MappedHostBuffer vhost_;
  BatchVerifyInDev* vin_dev_               = nullptr;
  BatchVerifyOutDev* vout_dev_             = nullptr;
  BatchVerifyScratch* vscratch_            = nullptr;
  kernels::SamplingConfig* cfg_local_      = nullptr;  // [8] per-entry config copies
  kernels::DraftDistribution* dists_local_ = nullptr;  // [8][7] drafter output
  int32_t* supp_dev_                       = nullptr;  // [8][4 + 512] {count, ids}
  BatchVerifyInDev* vin_host_              = nullptr;
  BatchVerifyOutDev* vout_host_            = nullptr;
  int32_t* supp_host_                      = nullptr;  // staging, same layout
  volatile uint32_t* vple_ready_host_      = nullptr;
  const BatchVerifyInDev* vin_mapped_      = nullptr;
  BatchVerifyOutDev* vout_mapped_          = nullptr;
  const int32_t* supp_mapped_              = nullptr;
  const uint32_t* vple_ready_mapped_       = nullptr;
  std::vector<std::vector<int32_t>> supp_uploaded_;  // per entry, what supp_dev_ holds
  std::vector<bool> supp_valid_;
  // graphs_[host_ple][B][W]
  std::array<std::array<std::array<std::unique_ptr<DecodeGraphExecutable>, kStepMaxTokens + 1>,
                        kBatchMaxRows + 1>,
             2>
      graphs_{};
};

}  // namespace qwengine::model
