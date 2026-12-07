#pragma once

// Decode/verify steps. One CUDA graph per width T (1..8) runs: input refresh, embedding, the 40
// layers (decode or verify pass), final mixer + lm_head, sampling or speculative acceptance, the
// GDN/PLE folds, and (when MTP is enabled) the MTP bridge plus two autoregressive draft steps,
// then stores the step outputs in device-mapped host memory. PLE n-gram rows are staged in
// device-mapped host memory before graph launch (zero host launches inside a step).
#include "core/arena.h"
#include "core/decode_graph.h"
#include "core/host_memory.h"
#include "kernels/head/head.h"
#include "model/runtime.h"
#include "model/step_kernels.h"

#include <array>
#include <cstdint>
#include <memory>
#include <span>

namespace qwengine::model {

struct StepResult {
  int32_t licensed[kStepMaxTokens] = {};
  int32_t count = 0;     // licensed tokens (accepted + 1)
  int32_t accepted = 0;  // accepted drafts
  int32_t mtp_drafts[kStepMaxTokens] = {};
  int32_t mtp_count = 0;  // valid drafts; zero when drafting would exceed the context
  float mtp_conf[kStepMaxTokens] = {};  // qwengine-fast: q of each draft (DFlash/DMTP), else 0
  float mtp_conf_expected[kStepMaxTokens] = {};  // qwengine-fast: sum_x q(x)^2 of each proposal
  float target_gap[kStepMaxTokens] = {};  // populated only with logit diagnostics enabled
  double seconds = 0;    // launch -> outputs available
  [[nodiscard]] std::span<const int32_t> tokens() const { return {licensed, std::size_t(count)}; }
};

class StepRunner {
 public:
  StepRunner(ModelRuntime& rt, bool use_graphs, bool mtp, bool logit_diagnostics = false,
             bool dflash = false);
  StepRunner(const StepRunner&) = delete;
  StepRunner& operator=(const StepRunner&) = delete;

  [[nodiscard]] bool mtp() const noexcept { return mtp_; }
  [[nodiscard]] bool dflash() const noexcept { return dflash_; }

  // Sampling parameters for the request; resets the generated-token counts (penalties).
  void set_sampling(const kernels::SamplingConfig& config);

  // After a prefill: logits of the last prefilled row, sample the first generated token, and
  // (MTP) bridge + draft. `length` = committed tokens (= prompt length).
  StepResult first_token(int32_t length);

  // One decode (k = 0) or verify step: tokens [anchor, drafts[0..k)] at positions
  // rt.position() .. +k. Commits the licensed tokens into the runtime (position/history).
  // `mtp_drafts`: the drafts are the first k MTP drafts of the previous result, in order; a
  // sampling request then accepts them against the distributions they were drawn from
  // (kernels::speculative_accept). The caller must choose them without looking at them:
  // offering the previous MTP drafts only for some of their values would bias the output.
  StepResult step(int32_t anchor, std::span<const int32_t> drafts, bool mtp_drafts = false);

  // Drops captured graphs (e.g. after the KV/state buffers were reallocated).
  void reset_graphs();

  // Pre-captures hot decode/verify CUDA graphs for both sampled and raw-greedy modes so the first
  // requests never pay graph capture latency inside measured decode time.
  void warmup_graphs();

 private:
  void enqueue_step(int32_t T, cudaStream_t s, bool draft);
  void enqueue_mtp(int32_t T, const float* x_src, cudaStream_t s, bool transition_done);
  void draft_tokens(int32_t rows, const int32_t* positions, int32_t overlay_len,
                    kernels::DraftDistribution* dist, cudaStream_t s);
  void draft_and_advance(const int32_t* position, int32_t slot, kernels::DraftDistribution* dist,
                         const float* src_hidden, float* dst_hidden, cudaStream_t s);
  StepResult finish(double seconds, bool draft);

  ModelRuntime& rt_;
  bool use_graphs_;
  bool mtp_;
  bool dflash_;
  bool logit_diagnostics_;
  bool raw_greedy_ = true;
  int32_t bg_fold_ctas_ = 128;
  DeviceBuffer dev_;
  MappedHostBuffer host_;  // StepInDev, then StepOutDev
  StepInDev* in_dev_ = nullptr;
  StepOutDev* out_dev_ = nullptr;
  StepScratch* scratch_ = nullptr;
  StepDraftDists* dists_ = nullptr;
  kernels::SamplingConfig* config_dev_ = nullptr;
  int32_t* token_counts_ = nullptr;
  float* x_ar_ = nullptr;
  StepInDev* in_host_ = nullptr;
  StepOutDev* out_host_ = nullptr;
  const StepInDev* in_mapped_ = nullptr;  // device aliases of in_host_ / out_host_
  StepOutDev* out_mapped_ = nullptr;
  std::array<int32_t, kStepMaxTokens> last_mtp_{};  // drafts of the previous result (dists_->next)
  int32_t last_mtp_count_ = 0;
  // Separate graph banks for [0]=sampled/penalized and [1]=raw-greedy so switching modes never
  // forces graph invalidation or re-capture.
  std::array<std::array<std::unique_ptr<DecodeGraphExecutable>, kStepMaxTokens + 1>, 2> graphs_{};
};

}  // namespace qwengine::model
