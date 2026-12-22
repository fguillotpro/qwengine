#pragma once

// Per-slot state view tables for the batched kernels (kernels/common/batch.h).
//
// Design: every sequence slot keeps its own ModelState (its own VMM reservation, GDN pool with one
// state image, verify records, step control, QSA caches and PLE conv state), exactly the layout
// the single-sequence path and its captured graphs use. A batched kernel reaches a sequence's
// state through a device table of pointers into that slot's ModelState, indexed by
// BatchSeq::slot. ModelState addresses never move (VMM growth maps more physical memory behind
// the same reservation), so a table is built once per slot set and stays valid for every
// captured graph; only the per-step descriptor changes.
//
// Device layout (one allocation, 64-byte entries):
//   qsa  [num_qsa_caches][slot_count] QsaSlotView   (cache index as ModelState::qsa_cache_index)
//   gdn  [loop_passes][slot_count]    GdnSlotView
//   ple  [slot_count]                 __nv_bfloat16* (ModelState::ple_conv_state)
//   dflash [slot_count]               DflashSlotView (DFlash2 context rings; only with DFlash2)
#include "core/arena.h"
#include "kernels/dflash/dflash.h"
#include "kernels/gdn/gdn.h"
#include "kernels/qsa/qsa.h"
#include "model/state.h"

#include <cuda_bf16.h>

#include <cstdint>
#include <vector>

namespace qwengine::model {

class BatchStateViews {
 public:
  BatchStateViews() = default;
  // `slots[s]` is slot s's state; null entries leave zero views (the slot must not be referenced
  // by an active BatchSeq). All non-null states must share kv_format, QSA cache count and loop
  // passes. Uploads synchronously; rebuild only when a slot's ModelState object is replaced.
  explicit BatchStateViews(const std::vector<const ModelState*>& slots);

  [[nodiscard]] int32_t slot_count() const noexcept { return slot_count_; }
  [[nodiscard]] int32_t num_qsa_caches() const noexcept { return num_qsa_caches_; }
  [[nodiscard]] int32_t num_loop_passes() const noexcept { return loop_passes_; }
  [[nodiscard]] kernels::QsaKvFormat kv_format() const noexcept { return kv_format_; }
  [[nodiscard]] kernels::IdxKeys idx_keys() const noexcept { return idx_keys_; }
  // Host bound for indexer_score_topk_batched: the largest capacity / 4 over the slots.
  [[nodiscard]] int32_t max_blocks() const noexcept { return max_blocks_; }

  // Device tables, slot_count() entries each.
  [[nodiscard]] const kernels::QsaSlotView* qsa(int32_t cache) const;
  [[nodiscard]] const kernels::GdnSlotView* gdn(int32_t pass = 0) const;
  [[nodiscard]] __nv_bfloat16* const* ple() const;
  // Null when no slot has DFlash2 rings.
  [[nodiscard]] const kernels::DflashSlotView* dflash() const;

  // Host copies of the same tables (same layout).
  [[nodiscard]] const std::vector<kernels::QsaSlotView>& host_qsa() const noexcept { return qsa_; }
  [[nodiscard]] const std::vector<kernels::GdnSlotView>& host_gdn() const noexcept { return gdn_; }
  [[nodiscard]] const std::vector<__nv_bfloat16*>& host_ple() const noexcept { return ple_; }
  [[nodiscard]] const std::vector<kernels::DflashSlotView>& host_dflash() const noexcept {
    return dflash_;
  }

  // Views of one state (the entries build() writes for it).
  static kernels::QsaSlotView qsa_view(const ModelState& state, int32_t cache);
  static kernels::GdnSlotView gdn_view(const ModelState& state, int32_t pass);

 private:
  int32_t slot_count_ = 0;
  int32_t num_qsa_caches_ = 0;
  int32_t loop_passes_ = 0;
  int32_t max_blocks_ = 0;
  kernels::QsaKvFormat kv_format_ = kernels::QsaKvFormat::K8V8;
  kernels::IdxKeys idx_keys_ = kernels::IdxKeys::BF16;
  std::vector<kernels::QsaSlotView> qsa_;
  std::vector<kernels::GdnSlotView> gdn_;
  std::vector<__nv_bfloat16*> ple_;
  std::vector<kernels::DflashSlotView> dflash_;  // empty without DFlash2
  DeviceBuffer buffer_;
  std::size_t gdn_offset_ = 0;
  std::size_t ple_offset_ = 0;
  std::size_t dflash_offset_ = 0;
};

}  // namespace qwengine::model
