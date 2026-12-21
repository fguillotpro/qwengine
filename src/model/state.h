#pragma once

// Persistent per-sequence device state: GDN recurrent/conv state and verify records, the QSA
// paged KV caches and indexer state (12 main layers + the MTP layer), and the PLE conv state.
#include "core/arena.h"
#include "kernels/dflash/dflash.h"
#include "kernels/dflash/dmtp.h"
#include "kernels/gdn/gdn.h"
#include "kernels/qsa/qsa.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

namespace qwengine::model {

// QSA cache index: main QSA layers 0..9 (layer / 4), MTP = 10.
inline constexpr int32_t kQsaCaches = 11;
inline constexpr int32_t kMtpCache = 10;

struct StateOptions {
  int32_t max_context = 131072;  // tokens (rounded up to whole 64-token pages)
  kernels::QsaKvFormat kv_format = kernels::QsaKvFormat::K8V8;
  bool has_mtp = true;
  bool has_dflash = false;
  bool has_dmtp = false;  // DMTP draft K/V: 4 sliding rings + 1 full-context cache
  bool dmtp_fp8 = false;  // full-context DMTP cache as E4M3 + per-(token, head) scales
  kernels::IdxKeys idx_keys = kernels::IdxKeys::BF16;  // QSA indexer block keys (indexer_state_bytes)
  int32_t loop_passes = 1;       // recurrent core passes (1 = no looping)
  int32_t loop_core_start = 12;  // inclusive
  int32_t loop_core_end = 28;    // exclusive
};

struct QsaLayerState {
  kernels::QsaKvCache kv;
  __nv_bfloat16* ring = nullptr;        // [16][128]
  __nv_bfloat16* block_keys = nullptr;  // [capacity / 4][128] (kernels::IdxKeys layout)
  kernels::IdxKeys idx_keys = kernels::IdxKeys::BF16;
};

// A position-major plane of the state: tokens < n occupy its first
// ceil(n / 64) * 64 * bytes_per_token bytes.
struct PositionRegion {
  std::size_t offset = 0;  // from the start of the state allocation
  std::size_t bytes = 0;
  std::size_t bytes_per_token = 0;

  // Bytes holding positions [0, tokens), in whole 64-token pages.
  [[nodiscard]] std::size_t bytes_below(int32_t tokens) const noexcept {
    const int64_t pages = (int64_t(tokens) + kernels::kQsaKvPageTokens - 1) / kernels::kQsaKvPageTokens;
    return pages <= 0 ? 0 : std::min(bytes, std::size_t(pages) * kernels::kQsaKvPageTokens * bytes_per_token);
  }
};

// Host copy of a state's position regions for positions [from, to) (whole 64-token pages; region
// order). Multi-slot VRAM admission spills a slot's KV above its initial mapping here before
// ModelState::release_growth, and restores it bit for bit when the slot's sequence continues.
struct KvSpill {
  std::vector<unsigned char> data;
  int32_t from = 0;
  int32_t to = 0;
  [[nodiscard]] bool empty() const noexcept { return data.empty(); }
};

class ModelState {
 public:
  static std::size_t device_bytes(const StateOptions& options);
  // Physical VRAM mapped at startup when CUDA VMM demand paging is active.
  static std::size_t initial_device_bytes(const StateOptions& options);
  // Every KV plane and indexer block-key array (address order).
  static std::vector<PositionRegion> position_regions(const StateOptions& options);

  // `memory`: device_bytes(options) zero-filled, 256-byte aligned device bytes owned by the caller;
  // null allocates them (using CUDA VMM lazy physical backing when supported and capacity > 4096).
  explicit ModelState(const StateOptions& options, void* memory = nullptr);
  ~ModelState();
  ModelState(const ModelState&) = delete;
  ModelState& operator=(const ModelState&) = delete;

  // Ensures physical backing covers positions [0, needed_tokens) in every PositionRegion.
  // O(1) inline no-op once mapped; grows in 4096-token increments without moving `base_` or
  // invalidating captured CUDA graphs.
  void ensure_capacity(int32_t needed_tokens) {
    if (needed_tokens <= mapped_tokens_) return;
    grow_capacity(needed_tokens);
  }

  // Device bytes ensure_capacity(needed_tokens) would newly map (whole 4096-token steps; 0 without
  // VMM or when already mapped).
  [[nodiscard]] std::size_t growth_bytes(int32_t needed_tokens) const;

  // Unmaps everything ensure_capacity mapped beyond the initial mapping and returns the bytes
  // released. Positions >= initial_tokens() lose their contents: the caller drops the sequence
  // held in this state. Synchronizes the device first. No-op (0) without VMM.
  std::size_t release_growth();
  [[nodiscard]] int32_t initial_tokens() const noexcept { return initial_tokens_; }

  // KV spill (see KvSpill): host bytes of positions [from, to); copies them out (synchronizes the
  // device; `from` page aligned, [0, to) mapped); restores positions [spill.from, min(to, spill.to))
  // after mapping them. Everything outside the position regions is left alone.
  [[nodiscard]] std::size_t spill_bytes(int32_t from, int32_t to) const;
  void spill_positions(KvSpill& out, int32_t from, int32_t to) const;
  void unspill_positions(const KvSpill& spill, int32_t to);

  // New sequence: zeroes everything outside position_regions (those are written before they
  // are read, and their tails may hold elastic expert slots). GDN step control: source =
  // destination = slot 0.
  void reset(cudaStream_t stream);

  [[nodiscard]] int32_t capacity() const noexcept { return capacity_; }
  [[nodiscard]] int32_t mapped_tokens() const noexcept { return mapped_tokens_; }
  [[nodiscard]] int32_t max_blocks() const noexcept { return capacity_ / 4; }
  [[nodiscard]] std::size_t bytes() const noexcept { return bytes_; }
  [[nodiscard]] std::size_t mapped_bytes() const noexcept { return mapped_bytes_; }
  [[nodiscard]] bool is_vmm() const noexcept { return vmm_ != nullptr; }
  [[nodiscard]] const StateOptions& options() const noexcept { return options_; }
  [[nodiscard]] unsigned char* base() const noexcept { return base_; }
  [[nodiscard]] kernels::QsaKvFormat kv_format() const noexcept { return options_.kv_format; }
  [[nodiscard]] kernels::IdxKeys idx_keys() const noexcept { return options_.idx_keys; }

  // GDN: one state pool + verify record buffer per recurrent loop pass (source == destination).
  [[nodiscard]] int32_t num_loop_passes() const noexcept { return loop_passes_; }
  [[nodiscard]] const kernels::GdnStatePool& gdn_pool(int32_t pass = 0) const {
    return gdn_pools_.at(std::size_t(pass));
  }
  [[nodiscard]] const kernels::GdnRecords& gdn_records(int32_t pass = 0) const {
    return gdn_records_.at(std::size_t(pass));
  }
  [[nodiscard]] kernels::GdnStepControl* gdn_control() const noexcept { return gdn_control_; }
  [[nodiscard]] float* gdn_recurrent(int32_t gdn_layer, int32_t pass = 0) const;
  [[nodiscard]] __nv_bfloat16* gdn_conv(int32_t gdn_layer, int32_t pass = 0) const;

  [[nodiscard]] int32_t qsa_cache_index(int32_t layer, int32_t pass = 0) const;
  [[nodiscard]] int32_t num_qsa_caches() const noexcept { return num_qsa_caches_; }
  [[nodiscard]] const QsaLayerState& qsa(int32_t cache) const { return qsa_.at(std::size_t(cache)); }

  // PLE conv state bf16 [9][10240] (oldest first).
  [[nodiscard]] __nv_bfloat16* ple_conv_state() const noexcept { return ple_state_; }

  // DFlash2 sliding-window KV ring buffers (BF16 [ring_cap][256] per layer).
  [[nodiscard]] bool has_dflash() const noexcept { return options_.has_dflash; }
  [[nodiscard]] __nv_bfloat16* dflash_k_ring(int32_t layer) const {
    return dflash_k_.at(std::size_t(layer));
  }
  [[nodiscard]] __nv_bfloat16* dflash_v_ring(int32_t layer) const {
    return dflash_v_.at(std::size_t(layer));
  }

  // DMTP draft K/V, BF16 [slots][2][256] each: layers 0..3 use 2048-slot rings (slot = pos & 2047),
  // layer 4 a position-addressed cache of `capacity()` slots (a position region).
  [[nodiscard]] bool has_dmtp() const noexcept { return options_.has_dmtp; }
  [[nodiscard]] __nv_bfloat16* dmtp_k(int32_t layer) const { return dmtp_k_.at(std::size_t(layer)); }
  [[nodiscard]] __nv_bfloat16* dmtp_v(int32_t layer) const { return dmtp_v_.at(std::size_t(layer)); }
  // FP32 [capacity()][4] scales of the FP8 full-context layer; null when that layer is BF16.
  [[nodiscard]] float* dmtp_full_scales() const noexcept { return dmtp_full_scales_; }

  // Raw device regions for session snapshots: (pointer, bytes) of everything that is not
  // position-addressed (GDN state image, PLE state, indexer rings, DFlash2 / DMTP KV rings).
  struct Region {
    void* data;
    std::size_t bytes;
  };
  [[nodiscard]] std::vector<Region> snapshot_regions() const;

 private:
  struct VmmBacking;
  void grow_capacity(int32_t needed_tokens);

  StateOptions options_;
  int32_t capacity_ = 0;
  int32_t mapped_tokens_ = 0;
  int32_t initial_tokens_ = 0;
  int32_t loop_passes_ = 1;
  int32_t base_qsa_caches_ = kQsaCaches;
  int32_t core_qsa_first_ = 0;
  int32_t core_qsa_count_ = 0;
  int32_t num_qsa_caches_ = kQsaCaches;
  DeviceBuffer buffer_;  // when the state owns its memory without VMM
  std::unique_ptr<VmmBacking> vmm_;  // when backed by CUDA VMM lazy mapping
  std::vector<PositionRegion> pos_regions_;
  unsigned char* base_ = nullptr;
  std::size_t bytes_ = 0;
  std::size_t mapped_bytes_ = 0;
  std::vector<kernels::GdnStatePool> gdn_pools_;
  std::vector<kernels::GdnRecords> gdn_records_;
  kernels::GdnStepControl* gdn_control_ = nullptr;
  std::vector<QsaLayerState> qsa_;
  __nv_bfloat16* ple_state_ = nullptr;
  std::array<__nv_bfloat16*, kernels::kDflashLayers> dflash_k_{};
  std::array<__nv_bfloat16*, kernels::kDflashLayers> dflash_v_{};
  unsigned char* dflash_ring_base_ = nullptr;
  std::size_t dflash_ring_bytes_ = 0;
  unsigned char* dmtp_ring_base_ = nullptr;
  std::size_t dmtp_ring_bytes_ = 0;
  std::array<__nv_bfloat16*, kernels::kDmtpLayers> dmtp_k_{};
  std::array<__nv_bfloat16*, kernels::kDmtpLayers> dmtp_v_{};
  float* dmtp_full_scales_ = nullptr;
  std::size_t gdn_pool_bytes_ = 0;
};

}  // namespace qwengine::model
