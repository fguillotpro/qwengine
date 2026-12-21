#include "model/batch_state.h"

#include <algorithm>
#include <stdexcept>
#include <string>

namespace qwengine::model {

kernels::QsaSlotView BatchStateViews::qsa_view(const ModelState& state, int32_t cache) {
  const QsaLayerState& q = state.qsa(cache);
  kernels::QsaSlotView v{};
  v.k = q.kv.k;
  v.v = q.kv.v;
  v.k_scale = q.kv.k_scale;
  v.v_scale = q.kv.v_scale;
  v.ring = q.ring;
  v.block_keys = q.block_keys;
  v.capacity_tokens = q.kv.capacity_tokens;
  return v;
}

kernels::GdnSlotView BatchStateViews::gdn_view(const ModelState& state, int32_t pass) {
  const kernels::GdnStatePool& pool = state.gdn_pool(pass);
  const kernels::GdnRecords& rec = state.gdn_records(pass);
  kernels::GdnSlotView v{};
  v.recurrent = pool.recurrent;
  v.conv = pool.conv;
  v.rec_conv = rec.conv;
  v.rec_key = rec.key;
  v.rec_value = rec.value;
  v.rec_gate = rec.gate;
  v.pending = rec.pending;
  v.control = state.gdn_control();
  return v;
}

BatchStateViews::BatchStateViews(const std::vector<const ModelState*>& slots) {
  slot_count_ = static_cast<int32_t>(slots.size());
  if (slot_count_ < 1) throw std::invalid_argument("BatchStateViews: no slots");
  const ModelState* first = nullptr;
  for (const ModelState* s : slots) {
    if (s == nullptr) continue;
    if (first == nullptr) {
      first = s;
      continue;
    }
    if (s->kv_format() != first->kv_format() || s->idx_keys() != first->idx_keys() ||
        s->num_qsa_caches() != first->num_qsa_caches() ||
        s->num_loop_passes() != first->num_loop_passes()) {
      throw std::invalid_argument(
          "BatchStateViews: slots differ in KV format, QSA caches or loop passes");
    }
  }
  if (first == nullptr) throw std::invalid_argument("BatchStateViews: every slot is null");
  num_qsa_caches_ = first->num_qsa_caches();
  loop_passes_ = first->num_loop_passes();
  kv_format_ = first->kv_format();
  idx_keys_ = first->idx_keys();

  const std::size_t n = static_cast<std::size_t>(slot_count_);
  qsa_.assign(static_cast<std::size_t>(num_qsa_caches_) * n, kernels::QsaSlotView{});
  gdn_.assign(static_cast<std::size_t>(loop_passes_) * n, kernels::GdnSlotView{});
  ple_.assign(n, nullptr);
  for (std::size_t s = 0; s < n; ++s) {
    const ModelState* st = slots[s];
    if (st == nullptr) continue;
    max_blocks_ = std::max(max_blocks_, st->max_blocks());
    for (int32_t c = 0; c < num_qsa_caches_; ++c) qsa_[std::size_t(c) * n + s] = qsa_view(*st, c);
    for (int32_t p = 0; p < loop_passes_; ++p) gdn_[std::size_t(p) * n + s] = gdn_view(*st, p);
    ple_[s] = st->ple_conv_state();
    if (st->has_dflash()) {
      if (dflash_.empty()) dflash_.assign(n, kernels::DflashSlotView{});
      for (int32_t l = 0; l < kernels::kDflashLayers; ++l) {
        dflash_[s].k_ring[l] = st->dflash_k_ring(l);
        dflash_[s].v_ring[l] = st->dflash_v_ring(l);
      }
    }
  }

  const std::size_t qsa_bytes = qsa_.size() * sizeof(kernels::QsaSlotView);
  const std::size_t gdn_bytes = gdn_.size() * sizeof(kernels::GdnSlotView);
  const std::size_t ple_bytes = ple_.size() * sizeof(__nv_bfloat16*);
  gdn_offset_ = (qsa_bytes + 255) & ~std::size_t(255);
  ple_offset_ = (gdn_offset_ + gdn_bytes + 255) & ~std::size_t(255);
  const std::size_t dflash_bytes = dflash_.size() * sizeof(kernels::DflashSlotView);
  dflash_offset_ = (ple_offset_ + ple_bytes + 255) & ~std::size_t(255);
  buffer_ = DeviceBuffer(dflash_offset_ + dflash_bytes);
  buffer_.fill(0);
  buffer_.copy_from_host(qsa_.data(), qsa_bytes, 0);
  buffer_.copy_from_host(gdn_.data(), gdn_bytes, gdn_offset_);
  buffer_.copy_from_host(ple_.data(), ple_bytes, ple_offset_);
  if (dflash_bytes > 0) buffer_.copy_from_host(dflash_.data(), dflash_bytes, dflash_offset_);
}

const kernels::QsaSlotView* BatchStateViews::qsa(int32_t cache) const {
  if (cache < 0 || cache >= num_qsa_caches_) {
    throw std::out_of_range("BatchStateViews::qsa: cache " + std::to_string(cache));
  }
  return static_cast<const kernels::QsaSlotView*>(buffer_.p) + std::size_t(cache) * slot_count_;
}

const kernels::GdnSlotView* BatchStateViews::gdn(int32_t pass) const {
  if (pass < 0 || pass >= loop_passes_) {
    throw std::out_of_range("BatchStateViews::gdn: pass " + std::to_string(pass));
  }
  return reinterpret_cast<const kernels::GdnSlotView*>(static_cast<const unsigned char*>(buffer_.p) +
                                                       gdn_offset_) +
         std::size_t(pass) * slot_count_;
}

__nv_bfloat16* const* BatchStateViews::ple() const {
  return reinterpret_cast<__nv_bfloat16* const*>(static_cast<const unsigned char*>(buffer_.p) +
                                                 ple_offset_);
}

const kernels::DflashSlotView* BatchStateViews::dflash() const {
  if (dflash_.empty()) return nullptr;
  return reinterpret_cast<const kernels::DflashSlotView*>(
      static_cast<const unsigned char*>(buffer_.p) + dflash_offset_);
}

}  // namespace qwengine::model
