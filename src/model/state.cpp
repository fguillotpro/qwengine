#include "model/state.h"

#include "core/device.h"
#include "core/model_dims.h"

#include <cuda.h>

#include <algorithm>
#include <cstdlib>
#include <limits>
#include <stdexcept>
#include <string>

namespace qwengine::model {
namespace {

constexpr std::size_t kAlign = 256;
constexpr int32_t kInitialMappedTokens = 4096;
constexpr int32_t kGrowStepTokens = 4096;
constexpr std::size_t align_up(std::size_t v) { return (v + kAlign - 1) / kAlign * kAlign; }
constexpr std::size_t align_up_to(std::size_t v, std::size_t a) { return (v + a - 1) / a * a; }

struct VmmApi {
  using FnDeviceGetAttr = CUresult(CUDAAPI*)(int*, CUdevice_attribute, CUdevice);
  using FnGetGran = CUresult(CUDAAPI*)(std::size_t*, const CUmemAllocationProp*,
                                       CUmemAllocationGranularity_flags);
  using FnAddrReserve = CUresult(CUDAAPI*)(CUdeviceptr*, std::size_t, std::size_t, CUdeviceptr,
                                           unsigned long long);
  using FnAddrFree = CUresult(CUDAAPI*)(CUdeviceptr, std::size_t);
  using FnMemCreate = CUresult(CUDAAPI*)(CUmemGenericAllocationHandle*, std::size_t,
                                         const CUmemAllocationProp*, unsigned long long);
  using FnMemRelease = CUresult(CUDAAPI*)(CUmemGenericAllocationHandle);
  using FnMemMap = CUresult(CUDAAPI*)(CUdeviceptr, std::size_t, std::size_t,
                                      CUmemGenericAllocationHandle, unsigned long long);
  using FnMemUnmap = CUresult(CUDAAPI*)(CUdeviceptr, std::size_t);
  using FnMemSetAccess = CUresult(CUDAAPI*)(CUdeviceptr, std::size_t, const CUmemAccessDesc*,
                                            std::size_t);
  using FnGetErrStr = CUresult(CUDAAPI*)(CUresult, const char**);

  FnDeviceGetAttr device_get_attr = nullptr;
  FnGetGran get_gran = nullptr;
  FnAddrReserve addr_reserve = nullptr;
  FnAddrFree addr_free = nullptr;
  FnMemCreate mem_create = nullptr;
  FnMemRelease mem_release = nullptr;
  FnMemMap mem_map = nullptr;
  FnMemUnmap mem_unmap = nullptr;
  FnMemSetAccess mem_set_access = nullptr;
  FnGetErrStr get_err_str = nullptr;
  bool loaded = false;

  template <typename Fn>
  static bool load_sym(const char* name, Fn& out) {
    void* ptr = nullptr;
#if defined(CUDART_VERSION) && CUDART_VERSION >= 12050
    const cudaError_t err =
        cudaGetDriverEntryPointByVersion(name, &ptr, 12000, cudaEnableDefault, nullptr);
#else
    const cudaError_t err = cudaGetDriverEntryPoint(name, &ptr, cudaEnableDefault, nullptr);
#endif
    if (err != cudaSuccess || ptr == nullptr) return false;
    out = reinterpret_cast<Fn>(ptr);
    return true;
  }

  static const VmmApi& get() {
    static const VmmApi api = [] {
      VmmApi a;
      a.loaded = load_sym("cuDeviceGetAttribute", a.device_get_attr) &&
                 load_sym("cuMemGetAllocationGranularity", a.get_gran) &&
                 load_sym("cuMemAddressReserve", a.addr_reserve) &&
                 load_sym("cuMemAddressFree", a.addr_free) &&
                 load_sym("cuMemCreate", a.mem_create) &&
                 load_sym("cuMemRelease", a.mem_release) &&
                 load_sym("cuMemMap", a.mem_map) &&
                 load_sym("cuMemUnmap", a.mem_unmap) &&
                 load_sym("cuMemSetAccess", a.mem_set_access);
      (void)load_sym("cuGetErrorString", a.get_err_str);
      return a;
    }();
    return api;
  }

  std::string err_msg(CUresult r) const {
    const char* s = nullptr;
    if (get_err_str && get_err_str(r, &s) == CUDA_SUCCESS && s != nullptr) return s;
    return "CUresult(" + std::to_string(int(r)) + ")";
  }
};

void mark_byte_range(std::vector<std::uint8_t>& chunks, std::size_t gran, std::size_t begin,
                     std::size_t end) {
  if (end <= begin) return;
  const std::size_t c0 = begin / gran;
  const std::size_t c1 = (end + gran - 1) / gran;
  const std::size_t lim = std::min(c1, chunks.size());
  for (std::size_t c = c0; c < lim; ++c) chunks[c] = 1;
}

std::size_t count_initial_vmm_bytes(std::size_t total_bytes, int32_t capacity,
                                    const std::vector<PositionRegion>& pos_regions,
                                    std::size_t gran) {
  const std::size_t va_size = align_up_to(total_bytes, gran);
  const std::size_t num_chunks = va_size / gran;
  std::vector<std::uint8_t> want(num_chunks, 0);
  std::size_t at = 0;
  for (const PositionRegion& r : pos_regions) {
    if (r.offset > at) mark_byte_range(want, gran, at, r.offset);
    at = std::max(at, r.offset + r.bytes);
  }
  if (total_bytes > at) mark_byte_range(want, gran, at, total_bytes);
  const std::size_t init_tok = std::size_t(std::min(capacity, kInitialMappedTokens));
  for (const PositionRegion& r : pos_regions) {
    const std::size_t nb = std::min(r.bytes, init_tok * r.bytes_per_token);
    if (nb > 0) mark_byte_range(want, gran, r.offset, r.offset + nb);
  }
  std::size_t count = 0;
  for (std::uint8_t v : want) count += v;
  return count * gran;
}

int32_t round_capacity(int32_t tokens) {
  if (tokens <= 0) throw std::invalid_argument("max_context must be positive");
  const int32_t page = kernels::kQsaKvPageTokens;
  if (tokens > std::numeric_limits<int32_t>::max() - (page - 1))
    throw std::invalid_argument("max_context exceeds the page-aligned position range");
  return (tokens + page - 1) / page * page;
}

struct Layout {
  int32_t loop_passes = 1;
  int32_t base_qsa = kQsaCaches;
  int32_t core_qsa_first = 0;
  int32_t core_qsa_count = 0;
  int32_t num_qsa = kQsaCaches;
  std::vector<std::size_t> gdn_pools, gdn_records;
  std::size_t gdn_control = 0;
  std::vector<std::size_t> kv, indexer;
  std::size_t ple = 0, dflash_ring = 0, dflash_ring_bytes = 0, total = 0;
  std::size_t dmtp_ring = 0, dmtp_ring_bytes = 0, dmtp_full_k = 0, dmtp_full_v = 0, dmtp_full_bytes = 0;
  std::size_t dmtp_full_scales = 0, dmtp_full_scale_bytes = 0;
  std::size_t gdn_pool_bytes = 0, gdn_rec_bytes = 0, kv_bytes = 0, indexer_bytes = 0;
};

Layout layout(const StateOptions& o) {
  const int32_t cap = round_capacity(o.max_context);
  if (o.loop_passes < 1 || o.loop_passes > 8) {
    throw std::invalid_argument("loop_passes must be in [1, 8]");
  }
  Layout l;
  l.loop_passes = o.loop_passes;
  l.base_qsa = o.has_mtp ? kQsaCaches : kMtpCache;
  if (l.loop_passes > 1) {
    if (o.loop_core_start <= dims::kPleLayer || o.loop_core_start >= o.loop_core_end ||
        o.loop_core_end > dims::kLayers) {
      throw std::invalid_argument("invalid loop core range in StateOptions");
    }
    int32_t first_q = -1;
    int32_t count_q = 0;
    for (int32_t lid = o.loop_core_start; lid < o.loop_core_end; ++lid) {
      if (dims::is_qsa_layer(lid)) {
        if (first_q < 0) first_q = dims::qsa_index(lid);
        ++count_q;
      }
    }
    l.core_qsa_first = first_q < 0 ? 0 : first_q;
    l.core_qsa_count = count_q;
  }
  l.num_qsa = l.base_qsa + (l.loop_passes - 1) * l.core_qsa_count;
  l.gdn_pools.resize(std::size_t(l.loop_passes));
  l.gdn_records.resize(std::size_t(l.loop_passes));
  l.kv.resize(std::size_t(l.num_qsa));
  l.indexer.resize(std::size_t(l.num_qsa));

  std::size_t off = 0;
  l.gdn_pool_bytes = kernels::gdn_state_pool_bytes(1);
  l.gdn_rec_bytes = kernels::gdn_records_bytes();
  for (int32_t p = 0; p < l.loop_passes; ++p) {
    l.gdn_pools[std::size_t(p)] = off;   off = align_up(off + l.gdn_pool_bytes);
    l.gdn_records[std::size_t(p)] = off; off = align_up(off + l.gdn_rec_bytes);
  }
  l.gdn_control = off; off = align_up(off + sizeof(kernels::GdnStepControl));
  l.kv_bytes = kernels::qsa_kv_layer_bytes(o.kv_format, cap);
  l.indexer_bytes = kernels::indexer_state_bytes(cap, o.idx_keys);
  for (int i = 0; i < l.num_qsa; ++i) {
    l.kv[std::size_t(i)] = off;      off = align_up(off + l.kv_bytes);
    l.indexer[std::size_t(i)] = off; off = align_up(off + l.indexer_bytes);
  }
  l.ple = off; off = align_up(off + std::size_t(dims::kPleConvState) * dims::kStreamHidden * 2);
  if (o.has_dflash) {
    const std::size_t layer_kv_bytes =
        std::size_t(kernels::kDflashRingCapacity) * kernels::kDflashKvDim * sizeof(__nv_bfloat16);
    l.dflash_ring = off;
    l.dflash_ring_bytes = std::size_t(kernels::kDflashLayers) * 2 * layer_kv_bytes;
    off = align_up(off + l.dflash_ring_bytes);
  }
  if (o.has_dmtp) {
    constexpr std::size_t row = std::size_t(kernels::kDmtpKvDim) * sizeof(__nv_bfloat16);  // 1 KiB
    l.dmtp_ring = off;
    l.dmtp_ring_bytes = std::size_t(kernels::kDmtpLayers - 1) * 2 * kernels::kDmtpRing * row;
    off = align_up(off + l.dmtp_ring_bytes);
    // Position-addressed full-attention planes last, so position_regions stays in address order.
    // FP8: one E4M3 byte per element, plus FP32 scales [cap][4] (k0 k1 v0 v1).
    l.dmtp_full_bytes = std::size_t(cap) * (o.dmtp_fp8 ? std::size_t(kernels::kDmtpKvDim) : row);
    l.dmtp_full_k = off; off = align_up(off + l.dmtp_full_bytes);
    l.dmtp_full_v = off; off = align_up(off + l.dmtp_full_bytes);
    if (o.dmtp_fp8) {
      l.dmtp_full_scale_bytes = std::size_t(cap) * 4 * sizeof(float);
      l.dmtp_full_scales = off; off = align_up(off + l.dmtp_full_scale_bytes);
    }
  }
  l.total = off;
  return l;
}

}  // namespace

struct ModelState::VmmBacking {
  struct Mapping {
    CUdeviceptr ptr = 0;
    std::size_t bytes = 0;
    CUmemGenericAllocationHandle handle = 0;
  };

  CUdeviceptr va_base = 0;
  std::size_t va_size = 0;
  std::size_t gran = 0;
  CUmemAllocationProp prop{};
  CUmemAccessDesc access{};
  std::vector<std::uint8_t> chunk_mapped;
  std::vector<Mapping> mappings;
  std::size_t initial_mappings = 0;  // mappings made at creation (never released)
  std::size_t mapped_bytes = 0;

  ~VmmBacking() {
    const VmmApi& api = VmmApi::get();
    if (!api.loaded) return;
    for (const Mapping& m : mappings) {
      if (m.ptr) (void)api.mem_unmap(m.ptr, m.bytes);
      if (m.handle) (void)api.mem_release(m.handle);
    }
    if (va_base) (void)api.addr_free(va_base, va_size);
  }

  void commit_chunks(const std::vector<std::uint8_t>& want, bool zero_mapped,
                     const char* context_label) {
    const VmmApi& api = VmmApi::get();
    std::vector<Mapping> added;
    std::vector<std::pair<std::size_t, std::size_t>> added_runs;
    try {
      const std::size_t n = chunk_mapped.size();
      std::size_t c = 0;
      while (c < n) {
        if (!want[c] || chunk_mapped[c]) {
          ++c;
          continue;
        }
        const std::size_t r0 = c;
        while (c < n && want[c] && !chunk_mapped[c]) ++c;
        const std::size_t run_bytes = (c - r0) * gran;
        const CUdeviceptr ptr = va_base + r0 * gran;
        CUmemGenericAllocationHandle handle = 0;
        CUresult cr = api.mem_create(&handle, run_bytes, &prop, 0);
        if (cr != CUDA_SUCCESS) {
          throw std::runtime_error(std::string(context_label) + ": cuMemCreate(" +
                                   std::to_string(run_bytes) + " B) failed: " + api.err_msg(cr));
        }
        cr = api.mem_map(ptr, run_bytes, 0, handle, 0);
        if (cr != CUDA_SUCCESS) {
          (void)api.mem_release(handle);
          throw std::runtime_error(std::string(context_label) + ": cuMemMap failed: " +
                                   api.err_msg(cr));
        }
        added.push_back({ptr, run_bytes, handle});
        added_runs.push_back({r0, c});
        cr = api.mem_set_access(ptr, run_bytes, &access, 1);
        if (cr != CUDA_SUCCESS) {
          throw std::runtime_error(std::string(context_label) + ": cuMemSetAccess failed: " +
                                   api.err_msg(cr));
        }
        if (zero_mapped) {
          CUDA_CHECK(cudaMemset(reinterpret_cast<void*>(ptr), 0, run_bytes));
        }
      }
    } catch (...) {
      for (const Mapping& m : added) {
        (void)api.mem_unmap(m.ptr, m.bytes);
        (void)api.mem_release(m.handle);
      }
      throw;
    }
    for (const Mapping& m : added) {
      mappings.push_back(m);
      mapped_bytes += m.bytes;
    }
    for (const auto& [r0, r1] : added_runs) {
      for (std::size_t c = r0; c < r1; ++c) chunk_mapped[c] = 1;
    }
  }

  static std::unique_ptr<VmmBacking> try_create(std::size_t total_bytes, int32_t capacity,
                                                const std::vector<PositionRegion>& pos_regions,
                                                int32_t init_tokens) {
    const VmmApi& api = VmmApi::get();
    if (!api.loaded) return nullptr;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) return nullptr;
    // Ensure primary context is active before driver queries.
    if (cudaFree(nullptr) != cudaSuccess) return nullptr;
    int vmm_supported = 0;
    if (api.device_get_attr(&vmm_supported, CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED,
                            dev) != CUDA_SUCCESS ||
        !vmm_supported) {
      return nullptr;
    }
    auto b = std::make_unique<VmmBacking>();
    b->prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    b->prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    b->prop.location.id = dev;
    if (api.get_gran(&b->gran, &b->prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM) != CUDA_SUCCESS ||
        b->gran == 0) {
      return nullptr;
    }
    b->access.location = b->prop.location;
    b->access.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
    b->va_size = align_up_to(total_bytes, b->gran);
    if (api.addr_reserve(&b->va_base, b->va_size, b->gran, 0, 0) != CUDA_SUCCESS ||
        b->va_base == 0) {
      return nullptr;
    }
    const std::size_t num_chunks = b->va_size / b->gran;
    b->chunk_mapped.assign(num_chunks, 0);
    std::vector<std::uint8_t> want(num_chunks, 0);
    std::size_t at = 0;
    for (const PositionRegion& r : pos_regions) {
      if (r.offset > at) mark_byte_range(want, b->gran, at, r.offset);
      at = std::max(at, r.offset + r.bytes);
    }
    if (total_bytes > at) mark_byte_range(want, b->gran, at, total_bytes);
    const std::size_t init_page_tok = std::size_t(round_capacity(std::min(capacity, init_tokens)));
    for (const PositionRegion& r : pos_regions) {
      const std::size_t nb = std::min(r.bytes, init_page_tok * r.bytes_per_token);
      if (nb > 0) mark_byte_range(want, b->gran, r.offset, r.offset + nb);
    }
    b->commit_chunks(want, /*zero_mapped=*/true, "ModelState VMM init");
    b->initial_mappings = b->mappings.size();
    return b;
  }

  // Bytes ensure_position_tokens(pos_regions, page_tokens) would map.
  std::size_t unmapped_bytes(const std::vector<PositionRegion>& pos_regions,
                             std::size_t page_tokens) const {
    std::vector<std::uint8_t> want(chunk_mapped.size(), 0);
    std::size_t chunks = 0;
    for (const PositionRegion& r : pos_regions) {
      const std::size_t nb = std::min(r.bytes, page_tokens * r.bytes_per_token);
      if (nb == 0) continue;
      const std::size_t c0 = r.offset / gran;
      const std::size_t c1 = std::min((r.offset + nb + gran - 1) / gran, chunk_mapped.size());
      for (std::size_t c = c0; c < c1; ++c) {
        if (!chunk_mapped[c] && !want[c]) {
          want[c] = 1;
          ++chunks;
        }
      }
    }
    return chunks * gran;
  }

  // Unmaps and releases every mapping made after creation; returns the bytes released.
  std::size_t release_grown() {
    const VmmApi& api = VmmApi::get();
    std::size_t freed = 0;
    for (std::size_t i = initial_mappings; i < mappings.size(); ++i) {
      const Mapping& m = mappings[i];
      (void)api.mem_unmap(m.ptr, m.bytes);
      (void)api.mem_release(m.handle);
      const std::size_t c0 = std::size_t(m.ptr - va_base) / gran;
      const std::size_t c1 = std::min(c0 + m.bytes / gran, chunk_mapped.size());
      for (std::size_t c = c0; c < c1; ++c) chunk_mapped[c] = 0;
      freed += m.bytes;
    }
    mappings.resize(initial_mappings);
    mapped_bytes -= freed;
    return freed;
  }

  void ensure_position_tokens(const std::vector<PositionRegion>& pos_regions,
                              std::size_t page_tokens) {
    std::vector<std::uint8_t> want(chunk_mapped.size(), 0);
    bool any_new = false;
    for (const PositionRegion& r : pos_regions) {
      const std::size_t nb = std::min(r.bytes, page_tokens * r.bytes_per_token);
      if (nb == 0) continue;
      const std::size_t c0 = r.offset / gran;
      const std::size_t c1 = std::min((r.offset + nb + gran - 1) / gran, chunk_mapped.size());
      for (std::size_t c = c0; c < c1; ++c) {
        if (!chunk_mapped[c]) {
          want[c] = 1;
          any_new = true;
        }
      }
    }
    if (any_new) {
      commit_chunks(want, /*zero_mapped=*/false, "ModelState VMM grow");
    }
  }
};

std::size_t ModelState::device_bytes(const StateOptions& options) { return layout(options).total; }

std::size_t ModelState::initial_device_bytes(const StateOptions& options) {
  const Layout l = layout(options);
  const int32_t cap = round_capacity(options.max_context);
  if (cap <= kInitialMappedTokens) return l.total;
  constexpr std::size_t kTypicalVmmGran = 2ull << 20;
  return std::min(l.total, count_initial_vmm_bytes(l.total, cap, position_regions(options),
                                                   kTypicalVmmGran));
}

std::vector<PositionRegion> ModelState::position_regions(const StateOptions& options) {
  const Layout l = layout(options);
  const int32_t cap = round_capacity(options.max_context);
  const auto planes = kernels::qsa_kv_planes(options.kv_format, cap);
  std::vector<PositionRegion> regions;
  for (int i = 0; i < l.num_qsa; ++i) {
    for (const auto& p : planes)
      if (p.bytes) regions.push_back({l.kv[std::size_t(i)] + p.offset, p.bytes, p.bytes / std::size_t(cap)});
    // Block keys: one 128-wide bf16 (E4M3, NVFP4) key per 4 tokens, after the 16-entry raw-key
    // ring (NVFP4: 1152-byte groups of 16 keys, i.e. per 64-token page).
    const std::size_t keys = std::size_t(cap / 4) * kernels::indexer_key_bytes(options.idx_keys);
    regions.push_back({l.indexer[std::size_t(i)] + align_up(16 * 128 * 2), keys, keys / std::size_t(cap)});
  }
  if (options.has_dmtp) {
    const std::size_t per_token = l.dmtp_full_bytes / std::size_t(cap);
    regions.push_back({l.dmtp_full_k, l.dmtp_full_bytes, per_token});
    regions.push_back({l.dmtp_full_v, l.dmtp_full_bytes, per_token});
    if (options.dmtp_fp8) regions.push_back({l.dmtp_full_scales, l.dmtp_full_scale_bytes, 4 * sizeof(float)});
  }
  return regions;
}

ModelState::ModelState(const StateOptions& options, void* memory)
    : options_(options), capacity_(round_capacity(options.max_context)) {
  const Layout l = layout(options);
  bytes_ = l.total;
  pos_regions_ = position_regions(options);
  if (memory) {
    base_ = static_cast<unsigned char*>(memory);
    mapped_tokens_ = capacity_;
    initial_tokens_ = capacity_;
    mapped_bytes_ = bytes_;
  } else {
    bool use_vmm = capacity_ > kInitialMappedTokens;
    if (const char* env = std::getenv("QWENGINE_KV_VMM")) {
      if (std::atoi(env) == 0) use_vmm = false;
    }
    if (use_vmm) {
      const int32_t init_tok = std::min(capacity_, kInitialMappedTokens);
      vmm_ = VmmBacking::try_create(l.total, capacity_, pos_regions_, init_tok);
      if (vmm_) {
        base_ = reinterpret_cast<unsigned char*>(vmm_->va_base);
        mapped_tokens_ = init_tok;
        initial_tokens_ = init_tok;
        mapped_bytes_ = vmm_->mapped_bytes;
      }
    }
    if (!vmm_) {
      buffer_ = DeviceBuffer(l.total);
      buffer_.fill(0);
      base_ = static_cast<unsigned char*>(buffer_.p);
      mapped_tokens_ = capacity_;
      initial_tokens_ = capacity_;
      mapped_bytes_ = bytes_;
    }
  }
  auto* base = base_;
  loop_passes_ = l.loop_passes;
  base_qsa_caches_ = l.base_qsa;
  core_qsa_first_ = l.core_qsa_first;
  core_qsa_count_ = l.core_qsa_count;
  gdn_pool_bytes_ = l.gdn_pool_bytes;
  gdn_pools_.resize(std::size_t(l.loop_passes));
  gdn_records_.resize(std::size_t(l.loop_passes));
  for (int32_t p = 0; p < l.loop_passes; ++p) {
    gdn_pools_[std::size_t(p)] =
        kernels::gdn_state_pool_bind(base + l.gdn_pools[std::size_t(p)], l.gdn_pool_bytes, 1);
    gdn_records_[std::size_t(p)] =
        kernels::gdn_records_bind(base + l.gdn_records[std::size_t(p)], l.gdn_rec_bytes);
  }
  gdn_control_ = reinterpret_cast<kernels::GdnStepControl*>(base + l.gdn_control);
  num_qsa_caches_ = l.num_qsa;
  qsa_.resize(std::size_t(l.num_qsa));
  for (int i = 0; i < l.num_qsa; ++i) {
    QsaLayerState& q = qsa_[std::size_t(i)];
    q.kv = kernels::qsa_kv_cache_view(options.kv_format, base + l.kv[std::size_t(i)], capacity_);
    auto* ix = base + l.indexer[std::size_t(i)];
    q.ring = reinterpret_cast<__nv_bfloat16*>(ix);
    q.block_keys = reinterpret_cast<__nv_bfloat16*>(ix + align_up(16 * 128 * 2));
    q.idx_keys = options.idx_keys;
    const std::size_t key_bytes = kernels::indexer_key_bytes(options.idx_keys);
    if (align_up(16 * 128 * 2) + std::size_t(capacity_ / 4) * key_bytes > l.indexer_bytes)
      throw std::logic_error("indexer state layout does not fit indexer_state_bytes");
  }
  ple_state_ = reinterpret_cast<__nv_bfloat16*>(base + l.ple);
  if (options.has_dflash) {
    dflash_ring_base_ = base + l.dflash_ring;
    dflash_ring_bytes_ = l.dflash_ring_bytes;
    const std::size_t elems =
        std::size_t(kernels::kDflashRingCapacity) * kernels::kDflashKvDim;
    auto* p = reinterpret_cast<__nv_bfloat16*>(dflash_ring_base_);
    for (int i = 0; i < kernels::kDflashLayers; ++i) {
      dflash_k_[std::size_t(i)] = p;
      p += elems;
      dflash_v_[std::size_t(i)] = p;
      p += elems;
    }
  }
  if (options.has_dmtp) {
    dmtp_ring_base_ = base + l.dmtp_ring;
    dmtp_ring_bytes_ = l.dmtp_ring_bytes;
    const std::size_t elems = std::size_t(kernels::kDmtpRing) * kernels::kDmtpKvDim;
    auto* p = reinterpret_cast<__nv_bfloat16*>(dmtp_ring_base_);
    for (int i = 0; i + 1 < kernels::kDmtpLayers; ++i) {
      dmtp_k_[std::size_t(i)] = p;
      p += elems;
      dmtp_v_[std::size_t(i)] = p;
      p += elems;
    }
    dmtp_k_[kernels::kDmtpLayers - 1] = reinterpret_cast<__nv_bfloat16*>(base + l.dmtp_full_k);
    dmtp_v_[kernels::kDmtpLayers - 1] = reinterpret_cast<__nv_bfloat16*>(base + l.dmtp_full_v);
    if (options.dmtp_fp8) dmtp_full_scales_ = reinterpret_cast<float*>(base + l.dmtp_full_scales);
  }
}

ModelState::~ModelState() = default;

void ModelState::grow_capacity(int32_t needed_tokens) {
  if (needed_tokens <= mapped_tokens_) return;
  if (needed_tokens > capacity_) {
    throw std::length_error("ModelState::ensure_capacity: requested " +
                            std::to_string(needed_tokens) + " exceeds capacity " +
                            std::to_string(capacity_));
  }
  if (!vmm_) {
    mapped_tokens_ = capacity_;
    return;
  }
  const int32_t target =
      std::min(capacity_, ((needed_tokens + kGrowStepTokens - 1) / kGrowStepTokens) * kGrowStepTokens);
  const std::size_t page_tok = std::size_t(round_capacity(target));
  vmm_->ensure_position_tokens(pos_regions_, page_tok);
  mapped_tokens_ = target;
  mapped_bytes_ = vmm_->mapped_bytes;
}

std::size_t ModelState::growth_bytes(int32_t needed_tokens) const {
  if (!vmm_ || needed_tokens <= mapped_tokens_) return 0;
  const int32_t need = std::min(capacity_, needed_tokens);
  const int32_t target =
      std::min(capacity_, ((need + kGrowStepTokens - 1) / kGrowStepTokens) * kGrowStepTokens);
  return vmm_->unmapped_bytes(pos_regions_, std::size_t(round_capacity(target)));
}

std::size_t ModelState::release_growth() {
  if (!vmm_ || mapped_tokens_ <= initial_tokens_) return 0;
  CUDA_CHECK(cudaDeviceSynchronize());
  const std::size_t freed = vmm_->release_grown();
  mapped_tokens_ = initial_tokens_;
  mapped_bytes_  = vmm_->mapped_bytes;
  return freed;
}

std::size_t ModelState::spill_bytes(int32_t from, int32_t to) const {
  std::size_t total = 0;
  for (const PositionRegion& r : pos_regions_) {
    const std::size_t lo = r.bytes_below(from);
    const std::size_t hi = r.bytes_below(to);
    if (hi > lo) total += hi - lo;
  }
  return total;
}

void ModelState::spill_positions(KvSpill& out, int32_t from, int32_t to) const {
  to = std::min(to, capacity_);
  if (from < 0 || from % kernels::kQsaKvPageTokens != 0 || to <= from || to > mapped_tokens_) {
    throw std::invalid_argument("ModelState::spill_positions: invalid range");
  }
  // Built in a temporary: `out` changes only once every copy succeeded.
  KvSpill tmp;
  tmp.data.resize(spill_bytes(from, to));
  CUDA_CHECK(cudaDeviceSynchronize());
  unsigned char* dst = tmp.data.data();
  for (const PositionRegion& r : pos_regions_) {
    const std::size_t lo = r.bytes_below(from);
    const std::size_t hi = r.bytes_below(to);
    if (hi <= lo) continue;
    CUDA_CHECK(cudaMemcpy(dst, base_ + r.offset + lo, hi - lo, cudaMemcpyDeviceToHost));
    dst += hi - lo;
  }
  tmp.from = from;
  tmp.to = to;
  out = std::move(tmp);
}

void ModelState::unspill_positions(const KvSpill& spill, int32_t to) {
  to = std::min(to, spill.to);
  if (to <= spill.from || spill.empty()) return;
  ensure_capacity(to);
  CUDA_CHECK(cudaDeviceSynchronize());
  const unsigned char* src = spill.data.data();
  for (const PositionRegion& r : pos_regions_) {
    const std::size_t lo = r.bytes_below(spill.from);
    const std::size_t hi = r.bytes_below(to);
    const std::size_t end = r.bytes_below(spill.to);
    if (hi > lo) CUDA_CHECK(cudaMemcpy(base_ + r.offset + lo, src, hi - lo, cudaMemcpyHostToDevice));
    if (end > lo) src += end - lo;
  }
  // Pageable host-to-device copies may return before the DMA finishes.
  CUDA_CHECK(cudaDeviceSynchronize());
}

void ModelState::reset(cudaStream_t stream) {
  std::size_t at = 0;
  for (const PositionRegion& r : pos_regions_) {
    if (r.offset > at) CUDA_CHECK(cudaMemsetAsync(base_ + at, 0, r.offset - at, stream));
    at = std::max(at, r.offset + r.bytes);
  }
  if (bytes_ > at) CUDA_CHECK(cudaMemsetAsync(base_ + at, 0, bytes_ - at, stream));
  const kernels::GdnStepControl control{0, 0, 0, 0};
  CUDA_CHECK(cudaMemcpyAsync(gdn_control_, &control, sizeof(control), cudaMemcpyHostToDevice, stream));
  CUDA_CHECK(cudaStreamSynchronize(stream));
}

float* ModelState::gdn_recurrent(int32_t gdn_layer, int32_t pass) const {
  return kernels::gdn_recurrent_state(gdn_pools_.at(std::size_t(pass)), 0, gdn_layer);
}

__nv_bfloat16* ModelState::gdn_conv(int32_t gdn_layer, int32_t pass) const {
  return kernels::gdn_conv_state(gdn_pools_.at(std::size_t(pass)), 0, gdn_layer);
}

int32_t ModelState::qsa_cache_index(int32_t layer, int32_t pass) const {
  const int32_t qidx = dims::qsa_index(layer);
  if (pass == 0) return qidx;
  if (pass < 0 || pass >= loop_passes_ || layer < options_.loop_core_start ||
      layer >= options_.loop_core_end || !dims::is_qsa_layer(layer)) {
    throw std::out_of_range("qsa_cache_index: invalid layer/pass");
  }
  return base_qsa_caches_ + (pass - 1) * core_qsa_count_ + (qidx - core_qsa_first_);
}

std::vector<ModelState::Region> ModelState::snapshot_regions() const {
  std::vector<Region> r;
  r.reserve(std::size_t(2 * loop_passes_ + 1 + num_qsa_caches_ + (options_.has_dflash ? 1 : 0)));
  for (int32_t p = 0; p < loop_passes_; ++p) {
    r.push_back({gdn_pools_[std::size_t(p)].recurrent, kernels::gdn_state_slot_recurrent_bytes()});
    r.push_back({gdn_pools_[std::size_t(p)].conv, kernels::gdn_state_slot_conv_bytes()});
  }
  r.push_back({ple_state_, std::size_t(dims::kPleConvState) * dims::kStreamHidden * 2});
  for (int i = 0; i < num_qsa_caches_; ++i) {
    r.push_back({qsa_[std::size_t(i)].ring, 16 * 128 * 2});
  }
  if (options_.has_dflash && dflash_ring_bytes_ > 0) {
    r.push_back({dflash_ring_base_, dflash_ring_bytes_});
  }
  if (options_.has_dmtp && dmtp_ring_bytes_ > 0) {
    r.push_back({dmtp_ring_base_, dmtp_ring_bytes_});
  }
  return r;
}

}  // namespace qwengine::model
