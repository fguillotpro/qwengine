#include "io/ple_store.h"

#include <spdlog/spdlog.h>

#include <algorithm>
#include <cerrno>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>
#include <unordered_map>

#include "core/sysio.h"

namespace qwengine::io {
namespace {

std::uint64_t query_mem_available_bytes() { return sys::mem_available_bytes(); }

void pread_exact(int fd, void* dst, std::size_t bytes, std::uint64_t offset,
                 const std::string& label) {
    auto* out        = static_cast<std::uint8_t*>(dst);
    std::size_t done = 0;
    while (done < bytes) {
        const std::int64_t n = sys::pread(fd, out + done, bytes - done, offset + done);
        if (n < 0) {
            throw std::runtime_error("PleStore: pread failed on " + label + ": " +
                                     std::strerror(errno));
        }
        if (n == 0) {
            throw std::runtime_error("PleStore: unexpected EOF reading " + label);
        }
        done += static_cast<std::size_t>(n);
    }
}

}  // namespace

NgramHistory NgramHistory::advanced(const std::int32_t* tokens, int n, std::int32_t eos) const {
    if (n <= 0) return *this;
    if (n == 1) return NgramHistory{tokens[0], prev1 == eos ? eos : prev1};
    const std::int32_t p1 = tokens[n - 1];
    const std::int32_t p2 = tokens[n - 2];
    return NgramHistory{p1, p2};
}

void ngram_row_ids(const PleParams& p, const std::int32_t* tokens, int T,
                   const NgramHistory& history, std::uint64_t* out) {
    std::int32_t prev1    = history.prev1;
    std::int32_t prev2    = history.prev2;
    const std::int64_t m0 = p.multipliers[0];
    const std::int64_t m1 = p.multipliers[1];
    const std::int64_t m2 = p.multipliers[2];
    for (int t = 0; t < T; ++t) {
        const std::int32_t x0     = tokens[t];
        const std::int32_t h1     = prev1;
        const std::int32_t h2     = (prev1 == p.eos) ? p.eos : prev2;
        const std::int64_t mixed2 = (static_cast<std::int64_t>(x0) * m0) ^
                                    (static_cast<std::int64_t>(h1) * m1);
        const std::int64_t mixed3 = mixed2 ^ (static_cast<std::int64_t>(h2) * m2);
        std::uint64_t* row        = out + static_cast<std::size_t>(t) * kNgramHeads;
        for (int h = 0; h < kNgramHeadsPerOrder; ++h) {
            row[h] = static_cast<std::uint64_t>(mixed2 % p.head_sizes[h] + p.head_offsets[h]);
        }
        for (int h = kNgramHeadsPerOrder; h < kNgramHeads; ++h) {
            row[h] = static_cast<std::uint64_t>(mixed3 % p.head_sizes[h] + p.head_offsets[h]);
        }
        prev2 = prev1;
        prev1 = x0;
    }
}

PleStore::PleStore(const SafetensorsModel& model, std::int32_t eos) {
    constexpr const char* kPrefix = "model.language_model.layers.1.ple.ple_embedding.";
    params_.eos                   = eos;

    auto read_i64 = [&](const std::string& name, std::int64_t* dst, std::size_t count) {
        const auto ref = model.at(name);
        if (ref->dtype != "I64" || ref->bytes != count * sizeof(std::int64_t)) {
            throw std::runtime_error("PleStore: unexpected dtype/size for " + name);
        }
        ref.file->read(*ref.tensor, dst);
    };
    read_i64(std::string(kPrefix) + "layer_multipliers", params_.multipliers, 3);
    read_i64(std::string(kPrefix) + "ngram_heads_vocab_sizes", params_.head_sizes, kNgramHeads);
    read_i64(std::string(kPrefix) + "ngram_heads_offsets", params_.head_offsets, kNgramHeads);

    {
        const std::string ws_name = std::string(kPrefix) + "ngram_embedding.weight_scale";
        const auto ref            = model.at(ws_name);
        if (ref->dtype == "F32" && ref->bytes == sizeof(float)) {
            ref.file->read(*ref.tensor, &params_.weight_scale);
        } else if (ref->dtype == "BF16" && ref->bytes == sizeof(std::uint16_t)) {
            std::uint16_t bits = 0;
            ref.file->read(*ref.tensor, &bits);
            const std::uint32_t u = static_cast<std::uint32_t>(bits) << 16;
            std::memcpy(&params_.weight_scale, &u, sizeof(float));
        } else {
            throw std::runtime_error("PleStore: unexpected weight_scale dtype/size (" + ref->dtype +
                                     ")");
        }
    }

    // mmap every unique safetensors shard that holds ngram_embedding.shard_0..127.
    std::unordered_map<const SafetensorsFile*, const std::uint8_t*> file_map;
    shard_base_.resize(kNgramShards, nullptr);
    shard_locs_.resize(kNgramShards);
    try {
        for (int s = 0; s < kNgramShards; ++s) {
            const std::string name = std::string(kPrefix) + "ngram_embedding.shard_" +
                                     std::to_string(s) + ".weight";
            const auto ref = model.at(name);
            if (ref->dtype != "F8_E4M3" || ref->shape.size() != 2 ||
                ref->shape[1] != kNgramRowBytes) {
                throw std::runtime_error("PleStore: unexpected shard tensor " + name);
            }
            const auto rows = static_cast<std::uint64_t>(ref->shape[0]);
            if (s == 0) {
                params_.shard_rows = rows;
            } else if (rows != params_.shard_rows) {
                throw std::runtime_error("PleStore: unequal shard row count in " + name);
            }
            shard_locs_[std::size_t(s)] = ShardLocation{ref.file->path(), ref->offset, ref->bytes};
            auto it                     = file_map.find(ref.file);
            if (it == file_map.end()) {
                const std::size_t len = static_cast<std::size_t>(ref.file->file_size());
                void* addr = sys::map_read(ref.file->fd(), len);
                if (addr == nullptr) {
                    throw std::runtime_error("PleStore: mmap failed for " +
                                             ref.file->path().string() + ": " +
                                             sys::last_error_string());
                }
                sys::advise_random(addr, len);
                mappings_.push_back(MappedFile{ref.file->path(), addr, len});
                it = file_map.emplace(ref.file, static_cast<const std::uint8_t*>(addr)).first;
            }
            shard_base_[std::size_t(s)] = it->second + ref->offset;
        }
    } catch (...) {
        for (const auto& m : mappings_) {
            if (m.addr) sys::unmap(m.addr, m.length);
        }
        mappings_.clear();
        throw;
    }

    params_.total_rows = params_.shard_rows * kNgramShards;
    for (int h = 0; h < kNgramHeads; ++h) {
        if (params_.head_sizes[h] <= 0 || params_.head_offsets[h] < 0 ||
            static_cast<std::uint64_t>(params_.head_offsets[h] + params_.head_sizes[h]) >
                params_.total_rows) {
            throw std::runtime_error("PleStore: head range exceeds total PLE rows");
        }
    }
}

PleStore::~PleStore() {
    stop_prewarm();
    stop_gather_pool();
    release_host_mappings();
}

void PleStore::read_shard(int s, void* dst) const {
    if (s < 0 || s >= kNgramShards) {
        throw std::out_of_range("PleStore::read_shard: invalid shard index");
    }
    const ShardLocation& loc = shard_locs_[std::size_t(s)];
    const int fd             = sys::open_read(loc.path);
    if (fd < 0) {
        throw std::runtime_error("PleStore::read_shard: cannot open " + loc.path.string() + ": " +
                                 std::strerror(errno));
    }
    try {
        pread_exact(fd, dst, static_cast<std::size_t>(loc.bytes), loc.offset, loc.path.string());
    } catch (...) {
        sys::close_fd(fd);
        throw;
    }
    sys::close_fd(fd);
}

void PleStore::release_host_mappings() {
    stop_prewarm();
    for (const auto& m : mappings_) {
        if (m.addr) sys::unmap(m.addr, m.length);
    }
    mappings_.clear();
    std::fill(shard_base_.begin(), shard_base_.end(), nullptr);
}

void PleStore::start_background_prewarm() {
    if (mappings_.empty() || prewarm_thread_.joinable()) return;
    int force = -1;
    if (const char* env = std::getenv("QWENGINE_PLE_PREWARM")) {
        if (std::strcmp(env, "0") == 0) force = 0;
        else if (std::strcmp(env, "1") == 0) force = 1;
    }
    if (force == 0) return;

    const std::uint64_t need_bytes = table_bytes() + (8ULL << 30);
    const std::uint64_t avail      = query_mem_available_bytes();
    if (force != 1 && avail < need_bytes) {
        spdlog::info("PLE page-cache prewarm skipped (MemAvailable {:.1f} GiB < {:.1f} GiB)",
                     double(avail) / double(1ULL << 30), double(need_bytes) / double(1ULL << 30));
        return;
    }

    std::vector<std::pair<std::filesystem::path, std::size_t>> targets;
    targets.reserve(mappings_.size());
    for (const auto& m : mappings_) targets.emplace_back(m.path, m.length);

    prewarm_stop_.store(false, std::memory_order_relaxed);
    prewarm_thread_ = std::thread([this, targets = std::move(targets)] {
        constexpr std::size_t kBufBytes = 4ULL << 20;  // 4 MiB sequential chunks
        std::vector<std::uint8_t> buf(kBufBytes);
        for (const auto& [path, len] : targets) {
            if (prewarm_stop_.load(std::memory_order_relaxed)) return;
            const int fd = sys::open_read(path);
            if (fd < 0) continue;
            sys::advise_sequential(fd, len);
            std::size_t off = 0;
            while (off < len && !prewarm_stop_.load(std::memory_order_relaxed)) {
                const std::size_t want = std::min(kBufBytes, len - off);
                const std::int64_t n   = sys::pread(fd, buf.data(), want, off);
                if (n <= 0) break;
                off += static_cast<std::size_t>(n);
            }
            sys::close_fd(fd);
        }
    });
}

void PleStore::stop_prewarm() {
    prewarm_stop_.store(true, std::memory_order_relaxed);
    if (prewarm_thread_.joinable()) prewarm_thread_.join();
}

void PleStore::ensure_gather_pool() {
    if (!workers_.empty()) return;
    const unsigned hw       = std::thread::hardware_concurrency();
    const std::size_t count = std::clamp<std::size_t>(hw ? hw : 8U, 4U, 16U);
    pool_stop_              = false;
    workers_.reserve(count);
    for (std::size_t w = 0; w < count; ++w) {
        workers_.emplace_back([this, w, count] {
            std::uint64_t seen = 0;
            for (;;) {
                const std::uint64_t* ids = nullptr;
                std::uint8_t* staging    = nullptr;
                std::size_t total        = 0;
                {
                    std::unique_lock lock(pool_mu_);
                    pool_cv_.wait(lock, [&] { return pool_stop_ || job_gen_ != seen; });
                    if (pool_stop_) return;
                    seen    = job_gen_;
                    ids     = job_ids_;
                    staging = job_staging_;
                    total   = job_total_;
                }
                const std::size_t begin = (total * w) / count;
                const std::size_t end   = (total * (w + 1)) / count;
                gather_slice(ids, staging, begin, end);
                {
                    std::lock_guard lock(pool_mu_);
                    if (--workers_pending_ == 0) pool_done_cv_.notify_one();
                }
            }
        });
    }
}

void PleStore::stop_gather_pool() {
    if (workers_.empty()) return;
    {
        std::lock_guard lock(pool_mu_);
        pool_stop_ = true;
    }
    pool_cv_.notify_all();
    for (auto& t : workers_) {
        if (t.joinable()) t.join();
    }
    workers_.clear();
}

void PleStore::gather_slice(const std::uint64_t* ids, std::uint8_t* staging, std::size_t begin,
                            std::size_t end) const noexcept {
    constexpr std::size_t kPrefetchAhead = 8;
    const std::uint64_t sr               = params_.shard_rows;
    const auto row_ptr = [&](std::size_t i) -> const std::uint8_t* {
        const std::uint64_t row   = ids[i];
        const std::uint64_t shard = row / sr;
        const std::uint64_t local = row - shard * sr;
        return shard_base_[static_cast<std::size_t>(shard)] + local * kNgramRowBytes;
    };
    const std::size_t pre_end = std::min(end, begin + kPrefetchAhead);
    for (std::size_t i = begin; i < pre_end; ++i) {
        const std::uint8_t* p = row_ptr(i);
        QW_PREFETCH(p);
        QW_PREFETCH(p + 64);
    }
    for (std::size_t i = begin; i < end; ++i) {
        if (i + kPrefetchAhead < end) {
            const std::uint8_t* p = row_ptr(i + kPrefetchAhead);
            QW_PREFETCH(p);
            QW_PREFETCH(p + 64);
        }
        std::memcpy(staging + i * kNgramRowBytes, row_ptr(i), kNgramRowBytes);
    }
}

void PleStore::gather_tokens(const std::int32_t* tokens, int T, const NgramHistory& history,
                             std::uint8_t* staging) {
    if (T <= 0) return;
    constexpr int kStackMaxT     = 16;
    constexpr int kParallelMinT  = 64;
    std::uint64_t stack_ids[kStackMaxT * kNgramHeads];
    const std::uint8_t* stack_ptrs[kStackMaxT * kNgramHeads];
    std::vector<std::uint64_t> heap_ids;
    std::uint64_t* ids = stack_ids;
    const std::size_t n = static_cast<std::size_t>(T) * kNgramHeads;
    if (T > kStackMaxT) {
        heap_ids.resize(n);
        ids = heap_ids.data();
    }
    ngram_row_ids(params_, tokens, T, history, ids);
    const std::uint64_t sr = params_.shard_rows;
    if (T <= kStackMaxT) {
        for (std::size_t i = 0; i < n; ++i) {
            const std::uint64_t row   = ids[i];
            const std::uint64_t shard = row / sr;
            const std::uint64_t local = row - shard * sr;
            const std::uint8_t* src =
                shard_base_[static_cast<std::size_t>(shard)] + local * kNgramRowBytes;
            stack_ptrs[i] = src;
            QW_PREFETCH(src);
            QW_PREFETCH(src + 64);
        }
        for (std::size_t i = 0; i < n; ++i) {
            std::memcpy(staging + i * kNgramRowBytes, stack_ptrs[i], kNgramRowBytes);
        }
    } else if (T >= kParallelMinT) {
        ensure_gather_pool();
        {
            std::lock_guard lock(pool_mu_);
            job_ids_         = ids;
            job_staging_     = staging;
            job_total_       = n;
            workers_pending_ = workers_.size();
            ++job_gen_;
        }
        pool_cv_.notify_all();
        std::unique_lock lock(pool_mu_);
        pool_done_cv_.wait(lock, [&] { return workers_pending_ == 0; });
    } else {
        gather_slice(ids, staging, 0, n);
    }
    lookups_ += n;
}

}  // namespace qwengine::io
