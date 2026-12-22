#include "io/ple_store.h"

#include <spdlog/spdlog.h>

#include <algorithm>
#include <array>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <stdexcept>
#include <string>
#include <unordered_map>

#include "core/sysio.h"
#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif

namespace qwengine::io {
namespace {

struct Fp8E4M3Luts {
    std::array<float, 256> fval{};
    std::array<float, 128> inv_step{};

    Fp8E4M3Luts() {
        for (int b = 0; b < 256; ++b) {
            const int sign = (b >> 7) & 1;
            const int exp  = (b >> 3) & 0xF;
            const int man  = b & 0x7;
            float v        = 0.0f;
            if (exp == 15 && man == 7) {
                v = 0.0f;  // OCP E4M3 NaN -> 0
            } else if (exp == 0) {
                v = std::ldexp(static_cast<float>(man), -9);
            } else {
                v = std::ldexp(static_cast<float>(8 + man), exp - 10);
            }
            fval[static_cast<std::size_t>(b)] = sign ? -v : v;
        }
        inv_step[0] = 0.0f;
        for (int a = 1; a < 127; ++a) {
            inv_step[static_cast<std::size_t>(a)] = 7.5f / fval[static_cast<std::size_t>(a)];
        }
        inv_step[127] = 0.0f;
    }
};

const Fp8E4M3Luts& fp8_luts() {
    static const Fp8E4M3Luts kLuts;
    return kLuts;
}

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

void quantize_ple_row_fp8_to_int4(const std::uint8_t* src_fp8, std::uint8_t* dst_int4) noexcept {
    const auto& luts     = fp8_luts();
    std::uint8_t* scales = dst_int4 + 64;
    for (int g = 0; g < 8; ++g) {
        const std::uint8_t* s = src_fp8 + g * 16;
        std::uint8_t amax_u7  = 0;
        for (int j = 0; j < 16; ++j) {
            const std::uint8_t u = s[j] & 0x7Fu;
            if (u != 0x7Fu && u > amax_u7) amax_u7 = u;
        }
        scales[g]       = amax_u7;
        const float inv = luts.inv_step[amax_u7];
        std::uint8_t* d = dst_int4 + g * 8;
        if (amax_u7 == 0) {
            std::memset(d, 0x88, 8);
            continue;
        }
        for (int j = 0; j < 8; ++j) {
            int q0 = static_cast<int>(std::floor(luts.fval[s[2 * j + 0]] * inv));
            int q1 = static_cast<int>(std::floor(luts.fval[s[2 * j + 1]] * inv));
            q0     = q0 < -8 ? -8 : (q0 > 7 ? 7 : q0);
            q1     = q1 < -8 ? -8 : (q1 > 7 ? 7 : q1);
            d[j]   = static_cast<std::uint8_t>((q0 + 8) | ((q1 + 8) << 4));
        }
    }
}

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

PleStore::PleStore(const SafetensorsModel& model, std::int32_t eos, bool allow_int4) {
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

    const char* int4_env = std::getenv("QWENGINE_PLE_INT4");
    int4_                = allow_int4 && (int4_env != nullptr && std::atoi(int4_env) != 0);
    row_bytes_           = int4_ ? kNgramInt4RowBytes : kNgramRowBytes;

    // Record every shard location; mmap unique safetensors files unless opt-in INT4 resident mode
    // is enabled (QWENGINE_PLE_INT4=1 packs all 128 shards into 10.73 GiB anonymous RAM).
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
            if (!int4_) {
                auto it = file_map.find(ref.file);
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
        }
        params_.total_rows = params_.shard_rows * kNgramShards;
#if defined(__SIZEOF_INT128__)
        if (params_.shard_rows > 0) {
            shard_rcp_ = static_cast<std::uint64_t>((static_cast<unsigned __int128>(1) << 64) /
                                                    params_.shard_rows);
        }
#endif
        if (int4_) load_resident_int4();
        else {
            mappings_resident_.store(all_mappings_resident(), std::memory_order_relaxed);
            next_residency_check_ = 262144;
        }
    } catch (...) {
        release_host_mappings();
        throw;
    }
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

void PleStore::load_resident_int4() {
    const auto t0                       = std::chrono::steady_clock::now();
    const std::uint64_t dst_shard_bytes = params_.shard_rows * kNgramInt4RowBytes;
    const std::size_t total             = static_cast<std::size_t>(dst_shard_bytes * kNgramShards);
    const std::uint64_t avail           = query_mem_available_bytes();
    const std::uint64_t need            = static_cast<std::uint64_t>(total) + (2ULL << 30);
    if (avail > 0 && avail < need) {
        throw std::runtime_error(
            "PleStore: QWENGINE_PLE_INT4=1 needs ~" +
            std::to_string((need + (1ULL << 29)) >> 30) + " GiB available RAM (" +
            std::to_string(avail >> 30) + " GiB available); unset QWENGINE_PLE_INT4 to use mmap");
    }
    constexpr std::size_t kHugePageBytes = 2ULL << 20;
    const std::size_t alloc_bytes =
        (total + kHugePageBytes - 1) & ~(kHugePageBytes - 1);
    void* buf = sys::alloc_aligned_region(alloc_bytes, kHugePageBytes);
    (void)sys::advise_hugepage(buf, alloc_bytes);
    resident_buf_   = buf;
    resident_bytes_ = alloc_bytes;
    auto* base      = static_cast<std::uint8_t*>(buf);
    for (int s = 0; s < kNgramShards; ++s) {
        shard_base_[std::size_t(s)] = base + static_cast<std::size_t>(s) * dst_shard_bytes;
    }

    const unsigned hw = std::thread::hardware_concurrency();
    const std::size_t n_threads = std::clamp<std::size_t>(hw ? hw : 8U, 4U, 16U);
    std::atomic<int> next_shard{0};
    std::mutex err_mu;
    std::exception_ptr err;
    std::vector<std::thread> threads;
    threads.reserve(n_threads);
    for (std::size_t t = 0; t < n_threads; ++t) {
        threads.emplace_back([&] {
            constexpr std::size_t kChunkRows = 32768;  // 4 MiB FP8 source per read
            std::vector<std::uint8_t> chunk(kChunkRows * kNgramRowBytes);
            try {
                for (;;) {
                    const int s = next_shard.fetch_add(1, std::memory_order_relaxed);
                    if (s >= kNgramShards) return;
                    const ShardLocation& loc = shard_locs_[std::size_t(s)];
                    const int fd             = sys::open_read(loc.path);
                    if (fd < 0) {
                        throw std::runtime_error("PleStore: cannot open " + loc.path.string() +
                                                 ": " + std::strerror(errno));
                    }
                    try {
                        auto* dst = base + static_cast<std::size_t>(s) * dst_shard_bytes;
                        for (std::uint64_t r = 0; r < params_.shard_rows; r += kChunkRows) {
                            const std::size_t cnt = static_cast<std::size_t>(
                                std::min<std::uint64_t>(kChunkRows, params_.shard_rows - r));
                            pread_exact(fd, chunk.data(), cnt * kNgramRowBytes,
                                        loc.offset + r * kNgramRowBytes, loc.path.string());
                            for (std::size_t i = 0; i < cnt; ++i) {
                                quantize_ple_row_fp8_to_int4(
                                    chunk.data() + i * kNgramRowBytes,
                                    dst + (r + i) * kNgramInt4RowBytes);
                            }
                        }
                        sys::advise_dontneed(fd, loc.offset, loc.bytes);
                    } catch (...) {
                        sys::close_fd(fd);
                        throw;
                    }
                    sys::close_fd(fd);
                }
            } catch (...) {
                std::lock_guard lock(err_mu);
                if (!err) err = std::current_exception();
            }
        });
    }
    for (auto& th : threads) th.join();
    if (err) std::rethrow_exception(err);

    const double secs =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    spdlog::info("loaded resident INT4 PLE table ({:.2f} GiB in {:.2f} s, {:.1f} GiB/s FP8 read)",
                 double(total) / double(1ULL << 30), secs,
                 (double(table_bytes()) / double(1ULL << 30)) / std::max(secs, 1e-6));
}

void PleStore::release_host_mappings() {
    stop_prewarm();
    for (const auto& m : mappings_) {
        if (m.addr) sys::unmap(m.addr, m.length);
    }
    mappings_.clear();
    if (resident_buf_) {
        sys::free_aligned_region(resident_buf_, resident_bytes_);
    }
    resident_buf_   = nullptr;
    resident_bytes_ = 0;
    std::fill(shard_base_.begin(), shard_base_.end(), nullptr);
}

void PleStore::start_background_prewarm(bool allow_partial) {
    if (mappings_.empty() || prewarm_thread_.joinable()) return;
    int force = -1;
    if (const char* env = std::getenv("QWENGINE_PLE_PREWARM")) {
        if (std::strcmp(env, "0") == 0) force = 0;
        else if (std::strcmp(env, "1") == 0) force = 1;
    }
    if (force == 0) return;

    // With allow_partial (the engine) and without 8 GiB left over for the whole table, prewarm the
    // part that leaves 8 GiB: the rows are hashed uniformly over the shards, so a resident
    // fraction serves about that fraction of the lookups from RAM (each miss is a random disk
    // read that a batched step waits for at layer 1). Under 1 GiB of budget it is skipped.
    constexpr std::uint64_t kKeepBytes = 8ULL << 30;
    const std::uint64_t need_bytes     = table_bytes() + kKeepBytes;
    const std::uint64_t avail          = query_mem_available_bytes();
    std::uint64_t budget               = ~std::uint64_t{0};
    if (force != 1 && avail < need_bytes) {
        budget = allow_partial && avail > kKeepBytes ? avail - kKeepBytes : 0;
        if (budget < (1ULL << 30)) {
            spdlog::info("PLE page-cache prewarm skipped (MemAvailable {:.1f} GiB < {:.1f} GiB)",
                         double(avail) / double(1ULL << 30),
                         double(need_bytes) / double(1ULL << 30));
            return;
        }
        spdlog::info("PLE page-cache prewarm of {:.1f} of {:.1f} GiB (MemAvailable {:.1f} GiB, "
                     "8 GiB kept)",
                     double(budget) / double(1ULL << 30),
                     double(table_bytes()) / double(1ULL << 30), double(avail) / double(1ULL << 30));
    }

    // Whole files when the table fits (2.1's prewarm); else the PLE shards' byte ranges in shard
    // order up to the budget.
    struct PrewarmTarget {
        std::filesystem::path path;
        void* addr         = nullptr;  // mapping address of byte `offset`
        std::size_t offset = 0;
        std::size_t length = 0;
    };
    std::vector<PrewarmTarget> targets;
    if (budget == ~std::uint64_t{0}) {
        targets.reserve(mappings_.size());
        for (const auto& m : mappings_) targets.push_back(PrewarmTarget{m.path, m.addr, 0, m.length});
    } else {
        for (const ShardLocation& loc : shard_locs_) {
            if (budget == 0) break;
            const MappedFile* mf = nullptr;
            for (const auto& m : mappings_) {
                if (m.path == loc.path) mf = &m;
            }
            if (mf == nullptr || loc.offset + loc.bytes > mf->length) continue;
            // Page-align the start so the mincore residency check accepts the address.
            const std::uint64_t start = loc.offset & ~std::uint64_t{4095};
            const auto len            = static_cast<std::size_t>(
                std::min<std::uint64_t>(loc.offset + loc.bytes - start, budget));
            targets.push_back(PrewarmTarget{loc.path, static_cast<std::uint8_t*>(mf->addr) + start,
                                            static_cast<std::size_t>(start), len});
            budget -= len;
        }
    }

    // A partial prewarm rechecks MemAvailable after each pause and every 256 MiB, and stops below
    // the 8 GiB reserve (RAM used since startup leaves less room than the startup budget).
    const bool recheck = budget != ~std::uint64_t{0};
    prewarm_stop_.store(false, std::memory_order_relaxed);
    prewarm_thread_ = std::thread([this, recheck, targets = std::move(targets)] {
        constexpr std::size_t kChunkBytes = 4ULL << 20;  // 4 MiB async kernel prefetch chunks
        constexpr std::size_t kCheckBytes = 256ULL << 20;
#if defined(_WIN32)
        std::vector<std::uint8_t> buf(kChunkBytes);
#endif
        std::size_t since_check = 0;
        bool below_reserve      = false;
        const auto reserve_left = [&] {
            since_check               = 0;
            const std::uint64_t avail = query_mem_available_bytes();
            if (avail >= kKeepBytes) return true;
            spdlog::info("PLE page-cache prewarm stopped (MemAvailable {:.1f} GiB < 8 GiB kept)",
                         double(avail) / double(1ULL << 30));
            below_reserve = true;
            return false;
        };
        for (const auto& t : targets) {
            if (below_reserve || prewarm_stop_.load(std::memory_order_relaxed)) return;
            // Skip ranges already resident in OS page cache (avoids redundant I/O & L3 thrashing).
            if (sys::mapping_mostly_resident(t.addr, t.length)) continue;
            const int fd = sys::open_read(t.path);
            if (fd < 0) continue;
            std::size_t off = t.offset;
            const std::size_t end = t.offset + t.length;
            while (off < end && !prewarm_stop_.load(std::memory_order_relaxed)) {
                bool paused = false;
                while (prewarm_pause_.load(std::memory_order_relaxed) > 0 &&
                       !prewarm_stop_.load(std::memory_order_relaxed)) {
                    paused = true;
                    std::this_thread::sleep_for(std::chrono::milliseconds(2));
                }
                if (prewarm_stop_.load(std::memory_order_relaxed)) break;
                if (recheck && (paused || since_check >= kCheckBytes) && !reserve_left()) break;
                const std::size_t want = std::min(kChunkBytes, end - off);
                since_check += want;
#if defined(_WIN32)
                const std::int64_t n = sys::pread(fd, buf.data(), want, off);
                if (n <= 0) break;
                off += static_cast<std::size_t>(n);
#else
                // Asynchronous kernel-only page-cache prefetch: zero userspace copy / L3 pollution,
                // and leaves MADV_RANDOM intact on the mapped PLE inode.
                sys::advise_willneed(fd, off, want);
                off += want;
                std::this_thread::sleep_for(std::chrono::microseconds(200));
#endif
            }
            sys::close_fd(fd);
        }
        if (!prewarm_stop_.load(std::memory_order_relaxed)) {
            mappings_resident_.store(all_mappings_resident(), std::memory_order_relaxed);
        }
    });
}

void PleStore::stop_prewarm() {
    prewarm_stop_.store(true, std::memory_order_relaxed);
    if (prewarm_thread_.joinable()) prewarm_thread_.join();
}

bool PleStore::all_mappings_resident() const noexcept {
    if (mappings_.empty()) return true;
    for (const auto& m : mappings_) {
        if (!sys::mapping_mostly_resident(m.addr, m.length)) return false;
    }
    return true;
}

void PleStore::refresh_residency() noexcept {
    if (mappings_.empty() || lookups_ < next_residency_check_) return;
    mappings_resident_.store(all_mappings_resident(), std::memory_order_relaxed);
    next_residency_check_ = lookups_ + 262144;
}

void PleStore::ensure_gather_pool() {
    if (!workers_.empty()) return;
    const unsigned hw       = std::thread::hardware_concurrency();
    const std::size_t count = std::clamp<std::size_t>(hw ? hw : 8U, 4U, 16U);
    pool_stop_              = false;
    workers_.reserve(count);
    for (std::size_t w = 0; w < count; ++w) {
        workers_.emplace_back([this] {
            std::uint64_t seen = 0;
            for (;;) {
                const std::uint64_t* ids = nullptr;
                std::uint8_t* staging    = nullptr;
                std::size_t total        = 0;
                std::size_t chunk        = 64;
                {
                    std::unique_lock lock(pool_mu_);
                    pool_cv_.wait(lock, [&] { return pool_stop_ || job_gen_ != seen; });
                    if (pool_stop_) return;
                    seen    = job_gen_;
                    ids     = job_ids_;
                    staging = job_staging_;
                    total   = job_total_;
                    chunk   = job_chunk_;
                }
                run_work_steal(ids, staging, total, chunk);
                workers_left_.fetch_sub(1, std::memory_order_release);
            }
        });
    }
}

void PleStore::stop_gather_pool() {
    if (async_active_) gather_tokens_finish();
    while (workers_left_.load(std::memory_order_acquire) > 0) {
        std::this_thread::yield();
    }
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

const std::uint8_t* PleStore::row_address(std::uint64_t row) const noexcept {
    const std::uint64_t sr = params_.shard_rows;
#if defined(__SIZEOF_INT128__)
    std::uint64_t shard =
        static_cast<std::uint64_t>((static_cast<unsigned __int128>(row) * shard_rcp_) >> 64);
    std::uint64_t local = row - shard * sr;
    if (local >= sr) {
        ++shard;
        local -= sr;
    }
#else
    const std::uint64_t shard = row / sr;
    const std::uint64_t local = row - shard * sr;
#endif
    return shard_base_[static_cast<std::size_t>(shard)] + local * row_bytes_;
}

void PleStore::gather_slice(const std::uint64_t* ids, std::uint8_t* staging, std::size_t begin,
                            std::size_t end) const noexcept {
    constexpr std::size_t kPrefetchAhead = 8;
    const std::size_t rb                 = row_bytes_;
    const auto row_ptr = [&](std::size_t i) -> const std::uint8_t* { return row_address(ids[i]); };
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
        std::memcpy(staging + i * rb, row_ptr(i), rb);
    }
}

void PleStore::run_work_steal(const std::uint64_t* ids, std::uint8_t* staging, std::size_t total,
                              std::size_t chunk) noexcept {
    // A row of the mapped file outside the page cache faults in the copy below and waits for its
    // own disk read, one at a time per thread. Start the reads of every row first (4-row slices
    // shared by all threads) so the copies wait on reads already in flight together. Skip when
    // the resident INT4 table is used or when the mapped shards are already resident in OS page
    // cache (avoids thousands of no-op madvise syscalls on warm prefill).
    if (!mappings_.empty() && !mappings_resident_.load(std::memory_order_relaxed)) {
        constexpr std::size_t kAdviseChunk = 4;
        for (;;) {
            const std::size_t begin =
                job_advise_next_.fetch_add(kAdviseChunk, std::memory_order_relaxed);
            if (begin >= total) break;
            const std::size_t end = std::min(begin + kAdviseChunk, total);
            for (std::size_t i = begin; i < end; ++i) {
                sys::advise_willneed_mapped(row_address(ids[i]), row_bytes_);
            }
        }
    }
    for (;;) {
        const std::size_t begin = job_next_.fetch_add(chunk, std::memory_order_relaxed);
        if (begin >= total) return;
        const std::size_t end = std::min(begin + chunk, total);
        gather_slice(ids, staging, begin, end);
        job_done_.fetch_add(end - begin, std::memory_order_release);
    }
}

void PleStore::gather_tokens_begin(const std::int32_t* tokens, int T, const NgramHistory& history,
                                   std::uint8_t* staging) {
    if (async_active_) gather_tokens_finish();
    if (T <= 0) return;
    if (T > kAsyncTokensMaxT) {
        gather_tokens(tokens, T, history, staging);
        return;
    }
    const std::size_t n = static_cast<std::size_t>(T) * kNgramHeads;
    refresh_residency();
    ensure_gather_pool();
    // Ensure any straggler worker from the prior step has exited run_work_steal before reusing state.
    while (workers_left_.load(std::memory_order_acquire) > 0) {
#if defined(__x86_64__) || defined(_M_X64)
        _mm_pause();
#else
        std::this_thread::yield();
#endif
    }
    ngram_row_ids(params_, tokens, T, history, async_ids_);
    dispatch_async(staging, n);
}

void PleStore::gather_rows_begin(const std::int32_t* tokens, const NgramHistory* histories, int T,
                                 std::uint8_t* staging) {
    if (async_active_) gather_tokens_finish();
    if (T <= 0) return;
    if (T > kAsyncMaxT) {
        throw std::invalid_argument("PleStore::gather_rows_begin: more than 32 rows");
    }
    const std::size_t n = static_cast<std::size_t>(T) * kNgramHeads;
    refresh_residency();
    ensure_gather_pool();
    while (workers_left_.load(std::memory_order_acquire) > 0) {
#if defined(__x86_64__) || defined(_M_X64)
        _mm_pause();
#else
        std::this_thread::yield();
#endif
    }
    for (int t = 0; t < T; ++t) {
        ngram_row_ids(params_, tokens + t, 1, histories[t],
                      async_ids_ + static_cast<std::size_t>(t) * kNgramHeads);
    }
    dispatch_async(staging, n);
}

void PleStore::gather_seqs_begin(const std::int32_t* tokens, int W, const NgramHistory* histories,
                                 int B, std::uint8_t* staging) {
    if (async_active_) gather_tokens_finish();
    if (B <= 0 || W <= 0) return;
    if (B * W > kAsyncMaxT) {
        throw std::invalid_argument("PleStore::gather_seqs_begin: more than 32 rows");
    }
    const std::size_t n = static_cast<std::size_t>(B) * W * kNgramHeads;
    refresh_residency();
    ensure_gather_pool();
    while (workers_left_.load(std::memory_order_acquire) > 0) {
#if defined(__x86_64__) || defined(_M_X64)
        _mm_pause();
#else
        std::this_thread::yield();
#endif
    }
    for (int b = 0; b < B; ++b) {
        ngram_row_ids(params_, tokens + static_cast<std::size_t>(b) * W, W, histories[b],
                      async_ids_ + static_cast<std::size_t>(b) * W * kNgramHeads);
    }
    dispatch_async(staging, n);
}

void PleStore::dispatch_async(std::uint8_t* staging, std::size_t n) {
    {
        std::lock_guard lock(pool_mu_);
        job_ids_     = async_ids_;
        job_staging_ = staging;
        job_total_   = n;
        job_chunk_   = 8;
        job_advise_next_.store(0, std::memory_order_relaxed);
        job_next_.store(0, std::memory_order_relaxed);
        job_done_.store(0, std::memory_order_relaxed);
        workers_left_.store(workers_.size(), std::memory_order_release);
        ++job_gen_;
    }
    async_active_ = true;
    pool_cv_.notify_all();
}

void PleStore::gather_tokens_finish() {
    if (!async_active_) return;
    run_work_steal(job_ids_, job_staging_, job_total_, job_chunk_);
    while (job_done_.load(std::memory_order_acquire) < job_total_) {
#if defined(__x86_64__) || defined(_M_X64)
        _mm_pause();
#else
        std::this_thread::yield();
#endif
    }
    lookups_ += job_total_;
    async_active_ = false;
}

void PleStore::gather_tokens(const std::int32_t* tokens, int T, const NgramHistory& history,
                             std::uint8_t* staging) {
    if (T <= 0) return;
    if (async_active_) gather_tokens_finish();
    constexpr int kStackMaxT    = 16;
    constexpr int kParallelMinT = 64;
    std::uint64_t stack_ids[kStackMaxT * kNgramHeads];
    std::vector<std::uint64_t> heap_ids;
    std::uint64_t* ids  = stack_ids;
    const std::size_t n = static_cast<std::size_t>(T) * kNgramHeads;
    if (T > kStackMaxT) {
        heap_ids.resize(n);
        ids = heap_ids.data();
    }
    ngram_row_ids(params_, tokens, T, history, ids);
    refresh_residency();
    if (T >= kParallelMinT) {
        ensure_gather_pool();
        while (workers_left_.load(std::memory_order_acquire) > 0) {
#if defined(__x86_64__) || defined(_M_X64)
            _mm_pause();
#else
            std::this_thread::yield();
#endif
        }
        const std::size_t chunk = std::max<std::size_t>(64, n / (workers_.size() * 4));
        {
            std::lock_guard lock(pool_mu_);
            job_ids_     = ids;
            job_staging_ = staging;
            job_total_   = n;
            job_chunk_   = chunk;
            job_advise_next_.store(0, std::memory_order_relaxed);
            job_next_.store(0, std::memory_order_relaxed);
            job_done_.store(0, std::memory_order_relaxed);
            workers_left_.store(workers_.size(), std::memory_order_release);
            ++job_gen_;
        }
        pool_cv_.notify_all();
        run_work_steal(ids, staging, n, chunk);
        while (job_done_.load(std::memory_order_acquire) < n ||
               workers_left_.load(std::memory_order_acquire) > 0) {
#if defined(__x86_64__) || defined(_M_X64)
            _mm_pause();
#else
            std::this_thread::yield();
#endif
        }
    } else {
        // Start every row's page-cache read before the first copy blocks on one (skip when the
        // resident INT4 table is used or when the mapped shards are already warm in page cache).
        if (!mappings_.empty() && !mappings_resident_.load(std::memory_order_relaxed)) {
            for (std::size_t i = 0; i < n; ++i) {
                sys::advise_willneed_mapped(row_address(ids[i]), row_bytes_);
            }
        }
        gather_slice(ids, staging, 0, n);
    }
    lookups_ += n;
}

}  // namespace qwengine::io
