#include "io/ple_store.h"

#include <spdlog/spdlog.h>

#include <algorithm>
#include <array>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <exception>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>
#include <unordered_map>

#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>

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

std::uint64_t query_mem_available_bytes() {
    std::ifstream in("/proc/meminfo");
    std::string key;
    std::uint64_t kb = 0;
    std::string unit;
    while (in >> key >> kb >> unit) {
        if (key == "MemAvailable:") return kb * 1024ULL;
    }
    return 0;
}

void pread_exact(int fd, void* dst, std::size_t bytes, std::uint64_t offset,
                 const std::string& label) {
    auto* out        = static_cast<std::uint8_t*>(dst);
    std::size_t done = 0;
    while (done < bytes) {
        const ssize_t n = ::pread(fd, out + done, bytes - done,
                                  static_cast<off_t>(offset + done));
        if (n < 0) {
            if (errno == EINTR) continue;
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
                    void* addr = ::mmap(nullptr, len, PROT_READ, MAP_SHARED, ref.file->fd(), 0);
                    if (addr == MAP_FAILED) {
                        throw std::runtime_error("PleStore: mmap failed for " +
                                                 ref.file->path().string());
                    }
                    ::madvise(addr, len, MADV_RANDOM);
                    mappings_.push_back(MappedFile{ref.file->path(), addr, len});
                    it = file_map.emplace(ref.file, static_cast<const std::uint8_t*>(addr)).first;
                }
                shard_base_[std::size_t(s)] = it->second + ref->offset;
            }
        }
        params_.total_rows = params_.shard_rows * kNgramShards;
        if (int4_) load_resident_int4();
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
    const int fd             = ::open(loc.path.c_str(), O_RDONLY);
    if (fd < 0) {
        throw std::runtime_error("PleStore::read_shard: cannot open " + loc.path.string() + ": " +
                                 std::strerror(errno));
    }
    try {
        pread_exact(fd, dst, static_cast<std::size_t>(loc.bytes), loc.offset, loc.path.string());
    } catch (...) {
        ::close(fd);
        throw;
    }
    ::close(fd);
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
    void* buf = ::mmap(nullptr, total, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (buf == MAP_FAILED) {
        throw std::runtime_error("PleStore: cannot allocate resident INT4 PLE table");
    }
    ::madvise(buf, total, MADV_HUGEPAGE);
    resident_buf_   = buf;
    resident_bytes_ = total;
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
                    const int fd             = ::open(loc.path.c_str(), O_RDONLY);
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
                        ::posix_fadvise(fd, static_cast<off_t>(loc.offset),
                                        static_cast<off_t>(loc.bytes), POSIX_FADV_DONTNEED);
                    } catch (...) {
                        ::close(fd);
                        throw;
                    }
                    ::close(fd);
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
        if (m.addr && m.addr != MAP_FAILED) ::munmap(m.addr, m.length);
    }
    mappings_.clear();
    if (resident_buf_ && resident_buf_ != MAP_FAILED) {
        ::munmap(resident_buf_, resident_bytes_);
    }
    resident_buf_   = nullptr;
    resident_bytes_ = 0;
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
            const int fd = ::open(path.c_str(), O_RDONLY);
            if (fd < 0) continue;
            ::posix_fadvise(fd, 0, static_cast<off_t>(len), POSIX_FADV_SEQUENTIAL);
            std::size_t off = 0;
            while (off < len && !prewarm_stop_.load(std::memory_order_relaxed)) {
                const std::size_t want = std::min(kBufBytes, len - off);
                const ssize_t n        = ::pread(fd, buf.data(), want, static_cast<off_t>(off));
                if (n <= 0) {
                    if (n < 0 && errno == EINTR) continue;
                    break;
                }
                off += static_cast<std::size_t>(n);
            }
            ::close(fd);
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
    const std::size_t rb                 = row_bytes_;
    const auto row_ptr = [&](std::size_t i) -> const std::uint8_t* {
        const std::uint64_t row   = ids[i];
        const std::uint64_t shard = row / sr;
        const std::uint64_t local = row - shard * sr;
        return shard_base_[static_cast<std::size_t>(shard)] + local * rb;
    };
    const std::size_t pre_end = std::min(end, begin + kPrefetchAhead);
    for (std::size_t i = begin; i < pre_end; ++i) {
        const std::uint8_t* p = row_ptr(i);
        __builtin_prefetch(p, 0, 0);
        __builtin_prefetch(p + 64, 0, 0);
    }
    for (std::size_t i = begin; i < end; ++i) {
        if (i + kPrefetchAhead < end) {
            const std::uint8_t* p = row_ptr(i + kPrefetchAhead);
            __builtin_prefetch(p, 0, 0);
            __builtin_prefetch(p + 64, 0, 0);
        }
        std::memcpy(staging + i * rb, row_ptr(i), rb);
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
    const std::size_t rb = row_bytes_;
    if (T <= kStackMaxT) {
        for (std::size_t i = 0; i < n; ++i) {
            const std::uint64_t row   = ids[i];
            const std::uint64_t shard = row / sr;
            const std::uint64_t local = row - shard * sr;
            const std::uint8_t* src =
                shard_base_[static_cast<std::size_t>(shard)] + local * rb;
            stack_ptrs[i] = src;
            __builtin_prefetch(src, 0, 0);
            __builtin_prefetch(src + 64, 0, 0);
        }
        for (std::size_t i = 0; i < n; ++i) {
            std::memcpy(staging + i * rb, stack_ptrs[i], rb);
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
