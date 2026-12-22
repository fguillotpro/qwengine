#pragma once

// RAM/mmap-backed (or VRAM-uploadable) Per-Layer N-gram Embedding (PLE) row store for Qwen4-35B-A3B.
//
// The 160,003,584 x 128 FP8-E4M3 n-gram table is split across 128 contiguous shards
// (`shard_0` .. `shard_127`, each 1,250,028 rows x 128 B = 160 MB, total 20.48 GB / 19.07 GiB)
// with a single FP32 `weight_scale`.
//   - On GPUs with sufficient VRAM headroom (e.g. 48-96 GB Blackwell), ModelRuntime uploads all
//     128 shards contiguously into VRAM via `read_shard()` and releases host mappings.
//   - On 32 GB GPUs (e.g. RTX 5090), shards stay mmap'd read-only in host RAM, with multi-threaded
//     prefill gathering (parallel NVMe/DRAM queue depth) and non-blocking sequential page-cache
//     pre-warming when system RAM has ample headroom.
//
// Hashing (Qwen4MoeTextNGramEmbedding): for token x_t with history
//   h1 = x_{t-1},  h2 = (x_{t-1} == eos) ? eos : x_{t-2}
// (positions before sequence start read as eos):
//   mixed2 = x_t*m0 ^ h1*m1,  mixed3 = mixed2 ^ h2*m2
//   row[h] = mixed2 % size[h] + offset[h]   for heads 0..7   (bigrams)
//   row[h] = mixed3 % size[h] + offset[h]   for heads 8..15  (trigrams)

#include "core/model_dims.h"
#include "core/safetensors.h"

#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <mutex>
#include <thread>
#include <vector>

namespace qwengine::io {

inline constexpr int kNgramHeads         = dims::kPleHeads;     // 16
inline constexpr int kNgramHeadsPerOrder = 8;
inline constexpr int kNgramRowBytes      = dims::kPleRowBytes;  // 128 B (FP8 E4M3)
inline constexpr int kNgramInt4RowBytes  = 72;                  // 64 B packed mid-tread INT4 + 8 B FP8 E4M3 g16 scales
inline constexpr int kNgramShards        = 128;

// Quantizes one 128-byte raw FP8 E4M3 PLE row into 72 bytes (64 B packed 4-bit mid-tread nibbles
// representing (-7.5..+7.5) + 8 B unsigned FP8 E4M3 group-16 amax scales).
void quantize_ple_row_fp8_to_int4(const std::uint8_t* src_fp8, std::uint8_t* dst_int4) noexcept;

struct PleParams {
    std::int64_t multipliers[3]             = {};
    std::int64_t head_sizes[kNgramHeads]    = {};
    std::int64_t head_offsets[kNgramHeads]  = {};
    std::int32_t eos                        = dims::kEosToken;
    float weight_scale                      = 1.0f;
    std::uint64_t shard_rows                = 0;
    std::uint64_t total_rows                = 0;
};

struct NgramHistory {
    std::int32_t prev1 = dims::kEosToken;  // x_{t-1}
    std::int32_t prev2 = dims::kEosToken;  // x_{t-2}

    static NgramHistory start(std::int32_t eos = dims::kEosToken) { return NgramHistory{eos, eos}; }
    [[nodiscard]] NgramHistory advanced(const std::int32_t* tokens, int n,
                                        std::int32_t eos = dims::kEosToken) const;
};

// Computes global row ids out[T][16] for tokens[0..T) following `history`.
void ngram_row_ids(const PleParams& p, const std::int32_t* tokens, int T,
                   const NgramHistory& history, std::uint64_t* out);

class PleStore {
public:
    explicit PleStore(const SafetensorsModel& model, std::int32_t eos = dims::kEosToken,
                      bool allow_int4 = true);
    ~PleStore();

    PleStore(const PleStore&)            = delete;
    PleStore& operator=(const PleStore&) = delete;

    [[nodiscard]] const PleParams& params() const noexcept { return params_; }
    [[nodiscard]] float weight_scale() const noexcept { return params_.weight_scale; }
    [[nodiscard]] bool is_int4() const noexcept { return int4_; }
    [[nodiscard]] std::size_t row_bytes() const noexcept { return row_bytes_; }
    [[nodiscard]] std::uint64_t shard_bytes() const noexcept {
        return params_.shard_rows * kNgramRowBytes;
    }
    [[nodiscard]] std::uint64_t table_bytes() const noexcept {
        return params_.total_rows * kNgramRowBytes;
    }
    [[nodiscard]] std::uint64_t host_bytes() const noexcept {
        return params_.total_rows * row_bytes_;
    }
    [[nodiscard]] std::uint64_t lookups() const noexcept { return lookups_; }
    void note_lookups(std::uint64_t n) noexcept { lookups_ += n; }

    // Reads shard `s` (0..127, `shard_bytes()` bytes) sequentially from disk into `dst` (used by
    // ModelRuntime when uploading the PLE table directly into VRAM).
    void read_shard(int s, void* dst) const;

    // Releases host mmap regions once the table has been uploaded into VRAM.
    void release_host_mappings();

    // Starts a non-blocking idle-only background pre-warmer for cold OS page cache when system
    // RAM has sufficient MemAvailable headroom (or forced via QWENGINE_PLE_PREWARM=1). With
    // allow_partial, short of that headroom it prewarms the shards that leave 8 GiB available.
    void start_background_prewarm(bool allow_partial = false);
    // Pauses/resumes background prewarm while active inference is running so prewarm never
    // competes with decode/prefill for DRAM, L3 cache, or page-cache locks.
    void pause_prewarm() noexcept { prewarm_pause_.fetch_add(1, std::memory_order_relaxed); }
    void resume_prewarm() noexcept { prewarm_pause_.fetch_sub(1, std::memory_order_relaxed); }

    // Gathers raw FP8 E4M3 rows [T][16][128] into `staging` (T * 2048 bytes, 16-byte aligned).
    // Uses multi-threaded parallel gathers for T >= 64 to saturate NVMe/DRAM concurrency.
    void gather_tokens(const std::int32_t* tokens, int T, const NgramHistory& history,
                       std::uint8_t* staging);

    // Asynchronous small-batch gather (T <= 16): computes row IDs and dispatches worker threads
    // immediately so minor page faults / DRAM gathers overlap with CUDA graph launch + Layer 0.
    // Call gather_tokens_finish() to help finish any remaining rows and wait for completion.
    void gather_tokens_begin(const std::int32_t* tokens, int T, const NgramHistory& history,
                             std::uint8_t* staging);
    void gather_tokens_finish();

    // gather_tokens_begin for T <= 32 rows of different sequences (one batched decode step): row t
    // hashes tokens[t] after histories[t]. Same staging layout [T][16][row_bytes()]; finish with
    // gather_tokens_finish().
    void gather_rows_begin(const std::int32_t* tokens, const NgramHistory* histories, int T,
                           std::uint8_t* staging);
    // Batched verify (B * W <= 32 rows, one async gather): rows b*W .. b*W+W-1 are sequence b's tokens
    // tokens[b*W ..] hashed in order after histories[b], as gather_tokens_begin hashes one
    // sequence's W tokens. Same staging layout; finish with gather_tokens_finish().
    void gather_seqs_begin(const std::int32_t* tokens, int W, const NgramHistory* histories, int B,
                           std::uint8_t* staging);

private:
    struct MappedFile {
        std::filesystem::path path;
        void* addr         = nullptr;
        std::size_t length = 0;
    };
    struct ShardLocation {
        std::filesystem::path path;
        std::uint64_t offset = 0;
        std::uint64_t bytes  = 0;
    };

    void load_resident_int4();
    void ensure_gather_pool();
    void stop_gather_pool();
    void stop_prewarm();
    [[nodiscard]] bool all_mappings_resident() const noexcept;
    void refresh_residency() noexcept;
    // Address of n-gram row `row` (mapped file or resident INT4 table).
    const std::uint8_t* row_address(std::uint64_t row) const noexcept;
    void gather_slice(const std::uint64_t* ids, std::uint8_t* staging, std::size_t begin,
                      std::size_t end) const noexcept;
    void run_work_steal(const std::uint64_t* ids, std::uint8_t* staging, std::size_t total,
                        std::size_t chunk) noexcept;
    // Hands async_ids_[0, n) to the worker pool (the caller waited for stragglers).
    void dispatch_async(std::uint8_t* staging, std::size_t n);

    PleParams params_{};
    bool int4_                  = false;
    std::size_t row_bytes_      = kNgramRowBytes;
    std::uint64_t shard_rcp_    = 0;
    void* resident_buf_         = nullptr;
    std::size_t resident_bytes_ = 0;
    std::vector<MappedFile> mappings_;
    std::vector<ShardLocation> shard_locs_;
    std::vector<const std::uint8_t*> shard_base_;  // [128] pointers into mmap'd files
    std::uint64_t lookups_ = 0;

    // Lightweight persistent work-stealing worker pool for parallel PLE gathers.
    // Rows of one async gather: gather_tokens_begin keeps 2.1's 16-row limit (larger T falls back
    // to the synchronous gather); the batched gathers take up to 32 rows in one dispatch.
    static constexpr int kAsyncTokensMaxT = 16;
    static constexpr int kAsyncMaxT       = 32;
    std::mutex pool_mu_;
    std::condition_variable pool_cv_;
    std::vector<std::thread> workers_;
    bool pool_stop_                       = false;
    std::uint64_t job_gen_                = 0;
    const std::uint64_t* job_ids_         = nullptr;
    std::uint8_t* job_staging_            = nullptr;
    std::size_t job_total_                = 0;
    std::size_t job_chunk_                = 64;
    std::atomic<std::size_t> job_advise_next_{0};
    std::atomic<std::size_t> job_next_{0};
    std::atomic<std::size_t> job_done_{0};
    std::atomic<std::size_t> workers_left_{0};
    std::uint64_t async_ids_[kAsyncMaxT * kNgramHeads]{};
    bool async_active_                    = false;

    // Non-blocking idle-only page-cache pre-warmer for host-RAM mode.
    std::atomic<bool> mappings_resident_{false};
    std::uint64_t next_residency_check_ = 0;
    std::atomic<bool> prewarm_stop_{false};
    std::atomic<int> prewarm_pause_{0};
    std::thread prewarm_thread_;
};

}  // namespace qwengine::io
