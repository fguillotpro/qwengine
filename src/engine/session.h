#pragma once

// Session snapshots for prompt-prefix reuse across requests (single sequence).
//
// The engine tracks the token sequence `seq` whose state the runtime holds: every prompt token
// plus every generated token, including the not-yet-processed pending anchor (with an MTP layer,
// the MTP KV of the last processed position was built with it). A snapshot taken at position p
// holds the non-position-addressed state after seq[0..p); the position-addressed KV/indexer caches
// stay valid for positions < p while seq[0..p) is unchanged (seq[0..p] with an MTP layer).
//
// Invariant: every stored snapshot matches the current `seq` prefix. Whenever the sequence is
// rewound to position p (restore or reset), snapshots above p are dropped.
//
// Reuse rule for a new prompt with longest common prefix L against `seq`: restore the snapshot
// with the largest position p <= min(L, prompt_len - 1). The snapshot's state covers seq[0..p),
// which the prompt shares, and at least one prompt token must be prefilled to produce logits.
// With an MTP layer (MTP or DMTP drafting) the MTP KV at p - 1 was built with token p, so token p
// must be unchanged too: p <= min(L - 1, prompt_len - 1).

#include "core/arena.h"
#include "io/ple_store.h"

#include <cuda_runtime.h>

#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <span>
#include <vector>

namespace qwengine::model {
class ModelRuntime;
struct KvSpill;
}

namespace qwengine::engine {

// Minimum distance between snapshots taken at prefill chunk boundaries.
inline constexpr std::int32_t kSnapshotInterval = 2048;

// Image span metadata carried with a sequence or prefix snapshot so multimodal prefixes never
// collide when different images share identical placeholder token IDs.
struct VisionSpan {
    std::int32_t offset = 0;
    std::int32_t count  = 0;
    std::uint64_t hash  = 0;
    bool operator==(const VisionSpan&) const = default;
};

// Longest common prefix of two token sequences.
[[nodiscard]] std::size_t common_prefix(std::span<const std::int32_t> a,
                                        std::span<const std::int32_t> b) noexcept;

// Longest common prefix clamped at the first differing image span.
[[nodiscard]] std::size_t common_prefix_with_vision(std::span<const std::int32_t> a,
                                                    std::span<const std::int32_t> b,
                                                    std::span<const VisionSpan> a_vision,
                                                    std::span<const VisionSpan> b_vision) noexcept;

// Largest snapshot position a prompt may reuse under the reuse rule: min(lcp, prompt_len - 1), or
// min(lcp - 1, prompt_len - 1) with an MTP layer; 0 when none.
[[nodiscard]] std::size_t reuse_limit(std::size_t lcp, std::size_t prompt_len,
                                      bool mtp_layer) noexcept;

// Index of the snapshot to restore (largest position in (0, reuse_limit]), or nullopt.
[[nodiscard]] std::optional<std::size_t> select_snapshot(std::span<const std::int32_t> positions,
                                                         std::size_t lcp, std::size_t prompt_len,
                                                         bool mtp_layer);

class SessionStore {
public:
    // `mtp_layer`: the runtime runs an MTP layer (MTP or DMTP drafting); see the reuse rule.
    explicit SessionStore(std::uint32_t slots, bool mtp_layer = false);
    ~SessionStore();
    SessionStore(const SessionStore&)            = delete;
    SessionStore& operator=(const SessionStore&) = delete;

    // Pre-allocates one pinned snapshot slot at startup so the first request's TTFT does not
    // stall on cudaHostAlloc.
    void preallocate(std::size_t snapshot_bytes);
    void disable_branch_cache() noexcept { branch_budget_bytes_ = 0; }
    void set_max_branches(std::size_t n) noexcept { max_branches_ = n; }
    [[nodiscard]] std::size_t max_branches() const noexcept { return max_branches_; }

    struct Entry {
        std::int32_t position   = 0;
        std::int32_t rope_delta = 0;
        io::NgramHistory history{};
        std::uint64_t last_use = 0;
        std::unique_ptr<PinnedHostBuffer> buffer;
    };

    // Optional earlier non-position checkpoint (e.g. prompt-end) carried alongside a parked
    // branch's full KV payload so a follow-up turn whose history diverges in the generated tail
    // (stripped thinking, EOS/template difference, max_tokens cutoff) can still reuse the prompt
    // prefix without duplicating the QSA KV planes in RAM.
    struct BranchCheckpoint {
        std::int32_t position   = 0;
        std::int32_t rope_delta = 0;
        io::NgramHistory history{};
        std::vector<std::uint8_t> fixed_state;
    };

    // Full parked branch snapshot (non-position state + active QSA KV & indexer planes) so
    // diverging requests (subagents, title generation, parallel chats) do not evict a long
    // conversation's KV prefix.
    struct Branch {
        std::uint64_t id        = 0;
        std::int32_t position   = 0;
        std::int32_t rope_delta = 0;
        io::NgramHistory history{};
        std::uint64_t last_use = 0;
        std::vector<std::int32_t> tokens;
        std::vector<VisionSpan> vision;
        std::vector<std::uint8_t> data;
        std::optional<BranchCheckpoint> checkpoint;

        [[nodiscard]] std::size_t total_bytes() const noexcept {
            return data.size() + (checkpoint ? checkpoint->fixed_state.size() : 0);
        }
    };

    struct BranchMatch {
        std::uint64_t id      = 0;
        std::int32_t position = 0;
    };

    // Persistent disk-backed KV prefix cache configuration (opt-in via --kv-cache-dir).
    struct DiskCacheConfig {
        std::filesystem::path dir;
        std::uint64_t max_bytes   = 8ULL << 30;
        std::uint64_t fingerprint = 0;
        std::uint8_t kv_format    = 0;
        std::uint8_t dense_bf16   = 0;
        std::uint8_t mtp          = 0;
        std::uint8_t dflash       = 0;
        std::int32_t loop_passes  = 1;
        std::int32_t max_context  = 0;
    };

    struct DiskEntry {
        std::uint64_t id             = 0;
        std::filesystem::path path;
        std::int32_t position        = 0;
        std::int32_t rope_delta      = 0;
        io::NgramHistory history{};
        std::uint64_t prefix_hash    = 0;
        std::uint64_t snapshot_bytes = 0;
        std::uint64_t file_bytes     = 0;
        std::uint64_t last_use       = 0;
        std::vector<std::int32_t> tokens;
        std::vector<VisionSpan> vision;
    };

    // Enables disk-backed persistent prefix caching in `cfg.dir` and indexes any compatible
    // existing `.qwkv` snapshots (reading headers + token prefixes only; payloads load lazily).
    void enable_disk_cache(const DiskCacheConfig& cfg);
    [[nodiscard]] bool disk_cache_enabled() const noexcept { return disk_enabled_; }
    [[nodiscard]] std::size_t disk_entry_count() const noexcept { return disk_entries_.size(); }
    [[nodiscard]] std::uint64_t disk_bytes() const noexcept { return disk_bytes_; }

    // Queries disk cache for the deepest reusable prefix match against `prompt`.
    [[nodiscard]] std::optional<BranchMatch> find_best_disk(
        std::span<const std::int32_t> prompt,
        std::span<const VisionSpan> prompt_vision = {}) const;

    // Returns true if disk cache already stores a snapshot at exact `position` matching `tokens`.
    [[nodiscard]] bool has_disk_prefix(std::span<const std::int32_t> tokens, std::int32_t position,
                                       std::span<const VisionSpan> vision = {}) const;

    // Host-only serialization helpers (atomic write + LRU eviction + integrity check).
    bool save_disk_raw(std::int32_t position, const io::NgramHistory& history,
                       std::span<const std::int32_t> tokens,
                       std::span<const std::uint8_t> payload, std::int32_t rope_delta = 0,
                       std::span<const VisionSpan> vision = {});
    bool load_disk_raw(std::uint64_t disk_id, std::int32_t& out_position,
                       io::NgramHistory& out_history, std::vector<std::uint8_t>& out_payload,
                       std::int32_t* out_rope_delta = nullptr,
                       std::vector<VisionSpan>* out_vision = nullptr);

    // GPU-integrated disk save/restore using ModelRuntime::snapshot_full_to / restore_full_from.
    bool save_disk_branch(const model::ModelRuntime& rt, std::span<const std::int32_t> seq,
                          std::span<const VisionSpan> seq_vision = {});
    // `live` (default: this store) receives the restored state as its only linear snapshot.
    std::int32_t restore_disk(model::ModelRuntime& rt, std::uint64_t disk_id,
                              std::vector<VisionSpan>* out_vision = nullptr,
                              SessionStore* live = nullptr);

    // Pure query: position that restore_best() would reuse for (lcp, prompt_len), or 0.
    [[nodiscard]] std::int32_t preview_live_reuse(std::size_t lcp, std::size_t prompt_len) const;

    // Restores into `rt` the best snapshot for a prompt (see the reuse rule); returns the restored
    // position or 0 when none applies (the caller then resets the sequence).
    std::int32_t restore_best(model::ModelRuntime& rt, std::size_t lcp, std::size_t prompt_len);

    // Queries parked branches for the deepest reusable prefix match against `prompt`.
    [[nodiscard]] std::optional<BranchMatch> find_best_branch(
        std::span<const std::int32_t> prompt,
        std::span<const VisionSpan> prompt_vision = {}) const;

    // Parks the live runtime state + `seq` into the LRU branch cache before a diverging request
    // overwrites GPU KV/GDN state. If `protect_branch_id != 0`, that branch will not be evicted.
    // Also captures the deepest earlier linear snapshot (typically prompt-end) from `linear_source`
    // (or `this`) as a lightweight fallback checkpoint inside the same branch. `spill`: the slot's
    // KV spill (its spilled positions are read from there).
    bool park_branch(const model::ModelRuntime& rt, std::span<const std::int32_t> seq,
                     std::uint64_t protect_branch_id = 0,
                     std::span<const VisionSpan> seq_vision = {},
                     SessionStore* linear_source = nullptr,
                     const model::KvSpill* spill = nullptr);

    // Host-only branch insertion helper (used by park_branch and unit tests).
    bool park_branch_raw(std::int32_t position, std::int32_t rope_delta,
                         const io::NgramHistory& history, std::span<const std::int32_t> seq,
                         std::span<const std::uint8_t> payload,
                         std::uint64_t protect_branch_id = 0,
                         std::span<const VisionSpan> seq_vision = {},
                         std::optional<BranchCheckpoint> checkpoint = std::nullopt);

    // Restores full GPU state from the parked branch with `branch_id` (at `target_position`, or
    // the branch's full end position when 0), returning its restored position (or 0 if not found).
    // Clears the stale linear snapshots of `live` (default: this store; with several sequence
    // slots, the slot's own store) and records a fresh one at that position.
    std::int32_t restore_branch(model::ModelRuntime& rt, std::uint64_t branch_id,
                                std::int32_t target_position = 0,
                                std::vector<VisionSpan>* out_vision = nullptr,
                                SessionStore* live = nullptr);

    // Snapshots the runtime at rt.position() (> 0). Replaces a snapshot at the same position;
    // otherwise uses a free slot (pinned buffer allocated lazily) or evicts the least recently
    // used one. Returns false when no pinned buffer could be allocated.
    bool take(model::ModelRuntime& rt);

    // Begins an asynchronous D2H snapshot on rt.bg_stream() (overlapping with first_token()).
    // Caller MUST call sync_async() before any subsequent kernel mutates snapshot_regions().
    bool take_async(model::ModelRuntime& rt);
    // VRAM-staged asynchronous snapshot for mid-prefill chunk boundaries (falls back to synchronous
    // take() when VRAM headroom is insufficient for the staging buffer).
    bool take_staged_async(model::ModelRuntime& rt);
    void sync_async();

    // Drops snapshots with position > `position` (their state is past a divergence point).
    void drop_above(std::int32_t position);
    void clear() { drop_above(0); }

    [[nodiscard]] std::uint32_t slots() const noexcept { return slots_; }
    [[nodiscard]] std::uint32_t occupied() const noexcept {
        return static_cast<std::uint32_t>(entries_.size());
    }
    [[nodiscard]] std::size_t branch_count() const noexcept { return branches_.size(); }
    [[nodiscard]] std::size_t branch_bytes() const noexcept { return branch_bytes_; }
    [[nodiscard]] std::optional<std::int32_t> newest_position() const noexcept;
    [[nodiscard]] std::size_t pinned_bytes() const noexcept;

private:
    std::uint32_t slots_;
    bool mtp_layer_;
    std::uint64_t clock_          = 0;
    std::uint64_t next_branch_id_ = 1;
    std::size_t branch_budget_bytes_ = 0;
    std::size_t max_branches_        = 16;
    std::size_t branch_bytes_        = 0;
    std::vector<Entry> entries_;
    std::vector<std::unique_ptr<PinnedHostBuffer>> free_;
    std::vector<Branch> branches_;
    bool disk_enabled_           = false;
    DiskCacheConfig disk_cfg_{};
    std::uint64_t next_disk_id_  = 1;
    std::uint64_t disk_bytes_    = 0;
    std::vector<DiskEntry> disk_entries_;
    cudaEvent_t async_ready_ = nullptr;
    cudaEvent_t async_done_  = nullptr;
    bool pending_async_      = false;
};

} // namespace qwengine::engine
