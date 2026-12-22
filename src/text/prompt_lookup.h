// Modified for qwengine from cinference:src/models/qwen3_5/program/speculative/prompt_lookup.h @ 383e5db. See NOTICE.
#pragma once

#include "qwengine/types.h"

#include <array>
#include <cstdint>
#include <span>
#include <vector>

namespace qwengine::text {

// Prompt-lookup proposals for speculative verify trees. A proposal continues the context (whose
// last token is the round's anchor) with the tokens that followed the most recent earlier
// occurrence of its longest indexed suffix window (8, 4 or 2 tokens). Each window length keeps its
// own estimate of the probability that a proposed token is committed given that the previous one
// was, learned from how far earlier proposals matched the committed tokens; a suffix that matches
// its earlier occurrence well beyond the longest window raises the estimate of that proposal.
//
// In addition to in-context lookup, PromptLookup maintains a bounded cross-request suffix ring
// cache over recent generated outputs (windows 8 and 4; toggle via QWENGINE_SUFFIX_CACHE=0). It
// keeps separate acceptance estimates and only wins over in-context lookup when in-context has no
// match or the cross-request match has strictly higher expected accepted tokens.
class PromptLookup {
public:
    static constexpr std::array<std::uint32_t, 3> kWindows{8, 4, 2};
    static constexpr std::array<std::uint32_t, 2> kHistoryWindows{8, 4};
    static constexpr std::size_t kHistoryCapacity = 65536; // power of 2 (~256 KiB ring)

    PromptLookup();

    // Writes up to out.size() tokens and returns how many. The context is indexed incrementally;
    // one that no longer extends the indexed tokens is indexed again from the start.
    std::uint32_t propose(std::span<const TokenId> context, std::span<TokenId> out);

    // Appends a completed model output into the cross-request suffix cache so future requests
    // (e.g. repeated tool-call schemas, boilerplate, or regenerated files across sessions) can
    // reuse its continuations. Separated by a sentinel so matches never bleed across requests.
    void record_output(std::span<const TokenId> tokens);

    // Scores the last proposal against the round's committed tokens.
    void observe(std::span<const TokenId> committed);

    // Log-probability of each token of the last proposal (0 when there is none).
    [[nodiscard]] float log_probability() const noexcept;

    // Whether the last proposal is trusted enough to be verified alone, without drafting: its
    // per-token estimate is at least kConfident (0.97 is the estimate's ceiling).
    [[nodiscard]] bool confident() const noexcept;
    static constexpr float kConfident = 0.96F;

    // The in-context index of one sequence: the window tables and their estimates. An engine that
    // interleaves several sequences keeps one per sequence and swaps it in before proposing for
    // that sequence, so switching sequences neither resets nor re-indexes it. The cross-request
    // history stays shared. Swapping drops the last proposal (observe() scores nothing).
    class ContextIndex;
    void swap_context(ContextIndex& other) noexcept;

    void set_history_enabled(bool enabled) noexcept { history_enabled_ = enabled; }
    [[nodiscard]] bool history_enabled() const noexcept { return history_enabled_; }
    [[nodiscard]] bool last_proposal_from_history() const noexcept {
        return proposal_source_ == ProposalSource::History;
    }

private:
    enum class ProposalSource : std::uint8_t { None = 0, Context = 1, History = 2 };

    // Open-addressed map from a window's 64-bit hash to its latest end position.
    struct WindowTable {
        std::vector<std::uint64_t> keys;
        std::vector<std::uint32_t> ends; // end position + 1; 0 marks an empty slot
        std::size_t size = 0;

        void insert(std::uint64_t key, std::uint32_t end);
        [[nodiscard]] std::uint32_t find(std::uint64_t key) const noexcept;
        void clear() noexcept;
    };

    // Fixed-size 4-way set-associative table with per-set LRU eviction (never saturates or
    // degrades over long-running server uptime; O(1) 4-way probe).
    struct HistoryTable {
        static constexpr std::size_t kSets = 16384;
        static constexpr std::size_t kWays = 4;
        struct Slot {
            std::uint64_t key  = 0;
            std::uint64_t end1 = 0; // monotonic logical ring index + 1; 0 marks empty
        };
        std::vector<Slot> slots;

        void ensure_allocated();
        void insert(std::uint64_t key, std::uint64_t end);
        [[nodiscard]] std::uint64_t find(std::uint64_t key) const noexcept;
    };

    struct Estimate {
        double hits   = 0.0;
        double misses = 0.0;
    };

    void index_until(std::span<const TokenId> context, std::size_t end);

    std::array<WindowTable, kWindows.size()> tables_;
    std::array<Estimate, kWindows.size()> estimates_;
    std::size_t indexed_  = 0; // window end positions [0, indexed_) are in the tables
    TokenId indexed_last_ = 0;

    // Cross-request suffix cache state (persists across context resets).
    bool history_enabled_ = true;
    std::vector<TokenId> hist_ring_;
    std::uint64_t hist_pos_ = 0;
    std::array<HistoryTable, kHistoryWindows.size()> hist_tables_;
    std::array<Estimate, kHistoryWindows.size()> hist_estimates_;

    std::vector<TokenId> proposal_;
    ProposalSource proposal_source_ = ProposalSource::None;
    int proposal_window_            = -1;
    std::size_t proposal_match_     = 0; // tokens of the context suffix equal to the occurrence's
};

class PromptLookup::ContextIndex {
    friend class PromptLookup;
    std::array<WindowTable, kWindows.size()> tables_;
    std::array<Estimate, kWindows.size()> estimates_{};
    std::size_t indexed_  = 0;
    TokenId indexed_last_ = 0;
};

} // namespace qwengine::text
