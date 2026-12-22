// Modified for qwengine from cinference:src/models/qwen3_5/program/speculative/prompt_lookup.cpp @ 383e5db. See NOTICE.
#include "text/prompt_lookup.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <utility>

namespace qwengine::text {
namespace {

// Per observed round, older evidence decays so the estimate follows the output's current mode
// (free reasoning text vs. copied code).
constexpr double kDecay           = 0.9;
constexpr double kPriorHits       = 1.0;
constexpr double kPriorMisses     = 3.0;
constexpr double kHistPriorHits   = 1.0;
constexpr double kHistPriorMisses = 4.0;
constexpr double kMinimum         = 0.01;
constexpr double kMaximum         = 0.97;
// A proposal whose context suffix matches its earlier occurrence beyond the longest window is
// likely copied text: each further matched token counts as kMatchWeight prior hits, up to
// kMatchLimit matched tokens, so a long match is trusted from its first round.
constexpr std::size_t kMatchFloor = 8;
constexpr std::size_t kMatchLimit = 128;
constexpr double kMatchWeight     = 1.0;

constexpr std::size_t kHistoryMask = PromptLookup::kHistoryCapacity - 1;
constexpr TokenId kHistorySentinel = -1;
static_assert((PromptLookup::kHistoryCapacity & kHistoryMask) == 0,
              "kHistoryCapacity must be a power of 2");

std::uint64_t window_hash(const TokenId* tokens, std::uint32_t length) {
    std::uint64_t hash = 0x9e3779b97f4a7c15ULL ^ length;
    for (std::uint32_t i = 0; i < length; ++i) {
        hash ^= static_cast<std::uint32_t>(tokens[i]);
        hash *= 0xff51afd7ed558ccdULL;
        hash ^= hash >> 32;
    }
    return hash;
}

double compute_probability(double hits, double misses, std::size_t match, double prior_hits,
                           double prior_misses) noexcept {
    const double matched =
        kMatchWeight * static_cast<double>(match > kMatchFloor ? match - kMatchFloor : 0);
    const double probability =
        (hits + prior_hits + matched) / (hits + misses + prior_hits + prior_misses + matched);
    return std::clamp(probability, kMinimum, kMaximum);
}

double expected_accepted(double p, std::size_t count) noexcept {
    double sum = 0.0;
    double run = 1.0;
    for (std::size_t i = 0; i < count; ++i) {
        run *= p;
        sum += run;
    }
    return sum;
}

} // namespace

PromptLookup::PromptLookup() {
    const char* env = std::getenv("QWENGINE_SUFFIX_CACHE");
    if (env != nullptr && env[0] == '0' && env[1] == '\0') { history_enabled_ = false; }
}

void PromptLookup::WindowTable::insert(std::uint64_t key, std::uint32_t end) {
    if ((size + 1) * 2 > keys.size()) {
        std::vector<std::uint64_t> old_keys = std::move(keys);
        std::vector<std::uint32_t> old_ends = std::move(ends);
        const std::size_t capacity          = std::max<std::size_t>(4096, old_keys.size() * 2);
        keys.assign(capacity, 0);
        ends.assign(capacity, 0);
        size = 0;
        for (std::size_t slot = 0; slot < old_keys.size(); ++slot) {
            if (old_ends[slot] != 0) { insert(old_keys[slot], old_ends[slot] - 1); }
        }
    }
    const std::size_t mask = keys.size() - 1;
    for (std::size_t slot = key & mask;; slot = (slot + 1) & mask) {
        if (ends[slot] == 0) {
            keys[slot] = key;
            ends[slot] = end + 1;
            ++size;
            return;
        }
        if (keys[slot] == key) {
            ends[slot] = end + 1;
            return;
        }
    }
}

std::uint32_t PromptLookup::WindowTable::find(std::uint64_t key) const noexcept {
    if (keys.empty()) { return 0; }
    const std::size_t mask = keys.size() - 1;
    for (std::size_t slot = key & mask;; slot = (slot + 1) & mask) {
        if (ends[slot] == 0) { return 0; }
        if (keys[slot] == key) { return ends[slot]; }
    }
}

void PromptLookup::WindowTable::clear() noexcept {
    std::fill(keys.begin(), keys.end(), 0);
    std::fill(ends.begin(), ends.end(), 0);
    size = 0;
}

void PromptLookup::HistoryTable::ensure_allocated() {
    if (slots.empty()) { slots.resize(kSets * kWays); }
}

void PromptLookup::HistoryTable::insert(std::uint64_t key, std::uint64_t end) {
    ensure_allocated();
    const std::size_t base = static_cast<std::size_t>(key & (kSets - 1)) * kWays;
    std::size_t victim     = base;
    std::uint64_t min_end1 = slots[base].end1;
    for (std::size_t w = 0; w < kWays; ++w) {
        Slot& s = slots[base + w];
        if (s.end1 != 0 && s.key == key) {
            s.end1 = end + 1;
            return;
        }
        if (s.end1 < min_end1) {
            min_end1 = s.end1;
            victim   = base + w;
        }
    }
    slots[victim] = Slot{key, end + 1};
}

std::uint64_t PromptLookup::HistoryTable::find(std::uint64_t key) const noexcept {
    if (slots.empty()) { return 0; }
    const std::size_t base = static_cast<std::size_t>(key & (kSets - 1)) * kWays;
    for (std::size_t w = 0; w < kWays; ++w) {
        const Slot& s = slots[base + w];
        if (s.end1 != 0 && s.key == key) { return s.end1; }
    }
    return 0;
}

void PromptLookup::index_until(std::span<const TokenId> context, std::size_t end) {
    for (std::size_t position = indexed_; position < end; ++position) {
        for (std::size_t window = 0; window < kWindows.size(); ++window) {
            const std::uint32_t length = kWindows[window];
            if (position + 1 < length) { continue; }
            tables_[window].insert(window_hash(context.data() + position + 1 - length, length),
                                   static_cast<std::uint32_t>(position));
        }
    }
    if (end > indexed_) {
        indexed_      = end;
        indexed_last_ = context[end - 1];
    }
}

void PromptLookup::swap_context(ContextIndex& other) noexcept {
    std::swap(tables_, other.tables_);
    std::swap(estimates_, other.estimates_);
    std::swap(indexed_, other.indexed_);
    std::swap(indexed_last_, other.indexed_last_);
    proposal_.clear();
    proposal_source_ = ProposalSource::None;
    proposal_window_ = -1;
    proposal_match_  = 0;
}

void PromptLookup::record_output(std::span<const TokenId> tokens) {
    if (!history_enabled_ || tokens.size() < 5) { return; }
    if (hist_ring_.empty()) { hist_ring_.assign(kHistoryCapacity, kHistorySentinel); }
    if (hist_pos_ > 0 && hist_ring_[(hist_pos_ - 1) & kHistoryMask] != kHistorySentinel) {
        hist_ring_[hist_pos_ & kHistoryMask] = kHistorySentinel;
        ++hist_pos_;
    }
    std::size_t run_len = 0;
    for (std::size_t i = 0; i < tokens.size(); ++i) {
        const TokenId tok = tokens[i];
        if (tok < 0) {
            hist_ring_[hist_pos_ & kHistoryMask] = kHistorySentinel;
            ++hist_pos_;
            run_len = 0;
            continue;
        }
        hist_ring_[hist_pos_ & kHistoryMask] = tok;
        ++run_len;
        if (i + 1 < tokens.size() && tokens[i + 1] >= 0) {
            for (std::size_t w = 0; w < kHistoryWindows.size(); ++w) {
                const std::uint32_t len = kHistoryWindows[w];
                if (run_len < len) { continue; }
                hist_tables_[w].insert(window_hash(tokens.data() + i + 1 - len, len), hist_pos_);
            }
        }
        ++hist_pos_;
    }
}

std::uint32_t PromptLookup::propose(std::span<const TokenId> context, std::span<TokenId> out) {
    proposal_.clear();
    proposal_source_         = ProposalSource::None;
    proposal_window_         = -1;
    proposal_match_          = 0;
    const std::size_t length = context.size();
    if (indexed_ > length || (indexed_ != 0 && context[indexed_ - 1] != indexed_last_)) {
        for (WindowTable& table : tables_) { table.clear(); }
        estimates_ = {};
        indexed_   = 0;
    }
    // Windows ending before the anchor, so a match is an earlier occurrence of the suffix.
    if (length < 2 || out.empty()) { return 0; }
    index_until(context, length - 1);

    // 1. Best in-context candidate (windows 8, 4, 2).
    int ctx_window         = -1;
    std::size_t ctx_end    = 0;
    std::size_t ctx_match  = 0;
    double ctx_prob        = 0.0;
    std::size_t ctx_count  = 0;
    for (std::size_t window = 0; window < kWindows.size(); ++window) {
        const std::uint32_t size = kWindows[window];
        if (length < size + 1) { continue; }
        const TokenId* suffix    = context.data() + length - size;
        const std::uint32_t end1 = tables_[window].find(window_hash(suffix, size));
        if (end1 == 0) { continue; }
        const std::size_t end = end1 - 1;
        if (!std::equal(suffix, suffix + size, context.data() + end + 1 - size)) { continue; }
        std::size_t match = size;
        while (match < kMatchLimit && match <= end &&
               context[end - match] == context[length - 1 - match]) {
            ++match;
        }
        ctx_window = static_cast<int>(window);
        ctx_end    = end;
        ctx_match  = match;
        ctx_count  = out.size();
        ctx_prob   = compute_probability(estimates_[window].hits, estimates_[window].misses, match,
                                         kPriorHits, kPriorMisses);
        break;
    }

    // 2. Best cross-request suffix candidate (windows 8, 4).
    int hist_window         = -1;
    std::uint64_t hist_end  = 0;
    std::size_t hist_match  = 0;
    std::size_t hist_count  = 0;
    double hist_prob        = 0.0;
    if (history_enabled_ && hist_pos_ > 0 && length >= kHistoryWindows.back()) {
        const std::uint64_t hist_min =
            hist_pos_ > kHistoryCapacity ? hist_pos_ - kHistoryCapacity : 0;
        for (std::size_t w = 0; w < kHistoryWindows.size(); ++w) {
            const std::uint32_t size = kHistoryWindows[w];
            if (length < size) { continue; }
            const TokenId* suffix    = context.data() + length - size;
            const std::uint64_t end1 = hist_tables_[w].find(window_hash(suffix, size));
            if (end1 == 0) { continue; }
            const std::uint64_t end = end1 - 1;
            if (end + 1 < size || (end + 1 - size) < hist_min) { continue; }
            if (end + 1 >= hist_pos_) { continue; }
            if (hist_ring_[(end + 1) & kHistoryMask] == kHistorySentinel) { continue; }
            bool exact = true;
            for (std::uint32_t i = 0; i < size; ++i) {
                if (hist_ring_[(end + 1 - size + i) & kHistoryMask] != suffix[i]) {
                    exact = false;
                    break;
                }
            }
            if (!exact) { continue; }
            std::size_t match = size;
            while (match < kMatchLimit && end >= match && (end - match) >= hist_min &&
                   length - 1 >= match) {
                const TokenId ht = hist_ring_[(end - match) & kHistoryMask];
                if (ht == kHistorySentinel || ht != context[length - 1 - match]) { break; }
                ++match;
            }
            std::size_t count = 0;
            while (count < out.size() && end + 1 + count < hist_pos_) {
                const TokenId tok = hist_ring_[(end + 1 + count) & kHistoryMask];
                if (tok == kHistorySentinel) { break; }
                ++count;
            }
            if (count == 0) { continue; }
            hist_window = static_cast<int>(w);
            hist_end    = end;
            hist_match  = match;
            hist_count  = count;
            hist_prob   = compute_probability(hist_estimates_[w].hits, hist_estimates_[w].misses,
                                              match, kHistPriorHits, kHistPriorMisses);
            break;
        }
    }

    // 3. Arbitrate: prefer in-context unless in-context missed or history beats it by > 5%
    //    expected accepted tokens.
    const bool use_history =
        hist_window >= 0 &&
        (ctx_window < 0 ||
         expected_accepted(hist_prob, hist_count) > expected_accepted(ctx_prob, ctx_count) * 1.05);

    if (use_history) {
        for (std::size_t j = 0; j < hist_count; ++j) {
            out[j] = hist_ring_[(hist_end + 1 + j) & kHistoryMask];
        }
        proposal_.assign(out.begin(), out.begin() + static_cast<std::ptrdiff_t>(hist_count));
        proposal_source_ = ProposalSource::History;
        proposal_window_ = hist_window;
        proposal_match_  = hist_match;
        return static_cast<std::uint32_t>(hist_count);
    }

    if (ctx_window >= 0) {
        // The continuation after the occurrence; past the anchor it repeats with the period.
        const std::size_t period = length - 1 - ctx_end;
        for (std::size_t j = 0; j < ctx_count; ++j) {
            const std::size_t source = ctx_end + 1 + j;
            out[j]                   = source < length ? context[source] : out[j - period];
        }
        proposal_.assign(out.begin(), out.begin() + static_cast<std::ptrdiff_t>(ctx_count));
        proposal_source_ = ProposalSource::Context;
        proposal_window_ = ctx_window;
        proposal_match_  = ctx_match;
        return static_cast<std::uint32_t>(ctx_count);
    }
    return 0;
}

void PromptLookup::observe(std::span<const TokenId> committed) {
    if (proposal_window_ < 0 || proposal_source_ == ProposalSource::None) { return; }
    const std::size_t limit = std::min(proposal_.size(), committed.size());
    std::size_t hits        = 0;
    while (hits < limit && proposal_[hits] == committed[hits]) { ++hits; }
    Estimate& estimate = proposal_source_ == ProposalSource::History
                             ? hist_estimates_[static_cast<std::size_t>(proposal_window_)]
                             : estimates_[static_cast<std::size_t>(proposal_window_)];
    estimate.hits      = kDecay * estimate.hits + static_cast<double>(hits);
    estimate.misses    = kDecay * estimate.misses + (hits < limit ? 1.0 : 0.0);
    proposal_source_   = ProposalSource::None;
    proposal_window_   = -1;
}

float PromptLookup::log_probability() const noexcept {
    if (proposal_window_ < 0 || proposal_source_ == ProposalSource::None) { return 0.0F; }
    const bool from_hist     = proposal_source_ == ProposalSource::History;
    const Estimate& estimate = from_hist
                                   ? hist_estimates_[static_cast<std::size_t>(proposal_window_)]
                                   : estimates_[static_cast<std::size_t>(proposal_window_)];
    const double probability = compute_probability(
        estimate.hits, estimate.misses, proposal_match_,
        from_hist ? kHistPriorHits : kPriorHits, from_hist ? kHistPriorMisses : kPriorMisses);
    return static_cast<float>(std::log(probability));
}

bool PromptLookup::confident() const noexcept {
    return proposal_window_ >= 0 && proposal_source_ != ProposalSource::None &&
           log_probability() >= std::log(kConfident);
}

} // namespace qwengine::text
