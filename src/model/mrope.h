#pragma once

// 3D mRoPE position bookkeeping for prefill (host only, no CUDA).
//
// Qwen4-VL positions (text/frontend.cpp, HF get_rope_index): a text token sits one past the
// largest position used so far on any axis; an image's tokens share one temporal position and
// spread over (h, w). After tokens [0, p) a text continuation therefore starts at
//   next(p) = max over [0, p) of max(t, h, w) + 1   (0 for p = 0),
// i.e. at p + delta(p) with delta(p) = next(p) - p. Only images that lie wholly before p shift it
// (a partly processed image counts with its processed rows); at the prompt end delta equals the
// prompt's mrope delta. Decode and text-only prefill continue at seq_pos + delta.

#include <algorithm>
#include <cstdint>

namespace qwengine::model {

// next(end) given next(begin) = `next`, from the full-prompt position arrays.
[[nodiscard]] inline int32_t mrope_next_position(const int32_t* t, const int32_t* h,
                                                 const int32_t* w, int32_t begin, int32_t end,
                                                 int32_t next) noexcept {
    for (int32_t i = begin; i < end; ++i) {
        next = std::max(next, std::max({t[i], h[i], w[i]}) + 1);
    }
    return next;
}

}  // namespace qwengine::model
