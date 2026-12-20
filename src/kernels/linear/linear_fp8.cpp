// Modified for qwengine from cinference:src/ops/linear/fp8/fp8_dispatch.cpp @ 383e5db. See NOTICE.
// qwengine: (N, K, epilogue) registry with measured A8 thresholds and forced-path selection.

#include "core/device.h"
#include "kernels/linear/fp8/fp8_a8.h"
#include "kernels/linear/fp8/fp8_shapes.h"
#include "kernels/linear/linear.h"

#ifndef QWENGINE_ENABLE_FP8_MMA
#define QWENGINE_ENABLE_FP8_MMA 1
#endif

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <stdexcept>
#include <string>

namespace qwengine::kernels {
namespace {

using detail::Fp8ShapeEntry;

const std::array kShapes{&detail::kFp8N12288K2048,       &detail::kFp8N9216K2048,
                         &detail::kFp8N2048K4096,        &detail::kFp8N1024K2048,
                         &detail::kFp8N2048K512,         &detail::kFp8N256K8192,
                         &detail::kFp8N8192K256,         &detail::kFp8N8192K2048,
                         &detail::kFp8N2048K2048,        &detail::kFp8N248320K2048,
                         &detail::kFp8N8192K2048Head,    &detail::kFp8N16384K2048,
                         &detail::kFp8N32768K2048,       &detail::kFp8N49152K2048,
                         &detail::kFp8N512K2048,         &detail::kFp8N2560K2048,
                         &detail::kFp8N12288K2048SwiGlu, &detail::kFp8N2048K6144,
                         &detail::kFp8N2048K10240,
                         // DMTP draft (after the same-(N, K) entries: find_shape(n, k) keeps them).
                         &detail::kFp8N1024K2048Store,   &detail::kFp8N2048K4096Store,
                         &detail::kFp8N2048K512Store};

const Fp8ShapeEntry* find_shape(std::int32_t n, std::int32_t k) {
    for (const auto* shape : kShapes)
        if (shape->n == n && shape->k == k) return shape;
    return nullptr;
}

const Fp8ShapeEntry* find_shape(std::int32_t n, std::int32_t k, LinearEpilogue epilogue) {
    for (const auto* shape : kShapes)
        if (shape->n == n && shape->k == k && shape->epilogue == epilogue) return shape;
    return nullptr;
}

const Fp8ShapeEntry& require_shape(std::int32_t n, std::int32_t k) {
    const auto* shape = find_shape(n, k);
    if (shape == nullptr) {
        throw std::invalid_argument("linear_fp8: unregistered shape N=" + std::to_string(n) +
                                    " K=" + std::to_string(k));
    }
    return *shape;
}

std::int32_t env_a8_min_tokens() {
    static const std::int32_t threshold = [] {
        if (const char* v = std::getenv("QWENGINE_FP8_A8_MIN_TOKENS")) {
            const int n = std::atoi(v);
            if (n > 0) return static_cast<std::int32_t>(n);
        }
        return std::numeric_limits<std::int32_t>::max();
    }();
    return threshold;
}

bool aligned(const void* p, std::uintptr_t a) {
    return (reinterpret_cast<std::uintptr_t>(p) & (a - 1)) == 0;
}

bool fp8_a8_available() noexcept {
#if QWENGINE_ENABLE_FP8_MMA
    return current_device_supports_fp8_mma();
#else
    return false;
#endif
}

} // namespace

const char* linear_epilogue_name(LinearEpilogue epilogue) {
    switch (epilogue) {
    case LinearEpilogue::StoreBf16: return "StoreBf16";
    case LinearEpilogue::StoreF32: return "StoreF32";
    case LinearEpilogue::GrWrite: return "GrWrite";
    case LinearEpilogue::SwiGlu: return "SwiGlu";
    case LinearEpilogue::SharedScale: return "SharedScale";
    case LinearEpilogue::SiluQuarter: return "SiluQuarter";
    case LinearEpilogue::GrMix: return "GrMix";
    }
    return "?";
}

bool linear_fp8_registered(std::int32_t n, std::int32_t k, LinearEpilogue epilogue) {
    return find_shape(n, k, epilogue) != nullptr;
}

std::int32_t linear_fp8_a8_min_tokens(std::int32_t n, std::int32_t k) {
    const auto& shape = require_shape(n, k);
    return (!fp8_a8_available() || shape.a8 == nullptr) ? std::numeric_limits<std::int32_t>::max()
                                                        : shape.a8_min_tokens;
}

bool linear_fp8_has_a8(std::int32_t n, std::int32_t k) {
    return fp8_a8_available() && require_shape(n, k).a8 != nullptr;
}

std::size_t linear_fp8_workspace_bytes(std::int32_t n, std::int32_t k, std::int32_t max_tokens) {
    if (max_tokens <= 0) throw std::invalid_argument("linear_fp8_workspace_bytes: max_tokens <= 0");
    const auto& shape = require_shape(n, k);
    // Covers a forced A8 call at any T as well as the automatic choice.
    return shape.a8 == nullptr ? 0 : detail::fp8_a8_workspace_bytes(max_tokens, k);
}

void linear_fp8(const __nv_bfloat16* x, std::int32_t tokens, const Fp8RowWeight& weight,
                const LinearEpilogueParams& epilogue, void* workspace, std::size_t workspace_bytes,
                cudaStream_t stream, Fp8LinearPath path, bool batched) {
    const auto* shape_ptr = find_shape(weight.n, weight.k, epilogue.kind);
    if (shape_ptr == nullptr) {
        const auto& any = require_shape(weight.n, weight.k);
        throw std::invalid_argument(std::string("linear_fp8: N=") + std::to_string(weight.n) +
                                    " K=" + std::to_string(weight.k) + " is registered with " +
                                    linear_epilogue_name(any.epilogue) + ", not " +
                                    linear_epilogue_name(epilogue.kind));
    }
    const auto& shape = *shape_ptr;
    if (tokens <= 0) throw std::invalid_argument("linear_fp8: tokens must be positive");
    if (x == nullptr || weight.codes == nullptr || weight.scales == nullptr) {
        throw std::invalid_argument("linear_fp8: null input or weight");
    }
    if (!aligned(x, 16) || !aligned(weight.codes, 16) || !aligned(weight.scales, 4)) {
        throw std::invalid_argument("linear_fp8: misaligned input or weight");
    }
    detail::require_epilogue_pointers(epilogue);

    detail::Fp8Call call{x, tokens, weight.codes, weight.scales, &epilogue, {}, stream};
    if (weight.is_int8) {
        if (shape.a16_int8 == nullptr) {
            throw std::invalid_argument("linear_fp8: shape has no INT8 path");
        }
        static const std::int32_t int8_min_override = [] {
            const char* v = std::getenv("QWENGINE_INT8_A8_MIN_T");
            return v ? std::atoi(v) : -1;
        }();
        const std::int32_t eff_min =
            int8_min_override > 0 ? int8_min_override : shape.int8_a8_min_tokens;
        bool use_a8 = false;
        switch (path) {
        case Fp8LinearPath::Auto: use_a8 = shape.a8_int8 != nullptr && tokens >= eff_min; break;
        case Fp8LinearPath::A16: use_a8 = false; break;
        case Fp8LinearPath::A8:
            if (shape.a8_int8 == nullptr)
                throw std::invalid_argument("linear_fp8: shape has no INT8 A8 path");
            use_a8 = true;
            break;
        }
        if (weight.is_h64) {
            if (use_a8) {
                if (shape.a8_int8_h64 == nullptr)
                    throw std::invalid_argument("linear_fp8: shape has no INT8 H64 A8 path");
                call.a8 = detail::fp8_a8_workspace(workspace, workspace_bytes, tokens, weight.k);
                shape.a8_int8_h64(call);
            } else if (shape.a16_int8_h64 != nullptr && tokens <= [] {
                           static const int max_t = [] {
                               const char* v = std::getenv("QWENGINE_H64_INREG_MAX_T");
                               return v ? std::atoi(v) : 1;
                           }();
                           return max_t;
                       }()) {
                shape.a16_int8_h64(call);
            } else {
                // 5 <= T < 256 (above INREG_MAX_T, or forced A16 at large T): rotate x into scratch in chunks, then run a16_int8.
                const std::size_t row_bytes = static_cast<std::size_t>(weight.k) * sizeof(__nv_bfloat16);
                const std::int32_t max_chunk =
                    workspace != nullptr ? static_cast<std::int32_t>(workspace_bytes / row_bytes) : 0;
                if (max_chunk <= 0) {
                    throw std::invalid_argument("linear_fp8: H64 A16 workspace too small");
                }
                auto* x_rot = static_cast<__nv_bfloat16*>(workspace);
                for (std::int32_t off = 0; off < tokens; off += max_chunk) {
                    const std::int32_t cnt = std::min(max_chunk, tokens - off);
                    const LinearEpilogueParams sub_ep =
                        detail::offset_epilogue_tokens(epilogue, off, weight.n);
                    detail::launch_h64_bf16(x + static_cast<std::int64_t>(off) * weight.k, x_rot,
                                            cnt, weight.k, stream);
                    detail::Fp8Call sub = call;
                    sub.x        = x_rot;
                    sub.tokens   = cnt;
                    sub.epilogue = &sub_ep;
                    shape.a16_int8(sub);
                }
            }
            return;
        }
        if (use_a8) {
            call.a8 = detail::fp8_a8_workspace(workspace, workspace_bytes, tokens, weight.k);
            shape.a8_int8(call);
        } else {
            shape.a16_int8(call);
        }
        return;
    }

    const bool hw_a8 = fp8_a8_available();
    static const std::int32_t fp8_min_override = [] {
        const char* v = std::getenv("QWENGINE_FP8_A8_MIN_T");
        return v ? std::atoi(v) : -1;
    }();
    const std::int32_t eff_fp8_min =
        fp8_min_override > 0 ? fp8_min_override : shape.a8_min_tokens;
    bool use_a8 = false;
    switch (path) {
    case Fp8LinearPath::Auto: {
        const std::int32_t thresh = std::min(eff_fp8_min, env_a8_min_tokens());
        use_a8                    = hw_a8 && shape.a8 != nullptr && tokens >= thresh;
        break;
    }
    case Fp8LinearPath::A16: use_a8 = false; break;
    case Fp8LinearPath::A8:
        if (!hw_a8) {
            throw std::invalid_argument(
                "linear_fp8: A8 FP8 MMA path requires sm_89 or newer (use Auto/A16 on Ampere)");
        }
        if (shape.a8 == nullptr) throw std::invalid_argument("linear_fp8: shape has no A8 path");
        use_a8 = true;
        break;
    }
    if (use_a8) {
        call.a8 = detail::fp8_a8_workspace(workspace, workspace_bytes, tokens, weight.k);
        shape.a8(call);
    } else if (batched && shape.a16_batched != nullptr) {
        shape.a16_batched(call);
    } else {
        shape.a16(call);
    }
}

} // namespace qwengine::kernels
