#pragma once

// Native CUDA Qwen4-VL ViT vision encoder (model.visual.*):
//   - 852 MiB BF16 weights loaded from safetensors into one contiguous GPU allocation
//   - Dynamic lazy scratch buffer sized to the largest encoded image
//   - Encodes [grid_h * grid_w, 1536] BF16 patches -> [(grid_h/2)*(grid_w/2), 2048] BF16 embeddings

#include "core/arena.h"
#include "core/model_dims.h"
#include "core/safetensors.h"
#include "kernels/vision/vision.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <list>
#include <memory>
#include <tuple>
#include <unordered_map>

namespace qwengine::model {

struct VisionBlockWeights {
    const __nv_bfloat16* norm1_w = nullptr;  // [1152]
    const __nv_bfloat16* norm1_b = nullptr;  // [1152]
    const __nv_bfloat16* qkv_w   = nullptr;  // [3456, 1152]
    const __nv_bfloat16* qkv_b   = nullptr;  // [3456]
    const __nv_bfloat16* proj_w  = nullptr;  // [1152, 1152]
    const __nv_bfloat16* proj_b  = nullptr;  // [1152]
    const __nv_bfloat16* norm2_w = nullptr;  // [1152]
    const __nv_bfloat16* norm2_b = nullptr;  // [1152]
    const __nv_bfloat16* fc1_w   = nullptr;  // [4304, 1152]
    const __nv_bfloat16* fc1_b   = nullptr;  // [4304]
    const __nv_bfloat16* fc2_w   = nullptr;  // [1152, 4304]
    const __nv_bfloat16* fc2_b   = nullptr;  // [1152]
};

class VisionEncoder {
public:
    // Loads model.visual.* BF16 weights from `sf` if present; returns nullptr for text-only checkpoints.
    static std::unique_ptr<VisionEncoder> try_load(const SafetensorsModel& sf, cudaStream_t stream);

    VisionEncoder(const VisionEncoder&)            = delete;
    VisionEncoder& operator=(const VisionEncoder&) = delete;

    // Encodes one image's host BF16 patches [grid_h * grid_w, 1536] into device BF16
    // embeddings [(grid_h/2) * (grid_w/2), 2048] at `out_dev`. When `content_hash != 0`, caches
    // the resulting embeddings in a bounded GPU LRU cache (64 MiB) for instant multi-turn hits.
    void encode_image(const uint16_t* patches_bf16_host, int32_t grid_h, int32_t grid_w,
                      __nv_bfloat16* out_dev, cudaStream_t stream, uint64_t content_hash = 0);

    [[nodiscard]] std::size_t vram_bytes() const noexcept { return weights_buf_.bytes; }
    [[nodiscard]] std::size_t scratch_bytes() const noexcept { return scratch_buf_.bytes; }
    // Whether encode_image would copy this image from the embedding cache.
    [[nodiscard]] bool is_cached(uint64_t content_hash, int32_t grid_h, int32_t grid_w) const;
    // Device bytes encoding uncached images of up to `max_patches` patches, adding
    // `new_cache_bytes` of cacheable embeddings, may allocate beyond what the encoder holds now
    // (at the peak: a grown scratch buffer is allocated before the old one is freed; the cache
    // grows at most to its 64 MiB bound).
    [[nodiscard]] std::size_t encode_growth_bytes(int32_t max_patches,
                                                  std::size_t new_cache_bytes) const;
    static constexpr std::size_t kEmbedCacheMaxBytes   = 64ULL << 20;
    // Grows the scratch buffer to fit images of up to `max_patches` patches. Called once with a
    // request's largest uncached image before encoding it, so its images never grow the scratch
    // one after another (each growth briefly holds the old and the new buffer).
    void ensure_scratch(int32_t max_patches);

private:
    VisionEncoder() = default;

    DeviceBuffer weights_buf_;
    const __nv_bfloat16* patch_proj_w_  = nullptr;  // [1152, 1536]
    const __nv_bfloat16* patch_proj_b_  = nullptr;  // [1152]
    const __nv_bfloat16* pos_embed_w_   = nullptr;  // [2304, 1152]
    std::array<VisionBlockWeights, dims::kVisionDepth> blocks_{};
    const __nv_bfloat16* merger_norm_w_ = nullptr;  // [1152]
    const __nv_bfloat16* merger_norm_b_ = nullptr;  // [1152]
    const __nv_bfloat16* merger_fc1_w_  = nullptr;  // [4608, 4608]
    const __nv_bfloat16* merger_fc1_b_  = nullptr;  // [4608]
    const __nv_bfloat16* merger_fc2_w_  = nullptr;  // [2048, 4608]
    const __nv_bfloat16* merger_fc2_b_  = nullptr;  // [2048]

    kernels::VisionCublas cublas_;
    DeviceBuffer cublas_ws_;
    DeviceBuffer scratch_buf_;
    int32_t scratch_cap_patches_ = 0;

    // Slice pointers inside scratch_buf_.
    __nv_bfloat16* ws_patches_ = nullptr;  // [N, 1536]
    __nv_bfloat16* ws_x_       = nullptr;  // [N, 1152]
    __nv_bfloat16* ws_norm_    = nullptr;  // [N, 1152]
    __nv_bfloat16* ws_qkv_     = nullptr;  // [N, 3456] (also aliases ws_mlp_ [N, 4304]!)
    __nv_bfloat16* ws_q_       = nullptr;  // [16, N, 72]
    __nv_bfloat16* ws_k_       = nullptr;  // [16, N, 72]
    __nv_bfloat16* ws_v_       = nullptr;  // [16, N, 72]
    __nv_bfloat16* ws_tmp_     = nullptr;  // [N, 1152]

    // Bounded GPU LRU cache of encoded vision embeddings keyed by (content_hash, grid_h, grid_w).
    struct EmbedCacheKey {
        uint64_t hash  = 0;
        int32_t grid_h = 0;
        int32_t grid_w = 0;
        bool operator==(const EmbedCacheKey& o) const noexcept {
            return hash == o.hash && grid_h == o.grid_h && grid_w == o.grid_w;
        }
    };
    struct EmbedCacheKeyHash {
        std::size_t operator()(const EmbedCacheKey& k) const noexcept {
            return static_cast<std::size_t>(k.hash ^ (uint64_t(k.grid_h) << 32) ^ uint64_t(k.grid_w));
        }
    };
    struct EmbedCacheEntry {
        EmbedCacheKey key;
        DeviceBuffer buf;
    };
    static constexpr std::size_t kEmbedCacheMaxEntries = 16;
    std::list<EmbedCacheEntry> embed_lru_;
    std::unordered_map<EmbedCacheKey, std::list<EmbedCacheEntry>::iterator, EmbedCacheKeyHash>
        embed_index_;
    std::size_t embed_cache_bytes_ = 0;
};

}  // namespace qwengine::model
