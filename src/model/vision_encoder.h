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
#include <memory>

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
    // embeddings [(grid_h/2) * (grid_w/2), 2048] at `out_dev`.
    void encode_image(const uint16_t* patches_bf16_host, int32_t grid_h, int32_t grid_w,
                      __nv_bfloat16* out_dev, cudaStream_t stream);

    [[nodiscard]] std::size_t vram_bytes() const noexcept { return weights_buf_.bytes; }
    [[nodiscard]] std::size_t scratch_bytes() const noexcept { return scratch_buf_.bytes; }

private:
    VisionEncoder() = default;
    void ensure_scratch(int32_t max_patches);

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
};

}  // namespace qwengine::model
