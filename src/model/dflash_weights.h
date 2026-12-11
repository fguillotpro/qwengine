#pragma once

// Device-resident weights and config for a DFlash2 block-diffusion draft checkpoint:
//   - Linear projections (fc, per-layer attention/mlp conv projections, fused qkv_proj with zero-copy
//     kv_proj slice, o_proj, fused gate_up_proj, down_proj): quantized from BF16 to FP8-E4M3 row-scaled
//     on GPU at load (~268 MB VRAM; optional BF16 copies when dense_bf16=true).
//   - Norms, dynamic conv base_kernels, candidate selector hidden_projection and predecessor/successor
//     codebooks: kept in BF16 (~255 MB VRAM).

#include "core/arena.h"
#include "kernels/dflash/dflash.h"
#include "model/weights.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <array>
#include <cstdint>
#include <filesystem>

namespace qwengine::model {

struct DFlashConfig {
    std::int32_t hidden_size       = kernels::kDflashHidden;
    std::int32_t num_layers        = kernels::kDflashLayers;
    std::int32_t intermediate_size = 6144;
    std::int32_t num_q_heads       = kernels::kDflashQHeads;
    std::int32_t num_kv_heads      = kernels::kDflashKvHeads;
    std::int32_t head_dim          = kernels::kDflashHeadDim;
    std::int32_t sliding_window    = kernels::kDflashSlidingWindow;
    std::int32_t block_size        = kernels::kDflashBlockSize;
    std::int32_t mask_token_id     = 248077;
    std::int32_t selector_rank     = kernels::kDflashSelectorRank;
    std::int32_t selector_top_k    = kernels::kDflashSelectorTopK;
    float rms_norm_eps             = 1e-6f;
    double rope_theta              = 1e7;
    bool is_causal                 = true;
    // Zero-based target decoder layer IDs whose completed output is tapped via the next layer's
    // attn_gr mix (i.e. tap s is captured at target layer target_layer_ids[s] + 1).
    std::array<std::int32_t, kernels::kDflashNumTaps> target_layer_ids{19, 23, 27, 31, 35};
};

struct DFlashConvWeights {
    const __nv_bfloat16* base_kernel = nullptr;  // BF16 [2][2][2048]
    Fp8Weight kernel_projection;                 // [512, 2048]
};

struct DFlashLayerWeights {
    const __nv_bfloat16* input_layernorm          = nullptr;  // BF16 [2048]
    const __nv_bfloat16* post_attention_layernorm = nullptr;  // BF16 [2048]
    const __nv_bfloat16* q_norm                   = nullptr;  // BF16 [128]
    const __nv_bfloat16* k_norm                   = nullptr;  // BF16 [128]
    DFlashConvWeights attention_conv;
    DFlashConvWeights mlp_conv;
    Fp8Weight qkv_proj;      // [2560, 2048] = q [2048] | k [256] | v [256]
    Fp8Weight kv_proj;       // [512, 2048] zero-copy view into rows 2048..2559 of qkv_proj
    Fp8Weight o_proj;        // [2048, 2048]
    Fp8Weight gate_up_proj;  // [12288, 2048] = gate [6144] | up [6144]
    Fp8Weight down_proj;     // [2048, 6144]
};

struct DFlashSelectorWeights {
    Bf16Weight hidden_projection;              // [256, 2048]
    const __nv_bfloat16* predecessor_codebook = nullptr;  // BF16 [248320, 256]
    const __nv_bfloat16* successor_codebook   = nullptr;  // BF16 [248320, 256]
};

class DFlashWeights {
public:
    static DFlashWeights load(const std::filesystem::path& dflash_dir, cudaStream_t stream,
                              bool dense_bf16 = false);

    DFlashWeights()                                    = default;
    DFlashWeights(DFlashWeights&&) noexcept            = default;
    DFlashWeights& operator=(DFlashWeights&&) noexcept = default;

    [[nodiscard]] bool loaded() const noexcept { return fc_.codes != nullptr; }
    [[nodiscard]] const DFlashConfig& config() const noexcept { return cfg_; }
    [[nodiscard]] const Fp8Weight& fc() const noexcept { return fc_; }
    [[nodiscard]] const __nv_bfloat16* hidden_norm() const noexcept { return hidden_norm_; }
    [[nodiscard]] const __nv_bfloat16* norm() const noexcept { return norm_; }
    [[nodiscard]] const DFlashLayerWeights& layer(int i) const {
        return layers_.at(std::size_t(i));
    }
    [[nodiscard]] const DFlashSelectorWeights& selector() const noexcept { return selector_; }
    [[nodiscard]] std::uint64_t vram_bytes() const noexcept { return fp8_.bytes + bf16_.bytes; }
    [[nodiscard]] bool codebooks_in_vram() const noexcept { return codebooks_host_.size() == 0; }
    [[nodiscard]] std::uint64_t bytes_read() const noexcept { return bytes_read_; }

    // Returns tap slot 0..4 if main decoder layer `l` is a capture site (`target_layer_ids[s] + 1`),
    // or -1 otherwise.
    [[nodiscard]] std::int32_t tap_slot_for_layer(std::int32_t l) const noexcept {
        for (std::int32_t s = 0; s < kernels::kDflashNumTaps; ++s) {
            if (cfg_.target_layer_ids[std::size_t(s)] + 1 == l) return s;
        }
        return -1;
    }

private:
    DFlashConfig cfg_;
    DeviceBuffer fp8_;
    DeviceBuffer bf16_;
    HostRegion codebooks_host_;
    Fp8Weight fc_;
    const __nv_bfloat16* hidden_norm_ = nullptr;
    const __nv_bfloat16* norm_        = nullptr;
    std::array<DFlashLayerWeights, kernels::kDflashLayers> layers_{};
    DFlashSelectorWeights selector_;
    std::uint64_t bytes_read_ = 0;
};

}  // namespace qwengine::model
