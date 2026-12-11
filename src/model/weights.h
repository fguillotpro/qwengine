#pragma once

// Device-resident weights of Qwen4-35B-A3B loaded directly from a Hugging Face safetensors
// directory (RadixArk/Qwen4-35B-A3B-NVFP4):
//   - Dense weights (40 layers + final mixer + PLE dense + lm_head + MTP dense): quantized from
//     BF16 to FP8-E4M3 row-scaled on GPU during load (~2.32 GB VRAM), with optional BF16 copies.
//   - Routed experts (40 layers x 256 experts): loaded verbatim in NVFP4 (group_size=16,
//     interleaved gate|up rows + separate gate/up/down weight_scale_2, ~18.12 GB VRAM).
//   - MTP routed experts (256 BF16 experts): quantized on GPU to NVFP4 during load (~0.45 GB VRAM).
//   - Token embedding (248320 x 2048 BF16, 1.02 GB): host-mapped pinned memory (zero VRAM).

#include "core/arena.h"
#include "core/host_memory.h"
#include "core/model_dims.h"
#include "core/safetensors.h"
#include "kernels/moe/moe.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <array>
#include <cstdint>
#include <vector>

namespace qwengine::model {

struct Fp8Weight {
    const std::uint8_t* codes   = nullptr;
    const __nv_bfloat16* scales = nullptr;
    const __nv_bfloat16* bf16   = nullptr;
    std::int32_t n = 0, k = 0;
};

struct Bf16Weight {
    const __nv_bfloat16* data = nullptr;
    std::int32_t n = 0, k = 0;
};

struct F32Weight {
    const float* data  = nullptr;
    std::int32_t count = 0;
};

struct GrWeights {
    F32Weight hc_norm;   // [8192]
    Fp8Weight down;      // [256, 8192]
    Fp8Weight up;        // [8192, 256], dim-major row d*4+s
    Bf16Weight inject;   // [4, 8192]
};

struct MixerWeights {
    F32Weight hc_norm;
    Fp8Weight down;
    Fp8Weight up;
};

struct GdnWeights {
    Fp8Weight qkvz;     // [12288, 2048]
    Bf16Weight ab;      // [64, 2048]
    F32Weight conv;     // [8192][4]
    F32Weight A_log;    // [32]
    F32Weight dt_bias;  // [32]
    F32Weight norm;     // [128], plain w
    Fp8Weight out;      // [2048, 4096]
};

struct QsaWeights {
    Fp8Weight qkv;         // [9216, 2048]
    F32Weight q_norm;      // [256]
    F32Weight k_norm;      // [256]
    Fp8Weight o;           // [2048, 4096]
    Bf16Weight idx_qk;     // [640, 2048]
    F32Weight idx_q_norm;  // [128]
    F32Weight idx_k_norm;  // [128]
};

struct MoeWeights {
    Bf16Weight router;         // [260, 2048] = router | shared gate | 3 zero-pad rows
    Fp8Weight shared_gate_up;  // [1024, 2048]
    Fp8Weight shared_down;     // [2048, 512]
};

struct PleWeights {
    Fp8Weight key;        // [8192, 2048]
    Fp8Weight value;      // [2048, 2048]
    F32Weight norm_key;   // [8192]
    F32Weight norm_query; // [8192]
    F32Weight norm_conv;  // [8192]
    F32Weight conv;       // [8192][4]
};

struct LayerWeights {
    bool qsa = false;
    GrWeights attn_gr;
    GrWeights mlp_gr;
    GdnWeights gdn;
    QsaWeights attn;
    MoeWeights moe;
    kernels::Nvfp4Experts experts;
};

struct MtpWeights {
    Fp8Weight fc_embedding;          // [2048, 2048]
    Fp8Weight fc_hidden;             // [2048, 2048]
    F32Weight pre_fc_norm_embedding; // [2048]
    F32Weight pre_fc_norm_hidden;    // [8192]
    GrWeights attn_gr;
    GrWeights mlp_gr;
    QsaWeights attn;
    MoeWeights moe;
    MixerWeights mixer;
    kernels::Nvfp4Experts experts;
};

struct EmbeddingTable {
    const __nv_bfloat16* host   = nullptr;
    const __nv_bfloat16* device = nullptr;
    std::int32_t rows = 0, cols = 0;
};

struct WeightsOptions {
    bool dense_bf16                  = false;
    bool load_mtp_experts            = true;
    int read_threads                 = 8;
    std::uint64_t embed_vram_reserve = 4ull << 30;
};

struct WeightsLoadStats {
    double load_seconds          = 0.0;
    std::uint64_t bytes_read     = 0;
    std::uint64_t h2d_bytes      = 0;
    std::uint64_t dense_vram     = 0;
    std::uint64_t experts_vram   = 0;
    std::uint64_t mtp_vram       = 0;
};

class ModelWeights {
public:
    static ModelWeights load(const SafetensorsModel& model, cudaStream_t stream,
                             const WeightsOptions& options = {});

    ModelWeights()                                 = default;
    ModelWeights(ModelWeights&&) noexcept          = default;
    ModelWeights& operator=(ModelWeights&&) noexcept = default;

    [[nodiscard]] const LayerWeights& layer(int i) const { return layers_.at(std::size_t(i)); }
    [[nodiscard]] const Fp8Weight& lm_head() const noexcept { return lm_head_; }
    [[nodiscard]] const MixerWeights& mixer() const noexcept { return mixer_; }
    [[nodiscard]] const PleWeights& ple() const noexcept { return ple_; }
    [[nodiscard]] const MtpWeights& mtp() const noexcept { return mtp_; }
    [[nodiscard]] const EmbeddingTable& embedding() const noexcept { return embedding_; }
    [[nodiscard]] bool has_bf16() const noexcept { return bf16_.bytes != 0; }
    [[nodiscard]] bool has_mtp() const noexcept { return mtp_.experts.w13 != nullptr; }

    void build_draft_head(const std::vector<std::int32_t>& vocab, cudaStream_t stream);
    void update_fp8_weight(const Fp8Weight& target, const __nv_bfloat16* d_bf16, cudaStream_t stream);
    void update_bf16_weight(const Bf16Weight& target, const __nv_bfloat16* d_bf16, cudaStream_t stream);
    [[nodiscard]] const Fp8Weight& draft_head() const noexcept { return draft_head_; }
    [[nodiscard]] const std::int32_t* draft_vocab() const noexcept { return draft_vocab_; }

    [[nodiscard]] std::uint64_t dense_vram_bytes() const noexcept {
        return dense_.bytes + bf16_.bytes + draft_.bytes;
    }
    [[nodiscard]] std::uint64_t experts_vram_bytes() const noexcept { return experts_.bytes; }
    [[nodiscard]] std::uint64_t vram_bytes() const noexcept {
        return dense_.bytes + bf16_.bytes + experts_.bytes + draft_.bytes + embed_dev_.bytes;
    }
    [[nodiscard]] std::uint64_t host_bytes() const noexcept { return embed_.size(); }
    [[nodiscard]] const WeightsLoadStats& stats() const noexcept { return stats_; }

private:
    DeviceBuffer dense_;
    DeviceBuffer bf16_;
    DeviceBuffer experts_;  // 40 main layers (+ optional MTP layer) NVFP4 experts
    DeviceBuffer embed_dev_;
    HostRegion embed_;
    std::array<LayerWeights, dims::kLayers> layers_{};
    Fp8Weight lm_head_;
    MixerWeights mixer_;
    PleWeights ple_;
    MtpWeights mtp_;
    EmbeddingTable embedding_;
    DeviceBuffer draft_;
    Fp8Weight draft_head_;
    const std::int32_t* draft_vocab_ = nullptr;
    WeightsLoadStats stats_;
};

}  // namespace qwengine::model
