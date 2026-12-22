#include "model/vision_encoder.h"

#include "core/device.h"
#include "core/host_memory.h"

#include <spdlog/spdlog.h>

#include <algorithm>
#include <chrono>
#include <stdexcept>
#include <string>
#include <vector>

namespace qwengine::model {
namespace {

constexpr std::size_t kAlign = 256;
constexpr std::size_t align_up(std::size_t v) { return (v + kAlign - 1) & ~(kAlign - 1); }

struct TensorPlan {
    std::string name;
    int64_t expected_elems        = 0;
    std::size_t offset            = 0;
    const __nv_bfloat16** dst_ptr = nullptr;
};

// Scratch buffer of ensure_scratch(cap) (cap = max(patches, 4096)): slice offsets and the total.
struct ScratchLayout {
    std::size_t patches = 0, x = 0, norm = 0, wide = 0, q = 0, k = 0, v = 0, tmp = 0, total = 0;
};

ScratchLayout scratch_layout(int32_t cap) {
    const auto bytes_bf16 = [](int64_t elems) -> std::size_t {
        return align_up(static_cast<std::size_t>(elems) * sizeof(__nv_bfloat16));
    };
    const std::size_t sz_patches = bytes_bf16(int64_t(cap) * dims::kVisionPatchDim);  // 1536
    const std::size_t sz_x       = bytes_bf16(int64_t(cap) * dims::kVisionHidden);    // 1152
    const std::size_t sz_norm    = bytes_bf16(int64_t(cap) * dims::kVisionHidden);    // 1152
    // Shared between qkv [N, 3456], mlp_fc1 [N, 4304], and merger_fc1 [N/4, 4608] (N * 1152).
    const std::size_t sz_wide    = bytes_bf16(int64_t(cap) * dims::kVisionInter);     // 4304
    const std::size_t sz_qkv_one = bytes_bf16(int64_t(cap) * dims::kVisionHidden);    // 1152
    const std::size_t sz_tmp     = bytes_bf16(int64_t(cap) * dims::kVisionHidden);    // 1152

    ScratchLayout l;
    std::size_t off = 0;
    l.patches = off; off += sz_patches;
    l.x       = off; off += sz_x;
    l.norm    = off; off += sz_norm;
    l.wide    = off; off += sz_wide;
    l.q       = off; off += sz_qkv_one;
    l.k       = off; off += sz_qkv_one;
    l.v       = off; off += sz_qkv_one;
    l.tmp     = off; off += sz_tmp;
    l.total   = off;
    return l;
}

constexpr int32_t kMinScratchPatches = 4096;  // avoids repeated reallocs on small images

}  // namespace

std::unique_ptr<VisionEncoder> VisionEncoder::try_load(const SafetensorsModel& sf,
                                                       cudaStream_t stream) {
    if (!sf.contains("model.visual.patch_embed.proj.weight")) {
        return nullptr;
    }
    const auto t0 = std::chrono::steady_clock::now();
    std::unique_ptr<VisionEncoder> enc(new VisionEncoder());

    std::vector<TensorPlan> plan;
    plan.reserve(340);
    std::size_t cur = 0;

    auto add = [&](std::string name, int64_t elems, const __nv_bfloat16** dst) {
        const std::size_t off = align_up(cur);
        cur                   = off + static_cast<std::size_t>(elems) * sizeof(__nv_bfloat16);
        plan.push_back(TensorPlan{std::move(name), elems, off, dst});
    };

    add("model.visual.patch_embed.proj.weight",
        int64_t(dims::kVisionHidden) * dims::kVisionPatchDim, &enc->patch_proj_w_);
    add("model.visual.patch_embed.proj.bias", dims::kVisionHidden, &enc->patch_proj_b_);
    add("model.visual.pos_embed.weight", int64_t(dims::kVisionPosEmbed) * dims::kVisionHidden,
        &enc->pos_embed_w_);

    for (int32_t i = 0; i < dims::kVisionDepth; ++i) {
        const std::string pfx = "model.visual.blocks." + std::to_string(i) + ".";
        auto& b               = enc->blocks_[static_cast<std::size_t>(i)];
        add(pfx + "norm1.weight", dims::kVisionHidden, &b.norm1_w);
        add(pfx + "norm1.bias", dims::kVisionHidden, &b.norm1_b);
        add(pfx + "attn.qkv.weight", int64_t(dims::kVisionQkvRows) * dims::kVisionHidden, &b.qkv_w);
        add(pfx + "attn.qkv.bias", dims::kVisionQkvRows, &b.qkv_b);
        add(pfx + "attn.proj.weight", int64_t(dims::kVisionHidden) * dims::kVisionHidden,
            &b.proj_w);
        add(pfx + "attn.proj.bias", dims::kVisionHidden, &b.proj_b);
        add(pfx + "norm2.weight", dims::kVisionHidden, &b.norm2_w);
        add(pfx + "norm2.bias", dims::kVisionHidden, &b.norm2_b);
        add(pfx + "mlp.linear_fc1.weight", int64_t(dims::kVisionInter) * dims::kVisionHidden,
            &b.fc1_w);
        add(pfx + "mlp.linear_fc1.bias", dims::kVisionInter, &b.fc1_b);
        add(pfx + "mlp.linear_fc2.weight", int64_t(dims::kVisionHidden) * dims::kVisionInter,
            &b.fc2_w);
        add(pfx + "mlp.linear_fc2.bias", dims::kVisionHidden, &b.fc2_b);
    }

    add("model.visual.merger.norm.weight", dims::kVisionHidden, &enc->merger_norm_w_);
    add("model.visual.merger.norm.bias", dims::kVisionHidden, &enc->merger_norm_b_);
    add("model.visual.merger.linear_fc1.weight",
        int64_t(dims::kVisionMergerDim) * dims::kVisionMergerDim, &enc->merger_fc1_w_);
    add("model.visual.merger.linear_fc1.bias", dims::kVisionMergerDim, &enc->merger_fc1_b_);
    add("model.visual.merger.linear_fc2.weight",
        int64_t(dims::kVisionOutHidden) * dims::kVisionMergerDim, &enc->merger_fc2_w_);
    add("model.visual.merger.linear_fc2.bias", dims::kVisionOutHidden, &enc->merger_fc2_b_);

    const std::size_t total_bytes = align_up(cur);
    enc->weights_buf_             = DeviceBuffer(total_bytes);
    auto* dev_base                = static_cast<unsigned char*>(enc->weights_buf_.p);

    // Stage into host buffer then single H2D copy.
    std::vector<unsigned char> host_stage(total_bytes, 0);
    for (const auto& item : plan) {
        const auto ref = sf.at(item.name);
        if (ref->dtype != "BF16") {
            throw std::runtime_error("vision: expected BF16 for " + item.name + ", got " +
                                     ref->dtype);
        }
        if (ref->numel() != item.expected_elems) {
            throw std::runtime_error("vision: shape mismatch for " + item.name + ": expected " +
                                     std::to_string(item.expected_elems) + " elems, got " +
                                     std::to_string(ref->numel()));
        }
        ref.file->read(*ref.tensor, host_stage.data() + item.offset);
        *item.dst_ptr = reinterpret_cast<const __nv_bfloat16*>(dev_base + item.offset);
    }

    CUDA_CHECK(cudaMemcpyAsync(dev_base, host_stage.data(), total_bytes, cudaMemcpyHostToDevice,
                               stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));

    enc->cublas_ws_ = DeviceBuffer(kernels::kVisionCublasWorkspaceBytes);
    const double secs =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    spdlog::info("Vision encoder loaded ({} tensors, {:.1f} MiB BF16) in {:.2f} s", plan.size(),
                 static_cast<double>(total_bytes) / double(1 << 20), secs);
    return enc;
}

void VisionEncoder::ensure_scratch(int32_t max_patches) {
    if (max_patches <= scratch_cap_patches_) return;
    const int32_t cap      = std::max<int32_t>(max_patches, kMinScratchPatches);
    const ScratchLayout l  = scratch_layout(cap);
    scratch_buf_         = DeviceBuffer(l.total);
    scratch_cap_patches_ = cap;
    auto* base           = static_cast<unsigned char*>(scratch_buf_.p);
    ws_patches_          = reinterpret_cast<__nv_bfloat16*>(base + l.patches);
    ws_x_                = reinterpret_cast<__nv_bfloat16*>(base + l.x);
    ws_norm_             = reinterpret_cast<__nv_bfloat16*>(base + l.norm);
    ws_qkv_              = reinterpret_cast<__nv_bfloat16*>(base + l.wide);
    ws_q_                = reinterpret_cast<__nv_bfloat16*>(base + l.q);
    ws_k_                = reinterpret_cast<__nv_bfloat16*>(base + l.k);
    ws_v_                = reinterpret_cast<__nv_bfloat16*>(base + l.v);
    ws_tmp_              = reinterpret_cast<__nv_bfloat16*>(base + l.tmp);
}

bool VisionEncoder::is_cached(uint64_t content_hash, int32_t grid_h, int32_t grid_w) const {
    return content_hash != 0 &&
           embed_index_.find(EmbedCacheKey{content_hash, grid_h, grid_w}) != embed_index_.end();
}

std::size_t VisionEncoder::encode_growth_bytes(int32_t max_patches,
                                               std::size_t new_cache_bytes) const {
    std::size_t bytes = 0;
    if (max_patches > scratch_cap_patches_) {
        // The grown scratch is allocated before the old one is freed.
        bytes += scratch_layout(std::max<int32_t>(max_patches, kMinScratchPatches)).total;
    }
    const std::size_t cache_room =
        kEmbedCacheMaxBytes > embed_cache_bytes_ ? kEmbedCacheMaxBytes - embed_cache_bytes_ : 0;
    return bytes + std::min(new_cache_bytes, cache_room);
}

void VisionEncoder::encode_image(const uint16_t* patches_bf16_host, int32_t grid_h, int32_t grid_w,
                                 __nv_bfloat16* out_dev, cudaStream_t stream,
                                 uint64_t content_hash) {
    if (grid_h <= 0 || grid_w <= 0 || (grid_h % dims::kVisionSpatialMerge) != 0 ||
        (grid_w % dims::kVisionSpatialMerge) != 0) {
        throw std::invalid_argument("vision: grid_h and grid_w must be positive multiples of 2");
    }
    const int32_t n        = grid_h * grid_w;
    const int32_t n_tokens = n / dims::kVisionMergeUnit;
    const std::size_t out_bytes =
        static_cast<std::size_t>(n_tokens) * dims::kVisionOutHidden * sizeof(__nv_bfloat16);

    if (content_hash != 0) {
        const EmbedCacheKey key{content_hash, grid_h, grid_w};
        auto it = embed_index_.find(key);
        if (it != embed_index_.end()) {
            embed_lru_.splice(embed_lru_.begin(), embed_lru_, it->second);
            CUDA_CHECK(cudaMemcpyAsync(out_dev, it->second->buf.p, out_bytes,
                                       cudaMemcpyDeviceToDevice, stream));
            return;
        }
    }

    ensure_scratch(n);

    // 1. Upload BF16 patches [N, 1536] and run patch_embed (+ fused bias) + pos_embed + block-0 norm1.
    const std::size_t patch_bytes =
        static_cast<std::size_t>(n) * dims::kVisionPatchDim * sizeof(__nv_bfloat16);
    CUDA_CHECK(cudaMemcpyAsync(ws_patches_, patches_bf16_host, patch_bytes, cudaMemcpyHostToDevice,
                               stream));
    const bool patch_bias_fused =
        cublas_.gemm_bf16(ws_patches_, patch_proj_w_, ws_x_, n, dims::kVisionHidden,
                          dims::kVisionPatchDim, cublas_ws_.p, cublas_ws_.bytes, stream,
                          patch_proj_b_, kernels::VisionGemmEpilogue::Bias);
    kernels::vision_pos_embed_add(ws_x_, patch_bias_fused ? nullptr : patch_proj_b_, pos_embed_w_,
                                  grid_h, grid_w, stream);
    kernels::vision_layernorm(ws_x_, blocks_[0].norm1_w, blocks_[0].norm1_b, ws_norm_, n, stream);

    // 2. 27 ViT transformer blocks with cuBLASLt fused bias/GELU + fused residual_add_layernorm.
    for (int32_t l = 0; l < dims::kVisionDepth; ++l) {
        const auto& b = blocks_[static_cast<std::size_t>(l)];

        // Self-attention branch: ws_norm_ already holds norm1(ws_x_).
        const bool qkv_bias_fused = cublas_.gemm_bf16(
            ws_norm_, b.qkv_w, ws_qkv_, n, dims::kVisionQkvRows, dims::kVisionHidden,
            cublas_ws_.p, cublas_ws_.bytes, stream, b.qkv_b, kernels::VisionGemmEpilogue::Bias);
        kernels::vision_qkv_rope_split(ws_qkv_, qkv_bias_fused ? nullptr : b.qkv_b, ws_q_, ws_k_,
                                       ws_v_, grid_h, grid_w, stream);
        kernels::vision_flash_attention_bf16(ws_q_, ws_k_, ws_v_, ws_norm_, n, stream);
        const bool proj_bias_fused = cublas_.gemm_bf16(
            ws_norm_, b.proj_w, ws_tmp_, n, dims::kVisionHidden, dims::kVisionHidden,
            cublas_ws_.p, cublas_ws_.bytes, stream, b.proj_b, kernels::VisionGemmEpilogue::Bias);
        // Fused residual add + norm2(x) -> eliminates 1 full memory pass & 1 launch per block.
        kernels::vision_residual_add_layernorm(ws_x_, ws_tmp_, proj_bias_fused ? nullptr : b.proj_b,
                                               b.norm2_w, b.norm2_b, ws_norm_, n, stream);

        // MLP branch: x += fc2(gelu_tanh(fc1(norm2(x))))
        const bool fc1_fused = cublas_.gemm_bf16(
            ws_norm_, b.fc1_w, ws_qkv_, n, dims::kVisionInter, dims::kVisionHidden, cublas_ws_.p,
            cublas_ws_.bytes, stream, b.fc1_b, kernels::VisionGemmEpilogue::GeluTanhBias);
        if (!fc1_fused) {
            kernels::vision_bias_gelu(ws_qkv_, b.fc1_b, ws_qkv_, n, dims::kVisionInter,
                                      /*tanh_approx=*/true, stream);
        }
        const bool fc2_bias_fused = cublas_.gemm_bf16(
            ws_qkv_, b.fc2_w, ws_tmp_, n, dims::kVisionHidden, dims::kVisionInter, cublas_ws_.p,
            cublas_ws_.bytes, stream, b.fc2_b, kernels::VisionGemmEpilogue::Bias);
        // Fused residual add + next block's norm1 (or merger norm on the last block).
        const bool last_block        = (l + 1 == dims::kVisionDepth);
        const __nv_bfloat16* next_nw = last_block ? merger_norm_w_ : blocks_[std::size_t(l + 1)].norm1_w;
        const __nv_bfloat16* next_nb = last_block ? merger_norm_b_ : blocks_[std::size_t(l + 1)].norm1_b;
        kernels::vision_residual_add_layernorm(ws_x_, ws_tmp_, fc2_bias_fused ? nullptr : b.fc2_b,
                                               next_nw, next_nb, ws_norm_, n, stream);
    }

    // 3. Patch merger: ws_norm_ already holds merger_norm(ws_x_) [N/4, 4608] -> fc1 -> exact GELU -> fc2.
    cublas_.gemm_bf16(ws_norm_, merger_fc1_w_, ws_qkv_, n_tokens, dims::kVisionMergerDim,
                      dims::kVisionMergerDim, cublas_ws_.p, cublas_ws_.bytes, stream);
    kernels::vision_bias_gelu(ws_qkv_, merger_fc1_b_, ws_qkv_, n_tokens, dims::kVisionMergerDim,
                              /*tanh_approx=*/false, stream);
    const bool fc2_m_fused = cublas_.gemm_bf16(
        ws_qkv_, merger_fc2_w_, out_dev, n_tokens, dims::kVisionOutHidden, dims::kVisionMergerDim,
        cublas_ws_.p, cublas_ws_.bytes, stream, merger_fc2_b_, kernels::VisionGemmEpilogue::Bias);
    if (!fc2_m_fused) {
        kernels::vision_bias_add(out_dev, merger_fc2_b_, out_dev, n_tokens, dims::kVisionOutHidden,
                                 stream);
    }

    if (content_hash != 0 && out_bytes <= kEmbedCacheMaxBytes) {
        while ((!embed_lru_.empty() && embed_cache_bytes_ + out_bytes > kEmbedCacheMaxBytes) ||
               embed_lru_.size() >= kEmbedCacheMaxEntries) {
            embed_cache_bytes_ -= embed_lru_.back().buf.bytes;
            embed_index_.erase(embed_lru_.back().key);
            embed_lru_.pop_back();
        }
        const EmbedCacheKey key{content_hash, grid_h, grid_w};
        DeviceBuffer cached(out_bytes);
        CUDA_CHECK(cudaMemcpyAsync(cached.p, out_dev, out_bytes, cudaMemcpyDeviceToDevice, stream));
        embed_cache_bytes_ += out_bytes;
        embed_lru_.push_front(EmbedCacheEntry{key, std::move(cached)});
        embed_index_[key] = embed_lru_.begin();
    }
}

}  // namespace qwengine::model
