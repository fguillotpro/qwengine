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
    // Grow cleanly (minimum 4096 patches to avoid repeated reallocs on small images).
    const int32_t cap = std::max<int32_t>(max_patches, 4096);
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

    std::size_t off = 0;
    const std::size_t off_patches = off; off += sz_patches;
    const std::size_t off_x       = off; off += sz_x;
    const std::size_t off_norm    = off; off += sz_norm;
    const std::size_t off_wide    = off; off += sz_wide;
    const std::size_t off_q       = off; off += sz_qkv_one;
    const std::size_t off_k       = off; off += sz_qkv_one;
    const std::size_t off_v       = off; off += sz_qkv_one;
    const std::size_t off_tmp     = off; off += sz_tmp;

    scratch_buf_         = DeviceBuffer(off);
    scratch_cap_patches_ = cap;
    auto* base           = static_cast<unsigned char*>(scratch_buf_.p);
    ws_patches_          = reinterpret_cast<__nv_bfloat16*>(base + off_patches);
    ws_x_                = reinterpret_cast<__nv_bfloat16*>(base + off_x);
    ws_norm_             = reinterpret_cast<__nv_bfloat16*>(base + off_norm);
    ws_qkv_              = reinterpret_cast<__nv_bfloat16*>(base + off_wide);
    ws_q_                = reinterpret_cast<__nv_bfloat16*>(base + off_q);
    ws_k_                = reinterpret_cast<__nv_bfloat16*>(base + off_k);
    ws_v_                = reinterpret_cast<__nv_bfloat16*>(base + off_v);
    ws_tmp_              = reinterpret_cast<__nv_bfloat16*>(base + off_tmp);
}

void VisionEncoder::encode_image(const uint16_t* patches_bf16_host, int32_t grid_h, int32_t grid_w,
                                 __nv_bfloat16* out_dev, cudaStream_t stream) {
    if (grid_h <= 0 || grid_w <= 0 || (grid_h % dims::kVisionSpatialMerge) != 0 ||
        (grid_w % dims::kVisionSpatialMerge) != 0) {
        throw std::invalid_argument("vision: grid_h and grid_w must be positive multiples of 2");
    }
    const int32_t n = grid_h * grid_w;
    ensure_scratch(n);

    // 1. Upload BF16 patches [N, 1536] and run patch_embed + pos_embed.
    const std::size_t patch_bytes =
        static_cast<std::size_t>(n) * dims::kVisionPatchDim * sizeof(__nv_bfloat16);
    CUDA_CHECK(cudaMemcpyAsync(ws_patches_, patches_bf16_host, patch_bytes, cudaMemcpyHostToDevice,
                               stream));
    cublas_.gemm_bf16(ws_patches_, patch_proj_w_, ws_x_, n, dims::kVisionHidden,
                      dims::kVisionPatchDim, cublas_ws_.p, cublas_ws_.bytes, stream);
    kernels::vision_pos_embed_add(ws_x_, patch_proj_b_, pos_embed_w_, grid_h, grid_w, stream);

    // 2. 27 ViT transformer blocks.
    for (int32_t l = 0; l < dims::kVisionDepth; ++l) {
        const auto& b = blocks_[static_cast<std::size_t>(l)];

        // Self-attention branch: x += proj(flash_attn(rope(qkv(norm1(x)))))
        kernels::vision_layernorm(ws_x_, b.norm1_w, b.norm1_b, ws_norm_, n, stream);
        cublas_.gemm_bf16(ws_norm_, b.qkv_w, ws_qkv_, n, dims::kVisionQkvRows, dims::kVisionHidden,
                          cublas_ws_.p, cublas_ws_.bytes, stream);
        kernels::vision_qkv_rope_split(ws_qkv_, b.qkv_b, ws_q_, ws_k_, ws_v_, grid_h, grid_w,
                                       stream);
        kernels::vision_flash_attention_bf16(ws_q_, ws_k_, ws_v_, ws_norm_, n, stream);
        cublas_.gemm_bf16(ws_norm_, b.proj_w, ws_tmp_, n, dims::kVisionHidden, dims::kVisionHidden,
                          cublas_ws_.p, cublas_ws_.bytes, stream);
        kernels::vision_bias_residual_add(ws_x_, ws_tmp_, b.proj_b, n, dims::kVisionHidden, stream);

        // MLP branch: x += fc2(gelu_tanh(fc1(norm2(x))))
        kernels::vision_layernorm(ws_x_, b.norm2_w, b.norm2_b, ws_norm_, n, stream);
        cublas_.gemm_bf16(ws_norm_, b.fc1_w, ws_qkv_, n, dims::kVisionInter, dims::kVisionHidden,
                          cublas_ws_.p, cublas_ws_.bytes, stream);
        kernels::vision_bias_gelu(ws_qkv_, b.fc1_b, ws_qkv_, n, dims::kVisionInter,
                                  /*tanh_approx=*/true, stream);
        cublas_.gemm_bf16(ws_qkv_, b.fc2_w, ws_tmp_, n, dims::kVisionHidden, dims::kVisionInter,
                          cublas_ws_.p, cublas_ws_.bytes, stream);
        kernels::vision_bias_residual_add(ws_x_, ws_tmp_, b.fc2_b, n, dims::kVisionHidden, stream);
    }

    // 3. Patch merger: norm(x [N, 1152]) -> reshape [N/4, 4608] -> fc1 -> exact GELU -> fc2 -> [N/4, 2048].
    const int32_t n_tokens = n / dims::kVisionMergeUnit;
    kernels::vision_layernorm(ws_x_, merger_norm_w_, merger_norm_b_, ws_norm_, n, stream);
    cublas_.gemm_bf16(ws_norm_, merger_fc1_w_, ws_qkv_, n_tokens, dims::kVisionMergerDim,
                      dims::kVisionMergerDim, cublas_ws_.p, cublas_ws_.bytes, stream);
    kernels::vision_bias_gelu(ws_qkv_, merger_fc1_b_, ws_qkv_, n_tokens, dims::kVisionMergerDim,
                              /*tanh_approx=*/false, stream);
    cublas_.gemm_bf16(ws_qkv_, merger_fc2_w_, out_dev, n_tokens, dims::kVisionOutHidden,
                      dims::kVisionMergerDim, cublas_ws_.p, cublas_ws_.bytes, stream);
    kernels::vision_bias_add(out_dev, merger_fc2_b_, out_dev, n_tokens, dims::kVisionOutHidden,
                             stream);

    // Avoid retaining large (> ~180 MiB) scratch allocations after 4K+ images on 32 GB GPUs.
    if (scratch_cap_patches_ > 8192) {
        CUDA_CHECK(cudaStreamSynchronize(stream));
        scratch_buf_         = DeviceBuffer{};
        scratch_cap_patches_ = 0;
        ws_patches_ = ws_x_ = ws_norm_ = ws_qkv_ = ws_q_ = ws_k_ = ws_v_ = ws_tmp_ = nullptr;
    }
}

}  // namespace qwengine::model
