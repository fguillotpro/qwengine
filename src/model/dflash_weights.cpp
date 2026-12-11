#include "model/dflash_weights.h"

#include "core/device.h"
#include "core/model_dims.h"
#include "core/safetensors.h"
#include "kernels/linear/linear.h"

#include <nlohmann/json.hpp>
#include <spdlog/spdlog.h>

#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace qwengine::model {
namespace {

using nlohmann::json;

constexpr std::uint64_t kAlign = 256;
constexpr std::uint64_t align_up(std::uint64_t v) { return (v + kAlign - 1) & ~(kAlign - 1); }

DFlashConfig parse_config(const std::filesystem::path& dir) {
    std::ifstream in(dir / "config.json");
    if (!in) throw std::runtime_error("dflash: cannot open " + (dir / "config.json").string());
    const json j = json::parse(in);
    const json& dc = j.at("dflash_config");

    DFlashConfig c;
    c.hidden_size       = j.at("hidden_size").get<std::int32_t>();
    c.num_layers        = j.at("num_hidden_layers").get<std::int32_t>();
    c.intermediate_size = j.at("intermediate_size").get<std::int32_t>();
    c.num_q_heads       = j.at("num_attention_heads").get<std::int32_t>();
    c.num_kv_heads      = j.at("num_key_value_heads").get<std::int32_t>();
    c.head_dim          = j.at("head_dim").get<std::int32_t>();
    c.sliding_window    = j.value("sliding_window", kernels::kDflashSlidingWindow);
    c.rms_norm_eps      = j.value("rms_norm_eps", 1e-6f);
    c.rope_theta        = j.value("rope_theta", 1e7);
    c.is_causal         = j.value("is_causal", true);
    c.block_size        = dc.value("block_size", j.value("block_size", 8));
    c.mask_token_id     = dc.at("mask_token_id").get<std::int32_t>();
    c.selector_rank     = dc.value("selector_rank", kernels::kDflashSelectorRank);
    c.selector_top_k    = dc.value("selector_top_k", kernels::kDflashSelectorTopK);

    const auto tids = dc.at("target_layer_ids").get<std::vector<std::int32_t>>();
    if (int(tids.size()) != kernels::kDflashNumTaps) {
        throw std::runtime_error("dflash: expected 5 target_layer_ids, got " +
                                 std::to_string(tids.size()));
    }
    for (int i = 0; i < kernels::kDflashNumTaps; ++i) {
        if (tids[std::size_t(i)] < 0 || tids[std::size_t(i)] + 1 >= dims::kLayers) {
            throw std::runtime_error("dflash: target_layer_id out of range: " +
                                     std::to_string(tids[std::size_t(i)]));
        }
        c.target_layer_ids[std::size_t(i)] = tids[std::size_t(i)];
    }

    auto expect = [](std::int64_t got, std::int64_t want, const char* name) {
        if (got != want) {
            throw std::runtime_error(std::string("dflash: ") + name + " is " +
                                     std::to_string(got) + ", qwengine requires " +
                                     std::to_string(want));
        }
    };
    expect(c.hidden_size, kernels::kDflashHidden, "hidden_size");
    expect(c.num_layers, kernels::kDflashLayers, "num_hidden_layers");
    expect(c.intermediate_size, 6144, "intermediate_size");
    expect(c.num_q_heads, kernels::kDflashQHeads, "num_attention_heads");
    expect(c.num_kv_heads, kernels::kDflashKvHeads, "num_key_value_heads");
    expect(c.head_dim, kernels::kDflashHeadDim, "head_dim");
    expect(c.block_size, kernels::kDflashBlockSize, "block_size");
    expect(c.selector_rank, kernels::kDflashSelectorRank, "selector_rank");
    expect(c.selector_top_k, kernels::kDflashSelectorTopK, "selector_top_k");
    expect(dc.value("conv_kernel_size", 2), kernels::kDflashConvTaps, "conv_kernel_size");
    expect(dc.value("conv_group_size", 16), kernels::kDflashConvGroupSize, "conv_group_size");
    if (c.sliding_window <= 0 || c.sliding_window > kernels::kDflashRingCapacity) {
        throw std::runtime_error("dflash: unsupported sliding_window " +
                                 std::to_string(c.sliding_window));
    }
    if (std::abs(c.rope_theta - 1e7) > 1.0) {
        throw std::runtime_error("dflash: rope_theta must be 1e7");
    }
    return c;
}

struct PlanItem {
    bool is_fp8 = false;
    std::int32_t n = 0;
    std::int32_t k = 0;
    std::vector<std::string> srcs;
    std::uint64_t code_off  = 0;
    std::uint64_t scale_off = 0;
    std::uint64_t bf16_off  = 0;
    Fp8Weight* fp8_dst      = nullptr;
    const __nv_bfloat16** ptr_dst = nullptr;
    Bf16Weight* bf16_dst    = nullptr;
};

void read_bf16_concat(const SafetensorsModel& model, const std::vector<std::string>& srcs,
                      std::int64_t expect_elems, std::uint16_t* dst, std::uint64_t& bytes_read) {
    std::int64_t done = 0;
    for (const auto& name : srcs) {
        const auto ref = model.at(name);
        if (ref->dtype != "BF16") {
            throw std::runtime_error("dflash: expected BF16 for " + name + ", got " + ref->dtype);
        }
        const std::int64_t elems = ref->numel();
        if (done + elems > expect_elems) {
            throw std::runtime_error("dflash: size overflow reading " + name);
        }
        ref.file->read(*ref.tensor, dst + done);
        bytes_read += ref->bytes;
        done += elems;
    }
    if (done != expect_elems) {
        throw std::runtime_error("dflash: element count mismatch for " + srcs.front());
    }
}

}  // namespace

DFlashWeights DFlashWeights::load(const std::filesystem::path& dflash_dir, cudaStream_t stream,
                                  bool dense_bf16) {
    const auto t0 = std::chrono::steady_clock::now();
    DFlashWeights w;
    w.cfg_ = parse_config(dflash_dir);
    SafetensorsModel sf(dflash_dir);

    std::vector<PlanItem> plan;
    std::uint64_t fp8_cur  = 0;
    std::uint64_t bf16_cur = 0;
    auto alloc_fp8 = [&](std::uint64_t bytes) {
        const std::uint64_t off = align_up(fp8_cur);
        fp8_cur                 = off + bytes;
        return off;
    };
    auto alloc_bf16 = [&](std::uint64_t bytes) {
        const std::uint64_t off = align_up(bf16_cur);
        bf16_cur                = off + bytes;
        return off;
    };

    auto add_fp8 = [&](Fp8Weight* dst, std::int32_t n, std::int32_t k,
                       std::vector<std::string> srcs) {
        PlanItem it;
        it.is_fp8    = true;
        it.n         = n;
        it.k         = k;
        it.srcs      = std::move(srcs);
        it.code_off  = alloc_fp8(std::uint64_t(n) * std::uint64_t(k));
        it.scale_off = alloc_fp8(std::uint64_t(n) * sizeof(__nv_bfloat16));
        if (dense_bf16) {
            it.bf16_off = alloc_bf16(std::uint64_t(n) * std::uint64_t(k) * sizeof(__nv_bfloat16));
        }
        it.fp8_dst = dst;
        plan.push_back(std::move(it));
    };
    auto add_bf16_ptr = [&](const __nv_bfloat16** dst, std::int32_t n, std::int32_t k,
                            std::string src) {
        PlanItem it;
        it.is_fp8   = false;
        it.n        = n;
        it.k        = k;
        it.srcs     = {std::move(src)};
        it.bf16_off = alloc_bf16(std::uint64_t(n) * std::uint64_t(k) * sizeof(__nv_bfloat16));
        it.ptr_dst  = dst;
        plan.push_back(std::move(it));
    };
    auto add_bf16_mat = [&](Bf16Weight* dst, std::int32_t n, std::int32_t k, std::string src) {
        PlanItem it;
        it.is_fp8   = false;
        it.n        = n;
        it.k        = k;
        it.srcs     = {std::move(src)};
        it.bf16_off = alloc_bf16(std::uint64_t(n) * std::uint64_t(k) * sizeof(__nv_bfloat16));
        it.bf16_dst = dst;
        plan.push_back(std::move(it));
    };

    constexpr std::int32_t H = kernels::kDflashHidden;
    constexpr std::int32_t I = 6144;
    add_fp8(&w.fc_, H, kernels::kDflashNumTaps * H, {"fc.weight"});
    add_bf16_ptr(&w.hidden_norm_, H, 1, "hidden_norm.weight");
    add_bf16_ptr(&w.norm_, H, 1, "norm.weight");

    for (int l = 0; l < kernels::kDflashLayers; ++l) {
        auto& L              = w.layers_[std::size_t(l)];
        const std::string p  = "layers." + std::to_string(l) + ".";
        add_bf16_ptr(&L.input_layernorm, H, 1, p + "input_layernorm.weight");
        add_bf16_ptr(&L.post_attention_layernorm, H, 1, p + "post_attention_layernorm.weight");
        add_bf16_ptr(&L.q_norm, kernels::kDflashHeadDim, 1, p + "self_attn.q_norm.weight");
        add_bf16_ptr(&L.k_norm, kernels::kDflashHeadDim, 1, p + "self_attn.k_norm.weight");
        add_bf16_ptr(&L.attention_conv.base_kernel, 4, H, p + "attention_conv.base_kernel");
        add_fp8(&L.attention_conv.kernel_projection, 512, H,
                {p + "attention_conv.kernel_projection.weight"});
        add_bf16_ptr(&L.mlp_conv.base_kernel, 4, H, p + "mlp_conv.base_kernel");
        add_fp8(&L.mlp_conv.kernel_projection, 512, H, {p + "mlp_conv.kernel_projection.weight"});
        add_fp8(&L.qkv_proj, H + 2 * kernels::kDflashKvDim, H,
                {p + "self_attn.q_proj.weight", p + "self_attn.k_proj.weight",
                 p + "self_attn.v_proj.weight"});
        add_fp8(&L.o_proj, H, H, {p + "self_attn.o_proj.weight"});
        add_fp8(&L.gate_up_proj, 2 * I, H, {p + "mlp.gate_proj.weight", p + "mlp.up_proj.weight"});
        add_fp8(&L.down_proj, H, I, {p + "mlp.down_proj.weight"});
    }

    add_bf16_mat(&w.selector_.hidden_projection, kernels::kDflashSelectorRank, H,
                 "candidate_selector.hidden_projection.weight");

    // Candidate selector codebooks (2 x [248320, 256] BF16 = 242.5 MiB) are only read via sparse
    // 16-row lookups inside dflash_select_candidates_kernel. Keep them in VRAM on >= 32 GB GPUs
    // (>= 4 GiB headroom remaining), and in zero-copy pinned host memory on 24 GB GPUs (RTX 3090 /
    // 4090) to free 242.5 MiB of VRAM for KV context with zero quality impact.
    const std::size_t cb_elems =
        std::size_t(dims::kVocab) * std::size_t(kernels::kDflashSelectorRank);
    const std::size_t cb_bytes       = cb_elems * sizeof(std::uint16_t);
    const std::size_t cb_total_bytes = align_up(cb_bytes) + align_up(cb_bytes);

    int force_cb_vram = -1;
    if (const char* env = std::getenv("QWENGINE_DFLASH_CODEBOOK_VRAM")) {
        if (std::strcmp(env, "0") == 0) force_cb_vram = 0;
        else if (std::strcmp(env, "1") == 0) force_cb_vram = 1;
    } else if (const char* env = std::getenv("QWENGINE_EMBED_VRAM")) {
        if (std::strcmp(env, "0") == 0) force_cb_vram = 0;
    }
    std::size_t free_vram = 0, total_vram = 0;
    const bool cb_in_vram =
        (force_cb_vram == 1) ||
        (force_cb_vram != 0 && (cudaMemGetInfo(&free_vram, &total_vram) == cudaSuccess) &&
         (free_vram >= fp8_cur + bf16_cur + cb_total_bytes + (4ull << 30)));

    if (cb_in_vram) {
        add_bf16_ptr(&w.selector_.predecessor_codebook, dims::kVocab, kernels::kDflashSelectorRank,
                     "candidate_selector.predecessor_codebook");
        add_bf16_ptr(&w.selector_.successor_codebook, dims::kVocab, kernels::kDflashSelectorRank,
                     "candidate_selector.successor_codebook");
    }

    w.fp8_  = DeviceBuffer(fp8_cur);
    w.bf16_ = DeviceBuffer(bf16_cur);
    auto* fp8_base  = static_cast<std::uint8_t*>(w.fp8_.p);
    auto* bf16_base = static_cast<std::uint8_t*>(w.bf16_.p);

    std::size_t max_elems = 0;
    for (const auto& it : plan) {
        max_elems = std::max<std::size_t>(max_elems, std::size_t(it.n) * std::size_t(it.k));
    }
    PinnedHostBuffer h_stage(max_elems * sizeof(std::uint16_t));
    DeviceBuffer d_stage(max_elems * sizeof(std::uint16_t));

    for (const auto& it : plan) {
        const std::int64_t elems = std::int64_t(it.n) * std::int64_t(it.k);
        const std::size_t bytes  = std::size_t(elems) * sizeof(std::uint16_t);
        auto* h_ptr              = static_cast<std::uint16_t*>(h_stage.data());
        read_bf16_concat(sf, it.srcs, elems, h_ptr, w.bytes_read_);

        if (it.is_fp8) {
            auto* d_src = dense_bf16 ? reinterpret_cast<__nv_bfloat16*>(bf16_base + it.bf16_off)
                                     : static_cast<__nv_bfloat16*>(d_stage.p);
            CUDA_CHECK(cudaMemcpyAsync(d_src, h_ptr, bytes, cudaMemcpyHostToDevice, stream));
            auto* codes  = fp8_base + it.code_off;
            auto* scales = reinterpret_cast<__nv_bfloat16*>(fp8_base + it.scale_off);
            kernels::quantize_bf16_to_fp8_row(d_src, it.n, it.k, codes, scales, stream);
            it.fp8_dst->codes  = codes;
            it.fp8_dst->scales = scales;
            it.fp8_dst->bf16   = dense_bf16 ? d_src : nullptr;
            it.fp8_dst->n      = it.n;
            it.fp8_dst->k      = it.k;
        } else {
            auto* d_dst = reinterpret_cast<__nv_bfloat16*>(bf16_base + it.bf16_off);
            CUDA_CHECK(cudaMemcpyAsync(d_dst, h_ptr, bytes, cudaMemcpyHostToDevice, stream));
            if (it.ptr_dst) *it.ptr_dst = d_dst;
            if (it.bf16_dst) {
                it.bf16_dst->data = d_dst;
                it.bf16_dst->n    = it.n;
                it.bf16_dst->k    = it.k;
            }
        }
        CUDA_CHECK(cudaStreamSynchronize(stream));
    }

    if (!cb_in_vram) {
        const std::size_t succ_off = align_up(cb_bytes);
        w.codebooks_host_          = HostRegion(cb_total_bytes);
        auto* h_base               = reinterpret_cast<std::uint8_t*>(w.codebooks_host_.data());
        read_bf16_concat(sf, {"candidate_selector.predecessor_codebook"},
                         static_cast<std::int64_t>(cb_elems),
                         reinterpret_cast<std::uint16_t*>(h_base), w.bytes_read_);
        read_bf16_concat(sf, {"candidate_selector.successor_codebook"},
                         static_cast<std::int64_t>(cb_elems),
                         reinterpret_cast<std::uint16_t*>(h_base + succ_off), w.bytes_read_);
        if (!w.codebooks_host_.register_with_cuda()) {
            throw std::runtime_error("dflash: failed to register host selector codebooks with CUDA");
        }
        auto* d_cb_base = static_cast<const std::uint8_t*>(w.codebooks_host_.device_ptr());
        w.selector_.predecessor_codebook = reinterpret_cast<const __nv_bfloat16*>(d_cb_base);
        w.selector_.successor_codebook =
            reinterpret_cast<const __nv_bfloat16*>(d_cb_base + succ_off);
    }

    // Bind zero-copy kv_proj slice (rows 2048..2559 of qkv_proj) for context KV materialization.
    for (int l = 0; l < kernels::kDflashLayers; ++l) {
        auto& L             = w.layers_[std::size_t(l)];
        L.kv_proj.codes     = L.qkv_proj.codes + std::size_t(H) * std::size_t(H);
        L.kv_proj.scales    = L.qkv_proj.scales + H;
        L.kv_proj.bf16      = L.qkv_proj.bf16 ? (L.qkv_proj.bf16 + std::size_t(H) * std::size_t(H))
                                              : nullptr;
        L.kv_proj.n         = 2 * kernels::kDflashKvDim;
        L.kv_proj.k         = H;
    }

    const double secs =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    spdlog::info("loaded DFlash2 ({}) in {:.2f}s: {:.1f} MiB VRAM (fp8 {:.1f} + bf16 {:.1f}, "
                 "codebooks {}), taps=[{},{},{},{},{}], block={}, window={}, causal={}",
                 dflash_dir.filename().string(), secs, double(w.vram_bytes()) / double(1 << 20),
                 double(w.fp8_.bytes) / double(1 << 20), double(w.bf16_.bytes) / double(1 << 20),
                 w.codebooks_in_vram() ? "vram" : "host 242.5 MiB",
                 w.cfg_.target_layer_ids[0], w.cfg_.target_layer_ids[1], w.cfg_.target_layer_ids[2],
                 w.cfg_.target_layer_ids[3], w.cfg_.target_layer_ids[4], w.cfg_.block_size,
                 w.cfg_.sliding_window, w.cfg_.is_causal);
    return w;
}

}  // namespace qwengine::model
