// GPU + host kernel tests for PLE hashing/dequant/mix and GR norm_down (Qwen4-35B-A3B dims).
#include "core/arena.h"
#include "core/device.h"
#include "core/model_dims.h"
#include "io/ple_store.h"
#include "kernels/gr/gr.h"
#include "kernels/head/head.h"
#include "kernels/linear/linear.h"
#include "kernels/ple/ple.h"

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <numeric>
#include <random>
#include <vector>

namespace {

using namespace qwengine;
using namespace qwengine::kernels;

void require(bool cond, const char* msg) {
    if (!cond) {
        std::cerr << "FAIL: " << msg << "\n";
        std::exit(1);
    }
}

void test_ngram_hashing() {
    io::PleParams p{};
    p.multipliers[0] = 1000003LL;
    p.multipliers[1] = 2000003LL;
    p.multipliers[2] = 3000017LL;
    p.eos            = 248046;
    int64_t off      = 0;
    for (int h = 0; h < io::kNgramHeads; ++h) {
        p.head_sizes[h]   = 10007 + h * 13;
        p.head_offsets[h] = off;
        off += p.head_sizes[h];
    }
    p.total_rows = uint64_t(off);

    const int32_t toks[4] = {10, 20, p.eos, 30};
    uint64_t ids[4 * io::kNgramHeads] = {};
    auto hist = io::NgramHistory::start(p.eos);
    io::ngram_row_ids(p, toks, 4, hist, ids);

    // Token 3 follows eos: h1 = eos, so h2 must reset to eos (not 20).
    const int64_t m2 = (int64_t(30) * p.multipliers[0]) ^ (int64_t(p.eos) * p.multipliers[1]);
    const int64_t m3 = m2 ^ (int64_t(p.eos) * p.multipliers[2]);
    for (int h = 0; h < 8; ++h) {
        const uint64_t want = uint64_t(m2 % p.head_sizes[h] + p.head_offsets[h]);
        require(ids[3 * io::kNgramHeads + h] == want, "bigram hash mismatch after EOS");
    }
    for (int h = 8; h < 16; ++h) {
        const uint64_t want = uint64_t(m3 % p.head_sizes[h] + p.head_offsets[h]);
        require(ids[3 * io::kNgramHeads + h] == want, "trigram hash mismatch after EOS reset");
    }

    // Streaming one token at a time must match batched computation.
    uint64_t stream_ids[4 * io::kNgramHeads] = {};
    auto hcur = io::NgramHistory::start(p.eos);
    for (int t = 0; t < 4; ++t) {
        io::ngram_row_ids(p, &toks[t], 1, hcur, &stream_ids[t * io::kNgramHeads]);
        hcur = hcur.advanced(&toks[t], 1, p.eos);
    }
    for (int i = 0; i < 4 * io::kNgramHeads; ++i) {
        require(ids[i] == stream_ids[i], "streaming vs batched ngram_row_ids mismatch");
    }
    std::cout << "  ngram_row_ids ok\n";
}

void test_ple_dequant() {
    constexpr int T = 7;
    constexpr float kScale = 0.005126953125f;
    std::mt19937 rng(7);
    std::uniform_int_distribution<int> exp_dist(1, 13);
    std::uniform_int_distribution<int> man_dist(0, 7);
    std::uniform_int_distribution<int> sgn_dist(0, 1);

    std::vector<uint8_t> h_rows(std::size_t(T) * dims::kHidden);
    for (auto& b : h_rows) b = uint8_t((sgn_dist(rng) << 7) | (exp_dist(rng) << 3) | man_dist(rng));

    DeviceBuffer d_rows(h_rows.size());
    DeviceBuffer d_E(std::size_t(T) * dims::kHidden * sizeof(__nv_bfloat16));
    CUDA_CHECK(cudaMemcpy(d_rows.p, h_rows.data(), h_rows.size(), cudaMemcpyHostToDevice));
    ple_dequant(static_cast<const uint8_t*>(d_rows.p), T, kScale,
                static_cast<__nv_bfloat16*>(d_E.p), nullptr);
    std::vector<__nv_bfloat16> h_E(std::size_t(T) * dims::kHidden);
    CUDA_CHECK(cudaMemcpy(h_E.data(), d_E.p, h_E.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaDeviceSynchronize());

    double max_err = 0.0;
    for (std::size_t i = 0; i < h_rows.size(); ++i) {
        __nv_fp8_e4m3 f8;
        f8.__x = h_rows[i];
        const float want = __bfloat162float(__float2bfloat16(float(f8) * kScale));
        const float got  = __bfloat162float(h_E[i]);
        max_err = std::max(max_err, std::fabs(double(got - want)));
    }
    std::cout << "  ple_dequant max_abs_err=" << max_err << "\n";
    require(max_err < 1e-6, "ple_dequant mismatch");
}

void test_ple_gather_dequant_device() {
    io::PleParams p{};
    p.multipliers[0] = 1000003LL;
    p.multipliers[1] = 2000003LL;
    p.multipliers[2] = 3000017LL;
    p.eos            = 248046;
    p.weight_scale   = 0.005126953125f;
    int64_t off      = 0;
    for (int h = 0; h < io::kNgramHeads; ++h) {
        p.head_sizes[h]   = 101 + h * 7;
        p.head_offsets[h] = off;
        off += p.head_sizes[h];
    }
    p.total_rows = uint64_t(off);

    std::mt19937 rng(42);
    std::uniform_int_distribution<int> exp_dist(1, 13);
    std::uniform_int_distribution<int> man_dist(0, 7);
    std::uniform_int_distribution<int> sgn_dist(0, 1);

    std::vector<uint8_t> h_table(std::size_t(p.total_rows) * io::kNgramRowBytes);
    for (auto& b : h_table) b = uint8_t((sgn_dist(rng) << 7) | (exp_dist(rng) << 3) | man_dist(rng));

    const std::vector<int32_t> h_toks = {17, 42, p.eos, 99, 1234, 5678, 7};
    const int T                       = int(h_toks.size());
    const io::NgramHistory hist{55, 88};

    // Host reference: ngram_row_ids + gather + ple_dequant
    std::vector<uint64_t> ids(std::size_t(T) * io::kNgramHeads);
    io::ngram_row_ids(p, h_toks.data(), T, hist, ids.data());
    std::vector<uint8_t> h_gathered(std::size_t(T) * dims::kHidden);
    for (std::size_t i = 0; i < ids.size(); ++i) {
        std::memcpy(h_gathered.data() + i * io::kNgramRowBytes,
                    h_table.data() + ids[i] * io::kNgramRowBytes, io::kNgramRowBytes);
    }

    DeviceBuffer d_table(h_table.size());
    DeviceBuffer d_gathered(h_gathered.size());
    DeviceBuffer d_toks(h_toks.size() * sizeof(int32_t));
    DeviceBuffer d_hist(2 * sizeof(int32_t));
    DeviceBuffer d_E_ref(std::size_t(T) * dims::kHidden * sizeof(__nv_bfloat16));
    DeviceBuffer d_E_host(std::size_t(T) * dims::kHidden * sizeof(__nv_bfloat16));
    DeviceBuffer d_E_dev(std::size_t(T) * dims::kHidden * sizeof(__nv_bfloat16));
    const int32_t h_hist[2] = {hist.prev1, hist.prev2};
    CUDA_CHECK(cudaMemcpy(d_table.p, h_table.data(), h_table.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_gathered.p, h_gathered.data(), h_gathered.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_toks.p, h_toks.data(), d_toks.bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_hist.p, h_hist, sizeof(h_hist), cudaMemcpyHostToDevice));

    PleDeviceTable dt{};
    dt.data         = static_cast<const uint8_t*>(d_table.p);
    dt.eos          = p.eos;
    dt.weight_scale = p.weight_scale;
    std::copy_n(p.multipliers, 3, dt.multipliers);
    std::copy_n(p.head_sizes, io::kNgramHeads, dt.head_sizes);
    std::copy_n(p.head_offsets, io::kNgramHeads, dt.head_offsets);

    ple_dequant(static_cast<const uint8_t*>(d_gathered.p), T, p.weight_scale,
                static_cast<__nv_bfloat16*>(d_E_ref.p), nullptr);
    ple_gather_dequant(dt, static_cast<const int32_t*>(d_toks.p), T, nullptr, hist.prev1,
                       hist.prev2, static_cast<__nv_bfloat16*>(d_E_host.p), nullptr);
    ple_gather_dequant(dt, static_cast<const int32_t*>(d_toks.p), T,
                       static_cast<const int32_t*>(d_hist.p), 0, 0,
                       static_cast<__nv_bfloat16*>(d_E_dev.p), nullptr);
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<uint16_t> ref_bits(std::size_t(T) * dims::kHidden);
    std::vector<uint16_t> host_bits(ref_bits.size());
    std::vector<uint16_t> dev_bits(ref_bits.size());
    CUDA_CHECK(cudaMemcpy(ref_bits.data(), d_E_ref.p, d_E_ref.bytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(host_bits.data(), d_E_host.p, d_E_host.bytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(dev_bits.data(), d_E_dev.p, d_E_dev.bytes, cudaMemcpyDeviceToHost));
    require(ref_bits == host_bits, "ple_gather_dequant (host history) not bit-exact");
    require(ref_bits == dev_bits, "ple_gather_dequant (device history) not bit-exact");
    std::cout << "  ple_gather_dequant (device VRAM) bit-exact ok\n";
}

void test_warp_bitonic_sampling() {
    constexpr int32_t kDomain = 32768;
    constexpr int32_t kRows   = 2;
    std::mt19937 rng(12345);
    std::normal_distribution<float> ndist(0.0f, 3.0f);

    std::vector<float> h_logits(std::size_t(kRows) * kDomain);
    for (auto& v : h_logits) v = ndist(rng);
    // Inject controlled spikes so top-20 ordering and penalty adjustment are non-trivial.
    h_logits[1234]          = 14.5f;
    h_logits[20001]         = 13.8f;
    h_logits[kDomain + 777] = 15.2f;

    std::vector<int32_t> h_idmap(kDomain);
    for (int32_t i = 0; i < kDomain; ++i) h_idmap[std::size_t(i)] = i * 3 + 5;
    std::vector<int32_t> h_counts(dims::kVocab, 0);
    h_counts[std::size_t(h_idmap[1234])] = 2;
    const int32_t h_overlay[1]           = {h_idmap[20001]};
    const int32_t h_pos[kRows]           = {10, 11};
    const uint32_t h_draw                = 7u;

    DeviceBuffer d_logits(h_logits.size() * sizeof(float));
    DeviceBuffer d_idmap(h_idmap.size() * sizeof(int32_t));
    DeviceBuffer d_counts(h_counts.size() * sizeof(int32_t));
    DeviceBuffer d_overlay(sizeof(h_overlay));
    DeviceBuffer d_pos(sizeof(h_pos));
    DeviceBuffer d_draw(sizeof(h_draw));
    DeviceBuffer d_out(sizeof(int32_t) * kRows);
    DeviceBuffer d_dist(sizeof(DraftDistribution) * kRows);
    DeviceBuffer d_cfg(sizeof(SamplingConfig));
    const std::size_t ws_bytes = sampling_workspace_bytes(kDomain, kRows);
    DeviceBuffer d_ws(ws_bytes);

    CUDA_CHECK(cudaMemcpy(d_logits.p, h_logits.data(), d_logits.bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_idmap.p, h_idmap.data(), d_idmap.bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_counts.p, h_counts.data(), d_counts.bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_overlay.p, h_overlay, sizeof(h_overlay), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_pos.p, h_pos, sizeof(h_pos), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_draw.p, &h_draw, sizeof(h_draw), cudaMemcpyHostToDevice));

    // 1. Greedy with presence+frequency penalty + overlay
    SamplingConfig cfg{};
    cfg.temperature       = 0.0f;
    cfg.top_k             = 20;
    cfg.top_p             = 0.95f;
    cfg.presence_penalty  = 1.5f;
    cfg.frequency_penalty = 0.5f;
    cfg.seed              = 99999ULL;
    cfg.token_counts      = static_cast<int32_t*>(d_counts.p);
    CUDA_CHECK(cudaMemcpy(d_cfg.p, &cfg, sizeof(cfg), cudaMemcpyHostToDevice));
    sample_drafts(static_cast<const float*>(d_logits.p), kRows, kDomain, kDomain,
                  static_cast<const int32_t*>(d_idmap.p),
                  static_cast<const SamplingConfig*>(d_cfg.p),
                  static_cast<const int32_t*>(d_pos.p), 2, static_cast<const uint32_t*>(d_draw.p),
                  static_cast<const int32_t*>(d_overlay.p), 1, static_cast<int32_t*>(d_out.p),
                  static_cast<DraftDistribution*>(d_dist.p), d_ws.p, d_ws.bytes, nullptr);
    CUDA_CHECK(cudaDeviceSynchronize());
    int32_t got_greedy[kRows] = {};
    CUDA_CHECK(cudaMemcpy(got_greedy, d_out.p, sizeof(got_greedy), cudaMemcpyDeviceToHost));
    for (int r = 0; r < kRows; ++r) {
        float best_v = -1e30f;
        int best_i   = -1;
        for (int i = 0; i < kDomain; ++i) {
            int cnt = h_counts[std::size_t(h_idmap[std::size_t(i)])] +
                      (h_idmap[std::size_t(i)] == h_overlay[0] ? 1 : 0);
            float v = h_logits[std::size_t(r) * kDomain + std::size_t(i)];
            if (cnt > 0) v -= cfg.presence_penalty;
            v -= cfg.frequency_penalty * float(cnt);
            if (v > best_v) {
                best_v = v;
                best_i = i;
            }
        }
        require(got_greedy[r] == h_idmap[std::size_t(best_i)],
                "sample_drafts greedy with penalties mismatch");
    }

    // 2. Stochastic top-k/top-p with penalties + DraftDistribution verification
    cfg.temperature = 0.8f;
    cfg.top_k       = 12;
    cfg.top_p       = 0.9f;
    CUDA_CHECK(cudaMemcpy(d_cfg.p, &cfg, sizeof(cfg), cudaMemcpyHostToDevice));
    sample_drafts(static_cast<const float*>(d_logits.p), kRows, kDomain, kDomain,
                  static_cast<const int32_t*>(d_idmap.p),
                  static_cast<const SamplingConfig*>(d_cfg.p),
                  static_cast<const int32_t*>(d_pos.p), 2, static_cast<const uint32_t*>(d_draw.p),
                  static_cast<const int32_t*>(d_overlay.p), 1, static_cast<int32_t*>(d_out.p),
                  static_cast<DraftDistribution*>(d_dist.p), d_ws.p, d_ws.bytes, nullptr);
    CUDA_CHECK(cudaDeviceSynchronize());
    int32_t got_tok[kRows]          = {};
    DraftDistribution got_dist[kRows] = {};
    CUDA_CHECK(cudaMemcpy(got_tok, d_out.p, sizeof(got_tok), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(got_dist, d_dist.p, sizeof(got_dist), cudaMemcpyDeviceToHost));
    for (int r = 0; r < kRows; ++r) {
        std::vector<std::pair<float, int>> items(kDomain);
        for (int i = 0; i < kDomain; ++i) {
            int cnt = h_counts[std::size_t(h_idmap[std::size_t(i)])] +
                      (h_idmap[std::size_t(i)] == h_overlay[0] ? 1 : 0);
            float v = h_logits[std::size_t(r) * kDomain + std::size_t(i)];
            if (cnt > 0) v -= cfg.presence_penalty;
            v -= cfg.frequency_penalty * float(cnt);
            items[std::size_t(i)] = {v, i};
        }
        std::partial_sort(items.begin(), items.begin() + cfg.top_k, items.end(),
                          [](const auto& a, const auto& b) {
                              return a.first != b.first ? a.first > b.first : a.second < b.second;
                          });
        require(got_dist[r].n >= 1 && got_dist[r].n <= cfg.top_k, "bad DraftDistribution support");
        float psum = 0.0f;
        bool found = false;
        for (int j = 0; j < got_dist[r].n; ++j) {
            require(got_dist[r].ids[j] == h_idmap[std::size_t(items[std::size_t(j)].second)],
                    "warp-bitonic top-k id order mismatch");
            psum += got_dist[r].probs[j];
            if (got_dist[r].ids[j] == got_tok[r]) found = true;
        }
        require(std::fabs(psum - 1.0f) < 1e-4f, "DraftDistribution probabilities do not sum to 1");
        require(found, "sampled draft token outside DraftDistribution support");
    }
    std::cout << "  warp-bitonic sampling & sample_drafts ok\n";
}

void test_gr_norm_down_equivalence() {
    // Compare fused gr_norm_down against unfused gr_norm + linear_fp8(256, 8192, SiluQuarter).
    constexpr int T = 4;
    std::mt19937 rng(99);
    std::normal_distribution<float> ndist(0.0f, 0.5f);

    std::vector<float> h_X(std::size_t(T) * dims::kStreamHidden);
    std::vector<float> h_norm(dims::kStreamHidden);
    std::vector<__nv_bfloat16> h_inj(std::size_t(dims::kStreams) * dims::kStreamHidden);
    std::vector<__nv_bfloat16> h_down_bf16(std::size_t(dims::kGrLowRank) * dims::kStreamHidden);
    for (auto& v : h_X) v = ndist(rng);
    for (auto& v : h_norm) v = 1.0f + 0.1f * ndist(rng);
    for (auto& v : h_inj) v = __float2bfloat16(0.05f * ndist(rng));
    for (auto& v : h_down_bf16) v = __float2bfloat16(0.03f * ndist(rng));

    DeviceBuffer d_X(h_X.size() * sizeof(float));
    DeviceBuffer d_norm(h_norm.size() * sizeof(float));
    DeviceBuffer d_inj(h_inj.size() * sizeof(__nv_bfloat16));
    DeviceBuffer d_down_bf16(h_down_bf16.size() * sizeof(__nv_bfloat16));
    DeviceBuffer d_down_codes(std::size_t(dims::kGrLowRank) * dims::kStreamHidden);
    DeviceBuffer d_down_scales(std::size_t(dims::kGrLowRank) * sizeof(__nv_bfloat16));
    CUDA_CHECK(cudaMemcpy(d_X.p, h_X.data(), d_X.bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_norm.p, h_norm.data(), d_norm.bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_inj.p, h_inj.data(), d_inj.bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_down_bf16.p, h_down_bf16.data(), d_down_bf16.bytes, cudaMemcpyHostToDevice));
    quantize_bf16_to_fp8_row(static_cast<const __nv_bfloat16*>(d_down_bf16.p), dims::kGrLowRank,
                             dims::kStreamHidden, static_cast<uint8_t*>(d_down_codes.p),
                             static_cast<__nv_bfloat16*>(d_down_scales.p), nullptr);

    DeviceBuffer d_Xn1(T * dims::kStreamHidden * sizeof(__nv_bfloat16));
    DeviceBuffer d_Xn2(T * dims::kStreamHidden * sizeof(__nv_bfloat16));
    DeviceBuffer d_inj1(T * dims::kStreams * sizeof(float));
    DeviceBuffer d_inj2(T * dims::kStreams * sizeof(float));
    DeviceBuffer d_r1(T * dims::kGrLowRankPadded * sizeof(__nv_bfloat16));
    DeviceBuffer d_r2(T * dims::kGrLowRankPadded * sizeof(__nv_bfloat16));
    d_r1.fill(0);
    d_r2.fill(0);

    gr_norm(static_cast<const float*>(d_X.p), T, static_cast<const float*>(d_norm.p),
            static_cast<const __nv_bfloat16*>(d_inj.p), static_cast<__nv_bfloat16*>(d_Xn1.p),
            static_cast<float*>(d_inj1.p), nullptr);
    Fp8RowWeight w{static_cast<const uint8_t*>(d_down_codes.p),
                   static_cast<const __nv_bfloat16*>(d_down_scales.p), dims::kGrLowRank,
                   dims::kStreamHidden};
    const std::size_t ws_bytes = linear_fp8_workspace_bytes(dims::kGrLowRank, dims::kStreamHidden, T);
    DeviceBuffer d_ws(std::max<std::size_t>(ws_bytes, 256));
    linear_fp8(static_cast<const __nv_bfloat16*>(d_Xn1.p), T, w,
               linear_silu_quarter(static_cast<__nv_bfloat16*>(d_r1.p)), d_ws.p, d_ws.bytes, nullptr);

    gr_norm_down(static_cast<const float*>(d_X.p), T, static_cast<const float*>(d_norm.p),
                 static_cast<const __nv_bfloat16*>(d_inj.p),
                 static_cast<const uint8_t*>(d_down_codes.p),
                 static_cast<const __nv_bfloat16*>(d_down_scales.p),
                 static_cast<__nv_bfloat16*>(d_Xn2.p), static_cast<float*>(d_inj2.p),
                 static_cast<__nv_bfloat16*>(d_r2.p), nullptr);

    std::vector<__nv_bfloat16> h_r1(T * dims::kGrLowRankPadded), h_r2(T * dims::kGrLowRankPadded);
    std::vector<float> h_i1(T * 4), h_i2(T * 4);
    CUDA_CHECK(cudaMemcpy(h_r1.data(), d_r1.p, d_r1.bytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_r2.data(), d_r2.p, d_r2.bytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_i1.data(), d_inj1.p, d_inj1.bytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_i2.data(), d_inj2.p, d_inj2.bytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaDeviceSynchronize());

    double r_err = 0.0, r_ref = 0.0;
    for (std::size_t i = 0; i < h_r1.size(); ++i) {
        const double a = __bfloat162float(h_r1[i]);
        const double b = __bfloat162float(h_r2[i]);
        r_err += (a - b) * (a - b);
        r_ref += a * a;
    }
    double i_err = 0.0;
    for (std::size_t i = 0; i < h_i1.size(); ++i) i_err = std::max(i_err, std::fabs(double(h_i1[i] - h_i2[i])));
    const double rel = std::sqrt(r_err / r_ref);
    std::cout << "  gr_norm_down vs unfused rel_rmse=" << rel << " inj_max_err=" << i_err << "\n";
    require(rel < 1e-2 && i_err < 1e-4, "gr_norm_down equivalence failed");
}

void test_ple_int4_dequant() {
    constexpr int T = 7;
    constexpr int kTotalElems = T * dims::kHidden;
    constexpr float kWeightScale = 0.00512695f;
    std::mt19937 rng(20261208);
    std::normal_distribution<float> dist(0.0f, 1.5f);

    std::vector<uint8_t> h_fp8(kTotalElems);
    std::vector<float> h_fp8_ref(kTotalElems);
    for (int i = 0; i < kTotalElems; ++i) {
        __nv_fp8_e4m3 f8(dist(rng));
        h_fp8[i] = f8.__x;
        h_fp8_ref[i] = static_cast<float>(f8) * kWeightScale;
    }

    std::vector<uint8_t> h_int4(T * io::kNgramHeads * io::kNgramInt4RowBytes);
    for (int r = 0; r < T * io::kNgramHeads; ++r) {
        io::quantize_ple_row_fp8_to_int4(h_fp8.data() + r * io::kNgramRowBytes,
                                         h_int4.data() + r * io::kNgramInt4RowBytes);
    }

    DeviceBuffer d_in(h_int4.size());
    DeviceBuffer d_out(kTotalElems * sizeof(__nv_bfloat16));
    CUDA_CHECK(cudaMemcpy(d_in.p, h_int4.data(), h_int4.size(), cudaMemcpyHostToDevice));
    ple_dequant_int4(static_cast<const uint8_t*>(d_in.p), T, kWeightScale,
                     static_cast<__nv_bfloat16*>(d_out.p), nullptr);
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<__nv_bfloat16> h_out(kTotalElems);
    CUDA_CHECK(cudaMemcpy(h_out.data(), d_out.p, d_out.bytes, cudaMemcpyDeviceToHost));

    // Verify exact match against CPU INT4 dequant AND high cosine vs FP8 source.
    double max_cpu_diff = 0.0, err2 = 0.0, ref2 = 0.0;
    for (int t = 0; t < T; ++t) {
        for (int head = 0; head < io::kNgramHeads; ++head) {
            const uint8_t* hrow = h_int4.data() + (t * io::kNgramHeads + head) * io::kNgramInt4RowBytes;
            for (int g = 0; g < 8; ++g) {
                __nv_fp8_e4m3 f8;
                f8.__x = hrow[64 + g];
                const float sc = static_cast<float>(f8) * kWeightScale * (1.0f / 7.5f);
                for (int j = 0; j < 16; ++j) {
                    const uint8_t byte = hrow[g * 8 + (j >> 1)];
                    const int u = (j & 1) ? ((byte >> 4) & 0xF) : (byte & 0xF);
                    const float want = __bfloat162float(__float2bfloat16_rn((float(u) - 7.5f) * sc));
                    const int idx = t * dims::kHidden + head * dims::kPleHeadDim + g * 16 + j;
                    const float got = __bfloat162float(h_out[idx]);
                    max_cpu_diff = std::max(max_cpu_diff, double(std::fabs(got - want)));
                    const double d = double(got) - double(h_fp8_ref[idx]);
                    err2 += d * d;
                    ref2 += double(h_fp8_ref[idx]) * double(h_fp8_ref[idx]);
                }
            }
        }
    }
    const double rel_rmse = std::sqrt(err2 / ref2);
    std::cout << "  ple_dequant_int4: max_cpu_diff=" << max_cpu_diff << " rel_rmse_vs_fp8=" << rel_rmse << "\n";
    require(max_cpu_diff == 0.0, "ple_dequant_int4 GPU vs CPU mismatch");
    require(rel_rmse < 0.09, "ple_dequant_int4 rel_rmse too high");
}

}  // namespace

int main() {
    std::cout << "[test_ple_and_kernels]\n";
    test_ngram_hashing();
    test_ple_dequant();
    test_ple_int4_dequant();
    test_ple_gather_dequant_device();
    test_warp_bitonic_sampling();
    test_gr_norm_down_equivalence();
    std::cout << "PASS\n";
    return 0;
}
