// GPU + host kernel tests for PLE hashing/dequant/mix and GR norm_down (Qwen4-35B-A3B dims).
#include "core/arena.h"
#include "core/device.h"
#include "core/host_memory.h"
#include "core/model_dims.h"
#include "io/ple_store.h"
#include "kernels/gdn/gdn.h"
#include "kernels/gr/gr.h"
#include "kernels/head/head.h"
#include "kernels/linear/linear.h"
#include "kernels/ple/ple.h"
#include "kernels/qsa/qsa.h"

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <numeric>
#include <random>
#include <thread>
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

void test_gr_down_ksplit_equivalence() {
    // Batched GR down (gr_norm + gr_down_ksplit) against gr_norm + linear_fp8(256, 8192,
    // SiluQuarter) at 9..64 rows: only FP32 summation orders differ. Run twice per T to check
    // the self-resetting tile counters, and once more after T = 64 at a smaller T.
    std::mt19937 rng(1234);
    std::normal_distribution<float> ndist(0.0f, 0.5f);
    constexpr int kMaxT = kGrDownKSplitMaxTokens;
    std::vector<float> h_X(std::size_t(kMaxT) * dims::kStreamHidden);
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
    DeviceBuffer d_codes(std::size_t(dims::kGrLowRank) * dims::kStreamHidden);
    DeviceBuffer d_scales(std::size_t(dims::kGrLowRank) * sizeof(__nv_bfloat16));
    CUDA_CHECK(cudaMemcpy(d_X.p, h_X.data(), d_X.bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_norm.p, h_norm.data(), d_norm.bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_inj.p, h_inj.data(), d_inj.bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_down_bf16.p, h_down_bf16.data(), d_down_bf16.bytes, cudaMemcpyHostToDevice));
    quantize_bf16_to_fp8_row(static_cast<const __nv_bfloat16*>(d_down_bf16.p), dims::kGrLowRank,
                             dims::kStreamHidden, static_cast<uint8_t*>(d_codes.p),
                             static_cast<__nv_bfloat16*>(d_scales.p), nullptr);
    const Fp8RowWeight w{static_cast<const uint8_t*>(d_codes.p),
                         static_cast<const __nv_bfloat16*>(d_scales.p), dims::kGrLowRank,
                         dims::kStreamHidden};
    DeviceBuffer d_Xn(std::size_t(kMaxT) * dims::kStreamHidden * sizeof(__nv_bfloat16));
    DeviceBuffer d_i(std::size_t(kMaxT) * dims::kStreams * sizeof(float));
    DeviceBuffer d_r1(std::size_t(kMaxT) * dims::kGrLowRankPadded * sizeof(__nv_bfloat16));
    DeviceBuffer d_r2(std::size_t(kMaxT) * dims::kGrLowRankPadded * sizeof(__nv_bfloat16));
    DeviceBuffer d_ks(gr_down_ksplit_workspace_bytes(kMaxT));
    d_ks.fill(0);
    const std::size_t ws_bytes = linear_fp8_workspace_bytes(dims::kGrLowRank, dims::kStreamHidden, kMaxT);
    DeviceBuffer d_ws(std::max<std::size_t>(ws_bytes, 256));
    double worst = 0.0;
    for (const int T : {9, 16, 17, 24, 32, 33, 40, 64, 20}) {
        for (int rep = 0; rep < 2; ++rep) {
            d_r1.fill(0);
            d_r2.fill(0);
            gr_norm(static_cast<const float*>(d_X.p), T, static_cast<const float*>(d_norm.p),
                    static_cast<const __nv_bfloat16*>(d_inj.p), static_cast<__nv_bfloat16*>(d_Xn.p),
                    static_cast<float*>(d_i.p), nullptr, /*pdl=*/true);
            linear_fp8(static_cast<const __nv_bfloat16*>(d_Xn.p), T, w,
                       linear_silu_quarter(static_cast<__nv_bfloat16*>(d_r1.p)), d_ws.p, d_ws.bytes,
                       nullptr);
            gr_down_ksplit(static_cast<const __nv_bfloat16*>(d_Xn.p), T,
                           static_cast<const uint8_t*>(d_codes.p),
                           static_cast<const __nv_bfloat16*>(d_scales.p), d_ks.p,
                           static_cast<__nv_bfloat16*>(d_r2.p), nullptr);
            std::vector<__nv_bfloat16> h_r1(std::size_t(kMaxT) * dims::kGrLowRankPadded);
            std::vector<__nv_bfloat16> h_r2(h_r1.size());
            CUDA_CHECK(cudaMemcpy(h_r1.data(), d_r1.p, d_r1.bytes, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(h_r2.data(), d_r2.p, d_r2.bytes, cudaMemcpyDeviceToHost));
            double err = 0.0, ref = 0.0;
            for (std::size_t i = 0; i < h_r1.size(); ++i) {
                const double a = __bfloat162float(h_r1[i]);
                const double b = __bfloat162float(h_r2[i]);
                if (i >= std::size_t(T) * dims::kGrLowRankPadded)
                    require(b == 0.0, "gr_down_ksplit wrote rows beyond T");
                err += (a - b) * (a - b);
                ref += a * a;
            }
            const double rel = std::sqrt(err / ref);
            worst = std::max(worst, rel);
            require(rel < 1e-2, "gr_down_ksplit equivalence failed");
        }
    }
    std::vector<unsigned> h_cnt(16);
    CUDA_CHECK(cudaMemcpy(h_cnt.data(), d_ks.p, h_cnt.size() * sizeof(unsigned), cudaMemcpyDeviceToHost));
    for (const unsigned c : h_cnt) require(c == 0, "gr_down_ksplit left a tile counter set");
    std::cout << "  gr_down_ksplit vs gr_norm + linear_fp8 at 9..64 rows: worst rel_rmse=" << worst << "\n";
}

void test_gr_norm_split_exact() {
    // Batched steps: gr_norm(split) + gr_down_ksplit(inject) must give gr_norm's Xn and inj bit for
    // bit, and the same r as gr_down_ksplit without the inject CTAs.
    std::mt19937 rng(4321);
    std::normal_distribution<float> ndist(0.0f, 0.5f);
    constexpr int kMaxT = kGrDownKSplitMaxTokens;
    std::vector<float> h_X(std::size_t(kMaxT) * dims::kStreamHidden);
    std::vector<float> h_norm(dims::kStreamHidden);
    std::vector<__nv_bfloat16> h_inj(std::size_t(dims::kStreams) * dims::kStreamHidden);
    std::vector<__nv_bfloat16> h_down_bf16(std::size_t(dims::kGrLowRank) * dims::kStreamHidden);
    for (std::size_t i = 0; i < h_X.size(); ++i) h_X[i] = ndist(rng) * (1.0f + float(i % 7));
    for (auto& v : h_norm) v = 1.0f + 0.1f * ndist(rng);
    for (auto& v : h_inj) v = __float2bfloat16(0.05f * ndist(rng));
    for (auto& v : h_down_bf16) v = __float2bfloat16(0.03f * ndist(rng));
    DeviceBuffer d_X(h_X.size() * sizeof(float));
    DeviceBuffer d_norm(h_norm.size() * sizeof(float));
    DeviceBuffer d_inj(h_inj.size() * sizeof(__nv_bfloat16));
    DeviceBuffer d_down_bf16(h_down_bf16.size() * sizeof(__nv_bfloat16));
    DeviceBuffer d_codes(std::size_t(dims::kGrLowRank) * dims::kStreamHidden);
    DeviceBuffer d_scales(std::size_t(dims::kGrLowRank) * sizeof(__nv_bfloat16));
    CUDA_CHECK(cudaMemcpy(d_X.p, h_X.data(), d_X.bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_norm.p, h_norm.data(), d_norm.bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_inj.p, h_inj.data(), d_inj.bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_down_bf16.p, h_down_bf16.data(), d_down_bf16.bytes, cudaMemcpyHostToDevice));
    quantize_bf16_to_fp8_row(static_cast<const __nv_bfloat16*>(d_down_bf16.p), dims::kGrLowRank,
                             dims::kStreamHidden, static_cast<uint8_t*>(d_codes.p),
                             static_cast<__nv_bfloat16*>(d_scales.p), nullptr);
    const auto* X     = static_cast<const float*>(d_X.p);
    const auto* norm  = static_cast<const float*>(d_norm.p);
    const auto* inj_w = static_cast<const __nv_bfloat16*>(d_inj.p);
    const auto* codes = static_cast<const uint8_t*>(d_codes.p);
    const auto* scl   = static_cast<const __nv_bfloat16*>(d_scales.p);
    const std::size_t xn_bytes = std::size_t(kMaxT) * dims::kStreamHidden * sizeof(__nv_bfloat16);
    const std::size_t r_bytes  = std::size_t(kMaxT) * dims::kGrLowRankPadded * sizeof(__nv_bfloat16);
    DeviceBuffer d_Xn1(xn_bytes), d_Xn2(xn_bytes), d_Xn3(xn_bytes);
    DeviceBuffer d_i1(std::size_t(kMaxT) * dims::kStreams * sizeof(float)), d_i2(d_i1.bytes);
    DeviceBuffer d_r1(r_bytes), d_r2(r_bytes);
    DeviceBuffer d_ks(gr_down_ksplit_workspace_bytes(kMaxT));
    d_ks.fill(0);
    auto same = [](const DeviceBuffer& a, const DeviceBuffer& b, std::size_t bytes) {
        std::vector<unsigned char> ha(bytes), hb(bytes);
        CUDA_CHECK(cudaMemcpy(ha.data(), a.p, bytes, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(hb.data(), b.p, bytes, cudaMemcpyDeviceToHost));
        return ha == hb;
    };
    for (const int T : {1, 13, 16, 17, 24, 40, 64}) {
        d_Xn1.fill(0);
        d_Xn2.fill(0xff);
        d_Xn3.fill(0x7f);
        d_i1.fill(0);
        d_i2.fill(0xff);
        d_r1.fill(0);
        d_r2.fill(0);
        gr_norm(X, T, norm, inj_w, static_cast<__nv_bfloat16*>(d_Xn1.p), static_cast<float*>(d_i1.p),
                nullptr);
        gr_norm(X, T, norm, nullptr, static_cast<__nv_bfloat16*>(d_Xn3.p), nullptr, nullptr);
        gr_down_ksplit(static_cast<const __nv_bfloat16*>(d_Xn1.p), T, codes, scl, d_ks.p,
                       static_cast<__nv_bfloat16*>(d_r1.p), nullptr);
        gr_norm(X, T, norm, nullptr, static_cast<__nv_bfloat16*>(d_Xn2.p), nullptr, nullptr,
                /*pdl=*/true, /*split=*/true);
        gr_down_ksplit(static_cast<const __nv_bfloat16*>(d_Xn2.p), T, codes, scl, d_ks.p,
                       static_cast<__nv_bfloat16*>(d_r2.p), nullptr, inj_w, static_cast<float*>(d_i2.p));
        const std::size_t xn_used = std::size_t(T) * dims::kStreamHidden * sizeof(__nv_bfloat16);
        require(same(d_Xn1, d_Xn2, xn_used), "gr_norm split: Xn differs from gr_norm<true>");
        require(same(d_Xn3, d_Xn2, xn_used), "gr_norm split: Xn differs from gr_norm<false>");
        require(same(d_i1, d_i2, std::size_t(T) * dims::kStreams * sizeof(float)),
                "gr_down_ksplit inject: inj differs from gr_norm");
        require(same(d_r1, d_r2, r_bytes), "gr_down_ksplit inject: r differs");
    }
    std::cout << "  gr_norm split + gr_down_ksplit inject: Xn, inj, r bit-identical at 1..64 rows\n";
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

void test_gdn_deferred_fold_exactness() {
    std::mt19937 rng(4242);
    std::normal_distribution<float> dist(0.0f, 0.35f);
    constexpr int B = 4;
    constexpr int W = 4;
    constexpr int T = B * W;

    DeviceBuffer d_pool_def(gdn_state_pool_bytes(B)), d_pool_ref(gdn_state_pool_bytes(B));
    DeviceBuffer d_rec_def(gdn_records_bytes(B)), d_rec_ref(gdn_records_bytes(B));
    d_pool_def.fill(0);
    d_pool_ref.fill(0);
    d_rec_def.fill(0);
    d_rec_ref.fill(0);
    GdnStatePool pool_def = gdn_state_pool_bind(d_pool_def.p, d_pool_def.bytes, B);
    GdnStatePool pool_ref = gdn_state_pool_bind(d_pool_ref.p, d_pool_ref.bytes, B);
    GdnRecords rec_def    = gdn_records_bind(d_rec_def.p, d_rec_def.bytes, B);
    GdnRecords rec_ref    = gdn_records_bind(d_rec_ref.p, d_rec_ref.bytes, B);

    std::vector<float> h_cw(dims::kGdnConvChannels * 4);
    for (auto& x : h_cw) x = dist(rng);
    DeviceBuffer d_cw(h_cw.size() * sizeof(float));
    CUDA_CHECK(cudaMemcpy(d_cw.p, h_cw.data(), d_cw.bytes, cudaMemcpyHostToDevice));

    std::vector<float> h_ir(gdn_dims::kRecurrentLayerElems);
    std::vector<__nv_bfloat16> h_ic(gdn_dims::kConvLayerElems);
    for (int s = 0; s < B; ++s) {
        for (auto& x : h_ir) x = dist(rng) * 0.2f;
        for (auto& x : h_ic) x = __float2bfloat16(dist(rng));
        CUDA_CHECK(cudaMemcpy(gdn_recurrent_state(pool_def, s, 0), h_ir.data(),
                              h_ir.size() * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(gdn_recurrent_state(pool_ref, s, 0), h_ir.data(),
                              h_ir.size() * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(gdn_conv_state(pool_def, s, 0), h_ic.data(),
                              h_ic.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(gdn_conv_state(pool_ref, s, 0), h_ic.data(),
                              h_ic.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    }

    const int commits[3][B] = {{1, 2, 3, 4}, {4, 1, 2, 3}, {2, 4, 1, 3}};
    const int slots[3][B]   = {{0, 1, 2, 3}, {3, 1, 0, 2}, {2, 3, 1, 0}};
    std::vector<GdnPendingFold> h_pend(B, GdnPendingFold{0, 0});

    for (int st = 0; st < 3; ++st) {
        std::vector<__nv_bfloat16> h_qkvz(std::size_t(T) * dims::kGdnQkvzRows);
        for (auto& x : h_qkvz) x = __float2bfloat16(dist(rng));
        std::vector<float> h_ab(std::size_t(T) * gdn_dims::kAbLd);
        std::vector<float> h_alog(gdn_dims::kValueHeads), h_bias(gdn_dims::kValueHeads);
        for (auto& x : h_ab) x = dist(rng);
        for (auto& x : h_alog) x = dist(rng) * 0.5f;
        for (auto& x : h_bias) x = dist(rng) * 0.5f;

        DeviceBuffer d_qkvz(h_qkvz.size() * sizeof(__nv_bfloat16));
        DeviceBuffer d_ab(h_ab.size() * sizeof(float));
        DeviceBuffer d_alog(h_alog.size() * sizeof(float));
        DeviceBuffer d_bias(h_bias.size() * sizeof(float));
        DeviceBuffer d_g(std::size_t(T) * dims::kGdnValueHeads * sizeof(float));
        DeviceBuffer d_beta(std::size_t(T) * dims::kGdnValueHeads * sizeof(float));
        DeviceBuffer d_cde(std::size_t(T) * dims::kGdnConvChannels * sizeof(__nv_bfloat16));
        DeviceBuffer d_cre(std::size_t(T) * dims::kGdnConvChannels * sizeof(__nv_bfloat16));
        DeviceBuffer d_ode(std::size_t(T) * gdn_dims::kValueDim * sizeof(__nv_bfloat16));
        DeviceBuffer d_ore(std::size_t(T) * gdn_dims::kValueDim * sizeof(__nv_bfloat16));
        CUDA_CHECK(cudaMemcpy(d_qkvz.p, h_qkvz.data(), d_qkvz.bytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_ab.p, h_ab.data(), d_ab.bytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_alog.p, h_alog.data(), d_alog.bytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_bias.p, h_bias.data(), d_bias.bytes, cudaMemcpyHostToDevice));
        gdn_gating(static_cast<const float*>(d_ab.p), static_cast<const float*>(d_alog.p),
                   static_cast<const float*>(d_bias.p), static_cast<float*>(d_g.p),
                   static_cast<float*>(d_beta.p), T, nullptr);
        const GdnFusedGate fg{static_cast<const float*>(d_ab.p),
                              static_cast<const float*>(d_alog.p),
                              static_cast<const float*>(d_bias.p)};

        std::vector<GdnStepControl> ctrl(B);
        for (int b = 0; b < B; ++b) ctrl[b] = {slots[st][b], slots[st][b], commits[st][b], 0};
        DeviceBuffer d_ctrl(ctrl.size() * sizeof(GdnStepControl));
        CUDA_CHECK(cudaMemcpy(d_ctrl.p, ctrl.data(), d_ctrl.bytes, cudaMemcpyHostToDevice));

        gdn_conv_record(static_cast<const __nv_bfloat16*>(d_qkvz.p),
                        static_cast<const float*>(d_cw.p), pool_def, 0,
                        static_cast<const GdnStepControl*>(d_ctrl.p), rec_def, W,
                        static_cast<__nv_bfloat16*>(d_cde.p), nullptr, B);
        gdn_recurrent_record(static_cast<const __nv_bfloat16*>(d_cde.p),
                             nullptr, nullptr,
                             pool_def, 0, static_cast<const GdnStepControl*>(d_ctrl.p), rec_def, W,
                             static_cast<__nv_bfloat16*>(d_ode.p), nullptr, B, &fg);
        for (int b = 0; b < B; ++b) {
            const int sl = slots[st][b];
            const int wb = (h_pend[sl].commit > 0) ? (h_pend[sl].bank ^ 1) : 0;
            h_pend[sl]   = {commits[st][b], wb};
        }
        CUDA_CHECK(cudaMemcpy(rec_def.pending, h_pend.data(), B * sizeof(GdnPendingFold),
                              cudaMemcpyHostToDevice));

        gdn_conv_record(static_cast<const __nv_bfloat16*>(d_qkvz.p),
                        static_cast<const float*>(d_cw.p), pool_ref, 0,
                        static_cast<const GdnStepControl*>(d_ctrl.p), rec_ref, W,
                        static_cast<__nv_bfloat16*>(d_cre.p), nullptr, B);
        gdn_recurrent_record(static_cast<const __nv_bfloat16*>(d_cre.p),
                             static_cast<const float*>(d_g.p), static_cast<const float*>(d_beta.p),
                             pool_ref, 0, static_cast<const GdnStepControl*>(d_ctrl.p), rec_ref, W,
                             static_cast<__nv_bfloat16*>(d_ore.p), nullptr, B);
        gdn_fold(pool_ref, rec_ref, static_cast<const GdnStepControl*>(d_ctrl.p), W, nullptr, 0, 0,
                 gdn_dims::kLayers, B);
        CUDA_CHECK(cudaDeviceSynchronize());

        std::vector<uint16_t> ode(std::size_t(T) * gdn_dims::kValueDim),
            ore(std::size_t(T) * gdn_dims::kValueDim);
        CUDA_CHECK(cudaMemcpy(ode.data(), d_ode.p, d_ode.bytes, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(ore.data(), d_ore.p, d_ore.bytes, cudaMemcpyDeviceToHost));
        for (std::size_t i = 0; i < ode.size(); ++i) {
            require(ode[i] == ore[i], "deferred GDN core mismatch");
        }
    }

    for (int s = 0; s < B; ++s) gdn_flush_pending(pool_def, rec_def, s, nullptr);
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<float> r1(h_ir.size()), r2(h_ir.size());
    std::vector<uint16_t> c1(h_ic.size()), c2(h_ic.size());
    for (int s = 0; s < B; ++s) {
        CUDA_CHECK(cudaMemcpy(r1.data(), gdn_recurrent_state(pool_def, s, 0),
                              r1.size() * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(r2.data(), gdn_recurrent_state(pool_ref, s, 0),
                              r2.size() * sizeof(float), cudaMemcpyDeviceToHost));
        for (std::size_t i = 0; i < r1.size(); ++i) {
            require(r1[i] == r2[i], "deferred GDN final recurrent state mismatch");
        }
        CUDA_CHECK(cudaMemcpy(c1.data(), gdn_conv_state(pool_def, s, 0),
                              c1.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(c2.data(), gdn_conv_state(pool_ref, s, 0),
                              c2.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
        for (std::size_t i = 0; i < c1.size(); ++i) {
            require(c1[i] == c2[i], "deferred GDN final conv state mismatch");
        }
    }
    // Also verify fused-gating T=1 decode matches unfused gdn_gating + gdn_recurrent_decode bit-for-bit.
    {
        std::vector<__nv_bfloat16> h_qkvz1(std::size_t(B) * dims::kGdnQkvzRows);
        for (auto& x : h_qkvz1) x = __float2bfloat16(dist(rng));
        std::vector<float> h_ab1(std::size_t(B) * gdn_dims::kAbLd);
        std::vector<float> h_alog1(gdn_dims::kValueHeads), h_bias1(gdn_dims::kValueHeads);
        for (auto& x : h_ab1) x = dist(rng);
        for (auto& x : h_alog1) x = dist(rng) * 0.5f;
        for (auto& x : h_bias1) x = dist(rng) * 0.5f;
        DeviceBuffer d_q1(h_qkvz1.size() * sizeof(__nv_bfloat16));
        DeviceBuffer d_ab1(h_ab1.size() * sizeof(float));
        DeviceBuffer d_al1(h_alog1.size() * sizeof(float));
        DeviceBuffer d_bi1(h_bias1.size() * sizeof(float));
        DeviceBuffer d_g1(std::size_t(B) * gdn_dims::kValueHeads * sizeof(float));
        DeviceBuffer d_b1(std::size_t(B) * gdn_dims::kValueHeads * sizeof(float));
        DeviceBuffer d_c1(std::size_t(B) * dims::kGdnConvChannels * sizeof(__nv_bfloat16));
        DeviceBuffer d_c2(std::size_t(B) * dims::kGdnConvChannels * sizeof(__nv_bfloat16));
        DeviceBuffer d_o1(std::size_t(B) * gdn_dims::kValueDim * sizeof(__nv_bfloat16));
        DeviceBuffer d_o2(std::size_t(B) * gdn_dims::kValueDim * sizeof(__nv_bfloat16));
        CUDA_CHECK(cudaMemcpy(d_q1.p, h_qkvz1.data(), d_q1.bytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_ab1.p, h_ab1.data(), d_ab1.bytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_al1.p, h_alog1.data(), d_al1.bytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_bi1.p, h_bias1.data(), d_bi1.bytes, cudaMemcpyHostToDevice));
        gdn_gating(static_cast<const float*>(d_ab1.p), static_cast<const float*>(d_al1.p),
                   static_cast<const float*>(d_bi1.p), static_cast<float*>(d_g1.p),
                   static_cast<float*>(d_b1.p), B, nullptr);
        std::vector<GdnStepControl> c1_ctrl(B);
        for (int b = 0; b < B; ++b) c1_ctrl[b] = {b, b, 1, 0};
        DeviceBuffer d_c1_ctrl(c1_ctrl.size() * sizeof(GdnStepControl));
        CUDA_CHECK(cudaMemcpy(d_c1_ctrl.p, c1_ctrl.data(), d_c1_ctrl.bytes, cudaMemcpyHostToDevice));
        const GdnFusedGate fg1{static_cast<const float*>(d_ab1.p),
                               static_cast<const float*>(d_al1.p),
                               static_cast<const float*>(d_bi1.p)};
        gdn_conv_decode(static_cast<const __nv_bfloat16*>(d_q1.p),
                        static_cast<const float*>(d_cw.p), pool_def, 0,
                        static_cast<const GdnStepControl*>(d_c1_ctrl.p),
                        static_cast<__nv_bfloat16*>(d_c1.p), nullptr, B, &rec_def);
        gdn_recurrent_decode(static_cast<const __nv_bfloat16*>(d_c1.p), nullptr, nullptr, pool_def,
                             0, static_cast<const GdnStepControl*>(d_c1_ctrl.p),
                             static_cast<__nv_bfloat16*>(d_o1.p), nullptr, B, &rec_def, &fg1);
        gdn_conv_decode(static_cast<const __nv_bfloat16*>(d_q1.p),
                        static_cast<const float*>(d_cw.p), pool_ref, 0,
                        static_cast<const GdnStepControl*>(d_c1_ctrl.p),
                        static_cast<__nv_bfloat16*>(d_c2.p), nullptr, B, &rec_ref);
        gdn_recurrent_decode(static_cast<const __nv_bfloat16*>(d_c2.p),
                             static_cast<const float*>(d_g1.p), static_cast<const float*>(d_b1.p),
                             pool_ref, 0, static_cast<const GdnStepControl*>(d_c1_ctrl.p),
                             static_cast<__nv_bfloat16*>(d_o2.p), nullptr, B, &rec_ref);
        CUDA_CHECK(cudaDeviceSynchronize());
        std::vector<uint16_t> o1(std::size_t(B) * gdn_dims::kValueDim),
            o2(std::size_t(B) * gdn_dims::kValueDim);
        CUDA_CHECK(cudaMemcpy(o1.data(), d_o1.p, d_o1.bytes, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(o2.data(), d_o2.p, d_o2.bytes, cudaMemcpyDeviceToHost));
        for (std::size_t i = 0; i < o1.size(); ++i) {
            require(o1[i] == o2[i], "fused GDN decode gating mismatch");
        }
    }
    std::cout << "  gdn_deferred_fold + fused gating + bf16x2 conv (3 steps bank 0/1 + decode + flush): BIT-EXACT\n";
}

void test_indexer_select_exact() {
    // Exact CPU-oracle test across all indexer_select_kernel paths:
    //   nb <= 512 (dense), 513..4096 (direct SMEM), 4097..16384 (compacted single-window),
    //   and 70000 (compacted multi-window >65536), including exact score ties.
    constexpr int kMaxBlocks = 70000;
    constexpr int kIdxHeads  = 4;
    constexpr int kIdxDim    = 128;
    constexpr int kTopBlocks = 512;

    std::vector<__nv_bfloat16> h_bk(std::size_t(kMaxBlocks) * kIdxDim, __float2bfloat16_rn(0.0f));
    std::vector<float> exact_score(kMaxBlocks, 0.0f);
    std::mt19937 rng(4242);
    std::uniform_int_distribution<int> bucket_dist(0, 63);  // force dense exact ties!
    for (int b = 0; b < kMaxBlocks; ++b) {
        // Discrete positive BF16 values -> exact score = val (when q_idx[h=0, d=0] = 1).
        const float val = static_cast<float>(1 + bucket_dist(rng)) * 0.25f +
                          ((b % 97 == 0) ? 32.0f : 0.0f);
        const __nv_bfloat16 bf = __float2bfloat16_rn(val);
        h_bk[std::size_t(b) * kIdxDim + 0] = bf;
        exact_score[b] = __bfloat162float(bf);
    }

    const std::vector<int> test_nbs = {128, 512, 513, 1024, 4096, 4097, 16384, 70000};
    const int T = static_cast<int>(test_nbs.size());
    std::vector<__nv_bfloat16> h_q(std::size_t(T) * kIdxHeads * kIdxDim, __float2bfloat16_rn(0.0f));
    std::vector<int32_t> h_pos(T);
    for (int t = 0; t < T; ++t) {
        h_q[std::size_t(t) * kIdxHeads * kIdxDim + 0] = __float2bfloat16_rn(1.0f);
        h_pos[t] = test_nbs[t] * 4 - 1;
    }

    DeviceBuffer d_bk(h_bk.size() * 2), d_q(h_q.size() * 2), d_pos(h_pos.size() * 4);
    DeviceBuffer d_sel(std::size_t(T) * kTopBlocks * 4), d_cnt(std::size_t(T) * 4);
    const std::size_t ws_bytes = indexer_score_workspace_bytes(T, kMaxBlocks);
    DeviceBuffer d_ws(ws_bytes);
    CUDA_CHECK(cudaMemcpy(d_bk.p, h_bk.data(), d_bk.bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_q.p, h_q.data(), d_q.bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_pos.p, h_pos.data(), d_pos.bytes, cudaMemcpyHostToDevice));

    indexer_score_topk(static_cast<const __nv_bfloat16*>(d_q.p),
                       static_cast<const __nv_bfloat16*>(d_bk.p),
                       static_cast<const int32_t*>(d_pos.p), T, kMaxBlocks,
                       d_ws.p, d_ws.bytes,
                       static_cast<int32_t*>(d_sel.p),
                       static_cast<int32_t*>(d_cnt.p), nullptr);
    std::vector<int32_t> h_sel(std::size_t(T) * kTopBlocks), h_cnt(T);
    CUDA_CHECK(cudaMemcpy(h_sel.data(), d_sel.p, d_sel.bytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_cnt.data(), d_cnt.p, d_cnt.bytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaDeviceSynchronize());

    for (int t = 0; t < T; ++t) {
        const int nb   = test_nbs[t];
        const int want = std::min(kTopBlocks, nb);
        require(h_cnt[t] == want, "indexer_select count mismatch");
        std::vector<int> ids(nb);
        for (int b = 0; b < nb; ++b) ids[b] = b;
        std::nth_element(ids.begin(), ids.begin() + want, ids.end(), [&](int a, int b) {
            return exact_score[a] != exact_score[b] ? exact_score[a] > exact_score[b] : a < b;
        });
        ids.resize(want);
        std::sort(ids.begin(), ids.end());
        for (int i = 0; i < want; ++i) {
            if (h_sel[std::size_t(t) * kTopBlocks + i] != ids[i]) {
                std::cerr << "indexer_select mismatch nb=" << nb << " i=" << i
                          << " got=" << h_sel[std::size_t(t) * kTopBlocks + i]
                          << " want=" << ids[i] << "\n";
                std::exit(1);
            }
        }
    }
    std::cout << "  indexer_select_exact: 8/8 nb regimes (128..70000 w/ dense ties) bit-exact\n";
}

void test_indexer_fp8_keys() {
    // FP8 (E4M3) block keys through every score path (decode <= 4 and <= 8 rows, the 16- and
    // 32-token prefill CTAs) against a CPU oracle. Each query head has one nonzero dim (spread over
    // the permuted k order) of weight +-2^j, so scores are exact sums of E4M3 values with ReLU and
    // the top-512 must match exactly, ties -> lower block id.
    constexpr int kBlocks = 6000, kIdxDim = 128, kTop = 512;
    constexpr int kDims[4] = {5, 38, 71, 126};
    std::mt19937 rng(77);
    std::uniform_int_distribution<int> code_dist(0, 0x5f);  // finite, |v| <= 2^4 * 1.875
    std::vector<std::uint8_t> h_keys(std::size_t(kBlocks) * kIdxDim);
    std::vector<float> keyf(h_keys.size());
    for (std::size_t i = 0; i < h_keys.size(); ++i) {
        __nv_fp8_e4m3 v;
        v.__x     = static_cast<__nv_fp8_storage_t>(code_dist(rng) | ((rng() & 1u) ? 0x80 : 0));
        h_keys[i] = v.__x;
        keyf[i]   = static_cast<float>(v);
    }
    DeviceBuffer d_keys(h_keys.size());
    CUDA_CHECK(cudaMemcpy(d_keys.p, h_keys.data(), d_keys.bytes, cudaMemcpyHostToDevice));
    const float kWeights[4] = {1.0f, 2.0f, -1.0f, 0.5f};
    for (const int T : {1, 6, 12, 40}) {
        std::vector<__nv_bfloat16> h_q(std::size_t(T) * 4 * kIdxDim, __float2bfloat16_rn(0.0f));
        std::vector<int32_t> h_pos(T);
        std::vector<float> w(std::size_t(T) * 4);
        for (int t = 0; t < T; ++t) {
            h_pos[t] = (kBlocks - 3 * (T - 1 - t)) * 4 - 1;
            for (int h = 0; h < 4; ++h) {
                w[std::size_t(t) * 4 + h] = kWeights[(t + h) % 4];
                h_q[(std::size_t(t) * 4 + h) * kIdxDim + kDims[h]] =
                    __float2bfloat16_rn(w[std::size_t(t) * 4 + h]);
            }
        }
        DeviceBuffer d_q(h_q.size() * 2), d_pos(h_pos.size() * 4);
        DeviceBuffer d_sel(std::size_t(T) * kTop * 4), d_cnt(std::size_t(T) * 4);
        DeviceBuffer d_ws(indexer_score_workspace_bytes(T, kBlocks));
        CUDA_CHECK(cudaMemcpy(d_q.p, h_q.data(), d_q.bytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_pos.p, h_pos.data(), d_pos.bytes, cudaMemcpyHostToDevice));
        indexer_score_topk(static_cast<const __nv_bfloat16*>(d_q.p),
                           static_cast<const __nv_bfloat16*>(d_keys.p),
                           static_cast<const int32_t*>(d_pos.p), T, kBlocks, d_ws.p, d_ws.bytes,
                           static_cast<int32_t*>(d_sel.p), static_cast<int32_t*>(d_cnt.p), nullptr,
                           IdxKeys::FP8);
        std::vector<int32_t> h_sel(std::size_t(T) * kTop), h_cnt(T);
        CUDA_CHECK(cudaMemcpy(h_sel.data(), d_sel.p, d_sel.bytes, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_cnt.data(), d_cnt.p, d_cnt.bytes, cudaMemcpyDeviceToHost));
        for (int t = 0; t < T; ++t) {
            const int nb = (h_pos[t] + 1) / 4;
            require(h_cnt[t] == kTop, "indexer fp8 keys: count");
            std::vector<float> score(nb);
            for (int b = 0; b < nb; ++b) {
                float sc = 0.0f;
                for (int h = 0; h < 4; ++h) {
                    sc += std::max(0.0f, w[std::size_t(t) * 4 + h] *
                                             keyf[std::size_t(b) * kIdxDim + kDims[h]]);
                }
                score[b] = sc;
            }
            std::vector<int> ids(nb);
            std::iota(ids.begin(), ids.end(), 0);
            std::nth_element(ids.begin(), ids.begin() + kTop, ids.end(), [&](int a, int b) {
                return score[a] != score[b] ? score[a] > score[b] : a < b;
            });
            ids.resize(kTop);
            std::sort(ids.begin(), ids.end());
            for (int i = 0; i < kTop; ++i) {
                if (h_sel[std::size_t(t) * kTop + i] != ids[i]) {
                    std::cerr << "indexer fp8 keys mismatch T=" << T << " t=" << t << " i=" << i
                              << " got=" << h_sel[std::size_t(t) * kTop + i] << " want=" << ids[i]
                              << "\n";
                    std::exit(1);
                }
            }
        }
    }
    std::cout << "  indexer_fp8_keys: decode (T=1, 6) and prefill (T=12, 40) score paths exact\n";
}

// Host E2M1 helpers for the FP4 block-key tests (round to nearest even, saturating).
float e2m1_value(unsigned code) {
    static const float kMag[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    return (code & 8u) ? -kMag[code & 7u] : kMag[code & 7u];
}
unsigned e2m1_code(float x) {
    const float a = std::fabs(x);
    const unsigned mag = unsigned(a > 0.25f) + unsigned(a >= 0.75f) + unsigned(a > 1.25f) +
                         unsigned(a >= 1.75f) + unsigned(a > 2.5f) + unsigned(a >= 3.5f) +
                         unsigned(a > 5.0f);
    return (std::signbit(x) ? 8u : 0u) | mag;
}

void test_indexer_fp4_keys() {
    // NVFP4 block keys (groups of 16 blocks: 16 x 64 code bytes, then 16 x 8 E4M3 scales) through
    // every score path against a CPU oracle, as test_indexer_fp8_keys: one nonzero query dim per
    // head of weight +-2^j, so every score is an exact sum and the top-512 must match exactly.
    constexpr int kBlocks = 6000, kIdxDim = 128, kTop = 512;  // 375 whole groups
    constexpr int kDims[4] = {5, 38, 71, 126};
    static_assert(kBlocks % kIdxFp4GroupBlocks == 0);
    std::mt19937 rng(78);
    std::uniform_int_distribution<int> code_dist(0, 15), scale_dist(0x28, 0x48);  // 2^-2 .. 2^2
    std::vector<std::uint8_t> h_keys(std::size_t(kBlocks / kIdxFp4GroupBlocks) * kIdxFp4GroupBytes);
    std::vector<float> keyf(std::size_t(kBlocks) * kIdxDim);
    for (int b = 0; b < kBlocks; ++b) {
        std::uint8_t* grp = h_keys.data() + std::size_t(b / kIdxFp4GroupBlocks) * kIdxFp4GroupBytes;
        const int j = b % kIdxFp4GroupBlocks;
        float scale[8];
        for (int g = 0; g < 8; ++g) {
            __nv_fp8_e4m3 v;
            v.__x = static_cast<__nv_fp8_storage_t>(scale_dist(rng));
            grp[kIdxFp4GroupBlocks * kIdxFp4CodeBytes + j * kIdxFp4ScaleBytes + g] = v.__x;
            scale[g] = static_cast<float>(v);
        }
        for (int d = 0; d < kIdxDim; d += 2) {
            const unsigned lo = unsigned(code_dist(rng)), hi = unsigned(code_dist(rng));
            grp[j * kIdxFp4CodeBytes + d / 2] = static_cast<std::uint8_t>(lo | (hi << 4));
            keyf[std::size_t(b) * kIdxDim + d]     = e2m1_value(lo) * scale[d / 16];
            keyf[std::size_t(b) * kIdxDim + d + 1] = e2m1_value(hi) * scale[(d + 1) / 16];
        }
    }
    DeviceBuffer d_keys(h_keys.size());
    CUDA_CHECK(cudaMemcpy(d_keys.p, h_keys.data(), d_keys.bytes, cudaMemcpyHostToDevice));
    const float kWeights[4] = {1.0f, 2.0f, -1.0f, 0.5f};
    for (const int T : {1, 6, 12, 40}) {
        std::vector<__nv_bfloat16> h_q(std::size_t(T) * 4 * kIdxDim, __float2bfloat16_rn(0.0f));
        std::vector<int32_t> h_pos(T);
        std::vector<float> w(std::size_t(T) * 4);
        for (int t = 0; t < T; ++t) {
            h_pos[t] = (kBlocks - 3 * (T - 1 - t)) * 4 - 1;
            for (int h = 0; h < 4; ++h) {
                w[std::size_t(t) * 4 + h] = kWeights[(t + h) % 4];
                h_q[(std::size_t(t) * 4 + h) * kIdxDim + kDims[h]] =
                    __float2bfloat16_rn(w[std::size_t(t) * 4 + h]);
            }
        }
        DeviceBuffer d_q(h_q.size() * 2), d_pos(h_pos.size() * 4);
        DeviceBuffer d_sel(std::size_t(T) * kTop * 4), d_cnt(std::size_t(T) * 4);
        DeviceBuffer d_ws(indexer_score_workspace_bytes(T, kBlocks));
        CUDA_CHECK(cudaMemcpy(d_q.p, h_q.data(), d_q.bytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_pos.p, h_pos.data(), d_pos.bytes, cudaMemcpyHostToDevice));
        indexer_score_topk(static_cast<const __nv_bfloat16*>(d_q.p),
                           static_cast<const __nv_bfloat16*>(d_keys.p),
                           static_cast<const int32_t*>(d_pos.p), T, kBlocks, d_ws.p, d_ws.bytes,
                           static_cast<int32_t*>(d_sel.p), static_cast<int32_t*>(d_cnt.p), nullptr,
                           IdxKeys::FP4);
        std::vector<int32_t> h_sel(std::size_t(T) * kTop), h_cnt(T);
        CUDA_CHECK(cudaMemcpy(h_sel.data(), d_sel.p, d_sel.bytes, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_cnt.data(), d_cnt.p, d_cnt.bytes, cudaMemcpyDeviceToHost));
        for (int t = 0; t < T; ++t) {
            const int nb = (h_pos[t] + 1) / 4;
            require(h_cnt[t] == kTop, "indexer fp4 keys: count");
            std::vector<float> score(nb);
            for (int b = 0; b < nb; ++b) {
                float sc = 0.0f;
                for (int h = 0; h < 4; ++h) {
                    sc += std::max(0.0f, w[std::size_t(t) * 4 + h] *
                                             keyf[std::size_t(b) * kIdxDim + kDims[h]]);
                }
                score[b] = sc;
            }
            std::vector<int> ids(nb);
            std::iota(ids.begin(), ids.end(), 0);
            std::nth_element(ids.begin(), ids.begin() + kTop, ids.end(), [&](int a, int b) {
                return score[a] != score[b] ? score[a] > score[b] : a < b;
            });
            ids.resize(kTop);
            std::sort(ids.begin(), ids.end());
            for (int i = 0; i < kTop; ++i) {
                if (h_sel[std::size_t(t) * kTop + i] != ids[i]) {
                    std::cerr << "indexer fp4 keys mismatch T=" << T << " t=" << t << " i=" << i
                              << " got=" << h_sel[std::size_t(t) * kTop + i] << " want=" << ids[i]
                              << "\n";
                    std::exit(1);
                }
            }
        }
    }

    // Prepare: the FP4 keys are the BF16 keys of the same input quantized as documented in qsa.h
    // (scale = E4M3(amax / 6), code = E2M1(x / scale), round to nearest; the sign of a zero code
    // is not compared). Unaligned single-CTA (T = 13) and multi-CTA (T = 300) calls.
    constexpr int kIdxLd = 640, kPrefix = 300;
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<__nv_bfloat16> h_idx(std::size_t(kPrefix + 64) * kIdxLd);
    for (auto& v : h_idx) v = __float2bfloat16_rn(nd(rng) * (rng() % 8 == 0 ? 0.01f : 1.0f));
    std::vector<float> h_norm(kIdxDim);
    for (auto& v : h_norm) v = 0.5f + float(rng() % 100) / 100.0f;
    DeviceBuffer d_idx(h_idx.size() * 2), d_qn(kIdxDim * 4), d_kn(kIdxDim * 4);
    CUDA_CHECK(cudaMemcpy(d_idx.p, h_idx.data(), d_idx.bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_qn.p, h_norm.data(), d_qn.bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_kn.p, h_norm.data(), d_kn.bytes, cudaMemcpyHostToDevice));
    constexpr int kCap = 512;  // tokens: 128 blocks, 8 groups
    DeviceBuffer d_st_bf(indexer_state_bytes(kCap, IdxKeys::BF16));
    DeviceBuffer d_st_fp4(indexer_state_bytes(kCap, IdxKeys::FP4));
    DeviceBuffer d_qi(std::size_t(kPrefix + 64) * 4 * kIdxDim * 2), d_p(std::size_t(kPrefix + 64) * 4);
    require(indexer_state_bytes(kCap, IdxKeys::FP4) ==
                std::size_t(16 * kIdxDim * 2) + std::size_t(kCap / 64) * kIdxFp4GroupBytes,
            "indexer fp4 keys: state bytes");
    for (DeviceBuffer* st : {&d_st_bf, &d_st_fp4}) {
        const IdxKeys keys = st == &d_st_bf ? IdxKeys::BF16 : IdxKeys::FP4;
        CUDA_CHECK(cudaMemset(st->p, 0, st->bytes));
        auto* ring = static_cast<__nv_bfloat16*>(st->p);
        auto* bk   = ring + 16 * kIdxDim;
        int pos = 0;
        for (const int T : {13, kPrefix, 7}) {
            std::vector<int32_t> h_p(T);
            std::iota(h_p.begin(), h_p.end(), pos);
            CUDA_CHECK(cudaMemcpy(d_p.p, h_p.data(), std::size_t(T) * 4, cudaMemcpyHostToDevice));
            indexer_prepare(static_cast<const __nv_bfloat16*>(d_idx.p) + std::size_t(pos) * kIdxLd,
                            static_cast<const int32_t*>(d_p.p), T, static_cast<const float*>(d_qn.p),
                            static_cast<const float*>(d_kn.p), ring, bk,
                            static_cast<__nv_bfloat16*>(d_qi.p), nullptr, nullptr, 0, nullptr, keys);
            pos += T;
        }
        CUDA_CHECK(cudaDeviceSynchronize());
    }
    const int blocks = (13 + kPrefix + 7) / 4;
    std::vector<__nv_bfloat16> kbf(std::size_t(blocks) * kIdxDim);
    std::vector<std::uint8_t> k4(indexer_state_bytes(kCap, IdxKeys::FP4) - 16 * kIdxDim * 2);
    CUDA_CHECK(cudaMemcpy(kbf.data(), static_cast<const char*>(d_st_bf.p) + 16 * kIdxDim * 2,
                          kbf.size() * 2, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(k4.data(), static_cast<const char*>(d_st_fp4.p) + 16 * kIdxDim * 2,
                          k4.size(), cudaMemcpyDeviceToHost));
    int nonzero_codes = 0;
    for (int b = 0; b < blocks; ++b) {
        const std::uint8_t* grp = k4.data() + std::size_t(b / kIdxFp4GroupBlocks) * kIdxFp4GroupBytes;
        const int j = b % kIdxFp4GroupBlocks;
        for (int g = 0; g < 8; ++g) {
            float amax = 0.0f;
            for (int d = 16 * g; d < 16 * g + 16; ++d)
                amax = std::max(amax, std::fabs(__bfloat162float(kbf[std::size_t(b) * kIdxDim + d])));
            const __nv_fp8_e4m3 sc(amax / 6.0f);
            const std::uint8_t got_sc = grp[kIdxFp4GroupBlocks * kIdxFp4CodeBytes + j * kIdxFp4ScaleBytes + g];
            if (got_sc != sc.__x) {
                std::cerr << "indexer fp4 prepare scale mismatch block " << b << " group " << g << " got "
                          << int(got_sc) << " want " << int(sc.__x) << "\n";
                std::exit(1);
            }
            const float sf = static_cast<float>(sc);
            for (int d = 16 * g; d < 16 * g + 16; ++d) {
                const float x  = __bfloat162float(kbf[std::size_t(b) * kIdxDim + d]);
                const unsigned want = sf > 0.0f ? e2m1_code(x / sf) : 0u;
                const unsigned got  = (grp[j * kIdxFp4CodeBytes + d / 2] >> (4 * (d & 1))) & 15u;
                nonzero_codes += (got & 7u) != 0;
                if (e2m1_value(got) != e2m1_value(want)) {
                    std::cerr << "indexer fp4 prepare code mismatch block " << b << " dim " << d << " got "
                              << got << " want " << want << "\n";
                    std::exit(1);
                }
            }
        }
    }
    require(nonzero_codes > blocks * kIdxDim / 2, "indexer fp4 prepare: codes mostly zero");
    std::cout << "  indexer_fp4_keys: decode (T=1, 6) and prefill (T=12, 40) score paths exact; "
                 "prepare quantization exact over "
              << blocks << " blocks\n";
}

void test_int8_a8w8_and_gr() {
    std::mt19937 rng(777);
    std::normal_distribution<float> dist(0.0f, 0.5f);

    // 1. Verify INT8 A8W8 (T=512, block-64 mma_s8) and INT8 A16 (T=4, SIMT) against exact FP32 on [2048, 2048] StoreBf16.
    constexpr int N = 2048, K = 2048, T = 512;
    std::vector<__nv_bfloat16> h_w(std::size_t(N) * K), h_x(std::size_t(T) * K);
    for (auto& v : h_w) v = __float2bfloat16_rn(dist(rng));
    for (auto& v : h_x) v = __float2bfloat16_rn(dist(rng));

    DeviceBuffer d_w(h_w.size() * 2), d_x(h_x.size() * 2);
    DeviceBuffer d_codes(std::size_t(N) * K), d_scales(std::size_t(N) * 2);
    DeviceBuffer d_out_a8(std::size_t(T) * N * 2), d_out_a16(std::size_t(T) * N * 2);
    CUDA_CHECK(cudaMemcpy(d_w.p, h_w.data(), d_w.bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_x.p, h_x.data(), d_x.bytes, cudaMemcpyHostToDevice));
    quantize_bf16_to_int8_row(static_cast<const __nv_bfloat16*>(d_w.p), N, K,
                              static_cast<uint8_t*>(d_codes.p),
                              static_cast<__nv_bfloat16*>(d_scales.p), nullptr);

    Fp8RowWeight w{static_cast<const uint8_t*>(d_codes.p),
                   static_cast<const __nv_bfloat16*>(d_scales.p), N, K, /*is_int8=*/true};
    const std::size_t ws_bytes = linear_fp8_workspace_bytes(N, K, T);
    DeviceBuffer d_ws(std::max<std::size_t>(ws_bytes, 256));
    linear_fp8(static_cast<const __nv_bfloat16*>(d_x.p), T, w,
               linear_store_bf16(static_cast<__nv_bfloat16*>(d_out_a8.p)),
               d_ws.p, d_ws.bytes, nullptr, Fp8LinearPath::A8);
    linear_fp8(static_cast<const __nv_bfloat16*>(d_x.p), T, w,
               linear_store_bf16(static_cast<__nv_bfloat16*>(d_out_a16.p)),
               d_ws.p, d_ws.bytes, nullptr, Fp8LinearPath::A16);

    std::vector<__nv_bfloat16> h_a8(std::size_t(T) * N), h_a16(std::size_t(T) * N);
    CUDA_CHECK(cudaMemcpy(h_a8.data(), d_out_a8.p, d_out_a8.bytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_a16.data(), d_out_a16.p, d_out_a16.bytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaDeviceSynchronize());

    double err_a8_vs_a16 = 0.0, ref_sq = 0.0;
    for (std::size_t i = 0; i < h_a8.size(); ++i) {
        const double a = __bfloat162float(h_a8[i]);
        const double b = __bfloat162float(h_a16[i]);
        err_a8_vs_a16 += (a - b) * (a - b);
        ref_sq += b * b;
    }
    const double rel_a8 = std::sqrt(err_a8_vs_a16 / ref_sq);
    // Spot-check first 8 tokens x 64 rows vs exact CPU FP32 reference
    double err_cpu = 0.0, ref_cpu = 0.0;
    for (int t = 0; t < 8; ++t) {
        for (int n = 0; n < 64; ++n) {
            double acc = 0.0;
            for (int k = 0; k < K; ++k) {
                acc += double(__bfloat162float(h_x[std::size_t(t) * K + k])) *
                       double(__bfloat162float(h_w[std::size_t(n) * K + k]));
            }
            const double got = __bfloat162float(h_a8[std::size_t(t) * N + n]);
            err_cpu += (got - acc) * (got - acc);
            ref_cpu += acc * acc;
        }
    }
    const double rel_cpu = std::sqrt(err_cpu / ref_cpu);
    std::cout << "  int8 A8W8 vs A16 rel_rmse=" << rel_a8 << " vs_fp32_cpu=" << rel_cpu << "\n";
    require(rel_a8 < 0.015 && rel_cpu < 0.02, "int8 A8W8 numerical check failed");

    // 2. Verify fused gr_norm_down(is_int8=true) against unfused gr_norm + linear_fp8(is_int8=true).
    constexpr int TG = 5;
    std::vector<float> h_X(TG * dims::kStreamHidden), h_norm(dims::kStreamHidden);
    std::vector<__nv_bfloat16> h_inj(4 * dims::kStreamHidden), h_down(dims::kGrLowRank * dims::kStreamHidden);
    for (auto& v : h_X) v = dist(rng);
    for (auto& v : h_norm) v = 1.0f + 0.1f * dist(rng);
    for (auto& v : h_inj) v = __float2bfloat16_rn(0.05f * dist(rng));
    for (auto& v : h_down) v = __float2bfloat16_rn(0.2f * dist(rng));

    DeviceBuffer d_X(h_X.size() * 4), d_norm(h_norm.size() * 4), d_inj(h_inj.size() * 2);
    DeviceBuffer d_down_bf16(h_down.size() * 2), d_down_codes(h_down.size()), d_down_scales(dims::kGrLowRank * 2);
    CUDA_CHECK(cudaMemcpy(d_X.p, h_X.data(), d_X.bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_norm.p, h_norm.data(), d_norm.bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_inj.p, h_inj.data(), d_inj.bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_down_bf16.p, h_down.data(), d_down_bf16.bytes, cudaMemcpyHostToDevice));
    quantize_bf16_to_int8_row(static_cast<const __nv_bfloat16*>(d_down_bf16.p), dims::kGrLowRank,
                              dims::kStreamHidden, static_cast<uint8_t*>(d_down_codes.p),
                              static_cast<__nv_bfloat16*>(d_down_scales.p), nullptr);
    DeviceBuffer d_Xn1(TG * dims::kStreamHidden * 2), d_Xn2(TG * dims::kStreamHidden * 2);
    DeviceBuffer d_inj1(TG * 4 * 4), d_inj2(TG * 4 * 4);
    DeviceBuffer d_r1(TG * dims::kGrLowRankPadded * 2), d_r2(TG * dims::kGrLowRankPadded * 2);
    d_r1.fill(0);
    d_r2.fill(0);

    gr_norm(static_cast<const float*>(d_X.p), TG, static_cast<const float*>(d_norm.p),
            static_cast<const __nv_bfloat16*>(d_inj.p), static_cast<__nv_bfloat16*>(d_Xn1.p),
            static_cast<float*>(d_inj1.p), nullptr);
    Fp8RowWeight wg{static_cast<const uint8_t*>(d_down_codes.p),
                    static_cast<const __nv_bfloat16*>(d_down_scales.p), dims::kGrLowRank,
                    dims::kStreamHidden, /*is_int8=*/true};
    const std::size_t ws_g = linear_fp8_workspace_bytes(dims::kGrLowRank, dims::kStreamHidden, TG);
    DeviceBuffer d_wsg(std::max<std::size_t>(ws_g, 256));
    linear_fp8(static_cast<const __nv_bfloat16*>(d_Xn1.p), TG, wg,
               linear_silu_quarter(static_cast<__nv_bfloat16*>(d_r1.p)), d_wsg.p, d_wsg.bytes, nullptr);
    gr_norm_down(static_cast<const float*>(d_X.p), TG, static_cast<const float*>(d_norm.p),
                 static_cast<const __nv_bfloat16*>(d_inj.p),
                 static_cast<const uint8_t*>(d_down_codes.p),
                 static_cast<const __nv_bfloat16*>(d_down_scales.p),
                 static_cast<__nv_bfloat16*>(d_Xn2.p), static_cast<float*>(d_inj2.p),
                 static_cast<__nv_bfloat16*>(d_r2.p), nullptr, /*is_int8=*/true);

    std::vector<__nv_bfloat16> h_r1(TG * dims::kGrLowRankPadded), h_r2(TG * dims::kGrLowRankPadded);
    CUDA_CHECK(cudaMemcpy(h_r1.data(), d_r1.p, d_r1.bytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_r2.data(), d_r2.p, d_r2.bytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaDeviceSynchronize());
    double ge = 0.0, gr = 0.0;
    for (std::size_t i = 0; i < h_r1.size(); ++i) {
        const double a = __bfloat162float(h_r1[i]);
        const double b = __bfloat162float(h_r2[i]);
        ge += (a - b) * (a - b);
        gr += a * a;
    }
    const double grel = std::sqrt(ge / gr);
    std::cout << "  gr_norm_down(int8) vs unfused rel_rmse=" << grel << "\n";
    require(grel < 1e-2, "gr_norm_down(int8) equivalence failed");
}


void test_int8_h64_all_paths() {
    std::mt19937 rng(999);
    std::normal_distribution<float> dist(0.0f, 0.5f);

    // Test H64 INT8 on [2048, 2048] across T=1 (GEMV), T=4 (SIMT), T=8 (SIMT-VPL16), T=16 (H64+ksplit), T=512 (pure INT32 mma_s8)
    constexpr int N = 2048, K = 2048, MaxT = 512;
    std::vector<__nv_bfloat16> h_w(std::size_t(N) * K), h_x(std::size_t(MaxT) * K);
    for (auto& v : h_w) v = __float2bfloat16_rn(dist(rng));
    for (auto& v : h_x) v = __float2bfloat16_rn(dist(rng));
    // Inject strong outliers to stress-test Hadamard rotation!
    for (int t = 0; t < MaxT; ++t) h_x[std::size_t(t) * K + 7] = __float2bfloat16_rn(18.0f);

    DeviceBuffer d_w(h_w.size() * 2), d_x(h_x.size() * 2);
    DeviceBuffer d_codes(std::size_t(N) * K), d_scales(std::size_t(N) * 2);
    DeviceBuffer d_out(std::size_t(MaxT) * N * 2);
    CUDA_CHECK(cudaMemcpy(d_w.p, h_w.data(), d_w.bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_x.p, h_x.data(), d_x.bytes, cudaMemcpyHostToDevice));
    quantize_bf16_to_int8_h64_row(static_cast<const __nv_bfloat16*>(d_w.p), N, K,
                                  static_cast<uint8_t*>(d_codes.p),
                                  static_cast<__nv_bfloat16*>(d_scales.p), nullptr);

    Fp8RowWeight w{static_cast<const uint8_t*>(d_codes.p),
                   static_cast<const __nv_bfloat16*>(d_scales.p), N, K, /*is_int8=*/true, /*is_h64=*/true};
    const std::size_t ws_bytes = linear_fp8_workspace_bytes(N, K, MaxT);
    DeviceBuffer d_ws(std::max<std::size_t>(ws_bytes, 256));

    // Exact CPU reference for first 16 tokens x 64 rows
    std::vector<double> ref(16 * 64, 0.0);
    for (int t = 0; t < 16; ++t) {
        for (int n = 0; n < 64; ++n) {
            double acc = 0.0;
            for (int k = 0; k < K; ++k) {
                acc += double(__bfloat162float(h_x[std::size_t(t) * K + k])) *
                       double(__bfloat162float(h_w[std::size_t(n) * K + k]));
            }
            ref[t * 64 + n] = acc;
        }
    }

    std::vector<__nv_bfloat16> h_t4;
    for (int T : {1, 4, 8, 16, 512}) {
        const auto path = (T == 512) ? Fp8LinearPath::A8 : Fp8LinearPath::Auto;
        linear_fp8(static_cast<const __nv_bfloat16*>(d_x.p), T, w,
                   linear_store_bf16(static_cast<__nv_bfloat16*>(d_out.p)),
                   d_ws.p, d_ws.bytes, nullptr, path);
        const int chk_t = std::min(T, 16);
        std::vector<__nv_bfloat16> h_got(std::size_t(chk_t) * N);
        CUDA_CHECK(cudaMemcpy(h_got.data(), d_out.p, h_got.size() * 2, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaDeviceSynchronize());
        if (T == 4) {
            h_t4 = h_got;
        } else if (T == 8) {
            float max_parity = 0.0f;
            for (std::size_t i = 0; i < h_t4.size(); ++i) {
                max_parity = std::max(max_parity, std::abs(__bfloat162float(h_got[i]) - __bfloat162float(h_t4[i])));
            }
            require(max_parity == 0.0f, "int8_h64 T=4 vs T=8 must be bit-exact");
        }
        double esq = 0.0, rsq = 0.0;
        for (int t = 0; t < chk_t; ++t) {
            for (int n = 0; n < 64; ++n) {
                const double g = __bfloat162float(h_got[std::size_t(t) * N + n]);
                const double r = ref[t * 64 + n];
                esq += (g - r) * (g - r);
                rsq += r * r;
            }
        }
        const double rel = std::sqrt(esq / rsq);
        std::cout << "  int8_h64 T=" << T << " vs_fp32_cpu rel_rmse=" << rel << "\n";
        require(rel < 0.020, "int8_h64 numerical check failed");
    }

    // Verify fused gr_norm_down(is_int8=true, is_h64=true) vs unfused gr_norm + linear_fp8(int8, h64)
    constexpr int TG = 6;
    std::vector<float> h_X(TG * dims::kStreamHidden), h_norm(dims::kStreamHidden);
    std::vector<__nv_bfloat16> h_inj(4 * dims::kStreamHidden), h_down(dims::kGrLowRank * dims::kStreamHidden);
    for (auto& v : h_X) v = dist(rng);
    for (auto& v : h_norm) v = 1.0f + 0.1f * dist(rng);
    for (auto& v : h_inj) v = __float2bfloat16_rn(0.05f * dist(rng));
    for (auto& v : h_down) v = __float2bfloat16_rn(0.2f * dist(rng));

    DeviceBuffer d_X(h_X.size() * 4), d_norm(h_norm.size() * 4), d_inj(h_inj.size() * 2);
    DeviceBuffer d_down_bf16(h_down.size() * 2), d_down_codes(h_down.size()), d_down_scales(dims::kGrLowRank * 2);
    CUDA_CHECK(cudaMemcpy(d_X.p, h_X.data(), d_X.bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_norm.p, h_norm.data(), d_norm.bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_inj.p, h_inj.data(), d_inj.bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_down_bf16.p, h_down.data(), d_down_bf16.bytes, cudaMemcpyHostToDevice));
    quantize_bf16_to_int8_h64_row(static_cast<const __nv_bfloat16*>(d_down_bf16.p), dims::kGrLowRank,
                                  dims::kStreamHidden, static_cast<uint8_t*>(d_down_codes.p),
                                  static_cast<__nv_bfloat16*>(d_down_scales.p), nullptr);
    DeviceBuffer d_Xn1(TG * dims::kStreamHidden * 2), d_Xn2(TG * dims::kStreamHidden * 2);
    DeviceBuffer d_inj1(TG * 4 * 4), d_inj2(TG * 4 * 4);
    DeviceBuffer d_r1(TG * dims::kGrLowRankPadded * 2), d_r2(TG * dims::kGrLowRankPadded * 2);
    d_r1.fill(0); d_r2.fill(0);

    gr_norm(static_cast<const float*>(d_X.p), TG, static_cast<const float*>(d_norm.p),
            static_cast<const __nv_bfloat16*>(d_inj.p), static_cast<__nv_bfloat16*>(d_Xn1.p),
            static_cast<float*>(d_inj1.p), nullptr);
    Fp8RowWeight wg{static_cast<const uint8_t*>(d_down_codes.p),
                    static_cast<const __nv_bfloat16*>(d_down_scales.p), dims::kGrLowRank,
                    dims::kStreamHidden, /*is_int8=*/true, /*is_h64=*/true};
    const std::size_t ws_g = linear_fp8_workspace_bytes(dims::kGrLowRank, dims::kStreamHidden, TG);
    DeviceBuffer d_wsg(std::max<std::size_t>(ws_g, 256));
    linear_fp8(static_cast<const __nv_bfloat16*>(d_Xn1.p), TG, wg,
               linear_silu_quarter(static_cast<__nv_bfloat16*>(d_r1.p)), d_wsg.p, d_wsg.bytes, nullptr);
    gr_norm_down(static_cast<const float*>(d_X.p), TG, static_cast<const float*>(d_norm.p),
                 static_cast<const __nv_bfloat16*>(d_inj.p),
                 static_cast<const uint8_t*>(d_down_codes.p),
                 static_cast<const __nv_bfloat16*>(d_down_scales.p),
                 static_cast<__nv_bfloat16*>(d_Xn2.p), static_cast<float*>(d_inj2.p),
                 static_cast<__nv_bfloat16*>(d_r2.p), nullptr, /*is_int8=*/true, /*is_h64=*/true);

    std::vector<__nv_bfloat16> h_r1(TG * dims::kGrLowRankPadded), h_r2(TG * dims::kGrLowRankPadded);
    CUDA_CHECK(cudaMemcpy(h_r1.data(), d_r1.p, d_r1.bytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_r2.data(), d_r2.p, d_r2.bytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaDeviceSynchronize());
    double ge = 0.0, gr = 0.0;
    for (std::size_t i = 0; i < h_r1.size(); ++i) {
        const double a = __bfloat162float(h_r1[i]);
        const double b = __bfloat162float(h_r2[i]);
        ge += (a - b) * (a - b);
        gr += a * a;
    }
    const double grel = std::sqrt(ge / gr);
    std::cout << "  gr_norm_down(int8,h64) vs unfused rel_rmse=" << grel << "\n";
    require(grel < 1e-2, "gr_norm_down(int8,h64) equivalence failed");
}

void test_ple_async_prefetch_wait() {
    constexpr int T              = 8;
    constexpr int kElems         = T * dims::kHidden;
    constexpr float kWeightScale = 0.00512695f;
    std::mt19937 rng(20261213);
    std::normal_distribution<float> dist(0.0f, 1.2f);

    std::vector<uint8_t> h_fp8(kElems);
    for (int i = 0; i < kElems; ++i) h_fp8[i] = __nv_fp8_e4m3(dist(rng)).__x;
    std::vector<uint8_t> h_int4(T * io::kNgramHeads * io::kNgramInt4RowBytes);
    for (int r = 0; r < T * io::kNgramHeads; ++r) {
        io::quantize_ple_row_fp8_to_int4(h_fp8.data() + r * io::kNgramRowBytes,
                                         h_int4.data() + r * io::kNgramInt4RowBytes);
    }

    // Mapped pinned host staging: [raw PLE rows] + [ready_flag]
    const std::size_t rows_bytes = (std::max(h_fp8.size(), h_int4.size()) + 255) & ~std::size_t(255);
    MappedHostBuffer stage(rows_bytes + 64);
    std::memset(stage.data(), 0, rows_bytes + 64);
    auto* rows_host  = static_cast<uint8_t*>(stage.data());
    auto* rows_dev   = static_cast<const uint8_t*>(stage.device_ptr());
    auto* flag_host  = reinterpret_cast<volatile uint32_t*>(rows_host + rows_bytes);
    auto* flag_dev   = reinterpret_cast<const uint32_t*>(rows_dev + rows_bytes);

    DeviceBuffer d_seq(16);
    DeviceBuffer d_out_fp8(kElems * sizeof(__nv_bfloat16));
    DeviceBuffer d_out_int4(kElems * sizeof(__nv_bfloat16));
    DeviceBuffer d_ref_fp8(kElems * sizeof(__nv_bfloat16));
    DeviceBuffer d_ref_int4(kElems * sizeof(__nv_bfloat16));

    cudaStream_t s = nullptr;
    CUDA_CHECK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));

    // 1. FP8 async prefetch: launch BEFORE writing host rows, then write + release-signal.
    uint32_t seq = 1;
    CUDA_CHECK(cudaMemcpyAsync(d_seq.p, &seq, sizeof(seq), cudaMemcpyHostToDevice, s));
    ple_dequant(rows_dev, T, kWeightScale, static_cast<__nv_bfloat16*>(d_out_fp8.p), s, flag_dev,
                static_cast<const uint32_t*>(d_seq.p));
    (void)cudaStreamQuery(s);
    std::this_thread::sleep_for(std::chrono::milliseconds(2));
    std::memcpy(rows_host, h_fp8.data(), h_fp8.size());
    std::atomic_thread_fence(std::memory_order_release);
    *flag_host = seq;
    CUDA_CHECK(cudaStreamSynchronize(s));

    // Reference without wait flag.
    ple_dequant(rows_dev, T, kWeightScale, static_cast<__nv_bfloat16*>(d_ref_fp8.p), s);
    CUDA_CHECK(cudaStreamSynchronize(s));

    std::vector<uint16_t> got_fp8(kElems), ref_fp8(kElems);
    CUDA_CHECK(cudaMemcpy(got_fp8.data(), d_out_fp8.p, d_out_fp8.bytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(ref_fp8.data(), d_ref_fp8.p, d_ref_fp8.bytes, cudaMemcpyDeviceToHost));
    for (int i = 0; i < kElems; ++i) {
        require(got_fp8[i] == ref_fp8[i], "ple_dequant async wait mismatch");
    }

    // 2. INT4 async prefetch: reset rows to 0, launch BEFORE writing INT4 rows, then signal seq=2.
    std::memset(rows_host, 0, h_int4.size());
    seq = 2;
    CUDA_CHECK(cudaMemcpyAsync(d_seq.p, &seq, sizeof(seq), cudaMemcpyHostToDevice, s));
    ple_dequant_int4(rows_dev, T, kWeightScale, static_cast<__nv_bfloat16*>(d_out_int4.p), s,
                     flag_dev, static_cast<const uint32_t*>(d_seq.p));
    (void)cudaStreamQuery(s);
    std::this_thread::sleep_for(std::chrono::milliseconds(2));
    std::memcpy(rows_host, h_int4.data(), h_int4.size());
    std::atomic_thread_fence(std::memory_order_release);
    *flag_host = seq;
    CUDA_CHECK(cudaStreamSynchronize(s));

    ple_dequant_int4(rows_dev, T, kWeightScale, static_cast<__nv_bfloat16*>(d_ref_int4.p), s);
    CUDA_CHECK(cudaStreamSynchronize(s));

    std::vector<uint16_t> got_i4(kElems), ref_i4(kElems);
    CUDA_CHECK(cudaMemcpy(got_i4.data(), d_out_int4.p, d_out_int4.bytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(ref_i4.data(), d_ref_int4.p, d_ref_int4.bytes, cudaMemcpyDeviceToHost));
    for (int i = 0; i < kElems; ++i) {
        require(got_i4[i] == ref_i4[i], "ple_dequant_int4 async wait mismatch");
    }

    CUDA_CHECK(cudaStreamDestroy(s));
    std::cout << "  ple_async_prefetch_wait (FP8 + INT4, T=8): BIT-EXACT\n";
}

void test_speculative_accept_fly_relaxed() {
    constexpr int kDomain = 512;
    constexpr int kDrafts = 2;
    constexpr int kCols   = kDrafts + 1;
    // Column 0: low-entropy peaked distribution (tok 10 = 10.0, tok 11 = 9.7, rest = 0.0)
    //   H ~= 0.68 nats < 1.2 -> MUST stay strictly exact even when tau=1.0!
    // Column 1: high-entropy flat top-10 distribution (toks 20..29 around 5.0..4.7, rest = -5.0)
    //   H ~= 2.28 nats >= 1.2 -> tau=0.6 accepts close runner-up tok 21 in greedy mode!
    // Column 2: bonus column (tok 30 = 10.0).
    std::vector<float> h_logits(std::size_t(kCols) * dims::kVocab, -20.0f);
    for (int v = 0; v < kDomain; ++v) h_logits[std::size_t(v)] = 0.0f;
    h_logits[10] = 10.0f;
    h_logits[11] = 9.7f;  // gap 0.3 <= tau=0.6, but low entropy!

    float* col1 = h_logits.data() + dims::kVocab;
    for (int v = 0; v < kDomain; ++v) col1[v] = -5.0f;
    for (int j = 0; j < 10; ++j) col1[20 + j] = 5.0f - 0.04f * float(j);
    // col1[20] = 5.0, col1[21] = 4.96 (gap 0.04 <= 0.6), H ~= 2.29 nats.

    float* col2 = h_logits.data() + 2 * dims::kVocab;
    col2[30]    = 10.0f;

    DeviceBuffer d_logits(h_logits.size() * sizeof(float));
    CUDA_CHECK(cudaMemcpy(d_logits.p, h_logits.data(), d_logits.bytes, cudaMemcpyHostToDevice));
    DeviceBuffer d_target(sizeof(int32_t) * kCols);
    DeviceBuffer d_drafts(sizeof(int32_t) * kDrafts);
    DeviceBuffer d_extent(sizeof(int32_t));
    DeviceBuffer d_length(sizeof(int32_t));
    DeviceBuffer d_anchor(sizeof(int32_t));
    DeviceBuffer d_lic(sizeof(int32_t) * kCols);
    DeviceBuffer d_lic_n(sizeof(int32_t));
    DeviceBuffer d_acc(sizeof(int32_t));
    DeviceBuffer d_cfg(sizeof(SamplingConfig));
    const std::size_t ws_bytes = speculative_accept_workspace_bytes(kDomain, kDrafts);
    DeviceBuffer d_ws(ws_bytes);

    auto run_case = [&](int32_t d0, int32_t d1, float temp, float tau, float ent) {
        int32_t drafts[2] = {d0, d1};
        int32_t target[3] = {10, 20, 30};
        int32_t ext = 2, len = 100, anc = 0;
        CUDA_CHECK(cudaMemcpy(d_target.p, target, sizeof(target), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_drafts.p, drafts, sizeof(drafts), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_extent.p, &ext, sizeof(ext), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_length.p, &len, sizeof(len), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_anchor.p, &anc, sizeof(anc), cudaMemcpyHostToDevice));
        SamplingConfig cfg{};
        cfg.temperature          = temp;
        cfg.top_k                = 20;
        cfg.top_p                = 1.0f;
        cfg.seed                 = 42ULL;
        cfg.spec_relaxed_tau     = tau;
        cfg.spec_relaxed_entropy = ent;
        CUDA_CHECK(cudaMemcpy(d_cfg.p, &cfg, sizeof(cfg), cudaMemcpyHostToDevice));
        speculative_accept(static_cast<const int32_t*>(d_target.p),
                           static_cast<const float*>(d_logits.p),
                           static_cast<const int32_t*>(d_drafts.p),
                           static_cast<const int32_t*>(d_extent.p), kDrafts, kDomain,
                           static_cast<const SamplingConfig*>(d_cfg.p),
                           static_cast<int32_t*>(d_length.p), static_cast<int32_t*>(d_anchor.p),
                           static_cast<int32_t*>(d_lic.p), static_cast<int32_t*>(d_lic_n.p),
                           static_cast<int32_t*>(d_acc.p), d_ws.p, d_ws.bytes, nullptr);
        CUDA_CHECK(cudaDeviceSynchronize());
        int32_t acc = -1;
        int32_t lic[3] = {};
        CUDA_CHECK(cudaMemcpy(&acc, d_acc.p, sizeof(acc), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(lic, d_lic.p, sizeof(lic), cudaMemcpyDeviceToHost));
        return std::pair<int32_t, int32_t>{acc, lic[acc]};
    };

    // 1. Greedy lossless (tau=0): draft=[10, 21] rejects col 1 -> acc=1, terminal=20.
    auto r1 = run_case(10, 21, 0.0f, 0.0f, 1.2f);
    require(r1.first == 1 && r1.second == 20, "FLy lossless greedy should reject col 1");

    // 2. Greedy relaxed (tau=0.6, H>=1.2): draft=[10, 21] accepts col 1 (high H, gap=0.04) -> acc=2, bonus=30.
    auto r2 = run_case(10, 21, 0.0f, 0.6f, 1.2f);
    require(r2.first == 2 && r2.second == 30, "FLy relaxed greedy should accept high-H close draft");

    // 3. Entropy gate protects low-entropy col 0: draft=[11, 20] has gap=0.3 <= 0.6,
    //    but H(col 0) ~= 0.68 < 1.2 -> MUST reject col 0 -> acc=0, terminal=10!
    auto r3 = run_case(11, 20, 0.0f, 0.6f, 1.2f);
    require(r3.first == 0 && r3.second == 10, "FLy entropy gate must keep low-H col 0 strictly exact");

    // 4. Out-of-support draft on high-H col 1 (tok 99) MUST still be rejected even with large tau!
    auto r4 = run_case(10, 99, 0.0f, 2.0f, 1.2f);
    require(r4.first == 1 && r4.second == 20, "FLy must never accept out-of-support token");

    // 5. Sampled mode (temp=1.0): tau=0 vs tau=2.0 on high-H col 1 (tok 21 has p ~= 0.105):
    //    with tau=2.0 (boost e^2 ~= 7.39), p*boost ~= 0.78 > u -> higher acceptance, while low-H col 0
    //    stays identical to tau=0 when drafts=[11, 20].
    auto s_exact = run_case(11, 20, 1.0f, 0.0f, 1.2f);
    auto s_relax = run_case(11, 20, 1.0f, 2.0f, 1.2f);
    require(s_exact == s_relax, "FLy sampled mode must stay bit-exact on low-H col 0");

    std::cout << "  speculative_accept FLy entropy-gated relaxation ok\n";
}

}  // namespace

void test_fp8_batched_schedules() {
    // The batched-step launchers (linear_fp8 batched=true: other tiles, K-split or K order) against
    // the ordinary A16 dispatch on every target shape that has them, at 9..64 rows. Same FP32
    // products, different accumulation order: only rounding-level differences, and no writes past T.
    std::mt19937 rng(4242);
    std::uniform_int_distribution<int> byte(0, 255);
    std::normal_distribution<float> dist(0.0f, 0.5f);
    constexpr int kMaxT = 64, kMaxK = 10240;
    struct Case {
        const char* name;
        int n, k;
        LinearEpilogue kind;
    };
    const Case cases[] = {{"qkvz", 12288, 2048, LinearEpilogue::StoreBf16},
                          {"qkv", 9216, 2048, LinearEpilogue::StoreBf16},
                          {"gdn_out", 2048, 4096, LinearEpilogue::GrWrite},
                          {"shared_gate_up", 1024, 2048, LinearEpilogue::SwiGlu},
                          {"shared_down", 2048, 512, LinearEpilogue::SharedScale},
                          {"gr_up", 8192, 256, LinearEpilogue::GrMix},
                          {"dflash_kv_proj", 512, 2048, LinearEpilogue::StoreBf16},
                          {"dflash_fc", 2048, 10240, LinearEpilogue::StoreBf16}};
    std::vector<__nv_bfloat16> h_x(std::size_t(kMaxT) * kMaxK);
    for (auto& v : h_x) v = __float2bfloat16_rn(dist(rng));
    std::vector<float> h_inj(kMaxT * 4), h_gate(kMaxT * 260);
    for (auto& v : h_inj) v = dist(rng);
    for (auto& v : h_gate) v = dist(rng);
    const std::size_t out_bytes = std::size_t(kMaxT) * 4 * 12288 * sizeof(float);
    std::vector<std::uint8_t> h_init(out_bytes);
    {
        std::vector<float> f(out_bytes / sizeof(float));
        for (auto& v : f) v = dist(rng);
        std::memcpy(h_init.data(), f.data(), out_bytes);
    }
    DeviceBuffer d_x(h_x.size() * 2), d_inj(h_inj.size() * 4), d_gate(h_gate.size() * 4);
    DeviceBuffer d_init(out_bytes), d_a(out_bytes), d_b(out_bytes);
    CUDA_CHECK(cudaMemcpy(d_x.p, h_x.data(), d_x.bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_inj.p, h_inj.data(), d_inj.bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_gate.p, h_gate.data(), d_gate.bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_init.p, h_init.data(), out_bytes, cudaMemcpyHostToDevice));
    const auto* x = static_cast<const __nv_bfloat16*>(d_x.p);
    double worst = 0.0;
    for (const Case& c : cases) {
        std::vector<std::uint8_t> h_codes(std::size_t(c.n) * c.k);
        for (auto& v : h_codes) v = std::uint8_t(byte(rng) & 0xb7);  // finite E4M3, |v| <= 1.75 * 2^-1
        std::vector<__nv_bfloat16> h_scales(c.n);
        for (auto& v : h_scales) v = __float2bfloat16_rn(0.02f + 0.01f * std::abs(dist(rng)));
        DeviceBuffer d_codes(h_codes.size()), d_scales(h_scales.size() * 2);
        CUDA_CHECK(cudaMemcpy(d_codes.p, h_codes.data(), d_codes.bytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_scales.p, h_scales.data(), d_scales.bytes, cudaMemcpyHostToDevice));
        const Fp8RowWeight w{static_cast<const std::uint8_t*>(d_codes.p),
                             static_cast<const __nv_bfloat16*>(d_scales.p), c.n, c.k, false, false};
        const auto ep = [&](void* out) {
            switch (c.kind) {
            case LinearEpilogue::GrWrite:
                return linear_gr_write(static_cast<float*>(out), static_cast<const float*>(d_inj.p));
            case LinearEpilogue::SwiGlu: return linear_swiglu(static_cast<__nv_bfloat16*>(out));
            case LinearEpilogue::SharedScale:
                return linear_shared_scale(static_cast<float*>(out),
                                           static_cast<const float*>(d_gate.p), 260);
            case LinearEpilogue::GrMix: return linear_gr_mix(static_cast<__nv_bfloat16*>(out), x);
            default: return linear_store_bf16(static_cast<__nv_bfloat16*>(out));
            }
        };
        const bool f32 = c.kind == LinearEpilogue::GrWrite || c.kind == LinearEpilogue::SharedScale;
        const std::size_t per_token = c.kind == LinearEpilogue::GrWrite  ? std::size_t(4) * c.n
                                      : c.kind == LinearEpilogue::SwiGlu ? std::size_t(c.n) / 2
                                      : c.kind == LinearEpilogue::GrMix  ? std::size_t(c.n) / 4
                                                                         : std::size_t(c.n);
        const std::size_t ws_bytes = linear_fp8_workspace_bytes(c.n, c.k, kMaxT);
        DeviceBuffer d_ws(std::max<std::size_t>(ws_bytes, 256));
        std::vector<std::uint8_t> h_a(out_bytes), h_b(out_bytes);
        for (int T : {9, 12, 16, 17, 24, 25, 32, 33, 48, 64}) {
            CUDA_CHECK(cudaMemcpy(d_a.p, d_init.p, out_bytes, cudaMemcpyDeviceToDevice));
            CUDA_CHECK(cudaMemcpy(d_b.p, d_init.p, out_bytes, cudaMemcpyDeviceToDevice));
            linear_fp8(x, T, w, ep(d_a.p), d_ws.p, d_ws.bytes, nullptr, Fp8LinearPath::A16, false);
            linear_fp8(x, T, w, ep(d_b.p), d_ws.p, d_ws.bytes, nullptr, Fp8LinearPath::A16, true);
            CUDA_CHECK(cudaMemcpy(h_a.data(), d_a.p, out_bytes, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(h_b.data(), d_b.p, out_bytes, cudaMemcpyDeviceToHost));
            const std::size_t elems = std::size_t(T) * per_token;
            const std::size_t used  = elems * (f32 ? 4 : 2);
            double esq = 0.0, rsq = 0.0;
            for (std::size_t i = 0; i < elems; ++i) {
                double a, b;
                if (f32) {
                    a = reinterpret_cast<const float*>(h_a.data())[i];
                    b = reinterpret_cast<const float*>(h_b.data())[i];
                } else {
                    a = __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(h_a.data())[i]);
                    b = __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(h_b.data())[i]);
                }
                esq += (a - b) * (a - b);
                rsq += a * a;
            }
            const double rel = std::sqrt(esq / std::max(rsq, 1e-30));
            worst = std::max(worst, rel);
            if (!(rel < 4e-3)) {
                std::cerr << "fp8 batched " << c.name << " T=" << T << " rel_rmse=" << rel << "\n";
                std::exit(1);
            }
            require(std::memcmp(h_b.data() + used, h_init.data() + used, out_bytes - used) == 0,
                    "fp8 batched launcher wrote past T");
        }
    }
    std::cout << "  linear_fp8 batched launchers vs A16 at 9..64 rows (8 shapes): worst rel_rmse="
              << worst << "\n";
}

void test_bf16_batched_mma() {
    // linear_bf16 batched=true at 9..64 rows (tensor-core K-split over clusters) against an FP64
    // host reference on the router / gdn.ab / idx_qk shapes: FP32 products of BF16 operands, so
    // only accumulation-order rounding (and the BF16 store); deterministic; no writes past n x T.
    if (!linear_bf16_batched_mma(2048, LinearEpilogue::StoreF32)) {
        std::cout << "  linear_bf16 batched: no thread-block clusters, skipped\n";
        return;
    }
    std::mt19937 rng(777);
    std::normal_distribution<float> dist(0.0f, 0.5f);
    constexpr int kMaxT = 64, kK = 2048;
    struct Case {
        const char* name;
        int n;
        LinearEpilogue kind;
    };
    const Case cases[] = {{"router", 260, LinearEpilogue::StoreF32},
                          {"gdn_ab", 64, LinearEpilogue::StoreF32},
                          {"idx_qk", 640, LinearEpilogue::StoreBf16}};
    std::vector<__nv_bfloat16> h_x(std::size_t(kMaxT) * kK);
    for (auto& v : h_x) v = __float2bfloat16_rn(dist(rng));
    DeviceBuffer d_x(h_x.size() * 2);
    CUDA_CHECK(cudaMemcpy(d_x.p, h_x.data(), d_x.bytes, cudaMemcpyHostToDevice));
    const std::size_t out_bytes = std::size_t(kMaxT) * 640 * sizeof(float) + 4096;
    std::vector<std::uint8_t> h_init(out_bytes);
    for (std::size_t i = 0; i < out_bytes; ++i) h_init[i] = std::uint8_t(i * 37 + 11);
    DeviceBuffer d_out(out_bytes), d_out2(out_bytes);
    double worst_f32 = 0.0, worst_bf16 = 0.0;
    for (const Case& c : cases) {
        std::vector<__nv_bfloat16> h_w(std::size_t(c.n) * kK);
        for (auto& v : h_w) v = __float2bfloat16_rn(0.05f * dist(rng));
        DeviceBuffer d_w(h_w.size() * 2);
        CUDA_CHECK(cudaMemcpy(d_w.p, h_w.data(), d_w.bytes, cudaMemcpyHostToDevice));
        const Bf16Weight w{static_cast<const __nv_bfloat16*>(d_w.p), c.n, kK};
        const bool f32 = c.kind == LinearEpilogue::StoreF32;
        const auto ep  = [&](void* out) {
            return f32 ? linear_store_f32(static_cast<float*>(out))
                       : linear_store_bf16(static_cast<__nv_bfloat16*>(out));
        };
        std::vector<std::uint8_t> h_a(out_bytes), h_b(out_bytes);
        for (int T : {9, 12, 16, 17, 24, 31, 32, 33, 48, 64}) {
            CUDA_CHECK(cudaMemcpy(d_out.p, h_init.data(), out_bytes, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_out2.p, h_init.data(), out_bytes, cudaMemcpyHostToDevice));
            const auto* x = static_cast<const __nv_bfloat16*>(d_x.p);
            linear_bf16(x, T, w, ep(d_out.p), nullptr, nullptr, 0, nullptr, true);
            linear_bf16(x, T, w, ep(d_out2.p), nullptr, nullptr, 0, nullptr, true);
            CUDA_CHECK(cudaMemcpy(h_a.data(), d_out.p, out_bytes, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(h_b.data(), d_out2.p, out_bytes, cudaMemcpyDeviceToHost));
            require(h_a == h_b, "bf16 batched: not deterministic");
            const std::size_t elems = std::size_t(T) * c.n;
            const std::size_t used  = elems * (f32 ? 4 : 2);
            require(std::memcmp(h_a.data() + used, h_init.data() + used, out_bytes - used) == 0,
                    "bf16 batched wrote past n x T");
            double esq = 0.0, rsq = 0.0;
            for (int t = 0; t < T; ++t) {
                for (int r = 0; r < c.n; ++r) {
                    double ref = 0.0;
                    for (int k = 0; k < kK; ++k) {
                        ref += double(__bfloat162float(h_w[std::size_t(r) * kK + k])) *
                               double(__bfloat162float(h_x[std::size_t(t) * kK + k]));
                    }
                    const std::size_t i = std::size_t(t) * c.n + r;
                    const double got =
                        f32 ? reinterpret_cast<const float*>(h_a.data())[i]
                            : __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(h_a.data())[i]);
                    esq += (got - ref) * (got - ref);
                    rsq += ref * ref;
                }
            }
            const double rel = std::sqrt(esq / std::max(rsq, 1e-30));
            double& worst    = f32 ? worst_f32 : worst_bf16;
            worst            = std::max(worst, rel);
            if (!(rel < (f32 ? 1e-5 : 4e-3))) {
                std::cerr << "bf16 batched " << c.name << " T=" << T << " rel_rmse=" << rel << "\n";
                std::exit(1);
            }
        }
    }
    std::cout << "  linear_bf16 batched K-split vs FP64 at 9..64 rows (3 shapes): worst rel_rmse f32="
              << worst_f32 << " bf16=" << worst_bf16 << "\n";
}

int main() {
    std::cout << "[test_ple_and_kernels]\n";
    test_ngram_hashing();
    test_ple_dequant();
    test_ple_int4_dequant();
    test_ple_gather_dequant_device();
    test_warp_bitonic_sampling();
    test_gr_norm_down_equivalence();
    test_gr_down_ksplit_equivalence();
    test_gr_norm_split_exact();
    test_fp8_batched_schedules();
    test_bf16_batched_mma();
    test_gdn_deferred_fold_exactness();
    test_indexer_select_exact();
    test_indexer_fp8_keys();
    test_indexer_fp4_keys();
    test_int8_a8w8_and_gr();
    test_int8_h64_all_paths();
    test_ple_async_prefetch_wait();
    test_speculative_accept_fly_relaxed();
    std::cout << "PASS\n";
    return 0;
}
