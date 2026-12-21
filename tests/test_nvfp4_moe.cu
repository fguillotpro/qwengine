// GPU kernel tests for NVFP4 MoE (decode/verify + prefill + separate gate/up factors) and
// startup FP8-row / NVFP4 expert quantization against FP64 CPU reference oracles.
#include "core/arena.h"
#include "core/device.h"
#include "core/model_dims.h"
#include "kernels/common/nvfp4_codec.cuh"
#include "kernels/linear/linear.h"
#include "kernels/moe/moe.h"

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <numeric>
#include <random>
#include <stdexcept>
#include <vector>

namespace {

using namespace qwengine;
using namespace qwengine::kernels;

constexpr int kH    = dims::kHidden;       // 2048
constexpr int kI    = dims::kExpertInter;  // 512
constexpr int kE    = dims::kExperts;      // 256
constexpr int kTopK = dims::kTopK;         // 8
constexpr int kRld  = dims::kRouterRows;   // 257

double e2m1_decode(uint8_t nibble) {
    static constexpr double kLut[16] = {
        0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
        -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
    };
    return kLut[nibble & 0xF];
}

double e4m3_decode(uint8_t byte) {
    __nv_fp8_e4m3 v;
    v.__x = byte;
    return double(float(v));
}

double bf16_to_f64(__nv_bfloat16 x) { return double(__bfloat162float(x)); }

double silu(double x) { return x / (1.0 + std::exp(-x)); }

void require(bool cond, const char* msg) {
    if (!cond) {
        std::cerr << "FAIL: " << msg << "\n";
        std::exit(1);
    }
}

void test_nvfp4_moe_decode_and_prefill() {
    std::mt19937 rng(42);
    std::uniform_int_distribution<int> nib_dist(0, 15);
    // Keep E4M3 scales well-behaved positive finite values (exponent 4..9, mantissa 0..7).
    std::uniform_int_distribution<int> exp_dist(4, 9);
    std::uniform_int_distribution<int> man_dist(0, 7);
    std::uniform_real_distribution<float> fdist(-1.0f, 1.0f);

    // Populate a subset of experts densely (all 256 allocated, router picks among 0..31 so CPU
    // oracle only needs to inspect active experts, keeping the test sub-second).
    const std::size_t w13_bytes       = std::size_t(kE) * (2 * kI) * (kH / 2);
    const std::size_t w13_scale_bytes = std::size_t(kE) * (2 * kI) * (kH / 16);
    const std::size_t w2_bytes        = std::size_t(kE) * kH * (kI / 2);
    const std::size_t w2_scale_bytes  = std::size_t(kE) * kH * (kI / 16);

    std::vector<uint8_t> h_w13(w13_bytes, 0);
    std::vector<uint8_t> h_w13_s(w13_scale_bytes, 0);
    std::vector<float> h_gfac(kE, 1.0f), h_ufac(kE, 1.0f), h_dfac(kE, 1.0f);
    std::vector<uint8_t> h_w2(w2_bytes, 0);
    std::vector<uint8_t> h_w2_s(w2_scale_bytes, 0);

    constexpr int kActiveExperts = 24;
    for (int e = 0; e < kActiveExperts; ++e) {
        // Deliberately distinct gate vs up weight_scale_2 to verify row-parity factor selection!
        h_gfac[e] = 0.015f + 0.002f * float(e % 7);
        h_ufac[e] = 0.031f + 0.003f * float((e + 3) % 5);
        h_dfac[e] = 0.020f + 0.001f * float(e % 9);

        uint8_t* w13_e = h_w13.data() + std::size_t(e) * (2 * kI) * (kH / 2);
        uint8_t* s13_e = h_w13_s.data() + std::size_t(e) * (2 * kI) * (kH / 16);
        for (std::size_t i = 0; i < std::size_t(2 * kI) * (kH / 2); ++i) {
            w13_e[i] = uint8_t((nib_dist(rng) & 0xF) | ((nib_dist(rng) & 0xF) << 4));
        }
        for (std::size_t i = 0; i < std::size_t(2 * kI) * (kH / 16); ++i) {
            s13_e[i] = uint8_t((exp_dist(rng) << 3) | man_dist(rng));
        }
        uint8_t* w2_e = h_w2.data() + std::size_t(e) * kH * (kI / 2);
        uint8_t* s2_e = h_w2_s.data() + std::size_t(e) * kH * (kI / 16);
        for (std::size_t i = 0; i < std::size_t(kH) * (kI / 2); ++i) {
            w2_e[i] = uint8_t((nib_dist(rng) & 0xF) | ((nib_dist(rng) & 0xF) << 4));
        }
        for (std::size_t i = 0; i < std::size_t(kH) * (kI / 16); ++i) {
            s2_e[i] = uint8_t((exp_dist(rng) << 3) | man_dist(rng));
        }
    }

    DeviceBuffer d_w13(w13_bytes), d_w13_s(w13_scale_bytes);
    DeviceBuffer d_gfac(kE * sizeof(float)), d_ufac(kE * sizeof(float)), d_dfac(kE * sizeof(float));
    DeviceBuffer d_w2(w2_bytes), d_w2_s(w2_scale_bytes);
    CUDA_CHECK(cudaMemcpy(d_w13.p, h_w13.data(), w13_bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_w13_s.p, h_w13_s.data(), w13_scale_bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_gfac.p, h_gfac.data(), kE * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_ufac.p, h_ufac.data(), kE * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_w2.p, h_w2.data(), w2_bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_w2_s.p, h_w2_s.data(), w2_scale_bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_dfac.p, h_dfac.data(), kE * sizeof(float), cudaMemcpyHostToDevice));

    Nvfp4Experts exp{};
    exp.w13             = static_cast<const uint8_t*>(d_w13.p);
    exp.w13_scale       = static_cast<const uint8_t*>(d_w13_s.p);
    exp.w13_gate_factor = static_cast<const float*>(d_gfac.p);
    exp.w13_up_factor   = static_cast<const float*>(d_ufac.p);
    exp.w2              = static_cast<const uint8_t*>(d_w2.p);
    exp.w2_scale        = static_cast<const uint8_t*>(d_w2_s.p);
    exp.w2_factor       = static_cast<const float*>(d_dfac.p);

    constexpr int kMaxT = 280;
    DeviceBuffer d_x(kMaxT * kH * sizeof(__nv_bfloat16));
    DeviceBuffer d_router(kMaxT * kRld * sizeof(float));
    DeviceBuffer d_yshared(kMaxT * kH * sizeof(float));
    DeviceBuffer d_inj(kMaxT * 4 * sizeof(float));
    DeviceBuffer d_X_dec(kMaxT * 4 * kH * sizeof(float));
    DeviceBuffer d_X_pre(kMaxT * 4 * kH * sizeof(float));
    DeviceBuffer d_dec_ws(moe_decode_workspace_bytes());
    DeviceBuffer d_pre_ws(moe_prefill_workspace_bytes(kMaxT));
    MoeDecodeWorkspace dec_ws  = make_moe_decode_workspace(d_dec_ws.p);
    MoePrefillWorkspace pre_ws = make_moe_prefill_workspace(d_pre_ws.p, kMaxT);

    auto run_case = [&](int T, bool check_decode) {
        std::vector<__nv_bfloat16> h_x(std::size_t(T) * kH);
        std::vector<float> h_router(std::size_t(T) * kRld, -50.0f);
        std::vector<float> h_yshared(std::size_t(T) * kH);
        std::vector<float> h_inj(std::size_t(T) * 4);
        std::vector<float> h_X0(std::size_t(T) * 4 * kH);

        for (auto& v : h_x) v = __float2bfloat16(fdist(rng) * 0.5f);
        for (int t = 0; t < T; ++t) {
            for (int e = 0; e < kActiveExperts; ++e) {
                h_router[std::size_t(t) * kRld + e] = fdist(rng) * 2.0f;
            }
            h_router[std::size_t(t) * kRld + kE] = 0.25f;
        }
        for (auto& v : h_yshared) v = fdist(rng) * 0.1f;
        for (auto& v : h_inj) v = 0.5f + 0.5f * fdist(rng);
        for (auto& v : h_X0) v = fdist(rng) * 0.2f;

        CUDA_CHECK(cudaMemcpy(d_x.p, h_x.data(), h_x.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_router.p, h_router.data(), h_router.size() * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_yshared.p, h_yshared.data(), h_yshared.size() * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_inj.p, h_inj.data(), h_inj.size() * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_X_pre.p, h_X0.data(), h_X0.size() * sizeof(float), cudaMemcpyHostToDevice));

        moe_prefill(static_cast<const __nv_bfloat16*>(d_x.p), static_cast<const float*>(d_router.p),
                    kRld, T, exp, static_cast<const float*>(d_yshared.p),
                    static_cast<const float*>(d_inj.p), static_cast<float*>(d_X_pre.p), pre_ws, nullptr);

        std::vector<float> h_X_pre(h_X0.size());
        CUDA_CHECK(cudaMemcpy(h_X_pre.data(), d_X_pre.p, h_X_pre.size() * sizeof(float), cudaMemcpyDeviceToHost));

        std::vector<float> h_X_dec;
        if (check_decode) {
            CUDA_CHECK(cudaMemcpy(d_X_dec.p, h_X0.data(), h_X0.size() * sizeof(float), cudaMemcpyHostToDevice));
            moe_route_decode(static_cast<const float*>(d_router.p), kRld, T, dec_ws.idx, dec_ws.wts, nullptr);
            moe_up_decode(static_cast<const __nv_bfloat16*>(d_x.p), T, dec_ws.idx, exp, dec_ws.act, false, nullptr);
            moe_down_combine_decode(dec_ws.act, T, dec_ws.idx, dec_ws.wts, exp,
                                    static_cast<const float*>(d_yshared.p),
                                    static_cast<const float*>(d_inj.p), static_cast<float*>(d_X_dec.p),
                                    false, nullptr);
            h_X_dec.resize(h_X0.size());
            CUDA_CHECK(cudaMemcpy(h_X_dec.data(), d_X_dec.p, h_X_dec.size() * sizeof(float), cudaMemcpyDeviceToHost));
        }
        CUDA_CHECK(cudaDeviceSynchronize());

        // CPU FP64 oracle for tokens 0 and T-1 (verifying exact routing + separate gate/up factors + SwiGLU + GR write).
        std::vector<int> check_tokens = {0};
        if (T > 1) check_tokens.push_back(T - 1);
        double max_rel_pre = 0.0, max_rel_dec = 0.0, max_rel_diff = 0.0;
        for (int t : check_tokens) {
            const float* rrow = h_router.data() + std::size_t(t) * kRld;
            float rmax = rrow[0];
            for (int e = 1; e < kE; ++e) rmax = std::max(rmax, rrow[e]);
            std::vector<double> probs(kE);
            double sum_exp = 0.0;
            for (int e = 0; e < kE; ++e) {
                probs[e] = std::exp(double(rrow[e] - rmax));
                sum_exp += probs[e];
            }
            for (int e = 0; e < kE; ++e) probs[e] /= sum_exp;
            std::vector<int> order(kE);
            std::iota(order.begin(), order.end(), 0);
            std::partial_sort(order.begin(), order.begin() + kTopK, order.end(), [&](int a, int b) {
                if (rrow[a] != rrow[b]) return rrow[a] > rrow[b];
                return a < b;
            });
            double wsum = 0.0;
            for (int k = 0; k < kTopK; ++k) wsum += probs[order[k]];

            std::vector<double> y_acc(kH, 0.0);
            for (int h = 0; h < kH; ++h) y_acc[h] = double(h_yshared[std::size_t(t) * kH + h]);

            for (int k = 0; k < kTopK; ++k) {
                const int e = order[k];
                const double wk = probs[e] / wsum;
                const uint8_t* w13_e = h_w13.data() + std::size_t(e) * (2 * kI) * (kH / 2);
                const uint8_t* s13_e = h_w13_s.data() + std::size_t(e) * (2 * kI) * (kH / 16);
                std::vector<double> act(kI);
                for (int i = 0; i < kI; ++i) {
                    double acc_g = 0.0, acc_u = 0.0;
                    const uint8_t* rg = w13_e + std::size_t(2 * i) * (kH / 2);
                    const uint8_t* sg = s13_e + std::size_t(2 * i) * (kH / 16);
                    const uint8_t* ru = w13_e + std::size_t(2 * i + 1) * (kH / 2);
                    const uint8_t* su = s13_e + std::size_t(2 * i + 1) * (kH / 16);
                    for (int blk = 0; blk < kH / 16; ++blk) {
                        const double sc_g = e4m3_decode(sg[blk]) * double(h_gfac[e]);
                        const double sc_u = e4m3_decode(su[blk]) * double(h_ufac[e]);
                        for (int j = 0; j < 8; ++j) {
                            const uint8_t bg = rg[blk * 8 + j];
                            const uint8_t bu = ru[blk * 8 + j];
                            const double x0 = bf16_to_f64(h_x[std::size_t(t) * kH + blk * 16 + 2 * j]);
                            const double x1 = bf16_to_f64(h_x[std::size_t(t) * kH + blk * 16 + 2 * j + 1]);
                            acc_g += (e2m1_decode(bg & 0xF) * x0 + e2m1_decode(bg >> 4) * x1) * sc_g;
                            acc_u += (e2m1_decode(bu & 0xF) * x0 + e2m1_decode(bu >> 4) * x1) * sc_u;
                        }
                    }
                    // Act is rounded to BF16 between up and down projections.
                    act[i] = bf16_to_f64(__float2bfloat16(float(silu(acc_g) * acc_u)));
                }
                const uint8_t* w2_e = h_w2.data() + std::size_t(e) * kH * (kI / 2);
                const uint8_t* s2_e = h_w2_s.data() + std::size_t(e) * kH * (kI / 16);
                for (int h = 0; h < kH; ++h) {
                    double acc = 0.0;
                    const uint8_t* r2 = w2_e + std::size_t(h) * (kI / 2);
                    const uint8_t* s2 = s2_e + std::size_t(h) * (kI / 16);
                    for (int blk = 0; blk < kI / 16; ++blk) {
                        const double sc = e4m3_decode(s2[blk]) * double(h_dfac[e]);
                        for (int j = 0; j < 8; ++j) {
                            const uint8_t b = r2[blk * 8 + j];
                            acc += (e2m1_decode(b & 0xF) * act[blk * 16 + 2 * j] +
                                    e2m1_decode(b >> 4) * act[blk * 16 + 2 * j + 1]) * sc;
                        }
                    }
                    y_acc[h] += wk * acc;
                }
            }

            double err_pre_sq = 0.0, err_dec_sq = 0.0, diff_sq = 0.0, ref_sq = 0.0;
            for (int s = 0; s < 4; ++s) {
                const double inj_s = double(h_inj[std::size_t(t) * 4 + s]);
                for (int h = 0; h < kH; ++h) {
                    const std::size_t idx = (std::size_t(t) * 4 + s) * kH + h;
                    const double ref = double(h_X0[idx]) + inj_s * y_acc[h];
                    const double vp  = double(h_X_pre[idx]);
                    err_pre_sq += (vp - ref) * (vp - ref);
                    ref_sq     += ref * ref;
                    if (check_decode) {
                        const double vd = double(h_X_dec[idx]);
                        err_dec_sq += (vd - ref) * (vd - ref);
                        diff_sq    += (vd - vp) * (vd - vp);
                    }
                }
            }
            max_rel_pre = std::max(max_rel_pre, std::sqrt(err_pre_sq / ref_sq));
            if (check_decode) {
                max_rel_dec  = std::max(max_rel_dec, std::sqrt(err_dec_sq / ref_sq));
                max_rel_diff = std::max(max_rel_diff, std::sqrt(diff_sq / ref_sq));
            }
        }
        std::cout << "  MoE T=" << T << " prefill_rel_rmse=" << max_rel_pre;
        if (check_decode) {
            std::cout << " decode_rel_rmse=" << max_rel_dec << " dec_vs_pre=" << max_rel_diff;
        }
        std::cout << "\n";
        // T <= 256 uses exact BF16 MMA (1.5e-2); T > 256 uses 2-term residual NVFP4 (~0.9% per
        // GEMM, ~1.7% chained through quadratic SwiGLU).
        const double pre_tol = (T <= 256) ? 1.5e-2 : 2.5e-2;
        require(max_rel_pre < pre_tol, "NVFP4 MoE prefill relative RMSE too large");
        if (check_decode) {
            require(max_rel_dec < 5e-3, "NVFP4 MoE decode relative RMSE too large");
            require(max_rel_diff < 1.5e-2, "NVFP4 MoE decode vs prefill mismatch");
        }
    };

    run_case(1, true);
    run_case(3, true);
    run_case(4, true);
    run_case(5, true);
    run_case(6, true);
    run_case(7, true);
    run_case(8, true);
    run_case(35, false);
    run_case(280, false);
}

void test_quantizers() {
    std::mt19937 rng(123);
    std::normal_distribution<float> ndist(0.0f, 0.03f);

    // 1. FP8 row quantizer round-trip.
    constexpr int N = 256, K = 2048;
    std::vector<__nv_bfloat16> h_src(N * K);
    for (auto& v : h_src) v = __float2bfloat16(ndist(rng));
    DeviceBuffer d_src(h_src.size() * sizeof(__nv_bfloat16));
    DeviceBuffer d_codes(N * K);
    DeviceBuffer d_scales(N * sizeof(__nv_bfloat16));
    CUDA_CHECK(cudaMemcpy(d_src.p, h_src.data(), d_src.bytes, cudaMemcpyHostToDevice));
    quantize_bf16_to_fp8_row(static_cast<const __nv_bfloat16*>(d_src.p), N, K,
                             static_cast<uint8_t*>(d_codes.p),
                             static_cast<__nv_bfloat16*>(d_scales.p), nullptr);
    std::vector<uint8_t> h_codes(N * K);
    std::vector<__nv_bfloat16> h_scales(N);
    CUDA_CHECK(cudaMemcpy(h_codes.data(), d_codes.p, h_codes.size(), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_scales.data(), d_scales.p, N * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaDeviceSynchronize());

    double err_sq = 0.0, ref_sq = 0.0;
    for (int n = 0; n < N; ++n) {
        const double sc = bf16_to_f64(h_scales[n]);
        for (int k = 0; k < K; ++k) {
            const double ref = bf16_to_f64(h_src[n * K + k]);
            const double got = e4m3_decode(h_codes[n * K + k]) * sc;
            err_sq += (got - ref) * (got - ref);
            ref_sq += ref * ref;
        }
    }
    const double fp8_rel = std::sqrt(err_sq / ref_sq);
    std::cout << "  quantize_bf16_to_fp8_row rel_rmse=" << fp8_rel << "\n";
    require(fp8_rel < 0.04, "FP8 row quantization error too large");

    // 2. NVFP4 expert quantizer (interleaved gate_up) round-trip.
    constexpr int E = 4, EN = 2 * kI, EK = kH;
    std::vector<__nv_bfloat16> h_esrc(std::size_t(E) * EN * EK);
    for (auto& v : h_esrc) v = __float2bfloat16(ndist(rng));
    DeviceBuffer d_esrc(h_esrc.size() * sizeof(__nv_bfloat16));
    DeviceBuffer d_ecodes(std::size_t(E) * EN * (EK / 2));
    DeviceBuffer d_escales(std::size_t(E) * EN * (EK / 16));
    DeviceBuffer d_efac(std::size_t(E) * sizeof(float));
    CUDA_CHECK(cudaMemcpy(d_esrc.p, h_esrc.data(), d_esrc.bytes, cudaMemcpyHostToDevice));
    quantize_bf16_to_nvfp4_experts(static_cast<const __nv_bfloat16*>(d_esrc.p), E, EN, EK, true,
                                   static_cast<uint8_t*>(d_ecodes.p),
                                   static_cast<uint8_t*>(d_escales.p),
                                   static_cast<float*>(d_efac.p), nullptr);
    std::vector<uint8_t> h_ecodes(d_ecodes.bytes);
    std::vector<uint8_t> h_escales(d_escales.bytes);
    std::vector<float> h_efac(E);
    CUDA_CHECK(cudaMemcpy(h_ecodes.data(), d_ecodes.p, h_ecodes.size(), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_escales.data(), d_escales.p, h_escales.size(), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_efac.data(), d_efac.p, E * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaDeviceSynchronize());

    err_sq = 0.0;
    ref_sq = 0.0;
    for (int e = 0; e < E; ++e) {
        const double fac = double(h_efac[e]);
        for (int row = 0; row < EN; ++row) {
            const int src_row = (row & 1) ? (kI + (row >> 1)) : (row >> 1);
            for (int blk = 0; blk < EK / 16; ++blk) {
                const double sc = e4m3_decode(h_escales[(std::size_t(e) * EN + row) * (EK / 16) + blk]) * fac;
                for (int j = 0; j < 8; ++j) {
                    const uint8_t b = h_ecodes[(std::size_t(e) * EN + row) * (EK / 2) + blk * 8 + j];
                    const double r0 = bf16_to_f64(h_esrc[(std::size_t(e) * EN + src_row) * EK + blk * 16 + 2 * j]);
                    const double r1 = bf16_to_f64(h_esrc[(std::size_t(e) * EN + src_row) * EK + blk * 16 + 2 * j + 1]);
                    const double g0 = e2m1_decode(b & 0xF) * sc;
                    const double g1 = e2m1_decode(b >> 4) * sc;
                    err_sq += (g0 - r0) * (g0 - r0) + (g1 - r1) * (g1 - r1);
                    ref_sq += r0 * r0 + r1 * r1;
                }
            }
        }
    }
    const double fp4_rel = std::sqrt(err_sq / ref_sq);
    std::cout << "  quantize_bf16_to_nvfp4_experts rel_rmse=" << fp4_rel << "\n";
    require(fp4_rel < 0.16, "NVFP4 expert quantization error too large");

    // 3. FP8 block-128 expert quantizer (separate gate + up interleaved into w13) round-trip.
    constexpr int GN = kI, GK = kH;
    const int sr = GN / 128, sc_cols = GK / 128;
    std::vector<uint8_t> h_g8(std::size_t(E) * GN * GK), h_u8(std::size_t(E) * GN * GK);
    std::vector<float> h_gs(std::size_t(E) * sr * sc_cols), h_us(std::size_t(E) * sr * sc_cols);
    std::uniform_real_distribution<float> scdist(0.002f, 0.02f);
    for (auto& s : h_gs) s = scdist(rng);
    for (auto& s : h_us) s = scdist(rng);
    for (std::size_t i = 0; i < h_g8.size(); ++i) {
        h_g8[i] = __nv_fp8_e4m3(ndist(rng) * 80.0f).__x;
        h_u8[i] = __nv_fp8_e4m3(ndist(rng) * 80.0f).__x;
    }
    DeviceBuffer d_g8(h_g8.size()), d_u8(h_u8.size());
    DeviceBuffer d_gs(h_gs.size() * sizeof(float)), d_us(h_us.size() * sizeof(float));
    DeviceBuffer d_gfac2(E * sizeof(float)), d_ufac2(E * sizeof(float));
    CUDA_CHECK(cudaMemcpy(d_g8.p, h_g8.data(), h_g8.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_u8.p, h_u8.data(), h_u8.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_gs.p, h_gs.data(), d_gs.bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_us.p, h_us.data(), d_us.bytes, cudaMemcpyHostToDevice));
    quantize_fp8_block128_to_nvfp4_experts(static_cast<const uint8_t*>(d_g8.p),
                                           static_cast<const float*>(d_gs.p), E, GN, GK, 2, 0,
                                           static_cast<uint8_t*>(d_ecodes.p),
                                           static_cast<uint8_t*>(d_escales.p),
                                           static_cast<float*>(d_gfac2.p), nullptr);
    quantize_fp8_block128_to_nvfp4_experts(static_cast<const uint8_t*>(d_u8.p),
                                           static_cast<const float*>(d_us.p), E, GN, GK, 2, 1,
                                           static_cast<uint8_t*>(d_ecodes.p),
                                           static_cast<uint8_t*>(d_escales.p),
                                           static_cast<float*>(d_ufac2.p), nullptr);
    std::vector<float> h_gf2(E), h_uf2(E);
    CUDA_CHECK(cudaMemcpy(h_ecodes.data(), d_ecodes.p, h_ecodes.size(), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_escales.data(), d_escales.p, h_escales.size(), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_gf2.data(), d_gfac2.p, E * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_uf2.data(), d_ufac2.p, E * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaDeviceSynchronize());

    err_sq = 0.0;
    ref_sq = 0.0;
    for (int e = 0; e < E; ++e) {
        for (int row = 0; row < EN; ++row) {
            const bool is_up  = (row & 1) != 0;
            const int src_row = row >> 1;
            const double fac  = double(is_up ? h_uf2[e] : h_gf2[e]);
            const auto& src8  = is_up ? h_u8 : h_g8;
            const auto& srcs  = is_up ? h_us : h_gs;
            for (int blk = 0; blk < GK / 16; ++blk) {
                const double sc =
                    e4m3_decode(h_escales[(std::size_t(e) * EN + row) * (GK / 16) + blk]) * fac;
                const double bs =
                    double(srcs[(std::size_t(e) * sr + (src_row >> 7)) * sc_cols + (blk >> 3)]);
                for (int j = 0; j < 8; ++j) {
                    const uint8_t b =
                        h_ecodes[(std::size_t(e) * EN + row) * (GK / 2) + blk * 8 + j];
                    const std::size_t off =
                        (std::size_t(e) * GN + src_row) * GK + blk * 16 + 2 * j;
                    const double r0 = e4m3_decode(src8[off]) * bs;
                    const double r1 = e4m3_decode(src8[off + 1]) * bs;
                    const double g0 = e2m1_decode(b & 0xF) * sc;
                    const double g1 = e2m1_decode(b >> 4) * sc;
                    err_sq += (g0 - r0) * (g0 - r0) + (g1 - r1) * (g1 - r1);
                    ref_sq += r0 * r0 + r1 * r1;
                }
            }
        }
    }
    const double fp8_fp4_rel = std::sqrt(err_sq / ref_sq);
    std::cout << "  quantize_fp8_block128_to_nvfp4_experts rel_rmse=" << fp8_fp4_rel << "\n";
    require(fp8_fp4_rel < 0.16, "FP8->NVFP4 expert quantization error too large");
}

__global__ void codec_decode_check_kernel(uint32_t* bf16_sw, uint32_t* bf16_act,
                                          uint32_t* bf16_pair0, uint32_t* bf16_pair1,
                                          uint32_t* f16_sw, uint32_t* f16_act,
                                          uint32_t* f16_pair0, uint32_t* f16_pair1,
                                          uint32_t* e4m3_sw, uint32_t* e4m3_hi_sw,
                                          uint32_t* e4m3_act, uint32_t* e4m3_ref) {
    const int i = static_cast<int>(threadIdx.x);
    if (i < 256) {
        const uint32_t j = static_cast<uint32_t>((i * 73 + 19) & 0xFF);
        const uint32_t two_bytes = static_cast<uint32_t>(i) | (j << 8);
        bf16_sw[i]  = bf16x2_from_e2m1x2_sw(static_cast<uint32_t>(i));
        bf16_act[i] = bf16x2_from_e2m1x2(static_cast<uint32_t>(i));
        bf16x2_from_e2m1x2_pair_sw(two_bytes, bf16_pair0[i], bf16_pair1[i]);
        f16_sw[i]   = f16x2_from_e2m1x2_sw(static_cast<uint32_t>(i));
        const __half2 h = half2_from_e2m1x2(static_cast<uint8_t>(i));
        f16_act[i]  = *reinterpret_cast<const uint32_t*>(&h);
        f16x2_from_e2m1x2_pair_sw(two_bytes, f16_pair0[i], f16_pair1[i]);
        const uint16_t pair = static_cast<uint16_t>(i) | (static_cast<uint16_t>(i ^ 0x55) << 8);
        e4m3_sw[i]    = f16x2_from_e4m3x2_sw(pair);
        e4m3_hi_sw[i] = f16x2_from_e4m3x2_hi_sw(static_cast<uint32_t>(pair) << 16);
        e4m3_act[i]   = f16x2_from_e4m3x2(pair);
        const __half2_raw ref = __nv_cvt_fp8x2_to_halfraw2(pair, __NV_E4M3);
        e4m3_ref[i] = static_cast<uint32_t>(ref.x) | (static_cast<uint32_t>(ref.y) << 16);
    }
}

__global__ void codec_quant_check_kernel(const float* in_lo, const float* in_hi, int n,
                                         uint8_t* out_sw, uint8_t* out_act) {
    const int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (i < n) {
        out_sw[i]  = quant_e2m1_pair_sw(in_lo[i], in_hi[i]);
        out_act[i] = quant_e2m1_pair(in_lo[i], in_hi[i]);
    }
}

void test_nvfp4_sw_codec_parity() {
    DeviceBuffer d_bf16_sw(256 * sizeof(uint32_t)), d_bf16_act(256 * sizeof(uint32_t));
    DeviceBuffer d_bf16_p0(256 * sizeof(uint32_t)), d_bf16_p1(256 * sizeof(uint32_t));
    DeviceBuffer d_f16_sw(256 * sizeof(uint32_t)), d_f16_act(256 * sizeof(uint32_t));
    DeviceBuffer d_f16_p0(256 * sizeof(uint32_t)), d_f16_p1(256 * sizeof(uint32_t));
    DeviceBuffer d_e4m3_sw(256 * sizeof(uint32_t)), d_e4m3_hi_sw(256 * sizeof(uint32_t));
    DeviceBuffer d_e4m3_act(256 * sizeof(uint32_t)), d_e4m3_ref(256 * sizeof(uint32_t));
    codec_decode_check_kernel<<<1, 256>>>(
        static_cast<uint32_t*>(d_bf16_sw.p), static_cast<uint32_t*>(d_bf16_act.p),
        static_cast<uint32_t*>(d_bf16_p0.p), static_cast<uint32_t*>(d_bf16_p1.p),
        static_cast<uint32_t*>(d_f16_sw.p), static_cast<uint32_t*>(d_f16_act.p),
        static_cast<uint32_t*>(d_f16_p0.p), static_cast<uint32_t*>(d_f16_p1.p),
        static_cast<uint32_t*>(d_e4m3_sw.p), static_cast<uint32_t*>(d_e4m3_hi_sw.p),
        static_cast<uint32_t*>(d_e4m3_act.p), static_cast<uint32_t*>(d_e4m3_ref.p));
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<uint32_t> bf16_sw(256), bf16_act(256), bf16_p0(256), bf16_p1(256);
    std::vector<uint32_t> f16_sw(256), f16_act(256), f16_p0(256), f16_p1(256);
    std::vector<uint32_t> e4m3_sw(256), e4m3_hi_sw(256), e4m3_act(256), e4m3_ref(256);
    CUDA_CHECK(cudaMemcpy(bf16_sw.data(), d_bf16_sw.p, 256 * 4, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(bf16_act.data(), d_bf16_act.p, 256 * 4, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(bf16_p0.data(), d_bf16_p0.p, 256 * 4, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(bf16_p1.data(), d_bf16_p1.p, 256 * 4, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(f16_sw.data(), d_f16_sw.p, 256 * 4, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(f16_act.data(), d_f16_act.p, 256 * 4, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(f16_p0.data(), d_f16_p0.p, 256 * 4, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(f16_p1.data(), d_f16_p1.p, 256 * 4, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(e4m3_sw.data(), d_e4m3_sw.p, 256 * 4, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(e4m3_hi_sw.data(), d_e4m3_hi_sw.p, 256 * 4, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(e4m3_act.data(), d_e4m3_act.p, 256 * 4, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(e4m3_ref.data(), d_e4m3_ref.p, 256 * 4, cudaMemcpyDeviceToHost));

    static constexpr uint16_t kExpectedBf16[8] = {
        0x0000, 0x3F00, 0x3F80, 0x3FC0, 0x4000, 0x4040, 0x4080, 0x40C0};
    static constexpr uint16_t kExpectedF16[8] = {
        0x0000, 0x3800, 0x3C00, 0x3E00, 0x4000, 0x4200, 0x4400, 0x4600};

    auto exp_bf16_byte = [&](int b) -> uint32_t {
        const int lo = b & 0xF, hi = (b >> 4) & 0xF;
        const uint16_t blo = kExpectedBf16[lo & 7] | ((lo & 8) ? 0x8000u : 0u);
        const uint16_t bhi = kExpectedBf16[hi & 7] | ((hi & 8) ? 0x8000u : 0u);
        return uint32_t(blo) | (uint32_t(bhi) << 16);
    };
    auto exp_f16_byte = [&](int b) -> uint32_t {
        const int lo = b & 0xF, hi = (b >> 4) & 0xF;
        const uint16_t hlo = kExpectedF16[lo & 7] | ((lo & 8) ? 0x8000u : 0u);
        const uint16_t hhi = kExpectedF16[hi & 7] | ((hi & 8) ? 0x8000u : 0u);
        return uint32_t(hlo) | (uint32_t(hhi) << 16);
    };

    for (int i = 0; i < 256; ++i) {
        const int j2 = (i * 73 + 19) & 0xFF;
        const uint32_t exp_bf16 = exp_bf16_byte(i);
        require(bf16_sw[i] == exp_bf16, "bf16x2_from_e2m1x2_sw mismatch");
        require(bf16_act[i] == exp_bf16, "bf16x2_from_e2m1x2 mismatch");
        require(bf16_p0[i] == exp_bf16 && bf16_p1[i] == exp_bf16_byte(j2),
                "bf16x2_from_e2m1x2_pair_sw mismatch");

        const uint32_t exp_f16 = exp_f16_byte(i);
        require(f16_sw[i] == exp_f16, "f16x2_from_e2m1x2_sw mismatch");
        require(f16_act[i] == exp_f16, "half2_from_e2m1x2 mismatch");
        require(f16_p0[i] == exp_f16 && f16_p1[i] == exp_f16_byte(j2),
                "f16x2_from_e2m1x2_pair_sw mismatch");

        // Compare E4M3 -> FP16x2 on every finite E4M3 code in both low and high byte lanes
        // (0x7F and 0xFF are NaN in E4M3FN).
        const int j = i ^ 0x55;
        if ((i & 0x7F) != 0x7F) {
            require((e4m3_sw[i] & 0xFFFFu) == (e4m3_ref[i] & 0xFFFFu),
                    "f16x2_from_e4m3x2_sw lo mismatch vs CUDA ref");
            require((e4m3_hi_sw[i] & 0xFFFFu) == (e4m3_ref[i] & 0xFFFFu),
                    "f16x2_from_e4m3x2_hi_sw lo mismatch vs CUDA ref");
            require((e4m3_sw[i] & 0xFFFFu) == (e4m3_act[i] & 0xFFFFu),
                    "f16x2_from_e4m3x2_sw lo mismatch vs active");
        }
        if ((j & 0x7F) != 0x7F) {
            require((e4m3_sw[i] >> 16) == (e4m3_ref[i] >> 16),
                    "f16x2_from_e4m3x2_sw hi mismatch vs CUDA ref");
            require((e4m3_hi_sw[i] >> 16) == (e4m3_ref[i] >> 16),
                    "f16x2_from_e4m3x2_hi_sw hi mismatch vs CUDA ref");
            require((e4m3_sw[i] >> 16) == (e4m3_act[i] >> 16),
                    "f16x2_from_e4m3x2_sw hi mismatch vs active");
        }
    }

    // Exhaustive FP32 -> E2M1 RNE boundary & saturation check.
    const std::vector<float> base_vals = {
        0.0f, -0.0f, 0.25f, 0.5f, 0.75f, 1.0f, 1.25f, 1.5f, 1.75f, 2.0f,
        2.5f, 3.0f, 3.5f, 4.0f, 5.0f, 6.0f, 7.0f, 100.0f, INFINITY};
    std::vector<float> test_vals;
    for (float v : base_vals) {
        test_vals.push_back(v);
        test_vals.push_back(-v);
        if (std::isfinite(v)) {
            test_vals.push_back(std::nextafterf(v, 1000.0f));
            test_vals.push_back(std::nextafterf(v, -1000.0f));
            test_vals.push_back(-std::nextafterf(v, 1000.0f));
            test_vals.push_back(-std::nextafterf(v, -1000.0f));
        }
    }
    const int n = static_cast<int>(test_vals.size());
    std::vector<float> hi_vals(n);
    for (int i = 0; i < n; ++i) hi_vals[i] = test_vals[(i * 7 + 3) % n];

    DeviceBuffer d_lo(n * sizeof(float)), d_hi(n * sizeof(float));
    DeviceBuffer d_qsw(n), d_qact(n);
    CUDA_CHECK(cudaMemcpy(d_lo.p, test_vals.data(), n * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_hi.p, hi_vals.data(), n * sizeof(float), cudaMemcpyHostToDevice));
    codec_quant_check_kernel<<<(n + 255) / 256, 256>>>(
        static_cast<const float*>(d_lo.p), static_cast<const float*>(d_hi.p), n,
        static_cast<uint8_t*>(d_qsw.p), static_cast<uint8_t*>(d_qact.p));
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<uint8_t> qsw(n), qact(n);
    CUDA_CHECK(cudaMemcpy(qsw.data(), d_qsw.p, n, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(qact.data(), d_qact.p, n, cudaMemcpyDeviceToHost));

    auto ref_q = [](float x) -> uint8_t {
        const uint8_t sign = std::signbit(x) ? 8u : 0u;
        const float a = std::fabs(x);
        uint8_t mag = 0;
        if (a > 5.0f) mag = 7;
        else if (a >= 3.5f) mag = 6;
        else if (a > 2.5f) mag = 5;
        else if (a >= 1.75f) mag = 4;
        else if (a > 1.25f) mag = 3;
        else if (a >= 0.75f) mag = 2;
        else if (a > 0.25f) mag = 1;
        return uint8_t(sign | mag);
    };
    for (int i = 0; i < n; ++i) {
        const uint8_t exp = uint8_t(ref_q(test_vals[i]) | (ref_q(hi_vals[i]) << 4));
        require(qsw[i] == exp, "quant_e2m1_pair_sw mismatch vs RNE reference");
        require(qact[i] == exp, "quant_e2m1_pair mismatch vs RNE reference");
    }
    std::cout << "  nvfp4 SW codec parity: 256/256 decode + " << n << "/" << n << " quant exact\n";
}

__global__ void grouped_fill_bytes(uint8_t* p, std::size_t n, uint32_t seed, uint8_t mask, uint8_t add) {
    for (std::size_t i = blockIdx.x * std::size_t(blockDim.x) + threadIdx.x; i < n;
         i += std::size_t(gridDim.x) * blockDim.x) {
        uint32_t h = uint32_t(i) * 2654435761u ^ seed;
        h ^= h >> 15;
        h *= 2246822519u;
        h ^= h >> 13;
        p[i] = uint8_t((h & mask) + add);
    }
}

// Expert-grouped kernels (batched verify, 9..64 rows) against the decode kernels run on 8-row
// chunks, which is what a batched step of T > 8 rows did before: idx, wts and every X element
// must match bitwise, for independent rows and for rows that pile onto a few experts (items of
// 8 slots, several items per expert).
void test_moe_grouped_matches_chunked_decode() {
    const std::size_t w13_bytes = std::size_t(kE) * (2 * kI) * (kH / 2);
    const std::size_t w13_s     = std::size_t(kE) * (2 * kI) * (kH / 16);
    const std::size_t w2_bytes  = std::size_t(kE) * kH * (kI / 2);
    const std::size_t w2_s      = std::size_t(kE) * kH * (kI / 16);
    DeviceBuffer d_w13(w13_bytes), d_w13s(w13_s), d_w2(w2_bytes), d_w2s(w2_s);
    grouped_fill_bytes<<<1024, 256>>>(static_cast<uint8_t*>(d_w13.p), w13_bytes, 1, 0xff, 0);
    grouped_fill_bytes<<<1024, 256>>>(static_cast<uint8_t*>(d_w2.p), w2_bytes, 2, 0xff, 0);
    grouped_fill_bytes<<<1024, 256>>>(static_cast<uint8_t*>(d_w13s.p), w13_s, 3, 0x07, 0x30);
    grouped_fill_bytes<<<1024, 256>>>(static_cast<uint8_t*>(d_w2s.p), w2_s, 4, 0x07, 0x30);
    std::mt19937 rng(7);
    std::uniform_real_distribution<float> u(-1.0f, 1.0f);
    std::vector<float> h_fac(3 * kE);
    for (auto& f : h_fac) f = 0.005f + 0.01f * (u(rng) + 1.0f);
    DeviceBuffer d_fac(h_fac.size() * sizeof(float));
    d_fac.copy_from_host(h_fac.data(), h_fac.size() * sizeof(float));
    const float* fac = static_cast<const float*>(d_fac.p);
    Nvfp4Experts ex{static_cast<const uint8_t*>(d_w13.p), static_cast<const uint8_t*>(d_w13s.p),
                    fac, fac + kE, static_cast<const uint8_t*>(d_w2.p),
                    static_cast<const uint8_t*>(d_w2s.p), fac + 2 * kE};

    constexpr int kMaxT = kMoeGroupedMaxTokens;
    constexpr int kLd   = dims::kRouterStride;
    DeviceBuffer d_x(std::size_t(kMaxT) * kH * 2), d_router(std::size_t(kMaxT) * kLd * 4);
    DeviceBuffer d_ysh(std::size_t(kMaxT) * kH * 4), d_inj(std::size_t(kMaxT) * 4 * 4);
    DeviceBuffer d_xa(std::size_t(kMaxT) * dims::kStreamHidden * 4);
    DeviceBuffer d_xb(std::size_t(kMaxT) * dims::kStreamHidden * 4);
    DeviceBuffer d_dec(moe_decode_workspace_bytes()), d_grp(moe_grouped_workspace_bytes());
    const MoeDecodeWorkspace dws  = make_moe_decode_workspace(d_dec.p);
    const MoeGroupedWorkspace gws = make_moe_grouped_workspace(d_grp.p);

    int checked = 0;
    for (const int skew : {0, 1}) {
        for (const int T : {9, 13, 16, 24, 32, 40, 57, 64}) {
            std::vector<__nv_bfloat16> hx(std::size_t(T) * kH);
            for (auto& v : hx) v = __float2bfloat16(u(rng));
            std::vector<float> hr(std::size_t(T) * kLd, 0.0f), base(kE);
            for (auto& b : base) b = 3.0f * u(rng);
            for (int t = 0; t < T; ++t)
                for (int e = 0; e < kE; ++e)
                    hr[std::size_t(t) * kLd + e] = skew ? base[e] + 0.05f * u(rng) : u(rng);
            std::vector<float> hy(std::size_t(T) * kH), hi(std::size_t(T) * 4),
                hX(std::size_t(T) * dims::kStreamHidden);
            for (auto& v : hy) v = 0.1f * u(rng);
            for (auto& v : hi) v = 1.0f + u(rng);
            for (auto& v : hX) v = u(rng);
            d_x.copy_from_host(hx.data(), hx.size() * 2);
            d_router.copy_from_host(hr.data(), hr.size() * 4);
            d_ysh.copy_from_host(hy.data(), hy.size() * 4);
            d_inj.copy_from_host(hi.data(), hi.size() * 4);
            d_xa.copy_from_host(hX.data(), hX.size() * 4);
            d_xb.copy_from_host(hX.data(), hX.size() * 4);
            const auto* x    = static_cast<const __nv_bfloat16*>(d_x.p);
            const auto* rl   = static_cast<const float*>(d_router.p);
            const auto* ysh  = static_cast<const float*>(d_ysh.p);
            const auto* inj  = static_cast<const float*>(d_inj.p);
            std::vector<int32_t> idx_a(std::size_t(T) * kTopK);
            std::vector<float> wts_a(std::size_t(T) * kTopK);
            for (int r0 = 0; r0 < T; r0 += 8) {
                const int M = std::min(8, T - r0);
                moe_route_decode(rl + std::size_t(r0) * kLd, kLd, M, dws.idx, dws.wts, nullptr);
                moe_up_decode(x + std::size_t(r0) * kH, M, dws.idx, ex, dws.act, true, nullptr);
                moe_down_combine_decode(dws.act, M, dws.idx, dws.wts, ex, ysh + std::size_t(r0) * kH,
                                        inj + std::size_t(r0) * 4,
                                        static_cast<float*>(d_xa.p) + std::size_t(r0) * dims::kStreamHidden,
                                        true, nullptr);
                CUDA_CHECK(cudaMemcpy(idx_a.data() + r0 * kTopK, dws.idx, M * kTopK * 4, cudaMemcpyDeviceToHost));
                CUDA_CHECK(cudaMemcpy(wts_a.data() + r0 * kTopK, dws.wts, M * kTopK * 4, cudaMemcpyDeviceToHost));
            }
            moe_route_grouped(rl, kLd, T, gws, nullptr);
            moe_up_grouped(x, T, ex, gws, nullptr);
            moe_down_combine_grouped(T, ex, gws, ysh, inj, static_cast<float*>(d_xb.p), true, nullptr);
            CUDA_CHECK(cudaDeviceSynchronize());
            std::vector<int32_t> idx_b(idx_a.size());
            std::vector<float> wts_b(wts_a.size()), xa(hX.size()), xb(hX.size());
            CUDA_CHECK(cudaMemcpy(idx_b.data(), gws.idx, idx_b.size() * 4, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(wts_b.data(), gws.wts, wts_b.size() * 4, cudaMemcpyDeviceToHost));
            d_xa.copy_to_host(xa.data(), xa.size() * 4);
            d_xb.copy_to_host(xb.data(), xb.size() * 4);
            require(idx_a == idx_b, "grouped router idx differs from decode router");
            require(std::memcmp(wts_a.data(), wts_b.data(), wts_a.size() * 4) == 0,
                    "grouped router wts differ from decode router");
            std::size_t diff = 0;
            bool changed     = false;
            for (std::size_t i = 0; i < xa.size(); ++i) {
                if (std::memcmp(&xa[i], &xb[i], 4) != 0) ++diff;
                if (xa[i] != hX[i]) changed = true;
            }
            if (diff != 0) {
                std::cerr << "T=" << T << " skew=" << skew << ": " << diff << " X elements differ\n";
            }
            require(diff == 0, "grouped MoE X differs from chunked decode MoE");
            require(changed && std::isfinite(xb[0]), "grouped MoE wrote nothing");
            int max_items = 0;
            CUDA_CHECK(cudaMemcpy(&max_items, gws.n_items, 4, cudaMemcpyDeviceToHost));
            require(max_items >= 1 && max_items <= std::min(T * kTopK, kE + T), "grouped item count");
            ++checked;
        }
    }
    std::cout << "  moe grouped == chunked decode: " << checked << " (T, routing) cases bitwise\n";
}

}  // namespace

int main() {
    std::cout << "[test_nvfp4_moe]\n";
    test_nvfp4_sw_codec_parity();
    test_nvfp4_moe_decode_and_prefill();
    test_quantizers();
    test_moe_grouped_matches_chunked_decode();
    std::cout << "PASS\n";
    return 0;
}
