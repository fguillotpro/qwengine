// Row-local target-forward microbenchmark at real Qwen4-35B-A3B shapes with synthetic weights
// (no model, about 2-3 GiB of VRAM). Runs the dense projections, GR reads, router, shared expert,
// routed MoE and LM head of one 40-layer step at T rows, the way Forward dispatches them, and
// prints CUDA-event microseconds per stage per step. GDN/QSA state kernels, PLE, embedding and
// sampling are not included (they need a model and slots).
//
//   qwengine-rows-bench [--T 8,16,32,64] [--iters 5] [--route uniform|seq:W] [--moe chunked|grouped]
//                       [--gr-ksplit-from N]  (GR down by gr_norm + gr_down_ksplit for T >= N)
//                       [--batched-dense-from N]  (linear_fp8 batched launchers for T >= N)
//                       [--grouped-from N]  (expert-grouped MoE for T >= N; default 9)
//
// Dense weights alternate between two copies per layer kind and expert weights between three
// layer copies, so every stage reads its weights from DRAM as in a real step (the MoE stage
// between two layers streams far more than the 96 MiB L2). --route seq:W makes rows of the same
// W-row group share most experts (a verify group of one sequence); uniform is independent rows.
#include "core/arena.h"
#include "core/device.h"
#include "core/model_dims.h"
#include "kernels/gr/gr.h"
#include "kernels/linear/linear.h"
#include "kernels/moe/moe.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace qwengine;
namespace k    = qwengine::kernels;
namespace dims = qwengine::dims;

__global__ void fill_bytes_kernel(std::uint8_t* p, std::size_t n, std::uint32_t seed,
                                  std::uint8_t mask, std::uint8_t add) {
    for (std::size_t i = blockIdx.x * std::size_t(blockDim.x) + threadIdx.x; i < n;
         i += std::size_t(gridDim.x) * blockDim.x) {
        std::uint32_t h = std::uint32_t(i) * 2654435761u ^ seed;
        h ^= h >> 15;
        h *= 2246822519u;
        h ^= h >> 13;
        p[i] = std::uint8_t((h & mask) + add);
    }
}

__global__ void fill_bf16_kernel(__nv_bfloat16* p, std::size_t n, std::uint32_t seed, float scale) {
    for (std::size_t i = blockIdx.x * std::size_t(blockDim.x) + threadIdx.x; i < n;
         i += std::size_t(gridDim.x) * blockDim.x) {
        std::uint32_t h = std::uint32_t(i) * 2654435761u ^ seed;
        h ^= h >> 15;
        h *= 2246822519u;
        h ^= h >> 13;
        p[i] = __float2bfloat16(scale * (float(h & 0xffff) / 32768.0f - 1.0f));
    }
}

__global__ void fill_f32_kernel(float* p, std::size_t n, float v) {
    for (std::size_t i = blockIdx.x * std::size_t(blockDim.x) + threadIdx.x; i < n;
         i += std::size_t(gridDim.x) * blockDim.x)
        p[i] = v;
}

std::vector<DeviceBuffer> g_keep;

template <class T>
T* alloc(std::size_t count) {
    g_keep.emplace_back(count * sizeof(T));
    return static_cast<T*>(g_keep.back().p);
}

void fill_codes(std::uint8_t* p, std::size_t n, std::uint32_t seed, std::uint8_t mask = 0xff,
                std::uint8_t add = 0) {
    fill_bytes_kernel<<<1024, 256>>>(p, n, seed, mask, add);
}
void fill_bf16(__nv_bfloat16* p, std::size_t n, std::uint32_t seed, float scale) {
    fill_bf16_kernel<<<1024, 256>>>(p, n, seed, scale);
}
void fill_f32(float* p, std::size_t n, float v) { fill_f32_kernel<<<1024, 256>>>(p, n, v); }

// FP8 E4M3 codes in [-1, 1) (sign + exponent <= 6, no NaN) and BF16 row scales ~ 1/64.
k::Fp8RowWeight make_fp8(std::int32_t n, std::int32_t kk, std::uint32_t seed) {
    auto* codes  = alloc<std::uint8_t>(std::size_t(n) * kk);
    auto* scales = alloc<__nv_bfloat16>(std::size_t(n));
    fill_codes(codes, std::size_t(n) * kk, seed, 0xb7, 0);
    fill_bf16(scales, n, seed + 1, 0.03f);
    return {codes, scales, n, kk, false, false};
}

k::Bf16Weight make_bf16(std::int32_t n, std::int32_t kk, std::uint32_t seed) {
    auto* data = alloc<__nv_bfloat16>(std::size_t(n) * kk);
    fill_bf16(data, std::size_t(n) * kk, seed, 0.05f);
    return {data, n, kk};
}

k::Nvfp4Experts make_experts(std::uint32_t seed) {
    constexpr std::size_t E = dims::kExperts, H = dims::kHidden, I = dims::kExpertInter;
    auto* w13  = alloc<std::uint8_t>(E * 2 * I * H / 2);
    auto* w13s = alloc<std::uint8_t>(E * 2 * I * H / 16);
    auto* w2   = alloc<std::uint8_t>(E * H * I / 2);
    auto* w2s  = alloc<std::uint8_t>(E * H * I / 16);
    auto* gf   = alloc<float>(E);
    auto* uf   = alloc<float>(E);
    auto* df   = alloc<float>(E);
    fill_codes(w13, E * 2 * I * H / 2, seed);
    fill_codes(w2, E * H * I / 2, seed + 1);
    // E4M3 block scales 0x30..0x37 (0.5 .. 0.94).
    fill_codes(w13s, E * 2 * I * H / 16, seed + 2, 0x07, 0x30);
    fill_codes(w2s, E * H * I / 16, seed + 3, 0x07, 0x30);
    fill_f32(gf, E, 0.01f);
    fill_f32(uf, E, 0.01f);
    fill_f32(df, E, 0.01f);
    return {w13, w13s, gf, uf, w2, w2s, df};
}

struct GrW {
    k::Fp8RowWeight down, up;
    float* hc_norm;
    __nv_bfloat16* inject;
};

GrW make_gr(std::uint32_t seed) {
    GrW g;
    g.down    = make_fp8(dims::kGrLowRank, dims::kStreamHidden, seed);
    g.up      = make_fp8(dims::kStreamHidden, dims::kGrLowRank, seed + 7);
    g.hc_norm = alloc<float>(dims::kStreamHidden);
    fill_f32(g.hc_norm, dims::kStreamHidden, 1.0f);
    g.inject = alloc<__nv_bfloat16>(4 * std::size_t(dims::kStreamHidden));
    fill_bf16(g.inject, 4 * std::size_t(dims::kStreamHidden), seed + 9, 0.01f);
    return g;
}

struct LayerSet {
    GrW attn_gr, mlp_gr;
    k::Fp8RowWeight qkvz, gdn_out, qkv, qsa_o, shared_gate_up, shared_down;
    k::Bf16Weight ab, idx_qk, router;
};

LayerSet make_layer(std::uint32_t seed) {
    LayerSet L;
    L.attn_gr        = make_gr(seed + 100);
    L.mlp_gr         = make_gr(seed + 200);
    L.qkvz           = make_fp8(dims::kGdnQkvzRows, dims::kHidden, seed + 300);
    L.gdn_out        = make_fp8(dims::kHidden, dims::kGdnValueDim, seed + 400);
    L.qkv            = make_fp8(dims::kQsaQkvRows, dims::kHidden, seed + 500);
    L.qsa_o          = make_fp8(dims::kHidden, dims::kQsaAttnOut, seed + 600);
    L.shared_gate_up = make_fp8(2 * dims::kSharedInter, dims::kHidden, seed + 700);
    L.shared_down    = make_fp8(dims::kHidden, dims::kSharedInter, seed + 800);
    L.ab             = make_bf16(2 * dims::kGdnValueHeads, dims::kHidden, seed + 900);
    L.idx_qk         = make_bf16(dims::kIndexerRows, dims::kHidden, seed + 1000);
    L.router         = make_bf16(dims::kRouterStride, dims::kHidden, seed + 1100);
    return L;
}

struct Ws {
    float* X;
    __nv_bfloat16 *Xn, *r, *mix, *qkvz, *qkv, *idx, *normed, *attn, *shared_h;
    float *inj, *ab, *router, *y_shared, *logits;
    void* lin_ws;
    std::size_t lin_ws_bytes;
    k::MoeDecodeWorkspace moe;
};

std::vector<int> parse_list(const std::string& s) {
    std::vector<int> v;
    std::stringstream ss(s);
    std::string item;
    while (std::getline(ss, item, ',')) v.push_back(std::stoi(item));
    return v;
}

struct Timer {
    cudaStream_t s;
    std::vector<std::pair<std::string, std::pair<cudaEvent_t, cudaEvent_t>>> marks;
    std::vector<cudaEvent_t> pool;
    std::size_t used = 0;
    cudaEvent_t get() {
        if (used == pool.size()) {
            cudaEvent_t e;
            CUDA_CHECK(cudaEventCreate(&e));
            pool.push_back(e);
        }
        return pool[used++];
    }
    template <class F>
    void op(const std::string& name, F&& f) {
        cudaEvent_t a = get(), b = get();
        CUDA_CHECK(cudaEventRecord(a, s));
        f();
        CUDA_CHECK(cudaEventRecord(b, s));
        marks.push_back({name, {a, b}});
    }
    void collect(std::map<std::string, double>& acc) {
        CUDA_CHECK(cudaStreamSynchronize(s));
        for (auto& [name, ev] : marks) {
            float ms = 0;
            CUDA_CHECK(cudaEventElapsedTime(&ms, ev.first, ev.second));
            acc[name] += double(ms) * 1e3;
        }
        marks.clear();
        used = 0;
    }
};

}  // namespace

int main(int argc, char** argv) {
    try {
        std::vector<int> Ts = {1, 4, 8, 16, 24, 32, 48, 64};
        int iters           = 5;
        int route_w         = 0;  // 0 = uniform
        bool grouped        = true;
        int gr_ks_from      = 1 << 30;
        int batched_from    = 1 << 30;  // linear_fp8 batched launchers from this T
        int grouped_from    = dims::kMaxStepTokens + 1;
        for (int i = 1; i < argc; ++i) {
            const std::string a = argv[i];
            auto next           = [&]() -> std::string {
                if (i + 1 >= argc) throw std::invalid_argument("missing value for " + a);
                return argv[++i];
            };
            if (a == "--T") Ts = parse_list(next());
            else if (a == "--iters") iters = std::stoi(next());
            else if (a == "--route") {
                const std::string v = next();
                if (v == "uniform") route_w = 0;
                else if (v.rfind("seq:", 0) == 0) route_w = std::stoi(v.substr(4));
                else throw std::invalid_argument("--route uniform|seq:W");
            } else if (a == "--moe") {
                const std::string v = next();
                if (v == "chunked") grouped = false;
                else if (v == "grouped") grouped = true;
                else throw std::invalid_argument("--moe chunked|grouped");
            } else if (a == "--gr-ksplit-from") {
                gr_ks_from = std::stoi(next());
            } else if (a == "--batched-dense-from") {
                batched_from = std::stoi(next());
            } else if (a == "--grouped-from") {
                grouped_from = std::stoi(next());
            } else {
                throw std::invalid_argument("unknown arg " + a);
            }
        }
        const int maxT = *std::max_element(Ts.begin(), Ts.end());
        if (maxT > 64) throw std::invalid_argument("T <= 64");

        LayerSet layers[2] = {make_layer(1), make_layer(50000)};
        k::Nvfp4Experts experts[3] = {make_experts(11), make_experts(22), make_experts(33)};
        GrW final_gr                = make_gr(777);
        k::Fp8RowWeight lm_head     = make_fp8(dims::kVocab, dims::kHidden, 999);

        Ws ws{};
        const std::size_t T = std::size_t(maxT);
        ws.X        = alloc<float>(T * dims::kStreamHidden);
        ws.Xn       = alloc<__nv_bfloat16>(T * dims::kStreamHidden);
        ws.r        = alloc<__nv_bfloat16>(T * 384);
        ws.mix      = alloc<__nv_bfloat16>(T * dims::kHidden);
        ws.qkvz     = alloc<__nv_bfloat16>(T * dims::kGdnQkvzRows);
        ws.qkv      = alloc<__nv_bfloat16>(T * dims::kQsaQkvRows);
        ws.idx      = alloc<__nv_bfloat16>(T * dims::kIndexerRows);
        ws.normed   = alloc<__nv_bfloat16>(T * dims::kGdnValueDim);
        ws.attn     = alloc<__nv_bfloat16>(T * dims::kQsaAttnOut);
        ws.shared_h = alloc<__nv_bfloat16>(T * dims::kSharedInter);
        ws.inj      = alloc<float>(T * 4);
        ws.ab       = alloc<float>(T * 2 * dims::kGdnValueHeads);
        ws.router   = alloc<float>(T * dims::kRouterStride);
        ws.y_shared = alloc<float>(T * dims::kHidden);
        ws.logits   = alloc<float>(T * dims::kVocab);
        ws.lin_ws_bytes = std::size_t(64) << 20;
        ws.lin_ws       = alloc<std::uint8_t>(ws.lin_ws_bytes);
        ws.moe          = k::make_moe_decode_workspace(alloc<std::uint8_t>(k::moe_decode_workspace_bytes() + 256));
        void* gr_ks_ws = alloc<std::uint8_t>(k::gr_down_ksplit_workspace_bytes(64));
        CUDA_CHECK(cudaMemset(gr_ks_ws, 0, k::gr_down_ksplit_workspace_bytes(64)));
        const k::MoeGroupedWorkspace gws =
            k::make_moe_grouped_workspace(alloc<std::uint8_t>(k::moe_grouped_workspace_bytes()));
        fill_f32(ws.X, T * dims::kStreamHidden, 0.5f);
        fill_bf16(ws.mix, T * dims::kHidden, 5, 1.0f);
        fill_bf16(ws.normed, T * dims::kGdnValueDim, 6, 1.0f);
        fill_bf16(ws.attn, T * dims::kQsaAttnOut, 7, 1.0f);
        CUDA_CHECK(cudaMemset(ws.r, 0, T * 384 * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaDeviceSynchronize());

        k::CublasLtContext cublas;
        cudaStream_t s;
        CUDA_CHECK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
        Timer timer{s};

        std::mt19937 rng(1234);
        std::normal_distribution<float> nd(0.0f, 1.0f);

        for (const int Ti : Ts) {
            // Router logits per layer: uniform rows, or W-row groups around a shared base.
            std::vector<float> h_router(std::size_t(dims::kLayers) * Ti * dims::kRouterStride, 0.0f);
            for (int l = 0; l < dims::kLayers; ++l) {
                std::vector<float> base(dims::kExperts);
                for (int t = 0; t < Ti; ++t) {
                    if (route_w > 0 && t % route_w == 0)
                        for (auto& b : base) b = 2.0f * nd(rng);
                    float* row = &h_router[(std::size_t(l) * Ti + t) * dims::kRouterStride];
                    for (int e = 0; e < dims::kExperts; ++e)
                        row[e] = route_w > 0 ? base[e] + 0.6f * nd(rng) : nd(rng);
                }
            }
            // Distinct routed experts per layer (top-8 of each row), averaged over layers.
            double experts_avg = 0;
            for (int l = 0; l < dims::kLayers; ++l) {
                std::vector<char> used(dims::kExperts, 0);
                for (int t = 0; t < Ti; ++t) {
                    const float* row = &h_router[(std::size_t(l) * Ti + t) * dims::kRouterStride];
                    std::vector<int> ids(dims::kExperts);
                    for (int e = 0; e < dims::kExperts; ++e) ids[e] = e;
                    std::partial_sort(ids.begin(), ids.begin() + dims::kTopK, ids.end(),
                                      [&](int a, int b) { return row[a] > row[b]; });
                    for (int k = 0; k < dims::kTopK; ++k) used[ids[k]] = 1;
                }
                for (char u : used) experts_avg += u;
            }
            experts_avg /= dims::kLayers;
            float* d_router_all = alloc<float>(h_router.size());
            CUDA_CHECK(cudaMemcpy(d_router_all, h_router.data(), h_router.size() * sizeof(float),
                                  cudaMemcpyHostToDevice));

            auto dense = [&](const __nv_bfloat16* x, const k::Fp8RowWeight& w,
                             const k::LinearEpilogueParams& ep) {
                const k::Fp8LinearPath path =
                    w.n == dims::kVocab ? k::Fp8LinearPath::Auto : k::Fp8LinearPath::A16;
                k::linear_fp8(x, Ti, w, ep, ws.lin_ws, ws.lin_ws_bytes, s, path,
                              Ti >= batched_from && w.n != dims::kVocab);
            };
            auto dense16 = [&](const __nv_bfloat16* x, const k::Bf16Weight& w,
                               const k::LinearEpilogueParams& ep) {
                k::linear_bf16(x, Ti, w, ep, &cublas, ws.lin_ws, ws.lin_ws_bytes, s, Ti >= batched_from);
            };
            auto gr_read = [&](const GrW& g, const char* tag, bool inject) {
                timer.op(std::string(tag) + "_down", [&] {
                    if (Ti >= gr_ks_from) {
                        k::gr_norm(ws.X, Ti, g.hc_norm, nullptr, ws.Xn, nullptr, s, /*pdl=*/true,
                                   /*split=*/true);
                        k::gr_down_ksplit(ws.Xn, Ti, g.down.codes, g.down.scales, gr_ks_ws, ws.r, s,
                                          inject ? g.inject : nullptr, inject ? ws.inj : nullptr);
                    } else if (Ti <= k::kGrNormDownMaxTokens) {
                        k::gr_norm_down(ws.X, Ti, g.hc_norm, inject ? g.inject : nullptr,
                                        g.down.codes, g.down.scales, ws.Xn,
                                        inject ? ws.inj : nullptr, ws.r, s);
                    } else {
                        k::gr_norm(ws.X, Ti, g.hc_norm, inject ? g.inject : nullptr, ws.Xn,
                                   inject ? ws.inj : nullptr, s);
                        dense(ws.Xn, g.down, k::linear_silu_quarter(ws.r));
                    }
                });
                timer.op(std::string(tag) + "_up", [&] {
                    dense(ws.r, g.up, k::linear_gr_mix(ws.mix, ws.Xn));
                });
            };

            std::map<std::string, double> acc;
            double total_us = 0;
            cudaEvent_t t0, t1;
            CUDA_CHECK(cudaEventCreate(&t0));
            CUDA_CHECK(cudaEventCreate(&t1));
            for (int it = 0; it < iters + 1; ++it) {
                CUDA_CHECK(cudaEventRecord(t0, s));
                for (int l = 0; l < dims::kLayers; ++l) {
                    const LayerSet& L          = layers[l & 1];
                    const k::Nvfp4Experts& exp = experts[l % 3];
                    gr_read(L.attn_gr, "gr", true);
                    if (dims::is_qsa_layer(l)) {
                        timer.op("qsa_qkv", [&] { dense(ws.mix, L.qkv, k::linear_store_bf16(ws.qkv)); });
                        timer.op("qsa_idx_bf16", [&] { dense16(ws.mix, L.idx_qk, k::linear_store_bf16(ws.idx)); });
                        timer.op("qsa_o", [&] { dense(ws.attn, L.qsa_o, k::linear_gr_write(ws.X, ws.inj)); });
                    } else {
                        timer.op("gdn_qkvz", [&] { dense(ws.mix, L.qkvz, k::linear_store_bf16(ws.qkvz)); });
                        timer.op("gdn_ab_bf16", [&] { dense16(ws.mix, L.ab, k::linear_store_f32(ws.ab)); });
                        timer.op("gdn_out", [&] { dense(ws.normed, L.gdn_out, k::linear_gr_write(ws.X, ws.inj)); });
                    }
                    gr_read(L.mlp_gr, "gr", true);
                    // Router logits: the BF16 router GEMM runs for timing; the routing then reads
                    // the synthetic logits copied over its output.
                    timer.op("router_bf16", [&] { dense16(ws.mix, L.router, k::linear_store_f32(ws.router)); });
                    CUDA_CHECK(cudaMemcpyAsync(ws.router,
                                               d_router_all + std::size_t(l) * Ti * dims::kRouterStride,
                                               std::size_t(Ti) * dims::kRouterStride * sizeof(float),
                                               cudaMemcpyDeviceToDevice, s));
                    timer.op("shared", [&] {
                        dense(ws.mix, L.shared_gate_up, k::linear_swiglu(ws.shared_h));
                        dense(ws.shared_h, L.shared_down,
                              k::linear_shared_scale(ws.y_shared, ws.router + dims::kExperts,
                                                     dims::kRouterStride));
                    });
                    if (grouped && Ti >= grouped_from) {
                        timer.op("moe_route", [&] { k::moe_route_grouped(ws.router, dims::kRouterStride, Ti, gws, s); });
                        timer.op("moe_up", [&] { k::moe_up_grouped(ws.mix, Ti, exp, gws, s); });
                        timer.op("moe_down", [&] {
                            k::moe_down_combine_grouped(Ti, exp, gws, ws.y_shared, ws.inj, ws.X, true, s);
                        });
                    } else timer.op("moe_routed", [&] {
                        constexpr int kChunk = dims::kMaxStepTokens;
                        for (int r0 = 0; r0 < Ti; r0 += kChunk) {
                            const int M = std::min(kChunk, Ti - r0);
                            k::moe_route_decode(ws.router + std::size_t(r0) * dims::kRouterStride,
                                                dims::kRouterStride, M, ws.moe.idx, ws.moe.wts, s);
                            k::moe_up_decode(ws.mix + std::size_t(r0) * dims::kHidden, M, ws.moe.idx,
                                             exp, ws.moe.act, true, s);
                            k::moe_down_combine_decode(ws.moe.act, M, ws.moe.idx, ws.moe.wts, exp,
                                                       ws.y_shared + std::size_t(r0) * dims::kHidden,
                                                       ws.inj + std::size_t(r0) * 4,
                                                       ws.X + std::size_t(r0) * dims::kStreamHidden,
                                                       true, s);
                        }
                    });
                }
                gr_read(final_gr, "final_gr", false);
                timer.op("lm_head", [&] { dense(ws.mix, lm_head, k::linear_store_f32(ws.logits)); });
                CUDA_CHECK(cudaEventRecord(t1, s));
                std::map<std::string, double> one;
                timer.collect(one);
                float ms = 0;
                CUDA_CHECK(cudaEventElapsedTime(&ms, t0, t1));
                if (it == 0) continue;  // warmup
                total_us += double(ms) * 1e3;
                for (auto& [n, v] : one) acc[n] += v;
            }
            double sum = 0;
            for (auto& [n, v] : acc) sum += v / iters;
            std::printf("T=%d route=%s moe=%s: step %.0f us (stages %.0f us), %.1f us/row, %.1f experts/layer\n", Ti,
                        route_w ? ("seq:" + std::to_string(route_w)).c_str() : "uniform",
                        grouped && Ti >= grouped_from ? "grouped" : "chunked",
                        total_us / iters, sum, total_us / iters / Ti, experts_avg);
            for (auto& [n, v] : acc)
                std::printf("  %-14s %8.1f us/step  %5.1f%%\n", n.c_str(), v / iters,
                            100.0 * v / iters / sum);
            CUDA_CHECK(cudaEventDestroy(t0));
            CUDA_CHECK(cudaEventDestroy(t1));
        }
        CUDA_CHECK(cudaDeviceSynchronize());
        g_keep.clear();
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
}
