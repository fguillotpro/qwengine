#include "core/device.h"
#include "kernels/qsa/qsa.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <iostream>
#include <random>
#include <vector>

using namespace qwengine::kernels;

namespace {

void run_case(int ctx_len, int T, bool sparse) {
    constexpr int kQHeads = 16;
    constexpr int kKvHeads = 2;
    constexpr int kD = 256;
    constexpr int kQkvCols = 9216;  // 16*2*256 (q+gate) + 2*256 (k) + 2*256 (v)

    std::mt19937 rng(100 + ctx_len + T);
    std::normal_distribution<float> dist(0.0f, 0.7f);

    std::vector<__nv_bfloat16> h_k(std::size_t(ctx_len) * kKvHeads * kD);
    std::vector<__nv_bfloat16> h_v(std::size_t(ctx_len) * kKvHeads * kD);
    std::vector<__nv_bfloat16> h_q(std::size_t(T) * kQHeads * kD);
    std::vector<__nv_bfloat16> h_qkv(std::size_t(T) * kQkvCols, __float2bfloat16_rn(0.0f));
    for (auto& x : h_k) x = __float2bfloat16_rn(dist(rng));
    for (auto& x : h_v) x = __float2bfloat16_rn(dist(rng));
    for (auto& x : h_q) x = __float2bfloat16_rn(dist(rng));
    // Put gate = 0.5f in qkv (cols h*512 + 256 .. h*512 + 511)
    for (int t = 0; t < T; ++t) {
        for (int h = 0; h < kQHeads; ++h) {
            for (int d = 0; d < kD; ++d) {
                h_qkv[std::size_t(t) * kQkvCols + h * 512 + 256 + d] = __float2bfloat16_rn(0.5f);
            }
        }
    }

    std::vector<int32_t> h_all_pos(ctx_len);
    for (int i = 0; i < ctx_len; ++i) h_all_pos[i] = i;
    std::vector<int32_t> h_q_pos(T);
    for (int t = 0; t < T; ++t) h_q_pos[t] = ctx_len - T + t;

    std::vector<int32_t> h_sel(std::size_t(T) * 512, 0);
    std::vector<int32_t> h_cnt(T, 0);
    if (sparse) {
        const int blocks = (ctx_len - 16) / 4;
        for (int t = 0; t < T; ++t) {
            h_cnt[t] = std::min(512, blocks);
            for (int b = 0; b < h_cnt[t]; ++b) h_sel[std::size_t(t) * 512 + b] = b;
        }
    }

    const size_t bf16_bytes = qsa_kv_layer_bytes(QsaKvFormat::BF16, ctx_len);
    const size_t k4v4_bytes = qsa_kv_layer_bytes(QsaKvFormat::K4V4, ctx_len);
    const size_t ws_bytes   = qsa_attention_workspace_bytes(T);

    void *d_bf16_buf = nullptr, *d_k4v4_buf = nullptr, *d_ws = nullptr;
    __nv_bfloat16 *d_k = nullptr, *d_v = nullptr, *d_q = nullptr, *d_qkv = nullptr;
    __nv_bfloat16 *d_out_bf16 = nullptr, *d_out_k4v4 = nullptr;
    int32_t *d_all_pos = nullptr, *d_q_pos = nullptr, *d_sel = nullptr, *d_cnt = nullptr;

    CUDA_CHECK(cudaMalloc(&d_bf16_buf, bf16_bytes));
    CUDA_CHECK(cudaMalloc(&d_k4v4_buf, k4v4_bytes));
    CUDA_CHECK(cudaMalloc(&d_ws, std::max<size_t>(ws_bytes, 256)));
    CUDA_CHECK(cudaMalloc(&d_k, h_k.size() * 2));
    CUDA_CHECK(cudaMalloc(&d_v, h_v.size() * 2));
    CUDA_CHECK(cudaMalloc(&d_q, h_q.size() * 2));
    CUDA_CHECK(cudaMalloc(&d_qkv, h_qkv.size() * 2));
    CUDA_CHECK(cudaMalloc(&d_out_bf16, h_q.size() * 2));
    CUDA_CHECK(cudaMalloc(&d_out_k4v4, h_q.size() * 2));
    CUDA_CHECK(cudaMalloc(&d_all_pos, h_all_pos.size() * 4));
    CUDA_CHECK(cudaMalloc(&d_q_pos, h_q_pos.size() * 4));
    CUDA_CHECK(cudaMalloc(&d_sel, h_sel.size() * 4));
    CUDA_CHECK(cudaMalloc(&d_cnt, h_cnt.size() * 4));

    CUDA_CHECK(cudaMemcpy(d_k, h_k.data(), h_k.size() * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_v, h_v.data(), h_v.size() * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_q, h_q.data(), h_q.size() * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_qkv, h_qkv.data(), h_qkv.size() * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_all_pos, h_all_pos.data(), h_all_pos.size() * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_q_pos, h_q_pos.data(), h_q_pos.size() * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_sel, h_sel.data(), h_sel.size() * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_cnt, h_cnt.data(), h_cnt.size() * 4, cudaMemcpyHostToDevice));

    QsaKvCache c_bf16 = qsa_kv_cache_view(QsaKvFormat::BF16, d_bf16_buf, ctx_len);
    QsaKvCache c_k4v4 = qsa_kv_cache_view(QsaKvFormat::K4V4, d_k4v4_buf, ctx_len);

    qsa_kv_append(c_bf16, d_k, d_v, kKvHeads * kD, d_all_pos, ctx_len, nullptr);
    qsa_kv_append(c_k4v4, d_k, d_v, kKvHeads * kD, d_all_pos, ctx_len, nullptr);

    qsa_attention(c_bf16, d_q, d_qkv, d_q_pos, d_sel, d_cnt, T, d_ws, ws_bytes, d_out_bf16, nullptr);
    qsa_attention(c_k4v4, d_q, d_qkv, d_q_pos, d_sel, d_cnt, T, d_ws, ws_bytes, d_out_k4v4, nullptr);
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<__nv_bfloat16> h_ob(h_q.size()), h_o4(h_q.size());
    CUDA_CHECK(cudaMemcpy(h_ob.data(), d_out_bf16, h_ob.size() * 2, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_o4.data(), d_out_k4v4, h_o4.size() * 2, cudaMemcpyDeviceToHost));

    double err2 = 0.0, ref2 = 0.0;
    for (size_t i = 0; i < h_ob.size(); ++i) {
        const double rb = double(__bfloat162float(h_ob[i]));
        const double r4 = double(__bfloat162float(h_o4[i]));
        const double d  = r4 - rb;
        err2 += d * d;
        ref2 += rb * rb;
    }
    const double rel_rmse = std::sqrt(err2 / std::max(ref2, 1e-12));
    std::cout << "K4V4 ctx=" << ctx_len << " T=" << T << " sparse=" << sparse
              << " rel_rmse=" << rel_rmse
              << " bytes/tok=" << qsa_kv_bytes_per_token(QsaKvFormat::K4V4) << "\n";
    if (rel_rmse > 0.15 || std::isnan(rel_rmse)) {
        std::cerr << "FAIL: K4V4 rel_rmse too high!\n";
        std::exit(1);
    }

    CUDA_CHECK(cudaFree(d_bf16_buf));
    CUDA_CHECK(cudaFree(d_k4v4_buf));
    CUDA_CHECK(cudaFree(d_ws));
    CUDA_CHECK(cudaFree(d_k));
    CUDA_CHECK(cudaFree(d_v));
    CUDA_CHECK(cudaFree(d_q));
    CUDA_CHECK(cudaFree(d_qkv));
    CUDA_CHECK(cudaFree(d_out_bf16));
    CUDA_CHECK(cudaFree(d_out_k4v4));
    CUDA_CHECK(cudaFree(d_all_pos));
    CUDA_CHECK(cudaFree(d_q_pos));
    CUDA_CHECK(cudaFree(d_sel));
    CUDA_CHECK(cudaFree(d_cnt));
}

}  // namespace

int main() {
    run_case(128, 1, false);
    run_case(128, 6, false);
    run_case(128, 32, false);
    run_case(2560, 1, true);
    run_case(2560, 6, true);
    run_case(2560, 32, true);
    std::cout << "ALL K4V4 TESTS PASSED\n";
    return 0;
}
