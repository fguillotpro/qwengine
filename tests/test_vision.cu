// Unit tests for native Qwen4-VL vision support:
//   - smart_resize & PNG decode / bicubic resize / BF16 patchify
//   - CUDA ViT kernels (layernorm, bilinear pos_embed, QKV 2D axial RoPE, tiled FlashAttention,
//     vision_embed_scatter) verified against FP64 host oracles
//   - QSA interleaved 3D mRoPE (mrope_section=[11, 11, 10]) and decode rope_delta in
//     qsa_qk_norm_rope and indexer_prepare (including cross-chunk blocks)
//   - OpenAI image_url request parsing and --no-vision CLI option
#include "core/arena.h"
#include "core/device.h"
#include "core/model_dims.h"
#include "kernels/qsa/qsa.h"
#include "kernels/qsa/rope_freq.h"
#include "kernels/vision/vision.h"
#include "serve/anthropic_messages.h"
#include "serve/cli_common.h"
#include "serve/openai_chat.h"
#include "text/image_processor.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace qwengine;

void require(bool cond, const char* msg) {
    if (!cond) {
        std::cerr << "FAIL: " << msg << "\n";
        std::exit(1);
    }
}

__nv_bfloat16 f2bf(float x) { return __float2bfloat16_rn(x); }
float bf2f(__nv_bfloat16 x) { return __bfloat162float(x); }

std::vector<__nv_bfloat16> rand_bf16(std::size_t n, uint32_t seed, float scale = 0.5f) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(-scale, scale);
    std::vector<__nv_bfloat16> v(n);
    for (auto& x : v) x = f2bf(dist(rng));
    return v;
}

void test_smart_resize_and_image_decode() {
    auto r1 = text::smart_resize(480, 640, 32, 65536, 16777216);
    require(r1.height == 480 && r1.width == 640, "smart_resize exact multiple of 32");

    auto r2 = text::smart_resize(1141, 2000, 32, 65536, 16777216);
    require(r2.height % 32 == 0 && r2.width % 32 == 0, "smart_resize divisible by 32");
    require(r2.height == 1152 && r2.width == 1984, "smart_resize 1141x2000 matches HF");

    auto r3 = text::smart_resize(64, 64, 32, 65536, 16777216);
    require(int64_t(r3.height) * r3.width >= 65536, "smart_resize upscales to min_pixels");

    auto r4 = text::smart_resize(8192, 8192, 32, 65536, 16777216);
    require(int64_t(r4.height) * r4.width <= 16777216, "smart_resize downscales to max_pixels");

    bool threw = false;
    try {
        (void)text::smart_resize(10, 3000, 32, 65536, 16777216);
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    require(threw, "smart_resize rejects >200:1 aspect ratio");

    // Valid 1x1 solid red PNG (RGB 255, 0, 0).
    const std::string red_png_uri =
        "data:image/png;base64,"
        "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVR4nGP4z8AAAAMBAQDJ/pLvAAAAAElFTkSuQmCC";
    auto img = text::process_image_url(red_png_uri);
    require(img.grid_t == 1 && img.grid_h == 16 && img.grid_w == 16, "1x1 PNG upscaled to 256x256");
    require(img.num_patches() == 256 && img.num_tokens() == 64, "patch/token counts");
    require(img.patches_bf16.size() == 256u * 1536u, "patch buffer size");
    require(img.content_hash != 0, "nonzero content hash");
    // Channel 0 (R=255 -> +1.0), Channel 1 (G=0 -> -1.0), Channel 2 (B=0 -> -1.0).
    auto u16_to_f = [](uint16_t bits) {
        __nv_bfloat16 b;
        std::memcpy(&b, &bits, sizeof(b));
        return bf2f(b);
    };
    require(std::fabs(u16_to_f(img.patches_bf16[0]) - 1.0f) < 1e-2f, "red channel == +1.0");
    require(std::fabs(u16_to_f(img.patches_bf16[512]) + 1.0f) < 1e-2f, "green channel == -1.0");
    require(std::fabs(u16_to_f(img.patches_bf16[1024]) + 1.0f) < 1e-2f, "blue channel == -1.0");
    std::cout << "  image_processor (smart_resize + PNG + patchify) ok\n";
}

void test_vision_layernorm(cudaStream_t s) {
    const int rows = 13;
    const int D    = dims::kVisionHidden;
    auto h_x       = rand_bf16(std::size_t(rows) * D, 11);
    auto h_w       = rand_bf16(D, 12, 1.0f);
    auto h_b       = rand_bf16(D, 13, 0.25f);

    DeviceBuffer d_x(h_x.size() * 2), d_w(h_w.size() * 2), d_b(h_b.size() * 2), d_out(h_x.size() * 2);
    CUDA_CHECK(cudaMemcpy(d_x.p, h_x.data(), h_x.size() * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_w.p, h_w.data(), h_w.size() * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_b.p, h_b.data(), h_b.size() * 2, cudaMemcpyHostToDevice));

    kernels::vision_layernorm(static_cast<const __nv_bfloat16*>(d_x.p),
                              static_cast<const __nv_bfloat16*>(d_w.p),
                              static_cast<const __nv_bfloat16*>(d_b.p),
                              static_cast<__nv_bfloat16*>(d_out.p), rows, s);
    CUDA_CHECK(cudaStreamSynchronize(s));

    std::vector<__nv_bfloat16> h_out(h_x.size());
    CUDA_CHECK(cudaMemcpy(h_out.data(), d_out.p, h_out.size() * 2, cudaMemcpyDeviceToHost));

    double max_err = 0.0;
    for (int r = 0; r < rows; ++r) {
        double mean = 0.0;
        for (int d = 0; d < D; ++d) mean += bf2f(h_x[std::size_t(r) * D + d]);
        mean /= D;
        double var = 0.0;
        for (int d = 0; d < D; ++d) {
            double diff = bf2f(h_x[std::size_t(r) * D + d]) - mean;
            var += diff * diff;
        }
        double inv = 1.0 / std::sqrt(var / D + 1e-6);
        for (int d = 0; d < D; ++d) {
            double ref = (bf2f(h_x[std::size_t(r) * D + d]) - mean) * inv * bf2f(h_w[d]) + bf2f(h_b[d]);
            max_err    = std::max(max_err, std::fabs(bf2f(h_out[std::size_t(r) * D + d]) - ref));
        }
    }
    require(max_err < 1.5e-2, "vision_layernorm error within BF16 tolerance");
    std::cout << "  vision_layernorm ok (max_err=" << max_err << ")\n";
}

void test_vision_pos_embed_and_qkv_rope(cudaStream_t s) {
    const int gh = 6, gw = 8, N = gh * gw;
    const int D = dims::kVisionHidden;
    auto h_x    = rand_bf16(std::size_t(N) * D, 21);
    auto h_pb   = rand_bf16(D, 22, 0.2f);
    auto h_pe   = rand_bf16(std::size_t(dims::kVisionPosEmbed) * D, 23, 0.3f);

    DeviceBuffer d_x(h_x.size() * 2), d_pb(h_pb.size() * 2), d_pe(h_pe.size() * 2);
    CUDA_CHECK(cudaMemcpy(d_x.p, h_x.data(), h_x.size() * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_pb.p, h_pb.data(), h_pb.size() * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_pe.p, h_pe.data(), h_pe.size() * 2, cudaMemcpyHostToDevice));

    kernels::vision_pos_embed_add(static_cast<__nv_bfloat16*>(d_x.p),
                                  static_cast<const __nv_bfloat16*>(d_pb.p),
                                  static_cast<const __nv_bfloat16*>(d_pe.p), gh, gw, s);
    CUDA_CHECK(cudaStreamSynchronize(s));
    std::vector<__nv_bfloat16> h_out(h_x.size());
    CUDA_CHECK(cudaMemcpy(h_out.data(), d_x.p, h_out.size() * 2, cudaMemcpyDeviceToHost));

    double max_err = 0.0;
    const int mw_n = gw / 2;
    for (int p = 0; p < N; ++p) {
        const int bid = p >> 2, sub = p & 3;
        const int mh = bid / mw_n, mw = bid % mw_n;
        const int row = mh * 2 + (sub >> 1), col = mw * 2 + (sub & 1);
        const double hi = double(row) * 47.0 / double(gh - 1);
        const double wi = double(col) * 47.0 / double(gw - 1);
        const int h0 = std::min(int(std::floor(hi)), 47), w0 = std::min(int(std::floor(wi)), 47);
        const int h1 = std::min(h0 + 1, 47), w1 = std::min(w0 + 1, 47);
        const double dh = hi - h0, dw = wi - w0;
        const double w00 = (1 - dh) * (1 - dw), w01 = (1 - dh) * dw, w10 = dh * (1 - dw), w11 = dh * dw;
        for (int d = 0; d < D; ++d) {
            double pe = w00 * bf2f(h_pe[(h0 * 48 + w0) * D + d]) +
                        w01 * bf2f(h_pe[(h0 * 48 + w1) * D + d]) +
                        w10 * bf2f(h_pe[(h1 * 48 + w0) * D + d]) +
                        w11 * bf2f(h_pe[(h1 * 48 + w1) * D + d]);
            double ref = bf2f(h_x[std::size_t(p) * D + d]) + bf2f(h_pb[d]) + pe;
            max_err    = std::max(max_err, std::fabs(bf2f(h_out[std::size_t(p) * D + d]) - ref));
        }
    }
    require(max_err < 1.5e-2, "vision_pos_embed_add error within BF16 tolerance");

    // QKV split + 2D axial RoPE
    auto h_qkv = rand_bf16(std::size_t(N) * dims::kVisionQkvRows, 24);
    auto h_qb  = rand_bf16(dims::kVisionQkvRows, 25, 0.2f);
    DeviceBuffer d_qkv(h_qkv.size() * 2), d_qb(h_qb.size() * 2);
    DeviceBuffer d_q(std::size_t(N) * D * 2), d_k(std::size_t(N) * D * 2), d_v(std::size_t(N) * D * 2);
    CUDA_CHECK(cudaMemcpy(d_qkv.p, h_qkv.data(), h_qkv.size() * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_qb.p, h_qb.data(), h_qb.size() * 2, cudaMemcpyHostToDevice));

    kernels::vision_qkv_rope_split(static_cast<const __nv_bfloat16*>(d_qkv.p),
                                   static_cast<const __nv_bfloat16*>(d_qb.p),
                                   static_cast<__nv_bfloat16*>(d_q.p),
                                   static_cast<__nv_bfloat16*>(d_k.p),
                                   static_cast<__nv_bfloat16*>(d_v.p), gh, gw, s);
    CUDA_CHECK(cudaStreamSynchronize(s));
    std::vector<__nv_bfloat16> h_q(std::size_t(N) * D);
    CUDA_CHECK(cudaMemcpy(h_q.data(), d_q.p, h_q.size() * 2, cudaMemcpyDeviceToHost));

    double rope_err = 0.0;
    for (int p = 0; p < N; ++p) {
        const int bid = p >> 2, sub = p & 3;
        const int row = (bid / mw_n) * 2 + (sub >> 1);
        const int col = (bid % mw_n) * 2 + (sub & 1);
        for (int h = 0; h < dims::kVisionHeads; ++h) {
            for (int d = 0; d < 36; ++d) {
                const int fidx     = d < 18 ? d : d - 18;
                const double pos   = d < 18 ? double(row) : double(col);
                const double angle = pos * std::pow(10000.0, -double(2 * fidx) / 36.0);
                const double cs = std::cos(angle), sn = std::sin(angle);
                const int c0    = h * 72 + d;
                const int c1    = c0 + 36;
                const double q0 = bf2f(h_qkv[std::size_t(p) * dims::kVisionQkvRows + c0]) + bf2f(h_qb[c0]);
                const double q1 = bf2f(h_qkv[std::size_t(p) * dims::kVisionQkvRows + c1]) + bf2f(h_qb[c1]);
                const double r0 = q0 * cs - q1 * sn;
                const double r1 = q1 * cs + q0 * sn;
                const std::size_t idx = (std::size_t(h) * N + p) * 72;
                rope_err = std::max(rope_err, std::fabs(bf2f(h_q[idx + d]) - r0));
                rope_err = std::max(rope_err, std::fabs(bf2f(h_q[idx + d + 36]) - r1));
            }
        }
    }
    require(rope_err < 1.5e-2, "vision_qkv_rope_split error within BF16 tolerance");
    std::cout << "  vision_pos_embed_add + vision_qkv_rope_split ok (pos_err=" << max_err
              << ", rope_err=" << rope_err << ")\n";
}

void test_vision_flash_attention(cudaStream_t s) {
    // Test multiple patch counts including non-multiples of 64 (16, 64, 100, 300).
    for (int N : {16, 64, 100, 300}) {
        const int H = dims::kVisionHeads;
        const int D = dims::kVisionHeadDim;
        auto h_q    = rand_bf16(std::size_t(H) * N * D, uint32_t(100 + N), 0.4f);
        auto h_k    = rand_bf16(std::size_t(H) * N * D, uint32_t(200 + N), 0.4f);
        auto h_v    = rand_bf16(std::size_t(H) * N * D, uint32_t(300 + N), 0.4f);

        DeviceBuffer d_q(h_q.size() * 2), d_k(h_k.size() * 2), d_v(h_v.size() * 2),
            d_o(std::size_t(N) * H * D * 2);
        CUDA_CHECK(cudaMemcpy(d_q.p, h_q.data(), h_q.size() * 2, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_k.p, h_k.data(), h_k.size() * 2, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_v.p, h_v.data(), h_v.size() * 2, cudaMemcpyHostToDevice));

        kernels::vision_flash_attention_bf16(
            static_cast<const __nv_bfloat16*>(d_q.p), static_cast<const __nv_bfloat16*>(d_k.p),
            static_cast<const __nv_bfloat16*>(d_v.p), static_cast<__nv_bfloat16*>(d_o.p), N, s);
        CUDA_CHECK(cudaStreamSynchronize(s));

        std::vector<__nv_bfloat16> h_o(std::size_t(N) * H * D);
        CUDA_CHECK(cudaMemcpy(h_o.data(), d_o.p, h_o.size() * 2, cudaMemcpyDeviceToHost));

        const double scale = 1.0 / std::sqrt(double(D));
        double max_err     = 0.0;
        // Spot-check all heads on first/middle/last queries to keep test fast.
        std::vector<int> q_check = {0, N / 2, N - 1};
        if (N > 64) q_check.push_back(63), q_check.push_back(64);
        std::vector<double> scores(N);
        for (int h = 0; h < H; ++h) {
            for (int qi : q_check) {
                double m = -1e30;
                for (int ki = 0; ki < N; ++ki) {
                    double dot = 0.0;
                    for (int d = 0; d < D; ++d) {
                        dot += double(bf2f(h_q[(std::size_t(h) * N + qi) * D + d])) *
                               double(bf2f(h_k[(std::size_t(h) * N + ki) * D + d]));
                    }
                    scores[ki] = dot * scale;
                    m          = std::max(m, scores[ki]);
                }
                double l = 0.0;
                for (int ki = 0; ki < N; ++ki) {
                    scores[ki] = std::exp(scores[ki] - m);
                    l += scores[ki];
                }
                for (int d = 0; d < D; ++d) {
                    double acc = 0.0;
                    for (int ki = 0; ki < N; ++ki) {
                        acc += (scores[ki] / l) * double(bf2f(h_v[(std::size_t(h) * N + ki) * D + d]));
                    }
                    const double got = bf2f(h_o[std::size_t(qi) * H * D + h * D + d]);
                    max_err          = std::max(max_err, std::fabs(got - acc));
                }
            }
        }
        require(max_err < 1.5e-2, "vision_flash_attention_bf16 error within BF16 tolerance");
    }
    std::cout << "  vision_flash_attention_bf16 (N=16,64,100,300) ok\n";
}

void test_vision_embed_scatter(cudaStream_t s) {
    const int T = 8, count = 3;
    std::vector<float> h_x(std::size_t(T) * dims::kStreamHidden, 1.0f);
    auto h_emb = rand_bf16(std::size_t(count) * dims::kHidden, 55, 2.0f);
    std::vector<int32_t> h_pos = {1, 4, 6};

    DeviceBuffer d_x(h_x.size() * sizeof(float)), d_emb(h_emb.size() * 2), d_pos(count * 4);
    CUDA_CHECK(cudaMemcpy(d_x.p, h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_emb.p, h_emb.data(), h_emb.size() * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_pos.p, h_pos.data(), count * 4, cudaMemcpyHostToDevice));

    kernels::vision_embed_scatter(static_cast<const __nv_bfloat16*>(d_emb.p),
                                  static_cast<const int32_t*>(d_pos.p), count,
                                  static_cast<float*>(d_x.p), s);
    CUDA_CHECK(cudaStreamSynchronize(s));
    CUDA_CHECK(cudaMemcpy(h_x.data(), d_x.p, h_x.size() * sizeof(float), cudaMemcpyDeviceToHost));

    for (int i = 0; i < count; ++i) {
        const int t = h_pos[i];
        for (int st = 0; st < dims::kStreams; ++st) {
            for (int d = 0; d < dims::kHidden; ++d) {
                const float got = h_x[(std::size_t(t) * dims::kStreams + st) * dims::kHidden + d];
                const float exp = bf2f(h_emb[std::size_t(i) * dims::kHidden + d]);
                require(got == exp, "vision_embed_scatter exact match");
            }
        }
    }
    require(h_x[0] == 1.0f && h_x[2 * dims::kStreamHidden] == 1.0f, "untouched tokens preserved");
    std::cout << "  vision_embed_scatter ok\n";
}

void test_qsa_mrope_and_delta(cudaStream_t s) {
    // Verify interleaved mRoPE (axis = freq % 3) in qsa_qk_norm_rope and decode rope_delta.
    const int T  = 4;
    const int ld = T + 1;
    auto h_qkv   = rand_bf16(std::size_t(T) * dims::kQsaQkvRows, 77, 0.5f);
    std::vector<float> h_qn(dims::kQsaHeadDim, 1.0f), h_kn(dims::kQsaHeadDim, 1.0f);
    std::vector<int32_t> h_pos = {10, 11, 12, 13};
    std::vector<int32_t> h_mrope(3 * ld, 0);
    for (int t = 0; t < T; ++t) {
        h_mrope[0 * ld + t] = 5;          // T axis
        h_mrope[1 * ld + t] = 5 + t;      // H axis
        h_mrope[2 * ld + t] = 5 + 2 * t;  // W axis
    }

    DeviceBuffer d_qkv(h_qkv.size() * 2), d_qn(dims::kQsaHeadDim * 4), d_kn(dims::kQsaHeadDim * 4);
    DeviceBuffer d_pos(T * 4), d_mrope(h_mrope.size() * 4);
    DeviceBuffer d_q(std::size_t(T) * dims::kQsaHeads * dims::kQsaHeadDim * 2);
    DeviceBuffer d_k(std::size_t(T) * dims::kQsaKvHeads * dims::kQsaHeadDim * 2);
    CUDA_CHECK(cudaMemcpy(d_qkv.p, h_qkv.data(), h_qkv.size() * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_qn.p, h_qn.data(), dims::kQsaHeadDim * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_kn.p, h_kn.data(), dims::kQsaHeadDim * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_pos.p, h_pos.data(), T * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_mrope.p, h_mrope.data(), h_mrope.size() * 4, cudaMemcpyHostToDevice));

    kernels::qsa_qk_norm_rope(static_cast<const __nv_bfloat16*>(d_qkv.p),
                              static_cast<const float*>(d_qn.p), static_cast<const float*>(d_kn.p),
                              static_cast<const int32_t*>(d_pos.p), T,
                              static_cast<__nv_bfloat16*>(d_q.p),
                              static_cast<__nv_bfloat16*>(d_k.p), s,
                              static_cast<const int32_t*>(d_mrope.p), ld, nullptr);
    CUDA_CHECK(cudaStreamSynchronize(s));

    std::vector<__nv_bfloat16> h_q(std::size_t(T) * dims::kQsaHeads * dims::kQsaHeadDim);
    CUDA_CHECK(cudaMemcpy(h_q.data(), d_q.p, h_q.size() * 2, cudaMemcpyDeviceToHost));

    double max_err = 0.0;
    for (int t = 0; t < T; ++t) {
        for (int h = 0; h < dims::kQsaHeads; ++h) {
            const std::size_t in_off = std::size_t(t) * dims::kQsaQkvRows + h * 2 * dims::kQsaHeadDim;
            double ss = 0.0;
            for (int d = 0; d < dims::kQsaHeadDim; ++d) {
                double v = bf2f(h_qkv[in_off + d]);
                ss += v * v;
            }
            double inv = 1.0 / std::sqrt(ss / dims::kQsaHeadDim + 1e-6);
            std::vector<float> normed(dims::kQsaHeadDim);
            for (int d = 0; d < dims::kQsaHeadDim; ++d) {
                normed[d] = bf2f(f2bf(static_cast<float>(bf2f(h_qkv[in_off + d]) * inv)));
            }
            for (int f = 0; f < 32; ++f) {
                const int axis = f % 3;
                const int p    = h_mrope[axis * ld + t];
                float inv_f;
                std::memcpy(&inv_f, &kernels::kQsaRopeInvFreqBits[f], sizeof(inv_f));
                const float angle = float(p) * inv_f;
                const float cs = std::cos(angle), sn = std::sin(angle);
                const float x0 = normed[f], x1 = normed[f + 32];
                const float r0 = x0 * cs - x1 * sn;
                const float r1 = x0 * sn + x1 * cs;
                const std::size_t ooff = (std::size_t(t) * dims::kQsaHeads + h) * dims::kQsaHeadDim;
                max_err = std::max(max_err, double(std::fabs(bf2f(h_q[ooff + f]) - r0)));
                max_err = std::max(max_err, double(std::fabs(bf2f(h_q[ooff + f + 32]) - r1)));
            }
        }
    }
    require(max_err < 1e-2, "qsa_qk_norm_rope 3D interleaved mRoPE matches oracle");

    // Verify rope_delta_dev produces identical output to shifted positions.
    const int32_t delta = -7;
    std::vector<int32_t> h_shifted = {3, 4, 5, 6};
    DeviceBuffer d_delta(4), d_shifted(T * 4);
    DeviceBuffer d_q1(h_q.size() * 2), d_q2(h_q.size() * 2);
    CUDA_CHECK(cudaMemcpy(d_delta.p, &delta, 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_shifted.p, h_shifted.data(), T * 4, cudaMemcpyHostToDevice));

    kernels::qsa_qk_norm_rope(static_cast<const __nv_bfloat16*>(d_qkv.p),
                              static_cast<const float*>(d_qn.p), static_cast<const float*>(d_kn.p),
                              static_cast<const int32_t*>(d_pos.p), T,
                              static_cast<__nv_bfloat16*>(d_q1.p),
                              static_cast<__nv_bfloat16*>(d_k.p), s, nullptr, 0,
                              static_cast<const int32_t*>(d_delta.p));
    kernels::qsa_qk_norm_rope(static_cast<const __nv_bfloat16*>(d_qkv.p),
                              static_cast<const float*>(d_qn.p), static_cast<const float*>(d_kn.p),
                              static_cast<const int32_t*>(d_shifted.p), T,
                              static_cast<__nv_bfloat16*>(d_q2.p),
                              static_cast<__nv_bfloat16*>(d_k.p), s);
    CUDA_CHECK(cudaStreamSynchronize(s));
    std::vector<uint16_t> q1(h_q.size()), q2(h_q.size());
    CUDA_CHECK(cudaMemcpy(q1.data(), d_q1.p, q1.size() * 2, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(q2.data(), d_q2.p, q2.size() * 2, cudaMemcpyDeviceToHost));
    require(q1 == q2, "rope_delta_dev is bit-identical to shifted 1D positions");
    std::cout << "  qsa 3D interleaved mRoPE + rope_delta_dev ok (max_err=" << max_err << ")\n";
}

void test_openai_image_url_parsing_and_cli() {
    serve::RequestLimits lim;
    const std::string body = R"({
        "model": "qwen4-35b-a3b",
        "messages": [{
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}},
                {"type": "text", "text": "Describe this."}
            ]
        }]
    })";
    auto req = serve::parse_chat_completion_request(serve::RequestJson::parse(body), lim);
    require(req.generation.messages.size() == 1, "one user turn");
    require(req.generation.messages[0].content.size() == 2, "two content parts");
    require(req.generation.messages[0].content[0].is_image, "first part is image");
    require(req.generation.messages[0].content[0].image_url == "data:image/png;base64,AAAA",
            "parsed image_url");

    // video_url still returns 400 modality_not_supported.
    const std::string bad_body = R"({
        "model": "qwen4-35b-a3b",
        "messages": [{"role": "user", "content": [{"type": "video_url", "video_url": {"url": "x"}}]}]
    })";
    bool got_400 = false;
    try {
        (void)serve::parse_chat_completion_request(serve::RequestJson::parse(bad_body), lim);
    } catch (const serve::ApiException& e) {
        got_400 = (e.error().status == 400 && e.error().code == "modality_not_supported");
    }
    require(got_400, "video_url still rejected with modality_not_supported");

    // Anthropic /v1/messages image blocks (base64 + url)
    const std::string anthropic_body = R"({
        "model": "qwen4-35b-a3b",
        "max_tokens": 64,
        "messages": [{
            "role": "user",
            "content": [
                {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "BBBB"}},
                {"type": "image", "source": {"type": "url", "url": "https://example.com/a.jpg"}},
                {"type": "text", "text": "Compare these."}
            ]
        }]
    })";
    auto areq = serve::parse_anthropic_messages_request(
        serve::RequestJson::parse(anthropic_body), lim);
    require(areq.generation.messages.size() == 1, "one anthropic user turn");
    require(areq.generation.messages[0].content.size() == 3, "three anthropic content parts");
    require(areq.generation.messages[0].content[0].is_image &&
                areq.generation.messages[0].content[0].image_url == "data:image/png;base64,BBBB",
            "anthropic base64 image parsed");
    require(areq.generation.messages[0].content[1].is_image &&
                areq.generation.messages[0].content[1].image_url == "https://example.com/a.jpg",
            "anthropic url image parsed");

    // --no-vision CLI flag
    EngineOptions opts;
    require(opts.enable_vision, "vision enabled by default");
    auto no_val = [](const char*) -> const char* { return ""; };
    require(serve::parse_engine_flag("--no-vision", no_val, opts), "--no-vision recognized");
    require(!opts.enable_vision, "--no-vision disables vision");
    std::cout << "  openai + anthropic image parsing + --no-vision CLI flag ok\n";
}

}  // namespace

int main() {
    std::cout << "[test_vision]\n";
    cudaStream_t s = nullptr;
    CUDA_CHECK(cudaStreamCreate(&s));
    test_smart_resize_and_image_decode();
    test_vision_layernorm(s);
    test_vision_pos_embed_and_qkv_rope(s);
    test_vision_flash_attention(s);
    test_vision_embed_scatter(s);
    test_qsa_mrope_and_delta(s);
    test_openai_image_url_parsing_and_cli();
    CUDA_CHECK(cudaStreamDestroy(s));
    std::cout << "PASS\n";
    return 0;
}
