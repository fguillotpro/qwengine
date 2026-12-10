// qwengine-fast: draft_shaped_sample (drafter proposal shaping) against a CPU oracle.
//   1. scale 1 / cut 1 reproduces the unshaped softmax and the old inverse-CDF pick.
//   2. cut < 1 keeps the shortest highest-probability set reaching the cut (ties: lower index),
//      renormalised, zeros elsewhere.
//   3. the pick never lands on a zero-probability candidate (u up to 1 - 2^-24).
//   4. on an even u grid the pick frequencies equal the shaped probabilities.
#include "kernels/head/sampling_device.cuh"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

namespace k = qwengine::kernels;
constexpr int kN = 16;

__global__ void shape_kernel(const float* scores, const float* u, int cases, float temperature,
                             float scale, float cut, float* probs_out, int* pick_out) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= cases) return;
    float probs[kN];
    pick_out[i] = k::draft_shaped_sample<kN>(scores + i * kN, temperature, scale, cut, u[i], probs);
    for (int c = 0; c < kN; ++c) probs_out[i * kN + c] = probs[c];
}

static std::vector<double> oracle(const float* s, double t, double cut) {
    std::vector<double> p(kN);
    const double mx = *std::max_element(s, s + kN);
    double z = 0;
    for (int c = 0; c < kN; ++c) z += p[c] = std::exp((s[c] - mx) / t);
    for (auto& v : p) v /= z;
    if (cut >= 1.0) return p;
    std::vector<int> order(kN);
    for (int c = 0; c < kN; ++c) order[c] = c;
    std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return p[a] > p[b]; });
    std::vector<double> out(kN, 0.0);
    double mass = 0;
    for (int k2 = 0; k2 < kN && mass < cut; ++k2) mass += out[order[k2]] = p[order[k2]];
    for (auto& v : out) v /= mass;
    return out;
}

struct Run {
    std::vector<float> probs;
    std::vector<int> pick;
};

static Run launch(const std::vector<float>& scores, const std::vector<float>& u, float t,
                  float scale, float cut) {
    const int n = static_cast<int>(u.size());
    float *ds, *du, *dp;
    int* dk;
    cudaMalloc(&ds, scores.size() * 4);
    cudaMalloc(&du, u.size() * 4);
    cudaMalloc(&dp, std::size_t(n) * kN * 4);
    cudaMalloc(&dk, std::size_t(n) * 4);
    cudaMemcpy(ds, scores.data(), scores.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(du, u.data(), u.size() * 4, cudaMemcpyHostToDevice);
    shape_kernel<<<(n + 127) / 128, 128>>>(ds, du, n, t, scale, cut, dp, dk);
    Run r{std::vector<float>(std::size_t(n) * kN), std::vector<int>(n)};
    cudaMemcpy(r.probs.data(), dp, r.probs.size() * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(r.pick.data(), dk, r.pick.size() * 4, cudaMemcpyDeviceToHost);
    cudaFree(ds), cudaFree(du), cudaFree(dp), cudaFree(dk);
    return r;
}

static int check_cases(float scale, float cut) {
    std::mt19937 rng(7);
    std::normal_distribution<float> g(0.f, 3.f);
    std::uniform_real_distribution<float> uu(0.f, 1.f);
    const int cases = 4096;
    std::vector<float> scores(std::size_t(cases) * kN), u(cases);
    for (int i = 0; i < cases; ++i) {
        for (int c = 0; c < kN; ++c) scores[i * kN + c] = g(rng);
        if (i % 4 == 1) scores[i * kN + 3] = scores[i * kN + 5];  // ties
        if (i % 4 == 2) scores[i * kN + 7] = -1e4f;               // underflowing candidate
        u[i] = i % 64 == 0 ? 1.f - 1.f / 16777216.f : uu(rng);
    }
    const Run r = launch(scores, u, 1.0f, scale, cut);
    int bad = 0;
    for (int i = 0; i < cases; ++i) {
        const auto want = oracle(&scores[i * kN], scale, cut);
        double cdf = 0;
        int want_pick = -1;
        for (int c = 0; c < kN; ++c) {
            if (std::fabs(r.probs[i * kN + c] - want[c]) > 2e-5 + 1e-4 * want[c]) ++bad;
            if (want[c] > 0) {
                want_pick = c;
                cdf += want[c];
                if (u[i] < cdf) break;
            }
        }
        if (r.probs[i * kN + r.pick[i]] <= 0.f) ++bad;
        if (r.pick[i] != want_pick && std::fabs(cdf - u[i]) > 1e-5) ++bad;
    }
    std::printf("scale %.2f cut %.2f: %d mismatches over %d cases\n", scale, cut, bad, cases);
    return bad;
}

static int check_frequencies() {
    const float s[kN] = {3, 2.5f, 2, 1.9f, 1, 0.5f, 0, -1, -1, -2, -3, -4, -5, -6, -7, -8};
    const int grid = 1 << 16;
    std::vector<float> scores(std::size_t(grid) * kN), u(grid);
    for (int i = 0; i < grid; ++i) {
        std::copy(s, s + kN, scores.begin() + std::size_t(i) * kN);
        u[i] = (i + 0.5f) / grid;
    }
    const Run r = launch(scores, u, 1.0f, 0.6f, 0.9f);
    const auto want = oracle(s, 0.6, 0.9);
    std::vector<int> hits(kN, 0);
    for (int p : r.pick) ++hits[p];
    int bad = 0;
    for (int c = 0; c < kN; ++c) {
        if (std::fabs(double(hits[c]) / grid - want[c]) > 2.0 / grid + 1e-5) ++bad;
    }
    std::printf("frequencies (0.6/0.9) on a %d-point u grid: %d mismatches\n", grid, bad);
    return bad;
}

int main() {
    int bad = check_cases(1.0f, 1.0f) + check_cases(0.6f, 0.9f) + check_cases(0.5f, 0.7f) +
              check_cases(1.0f, 0.95f) + check_frequencies();
    std::printf(bad ? "FAIL\n" : "PASS\n");
    return bad ? 1 : 0;
}
