// Continuous batching, stages 2A/2B: every batched (multi-sequence) kernel must reproduce, bit for bit,
// independent single-sequence calls of the 2.1 kernels on the same inputs and the same per-slot
// state. Each test keeps two ModelStates per slot: `bat` is driven through BatchStateViews and the
// batched entry points, `ref` through the unchanged single-sequence API (one call per sequence,
// T = W). Outputs and the complete per-slot state are compared byte for byte after every step.
#include "core/arena.h"
#include "core/device.h"
#include "core/model_dims.h"
#include "kernels/common/batch.h"
#include "kernels/dflash/dflash.h"
#include "kernels/gdn/gdn.h"
#include "kernels/head/head.h"
#include "kernels/linear/linear.h"
#include "kernels/ple/ple.h"
#include "kernels/qsa/qsa.h"
#include "model/batch_state.h"
#include "model/state.h"
#include "model/step_kernels.h"
#include "model/workspace.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

namespace {

using namespace qwengine;
using namespace qwengine::kernels;
using bf16 = __nv_bfloat16;

constexpr int kSlots   = 4;   // sequence slots (one ModelState pair each)
constexpr int kPad     = -1;  // padding entry marker in the step tables below
constexpr int kMaxSeqs = 8;   // descriptor entries per step (active + padding)
constexpr int kMaxRows = kMaxSeqs * kMaxBatchWidth;

int g_checks   = 0;
int g_failures = 0;
unsigned long long* g_diff = nullptr;  // device [2]: mismatch count, first mismatching byte

void check(bool ok, const std::string& what) {
    ++g_checks;
    if (!ok) {
        ++g_failures;
        std::fprintf(stderr, "FAIL %s\n", what.c_str());
    }
}

template <typename T>
T* as(const DeviceBuffer& b) {
    return static_cast<T*>(b.p);
}

// ---------------------------------------------------------------------------------------------
// Device helpers: deterministic uniform fills and byte comparisons.
// ---------------------------------------------------------------------------------------------
__device__ __forceinline__ std::uint32_t mix64(std::uint64_t x) {
    x ^= x >> 33;
    x *= 0xff51afd7ed558ccdULL;
    x ^= x >> 33;
    x *= 0xc4ceb9fe1a85ec53ULL;
    x ^= x >> 33;
    return static_cast<std::uint32_t>(x);
}

template <typename T>
__global__ void fill_uniform_kernel(T* p, std::size_t n, std::uint64_t seed, float lo, float hi) {
    const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
    for (std::size_t i = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x; i < n;
         i += stride) {
        const float u = static_cast<float>(mix64(seed * 0x9E3779B97F4A7C15ULL + i) >> 8) *
                        (1.0f / 16777216.0f);
        const float v = lo + (hi - lo) * u;
        if constexpr (std::is_same_v<T, float>) {
            p[i] = v;
        } else {
            p[i] = __float2bfloat16_rn(v);
        }
    }
}

template <typename T>
void fill(T* p, std::size_t n, std::uint64_t seed, float lo, float hi, cudaStream_t s) {
    fill_uniform_kernel<T><<<512, 256, 0, s>>>(p, n, seed, lo, hi);
    CUDA_CHECK(cudaGetLastError());
}

__global__ void diff_kernel(const std::uint8_t* a, const std::uint8_t* b, std::size_t n,
                            unsigned long long* out) {
    const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
    for (std::size_t i = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x; i < n;
         i += stride) {
        const bool bad = b != nullptr ? a[i] != b[i] : a[i] != 0;
        if (bad) {
            atomicAdd(&out[0], 1ULL);
            atomicMin(&out[1], static_cast<unsigned long long>(i));
        }
    }
}

// Paged KV plane compare: `unit` bytes per (token, KV head), [page][2][64][unit]; only tokens
// [0, tokens) are compared (later pages and page tails are never written).
__global__ void diff_kv_kernel(const std::uint8_t* a, const std::uint8_t* b, std::size_t unit,
                               std::int32_t tokens, std::size_t n, unsigned long long* out) {
    const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
    for (std::size_t i = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x; i < n;
         i += stride) {
        const std::size_t u    = i / unit;
        const std::size_t page = u / (2 * kQsaKvPageTokens);
        const std::size_t tok  = page * kQsaKvPageTokens + u % kQsaKvPageTokens;
        if (tok < static_cast<std::size_t>(tokens) && a[i] != b[i]) {
            atomicAdd(&out[0], 1ULL);
            atomicMin(&out[1], static_cast<unsigned long long>(i));
        }
    }
}

std::string diff_message(const std::string& what, const unsigned long long* d, std::size_t bytes) {
    return what + ": " + std::to_string(d[0]) + " of " + std::to_string(bytes) +
           " bytes differ (first at byte " + std::to_string(d[1]) + ")";
}

void run_diff(const void* a, const void* b, std::size_t bytes, unsigned long long* d,
              cudaStream_t s) {
    const unsigned long long init[2] = {0ULL, ~0ULL};
    CUDA_CHECK(cudaMemcpyAsync(g_diff, init, sizeof(init), cudaMemcpyHostToDevice, s));
    if (bytes > 0) {
        diff_kernel<<<1024, 256, 0, s>>>(static_cast<const std::uint8_t*>(a),
                                         static_cast<const std::uint8_t*>(b), bytes, g_diff);
        CUDA_CHECK(cudaGetLastError());
    }
    CUDA_CHECK(cudaMemcpyAsync(d, g_diff, 2 * sizeof(unsigned long long), cudaMemcpyDeviceToHost, s));
    CUDA_CHECK(cudaStreamSynchronize(s));
}

void expect_equal(const void* a, const void* b, std::size_t bytes, const std::string& what,
                  cudaStream_t s) {
    unsigned long long d[2];
    run_diff(a, b, bytes, d, s);
    check(d[0] == 0, diff_message(what, d, bytes));
}

void expect_zero(const void* a, std::size_t bytes, const std::string& what, cudaStream_t s) {
    unsigned long long d[2];
    run_diff(a, nullptr, bytes, d, s);
    check(d[0] == 0, diff_message(what + " (expected zeros)", d, bytes));
}

template <typename T>
void upload(void* dst, const std::vector<T>& v, cudaStream_t s) {
    CUDA_CHECK(cudaMemcpyAsync(dst, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice, s));
    CUDA_CHECK(cudaStreamSynchronize(s));
}

template <typename T>
std::vector<T> download(const void* src, std::size_t count, cudaStream_t s) {
    std::vector<T> v(count);
    CUDA_CHECK(cudaStreamSynchronize(s));
    CUDA_CHECK(cudaMemcpy(v.data(), src, count * sizeof(T), cudaMemcpyDeviceToHost));
    return v;
}

// ---------------------------------------------------------------------------------------------
// Slot states.
// ---------------------------------------------------------------------------------------------
struct SlotStates {
    std::vector<std::unique_ptr<model::ModelState>> bat;
    std::vector<std::unique_ptr<model::ModelState>> ref;

    SlotStates(QsaKvFormat format, cudaStream_t s, IdxKeys idx_keys = IdxKeys::BF16) {
        model::StateOptions opt;
        opt.max_context = 8192;  // > 4096: VMM-backed, 4096 tokens mapped at first
        opt.kv_format   = format;
        opt.idx_keys    = idx_keys;
        opt.has_mtp     = true;
        for (int i = 0; i < kSlots; ++i) {
            bat.push_back(std::make_unique<model::ModelState>(opt));
            ref.push_back(std::make_unique<model::ModelState>(opt));
            bat.back()->reset(s);
            ref.back()->reset(s);
        }
    }

    // Table slots 0..3 plus a null slot 4 (must stay a zero view).
    [[nodiscard]] std::vector<const model::ModelState*> table() const {
        std::vector<const model::ModelState*> t;
        for (const auto& st : bat) t.push_back(st.get());
        t.push_back(nullptr);
        return t;
    }
};

struct Entry {
    int slot;   // kPad for a padding entry
    int valid;  // rows a caller would commit at most (all W rows are processed)
};

// Descriptor for one step: active entries get their slot's position/rope delta; padding entries
// point at an active slot so that any stray state access would show up in the comparisons.
std::vector<BatchSeq> make_seqs(const std::vector<int>& slots, int W, const int* position,
                                const int* rope_delta) {
    int pad_slot = 0;
    for (int sl : slots) {
        if (sl != kPad) {
            pad_slot = sl;
            break;
        }
    }
    std::vector<BatchSeq> seqs;
    for (std::size_t b = 0; b < slots.size(); ++b) {
        const int sl = slots[b];
        if (sl == kPad) {
            seqs.push_back({pad_slot, 12345, 77, 0});
        } else {
            // One entry per step reports valid < W (rows past it behave as rejected drafts).
            const int valid = (b == 1 && W > 1) ? W - 1 : W;
            seqs.push_back({sl, position != nullptr ? position[sl] : 0,
                            rope_delta != nullptr ? rope_delta[sl] : 0, valid});
        }
    }
    return seqs;
}

// ---------------------------------------------------------------------------------------------
// (a) BatchStateViews: tables mirror the slots' ModelState pointers and survive VMM growth.
// ---------------------------------------------------------------------------------------------
bool same_qsa(const QsaSlotView& a, const QsaSlotView& b) {
    return std::memcmp(&a, &b, sizeof(QsaSlotView)) == 0;
}
bool same_gdn(const GdnSlotView& a, const GdnSlotView& b) {
    return std::memcmp(&a, &b, sizeof(GdnSlotView)) == 0;
}

void test_state_views(SlotStates& st, const model::BatchStateViews& views, cudaStream_t s) {
    const int n = views.slot_count();
    check(n == kSlots + 1, "views: slot_count");
    check(views.num_qsa_caches() == st.bat[0]->num_qsa_caches(), "views: num_qsa_caches");
    check(views.num_loop_passes() == 1, "views: num_loop_passes");
    check(views.kv_format() == st.bat[0]->kv_format(), "views: kv_format");
    check(views.max_blocks() == st.bat[0]->max_blocks() && views.max_blocks() == 2048,
          "views: max_blocks");

    const auto dev_qsa = download<QsaSlotView>(views.qsa(0), std::size_t(views.num_qsa_caches()) * n, s);
    const auto dev_gdn = download<GdnSlotView>(views.gdn(0), std::size_t(n), s);
    const auto dev_ple = download<bf16*>(views.ple(), std::size_t(n), s);
    check(std::memcmp(dev_qsa.data(), views.host_qsa().data(), dev_qsa.size() * sizeof(QsaSlotView)) == 0,
          "views: device QSA table == host table");
    check(std::memcmp(dev_gdn.data(), views.host_gdn().data(), dev_gdn.size() * sizeof(GdnSlotView)) == 0,
          "views: device GDN table == host table");
    check(dev_ple == views.host_ple(), "views: device PLE table == host table");
    for (int c = 1; c < views.num_qsa_caches(); ++c) {
        check(views.qsa(c) == views.qsa(0) + std::size_t(c) * n, "views: QSA rows contiguous");
    }

    const QsaSlotView zero_qsa{};
    const GdnSlotView zero_gdn{};
    for (int sl = 0; sl < n; ++sl) {
        const model::ModelState* state = sl < kSlots ? st.bat[sl].get() : nullptr;
        for (int c = 0; c < views.num_qsa_caches(); ++c) {
            const QsaSlotView& v = dev_qsa[std::size_t(c) * n + sl];
            if (state == nullptr) {
                check(same_qsa(v, zero_qsa), "views: null slot QSA view is zero");
                continue;
            }
            const model::QsaLayerState& q = state->qsa(c);
            check(v.k == q.kv.k && v.v == q.kv.v && v.k_scale == q.kv.k_scale &&
                      v.v_scale == q.kv.v_scale && v.ring == q.ring && v.block_keys == q.block_keys &&
                      v.capacity_tokens == q.kv.capacity_tokens,
                  "views: QSA view slot " + std::to_string(sl) + " cache " + std::to_string(c));
        }
        const GdnSlotView& g = dev_gdn[std::size_t(sl)];
        if (state == nullptr) {
            check(same_gdn(g, zero_gdn) && dev_ple[std::size_t(sl)] == nullptr,
                  "views: null slot GDN/PLE view is zero");
            continue;
        }
        const GdnStatePool& pool = state->gdn_pool(0);
        const GdnRecords& rec    = state->gdn_records(0);
        check(pool.slots == 1 && rec.slots == 1, "views: one state image per slot");
        check(g.recurrent == pool.recurrent && g.conv == pool.conv && g.rec_conv == rec.conv &&
                  g.rec_key == rec.key && g.rec_value == rec.value && g.rec_gate == rec.gate &&
                  g.pending == rec.pending && g.control == state->gdn_control(),
              "views: GDN view slot " + std::to_string(sl));
        check(dev_ple[std::size_t(sl)] == state->ple_conv_state(),
              "views: PLE view slot " + std::to_string(sl));
    }

    // VMM growth maps memory behind the same reservation: a table built before growth stays valid.
    model::ModelState& grown = *st.bat[0];
    const int32_t mapped_before = grown.mapped_tokens();
    grown.ensure_capacity(mapped_before + 1);
    check(!grown.is_vmm() || grown.mapped_tokens() > mapped_before, "views: VMM state grew");
    for (int c = 0; c < views.num_qsa_caches(); ++c) {
        check(same_qsa(model::BatchStateViews::qsa_view(grown, c), dev_qsa[std::size_t(c) * n]),
              "views: QSA view unchanged by growth, cache " + std::to_string(c));
    }
    check(same_gdn(model::BatchStateViews::gdn_view(grown, 0), dev_gdn[0]),
          "views: GDN view unchanged by growth");

    bool threw = false;
    try {
        (void)views.qsa(views.num_qsa_caches());
    } catch (const std::out_of_range&) { threw = true; }
    check(threw, "views: qsa(out of range) throws");
    threw = false;
    try {
        model::BatchStateViews bad(std::vector<const model::ModelState*>{nullptr});
    } catch (const std::invalid_argument&) { threw = true; }
    check(threw, "views: all-null slot list throws");
    std::printf("  state views: %d slots (+1 null), %d QSA caches, VMM growth keeps addresses\n",
                kSlots, views.num_qsa_caches());
}

// ---------------------------------------------------------------------------------------------
// (b) PLE: gather/dequant, mix (gate + conv) and fold.
// ---------------------------------------------------------------------------------------------
void test_ple_gather(cudaStream_t s) {
    constexpr int kTableHeads = dims::kPleHeads;
    std::vector<std::int64_t> sizes(kTableHeads), offsets(kTableHeads);
    std::int64_t total = 0;
    for (int h = 0; h < kTableHeads; ++h) {
        sizes[std::size_t(h)]   = 509 + 61 * h;
        offsets[std::size_t(h)] = total;
        total += sizes[std::size_t(h)];
    }
    DeviceBuffer d_table(std::size_t(total) * dims::kPleRowBytes);
    {
        std::vector<std::uint8_t> h(d_table.bytes);
        std::uint32_t x = 12345u;
        for (auto& v : h) {
            x = x * 1664525u + 1013904223u;
            const std::uint8_t byte = static_cast<std::uint8_t>(x >> 24);
            v = (byte & 0x7f) == 0x7f ? 0 : byte;  // no E4M3 NaN codes
        }
        upload(d_table.p, h, s);
    }
    PleDeviceTable table;
    table.data           = as<std::uint8_t>(d_table);
    table.multipliers[0] = 1000003;
    table.multipliers[1] = 998244353;
    table.multipliers[2] = 1234567891;
    for (int h = 0; h < kTableHeads; ++h) {
        table.head_sizes[h]   = sizes[std::size_t(h)];
        table.head_offsets[h] = offsets[std::size_t(h)];
    }
    table.weight_scale = 0.75f;

    DeviceBuffer d_tokens(kMaxRows * sizeof(std::int32_t));
    DeviceBuffer d_history(2 * kMaxSeqs * sizeof(std::int32_t));
    DeviceBuffer d_seqs(kMaxSeqs * sizeof(BatchSeq));
    DeviceBuffer d_e_bat(std::size_t(kMaxRows) * dims::kHidden * sizeof(bf16));
    DeviceBuffer d_e_ref(std::size_t(kMaxRows) * dims::kHidden * sizeof(bf16));

    struct Case {
        int W;
        std::vector<int> slots;
    };
    const std::vector<Case> cases = {{1, {2, 0, kPad, 3, 1}}, {2, {1, 3, 0, 2}}, {8, {3, kPad, 1, 2, 0}}};
    std::uint32_t x = 777u;
    auto next = [&] {
        x = x * 1664525u + 1013904223u;
        return x;
    };
    for (const Case& c : cases) {
        const int B = static_cast<int>(c.slots.size());
        const int W = c.W;
        std::vector<std::int32_t> tokens(std::size_t(B) * W), history(std::size_t(2) * B);
        for (auto& t : tokens) t = static_cast<std::int32_t>(next() % dims::kVocab);
        for (auto& t : history) t = static_cast<std::int32_t>(next() % dims::kVocab);
        tokens[0]  = table.eos;  // EOS as h1 of row 1 masks h2
        history[2] = table.eos;  // EOS as prev1 of entry 1
        upload(d_tokens.p, tokens, s);
        upload(d_history.p, history, s);
        upload(d_seqs.p, make_seqs(c.slots, W, nullptr, nullptr), s);
        CUDA_CHECK(cudaMemsetAsync(d_e_bat.p, 0xA5, d_e_bat.bytes, s));
        CUDA_CHECK(cudaMemsetAsync(d_e_ref.p, 0x5A, d_e_ref.bytes, s));

        ple_gather_dequant_batched(table, as<std::int32_t>(d_tokens), as<std::int32_t>(d_history),
                                   as<BatchSeq>(d_seqs), B, W, as<bf16>(d_e_bat), s);
        for (int b = 0; b < B; ++b) {
            if (c.slots[std::size_t(b)] == kPad) continue;
            ple_gather_dequant(table, as<std::int32_t>(d_tokens) + b * W, W,
                               as<std::int32_t>(d_history) + 2 * b, 0, 0,
                               as<bf16>(d_e_ref) + std::size_t(b) * W * dims::kHidden, s);
        }
        const std::size_t row_bytes = std::size_t(dims::kHidden) * sizeof(bf16);
        for (int b = 0; b < B; ++b) {
            const std::size_t off = std::size_t(b) * W * row_bytes;
            const std::string what = "ple_gather W=" + std::to_string(W) + " entry " + std::to_string(b);
            if (c.slots[std::size_t(b)] == kPad) {
                expect_zero(as<std::uint8_t>(d_e_bat) + off, W * row_bytes, what, s);
            } else {
                expect_equal(as<std::uint8_t>(d_e_bat) + off, as<std::uint8_t>(d_e_ref) + off,
                             W * row_bytes, what, s);
            }
        }
    }
    std::printf("  ple_gather_dequant_batched: W=1,2,8, EOS history, padding entries\n");
}

void test_ple_mix(SlotStates& st, const model::BatchStateViews& views, cudaStream_t s) {
    constexpr int SH = dims::kStreamHidden;
    constexpr int H  = dims::kHidden;
    constexpr std::size_t kStateBytes = std::size_t(dims::kPleConvState) * SH * sizeof(bf16);

    DeviceBuffer d_X_bat(std::size_t(kMaxRows) * SH * sizeof(float));
    DeviceBuffer d_X_ref(std::size_t(kMaxRows) * SH * sizeof(float));
    DeviceBuffer d_K(std::size_t(kMaxRows) * SH * sizeof(bf16));
    DeviceBuffer d_V(std::size_t(kMaxRows) * H * sizeof(bf16));
    DeviceBuffer d_c_bat(std::size_t(kMaxRows) * SH * sizeof(bf16));
    DeviceBuffer d_c_ref(std::size_t(kMaxRows) * SH * sizeof(bf16));
    DeviceBuffer d_w(std::size_t(SH) * 7 * sizeof(float));
    DeviceBuffer d_ws_bat(ple_mix_workspace_bytes(kMaxRows));
    DeviceBuffer d_ws_ref(ple_mix_workspace_bytes(kMaxBatchWidth));
    DeviceBuffer d_seqs(kMaxSeqs * sizeof(BatchSeq));
    DeviceBuffer d_commit(kMaxSeqs * sizeof(std::int32_t));

    float* w = as<float>(d_w);
    fill(w, std::size_t(SH) * 3, 11, 0.5f, 1.5f, s);
    fill(w + std::size_t(SH) * 3, std::size_t(SH) * 4, 12, -0.3f, 0.3f, s);
    const PleMixWeights mw{w, w + SH, w + 2 * SH, w + 3 * SH};

    for (int sl = 0; sl < kSlots; ++sl) {
        fill(st.ref[sl]->ple_conv_state(), kStateBytes / sizeof(bf16), 100 + sl, -1.0f, 1.0f, s);
        CUDA_CHECK(cudaMemcpyAsync(st.bat[sl]->ple_conv_state(), st.ref[sl]->ple_conv_state(),
                                   kStateBytes, cudaMemcpyDeviceToDevice, s));
    }

    struct Step {
        int W;
        bool commit_state;
        std::vector<int> slots;
        std::vector<int> commits;
    };
    const std::vector<Step> steps = {
        {1, true, {2, 0, kPad, 3, 1}, {}},
        {8, false, {3, 1, 2, 0}, {2, 5, 1, 8}},  // PR #18's case
        {3, false, {1, kPad, 3, 0, 2}, {3, 2, 1, 2, 2}},
        {1, true, {0, 1, 2, 3}, {}},
        {5, false, {2, 3, 0, 1}, {0, 5, 9, -1}},  // n clamped to [0, W]
        {1, true, {3}, {}},
        {6, false, {1, 2}, {4, 6}},
    };
    int step_index = 0;
    for (const Step& step : steps) {
        const int B = static_cast<int>(step.slots.size());
        const int W = step.W;
        const int rows = B * W;
        const std::uint64_t seed = 1000 + 10 * step_index;
        fill(as<float>(d_X_bat), std::size_t(rows) * SH, seed, -2.0f, 2.0f, s);
        fill(as<bf16>(d_K), std::size_t(rows) * SH, seed + 1, -1.0f, 1.0f, s);
        fill(as<bf16>(d_V), std::size_t(rows) * H, seed + 2, -1.0f, 1.0f, s);
        CUDA_CHECK(cudaMemcpyAsync(d_X_ref.p, d_X_bat.p, std::size_t(rows) * SH * sizeof(float),
                                   cudaMemcpyDeviceToDevice, s));
        upload(d_seqs.p, make_seqs(step.slots, W, nullptr, nullptr), s);
        if (!step.commit_state) upload(d_commit.p, step.commits, s);

        ple_mix_batched(as<float>(d_X_bat), as<bf16>(d_K), as<bf16>(d_V), mw, views.ple(),
                        as<BatchSeq>(d_seqs), B, W, as<bf16>(d_c_bat), step.commit_state,
                        d_ws_bat.p, d_ws_bat.bytes, s);
        if (!step.commit_state) {
            ple_fold_batched(views.ple(), as<BatchSeq>(d_seqs), as<bf16>(d_c_bat),
                             as<std::int32_t>(d_commit), 1, B, W, s);
        }
        for (int b = 0; b < B; ++b) {
            const int sl = step.slots[std::size_t(b)];
            if (sl == kPad) continue;
            bf16* state = st.ref[sl]->ple_conv_state();
            ple_mix(as<float>(d_X_ref) + std::size_t(b) * W * SH,
                    as<bf16>(d_K) + std::size_t(b) * W * SH, as<bf16>(d_V) + std::size_t(b) * W * H,
                    mw, state, as<bf16>(d_c_ref) + std::size_t(b) * W * SH, W, step.commit_state,
                    d_ws_ref.p, d_ws_ref.bytes, s);
            if (!step.commit_state) {
                ple_fold(state, as<bf16>(d_c_ref) + std::size_t(b) * W * SH,
                         as<std::int32_t>(d_commit) + b, W, s);
            }
        }
        const std::string tag = "ple step " + std::to_string(step_index) + " (W=" + std::to_string(W) + ")";
        expect_equal(d_X_bat.p, d_X_ref.p, std::size_t(rows) * SH * sizeof(float), tag + " X", s);
        for (int b = 0; b < B; ++b) {
            if (step.slots[std::size_t(b)] == kPad) continue;
            const std::size_t off = std::size_t(b) * W * SH;
            expect_equal(as<bf16>(d_c_bat) + off, as<bf16>(d_c_ref) + off,
                         std::size_t(W) * SH * sizeof(bf16), tag + " c_record entry " + std::to_string(b), s);
        }
        for (int sl = 0; sl < kSlots; ++sl) {
            expect_equal(st.bat[sl]->ple_conv_state(), st.ref[sl]->ple_conv_state(), kStateBytes,
                         tag + " conv state slot " + std::to_string(sl), s);
        }
        ++step_index;
    }
    std::printf("  ple_mix_batched + ple_fold_batched: %zu steps, W=1(commit),3,5,6,8, scrambled "
                "slots, padding, commit clamping\n", steps.size());
}

// ---------------------------------------------------------------------------------------------
// (c, d) GDN: conv + recurrence, verify records with the deferred fold (bank flips across
// steps), decode with in-register pending folds, pending record/clear, flushes.
// ---------------------------------------------------------------------------------------------
void expect_gdn_state_equal(const model::ModelState& a, const model::ModelState& b,
                            const std::string& what, cudaStream_t s) {
    using namespace gdn_dims;
    const GdnStatePool& pa = a.gdn_pool(0);
    const GdnStatePool& pb = b.gdn_pool(0);
    const GdnRecords& ra   = a.gdn_records(0);
    const GdnRecords& rb   = b.gdn_records(0);
    const std::size_t cols = std::size_t(kLayers) * kMaxRecordWidth;
    expect_equal(pa.recurrent, pb.recurrent, gdn_state_slot_recurrent_bytes(), what + " recurrent", s);
    expect_equal(pa.conv, pb.conv, gdn_state_slot_conv_bytes(), what + " conv history", s);
    expect_equal(ra.conv, rb.conv, cols * kConvChannels * sizeof(bf16), what + " conv records", s);
    expect_equal(ra.key, rb.key, cols * kQkHeads * kHeadDim * sizeof(bf16), what + " key records", s);
    expect_equal(ra.value, rb.value, cols * kValueHeads * kHeadDim * sizeof(bf16),
                 what + " value records", s);
    expect_equal(ra.gate, rb.gate, cols * kValueHeads * 2 * sizeof(float), what + " gate records", s);
    expect_equal(ra.pending, rb.pending, sizeof(GdnPendingFold), what + " pending", s);
}

void test_gdn(SlotStates& st, const model::BatchStateViews& views, cudaStream_t s) {
    using namespace gdn_dims;
    const int layers[2] = {0, kLayers - 1};
    DeviceBuffer d_qkvz(std::size_t(kMaxRows) * kQkvzLd * sizeof(bf16));
    DeviceBuffer d_ab(std::size_t(kMaxRows) * kAbLd * sizeof(float));
    DeviceBuffer d_g(std::size_t(kMaxRows) * kValueHeads * sizeof(float));
    DeviceBuffer d_beta(std::size_t(kMaxRows) * kValueHeads * sizeof(float));
    DeviceBuffer d_conv_w(std::size_t(2) * kConvChannels * 4 * sizeof(float));
    DeviceBuffer d_gate_w(2 * kValueHeads * sizeof(float));
    DeviceBuffer d_co_bat(std::size_t(kMaxRows) * kConvChannels * sizeof(bf16));
    DeviceBuffer d_co_ref(std::size_t(kMaxRows) * kConvChannels * sizeof(bf16));
    DeviceBuffer d_core_bat(std::size_t(kMaxRows) * kValueDim * sizeof(bf16));
    DeviceBuffer d_core_ref(std::size_t(kMaxRows) * kValueDim * sizeof(bf16));
    DeviceBuffer d_seqs(kMaxSeqs * sizeof(BatchSeq));
    DeviceBuffer d_out_bat(kMaxSeqs * sizeof(model::StepOutDev));
    DeviceBuffer d_out_ref(kMaxSeqs * sizeof(model::StepOutDev));

    fill(as<float>(d_conv_w), std::size_t(2) * kConvChannels * 4, 21, -0.3f, 0.3f, s);
    fill(as<float>(d_gate_w), kValueHeads, 22, -1.0f, 0.5f, s);                 // A_log
    fill(as<float>(d_gate_w) + kValueHeads, kValueHeads, 23, -0.5f, 0.5f, s);  // dt_bias
    const float* A_log   = as<float>(d_gate_w);
    const float* dt_bias = as<float>(d_gate_w) + kValueHeads;

    for (int sl = 0; sl < kSlots; ++sl) {
        const GdnStatePool& ref = st.ref[sl]->gdn_pool(0);
        const GdnStatePool& bat = st.bat[sl]->gdn_pool(0);
        fill(ref.recurrent, gdn_state_slot_recurrent_bytes() / sizeof(float), 200 + sl, -0.1f, 0.1f, s);
        fill(ref.conv, gdn_state_slot_conv_bytes() / sizeof(bf16), 300 + sl, -0.2f, 0.2f, s);
        CUDA_CHECK(cudaMemcpyAsync(bat.recurrent, ref.recurrent, gdn_state_slot_recurrent_bytes(),
                                   cudaMemcpyDeviceToDevice, s));
        CUDA_CHECK(cudaMemcpyAsync(bat.conv, ref.conv, gdn_state_slot_conv_bytes(),
                                   cudaMemcpyDeviceToDevice, s));
    }

    struct Step {
        int W;
        bool decode;
        std::vector<int> slots;
        std::vector<int> commits;  // licensed_count per entry (verify)
        bool flush_first = false;  // gdn_flush_pending on slots 0 and 1 before the step
    };
    // Verify steps 0-2 are PR #18's deferred-fold sequence (W = 4, 6, 3).
    const std::vector<Step> steps = {
        {4, false, {2, 0, kPad, 3, 1}, {3, 1, 0, 4, 2}},
        {6, false, {1, 3, 0, 2}, {2, 5, 1, 6}},
        {3, false, {3, 2, 1, 0}, {1, 3, 2, 1}},
        {1, true, {3, kPad, 0, 2, 1}, {}, true},  // slots 0, 1 flushed; 2, 3 fold in-register
        {8, false, {0, 2, 1, 3}, {8, 1, 7, 3}},
        {1, true, {1, 3, 0, 2}, {}},
        {1, false, {2, 0, kPad, 3, 1}, {1, 1, 0, 1, 1}},
        {5, false, {0, 1, 2, 3}, {5, 2, 4, 1}},
        {2, false, {1}, {2}},  // B = 1 (32-thread conv launch)
        {1, true, {2, 3, 1, 0}, {}},
        {7, false, {3, kPad, 0, kPad, 2, kPad, 1, kPad}, {7, 0, 6, 0, 1, 0, 3, 0}},
        {1, true, {0}, {}},
    };

    constexpr std::size_t kOutWords = sizeof(model::StepOutDev) / sizeof(std::int32_t);
    static_assert(sizeof(model::StepOutDev) % sizeof(std::int32_t) == 0);
    int step_index = 0;
    for (const Step& step : steps) {
        const int B    = static_cast<int>(step.slots.size());
        const int W    = step.W;
        const int rows = B * W;
        const std::string tag = "gdn step " + std::to_string(step_index) + " (" +
                                (step.decode ? "decode" : "verify W=" + std::to_string(W)) + ")";
        if (step.flush_first) {
            for (int sl = 0; sl < 2; ++sl) {
                gdn_flush_pending(st.bat[sl]->gdn_pool(0), st.bat[sl]->gdn_records(0), 0, s);
                gdn_flush_pending(st.ref[sl]->gdn_pool(0), st.ref[sl]->gdn_records(0), 0, s);
            }
        }
        const std::uint64_t seed = 5000 + 10 * step_index;
        fill(as<bf16>(d_qkvz), std::size_t(rows) * kQkvzLd, seed, -0.25f, 0.25f, s);
        fill(as<float>(d_ab), std::size_t(rows) * kAbLd, seed + 1, -1.5f, 1.5f, s);
        fill(as<float>(d_g), std::size_t(rows) * kValueHeads, seed + 2, -0.35f, -0.1f, s);
        fill(as<float>(d_beta), std::size_t(rows) * kValueHeads, seed + 3, 0.2f, 0.45f, s);
        upload(d_seqs.p, make_seqs(step.slots, W, nullptr, nullptr), s);
        if (!step.decode) {
            std::vector<model::StepOutDev> outs(static_cast<std::size_t>(B));
            std::memset(outs.data(), 0, outs.size() * sizeof(model::StepOutDev));
            for (int b = 0; b < B; ++b) outs[std::size_t(b)].licensed_count = step.commits[std::size_t(b)];
            upload(d_out_bat.p, outs, s);
            upload(d_out_ref.p, outs, s);
        }
        for (int li = 0; li < 2; ++li) {
            CUDA_CHECK(cudaMemsetAsync(d_core_bat.p, 0x7F, d_core_bat.bytes, s));
            const int layer   = layers[li];
            const bool fused  = ((step_index + li) % 2) == 0;
            const float* cw   = as<float>(d_conv_w) + std::size_t(li) * kConvChannels * 4;
            const GdnFusedGate fg{as<float>(d_ab), A_log, dt_bias};
            const float* g    = fused ? nullptr : as<float>(d_g);
            const float* beta = fused ? nullptr : as<float>(d_beta);
            if (step.decode) {
                gdn_conv_decode_batched(as<bf16>(d_qkvz), cw, views.gdn(0), layer,
                                        as<BatchSeq>(d_seqs), B, as<bf16>(d_co_bat), s);
                gdn_recurrent_decode_batched(as<bf16>(d_co_bat), g, beta, views.gdn(0), layer,
                                             as<BatchSeq>(d_seqs), B, as<bf16>(d_core_bat), s,
                                             fused ? &fg : nullptr);
            } else {
                gdn_conv_record_batched(as<bf16>(d_qkvz), cw, views.gdn(0), layer,
                                        as<BatchSeq>(d_seqs), B, W, as<bf16>(d_co_bat), s);
                gdn_recurrent_record_batched(as<bf16>(d_co_bat), g, beta, views.gdn(0), layer,
                                             as<BatchSeq>(d_seqs), B, W, as<bf16>(d_core_bat), s,
                                             fused ? &fg : nullptr);
            }
            for (int b = 0; b < B; ++b) {
                const int sl = step.slots[std::size_t(b)];
                if (sl == kPad) continue;
                const model::ModelState& ref = *st.ref[sl];
                const GdnStatePool& pool = ref.gdn_pool(0);
                const GdnRecords& rec    = ref.gdn_records(0);
                const GdnStepControl* control = ref.gdn_control();
                const std::size_t r0 = std::size_t(b) * W;
                const bf16* x        = as<bf16>(d_qkvz) + r0 * kQkvzLd;
                bf16* co             = as<bf16>(d_co_ref) + r0 * kConvChannels;
                bf16* core           = as<bf16>(d_core_ref) + r0 * kValueDim;
                const GdnFusedGate fgb{as<float>(d_ab) + r0 * kAbLd, A_log, dt_bias};
                const float* gb      = fused ? nullptr : g + r0 * kValueHeads;
                const float* bb      = fused ? nullptr : beta + r0 * kValueHeads;
                if (step.decode) {
                    gdn_conv_decode(x, cw, pool, layer, control, co, s, 1, &rec);
                    gdn_recurrent_decode(co, gb, bb, pool, layer, control, core, s, 1, &rec,
                                         fused ? &fgb : nullptr);
                } else {
                    gdn_conv_record(x, cw, pool, layer, control, rec, W, co, s, 1);
                    gdn_recurrent_record(co, gb, bb, pool, layer, control, rec, W, core, s, 1,
                                         fused ? &fgb : nullptr);
                }
            }
            const std::string ltag = tag + " layer " + std::to_string(layer) + (fused ? " fused-gate" : " g/beta");
            for (int b = 0; b < B; ++b) {
                const std::size_t r0 = std::size_t(b) * W;
                const std::string etag = ltag + " entry " + std::to_string(b);
                if (step.slots[std::size_t(b)] == kPad) {
                    expect_zero(as<bf16>(d_core_bat) + r0 * kValueDim,
                                std::size_t(W) * kValueDim * sizeof(bf16), etag + " core", s);
                    continue;
                }
                expect_equal(as<bf16>(d_co_bat) + r0 * kConvChannels,
                             as<bf16>(d_co_ref) + r0 * kConvChannels,
                             std::size_t(W) * kConvChannels * sizeof(bf16), etag + " conv_out", s);
                expect_equal(as<bf16>(d_core_bat) + r0 * kValueDim, as<bf16>(d_core_ref) + r0 * kValueDim,
                             std::size_t(W) * kValueDim * sizeof(bf16), etag + " core", s);
            }
        }

        if (step.decode) {
            gdn_pending_clear_batched(views.gdn(0), as<BatchSeq>(d_seqs), B, s);
        } else {
            // licensed_count straight from a StepOutDev array (stride in int32 words).
            gdn_pending_record_batched(views.gdn(0), as<BatchSeq>(d_seqs), B,
                                       &as<model::StepOutDev>(d_out_bat)->licensed_count,
                                       static_cast<std::int32_t>(kOutWords), s);
        }
        for (int b = 0; b < B; ++b) {
            const int sl = step.slots[std::size_t(b)];
            if (sl == kPad) continue;
            GdnPendingFold* pending = st.ref[sl]->gdn_records(0).pending;
            if (step.decode) {
                model::step_clear_gdn_pending(pending, s);
            } else {
                model::step_record_gdn_pending(as<model::StepOutDev>(d_out_ref) + b, pending, s);
            }
        }
        for (int sl = 0; sl < kSlots; ++sl) {
            expect_gdn_state_equal(*st.bat[sl], *st.ref[sl], tag + " slot " + std::to_string(sl), s);
        }
        if (!step.decode) {
            // The step must leave a real deferred fold behind (non-trivial next step).
            for (int b = 0; b < B; ++b) {
                const int sl = step.slots[std::size_t(b)];
                if (sl == kPad) continue;
                const auto p = download<GdnPendingFold>(st.bat[sl]->gdn_records(0).pending, 1, s);
                check(p[0].commit == std::min(step.commits[std::size_t(b)], 8),
                      tag + " pending commit slot " + std::to_string(sl));
            }
        }
        ++step_index;
    }
    std::printf("  gdn conv/recurrent decode+record batched: %zu steps, W=1..8, deferred fold bank "
                "flips, flushes, fused gate and g/beta, B=1..8 with padding\n", steps.size());
}

// ---------------------------------------------------------------------------------------------
// (e) QSA: fused q/k norm + RoPE + KV append, indexer prepare, score + top-k, sparse attention.
// ---------------------------------------------------------------------------------------------
void expect_qsa_state_equal(QsaKvFormat format, const model::QsaLayerState& a,
                            const model::QsaLayerState& b, int32_t tokens, const std::string& what,
                            cudaStream_t s) {
    std::size_t units[4];
    const void* pa[4] = {a.kv.k, a.kv.k_scale, a.kv.v, a.kv.v_scale};
    const void* pb[4] = {b.kv.k, b.kv.k_scale, b.kv.v, b.kv.v_scale};
    switch (format) {
    case QsaKvFormat::K8V8: units[0] = 256; units[1] = 2; units[2] = 256; units[3] = 2; break;
    case QsaKvFormat::K8V4: units[0] = 256; units[1] = 2; units[2] = 128; units[3] = 16; break;
    case QsaKvFormat::K4V4: units[0] = 128; units[1] = 16; units[2] = 128; units[3] = 16; break;
    default: units[0] = 512; units[1] = 0; units[2] = 512; units[3] = 0; break;
    }
    const char* names[4] = {"k", "k_scale", "v", "v_scale"};
    const std::size_t pages = std::size_t(tokens + kQsaKvPageTokens - 1) / kQsaKvPageTokens;
    for (int i = 0; i < 4; ++i) {
        if (units[i] == 0) continue;
        const std::size_t n = pages * 2 * kQsaKvPageTokens * units[i];
        const unsigned long long init[2] = {0ULL, ~0ULL};
        CUDA_CHECK(cudaMemcpyAsync(g_diff, init, sizeof(init), cudaMemcpyHostToDevice, s));
        diff_kv_kernel<<<1024, 256, 0, s>>>(static_cast<const std::uint8_t*>(pa[i]),
                                            static_cast<const std::uint8_t*>(pb[i]), units[i], tokens,
                                            n, g_diff);
        CUDA_CHECK(cudaGetLastError());
        unsigned long long d[2];
        CUDA_CHECK(cudaMemcpyAsync(d, g_diff, sizeof(d), cudaMemcpyDeviceToHost, s));
        CUDA_CHECK(cudaStreamSynchronize(s));
        check(d[0] == 0, diff_message(what + " KV " + names[i], d, n));
    }
    expect_equal(a.ring, b.ring, std::size_t(dims::kIndexerRawRing) * dims::kIndexerHeadDim * sizeof(bf16),
                 what + " indexer ring", s);
    const std::size_t blocks = std::size_t(tokens / dims::kIndexerBlock);
    if (a.idx_keys == IdxKeys::FP4) {
        // NVFP4 groups of 16 blocks: whole groups, then the last group's written codes and scales.
        const std::size_t full = blocks / kIdxFp4GroupBlocks, rest = blocks % kIdxFp4GroupBlocks;
        const auto* ka = reinterpret_cast<const unsigned char*>(a.block_keys);
        const auto* kb = reinterpret_cast<const unsigned char*>(b.block_keys);
        if (full) expect_equal(ka, kb, full * kIdxFp4GroupBytes, what + " block keys (fp4 groups)", s);
        if (rest) {
            const std::size_t g = full * kIdxFp4GroupBytes;
            const std::size_t sc = kIdxFp4GroupBlocks * kIdxFp4CodeBytes;
            expect_equal(ka + g, kb + g, rest * kIdxFp4CodeBytes, what + " block keys (fp4 codes)", s);
            expect_equal(ka + g + sc, kb + g + sc, rest * kIdxFp4ScaleBytes,
                         what + " block keys (fp4 scales)", s);
        }
    } else {
        expect_equal(a.block_keys, b.block_keys, blocks * indexer_key_bytes(a.idx_keys),
                     what + " block keys", s);
    }
}

struct QsaStep {
    int W;
    std::vector<int> slots;
    std::vector<int> commits;  // tokens committed per entry (next position = position + commit)
};

const char* format_name(QsaKvFormat f) {
    switch (f) {
    case QsaKvFormat::K8V8: return "K8V8";
    case QsaKvFormat::K8V4: return "K8V4";
    case QsaKvFormat::K4V4: return "K4V4";
    default: return "BF16";
    }
}

void test_qsa(QsaKvFormat format, SlotStates& st, const model::BatchStateViews& views, int cache,
              const std::vector<QsaStep>& steps, cudaStream_t s) {
    using namespace dims;
    // Slot prefixes: page boundary 64, dense/sparse indexer boundary (position 2051 is the first
    // query with more than 512 blocks), the 4096-token VMM growth step, and a short one.
    int position[kSlots]         = {2045, 130, 61, 4093};
    const int rope_delta[kSlots] = {5, 1000, 0, -3};
    int written[kSlots];  // tokens [0, written) of the slot's caches hold data
    constexpr int kMaxPrefix = 4093;
    constexpr int kQ    = kQsaHeads * kQsaHeadDim;             // 4096
    constexpr int kQIdx = kIndexerHeads * kIndexerHeadDim;     // 512
    const std::string fname =
        std::string(format_name(format)) +
        (views.idx_keys() != IdxKeys::BF16 ? std::string(" idx-") + idx_keys_name(views.idx_keys()) : "");

    DeviceBuffer d_qkv(std::size_t(kMaxPrefix) * kQsaQkvRows * sizeof(bf16));
    DeviceBuffer d_idx(std::size_t(kMaxPrefix) * kIndexerRows * sizeof(bf16));
    DeviceBuffer d_q_pre(std::size_t(kMaxPrefix) * kQ * sizeof(bf16));
    DeviceBuffer d_qi_pre(std::size_t(kMaxPrefix) * kQIdx * sizeof(bf16));
    DeviceBuffer d_pos_pre(std::size_t(kMaxPrefix) * sizeof(std::int32_t));
    DeviceBuffer d_norms(std::size_t(2 * kQsaHeadDim + 2 * kIndexerHeadDim) * sizeof(float));
    DeviceBuffer d_q_bat(std::size_t(kMaxRows) * kQ * sizeof(bf16));
    DeviceBuffer d_q_ref(std::size_t(kMaxRows) * kQ * sizeof(bf16));
    DeviceBuffer d_qi_bat(std::size_t(kMaxRows) * kQIdx * sizeof(bf16));
    DeviceBuffer d_qi_ref(std::size_t(kMaxRows) * kQIdx * sizeof(bf16));
    DeviceBuffer d_sel_bat(std::size_t(kMaxRows) * kIndexerTopBlocks * sizeof(std::int32_t));
    DeviceBuffer d_sel_ref(std::size_t(kMaxRows) * kIndexerTopBlocks * sizeof(std::int32_t));
    DeviceBuffer d_cnt_bat(kMaxRows * sizeof(std::int32_t));
    DeviceBuffer d_cnt_ref(kMaxRows * sizeof(std::int32_t));
    DeviceBuffer d_out_bat(std::size_t(kMaxRows) * kQsaAttnOut * sizeof(bf16));
    DeviceBuffer d_out_ref(std::size_t(kMaxRows) * kQsaAttnOut * sizeof(bf16));
    DeviceBuffer d_seqs(kMaxSeqs * sizeof(BatchSeq));
    DeviceBuffer d_row_pos(kMaxRows * sizeof(std::int32_t));
    DeviceBuffer d_pos_ref(std::size_t(kMaxSeqs) * kMaxBatchWidth * sizeof(std::int32_t));
    DeviceBuffer d_delta(std::size_t(kMaxSeqs + kSlots) * sizeof(std::int32_t));
    const int32_t max_blocks = views.max_blocks();
    DeviceBuffer d_score_ws_bat(indexer_score_batched_workspace_bytes(kMaxSeqs, kMaxBatchWidth, max_blocks));
    DeviceBuffer d_score_ws_ref(indexer_score_workspace_bytes(kMaxBatchWidth, max_blocks));
    DeviceBuffer d_attn_ws_bat(qsa_attention_batched_workspace_bytes(kMaxSeqs, kMaxBatchWidth));
    DeviceBuffer d_attn_ws_ref(std::max<std::size_t>(qsa_attention_workspace_bytes(kMaxBatchWidth), 256));

    float* norms = as<float>(d_norms);
    fill(norms, std::size_t(2 * kQsaHeadDim + 2 * kIndexerHeadDim), 31, 0.5f, 1.5f, s);
    const float* q_norm   = norms;
    const float* k_norm   = norms + kQsaHeadDim;
    const float* iq_norm  = norms + 2 * kQsaHeadDim;
    const float* ik_norm  = norms + 2 * kQsaHeadDim + kIndexerHeadDim;
    std::int32_t* delta_slot = as<std::int32_t>(d_delta) + kMaxSeqs;  // per-slot deltas (prefill)
    upload(delta_slot, std::vector<std::int32_t>(rope_delta, rope_delta + kSlots), s);

    // Prefill every slot identically on both states with the 2.1 kernels (T = prefix length).
    {
        std::vector<std::int32_t> pos(kMaxPrefix);
        for (int i = 0; i < kMaxPrefix; ++i) pos[std::size_t(i)] = i;
        upload(d_pos_pre.p, pos, s);
    }
    for (int sl = 0; sl < kSlots; ++sl) {
        const int L = position[sl];
        fill(as<bf16>(d_qkv), std::size_t(L) * kQsaQkvRows, 400 + sl, -1.5f, 1.5f, s);
        fill(as<bf16>(d_idx), std::size_t(L) * kIndexerRows, 500 + sl, -1.5f, 1.5f, s);
        for (model::ModelState* state : {st.bat[sl].get(), st.ref[sl].get()}) {
            state->ensure_capacity(L);
            const model::QsaLayerState& q = state->qsa(cache);
            qsa_qk_norm_rope_kv_append(q.kv, as<bf16>(d_qkv), q_norm, k_norm, as<std::int32_t>(d_pos_pre),
                                       L, as<bf16>(d_q_pre), nullptr, s, nullptr, 0, delta_slot + sl);
            indexer_prepare(as<bf16>(d_idx), as<std::int32_t>(d_pos_pre), L, iq_norm, ik_norm, q.ring,
                            q.block_keys, as<bf16>(d_qi_pre), s, nullptr, 0, delta_slot + sl,
                            q.idx_keys);
        }
        written[sl] = L;
        expect_qsa_state_equal(format, st.bat[sl]->qsa(cache), st.ref[sl]->qsa(cache), L,
                               fname + " prefill slot " + std::to_string(sl), s);
    }

    int step_index        = 0;
    int total_sparse_rows = 0;
    for (const QsaStep& step : steps) {
        const int B    = static_cast<int>(step.slots.size());
        const int W    = step.W;
        const int rows = B * W;
        const std::string tag = fname + " step " + std::to_string(step_index) + " (W=" +
                                std::to_string(W) + ", B=" + std::to_string(B) + ")";
        // Step B's duty: map [0, position + W) of every active slot before the step.
        for (int sl : step.slots) {
            if (sl == kPad) continue;
            st.bat[sl]->ensure_capacity(position[sl] + W);
            st.ref[sl]->ensure_capacity(position[sl] + W);
        }
        const std::uint64_t seed = 9000 + 10 * step_index;
        fill(as<bf16>(d_qkv), std::size_t(rows) * kQsaQkvRows, seed, -1.5f, 1.5f, s);
        fill(as<bf16>(d_idx), std::size_t(rows) * kIndexerRows, seed + 1, -1.5f, 1.5f, s);
        const std::vector<BatchSeq> seqs = make_seqs(step.slots, W, position, rope_delta);
        upload(d_seqs.p, seqs, s);
        std::vector<std::int32_t> pos_ref(std::size_t(kMaxSeqs) * kMaxBatchWidth, 0);
        std::vector<std::int32_t> delta_ref(kMaxSeqs, 0);
        std::vector<std::int32_t> row_pos_expected(static_cast<std::size_t>(rows));
        for (int b = 0; b < B; ++b) {
            const int sl = step.slots[std::size_t(b)];
            for (int j = 0; j < W; ++j) {
                const int p = sl == kPad ? -1 : position[sl] + j;
                pos_ref[std::size_t(b) * kMaxBatchWidth + j] = p;
                row_pos_expected[std::size_t(b) * W + j]     = p;
            }
            delta_ref[std::size_t(b)] = sl == kPad ? 0 : rope_delta[sl];
        }
        upload(d_pos_ref.p, pos_ref, s);
        upload(d_delta.p, delta_ref, s);
        batch_row_positions(as<BatchSeq>(d_seqs), B, W, as<std::int32_t>(d_row_pos), s);
        check(download<std::int32_t>(d_row_pos.p, std::size_t(rows), s) == row_pos_expected,
              tag + " batch_row_positions");
        for (DeviceBuffer* b : {&d_sel_bat, &d_sel_ref, &d_cnt_bat, &d_cnt_ref}) {
            CUDA_CHECK(cudaMemsetAsync(b->p, 0xFF, b->bytes, s));
        }
        CUDA_CHECK(cudaMemsetAsync(d_out_bat.p, 0x7F, d_out_bat.bytes, s));

        // Batched: one launch chain for all sequences.
        const QsaSlotView* v = views.qsa(cache);
        qsa_qk_norm_rope_kv_append_batched(format, v, as<BatchSeq>(d_seqs), B, W, as<bf16>(d_qkv),
                                           q_norm, k_norm, as<bf16>(d_q_bat), s);
        indexer_prepare_batched(as<bf16>(d_idx), v, as<BatchSeq>(d_seqs), B, W, iq_norm, ik_norm,
                                as<bf16>(d_qi_bat), s, views.idx_keys());
        indexer_score_topk_batched(as<bf16>(d_qi_bat), v, as<BatchSeq>(d_seqs),
                                   as<std::int32_t>(d_row_pos), B, W, max_blocks, d_score_ws_bat.p,
                                   d_score_ws_bat.bytes, as<std::int32_t>(d_sel_bat),
                                   as<std::int32_t>(d_cnt_bat), s, views.idx_keys());
        qsa_attention_batched(format, v, as<BatchSeq>(d_seqs), B, W, as<bf16>(d_q_bat), as<bf16>(d_qkv),
                              as<std::int32_t>(d_sel_bat), as<std::int32_t>(d_cnt_bat), d_attn_ws_bat.p,
                              d_attn_ws_bat.bytes, as<bf16>(d_out_bat), s);

        // Reference: the 2.1 single-sequence chain once per active sequence (T = W).
        for (int b = 0; b < B; ++b) {
            const int sl = step.slots[std::size_t(b)];
            if (sl == kPad) continue;
            const model::ModelState& ref  = *st.ref[sl];
            const model::QsaLayerState& q = ref.qsa(cache);
            const std::size_t r0          = std::size_t(b) * W;
            const std::int32_t* pos       = as<std::int32_t>(d_pos_ref) + std::size_t(b) * kMaxBatchWidth;
            const std::int32_t* delta     = as<std::int32_t>(d_delta) + b;
            const bf16* qkv               = as<bf16>(d_qkv) + r0 * kQsaQkvRows;
            bf16* qo                      = as<bf16>(d_q_ref) + r0 * kQ;
            bf16* qi                      = as<bf16>(d_qi_ref) + r0 * kQIdx;
            std::int32_t* sel             = as<std::int32_t>(d_sel_ref) + r0 * kIndexerTopBlocks;
            std::int32_t* cnt             = as<std::int32_t>(d_cnt_ref) + r0;
            qsa_qk_norm_rope_kv_append(q.kv, qkv, q_norm, k_norm, pos, W, qo, nullptr, s, nullptr, 0,
                                       delta);
            indexer_prepare(as<bf16>(d_idx) + r0 * kIndexerRows, pos, W, iq_norm, ik_norm, q.ring,
                            q.block_keys, qi, s, nullptr, 0, delta, q.idx_keys);
            indexer_score_topk(qi, q.block_keys, pos, W, ref.max_blocks(), d_score_ws_ref.p,
                               d_score_ws_ref.bytes, sel, cnt, s, q.idx_keys);
            qsa_attention(q.kv, qo, qkv, pos, sel, cnt, W, d_attn_ws_ref.p, d_attn_ws_ref.bytes,
                          as<bf16>(d_out_ref) + r0 * kQsaAttnOut, s);
        }

        const auto counts = download<std::int32_t>(d_cnt_ref.p, std::size_t(rows), s);
        int sparse_rows = 0;
        for (int b = 0; b < B; ++b) {
            const std::size_t r0 = std::size_t(b) * W;
            const std::string etag = tag + " entry " + std::to_string(b);
            if (step.slots[std::size_t(b)] == kPad) {
                expect_zero(as<std::int32_t>(d_cnt_bat) + r0, std::size_t(W) * sizeof(std::int32_t),
                            etag + " counts", s);
                expect_zero(as<bf16>(d_out_bat) + r0 * kQsaAttnOut,
                            std::size_t(W) * kQsaAttnOut * sizeof(bf16), etag + " attention out", s);
                continue;
            }
            for (int j = 0; j < W; ++j) sparse_rows += counts[r0 + std::size_t(j)] == kIndexerTopBlocks;
            expect_equal(as<bf16>(d_q_bat) + r0 * kQ, as<bf16>(d_q_ref) + r0 * kQ,
                         std::size_t(W) * kQ * sizeof(bf16), etag + " q", s);
            expect_equal(as<bf16>(d_qi_bat) + r0 * kQIdx, as<bf16>(d_qi_ref) + r0 * kQIdx,
                         std::size_t(W) * kQIdx * sizeof(bf16), etag + " q_idx", s);
            expect_equal(as<std::int32_t>(d_sel_bat) + r0 * kIndexerTopBlocks,
                         as<std::int32_t>(d_sel_ref) + r0 * kIndexerTopBlocks,
                         std::size_t(W) * kIndexerTopBlocks * sizeof(std::int32_t), etag + " selected", s);
            expect_equal(as<std::int32_t>(d_cnt_bat) + r0, as<std::int32_t>(d_cnt_ref) + r0,
                         std::size_t(W) * sizeof(std::int32_t), etag + " counts", s);
            expect_equal(as<bf16>(d_out_bat) + r0 * kQsaAttnOut, as<bf16>(d_out_ref) + r0 * kQsaAttnOut,
                         std::size_t(W) * kQsaAttnOut * sizeof(bf16), etag + " attention out", s);
        }
        total_sparse_rows += sparse_rows;
        for (int b = 0; b < B; ++b) {
            const int sl = step.slots[std::size_t(b)];
            if (sl == kPad) continue;
            written[sl] = std::max(written[sl], position[sl] + W);
        }
        for (int sl = 0; sl < kSlots; ++sl) {
            expect_qsa_state_equal(format, st.bat[sl]->qsa(cache), st.ref[sl]->qsa(cache), written[sl],
                                   tag + " slot " + std::to_string(sl), s);
        }
        for (int b = 0; b < B; ++b) {
            const int sl = step.slots[std::size_t(b)];
            if (sl != kPad) position[sl] += step.commits[std::size_t(b)];
        }
        ++step_index;
    }
    check(total_sparse_rows > 0, fname + " covers sparse (top-512) rows");
    std::printf("  qsa %s (cache %d): append+indexer+score+attention, %zu steps, slot lengths up to "
                "%d, %d sparse rows, rope deltas {5,1000,0,-3}\n",
                fname.c_str(), cache, steps.size(), *std::max_element(written, written + kSlots),
                total_sparse_rows);
}

// ---------------------------------------------------------------------------------------------
// (e) DFlash2 context ring write (2B): rows of B sequences go to their own slots' rings.
// ---------------------------------------------------------------------------------------------
struct DflashStep {
    int W;
    std::vector<int> slots;    // kPad = padding entry
    std::vector<int> commits;  // n_commit per entry (rows written: min(valid, commit))
};

void test_dflash_ring(cudaStream_t s) {
    model::StateOptions opt;
    opt.max_context = 8192;
    opt.has_mtp     = false;
    opt.has_dflash  = true;
    std::vector<std::unique_ptr<model::ModelState>> bat, ref;
    std::vector<const model::ModelState*> table;
    for (int i = 0; i < kSlots; ++i) {
        bat.push_back(std::make_unique<model::ModelState>(opt));
        ref.push_back(std::make_unique<model::ModelState>(opt));
        bat.back()->reset(s);
        ref.back()->reset(s);
        table.push_back(bat.back().get());
    }
    table.push_back(nullptr);
    const model::BatchStateViews views(table);
    const auto dev = download<DflashSlotView>(views.dflash(), std::size_t(kSlots + 1), s);
    check(views.dflash() != nullptr && dev.size() == views.host_dflash().size() &&
              std::memcmp(dev.data(), views.host_dflash().data(), dev.size() * sizeof(DflashSlotView)) == 0,
          "dflash views: device table == host table");
    bool rings_ok = true;
    for (int sl = 0; sl < kSlots; ++sl) {
        for (int l = 0; l < kDflashLayers; ++l) {
            rings_ok = rings_ok && dev[std::size_t(sl)].k_ring[l] == bat[sl]->dflash_k_ring(l) &&
                       dev[std::size_t(sl)].v_ring[l] == bat[sl]->dflash_v_ring(l);
        }
    }
    const DflashSlotView zero{};
    check(rings_ok && std::memcmp(&dev[kSlots], &zero, sizeof(zero)) == 0,
          "dflash views: ring pointers per slot, null slot zero");

    DeviceBuffer d_norm(std::size_t(kDflashLayers) * kDflashHeadDim * sizeof(bf16));
    fill(as<bf16>(d_norm), std::size_t(kDflashLayers) * kDflashHeadDim, 901, 0.5f, 1.5f, s);
    DFlashKvNorms norms{};
    DFlashKvWriteAllTargets targets_ref[kSlots]{};
    for (int l = 0; l < kDflashLayers; ++l) {
        norms.k_norm_w[l] = as<bf16>(d_norm) + std::size_t(l) * kDflashHeadDim;
        for (int sl = 0; sl < kSlots; ++sl) {
            targets_ref[sl].k_norm_w[l] = norms.k_norm_w[l];
            targets_ref[sl].k_ring[l]   = ref[sl]->dflash_k_ring(l);
            targets_ref[sl].v_ring[l]   = ref[sl]->dflash_v_ring(l);
        }
    }
    constexpr std::size_t kRow = 2 * kDflashKvDim;  // K | V per row
    DeviceBuffer d_raw(std::size_t(kDflashLayers) * kMaxRows * kRow * sizeof(bf16));
    DeviceBuffer d_raw_ref(std::size_t(kDflashLayers) * kMaxBatchWidth * kRow * sizeof(bf16));
    DeviceBuffer d_seqs(kMaxSeqs * sizeof(BatchSeq));
    DeviceBuffer d_commit(kMaxSeqs * 4 * sizeof(std::int32_t));

    // Slot 0 wraps the 2048-row ring, slot 3 sits right below it; positions follow the commits.
    int position[kSlots] = {2043, 130, 7, 2040};
    const std::vector<DflashStep> steps = {
        {1, {2, 0, kPad, 3, 1}, {1, 1, 1, 1, 1}},
        {8, {3, 1, kPad, 0, 2}, {5, 8, 0, 8, 1}},
        {1, {0, 1, 2, 3}, {1, 1, 1, 1}},
        {4, {1, 3, 0}, {2, 4, 3}},
        {1, {kPad, 2, kPad, 3, kPad, 0, kPad, 1}, {1, 1, 1, 1, 1, 1, 1, 1}},
    };
    int step_index = 0;
    for (const DflashStep& st : steps) {
        const int W = st.W;
        const int B = static_cast<int>(st.slots.size());
        const int rows = B * W;
        const std::string tag = "dflash ring step " + std::to_string(step_index);
        fill(as<bf16>(d_raw), std::size_t(kDflashLayers) * rows * kRow, 1000 + step_index, -2.0f, 2.0f, s);
        const std::vector<BatchSeq> seqs = make_seqs(st.slots, W, position, nullptr);
        upload(d_seqs.p, seqs, s);
        // n_commit with a stride of 4 ints (as a per-entry output struct would be).
        std::vector<std::int32_t> commit(std::size_t(B) * 4, -7);
        for (int b = 0; b < B; ++b) commit[std::size_t(b) * 4] = st.commits[std::size_t(b)];
        upload(d_commit.p, commit, s);
        const bool use_commit = W > 1;
        dflash_context_kv_write_all_batched(as<bf16>(d_raw), norms, views.dflash(),
                                            as<BatchSeq>(d_seqs), B, W,
                                            use_commit ? as<std::int32_t>(d_commit) : nullptr,
                                            4, kDflashRingCapacity, 1e-6f, s);
        for (int b = 0; b < B; ++b) {
            const int sl = st.slots[std::size_t(b)];
            if (sl == kPad) continue;
            const int count = std::min(seqs[std::size_t(b)].valid,
                                       use_commit ? st.commits[std::size_t(b)] : W);
            if (count <= 0) continue;
            for (int l = 0; l < kDflashLayers; ++l) {
                CUDA_CHECK(cudaMemcpyAsync(
                    as<bf16>(d_raw_ref) + std::size_t(l) * count * kRow,
                    as<bf16>(d_raw) + (std::size_t(l) * rows + std::size_t(b) * W) * kRow,
                    std::size_t(count) * kRow * sizeof(bf16), cudaMemcpyDeviceToDevice, s));
            }
            dflash_context_kv_write_all(as<bf16>(d_raw_ref), targets_ref[sl], nullptr, nullptr,
                                        count, position[sl], kDflashRingCapacity, 1e-6f, s);
        }
        CUDA_CHECK(cudaStreamSynchronize(s));
        for (int sl = 0; sl < kSlots; ++sl) {
            for (int l = 0; l < kDflashLayers; ++l) {
                const std::size_t ring_bytes = std::size_t(kDflashRingCapacity) * kDflashKvDim * sizeof(bf16);
                const std::string lt = tag + " slot " + std::to_string(sl) + " layer " + std::to_string(l);
                expect_equal(bat[sl]->dflash_k_ring(l), ref[sl]->dflash_k_ring(l), ring_bytes, lt + " K ring", s);
                expect_equal(bat[sl]->dflash_v_ring(l), ref[sl]->dflash_v_ring(l), ring_bytes, lt + " V ring", s);
            }
        }
        for (int b = 0; b < B; ++b) {
            const int sl = st.slots[std::size_t(b)];
            if (sl == kPad) continue;
            position[sl] += std::min(seqs[std::size_t(b)].valid, use_commit ? st.commits[std::size_t(b)] : W);
        }
        ++step_index;
    }
    std::printf("  dflash ring write: %zu steps, W in {1,4,8}, padding, n_commit, ring wraparound "
                "(slot 0 at %d)\n", steps.size(), position[0]);
}

// ---------------------------------------------------------------------------------------------
// (f) Batched raw-greedy pick (2B): each greedy row picks and counts what step_greedy_decode_1
// picks and counts for that row alone; sampled rows are left alone.
// ---------------------------------------------------------------------------------------------
__global__ void plant_kernel(float* logits, std::int32_t vocab, int row, int id, float v) {
    logits[std::size_t(row) * vocab + id] = v;
}

void test_batch_greedy(cudaStream_t s) {
    constexpr int B = 8;
    const std::int32_t vocab = dims::kVocab;
    DeviceBuffer d_logits(std::size_t(B) * vocab * sizeof(float));
    fill(as<float>(d_logits), std::size_t(B) * vocab, 4242, -30.0f, 30.0f, s);
    // Ties (lower id wins): row 1 at two distant ids, row 2 at the last two ids, row 3 at id 0 and
    // the last id, row 4 at two adjacent ids.
    const auto plant = [&](int row, int id, float v) {
        plant_kernel<<<1, 1, 0, s>>>(as<float>(d_logits), vocab, row, id, v);
        CUDA_CHECK(cudaGetLastError());
    };
    plant(1, 777, 99.0f);
    plant(1, 200001, 99.0f);
    plant(2, vocab - 2, 77.0f);
    plant(2, vocab - 1, 77.0f);
    plant(3, 0, 55.0f);
    plant(3, vocab - 1, 55.0f);
    plant(4, 5000, 31.0f);
    plant(4, 4999, 31.0f);
    const int greedy[B] = {1, 1, 1, 1, 1, 0, 1, 0};

    // Per-row configs + counts (batched), and a fresh copy for each reference call.
    std::vector<DeviceBuffer> counts_bat, counts_ref, cfg_bat, cfg_ref;
    for (int b = 0; b < B; ++b) {
        counts_bat.emplace_back(std::size_t(vocab) * sizeof(std::int32_t));
        counts_ref.emplace_back(std::size_t(vocab) * sizeof(std::int32_t));
        counts_bat.back().fill(0);
        counts_ref.back().fill(0);
        cfg_bat.emplace_back(sizeof(SamplingConfig));
        cfg_ref.emplace_back(sizeof(SamplingConfig));
        SamplingConfig c{};
        c.token_counts = as<std::int32_t>(counts_bat.back());
        cfg_bat.back().copy_from_host(&c, sizeof(c));
        c.token_counts = as<std::int32_t>(counts_ref.back());
        cfg_ref.back().copy_from_host(&c, sizeof(c));
    }
    model::BatchStepInDev in{};
    for (int b = 0; b < B; ++b) {
        in.seqs[b]      = BatchSeq{b, 100 + b, 0, 1};
        in.positions[b] = 100 + b;
        in.configs[b]   = as<SamplingConfig>(cfg_bat[std::size_t(b)]);
        in.greedy[b]    = greedy[b];
    }
    in.B = B;
    DeviceBuffer d_in(sizeof(model::BatchStepInDev)), d_out(sizeof(model::BatchStepOutDev)),
        d_scratch(sizeof(model::BatchStepScratch));
    d_in.copy_from_host(&in, sizeof(in));
    std::vector<std::int32_t> sentinel(model::kBatchMaxRows, -5);
    d_out.copy_from_host(sentinel.data(), sentinel.size() * sizeof(std::int32_t));
    d_scratch.fill(0);
    for (int rep = 0; rep < 2; ++rep) {  // a second launch checks the scratch was left zeroed
        model::step_batch_greedy(as<float>(d_logits), vocab, B, as<model::BatchStepInDev>(d_in),
                                 as<model::BatchStepOutDev>(d_out),
                                 as<model::BatchStepScratch>(d_scratch), s);
    }
    const auto got = download<std::int32_t>(d_out.p, model::kBatchMaxRows, s);

    DeviceBuffer d_sin(sizeof(model::StepInDev)), d_sout(sizeof(model::StepOutDev)),
        d_sscr(sizeof(model::StepScratch));
    model::StepInDev sin{};
    sin.k = 0;
    d_sin.copy_from_host(&sin, sizeof(sin));
    d_sscr.fill(0);
    int pass = 0;
    for (int b = 0; b < B; ++b) {
        if (!greedy[b]) {
            check(got[std::size_t(b)] == -5, "batch greedy: sampled row " + std::to_string(b) + " untouched");
            expect_zero(counts_bat[std::size_t(b)].p, std::size_t(vocab) * sizeof(std::int32_t),
                        "batch greedy: sampled row counts", s);
            continue;
        }
        for (int rep = 0; rep < 2; ++rep) {
            model::step_greedy_decode_1(as<float>(d_logits) + std::size_t(b) * vocab, vocab,
                                        as<model::StepInDev>(d_sin), as<model::StepOutDev>(d_sout),
                                        as<model::StepScratch>(d_sscr),
                                        as<SamplingConfig>(cfg_ref[std::size_t(b)]), false, s);
        }
        const auto sout = download<model::StepOutDev>(d_sout.p, 1, s);
        check(got[std::size_t(b)] == sout[0].licensed[0],
              "batch greedy: row " + std::to_string(b) + " picks " + std::to_string(got[std::size_t(b)]) +
                  ", single picks " + std::to_string(sout[0].licensed[0]));
        expect_equal(counts_bat[std::size_t(b)].p, counts_ref[std::size_t(b)].p,
                     std::size_t(vocab) * sizeof(std::int32_t), "batch greedy: row counts", s);
        ++pass;
    }
    check(got[1] == 777 && got[2] == vocab - 2 && got[3] == 0 && got[4] == 4999,
          "batch greedy: lower id wins ties");
    std::printf("  batch greedy: %d greedy rows of %d match step_greedy_decode_1 (ties, counts)\n",
                pass, B);
}

// Stage 2C: per-entry drafting inside a batched graph reads the context rings through the slot
// view table; dflash_swa_attention_view must equal dflash_swa_attention on the resolved rings.
void test_dflash_swa_view(cudaStream_t s) {
    model::StateOptions opt;
    opt.max_context = 8192;
    opt.has_mtp     = false;
    opt.has_dflash  = true;
    std::vector<std::unique_ptr<model::ModelState>> st;
    std::vector<const model::ModelState*> table;
    for (int i = 0; i < 3; ++i) {
        st.push_back(std::make_unique<model::ModelState>(opt));
        st.back()->reset(s);
        table.push_back(st.back().get());
        for (int l = 0; l < kDflashLayers; ++l) {
            const std::size_t n = std::size_t(kDflashRingCapacity) * kDflashKvDim;
            fill(st.back()->dflash_k_ring(l), n, 700 + 10 * i + l, -2.0f, 2.0f, s);
            fill(st.back()->dflash_v_ring(l), n, 800 + 10 * i + l, -2.0f, 2.0f, s);
        }
    }
    const model::BatchStateViews views(table);
    constexpr int B = kDflashBlockSize;
    DeviceBuffer q(std::size_t(B) * kDflashQHeads * kDflashHeadDim * sizeof(bf16)),
        kb(std::size_t(B) * kDflashKvDim * sizeof(bf16)), vb(std::size_t(B) * kDflashKvDim * sizeof(bf16)),
        ws(dflash_attn_workspace_bytes()), out_a(std::size_t(B) * kDflashQHeads * kDflashHeadDim * sizeof(bf16)),
        out_b(std::size_t(B) * kDflashQHeads * kDflashHeadDim * sizeof(bf16)),
        frontier(sizeof(std::int32_t)), seqs(sizeof(BatchSeq) * 4);
    fill(as<bf16>(q), std::size_t(B) * kDflashQHeads * kDflashHeadDim, 11, -1.0f, 1.0f, s);
    fill(as<bf16>(kb), std::size_t(B) * kDflashKvDim, 12, -2.0f, 2.0f, s);
    fill(as<bf16>(vb), std::size_t(B) * kDflashKvDim, 13, -2.0f, 2.0f, s);
    const BatchSeq table_seqs[4] = {{2, 0, 0, 1}, {0, 0, 0, 1}, {1, 0, 0, 1}, {0, 0, 0, 0}};
    seqs.copy_from_host(table_seqs, sizeof(table_seqs));
    int cases = 0;
    for (const int fr : {37, 1500, 5000}) {
        frontier.copy_from_host(&fr, sizeof(fr));
        for (int entry = 0; entry < 3; ++entry) {
            const int slot  = table_seqs[entry].slot;
            const int layer = (entry * 2 + fr) % kDflashLayers;
            for (const bool causal : {true, false}) {
                dflash_swa_attention(as<bf16>(q), as<bf16>(kb), as<bf16>(vb),
                                     st[std::size_t(slot)]->dflash_k_ring(layer),
                                     st[std::size_t(slot)]->dflash_v_ring(layer), as<std::int32_t>(frontier),
                                     B, kDflashSlidingWindow, kDflashRingCapacity, causal,
                                     as<bf16>(out_a), as<float>(ws), s);
                dflash_swa_attention_view(as<bf16>(q), as<bf16>(kb), as<bf16>(vb), views.dflash(),
                                          as<BatchSeq>(seqs), entry, layer, as<std::int32_t>(frontier),
                                          B, kDflashSlidingWindow, kDflashRingCapacity, causal,
                                          as<bf16>(out_b), as<float>(ws), s);
                expect_equal(out_a.p, out_b.p, out_a.bytes,
                             "dflash swa view: frontier " + std::to_string(fr) + " entry " +
                                 std::to_string(entry),
                             s);
                ++cases;
            }
        }
    }
    std::printf("  dflash swa view: %d cases equal the direct-ring attention\n", cases);
}

// ---------------------------------------------------------------------------------------------
// Batched DFlash2 drafter kernels: every launcher over nb draft blocks must equal the single-block
// launcher on each block's slice, bit for bit (scrambled slot table, unequal ring fill, frontiers
// across the 2048-row ring, strided per-entry inputs, greedy and sampled selector rows).
// ---------------------------------------------------------------------------------------------
__global__ void fill_bytes_kernel(std::uint8_t* p, std::size_t n, std::uint64_t seed, unsigned mask) {
    const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
    for (std::size_t i = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x; i < n;
         i += stride) {
        p[i] = static_cast<std::uint8_t>(mix64(seed * 0x9E3779B97F4A7C15ULL + i) & mask);
    }
}

void fill_bytes(void* p, std::size_t n, std::uint64_t seed, unsigned mask, cudaStream_t s) {
    fill_bytes_kernel<<<512, 256, 0, s>>>(static_cast<std::uint8_t*>(p), n, seed, mask);
    CUDA_CHECK(cudaGetLastError());
}

void test_dflash_batched_drafter(cudaStream_t s) {
    constexpr int R  = kDflashBlockSize;   // 8 rows per block
    constexpr int S  = kDflashDraftSlots;  // 7 selector rows per block
    constexpr int H  = kDflashHidden;
    constexpr int QKV = kDflashHidden + 2 * kDflashKvDim;
    constexpr int E  = kDflashMaxBatchEntries;
    constexpr int kVocab = 4096;    // embed / lm_head rows of this test
    constexpr int kLocal = 32768;   // draft-vocabulary logits per row
    constexpr int kAnchorStride = 3, kPos0Stride = 2, kAddStride = 5, kSuppStride = 4 + kDflashMaxSupplement;
    constexpr int kDraftStride = 11;
    const float eps = 1e-6f;
    auto bf = [](std::size_t n) { return DeviceBuffer(n * sizeof(bf16)); };

    // Shared inputs (sized for E blocks).
    DeviceBuffer table = bf(std::size_t(kVocab) * H), ln = bf(H), base = bf(4 * H);
    fill(as<bf16>(table), std::size_t(kVocab) * H, 901, -1.0f, 1.0f, s);
    fill(as<bf16>(ln), H, 902, 0.5f, 1.5f, s);
    fill(as<bf16>(base), 4 * H, 903, -0.5f, 0.5f, s);
    std::vector<std::int32_t> anchors(E * kAnchorStride), pos0(E * kPos0Stride), add(E * kAddStride);
    const int frontiers[E] = {37, 2041, 1500, 6000, 2048, 0, 4095, 777};  // with add below
    for (int e = 0; e < E; ++e) {
        anchors[std::size_t(e) * kAnchorStride] = (e * 977 + 13) % kVocab;
        add[std::size_t(e) * kAddStride]        = e % 4;
        pos0[std::size_t(e) * kPos0Stride]      = frontiers[e] - e % 4;
    }
    DeviceBuffer d_anchor(anchors.size() * 4), d_pos0(pos0.size() * 4), d_add(add.size() * 4);
    upload(d_anchor.p, anchors, s);
    upload(d_pos0.p, pos0, s);
    upload(d_add.p, add, s);

    // Ring states: 3 slots, scrambled per entry.
    model::StateOptions opt;
    opt.max_context = 8192;
    opt.has_mtp     = false;
    opt.has_dflash  = true;
    std::vector<std::unique_ptr<model::ModelState>> st;
    std::vector<const model::ModelState*> tbl;
    for (int i = 0; i < 3; ++i) {
        st.push_back(std::make_unique<model::ModelState>(opt));
        st.back()->reset(s);
        tbl.push_back(st.back().get());
        for (int l = 0; l < kDflashLayers; ++l) {
            const std::size_t n = std::size_t(kDflashRingCapacity) * kDflashKvDim;
            fill(st.back()->dflash_k_ring(l), n, 1700 + 10 * i + l, -2.0f, 2.0f, s);
            fill(st.back()->dflash_v_ring(l), n, 1800 + 10 * i + l, -2.0f, 2.0f, s);
        }
    }
    const model::BatchStateViews views(tbl);
    std::vector<BatchSeq> seqs(E);
    for (int e = 0; e < E; ++e) seqs[std::size_t(e)] = {(e * 2 + 1) % 3, 0, 0, 1};
    DeviceBuffer d_seqs(sizeof(BatchSeq) * E);
    upload(d_seqs.p, seqs, s);

    // NVFP4 weights (quantized from random BF16 like the drafter's own load path).
    constexpr int I = 6144;
    DeviceBuffer w_o = bf(std::size_t(H) * H), w_gu = bf(std::size_t(2 * I) * H), w_dn = bf(std::size_t(H) * I);
    fill(as<bf16>(w_o), std::size_t(H) * H, 911, -0.05f, 0.05f, s);
    fill(as<bf16>(w_gu), std::size_t(2 * I) * H, 912, -0.05f, 0.05f, s);
    fill(as<bf16>(w_dn), std::size_t(H) * I, 913, -0.05f, 0.05f, s);
    DeviceBuffer o_c(std::size_t(H) * H / 2), o_s(std::size_t(H) * H / 16), o_s2(std::size_t(H) * 4);
    DeviceBuffer gu_c(std::size_t(2 * I) * H / 2), gu_s(std::size_t(2 * I) * H / 16), gu_s2(std::size_t(2 * I) * 4);
    DeviceBuffer dn_c(std::size_t(H) * I / 2), dn_s(std::size_t(H) * I / 16), dn_s2(std::size_t(H) * 4);
    dflash_quantize_bf16_to_nvfp4(as<bf16>(w_o), H, H, false, as<std::uint8_t>(o_c), as<std::uint8_t>(o_s), as<float>(o_s2), s);
    dflash_quantize_bf16_to_nvfp4(as<bf16>(w_gu), 2 * I, H, true, as<std::uint8_t>(gu_c), as<std::uint8_t>(gu_s), as<float>(gu_s2), s);
    dflash_quantize_bf16_to_nvfp4(as<bf16>(w_dn), H, I, false, as<std::uint8_t>(dn_c), as<std::uint8_t>(dn_s), as<float>(dn_s2), s);

    // Supplement / top-k / selector inputs.
    DeviceBuffer lm_codes(std::size_t(kVocab) * H), lm_scales = bf(kVocab);
    fill_bytes(lm_codes.p, lm_codes.bytes, 921, 0x77u, s);  // E4M3 without NaN / huge values
    fill(as<bf16>(lm_scales), kVocab, 922, 0.001f, 0.01f, s);
    std::vector<std::int32_t> supp(std::size_t(E) * kSuppStride, 0);
    const int counts[E] = {0, 17, 512, 1, 300, 64, 0, 255};
    for (int e = 0; e < E; ++e) {
        supp[std::size_t(e) * kSuppStride] = counts[e];
        for (int j = 0; j < kDflashMaxSupplement; ++j) {
            supp[std::size_t(e) * kSuppStride + 4 + std::size_t(j)] = (j * 131 + e * 17) % kVocab;
        }
    }
    DeviceBuffer d_supp(supp.size() * 4);
    upload(d_supp.p, supp, s);
    std::vector<std::int32_t> idmap(kLocal);
    for (int v = 0; v < kLocal; ++v) idmap[std::size_t(v)] = (v * 7 + 3) % (2 * kLocal);
    DeviceBuffer d_idmap(idmap.size() * 4);
    upload(d_idmap.p, idmap, s);
    DeviceBuffer pred_cb = bf(std::size_t(2 * kLocal) * kDflashSelectorRank),
                 succ_cb = bf(std::size_t(2 * kLocal) * kDflashSelectorRank);
    fill(as<bf16>(pred_cb), std::size_t(2 * kLocal) * kDflashSelectorRank, 931, -0.2f, 0.2f, s);
    fill(as<bf16>(succ_cb), std::size_t(2 * kLocal) * kDflashSelectorRank, 932, -0.2f, 0.2f, s);
    std::vector<SamplingConfig> cfgs(E);
    std::vector<std::uint32_t> seqv(E);
    for (int e = 0; e < E; ++e) {
        SamplingConfig& c = cfgs[std::size_t(e)];
        if (e % 3 != 0) {
            c.temperature = e % 3 == 1 ? 1.0f : 0.7f;
            c.seed        = 5;  // shared seed: only the per-entry seq / frontier separate the draws
            for (int j = 0; j < 8; ++j) {
                c.draft_temp_scale[j] = 0.8f + 0.05f * float(j);
                c.draft_cut[j]        = e == 4 ? 0.9f : 1.0f;
            }
        }
        seqv[std::size_t(e)] = 100u + std::uint32_t(e) * 3u;
    }
    DeviceBuffer d_cfg(sizeof(SamplingConfig) * E), d_seq(4 * E);
    upload(d_cfg.p, cfgs, s);
    upload(d_seq.p, seqv, s);

    int cases = 0;
    for (const int nb : {3, 8}) {
        const std::string tag = "dflash batched nb=" + std::to_string(nb) + " ";
        const std::size_t rows = std::size_t(nb) * R;
        // 1. Embed (+ frontier) with strided anchor / pos0 / add.
        DeviceBuffer xb = bf(rows * H), nbuf = bf(rows * H), xr = bf(rows * H), nr = bf(rows * H);
        DeviceBuffer fb(4 * E), fr(4 * E);
        dflash_embed_block_batched(as<bf16>(table), as<std::int32_t>(d_anchor), kAnchorStride, 7,
                                   as<bf16>(ln), nb, eps, as<bf16>(xb), as<bf16>(nbuf),
                                   as<std::int32_t>(d_pos0), kPos0Stride, as<std::int32_t>(d_add),
                                   kAddStride, as<std::int32_t>(fb), s);
        for (int e = 0; e < nb; ++e) {
            dflash_embed_block(as<bf16>(table), as<std::int32_t>(d_anchor) + e * kAnchorStride, 7,
                               as<bf16>(ln), R, eps, as<bf16>(xr) + std::size_t(e) * R * H,
                               as<bf16>(nr) + std::size_t(e) * R * H,
                               as<std::int32_t>(d_pos0) + e * kPos0Stride,
                               as<std::int32_t>(d_add) + e * kAddStride, as<std::int32_t>(fr) + e, s);
        }
        expect_equal(xb.p, xr.p, rows * H * 2, tag + "embed x", s);
        expect_equal(nbuf.p, nr.p, rows * H * 2, tag + "embed norm", s);
        expect_equal(fb.p, fr.p, std::size_t(nb) * 4, tag + "embed frontier", s);
        ++cases;

        // 2. Conv prepare / finish (norm_start_row 0 and 1).
        DeviceBuffer proj = bf(rows * 512), yb = bf(rows * H), yr = bf(rows * H);
        fill(as<bf16>(proj), rows * 512, 941 + nb, -0.5f, 0.5f, s);
        dflash_conv_prepare_batched(as<bf16>(nbuf), as<bf16>(proj), as<bf16>(base), nb, as<bf16>(yb), s);
        for (int e = 0; e < nb; ++e) {
            dflash_conv_prepare(as<bf16>(nbuf) + std::size_t(e) * R * H, as<bf16>(proj) + std::size_t(e) * R * 512,
                                as<bf16>(base), R, as<bf16>(yr) + std::size_t(e) * R * H, s);
        }
        expect_equal(yb.p, yr.p, rows * H * 2, tag + "conv prepare", s);
        for (const int nsr : {0, 1}) {
            DeviceBuffer resb = bf(rows * H), resr = bf(rows * H), ob = bf(rows * H), orf = bf(rows * H);
            CUDA_CHECK(cudaMemcpyAsync(resb.p, xb.p, rows * H * 2, cudaMemcpyDeviceToDevice, s));
            CUDA_CHECK(cudaMemcpyAsync(resr.p, xb.p, rows * H * 2, cudaMemcpyDeviceToDevice, s));
            CUDA_CHECK(cudaMemsetAsync(ob.p, 0x5A, ob.bytes, s));
            CUDA_CHECK(cudaMemsetAsync(orf.p, 0x5A, orf.bytes, s));
            dflash_conv_finish_add_rmsnorm_batched(as<bf16>(yb), as<bf16>(proj), as<bf16>(base),
                                                   as<bf16>(resb), as<bf16>(ln), nb, nsr, eps,
                                                   as<bf16>(ob), s);
            for (int e = 0; e < nb; ++e) {
                dflash_conv_finish_add_rmsnorm(as<bf16>(yb) + std::size_t(e) * R * H,
                                               as<bf16>(proj) + std::size_t(e) * R * 512, as<bf16>(base),
                                               as<bf16>(resr) + std::size_t(e) * R * H, as<bf16>(ln), R,
                                               nsr, eps, as<bf16>(orf) + std::size_t(e) * (R - nsr) * H, s);
            }
            expect_equal(resb.p, resr.p, rows * H * 2, tag + "conv finish residual nsr " + std::to_string(nsr), s);
            expect_equal(ob.p, orf.p, rows * H * 2, tag + "conv finish norm nsr " + std::to_string(nsr), s);
            ++cases;
        }

        // 3. Q/K norm + RoPE at per-entry frontiers.
        DeviceBuffer qkv = bf(rows * QKV), qb = bf(rows * H), kb = bf(rows * kDflashKvDim),
                     vb = bf(rows * kDflashKvDim), qr = bf(rows * H), kr = bf(rows * kDflashKvDim),
                     vr = bf(rows * kDflashKvDim);
        fill(as<bf16>(qkv), rows * QKV, 951 + nb, -2.0f, 2.0f, s);
        dflash_qk_norm_rope_batched(as<bf16>(qkv), as<bf16>(ln), as<bf16>(ln) + 128, as<std::int32_t>(fb),
                                    nb, eps, as<bf16>(qb), as<bf16>(kb), as<bf16>(vb), s);
        for (int e = 0; e < nb; ++e) {
            dflash_qk_norm_rope(as<bf16>(qkv) + std::size_t(e) * R * QKV, as<bf16>(ln), as<bf16>(ln) + 128,
                                as<std::int32_t>(fb) + e, R, eps, as<bf16>(qr) + std::size_t(e) * R * H,
                                as<bf16>(kr) + std::size_t(e) * R * kDflashKvDim,
                                as<bf16>(vr) + std::size_t(e) * R * kDflashKvDim, s);
        }
        expect_equal(qb.p, qr.p, qb.bytes, tag + "rope q", s);
        expect_equal(kb.p, kr.p, kb.bytes, tag + "rope k", s);
        expect_equal(vb.p, vr.p, vb.bytes, tag + "rope v", s);
        ++cases;

        // 4. Sliding-window attention through the scrambled slot table.
        DeviceBuffer ws_b(std::size_t(E) * dflash_attn_workspace_bytes()), ws_r(dflash_attn_workspace_bytes());
        DeviceBuffer ab = bf(rows * H), ar = bf(rows * H);
        for (const bool causal : {true, false}) {
            const int layer = causal ? 2 : 4;
            dflash_swa_attention_batched(as<bf16>(qb), as<bf16>(kb), as<bf16>(vb), views.dflash(),
                                         as<BatchSeq>(d_seqs), layer, as<std::int32_t>(fb), nb,
                                         kDflashSlidingWindow, kDflashRingCapacity, causal,
                                         as<bf16>(ab), as<float>(ws_b), s);
            for (int e = 0; e < nb; ++e) {
                dflash_swa_attention_view(as<bf16>(qb) + std::size_t(e) * R * H,
                                          as<bf16>(kb) + std::size_t(e) * R * kDflashKvDim,
                                          as<bf16>(vb) + std::size_t(e) * R * kDflashKvDim, views.dflash(),
                                          as<BatchSeq>(d_seqs), e, layer, as<std::int32_t>(fb) + e, R,
                                          kDflashSlidingWindow, kDflashRingCapacity, causal,
                                          as<bf16>(ar) + std::size_t(e) * R * H, as<float>(ws_r), s);
            }
            expect_equal(ab.p, ar.p, ab.bytes, tag + "swa causal " + std::to_string(causal), s);
            ++cases;
        }

        // 5. NVFP4 o_proj and MLP.
        DeviceBuffer lb = bf(rows * H), lr = bf(rows * H), hb = bf(rows * I), hr = bf(rows * I);
        dflash_linear_nvfp4_b8_batched(as<bf16>(ab), as<std::uint8_t>(o_c), as<std::uint8_t>(o_s),
                                       as<float>(o_s2), H, nb, as<bf16>(lb), s);
        for (int e = 0; e < nb; ++e) {
            dflash_linear_nvfp4_b8(as<bf16>(ab) + std::size_t(e) * R * H, as<std::uint8_t>(o_c),
                                   as<std::uint8_t>(o_s), as<float>(o_s2), H,
                                   as<bf16>(lr) + std::size_t(e) * R * H, s);
        }
        expect_equal(lb.p, lr.p, lb.bytes, tag + "nvfp4 o_proj", s);
        dflash_mlp_nvfp4_batched(as<bf16>(yb), as<std::uint8_t>(gu_c), as<std::uint8_t>(gu_s), as<float>(gu_s2),
                                 as<std::uint8_t>(dn_c), as<std::uint8_t>(dn_s), as<float>(dn_s2), nb,
                                 as<bf16>(hb), as<bf16>(lb), s);
        for (int e = 0; e < nb; ++e) {
            dflash_mlp_nvfp4(as<bf16>(yb) + std::size_t(e) * R * H, as<std::uint8_t>(gu_c),
                             as<std::uint8_t>(gu_s), as<float>(gu_s2), as<std::uint8_t>(dn_c),
                             as<std::uint8_t>(dn_s), as<float>(dn_s2), as<bf16>(hr) + std::size_t(e) * R * I,
                             as<bf16>(lr) + std::size_t(e) * R * H, s);
        }
        expect_equal(hb.p, hr.p, hb.bytes, tag + "nvfp4 mlp gate_up", s);
        expect_equal(lb.p, lr.p, lb.bytes, tag + "nvfp4 mlp down", s);
        cases += 2;

        // 6. Supplement scoring, top-k (stage 1 row-local, stage 2 with supplements), selector.
        const std::size_t srows = std::size_t(nb) * S;
        DeviceBuffer sl_b(srows * kDflashMaxSupplement * 4), sl_r(srows * kDflashMaxSupplement * 4);
        CUDA_CHECK(cudaMemsetAsync(sl_b.p, 0, sl_b.bytes, s));
        CUDA_CHECK(cudaMemsetAsync(sl_r.p, 0, sl_r.bytes, s));
        dflash_score_supplement_fp8_batched(as<bf16>(nbuf), nb, as<std::uint8_t>(lm_codes),
                                            as<bf16>(lm_scales), as<std::int32_t>(d_supp) + 4,
                                            as<std::int32_t>(d_supp), kSuppStride, as<float>(sl_b), s);
        for (int e = 0; e < nb; ++e) {
            dflash_score_supplement_fp8(as<bf16>(nbuf) + std::size_t(e) * S * H, S,
                                        as<std::uint8_t>(lm_codes), as<bf16>(lm_scales),
                                        as<std::int32_t>(d_supp) + std::size_t(e) * kSuppStride + 4,
                                        as<std::int32_t>(d_supp) + std::size_t(e) * kSuppStride,
                                        as<float>(sl_r) + std::size_t(e) * S * kDflashMaxSupplement, s);
        }
        expect_equal(sl_b.p, sl_r.p, sl_b.bytes, tag + "supplement logits", s);
        DeviceBuffer logits(srows * kLocal * 4), tws(std::size_t(E) * dflash_topk_workspace_bytes());
        fill(as<float>(logits), srows * kLocal, 961 + nb, -10.0f, 0.5f, s);
        dflash_topk16_stage1(as<float>(logits), int(srows), kLocal, as<unsigned long long>(tws), s);
        DeviceBuffer vb2(srows * 16 * 4), ib2(srows * 16 * 4), vr2(srows * 16 * 4), ir2(srows * 16 * 4);
        dflash_topk16_stage2_batched(as<unsigned long long>(tws), nb, as<std::int32_t>(d_idmap), as<float>(vb2),
                                     as<std::int32_t>(ib2), as<float>(sl_b), as<std::int32_t>(d_supp) + 4,
                                     as<std::int32_t>(d_supp), kSuppStride, s);
        for (int e = 0; e < nb; ++e) {
            dflash_topk16_stage2(as<unsigned long long>(tws) + std::size_t(e) * S * kDflashTopkTiles * 16, S,
                                 as<std::int32_t>(d_idmap), as<float>(vr2) + std::size_t(e) * S * 16,
                                 as<std::int32_t>(ir2) + std::size_t(e) * S * 16, s,
                                 as<float>(sl_b) + std::size_t(e) * S * kDflashMaxSupplement,
                                 as<std::int32_t>(d_supp) + std::size_t(e) * kSuppStride + 4,
                                 as<std::int32_t>(d_supp) + std::size_t(e) * kSuppStride);
        }
        expect_equal(vb2.p, vr2.p, vb2.bytes, tag + "topk vals", s);
        expect_equal(ib2.p, ir2.p, ib2.bytes, tag + "topk ids", s);
        DeviceBuffer g(srows * kDflashSelectorRank * 4);
        fill(as<float>(g), srows * kDflashSelectorRank, 971 + nb, -1.0f, 1.0f, s);
        DeviceBuffer db(std::size_t(E) * kDraftStride * 4), dr(std::size_t(E) * kDraftStride * 4),
            distb(sizeof(DraftDistribution) * E * S), distr(sizeof(DraftDistribution) * E * S);
        for (DeviceBuffer* b : {&db, &dr, &distb, &distr}) CUDA_CHECK(cudaMemsetAsync(b->p, 0xA5, b->bytes, s));
        dflash_select_candidates_batched(as<float>(vb2), as<std::int32_t>(ib2), as<float>(g), as<bf16>(pred_cb),
                                         as<bf16>(succ_cb), as<std::int32_t>(d_anchor), kAnchorStride,
                                         as<std::int32_t>(fb), as<std::uint32_t>(d_seq),
                                         as<SamplingConfig>(d_cfg), nb, as<std::int32_t>(db), kDraftStride,
                                         as<DraftDistribution>(distb), s);
        for (int e = 0; e < nb; ++e) {
            dflash_select_candidates(as<float>(vb2) + std::size_t(e) * S * 16, as<std::int32_t>(ib2) + std::size_t(e) * S * 16,
                                     as<float>(g) + std::size_t(e) * S * kDflashSelectorRank, as<bf16>(pred_cb),
                                     as<bf16>(succ_cb), as<std::int32_t>(d_anchor) + e * kAnchorStride,
                                     as<std::int32_t>(fb) + e, as<std::uint32_t>(d_seq) + e,
                                     as<SamplingConfig>(d_cfg) + e, S, as<std::int32_t>(dr) + e * kDraftStride,
                                     as<DraftDistribution>(distr) + std::size_t(e) * S, s, 0, true);
        }
        expect_equal(db.p, dr.p, db.bytes, tag + "selector drafts", s);
        expect_equal(distb.p, distr.p, distb.bytes, tag + "selector distributions", s);
        cases += 3;
    }

    // 7. FP8 projections (conv kernel_projection, fused qkv, draft head) against linear_fp8 per block.
    {
        constexpr int kHeadN = 32768;
        DeviceBuffer conv_c(std::size_t(512) * H), conv_s = bf(512), qkv_c(std::size_t(QKV) * H),
            qkv_s = bf(QKV), head_c(std::size_t(kHeadN) * H), head_s = bf(kHeadN);
        fill_bytes(conv_c.p, conv_c.bytes, 981, 0xF7u, s);  // signed E4M3 without NaN
        fill_bytes(qkv_c.p, qkv_c.bytes, 982, 0xF7u, s);
        fill_bytes(head_c.p, head_c.bytes, 983, 0xF7u, s);
        fill(as<bf16>(conv_s), 512, 984, 0.001f, 0.01f, s);
        fill(as<bf16>(qkv_s), QKV, 985, 0.001f, 0.01f, s);
        fill(as<bf16>(head_s), kHeadN, 986, 0.001f, 0.01f, s);
        DeviceBuffer xin = bf(std::size_t(E) * R * H);
        fill(as<bf16>(xin), std::size_t(E) * R * H, 987, -2.0f, 2.0f, s);
        const Fp8RowWeight conv_w{as<std::uint8_t>(conv_c), as<bf16>(conv_s), 512, H};
        const Fp8RowWeight qkv_w{as<std::uint8_t>(qkv_c), as<bf16>(qkv_s), QKV, H};
        const Fp8RowWeight head_w{as<std::uint8_t>(head_c), as<bf16>(head_s), kHeadN, H};
        for (int nb = 1; nb <= E; ++nb) {
            const std::string tag = "dflash fp8 nb=" + std::to_string(nb) + " ";
            DeviceBuffer cb = bf(std::size_t(nb) * R * 512), cr = bf(std::size_t(nb) * R * 512);
            DeviceBuffer qb = bf(std::size_t(nb) * R * QKV), qr = bf(std::size_t(nb) * R * QKV);
            DeviceBuffer hb(std::size_t(nb) * S * kHeadN * 4), hr(std::size_t(nb) * S * kHeadN * 4);
            for (DeviceBuffer* b : {&cb, &cr, &qb, &qr, &hb, &hr}) CUDA_CHECK(cudaMemsetAsync(b->p, 0xA5, b->bytes, s));
            const bool ok =
                dflash_fp8_conv_proj_batched(as<bf16>(xin), conv_w.codes, conv_w.scales, 512, H, nb, as<bf16>(cb), s) &&
                dflash_fp8_qkv_batched(as<bf16>(xin), qkv_w.codes, qkv_w.scales, QKV, H, nb, as<bf16>(qb), s) &&
                dflash_fp8_draft_head_batched(as<bf16>(xin), head_w.codes, head_w.scales, kHeadN, H, nb, as<float>(hb), s);
            if (!ok) throw std::runtime_error(tag + "launcher rejected a drafter shape");
            for (int e = 0; e < nb; ++e) {
                linear_fp8(as<bf16>(xin) + std::size_t(e) * R * H, R, conv_w,
                           linear_store_bf16(as<bf16>(cr) + std::size_t(e) * R * 512), nullptr, 0, s);
                linear_fp8(as<bf16>(xin) + std::size_t(e) * R * H, R, qkv_w,
                           linear_store_bf16(as<bf16>(qr) + std::size_t(e) * R * QKV), nullptr, 0, s);
                linear_fp8(as<bf16>(xin) + std::size_t(e) * S * H, S, head_w,
                           linear_store_f32(as<float>(hr) + std::size_t(e) * S * kHeadN), nullptr, 0, s);
            }
            expect_equal(cb.p, cr.p, cb.bytes, tag + "conv kernel_projection", s);
            expect_equal(qb.p, qr.p, qb.bytes, tag + "qkv_proj", s);
            expect_equal(hb.p, hr.p, hb.bytes, tag + "draft head", s);
            cases += 3;
        }
        if (dflash_fp8_qkv_batched(as<bf16>(xin), qkv_w.codes, qkv_w.scales, 2048, H, 2, as<bf16>(xin), s)) {
            throw std::runtime_error("dflash fp8: qkv launcher accepted N=2048");
        }
    }
    std::printf("  dflash batched drafter: %d kernel cases equal the single-block launchers\n", cases);
}

// ---------------------------------------------------------------------------------------------
// Stage 2C: batched verification acceptance. Each entry of speculative_accept_batched /
// step_batch_greedy_verify must equal 2.1's single-sequence call for that sequence (k = its live
// drafts) on the same logits rows, drafts, draft distributions, config, counts and length:
// speculative_accept for k >= 1, sample() + step_finish_single for k = 0 (non-raw-greedy), and
// step_greedy_verify_accept / step_greedy_decode_1 for raw greedy entries.
// ---------------------------------------------------------------------------------------------
enum class AcceptKind {
    SampledCoupled,   // temp 1, top_p 0.95, top_k 20, draft distributions (draft_kind 1)
    SampledPenalty,   // temp 0.7, presence + frequency penalties, one-hot drafts
    GreedyPenalty,    // temp 0, presence penalty
    RawGreedy,        // temp 0, nothing else (argmax kernels)
    RelaxedGreedy,    // temp 0, FLy relaxation
    SampledRelaxed,   // temp 0.8, FLy relaxation, coupled
    SampledMinP,      // temp 1.2, min_p, top_k 7
    SampledPlain,     // temp 1, top_k 20, one-hot drafts
};

struct AcceptRound {
    int B;
    int W;
    std::vector<AcceptKind> kinds;
    std::vector<int> extents;
};

void test_batch_accept(cudaStream_t s) {
    using model::StepOutDev;
    const std::int32_t vocab = dims::kVocab;
    const std::vector<AcceptRound> rounds = {
        {8, 4,
         {AcceptKind::SampledCoupled, AcceptKind::SampledPenalty, AcceptKind::GreedyPenalty,
          AcceptKind::RawGreedy, AcceptKind::RelaxedGreedy, AcceptKind::SampledRelaxed,
          AcceptKind::SampledMinP, AcceptKind::SampledPlain},
         {3, 3, 3, 3, 2, 3, 0, 1}},
        {4, 8,
         {AcceptKind::SampledCoupled, AcceptKind::GreedyPenalty, AcceptKind::RawGreedy,
          AcceptKind::SampledRelaxed},
         {7, 7, 7, 4}},
        {8, 1,
         {AcceptKind::SampledCoupled, AcceptKind::SampledPenalty, AcceptKind::GreedyPenalty,
          AcceptKind::RawGreedy, AcceptKind::RelaxedGreedy, AcceptKind::SampledRelaxed,
          AcceptKind::SampledMinP, AcceptKind::SampledPlain},
         {0, 0, 0, 0, 0, 0, 0, 0}},
        {3, 2, {AcceptKind::SampledPenalty, AcceptKind::RawGreedy, AcceptKind::SampledCoupled},
         {1, 0, 0}},
        {6, 3,
         {AcceptKind::SampledPlain, AcceptKind::SampledCoupled, AcceptKind::RawGreedy,
          AcceptKind::SampledCoupled, AcceptKind::SampledPenalty, AcceptKind::RawGreedy},
         {2, 2, 1, 1, 2, 2}},
        // 16 rows (step D widths): 8 x 2 mixed, and an all-raw-greedy round (the sampled
        // acceptance kernels skip every entry and must still order the commit after the verdicts).
        {8, 2,
         {AcceptKind::SampledMinP, AcceptKind::RawGreedy, AcceptKind::SampledCoupled,
          AcceptKind::GreedyPenalty, AcceptKind::SampledRelaxed, AcceptKind::RelaxedGreedy,
          AcceptKind::SampledPenalty, AcceptKind::SampledPlain},
         {1, 1, 0, 1, 1, 0, 1, 1}},
        {4, 4,
         {AcceptKind::RawGreedy, AcceptKind::RawGreedy, AcceptKind::RawGreedy,
          AcceptKind::RawGreedy},
         {3, 2, 0, 3}},
    };
    constexpr int kMaxB = 8;
    std::size_t ws_bytes = 0;
    for (const AcceptRound& r : rounds) {
        ws_bytes = std::max(ws_bytes, speculative_accept_batched_workspace_bytes(vocab, r.B, r.W));
    }
    DeviceBuffer d_ws(ws_bytes), d_ref_ws(speculative_accept_workspace_bytes(vocab, 7)),
        d_sample_ws(sampling_workspace_bytes(vocab, 1));
    d_ws.fill(0);
    d_ref_ws.fill(0);
    d_sample_ws.fill(0);
    DeviceBuffer d_logits(std::size_t(64) * vocab * sizeof(float));
    DeviceBuffer d_in(sizeof(model::BatchVerifyInDev)), d_out(sizeof(model::BatchVerifyOutDev)),
        d_scr(sizeof(model::BatchVerifyScratch));
    d_scr.fill(0);
    DeviceBuffer d_sin(sizeof(model::StepInDev)), d_sout(sizeof(StepOutDev)),
        d_sscr(sizeof(model::StepScratch)), d_ctl(sizeof(GdnStepControl));
    d_sscr.fill(0);
    d_ctl.fill(0);
    std::vector<DeviceBuffer> counts_bat, counts_ref, cfg_bat, cfg_ref, dist_bat, dist_ref;
    for (int b = 0; b < kMaxB; ++b) {
        counts_bat.emplace_back(std::size_t(vocab) * sizeof(std::int32_t));
        counts_ref.emplace_back(std::size_t(vocab) * sizeof(std::int32_t));
        cfg_bat.emplace_back(sizeof(SamplingConfig));
        cfg_ref.emplace_back(sizeof(SamplingConfig));
        dist_bat.emplace_back(sizeof(DraftDistribution) * model::kStepMaxTokens);
        dist_ref.emplace_back(sizeof(DraftDistribution) * model::kStepMaxTokens);
    }
    const auto plant = [&](int row, int id, float v) {
        plant_kernel<<<1, 1, 0, s>>>(as<float>(d_logits), vocab, row, id, v);
        CUDA_CHECK(cudaGetLastError());
    };

    int compared = 0, accepted_total = 0, sampled_entries = 0;
    for (std::size_t ri = 0; ri < rounds.size(); ++ri) {
        const AcceptRound& r = rounds[ri];
        const int B = r.B, W = r.W;
        fill(as<float>(d_logits), std::size_t(B) * W * vocab, 9000 + ri, -8.0f, 8.0f, s);
        model::BatchVerifyInDev in{};
        std::vector<std::vector<std::int32_t>> drafts(static_cast<std::size_t>(B));
        std::vector<SamplingConfig> cfgs(static_cast<std::size_t>(B));
        for (int b = 0; b < B; ++b) {
            const AcceptKind kind = r.kinds[std::size_t(b)];
            const int extent      = r.extents[std::size_t(b)];
            SamplingConfig c{};
            c.seed = 0x1234567ULL * (ri + 1) + 977ULL * b;
            switch (kind) {
            case AcceptKind::SampledCoupled: c.temperature = 1.0f; c.top_p = 0.95f; break;
            case AcceptKind::SampledPenalty:
                c.temperature = 0.7f; c.presence_penalty = 1.5f; c.frequency_penalty = 0.25f;
                break;
            case AcceptKind::GreedyPenalty: c.presence_penalty = 2.0f; break;
            case AcceptKind::RawGreedy: break;
            case AcceptKind::RelaxedGreedy: c.spec_relaxed_tau = 0.6f; c.spec_relaxed_entropy = 0.5f; break;
            case AcceptKind::SampledRelaxed:
                c.temperature = 0.8f; c.spec_relaxed_tau = 0.4f; c.spec_relaxed_entropy = 0.3f;
                break;
            case AcceptKind::SampledMinP: c.temperature = 1.2f; c.min_p = 0.05f; c.top_k = 7; break;
            case AcceptKind::SampledPlain: c.temperature = 1.0f; break;
            }
            cfgs[std::size_t(b)] = c;
            const bool coupled =
                kind == AcceptKind::SampledCoupled || kind == AcceptKind::SampledRelaxed;
            // Drafts: column j holds d_j at a high logit, a close competitor, and every entry
            // has one weak draft (likely rejected) so corrections and bonuses both occur.
            const int weak = extent > 0 ? int((b + ri) % std::size_t(extent + 1)) : 0;
            std::vector<DraftDistribution> dist(model::kStepMaxTokens);
            for (int j = 0; j < W - 1; ++j) {
                const int d = 1000 + 37 * b + 101 * j + 7 * int(ri);
                drafts[std::size_t(b)].push_back(d);
                in.drafts[b][j] = d;
                const int row = b * W + j;
                plant(row, d, j == weak ? 7.95f : 9.5f);
                plant(row, d + 1, 9.2f);
                plant(row, 50 + j, 8.9f);
                DraftDistribution& q = dist[std::size_t(j)];
                q.n        = 4;
                q.ids[0]   = d;      q.probs[0] = 0.55f;
                q.ids[1]   = d + 1;  q.probs[1] = 0.25f;
                q.ids[2]   = 50 + j; q.probs[2] = 0.15f;
                q.ids[3]   = 7 + j;  q.probs[3] = 0.05f;
            }
            dist_bat[std::size_t(b)].copy_from_host(dist.data(), sizeof(DraftDistribution) * dist.size());
            dist_ref[std::size_t(b)].copy_from_host(dist.data(), sizeof(DraftDistribution) * dist.size());
            // Token counts: earlier occurrences of some drafts and competitors (penalty overlay).
            std::vector<std::int32_t> counts(std::size_t(vocab), 0);
            for (int j = 0; j < W - 1; j += 2) counts[std::size_t(drafts[std::size_t(b)][std::size_t(j)] + 1)] = 2;
            counts[50] = 1;
            counts_bat[std::size_t(b)].copy_from_host(counts.data(), counts.size() * sizeof(std::int32_t));
            counts_ref[std::size_t(b)].copy_from_host(counts.data(), counts.size() * sizeof(std::int32_t));
            c.token_counts = as<std::int32_t>(counts_bat[std::size_t(b)]);
            cfg_bat[std::size_t(b)].copy_from_host(&c, sizeof(c));
            c.token_counts = as<std::int32_t>(counts_ref[std::size_t(b)]);
            cfg_ref[std::size_t(b)].copy_from_host(&c, sizeof(c));

            in.seqs[b]       = BatchSeq{b, 300 + 11 * b, 0, extent + 1};
            for (int j = 0; j < W; ++j) {
                in.tokens[b * W + j]    = j == 0 ? 42 : (j <= extent ? in.drafts[b][j - 1] : 42);
                in.positions[b * W + j] = 300 + 11 * b + std::min(j, extent);
            }
            in.k[b]          = extent;
            in.length[b]     = 290 + 13 * b;
            in.draft_kind[b] = coupled ? 1 : 0;
            in.greedy[b]     = kind == AcceptKind::RawGreedy ? 1 : 0;
            in.configs[b]    = as<SamplingConfig>(cfg_bat[std::size_t(b)]);
            in.dists[b]      = as<DraftDistribution>(dist_bat[std::size_t(b)]);
            sampled_entries += kind == AcceptKind::RawGreedy ? 0 : 1;
        }
        in.B = B;
        in.W = W;
        d_in.copy_from_host(&in, sizeof(in));
        d_out.fill(0xEE);
        auto* din  = as<model::BatchVerifyInDev>(d_in);
        auto* dout = as<model::BatchVerifyOutDev>(d_out);
        SpecAcceptBatchArgs a;
        a.drafts           = &din->drafts[0][0];
        a.drafts_stride    = model::kStepMaxTokens;
        a.extent           = din->k;
        a.in_length        = din->length;
        a.configs          = din->configs;
        a.dists            = din->dists;
        a.draft_kind       = din->draft_kind;
        a.skip             = din->greedy;
        a.positions        = din->positions;
        a.positions_stride = W;
        a.licensed         = dout->out[0].licensed;
        a.licensed_count   = &dout->out[0].licensed_count;
        a.accepted         = &dout->out[0].accepted;
        a.anchor           = &dout->out[0].anchor;
        a.length           = &dout->out[0].length;
        a.out_stride       = model::kStepOutStride;
        model::step_batch_greedy_verify(as<float>(d_logits), vocab, B, W, din, dout,
                                        as<model::BatchVerifyScratch>(d_scr), s);
        speculative_accept_batched(as<float>(d_logits), B, W, vocab, a, d_ws.p, ws_bytes, s);
        const auto got = download<model::BatchVerifyOutDev>(d_out.p, 1, s)[0];

        for (int b = 0; b < B; ++b) {
            const AcceptKind kind = r.kinds[std::size_t(b)];
            const int extent      = r.extents[std::size_t(b)];
            const float* rows     = as<float>(d_logits) + std::size_t(b) * W * vocab;
            auto* cref            = as<SamplingConfig>(cfg_ref[std::size_t(b)]);
            model::StepInDev sin{};
            for (int j = 0; j < W; ++j) {
                sin.tokens[j]    = in.tokens[b * W + j];
                sin.positions[j] = in.positions[b * W + j];
            }
            for (int j = 0; j < extent; ++j) sin.drafts[j] = in.drafts[b][j];
            sin.k          = extent;
            sin.length     = in.length[b];
            sin.draft_kind = in.draft_kind[b];
            d_sin.copy_from_host(&sin, sizeof(sin));
            d_sout.fill(0xEE);
            auto* psin  = as<model::StepInDev>(d_sin);
            auto* psout = as<StepOutDev>(d_sout);
            if (kind == AcceptKind::RawGreedy) {
                if (extent == 0) {
                    model::step_greedy_decode_1(rows, vocab, psin, psout, as<model::StepScratch>(d_sscr),
                                                cref, false, s);
                } else {
                    model::step_greedy_verify_accept(rows, extent + 1, vocab, psin, psout,
                                                     as<model::StepScratch>(d_sscr),
                                                     as<GdnStepControl>(d_ctl), cref, false, s);
                }
            } else if (extent == 0) {
                sample(rows, 1, vocab, cref, psin->positions, kSamplePurposeDecode, psout->licensed,
                       d_sample_ws.p, d_sample_ws.bytes, s);
                model::step_finish_single(psin, psout, s);
            } else {
                speculative_accept(psout->target, rows, psin->drafts, &psin->k, extent, vocab, cref,
                                   &psout->length, &psout->anchor, psout->licensed,
                                   &psout->licensed_count, &psout->accepted, d_ref_ws.p,
                                   d_ref_ws.bytes, s, as<DraftDistribution>(dist_ref[std::size_t(b)]),
                                   &psin->draft_kind, &psin->length, nullptr);
            }
            const StepOutDev ref = download<StepOutDev>(d_sout.p, 1, s)[0];
            const StepOutDev& g  = got.out[b];
            const std::string tag =
                "batch accept: round " + std::to_string(ri) + " entry " + std::to_string(b);
            bool same = g.licensed_count == ref.licensed_count && g.accepted == ref.accepted &&
                        g.anchor == ref.anchor && g.length == ref.length &&
                        ref.licensed_count >= 1 && ref.licensed_count <= extent + 1;
            for (int i = 0; same && i < ref.licensed_count; ++i) same = g.licensed[i] == ref.licensed[i];
            check(same, tag + ": count " + std::to_string(g.licensed_count) + "/" +
                            std::to_string(ref.licensed_count) + " anchor " + std::to_string(g.anchor) +
                            "/" + std::to_string(ref.anchor) + " length " + std::to_string(g.length) +
                            "/" + std::to_string(ref.length));
            expect_equal(counts_bat[std::size_t(b)].p, counts_ref[std::size_t(b)].p,
                         std::size_t(vocab) * sizeof(std::int32_t), tag + " counts", s);
            accepted_total += ref.accepted;
            ++compared;
        }
    }
    check(accepted_total > 0, "batch accept: some drafts accepted");
    std::printf("  batch accept: %d entries (%d non-raw-greedy) in %zu rounds match 2.1 single-"
                "sequence acceptance (%d drafts accepted)\n",
                compared, sampled_entries, rounds.size(), accepted_total);
}

}  // namespace

// The drafter K/V projection workspace (dflash_context_proj writes every drafter layer's rows of
// a step at once) holds kDflashLayers x the rows of a batched verify step, also with a prefill
// chunk smaller than that.
void test_workspace_rows() {
    model::WorkspaceOptions o;
    o.max_tokens = 64;
    o.batch_rows = model::WorkspaceOptions::kBatchRows;
    o.logit_rows = o.batch_rows;
    o.max_blocks = 1024;
    o.has_dflash = true;
    model::WorkspaceBuffer wb(o);
    const model::Workspace& w = wb.get();
    const std::size_t want_rows = std::size_t(kDflashLayers) * std::size_t(o.batch_rows);
    check(std::size_t(w.dflash_ctx_kv_rows) >= want_rows, "workspace: dflash_ctx_kv_rows");
    const auto carved = std::size_t(reinterpret_cast<const char*>(w.dflash_x) -
                                    reinterpret_cast<const char*>(w.dflash_ctx_kv));
    check(carved >= want_rows * 2 * kDflashKvDim * sizeof(__nv_bfloat16),
          "workspace: dflash_ctx_kv carve covers the batched projection");
}

// KV spill: a slot's KV above its initial mapping survives spill -> release_growth -> unspill bit
// for bit, also restored in two parts (a live reuse first, the rest later), and the state outside
// the position regions is never touched. The spill holds exactly the format's bytes per token
// (KV planes plus the indexer block keys, bf16, FP8 or FP4), which VRAM admission and the spill
// budget count.
void test_kv_spill(QsaKvFormat format, IdxKeys idx_keys) {
    model::StateOptions opt;
    opt.max_context = 16384;
    opt.kv_format   = format;
    opt.idx_keys    = idx_keys;
    opt.has_mtp     = true;
    opt.has_dflash  = true;
    model::ModelState st(opt);
    if (!st.is_vmm()) {
        std::printf("  kv spill: skipped (no CUDA VMM)\n");
        return;
    }
    const int32_t used = 10000;  // past the initial mapping and one grow step
    const int32_t part = 6000;
    st.ensure_capacity(used);
    const auto regions = model::ModelState::position_regions(opt);
    std::vector<std::vector<unsigned char>> want;
    for (std::size_t r = 0; r < regions.size(); ++r) {
        std::vector<unsigned char> h(regions[r].bytes_below(used));
        for (std::size_t i = 0; i < h.size(); ++i) h[i] = static_cast<unsigned char>((i * 131 + r * 17) >> 3);
        CUDA_CHECK(cudaMemcpy(st.base() + regions[r].offset, h.data(), h.size(), cudaMemcpyHostToDevice));
        want.push_back(std::move(h));
    }
    const std::size_t ple_bytes = std::size_t(dims::kPleConvState) * dims::kStreamHidden * 2;
    std::vector<unsigned char> ple(ple_bytes, 0x3C);
    CUDA_CHECK(cudaMemcpy(st.ple_conv_state(), ple.data(), ple_bytes, cudaMemcpyHostToDevice));
    const auto matches = [&](int32_t upto) {
        bool ok = true;
        for (std::size_t r = 0; r < regions.size(); ++r) {
            std::vector<unsigned char> h(regions[r].bytes_below(upto));
            CUDA_CHECK(cudaMemcpy(h.data(), st.base() + regions[r].offset, h.size(), cudaMemcpyDeviceToHost));
            ok = ok && std::memcmp(h.data(), want[r].data(), h.size()) == 0;
        }
        return ok;
    };

    model::KvSpill spill;
    const int32_t from = st.initial_tokens();
    st.spill_positions(spill, from, used);
    check(spill.data.size() == st.spill_bytes(from, used) && spill.data.size() > 0, "spill: size");
    // Per QSA cache: 4 KV planes (BF16: 2) and the block keys, one 128-wide row per 4 tokens.
    const std::size_t planes = format == QsaKvFormat::BF16 ? 3 : 5;
    check(regions.size() % planes == 0, "spill: regions per QSA cache");
    const std::size_t per_token =
        regions.size() / planes *
        (kernels::qsa_kv_bytes_per_token(format) + kernels::indexer_key_bytes(idx_keys) / 4);
    const std::size_t page = kernels::kQsaKvPageTokens;
    check(spill.data.size() == ((std::size_t(used) + page - 1) / page * page - from) * per_token,
          "spill: the format's bytes per token");
    const std::size_t freed = st.release_growth();
    check(freed > 0 && st.mapped_tokens() == from, "spill: growth released");
    st.unspill_positions(spill, part);
    check(st.mapped_tokens() >= part && st.mapped_tokens() < used, "spill: partial restore maps its part");
    check(matches(part), "spill: partial restore is exact");
    st.unspill_positions(spill, used);
    check(matches(used), "spill: full restore is exact");
    std::vector<unsigned char> ple_after(ple_bytes);
    CUDA_CHECK(cudaMemcpy(ple_after.data(), st.ple_conv_state(), ple_bytes, cudaMemcpyDeviceToHost));
    check(ple_after == ple, "spill: state outside the position regions untouched");
    std::printf("  kv spill %s%s: %.1f MiB (%zu B/token) for positions [%d, %d), restored\n",
                format_name(format),
                idx_keys != IdxKeys::BF16 ? (std::string(" idx-") + idx_keys_name(idx_keys)).c_str() : "",
                double(spill.data.size()) / double(1 << 20), per_token, from, used);
}

int main() {
    cudaStream_t s = nullptr;
    CUDA_CHECK(cudaStreamCreate(&s));
    CUDA_CHECK(cudaMalloc(&g_diff, 2 * sizeof(unsigned long long)));
    int sms = 0;
    CUDA_CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0));
    std::printf("test_batching: %d SMs, qsa_attention_splits(1..8) =", sms);
    for (int w = 1; w <= kMaxBatchWidth; ++w) std::printf(" %d", qsa_attention_splits(w));
    std::printf("\n");

    // Positions per step follow from the commits: slot 0 starts at 2045 (dense until 2050),
    // slot 1 at 130, slot 2 at 61 (crosses the 64-token page), slot 3 at 4093 (crosses 4096).
    const std::vector<QsaStep> k8v8_steps = {
        {8, {2, 0, kPad, 3, 1}, {3, 6, 0, 1, 5}},  // slot 0: 2045..2052 crosses dense -> sparse
        {1, {1, 3, 0, 2}, {1, 1, 1, 1}},           // slot 0 decodes at 2051: first sparse query
        {4, {3, 1, kPad, 2, 0}, {2, 4, 0, 1, 3}},  // slot 3: 4095..4098 across the 4096 boundary
        {6, {0, 2, 3, 1}, {6, 2, 6, 1}},
        {7, {2, 3, 1, 0}, {7, 3, 2, 4}},
        {8, {0, kPad, 1, kPad, 2, kPad, 3, kPad}, {2, 0, 8, 0, 3, 0, 5, 0}},  // 64 rows
        {1, {3}, {1}},
        {5, {1, 2}, {5, 1}},
    };
    const std::vector<QsaStep> other_steps = {
        {8, {2, 0, kPad, 3, 1}, {3, 6, 0, 1, 5}},
        {1, {1, 3, 0, 2}, {1, 1, 1, 1}},
        {3, {0, 1, 2, 3}, {2, 3, 1, 2}},
    };

    try {
        {
            SlotStates st(QsaKvFormat::K8V8, s);
            const model::BatchStateViews views(st.table());
            test_state_views(st, views, s);
            test_ple_gather(s);
            test_ple_mix(st, views, s);
            test_gdn(st, views, s);
            test_qsa(QsaKvFormat::K8V8, st, views, 3, k8v8_steps, s);
        }
        for (QsaKvFormat f : {QsaKvFormat::K8V4, QsaKvFormat::K4V4, QsaKvFormat::BF16}) {
            SlotStates st(f, s);
            const model::BatchStateViews views(st.table());
            test_qsa(f, st, views, model::kMtpCache, other_steps, s);
        }
        for (IdxKeys keys : {IdxKeys::FP8, IdxKeys::FP4}) {
            SlotStates st(QsaKvFormat::K8V8, s, keys);
            const model::BatchStateViews views(st.table());
            test_qsa(QsaKvFormat::K8V8, st, views, 3, k8v8_steps, s);
        }
        test_dflash_ring(s);
        test_batch_greedy(s);
        test_batch_accept(s);
        test_dflash_swa_view(s);
        test_dflash_batched_drafter(s);
        test_workspace_rows();
        test_kv_spill(QsaKvFormat::K8V8, IdxKeys::BF16);
        test_kv_spill(QsaKvFormat::K4V4, IdxKeys::FP8);
        test_kv_spill(QsaKvFormat::K8V4, IdxKeys::FP8);
        test_kv_spill(QsaKvFormat::K8V8, IdxKeys::FP4);
        test_kv_spill(QsaKvFormat::BF16, IdxKeys::FP4);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FAIL exception: %s\n", e.what());
        ++g_failures;
    }

    CUDA_CHECK(cudaStreamSynchronize(s));
    CUDA_CHECK(cudaFree(g_diff));
    CUDA_CHECK(cudaStreamDestroy(s));
    if (g_failures != 0) {
        std::fprintf(stderr, "test_batching: %d of %d checks FAILED\n", g_failures, g_checks);
        return 1;
    }
    std::printf("test_batching: all %d checks passed (bit-exact)\n", g_checks);
    return 0;
}
