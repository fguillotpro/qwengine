// Prefill grouped NVFP4 MoE kernels for Qwen4-35B-A3B.
// Adapted from ingine:native/src/kernels/prefill/{moe,wgemm}.cu (Apache-2.0):
//   H = 2048, I = 512, E = 256, TOPK = 8.
//   Softmax-renormalized top-8 routing, on-the-fly NVFP4 decoding into BF16 MMA tiles,
//   separate gate/up scale_2 per expert, standard SwiGLU, fused shared-expert + 4-stream GR write.

#include "kernels/moe/moe.h"

#include "core/device.h"
#include "kernels/common/l2.cuh"
#include "kernels/common/math.h"
#include "kernels/common/pdl.cuh"
#include "kernels/common/mma.cuh"
#include "kernels/common/nvfp4_codec.cuh"
#include "kernels/common/score_id_order.cuh"
#include <cstring>

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>

namespace qwengine::kernels {
namespace {

constexpr int kHidden  = dims::kHidden;       // 2048
constexpr int kInter   = dims::kExpertInter;  // 512
constexpr int kExperts = dims::kExperts;      // 256
constexpr int kTopK    = dims::kTopK;         // 8

__device__ __forceinline__ unsigned smem_addr(const void* ptr) {
    return static_cast<unsigned>(__cvta_generic_to_shared(ptr));
}

__device__ __forceinline__ void ldmatrix_x4(unsigned& r0, unsigned& r1, unsigned& r2, unsigned& r3,
                                            unsigned addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
                 : "r"(addr));
}

__device__ __forceinline__ void mma_bf16(float (&c)[4], const unsigned (&a)[4], unsigned b0,
                                         unsigned b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void cp_async16(void* smem_dst, const void* gmem_src,
                                           int src_bytes = 16) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                 :
                 : "r"(smem_addr(smem_dst)), "l"(gmem_src), "r"(src_bytes));
}

__device__ __forceinline__ void cp_async4(void* smem_dst, const void* gmem_src) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n"
                 :
                 : "r"(smem_addr(smem_dst)), "l"(gmem_src));
}

__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n"); }

template <int Groups>
__device__ __forceinline__ void cp_wait() {
    asm volatile("cp.async.wait_group %0;\n" : : "n"(Groups));
}

__device__ __forceinline__ float bf_lo(std::uint32_t u) { return __uint_as_float(u << 16); }
__device__ __forceinline__ float bf_hi(std::uint32_t u) { return __uint_as_float(u & 0xffff0000u); }

__device__ __forceinline__ std::uint16_t f2bf_bits(float x) {
    return __bfloat16_as_ushort(__float2bfloat16_rn(x));
}

__device__ __forceinline__ std::uint32_t pack_bf16x2(float lo, float hi) {
    return std::uint32_t(f2bf_bits(lo)) | (std::uint32_t(f2bf_bits(hi)) << 16);
}

__device__ __forceinline__ float2 e4m3x2_to_float2(std::uint16_t u) {
    return float2_from_e4m3x2(u);
}

template <int Chunks>
__device__ __forceinline__ int swz(int row, int chunk) {
    return row * (Chunks * 8) + ((chunk ^ (row & 7)) << 3);
}

int moe_tile_rows(int T) {
    if (T <= 32) return 8;
    if (T <= 64) return 16;
    if (T <= 256) return 32;
    if (current_device_supports_nvfp4_mma()) return 64;
    return T <= 512 ? 32 : 128;
}

int moe_max_tiles_for(int T, int tr) {
    const int pairs = T * kTopK;
    return std::min(kExperts, pairs) + pairs / tr;
}

int moe_tiles_capacity(int max_T) {
    return std::max({moe_max_tiles_for(std::min(max_T, 32), 8),
                     moe_max_tiles_for(std::min(max_T, 64), 16),
                     moe_max_tiles_for(std::min(max_T, 256), 32),
                     moe_max_tiles_for(max_T, 64)});
}

// ------------------------------------------------------------------------------------- router

__global__ void prefill_topk_kernel(const float* __restrict__ logits, int ld, int T,
                                    int* __restrict__ idx, float* __restrict__ wts,
                                    int* __restrict__ counts) {
    const int t    = static_cast<int>(blockIdx.x) * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const int lane = static_cast<int>(threadIdx.x) & 31;
    if (t >= T) return;
    const float* row = logits + static_cast<std::int64_t>(t) * ld;

    std::uint64_t keys[8];
    std::uint64_t my_best = 0ull;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const std::uint64_t key = score_id_order_key(row[lane + i * 32], lane + i * 32);
        keys[i]                 = key;
        if (key > my_best) my_best = key;
    }

    int my_sel_e   = 0;
    float my_sel_v = 0.0f;
    float vmax     = 0.0f;
#pragma unroll
    for (int k = 0; k < kTopK; ++k) {
        std::uint64_t win = my_best;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const std::uint64_t other = __shfl_xor_sync(0xffffffffu, win, o);
            if (other > win) win = other;
        }
        if (k == 0) vmax = score_from_order_key(win);
        if (lane == k) {
            my_sel_e = id_from_order_key(win);
            my_sel_v = score_from_order_key(win);
        }
        if (my_best == win) {
            std::uint64_t next = 0ull;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                if (keys[i] == win) {
                    keys[i] = 0ull;
                } else if (keys[i] > next) {
                    next = keys[i];
                }
            }
            my_best = next;
        }
    }

    if (lane < kTopK) {
        const float w_raw = expf(my_sel_v - vmax);
        float wsum        = w_raw;
        wsum += __shfl_xor_sync(0xffu, wsum, 4);
        wsum += __shfl_xor_sync(0xffu, wsum, 2);
        wsum += __shfl_xor_sync(0xffu, wsum, 1);
        const float inv_w                             = wsum > 0.0f ? (1.0f / wsum) : 0.0f;
        idx[static_cast<std::size_t>(t) * kTopK + lane] = my_sel_e;
        wts[static_cast<std::size_t>(t) * kTopK + lane] = w_raw * inv_w;
        atomicAdd(counts + my_sel_e, 1);
    }
}

// Parallel 8-warp exclusive prefix sum over kExperts (256) counts, tile table emit, and
// optional single-CTA scatter for small T (T <= 256). For T > 256, stores offs[e] into
// w.counts[e] and triggers prefill_route_scatter_kernel across multiple SMs via PDL.
template <bool ScatterHere>
__global__ void __launch_bounds__(256)
prefill_route_plan_kernel(const int* __restrict__ idx, int T, int TR, MoePrefillWorkspace w) {
    if constexpr (!ScatterHere) pdl_trigger();
    __shared__ int warp_c[8], warp_t[8], offs[kExperts], cursor[kExperts];
    const int tid  = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;

    const int c = w.counts[tid];
    const int t = (c + TR - 1) / TR;
    int ci = c, ti = t;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
        const int nc = __shfl_up_sync(0xffffffffu, ci, d);
        const int nt = __shfl_up_sync(0xffffffffu, ti, d);
        if (lane >= d) {
            ci += nc;
            ti += nt;
        }
    }
    if (lane == 31) {
        warp_c[warp] = ci;
        warp_t[warp] = ti;
    }
    if constexpr (ScatterHere) cursor[tid] = 0;
    __syncthreads();

    int c_base = 0, t_base = 0;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        if (j < warp) {
            c_base += warp_c[j];
            t_base += warp_t[j];
        }
    }
    const int my_off   = c_base + ci - c;
    const int my_tile0 = t_base + ti - t;
    if (tid == kExperts - 1) *w.tiles_n = my_tile0 + t;

    if constexpr (ScatterHere) {
        offs[tid] = my_off;
    } else {
        w.counts[tid] = my_off;
    }
    for (int i = 0; i * TR < c; ++i) {
        w.tiles[my_tile0 + i] = make_int4(tid, my_off + i * TR, min(TR, c - i * TR), 0);
    }

    if constexpr (ScatterHere) {
        __syncthreads();
        const int pairs = T * kTopK;
        for (int p = tid; p < pairs; p += 256) {
            const int e   = idx[p];
            const int pos = offs[e] + atomicAdd(&cursor[e], 1);
            w.pair_token[pos] = p / kTopK;
            w.pair_dst[pos]   = p;
        }
    }
}

__global__ void __launch_bounds__(256, 4)
prefill_route_scatter_kernel(const int* __restrict__ idx, int T, MoePrefillWorkspace w) {
    __shared__ int local_cnt[kExperts], local_off[kExperts];
    const int tid = static_cast<int>(threadIdx.x);
    local_cnt[tid] = 0;
    pdl_wait();
    const int* g_idx = pdl_coherent(idx);
    int* g_counts    = pdl_coherent(w.counts);
    __syncthreads();

    const int pairs   = T * kTopK;
    const int chunk   = (pairs + static_cast<int>(gridDim.x) - 1) / static_cast<int>(gridDim.x);
    const int p_begin = static_cast<int>(blockIdx.x) * chunk;
    const int p_end   = min(pairs, p_begin + chunk);

    for (int p = p_begin + tid; p < p_end; p += 256) {
        atomicAdd(&local_cnt[g_idx[p]], 1);
    }
    __syncthreads();

    const int c    = local_cnt[tid];
    local_off[tid] = (c > 0) ? atomicAdd(&g_counts[tid], c) : 0;
    local_cnt[tid] = 0;
    __syncthreads();

    for (int p = p_begin + tid; p < p_end; p += 256) {
        const int e       = g_idx[p];
        const int pos     = local_off[e] + atomicAdd(&local_cnt[e], 1);
        w.pair_token[pos] = p / kTopK;
        w.pair_dst[pos]   = p;
    }
}

// ------------------------------------------------------------------------------------- grouped GEMM

enum class Mode { Up, Down };

constexpr int TN = 128, BK = 64, AS = 3, NT = 256, KCH = BK / 8;

template <int K, int TM>
struct Cfg {
    static constexpr int CODE_ROW = K / 2;
    static constexpr int SCALE_ROW = K / 16;
    static constexpr int WK = 128;
    static constexpr int R = WK / BK;   // 2
    static constexpr int KC = K / WK;   // 16 (Up) or 4 (Down)
    static constexpr bool SWIZZLE_W = (TM == 16);
    static constexpr int WS = (TM == 32) ? 6 : 3;
    static_assert(R * (WS - 1) >= AS);
    static constexpr int WCODE = WK / 2;                          // 64
    static constexpr int WSTRIDE = SWIZZLE_W ? WCODE : WCODE + 16;  // 64 (2 CTAs/SM) or 80
    static constexpr int W_BYTES = TN * WSTRIDE;
    static constexpr int A_BYTES = TM * BK * 2;
    static constexpr int SC_BYTES = TN * SCALE_ROW;
    static constexpr int OFF_W = AS * A_BYTES;
    static constexpr int OFF_SC = OFF_W + WS * W_BYTES;
    static constexpr int SMEM = (OFF_SC + SC_BYTES + 15) / 16 * 16;
    static_assert(K % WK == 0 && SMEM <= 101376);
};

struct GemmArgs {
    const std::uint8_t* codes = nullptr;
    const std::uint8_t* scales = nullptr;
    const float* factors0 = nullptr;  // gate_factor (Up) or w2_factor (Down)
    const float* factors1 = nullptr;  // up_factor (Up) or w2_factor (Down)
    const std::uint16_t* a = nullptr;
    MoePrefillWorkspace w;
    std::uint16_t* out = nullptr;
};

template <int MT, int TM, class After>
__device__ __forceinline__ void mma_step(float (&acc)[TM / 16][2][4], const std::uint16_t* A,
                                         const unsigned (&b)[BK / 16][2][2], int lane,
                                         After&& after) {
#pragma unroll
    for (int kk = 0; kk < BK / 16; ++kk) {
        unsigned a[MT][4];
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
            ldmatrix_x4(a[mt][0], a[mt][1], a[mt][2], a[mt][3],
                        smem_addr(A + swz<KCH>(mt * 16 + (lane & 15), kk * 2 + (lane >> 4))));
        }
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
            mma_bf16(acc[mt][0], a[mt], b[kk][0][0], b[kk][0][1]);
            mma_bf16(acc[mt][1], a[mt], b[kk][1][0], b[kk][1][1]);
        }
        after(kk);
    }
}

template <Mode MODE, int K, int TM>
__global__ void __launch_bounds__(NT, TM == 16 ? 2 : 1) wgemm_kernel(const GemmArgs g) {
    constexpr int KS = K / BK;
    constexpr int NE = MODE == Mode::Up ? 2 * kInter : kHidden;
    using C = Cfg<K, TM>;
    extern __shared__ __align__(128) unsigned char smem[];
    unsigned char* a_smem = smem;
    unsigned char* w_smem = smem + C::OFF_W;
    std::uint8_t* sc_smem = smem + C::OFF_SC;
    const int tid = static_cast<int>(threadIdx.x), lane = tid & 31, warp = tid >> 5;

    constexpr int NTILES_N = NE / TN;
    const int tile_idx = static_cast<int>(blockIdx.x) / NTILES_N;
    if (tile_idx >= *g.w.tiles_n) return;
    const int4 tile = g.w.tiles[tile_idx];
    const int e = tile.x, pb = tile.y, n = tile.z;
    const int n0 = (static_cast<int>(blockIdx.x) % NTILES_N) * TN;
    const std::uint8_t* code_tile = g.codes + (static_cast<std::int64_t>(e) * NE + n0) * C::CODE_ROW;
    const std::uint8_t* scale_tile =
        g.scales + (static_cast<std::int64_t>(e) * NE + n0) * C::SCALE_ROW;

    constexpr int kLoadA = (TM + 31) / 32;
    const std::uint16_t* arow[kLoadA];
#pragma unroll
    for (int i = 0; i < kLoadA; ++i) {
        const int r = (tid >> 3) + 32 * i;
        const int rr = r < n ? r : 0;
        if constexpr (MODE == Mode::Up) {
            arow[i] = g.a + static_cast<std::size_t>(g.w.pair_token[pb + rr]) * K;
        } else {
            arow[i] = g.a + static_cast<std::size_t>(pb + rr) * K;
        }
    }

    auto load_a = [&](int ks) {
        std::uint16_t* A = reinterpret_cast<std::uint16_t*>(a_smem + (ks % AS) * C::A_BYTES);
#pragma unroll
        for (int i = 0; i < kLoadA; ++i) {
            const int r = (tid >> 3) + 32 * i, c = tid & 7;
            if (TM >= 32 || r < TM) {
                cp_async16(A + swz<KCH>(r, c), arow[i] + ks * BK + c * 8, r < n ? 16 : 0);
            }
        }
    };
    auto load_w = [&](int chunk) {
        unsigned char* ws = w_smem + (chunk % C::WS) * C::W_BYTES;
        constexpr int CPR = C::WCODE / 16;
#pragma unroll
        for (int i = 0; i < TN * CPR / NT; ++i) {
            const int id = tid + i * NT, row = id / CPR, ch = id % CPR;
            const int sw_ch = C::SWIZZLE_W ? (ch ^ (row & 3)) : ch;
            cp_async16(ws + row * C::WSTRIDE + sw_ch * 16,
                       code_tile + static_cast<std::int64_t>(row) * C::CODE_ROW + chunk * C::WCODE +
                           ch * 16);
        }
    };
    auto issue = [&](int j) {
        if (j < KS) load_a(j);
        cp_commit();
    };

    for (int id = tid; id < C::SC_BYTES / 4; id += NT) {
        cp_async4(sc_smem + id * 4,
                  scale_tile + (id * 4 / C::SCALE_ROW) * static_cast<std::int64_t>(C::SCALE_ROW) +
                      (id * 4) % C::SCALE_ROW);
    }
#pragma unroll
    for (int j = 0; j < C::WS - 1; ++j)
        if (j < C::KC) load_w(j);
#pragma unroll
    for (int j = 0; j < AS - 1; ++j) issue(j);

    const int c = lane & 3;
    const float f0 = __ldg(g.factors0 + e);
    const float f1 = MODE == Mode::Up ? __ldg(g.factors1 + e) : f0;
    const int mact = min((n + 15) / 16, TM / 16);
    float acc[TM / 16][2][4];
#pragma unroll
    for (int a = 0; a < TM / 16; ++a)
#pragma unroll
        for (int b = 0; b < 2; ++b)
            acc[a][b][0] = acc[a][b][1] = acc[a][b][2] = acc[a][b][3] = 0.f;

    auto scales_of = [&](int ks, __nv_bfloat162 (&sc)[2][4]) {
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            const int row = warp * 16 + nt * 8 + (lane >> 2);
            const std::uint32_t s4 =
                *reinterpret_cast<const std::uint32_t*>(sc_smem + row * C::SCALE_ROW + ks * 4);
            const float2 lo = e4m3x2_to_float2(std::uint16_t(s4 & 0xffff));
            const float2 hi = e4m3x2_to_float2(std::uint16_t(s4 >> 16));
            sc[nt][0] = __float2bfloat162_rn(lo.x);
            sc[nt][1] = __float2bfloat162_rn(lo.y);
            sc[nt][2] = __float2bfloat162_rn(hi.x);
            sc[nt][3] = __float2bfloat162_rn(hi.y);
        }
    };
    // Native Blackwell NVFP4 -> BF16x2 decode without global factor (hoisted to FP32 epilogue):
    // E2M1 (3 sig bits) x E4M3 (4 sig bits) = 7 sig bits, 100% exact in BF16 (8 sig bits).
    auto decode = [&](int ks, int kk, const __nv_bfloat162 (&sc)[2][4], unsigned (&b)[BK / 16][2][2]) {
        const unsigned char* ws = w_smem + ((ks / C::R) % C::WS) * C::W_BYTES;
        const int kc = (ks % C::R) * BK + kk * 16;
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            const int row = warp * 16 + nt * 8 + (lane >> 2);
            const __nv_bfloat162 s = sc[nt][kk];
            const int w_off = C::SWIZZLE_W ? ((((kc >> 5) ^ (row & 3)) << 4) + ((kc >> 1) & 8))
                                           : (kc / 2);
            const uint2 wd = *reinterpret_cast<const uint2*>(ws + row * C::WSTRIDE + w_off);
            std::uint32_t h0, h1;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
            h0 = bf16x2_from_e2m1x2((wd.x >> (8 * c)) & 0xffu);
            h1 = bf16x2_from_e2m1x2((wd.y >> (8 * c)) & 0xffu);
#else
            const std::uint32_t two_bytes = detail::prmt_b32(
                wd.x, wd.y, static_cast<std::uint32_t>(c) | (static_cast<std::uint32_t>(c + 4) << 4));
            bf16x2_from_e2m1x2_pair_sw(two_bytes, h0, h1);
#endif
            const __nv_bfloat162 p0 = __hmul2(*reinterpret_cast<const __nv_bfloat162*>(&h0), s);
            const __nv_bfloat162 p1 = __hmul2(*reinterpret_cast<const __nv_bfloat162*>(&h1), s);
            b[kk][nt][0] = *reinterpret_cast<const unsigned*>(&p0);
            b[kk][nt][1] = *reinterpret_cast<const unsigned*>(&p1);
            asm volatile("" : "+r"(b[kk][nt][0]), "+r"(b[kk][nt][1]));
        }
    };

    unsigned bcur[BK / 16][2][2], bnext[BK / 16][2][2];
#pragma unroll 1
    for (int ks = 0; ks < KS; ++ks) {
        cp_wait<AS - 2>();
        __syncthreads();
        const int chunk = ks / C::R;
        if (ks % C::R == 0 && chunk + C::WS - 1 < C::KC) load_w(chunk + C::WS - 1);
        issue(ks + AS - 1);
        if (ks == 0) {
            __nv_bfloat162 sc0[2][4];
            scales_of(0, sc0);
#pragma unroll
            for (int kk = 0; kk < BK / 16; ++kk) decode(0, kk, sc0, bcur);
        }
        const std::uint16_t* A =
            reinterpret_cast<const std::uint16_t*>(a_smem + (ks % AS) * C::A_BYTES);
        const bool more = ks + 1 < KS;
        __nv_bfloat162 scn[2][4];
        if (more) scales_of(ks + 1, scn);
        auto after = [&](int kk) {
            if (more) decode(ks + 1, kk, scn, bnext);
        };
        switch (mact) {
        case 1: if constexpr (1 <= TM / 16) mma_step<1, TM>(acc, A, bcur, lane, after); break;
        case 2: if constexpr (2 <= TM / 16) mma_step<2, TM>(acc, A, bcur, lane, after); break;
        case 3: if constexpr (3 <= TM / 16) mma_step<3, TM>(acc, A, bcur, lane, after); break;
        case 4: if constexpr (4 <= TM / 16) mma_step<4, TM>(acc, A, bcur, lane, after); break;
        case 5: if constexpr (5 <= TM / 16) mma_step<5, TM>(acc, A, bcur, lane, after); break;
        case 6: if constexpr (6 <= TM / 16) mma_step<6, TM>(acc, A, bcur, lane, after); break;
        case 7: if constexpr (7 <= TM / 16) mma_step<7, TM>(acc, A, bcur, lane, after); break;
        default: mma_step<TM / 16, TM>(acc, A, bcur, lane, after); break;
        }
#pragma unroll
        for (int kk = 0; kk < BK / 16; ++kk)
#pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                bcur[kk][nt][0] = bnext[kk][nt][0];
                bcur[kk][nt][1] = bnext[kk][nt][1];
            }
    }
    cp_wait<0>();

#pragma unroll
    for (int mt = 0; mt < TM / 16; ++mt) {
        if (mt >= mact) continue;
#pragma unroll
        for (int half = 0; half < 2; ++half) {
            const int row = mt * 16 + (lane >> 2) + half * 8;
            if (row >= n) continue;
#pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                const int cl = warp * 16 + nt * 8 + c * 2;
                const float c0 = acc[mt][nt][2 * half] * f0;
                const float c1 = acc[mt][nt][2 * half + 1] * f1;
                if constexpr (MODE == Mode::Up) {
                    const float v = (c0 / (1.f + expf(-c0))) * c1;
                    g.out[static_cast<std::size_t>(pb + row) * kInter + (n0 + cl) / 2] =
                        f2bf_bits(v);
                } else {
                    const int dst = g.w.pair_dst[pb + row];
                    *reinterpret_cast<std::uint32_t*>(
                        g.out + static_cast<std::size_t>(dst) * kHidden + n0 + cl) =
                        pack_bf16x2(c0, c1);
                }
            }
        }
    }
}

template <Mode MODE, int K, int TM>
void launch_wgemm(const GemmArgs& g, int grid, cudaStream_t stream) {
    constexpr int SMEM = Cfg<K, TM>::SMEM;
    static const cudaError_t attr = cudaFuncSetAttribute(
        wgemm_kernel<MODE, K, TM>, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM);
    if (attr != cudaSuccess) throw std::runtime_error("moe_prefill: shared memory attribute failed");
    wgemm_kernel<MODE, K, TM><<<grid, NT, SMEM, stream>>>(g);
    CUDA_CHECK(cudaGetLastError());
}

// ------------------------------------------------------------------ grouped TM=8 register-direct
// For batched decode/verify (T <= 64), >99.9% of active experts have <= 8 tokens.
// Direct-to-register NVFP4 decode + mma.m16n8k16 with Evict::first L2 streaming + 6 CTAs/SM
// matches moe_decode's HBM efficiency without SMEM weight staging or L2 cache thrashing.

__device__ __forceinline__ uint4 g8_ld_stream_u4(const void* p, std::uint64_t pol) {
    uint4 v;
    asm volatile(
        "ld.global.nc.L1::no_allocate.L2::cache_hint.L2::256B.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
        : "l"(p), "l"(pol));
    return v;
}

__device__ __forceinline__ std::uint16_t g8_ld_scale2(const void* p, std::uint64_t pol) {
    std::uint16_t v;
    asm volatile("ld.global.nc.L2::cache_hint.u16 %0, [%1], %2;" : "=h"(v) : "l"(p), "l"(pol));
    return v;
}

__device__ __forceinline__ void g8_decode_nvfp4(uint4 q, std::uint16_t s, std::uint32_t (&o)[16]) {
    const float2 sf          = float2_from_e4m3x2(s);
    const __nv_bfloat162 slo = __float2bfloat162_rn(sf.x);
    const __nv_bfloat162 shi = __float2bfloat162_rn(sf.y);
    const std::uint32_t words[4] = {q.x, q.y, q.z, q.w};
#pragma unroll
    for (int w = 0; w < 4; ++w) {
        std::uint32_t h[4];
        bf16x2_from_e2m1x4(words[w], h);
        const __nv_bfloat162 sc = w < 2 ? slo : shi;
#pragma unroll
        for (int b = 0; b < 4; ++b) {
            const __nv_bfloat162 cs = __hmul2(*reinterpret_cast<const __nv_bfloat162*>(&h[b]), sc);
            o[4 * w + b]            = *reinterpret_cast<const std::uint32_t*>(&cs);
        }
    }
}

__device__ __forceinline__ void g8_mma_bf16(float (&d)[4], std::uint32_t a0, std::uint32_t a1,
                                            std::uint32_t a2, std::uint32_t a3, std::uint32_t b0,
                                            std::uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
        "{%0,%1,%2,%3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

struct G8WFrag {
    uint4 q0, q1;
    std::uint16_t s0, s1;
};

template <int K>
__device__ __forceinline__ void g8_load_w(G8WFrag& f, const std::uint8_t* codes,
                                          const std::uint8_t* scales, int c, std::uint64_t pol) {
    constexpr int CB = K / 2;
    constexpr int SB = K / 16;
    f.q0             = g8_ld_stream_u4(codes + 16 * c, pol);
    f.s0             = g8_ld_scale2(scales + 2 * c, pol);
    f.q1             = g8_ld_stream_u4(codes + 8 * CB + 16 * c, pol);
    f.s1             = g8_ld_scale2(scales + 8 * SB + 2 * c, pol);
}

__device__ __forceinline__ void g8_load_x(const __nv_bfloat16* xrow, int c, std::uint32_t (&xv)[16]) {
    if (xrow) {
        const std::uint8_t* xp = reinterpret_cast<const std::uint8_t*>(xrow + 32 * c);
#pragma unroll
        for (int v = 0; v < 4; ++v) {
            const uint4 xq = *reinterpret_cast<const uint4*>(xp + 16 * v);
            xv[4 * v + 0]  = xq.x;
            xv[4 * v + 1]  = xq.y;
            xv[4 * v + 2]  = xq.z;
            xv[4 * v + 3]  = xq.w;
        }
    } else {
#pragma unroll
        for (int v = 0; v < 16; ++v) xv[v] = 0u;
    }
}

template <int kChunks>
__global__ void __launch_bounds__(128, kChunks <= 2 ? 6 : 4)
moe_grouped_up_kernel(const __nv_bfloat16* __restrict__ x, const std::uint8_t* __restrict__ w13,
                      const std::uint8_t* __restrict__ w13_scale,
                      const float* __restrict__ gate_factor, const float* __restrict__ up_factor,
                      MoePrefillWorkspace ws) {
    constexpr int K      = kHidden;     // 2048
    constexpr int R      = 2 * kInter;  // 1024
    constexpr int CB     = K / 2;
    constexpr int SB     = K / 16;
    constexpr int kWarps = 4;
    constexpr int kIters = (K / 128) / kWarps;  // 4
    __shared__ float red[kWarps][32][4];

    pdl_wait();
    pdl_trigger();
    const int tile_idx = static_cast<int>(blockIdx.y);
    if (tile_idx >= *pdl_coherent(ws.tiles_n)) return;
    const int4 tile = pdl_coherent(ws.tiles)[tile_idx];
    const int e = tile.x, pb = tile.y, n = tile.z;

    const int lane   = static_cast<int>(threadIdx.x) & 31;
    const int warp   = static_cast<int>(threadIdx.x) >> 5;
    const int g      = lane >> 2;
    const int t      = lane & 3;
    const int tile_n = static_cast<int>(blockIdx.x);

    const std::size_t row = static_cast<std::size_t>(e) * R + tile_n * 16 + g;
    const __nv_bfloat16* xrows[kChunks];
#pragma unroll
    for (int ch = 0; ch < kChunks; ++ch) {
        const int r = ch * 8 + g;
        xrows[ch] =
            (r < n) ? (x + static_cast<std::size_t>(pdl_coherent(ws.pair_token)[pb + r]) * K)
                    : nullptr;
    }
    const std::uint64_t wpol  = l2::policy<l2::Evict::first>();
    const std::uint8_t* wrow  = w13 + row * CB;
    const std::uint8_t* wsrow = w13_scale + row * SB;

    G8WFrag nxt;
    g8_load_w<K>(nxt, wrow, wsrow, 4 * warp + t, wpol);
    float d[kChunks][4];
#pragma unroll
    for (int ch = 0; ch < kChunks; ++ch) d[ch][0] = d[ch][1] = d[ch][2] = d[ch][3] = 0.f;
#pragma unroll
    for (int it = 0; it < kIters; ++it) {
        const int c      = 4 * (warp + it * kWarps) + t;
        const G8WFrag cw = nxt;
        if (it + 1 < kIters) {
            g8_load_w<K>(nxt, wrow, wsrow, 4 * (warp + (it + 1) * kWarps) + t, wpol);
        }
        std::uint32_t a[16], b[16];
        g8_decode_nvfp4(cw.q0, cw.s0, a);
        g8_decode_nvfp4(cw.q1, cw.s1, b);
#pragma unroll
        for (int ch = 0; ch < kChunks; ++ch) {
            if (ch == 0 || ch * 8 < n) {
                std::uint32_t xv[16];
                g8_load_x(xrows[ch], c, xv);
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    g8_mma_bf16(d[ch], a[2 * i], b[2 * i], a[2 * i + 1], b[2 * i + 1], xv[2 * i],
                                xv[2 * i + 1]);
                }
            }
        }
    }

    const float factor = (g & 1) ? up_factor[e] : gate_factor[e];
#pragma unroll
    for (int ch = 0; ch < kChunks; ++ch) {
        if (ch > 0 && ch * 8 >= n) break;
        if (ch > 0) __syncthreads();
#pragma unroll
        for (int v = 0; v < 4; ++v) red[warp][lane][v] = d[ch][v];
        __syncthreads();
        if (warp == 0) {
            float s[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
            for (int ww = 0; ww < kWarps; ++ww)
#pragma unroll
                for (int v = 0; v < 4; ++v) s[v] += red[ww][lane][v];
#pragma unroll
            for (int v = 0; v < 4; ++v) s[v] *= factor;
            const float u0 = __shfl_xor_sync(0xffffffffu, s[0], 4);
            const float u1 = __shfl_xor_sync(0xffffffffu, s[1], 4);
            const float u2 = __shfl_xor_sync(0xffffffffu, s[2], 4);
            const float u3 = __shfl_xor_sync(0xffffffffu, s[3], 4);
            if ((g & 1) == 0) {
                const int p0 = tile_n * 8 + (g >> 1);
                const int p1 = p0 + 4;
                const int n0 = ch * 8 + 2 * t;
                const int n1 = n0 + 1;
                if (n0 < n) {
                    ws.act[static_cast<std::size_t>(pb + n0) * kInter + p0] =
                        __float2bfloat16_rn((s[0] / (1.f + expf(-s[0]))) * u0);
                    ws.act[static_cast<std::size_t>(pb + n0) * kInter + p1] =
                        __float2bfloat16_rn((s[2] / (1.f + expf(-s[2]))) * u2);
                }
                if (n1 < n) {
                    ws.act[static_cast<std::size_t>(pb + n1) * kInter + p0] =
                        __float2bfloat16_rn((s[1] / (1.f + expf(-s[1]))) * u1);
                    ws.act[static_cast<std::size_t>(pb + n1) * kInter + p1] =
                        __float2bfloat16_rn((s[3] / (1.f + expf(-s[3]))) * u3);
                }
            }
        }
    }
}

template <int kChunks>
__global__ void __launch_bounds__(128, kChunks <= 2 ? 6 : 4)
moe_grouped_down_kernel(const std::uint8_t* __restrict__ w2,
                        const std::uint8_t* __restrict__ w2_scale,
                        const float* __restrict__ w2_factor, MoePrefillWorkspace ws) {
    constexpr int K      = kInter;   // 512
    constexpr int R      = kHidden;  // 2048
    constexpr int CB     = K / 2;    // 256
    constexpr int SB     = K / 16;   // 32
    constexpr int kKW    = 2;
    constexpr int kIters = (K / 128) / kKW;  // 2
    __shared__ float red[2][kKW][32][4];

    pdl_wait();
    pdl_trigger();
    const int tile_idx = static_cast<int>(blockIdx.y);
    if (tile_idx >= *pdl_coherent(ws.tiles_n)) return;
    const int4 tile = pdl_coherent(ws.tiles)[tile_idx];
    const int e = tile.x, pb = tile.y, n = tile.z;

    const int lane   = static_cast<int>(threadIdx.x) & 31;
    const int warp   = static_cast<int>(threadIdx.x) >> 5;
    const int rg     = warp >> 1;  // 0 or 1 (16 rows each -> 32 rows/CTA)
    const int kw     = warp & 1;   // 0 or 1 (2 K-warps x 2 iters = 512 K)
    const int g      = lane >> 2;
    const int t      = lane & 3;
    const int r0_out = static_cast<int>(blockIdx.x) * 32 + rg * 16 + g;
    const int r1_out = r0_out + 8;

    const std::size_t row = static_cast<std::size_t>(e) * R + r0_out;
    const __nv_bfloat16* xrows[kChunks];
#pragma unroll
    for (int ch = 0; ch < kChunks; ++ch) {
        const int r = ch * 8 + g;
        xrows[ch] =
            (r < n) ? (pdl_coherent(ws.act) + static_cast<std::size_t>(pb + r) * K) : nullptr;
    }
    const std::uint64_t wpol  = l2::policy<l2::Evict::first>();
    const std::uint8_t* wrow  = w2 + row * CB;
    const std::uint8_t* wsrow = w2_scale + row * SB;

    G8WFrag nxt;
    g8_load_w<K>(nxt, wrow, wsrow, 4 * kw + t, wpol);
    float d[kChunks][4];
#pragma unroll
    for (int ch = 0; ch < kChunks; ++ch) d[ch][0] = d[ch][1] = d[ch][2] = d[ch][3] = 0.f;
#pragma unroll
    for (int it = 0; it < kIters; ++it) {
        const int c      = 4 * (kw + it * kKW) + t;
        const G8WFrag cw = nxt;
        if (it + 1 < kIters) {
            g8_load_w<K>(nxt, wrow, wsrow, 4 * (kw + (it + 1) * kKW) + t, wpol);
        }
        std::uint32_t a[16], b[16];
        g8_decode_nvfp4(cw.q0, cw.s0, a);
        g8_decode_nvfp4(cw.q1, cw.s1, b);
#pragma unroll
        for (int ch = 0; ch < kChunks; ++ch) {
            if (ch == 0 || ch * 8 < n) {
                std::uint32_t xv[16];
                g8_load_x(xrows[ch], c, xv);
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    g8_mma_bf16(d[ch], a[2 * i], b[2 * i], a[2 * i + 1], b[2 * i + 1], xv[2 * i],
                                xv[2 * i + 1]);
                }
            }
        }
    }

    const float wf = w2_factor[e];
#pragma unroll
    for (int ch = 0; ch < kChunks; ++ch) {
        if (ch > 0 && ch * 8 >= n) break;
        if (ch > 0) __syncthreads();
#pragma unroll
        for (int v = 0; v < 4; ++v) red[rg][kw][lane][v] = d[ch][v];
        __syncthreads();
        if (kw == 0) {
            const float s0 = (red[rg][0][lane][0] + red[rg][1][lane][0]) * wf;
            const float s1 = (red[rg][0][lane][1] + red[rg][1][lane][1]) * wf;
            const float s2 = (red[rg][0][lane][2] + red[rg][1][lane][2]) * wf;
            const float s3 = (red[rg][0][lane][3] + red[rg][1][lane][3]) * wf;
            const int n0   = ch * 8 + 2 * t;
            const int n1   = n0 + 1;
            if (n0 < n) {
                const int dst = pdl_coherent(ws.pair_dst)[pb + n0];
                ws.down[static_cast<std::size_t>(dst) * kHidden + r0_out] = __float2bfloat16_rn(s0);
                ws.down[static_cast<std::size_t>(dst) * kHidden + r1_out] = __float2bfloat16_rn(s2);
            }
            if (n1 < n) {
                const int dst = pdl_coherent(ws.pair_dst)[pb + n1];
                ws.down[static_cast<std::size_t>(dst) * kHidden + r0_out] = __float2bfloat16_rn(s1);
                ws.down[static_cast<std::size_t>(dst) * kHidden + r1_out] = __float2bfloat16_rn(s3);
            }
        }
    }
}

// ----------------------------------------------------------------- 2-term residual NVFP4 (W4A8-eq)
// Blackwell sm_120a block-scaled m16n8k64 NVFP4 grouped GEMM using 2-term residual activation
// decomposition: x ~= A_hi + A_lo, where A_hi = nvfp4(x) and A_lo = nvfp4(x - dequant(A_hi)).
// Sharing each row's FP32 scale_2 lets both terms accumulate directly into the same FP32 registers
// with weights fetched once and zero software weight dequantization (838 TFLOPS effective peak,
// ~0.9% activation RMS error — ~2.5x tighter than single E4M3 and ~11x tighter than 1-term E2M1).

__device__ __forceinline__ std::uint8_t cvt_e2m1_pair(float lo, float hi) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    std::uint32_t packed;
    asm("{\n"
        ".reg .b8 b;\n"
        "cvt.rn.satfinite.e2m1x2.f32 b, %2, %1;\n"
        "cvt.u32.u8 %0, b;\n"
        "}"
        : "=r"(packed)
        : "f"(lo), "f"(hi));
    return static_cast<std::uint8_t>(packed & 0xffu);
#else
    (void)lo;
    (void)hi;
    return 0u;
#endif
}

__device__ __forceinline__ float ue4m3_to_float(std::uint8_t u) {
    __nv_fp8_e4m3 f;
    f.__x = u;
    return static_cast<float>(f);
}

__device__ __forceinline__ void cp_async8(void* smem_dst, const void* gmem_src, int src_bytes = 8) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8, %2;\n"
                 :
                 : "r"(smem_addr(smem_dst)), "l"(gmem_src), "r"(src_bytes));
}

__device__ __forceinline__ int swz64(int row, int seg16) {
    return row * 64 + ((seg16 ^ (row & 3)) << 4);
}

__device__ __forceinline__ void quant_block16_2term(
    const float (&v)[16], float bmax, float s2,
    std::uint8_t* dst_c_hi, std::uint8_t* dst_c_lo,
    std::uint8_t* dst_s_hi, std::uint8_t* dst_s_lo) {
    const float raw_hi     = (s2 > 0.0f) ? (bmax / (6.0f * s2)) : 0.0f;
    const std::uint8_t sh  = __nv_cvt_float_to_fp8(raw_hi, __NV_SATFINITE, __NV_E4M3);
    *dst_s_hi              = sh;
    const float eff_hi     = ue4m3_to_float(sh) * s2;
    const float inv_hi     = eff_hi > 0.0f ? (1.0f / eff_hi) : 0.0f;

    std::uint8_t bhi[8];
    float rem[16];
    float rmax = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const std::uint8_t pb = cvt_e2m1_pair(v[2 * i] * inv_hi, v[2 * i + 1] * inv_hi);
        bhi[i]                = pb;
        const std::uint32_t d = bf16x2_from_e2m1x2(pb);
        const float r0        = fmaf(-bf_lo(d), eff_hi, v[2 * i]);
        const float r1        = fmaf(-bf_hi(d), eff_hi, v[2 * i + 1]);
        rem[2 * i]            = r0;
        rem[2 * i + 1]        = r1;
        rmax                  = fmaxf(rmax, fmaxf(fabsf(r0), fabsf(r1)));
    }
    uint2 out_hi;
    std::memcpy(&out_hi, bhi, 8);
    *reinterpret_cast<uint2*>(dst_c_hi) = out_hi;

    const float raw_lo     = (s2 > 0.0f) ? (rmax / (6.0f * s2)) : 0.0f;
    const std::uint8_t sl  = __nv_cvt_float_to_fp8(raw_lo, __NV_SATFINITE, __NV_E4M3);
    *dst_s_lo              = sl;
    const float eff_lo     = ue4m3_to_float(sl) * s2;
    const float inv_lo     = eff_lo > 0.0f ? (1.0f / eff_lo) : 0.0f;

    std::uint8_t blo[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        blo[i] = cvt_e2m1_pair(rem[2 * i] * inv_lo, rem[2 * i + 1] * inv_lo);
    }
    uint2 out_lo;
    std::memcpy(&out_lo, blo, 8);
    *reinterpret_cast<uint2*>(dst_c_lo) = out_lo;
}

__global__ __launch_bounds__(128) void quantize_act_nvfp4_2term_k2048_kernel(
    const __nv_bfloat16* __restrict__ src, std::uint8_t* __restrict__ c_hi,
    std::uint8_t* __restrict__ c_lo, std::uint8_t* __restrict__ s_hi,
    std::uint8_t* __restrict__ s_lo, float* __restrict__ scale2) {
    __shared__ float wmax[4];
    const int row  = static_cast<int>(blockIdx.x);
    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const auto* in = reinterpret_cast<const uint4*>(
        src + static_cast<std::size_t>(row) * kHidden + tid * 16);
    const uint4 q0 = in[0];
    const uint4 q1 = in[1];
    const std::uint32_t words[8] = {q0.x, q0.y, q0.z, q0.w, q1.x, q1.y, q1.z, q1.w};
    float v[16];
    float bmax = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        v[2 * i]     = bf_lo(words[i]);
        v[2 * i + 1] = bf_hi(words[i]);
        bmax         = fmaxf(bmax, fmaxf(fabsf(v[2 * i]), fabsf(v[2 * i + 1])));
    }
    float wm = bmax;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) wm = fmaxf(wm, __shfl_xor_sync(0xffffffffu, wm, off));
    if (lane == 0) wmax[warp] = wm;
    __syncthreads();
    const float rmax = fmaxf(fmaxf(wmax[0], wmax[1]), fmaxf(wmax[2], wmax[3]));
    const float s2   = rmax > 0.0f ? (rmax / (6.0f * 448.0f)) : 0.0f;
    if (tid == 0) scale2[row] = s2;

    const std::size_t coff = static_cast<std::size_t>(row) * (kHidden / 2) + tid * 8;
    const std::size_t soff = static_cast<std::size_t>(row) * (kHidden / 16) + tid;
    quant_block16_2term(v, bmax, s2, c_hi + coff, c_lo + coff, s_hi + soff, s_lo + soff);
}

__global__ __launch_bounds__(256) void quantize_act_nvfp4_2term_k512_kernel(
    const __nv_bfloat16* __restrict__ src, int rows, std::uint8_t* __restrict__ c_hi,
    std::uint8_t* __restrict__ c_lo, std::uint8_t* __restrict__ s_hi,
    std::uint8_t* __restrict__ s_lo, float* __restrict__ scale2) {
    const int row  = static_cast<int>(blockIdx.x) * 8 + (static_cast<int>(threadIdx.x) >> 5);
    const int lane = static_cast<int>(threadIdx.x) & 31;
    if (row >= rows) return;
    const auto* in = reinterpret_cast<const uint4*>(
        src + static_cast<std::size_t>(row) * kInter + lane * 16);
    const std::uint64_t pol_first = l2::policy<l2::Evict::first>();
    const uint4 q0 = l2::ld_stream<l2::Evict::first>(in, pol_first);
    const uint4 q1 = l2::ld_stream<l2::Evict::first>(in + 1, pol_first);
    __syncwarp();
    if ((lane & 3) == 0) l2::discard_line(in);
    const std::uint32_t words[8] = {q0.x, q0.y, q0.z, q0.w, q1.x, q1.y, q1.z, q1.w};
    float v[16];
    float bmax = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        v[2 * i]     = bf_lo(words[i]);
        v[2 * i + 1] = bf_hi(words[i]);
        bmax         = fmaxf(bmax, fmaxf(fabsf(v[2 * i]), fabsf(v[2 * i + 1])));
    }
    float rmax = bmax;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, off));
    const float s2 = rmax > 0.0f ? (rmax / (6.0f * 448.0f)) : 0.0f;
    if (lane == 0) scale2[row] = s2;

    const std::size_t coff = static_cast<std::size_t>(row) * (kInter / 2) + lane * 8;
    const std::size_t soff = static_cast<std::size_t>(row) * (kInter / 16) + lane;
    quant_block16_2term(v, bmax, s2, c_hi + coff, c_lo + coff, s_hi + soff, s_lo + soff);
}

struct Fp4Gemm2Args {
    const std::uint8_t* w_codes  = nullptr;
    const std::uint8_t* w_scales = nullptr;
    const float* factors0        = nullptr;
    const float* factors1        = nullptr;
    const std::uint8_t* a_hi     = nullptr;
    const std::uint8_t* a_lo     = nullptr;
    const std::uint8_t* s_hi     = nullptr;
    const std::uint8_t* s_lo     = nullptr;
    const float* a_s2            = nullptr;
    MoePrefillWorkspace w;
    std::uint16_t* out           = nullptr;
};

// 64-row tiles for T > 256 halve tail padding across 256 experts, keep SMEM at 36,864 B
// (2 CTAs/SM without opt-in dynamic SMEM), and hold all accumulators in registers (zero spills).
constexpr int kFp4TM = 64, kFp4TN = 128, kFp4BK = 128, kFp4Stages = 2;
constexpr int kFp4ABytes   = kFp4TM * (kFp4BK / 2);   // 4096 B (per term)
constexpr int kFp4WBytes   = kFp4TN * (kFp4BK / 2);   // 8192 B
constexpr int kFp4ScABytes = kFp4TM * (kFp4BK / 16);  // 512 B (per term)
constexpr int kFp4ScWBytes = kFp4TN * (kFp4BK / 16);  // 1024 B
constexpr int kFp4Smem =
    kFp4Stages * (2 * kFp4ABytes + kFp4WBytes + 2 * kFp4ScABytes + kFp4ScWBytes);  // 36864 B (2 CTAs/SM)

template <Mode MODE, int K>
__global__ void __launch_bounds__(256, 2) wgemm_nvfp4_2term_kernel(const Fp4Gemm2Args g) {
    constexpr int KS        = K / kFp4BK;  // 16 (Up) or 4 (Down)
    constexpr int NE        = MODE == Mode::Up ? 2 * kInter : kHidden;
    constexpr int CODE_ROW  = K / 2;
    constexpr int SCALE_ROW = K / 16;
    constexpr int NTILES_N  = NE / kFp4TN;

    const int tile_idx = static_cast<int>(blockIdx.x) / NTILES_N;
    if (tile_idx >= *g.w.tiles_n) return;
    const int4 tile = g.w.tiles[tile_idx];
    const int e = tile.x, pb = tile.y, n = tile.z;
    const int n0 = (static_cast<int>(blockIdx.x) % NTILES_N) * kFp4TN;

    extern __shared__ __align__(128) unsigned char smem[];
    unsigned char* ahi_smem  = smem;
    unsigned char* alo_smem  = ahi_smem + kFp4Stages * kFp4ABytes;
    unsigned char* w_smem    = alo_smem + kFp4Stages * kFp4ABytes;
    unsigned char* schi_smem = w_smem + kFp4Stages * kFp4WBytes;
    unsigned char* sclo_smem = schi_smem + kFp4Stages * kFp4ScABytes;
    unsigned char* scw_smem  = sclo_smem + kFp4Stages * kFp4ScABytes;

    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int mg   = lane >> 2;
    const int mc   = lane & 3;
    // 8 warps = 2 M-warps (32 rows = 2 m-tiles of 16) x 4 N-warps (32 cols = 4 n-tiles of 8).
    const int wm = warp >> 2;
    const int wn = warp & 3;

    const std::uint8_t* w_code_tile =
        g.w_codes + (static_cast<std::int64_t>(e) * NE + n0) * CODE_ROW;
    const std::uint8_t* w_scale_tile =
        g.w_scales + (static_cast<std::int64_t>(e) * NE + n0) * SCALE_ROW;

    // 64 A rows x 4 segments (16B) = 256 threads (1 row/seg per thread for hi and lo).
    // 128 W rows x 4 segments (16B) = 512 (2 rows per thread).
    const int ar    = tid >> 2;    // 0..63
    const int ac    = tid & 3;     // 0..3
    const int wr1   = ar + 64;     // 64..127
    const int src_a = (ar < n) ? (MODE == Mode::Up ? g.w.pair_token[pb + ar] : (pb + ar)) : 0;
    // Scales: tid 0..63 -> s_hi, tid 64..127 -> s_lo, tid 128..255 -> s_w.
    const int sc_a_r   = tid & 63;
    const int sc_a_src = (tid < 128 && sc_a_r < n)
        ? (MODE == Mode::Up ? g.w.pair_token[pb + sc_a_r] : (pb + sc_a_r))
        : 0;
    const int sc_w_r = tid - 128;
    const std::uint64_t pol_first = l2::policy<l2::Evict::first>();

    auto stage_tile = [&](int stage, int ks) {
        unsigned char* ahis  = ahi_smem + stage * kFp4ABytes;
        unsigned char* alos  = alo_smem + stage * kFp4ABytes;
        unsigned char* ws_p  = w_smem + stage * kFp4WBytes;
        unsigned char* schis = schi_smem + stage * kFp4ScABytes;
        unsigned char* sclos = sclo_smem + stage * kFp4ScABytes;
        unsigned char* scws  = scw_smem + stage * kFp4ScWBytes;
        const int koff       = ks * (kFp4BK / 2) + ac * 16;
        const int ab         = ar < n ? 16 : 0;
        const std::size_t ao = static_cast<std::size_t>(src_a) * CODE_ROW + koff;
        cp_async16(ahis + swz64(ar, ac), g.a_hi + ao, ab);
        cp_async16(alos + swz64(ar, ac), g.a_lo + ao, ab);
        l2::cp_async16<l2::Evict::first>(
            ws_p + swz64(ar, ac),
            w_code_tile + static_cast<std::size_t>(ar) * CODE_ROW + koff, pol_first);
        l2::cp_async16<l2::Evict::first>(
            ws_p + swz64(wr1, ac),
            w_code_tile + static_cast<std::size_t>(wr1) * CODE_ROW + koff, pol_first);
        if (tid < 64) {
            cp_async8(schis + sc_a_r * 8,
                      g.s_hi + static_cast<std::size_t>(sc_a_src) * SCALE_ROW + ks * 8,
                      sc_a_r < n ? 8 : 0);
        } else if (tid < 128) {
            cp_async8(sclos + sc_a_r * 8,
                      g.s_lo + static_cast<std::size_t>(sc_a_src) * SCALE_ROW + ks * 8,
                      sc_a_r < n ? 8 : 0);
        } else {
            cp_async8(scws + sc_w_r * 8,
                      w_scale_tile + static_cast<std::size_t>(sc_w_r) * SCALE_ROW + ks * 8, 8);
        }
        cp_commit();
    };

    stage_tile(0, 0);
    if constexpr (KS > 1) stage_tile(1, 1);

    float acc[2][4][4]  = {};
    const int wm_base   = wm * 32;
    const int wn_base   = wn * 32;
    const bool m_valid  = wm_base < n;
    const bool m1_valid = (wm_base + 16) < n;

#pragma unroll 1
    for (int ks = 0; ks < KS; ++ks) {
        const int stage = ks & 1;
        if (ks + 1 < KS) cp_wait<1>();
        else cp_wait<0>();
        __syncthreads();

        if (m_valid) {
            const unsigned char* ahis  = ahi_smem + stage * kFp4ABytes;
            const unsigned char* alos  = alo_smem + stage * kFp4ABytes;
            const unsigned char* ws_p  = w_smem + stage * kFp4WBytes;
            const unsigned char* schis = schi_smem + stage * kFp4ScABytes;
            const unsigned char* sclos = sclo_smem + stage * kFp4ScABytes;
            const unsigned char* scws  = scw_smem + stage * kFp4ScWBytes;
            if (m1_valid) {
#pragma unroll
                for (int kk = 0; kk < 2; ++kk) {
                    unsigned ahi[2][4], alo[2][4], sfhi[2], sflo[2];
#pragma unroll
                    for (int mt = 0; mt < 2; ++mt) {
                        const int r   = wm_base + mt * 16 + (lane & 15);
                        const int seg = kk * 2 + (lane >> 4);
                        ldmatrix_x4(ahi[mt][0], ahi[mt][1], ahi[mt][2], ahi[mt][3],
                                    smem_addr(ahis + swz64(r, seg)));
                        ldmatrix_x4(alo[mt][0], alo[mt][1], alo[mt][2], alo[mt][3],
                                    smem_addr(alos + swz64(r, seg)));
                        const int sr = (wm_base + mt * 16 + mg + (mc & 1) * 8) * 8 + kk * 4;
                        sfhi[mt] = *reinterpret_cast<const unsigned*>(schis + sr);
                        sflo[mt] = *reinterpret_cast<const unsigned*>(sclos + sr);
                    }
#pragma unroll
                    for (int nt = 0; nt < 4; ++nt) {
                        const int br   = wn_base + nt * 8 + (lane & 7);
                        const int bseg = kk * 2 + ((lane >> 3) & 1);
                        unsigned b0, b1;
                        ldmatrix_x2(b0, b1, smem_addr(ws_p + swz64(br, bseg)));
                        const unsigned sfb = *reinterpret_cast<const unsigned*>(
                            scws + (wn_base + nt * 8 + mg) * 8 + kk * 4);
#pragma unroll
                        for (int mt = 0; mt < 2; ++mt) {
                            mma_nvfp4_e4m3(acc[mt][nt][0], acc[mt][nt][1], acc[mt][nt][2],
                                           acc[mt][nt][3], ahi[mt][0], ahi[mt][1], ahi[mt][2],
                                           ahi[mt][3], b0, b1, sfhi[mt], sfb);
                            mma_nvfp4_e4m3(acc[mt][nt][0], acc[mt][nt][1], acc[mt][nt][2],
                                           acc[mt][nt][3], alo[mt][0], alo[mt][1], alo[mt][2],
                                           alo[mt][3], b0, b1, sflo[mt], sfb);
                        }
                    }
                }
            } else {
#pragma unroll
                for (int kk = 0; kk < 2; ++kk) {
                    unsigned ahi0[4], alo0[4];
                    const int r   = wm_base + (lane & 15);
                    const int seg = kk * 2 + (lane >> 4);
                    ldmatrix_x4(ahi0[0], ahi0[1], ahi0[2], ahi0[3],
                                smem_addr(ahis + swz64(r, seg)));
                    ldmatrix_x4(alo0[0], alo0[1], alo0[2], alo0[3],
                                smem_addr(alos + swz64(r, seg)));
                    const int sr       = (wm_base + mg + (mc & 1) * 8) * 8 + kk * 4;
                    const unsigned sfh = *reinterpret_cast<const unsigned*>(schis + sr);
                    const unsigned sfl = *reinterpret_cast<const unsigned*>(sclos + sr);
#pragma unroll
                    for (int nt = 0; nt < 4; ++nt) {
                        const int br   = wn_base + nt * 8 + (lane & 7);
                        const int bseg = kk * 2 + ((lane >> 3) & 1);
                        unsigned b0, b1;
                        ldmatrix_x2(b0, b1, smem_addr(ws_p + swz64(br, bseg)));
                        const unsigned sfb = *reinterpret_cast<const unsigned*>(
                            scws + (wn_base + nt * 8 + mg) * 8 + kk * 4);
                        mma_nvfp4_e4m3(acc[0][nt][0], acc[0][nt][1], acc[0][nt][2], acc[0][nt][3],
                                       ahi0[0], ahi0[1], ahi0[2], ahi0[3], b0, b1, sfh, sfb);
                        mma_nvfp4_e4m3(acc[0][nt][0], acc[0][nt][1], acc[0][nt][2], acc[0][nt][3],
                                       alo0[0], alo0[1], alo0[2], alo0[3], b0, b1, sfl, sfb);
                    }
                }
            }
        }

        __syncthreads();
        if (ks + kFp4Stages < KS) { stage_tile(stage, ks + kFp4Stages); }
    }

    // Stage bf16 outputs through dead input SMEM so Up (64 cols -> 8 uint4/row) and Down
    // (128 cols -> 16 uint4/row) emit coalesced 16-byte cacheline stores instead of 2B/4B stores.
    constexpr int kOutCols = (MODE == Mode::Up) ? (kFp4TN / 2) : kFp4TN;  // 64 or 128 bf16/row
    static_assert(kFp4TM * kOutCols * sizeof(std::uint16_t) <= kFp4Smem, "epilogue fits in SMEM");
    auto* out_smem = reinterpret_cast<std::uint16_t*>(smem);

    if (m_valid) {
        const float f0 = __ldg(g.factors0 + e);
        const float f1 = MODE == Mode::Up ? __ldg(g.factors1 + e) : f0;
#pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
#pragma unroll
            for (int half = 0; half < 2; ++half) {
                const int row = wm_base + mt * 16 + mg + half * 8;
                if (row >= n) continue;
                const int a_idx = (MODE == Mode::Up) ? g.w.pair_token[pb + row] : (pb + row);
                const float s2  = __ldg(g.a_s2 + a_idx);
                const float sc0 = f0 * s2;
                const float sc1 = f1 * s2;
#pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    const int cl   = wn_base + nt * 8 + mc * 2;
                    const float c0 = acc[mt][nt][2 * half] * sc0;
                    const float c1 = acc[mt][nt][2 * half + 1] * sc1;
                    if constexpr (MODE == Mode::Up) {
                        const float v = (c0 / (1.f + expf(-c0))) * c1;
                        out_smem[row * kOutCols + (cl >> 1)] = f2bf_bits(v);
                    } else {
                        *reinterpret_cast<std::uint32_t*>(out_smem + row * kOutCols + cl) =
                            pack_bf16x2(c0, c1);
                    }
                }
            }
        }
    }
    __syncthreads();
    constexpr int kVecsPerRow = kOutCols / 8;  // 8 (Up) or 16 (Down) uint4 vectors per row
    constexpr int kTotalVecs  = kFp4TM * kVecsPerRow;
#pragma unroll
    for (int idx = tid; idx < kTotalVecs; idx += 256) {
        const int row = idx / kVecsPerRow;
        if (row >= n) continue;
        const int vec = idx - row * kVecsPerRow;
        const uint4 v = reinterpret_cast<const uint4*>(out_smem + row * kOutCols)[vec];
        if constexpr (MODE == Mode::Up) {
            *reinterpret_cast<uint4*>(
                g.out + static_cast<std::size_t>(pb + row) * kInter + (n0 >> 1) + vec * 8) = v;
        } else {
            const int dst_dn = g.w.pair_dst[pb + row];
            *reinterpret_cast<uint4*>(
                g.out + static_cast<std::size_t>(dst_dn) * kHidden + n0 + vec * 8) = v;
        }
    }
}

std::size_t fp4_act_scratch_bytes(std::int32_t max_tokens) {
    const std::size_t t_b =
        2 * align_up<256>(static_cast<std::size_t>(max_tokens) * (kHidden / 2)) +
        2 * align_up<256>(static_cast<std::size_t>(max_tokens) * (kHidden / 16)) +
        align_up<256>(static_cast<std::size_t>(max_tokens) * sizeof(float));
    const std::size_t pairs = static_cast<std::size_t>(max_tokens) * kTopK;
    const std::size_t p_b =
        2 * align_up<256>(pairs * (kInter / 2)) +
        2 * align_up<256>(pairs * (kInter / 16)) +
        align_up<256>(pairs * sizeof(float));
    return std::max(t_b, p_b);
}

__device__ __forceinline__ float4 combine_block_sum4(float4 v, float4* scratch) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v.x += __shfl_xor_sync(0xffffffffu, v.x, off);
        v.y += __shfl_xor_sync(0xffffffffu, v.y, off);
        v.z += __shfl_xor_sync(0xffffffffu, v.z, off);
        v.w += __shfl_xor_sync(0xffffffffu, v.w, off);
    }
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    if (lane == 0) scratch[warp] = v;
    __syncthreads();
    float4 total = make_float4(0.f, 0.f, 0.f, 0.f);
    constexpr int kCombWarps = (kHidden / 8) / 32;
#pragma unroll
    for (int w = 0; w < kCombWarps; ++w) {
        const float4 s = scratch[w];
        total.x += s.x;
        total.y += s.y;
        total.z += s.z;
        total.w += s.w;
    }
    __syncthreads();
    return total;
}

// Combine: sum_{k=0..7} wts[t,k] * down[t,k] + y_shared[t] -> 4-stream GR write into X.
// When FuseNorm is true, immediately emits next layer's grouped RMSNorm (Xn) and 4-row inject
// projection (inj_out) straight from the live X registers, bit-identical to gr_norm_kernel<true>.
template <bool FuseNorm>
__global__ void __launch_bounds__(kHidden / 8)
prefill_combine_gr_kernel(const uint4* __restrict__ down, const float* __restrict__ wts,
                          const float* __restrict__ y_shared, const float* __restrict__ inj,
                          float* __restrict__ X, MoeNextGrNorm next) {
    constexpr int kStreams   = dims::kStreams;
    constexpr int kWidth     = kHidden * kStreams;
    constexpr int kCombWarps = (kHidden / 8) / 32;
    __shared__ float4 scratch[kCombWarps];

    const int t   = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);  // 0..255, owns channels 8*tid..8*tid+7
    const int d0  = tid * 8;
    const std::uint64_t pol_first = l2::policy<l2::Evict::first>();
    float acc[8]  = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int k = 0; k < kTopK; ++k) {
        const uint4* dp = down + (static_cast<std::size_t>(t) * kTopK + k) * (kHidden / 8) + tid;
        const uint4 d   = l2::ld_stream<l2::Evict::first>(dp, pol_first);
        __syncwarp();
        // On SM86 this discard produced NaN logits with 64- and 512-token prefill chunks.
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ != 860
        if ((tid & 7) == 0) l2::discard_line(dp);
#endif
        const float wk = wts[static_cast<std::size_t>(t) * kTopK + k];
        acc[0] = fmaf(bf_lo(d.x), wk, acc[0]);
        acc[1] = fmaf(bf_hi(d.x), wk, acc[1]);
        acc[2] = fmaf(bf_lo(d.y), wk, acc[2]);
        acc[3] = fmaf(bf_hi(d.y), wk, acc[3]);
        acc[4] = fmaf(bf_lo(d.z), wk, acc[4]);
        acc[5] = fmaf(bf_hi(d.z), wk, acc[5]);
        acc[6] = fmaf(bf_lo(d.w), wk, acc[6]);
        acc[7] = fmaf(bf_hi(d.w), wk, acc[7]);
    }
    if (y_shared != nullptr) {
        const float* yp = y_shared + static_cast<std::size_t>(t) * kHidden + d0;
        const float4 y0 = *reinterpret_cast<const float4*>(yp);
        const float4 y1 = *reinterpret_cast<const float4*>(yp + 4);
        acc[0] += y0.x;
        acc[1] += y0.y;
        acc[2] += y0.z;
        acc[3] += y0.w;
        acc[4] += y1.x;
        acc[5] += y1.y;
        acc[6] += y1.z;
        acc[7] += y1.w;
    }
    // Load current layer's inject scale before any potential alias write to next.inj_out.
    const float4 g    = *reinterpret_cast<const float4*>(inj + static_cast<std::size_t>(t) * 4);
    const float gs[4] = {g.x, g.y, g.z, g.w};
    float* xt         = X + static_cast<std::size_t>(t) * kWidth + d0;

    float v[kStreams][8];
    float ss[kStreams];
#pragma unroll
    for (int s = 0; s < kStreams; ++s) {
        float* dst      = xt + s * kHidden;
        const uint4 au  = l2::ld_stream<l2::Evict::first>(dst, pol_first);
        const uint4 bu  = l2::ld_stream<l2::Evict::first>(dst + 4, pol_first);
        const float4 a  = *reinterpret_cast<const float4*>(&au);
        const float4 b  = *reinterpret_cast<const float4*>(&bu);
        const float4 oa = make_float4(fmaf(gs[s], acc[0], a.x), fmaf(gs[s], acc[1], a.y),
                                      fmaf(gs[s], acc[2], a.z), fmaf(gs[s], acc[3], a.w));
        const float4 ob = make_float4(fmaf(gs[s], acc[4], b.x), fmaf(gs[s], acc[5], b.y),
                                      fmaf(gs[s], acc[6], b.z), fmaf(gs[s], acc[7], b.w));
        l2::st16<l2::Evict::first>(dst, *reinterpret_cast<const uint4*>(&oa), pol_first);
        l2::st16<l2::Evict::first>(dst + 4, *reinterpret_cast<const uint4*>(&ob), pol_first);
        if constexpr (FuseNorm) {
            v[s][0] = oa.x, v[s][1] = oa.y, v[s][2] = oa.z, v[s][3] = oa.w;
            v[s][4] = ob.x, v[s][5] = ob.y, v[s][6] = ob.z, v[s][7] = ob.w;
            float sq = 0.f;
#pragma unroll
            for (int i = 0; i < 8; ++i) sq = fmaf(v[s][i], v[s][i], sq);
            ss[s] = sq;
        }
    }

    if constexpr (FuseNorm) {
        const float4 sums        = combine_block_sum4(make_float4(ss[0], ss[1], ss[2], ss[3]), scratch);
        const float rs[kStreams] = {rsqrtf(sums.x / kHidden + dims::kRmsEps),
                                    rsqrtf(sums.y / kHidden + dims::kRmsEps),
                                    rsqrtf(sums.z / kHidden + dims::kRmsEps),
                                    rsqrtf(sums.w / kHidden + dims::kRmsEps)};

        __nv_bfloat16* xnt   = next.Xn + static_cast<std::size_t>(t) * kWidth + d0;
        float dot[kStreams]  = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int s = 0; s < kStreams; ++s) {
            const float* hp = next.hc_norm + s * kHidden + d0;
            const float4 ha = *reinterpret_cast<const float4*>(hp);
            const float4 hb = *reinterpret_cast<const float4*>(hp + 4);
            const float h[8] = {ha.x, ha.y, ha.z, ha.w, hb.x, hb.y, hb.z, hb.w};
            std::uint32_t packed[4];
            float rf[8];
#pragma unroll
            for (int i = 0; i < 8; i += 2) {
                const __nv_bfloat16 lo = __float2bfloat16_rn(v[s][i] * rs[s] * h[i]);
                const __nv_bfloat16 hi = __float2bfloat16_rn(v[s][i + 1] * rs[s] * h[i + 1]);
                rf[i]                  = __bfloat162float(lo);
                rf[i + 1]              = __bfloat162float(hi);
                packed[i / 2] = static_cast<std::uint32_t>(__bfloat16_as_ushort(lo)) |
                                (static_cast<std::uint32_t>(__bfloat16_as_ushort(hi)) << 16);
            }
            *reinterpret_cast<uint4*>(xnt + s * kHidden) =
                make_uint4(packed[0], packed[1], packed[2], packed[3]);
#pragma unroll
            for (int r = 0; r < kStreams; ++r) {
                const uint4 w = *reinterpret_cast<const uint4*>(
                    next.inject + static_cast<std::size_t>(r) * kWidth + s * kHidden + d0);
                const float wf[8] = {bf_lo(w.x), bf_hi(w.x), bf_lo(w.y), bf_hi(w.y),
                                     bf_lo(w.z), bf_hi(w.z), bf_lo(w.w), bf_hi(w.w)};
#pragma unroll
                for (int i = 0; i < 8; ++i) dot[r] = fmaf(wf[i], rf[i], dot[r]);
            }
        }
        const float4 total = combine_block_sum4(make_float4(dot[0], dot[1], dot[2], dot[3]), scratch);
        if (tid == 0) {
            auto sig2 = [](float z) { return 2.f / (1.f + expf(-z)); };
            *reinterpret_cast<float4*>(next.inj_out + static_cast<std::size_t>(t) * kStreams) =
                make_float4(sig2(total.x * 0.25f), sig2(total.y * 0.25f),
                            sig2(total.z * 0.25f), sig2(total.w * 0.25f));
        }
    }
}

}  // namespace

std::size_t moe_prefill_workspace_bytes(std::int32_t max_tokens) {
    if (max_tokens <= 0) return 0;
    const std::size_t pairs = static_cast<std::size_t>(max_tokens) * kTopK;
    const std::size_t tiles = static_cast<std::size_t>(moe_tiles_capacity(max_tokens));
    std::size_t off = 0;
    off = align_up<256>(off + sizeof(std::int32_t) * pairs);                 // idx
    off = align_up<256>(off + sizeof(float) * pairs);                        // wts
    off = align_up<256>(off + sizeof(std::int32_t) * kExperts);              // counts
    off = align_up<256>(off + sizeof(std::int32_t));                         // tiles_n
    off = align_up<256>(off + sizeof(int4) * tiles);                         // tiles
    off = align_up<256>(off + sizeof(std::int32_t) * pairs);                 // pair_token
    off = align_up<256>(off + sizeof(std::int32_t) * pairs);                 // pair_dst
    off = align_up<256>(off + sizeof(__nv_bfloat16) * pairs * kInter);       // act
    off = align_up<256>(off + sizeof(__nv_bfloat16) * pairs * kHidden);      // down
    off = align_up<256>(off + fp4_act_scratch_bytes(max_tokens));          // fp4_buf
    return off;
}

MoePrefillWorkspace make_moe_prefill_workspace(void* base, std::int32_t max_tokens) {
    auto* p = static_cast<std::uint8_t*>(base);
    const std::size_t pairs = static_cast<std::size_t>(max_tokens) * kTopK;
    const std::size_t tiles = static_cast<std::size_t>(moe_tiles_capacity(max_tokens));
    MoePrefillWorkspace ws{};
    std::size_t off = 0;
    ws.idx = reinterpret_cast<std::int32_t*>(p + off);
    off = align_up<256>(off + sizeof(std::int32_t) * pairs);
    ws.wts = reinterpret_cast<float*>(p + off);
    off = align_up<256>(off + sizeof(float) * pairs);
    ws.counts = reinterpret_cast<std::int32_t*>(p + off);
    off = align_up<256>(off + sizeof(std::int32_t) * kExperts);
    ws.tiles_n = reinterpret_cast<std::int32_t*>(p + off);
    off = align_up<256>(off + sizeof(std::int32_t));
    ws.tiles = reinterpret_cast<int4*>(p + off);
    off = align_up<256>(off + sizeof(int4) * tiles);
    ws.pair_token = reinterpret_cast<std::int32_t*>(p + off);
    off = align_up<256>(off + sizeof(std::int32_t) * pairs);
    ws.pair_dst = reinterpret_cast<std::int32_t*>(p + off);
    off = align_up<256>(off + sizeof(std::int32_t) * pairs);
    ws.act = reinterpret_cast<__nv_bfloat16*>(p + off);
    off = align_up<256>(off + sizeof(__nv_bfloat16) * pairs * kInter);
    ws.down = reinterpret_cast<__nv_bfloat16*>(p + off);
    off = align_up<256>(off + sizeof(__nv_bfloat16) * pairs * kHidden);
    ws.fp4_buf = p + off;
    return ws;
}

void moe_prefill_experts(const __nv_bfloat16* x, const float* router_logits,
                         std::int32_t router_ld, std::int32_t T, const Nvfp4Experts& experts,
                         const MoePrefillWorkspace& ws, cudaStream_t stream) {
    if (T <= 0) return;
    CUDA_CHECK(cudaMemsetAsync(ws.counts, 0, sizeof(std::int32_t) * kExperts, stream));
    prefill_topk_kernel<<<(T + 7) / 8, 256, 0, stream>>>(router_logits, router_ld, T, ws.idx,
                                                         ws.wts, ws.counts);
    CUDA_CHECK(cudaGetLastError());
    const int tm = moe_tile_rows(T);
    const int max_tiles = moe_max_tiles_for(T, tm);
    if (T <= 256) {
        prefill_route_plan_kernel<true><<<1, 256, 0, stream>>>(ws.idx, T, tm, ws);
    } else {
        prefill_route_plan_kernel<false><<<1, 256, 0, stream>>>(ws.idx, T, tm, ws);
        CUDA_CHECK(cudaGetLastError());
        const int scatter_ctas = std::min(32, (T * kTopK + 255) / 256);
        CUDA_CHECK(pdl_launch(prefill_route_scatter_kernel, dim3(scatter_ctas), dim3(256), 0,
                              stream, ws.idx, T, ws));
    }
    CUDA_CHECK(cudaGetLastError());

    if (T <= 128) {
        if (tm == 8) {
            CUDA_CHECK(pdl_launch(moe_grouped_up_kernel<1>,
                                  dim3(static_cast<unsigned>(2 * kInter / 16),
                                       static_cast<unsigned>(max_tiles)),
                                  dim3(128), 0, stream, x, experts.w13, experts.w13_scale,
                                  experts.w13_gate_factor, experts.w13_up_factor, ws));
            CUDA_CHECK(pdl_launch(moe_grouped_down_kernel<1>,
                                  dim3(static_cast<unsigned>(kHidden / 32),
                                       static_cast<unsigned>(max_tiles)),
                                  dim3(128), 0, stream, experts.w2, experts.w2_scale,
                                  experts.w2_factor, ws));
        } else if (tm == 16) {
            CUDA_CHECK(pdl_launch(moe_grouped_up_kernel<2>,
                                  dim3(static_cast<unsigned>(2 * kInter / 16),
                                       static_cast<unsigned>(max_tiles)),
                                  dim3(128), 0, stream, x, experts.w13, experts.w13_scale,
                                  experts.w13_gate_factor, experts.w13_up_factor, ws));
            CUDA_CHECK(pdl_launch(moe_grouped_down_kernel<2>,
                                  dim3(static_cast<unsigned>(kHidden / 32),
                                       static_cast<unsigned>(max_tiles)),
                                  dim3(128), 0, stream, experts.w2, experts.w2_scale,
                                  experts.w2_factor, ws));
        } else {
            CUDA_CHECK(pdl_launch(moe_grouped_up_kernel<4>,
                                  dim3(static_cast<unsigned>(2 * kInter / 16),
                                       static_cast<unsigned>(max_tiles)),
                                  dim3(128), 0, stream, x, experts.w13, experts.w13_scale,
                                  experts.w13_gate_factor, experts.w13_up_factor, ws));
            CUDA_CHECK(pdl_launch(moe_grouped_down_kernel<4>,
                                  dim3(static_cast<unsigned>(kHidden / 32),
                                       static_cast<unsigned>(max_tiles)),
                                  dim3(128), 0, stream, experts.w2, experts.w2_scale,
                                  experts.w2_factor, ws));
        }
        return;
    }

    GemmArgs up_args;
    up_args.codes = experts.w13;
    up_args.scales = experts.w13_scale;
    up_args.factors0 = experts.w13_gate_factor;
    up_args.factors1 = experts.w13_up_factor;
    up_args.a = reinterpret_cast<const std::uint16_t*>(x);
    up_args.w = ws;
    up_args.out = reinterpret_cast<std::uint16_t*>(ws.act);
    if (tm == 64 && ws.fp4_buf != nullptr && current_device_supports_nvfp4_mma()) {
        const std::size_t cb = align_up<256>(static_cast<std::size_t>(T) * (kHidden / 2));
        const std::size_t sb = align_up<256>(static_cast<std::size_t>(T) * (kHidden / 16));
        auto* chi = ws.fp4_buf;
        auto* clo = chi + cb;
        auto* shi = clo + cb;
        auto* slo = shi + sb;
        auto* a2  = reinterpret_cast<float*>(slo + sb);
        quantize_act_nvfp4_2term_k2048_kernel<<<static_cast<unsigned>(T), 128, 0, stream>>>(
            x, chi, clo, shi, slo, a2);
        Fp4Gemm2Args fg{experts.w13, experts.w13_scale, experts.w13_gate_factor,
                        experts.w13_up_factor, chi, clo, shi, slo, a2, ws,
                        reinterpret_cast<std::uint16_t*>(ws.act)};
        wgemm_nvfp4_2term_kernel<Mode::Up, kHidden>
            <<<(2 * kInter / kFp4TN) * max_tiles, 256, kFp4Smem, stream>>>(fg);
        CUDA_CHECK(cudaGetLastError());
    } else if (tm == 128) {
        launch_wgemm<Mode::Up, kHidden, 128>(up_args, (2 * kInter / TN) * max_tiles, stream);
    } else {
        launch_wgemm<Mode::Up, kHidden, 32>(up_args, (2 * kInter / TN) * max_tiles, stream);
    }

    GemmArgs dn_args;
    dn_args.codes = experts.w2;
    dn_args.scales = experts.w2_scale;
    dn_args.factors0 = experts.w2_factor;
    dn_args.factors1 = experts.w2_factor;
    dn_args.a = reinterpret_cast<const std::uint16_t*>(ws.act);
    dn_args.w = ws;
    dn_args.out = reinterpret_cast<std::uint16_t*>(ws.down);
    if (tm == 64 && ws.fp4_buf != nullptr && current_device_supports_nvfp4_mma()) {
        const int pairs      = T * kTopK;
        const std::size_t cb = align_up<256>(static_cast<std::size_t>(pairs) * (kInter / 2));
        const std::size_t sb = align_up<256>(static_cast<std::size_t>(pairs) * (kInter / 16));
        auto* chi = ws.fp4_buf;
        auto* clo = chi + cb;
        auto* shi = clo + cb;
        auto* slo = shi + sb;
        auto* a2  = reinterpret_cast<float*>(slo + sb);
        quantize_act_nvfp4_2term_k512_kernel<<<static_cast<unsigned>((pairs + 7) / 8), 256, 0, stream>>>(
            ws.act, pairs, chi, clo, shi, slo, a2);
        Fp4Gemm2Args fg{experts.w2, experts.w2_scale, experts.w2_factor, experts.w2_factor,
                        chi, clo, shi, slo, a2, ws, reinterpret_cast<std::uint16_t*>(ws.down)};
        wgemm_nvfp4_2term_kernel<Mode::Down, kInter>
            <<<(kHidden / kFp4TN) * max_tiles, 256, kFp4Smem, stream>>>(fg);
        CUDA_CHECK(cudaGetLastError());
    } else if (tm == 128) {
        launch_wgemm<Mode::Down, kInter, 128>(dn_args, (kHidden / TN) * max_tiles, stream);
    } else {
        launch_wgemm<Mode::Down, kInter, 32>(dn_args, (kHidden / TN) * max_tiles, stream);
    }
}

void moe_prefill_combine(std::int32_t T, const float* y_shared, const float* inj, float* X,
                         const MoePrefillWorkspace& ws, cudaStream_t stream,
                         const MoeNextGrNorm* next_gr) {
    if (T <= 0) return;
    if (next_gr != nullptr) {
        prefill_combine_gr_kernel<true><<<T, kHidden / 8, 0, stream>>>(
            reinterpret_cast<const uint4*>(ws.down), ws.wts, y_shared, inj, X, *next_gr);
    } else {
        prefill_combine_gr_kernel<false><<<T, kHidden / 8, 0, stream>>>(
            reinterpret_cast<const uint4*>(ws.down), ws.wts, y_shared, inj, X, MoeNextGrNorm{});
    }
    CUDA_CHECK(cudaGetLastError());
}

void moe_prefill(const __nv_bfloat16* x, const float* router_logits, std::int32_t router_ld,
                 std::int32_t T, const Nvfp4Experts& experts, const float* y_shared,
                 const float* inj, float* X, const MoePrefillWorkspace& ws, cudaStream_t stream,
                 cudaEvent_t y_shared_ready, const MoeNextGrNorm* next_gr) {
    if (T <= 0) return;
    moe_prefill_experts(x, router_logits, router_ld, T, experts, ws, stream);
    if (y_shared_ready != nullptr) {
        CUDA_CHECK(cudaStreamWaitEvent(stream, y_shared_ready, 0));
    }
    moe_prefill_combine(T, y_shared, inj, X, ws, stream, next_gr);
}

}  // namespace qwengine::kernels
