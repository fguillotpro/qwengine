// QSA sparse attention over the paged KV cache: selected 4-token blocks plus the tail (or the
// whole causal prefix when the indexer is dense), FP32 online softmax, gated BF16 output.
#include "kernels/qsa/qsa.h"

#include "core/device.h"
#include "kernels/common/math.cuh"
#include "kernels/common/memory.cuh"
#include "kernels/common/mma.cuh"
#include "kernels/common/pdl.cuh"
#include "kernels/common/warp.cuh"
#include "kernels/qsa/fp8_e4m3_row_codec.cuh"
#include "kernels/qsa/hadamard_d256.cuh"
#include "kernels/qsa/nvfp4_group16_codec.cuh"
#include "kernels/qsa/paged_kv_address.cuh"
#include "kernels/qsa/qsa_common.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <climits>
#include <cmath>
#include <cstdint>
#include <mutex>
#include <stdexcept>

namespace qwengine::kernels {
namespace {

using Geometry = qsa::KvGeometry;

constexpr int kWarps        = 4;
constexpr int kThreads      = kWarps * 32;
constexpr bool kHalfGroup   = qsa::kGroup <= 8;  // 8 query heads/KV head -> only upper 8 MMA rows exist
constexpr int kRows         = kHalfGroup ? 8 : 16;  // stored smem rows for Q, S, P
// 32-key chunks keep the CTA well within 2 CTAs/SM on sm_120's 100 KB smem.
constexpr int kChunkKeys    = 32;
constexpr int kD            = qsa::kHeadDim;
constexpr int kStride       = kD + 8;           // halves per smem row (528 B: conflict-free ldmatrix)
constexpr int kSStride      = kChunkKeys + 4;   // floats per score row
constexpr int kPStride      = kChunkKeys + 8;   // halves per P row
constexpr int kOStride      = kD + 4;           // floats per output row (finalization)
constexpr int kSplitTokenLimit = 16;  // decode/verify widths use split-K + merge
// At most 33 splits: every split of a full 2051-key list gets >= 2 chunks, which measured as fast
// as 1-chunk splits while halving the merge traffic.
constexpr int kMaxSplits    = 33;
constexpr float kScaleLog2  = 0.0625f * 1.4426950408889634f;  // 1/16 * log2(e)

struct SharedLayout {
    static constexpr int q     = 0;
    static constexpr int k     = q + kRows * kStride * 2;
    static constexpr int v     = k + kChunkKeys * kStride * 2;
    static constexpr int s     = v + kChunkKeys * kStride * 2;
    static constexpr int p     = s + kRows * kSStride * 4;
    static constexpr int p_lo  = p + kRows * kPStride * 2;
    static constexpr int pos   = p_lo + kRows * kPStride * 2;
    static constexpr int alpha = pos + kChunkKeys * 4;
    static constexpr int l      = alpha + kRows * 4;
    static constexpr int kscale = l + kRows * 4;
    static constexpr int vscale = kscale + kChunkKeys * 4;
    static constexpr int u_cur  = vscale + kChunkKeys * 4;
    static constexpr int bytes  = u_cur + 4;
};
static_assert(kRows * kOStride * 4 <= kChunkKeys * kStride * 2, "output staging reuses sK");

// Compact K8V8 layout: sQ (4.2 KB, dead after register preload before chunk loop) and sV (unpacked
// from v_codes after QK^T barrier) both alias sK (16.9 KB), and p_lo is unused (kSplitHiLo=false).
// Shrinks SMEM 41.1 KB -> 19.2 KB (2 -> 3 CTAs/SM at <=168 regs, STACK:0), freeing SMEM headroom
// for PDL co-scheduling with qsa_qk_norm_rope and qsa_attention_merge.
struct SharedLayoutK8V8 {
    static constexpr int q      = 0;
    static constexpr int k      = 0;
    static constexpr int v      = 0;
    static constexpr int s      = k + kChunkKeys * kStride * 2;
    static constexpr int p      = s + kRows * kSStride * 4;
    static constexpr int p_lo   = p;  // unused for K8V8
    static constexpr int pos    = p + kRows * kPStride * 2;
    static constexpr int alpha  = pos + kChunkKeys * 4;
    static constexpr int l      = alpha + kRows * 4;
    static constexpr int kscale = l + kRows * 4;
    static constexpr int vscale = kscale + kChunkKeys * 4;
    static constexpr int u_cur  = vscale + kChunkKeys * 4;
    static constexpr int bytes  = (u_cur + 4 + 15) & ~15;
};
static_assert(kRows * kStride * 2 <= kChunkKeys * kStride * 2, "sQ fits inside sK");
static_assert(kRows * kOStride * 4 <= kChunkKeys * kStride * 2, "output staging reuses sK");

// K8V4 and K8V8 store Hadamard-rotated K/V and multiply in FP16; BF16 stores K/V as is.
template <QsaKvFormat Format>
inline constexpr bool kRotated   = Format != QsaKvFormat::BF16;
template <QsaKvFormat Format>
inline constexpr bool kSplitHiLo = Format == QsaKvFormat::BF16;

template <QsaKvFormat Format>
struct Elem;
template <>
struct Elem<QsaKvFormat::BF16> {
    using type = __nv_bfloat16;
    __device__ static unsigned pack(float lo, float hi) { return pack_bf16x2(lo, hi); }
    __device__ static type from_float(float x) { return __float2bfloat16_rn(x); }
    __device__ static float to_float(type x) { return __bfloat162float(x); }
    __device__ static float2 unpack(unsigned bits) { return bf16x2_bits_to_float2(bits); }
    __device__ static void mma(float (&c)[4], const unsigned (&a)[4], unsigned b0, unsigned b1) {
        mma_bf16(c[0], c[1], c[2], c[3], a[0], a[1], a[2], a[3], b0, b1);
    }
    __device__ static void mma_half(float (&c)[2], const unsigned (&a)[2], unsigned b0, unsigned b1) {
        float z2 = 0.0f, z3 = 0.0f;
        mma_bf16(c[0], c[1], z2, z3, a[0], 0u, a[1], 0u, b0, b1);
    }
};
template <>
struct Elem<QsaKvFormat::K8V4> {
    using type = __half;
    __device__ static unsigned pack(float lo, float hi) { return pack_f16x2(lo, hi); }
    __device__ static type from_float(float x) { return __float2half_rn(x); }
    __device__ static float to_float(type x) { return __half2float(x); }
    __device__ static float2 unpack(unsigned bits) { return __half22float2(half2_from_bits(bits)); }
    __device__ static void mma(float (&c)[4], const unsigned (&a)[4], unsigned b0, unsigned b1) {
        mma_f16(c[0], c[1], c[2], c[3], a[0], a[1], a[2], a[3], b0, b1);
    }
    __device__ static void mma_half(float (&c)[2], const unsigned (&a)[2], unsigned b0, unsigned b1) {
        float z2 = 0.0f, z3 = 0.0f;
        mma_f16(c[0], c[1], z2, z3, a[0], 0u, a[1], 0u, b0, b1);
    }
};
template <>
struct Elem<QsaKvFormat::K8V8> : Elem<QsaKvFormat::K8V4> {};
template <>
struct Elem<QsaKvFormat::K4V4> : Elem<QsaKvFormat::K8V4> {};

struct KvPlanes {
    const void* k;
    const void* v;
    const void* k_scale;
    const void* v_scale;
};

// Attended key list of one query: dense (all of 0..p) or the selected blocks then the tail.
struct KeyList {
    int keys;
    int selected_keys;  // 4 * selected blocks (0 when dense)
    int tail_start;
    bool dense;
    __device__ int position(const std::int32_t* __restrict__ sel, int i) const {
        if (dense) return i;
        if (i < selected_keys) return sel[i >> 2] * qsa::kBlock + (i & 3);
        return tail_start + (i - selected_keys);
    }
};

__device__ __forceinline__ KeyList make_key_list(std::int32_t p, std::int32_t count) {
    const int nb = (p + 1) / qsa::kBlock;
    KeyList list;
    list.dense = nb <= qsa::kTopBlocks;
    if (list.dense) {
        list.keys = p + 1;
        list.selected_keys = 0;
        list.tail_start = 0;
    } else {
        list.selected_keys = count * qsa::kBlock;
        list.tail_start    = nb * qsa::kBlock;
        list.keys          = list.selected_keys + (p + 1 - list.tail_start);
    }
    return list;
}

// Gathers one chunk of K and V (kChunkKeys keys, positions in pos[], -1 = padding) into shared
// memory. BF16: copied. K8V4/K8V8: K as its E4M3 codes in FP16 (exact) with the per-key FP16 row
// scale in kscale[] (applied to the FP32 scores). K8V4 V: E2M1 code * E4M3 group scale in FP16
// (exact). K8V8 V: E4M3 codes in FP16 (exact) with the per-key scale in vscale[] (folded into
// the probabilities). Ends with the data visible to the CTA.
template <QsaKvFormat Format>
__device__ __forceinline__ void load_chunk(const KvPlanes& cache, int kv_head, const int* pos,
                                           typename Elem<Format>::type* sk,
                                           typename Elem<Format>::type* sv, float* kscale,
                                           float* vscale, int thread) {
    if constexpr (Format == QsaKvFormat::BF16) {
        const auto* k = static_cast<const __nv_bfloat16*>(cache.k);
        const auto* v = static_cast<const __nv_bfloat16*>(cache.v);
        constexpr int kParts = kD / 8;  // 16-byte parts per row
#pragma unroll
        for (int j = 0; j < kChunkKeys * kParts / kThreads; ++j) {
            const int idx  = thread + j * kThreads;
            const int key  = idx / kParts;
            const int part = idx % kParts;
            const int p    = pos[key];
            const std::int64_t off =
                p >= 0 ? paged_kv_position_offset<kD, qsa::kKvHeads>(kv_head, p, part * 8) : 0;
            cp_async_zfill<16, Cache::cg>(sk + key * kStride + part * 8, k + off, p >= 0 ? 16 : 0);
            cp_async_zfill<16, Cache::cg>(sv + key * kStride + part * 8, v + off, p >= 0 ? 16 : 0);
        }
        cp_commit();
        cp_wait<0>();
    } else if constexpr (Format == QsaKvFormat::K8V8) {
        constexpr int kParts = kD / 16;                         // 16 codes per part
        constexpr int kLoads = kChunkKeys * kParts / kThreads;  // 4 per operand
        const std::uint8_t* planes_codes[2] = {static_cast<const std::uint8_t*>(cache.k),
                                        static_cast<const std::uint8_t*>(cache.v)};
        const __half* planes_scales[2] = {static_cast<const __half*>(cache.k_scale),
                                        static_cast<const __half*>(cache.v_scale)};
        int4 codes[2][kLoads];
        // One warp loads the 32 per-key K and V row scales (eliminates 16x redundant scale loads
        // and 8 scale registers per thread).
        if (thread < kChunkKeys) {
            const int p = pos[thread];
            if (p >= 0) {
                const int page       = paged_kv_physical_page(p);
                const int off        = p & kPagedKVPageMask;
                const std::int64_t si = kv_cache_fp8_scale_index<Geometry>(page, kv_head, off);
                kscale[thread]       = __half2float(planes_scales[0][si]);
                vscale[thread]       = __half2float(planes_scales[1][si]);
            } else {
                kscale[thread] = 0.0f;
                vscale[thread] = 0.0f;
            }
        }
#pragma unroll
        for (int operand = 0; operand < 2; ++operand) {
#pragma unroll
            for (int j = 0; j < kLoads; ++j) {
                const int idx  = thread + j * kThreads;
                const int key  = idx / kParts;
                const int part = idx % kParts;
                const int p    = pos[key];
                if (p >= 0) {
                    const int page = paged_kv_physical_page(p);
                    const int off  = p & kPagedKVPageMask;
                    codes[operand][j]  = load_vec<int4>(planes_codes[operand] +
                                                        kv_cache_fp8_code_index<Geometry>(page, kv_head, part * 16, off));
                } else {
                    codes[operand][j]  = make_int4(0, 0, 0, 0);
                }
            }
        }
#pragma unroll
        for (int operand = 0; operand < 2; ++operand) {
#pragma unroll
            for (int j = 0; j < kLoads; ++j) {
                const int idx  = thread + j * kThreads;
                const int key  = idx / kParts;
                const int part = idx % kParts;
                const auto* c2 = reinterpret_cast<const std::uint16_t*>(&codes[operand][j]);
                unsigned h[8];
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const __half2 value = kv_cache_fp8_code2_to_half2(c2[i]);
                    h[i]                = load_vec<unsigned>(&value);
                }
                __half* dst = (operand == 0 ? sk : sv) + key * kStride + part * 16;
                store_vec(dst, make_uint4(h[0], h[1], h[2], h[3]));
                store_vec(dst + 8, make_uint4(h[4], h[5], h[6], h[7]));
            }
        }
    } else if constexpr (Format == QsaKvFormat::K4V4) {
        const auto* k_codes  = static_cast<const std::uint8_t*>(cache.k);
        const auto* k_scales = static_cast<const std::uint8_t*>(cache.k_scale);
        const auto* v_codes  = static_cast<const std::uint8_t*>(cache.v);
        const auto* v_scales = static_cast<const std::uint8_t*>(cache.v_scale);
        constexpr int kParts = kD / 32;  // 32 codes (2 groups of 16) per 16B load
        constexpr int kLoads = kChunkKeys * kParts / kThreads;  // 4 per operand
        int4 kc[kLoads], vc[kLoads];
        std::uint16_t ks[kLoads], vs[kLoads];
        if (thread < kChunkKeys) {
            kscale[thread] = (pos[thread] >= 0) ? 1.0f : 0.0f;
        }
#pragma unroll
        for (int j = 0; j < kLoads; ++j) {
            const int idx  = thread + j * kThreads;
            const int key  = idx / kParts;
            const int part = idx % kParts;
            const int p    = pos[key];
            if (p >= 0) {
                const int page = paged_kv_physical_page(p);
                const int off  = p & kPagedKVPageMask;
                const std::int64_t coff = kv_cache_nvfp4_code_index<Geometry>(page, kv_head, part * 32, off);
                const std::int64_t soff = kv_cache_nvfp4_scale_index<Geometry>(page, kv_head, part * 2, off);
                kc[j] = load_vec<int4>(k_codes + coff);
                ks[j] = load_vec<std::uint16_t>(k_scales + soff);
                vc[j] = load_vec<int4>(v_codes + coff);
                vs[j] = load_vec<std::uint16_t>(v_scales + soff);
            } else {
                kc[j] = make_int4(0, 0, 0, 0);
                vc[j] = make_int4(0, 0, 0, 0);
                ks[j] = 0;
                vs[j] = 0;
            }
        }
#pragma unroll
        for (int j = 0; j < kLoads; ++j) {
            const int idx  = thread + j * kThreads;
            const int key  = idx / kParts;
            const int part = idx % kParts;
            {
                const auto* bytes = reinterpret_cast<const std::uint8_t*>(&kc[j]);
                const auto lo = kv_cache_nvfp4_dequant_f16x16(bytes, static_cast<std::uint8_t>(ks[j] & 0xff));
                const auto hi = kv_cache_nvfp4_dequant_f16x16(bytes + 8, static_cast<std::uint8_t>(ks[j] >> 8));
                __half* dst = sk + key * kStride + part * 32;
                store_vec(dst, lo.lo);
                store_vec(dst + 8, lo.hi);
                store_vec(dst + 16, hi.lo);
                store_vec(dst + 24, hi.hi);
            }
            {
                const auto* bytes = reinterpret_cast<const std::uint8_t*>(&vc[j]);
                const auto lo = kv_cache_nvfp4_dequant_f16x16(bytes, static_cast<std::uint8_t>(vs[j] & 0xff));
                const auto hi = kv_cache_nvfp4_dequant_f16x16(bytes + 8, static_cast<std::uint8_t>(vs[j] >> 8));
                __half* dst = sv + key * kStride + part * 32;
                store_vec(dst, lo.lo);
                store_vec(dst + 8, lo.hi);
                store_vec(dst + 16, hi.lo);
                store_vec(dst + 24, hi.hi);
            }
        }
    } else {
        const auto* k_codes  = static_cast<const std::uint8_t*>(cache.k);
        const auto* k_scales = static_cast<const __half*>(cache.k_scale);
        const auto* v_codes  = static_cast<const std::uint8_t*>(cache.v);
        const auto* v_scales = static_cast<const std::uint8_t*>(cache.v_scale);
        constexpr int kKParts = kD / 16;  // 16 codes per part
        constexpr int kVParts = kD / 32;  // 32 codes (two groups) per part
        constexpr int kKLoads = kChunkKeys * kKParts / kThreads;  // 8
        constexpr int kVLoads = kChunkKeys * kVParts / kThreads;  // 4
        int4 kc[kKLoads];
        int4 vc[kVLoads];
        std::uint16_t vs[kVLoads];
        if (thread < kChunkKeys) {
            const int p = pos[thread];
            if (p >= 0) {
                const int page = paged_kv_physical_page(p);
                const int off  = p & kPagedKVPageMask;
                kscale[thread] = __half2float(k_scales[kv_cache_fp8_scale_index<Geometry>(page, kv_head, off)]);
            } else {
                kscale[thread] = 0.0f;
            }
        }
#pragma unroll
        for (int j = 0; j < kKLoads; ++j) {
            const int idx  = thread + j * kThreads;
            const int key  = idx / kKParts;
            const int part = idx % kKParts;
            const int p    = pos[key];
            if (p >= 0) {
                const int page = paged_kv_physical_page(p);
                const int off  = p & kPagedKVPageMask;
                kc[j] = load_vec<int4>(k_codes + kv_cache_fp8_code_index<Geometry>(page, kv_head,
                                                                                   part * 16, off));
            } else {
                kc[j] = make_int4(0, 0, 0, 0);
            }
        }
#pragma unroll
        for (int j = 0; j < kVLoads; ++j) {
            const int idx  = thread + j * kThreads;
            const int key  = idx / kVParts;
            const int part = idx % kVParts;
            const int p    = pos[key];
            if (p >= 0) {
                const int page = paged_kv_physical_page(p);
                const int off  = p & kPagedKVPageMask;
                vc[j] = load_vec<int4>(v_codes + kv_cache_nvfp4_code_index<Geometry>(
                                                     page, kv_head, part * 32, off));
                vs[j] = load_vec<std::uint16_t>(v_scales + kv_cache_nvfp4_scale_index<Geometry>(
                                                               page, kv_head, part * 2, off));
            } else {
                vc[j] = make_int4(0, 0, 0, 0);
                vs[j] = 0;
            }
        }
#pragma unroll
        for (int j = 0; j < kKLoads; ++j) {
            const int idx  = thread + j * kThreads;
            const int key  = idx / kKParts;
            const int part = idx % kKParts;
            const auto* codes = reinterpret_cast<const std::uint16_t*>(&kc[j]);
            unsigned h[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const __half2 value = kv_cache_fp8_code2_to_half2(codes[i]);
                h[i]                = load_vec<unsigned>(&value);
            }
            __half* dst = sk + key * kStride + part * 16;
            store_vec(dst, make_uint4(h[0], h[1], h[2], h[3]));
            store_vec(dst + 8, make_uint4(h[4], h[5], h[6], h[7]));
        }
#pragma unroll
        for (int j = 0; j < kVLoads; ++j) {
            const int idx  = thread + j * kThreads;
            const int key  = idx / kVParts;
            const int part = idx % kVParts;
            const auto* bytes = reinterpret_cast<const std::uint8_t*>(&vc[j]);
            const auto lo = kv_cache_nvfp4_dequant_f16x16(bytes, static_cast<std::uint8_t>(vs[j] & 0xff));
            const auto hi = kv_cache_nvfp4_dequant_f16x16(bytes + 8, static_cast<std::uint8_t>(vs[j] >> 8));
            __half* dst = sv + key * kStride + part * 32;
            store_vec(dst, lo.lo);
            store_vec(dst + 8, lo.hi);
            store_vec(dst + 16, hi.lo);
            store_vec(dst + 24, hi.hi);
        }
    }
    __syncthreads();
}


__device__ __forceinline__ int swz256_b(int row, int seg16) {
    return row * 256 + ((seg16 ^ (row & 7)) << 4);
}

// Fused K8V8 raw-FP8 K-load (no FP16 unpack) + V-prefetch for sm_89+ mma_fp8_e4m3 QK^T.
__device__ __forceinline__ void load_k8v8_k_fp8_and_prefetch_v(
    const KvPlanes& cache, int kv_head, const int* pos, std::uint8_t* sk_fp8, float* kscale_smem,
    float* vscale_smem, int4 (&v_codes)[kChunkKeys * (kD / 16) / kThreads], int thread) {
    constexpr int kParts = kD / 16;                         // 16 codes per part
    constexpr int kLoads = kChunkKeys * kParts / kThreads;  // 4 per thread
    const auto* k_plane  = static_cast<const std::uint8_t*>(cache.k);
    const auto* v_plane  = static_cast<const std::uint8_t*>(cache.v);
    const auto* ks_plane = static_cast<const __half*>(cache.k_scale);
    const auto* vs_plane = static_cast<const __half*>(cache.v_scale);
    if (thread < kChunkKeys) {
        const int p = pos[thread];
        if (p >= 0) {
            const int page        = paged_kv_physical_page(p);
            const int off         = p & kPagedKVPageMask;
            const std::int64_t si = kv_cache_fp8_scale_index<Geometry>(page, kv_head, off);
            kscale_smem[thread]   = __half2float(ks_plane[si]);
            vscale_smem[thread]   = __half2float(vs_plane[si]);
        } else {
            kscale_smem[thread] = 0.0f;
            vscale_smem[thread] = 0.0f;
        }
    }
    int4 k_codes[kLoads];
#pragma unroll
    for (int j = 0; j < kLoads; ++j) {
        const int idx  = thread + j * kThreads;
        const int key  = idx / kParts;
        const int part = idx % kParts;
        const int p    = pos[key];
        if (p >= 0) {
            const int page          = paged_kv_physical_page(p);
            const int off           = p & kPagedKVPageMask;
            const std::int64_t coff = kv_cache_fp8_code_index<Geometry>(page, kv_head, part * 16, off);
            k_codes[j]              = load_vec<int4>(k_plane + coff);
            v_codes[j]              = load_vec<int4>(v_plane + coff);
        } else {
            k_codes[j] = make_int4(0, 0, 0, 0);
            v_codes[j] = make_int4(0, 0, 0, 0);
        }
    }
#pragma unroll
    for (int j = 0; j < kLoads; ++j) {
        const int idx  = thread + j * kThreads;
        const int key  = idx / kParts;
        const int part = idx % kParts;
        store_vec(sk_fp8 + swz256_b(key, part), k_codes[j]);
    }
    __syncthreads();
}

// Fused K8V8 K-load + V-prefetch: computes paged KV address once per key/part, issues both K and
// V 16B loads before K->FP16 unpack so V DRAM latency hides behind K unpack, barrier, and QK^T.
__device__ __forceinline__ void load_k8v8_k_and_prefetch_v(
    const KvPlanes& cache, int kv_head, const int* pos, __half* sk_smem, float* kscale_smem,
    float* vscale_smem, int4 (&v_codes)[kChunkKeys * (kD / 16) / kThreads], int thread) {
    constexpr int kParts = kD / 16;                         // 16 codes per part
    constexpr int kLoads = kChunkKeys * kParts / kThreads;  // 4 per thread
    const auto* k_plane  = static_cast<const std::uint8_t*>(cache.k);
    const auto* v_plane  = static_cast<const std::uint8_t*>(cache.v);
    const auto* ks_plane = static_cast<const __half*>(cache.k_scale);
    const auto* vs_plane = static_cast<const __half*>(cache.v_scale);
    if (thread < kChunkKeys) {
        const int p = pos[thread];
        if (p >= 0) {
            const int page        = paged_kv_physical_page(p);
            const int off         = p & kPagedKVPageMask;
            const std::int64_t si = kv_cache_fp8_scale_index<Geometry>(page, kv_head, off);
            kscale_smem[thread]   = __half2float(ks_plane[si]);
            vscale_smem[thread]   = __half2float(vs_plane[si]);
        } else {
            kscale_smem[thread] = 0.0f;
            vscale_smem[thread] = 0.0f;
        }
    }
    int4 k_codes[kLoads];
#pragma unroll
    for (int j = 0; j < kLoads; ++j) {
        const int idx  = thread + j * kThreads;
        const int key  = idx / kParts;
        const int part = idx % kParts;
        const int p    = pos[key];
        if (p >= 0) {
            const int page          = paged_kv_physical_page(p);
            const int off           = p & kPagedKVPageMask;
            const std::int64_t coff = kv_cache_fp8_code_index<Geometry>(page, kv_head, part * 16, off);
            k_codes[j]              = load_vec<int4>(k_plane + coff);
            v_codes[j]              = load_vec<int4>(v_plane + coff);
        } else {
            k_codes[j] = make_int4(0, 0, 0, 0);
            v_codes[j] = make_int4(0, 0, 0, 0);
        }
    }
#pragma unroll
    for (int j = 0; j < kLoads; ++j) {
        const int idx  = thread + j * kThreads;
        const int key  = idx / kParts;
        const int part = idx % kParts;
        const auto* c2 = reinterpret_cast<const std::uint16_t*>(&k_codes[j]);
        unsigned h[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const __half2 value = kv_cache_fp8_code2_to_half2(c2[i]);
            h[i]                = load_vec<unsigned>(&value);
        }
        __half* dst = sk_smem + key * kStride + part * 16;
        store_vec(dst, make_uint4(h[0], h[1], h[2], h[3]));
        store_vec(dst + 8, make_uint4(h[4], h[5], h[6], h[7]));
    }
    __syncthreads();
}

__device__ __forceinline__ void unpack_k8v8_codes(const int4 (&codes)[kChunkKeys * (kD / 16) / kThreads],
                                                  __half* dst_smem, int thread) {
    constexpr int kParts = kD / 16;
    constexpr int kLoads = kChunkKeys * kParts / kThreads;
#pragma unroll
    for (int j = 0; j < kLoads; ++j) {
        const int idx  = thread + j * kThreads;
        const int key  = idx / kParts;
        const int part = idx % kParts;
        const auto* c2 = reinterpret_cast<const std::uint16_t*>(&codes[j]);
        unsigned h[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const __half2 value = kv_cache_fp8_code2_to_half2(c2[i]);
            h[i]                = load_vec<unsigned>(&value);
        }
        __half* dst = dst_smem + key * kStride + part * 16;
        store_vec(dst, make_uint4(h[0], h[1], h[2], h[3]));
        store_vec(dst + 8, make_uint4(h[4], h[5], h[6], h[7]));
    }
}


// Pair-kernel chunk load for K4V4 and K8V4: K into sk exactly as load_chunk does (codes -> FP16,
// K8V4 row scales in kscale[]), the chunk's NVFP4 V codes and group scales kept in registers
// (in the K8V8 prefetch array: codes in v[0..1], scales in v[2].x/.y). unpack_nvfp4_v writes V
// after Q K^T into the then-dead sk (as K8V8 does), so V needs no buffer of its own and the pair
// kernel fits 3 CTAs/SM. No barrier: the caller syncs before reading sk.
constexpr int kNvfp4VLoads = kChunkKeys * (kD / 32) / kThreads;  // 32 codes (2 groups) per load
static_assert(kNvfp4VLoads == 2 && kChunkKeys * (kD / 16) / kThreads == 4);

template <QsaKvFormat Format>
__device__ __forceinline__ void load_k_and_prefetch_nvfp4_v(
    const KvPlanes& cache, int kv_head, const int* pos, __half* sk, float* kscale,
    int4 (&v)[kChunkKeys * (kD / 16) / kThreads], int thread) {
    static_assert(Format == QsaKvFormat::K4V4 || Format == QsaKvFormat::K8V4);
    const auto* v_codes  = static_cast<const std::uint8_t*>(cache.v);
    const auto* v_scales = static_cast<const std::uint8_t*>(cache.v_scale);
    constexpr int kVParts = kD / 32;
#pragma unroll
    for (int j = 0; j < kNvfp4VLoads; ++j) {
        const int idx  = thread + j * kThreads;
        const int key  = idx / kVParts;
        const int part = idx % kVParts;
        const int p    = pos[key];
        if (p >= 0) {
            const int page = paged_kv_physical_page(p);
            const int off  = p & kPagedKVPageMask;
            v[j] = load_vec<int4>(v_codes + kv_cache_nvfp4_code_index<Geometry>(
                                                page, kv_head, part * 32, off));
            (j == 0 ? v[2].x : v[2].y) = load_vec<std::uint16_t>(
                v_scales + kv_cache_nvfp4_scale_index<Geometry>(page, kv_head, part * 2, off));
        } else {
            v[j] = make_int4(0, 0, 0, 0);
            (j == 0 ? v[2].x : v[2].y) = 0;
        }
    }
    if constexpr (Format == QsaKvFormat::K4V4) {
        const auto* k_codes  = static_cast<const std::uint8_t*>(cache.k);
        const auto* k_scales = static_cast<const std::uint8_t*>(cache.k_scale);
        int4 kc[kNvfp4VLoads];
        std::uint16_t ks[kNvfp4VLoads];
        if (thread < kChunkKeys) {
            kscale[thread] = (pos[thread] >= 0) ? 1.0f : 0.0f;
        }
#pragma unroll
        for (int j = 0; j < kNvfp4VLoads; ++j) {
            const int idx  = thread + j * kThreads;
            const int key  = idx / kVParts;
            const int part = idx % kVParts;
            const int p    = pos[key];
            if (p >= 0) {
                const int page = paged_kv_physical_page(p);
                const int off  = p & kPagedKVPageMask;
                kc[j] = load_vec<int4>(k_codes + kv_cache_nvfp4_code_index<Geometry>(
                                                     page, kv_head, part * 32, off));
                ks[j] = load_vec<std::uint16_t>(k_scales + kv_cache_nvfp4_scale_index<Geometry>(
                                                               page, kv_head, part * 2, off));
            } else {
                kc[j] = make_int4(0, 0, 0, 0);
                ks[j] = 0;
            }
        }
#pragma unroll
        for (int j = 0; j < kNvfp4VLoads; ++j) {
            const int idx     = thread + j * kThreads;
            const int key     = idx / kVParts;
            const int part    = idx % kVParts;
            const auto* bytes = reinterpret_cast<const std::uint8_t*>(&kc[j]);
            const auto lo     = kv_cache_nvfp4_dequant_f16x16(bytes, std::uint8_t(ks[j] & 0xff));
            const auto hi     = kv_cache_nvfp4_dequant_f16x16(bytes + 8, std::uint8_t(ks[j] >> 8));
            __half* dst       = sk + key * kStride + part * 32;
            store_vec(dst, lo.lo);
            store_vec(dst + 8, lo.hi);
            store_vec(dst + 16, hi.lo);
            store_vec(dst + 24, hi.hi);
        }
    } else {
        const auto* k_codes   = static_cast<const std::uint8_t*>(cache.k);
        const auto* k_scales  = static_cast<const __half*>(cache.k_scale);
        constexpr int kKParts = kD / 16;  // 16 codes per part
        constexpr int kKLoads = kChunkKeys * kKParts / kThreads;
        int4 kc[kKLoads];
        if (thread < kChunkKeys) {
            const int p = pos[thread];
            if (p >= 0) {
                const int page = paged_kv_physical_page(p);
                const int off  = p & kPagedKVPageMask;
                kscale[thread] =
                    __half2float(k_scales[kv_cache_fp8_scale_index<Geometry>(page, kv_head, off)]);
            } else {
                kscale[thread] = 0.0f;
            }
        }
#pragma unroll
        for (int j = 0; j < kKLoads; ++j) {
            const int idx  = thread + j * kThreads;
            const int key  = idx / kKParts;
            const int part = idx % kKParts;
            const int p    = pos[key];
            if (p >= 0) {
                const int page = paged_kv_physical_page(p);
                const int off  = p & kPagedKVPageMask;
                kc[j] = load_vec<int4>(k_codes + kv_cache_fp8_code_index<Geometry>(page, kv_head,
                                                                                   part * 16, off));
            } else {
                kc[j] = make_int4(0, 0, 0, 0);
            }
        }
#pragma unroll
        for (int j = 0; j < kKLoads; ++j) {
            const int idx     = thread + j * kThreads;
            const int key     = idx / kKParts;
            const int part    = idx % kKParts;
            const auto* codes = reinterpret_cast<const std::uint16_t*>(&kc[j]);
            unsigned h[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const __half2 value = kv_cache_fp8_code2_to_half2(codes[i]);
                h[i]                = load_vec<unsigned>(&value);
            }
            __half* dst = sk + key * kStride + part * 16;
            store_vec(dst, make_uint4(h[0], h[1], h[2], h[3]));
            store_vec(dst + 8, make_uint4(h[4], h[5], h[6], h[7]));
        }
    }
}

__device__ __forceinline__ void unpack_nvfp4_v(const int4 (&v)[kChunkKeys * (kD / 16) / kThreads],
                                               __half* sv, int thread) {
    constexpr int kVParts = kD / 32;
#pragma unroll
    for (int j = 0; j < kNvfp4VLoads; ++j) {
        const int idx     = thread + j * kThreads;
        const int key     = idx / kVParts;
        const int part    = idx % kVParts;
        const auto* bytes = reinterpret_cast<const std::uint8_t*>(&v[j]);
        const int vs      = j == 0 ? v[2].x : v[2].y;
        const auto lo     = kv_cache_nvfp4_dequant_f16x16(bytes, std::uint8_t(vs & 0xff));
        const auto hi     = kv_cache_nvfp4_dequant_f16x16(bytes + 8, std::uint8_t(vs >> 8));
        __half* dst       = sv + key * kStride + part * 32;
        store_vec(dst, lo.lo);
        store_vec(dst + 8, lo.hi);
        store_vec(dst + 16, hi.lo);
        store_vec(dst + 24, hi.hi);
    }
}

// Final output of one query-head row held as values[r] = dim lane + 32 r (already normalized,
// in the cache basis): inverse Hadamard for K8V4/K8V8, gate, BF16 store.
template <QsaKvFormat Format>
__device__ __forceinline__ void store_output_row(float (&values)[8], int token, int head,
                                                 const __nv_bfloat16* __restrict__ qkv,
                                                 __nv_bfloat16* __restrict__ out, int lane) {
    if constexpr (kRotated<Format>) normalized_hadamard_d256_inplace(values, lane);
    const __nv_bfloat16* gate =
        qkv + static_cast<std::int64_t>(token) * qsa::kQkvLd + head * 2 * kD + kD;
    __nv_bfloat16* dst = out + static_cast<std::int64_t>(token) * qsa::kOutLd + head * kD;
#pragma unroll
    for (int r = 0; r < 8; ++r) {
        const int d = lane + 32 * r;
        dst[d]      = __float2bfloat16_rn(values[r] * sigmoid(__bfloat162float(gate[d])));
    }
}

template <QsaKvFormat Format, bool Split>
__global__ __launch_bounds__(kThreads, Format == QsaKvFormat::K8V8 ? 3 : 2) void qsa_attention_kernel(
    KvPlanes cache, const __nv_bfloat16* __restrict__ q, const __nv_bfloat16* __restrict__ qkv,
    const std::int32_t* __restrict__ positions, const std::int32_t* __restrict__ selected,
    const std::int32_t* __restrict__ counts, std::int32_t splits, float* __restrict__ part_o,
    float* __restrict__ part_ml, __nv_bfloat16* __restrict__ out) {
    using E      = Elem<Format>;
    using T      = typename E::type;
    using Layout = std::conditional_t<Format == QsaKvFormat::K8V8, SharedLayoutK8V8, SharedLayout>;
    extern __shared__ __align__(16) std::uint8_t smem[];
    T* sq         = reinterpret_cast<T*>(smem + Layout::q);
    T* sk         = reinterpret_cast<T*>(smem + Layout::k);
    T* sv         = reinterpret_cast<T*>(smem + Layout::v);
    float* ss     = reinterpret_cast<float*>(smem + Layout::s);
    T* sp         = reinterpret_cast<T*>(smem + Layout::p);
    T* sp_lo      = reinterpret_cast<T*>(smem + Layout::p_lo);
    int* spos     = reinterpret_cast<int*>(smem + Layout::pos);
    float* salpha = reinterpret_cast<float*>(smem + Layout::alpha);
    float* sl     = reinterpret_cast<float*>(smem + Layout::l);
    float* skscale = reinterpret_cast<float*>(smem + Layout::kscale);
    float* svscale = reinterpret_cast<float*>(smem + Layout::vscale);
    float* su_cur  = reinterpret_cast<float*>(smem + Layout::u_cur);

    // Programmatic dependent (pdl.cuh): wait for qsa_qk_norm_rope_kv_append (and
    // transitively w.qkv) before releasing qsa_attention_merge_kernel via pdl_trigger(),
    // so merge can safely preload gate from qkv ahead of its own pdl_wait().
    pdl_wait();
    pdl_trigger();
    q        = pdl_coherent(q);
    qkv      = pdl_coherent(qkv);
    selected = pdl_coherent(selected);
    counts   = pdl_coherent(counts);
    const int thread  = static_cast<int>(threadIdx.x);
    const int warp    = thread >> 5;
    const int lane    = thread & 31;
    const int token   = static_cast<int>(blockIdx.x);
    const int kv_head = static_cast<int>(blockIdx.y);
    const int split   = static_cast<int>(blockIdx.z);
    const int g       = lane >> 2;
    const int c       = lane & 3;

    const KeyList list = make_key_list(positions[token], counts[token]);
    const std::int32_t* sel = selected + static_cast<std::int64_t>(token) * qsa::kTopBlocks;
    const int chunks        = (list.keys + kChunkKeys - 1) / kChunkKeys;
    const int base          = chunks / splits;
    const int rem           = chunks % splits;
    const int chunk_begin   = split * base + min(split, rem);
    const int chunk_end     = chunk_begin + base + (split < rem ? 1 : 0);
    const std::int64_t unit = (static_cast<std::int64_t>(token) * qsa::kKvHeads + kv_head) * splits + split;

    if constexpr (Split) {
        if (chunk_begin >= chunk_end) {  // no keys: publish empty ml; merge skips part_o
            if (thread < qsa::kGroup) {
                part_ml[(unit * qsa::kGroup + thread) * 2]     = -INFINITY;
                part_ml[(unit * qsa::kGroup + thread) * 2 + 1] = 0.0f;
            }
            return;
        }
    }

    // Query tile: rows 0..11 = query heads 12*kv_head + row, 12..15 = 0. K8V4: the query is
    // Hadamard-rotated and kept as FP16 hi + lo (staged in sK) so the scores lose nothing to the
    // FP16 rounding of the rotated query.
    T* sq_lo = sk;
    for (int row = warp; row < kRows; row += kWarps) {
        float values[8];
        if (row < qsa::kGroup) {
            const __nv_bfloat16* src =
                q + (static_cast<std::int64_t>(token) * qsa::kHeads + kv_head * qsa::kGroup + row) * kD;
#pragma unroll
            for (int r = 0; r < 8; ++r) values[r] = __bfloat162float(src[lane + 32 * r]);
            if constexpr (kRotated<Format>) normalized_hadamard_d256_inplace(values, lane);
        } else {
#pragma unroll
            for (int r = 0; r < 8; ++r) values[r] = 0.0f;
        }
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            const T hi = E::from_float(values[r]);
            sq[row * kStride + lane + 32 * r] = hi;
            if constexpr (kRotated<Format> && kSplitHiLo<Format>) {
                sq_lo[row * kStride + lane + 32 * r] = E::from_float(values[r] - E::to_float(hi));
            }
        }
    }
    __syncthreads();
    constexpr int kQRegs = kHalfGroup ? 2 : 4;
    unsigned qa[kD / 16][kQRegs];
    unsigned ql[(kRotated<Format> && kSplitHiLo<Format>) ? kD / 16 : 1][kQRegs];
#pragma unroll
    for (int ks = 0; ks < kD / 16; ++ks) {
        if constexpr (kHalfGroup) {
            const int offset = (lane & 7) * kStride + ks * 16 + ((lane >> 3) & 1) * 8;
            ldmatrix_x2(qa[ks][0], qa[ks][1], smem_addr(sq + offset));
            if constexpr (kRotated<Format> && kSplitHiLo<Format>) {
                ldmatrix_x2(ql[ks][0], ql[ks][1], smem_addr(sq_lo + offset));
            }
        } else {
            const int offset = (lane & 15) * kStride + ks * 16 + (lane >> 4) * 8;
            ldmatrix_x4(qa[ks][0], qa[ks][1], qa[ks][2], qa[ks][3], smem_addr(sq + offset));
            if constexpr (kRotated<Format> && kSplitHiLo<Format>) {
                ldmatrix_x4(ql[ks][0], ql[ks][1], ql[ks][2], ql[ks][3], smem_addr(sq_lo + offset));
            }
        }
    }

    float o[8][kHalfGroup ? 2 : 4] = {};
    // Softmax row state, owned by the 8 threads of row thread >> 3.
    const int srow = thread >> 3;
    const int ssub = thread & 7;
    float m_run    = -INFINITY;
    float l_run    = 0.0f;
    // K8V8: O is accumulated in units of u_run (V = code * per-key scale; P carries scale / u).
    float u_run    = 1.0f;

    for (int chunk = chunk_begin; chunk < chunk_end; ++chunk) {
        const int key_base = chunk * kChunkKeys;
        const int valid    = min(kChunkKeys, list.keys - key_base);
        if (thread < kChunkKeys) spos[thread] = thread < valid ? list.position(sel, key_base + thread) : -1;
        __syncthreads();  // spos visible AND previous chunk's PV reads of sv/sp are done
        int4 v_codes[kChunkKeys * (kD / 16) / kThreads];
        if constexpr (Format == QsaKvFormat::K8V8) {
            load_k8v8_k_and_prefetch_v(cache, kv_head, spos, sk, skscale, svscale, v_codes, thread);
        } else {
            load_chunk<Format>(cache, kv_head, spos, sk, sv, skscale, svscale, thread);
        }

        // S = Q K^T for this warp's 8 keys (one n-tile; one x4 ldmatrix covers two k-steps).
        {
            float acc[kHalfGroup ? 2 : 4] = {};
#pragma unroll
            for (int ks = 0; ks < kD / 16; ks += 2) {
                const int key = warp * 8 + (lane & 7);
                const int col = ks * 16 + (lane >> 3) * 8;
                unsigned b0, b1, b2, b3;
                ldmatrix_x4(b0, b1, b2, b3, smem_addr(sk + key * kStride + col));
                if constexpr (kHalfGroup) {
                    E::mma_half(acc, qa[ks], b0, b1);
                    E::mma_half(acc, qa[ks + 1], b2, b3);
                    if constexpr (kRotated<Format> && kSplitHiLo<Format>) {
                        E::mma_half(acc, ql[ks], b0, b1);
                        E::mma_half(acc, ql[ks + 1], b2, b3);
                    }
                } else {
                    E::mma(acc, qa[ks], b0, b1);
                    E::mma(acc, qa[ks + 1], b2, b3);
                    if constexpr (kRotated<Format> && kSplitHiLo<Format>) {
                        E::mma(acc, ql[ks], b0, b1);
                        E::mma(acc, ql[ks + 1], b2, b3);
                    }
                }
            }
            const int key = warp * 8 + 2 * c;
            float scale0 = kScaleLog2, scale1 = kScaleLog2;
            if constexpr (kRotated<Format>) {
                scale0 *= skscale[key];
                scale1 *= skscale[key + 1];
            }
            const float s0 = key < valid ? acc[0] * scale0 : -INFINITY;
            const float s1 = key + 1 < valid ? acc[1] * scale1 : -INFINITY;
            store_vec(ss + g * kSStride + key, make_float2(s0, s1));
            if constexpr (!kHalfGroup) {
                const float s2 = key < valid ? acc[2] * scale0 : -INFINITY;
                const float s3 = key + 1 < valid ? acc[3] * scale1 : -INFINITY;
                store_vec(ss + (g + 8) * kSStride + key, make_float2(s2, s3));
            }
        }
        __syncthreads();

        if constexpr (Format == QsaKvFormat::K8V8) {
            unpack_k8v8_codes(v_codes, sv, thread);
        }

        // Online softmax over the chunk: 8 threads per row, 4 keys each. Warps with srow >= kGroup
        // are padded zero rows and skip all softmax/exp2f/pack work uniformly (no warp divergence).
        if (srow < qsa::kGroup) {
            const float4 a = load_vec<float4>(ss + srow * kSStride + ssub * 4);
            const float s4[4] = {a.x, a.y, a.z, a.w};
            float m_local = fmaxf(fmaxf(s4[0], s4[1]), fmaxf(s4[2], s4[3]));
            m_local = fmaxf(m_local, __shfl_xor_sync(kFullWarpMask, m_local, 1));
            m_local = fmaxf(m_local, __shfl_xor_sync(kFullWarpMask, m_local, 2));
            m_local = fmaxf(m_local, __shfl_xor_sync(kFullWarpMask, m_local, 4));
            const float m_new = fmaxf(m_run, m_local);  // finite: every chunk has a valid key
            const float alpha = exp2f(m_run - m_new);
            float p[4];
            float sum = 0.0f;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                p[i] = exp2f(s4[i] - m_new);
                sum += p[i];
            }
            sum += __shfl_xor_sync(kFullWarpMask, sum, 1);
            sum += __shfl_xor_sync(kFullWarpMask, sum, 2);
            sum += __shfl_xor_sync(kFullWarpMask, sum, 4);
            l_run = l_run * alpha + sum;
            m_run = m_new;
            // P = hi + lo carries the probabilities to ~2^-17 (bf16) / ~2^-22 (fp16) through the MMA.
            float alpha_out = alpha;
            if constexpr (Format == QsaKvFormat::K8V8) {
                // Fold each key's V scale into its probability, relative to the chunk's largest
                // scale u, so the FP16 halves stay in [0, 1]; rescale O from the old unit to u.
                float u = warp_max(svscale[lane]);
                if (u == 0.0f) u = u_run;  // all-zero V rows: every scaled probability is 0
#pragma unroll
                for (int i = 0; i < 4; ++i) p[i] *= svscale[ssub * 4 + i] / u;
                alpha_out = alpha * (u_run / u);
                u_run     = u;
            }
            const unsigned hi[2] = {E::pack(p[0], p[1]), E::pack(p[2], p[3])};
            store_vec(sp + srow * kPStride + ssub * 4, make_uint2(hi[0], hi[1]));
            if constexpr (kSplitHiLo<Format>) {
                const float2 h0 = E::unpack(hi[0]);
                const float2 h1 = E::unpack(hi[1]);
                store_vec(sp_lo + srow * kPStride + ssub * 4,
                          make_uint2(E::pack(p[0] - h0.x, p[1] - h0.y), E::pack(p[2] - h1.x, p[3] - h1.y)));
            }
            if (ssub == 0) salpha[srow] = alpha_out;
            if (thread == 0) *su_cur = u_run;
        }
        __syncthreads();

        // O = alpha * O + P V for this warp's 64 dims.
        {
            const float alpha0 = salpha[g];
            const float alpha1 = !kHalfGroup ? salpha[g + 8] : 0.0f;
#pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                o[nt][0] *= alpha0;
                o[nt][1] *= alpha0;
                if constexpr (!kHalfGroup) {
                    o[nt][2] *= alpha1;
                    o[nt][3] *= alpha1;
                }
            }
#pragma unroll
            for (int kk = 0; kk < kChunkKeys / 16; ++kk) {
                unsigned pa[kQRegs], pl[kQRegs];
                if constexpr (kHalfGroup) {
                    const int offset = (lane & 7) * kPStride + kk * 16 + ((lane >> 3) & 1) * 8;
                    ldmatrix_x2(pa[0], pa[1], smem_addr(sp + offset));
                    if constexpr (kSplitHiLo<Format>) ldmatrix_x2(pl[0], pl[1], smem_addr(sp_lo + offset));
                } else {
                    const int offset = (lane & 15) * kPStride + kk * 16 + (lane >> 4) * 8;
                    ldmatrix_x4(pa[0], pa[1], pa[2], pa[3], smem_addr(sp + offset));
                    if constexpr (kSplitHiLo<Format>) ldmatrix_x4(pl[0], pl[1], pl[2], pl[3], smem_addr(sp_lo + offset));
                }
#pragma unroll
                for (int np = 0; np < 4; ++np) {
                    const int key = kk * 16 + (lane & 7) + (((lane >> 3) & 1) << 3);
                    const int dim = warp * 64 + np * 16 + ((lane >> 4) << 3);
                    unsigned b0, b1, b2, b3;
                    ldmatrix_x4_t(b0, b1, b2, b3, smem_addr(sv + key * kStride + dim));
                    if constexpr (kHalfGroup) {
                        E::mma_half(o[2 * np], pa, b0, b1);
                        E::mma_half(o[2 * np + 1], pa, b2, b3);
                        if constexpr (kSplitHiLo<Format>) {
                            E::mma_half(o[2 * np], pl, b0, b1);
                            E::mma_half(o[2 * np + 1], pl, b2, b3);
                        }
                    } else {
                        E::mma(o[2 * np], pa, b0, b1);
                        E::mma(o[2 * np + 1], pa, b2, b3);
                        if constexpr (kSplitHiLo<Format>) {
                            E::mma(o[2 * np], pl, b0, b1);
                            E::mma(o[2 * np + 1], pl, b2, b3);
                        }
                    }
                }
            }
        }
    }

    if constexpr (Split) {
        if (ssub == 0 && srow < qsa::kGroup) {
            part_ml[(unit * qsa::kGroup + srow) * 2]     = m_run;
            part_ml[(unit * qsa::kGroup + srow) * 2 + 1] = l_run;
        }
        float* dst = part_o + unit * qsa::kGroup * kD;
        if constexpr (Format == QsaKvFormat::K8V8) {
            const float u_final = *su_cur;
#pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                o[nt][0] *= u_final;
                o[nt][1] *= u_final;
                if constexpr (!kHalfGroup) {
                    o[nt][2] *= u_final;
                    o[nt][3] *= u_final;
                }
            }
        }
#pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            const int dim = warp * 64 + nt * 8 + 2 * c;
            if (g < qsa::kGroup) store_vec(dst + g * kD + dim, make_float2(o[nt][0], o[nt][1]));
            if constexpr (!kHalfGroup) {
                if (g + 8 < qsa::kGroup) store_vec(dst + (g + 8) * kD + dim, make_float2(o[nt][2], o[nt][3]));
            }
        }
    } else {
        if (ssub == 0 && srow < qsa::kGroup) sl[srow] = l_run;
        __syncthreads();  // all PV reads of sk/sv done; sl visible
        float* so = reinterpret_cast<float*>(sk);
        float inv0 = 1.0f / sl[g];
        float inv1 = !kHalfGroup ? (1.0f / sl[g + 8]) : 0.0f;
        if constexpr (Format == QsaKvFormat::K8V8) {
            const float u_final = *su_cur;
            inv0 = u_final / sl[g];
            if constexpr (!kHalfGroup) inv1 = u_final / sl[g + 8];
        }
#pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            const int dim = warp * 64 + nt * 8 + 2 * c;
            store_vec(so + g * kOStride + dim, make_float2(o[nt][0] * inv0, o[nt][1] * inv0));
            if constexpr (!kHalfGroup) {
                store_vec(so + (g + 8) * kOStride + dim, make_float2(o[nt][2] * inv1, o[nt][3] * inv1));
            }
        }
        __syncthreads();
        for (int row = warp; row < qsa::kGroup; row += kWarps) {
            float values[8];
#pragma unroll
            for (int r = 0; r < 8; ++r) values[r] = so[row * kOStride + lane + 32 * r];
            store_output_row<Format>(values, token, kv_head * qsa::kGroup + row, qkv, out, lane);
        }
    }
}


// 2-query sorted-union prefill kernel for quantized K8V8/K8V4 when kGroup <= 8 (kHalfGroup):
// packs two consecutive queries (t0, t1) into rows 0..7 and 8..15 of each m16n8k16 MMA so both
// halves of the Tensor Core tile are active and overlapping 4-token KV blocks are loaded and
// dequantized once. Every query attends to its exact top-512 block set plus causal tail.
struct PairSharedLayout {
    static constexpr int kPairRows = 16;
    static constexpr int q      = 0;
    static constexpr int k      = q + kPairRows * kStride * 2;       // 8448 (V aliases K)
    static constexpr int s      = k + kChunkKeys * kStride * 2;      // +16896
    static constexpr int p      = s + kPairRows * kSStride * 4;      // +2304
    static constexpr int pos    = p + kPairRows * kPStride * 2;      // +1280
    static constexpr int mask   = pos + kChunkKeys * 4;              // +128
    static constexpr int alpha  = mask + kChunkKeys * 4;             // +128
    static constexpr int l      = alpha + kPairRows * 4;             // +64
    static constexpr int kscale = l + kPairRows * 4;                 // +64
    static constexpr int vscale = kscale + kChunkKeys * 4;           // +128
    static constexpr int u_cur  = vscale + kChunkKeys * 4;           // +128
    static constexpr int state  = u_cur + 4;                         // [i0, i1, count, b0_base, b1_base]
    static constexpr int kSelCache = 128;                            // 128-block cache (4 refills per 512 blocks)
    static constexpr int sel0   = ((state + 24) + 15) & ~15;
    static constexpr int sel1   = sel0 + kSelCache * 4;
    static constexpr int qscale = sel1 + kSelCache * 4;              // per-row Holder L1 scale for QK f16acc
    // Every format (K8V8, K8V4, K4V4): ~30736 B, 3 CTAs/SM.
    static constexpr int bytes = ((qscale + kPairRows * 4) + 15) & ~15;
};
static_assert(PairSharedLayout::kPairRows * kOStride * 4 <= kChunkKeys * kStride * 2,
              "pair output staging reuses sK");

template <QsaKvFormat Format>
__global__ __launch_bounds__(kThreads, 3) void qsa_attention_pair_kernel(
    KvPlanes cache, const __nv_bfloat16* __restrict__ q, const __nv_bfloat16* __restrict__ qkv,
    const std::int32_t* __restrict__ positions, const std::int32_t* __restrict__ selected,
    const std::int32_t* __restrict__ counts, std::int32_t tokens, __nv_bfloat16* __restrict__ out) {
    static_assert(kHalfGroup && Format != QsaKvFormat::BF16);
    using E = Elem<Format>;
    using T = typename E::type;
    extern __shared__ __align__(16) std::uint8_t smem[];
    T* sq          = reinterpret_cast<T*>(smem + PairSharedLayout::q);
    T* sk          = reinterpret_cast<T*>(smem + PairSharedLayout::k);
    T* sv          = reinterpret_cast<T*>(smem + PairSharedLayout::k);  // unpacked after Q K^T
    constexpr int kExtra = 0;
    float* ss      = reinterpret_cast<float*>(smem + PairSharedLayout::s + kExtra);
    T* sp          = reinterpret_cast<T*>(smem + PairSharedLayout::p + kExtra);
    int* spos      = reinterpret_cast<int*>(smem + PairSharedLayout::pos + kExtra);
    int* smask     = reinterpret_cast<int*>(smem + PairSharedLayout::mask + kExtra);
    float* salpha  = reinterpret_cast<float*>(smem + PairSharedLayout::alpha + kExtra);
    float* sl      = reinterpret_cast<float*>(smem + PairSharedLayout::l + kExtra);
    float* skscale = reinterpret_cast<float*>(smem + PairSharedLayout::kscale + kExtra);
    float* svscale = reinterpret_cast<float*>(smem + PairSharedLayout::vscale + kExtra);
    float* su_cur  = reinterpret_cast<float*>(smem + PairSharedLayout::u_cur + kExtra);
    int* sstate    = reinterpret_cast<int*>(smem + PairSharedLayout::state + kExtra);
    int* ssel0     = reinterpret_cast<int*>(smem + PairSharedLayout::sel0 + kExtra);
    int* ssel1     = reinterpret_cast<int*>(smem + PairSharedLayout::sel1 + kExtra);
    float* sqscale = reinterpret_cast<float*>(smem + PairSharedLayout::qscale + kExtra);

    const int thread  = static_cast<int>(threadIdx.x);
    const int warp    = thread >> 5;
    const int lane    = thread & 31;
    const int kv_head = static_cast<int>(blockIdx.y);
    const int t0      = static_cast<int>(blockIdx.x) * 2;
    const int t1      = t0 + 1;
    const bool has_t1 = t1 < tokens;
    const int g       = lane >> 2;
    const int c       = lane & 3;

    const std::int32_t p0    = positions[t0];
    const std::int32_t p1    = has_t1 ? positions[t1] : -1;
    const KeyList list0      = make_key_list(p0, counts[t0]);
    const KeyList list1      = has_t1 ? make_key_list(p1, counts[t1]) : KeyList{0, 0, 0, true};
    const std::int32_t* sel0 = selected + static_cast<std::int64_t>(t0) * qsa::kTopBlocks;
    const std::int32_t* sel1 = has_t1 ? (selected + static_cast<std::int64_t>(t1) * qsa::kTopBlocks) : nullptr;
    const bool both_dense    = list0.dense && list1.dense;

    for (int row = warp; row < 16; row += kWarps) {
        const bool is_t1 = row >= 8;
        const int hrow   = row & 7;
        float values[8];
        if ((!is_t1 || has_t1) && hrow < qsa::kGroup) {
            const int tok = is_t1 ? t1 : t0;
            const __nv_bfloat16* src =
                q + (static_cast<std::int64_t>(tok) * qsa::kHeads + kv_head * qsa::kGroup + hrow) * kD;
#pragma unroll
            for (int r = 0; r < 8; ++r) values[r] = __bfloat162float(src[lane + 32 * r]);
            normalized_hadamard_d256_inplace(values, lane);
        } else {
#pragma unroll
            for (int r = 0; r < 8; ++r) values[r] = 0.0f;
        }
        float q_sc = 1.0f;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
        constexpr bool kUseFp8Qk = (Format == QsaKvFormat::K8V8);
#else
        constexpr bool kUseFp8Qk = false;
#endif
        if constexpr (kUseFp8Qk) {
            float amax = 0.0f;
#pragma unroll
            for (int r = 0; r < 8; ++r) amax = fmaxf(amax, fabsf(values[r]));
            amax = warp_max(amax);
            q_sc = amax > 0.0f ? (amax / 448.0f) : 1.0f;
            const float inv_qsc = amax > 0.0f ? (448.0f / amax) : 0.0f;
            if (lane == 0) sqscale[row] = q_sc;
            auto* sq_fp8 = reinterpret_cast<std::uint8_t*>(sq);
#pragma unroll
            for (int r = 0; r < 8; ++r) {
                const int d = lane + 32 * r;
                sq_fp8[swz256_b(row, d >> 4) + (d & 15)] =
                    __nv_cvt_float_to_fp8(values[r] * inv_qsc, __NV_SATFINITE, __NV_E4M3);
            }
        } else {
            if constexpr (Format == QsaKvFormat::K8V8 || Format == QsaKvFormat::K8V4) {
                float l1 = 0.0f;
#pragma unroll
                for (int r = 0; r < 8; ++r) l1 += fabsf(values[r]);
                l1 = warp_sum(l1);
                // Keys are raw E4M3 codes (|k| <= 448). Accumulating 128-dim halves in FP16 stays
                // strictly bounded by |sum| <= 448 * l1 / q_sc <= 58000 << 65504.
                q_sc = fmaxf(1.0f, l1 * (448.0f / 58000.0f));
            }
            const float inv_qsc = 1.0f / q_sc;
            if (lane == 0) sqscale[row] = q_sc;
#pragma unroll
            for (int r = 0; r < 8; ++r) {
                sq[row * kStride + lane + 32 * r] = E::from_float(values[r] * inv_qsc);
            }
        }
    }
    if (thread == 0) {
        sstate[0] = 0;
        sstate[1] = 0;
        sstate[2] = 0;
        sstate[3] = -PairSharedLayout::kSelCache;
        sstate[4] = -PairSharedLayout::kSelCache;
    }
    __syncthreads();

    float o[8][4] = {};
    const int srow = thread >> 3;  // 0..15: all 4 warps active
    const int ssub = thread & 7;
    float m_run    = -INFINITY;
    float l_run    = 0.0f;
    float u_run    = 1.0f;
    const int dense_total = both_dense ? (max(p0, p1) + 1) : 0;

    const bool both_sparse = !list0.dense && has_t1 && !list1.dense;
    const int nb0_sel      = list0.selected_keys >> 2;
    const int nb1_sel      = has_t1 ? (list1.selected_keys >> 2) : 0;
    int cur_i0_reg         = 0;
    int cur_i1_reg         = 0;
    int base0_reg          = -PairSharedLayout::kSelCache;
    int base1_reg          = -PairSharedLayout::kSelCache;

    for (int dense_base = 0;; dense_base += kChunkKeys) {
        if (both_dense) {
            if (dense_base >= dense_total) break;
            if (thread < kChunkKeys) {
                const int pos = dense_base + thread;
                if (pos < dense_total) {
                    spos[thread]  = pos;
                    smask[thread] = (pos <= p0 ? 1 : 0) | ((has_t1 && pos <= p1) ? 2 : 0);
                } else {
                    spos[thread]  = -1;
                    smask[thread] = 0;
                }
            }
            __syncthreads();
        } else {
            {
                const int cur_b0 = cur_i0_reg >> 2;
                const int cur_b1 = cur_i1_reg >> 2;
                constexpr int kRefillThresh = PairSharedLayout::kSelCache - 8;
                const bool need0 = !list0.dense && cur_i0_reg < list0.selected_keys && (cur_b0 - base0_reg > kRefillThresh);
                const bool need1 = has_t1 && !list1.dense && cur_i1_reg < list1.selected_keys && (cur_b1 - base1_reg > kRefillThresh);
                if (need0) {
                    const int bi = cur_b0 + thread;
                    ssel0[thread] = (bi < nb0_sel) ? sel0[bi] : INT_MAX;
                }
                if (need1) {
                    const int bi = cur_b1 + thread;
                    ssel1[thread] = (bi < nb1_sel) ? sel1[bi] : INT_MAX;
                }
                if (need0 || need1) {
                    __syncthreads();
                    if (need0) base0_reg = cur_b0;
                    if (need1) base1_reg = cur_b1;
                }
            }
            const int b0 = cur_i0_reg >> 2;
            const int b1 = cur_i1_reg >> 2;
            if (both_sparse && ((cur_i0_reg | cur_i1_reg) & 3) == 0 && b0 + 8 <= nb0_sel &&
                b1 + 8 <= nb1_sel) {
                // Parallel 16-lane sorted-union merge of the next 8 blocks from each query.
                // Both inputs hold 8 strictly increasing finite block IDs, so their union always
                // fills exact kChunkKeys = 32 keys. Rank in A u B follows inclusion-exclusion:
                // rank(A[i]) = i + |B < A[i]| - |A n B < A[i]|.
                if (thread < 16) {
                    const int is_b   = thread >> 3;
                    const int idx    = thread & 7;
                    const int* mine  = is_b ? (ssel1 + (b1 - base1_reg)) : (ssel0 + (b0 - base0_reg));
                    const int* other = is_b ? (ssel0 + (b0 - base0_reg)) : (ssel1 + (b1 - base1_reg));
                    const int val    = mine[idx];
                    int lo           = 0;
                    if (other[lo + 4] < val) lo += 4;
                    if (other[lo + 2] < val) lo += 2;
                    if (other[lo + 1] < val) lo += 1;
                    if (other[lo] < val) lo += 1;
                    const bool has_eq         = (lo < 8) && (other[lo] == val);
                    const unsigned eq_ballot  = __ballot_sync(0xffffu, has_eq);
                    const unsigned my_eq_mask = is_b ? (eq_ballot >> 8) : (eq_ballot & 0xffu);
                    const int dups_before     = __popc(my_eq_mask & ((1u << idx) - 1u));
                    const int rank            = idx + lo - dups_before;
                    const unsigned cons       = __ballot_sync(0xffffu, rank < 8);
                    if (rank < 8 && (!is_b || !has_eq)) {
                        const int mk = is_b ? 2 : (has_eq ? 3 : 1);
                        const int p  = val * qsa::kBlock;
                        const int n  = rank * 4;
                        store_vec(spos + n, make_int4(p, p + 1, p + 2, p + 3));
                        store_vec(smask + n, make_int4(mk, mk, mk, mk));
                    }
                    if (thread == 0) {
                        sstate[0] = (b0 + __popc(cons & 0xffu)) << 2;
                        sstate[1] = (b1 + __popc(cons >> 8)) << 2;
                        sstate[2] = kChunkKeys;
                    }
                }
            } else if (thread == 0) {
                int i0 = cur_i0_reg;
                int i1 = cur_i1_reg;
                const int base0 = base0_reg;
                const int base1 = base1_reg;
                int n = 0;
                // Tail path for aligned sparse blocks near list end.
                if (both_sparse && ((i0 | i1) & 3) == 0) {
                    int sb0 = i0 >> 2;
                    int sb1 = i1 >> 2;
                    while (n < kChunkKeys && sb0 < nb0_sel && sb1 < nb1_sel) {
                        const int v0 = ssel0[sb0 - base0];
                        const int v1 = ssel1[sb1 - base1];
                        int bm, mk;
                        if (v0 < v1) { bm = v0; mk = 1; ++sb0; }
                        else if (v1 < v0) { bm = v1; mk = 2; ++sb1; }
                        else { bm = v0; mk = 3; ++sb0; ++sb1; }
                        const int p = bm * qsa::kBlock;
                        store_vec(spos + n, make_int4(p, p + 1, p + 2, p + 3));
                        store_vec(smask + n, make_int4(mk, mk, mk, mk));
                        n += 4;
                    }
                    i0 = sb0 << 2;
                    i1 = sb1 << 2;
                }
                if (n < kChunkKeys) {
                    auto pos0 = [&](int i) {
                        if (!list0.dense && i < list0.selected_keys) {
                            const int bi = i >> 2;
                            const int blk = (bi - base0 < PairSharedLayout::kSelCache) ? ssel0[bi - base0] : sel0[bi];
                            return blk * qsa::kBlock + (i & 3);
                        }
                        return list0.position(sel0, i);
                    };
                    auto pos1 = [&](int i) {
                        if (!list1.dense && i < list1.selected_keys) {
                            const int bi = i >> 2;
                            const int blk = (bi - base1 < PairSharedLayout::kSelCache) ? ssel1[bi - base1] : sel1[bi];
                            return blk * qsa::kBlock + (i & 3);
                        }
                        return list1.position(sel1, i);
                    };
                    while (n + qsa::kBlock <= kChunkKeys &&
                           ((!list0.dense && i0 < list0.selected_keys) ||
                            (has_t1 && !list1.dense && i1 < list1.selected_keys))) {
                        const int k0 = i0 < list0.keys ? pos0(i0) : INT_MAX;
                        const int k1 = (has_t1 && i1 < list1.keys) ? pos1(i1) : INT_MAX;
                        const bool blk0 = !list0.dense && i0 < list0.selected_keys && ((i0 & 3) == 0);
                        const bool blk1 = has_t1 && !list1.dense && i1 < list1.selected_keys && ((i1 & 3) == 0);
                        if (k0 < k1 && blk0 && (k0 + 3 < k1)) {
                            store_vec(spos + n, make_int4(k0, k0 + 1, k0 + 2, k0 + 3));
                            store_vec(smask + n, make_int4(1, 1, 1, 1));
                            i0 += 4; n += 4;
                        } else if (k1 < k0 && blk1 && (k1 + 3 < k0)) {
                            store_vec(spos + n, make_int4(k1, k1 + 1, k1 + 2, k1 + 3));
                            store_vec(smask + n, make_int4(2, 2, 2, 2));
                            i1 += 4; n += 4;
                        } else if (k0 == k1 && blk0 && blk1) {
                            store_vec(spos + n, make_int4(k0, k0 + 1, k0 + 2, k0 + 3));
                            store_vec(smask + n, make_int4(3, 3, 3, 3));
                            i0 += 4; i1 += 4; n += 4;
                        } else {
                            const int km = k0 < k1 ? k0 : k1;
                            int mk = 0;
                            if (k0 == km) { mk |= 1; ++i0; }
                            if (k1 == km) { mk |= 2; ++i1; }
                            spos[n] = km; smask[n] = mk; ++n;
                        }
                    }
                    while (n < kChunkKeys) {
                        const int k0 = i0 < list0.keys ? pos0(i0) : INT_MAX;
                        const int k1 = (has_t1 && i1 < list1.keys) ? pos1(i1) : INT_MAX;
                        if (k0 == INT_MAX && k1 == INT_MAX) break;
                        const int km = k0 < k1 ? k0 : k1;
                        int mk = 0;
                        if (k0 == km) { mk |= 1; ++i0; }
                        if (k1 == km) { mk |= 2; ++i1; }
                        spos[n] = km; smask[n] = mk; ++n;
                    }
                    for (int j = n; j < kChunkKeys; ++j) { spos[j] = -1; smask[j] = 0; }
                }
                sstate[0] = i0;
                sstate[1] = i1;
                sstate[2] = n;
            }
            __syncthreads();
            if (sstate[2] == 0) break;
            cur_i0_reg = sstate[0];
            cur_i1_reg = sstate[1];
        }
        int4 v_codes[kChunkKeys * (kD / 16) / kThreads];
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
        constexpr bool kUseFp8QkLoop = (Format == QsaKvFormat::K8V8);
#else
        constexpr bool kUseFp8QkLoop = false;
#endif
        if constexpr (kUseFp8QkLoop) {
            load_k8v8_k_fp8_and_prefetch_v(cache, kv_head, spos,
                                           reinterpret_cast<std::uint8_t*>(sk), skscale, svscale,
                                           v_codes, thread);
        } else if constexpr (Format == QsaKvFormat::K8V8) {
            load_k8v8_k_and_prefetch_v(cache, kv_head, spos, sk, skscale, svscale, v_codes, thread);
        } else {
            load_k_and_prefetch_nvfp4_v<Format>(cache, kv_head, spos, sk, skscale, v_codes, thread);
            __syncthreads();
        }

        // S = Q K^T (full 16x8x16 FP16 or 16x8x32 FP8 MMA: rows 0..7 = t0, rows 8..15 = t1).
        {
            float acc[4] = {};
            if constexpr (kUseFp8QkLoop) {
                const auto* sq_fp8 = reinterpret_cast<const std::uint8_t*>(sq);
                const auto* sk_fp8 = reinterpret_cast<const std::uint8_t*>(sk);
                const int a_mat    = lane >> 3;
                const int a_row    = (lane & 7) + ((a_mat & 1) << 3);
                const int a_half   = a_mat >> 1;
                const int b_row    = warp * 8 + (lane & 7);
                const int b_q      = lane >> 3;
#pragma unroll
                for (int ks = 0; ks < kD / 32; ks += 2) {
                    unsigned b0, b1, b2, b3;
                    ldmatrix_x4(b0, b1, b2, b3, smem_addr(sk_fp8 + swz256_b(b_row, ks * 2 + b_q)));
                    unsigned qa0[4], qa1[4];
                    ldmatrix_x4(qa0[0], qa0[1], qa0[2], qa0[3],
                                smem_addr(sq_fp8 + swz256_b(a_row, ks * 2 + a_half)));
                    ldmatrix_x4(qa1[0], qa1[1], qa1[2], qa1[3],
                                smem_addr(sq_fp8 + swz256_b(a_row, (ks + 1) * 2 + a_half)));
                    mma_fp8_e4m3(acc[0], acc[1], acc[2], acc[3], qa0[0], qa0[1], qa0[2], qa0[3], b0,
                                 b1);
                    mma_fp8_e4m3(acc[0], acc[1], acc[2], acc[3], qa1[0], qa1[1], qa1[2], qa1[3], b2,
                                 b3);
                }
            } else if constexpr (Format == QsaKvFormat::K8V8 || Format == QsaKvFormat::K8V4) {
#pragma unroll
                for (int half = 0; half < 2; ++half) {
                    unsigned d0 = 0u, d1 = 0u;
#pragma unroll
                    for (int ksub = 0; ksub < kD / 32; ksub += 2) {
                        const int ks  = half * (kD / 32) + ksub;
                        const int key = warp * 8 + (lane & 7);
                        const int col = ks * 16 + (lane >> 3) * 8;
                        unsigned b0, b1, b2, b3;
                        ldmatrix_x4(b0, b1, b2, b3, smem_addr(sk + key * kStride + col));
                        unsigned qa0[4], qa1[4];
                        const int qrow = lane & 15;
                        const int qsub = (lane >> 4) * 8;
                        ldmatrix_x4(qa0[0], qa0[1], qa0[2], qa0[3],
                                    smem_addr(sq + qrow * kStride + ks * 16 + qsub));
                        ldmatrix_x4(qa1[0], qa1[1], qa1[2], qa1[3],
                                    smem_addr(sq + qrow * kStride + (ks + 1) * 16 + qsub));
                        if (ksub == 0) {
                            mma_f16_f16acc(d0, d1, qa0[0], qa0[1], qa0[2], qa0[3], b0, b1);
                        } else {
                            mma_f16_f16acc(d0, d1, qa0[0], qa0[1], qa0[2], qa0[3], b0, b1, d0, d1);
                        }
                        mma_f16_f16acc(d0, d1, qa1[0], qa1[1], qa1[2], qa1[3], b2, b3, d0, d1);
                    }
                    const float2 f0 = E::unpack(d0);
                    const float2 f1 = E::unpack(d1);
                    acc[0] += f0.x;
                    acc[1] += f0.y;
                    acc[2] += f1.x;
                    acc[3] += f1.y;
                }
            } else {
#pragma unroll
                for (int ks = 0; ks < kD / 16; ks += 2) {
                    const int key = warp * 8 + (lane & 7);
                    const int col = ks * 16 + (lane >> 3) * 8;
                    unsigned b0, b1, b2, b3;
                    ldmatrix_x4(b0, b1, b2, b3, smem_addr(sk + key * kStride + col));
                    unsigned qa0[4], qa1[4];
                    const int qrow = lane & 15;
                    const int qsub = (lane >> 4) * 8;
                    ldmatrix_x4(qa0[0], qa0[1], qa0[2], qa0[3],
                                smem_addr(sq + qrow * kStride + ks * 16 + qsub));
                    ldmatrix_x4(qa1[0], qa1[1], qa1[2], qa1[3],
                                smem_addr(sq + qrow * kStride + (ks + 1) * 16 + qsub));
                    E::mma(acc, qa0, b0, b1);
                    E::mma(acc, qa1, b2, b3);
                }
            }
            const int key   = warp * 8 + 2 * c;
            const float sc0 = kScaleLog2 * skscale[key];
            const float sc1 = kScaleLog2 * skscale[key + 1];
            const float qs0 = sqscale[g];
            const float qs1 = sqscale[g + 8];
            const int m0    = smask[key];
            const int m1    = smask[key + 1];
            store_vec(ss + g * kSStride + key,
                      make_float2((m0 & 1) ? acc[0] * (sc0 * qs0) : -INFINITY,
                                  (m1 & 1) ? acc[1] * (sc1 * qs0) : -INFINITY));
            store_vec(ss + (g + 8) * kSStride + key,
                      make_float2((m0 & 2) ? acc[2] * (sc0 * qs1) : -INFINITY,
                                  (m1 & 2) ? acc[3] * (sc1 * qs1) : -INFINITY));
        }
        __syncthreads();

        // Unpack prefetched V into sv (aliases sk, now dead) — shares the softmax __syncthreads() below.
        if constexpr (Format == QsaKvFormat::K8V8) {
            unpack_k8v8_codes(v_codes, sv, thread);
        } else {
            unpack_nvfp4_v(v_codes, sv, thread);
        }

        // Online softmax across all 16 rows (8 threads per row, all 4 warps active).
        {
            const float4 a    = load_vec<float4>(ss + srow * kSStride + ssub * 4);
            const float s4[4] = {a.x, a.y, a.z, a.w};
            float m_local     = fmaxf(fmaxf(s4[0], s4[1]), fmaxf(s4[2], s4[3]));
            m_local           = fmaxf(m_local, __shfl_xor_sync(kFullWarpMask, m_local, 1));
            m_local           = fmaxf(m_local, __shfl_xor_sync(kFullWarpMask, m_local, 2));
            m_local           = fmaxf(m_local, __shfl_xor_sync(kFullWarpMask, m_local, 4));
            const float m_new = fmaxf(m_run, m_local);
            const float alpha = (m_new == -INFINITY) ? 1.0f : exp2_approx(m_run - m_new);
            float p[4];
            float sum = 0.0f;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                p[i] = (s4[i] == -INFINITY) ? 0.0f : exp2_approx(s4[i] - m_new);
                sum += p[i];
            }
            sum += __shfl_xor_sync(kFullWarpMask, sum, 1);
            sum += __shfl_xor_sync(kFullWarpMask, sum, 2);
            sum += __shfl_xor_sync(kFullWarpMask, sum, 4);
            l_run = l_run * alpha + sum;
            m_run = m_new;
            float alpha_out = alpha;
            if constexpr (Format == QsaKvFormat::K8V8) {
                float u = warp_max(svscale[lane]);
                if (u == 0.0f) u = u_run;
                const float inv_u = 1.0f / u;
#pragma unroll
                for (int i = 0; i < 4; ++i) p[i] *= svscale[ssub * 4 + i] * inv_u;
                alpha_out = alpha * (u_run * inv_u);
                u_run     = u;
            }
            store_vec(sp + srow * kPStride + ssub * 4,
                      make_uint2(E::pack(p[0], p[1]), E::pack(p[2], p[3])));
            if (ssub == 0) salpha[srow] = alpha_out;
            if (thread == 0) *su_cur = u_run;
        }
        __syncthreads();

        // O = alpha * O + P V. For K8V8, chunk sum is strictly bounded by |sum| <= 32 * 448 = 14336
        // << 65504, so FP16-accumulating MMA over the 2 k-steps cannot overflow before FP32 fold.
        {
            const float alpha0 = salpha[g];
            const float alpha1 = salpha[g + 8];
#pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                o[nt][0] *= alpha0;
                o[nt][1] *= alpha0;
                o[nt][2] *= alpha1;
                o[nt][3] *= alpha1;
            }
            unsigned pa[2][4];
#pragma unroll
            for (int kk = 0; kk < 2; ++kk) {
                const int offset = (lane & 15) * kPStride + kk * 16 + (lane >> 4) * 8;
                ldmatrix_x4(pa[kk][0], pa[kk][1], pa[kk][2], pa[kk][3], smem_addr(sp + offset));
            }
#pragma unroll
            for (int np = 0; np < 4; ++np) {
                const int dim = warp * 64 + np * 16 + ((lane >> 4) << 3);
                const int k0  = (lane & 7) + (((lane >> 3) & 1) << 3);
                unsigned b0, b1, b2, b3, b4, b5, b6, b7;
                ldmatrix_x4_t(b0, b1, b2, b3, smem_addr(sv + k0 * kStride + dim));
                ldmatrix_x4_t(b4, b5, b6, b7, smem_addr(sv + (k0 + 16) * kStride + dim));
                if constexpr (Format == QsaKvFormat::K8V8) {
                    unsigned d0, d1, d2, d3;
                    mma_f16_f16acc(d0, d1, pa[0][0], pa[0][1], pa[0][2], pa[0][3], b0, b1);
                    mma_f16_f16acc(d2, d3, pa[0][0], pa[0][1], pa[0][2], pa[0][3], b2, b3);
                    mma_f16_f16acc(d0, d1, pa[1][0], pa[1][1], pa[1][2], pa[1][3], b4, b5, d0, d1);
                    mma_f16_f16acc(d2, d3, pa[1][0], pa[1][1], pa[1][2], pa[1][3], b6, b7, d2, d3);
                    const float2 f0 = E::unpack(d0), f1 = E::unpack(d1);
                    const float2 f2 = E::unpack(d2), f3 = E::unpack(d3);
                    o[2 * np][0]     += f0.x; o[2 * np][1]     += f0.y;
                    o[2 * np][2]     += f1.x; o[2 * np][3]     += f1.y;
                    o[2 * np + 1][0] += f2.x; o[2 * np + 1][1] += f2.y;
                    o[2 * np + 1][2] += f3.x; o[2 * np + 1][3] += f3.y;
                } else {
                    E::mma(o[2 * np], pa[0], b0, b1);
                    E::mma(o[2 * np + 1], pa[0], b2, b3);
                    E::mma(o[2 * np], pa[1], b4, b5);
                    E::mma(o[2 * np + 1], pa[1], b6, b7);
                }
            }
        }
    }

    if (ssub == 0) sl[srow] = l_run;
    __syncthreads();
    float* so  = reinterpret_cast<float*>(sk);
    float inv0 = 1.0f / sl[g];
    float inv1 = has_t1 ? (1.0f / sl[g + 8]) : 0.0f;
    if constexpr (Format == QsaKvFormat::K8V8) {
        const float u_final = *su_cur;
        inv0                = u_final / sl[g];
        if (has_t1) inv1    = u_final / sl[g + 8];
    }
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
        const int dim = warp * 64 + nt * 8 + 2 * c;
        store_vec(so + g * kOStride + dim, make_float2(o[nt][0] * inv0, o[nt][1] * inv0));
        if (has_t1) {
            store_vec(so + (g + 8) * kOStride + dim, make_float2(o[nt][2] * inv1, o[nt][3] * inv1));
        }
    }
    __syncthreads();
    const int out_rows = has_t1 ? 16 : qsa::kGroup;
    for (int row = warp; row < out_rows; row += kWarps) {
        const int hrow = row & 7;
        if (hrow >= qsa::kGroup) continue;
        float values[8];
#pragma unroll
        for (int r = 0; r < 8; ++r) values[r] = so[row * kOStride + lane + 32 * r];
        store_output_row<Format>(values, (row >= 8) ? t1 : t0, kv_head * qsa::kGroup + hrow, qkv, out, lane);
    }
}

// 4-query (32-row, 8-warp = 256-thread) dense-only K8V8 prefill kernel:
// 2 m16 warp-groups x 4 k/d warps share each 32-key K/V load and FP8->FP16 unpack,
// halving KV cache reads and E4M3 dequant work while running 2 CTAs/SM (16 warps/SM).
// Tracks per-pair vscale max (su_chunk[2], su_cur[2]) so outputs are bit-identical to pair.
// Processes CTAs in reverse blockIdx.x (longest causal queries first) to eliminate tail waves.
constexpr int kQuadWarps   = 8;
constexpr int kQuadThreads = kQuadWarps * 32;

// Dense-chunk K8V8 loader: dense_base is a multiple of 32 inside a 64-token page, so all 32 keys
// are contiguous in one page. Issues global K/V/scale loads before `sync_before_write` (hiding
// LDG latency behind the prior iteration's PV), then synchronizes and unpacks K into sk_smem.
__device__ __forceinline__ void load_k8v8_dense_k_and_prefetch_v_256(
    const KvPlanes& cache, int kv_head, int dense_base, int dense_total, int lim0, int lim1,
    bool sync_before_write, __half* sk_smem, float* kscale_smem, float* vscale_smem,
    float* su_chunk, int4 (&v_codes)[kChunkKeys * (kD / 16) / kQuadThreads], int thread) {
    constexpr int kParts = kD / 16;                             // 16 codes per part
    constexpr int kLoads = kChunkKeys * kParts / kQuadThreads;  // 2 per thread
    const int page       = dense_base >> kPagedKVPageShift;
    const int off0       = dense_base & kPagedKVPageMask;
    const auto* k_base   = static_cast<const std::uint8_t*>(cache.k) +
                         kv_cache_fp8_code_index<Geometry>(page, kv_head, 0, off0);
    const auto* v_base = static_cast<const std::uint8_t*>(cache.v) +
                         kv_cache_fp8_code_index<Geometry>(page, kv_head, 0, off0);
    const std::int64_t s_base = kv_cache_fp8_scale_index<Geometry>(page, kv_head, off0);
    const auto* ks_base       = static_cast<const __half*>(cache.k_scale) + s_base;
    const auto* vs_base       = static_cast<const __half*>(cache.v_scale) + s_base;

    float ks = 0.0f, vs = 0.0f;
    if (thread < kChunkKeys) {
        const int p = dense_base + thread;
        if (p < dense_total) {
            ks = __half2float(ks_base[thread]);
            vs = __half2float(vs_base[thread]);
        }
    }
    int4 k_codes[kLoads];
#pragma unroll
    for (int j = 0; j < kLoads; ++j) {
        const int idx  = thread + j * kQuadThreads;
        const int key  = idx / kParts;
        const int part = idx % kParts;
        if (dense_base + key < dense_total) {
            const int coff = key * kD + part * 16;
            k_codes[j]     = load_vec<int4>(k_base + coff);
            v_codes[j]     = load_vec<int4>(v_base + coff);
        } else {
            k_codes[j] = make_int4(0, 0, 0, 0);
            v_codes[j] = make_int4(0, 0, 0, 0);
        }
    }
    if (sync_before_write) __syncthreads();
    if (thread < kChunkKeys) {
        const int p    = dense_base + thread;
        const float u0 = warp_max((p < dense_total && p <= lim0) ? vs : 0.0f);
        const float u1 = warp_max((p < dense_total && p <= lim1) ? vs : 0.0f);
        kscale_smem[thread] = ks;
        vscale_smem[thread] = vs;
        if (thread == 0) {
            su_chunk[0] = u0;
            su_chunk[1] = u1;
        }
    }
#pragma unroll
    for (int j = 0; j < kLoads; ++j) {
        const int idx  = thread + j * kQuadThreads;
        const int key  = idx / kParts;
        const int part = idx % kParts;
        const auto* c2 = reinterpret_cast<const std::uint16_t*>(&k_codes[j]);
        unsigned h[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const __half2 value = kv_cache_fp8_code2_to_half2(c2[i]);
            h[i]                = load_vec<unsigned>(&value);
        }
        __half* dst = sk_smem + key * kStride + part * 16;
        store_vec(dst, make_uint4(h[0], h[1], h[2], h[3]));
        store_vec(dst + 8, make_uint4(h[4], h[5], h[6], h[7]));
    }
    __syncthreads();
}

__device__ __forceinline__ void unpack_k8v8_codes_256(
    const int4 (&codes)[kChunkKeys * (kD / 16) / kQuadThreads], __half* dst_smem, int thread) {
    constexpr int kParts = kD / 16;
    constexpr int kLoads = kChunkKeys * kParts / kQuadThreads;
#pragma unroll
    for (int j = 0; j < kLoads; ++j) {
        const int idx  = thread + j * kQuadThreads;
        const int key  = idx / kParts;
        const int part = idx % kParts;
        const auto* c2 = reinterpret_cast<const std::uint16_t*>(&codes[j]);
        unsigned h[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const __half2 value = kv_cache_fp8_code2_to_half2(c2[i]);
            h[i]                = load_vec<unsigned>(&value);
        }
        __half* dst = dst_smem + key * kStride + part * 16;
        store_vec(dst, make_uint4(h[0], h[1], h[2], h[3]));
        store_vec(dst + 8, make_uint4(h[4], h[5], h[6], h[7]));
    }
}

struct QuadDenseSharedLayout {
    static constexpr int kQuadRows = 32;
    static constexpr int q         = 0;
    static constexpr int k         = q + kQuadRows * kStride * 2;          // 16896
    static constexpr int s         = k + kChunkKeys * kStride * 2;         // 33792
    static constexpr int p         = s + kQuadRows * kSStride * 4;         // +4608 = 38400
    static constexpr int alpha     = p + kQuadRows * kPStride * 2;         // +2560 = 40960
    static constexpr int l         = alpha + kQuadRows * 4;                // +128
    static constexpr int kscale    = l + kQuadRows * 4;                    // +128
    static constexpr int vscale    = kscale + kChunkKeys * 4;              // +128
    static constexpr int qscale    = vscale + kChunkKeys * 4;              // +128
    static constexpr int u_cur     = qscale + kQuadRows * 4;               // +128 (2 floats)
    static constexpr int u_chunk   = u_cur + 8;                            // +8 (2 floats)
    static constexpr int bytes     = ((u_chunk + 8) + 15) & ~15;           // 41616 B (2 CTAs/SM)
};
static_assert(QuadDenseSharedLayout::kQuadRows * kOStride * 4 <= QuadDenseSharedLayout::s,
              "quad output staging reuses sQ + sK");

__global__ __launch_bounds__(kQuadThreads, 2) void qsa_attention_quad_dense_k8v8_kernel(
    KvPlanes cache, const __nv_bfloat16* __restrict__ q, const __nv_bfloat16* __restrict__ qkv,
    const std::int32_t* __restrict__ positions, std::int32_t tokens,
    __nv_bfloat16* __restrict__ out) {
    static_assert(kHalfGroup);
    using E = Elem<QsaKvFormat::K8V8>;
    using T = typename E::type;
    extern __shared__ __align__(16) std::uint8_t smem[];
    T* sq           = reinterpret_cast<T*>(smem + QuadDenseSharedLayout::q);
    T* sk           = reinterpret_cast<T*>(smem + QuadDenseSharedLayout::k);
    T* sv           = sk;
    float* ss       = reinterpret_cast<float*>(smem + QuadDenseSharedLayout::s);
    T* sp           = reinterpret_cast<T*>(smem + QuadDenseSharedLayout::p);
    float* salpha   = reinterpret_cast<float*>(smem + QuadDenseSharedLayout::alpha);
    float* sl       = reinterpret_cast<float*>(smem + QuadDenseSharedLayout::l);
    float* skscale  = reinterpret_cast<float*>(smem + QuadDenseSharedLayout::kscale);
    float* svscale  = reinterpret_cast<float*>(smem + QuadDenseSharedLayout::vscale);
    float* sqscale  = reinterpret_cast<float*>(smem + QuadDenseSharedLayout::qscale);
    float* su_cur   = reinterpret_cast<float*>(smem + QuadDenseSharedLayout::u_cur);
    float* su_chunk = reinterpret_cast<float*>(smem + QuadDenseSharedLayout::u_chunk);

    const int thread   = static_cast<int>(threadIdx.x);
    const int warp     = thread >> 5;
    const int lane     = thread & 31;
    const int m_grp    = warp >> 2;  // 0: (t0,t1), 1: (t2,t3)
    const int kwarp    = warp & 3;
    const int row_base = m_grp * 16;
    const int kv_head  = static_cast<int>(blockIdx.y);
    const int cta_x    = static_cast<int>(gridDim.x - 1 - blockIdx.x);
    const int t0       = cta_x * 4;
    const int t1       = t0 + 1;
    const int t2       = t0 + 2;
    const int t3       = t0 + 3;
    const bool has_t1  = t1 < tokens;
    const bool has_t2  = t2 < tokens;
    const bool has_t3  = t3 < tokens;
    const int g        = lane >> 2;
    const int c        = lane & 3;

    const std::int32_t p0 = positions[t0];
    const std::int32_t p1 = has_t1 ? positions[t1] : -1;
    const std::int32_t p2 = has_t2 ? positions[t2] : -1;
    const std::int32_t p3 = has_t3 ? positions[t3] : -1;
    const int lim0        = max(p0, p1);
    const int lim1        = has_t2 ? max(p2, p3) : -1;
    const int dense_total = max(lim0, lim1) + 1;
    const int p_lo        = (m_grp == 0) ? p0 : p2;
    const int p_hi        = (m_grp == 0) ? p1 : p3;

    for (int row = warp; row < QuadDenseSharedLayout::kQuadRows; row += kQuadWarps) {
        const int qidx = row >> 3;
        const int tok  = t0 + qidx;
        const int hrow = row & 7;
        float values[8];
        if (tok < tokens && hrow < qsa::kGroup) {
            const __nv_bfloat16* src =
                q + (static_cast<std::int64_t>(tok) * qsa::kHeads + kv_head * qsa::kGroup + hrow) * kD;
#pragma unroll
            for (int r = 0; r < 8; ++r) values[r] = __bfloat162float(src[lane + 32 * r]);
            normalized_hadamard_d256_inplace(values, lane);
        } else {
#pragma unroll
            for (int r = 0; r < 8; ++r) values[r] = 0.0f;
        }
        float l1 = 0.0f;
#pragma unroll
        for (int r = 0; r < 8; ++r) l1 += fabsf(values[r]);
        l1                = warp_sum(l1);
        const float q_sc  = fmaxf(1.0f, l1 * (448.0f / 58000.0f));
        const float inv_q = 1.0f / q_sc;
        if (lane == 0) sqscale[row] = q_sc;
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            sq[row * kStride + lane + 32 * r] = E::from_float(values[r] * inv_q);
        }
    }
    __syncthreads();

    float o[8][4] = {};
    const int srow   = thread >> 3;  // 0..31: all 8 warps active, 8 threads/row
    const int ssub   = thread & 7;
    const int sm_grp = srow >> 4;    // 0: (t0,t1), 1: (t2,t3)
    float m_run      = -INFINITY;
    float l_run      = 0.0f;
    float u_run      = 1.0f;

    for (int dense_base = 0; dense_base < dense_total; dense_base += kChunkKeys) {
        int4 v_codes[kChunkKeys * (kD / 16) / kQuadThreads];
        load_k8v8_dense_k_and_prefetch_v_256(cache, kv_head, dense_base, dense_total, lim0, lim1,
                                             dense_base > 0, sk, skscale, svscale, su_chunk,
                                             v_codes, thread);

        // S = Q K^T (m_grp selects rows 0..15 or 16..31; kwarp selects keys 8*kwarp..8*kwarp+7).
        {
            float acc[4] = {};
#pragma unroll
            for (int half = 0; half < 2; ++half) {
                unsigned d0 = 0u, d1 = 0u;
#pragma unroll
                for (int ksub = 0; ksub < kD / 32; ksub += 2) {
                    const int ks  = half * (kD / 32) + ksub;
                    const int key = kwarp * 8 + (lane & 7);
                    const int col = ks * 16 + (lane >> 3) * 8;
                    unsigned b0, b1, b2, b3;
                    ldmatrix_x4(b0, b1, b2, b3, smem_addr(sk + key * kStride + col));
                    unsigned qa0[4], qa1[4];
                    const int qrow = row_base + (lane & 15);
                    const int qsub = (lane >> 4) * 8;
                    ldmatrix_x4(qa0[0], qa0[1], qa0[2], qa0[3],
                                smem_addr(sq + qrow * kStride + ks * 16 + qsub));
                    ldmatrix_x4(qa1[0], qa1[1], qa1[2], qa1[3],
                                smem_addr(sq + qrow * kStride + (ks + 1) * 16 + qsub));
                    if (ksub == 0) {
                        mma_f16_f16acc(d0, d1, qa0[0], qa0[1], qa0[2], qa0[3], b0, b1);
                    } else {
                        mma_f16_f16acc(d0, d1, qa0[0], qa0[1], qa0[2], qa0[3], b0, b1, d0, d1);
                    }
                    mma_f16_f16acc(d0, d1, qa1[0], qa1[1], qa1[2], qa1[3], b2, b3, d0, d1);
                }
                const float2 f0 = E::unpack(d0);
                const float2 f1 = E::unpack(d1);
                acc[0] += f0.x;
                acc[1] += f0.y;
                acc[2] += f1.x;
                acc[3] += f1.y;
            }
            const int key   = kwarp * 8 + 2 * c;
            const int kpos0 = dense_base + key;
            const int kpos1 = kpos0 + 1;
            const float sc0 = kScaleLog2 * skscale[key];
            const float sc1 = kScaleLog2 * skscale[key + 1];
            const float qs0 = sqscale[row_base + g];
            const float qs1 = sqscale[row_base + g + 8];
            store_vec(ss + (row_base + g) * kSStride + key,
                      make_float2((kpos0 <= p_lo) ? acc[0] * (sc0 * qs0) : -INFINITY,
                                  (kpos1 <= p_lo) ? acc[1] * (sc1 * qs0) : -INFINITY));
            store_vec(ss + (row_base + g + 8) * kSStride + key,
                      make_float2((kpos0 <= p_hi) ? acc[2] * (sc0 * qs1) : -INFINITY,
                                  (kpos1 <= p_hi) ? acc[3] * (sc1 * qs1) : -INFINITY));
        }
        __syncthreads();

        unpack_k8v8_codes_256(v_codes, sv, thread);

        // Online softmax across all 32 rows (8 threads per row, all 8 warps active).
        {
            const float4 a    = load_vec<float4>(ss + srow * kSStride + ssub * 4);
            const float s4[4] = {a.x, a.y, a.z, a.w};
            float m_local     = fmaxf(fmaxf(s4[0], s4[1]), fmaxf(s4[2], s4[3]));
            m_local           = fmaxf(m_local, __shfl_xor_sync(kFullWarpMask, m_local, 1));
            m_local           = fmaxf(m_local, __shfl_xor_sync(kFullWarpMask, m_local, 2));
            m_local           = fmaxf(m_local, __shfl_xor_sync(kFullWarpMask, m_local, 4));
            const float m_new = fmaxf(m_run, m_local);
            const float alpha = (m_new == -INFINITY) ? 1.0f : exp2_approx(m_run - m_new);
            float p[4];
            float sum = 0.0f;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                p[i] = (s4[i] == -INFINITY) ? 0.0f : exp2_approx(s4[i] - m_new);
                sum += p[i];
            }
            sum += __shfl_xor_sync(kFullWarpMask, sum, 1);
            sum += __shfl_xor_sync(kFullWarpMask, sum, 2);
            sum += __shfl_xor_sync(kFullWarpMask, sum, 4);
            l_run = l_run * alpha + sum;
            m_run = m_new;
            float u = su_chunk[sm_grp];
            if (u == 0.0f) u = u_run;
            const float inv_u = 1.0f / u;
#pragma unroll
            for (int i = 0; i < 4; ++i) p[i] *= svscale[ssub * 4 + i] * inv_u;
            const float alpha_out = alpha * (u_run * inv_u);
            u_run                 = u;
            store_vec(sp + srow * kPStride + ssub * 4,
                      make_uint2(E::pack(p[0], p[1]), E::pack(p[2], p[3])));
            if (ssub == 0) salpha[srow] = alpha_out;
            if (thread == 0) su_cur[0] = u_run;
            if (thread == 128) su_cur[1] = u_run;
        }
        __syncthreads();

        // O = alpha * O + P V.
        {
            const float alpha0 = salpha[row_base + g];
            const float alpha1 = salpha[row_base + g + 8];
#pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                o[nt][0] *= alpha0;
                o[nt][1] *= alpha0;
                o[nt][2] *= alpha1;
                o[nt][3] *= alpha1;
            }
            unsigned pa[2][4];
#pragma unroll
            for (int kk = 0; kk < 2; ++kk) {
                const int offset = (row_base + (lane & 15)) * kPStride + kk * 16 + (lane >> 4) * 8;
                ldmatrix_x4(pa[kk][0], pa[kk][1], pa[kk][2], pa[kk][3], smem_addr(sp + offset));
            }
#pragma unroll
            for (int np = 0; np < 4; ++np) {
                const int dim = kwarp * 64 + np * 16 + ((lane >> 4) << 3);
                const int k0  = (lane & 7) + (((lane >> 3) & 1) << 3);
                unsigned b0, b1, b2, b3, b4, b5, b6, b7;
                ldmatrix_x4_t(b0, b1, b2, b3, smem_addr(sv + k0 * kStride + dim));
                ldmatrix_x4_t(b4, b5, b6, b7, smem_addr(sv + (k0 + 16) * kStride + dim));
                unsigned d0, d1, d2, d3;
                mma_f16_f16acc(d0, d1, pa[0][0], pa[0][1], pa[0][2], pa[0][3], b0, b1);
                mma_f16_f16acc(d2, d3, pa[0][0], pa[0][1], pa[0][2], pa[0][3], b2, b3);
                mma_f16_f16acc(d0, d1, pa[1][0], pa[1][1], pa[1][2], pa[1][3], b4, b5, d0, d1);
                mma_f16_f16acc(d2, d3, pa[1][0], pa[1][1], pa[1][2], pa[1][3], b6, b7, d2, d3);
                const float2 f0 = E::unpack(d0), f1 = E::unpack(d1);
                const float2 f2 = E::unpack(d2), f3 = E::unpack(d3);
                o[2 * np][0]     += f0.x; o[2 * np][1]     += f0.y;
                o[2 * np][2]     += f1.x; o[2 * np][3]     += f1.y;
                o[2 * np + 1][0] += f2.x; o[2 * np + 1][1] += f2.y;
                o[2 * np + 1][2] += f3.x; o[2 * np + 1][3] += f3.y;
            }
        }
    }

    if (ssub == 0) sl[srow] = l_run;
    __syncthreads();
    float* so           = reinterpret_cast<float*>(sq);
    const float u_final = su_cur[m_grp];
    const bool has_lo   = (m_grp == 0) ? true : has_t2;
    const bool has_hi   = (m_grp == 0) ? has_t1 : has_t3;
    const float inv0    = has_lo ? (u_final / sl[row_base + g]) : 0.0f;
    const float inv1    = has_hi ? (u_final / sl[row_base + g + 8]) : 0.0f;
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
        const int dim = kwarp * 64 + nt * 8 + 2 * c;
        if (has_lo) {
            store_vec(so + (row_base + g) * kOStride + dim, make_float2(o[nt][0] * inv0, o[nt][1] * inv0));
        }
        if (has_hi) {
            store_vec(so + (row_base + g + 8) * kOStride + dim, make_float2(o[nt][2] * inv1, o[nt][3] * inv1));
        }
    }
    __syncthreads();
    for (int row = warp; row < QuadDenseSharedLayout::kQuadRows; row += kQuadWarps) {
        const int qidx = row >> 3;
        const int tok  = t0 + qidx;
        if (tok >= tokens) continue;
        const int hrow = row & 7;
        if (hrow >= qsa::kGroup) continue;
        float values[8];
#pragma unroll
        for (int r = 0; r < 8; ++r) values[r] = so[row * kOStride + lane + 32 * r];
        store_output_row<QsaKvFormat::K8V8>(values, tok, kv_head * qsa::kGroup + hrow, qkv, out, lane);
    }
}

// Split-K merge: one CTA per (token, query head); thread d owns output dim d. Every split's
// partial (empty splits wrote zeros) is loaded up front, independent of the split weights that
// warp 0 forms meanwhile, so the kernel pays about two global-load latencies.
constexpr int kMergeThreads = kD;
template <QsaKvFormat Format>
__global__ __launch_bounds__(kMergeThreads) void qsa_attention_merge_kernel(
    const float* __restrict__ part_o, const float* __restrict__ part_ml, std::int32_t splits,
    const __nv_bfloat16* __restrict__ qkv, __nv_bfloat16* __restrict__ out) {
    static_assert(kMaxSplits <= 64, "warp 0 reads two split states per lane");
    __shared__ float weight[kMaxSplits];
    __shared__ float row_values[kD];
    __shared__ float sig_gate[kD];
    __shared__ float inv_total;
    __shared__ int active_end;
    pdl_trigger();
    const int thread  = static_cast<int>(threadIdx.x);
    const int lane    = thread & 31;
    const int token   = static_cast<int>(blockIdx.x) / qsa::kHeads;
    const int head    = static_cast<int>(blockIdx.x) % qsa::kHeads;
    const int kv_head = head / qsa::kGroup;
    const int row     = head % qsa::kGroup;
    // qkv was finalized before qsa_attention_kernel triggered PDL, so precompute
    // sigmoid(gate[d]) while waiting for split-K partials to settle.
    const __nv_bfloat16* gate =
        qkv + static_cast<std::int64_t>(token) * qsa::kQkvLd + head * 2 * kD + kD;
    sig_gate[thread] = sigmoid(__bfloat162float(gate[thread]));
    pdl_wait();
    part_o  = pdl_coherent(part_o);
    part_ml = pdl_coherent(part_ml);
    const std::int64_t base = (static_cast<std::int64_t>(token) * qsa::kKvHeads + kv_head) * splits;
    const float* src = part_o + (base * qsa::kGroup + row) * kD + thread;
    // Read part_ml first so we skip empty splits (avoids loading unwritten/zero part_o tiles).
    if (thread < 32) {
        float2 ml[2];
        int last_active = -1;
#pragma unroll
        for (int k = 0; k < 2; ++k) {
            const int s = lane + 32 * k;
            ml[k] = s < splits ? load_vec<float2>(part_ml + ((base + s) * qsa::kGroup + row) * 2)
                               : make_float2(-INFINITY, 0.0f);
            if (ml[k].y > 0.0f) last_active = s;
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            last_active = max(last_active, __shfl_xor_sync(kFullWarpMask, last_active, o));
        }
        float m_max = -INFINITY;
#pragma unroll
        for (int k = 0; k < 2; ++k) {
            if (ml[k].y > 0.0f) m_max = fmaxf(m_max, ml[k].x);
        }
        m_max       = warp_max(m_max);
        float total = 0.0f;
#pragma unroll
        for (int k = 0; k < 2; ++k) {
            const int s   = lane + 32 * k;
            const float w = ml[k].y > 0.0f ? exp2f(ml[k].x - m_max) : 0.0f;
            if (s < kMaxSplits) weight[s] = w;
            total += w * ml[k].y;
        }
        total = warp_sum(total);
        if (lane == 0) {
            inv_total  = 1.0f / total;
            active_end = last_active + 1;
        }
    }
    __syncthreads();
    const int n_active = active_end;
    constexpr std::int64_t kSplitStride = static_cast<std::int64_t>(qsa::kGroup) * kD;
    float acc = 0.0f;
    int s     = 0;
    for (; s + 4 <= n_active; s += 4) {
        const float p0 = src[s * kSplitStride];
        const float p1 = src[(s + 1) * kSplitStride];
        const float p2 = src[(s + 2) * kSplitStride];
        const float p3 = src[(s + 3) * kSplitStride];
        acc += weight[s] * p0;
        acc += weight[s + 1] * p1;
        acc += weight[s + 2] * p2;
        acc += weight[s + 3] * p3;
    }
    for (; s < n_active; ++s) {
        acc += weight[s] * src[s * kSplitStride];
    }
    row_values[thread] = acc * inv_total;
    __syncthreads();
    if (thread < 32) {
        float values[8];
#pragma unroll
        for (int r = 0; r < 8; ++r) values[r] = row_values[lane + 32 * r];
        if constexpr (kRotated<Format>) normalized_hadamard_d256_inplace(values, lane);
        __nv_bfloat16* dst = out + static_cast<std::int64_t>(token) * qsa::kOutLd + head * kD;
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            const int d = lane + 32 * r;
            dst[d]      = __float2bfloat16_rn(values[r] * sig_gate[d]);
        }
    }
}

std::once_flag g_attention_attributes_once;

template <QsaKvFormat Format>
void launch(const QsaKvCache& cache, const __nv_bfloat16* q, const __nv_bfloat16* qkv,
            const int32_t* positions, const int32_t* selected, const int32_t* counts,
            int32_t tokens, int32_t splits, float* part_o, float* part_ml, __nv_bfloat16* out,
            cudaStream_t stream, int32_t first_pos) {
    const KvPlanes planes{cache.k, cache.v, cache.k_scale, cache.v_scale};
    const dim3 grid(static_cast<unsigned>(tokens), qsa::kKvHeads, static_cast<unsigned>(splits));
    constexpr int kAttnSmem =
        Format == QsaKvFormat::K8V8 ? SharedLayoutK8V8::bytes : SharedLayout::bytes;
    if (splits > 1) {
        CUDA_CHECK(pdl_launch(qsa_attention_kernel<Format, true>, grid, dim3(kThreads),
                              kAttnSmem, stream, planes, q, qkv, positions, selected, counts,
                              splits, part_o, part_ml, out));
        CUDA_CHECK(pdl_launch(qsa_attention_merge_kernel<Format>, dim3(tokens * qsa::kHeads),
                              dim3(kMergeThreads), 0, stream, static_cast<const float*>(part_o),
                              static_cast<const float*>(part_ml), splits, qkv, out));
    } else if constexpr (kHalfGroup && Format != QsaKvFormat::BF16) {
        constexpr int32_t kDenseMaxPos = qsa::kTopBlocks * qsa::kBlock + qsa::kBlock - 2;  // 2050
        if constexpr (Format == QsaKvFormat::K8V8) {
            int32_t offset = 0;
            if (first_pos >= 0 && first_pos <= kDenseMaxPos) {
                const int32_t dense_avail = std::min(tokens, kDenseMaxPos - first_pos + 1);
                const int32_t dense_n =
                    (dense_avail == tokens) ? tokens : (dense_avail >= 256 ? (dense_avail & ~3) : 0);
                if (dense_n >= 4) {
                    const dim3 quad_grid(static_cast<unsigned>((dense_n + 3) / 4), qsa::kKvHeads,
                                         1u);
                    qsa_attention_quad_dense_k8v8_kernel<<<quad_grid, dim3(kQuadThreads),
                                                           QuadDenseSharedLayout::bytes, stream>>>(
                        planes, q, qkv, positions, dense_n, out);
                    CUDA_CHECK(cudaGetLastError());
                    offset = dense_n;
                }
            }
            const int32_t rem = tokens - offset;
            if (rem <= 0) return;
            const __nv_bfloat16* q_rem =
                q + static_cast<std::int64_t>(offset) * qsa::kHeads * kD;
            const __nv_bfloat16* qkv_rem = qkv + static_cast<std::int64_t>(offset) * qsa::kQkvLd;
            const int32_t* pos_rem       = positions + offset;
            const int32_t* sel_rem =
                selected + static_cast<std::int64_t>(offset) * qsa::kTopBlocks;
            const int32_t* cnt_rem = counts + offset;
            __nv_bfloat16* out_rem = out + static_cast<std::int64_t>(offset) * qsa::kOutLd;
            if (rem >= 2) {
                const dim3 pair_grid(static_cast<unsigned>((rem + 1) / 2), qsa::kKvHeads, 1u);
                qsa_attention_pair_kernel<Format><<<pair_grid, dim3(kThreads),
                                                    PairSharedLayout::bytes, stream>>>(
                    planes, q_rem, qkv_rem, pos_rem, sel_rem, cnt_rem, rem, out_rem);
                CUDA_CHECK(cudaGetLastError());
                return;
            }
            const dim3 rem_grid(static_cast<unsigned>(rem), qsa::kKvHeads, 1u);
            CUDA_CHECK(pdl_launch(qsa_attention_kernel<Format, false>, rem_grid, dim3(kThreads),
                                  kAttnSmem, stream, planes, q_rem, qkv_rem, pos_rem, sel_rem,
                                  cnt_rem, 1, static_cast<float*>(nullptr),
                                  static_cast<float*>(nullptr), out_rem));
            return;
        }
        if (tokens >= 2) {
            const dim3 pair_grid(static_cast<unsigned>((tokens + 1) / 2), qsa::kKvHeads, 1u);
            qsa_attention_pair_kernel<Format><<<pair_grid, dim3(kThreads),
                                                PairSharedLayout::bytes, stream>>>(
                planes, q, qkv, positions, selected, counts, tokens, out);
        } else {
            CUDA_CHECK(pdl_launch(qsa_attention_kernel<Format, false>, grid, dim3(kThreads),
                                  kAttnSmem, stream, planes, q, qkv, positions, selected, counts,
                                  1, static_cast<float*>(nullptr), static_cast<float*>(nullptr), out));
        }
    } else {
        CUDA_CHECK(pdl_launch(qsa_attention_kernel<Format, false>, grid, dim3(kThreads),
                              kAttnSmem, stream, planes, q, qkv, positions, selected, counts,
                              1, static_cast<float*>(nullptr), static_cast<float*>(nullptr), out));
    }
    CUDA_CHECK(cudaGetLastError());
}

}  // namespace

namespace {

int32_t current_device_sm_count() {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) return 170;
    static std::array<std::atomic<int32_t>, 16> cached{};
    if (dev >= 0 && dev < 16) {
        const int32_t v = cached[std::size_t(dev)].load(std::memory_order_relaxed);
        if (v > 0) return v;
        int sms = 0;
        if (cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) == cudaSuccess && sms > 0) {
            cached[std::size_t(dev)].store(sms, std::memory_order_relaxed);
            return sms;
        }
        return 170;
    }
    int sms = 0;
    return (cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) == cudaSuccess && sms > 0)
               ? sms
               : 170;
}

}  // namespace

int32_t qsa_attention_splits(int32_t tokens) {
    if (tokens > kSplitTokenLimit) return 1;
    // ~2 CTAs per SM for the two KV heads: tokens * splits <= sm_count (capped at 33)
    // so T=6..8 fit in a single GPU wave without spilling tail CTAs into a 2nd wave.
    const int32_t sms  = current_device_sm_count();
    const int32_t want = std::max<int32_t>(1, sms / tokens);
    return std::clamp(want, 1, kMaxSplits);
}

static std::size_t split_workspace_bytes(int32_t tokens, int32_t splits) {
    if (splits <= 1) return 0;
    const std::size_t units = static_cast<std::size_t>(tokens) * qsa::kKvHeads * splits * qsa::kGroup;
    return units * (kD + 2) * sizeof(float);
}

size_t qsa_attention_workspace_bytes(int32_t max_tokens) {
    // Enough for every call with 1..max_tokens tokens (splits shrink as T grows, so the
    // requirement is not monotonic in T).
    std::size_t bytes = 0;
    for (int32_t t = 1; t <= std::min(max_tokens, kSplitTokenLimit); ++t) {
        bytes = std::max(bytes, split_workspace_bytes(t, qsa_attention_splits(t)));
    }
    return bytes;
}

void qsa_attention(const QsaKvCache& cache, const __nv_bfloat16* q, const __nv_bfloat16* qkv,
                   const int32_t* positions, const int32_t* selected, const int32_t* counts,
                   int32_t tokens, void* workspace, size_t workspace_bytes, __nv_bfloat16* out,
                   cudaStream_t stream, int32_t first_pos) {
    if (tokens <= 0) return;
    std::call_once(g_attention_attributes_once, [] {
        const void* kernels[] = {
            reinterpret_cast<const void*>(qsa_attention_kernel<QsaKvFormat::K8V4, true>),
            reinterpret_cast<const void*>(qsa_attention_kernel<QsaKvFormat::K8V4, false>),
            reinterpret_cast<const void*>(qsa_attention_kernel<QsaKvFormat::K8V8, true>),
            reinterpret_cast<const void*>(qsa_attention_kernel<QsaKvFormat::K8V8, false>),
            reinterpret_cast<const void*>(qsa_attention_kernel<QsaKvFormat::K4V4, true>),
            reinterpret_cast<const void*>(qsa_attention_kernel<QsaKvFormat::K4V4, false>),
            reinterpret_cast<const void*>(qsa_attention_kernel<QsaKvFormat::BF16, true>),
            reinterpret_cast<const void*>(qsa_attention_kernel<QsaKvFormat::BF16, false>),
        };
        if constexpr (kHalfGroup) {
            // Dead (every pair format fits 48 KB), but kept: removing it changes the order in
            // which the pair kernels are instantiated, and with it the K8V8 kernel's SASS.
            if constexpr (PairSharedLayout::bytes > 48 * 1024) {
                CUDA_CHECK(cudaFuncSetAttribute(qsa_attention_pair_kernel<QsaKvFormat::K8V4>,
                                                cudaFuncAttributeMaxDynamicSharedMemorySize,
                                                PairSharedLayout::bytes));
                CUDA_CHECK(cudaFuncSetAttribute(qsa_attention_pair_kernel<QsaKvFormat::K4V4>,
                                                cudaFuncAttributeMaxDynamicSharedMemorySize,
                                                PairSharedLayout::bytes));
            }
        }
        for (const void* kernel : kernels) {
            CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                            SharedLayout::bytes));
        }
    });
    const int32_t splits = qsa_attention_splits(tokens);
    float* part_o  = nullptr;
    float* part_ml = nullptr;
    if (splits > 1) {
        if (workspace_bytes < split_workspace_bytes(tokens, splits)) {
            throw std::invalid_argument("qsa_attention: workspace too small");
        }
        const std::size_t units = static_cast<std::size_t>(tokens) * qsa::kKvHeads * splits * qsa::kGroup;
        part_o  = static_cast<float*>(workspace);
        part_ml = part_o + units * kD;
    }
    if (cache.format == QsaKvFormat::K8V4) {
        launch<QsaKvFormat::K8V4>(cache, q, qkv, positions, selected, counts, tokens, splits,
                                  part_o, part_ml, out, stream, first_pos);
    } else if (cache.format == QsaKvFormat::K8V8) {
        launch<QsaKvFormat::K8V8>(cache, q, qkv, positions, selected, counts, tokens, splits,
                                  part_o, part_ml, out, stream, first_pos);
    } else if (cache.format == QsaKvFormat::K4V4) {
        launch<QsaKvFormat::K4V4>(cache, q, qkv, positions, selected, counts, tokens, splits,
                                  part_o, part_ml, out, stream, first_pos);
    } else {
        launch<QsaKvFormat::BF16>(cache, q, qkv, positions, selected, counts, tokens, splits,
                                  part_o, part_ml, out, stream, first_pos);
    }
}

// ============================================================================================
// Batched (multi-sequence) entry point. qsa_attention_kernel<Format, true> with each row's
// position and KV planes taken from its sequence's descriptor and slot view, launched with the
// split count of a single-sequence call of W tokens, so every sequence's key range is split
// exactly as in its own call; 2.1's merge kernel then runs unchanged over all B*W rows. The
// single-sequence kernels above and their launch configurations are unchanged.
// ============================================================================================
namespace {

template <QsaKvFormat Format>
__global__ __launch_bounds__(kThreads, Format == QsaKvFormat::K8V8 ? 3 : 2) void qsa_attention_batched_kernel(
    const QsaSlotView* __restrict__ views, const BatchSeq* __restrict__ seqs, std::int32_t width,
    const __nv_bfloat16* __restrict__ q, const std::int32_t* __restrict__ selected,
    const std::int32_t* __restrict__ counts, std::int32_t splits, float* __restrict__ part_o,
    float* __restrict__ part_ml) {
    constexpr bool Split = true;
    using E      = Elem<Format>;
    using T      = typename E::type;
    using Layout = std::conditional_t<Format == QsaKvFormat::K8V8, SharedLayoutK8V8, SharedLayout>;
    extern __shared__ __align__(16) std::uint8_t smem[];
    T* sq         = reinterpret_cast<T*>(smem + Layout::q);
    T* sk         = reinterpret_cast<T*>(smem + Layout::k);
    T* sv         = reinterpret_cast<T*>(smem + Layout::v);
    float* ss     = reinterpret_cast<float*>(smem + Layout::s);
    T* sp         = reinterpret_cast<T*>(smem + Layout::p);
    T* sp_lo      = reinterpret_cast<T*>(smem + Layout::p_lo);
    int* spos     = reinterpret_cast<int*>(smem + Layout::pos);
    float* salpha = reinterpret_cast<float*>(smem + Layout::alpha);
    float* skscale = reinterpret_cast<float*>(smem + Layout::kscale);
    float* svscale = reinterpret_cast<float*>(smem + Layout::vscale);
    float* su_cur  = reinterpret_cast<float*>(smem + Layout::u_cur);

    // Programmatic dependent (pdl.cuh): wait for qsa_qk_norm_rope_kv_append (and
    // transitively w.qkv) before releasing qsa_attention_merge_kernel via pdl_trigger(),
    // so merge can safely preload gate from qkv ahead of its own pdl_wait().
    pdl_wait();
    pdl_trigger();
    q        = pdl_coherent(q);
    selected = pdl_coherent(selected);
    counts   = pdl_coherent(counts);
    const int thread  = static_cast<int>(threadIdx.x);
    const int warp    = thread >> 5;
    const int lane    = thread & 31;
    const int token   = static_cast<int>(blockIdx.x);
    const int kv_head = static_cast<int>(blockIdx.y);
    const int split   = static_cast<int>(blockIdx.z);
    const int g       = lane >> 2;
    const int c       = lane & 3;

    // Row token = b*W + j of sequence b: position seqs[b].position + j, the slot's KV planes.
    const int b             = token / width;
    const BatchSeq seq      = pdl_coherent(seqs)[b];
    const std::int64_t unit = (static_cast<std::int64_t>(token) * qsa::kKvHeads + kv_head) * splits + split;
    if (seq.valid <= 0) {
        // Padding row: split 0 publishes a zero partial of weight 1 and the other splits are
        // empty, so 2.1's merge kernel writes exact zeros.
        if (thread < qsa::kGroup) {
            part_ml[(unit * qsa::kGroup + thread) * 2]     = split == 0 ? 0.0f : -INFINITY;
            part_ml[(unit * qsa::kGroup + thread) * 2 + 1] = split == 0 ? 1.0f : 0.0f;
        }
        if (split == 0) {
            float* dst = part_o + unit * qsa::kGroup * kD;
            for (int i = thread; i < qsa::kGroup * kD; i += kThreads) dst[i] = 0.0f;
        }
        return;
    }
    const QsaSlotView view = views[seq.slot];
    const KvPlanes cache{view.k, view.v, view.k_scale, view.v_scale};
    const KeyList list = make_key_list(seq.position + (token - b * width), counts[token]);
    const std::int32_t* sel = selected + static_cast<std::int64_t>(token) * qsa::kTopBlocks;
    const int chunks        = (list.keys + kChunkKeys - 1) / kChunkKeys;
    const int base          = chunks / splits;
    const int rem           = chunks % splits;
    const int chunk_begin   = split * base + min(split, rem);
    const int chunk_end     = chunk_begin + base + (split < rem ? 1 : 0);

    if constexpr (Split) {
        if (chunk_begin >= chunk_end) {  // no keys: publish empty ml; merge skips part_o
            if (thread < qsa::kGroup) {
                part_ml[(unit * qsa::kGroup + thread) * 2]     = -INFINITY;
                part_ml[(unit * qsa::kGroup + thread) * 2 + 1] = 0.0f;
            }
            return;
        }
    }

    // Query tile: rows 0..11 = query heads 12*kv_head + row, 12..15 = 0. K8V4: the query is
    // Hadamard-rotated and kept as FP16 hi + lo (staged in sK) so the scores lose nothing to the
    // FP16 rounding of the rotated query.
    T* sq_lo = sk;
    for (int row = warp; row < kRows; row += kWarps) {
        float values[8];
        if (row < qsa::kGroup) {
            const __nv_bfloat16* src =
                q + (static_cast<std::int64_t>(token) * qsa::kHeads + kv_head * qsa::kGroup + row) * kD;
#pragma unroll
            for (int r = 0; r < 8; ++r) values[r] = __bfloat162float(src[lane + 32 * r]);
            if constexpr (kRotated<Format>) normalized_hadamard_d256_inplace(values, lane);
        } else {
#pragma unroll
            for (int r = 0; r < 8; ++r) values[r] = 0.0f;
        }
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            const T hi = E::from_float(values[r]);
            sq[row * kStride + lane + 32 * r] = hi;
            if constexpr (kRotated<Format> && kSplitHiLo<Format>) {
                sq_lo[row * kStride + lane + 32 * r] = E::from_float(values[r] - E::to_float(hi));
            }
        }
    }
    __syncthreads();
    constexpr int kQRegs = kHalfGroup ? 2 : 4;
    unsigned qa[kD / 16][kQRegs];
    unsigned ql[(kRotated<Format> && kSplitHiLo<Format>) ? kD / 16 : 1][kQRegs];
#pragma unroll
    for (int ks = 0; ks < kD / 16; ++ks) {
        if constexpr (kHalfGroup) {
            const int offset = (lane & 7) * kStride + ks * 16 + ((lane >> 3) & 1) * 8;
            ldmatrix_x2(qa[ks][0], qa[ks][1], smem_addr(sq + offset));
            if constexpr (kRotated<Format> && kSplitHiLo<Format>) {
                ldmatrix_x2(ql[ks][0], ql[ks][1], smem_addr(sq_lo + offset));
            }
        } else {
            const int offset = (lane & 15) * kStride + ks * 16 + (lane >> 4) * 8;
            ldmatrix_x4(qa[ks][0], qa[ks][1], qa[ks][2], qa[ks][3], smem_addr(sq + offset));
            if constexpr (kRotated<Format> && kSplitHiLo<Format>) {
                ldmatrix_x4(ql[ks][0], ql[ks][1], ql[ks][2], ql[ks][3], smem_addr(sq_lo + offset));
            }
        }
    }

    float o[8][kHalfGroup ? 2 : 4] = {};
    // Softmax row state, owned by the 8 threads of row thread >> 3.
    const int srow = thread >> 3;
    const int ssub = thread & 7;
    float m_run    = -INFINITY;
    float l_run    = 0.0f;
    // K8V8: O is accumulated in units of u_run (V = code * per-key scale; P carries scale / u).
    float u_run    = 1.0f;

    for (int chunk = chunk_begin; chunk < chunk_end; ++chunk) {
        const int key_base = chunk * kChunkKeys;
        const int valid    = min(kChunkKeys, list.keys - key_base);
        if (thread < kChunkKeys) spos[thread] = thread < valid ? list.position(sel, key_base + thread) : -1;
        __syncthreads();  // spos visible AND previous chunk's PV reads of sv/sp are done
        int4 v_codes[kChunkKeys * (kD / 16) / kThreads];
        if constexpr (Format == QsaKvFormat::K8V8) {
            load_k8v8_k_and_prefetch_v(cache, kv_head, spos, sk, skscale, svscale, v_codes, thread);
        } else {
            load_chunk<Format>(cache, kv_head, spos, sk, sv, skscale, svscale, thread);
        }

        // S = Q K^T for this warp's 8 keys (one n-tile; one x4 ldmatrix covers two k-steps).
        {
            float acc[kHalfGroup ? 2 : 4] = {};
#pragma unroll
            for (int ks = 0; ks < kD / 16; ks += 2) {
                const int key = warp * 8 + (lane & 7);
                const int col = ks * 16 + (lane >> 3) * 8;
                unsigned b0, b1, b2, b3;
                ldmatrix_x4(b0, b1, b2, b3, smem_addr(sk + key * kStride + col));
                if constexpr (kHalfGroup) {
                    E::mma_half(acc, qa[ks], b0, b1);
                    E::mma_half(acc, qa[ks + 1], b2, b3);
                    if constexpr (kRotated<Format> && kSplitHiLo<Format>) {
                        E::mma_half(acc, ql[ks], b0, b1);
                        E::mma_half(acc, ql[ks + 1], b2, b3);
                    }
                } else {
                    E::mma(acc, qa[ks], b0, b1);
                    E::mma(acc, qa[ks + 1], b2, b3);
                    if constexpr (kRotated<Format> && kSplitHiLo<Format>) {
                        E::mma(acc, ql[ks], b0, b1);
                        E::mma(acc, ql[ks + 1], b2, b3);
                    }
                }
            }
            const int key = warp * 8 + 2 * c;
            float scale0 = kScaleLog2, scale1 = kScaleLog2;
            if constexpr (kRotated<Format>) {
                scale0 *= skscale[key];
                scale1 *= skscale[key + 1];
            }
            const float s0 = key < valid ? acc[0] * scale0 : -INFINITY;
            const float s1 = key + 1 < valid ? acc[1] * scale1 : -INFINITY;
            store_vec(ss + g * kSStride + key, make_float2(s0, s1));
            if constexpr (!kHalfGroup) {
                const float s2 = key < valid ? acc[2] * scale0 : -INFINITY;
                const float s3 = key + 1 < valid ? acc[3] * scale1 : -INFINITY;
                store_vec(ss + (g + 8) * kSStride + key, make_float2(s2, s3));
            }
        }
        __syncthreads();

        if constexpr (Format == QsaKvFormat::K8V8) {
            unpack_k8v8_codes(v_codes, sv, thread);
        }

        // Online softmax over the chunk: 8 threads per row, 4 keys each. Warps with srow >= kGroup
        // are padded zero rows and skip all softmax/exp2f/pack work uniformly (no warp divergence).
        if (srow < qsa::kGroup) {
            const float4 a = load_vec<float4>(ss + srow * kSStride + ssub * 4);
            const float s4[4] = {a.x, a.y, a.z, a.w};
            float m_local = fmaxf(fmaxf(s4[0], s4[1]), fmaxf(s4[2], s4[3]));
            m_local = fmaxf(m_local, __shfl_xor_sync(kFullWarpMask, m_local, 1));
            m_local = fmaxf(m_local, __shfl_xor_sync(kFullWarpMask, m_local, 2));
            m_local = fmaxf(m_local, __shfl_xor_sync(kFullWarpMask, m_local, 4));
            const float m_new = fmaxf(m_run, m_local);  // finite: every chunk has a valid key
            const float alpha = exp2f(m_run - m_new);
            float p[4];
            float sum = 0.0f;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                p[i] = exp2f(s4[i] - m_new);
                sum += p[i];
            }
            sum += __shfl_xor_sync(kFullWarpMask, sum, 1);
            sum += __shfl_xor_sync(kFullWarpMask, sum, 2);
            sum += __shfl_xor_sync(kFullWarpMask, sum, 4);
            l_run = l_run * alpha + sum;
            m_run = m_new;
            // P = hi + lo carries the probabilities to ~2^-17 (bf16) / ~2^-22 (fp16) through the MMA.
            float alpha_out = alpha;
            if constexpr (Format == QsaKvFormat::K8V8) {
                // Fold each key's V scale into its probability, relative to the chunk's largest
                // scale u, so the FP16 halves stay in [0, 1]; rescale O from the old unit to u.
                float u = warp_max(svscale[lane]);
                if (u == 0.0f) u = u_run;  // all-zero V rows: every scaled probability is 0
#pragma unroll
                for (int i = 0; i < 4; ++i) p[i] *= svscale[ssub * 4 + i] / u;
                alpha_out = alpha * (u_run / u);
                u_run     = u;
            }
            const unsigned hi[2] = {E::pack(p[0], p[1]), E::pack(p[2], p[3])};
            store_vec(sp + srow * kPStride + ssub * 4, make_uint2(hi[0], hi[1]));
            if constexpr (kSplitHiLo<Format>) {
                const float2 h0 = E::unpack(hi[0]);
                const float2 h1 = E::unpack(hi[1]);
                store_vec(sp_lo + srow * kPStride + ssub * 4,
                          make_uint2(E::pack(p[0] - h0.x, p[1] - h0.y), E::pack(p[2] - h1.x, p[3] - h1.y)));
            }
            if (ssub == 0) salpha[srow] = alpha_out;
            if (thread == 0) *su_cur = u_run;
        }
        __syncthreads();

        // O = alpha * O + P V for this warp's 64 dims.
        {
            const float alpha0 = salpha[g];
            const float alpha1 = !kHalfGroup ? salpha[g + 8] : 0.0f;
#pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                o[nt][0] *= alpha0;
                o[nt][1] *= alpha0;
                if constexpr (!kHalfGroup) {
                    o[nt][2] *= alpha1;
                    o[nt][3] *= alpha1;
                }
            }
#pragma unroll
            for (int kk = 0; kk < kChunkKeys / 16; ++kk) {
                unsigned pa[kQRegs], pl[kQRegs];
                if constexpr (kHalfGroup) {
                    const int offset = (lane & 7) * kPStride + kk * 16 + ((lane >> 3) & 1) * 8;
                    ldmatrix_x2(pa[0], pa[1], smem_addr(sp + offset));
                    if constexpr (kSplitHiLo<Format>) ldmatrix_x2(pl[0], pl[1], smem_addr(sp_lo + offset));
                } else {
                    const int offset = (lane & 15) * kPStride + kk * 16 + (lane >> 4) * 8;
                    ldmatrix_x4(pa[0], pa[1], pa[2], pa[3], smem_addr(sp + offset));
                    if constexpr (kSplitHiLo<Format>) ldmatrix_x4(pl[0], pl[1], pl[2], pl[3], smem_addr(sp_lo + offset));
                }
#pragma unroll
                for (int np = 0; np < 4; ++np) {
                    const int key = kk * 16 + (lane & 7) + (((lane >> 3) & 1) << 3);
                    const int dim = warp * 64 + np * 16 + ((lane >> 4) << 3);
                    unsigned b0, b1, b2, b3;
                    ldmatrix_x4_t(b0, b1, b2, b3, smem_addr(sv + key * kStride + dim));
                    if constexpr (kHalfGroup) {
                        E::mma_half(o[2 * np], pa, b0, b1);
                        E::mma_half(o[2 * np + 1], pa, b2, b3);
                        if constexpr (kSplitHiLo<Format>) {
                            E::mma_half(o[2 * np], pl, b0, b1);
                            E::mma_half(o[2 * np + 1], pl, b2, b3);
                        }
                    } else {
                        E::mma(o[2 * np], pa, b0, b1);
                        E::mma(o[2 * np + 1], pa, b2, b3);
                        if constexpr (kSplitHiLo<Format>) {
                            E::mma(o[2 * np], pl, b0, b1);
                            E::mma(o[2 * np + 1], pl, b2, b3);
                        }
                    }
                }
            }
        }
    }

    if constexpr (Split) {
        if (ssub == 0 && srow < qsa::kGroup) {
            part_ml[(unit * qsa::kGroup + srow) * 2]     = m_run;
            part_ml[(unit * qsa::kGroup + srow) * 2 + 1] = l_run;
        }
        float* dst = part_o + unit * qsa::kGroup * kD;
        if constexpr (Format == QsaKvFormat::K8V8) {
            const float u_final = *su_cur;
#pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                o[nt][0] *= u_final;
                o[nt][1] *= u_final;
                if constexpr (!kHalfGroup) {
                    o[nt][2] *= u_final;
                    o[nt][3] *= u_final;
                }
            }
        }
#pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            const int dim = warp * 64 + nt * 8 + 2 * c;
            if (g < qsa::kGroup) store_vec(dst + g * kD + dim, make_float2(o[nt][0], o[nt][1]));
            if constexpr (!kHalfGroup) {
                if (g + 8 < qsa::kGroup) store_vec(dst + (g + 8) * kD + dim, make_float2(o[nt][2], o[nt][3]));
            }
        }
    }
}

std::once_flag g_attention_batched_attributes_once;

template <QsaKvFormat Format>
void launch_batched(const QsaSlotView* views, const BatchSeq* seqs, int32_t B, int32_t W,
                    const __nv_bfloat16* q, const __nv_bfloat16* qkv, const int32_t* selected,
                    const int32_t* counts, int32_t splits, float* part_o, float* part_ml,
                    __nv_bfloat16* out, cudaStream_t stream) {
    constexpr int kAttnSmem =
        Format == QsaKvFormat::K8V8 ? SharedLayoutK8V8::bytes : SharedLayout::bytes;
    const int32_t rows = B * W;
    const dim3 grid(static_cast<unsigned>(rows), qsa::kKvHeads, static_cast<unsigned>(splits));
    CUDA_CHECK(pdl_launch(qsa_attention_batched_kernel<Format>, grid, dim3(kThreads), kAttnSmem,
                          stream, views, seqs, W, q, selected, counts, splits, part_o, part_ml));
    CUDA_CHECK(pdl_launch(qsa_attention_merge_kernel<Format>, dim3(rows * qsa::kHeads),
                          dim3(kMergeThreads), 0, stream, static_cast<const float*>(part_o),
                          static_cast<const float*>(part_ml), splits, qkv, out));
    CUDA_CHECK(cudaGetLastError());
}

}  // namespace

size_t qsa_attention_batched_workspace_bytes(int32_t B, int32_t W) {
    if (B < 1 || W < 1 || W > kMaxBatchWidth) return 0;
    // part_o [B*W][2][splits][8][256] + part_ml [B*W][2][splits][8][2], FP32 (also for 1 split).
    const std::size_t units = static_cast<std::size_t>(B) * W * qsa::kKvHeads *
                              qsa_attention_splits(W) * qsa::kGroup;
    return units * (kD + 2) * sizeof(float);
}

void qsa_attention_batched(QsaKvFormat format, const QsaSlotView* views, const BatchSeq* seqs,
                           int32_t B, int32_t W, const __nv_bfloat16* q,
                           const __nv_bfloat16* qkv, const int32_t* selected,
                           const int32_t* counts, void* workspace, size_t workspace_bytes,
                           __nv_bfloat16* out, cudaStream_t stream) {
    if (views == nullptr || seqs == nullptr || B < 1 || B > 65535 || W < 1 || W > kMaxBatchWidth) {
        throw std::invalid_argument(
            "qsa_attention_batched: need views, seqs, 1 <= B <= 65535, 1 <= W <= kMaxBatchWidth");
    }
    std::call_once(g_attention_batched_attributes_once, [] {
        const void* kernels[] = {
            reinterpret_cast<const void*>(qsa_attention_batched_kernel<QsaKvFormat::K8V4>),
            reinterpret_cast<const void*>(qsa_attention_batched_kernel<QsaKvFormat::K8V8>),
            reinterpret_cast<const void*>(qsa_attention_batched_kernel<QsaKvFormat::K4V4>),
            reinterpret_cast<const void*>(qsa_attention_batched_kernel<QsaKvFormat::BF16>),
        };
        for (const void* kernel : kernels) {
            CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                            SharedLayout::bytes));
        }
    });
    // The single-sequence split count for W tokens (> 1 on any GPU with >= 2*W SMs); the split
    // path is used even if it is 1, which is then no longer bit-exact to 2.1's unsplit kernels.
    const int32_t splits = qsa_attention_splits(W);
    if (workspace == nullptr || workspace_bytes < qsa_attention_batched_workspace_bytes(B, W)) {
        throw std::invalid_argument("qsa_attention_batched: workspace too small");
    }
    const std::size_t units = static_cast<std::size_t>(B) * W * qsa::kKvHeads * splits * qsa::kGroup;
    float* part_o  = static_cast<float*>(workspace);
    float* part_ml = part_o + units * kD;
    switch (format) {
    case QsaKvFormat::K8V4:
        launch_batched<QsaKvFormat::K8V4>(views, seqs, B, W, q, qkv, selected, counts, splits,
                                          part_o, part_ml, out, stream);
        return;
    case QsaKvFormat::K8V8:
        launch_batched<QsaKvFormat::K8V8>(views, seqs, B, W, q, qkv, selected, counts, splits,
                                          part_o, part_ml, out, stream);
        return;
    case QsaKvFormat::K4V4:
        launch_batched<QsaKvFormat::K4V4>(views, seqs, B, W, q, qkv, selected, counts, splits,
                                          part_o, part_ml, out, stream);
        return;
    case QsaKvFormat::BF16:
        launch_batched<QsaKvFormat::BF16>(views, seqs, B, W, q, qkv, selected, counts, splits,
                                          part_o, part_ml, out, stream);
        return;
    }
    throw std::invalid_argument("qsa_attention_batched: unknown format");
}

}  // namespace qwengine::kernels
