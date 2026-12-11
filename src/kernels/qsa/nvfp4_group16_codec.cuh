// Modified for qwengine from cinference:src/ops/kv_cache/nvfp4_group16_codec.cuh @ 383e5db. See NOTICE.
// decode_nvfp4_e4m3 and pack_nvfp4_e2m1x16 are from cinference:src/ops/linear/nvfp4/nvfp4_codec.cuh.
#pragma once

// D256 KV-cache NVFP4 codec. Unlike weight artifacts, cache rows have no matrix-level divisor:
// every represented value is exactly E2M1(code) * E4M3(scale) for its contiguous G16 group.

#include "kernels/common/memory.cuh"
#include "kernels/common/nvfp4_codec.cuh"
#include "kernels/qsa/paged_kv_address.cuh"

#include <cuda_fp16.h>
#include <cuda_fp8.h>

#include <cstdint>

namespace qwengine::kernels {

namespace detail {

__device__ __forceinline__ float decode_nvfp4_e4m3(std::uint8_t storage) {
    return float2_from_e4m3x2(static_cast<std::uint16_t>(storage)).x;
}

__device__ __forceinline__ void
pack_nvfp4_e2m1x16(const float2 (&values)[8], std::uint32_t& codes_lo, std::uint32_t& codes_hi) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    asm volatile("{\n"
                 ".reg .b8 b0;\n"
                 ".reg .b8 b1;\n"
                 ".reg .b8 b2;\n"
                 ".reg .b8 b3;\n"
                 ".reg .b8 b4;\n"
                 ".reg .b8 b5;\n"
                 ".reg .b8 b6;\n"
                 ".reg .b8 b7;\n"
                 "cvt.rn.satfinite.e2m1x2.f32 b0, %3, %2;\n"
                 "cvt.rn.satfinite.e2m1x2.f32 b1, %5, %4;\n"
                 "cvt.rn.satfinite.e2m1x2.f32 b2, %7, %6;\n"
                 "cvt.rn.satfinite.e2m1x2.f32 b3, %9, %8;\n"
                 "cvt.rn.satfinite.e2m1x2.f32 b4, %11, %10;\n"
                 "cvt.rn.satfinite.e2m1x2.f32 b5, %13, %12;\n"
                 "cvt.rn.satfinite.e2m1x2.f32 b6, %15, %14;\n"
                 "cvt.rn.satfinite.e2m1x2.f32 b7, %17, %16;\n"
                 "mov.b32 %0, {b0,b1,b2,b3};\n"
                 "mov.b32 %1, {b4,b5,b6,b7};\n"
                 "}\n"
                 : "=r"(codes_lo), "=r"(codes_hi)
                 : "f"(values[0].x), "f"(values[0].y), "f"(values[1].x), "f"(values[1].y),
                   "f"(values[2].x), "f"(values[2].y), "f"(values[3].x), "f"(values[3].y),
                   "f"(values[4].x), "f"(values[4].y), "f"(values[5].x), "f"(values[5].y),
                   "f"(values[6].x), "f"(values[6].y), "f"(values[7].x), "f"(values[7].y));
#else
    codes_lo = static_cast<std::uint32_t>(quant_e2m1_pair_sw(values[0].x, values[0].y)) |
               (static_cast<std::uint32_t>(quant_e2m1_pair_sw(values[1].x, values[1].y)) << 8) |
               (static_cast<std::uint32_t>(quant_e2m1_pair_sw(values[2].x, values[2].y)) << 16) |
               (static_cast<std::uint32_t>(quant_e2m1_pair_sw(values[3].x, values[3].y)) << 24);
    codes_hi = static_cast<std::uint32_t>(quant_e2m1_pair_sw(values[4].x, values[4].y)) |
               (static_cast<std::uint32_t>(quant_e2m1_pair_sw(values[5].x, values[5].y)) << 8) |
               (static_cast<std::uint32_t>(quant_e2m1_pair_sw(values[6].x, values[6].y)) << 16) |
               (static_cast<std::uint32_t>(quant_e2m1_pair_sw(values[7].x, values[7].y)) << 24);
#endif
}

} // namespace detail

inline constexpr int kKVCacheNvfp4HeadDim        = 256;
inline constexpr int kKVCacheNvfp4Group          = 16;
inline constexpr int kKVCacheNvfp4Groups         = 16;
inline constexpr int kKVCacheNvfp4CodeBytes      = 128;
inline constexpr float kKVCacheNvfp4MaxFinite    = 6.0F;
inline constexpr float kKVCacheNvfp4ScaleMinimum = 0x1p-9F;
inline constexpr float kKVCacheNvfp4ScaleMaximum = 448.0F;

template <typename Geometry>
__device__ __forceinline__ std::int64_t kv_cache_nvfp4_code_index(int physical_page, int kv_head,
                                                                  int d, int page_offset) {
    return paged_kv_element_offset<kKVCacheNvfp4CodeBytes, Geometry::KVHeads>(
        physical_page, kv_head, page_offset, d >> 1);
}

template <typename Geometry>
__device__ __forceinline__ std::int64_t kv_cache_nvfp4_scale_index(int physical_page, int kv_head,
                                                                   int group, int page_offset) {
    return paged_kv_element_offset<kKVCacheNvfp4Groups, Geometry::KVHeads>(physical_page, kv_head,
                                                                           page_offset, group);
}

template <typename Geometry>
__device__ __forceinline__ std::int64_t kv_cache_nvfp4_src_index(int kv_head, int d, int token) {
    return static_cast<std::int64_t>(d) +
           static_cast<std::int64_t>(kKVCacheNvfp4HeadDim) *
               (static_cast<std::int64_t>(kv_head) +
                static_cast<std::int64_t>(Geometry::KVHeads) * token);
}

struct KVCacheNvfp4QuantizedGroup16 {
    std::uint32_t codes_lo = 0;
    std::uint32_t codes_hi = 0;
    std::uint8_t scale     = 0;
};

__device__ __forceinline__ KVCacheNvfp4QuantizedGroup16
kv_cache_nvfp4_quantize_group16(const float* source) {
    float2 values[8];
    float max_abs = 0.0F;
#pragma unroll
    for (int pair = 0; pair < 8; ++pair) {
        values[pair] = make_float2(source[2 * pair], source[2 * pair + 1]);
        max_abs      = fmaxf(max_abs, fabsf(values[pair].x));
        max_abs      = fmaxf(max_abs, fabsf(values[pair].y));
    }

    KVCacheNvfp4QuantizedGroup16 result{};
    if (max_abs == 0.0F) return result;

    const float raw_scale = __fdiv_rn(max_abs, kKVCacheNvfp4MaxFinite);
    const float bounded =
        fminf(kKVCacheNvfp4ScaleMaximum, fmaxf(kKVCacheNvfp4ScaleMinimum, raw_scale));
    result.scale                  = __nv_cvt_float_to_fp8(bounded, __NV_SATFINITE, __NV_E4M3);
    const float represented_scale = detail::decode_nvfp4_e4m3(result.scale);
#pragma unroll
    for (int pair = 0; pair < 8; ++pair) {
        values[pair].x = __fdiv_rn(values[pair].x, represented_scale);
        values[pair].y = __fdiv_rn(values[pair].y, represented_scale);
    }
    detail::pack_nvfp4_e2m1x16(values, result.codes_lo, result.codes_hi);
    return result;
}

__device__ __forceinline__ int4 kv_cache_nvfp4_dequant_f16x8(const std::uint8_t* codes,
                                                             std::uint8_t scale_code) {
    // Every finite E2M1 value times a legal nonnegative E4M3 cache scale is exactly representable
    // in FP16 (at most four product fraction bits and magnitude <= 2688). Half2 multiplication is
    // therefore the exact FP16 expansion boundary, not an additional approximation.
    const std::uint32_t packed = load_vec<std::uint32_t>(codes);
    __nv_fp8_e4m3 encoded_scale;
    encoded_scale.__x    = scale_code;
    const __half scale   = static_cast<__half>(encoded_scale);
    const __half2 scale2 = __halves2half2(scale, scale);
    unsigned half_bits[4];
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    const std::uint8_t* bytes = reinterpret_cast<const std::uint8_t*>(&packed);
#pragma unroll
    for (int pair = 0; pair < 4; ++pair) {
        const __half2 value = __hmul2(half2_from_e2m1x2(bytes[pair]), scale2);
        half_bits[pair]     = *reinterpret_cast<const unsigned*>(&value);
    }
#else
    std::uint32_t raw[4];
    f16x2_from_e2m1x2_pair_sw(packed, raw[0], raw[1]);
    f16x2_from_e2m1x2_pair_sw(packed >> 16, raw[2], raw[3]);
#pragma unroll
    for (int pair = 0; pair < 4; ++pair) {
        const __half2 value = __hmul2(*reinterpret_cast<const __half2*>(&raw[pair]), scale2);
        half_bits[pair]     = *reinterpret_cast<const unsigned*>(&value);
    }
#endif
    return make_int4(static_cast<int>(half_bits[0]), static_cast<int>(half_bits[1]),
                     static_cast<int>(half_bits[2]), static_cast<int>(half_bits[3]));
}

struct KVCacheNvfp4DequantizedF16x16 {
    int4 lo;
    int4 hi;
};

__device__ __forceinline__ KVCacheNvfp4DequantizedF16x16
kv_cache_nvfp4_dequant_f16x16(const std::uint8_t* codes, std::uint8_t scale_code) {
    const uint2 packed = load_vec<uint2>(codes);
    __nv_fp8_e4m3 encoded_scale;
    encoded_scale.__x    = scale_code;
    const __half scale   = static_cast<__half>(encoded_scale);
    const __half2 scale2 = __halves2half2(scale, scale);
    unsigned half_bits[8];
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    const std::uint8_t* bytes = reinterpret_cast<const std::uint8_t*>(&packed);
#pragma unroll
    for (int pair = 0; pair < 8; ++pair) {
        const __half2 value = __hmul2(half2_from_e2m1x2(bytes[pair]), scale2);
        half_bits[pair]     = *reinterpret_cast<const unsigned*>(&value);
    }
#else
    std::uint32_t raw[8];
    f16x2_from_e2m1x2_pair_sw(packed.x, raw[0], raw[1]);
    f16x2_from_e2m1x2_pair_sw(packed.x >> 16, raw[2], raw[3]);
    f16x2_from_e2m1x2_pair_sw(packed.y, raw[4], raw[5]);
    f16x2_from_e2m1x2_pair_sw(packed.y >> 16, raw[6], raw[7]);
#pragma unroll
    for (int pair = 0; pair < 8; ++pair) {
        const __half2 value = __hmul2(*reinterpret_cast<const __half2*>(&raw[pair]), scale2);
        half_bits[pair]     = *reinterpret_cast<const unsigned*>(&value);
    }
#endif
    return {
        make_int4(static_cast<int>(half_bits[0]), static_cast<int>(half_bits[1]),
                  static_cast<int>(half_bits[2]), static_cast<int>(half_bits[3])),
        make_int4(static_cast<int>(half_bits[4]), static_cast<int>(half_bits[5]),
                  static_cast<int>(half_bits[6]), static_cast<int>(half_bits[7])),
    };
}

} // namespace qwengine::kernels
