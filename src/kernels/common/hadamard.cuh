#pragma once

// Exact symmetric orthogonal 64-point Walsh-Hadamard transform:
//   H64 = (1/8) * H_2^{otimes 6},  H64^T = H64,  H64^2 = I_64.
// All four VPL geometries (2, 4, 8, 16 contiguous elements per lane across 32, 16, 8, 4 lanes)
// compute the exact same H64 matrix in registers with zero shared memory.

#include <cstdint>

namespace qwengine::kernels {

template <int VPL>
__device__ __forceinline__ void h64_inplace(float (&v)[VPL], int lane) {
    static_assert(VPL == 2 || VPL == 4 || VPL == 8 || VPL == 16);
    // Local butterfly stages across bits 0 .. log2(VPL)-1
#pragma unroll
    for (int stride = 1; stride < VPL; stride <<= 1) {
#pragma unroll
        for (int base = 0; base < VPL; base += 2 * stride) {
#pragma unroll
            for (int i = 0; i < stride; ++i) {
                const float a = v[base + i];
                const float b = v[base + i + stride];
                v[base + i]          = a + b;
                v[base + i + stride] = a - b;
            }
        }
    }
    // Warp-shuffle butterfly stages across bits log2(VPL) .. 5
    constexpr int kLanesPerBlock = 64 / VPL;
#pragma unroll
    for (int off = 1; off < kLanesPerBlock; off <<= 1) {
        const bool hi = (lane & off) != 0;
#pragma unroll
        for (int i = 0; i < VPL; ++i) {
            const float o = __shfl_xor_sync(0xffffffffu, v[i], off);
            v[i]          = hi ? (o - v[i]) : (v[i] + o);
        }
    }
#pragma unroll
    for (int i = 0; i < VPL; ++i) v[i] *= 0.125f;
}

}  // namespace qwengine::kernels
