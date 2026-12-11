// Modified for qwengine from cinference:src/core/pdl.cuh @ 383e5db. See NOTICE.
#pragma once

#include "core/device.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <utility>

#ifndef QWENGINE_ENABLE_SM90_FEATURES
#define QWENGINE_ENABLE_SM90_FEATURES 1
#endif

namespace qwengine::pdl {

struct LaunchConfig {
    dim3 grid;
    dim3 block;
    std::size_t dynamic_smem_bytes = 0;
    cudaStream_t stream            = nullptr;
};

// Launches a consumer kernel as a programmatic dependent of the immediately preceding producer
// kernel in the same stream on sm_90+, or as a standard launch on pre-Hopper GPUs.
template <class... KernelArgs, class... CallArgs>
[[nodiscard]] inline cudaError_t
launch_dependent(const LaunchConfig& launch, void (*kernel)(KernelArgs...), CallArgs&&... args) {
    cudaLaunchConfig_t config{};
    config.gridDim          = launch.grid;
    config.blockDim         = launch.block;
    config.dynamicSmemBytes = launch.dynamic_smem_bytes;
    config.stream           = launch.stream;
#if QWENGINE_ENABLE_SM90_FEATURES
    cudaLaunchAttribute attribute{};
    if (current_device_supports_pdl()) {
        attribute.id = cudaLaunchAttributeProgrammaticStreamSerialization;
        attribute.val.programmaticStreamSerializationAllowed = 1;
        config.attrs    = &attribute;
        config.numAttrs = 1;
    }
#endif

    return cudaLaunchKernelEx(&config, kernel, std::forward<CallArgs>(args)...);
}

// Every producer CTA must call this at least once or exit. This enables dependent scheduling on
// sm_90+ and is a no-op on pre-Hopper GPUs.
__device__ __forceinline__ void trigger_dependents() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    cudaTriggerProgrammaticLaunchCompletion();
#endif
}

// Call on every consumer control path before its first access to producer-dependent data.
__device__ __forceinline__ void wait_for_dependencies() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    cudaGridDependencySynchronize();
#endif
}

} // namespace qwengine::pdl
