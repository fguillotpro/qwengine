#include "core/host_memory.h"

#include <cuda_runtime.h>
#include <spdlog/spdlog.h>

#include <cerrno>
#include <chrono>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>
#include <utility>

#include "core/sysio.h"

namespace qwengine {
namespace {

std::size_t align_huge(std::size_t bytes) {
    return (bytes + kHugePageBytes - 1) / kHugePageBytes * kHugePageBytes;
}

} // namespace

HostRegion::HostRegion(std::size_t bytes) {
    if (bytes == 0) { throw std::invalid_argument("HostRegion size must be nonzero"); }
    const std::size_t size = align_huge(bytes);
    // A 2 MiB-aligned anonymous region (sys::alloc_aligned_region over-maps and trims on POSIX).
    try {
        data_ = static_cast<std::byte*>(sys::alloc_aligned_region(size, kHugePageBytes));
    } catch (const std::exception& e) {
        throw std::runtime_error(std::string("HostRegion: ") + e.what());
    }
    size_ = size;
    if (!sys::advise_hugepage(data_, size_)) {
        spdlog::warn("HostRegion: madvise(MADV_HUGEPAGE) failed: {}", std::strerror(errno));
    }
}

HostRegion::~HostRegion() { release(); }

HostRegion::HostRegion(HostRegion&& other) noexcept
    : data_(std::exchange(other.data_, nullptr)), size_(std::exchange(other.size_, 0)),
      registered_(std::exchange(other.registered_, false)),
      device_(std::exchange(other.device_, nullptr)), register_seconds_(other.register_seconds_) {}

HostRegion& HostRegion::operator=(HostRegion&& other) noexcept {
    if (this != &other) {
        release();
        data_             = std::exchange(other.data_, nullptr);
        size_             = std::exchange(other.size_, 0);
        registered_       = std::exchange(other.registered_, false);
        device_           = std::exchange(other.device_, nullptr);
        register_seconds_ = other.register_seconds_;
    }
    return *this;
}

bool HostRegion::register_with_cuda() {
    if (registered_ || !data_) { return registered_; }
    const auto start = std::chrono::steady_clock::now();
    cudaError_t err  = cudaHostRegister(data_, size_, cudaHostRegisterPortable | cudaHostRegisterMapped);
    register_seconds_ =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    if (err != cudaSuccess) {
        (void)cudaGetLastError();
        spdlog::warn("HostRegion: cudaHostRegister of {:.2f} GiB failed ({}: {}); the region stays "
                     "pageable; asynchronous transfers require pinned staging",
                     double(size_) / double(1ull << 30), cudaGetErrorName(err), cudaGetErrorString(err));
        return false;
    }
    void* dev = nullptr;
    err       = cudaHostGetDevicePointer(&dev, data_, 0);
    if (err != cudaSuccess) {
        (void)cudaGetLastError();
        (void)cudaHostUnregister(data_);
        spdlog::warn("HostRegion: cudaHostGetDevicePointer failed ({}); region stays CPU-only",
                     cudaGetErrorString(err));
        return false;
    }
    registered_ = true;
    device_     = dev;
    return true;
}

void HostRegion::unregister() noexcept {
    if (registered_) {
        const cudaError_t err = cudaHostUnregister(data_);
        if (err != cudaSuccess) {
            spdlog::error("HostRegion: cudaHostUnregister failed: {}", cudaGetErrorString(err));
        }
        registered_ = false;
        device_     = nullptr;
    }
}

void HostRegion::release() noexcept {
    unregister();
    if (data_) { sys::free_aligned_region(data_, size_); }
    data_ = nullptr;
    size_ = 0;
}

MappedHostBuffer::MappedHostBuffer(std::size_t bytes) {
    if (bytes == 0) { throw std::invalid_argument("MappedHostBuffer size must be nonzero"); }
    void* ptr       = nullptr;
    cudaError_t err = cudaHostAlloc(&ptr, bytes, cudaHostAllocPortable | cudaHostAllocMapped);
    if (err != cudaSuccess) {
        throw std::runtime_error(std::string("cudaHostAlloc(mapped) of ") + std::to_string(bytes) +
                                 " bytes failed: " + cudaGetErrorString(err));
    }
    void* dev = nullptr;
    err       = cudaHostGetDevicePointer(&dev, ptr, 0);
    if (err != cudaSuccess) {
        (void)cudaFreeHost(ptr);
        throw std::runtime_error(std::string("cudaHostGetDevicePointer failed: ") +
                                 cudaGetErrorString(err));
    }
    std::memset(ptr, 0, bytes);
    data_   = ptr;
    device_ = dev;
    size_   = bytes;
}

MappedHostBuffer::~MappedHostBuffer() { release(); }

MappedHostBuffer::MappedHostBuffer(MappedHostBuffer&& other) noexcept
    : data_(std::exchange(other.data_, nullptr)), device_(std::exchange(other.device_, nullptr)),
      size_(std::exchange(other.size_, 0)) {}

MappedHostBuffer& MappedHostBuffer::operator=(MappedHostBuffer&& other) noexcept {
    if (this != &other) {
        release();
        data_   = std::exchange(other.data_, nullptr);
        device_ = std::exchange(other.device_, nullptr);
        size_   = std::exchange(other.size_, 0);
    }
    return *this;
}

void MappedHostBuffer::release() noexcept {
    if (data_) {
        const cudaError_t err = cudaFreeHost(data_);
        if (err != cudaSuccess) {
            spdlog::error("MappedHostBuffer: cudaFreeHost failed: {}", cudaGetErrorString(err));
        }
    }
    data_   = nullptr;
    device_ = nullptr;
    size_   = 0;
}

std::uint64_t mem_available_bytes() { return sys::mem_available_bytes(); }

} // namespace qwengine
