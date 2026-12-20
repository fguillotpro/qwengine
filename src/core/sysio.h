#pragma once

// Thin portability layer for the few OS file/memory calls qwengine makes (Windows port).
// POSIX builds map 1:1 onto open/pread/mmap/madvise; Windows uses the CRT fd table plus
// ReadFile(OVERLAPPED) for positional reads, CreateFileMapping/MapViewOfFile for read-only
// maps and VirtualAlloc for large anonymous regions.
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <string>

namespace qwengine::sys {

// Read-only open. Returns a CRT/POSIX file descriptor, or -1 with errno set.
int open_read(const std::filesystem::path& path);
void close_fd(int fd) noexcept;
// File size in bytes, or -1 with errno set.
std::int64_t file_size(int fd);
// Positional read (does not move a shared file offset). Returns bytes read, 0 at EOF,
// -1 with errno set on error. EINTR is retried internally.
std::int64_t pread(int fd, void* dst, std::size_t bytes, std::uint64_t offset);
// Hint sequential access (no-op where unsupported).
void advise_sequential(int fd, std::uint64_t len) noexcept;
// Hint that a file range is no longer needed in page cache (no-op where unsupported).
void advise_dontneed(int fd, std::uint64_t offset, std::uint64_t len) noexcept;
// Hint that a file range should be asynchronously prefetched into OS page cache (no-op where unsupported).
void advise_willneed(int fd, std::uint64_t offset, std::uint64_t len) noexcept;

// Read-only shared mapping of the first `len` bytes of `fd`. nullptr on failure (errno set).
void* map_read(int fd, std::size_t len);
void unmap(void* addr, std::size_t len) noexcept;
// Random-access hint for a mapping (no-op where unsupported).
void advise_random(void* addr, std::size_t len) noexcept;
// Starts asynchronous page-cache reads of the file pages behind mapped bytes [addr, addr + len)
// (madvise MADV_WILLNEED on the enclosing pages; no-op where unsupported).
void advise_willneed_mapped(const void* addr, std::size_t len) noexcept;
// Fast sampled residency check (Linux mincore): true if >= 90% of sampled pages are already in
// OS page cache (false when cold or unsupported).
bool mapping_mostly_resident(void* addr, std::size_t len) noexcept;

// Anonymous read/write region of `bytes` (a multiple of `align`) starting on an `align`
// boundary; pages are not touched. Throws std::runtime_error on failure.
void* alloc_aligned_region(std::size_t bytes, std::size_t align);
void free_aligned_region(void* addr, std::size_t bytes) noexcept;
// Best-effort transparent-huge-page hint (no-op where unsupported). Returns false on failure.
bool advise_hugepage(void* addr, std::size_t bytes) noexcept;

// Available physical memory in bytes (0 when unknown).
std::uint64_t mem_available_bytes();

// Last OS error as text.
std::string last_error_string();

} // namespace qwengine::sys

#if defined(_MSC_VER) && !defined(__clang__)
#include <xmmintrin.h>
#define QW_PREFETCH(p) _mm_prefetch(reinterpret_cast<const char*>(p), _MM_HINT_NTA)
#else
#define QW_PREFETCH(p) __builtin_prefetch((p), 0, 0)
#endif
