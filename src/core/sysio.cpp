#include "core/sysio.h"

#include <cerrno>
#include <cstring>
#include <stdexcept>
#include <string>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#include <fcntl.h>
#include <io.h>
#include <sys/stat.h>
#else
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <fstream>
#endif

namespace qwengine::sys {

#if defined(_WIN32)

namespace {
HANDLE os_handle(int fd) { return reinterpret_cast<HANDLE>(_get_osfhandle(fd)); }

void set_errno_from_win32(DWORD e) {
    switch (e) {
    case ERROR_FILE_NOT_FOUND:
    case ERROR_PATH_NOT_FOUND: errno = ENOENT; break;
    case ERROR_ACCESS_DENIED: errno = EACCES; break;
    case ERROR_NOT_ENOUGH_MEMORY:
    case ERROR_COMMITMENT_LIMIT:
    case ERROR_OUTOFMEMORY: errno = ENOMEM; break;
    default: errno = EIO; break;
    }
}
} // namespace

int open_read(const std::filesystem::path& path) {
    int fd = -1;
    const errno_t err = _wsopen_s(&fd, path.c_str(), _O_RDONLY | _O_BINARY | _O_NOINHERIT,
                                  _SH_DENYNO, _S_IREAD);
    if (err != 0) {
        errno = err;
        return -1;
    }
    return fd;
}

void close_fd(int fd) noexcept {
    if (fd >= 0) { (void)_close(fd); }
}

std::int64_t file_size(int fd) {
    struct _stat64 st {};
    if (_fstat64(fd, &st) != 0) { return -1; }
    return static_cast<std::int64_t>(st.st_size);
}

std::int64_t pread(int fd, void* dst, std::size_t bytes, std::uint64_t offset) {
    const HANDLE h = os_handle(fd);
    if (h == INVALID_HANDLE_VALUE) {
        errno = EBADF;
        return -1;
    }
    const DWORD want = static_cast<DWORD>(bytes > (1u << 30) ? (1u << 30) : bytes);
    OVERLAPPED ov{};
    ov.Offset     = static_cast<DWORD>(offset & 0xffffffffull);
    ov.OffsetHigh = static_cast<DWORD>(offset >> 32);
    DWORD got     = 0;
    if (!ReadFile(h, dst, want, &got, &ov)) {
        const DWORD e = GetLastError();
        if (e == ERROR_HANDLE_EOF) { return 0; }
        set_errno_from_win32(e);
        return -1;
    }
    return static_cast<std::int64_t>(got);
}

void advise_sequential(int, std::uint64_t) noexcept {}

void advise_dontneed(int, std::uint64_t, std::uint64_t) noexcept {}

void* map_read(int fd, std::size_t len) {
    const HANDLE h = os_handle(fd);
    if (h == INVALID_HANDLE_VALUE) {
        errno = EBADF;
        return nullptr;
    }
    HANDLE mapping = CreateFileMappingW(h, nullptr, PAGE_READONLY, 0, 0, nullptr);
    if (!mapping) {
        set_errno_from_win32(GetLastError());
        return nullptr;
    }
    void* addr = MapViewOfFile(mapping, FILE_MAP_READ, 0, 0, len);
    const DWORD e = addr ? 0 : GetLastError();
    CloseHandle(mapping); // the view keeps the section alive
    if (!addr) {
        SetLastError(e);
        set_errno_from_win32(e);
        return nullptr;
    }
    return addr;
}

void unmap(void* addr, std::size_t) noexcept {
    if (addr) { (void)UnmapViewOfFile(addr); }
}

void advise_random(void*, std::size_t) noexcept {}

void* alloc_aligned_region(std::size_t bytes, std::size_t align) {
    // Reserve an oversized range to find an aligned address, release it and claim exactly
    // the aligned part (VirtualFree cannot trim a reservation). Retry if another thread wins.
    for (int attempt = 0; attempt < 16; ++attempt) {
        void* probe = VirtualAlloc(nullptr, bytes + align, MEM_RESERVE, PAGE_NOACCESS);
        if (!probe) { break; }
        const auto base    = reinterpret_cast<std::uintptr_t>(probe);
        const auto aligned = (base + align - 1) & ~(std::uintptr_t(align) - 1);
        VirtualFree(probe, 0, MEM_RELEASE);
        void* p = VirtualAlloc(reinterpret_cast<void*>(aligned), bytes, MEM_RESERVE | MEM_COMMIT,
                               PAGE_READWRITE);
        if (p) { return p; }
    }
    // Fall back to VirtualAlloc's own 64 KiB alignment only if the caller allows it.
    if (align <= 65536) {
        void* p = VirtualAlloc(nullptr, bytes, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
        if (p) { return p; }
    }
    throw std::runtime_error("VirtualAlloc of " + std::to_string(bytes) +
                             " bytes failed: " + last_error_string());
}

void free_aligned_region(void* addr, std::size_t) noexcept {
    if (addr) { VirtualFree(addr, 0, MEM_RELEASE); }
}

bool advise_hugepage(void*, std::size_t) noexcept { return true; }

std::uint64_t mem_available_bytes() {
    MEMORYSTATUSEX ms{};
    ms.dwLength = sizeof(ms);
    if (!GlobalMemoryStatusEx(&ms)) { return 0; }
    return static_cast<std::uint64_t>(ms.ullAvailPhys);
}

std::string last_error_string() {
    const DWORD e = GetLastError();
    if (e == 0) { return std::strerror(errno); }
    char buf[512] = {};
    const DWORD n = FormatMessageA(FORMAT_MESSAGE_FROM_SYSTEM | FORMAT_MESSAGE_IGNORE_INSERTS,
                                   nullptr, e, 0, buf, sizeof(buf), nullptr);
    std::string s(buf, n);
    while (!s.empty() && (s.back() == '\n' || s.back() == '\r' || s.back() == ' ')) { s.pop_back(); }
    return s + " (error " + std::to_string(e) + ")";
}

#else // POSIX

int open_read(const std::filesystem::path& path) { return ::open(path.c_str(), O_RDONLY | O_CLOEXEC); }

void close_fd(int fd) noexcept {
    if (fd >= 0) { (void)::close(fd); }
}

std::int64_t file_size(int fd) {
    struct stat st {};
    if (::fstat(fd, &st) != 0) { return -1; }
    return static_cast<std::int64_t>(st.st_size);
}

std::int64_t pread(int fd, void* dst, std::size_t bytes, std::uint64_t offset) {
    for (;;) {
        const ssize_t n = ::pread(fd, dst, bytes, static_cast<off_t>(offset));
        if (n < 0 && errno == EINTR) { continue; }
        return static_cast<std::int64_t>(n);
    }
}

void advise_sequential(int fd, std::uint64_t len) noexcept {
    (void)::posix_fadvise(fd, 0, static_cast<off_t>(len), POSIX_FADV_SEQUENTIAL);
}

void advise_dontneed(int fd, std::uint64_t offset, std::uint64_t len) noexcept {
    (void)::posix_fadvise(fd, static_cast<off_t>(offset), static_cast<off_t>(len),
                          POSIX_FADV_DONTNEED);
}

void* map_read(int fd, std::size_t len) {
    void* addr = ::mmap(nullptr, len, PROT_READ, MAP_SHARED, fd, 0);
    return addr == MAP_FAILED ? nullptr : addr;
}

void unmap(void* addr, std::size_t len) noexcept {
    if (addr) { ::munmap(addr, len); }
}

void advise_random(void* addr, std::size_t len) noexcept { (void)::madvise(addr, len, MADV_RANDOM); }

void* alloc_aligned_region(std::size_t bytes, std::size_t align) {
    const std::size_t span = bytes + align;
    void* raw = ::mmap(nullptr, span, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE,
                       -1, 0);
    if (raw == MAP_FAILED) {
        throw std::runtime_error("mmap of " + std::to_string(span) + " bytes failed: " +
                                 std::strerror(errno));
    }
    const auto base    = reinterpret_cast<std::uintptr_t>(raw);
    const auto aligned = (base + align - 1) & ~(std::uintptr_t(align) - 1);
    const std::size_t head = aligned - base;
    const std::size_t tail = span - head - bytes;
    if (head) { ::munmap(raw, head); }
    if (tail) { ::munmap(reinterpret_cast<void*>(aligned + bytes), tail); }
    return reinterpret_cast<void*>(aligned);
}

void free_aligned_region(void* addr, std::size_t bytes) noexcept {
    if (addr) { ::munmap(addr, bytes); }
}

bool advise_hugepage(void* addr, std::size_t bytes) noexcept {
    return ::madvise(addr, bytes, MADV_HUGEPAGE) == 0;
}

std::uint64_t mem_available_bytes() {
    std::ifstream in("/proc/meminfo");
    std::string key;
    std::uint64_t kb = 0;
    std::string unit;
    while (in >> key >> kb) {
        std::getline(in, unit);
        if (key == "MemAvailable:") { return kb * 1024ull; }
    }
    return 0;
}

std::string last_error_string() { return std::strerror(errno); }

#endif

} // namespace qwengine::sys
