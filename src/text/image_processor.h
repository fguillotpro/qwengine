#pragma once

// Qwen4-VL image decoding and preprocessing (matching HuggingFace Qwen2VLImageProcessor).
// Decodes base64 data URIs (PNG/JPEG/BMP/GIF/TGA via stb_image, WebP via optional libwebp.so.7),
// applies smart_resize(factor=32, 65536..16777216), PIL-compatible bicubic resampling,
// [-1, 1] normalization, and spatial-merge BF16 patch packing.

#include <cstdint>
#include <string_view>
#include <vector>

namespace qwengine::text {

struct ProcessedImage {
    int32_t grid_t = 1;
    int32_t grid_h = 0;  // patches along height (even, multiple of spatial_merge_size=2)
    int32_t grid_w = 0;  // patches along width  (even, multiple of spatial_merge_size=2)
    // Raw IEEE-754 BF16 bits, shape [grid_t * grid_h * grid_w, 1536].
    std::vector<uint16_t> patches_bf16;
    // 64-bit content hash of the encoded image bytes (used for prefix-cache safety).
    uint64_t content_hash = 0;

    [[nodiscard]] int32_t num_patches() const noexcept { return grid_t * grid_h * grid_w; }
    [[nodiscard]] int32_t num_tokens() const noexcept { return (grid_t * grid_h * grid_w) / 4; }
};

struct ImageProcessOptions {
    int32_t min_pixels = 65536;
    int32_t max_pixels = 16777216;
    int32_t patch_size = 16;
    int32_t merge_size = 2;
    int32_t temporal_patch_size = 2;
    std::size_t max_encoded_bytes = 32ULL << 20;  // 32 MiB encoded image limit
};

// Smart resize matching HuggingFace transformers Qwen2VLImageProcessor.smart_resize.
struct ResizedDims {
    int32_t height = 0;
    int32_t width  = 0;
};

[[nodiscard]] ResizedDims smart_resize(int32_t height, int32_t width, int32_t factor = 32,
                                       int32_t min_pixels = 65536,
                                       int32_t max_pixels = 16777216);

// Decodes an image data URI ("data:image/...;base64,...") into Qwen4-VL patches.
// Throws std::invalid_argument on malformed URIs, unsupported formats, or invalid dimensions.
[[nodiscard]] ProcessedImage process_image_url(std::string_view url,
                                               const ImageProcessOptions& options = {});

// Decodes raw encoded image bytes (PNG/JPEG/WebP/BMP/GIF/TGA) into Qwen4-VL patches.
[[nodiscard]] ProcessedImage process_image_bytes(const uint8_t* data, std::size_t size,
                                                 const ImageProcessOptions& options = {});

}  // namespace qwengine::text
