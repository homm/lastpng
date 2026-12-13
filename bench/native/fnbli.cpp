#include "image.hpp"
#include <fNBLI.h>
#include <memory>

extern "C" const char* encoder_version(const char*) {
    return "0.4 git " BENCH_NBLI_COMMIT;
}

extern "C" long long encode_native(const char* preset, const ImageView* source,
    const unsigned char** data, size_t* size, void** owner) try {
    if (source->width > 32000 || source->height > 32000) return -2;
    if (!__builtin_cpu_supports("avx2") || std::strcmp(preset, "default") != 0) return -1;
    uint32_t crc32 = 0;
    auto start = Clock::now();
    auto output = fNBLIcompress(*size, const_cast<unsigned char*>(source->pixels.data),
        source->color == RGB, source->height, source->width, crc32);
    auto ns = elapsed(start);
    if (!output) return -1;
    *data = output;
    *owner = output;
    return ns;
} catch (const std::exception&) {
    return -1;
}

extern "C" long long verify_native(const ImageView* source, const unsigned char* data, size_t size) try {
    auto start = Clock::now();
    if (!__builtin_cpu_supports("avx2") || size < 14 || size % 2) return -1;
    // Match the upstream file reader's padding and provide two-byte alignment.
    std::vector<uint16_t> encoded(size / 2 + 256);
    std::memcpy(encoded.data(), data, size);
    if (encoded[2] != source->height || encoded[3] != source->width) return -1;
    bool rgb;
    uint32_t height, width, crc32;
    std::unique_ptr<unsigned char[]> actual(fNBLIdecompress(
        reinterpret_cast<unsigned char*>(encoded.data()), rgb, height, width, crc32));
    auto ns = elapsed(start);
    if (!actual || width != source->width || height != source->height) return -1;
    for (size_t pixel = 0; pixel < size_t(width) * height; ++pixel) {
        const auto* expected = source->pixels.data + pixel * 4;
        const auto* value = actual.get() + pixel * (rgb ? 3 : 1);
        if (expected[3] != 255) return -1;
        for (size_t channel = 0; channel < 3; ++channel) {
            if (expected[channel] != value[rgb ? channel : 0]) return -1;
        }
    }
    return ns;
} catch (const std::exception&) {
    return -1;
}

extern "C" void free_native(void* owner) {
    delete[] static_cast<uint16_t*>(owner);
}
