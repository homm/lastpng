#include "image.hpp"
#define QOI_IMPLEMENTATION
#define QOI_NO_STDIO
#include <qoi.h>
#include <cstdlib>
#include <memory>

extern "C" const char* encoder_version(const char*) {
    return "git " BENCH_QOI_COMMIT;
}

extern "C" long long encode_native(const char* preset, const ImageView* image,
    const unsigned char** data, size_t* size, void** owner) try {
    const auto& source = *image;
    if (source.height >= QOI_PIXELS_MAX / source.width) return -2;
    if (std::strcmp(preset, "default") != 0) return -1;
    auto start = Clock::now();
    qoi_desc desc{source.width, source.height,
        static_cast<unsigned char>(source.color == RGB ? 3 : 4), QOI_SRGB};
    int length;
    void* output = qoi_encode(source.pixels.data, &desc, &length);
    auto ns = elapsed(start);
    if (!output) return -1;
    *data = static_cast<unsigned char*>(output);
    *size = length;
    *owner = output;
    return ns;
} catch (const std::exception&) {
    return -1;
}

extern "C" long long verify_native(const ImageView* image, const unsigned char* data, size_t size) try {
    auto start = Clock::now();
    const auto& source = *image;
    if (size > INT32_MAX) return -1;
    qoi_desc desc;
    std::unique_ptr<void, decltype(&std::free)> actual(qoi_decode(data, int(size), &desc, 4), std::free);
    auto ns = elapsed(start);
    if (!actual || desc.width != source.width || desc.height != source.height) return -1;
    return std::memcmp(actual.get(), source.pixels.data, source.pixels.size) == 0 ? ns : -1;
} catch (const std::exception&) {
    return -1;
}

extern "C" void free_native(void* owner) {
    std::free(owner);
}
