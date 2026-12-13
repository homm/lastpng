#include "image.hpp"
#include <libiz.h>
#include <memory>

// Initialize shared tables before any worker enters the codec.
__attribute__((constructor)) static void initialize_tables() {
    IZ::initDecodeTable();
}

extern "C" const char* encoder_version(const char*) {
    return BENCH_IMAGEZERO_VERSION " git " BENCH_IMAGEZERO_COMMIT;
}

extern "C" long long encode_native(const char*, const ImageView* source,
    const unsigned char** data, size_t* size, void** owner) try {
    unsigned width = source->width, height = source->height;
    if (width > 16384 || height > 16384) return -2;
    IZ::Image<> image;
    image.setWidth(width);
    image.setHeight(height);
    image.setSamplesPerLine(width * 3);
    image.setData(const_cast<unsigned char*>(source->pixels.data));
    auto start = Clock::now();
    // The upstream CLI uses this bound, including padding for the bit coder.
    auto output = std::unique_ptr<unsigned char[]>(new unsigned char[size_t(width) * height * 4 + 33]);
    auto end = IZ::encodeImage(image, output.get());
    auto ns = elapsed(start);
    *size = end - output.get();
    *data = output.get();
    *owner = output.release();
    return ns;
} catch (const std::exception&) {
    return -1;
}

extern "C" long long verify_native(const ImageView* source, const unsigned char* data, size_t size) try {
    auto start = Clock::now();
    if (size < 4) return -1;
    unsigned width = source->width, height = source->height;
    IZ::Image<> image;
    IZ::decodeImageSize(image, data);
    if (image.width() != int(width) || image.height() != int(height)) return -1;
    Bytes actual(size_t(width) * height * 3);
    image.setData(actual.data());
    IZ::decodeImage(image, data);
    auto ns = elapsed(start);
    for (size_t pixel = 0; pixel < size_t(width) * height; ++pixel) {
        const auto* expected = source->pixels.data + pixel * 4;
        if (expected[3] != 255 || std::memcmp(actual.data() + pixel * 3, expected, 3)) return -1;
    }
    return ns;
} catch (const std::exception&) {
    return -1;
}

extern "C" void free_native(void* owner) {
    delete[] static_cast<unsigned char*>(owner);
}
