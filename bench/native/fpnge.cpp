#include "image.hpp"
#include <fpnge.h>
#include <memory>

extern "C" const char* encoder_version(const char*) {
    return "git " BENCH_FPNGE_COMMIT;
}

extern "C" long long encode_native(const char* preset, const ImageView* image,
    const unsigned char** data, size_t* size, void** owner) try {
    if (preset[0] < '1' || preset[0] > '5' || preset[1]) return -1;
    size_t channels;
    switch (image->color) {
        case Gray: channels = 1; break;
        case GrayAlpha: channels = 2; break;
        case RGB: channels = 3; break;
        case RGBA: channels = 4; break;
        default: return -2;
    }
    auto start = Clock::now();
    FPNGEOptions options;
    FPNGEFillOptions(&options, preset[0] - '0', FPNGE_CICP_NONE);
    size_t sample = image->depth / 8;
    size_t capacity = FPNGEOutputAllocSize(sample, channels, image->width, image->height, &options);
    if (!capacity) return -2;
    std::unique_ptr<unsigned char[]> output(new unsigned char[capacity]);
    *size = FPNGEEncode(sample, channels, image->pixels.data, image->width,
        image->width * channels * sample, image->height, output.get(), capacity, &options);
    auto ns = elapsed(start);
    if (!*size) return -1;
    *data = output.get();
    *owner = output.release();
    return ns;
} catch (const std::exception&) {
    return -1;
}

extern "C" void free_native(void* owner) {
    delete[] static_cast<unsigned char*>(owner);
}
