#include "image.hpp"
#include <fpng.h>
#include <mutex>

extern "C" const char* encoder_version(const char*) {
    return "1.0.6 git " BENCH_FPNG_COMMIT;
}

extern "C" long long encode_native(const char* preset, const ImageView* image,
    const unsigned char** data, size_t* size, void** owner) try {
    const auto& source = *image;
    if (source.depth != 8 || (source.color != RGB && source.color != RGBA) ||
        source.width > (1u << 24) || source.height > (1u << 24) ||
        uint64_t(source.width) * source.height > UINT32_MAX) return -2;
    uint32_t flags;
    if (std::strcmp(preset, "default") == 0) flags = 0;
    else if (std::strcmp(preset, "slower") == 0) flags = fpng::FPNG_ENCODE_SLOWER;
    else return -1;
    static std::once_flag initialized;
    std::call_once(initialized, fpng::fpng_init);
    auto start = Clock::now();
    Bytes output;
    if (!fpng::fpng_encode_image_to_memory(source.pixels.data, source.width, source.height,
        source.color == RGB ? 3 : 4, output, flags)) return -1;
    auto ns = elapsed(start);
    auto* buffer = new Bytes(std::move(output));
    *data = buffer->data();
    *size = buffer->size();
    *owner = buffer;
    return ns;
} catch (const std::exception&) {
    return -1;
}

extern "C" void free_native(void* owner) {
    delete static_cast<Bytes*>(owner);
}
