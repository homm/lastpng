#include "image.hpp"
#include <wll.h>

extern "C" const char* encoder_version(const char*) {
    return "git " BENCH_WLL_COMMIT;
}

extern "C" long long encode_native(const char* preset, const ImageView* image,
    const unsigned char** data, size_t* size, void** owner) {
    if (image->width > WLL_MAX_DIMENSION || image->height > WLL_MAX_DIMENSION) return -2;
    if (image->depth != 8 || image->color != RGBA) return -1;
    int level;
    if (std::strcmp(preset, "fast") == 0) level = WLL_LEVEL_FAST;
    else if (std::strcmp(preset, "default") == 0) level = WLL_LEVEL_DEFAULT;
    else return -1;

    auto start = Clock::now();
    auto* encoder = wll_encoder_new();
    if (!encoder) return -1;
    unsigned char* output;
    auto status = wll_encoder_set_level(encoder, level);
    if (status == WLL_OK) {
        status = wll_encoder_encode(encoder, image->pixels.data, image->width, image->height,
            image->width * 4, &output, size);
    }
    wll_encoder_free(encoder);
    auto ns = elapsed(start);
    if (status != WLL_OK) return -1;
    *data = output;
    *owner = output;
    return ns;
}

extern "C" void free_native(void* owner) {
    wll_free(owner);
}
