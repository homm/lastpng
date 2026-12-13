#include "image.hpp"
#include <webp/decode.h>
#include <webp/encode.h>
#include <string>

extern "C" const char* encoder_version(const char*) {
    const unsigned v = WebPGetEncoderVersion();
    static const std::string version = std::to_string(v >> 16) + "." +
        std::to_string((v >> 8) & 255) + "." + std::to_string(v & 255);
    return version.c_str();
}

extern "C" long long encode_native(const char* preset, const ImageView* source,
    const unsigned char** data, size_t* size, void** owner) try {
    const auto& image = *source;
    if (image.width > WEBP_MAX_DIMENSION || image.height > WEBP_MAX_DIMENSION) return -2;
    if (preset[0] < '0' || preset[0] > '9' || preset[1]) return -1;
    auto start = Clock::now();
    WebPConfig config;
    WebPPicture picture;
    if (!WebPConfigInit(&config) || !WebPConfigLosslessPreset(&config, preset[0] - '0') ||
        !WebPPictureInit(&picture)) return -1;
    picture.use_argb = 1;
    picture.width = image.width;
    picture.height = image.height;
    WebPMemoryWriter writer;
    WebPMemoryWriterInit(&writer);
    picture.writer = WebPMemoryWrite;
    picture.custom_ptr = &writer;
    bool imported = image.color == RGB
        ? WebPPictureImportRGB(&picture, image.pixels.data, picture.width * 3)
        : WebPPictureImportRGBA(&picture, image.pixels.data, picture.width * 4);
    bool ok = imported && WebPEncode(&config, &picture);
    auto ns = elapsed(start);
    WebPPictureFree(&picture);
    if (!ok) {
        WebPMemoryWriterClear(&writer);
        return -1;
    }
    *data = writer.mem;
    *owner = writer.mem;
    *size = writer.size;
    return ns;
} catch (const std::exception&) {
    return -1;
}

extern "C" long long verify_native(const ImageView* source, const unsigned char* data, size_t size) try {
    auto start = Clock::now();
    const auto& image = *source;
    WebPBitstreamFeatures features;
    if (WebPGetFeatures(data, size, &features) != VP8_STATUS_OK ||
        features.format != 2 || features.width != int(image.width) ||
        features.height != int(image.height)) return -1;
    Bytes actual(image.pixels.size);
    if (!WebPDecodeRGBAInto(data, size, actual.data(), actual.size(), image.width * 4)) return -1;
    auto ns = elapsed(start);
    for (size_t offset = 0; offset < actual.size(); offset += 4) {
        const auto* expected = image.pixels.data + offset;
        const auto* pixel = actual.data() + offset;
        if (pixel[3] != expected[3] || (expected[3] && std::memcmp(pixel, expected, 3))) return -1;
    }
    return ns;
} catch (const std::exception&) {
    return -1;
}

extern "C" void free_native(void* owner) {
    WebPFree(owner);
}
