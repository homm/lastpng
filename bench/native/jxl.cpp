#include "image.hpp"
#include <jxl/decode.h>
#include <jxl/encode.h>
#include <memory>
#include <string>

extern "C" const char* encoder_version(const char*) {
    const unsigned v = JxlEncoderVersion();
    static const std::string version = std::to_string(v / 1000000) + "." +
        std::to_string(v / 1000 % 1000) + "." + std::to_string(v % 1000);
    return version.c_str();
}

extern "C" long long encode_native(const char* preset, const ImageView* image,
    const unsigned char** data, size_t* size, void** owner) try {
    const auto& source = *image;
    const bool gray = source.color == Gray || source.color == GrayAlpha;
    const bool alpha = source.color == GrayAlpha || source.color == RGBA;
    const unsigned channels = (gray ? 1 : 3) + (alpha ? 1 : 0);
    int effort;
    if (std::strcmp(preset, "10") == 0) effort = 10;
    else if (std::strcmp(preset, "11") == 0) effort = 11;
    else if (preset[0] >= '1' && preset[0] <= '9' && !preset[1]) effort = preset[0] - '0';
    else return -1;
    auto start = Clock::now();
    std::unique_ptr<JxlEncoder, decltype(&JxlEncoderDestroy)> encoder(JxlEncoderCreate(nullptr), JxlEncoderDestroy);
    if (!encoder) return -1;
    // Without a parallel runner libjxl executes on the calling thread.
    JxlEncoderAllowExpertOptions(encoder.get());
    JxlBasicInfo info;
    JxlEncoderInitBasicInfo(&info);
    info.xsize = source.width;
    info.ysize = source.height;
    info.bits_per_sample = source.depth;
    info.num_color_channels = gray ? 1 : 3;
    info.num_extra_channels = alpha ? 1 : 0;
    info.alpha_bits = alpha ? source.depth : 0;
    info.uses_original_profile = JXL_TRUE;
    if (JxlEncoderSetBasicInfo(encoder.get(), &info) != JXL_ENC_SUCCESS) return -1;
    JxlColorEncoding color;
    JxlColorEncodingSetToSRGB(&color, gray);
    if (JxlEncoderSetColorEncoding(encoder.get(), &color) != JXL_ENC_SUCCESS) return -1;
    auto settings = JxlEncoderFrameSettingsCreate(encoder.get(), nullptr);
    if (!settings || JxlEncoderSetFrameLossless(settings, JXL_TRUE) != JXL_ENC_SUCCESS ||
        JxlEncoderFrameSettingsSetOption(settings, JXL_ENC_FRAME_SETTING_EFFORT, effort) != JXL_ENC_SUCCESS)
        return -1;
    JxlBitDepth bit_depth{JXL_BIT_DEPTH_FROM_CODESTREAM, 0, 0};
    if (JxlEncoderSetFrameBitDepth(settings, &bit_depth) != JXL_ENC_SUCCESS) return -1;
    JxlPixelFormat format{channels, source.depth == 16 ? JXL_TYPE_UINT16 : JXL_TYPE_UINT8, JXL_BIG_ENDIAN, 0};
    if (JxlEncoderAddImageFrame(settings, &format, source.pixels.data, source.pixels.size) != JXL_ENC_SUCCESS)
        return -1;
    JxlEncoderCloseInput(encoder.get());
    auto output = std::make_unique<Bytes>(4096);
    size_t used = 0;
    JxlEncoderStatus status;
    do {
        auto next = output->data() + used;
        size_t available = output->size() - used;
        status = JxlEncoderProcessOutput(encoder.get(), &next, &available);
        used = next - output->data();
        if (status == JXL_ENC_NEED_MORE_OUTPUT) output->resize(output->size() * 2);
    } while (status == JXL_ENC_NEED_MORE_OUTPUT);
    if (status != JXL_ENC_SUCCESS) return -1;
    auto ns = elapsed(start);
    *data = output->data();
    *size = used;
    *owner = output.release();
    return ns;
} catch (const std::exception&) {
    return -1;
}

extern "C" long long verify_native(const ImageView* image, const unsigned char* data, size_t size) try {
    auto start = Clock::now();
    const auto& source = *image;
    std::unique_ptr<JxlDecoder, decltype(&JxlDecoderDestroy)> decoder(JxlDecoderCreate(nullptr), JxlDecoderDestroy);
    if (!decoder || JxlDecoderSubscribeEvents(decoder.get(), JXL_DEC_BASIC_INFO | JXL_DEC_FULL_IMAGE) != JXL_DEC_SUCCESS ||
        JxlDecoderSetInput(decoder.get(), data, size) != JXL_DEC_SUCCESS) return -1;
    JxlDecoderCloseInput(decoder.get());
    if (JxlDecoderProcessInput(decoder.get()) != JXL_DEC_BASIC_INFO) return -1;
    JxlBasicInfo info;
    if (JxlDecoderGetBasicInfo(decoder.get(), &info) != JXL_DEC_SUCCESS ||
        info.xsize != source.width || info.ysize != source.height) return -1;
    if (JxlDecoderProcessInput(decoder.get()) != JXL_DEC_NEED_IMAGE_OUT_BUFFER) return -1;
    JxlPixelFormat format{4, source.depth == 16 ? JXL_TYPE_UINT16 : JXL_TYPE_UINT8, JXL_BIG_ENDIAN, 0};
    Bytes actual(source.pixels.size);
    if (JxlDecoderSetImageOutBuffer(decoder.get(), &format, actual.data(), actual.size()) != JXL_DEC_SUCCESS ||
        JxlDecoderProcessInput(decoder.get()) != JXL_DEC_FULL_IMAGE ||
        JxlDecoderProcessInput(decoder.get()) != JXL_DEC_SUCCESS) return -1;
    auto ns = elapsed(start);
    return std::memcmp(actual.data(), source.pixels.data, actual.size()) == 0 ? ns : -1;
} catch (const std::exception&) {
    return -1;
}

extern "C" void free_native(void* owner) {
    delete static_cast<Bytes*>(owner);
}
