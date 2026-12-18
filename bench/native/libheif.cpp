#include "image.hpp"
#include <libheif/heif.h>
#include <memory>
#include <stdexcept>
#include <string>

static constexpr auto format = HEIC ? heif_compression_HEVC : heif_compression_AV1;

static void check_heif(heif_error error) {
    if (error.code != heif_error_Ok) throw std::runtime_error(error.message);
}

extern "C" const char* encoder_version(const char*) {
    static const std::string version = [] {
        const heif_encoder_descriptor* descriptor = nullptr;
        int count = heif_get_encoder_descriptors(format, HEIC ? "x265" : "aom", &descriptor, 1);
        return std::string("libheif ") + heif_get_version() + " " +
            (count ? heif_encoder_descriptor_get_name(descriptor) : HEIC ? "x265 unavailable" : "AOM unavailable") + " RGB/GBR";
    }();
    return version.c_str();
}

extern "C" long long encode_native(const char* preset, const ImageView* source,
    const unsigned char** data, size_t* size, void** owner) try {
    const auto& im = *source;
    if (im.width > 65536 || im.height > 65536) return -2;
    if (preset[0] < '0' || preset[0] > '9' || preset[1]) return -1;
    auto start = Clock::now();
    const bool gray = im.color == Gray || im.color == GrayAlpha;
    const bool alpha = im.color == GrayAlpha || im.color == RGBA;
    auto context = std::unique_ptr<heif_context, decltype(&heif_context_free)>(heif_context_alloc(), heif_context_free);
    heif_encoder* raw_encoder = nullptr;
    check_heif(heif_context_get_encoder_for_format(context.get(), format, &raw_encoder));
    auto encoder = std::unique_ptr<heif_encoder, decltype(&heif_encoder_release)>(raw_encoder, heif_encoder_release);
    check_heif(heif_encoder_set_lossless(encoder.get(), 1));
    if (HEIC) {
        static const char* const presets[] = {"ultrafast", "superfast", "veryfast", "faster", "fast",
                                              "medium", "slow", "slower", "veryslow", "placebo"};
        // A 16x16 CTU cannot use placebo's transform depth of 4. libheif
        // copies the preset to the alpha encoder but drops x265 overrides.
        const bool small_placebo = preset[0] == '9' && (im.width < 32 || im.height < 32);
        const char* effort = small_placebo && alpha ? "veryslow" : presets[preset[0] - '0'];
        check_heif(heif_encoder_set_parameter_string(encoder.get(), "preset", effort));
        check_heif(heif_encoder_set_parameter_string(encoder.get(), "x265:pools", "none"));
        check_heif(heif_encoder_set_parameter_string(encoder.get(), "x265:frame-threads", "1"));
        if (small_placebo && !alpha) {
            check_heif(heif_encoder_set_parameter_string(encoder.get(), "x265:tu-intra-depth", "3"));
            check_heif(heif_encoder_set_parameter_string(encoder.get(), "x265:tu-inter-depth", "3"));
        }
    } else {
        check_heif(heif_encoder_set_parameter_integer(encoder.get(), "speed", std::stoi(preset)));
        check_heif(heif_encoder_set_parameter_integer(encoder.get(), "threads", 1));
    }
    check_heif(heif_encoder_set_parameter_string(encoder.get(), "chroma", "444"));
    heif_image* raw_image = nullptr;
    check_heif(heif_image_create(im.width, im.height, gray ? heif_colorspace_monochrome : heif_colorspace_RGB,
        gray ? heif_chroma_monochrome : alpha ? heif_chroma_interleaved_RGBA : heif_chroma_interleaved_RGB, &raw_image));
    auto image = std::unique_ptr<heif_image, decltype(&heif_image_release)>(raw_image, heif_image_release);
    const auto channel = gray ? heif_channel_Y : heif_channel_interleaved;
    check_heif(heif_image_add_plane(image.get(), channel, im.width, im.height, 8));
    int stride;
    auto* plane = heif_image_get_plane(image.get(), channel, &stride);
    size_t source_stride = im.pixels.size / im.height;
    if (gray) {
        for (unsigned y = 0; y < im.height; ++y)
            for (unsigned x = 0; x < im.width; ++x)
                plane[size_t(y) * stride + x] = im.pixels.data[y * source_stride + x * (alpha ? 2 : 1)];
        if (alpha) {
            check_heif(heif_image_add_plane(image.get(), heif_channel_Alpha, im.width, im.height, 8));
            plane = heif_image_get_plane(image.get(), heif_channel_Alpha, &stride);
            for (unsigned y = 0; y < im.height; ++y)
                for (unsigned x = 0; x < im.width; ++x)
                    plane[size_t(y) * stride + x] = im.pixels.data[y * source_stride + x * 2 + 1];
        }
    } else {
        for (unsigned y = 0; y < im.height; ++y)
            std::memcpy(plane + size_t(y) * stride, im.pixels.data + y * source_stride, im.width * (alpha ? 4 : 3));
    }
    auto profile = std::unique_ptr<heif_color_profile_nclx, decltype(&heif_nclx_color_profile_free)>(
        heif_nclx_color_profile_alloc(), heif_nclx_color_profile_free);
    profile->color_primaries = heif_color_primaries_unspecified;
    profile->transfer_characteristics = heif_transfer_characteristic_unspecified;
    profile->matrix_coefficients = gray ? heif_matrix_coefficients_ITU_R_BT_601_6 : heif_matrix_coefficients_RGB_GBR;
    profile->full_range_flag = 1;
    check_heif(heif_image_set_nclx_color_profile(image.get(), profile.get()));
    auto options = std::unique_ptr<heif_encoding_options, decltype(&heif_encoding_options_free)>(
        heif_encoding_options_alloc(), heif_encoding_options_free);
    options->output_nclx_profile = profile.get();
    check_heif(heif_context_encode_image(context.get(), image.get(), encoder.get(), options.get(), nullptr));
    auto bytes = std::make_unique<Bytes>();
    heif_writer writer{1, [](heif_context*, const void* buffer, size_t length, void* userdata) {
        auto& result = *static_cast<Bytes*>(userdata);
        const auto* start = static_cast<const unsigned char*>(buffer);
        result.insert(result.end(), start, start + length);
        return heif_error{heif_error_Ok, heif_suberror_Unspecified, "Success"};
    }};
    check_heif(heif_context_write(context.get(), &writer, bytes.get()));
    auto ns = elapsed(start);
    *data = bytes->data();
    *size = bytes->size();
    *owner = bytes.release();
    return ns;
} catch (const std::exception&) {
    return -1;
}

extern "C" void free_native(void* owner) { delete static_cast<Bytes*>(owner); }

extern "C" long long verify_native(const ImageView* source, const unsigned char* data, size_t size) try {
    auto start = Clock::now();
    auto context = std::unique_ptr<heif_context, decltype(&heif_context_free)>(heif_context_alloc(), heif_context_free);
    check_heif(heif_context_read_from_memory_without_copy(context.get(), data, size, nullptr));
    heif_image_handle* raw_handle = nullptr;
    check_heif(heif_context_get_primary_image_handle(context.get(), &raw_handle));
    auto handle = std::unique_ptr<heif_image_handle, decltype(&heif_image_handle_release)>(raw_handle, heif_image_handle_release);
    auto options = std::unique_ptr<heif_decoding_options, decltype(&heif_decoding_options_free)>(
        heif_decoding_options_alloc(), heif_decoding_options_free);
    options->strict_decoding = 1;
    options->num_codec_threads = 1;
    options->output_image_nclx_profile_passthrough = 1;
    heif_image* raw_image = nullptr;
    check_heif(heif_decode_image(handle.get(), &raw_image, heif_colorspace_RGB, heif_chroma_interleaved_RGBA, options.get()));
    auto image = std::unique_ptr<heif_image, decltype(&heif_image_release)>(raw_image, heif_image_release);
    auto ns = elapsed(start);
    if (heif_image_get_width(image.get(), heif_channel_interleaved) != source->width ||
        heif_image_get_height(image.get(), heif_channel_interleaved) != source->height) return -1;
    int stride;
    const auto* actual = heif_image_get_plane_readonly(image.get(), heif_channel_interleaved, &stride);
    for (unsigned y = 0; y < source->height; ++y) {
        const auto* row = actual + size_t(y) * stride;
        const auto* expected = source->pixels.data + size_t(y) * source->width * 4;
        if (!std::memcmp(row, expected, source->width * 4)) continue;
        if (!HEIC) return -1;
        for (unsigned x = 0; x < source->width * 4; x += 4)
            if (row[x + 3] != expected[x + 3] || (expected[x + 3] && std::memcmp(row + x, expected + x, 3))) return -1;
    }
    return ns;
} catch (const std::exception&) {
    return -1;
}
