#include "lastpng.h"
#include <assert.h>
#include <string.h>

struct output {
    uint8_t bytes[4096];
    size_t len;
};

static int append(void *context, const uint8_t *data, size_t len) {
    struct output *out = context;
    assert(len <= sizeof(out->bytes) - out->len);
    memcpy(out->bytes + out->len, data, len);
    out->len += len;
    return 0;
}

static int reject(void *context, const uint8_t *data, size_t len) {
    (void)data;
    (void)len;
    ++*(int *)context;
    return -1;
}

int main(void) {
    assert(strlen(lastpng_version()) > 0);
    const uint8_t pixels[] = {0, 1, 1, 0};
    const uint8_t palette[] = {20, 40, 60, 80, 100, 120};
    const uint8_t alpha[] = {0};
    lastpng_config config = {
        .width = 2, .height = 2, .color = LASTPNG_INDEXED, .depth = 8, .level = 1,
        .palette = palette, .palette_len = sizeof(palette),
        .transparency = alpha, .transparency_len = sizeof(alpha)
    };
    lastpng_error error;
    lastpng_encoder *enc = lastpng_encoder_from_buffer(&config, pixels, sizeof(pixels), false, &error);
    assert(enc);
    lastpng_output_info info = lastpng_encoder_output_info(enc);
    assert(info.width == 2 && info.height == 2 && info.color == LASTPNG_INDEXED && info.depth == 8);
    struct output png = {0}, chunks = {0};
    assert(lastpng_encoder_write_png(&enc, append, &png, &error) == 0 && !enc);

    {
        const uint8_t *rows[] = {pixels, pixels + 2};
        enc = lastpng_encoder_from_rows(&config, rows, false, &error);
    }
    assert(enc);
    assert(lastpng_encoder_write_image_chunks(&enc, append, &chunks, &error) == 0 && !enc);
    assert(png.len == 33 + chunks.len + 12);
    assert(memcmp(png.bytes + 33, chunks.bytes, chunks.len) == 0);
    assert(memcmp(chunks.bytes + 4, "PLTE", 4) == 0);
    assert(memcmp(chunks.bytes + 4 + 12 + sizeof(palette), "tRNS", 4) == 0);

    config.palette_len = 3;
    assert(!lastpng_encoder_from_buffer(&config, pixels, sizeof(pixels), false, &error));
    assert(strstr(error.message, "palette"));

    const uint8_t rgbx[] = {9, 9, 9, 0};
    config = (lastpng_config){.width = 1, .height = 1, .color = LASTPNG_RGB,
        .depth = 8, .layout = LASTPNG_RGBX, .level = 1, .preserve_color_space = 1};
    enc = lastpng_encoder_from_buffer(&config, rgbx, sizeof(rgbx), false, NULL);
    assert(enc && lastpng_encoder_output_info(enc).color == LASTPNG_RGB);
    int calls = 0;
    assert(lastpng_encoder_write_png(&enc, reject, &calls, &error) == -1);
    assert(!enc && calls == 1 && error.message[0]);
    assert(!lastpng_encoder_from_buffer(&config, rgbx, 3, false, &error) && error.message[0]);
    const uint8_t *bad_rows[] = {NULL};
    assert(!lastpng_encoder_from_rows(&config, bad_rows, false, &error));
    config.preserve_color_space = 0;
    enc = lastpng_encoder_from_buffer(&config, rgbx, sizeof(rgbx), false, NULL);
    assert(enc && lastpng_encoder_output_info(enc).color == LASTPNG_GRAY);
    lastpng_encoder_free(enc);
    lastpng_encoder_free(NULL);
    return 0;
}
