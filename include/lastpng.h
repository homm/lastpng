#ifndef LASTPNG_H
#define LASTPNG_H

#include <stddef.h>
#include <stdbool.h>
#include <stdint.h>

/* Increment on incompatible C ABI changes. */
#define LASTPNG_ABI_VERSION 2

#ifdef __cplusplus
extern "C" {
#endif

typedef struct lastpng_encoder lastpng_encoder;

/* Library release version. The returned string is owned by the library. */
const char *lastpng_version(void);

enum {
    LASTPNG_GRAY = 0, LASTPNG_RGB = 2, LASTPNG_INDEXED = 3,
    LASTPNG_GRAY_ALPHA = 4, LASTPNG_RGBA = 6
};
enum {
    LASTPNG_PACKED = 0, LASTPNG_RGBX = 1, LASTPNG_LXXA = 2,
    LASTPNG_BILEVEL8 = 3, /* Gray, depth 1: one byte per pixel, nonzero is white. */
    LASTPNG_GRAY16_LE = 4 /* Gray, depth 16: little-endian samples. */
};

typedef struct {
    uint32_t width, height;
    uint8_t color, depth, layout, level; /* PNG color/depth, LastPNG layout, level 1..6 */
    uint8_t preserve_color_space;       /* 1 to retain the input ICC color family, else 0 */
    const uint8_t *palette;             /* PLTE payload (RGB triples) */
    size_t palette_len;
    const uint8_t *transparency;        /* tRNS payload in PNG byte order */
    size_t transparency_len;
} lastpng_config;

typedef struct {
    uint32_t width, height;
    uint8_t color, depth;
} lastpng_output_info;

/* Optional caller-owned diagnostic, NUL-terminated on failure. */
typedef struct { char message[256]; } lastpng_error;

/* Constructors return NULL on failure. Keep pixel, palette and transparency
 * bytes readable and unchanged until write or free returns. Use zero lengths
 * for absent payloads. The config and row pointer array may be discarded
 * immediately. Use one handle from one caller at a time. */

/* Supply a contiguous buffer of pixels_len bytes, ordered top to bottom.
 * Set exact to true to preserve the colors of fully transparent pixels
 * or false to let LastPNG change them for better compression. */
lastpng_encoder *lastpng_encoder_from_buffer(const lastpng_config *config,
    const uint8_t *pixels, size_t pixels_len, bool exact, lastpng_error *error);

/* Supply height addresses in top-to-bottom order. Each points to at least one
 * complete row. Packed samples use PNG bit order and big-endian 16-bit values.
 * RGBX and LXXA use four bytes per pixel, with padding ignored.
 * Set exact to true to preserve the colors of fully transparent pixels
 * or false to let LastPNG change them for better compression. */
lastpng_encoder *lastpng_encoder_from_rows(const lastpng_config *config,
    const uint8_t *const *rows, bool exact, lastpng_error *error);

/* Pass a live encoder. The returned IHDR fields are available before writing.
 * Compression, filter method and interlace method are all zero. */
lastpng_output_info lastpng_encoder_output_info(const lastpng_encoder *encoder);

/* Return zero after accepting all bytes, nonzero on error. Data is valid only
 * during the callback. Return normally, including on language-level exceptions. */
typedef int (*lastpng_write_fn)(void *context, const uint8_t *data, size_t len);

/* Both writes consume *encoder and set it to NULL, even on write failure.
 * Return zero on success or -1 on failure. A failed destination may contain
 * partial output. Free an unwritten encoder with lastpng_encoder_free. */
int lastpng_encoder_write_png(lastpng_encoder **encoder, lastpng_write_fn write,
    void *context, lastpng_error *error);
/* Emits optional PLTE, optional tRNS, then consecutive framed IDAT chunks. */
int lastpng_encoder_write_image_chunks(lastpng_encoder **encoder, lastpng_write_fn write,
    void *context, lastpng_error *error);
void lastpng_encoder_free(lastpng_encoder *encoder); /* NULL is accepted. */

#ifdef __cplusplus
}
#endif
#endif
