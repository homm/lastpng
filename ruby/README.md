# LastPNG for Ruby

Ruby bindings for [LastPNG](https://github.com/homm/lastpng), a lossless PNG encoder written in Rust. It is up to 16 times faster than `libpng` with `zlib`, with comparable output sizes.

LastPNG automatically chooses the palette, bit depth and color type to save space. Output is standard PNG; visible colors and transparency are preserved. RGB values in fully transparent pixels may change.

The gem has three layers:

- `LastPNG.encode` compresses raw pixel buffers.
- `LastPNG::Vips` compresses `Vips::Image` objects, with ICC, EXIF, XMP, PNG text and resolution metadata.
- `lastpng/image_processing` sends PNG output from `ImageProcessing::Vips` through LastPNG. This covers Active Storage variants, Shrine and CarrierWave.

LastPNG releases the GVL while libvips decodes and resizes the image and while it compresses it. Puma and Sidekiq threads keep running during that work. An encode in progress cannot be interrupted: `Timeout`, `Thread#kill` and Ctrl-C take effect after it returns.

## Installation

```ruby
gem "lastpng"
```

To use an unreleased version, install it from git. This builds from source:

```ruby
gem "lastpng", github: "homm/lastpng"
```

Requires Ruby 3.2 or newer. Precompiled gems are published for Linux (glibc and musl, x86_64 and aarch64), macOS and Windows. On other platforms, installing builds from source and needs Rust 1.88+ and a C compiler.

`ruby-vips` and `image_processing` are optional. Add them yourself if you use those integrations.

## Rails and Active Storage

Active Storage uses libvips by default. Load the integration once, for example in `config/initializers/lastpng.rb`:

```ruby
require "lastpng/image_processing"

LastPNG::ImageProcessing.level = 3 # 1 (fastest) to 6 (smallest); default 3
```

All PNG variants now use LastPNG:

```ruby
user.avatar.variant(resize_to_limit: [256, 256], format: :png)
```

Each variant can override the level, or opt out:

```ruby
user.avatar.variant(resize_to_limit: [256, 256], format: :png, saver: { lastpng: { level: 6 } })
user.avatar.variant(resize_to_limit: [256, 256], format: :png, saver: { lastpng: false })
```

## image_processing

```ruby
require "lastpng/image_processing"

ImageProcessing::Vips
  .source("photo.jpg")
  .resize_to_limit(800, 800)
  .convert("png")
  .call(destination: "photo.png")
```

PNG output is detected from `convert("png")`, `saver: :png` or a `.png` destination. Works with image_processing 1.12+ and 2.x.

Saver options:

| Option | Effect |
|---|---|
| `lastpng: false` | Use libvips' `pngsave` for this call. |
| `lastpng: 5` or `lastpng: { level: 5 }` | Compression level for this call. |
| `lastpng: { metadata: :icc }` | Metadata to keep: `true`/`:all`, `false`/`:none`, or `:icc`, `:exif`, `:xmp`, `:other` (PNG text) and arrays of them. |
| `strip: true`, `keep:` | Same meaning as in libvips: an explicit `keep:` wins over `strip:`. |
| `compression:`, `effort:`, `filter:`, `quality:`, `interlace: false` | Accepted and ignored. LastPNG picks its own filters. |
| Options meant for other formats (`lossless:`, `optimize_coding:`, ...) | Ignored, as image_processing drops them for PNG. With an explicit `saver: :png` they go to libvips. |

An invalid `lastpng:` value raises `ArgumentError`.

libvips' `pngsave` still handles the cases LastPNG does not cover:

- Options LastPNG does not implement: `palette:` (lossy quantization), `bitdepth:`, `dither:`, `interlace: true`, `profile:`, and anything unrecognized.
- Images that need conversion first: CMYK, Lab, float, signed, more than four bands, or 16-bit images not tagged `rgb16`/`grey16`.
- Destinations with a libvips option string, such as `out.png[compression=9]`.

Set `LastPNG::ImageProcessing.enabled = false` to turn LastPNG off globally.

Metadata follows libvips' `pngsave`:

- EXIF is kept, but its orientation and pixel-dimension fields are rewritten to describe the written pixels. After autorotation the orientation becomes 1, so viewers do not rotate the image a second time. Invalid EXIF is dropped.
- An ICC profile is dropped when its colour space does not match the output, for example an sRGB profile left on an image after `colourspace(:b_w)`.
- PNG text (`png-comment-N-Key` fields) is written as `tEXt`, or `iTXt` for text that is not Latin-1.

The whole image is buffered: libvips' uncompressed pixels, a Ruby copy of them, and the compressed PNG are in memory at once. That is about twice the uncompressed size plus the PNG, where `pngsave` streams rows. This matters for very large images, not for typical variants.

## ruby-vips

```ruby
require "lastpng/vips"

image = Vips::Image.thumbnail("photo.jpg", 1024)
png = LastPNG::Vips.encode(image, level: 4) # => String, or nil if unsupported
LastPNG::Vips.write(image, "photo.png")     # => true, or false if unsupported
```

## Raw pixels

```ruby
require "lastpng"

png = LastPNG.encode(pixels, width: 640, height: 480, color: :rgba)
LastPNG.write("out.png", pixels, width: 640, height: 480, color: :rgb, level: :high)
```

| Option | Values |
|---|---|
| `color` | `:gray`, `:rgb`, `:indexed`, `:gray_alpha`, `:rgba` |
| `depth` | `1`, `2`, `4`, `8` (default), `16` |
| `layout` | `:packed` (default, PNG sample packing), `:rgbx`, `:lxxa`, `:bilevel8`, `:gray16_le` |
| `byte_order` | `:big` (default), `:little` or `:native`, for packed 16-bit samples |
| `level` | `1`–`6` or `:fastest`, `:fast`, `:balanced` (default), `:high`, `:higher`, `:max_effort` |
| `palette`, `transparency` | PLTE and tRNS payloads |
| `chunks` | one `[type, data]` ancillary chunk or an array of them, written before the image data. `bKGD`, `hIST`, `sBIT` and `tRNS` are rejected, because they depend on the colour type LastPNG chooses. Examples: `LastPNG.icc_chunk(profile)`, `LastPNG.exif_chunk(exif)`, `LastPNG.xmp_chunk(xmp)`, `LastPNG.phys_chunk(ppm)`, `LastPNG.text_chunk(key, text)` |
| `preserve_color_space` | keep grayscale input grayscale and RGB input RGB. Turned on automatically when `chunks` includes `iCCP` |

`LastPNG.encode_with_info` also returns the representation LastPNG chose (`width`, `height`, `color`, `depth`). Errors raise `LastPNG::Error`.

While encoding, a mutable `pixels` string is locked: modifying it from another thread raises `RuntimeError`. A string another thread already holds locked, such as one being encoded or filled by `IO#read`, is copied first instead. Frozen strings are read in place, so freezing a buffer shared between threads avoids both the lock and the copy.

## Development

```sh
cd ruby
bundle install
bundle exec rake test     # copies the crate into ext/lastpng/vendor, compiles, tests
bundle exec rake build    # source gem in pkg/
```

The extension uses [magnus](https://github.com/matsadler/magnus) and [rb-sys](https://github.com/oxidize-rb/rb-sys). It calls the Rust crate directly, not the C API. `rake vendor` copies the repository crate into `ext/lastpng/vendor/lastpng` so the gem builds on its own. Precompiled gems are built by the `Ruby` GitHub workflow with `rb-sys-dock`.

To test against image_processing 1.x, set `IMAGE_PROCESSING_VERSION="~> 1.14"` before running `bundle update image_processing`.
