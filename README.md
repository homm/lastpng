LastPNG is a high-performance optimizing lossless PNG encoder in Rust, with six compression levels, a C API, and a Pillow plugin. It encodes 22 times faster than `libpng` with `zlib` at its default compression level of 6 and 14 times faster than Rust's `png` crate at its default `balanced` preset, while producing files about 2.5% smaller. The fastest preset achieves a throughput of 6 GB/s on a single Apple M4 Pro core, with an 8.3:1 compression ratio. [See the full benchmark results below.](#encoding-benchmarks)

LastPNG automatically chooses the palette, bit depth, and color type to save space. Alpha and visible colors are preserved.

| Preset | Rust level | When to use it |
|---:|---|---|
| 1 | `Ultrafast` | 3.9 times faster than QOI (another image format), with the same output size on QOI's own benchmark corpus. |
| 2 | `Fast` | Smaller average output size than Rust's `png` crate and than `libpng` and `libspng` with `zlib-ng`, all at their slowest presets. Still 8 times faster than `libpng` with `zlib` at its fastest compression level of 1. |
| 3 | `Balance` | Nearly the same output size as OxiPNG at level 0, but 4.5 times faster. |
| 4 | `High` | Files 4% smaller than `Balance`, taking 3.7 times longer to encode. |
| 5 | `Extra` | Files 3% smaller than `High`, taking 3.3 times longer to encode. |
| 6 | `MaxEffort` | Output size on par with OxiPNG using Zopfli at level 4, but 20 times faster. |

## Why LastPNG is so fast

Much of LastPNG’s speed comes from careful tuning of all six compression levels. Autonomous coding agents tested a wide range of compression techniques in different combinations to find the best balance between speed and file size for each level.

LastPNG uses its own encoder for DEFLATE, the compression method used in PNG. This made it possible to tune the search for repeated data at each level. For example, at levels 2–6, the encoder checks for a match at the same position in the previous row. At levels 5 and 6, it also checks one pixel back.

To minimize file size, an encoder can apply a different filter to each PNG row before DEFLATE compression. Many PNG optimizers compress the same data several times with different combinations of filters. Level 6 (`MaxEffort`) solves the same problem with a small neural network built into the library. The network chooses a filter for the current row based on the encoder’s state and statistics from upcoming rows.

To use custom weights for the network without rebuilding the library, set the `LASTPNG_MAX_EFFORT_MODEL` environment variable to the path of an exported `.f32le` file.

## Encoding benchmarks

The **Practical frontier** consists of Pareto-optimal presets that reduce file size by at least 1% per doubling of total encoding time. Candidates are considered from fastest to slowest, with each compared against the last retained preset. **time, s** is the total encoding time across all images. **size, MB** is the total output size in decimal megabytes.

### Competing PNG libraries

The benchmark measures in-memory PNG encoding on an Apple M4 Pro using a [1 GB test corpus](corpus/) of 4,079 images. Each encoded image is decoded and verified against the original.

- LastPNG 0.4.3. This library.
- Rust's `png` crate 0.18.1.
- `libpng` 1.6.59 built with `zlib` 1.4. Preset 6 selects zlib compression level 6.
- `libpng` 1.6.59 built with `zlib-ng` 2.3.3 for DEFLATE compression.
- `libspng` 0.7.4 built with `miniz` 3.1.2.
- `libspng` 0.7.4 built with `zlib-ng` 2.3.3.
- OxiPNG 10.2.1, a Rust PNG optimizer called through its raw-image API.
- OxiPNG 10.2.1 using Zopfli for DEFLATE compression.
- OptiPNG 7.9.1, a long-established PNG optimizer and the original basis for OxiPNG.
- ZopfliPNG 1.0.3, Google's PNG optimizer built around Zopfli compression.

<img src="docs/m4pro-default.png"/>

On this corpus, LastPNG level 1 is 2.3 times faster than Rust's `png` fastest preset and produces files that are 10% smaller. Level 2 produces smaller average output size than Rust's `png` crate and than `libpng` and `libspng` with `zlib-ng`, all at their slowest presets.

Practical frontier:

| Encoder | Preset | time, s | size, MB |
| ------- | ------ | ------: | -------: |
| LastPNG | 1      |    1.80 |     1269 |
| LastPNG | 2      |    6.54 |    878.6 |
| LastPNG | 3      |    20.7 |    826.6 |
| LastPNG | 4      |    74.2 |    793.8 |
| LastPNG | 5      |     248 |    769.8 |
| LastPNG | 6      |    1015 |    749.9 |

For offline encoding, where minimizing file size matters more than encoding speed, the following chart compares LastPNG levels 4–6 with dedicated PNG optimizers.

<img src="docs/m4pro-default-heavy.png"/>

LastPNG level 6 produces smaller files than the best PNG optimizers in this comparison while encoding 10 to 20 times faster.

The table compares LastPNG levels 4–6 with the highest compression preset shown for each optimizer.

<!--
uv run ./benchmark.py m4pro-default.sqlite --table --encoder lastpng:4,5,6 oxipng:6 oxipng-zopfli:4 optipng:2 zopflipng:default
-->

| Encoder       | Preset  | time, s | size, MB |
| ------------- | ------- | ------: | -------: |
| OptiPNG       | 2       |    2644 |    803.0 |
| LastPNG       | 4       |    74.2 |    793.8 |
| LastPNG       | 5       |     248 |    769.8 |
| ZopfliPNG     | default |   14297 |    759.0 |
| OxiPNG        | 6       |   10408 |    755.8 |
| OxiPNG+Zopfli | 4       |   20873 |    751.1 |
| LastPNG       | 6       |    1015 |    749.9 |

### QOI image corpus

<details>
<summary>Apple M4 Pro results on the QOI benchmark suite</summary>

The comparison covers 2,847 images from the [QOI benchmark suite](https://qoiformat.org/benchmark/) supported by all encoders shown. Only 14 images (0.5%) also appear in the main LastPNG corpus. Together they account for 40.3 MB (3.5%) of the input PNG files by size.

<img src="docs/m4pro-qoi-benchmark.png"/>

LastPNG level 1 encodes these images 3.9 times faster than the reference QOI encoder, with less than 0.2% difference in total size. Level 2 produces 18% smaller files than QOI and takes 6.15 seconds, compared with 4.67 seconds for QOI.

Practical frontier:

| Encoder  | Preset | time, s | size, MB |
| -------- | ------ | ------: | -------: |
| LastPNG  | 1      |    1.24 |     1345 |
| rust-png | fast   |    4.56 |     1276 |
| LastPNG  | 2      |    6.15 |     1107 |
| LastPNG  | 3      |    23.4 |     1058 |
| LastPNG  | 4      |    79.5 |     1015 |
| LastPNG  | 5      |     271 |    993.9 |
| LastPNG  | 6      |     805 |    976.0 |

</details>

### AMD EPYC 9R45 CPU

<details>
<summary>AWS EC2 C8a results on the LastPNG and Imazen corpora</summary>

The first comparison uses the same 4,079 images as the Apple M4 Pro benchmark.

<img src="docs/ec2.c8a-default.png"/>

LastPNG level 2 is about 20 times faster than `libpng` with `zlib` at level 6 and 14 times faster than Rust's `png` crate at its `balanced` preset. Its output is 4.1% and 2.8% smaller, respectively.

Practical frontier:

| Encoder  | Preset | time, s | size, MB |
| -------- | ------ | ------: | -------: |
| LastPNG  | 1      |    2.76 |     1269 |
| rust-png | fast   |    6.70 |     1167 |
| LastPNG  | 2      |    8.37 |    878.6 |
| LastPNG  | 3      |    27.8 |    826.6 |
| LastPNG  | 4      |    96.8 |    793.8 |
| LastPNG  | 5      |     316 |    769.8 |
| LastPNG  | 6      |    1136 |    749.9 |

The second comparison covers 2,233 images from the [Imazen codec corpus](https://github.com/imazen/codec-corpus). It includes many photographs and other images more commonly stored in lossy formats, so it represents a less typical workload for PNG.

<img src="docs/ec2.c8a-imazen-26.png"/>

Practical frontier:

| Encoder  | Preset | time, s | size, MB |
| -------- | ------ | ------: | -------: |
| LastPNG  | 1      |    22.5 |    19959 |
| rust-png | fast   |    62.6 |    18160 |
| LastPNG  | 2      |     101 |    15284 |
| LastPNG  | 3      |     408 |    14731 |
| OxiPNG   | 0      |     847 |    14538 |
| LastPNG  | 4      |    1333 |    14249 |

</details>

### Other lossless image formats

<details>
<summary>Comparison with WebP, QOI, JPEG XL and AVIF</summary>

This comparison shows where PNG remains competitive when the output format is unrestricted, both in encoding speed and in file size.

The benchmark measures in-memory encoding on an Apple M4 Pro using the 4,035 images from the [main corpus](corpus/) supported by all five formats.

- LastPNG 0.4.3. This library.
- `libwebp` 1.6.0 in lossless mode, using presets equivalent to `cwebp -z N`.
- QOI, the reference Quite OK Image encoder (commit `ffb2d2c`).
- `libjxl` 0.13.0 in lossless JPEG XL mode, preserving the original color space and sample depth.
- `jixel` 0.5.14, a single-threaded Rust encoder for lossless JPEG XL.
- `libheif` 1.23.7.4 with the AOM AV1 encoder 3.15.2 in lossless AVIF mode, using the RGB/GBR identity transform and 4:4:4 sampling for color images.
- `fpng` 1.0.6, included in this comparison because its PNG output is limited to non-interlaced 8-bit RGB and RGBA.

<img src="docs/m4pro-default-formats.png"/>

LastPNG leads in encoding speed, beating QOI at a similar file size. WebP offers better compression at moderate encoding speeds, and JPEG XL produces the smallest files. Lossless AVIF at preset 3 takes 9.2 times as long to encode as LastPNG level 6 and produces 23% larger files. None of the AVIF presets shown reaches the practical frontier.

Practical frontier:

| Encoder | Preset      | time, s | size, MB |
| ------- | ----------- | ------: | -------: |
| LastPNG | 1           |    1.70 |     1119 |
| LastPNG | 2           |    6.04 |    755.2 |
| jxl     | 1           |    15.5 |    709.8 |
| LastPNG | 3           |    18.2 |    705.6 |
| LastPNG | 4           |    66.6 |    676.1 |
| webp    | 1           |     127 |    548.7 |
| webp    | 2           |     176 |    530.5 |
| webp    | 3           |     221 |    514.3 |
| webp    | 4           |     234 |    513.6 |
| webp    | 5           |     254 |    512.3 |
| webp    | 6           |     320 |    509.5 |
| jxl     | 7           |     914 |    486.9 |
| jxl     | 8           |    1878 |    476.4 |
| jixel   | medium      |    2840 |    414.1 |
| jixel   | medium-slow |    3709 |    407.3 |
| jixel   | slow        |    9114 |    395.5 |

</details>

## Rust API

Add the crate with `cargo add lastpng`. `Encoder` accepts decoded pixels from a contiguous buffer or separate rows and writes to any `std::io::Write`, including files and memory buffers. Construction selects the PNG representation. L6 uses sampled cost estimates to select palettes. Final compression happens when writing.

The recommended target for x86-64 builds is `x86-64-v2`. Add this to the application's `.cargo/config.toml`:

```toml
[target.'cfg(target_arch = "x86_64")']
rustflags = ["-C", "target-cpu=x86-64-v2"]
```

This enables SSE4.1, SSE4.2 and the other v2 CPU features for the application and its Rust dependencies. The repository uses this setting for x86-64 builds; applications depending on the crate through crates.io choose their own build settings. ARM64 builds are unaffected.

Encode a packed RGB buffer:

```rust,no_run
use lastpng::{BitDepth, ColorType, Encoder, Level, PixelFormat, PixelLayout};
use std::fs::File;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let pixels = [255, 0, 0, 0, 128, 255];
    let format = PixelFormat::new(ColorType::Rgb, BitDepth::Eight, PixelLayout::Packed);
    let encoder = Encoder::from_buffer(2, 1, format, &pixels, Level::Balance)?;
    encoder.write_png(File::create("output.png")?)?;
    Ok(())
}
```

Encode separately stored RGBA rows without joining them into a single buffer:

```rust,no_run
use lastpng::{BitDepth, ColorType, Encoder, Level, PixelFormat, PixelLayout};
use std::fs::File;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let rows: &[&[u8]] = &[&[255, 0, 0, 255], &[0, 128, 255, 128]];
    let format = PixelFormat::new(ColorType::Rgba, BitDepth::Eight, PixelLayout::Packed);
    let encoder = Encoder::from_rows(1, 2, format, rows, Level::Balance)?;
    encoder.write_png(File::create("output.png")?)?;
    Ok(())
}
```

Rows are supplied top to bottom. `Packed` uses PNG sample packing, with big-endian 16-bit samples. Other layouts support padded RGB/LA, byte-per-pixel bilevel, and little-endian 16-bit grayscale inputs. The encoder borrows the input until writing finishes, and each write method consumes it.

For custom metadata handling, inspect `output_info()` and use `write_image_chunks()` to write PLTE, tRNS, and IDAT chunks; the caller supplies the remaining PNG structure. Set `EncoderOptions::preserve_color_space` when embedding an ICC profile for the input color space.

## C API

Build with `cargo build --release --features c-api` and link against `lastpng` in `target/release`. Pass a contiguous pixel buffer or an array of row pointers. Keep pixel, palette, and transparency data alive and unchanged until writing finishes.

Use `lastpng_encoder_write_png` for a complete file. To write custom metadata, query `lastpng_encoder_output_info` for the header and use `lastpng_encoder_write_image_chunks` for the palette, transparency, and image data. Both write functions consume the encoder. See the [C API and callback contract](include/lastpng.h).

## Pillow plugin

Install with `python -m pip install lastpng`, then import the plugin to register the `LASTPNG` save format.

```python
from PIL import Image
import LastPNGImagePlugin

with Image.open("input.png") as image:
    image.save("output.png", format="LASTPNG", level=3)
```

See the [Pillow plugin documentation](python/README.md).
