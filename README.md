LastPNG is a high-performance optimizing lossless PNG encoder in Rust, with six compression levels, a C API, and a Pillow plugin.

The `Fast` preset encodes 22 times faster than `libpng` with `zlib` at its default compression level of 6 and 14 times faster than Rust's `png` crate at its default `balanced` preset, while producing files about 3–4% smaller. The fastest preset reaches 5.2 GB/s per thread on an Apple M4 Pro with a 10.8:1 compression ratio and still produces smaller files than `libpng` with `zlib` at level 3. [See the full benchmark results below.](#encoding-benchmarks)

LastPNG automatically chooses the palette, bit depth, and color type to save space. Alpha and visible colors are preserved.

| Preset | Rust level | When to use it |
|---:|---|---|
| 1 | `Ultrafast` | Encodes 30 times faster than `libpng` with `zlib` at level 3 and produces 2% smaller files. |
| 2 | `Fast` | Smaller average output size than Rust's `png` crate and than `libpng` and `libspng` with `zlib-ng`, all at their slowest presets. Still 7 times faster than `libpng` with `zlib` at its fastest compression level of 1. |
| 3 | `Balance` | Matches OxiPNG level 0 in compression while encoding 4.6 times faster. |
| 4 | `High` | 4% smaller files than `Balance`, taking 3.5 times longer to encode. |
| 5 | `Extra` | 3% smaller files than `High`, taking 3.2 times longer to encode. |
| 6 | `MaxEffort` | Output size on par with OxiPNG using Zopfli at level 4, but 22 times faster. |

## Why LastPNG is so fast

Much of LastPNG’s speed comes from careful tuning of all six compression levels. Autonomous coding agents tested a wide range of compression techniques in different combinations to find the best balance between speed and file size for each level.

LastPNG uses its own encoder for DEFLATE, the compression method used in PNG. This made it possible to tune the search for repeated data at each level. For example, at levels 2–6, the encoder checks for a match at the same position in the previous row. At levels 5 and 6, it also checks one pixel back.

To minimize file size, an encoder can apply a different filter to each PNG row before DEFLATE compression. Many PNG optimizers compress the same data several times with different combinations of filters. Level 6 (`MaxEffort`) solves the same problem with a small neural network built into the library. The network chooses a filter for the current row based on the encoder’s state and statistics from upcoming rows.

To use custom weights for the network without rebuilding the library, set the `LASTPNG_MAX_EFFORT_MODEL` environment variable to the path of an exported `.f32le` file.

## Encoding benchmarks

The **Practical frontier** consists of Pareto-optimal presets that reduce file size by at least 1% per doubling of total encoding time. Candidates are considered from fastest to slowest, with each compared against the last retained preset. **time, s** is the total encoding time across all images. **size, MB** is the total output size in decimal megabytes.

### Competing PNG libraries

The benchmark uses an Apple M4 Pro and a [1 GB test corpus](corpus/) of 4,079 PNG images. Most encoders take decoded pixels as input. ZopfliPNG, OptiPNG, and ECT accept only PNG files. Each output is decoded and verified against the original.

- LastPNG 0.5.0. This library.
- Rust's `png` crate 0.18.1.
- `libpng` 1.6.59 built with `zlib` 1.4. Preset 6 selects `zlib` compression level 6.
- `libpng` 1.6.59 built with `zlib-ng` 2.3.3 for DEFLATE compression.
- `libspng` 0.7.4 built with `miniz` 3.1.2.
- `libspng` 0.7.4 built with `zlib-ng` 2.3.3.
- OxiPNG 10.2.1, a Rust PNG optimizer called through its raw-image API.
- OxiPNG 10.2.1 using Zopfli for DEFLATE compression.
- OptiPNG 7.9.1, a long-established PNG optimizer and the original basis for OxiPNG.
- ZopfliPNG 1.0.3, Google's PNG optimizer built around Zopfli compression.
- Efficient Compression Tool (ECT) 0.9.6 (commit `70cd6502`), with metadata stripping and hidden-color optimization enabled.

<img src="docs/m4pro-default.png"/>

On this corpus, LastPNG level 1 encodes 1.9 times faster than the `fastest` preset of Rust's `png` crate and produces 31% smaller files. At their highest compression settings, Rust's `png` crate, `libpng` with `zlib-ng`, and `libspng` with `zlib-ng` all produce slightly larger files than LastPNG level 2 and take 36 to 52 times longer to encode.

Practical frontier:

| Encoder | Preset | time, s | size, MB |
| ------- | ------ | ------: | -------: |
| LastPNG | 1      |    2.02 |    973.5 |
| LastPNG | 2      |    6.60 |    878.6 |
| LastPNG | 3      |    20.9 |    826.6 |
| LastPNG | 4      |    73.9 |    793.8 |
| LastPNG | 5      |     240 |    769.8 |
| LastPNG | 6      |     953 |    749.9 |

For offline encoding, where minimizing file size matters more than encoding speed, the following chart compares LastPNG levels 4–6 with dedicated PNG optimizers.

<img src="docs/m4pro-default-heavy.png"/>

LastPNG level 6 produces slightly smaller files than the two best competing PNG optimizers while encoding 12 times faster than ECT at level 9 and 22 times faster than OxiPNG with Zopfli at level 4.

The table compares LastPNG levels 4–6 with the highest compression preset shown for each optimizer.

<!--
uv run ./benchmark.py m4pro-default.sqlite --table --encoder lastpng:4,5,6 oxipng:6 oxipng-zopfli:4 optipng:2 zopflipng:default ect:9
-->

| Encoder       | Preset  | time, s | size, MB |
| ------------- | ------- | ------: | -------: |
| OptiPNG       | 2       |    2639 |    803.0 |
| LastPNG       | 4       |    73.9 |    793.8 |
| LastPNG       | 5       |     240 |    769.8 |
| ZopfliPNG     | default |   14297 |    759.0 |
| OxiPNG        | 6       |   10408 |    755.8 |
| ECT           | 9       |   11300 |    751.5 |
| OxiPNG+Zopfli | 4       |   20874 |    751.1 |
| LastPNG       | 6       |     953 |    749.9 |

### QOI image corpus

<details>
<summary>Apple M4 Pro results on the QOI benchmark suite</summary>

The comparison covers 2,847 images from the [QOI benchmark suite](https://qoiformat.org/benchmark/) supported by all encoders shown. Only 14 images (0.5%) also appear in the main LastPNG corpus. Together they account for 40.3 MB (3.5%) of the input PNG files by size.

<img src="docs/m4pro-qoi-benchmark.png"/>

On QOI's own benchmark suite, LastPNG level 1 encodes 3.3 times faster than the reference QOI encoder and produces 15.9% smaller files. Level 2 matches the compression of `libpng` with `zlib-ng` at level 7 while encoding 12.5 times faster. All six presets on the practical frontier belong to LastPNG.

Practical frontier:

| Encoder | Preset | time, s | size, MB |
| ------- | ------ | ------: | -------: |
| LastPNG | 1      |    1.43 |     1138 |
| LastPNG | 2      |    6.14 |     1107 |
| LastPNG | 3      |    23.4 |     1058 |
| LastPNG | 4      |    77.6 |     1015 |
| LastPNG | 5      |     262 |    993.9 |
| LastPNG | 6      |     762 |    976.0 |

</details>

### AMD EPYC 9R45 CPU

<details>
<summary>AWS EC2 C8a results on the LastPNG and Imazen corpora</summary>

The first comparison uses the same 4,079 images as the Apple M4 Pro benchmark. On the AMD EPYC we also tested levels 1–5 of [`fpnge`](https://github.com/veluca93/fpnge) (commit `d7c0810`). This high-speed PNG encoder requires an x86 processor with SSE4.1 support, so it cannot run natively on Apple silicon.

<img src="docs/ec2.c8a-default.png"/>

Only `fpnge` and LastPNG reach the practical frontier. On x86, `fpnge` is the fastest encoder, though its presets span a narrow range of compression ratios. LastPNG level 2 encodes 21.5 times faster than `libpng` with `zlib` at level 6 and 15 times faster than Rust's `png` crate at `balanced`. Its output is 4.1% and 2.8% smaller, respectively.

Practical frontier:

| Encoder | Preset | time, s | size, MB |
| ------- | ------ | ------: | -------: |
| fpnge   | 1      |    1.61 |     1363 |
| fpnge   | 2      |    1.84 |     1136 |
| fpnge   | 3      |    2.15 |     1112 |
| fpnge   | 4      |    2.39 |     1070 |
| LastPNG | 1      |    2.66 |    973.5 |
| LastPNG | 2      |    7.91 |    878.6 |
| LastPNG | 3      |    25.0 |    826.6 |
| LastPNG | 4      |    93.9 |    793.8 |
| LastPNG | 5      |     296 |    769.8 |
| LastPNG | 6      |    1042 |    749.9 |

The second comparison covers 2,233 images from the [Imazen codec corpus](https://github.com/imazen/codec-corpus). It includes many photographs and other images more commonly stored in lossy formats, so it represents a less typical workload for PNG.

<img src="docs/ec2.c8a-imazen-26.png"/>

On this corpus, LastPNG level 1 encodes 8.6 times faster than Rust's `png` crate at level 1, with just 0.7% larger output. LastPNG level 2 encodes 8.3 times faster than `libpng` with `zlib` at level 3 and produces 1.3% smaller files.

Practical frontier:

| Encoder | Preset | time, s | size, MB |
| ------- | ------ | ------: | -------: |
| LastPNG | 1      |    21.6 |    16980 |
| LastPNG | 2      |    98.4 |    15284 |
| LastPNG | 3      |     379 |    14731 |
| OxiPNG  | 0      |     844 |    14538 |
| LastPNG | 4      |    1280 |    14249 |

</details>

### Other lossless image formats

<details>
<summary>Comparison with WebP, QOI, JPEG XL and AVIF</summary>

This comparison shows where PNG remains competitive when the output format is unrestricted, both in encoding speed and in file size.

The benchmark measures in-memory encoding on an Apple M4 Pro using the 4,035 images from the [main corpus](corpus/) supported by all five formats.

- LastPNG 0.5.0. This library.
- `libwebp` 1.6.0 in lossless mode, using presets equivalent to `cwebp -z N`.
- NovelAI's `wll` (commit `62546cf`), a lossless WebP encoder shown as `webp:wll`. The benchmark uses the same `libwebp` decoder for both WebP encoders.
- QOI, the reference Quite OK Image encoder (commit `ffb2d2c`).
- `libjxl` 0.13.0 in lossless JPEG XL mode, preserving the original color space and sample depth.
- `jixel` 0.5.14, a single-threaded Rust encoder for lossless JPEG XL.
- `libheif` 1.23.7.4 with the AOM AV1 encoder 3.15.2 in lossless AVIF mode, using the RGB/GBR identity transform and 4:4:4 sampling for color images.
- `fpng` 1.0.6, included in this comparison because its PNG output is limited to non-interlaced 8-bit RGB and RGBA.

<img src="docs/m4pro-default-formats.png"/>

LastPNG levels 1 and 2 both encode faster than every other encoder in this comparison. WebP offers better compression at moderate encoding speeds, and JPEG XL produces the smallest files. Lossless AVIF at preset 3 takes 9.8 times as long to encode as LastPNG level 6 and produces 23.5% larger files. None of the AVIF presets shown reaches the practical frontier.

Practical frontier:

| Encoder  | Preset      | time, s | size, MB |
| -------- | ----------- | ------: | -------: |
| LastPNG  | 1           |    1.91 |    848.9 |
| LastPNG  | 2           |    6.10 |    755.2 |
| webp:wll | fast        |    15.4 |    678.8 |
| webp:wll | default     |    87.6 |    547.7 |
| webp     | 2           |     178 |    530.5 |
| webp     | 3           |     221 |    514.3 |
| webp     | 4           |     235 |    513.6 |
| webp     | 5           |     254 |    512.3 |
| webp     | 6           |     320 |    509.5 |
| jxl      | 7           |     914 |    486.9 |
| jxl      | 8           |    1878 |    476.4 |
| jixel    | medium      |    2841 |    414.1 |
| jixel    | medium-slow |    3709 |    407.3 |
| jixel    | slow        |    9115 |    395.5 |

</details>

## Command line

Run `cargo install --path cli` from the repository root. Use `lastpng -3 image.png` to optimize a PNG in place or `lastpng -6 -r assets/ --outdir dist/` to write a separate directory. See the [CLI documentation](cli/README.md) for options and supported input formats.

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

Set `EncoderOptions::exact` to preserve the colors of fully transparent pixels.

## C API

Build with `cargo build --release --features c-api` and link against `lastpng` in `target/release`.

Use `lastpng_encoder_from_buffer` for a contiguous pixel buffer or `lastpng_encoder_from_rows` for an array of row pointers. Both constructors take an `exact` argument. Set it to `true` to preserve the colors of fully transparent pixels or `false` to let LastPNG change them for better compression. Keep pixel, palette, and transparency data alive and unchanged until writing finishes.

`lastpng_version()` returns the library release version. On Linux, the shared library's SONAME is `liblastpng.so.<LASTPNG_ABI_VERSION>`. Cargo builds `liblastpng.so`; install it under its SONAME and symlink `liblastpng.so` to it for linking.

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
