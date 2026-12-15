# LastPNG changelog

## 0.6.0

### Command line

- Added the [LastPNG CLI](cli/README.md) to optimize static PNGs in place and convert binary Netpbm images to PNG. It can process whole directories in parallel and report the savings without writing any files.
- By default, the CLI keeps the original `IDAT` chunks unless re-encoding produces a smaller PNG. It can still strip metadata even when the original image data compresses better.

### Encoder

- Added an `exact` option to the CLI, the Pillow plugin and the Rust and C APIs to preserve the colors of fully transparent pixels. LastPNG can still switch to a palette if all the colors fit, including the hidden ones.
- `Ultrafast` and `Fast` now sample 16 bytes every 63 or 127 bytes when choosing a row filter. The previous 64- and 128-byte intervals could miss every edge in an image of 32-pixel-wide RGB stripes.
- `Fast` now looks one byte ahead before committing to a short DEFLATE match. Encoding the first byte as a literal can uncover a longer match starting in the next color channel.
- `Extra` resumes the match search at least one pixel before the end of a greedy match to find longer copies that overlap it.

### API changes

- **The C ABI changed.** `lastpng_encoder_from_buffer()` and `lastpng_encoder_from_rows()` now take a `bool exact` argument before the error pointer. Passing `false` retains the previous behavior.
- The C header defines `LASTPNG_ABI_VERSION`, currently 2. The Linux shared library uses the same number in its SONAME (`liblastpng.so.2`). `lastpng_version()` returns the release version.
- Rust callers that supply their own palette and transparency chunks can now write just the `IDAT` chunks with `Encoder::write_idat()`.

## 0.5.0

- To reduce peak memory use on large images, all six levels now convert direct-color input one row at a time. For example, when stripping an opaque alpha channel, the encoder no longer needs a full RGB copy of the source image. `High` and `Extra` also eliminate two full-image buffers by choosing filters on sampled bands and streaming filtered rows directly to DEFLATE.
- `Ultrafast` now samples evenly spaced rows in each image band to narrow the choice of filters. If the sample contains at least four rows and Paeth wins on every row, the encoder uses Paeth throughout the band.
- `Ultrafast` builds a Huffman tree for each band from the same filtered rows. Following [`fpnge`](https://github.com/veluca93/fpnge), it starts each symbol with a nonzero count so it can encode even literals absent from the sample.
- `Ultrafast` now chooses between compressed and uncompressed DEFLATE blocks in 32 KiB chunks, up from 8 KiB.
- Added NEON and x86-64 SIMD paths for scoring filters and packing Huffman codes. On x86-64, the encoder selects the AVX2/BMI2 packing path at runtime.
- The DEFLATE encoder reuses symbol histograms when choosing block boundaries instead of rescanning the same tokens for each candidate.

## 0.4.3

- `MaxEffort` now estimates the cost of encoding literals over the next eight rows when choosing a PNG filter. The updated model uses 203 inputs per filter.
- **Custom models.** Weight files from 0.4.0–0.4.2 are incompatible with the new model. If you set `LASTPNG_MAX_EFFORT_MODEL`, supply weights for the new model or unset it to use the bundled weights.

## 0.4.2

- `Ultrafast` now stores incompressible 8 KiB chunks in uncompressed DEFLATE blocks and reuses the same Huffman tree across consecutive compressed chunks.
- `High`, `Extra` and `MaxEffort` now count DEFLATE symbols in four independent histograms to reduce dependencies between successive counter updates.

## 0.4.1

- **The C API is now opt-in.** Build with `cargo build --release --features c-api` to export the C entry points.
- `Ultrafast` now builds its table of literal pairs on first use, reducing the size of the compiled library.

## 0.4.0

### Rust API changes

- Renamed three `Level` variants. `Fastest` became `Ultrafast`, `Balanced` became `Balance`, and `Higher` became `Extra`. The numeric levels in the C API are unchanged.
- LastPNG now defines its own `ColorType` and `BitDepth` enums. Code that imports these types from `png` must use `lastpng` for encoder inputs.
- Removed `deflate::DeflateTrials` and `deflate::DeflateCheckpoint`. The new `deflate::filtered` module exposes one-shot and streaming compression for already filtered rows.

### Encoder

- Replaced the bundled C implementation of `libdeflate` with `lastpng-deflate`, a streaming DEFLATE encoder written in Rust. LastPNG now writes compressed data in `IDAT` chunks of up to 256 KiB.
- Levels 2–6 check for matches at the same position in the previous row. Levels 5 and 6 also check one pixel back.
- Levels 2–6 pack small palette indices into 1, 2 or 4 bits per pixel. `MaxEffort` uses sampled compression costs to choose a palette order.
- Extended transparent-pixel filtering to grayscale images with alpha and to 16-bit samples.
- Added SIMD paths for color analysis, pixel conversion, checksums and DEFLATE match selection on x86-64.
- `MaxEffort` now updates the compression history after each filter choice and uses a neural network to correct the filter scores. Set `LASTPNG_MAX_EFFORT_MODEL` to load custom weights without rebuilding the library.

## 0.3.0

- Added NEON, SSE4.1 and AVX2 implementations of PNG row operations, including Paeth filtering. On x86-64, LastPNG selects the implementation at runtime before filtering begins.
- Added NEON and SSE4.1 paths for evaluating DEFLATE match costs.

## 0.2.0

The `v0.2.0` tag still lists 0.1.0 in `Cargo.toml`. The next Rust crate version to include these changes was 0.3.0.

- The encoder now rejects indexed pixels that refer to missing palette entries.
- The encoder now clears unused high bits in grayscale and RGB transparency keys before writing `tRNS`.
- Fixed an integer overflow in filter sampling on 32-bit targets.
- Level 4 now replaces a DEFLATE match with literal bytes when the selected Huffman tree can encode them in fewer bits.

## 0.1.0

- Introduced the Rust and C APIs for encoding PNGs from a contiguous pixel buffer or separate rows. The encoder can write a complete PNG or just its image chunks.
- Added six compression levels, including an experimental neural network for row filter selection at level 6.
- Added automatic palette, bit depth and color type selection. The encoder preserves alpha and visible colors and may change the color of fully transparent pixels.
