# Image encoder benchmark

Compare LastPNG and reference encoders on the PNG corpus. Each encoder is single-threaded; `--workers` sets concurrency (default: 4). Commands below run from the repository root; Rust and uv are required.

## Build and run

**Linux (Debian/Ubuntu):** Rust and uv must be installed separately.

```sh
sudo apt-get update
sudo apt-get install -y build-essential cmake curl pkg-config python3 python3-venv \
    liblcms2-dev
git submodule update --init corpus
uv sync --project bench --locked
./bench/build.sh
uv run --project bench bench/benchmark.py /tmp/lastpng-linux.sqlite \
    --encoder lastpng png-zlib png-ng spng-miniz spng-ng rust-png oxipng oxipng-zopfli:all \
    optipng ect zopflipng:all fpng fpnge imagezero fnbli webp wll avif-aom heic-x265 jxl jixel qoi
```

On x86_64, the build includes [fpnge](https://github.com/veluca93/fpnge) (requires SSE4.1). Omit `fpnge` on ARM. The build includes fNBLI on Linux x86_64; running it requires AVX2. On other architectures, omit `fnbli` from the benchmark command. Check existing `bench/full-amd64.sqlite` or `bench/full-arm64.sqlite` results with `--list` before measuring. Use a separate database for new results.

**Linux amd64 with Docker:** use a native amd64 host for timings. Docker mounts the checkout.

```sh
git submodule update --init corpus
make -C bench docker_build docker_shell
# Inside the container:
cargo build --lib --release --locked
python benchmark.py /work/bench-linux.sqlite
```

**macOS arm64:**

```sh
brew install cmake webp jpeg-xl uv
git submodule update --init corpus
uv sync --project bench --locked
./bench/build.sh
uv run --project bench bench/benchmark.py bench/full-arm64.sqlite
```

Rebuild after moving the checkout. Run `bash bench/build/build-png.sh` before the first standalone `make -C bench build`. This builds both libpng and libspng variants and two shared libraries from source. The Rust benchmark, png-ng and spng-ng share zlib-ng 2.3.3. The png-zlib and OptiPNG adapters share zlib 1.4. For Docker, rebuild the image to pick up native changes.

Benchmarks use `corpus/main.jsonl` by default. Pass an absolute path to `--manifest` or a path relative to the current directory, such as `--manifest corpus/subset.jsonl`. Image paths are relative to the manifest's directory. To override that directory, use `--corpus` together with `--corpus-id`. Without `--manifest`, the benchmark reads `main.jsonl` from the specified corpus directory.

fNBLI is built on Linux amd64 and requires AVX2. Inside the container, run:

```sh
python benchmark.py fnbli-amd64.sqlite --encoder fnbli
```

## Encoders and selection

`--encoder` accepts multiple names with optional presets, for example `lastpng:1,2,3 webp:5,6`. Omitted, it selects the PNG encoders with default presets. Use `all` to select all encoders, including other formats, with their default presets. A name without presets selects all listed levels except those marked explicit; `oxipng-zopfli` and `zopflipng` have no default presets. Use `NAME:all` (for example, `jxl:all` or `avif-aom:all`) to select every supported preset, including explicit levels. Add `:all` to apply this to every named encoder, for example `jxl jixel :all`. Used alone, `:all` is equivalent to `all:all`: both select every listed encoder with every preset. In `plot.py`, these shortcuts use encoders and presets saved in the database, with `all` retaining their default preset selection.

| Encoder | Presets | Settings / limits |
|---|---|---|
| lastpng | 1–6 | L6 experimental |
| png-zlib / png-ng | 1–9 | libpng with zlib / zlib-ng; adaptive filters |
| spng-miniz / spng-ng | 1–9; explicit 0 | libspng 0.7.4 with miniz 3.1.2 / zlib-ng 2.3.3; default filter selection |
| rust-png | fastest, fast, 1–5, balanced, 7–8, high | balanced = 6; high = 9 |
| fpnge | 1–5 | x86_64 with SSE4.1. Grayscale, grayscale-alpha, RGB and RGBA at 8 or 16 bits. |
| fpng | default, slower | fpng 1.0.6; RGB/RGBA8 after lossless input expansion; dimensions ≤2²⁴, pixels ≤2³²−1 |
| oxipng | 0–3; explicit 4–6 | libdeflate; hidden-color optimization enabled |
| oxipng-zopfli | explicit 0–6 | OxiPNG with Zopfli (15 iterations); hidden-color optimization enabled |
| optipng | 1–2; explicit 3–7 | OptiPNG 7.9.1; at most eight workers with isolated native instances; file-to-file timing |
| ect | 1–3; explicit 4–9 | ECT 0.9.6 (`70cd6502`); `-strip`, hidden-color optimization enabled; file-to-file timing |
| zopflipng | explicit default, 5 | Default: 15 iterations on small images, 5 on large; preset 5: always 5. Lossy transparent enabled; lossy 8-bit disabled |
| imagezero | default | Opaque RGB/RGBA8 only; dimensions ≤16,384 |
| fnbli | default | Linux amd64 with AVX2; opaque RGB/Gray8; dimensions ≤32,000 |
| webp | 0–8; explicit 9 | Lossless `cwebp -z N`; dimensions ≤16,383 |
| wll | fast, default | [NovelAI wll](https://github.com/NovelAI/wll) lossless WebP, verified and timed with the same libwebp decoder as `webp`. Dimensions ≤16,384 |
| avif-aom | 7–9; explicit 0–6 | Lossless AOM; 0 slowest. RGB/GBR identity in 8-bit 4:4:4, monochrome for grayscale; dimensions ≤65,536 |
| heic-x265 | 0, 1, 9 | Lossless HEVC, 8-bit RGB/GBR identity 4:4:4 or monochrome. 0 = ultrafast, 1 = superfast, 9 = placebo. |
| jxl | 1–7; explicit 8–11 | Lossless JPEG XL; higher effort is slower; supports 16-bit samples |
| jixel | fast, medium; explicit medium-slow, slow, extra-slow | jixel 0.5.14 lossless JPEG XL; one thread; supports 16-bit samples; verified with libjxl |
| qoi | default | Fewer than 400 million pixels |

fpng and fpnge are excluded from the default encoder selection in benchmarks and plots. Select them by name or with `all`.

Filter images with `--min-pixels` and `--max-pixels`: both are inclusive bounds on width times height. The minimum defaults to zero; there is no upper bound by default. Input conversion and eligibility follow the policy below.

ECT optimizes a private copy in place. If libpng reports a misplaced `hIST`, the adapter removes that chunk from the copy and retries. For an invalid DEFLATE distance or Adler-32 checksum it repacks IDAT as for OptiPNG. Timing covers the successful attempt including input decoding and file I/O, excluding copy preparation and output loading. The [benchmark patch](build/ect/encode.patch) forces ECT to write its own encoding even when the input is smaller. Level 9 keeps the smaller of its two passes. All PNG outputs use the same Rust PNG decoder for verification against the original and decode timing.

OptiPNG reads the original PNG and writes a temporary PNG. Its timer includes input decoding and file I/O, unlike the pixel-to-PNG encoders. Native engine initialization/finalization, temporary-directory creation, output loading into Python, and verification are outside its timer. If libpng reports an invalid DEFLATE distance or Adler-32 checksum, the input IDAT is decompressed and recompressed outside the timer before retrying OptiPNG. Verification still compares against the original input. The build uses the same pinned libpng/zlib as the png-zlib adapter.

```sh
uv run --project bench bench/benchmark.py bench/full-arm64.sqlite \
    --encoder avif-aom:9 --workers 4

uv run --project bench bench/benchmark.py /tmp/heic.sqlite \
    --encoder heic-x265:0,1,9 --workers 4
```

The database argument is optional: `benchmark.py` defaults to
`iteration-<arch>.sqlite` beside the script (`arm64` for arm64/aarch64, `amd64`
for x86_64). An explicit database path overrides this default.

`make -C bench iteration` rebuilds and overwrites LastPNG using that default:
L1–4 use 4 workers; L5–6 use 8 workers. `DB=PATH` passes an explicit database.

## Input preparation

Rust `png` decodes all inputs. Lossless conversion is allowed when the target codec has tools for that kind of image.

- PNG encoders except fpng and fpnge receive original rows and metadata. ZopfliPNG receives original PNG bytes and decodes them inside its API.
- fpnge expands palettes, low-depth grayscale and `tRNS` before timing. It preserves 16-bit samples and may remove opaque alpha. Rust `png` verifies the output.
- fpng expands grayscale, palettes and `tRNS` to RGB/RGBA8 outside the timer; Adam7 inputs are decoded before timing. Opaque alpha may be removed. All 16-bit sources are unsupported. Output is noninterlaced RGB/RGBA8, verified with Rust `png`.
- WebP and QOI expand grayscale and palettes to RGB/RGBA, using their color-correlation and indexing tools.
- wll receives RGBA8 expanded before timing.
- AVIF, HEIC and JPEG XL retain grayscale and expand palettes, using monochrome and palette coding tools. AVIF and HEIC expand low-depth grayscale to 8 bits. JPEG XL retains its depth.
- HEIC uses one x265 thread for the primary image. libheif creates a separate encoder for nonopaque alpha without forwarding the x265 thread limits, so alpha encoding can use multiple threads. Verification allows RGB changes at zero alpha.
- When either dimension is below 32 pixels, HEIC level 9 uses `veryslow` instead of `placebo` for images with nonopaque alpha. Opaque images of that size retain `placebo` with transform depth capped at 3 to fit 16×16 coding tree units.
- jixel retains grayscale and 16-bit samples; low-depth grayscale is expanded to 8 bits. Palettes and `tRNS` are expanded. Its 16-bit byte-order conversion is included in encoding time.
- WebP, QOI, AVIF, HEIC and JPEG XL expand `tRNS` to alpha.
- ImageZero targets RGB photographs. Grayscale, palette and nonopaque inputs are discarded.
- fNBLI retains grayscale and expands palettes, including low-depth grayscale expanded to 8 bits. Nonopaque inputs are discarded. The build pins NBLI v0.4 sources (GPLv3); encoding uses AVX2 on eligible images and disables optional CRC32.

Fully opaque alpha may be removed for non-PNG codecs. Preparation preserves 16-bit depth, so 8-bit-only codecs discard all 16-bit sources. Inputs outside the listed codec limits are also recorded as `unsupported`, with zero attempts, and skipped on resume.

## Measurement and resume

List saved series without loading codecs, reading the corpus or modifying the database:

```sh
uv run --project bench bench/benchmark.py bench/full-arm64.sqlite --list
```

The listing shows successful, completed and total counts in one column, followed by the default-preset marker, workers and version. Completed counts include unsupported inputs. It ends with resume commands for incomplete series, preserving workers. Run those commands on the saved platform and CPU; unavailable presets are listed without a command.

Use `--table` to show a Markdown table with `Encoder`, `Preset`, `time, s` and `size, MB`, sorted by decreasing total output size. Time uses at least three significant digits and decimal megabytes use at least four, without scientific notation, as in `plot.py` tables. Encoder names use the same labels as `plot.py`. All rows use one shared set of successful files across the selected series. If the series have different full counts of `ok` records, an additional `ok` column shows those counts before the shared-file intersection. Selection follows `plot.py`, including `--encoder all`, `all:all` and `:all`. This mode also reads only the saved database:

```sh
uv run --project bench bench/benchmark.py bench/full-arm64.sqlite --table --encoder all
```

Encoding time includes encoder setup, internal transformations, compression and output allocation. Input reading, preparation and verification are excluded; **ZopfliPNG also times PNG decoding**. Every attempt is pixel-verified: dimensions and alpha must match; RGB must match at nonzero alpha for PNG and WebP, everywhere for other formats.

Each image is encoded once per encoder and preset. Comparisons use wall time from `measurements.encode_ns`. To check reproducibility, run independent passes with separate databases. Older runs may contain the fastest of two attempts below 100 ms. Check `measurements.attempts` before comparing those results with single-pass timings.

`measurements.encode_cpu_ns` records the encoding thread's CPU time for LastPNG, rust-png, OxiPNG and OxiPNG-Zopfli. Older measurements and other adapters leave this column null. CPU clock reads surround the wall timer. The intervals differ slightly, so CPU time can exceed wall time on short encodes. Use it for diagnostics only.

`measurements.decode_ns` records the in-memory output decode during verification. It includes decoder setup and output allocation, excluding reference loading and pixel comparison. All PNG outputs use Rust `png` with expansion to RGBA. Other formats use their verification decoders, with RGB for ImageZero, RGB or grayscale for fNBLI and RGBA for the rest. Rebuild native adapters to collect these timings.

Runs using only the four Rust PNG adapters, including `make iteration`, use a shared Rust queue. Python shuffles paths with a fixed seed and keeps each image's tasks together. Rust workers claim batches with an atomic counter. Worker assignment and completion order can vary.

After the encode and verification timers stop, each Rust worker uses zlib-ng to inflate the IDAT chunks as one stream and compress the row filter bytes at level 5. The worker releases the PNG before sending the record to Python over an unbounded channel. Python writes the results to SQLite. Runs including external adapters use the Python thread pool, where each worker also extracts metadata before returning its record. Both paths store zlib streams in `filters_zcompressed`. Compare the decompressed filter bytes across implementations.

All workers warm up for 0.5 seconds using the CPU control workload. Once all workers finish warming up, they start a separate one-second measurement together. Only the measurement is recorded. Each Rust worker takes one final sample when it runs out of jobs. The Python pool queues one final sample per worker after submitting the last batch. Both paths allow final samples to overlap with the last encodes. Neither phase counts toward encoding time. Each lz-v1 iteration scans the same 128 KiB synthetic input, looking up matches in a 32 KiB window and counting literals and match lengths.

`--list` shows mean iterations per second per sample and the change from start to end. Compare runs with the same workload, CPU, build settings and worker count. Encoding times are never rescaled. SQLite table `cpu_samples` stores iterations and elapsed_ns per series, run_ns, phase and worker (OS thread ID, not a pinned core). Presets measured together share the same samples. Resuming adds a run; overwriting replaces that series' samples. An interrupted run can have only start samples.

Rerun to resume: completed/unsupported files are skipped, failures and interrupted measurements retried. A series is `(corpus, platform, architecture, encoder, preset)`. Pending series require matching CPU, workers and timing boundary; conflicts suggest flags. Version changes only warn. Omitted flags use defaults. Completed series bypass checks; the corpus is assumed immutable.

**`--overwrite` deletes entire selected series, including files outside the current selection**, and replaces their settings.

## Results and plots

Compare the current machine's `iteration-<arch>.sqlite` LastPNG levels with a baseline:

```sh
python3 bench/compare.py bench/full-arm64.sqlite
python3 bench/compare.py bench/full-arm64.sqlite:lastpng-0.1.0
```

Use `--iteration PATH` to select another iteration database. Output is a GitHub
Markdown table with Rust API level names (`Ultrafast` through `MaxEffort`).
Deltas are iteration minus baseline; `time Δ` is in seconds.
Each level includes only files measured successfully in both databases at that
level. The final `Samples` column appears only when these counts differ across
levels. Levels without a
baseline or shared successful measurements are skipped and reported on stderr. Corpus,
platform, CPU, timing boundary and per-level worker counts must match. Databases
are opened read-only.

The plot tool prints `Encoder:preset` and `OK Done total` for the selected series, followed by a Markdown table of Pareto-frontier time/size tradeoffs. It marks a candidate worth keeping when it saves at least 1% per doubling of time relative to the last retained point. This report always uses total time and size; it does not filter the graph.

```sh
uv run --project bench --extra plot bench/plot.py bench/full-arm64.sqlite \
    --encoder imagezero lastpng:1,2,3 rust-png -o research/comparison.svg
```

Plots use one shared successful sample set and require matching corpus, platform and CPU. Omit `--encoder` for registered PNG libraries only; other formats and historical encoders require explicit selection. Explicit encoder names are also looked up in the database. `name` selects the same default presets as the benchmark, `name:1,2,3` selects specific ones. Presets marked explicit in the table and retired presets require explicit selection. Output: SVG or PNG.

By default, size is total MB and time is logarithmic (`--linear`: linear from zero). In `--speed`, both coordinates are per-image medians: X is MPx/s and Y is encoded bytes as a percentage of the original packed raster bytes; lower percentages are better. Each file has equal weight. Source raster size excludes palettes and metadata. Points for each library are connected by thin lines. `--linear` does not affect speed. The size axis starts at zero only if the space below the smallest value occupies at most 33% of the axis.
