# lastpng-deflate

Compress bytes into a zlib stream with optional match-distance hints. The crate has no PNG dependency.

```rust
use lastpng_deflate::{Compressor, Level, Options};

let mut encoder = Compressor::new(Vec::new(), Level::Balance, Options::default());
encoder.write(b"first chunk")?;
encoder.write(b"second chunk")?;
let compressed = encoder.finish()?;
# Ok::<(), std::io::Error>(())
```

For a single slice, use `compress(input, level, options)`.

For x86-64 builds, we recommend `x86-64-v2`. Set this in your application's `.cargo/config.toml`:

```toml
[target.'cfg(target_arch = "x86_64")']
rustflags = ["-C", "target-cpu=x86-64-v2"]
```

This setting applies to the application and its Rust dependencies. Applications using the crate through crates.io choose their own build settings. ARM64 builds are unaffected.

Pass up to four backward byte offsets in `Options::extra_distances`. All levels except Ultrafast consider the supplied hints. Zeros, duplicates and offsets beyond the 32 KiB window are ignored.

Ultrafast builds an adaptive Huffman tree from the first 32 KiB of each 2 MiB region, or the available bytes for a shorter region. Input write boundaries do not affect this sampling.

## Internal API

The optional `internals` feature exposes row compression probes (`BandProbe`, `Trial`), `adler32`, `ULTRAFAST_BLOCK_BYTES`, the sampled-row encoder (`adaptive`), and x86-64 backend selection (`Backend`, `backend`). These APIs support the PNG encoder and can change or disappear in any release, including patch releases. Pin the exact version if you depend on them.

```toml
[dependencies]
lastpng-deflate = { version = "=0.5.0", features = ["internals"] }
```
