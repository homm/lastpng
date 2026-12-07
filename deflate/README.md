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

Pass up to four backward byte offsets in `Options::extra_distances`. All levels except Ultrafast consider the supplied hints. Zeros, duplicates and offsets beyond the 32 KiB window are ignored.

## Internal API

The optional `internals` feature exposes row compression probes (`BandProbe`, `Trial`), `adler32`, `ULTRAFAST_BLOCK_BYTES`, and x86-64 backend selection (`Backend`, `backend`). These APIs support the PNG encoder and can change or disappear in any release, including patch releases. Pin the exact version if you depend on them.

```toml
[dependencies]
lastpng-deflate = { version = "=0.1.0", features = ["internals"] }
```
