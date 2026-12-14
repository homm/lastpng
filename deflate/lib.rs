#![doc = include_str!("README.md")]

use std::io::{self, Write};

mod bitstream;
mod checksum;
#[cfg(target_arch = "x86_64")]
mod x86;
use checksum::Adler32;
mod parse;
mod ultrafast;

// Parser and block-selection flags.
mod flags {
    pub(super) const MERGE: u32 = 1 << 0;
    pub(super) const SHIFT: u32 = 1 << 2;
    pub(super) const INTEGER: u32 = 1 << 6;
    pub(super) const TREE: u32 = 1 << 10;
    pub(super) const BEST: u32 = 1 << 11;
    pub(super) const SPECIAL: u32 = 1 << 12;
    pub(super) const LOCAL: u32 = 1 << 14;
    pub(super) const FINAL_SEARCH: u32 = 1 << 24;
}
use flags::*;
mod scanline;

/// Internal helpers for PNG encoding.
///
/// This API can change in any release. Enable the `internals` feature
/// and pin the exact crate version when using it.
#[cfg(feature = "internals")]
pub mod internals {
    pub use super::checksum::adler32;
    pub use super::parse::band_probe::{BandProbe, Trial};
    pub use super::ultrafast::BLOCK_BYTES as ULTRAFAST_BLOCK_BYTES;
    pub use super::ultrafast::adaptive;
    #[cfg(target_arch = "x86_64")]
    pub use super::x86::{Backend, backend};
}

/// Presets in increasing order of compression effort.
/// Individual inputs may compress better at a cheaper level.
#[derive(Clone, Copy, Debug)]
pub enum Level {
    /// Adaptive Huffman codes, repeated bytes, and stored fallback. Ignores distance hints.
    Ultrafast,
    /// One dictionary entry per hash, short-match lookahead and reusable block storage.
    Fast,
    Balance,
    High,
    Extra,
    MaxEffort,
    #[doc(hidden)]
    Insane,
}

/// Settings shared by one-shot and incremental compression.
#[derive(Clone, Copy, Debug)]
pub struct Options {
    /// Up to four backward byte offsets. Zeros, duplicates and offsets beyond
    /// the 32 KiB window are ignored. Ultrafast ignores all hints.
    pub extra_distances: [usize; 4],
    /// Maximum uncompressed bytes per block, normally 2 MiB. Smaller blocks
    /// bound pending input and tokens but can change compression. The limit
    /// applies to each block. None allows merging up to internal arithmetic limits.
    /// Ultrafast ignores this limit and evaluates stored fallback in 32 KiB chunks.
    pub max_block_bytes: Option<std::num::NonZeroUsize>,
}

impl Default for Options {
    fn default() -> Self {
        Self {
            extra_distances: [0; 4],
            max_block_bytes: std::num::NonZeroUsize::new(2 * 1024 * 1024),
        }
    }
}

/// Compress bytes into one RFC 1950 zlib stream.
pub fn compress(raw: &[u8], level: Level, options: Options) -> Vec<u8> {
    if matches!(level, Level::Ultrafast) {
        let mut encoder = Compressor::new(Vec::new(), level, options);
        encoder.write(raw).unwrap();
        return encoder.finish().unwrap();
    }
    let mut encoder = Standard::new(Vec::new(), level, options);
    encoder.process(raw, 0, true).unwrap();
    encoder
        .writer
        .extend_from_slice(&encoder.checksum.checksum().to_be_bytes());
    encoder.writer
}

fn settings(level: Level) -> scanline::Options {
    let search = MERGE | TREE | INTEGER | BEST | SPECIAL | FINAL_SEARCH;
    let base = scanline::Options {
        header: 1,
        max_bits: 15,
        passes: 0,
        depth: 8,
        nice: 48,
        tail: 8,
        block_size: 131072,
        max_block_bytes: usize::MAX,
        refine: 0,
    };
    match level {
        Level::Ultrafast => unreachable!("separate run encoder"),
        Level::Fast => scanline::Options {
            block_size: 384 * 1024,
            ..base
        },
        Level::Balance => base,
        Level::High => scanline::Options {
            passes: 1,
            depth: 5,
            nice: 9,
            tail: 1,
            refine: MERGE,
            ..base
        },
        Level::Extra => scanline::Options {
            header: 3,
            passes: 2,
            depth: 16,
            nice: 128,
            tail: 2,
            refine: search | SHIFT,
            ..base
        },
        Level::MaxEffort | Level::Insane => scanline::Options {
            header: 5,
            max_bits: 2,
            passes: 3,
            depth: 64,
            nice: 258,
            tail: if matches!(level, Level::Insane) {
                258
            } else {
                base.tail
            },
            refine: search | SHIFT | LOCAL,
            ..base
        },
    }
}

/// Incremental zlib encoder. Input chunk boundaries do not affect the stream.
/// A block remains pending while it can still merge with its neighbor.
/// With no user limit, pending input and tokens can grow with input size.
/// Call finish to write the final block and checksum. Discard the encoder
/// after an output error.
pub struct Compressor<W: Write>(Engine<W>);

enum Engine<W: Write> {
    Ultrafast(ultrafast::Encoder<W>),
    Standard(Standard<W>),
}

impl<W: Write> Compressor<W> {
    pub fn new(writer: W, level: Level, config: Options) -> Self {
        Self(match level {
            Level::Ultrafast => Engine::Ultrafast(ultrafast::Encoder::new(writer)),
            _ => Engine::Standard(Standard::new(writer, level, config)),
        })
    }

    /// Pass filtered PNG scanline geometry independently of the distance hints.
    #[cfg(any(feature = "internals", test))]
    #[doc(hidden)]
    pub fn pixel_layout(&mut self, row: usize, bpp: usize, rgb8: bool) {
        if let Engine::Standard(enc) = &mut self.0
            && (2..=8).contains(&bpp)
            && row > bpp
            && (row - 1).is_multiple_of(bpp)
        {
            enc.parser.pixel_layout(row, bpp, rgb8);
        }
    }

    /// Consume the entire chunk, writing finalized bytes to the sink.
    pub fn write(&mut self, bytes: &[u8]) -> io::Result<()> {
        match &mut self.0 {
            Engine::Ultrafast(encoder) => encoder.write(bytes),
            Engine::Standard(encoder) => encoder.write(bytes),
        }
    }

    /// Write the final block and checksum and return the underlying writer.
    pub fn finish(self) -> io::Result<W> {
        match self.0 {
            Engine::Ultrafast(encoder) => encoder.finish(),
            Engine::Standard(encoder) => encoder.finish(),
        }
    }
}

struct Standard<W: Write> {
    writer: W,
    distances: [usize; 4],
    distance_count: usize,
    options: scanline::Options,
    parser: parse::Parser,
    pending: scanline::Pending,
    stream: bitstream::Stream,
    checksum: Adler32,
    input: Vec<u8>,
    origin: usize,
    emitted: usize,
    failed: bool,
}

impl<W: Write> Standard<W> {
    fn new(writer: W, level: Level, config: Options) -> Self {
        let mut options = settings(level);
        // Leave room for frequency rounding and bit cost arithmetic.
        let safe_limit = (u32::MAX as usize / 2).min(usize::MAX / 64);
        options.max_block_bytes = config
            .max_block_bytes
            .map_or(safe_limit, |n| n.get().min(safe_limit));
        options.block_size = options.block_size.min(options.max_block_bytes);
        let mut distances = [0; 4];
        let mut distance_count = 0;
        for distance in config.extra_distances {
            // The higher presets already probe distance one.
            if !(1..=32768).contains(&distance)
                || (distance == 1 && !matches!(level, Level::Fast | Level::Balance))
                || distances[..distance_count].contains(&distance)
            {
                continue;
            }
            distances[distance_count] = distance;
            distance_count += 1;
        }
        Self {
            writer,
            distances,
            distance_count,
            options,
            parser: parse::Parser::new(options, level),
            pending: Default::default(),
            stream: Default::default(),
            checksum: Adler32::new(),
            input: Vec::new(),
            origin: 0,
            emitted: 0,
            failed: false,
        }
    }

    fn emit(
        &mut self,
        block: bitstream::Block,
        last: bool,
        raw: &[u8],
        origin: usize,
    ) -> io::Result<()> {
        let end = self.emitted + block.raw_len;
        // Partial writes cannot be rolled back or safely retried.
        self.failed = true;
        self.stream.block(
            &mut self.writer,
            &block,
            &raw[self.emitted - origin..end - origin],
            last,
            self.options.header,
            self.options.max_bits,
        )?;
        self.failed = false;
        self.emitted = end;
        Ok(())
    }

    fn process(&mut self, raw: &[u8], origin: usize, last: bool) -> io::Result<()> {
        if self.parser.uses_sequences() {
            loop {
                let start = self.parser.base - origin;
                let available = raw.len() - start;
                if !last && available <= self.options.block_size {
                    return Ok(());
                }
                let len = available.min(self.options.block_size);
                let final_block = last && len == available;
                let (sequences, counts) =
                    self.parser
                        .sequences(raw, start, len, &self.distances[..self.distance_count]);
                let bytes = &raw[start..start + len];
                self.checksum.write_slice(bytes);
                self.failed = true;
                self.stream.sequences(
                    &mut self.writer,
                    sequences,
                    counts,
                    bytes,
                    final_block,
                    0,
                    15,
                )?;
                self.emitted += len;
                self.failed = false;

                if final_block {
                    return Ok(());
                }
            }
        }
        let mut planning = self.options;
        if planning.refine & FINAL_SEARCH != 0 {
            planning.header = 1;
            planning.max_bits = 15;
        }
        let mut start = self.parser.base - origin;
        while let Some(blocks) =
            self.parser
                .advance(raw, origin, last, &self.distances[..self.distance_count])
        {
            let end = self.parser.base - origin;
            self.checksum.write_slice(&raw[start..end]);
            start = end;
            for block in blocks {
                if let Some(ready) = self
                    .pending
                    .push(block, planning, self.parser.block_history())
                {
                    self.emit(ready, false, raw, origin)?;
                }
            }
            if self.parser.base == origin + raw.len() {
                break;
            }
        }
        if last {
            let mut rest = self.pending.finish(planning).peekable();
            while let Some(block) = rest.next() {
                self.emit(block, rest.peek().is_none(), raw, origin)?;
            }
        }
        Ok(())
    }

    fn write(&mut self, mut bytes: &[u8]) -> io::Result<()> {
        if self.failed {
            return Err(io::Error::other("previous output write failed"));
        }
        if bytes.len() > usize::MAX - self.origin - self.input.len() - self.options.block_size - 258
        {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "input exceeds addressable stream length",
            ));
        }
        // Borrow a large first chunk directly. Only the dictionary tail and
        // unfinished block need to survive the call.
        // The sequence parser only needs to know whether another byte follows the block.
        let sequences = self.parser.uses_sequences();
        let lookahead = if sequences { 1 } else { 257 };
        if self.input.is_empty() && bytes.len() >= self.options.block_size + lookahead {
            self.process(bytes, 0, false)?;
            self.origin = self.parser.base.saturating_sub(32768).min(self.emitted);
            self.input.extend_from_slice(&bytes[self.origin..]);
            return Ok(());
        }
        let mut input = std::mem::take(&mut self.input);
        while !bytes.is_empty() {
            let target = self.parser.base + self.options.block_size + lookahead;
            let take = bytes.len().min(target - self.origin - input.len());
            input.extend_from_slice(&bytes[..take]);
            bytes = &bytes[take..];
            let ready = if sequences {
                self.origin + input.len() >= target
            } else {
                self.origin + input.len() > self.parser.next + 257
            };
            if ready {
                self.process(&input, self.origin, false)?;
                // Keep both the dictionary and any input awaiting a merge decision.
                let keep = self.parser.base.saturating_sub(32768).min(self.emitted);
                // Avoid repeatedly moving a large pending block for small discards.
                let discard = keep - self.origin;
                if discard >= 32768 && (sequences || discard >= input.len() / 2) {
                    input.drain(..discard);
                    self.origin = keep;
                }
            }
        }
        self.input = input;
        Ok(())
    }

    fn finish(mut self) -> io::Result<W> {
        if self.failed {
            return Err(io::Error::other("previous output write failed"));
        }
        let input = std::mem::take(&mut self.input);
        self.process(&input, self.origin, true)?;
        self.writer
            .write_all(&self.checksum.checksum().to_be_bytes())?;
        Ok(self.writer)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn insane_preserves_bytes_across_chunk_boundaries() {
        let raw: Vec<_> = (0..262_145usize)
            .map(|i| {
                if i % 4093 < 600 {
                    0
                } else {
                    (i ^ (i / 32768)) as u8
                }
            })
            .collect();
        for len in [0, 1, 2, 3, 258, 32769, raw.len()] {
            let raw = &raw[..len];
            let options = Options {
                extra_distances: [3, 257, 254, 260],
                max_block_bytes: std::num::NonZeroUsize::new(4097),
            };
            let expected = compress(raw, Level::Insane, options);
            assert_eq!(
                miniz_oxide::inflate::decompress_to_vec_zlib(&expected).unwrap(),
                raw
            );
            let mut encoder = Compressor::new(Vec::new(), Level::Insane, options);
            for chunk in raw.chunks(257) {
                encoder.write(chunk).unwrap();
            }
            assert_eq!(encoder.finish().unwrap(), expected, "length {len}");
        }
    }

    #[test]
    fn pixel_search_preserves_chunking() {
        for level in [Level::Fast, Level::Balance, Level::High, Level::Extra] {
            for b in [2, 3, 4, 6, 8] {
                let row = b * 191 + 1;
                let options = Options {
                    extra_distances: [row, b, 0, 0],
                    ..Default::default()
                };
                // Sparse, textured, then sparse RGBA scanlines exercise both
                // hash-width transitions across Fast block boundaries.
                let sparse = matches!(level, Level::Fast) && b == 4;
                let rows = if sparse { 1100 } else { 420 };
                let raw: Vec<_> = (0..row * rows)
                    .map(|i| {
                        if i % row == 0 {
                            (i / row % 5) as u8
                        } else if sparse && !(row * 520..row * 1024).contains(&i) {
                            0
                        } else if i % 231 < 190 {
                            ((i % row) % 23) as u8
                        } else {
                            ((i * 13 + i / 53) % 256) as u8
                        }
                    })
                    .collect();
                let mut full = Compressor::new(Vec::new(), level, options);
                let rgb8 = b == 3 || b == 4;
                full.pixel_layout(row, b, rgb8);
                full.write(&raw).unwrap();
                let expected = full.finish().unwrap();
                for size in [97, row, 32767] {
                    let mut enc = Compressor::new(Vec::new(), level, options);
                    enc.pixel_layout(row, b, rgb8);
                    for part in raw.chunks(size) {
                        enc.write(part).unwrap();
                    }
                    let z = enc.finish().unwrap();
                    assert!(z == expected, "level={level:?}, bpp={b}, chunk={size}");
                    assert_eq!(
                        miniz_oxide::inflate::decompress_to_vec_zlib(&z).unwrap(),
                        raw
                    );
                }
            }
        }
    }

    #[test]
    fn chunk_boundaries_preserve_the_stream() {
        let mut state = 7u32;
        let raw: Vec<u8> = (0..530_123)
            .map(|i| {
                state = state.wrapping_mul(1664525).wrapping_add(1013904223);
                if i < 140_000 || i > 390_000 {
                    (state >> 24) as u8
                } else {
                    0
                }
            })
            .collect();
        for level in [
            Level::Ultrafast,
            Level::Fast,
            Level::Balance,
            Level::High,
            Level::Extra,
            Level::MaxEffort,
        ] {
            let hints = Options {
                extra_distances: [4, 0, 1025, 32768],
                ..Default::default()
            };
            let expected = compress(&raw, level, hints);
            let mut encoder = Compressor::new(Vec::new(), level, hints);
            encoder.write(&[]).unwrap();
            let mut rest = &raw[..];
            for size in [1, 257, 258, 32768, 131071, 1, 262145, 17]
                .into_iter()
                .cycle()
            {
                let n = size.min(rest.len());
                encoder.write(&rest[..n]).unwrap();
                rest = &rest[n..];
                if rest.is_empty() {
                    break;
                }
            }
            let actual = encoder.finish().unwrap();
            assert!(actual == expected, "{level:?}");
            assert_eq!(
                miniz_oxide::inflate::decompress_to_vec_zlib(&actual).unwrap(),
                raw
            );

            // Borrow the first large write, then cross lookahead and dictionary
            // boundaries while switching between tiny and large writes.
            let mut encoder = Compressor::new(Vec::new(), level, hints);
            let first = if matches!(level, Level::Fast) {
                393216 + 257
            } else {
                262144 + 257
            };
            encoder.write(&raw[..first]).unwrap();
            for byte in raw[first..first + 259].chunks(1) {
                encoder.write(byte).unwrap();
            }
            encoder.write(&raw[first + 259..]).unwrap();
            assert!(encoder.finish().unwrap() == expected, "{level:?}");
        }
    }

    #[test]
    fn pending_literals_survive_dictionary_eviction() {
        let raw: Vec<_> = (0..700_000).map(|i| (i % 251) as u8).collect();
        let options = Options {
            max_block_bytes: std::num::NonZeroUsize::new(3 * 131072),
            ..Default::default()
        };
        for level in [Level::High, Level::Extra] {
            let mut encoder = Compressor::new(Vec::new(), level, options);
            for row in raw.chunks(4093) {
                encoder.write(row).unwrap();
            }
            let stream = encoder.finish().unwrap();
            assert_eq!(stream, compress(&raw, level, options));
            assert_eq!(
                miniz_oxide::inflate::decompress_to_vec_zlib(&stream).unwrap(),
                raw
            );
        }
    }

    #[test]
    fn balance_finds_a_full_window_match_after_a_long_run() {
        let mut raw = vec![1, 2, 3, 4, 5];
        raw.resize(32760, 0);
        // The nearer match shares the hash but ends after four bytes.
        raw.extend_from_slice(&[1, 2, 3, 4, 99, 98, 97, 96]);
        raw.extend_from_within(..258);
        let stream = compress(&raw, Level::Balance, Options::default());
        let blocks = bitstream::tests::decode_zlib(&stream).unwrap();
        let expected = bitstream::Token::Match {
            len: 258,
            distance: 32768,
        };
        assert!(blocks.iter().any(|block| block.tokens.contains(&expected)));
        assert_eq!(
            miniz_oxide::inflate::decompress_to_vec_zlib(&stream).unwrap(),
            raw
        );
    }

    #[test]
    fn finish_handles_empty_input_and_writer_errors() {
        let empty = Compressor::new(Vec::new(), Level::Balance, Options::default())
            .finish()
            .unwrap();
        assert_eq!(empty, compress(&[], Level::Balance, Options::default()));
        let mut encoder = Compressor::new(&mut [][..], Level::Balance, Options::default());
        encoder.write(b"abc").unwrap();
        assert_eq!(
            encoder.finish().unwrap_err().kind(),
            io::ErrorKind::WriteZero
        );
    }

    #[test]
    fn block_limit_bounds_merges_and_allows_output_before_finish() {
        let options = Options {
            max_block_bytes: std::num::NonZeroUsize::new(4096),
            ..Default::default()
        };
        let raw = vec![7; 70003];
        for level in [
            Level::Ultrafast,
            Level::Fast,
            Level::Balance,
            Level::MaxEffort,
        ] {
            let expected = compress(&raw, level, options);
            let blocks = bitstream::tests::decode_zlib(&expected).unwrap();
            if matches!(level, Level::Ultrafast) {
                assert_eq!(blocks[0].raw_len, raw.len());
            } else {
                assert!(blocks.iter().all(|b| b.raw_len <= 4096));
            }
            let mut encoder = Compressor::new(Vec::new(), level, options);
            encoder.write(&raw[..50000]).unwrap();
            encoder.write(&raw[50000..]).unwrap();
            assert_eq!(encoder.finish().unwrap(), expected);
            let mut failing = Compressor::new(&mut [][..], level, options);
            assert_eq!(
                failing.write(&raw).unwrap_err().kind(),
                io::ErrorKind::WriteZero
            );
            assert!(failing.write(&raw).is_err());
            assert!(failing.finish().is_err());
        }
    }

    #[test]
    fn short_blocks_keep_copies_inside_their_boundaries() {
        let raw = b"abcabc123456abcabc123456abcabc123456".repeat(32);
        for level in [Level::Fast, Level::Balance] {
            for limit in [4, 7, 8, 10, 11, 12, 17, 31] {
                let options = Options {
                    max_block_bytes: std::num::NonZeroUsize::new(limit),
                    ..Default::default()
                };
                let mut encoder = Compressor::new(Vec::new(), level, options);
                for bytes in raw.chunks(7) {
                    encoder.write(bytes).unwrap();
                }
                let stream = encoder.finish().unwrap();
                assert_eq!(stream, compress(&raw, level, options));
                let blocks = bitstream::tests::decode_zlib(&stream).unwrap();
                assert!(blocks.iter().all(|block| block.raw_len <= limit));
                assert_eq!(
                    miniz_oxide::inflate::decompress_to_vec_zlib(&stream).unwrap(),
                    raw
                );
            }
        }
    }

    #[test]
    fn levels_preserve_filtered_bytes() {
        let rows: Vec<_> = (0..140_003usize)
            .map(|i| (i / 257 ^ i % 19) as u8)
            .collect();
        for level in [
            Level::Ultrafast,
            Level::Fast,
            Level::Balance,
            Level::High,
            Level::Extra,
            Level::MaxEffort,
        ] {
            for input in [&[][..], &[4], &rows] {
                for hints in [[0; 4], [4, 257, 253, 261], [17, 17, 32768, usize::MAX]] {
                    let stream = compress(
                        input,
                        level,
                        Options {
                            extra_distances: hints,
                            ..Default::default()
                        },
                    );
                    assert_eq!(
                        miniz_oxide::inflate::decompress_to_vec_zlib(&stream).unwrap(),
                        input
                    );
                }
            }
            let ignored = Options {
                extra_distances: [0, 32769, 0, usize::MAX],
                ..Default::default()
            };
            assert_eq!(
                compress(&rows, level, Options::default()),
                compress(&rows, level, ignored)
            );
            let sparse = Options {
                extra_distances: [0, 4, 0, 257],
                ..Default::default()
            };
            let packed = Options {
                extra_distances: [4, 257, 0, 0],
                ..Default::default()
            };
            assert_eq!(
                compress(&rows, level, sparse),
                compress(&rows, level, packed)
            );
            let repeated = Options {
                extra_distances: [4, 4, 257, 32769],
                ..Default::default()
            };
            assert_eq!(
                compress(&rows, level, repeated),
                compress(&rows, level, packed)
            );
            let wide = Options {
                extra_distances: [32769, 4, 257, 253],
                ..Default::default()
            };
            let valid = Options {
                extra_distances: [4, 257, 253, 0],
                ..Default::default()
            };
            assert_eq!(compress(&rows, level, wide), compress(&rows, level, valid));
        }
    }
}
