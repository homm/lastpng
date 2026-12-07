//! DEFLATE encoding for filtered PNG rows.

/// The stable API of the standalone DEFLATE encoder.
pub mod filtered {
    pub use lastpng_deflate::{Compressor, Level, Options, compress};
}

#[cfg(test)]
mod filtered_tests {
    use lastpng_deflate::internals::{ScanlineOptions as Options, compress_options};

    #[test]
    fn rust_and_seed_parsers_preserve_bytes_across_window_and_block_edges() {
        let mut raw = Vec::new();
        let mut random = 13u32;
        for i in 0..70000 {
            random = random.wrapping_mul(1664525).wrapping_add(1013904223);
            raw.push(if i > 33000 && i % 257 != 0 {
                raw[i - 32768]
            } else if i % 4096 < 2048 {
                (i % 7) as u8
            } else {
                (random >> 24) as u8
            });
        }
        for effort in [0, 5, 9] {
            for refine in [0, 3, 12] {
                let options = Options {
                    header: 2,
                    max_bits: 2,
                    passes: 1,
                    entropy: true,
                    depth: 16,
                    nice: 64,
                    tail: 8,
                    block_size: 16384,
                    max_block_bytes: usize::MAX,
                    split: 512,
                    refine,
                    compare_local: false,
                };
                let seed =
                    (effort != 0).then(|| miniz_oxide::deflate::compress_to_vec_zlib(&raw, effort));
                let compressed = compress_options(
                    &raw,
                    &[3, 257, 254, 260],
                    options,
                    seed.map(|s| (s, &[3, 257][..])),
                    &[3, 257, 254, 256, 260, 258, 514],
                )
                .unwrap();
                assert_eq!(
                    miniz_oxide::inflate::decompress_to_vec_zlib(&compressed).unwrap(),
                    raw
                );
            }
        }
    }

    #[test]
    fn mixed_rows_round_trip_across_the_deflate_window() {
        use super::filtered::{Level, Options, compress};

        for stride in [257, 32767, 32768, 32769] {
            let mut state = 13_u32;
            let mut input = Vec::new();
            for row in 0..24 {
                for x in 0..stride {
                    state = state.wrapping_mul(1664525).wrapping_add(1013904223);
                    let byte = match row % 6 {
                        1 | 2 if x % 509 != 0 => input[input.len() - stride],
                        3 | 4 => (x % 11) as u8,
                        _ => (state >> 24) as u8,
                    };
                    input.push(byte);
                }
            }
            for level in [Level::Balance, Level::High, Level::Extra] {
                let stream = compress(
                    &input,
                    level,
                    Options {
                        extra_distances: [stride, 0, 0, 0],
                        ..Default::default()
                    },
                );
                let decoded =
                    miniz_oxide::inflate::decompress_to_vec_zlib_with_limit(&stream, input.len())
                        .unwrap();
                assert_eq!(decoded, input);
            }
        }
    }
}
