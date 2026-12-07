//! DEFLATE encoding for filtered PNG rows.

/// The stable API of the standalone DEFLATE encoder.
pub mod filtered {
    pub use lastpng_deflate::{Compressor, Level, Options, compress};
}

#[cfg(test)]
mod filtered_tests {
    use super::filtered::{Level, Options, compress};

    #[test]
    fn rust_parser_preserves_bytes_across_window_and_block_edges() {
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
        for level in [
            Level::Fast,
            Level::Balance,
            Level::High,
            Level::Extra,
            Level::MaxEffort,
        ] {
            let compressed = compress(
                &raw,
                level,
                Options {
                    extra_distances: [3, 257, 254, 260],
                    max_block_bytes: std::num::NonZeroUsize::new(16384),
                },
            );
            assert_eq!(
                miniz_oxide::inflate::decompress_to_vec_zlib(&compressed).unwrap(),
                raw
            );
        }
    }

    #[test]
    fn mixed_rows_round_trip_across_the_deflate_window() {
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
