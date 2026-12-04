use std::{ffi::c_void, ptr::NonNull};

unsafe extern "C" {
    fn lastpng_alloc_compressor(effort: std::ffi::c_int) -> *mut c_void;
    fn lastpng_free_compressor(compressor: *mut c_void);
    fn lastpng_probe_size(compressor: *mut c_void, src: *const u8, len: usize) -> usize;
}

pub(super) struct FilterProbe {
    compressor: NonNull<c_void>,
}

impl FilterProbe {
    pub(super) fn new() -> Option<Self> {
        let compressor = NonNull::new(unsafe { lastpng_alloc_compressor(2) })?;
        Some(Self { compressor })
    }

    pub(super) fn compressed_size(&mut self, band: &[u8]) -> usize {
        unsafe { lastpng_probe_size(self.compressor.as_ptr(), band.as_ptr(), band.len()) }
    }
}

impl Drop for FilterProbe {
    fn drop(&mut self) {
        unsafe { lastpng_free_compressor(self.compressor.as_ptr()) }
    }
}

// Training, research and tests still use the native encoder as a reference.
#[allow(dead_code)]
pub(crate) fn compress(
    filtered: &[u8],
    row_bytes: usize,
    effort: i32,
) -> Result<Vec<u8>, &'static str> {
    unsafe extern "C" {
        fn lastpng_row_bound(len: usize) -> usize;
        fn lastpng_compress_rows(
            effort: std::ffi::c_int,
            src: *const u8,
            len: usize,
            stride: usize,
            dst: *mut u8,
            capacity: usize,
        ) -> usize;
    }
    // The bound is computed for this exact input length. Both slices stay
    // alive for the synchronous call, and C owns its per-call compressor.
    let mut output = vec![0; unsafe { lastpng_row_bound(filtered.len()) }];
    let len = unsafe {
        lastpng_compress_rows(
            effort,
            filtered.as_ptr(),
            filtered.len(),
            row_bytes,
            output.as_mut_ptr(),
            output.len(),
        )
    };
    if len == 0 {
        return Err("DEFLATE compression failed");
    }
    output.truncate(len);
    Ok(output)
}

#[cfg(test)]
mod tests {
    use super::{FilterProbe, compress, lastpng_alloc_compressor};
    use std::ptr::NonNull;

    #[test]
    fn probe_size_matches_written_stream_at_every_effort() {
        let mut state = 219_u32;
        let noise: Vec<_> = (0..196_608)
            .map(|_| {
                state = state.wrapping_mul(1664525).wrapping_add(1013904223);
                (state >> 24) as u8
            })
            .collect();
        let mut mixed = noise.clone();
        mixed[32_768..65_536].fill(0);
        let repeated: Vec<_> = noise.iter().map(|b| b & 3).collect();
        for effort in 1..=12 {
            let mut probe = FilterProbe {
                compressor: NonNull::new(unsafe { lastpng_alloc_compressor(effort) }).unwrap(),
            };
            for len in [0, 1, 47, 48, 256, 16_384, 65_535, 65_536, noise.len()] {
                for data in [&noise[..len], &mixed[..len], &repeated[..len]] {
                    assert_eq!(
                        probe.compressed_size(data),
                        compress(data, 0, effort).unwrap().len(),
                        "effort {effort}, input length {len}"
                    );
                }
            }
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
            for effort in [5, 8, 10] {
                let stream = compress(&input, stride, effort).unwrap();
                let decoded =
                    miniz_oxide::inflate::decompress_to_vec_zlib_with_limit(&stream, input.len())
                        .unwrap();
                assert_eq!(decoded, input);
            }
        }
    }

    #[test]
    fn high_effort_uses_cheaper_literals_for_short_matches() {
        let mut state = 19_u32;
        let input: Vec<_> = (0..32_769)
            .map(|_| {
                state = state.wrapping_mul(1664525).wrapping_add(1013904223);
                ((state >> 24) & 3) as u8
            })
            .collect();
        let stream = compress(&input, 0, 8).unwrap();
        // The same parse used 9,001 bytes before replacing costly matches.
        assert!(stream.len() <= 8_985);
        assert_eq!(
            miniz_oxide::inflate::decompress_to_vec_zlib(&stream).unwrap(),
            input
        );
    }
}
