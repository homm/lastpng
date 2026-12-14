use super::Analysis;
use crate::row_ops::{Backend, backend};
use std::arch::x86_64::*;

#[target_feature(enable = "avx2")]
pub(super) unsafe fn pack_bilevel<const INVERT: bool>(row: &[u8], out: &mut [u8]) -> usize {
    // PNG writes the leftmost pixel into the high bit of each byte.
    let order = _mm256_broadcastsi128_si256(_mm_setr_epi8(
        7, 6, 5, 4, 3, 2, 1, 0, 15, 14, 13, 12, 11, 10, 9, 8,
    ));
    for (src, dst) in row.as_chunks::<32>().0.iter().zip(out.chunks_exact_mut(4)) {
        // SAFETY: One full 32-byte chunk.
        let data = unsafe { _mm256_loadu_si256(src.as_ptr().cast()) };
        let mask = _mm256_movemask_epi8(_mm256_shuffle_epi8(data, order));
        dst.copy_from_slice(&(if INVERT { !mask } else { mask }).to_le_bytes());
    }
    row.len() / 32 * 4
}

pub(super) fn alpha(row: &[u8]) -> u64 {
    for pixel in row[..row.len().min(16)].as_chunks::<4>().0 {
        if pixel[3] != 0 && pixel[3] != 255 {
            return 0;
        }
    }
    if row.len() >= 256 && matches!(backend(), Backend::Avx2) {
        // SAFETY: The shared backend checks AVX2 support.
        unsafe { alpha_avx(row) }
    } else {
        super::alpha_flags(row)
    }
}

pub(super) fn opaque_gray(row: &[u8], state: &mut Analysis, count_white: bool) -> usize {
    if row.len() < 64 {
        return 0;
    }
    // SAFETY: The shared backend checks the selected CPU features.
    unsafe {
        match backend() {
            Backend::Avx2 => gray_avx(row, state, count_white),
            Backend::Sse41 => gray_sse(row, state, count_white),
            Backend::Scalar => 0,
        }
    }
}

pub(super) fn write<const S: usize, const B: usize, const O: usize>(
    row: &[u8],
    out: &mut [u8],
) -> usize {
    let row = &row[..out.len() / O * S];
    if row.len() < 64 {
        return 0;
    }
    // SAFETY: The backend checks ISA support. Each kernel reads full vectors
    // within the source row and writes only its complete output pixels.
    unsafe {
        match backend() {
            Backend::Avx2 if !(S == 4 && B == 1 && O == 1 && !cfg!(target_feature = "sse4.1")) => {
                emit_avx::<S, B, O>(row, out)
            }
            Backend::Avx2 | Backend::Sse41 => emit_sse::<S, B, O>(row, out),
            Backend::Scalar => 0,
        }
    }
}

#[target_feature(enable = "avx2")]
unsafe fn alpha_avx(row: &[u8]) -> u64 {
    unsafe {
        let mask = _mm256_set1_epi32(0xff000000u32 as i32);
        let mut opaque = mask;
        let mut partial = _mm256_setzero_si256();
        let mut at = 0;
        while at + 32 <= row.len() {
            let v = _mm256_lddqu_si256(row.as_ptr().add(at).cast());
            opaque = _mm256_and_si256(opaque, v);
            let a = _mm256_srli_epi32::<24>(v);
            partial = _mm256_or_si256(
                partial,
                _mm256_and_si256(
                    _mm256_add_epi32(a, _mm256_set1_epi32(1)),
                    _mm256_set1_epi32(0xfe),
                ),
            );
            at += 32;
        }
        let f = u64::from(_mm256_testc_si256(opaque, mask) != 0)
            | (u64::from(_mm256_testz_si256(partial, partial) != 0) << 1);
        f & super::alpha_flags(&row[at..])
    }
}

#[target_feature(enable = "sse4.1")]
unsafe fn gray_sse(row: &[u8], state: &mut Analysis, count_white: bool) -> usize {
    unsafe {
        let mut at = 0;
        let full = _mm_set1_epi32(-1);
        let mask = _mm_set1_epi32(255);
        while at + 16 <= row.len() {
            let v = _mm_loadu_si128(row.as_ptr().add(at).cast());
            let diff = _mm_and_si128(
                _mm_or_si128(
                    _mm_xor_si128(v, _mm_srli_epi32::<8>(v)),
                    _mm_xor_si128(v, _mm_srli_epi32::<16>(v)),
                ),
                mask,
            );
            if _mm_testz_si128(diff, diff) == 0
                || _mm_movemask_epi8(_mm_cmpeq_epi32(_mm_srli_epi32::<24>(v), mask)) != 65535
            {
                break;
            }
            if state.bilevel {
                let bad = _mm_and_si128(_mm_add_epi32(v, _mm_set1_epi32(1)), _mm_set1_epi32(254));
                state.bilevel = _mm_testz_si128(bad, bad) != 0;
                if count_white && state.bilevel {
                    state.white +=
                        _mm_movemask_epi8(_mm_cmpeq_epi32(v, full)).count_ones() as usize / 4;
                }
            }
            at += 16;
        }
        at
    }
}

#[target_feature(enable = "avx2")]
unsafe fn gray_avx(row: &[u8], state: &mut Analysis, count_white: bool) -> usize {
    unsafe {
        let mut at = 0;
        let full = _mm256_set1_epi32(-1);
        let mask = _mm256_set1_epi32(255);
        while at + 32 <= row.len() {
            let v = _mm256_lddqu_si256(row.as_ptr().add(at).cast());
            let diff = _mm256_and_si256(
                _mm256_or_si256(
                    _mm256_xor_si256(v, _mm256_srli_epi32::<8>(v)),
                    _mm256_xor_si256(v, _mm256_srli_epi32::<16>(v)),
                ),
                mask,
            );
            if _mm256_testz_si256(diff, diff) == 0
                || _mm256_movemask_epi8(_mm256_cmpeq_epi32(_mm256_srli_epi32::<24>(v), mask)) != -1
            {
                break;
            }
            if state.bilevel {
                let bad = _mm256_and_si256(
                    _mm256_add_epi32(v, _mm256_set1_epi32(1)),
                    _mm256_set1_epi32(254),
                );
                state.bilevel = _mm256_testz_si256(bad, bad) != 0;
                if count_white && state.bilevel {
                    state.white +=
                        _mm256_movemask_epi8(_mm256_cmpeq_epi32(v, full)).count_ones() as usize / 4;
                }
            }
            at += 32;
        }
        at
    }
}

const fn mask<const STEP: usize, const BYTES: usize, const OUT: usize>() -> [i8; 16] {
    let mut m = [-128; 16];
    let mut p = 0;
    while p < 16 / STEP {
        let mut c = 0;
        while c < OUT {
            m[p * OUT + c] = (p * STEP
                + if OUT == 2 && c == 1 {
                    STEP - BYTES
                } else {
                    c * BYTES
                }) as i8;
            c += 1;
        }
        p += 1;
    }
    m
}

#[inline(always)]
unsafe fn store(out: *mut u8, v: __m128i, n: usize) {
    unsafe {
        match n {
            16 => _mm_storeu_si128(out.cast(), v),
            12 => {
                _mm_storel_epi64(out.cast(), v);
                std::ptr::write_unaligned(out.add(8).cast::<i32>(), _mm_extract_epi32::<2>(v));
            }
            8 => _mm_storel_epi64(out.cast(), v),
            6 => {
                std::ptr::write_unaligned(out.cast::<i32>(), _mm_cvtsi128_si32(v));
                std::ptr::write_unaligned(
                    out.add(4).cast::<u16>(),
                    _mm_extract_epi16::<2>(v) as u16,
                );
            }
            5 => {
                std::ptr::write_unaligned(out.cast::<i32>(), _mm_cvtsi128_si32(v));
                *out.add(4) = _mm_extract_epi8::<4>(v) as u8;
            }
            4 => std::ptr::write_unaligned(out.cast::<i32>(), _mm_cvtsi128_si32(v)),
            2 => std::ptr::write_unaligned(out.cast::<u16>(), _mm_cvtsi128_si32(v) as u16),
            _ => {
                let mut temp = [0u8; 16];
                _mm_storeu_si128(temp.as_mut_ptr().cast(), v);
                std::ptr::copy_nonoverlapping(temp.as_ptr(), out, n);
            }
        }
    }
}

#[inline(always)]
unsafe fn normalize<const S: usize, const B: usize>(v: __m128i) -> __m128i {
    unsafe {
        let zero = _mm_setzero_si128();
        let mask = if S == 2 && B == 1 {
            _mm_and_si128(
                _mm_cmpeq_epi16(_mm_srli_epi16::<8>(v), zero),
                _mm_set1_epi16(255),
            )
        } else if S == 4 {
            let a = if B == 1 {
                _mm_srli_epi32::<24>(v)
            } else {
                _mm_and_si128(_mm_srli_epi32::<16>(v), _mm_set1_epi32(255))
            };
            _mm_and_si128(_mm_cmpeq_epi32(a, zero), _mm_set1_epi32(255))
        } else {
            let a = _mm_and_si128(_mm_srli_epi64::<48>(v), _mm_set1_epi64x(255));
            _mm_and_si128(_mm_cmpeq_epi64(a, zero), _mm_set1_epi64x(255))
        };
        _mm_andnot_si128(mask, v)
    }
}

#[target_feature(enable = "sse4.1")]
unsafe fn emit_sse<const S: usize, const B: usize, const O: usize>(
    row: &[u8],
    out: &mut [u8],
) -> usize {
    unsafe {
        let m = mask::<S, B, O>();
        let shuffle = _mm_loadu_si128(m.as_ptr().cast());
        let mut at = 0;
        let mut written = 0;
        while at + 16 <= row.len() {
            let mut v = _mm_loadu_si128(row.as_ptr().add(at).cast());
            if O == 2 {
                v = normalize::<S, B>(v);
            }
            let v = _mm_shuffle_epi8(v, shuffle);
            store(out.as_mut_ptr().add(written), v, 16 / S * O);
            at += 16 / S * S;
            written += 16 / S * O;
        }
        at / S
    }
}

#[target_feature(enable = "avx2")]
unsafe fn emit_avx<const S: usize, const B: usize, const O: usize>(
    row: &[u8],
    out: &mut [u8],
) -> usize {
    unsafe {
        let m = mask::<S, B, O>();
        let low = _mm_loadu_si128(m.as_ptr().cast());
        let shuffle = _mm256_broadcastsi128_si256(low);
        let mut at = 0;
        let mut written = 0;
        let step = 16 / S * S;
        let n = 16 / S * O;
        while at + step + 16 <= row.len() {
            let mut v = if step == 16 {
                _mm256_lddqu_si256(row.as_ptr().add(at).cast())
            } else {
                let a = _mm_loadu_si128(row.as_ptr().add(at).cast());
                let b = _mm_loadu_si128(row.as_ptr().add(at + step).cast());
                _mm256_inserti128_si256::<1>(_mm256_castsi128_si256(a), b)
            };
            if O == 2 {
                let zero = _mm256_setzero_si256();
                let mask = if S == 2 && B == 1 {
                    _mm256_and_si256(
                        _mm256_cmpeq_epi16(_mm256_srli_epi16::<8>(v), zero),
                        _mm256_set1_epi16(255),
                    )
                } else if S == 4 {
                    let a = if B == 1 {
                        _mm256_srli_epi32::<24>(v)
                    } else {
                        _mm256_and_si256(_mm256_srli_epi32::<16>(v), _mm256_set1_epi32(255))
                    };
                    _mm256_and_si256(_mm256_cmpeq_epi32(a, zero), _mm256_set1_epi32(255))
                } else {
                    let a = _mm256_and_si256(_mm256_srli_epi64::<48>(v), _mm256_set1_epi64x(255));
                    _mm256_and_si256(_mm256_cmpeq_epi64(a, zero), _mm256_set1_epi64x(255))
                };
                v = _mm256_andnot_si256(mask, v);
            }
            let v = _mm256_shuffle_epi8(v, shuffle);
            let dst = out.as_mut_ptr().add(written);
            if n == 12 {
                let packed =
                    _mm256_permutevar8x32_epi32(v, _mm256_setr_epi32(0, 1, 2, 4, 5, 6, 6, 7));
                _mm_storeu_si128(dst.cast(), _mm256_castsi256_si128(packed));
                _mm_storel_epi64(dst.add(16).cast(), _mm256_extracti128_si256::<1>(packed));
            } else {
                let low = _mm256_castsi256_si128(v);
                let high = _mm256_extracti128_si256::<1>(v);
                if n == 8 {
                    _mm_storeu_si128(dst.cast(), _mm_unpacklo_epi64(low, high));
                } else if n == 4 {
                    _mm_storel_epi64(dst.cast(), _mm_unpacklo_epi32(low, high));
                } else if n == 6 {
                    let packed = _mm_shuffle_epi8(
                        _mm_unpacklo_epi64(low, high),
                        _mm_setr_epi8(0, 1, 2, 3, 4, 5, 8, 9, 10, 11, 12, 13, -1, -1, -1, -1),
                    );
                    store(dst, packed, 12);
                } else if n == 5 {
                    let packed = _mm_shuffle_epi8(
                        _mm_unpacklo_epi64(low, high),
                        _mm_setr_epi8(0, 1, 2, 3, 4, 8, 9, 10, 11, 12, -1, -1, -1, -1, -1, -1),
                    );
                    let mut temp = [0u8; 16];
                    _mm_storeu_si128(temp.as_mut_ptr().cast(), packed);
                    std::ptr::copy_nonoverlapping(temp.as_ptr(), dst, 10);
                } else {
                    let mut temp = [0u8; 32];
                    _mm256_storeu_si256(temp.as_mut_ptr().cast(), v);
                    std::ptr::copy_nonoverlapping(temp.as_ptr(), dst, n);
                    std::ptr::copy_nonoverlapping(temp.as_ptr().add(16), dst.add(n), n);
                }
            }
            at += 2 * step;
            written += 2 * n;
        }
        at / S
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn conversion<
        const IN: usize,
        const B: usize,
        const PAD: bool,
        const S: usize,
        const O: usize,
    >() {
        let mut writers: Vec<unsafe fn(&[u8], &mut [u8]) -> usize> = Vec::new();
        if is_x86_feature_detected!("sse4.1") {
            writers.push(emit_sse::<S, B, O>);
        }
        if is_x86_feature_detected!("avx2") {
            writers.push(emit_avx::<S, B, O>);
        }
        for width in [0, 1, 2, 3, 4, 5, 7, 8, 15, 16, 17, 31, 32, 33, 63, 64, 65] {
            let mut data = vec![0xa5; width * S + 2];
            for (i, pixel) in data[1..width * S + 1].chunks_exact_mut(S).enumerate() {
                for (c, sample) in pixel.chunks_exact_mut(B).enumerate() {
                    sample.fill(((i * 73 + c * 29) % 256) as u8);
                }
                if IN >= 3 && O <= 2 {
                    pixel[B] = pixel[0];
                    pixel[B * 2] = pixel[0];
                    if B == 2 {
                        pixel[B + 1] = pixel[0];
                        pixel[B * 2 + 1] = pixel[0];
                    }
                }
                if IN == 2 || IN == 4 {
                    let a = if PAD && IN == 2 { 3 } else { (IN - 1) * B };
                    let value = if O == 2 || O == 4 {
                        [0, 1, 127, 255][i % 4]
                    } else {
                        255
                    };
                    pixel[a..a + B].fill(value);
                }
            }
            let row = &data[1..width * S + 1];
            let expected: Vec<u8> = row
                .chunks_exact(S)
                .flat_map(|p| {
                    let mut rgba = super::super::rgba8::<IN, B, PAD>(p);
                    if O == 2 && rgba[3] == 0 {
                        rgba[0] = 0;
                    }
                    if O == 2 {
                        vec![rgba[0], rgba[3]]
                    } else {
                        rgba[..O].to_vec()
                    }
                })
                .collect();
            for &write in &writers {
                let mut output = vec![0xa5; width * O + 2];
                // SAFETY: The writer list contains only supported backends.
                let pixels = unsafe { write(row, &mut output[1..width * O + 1]) };
                assert_eq!(&output[1..pixels * O + 1], &expected[..pixels * O]);
                assert!(output[pixels * O + 1..].iter().all(|&b| b == 0xa5));
                assert_eq!(output[0], 0xa5);
            }
        }
    }

    #[test]
    fn conversions_preserve_samples_at_unaligned_vector_and_tail_boundaries() {
        conversion::<1, 1, false, 1, 1>();
        conversion::<1, 2, false, 2, 1>();
        conversion::<2, 1, false, 2, 1>();
        conversion::<2, 1, false, 2, 2>();
        conversion::<2, 1, true, 4, 1>();
        conversion::<2, 1, true, 4, 2>();
        conversion::<2, 2, false, 4, 1>();
        conversion::<2, 2, false, 4, 2>();
        conversion::<3, 1, false, 3, 1>();
        conversion::<3, 1, true, 4, 1>();
        conversion::<3, 1, true, 4, 3>();
        conversion::<3, 2, false, 6, 1>();
        conversion::<3, 2, false, 6, 3>();
        conversion::<4, 1, false, 4, 1>();
        conversion::<4, 1, false, 4, 2>();
        conversion::<4, 1, false, 4, 3>();
        conversion::<4, 2, false, 8, 1>();
        conversion::<4, 2, false, 8, 2>();
        conversion::<4, 2, false, 8, 3>();
        conversion::<4, 2, false, 8, 4>();
    }

    #[test]
    fn scans_preserve_alpha_flags_and_first_non_gray_pixel() {
        for width in [0, 1, 3, 4, 7, 8, 15, 16, 17, 63, 64, 65] {
            for white in [false, true] {
                let original: Vec<_> = (0..width)
                    .flat_map(|i| {
                        let value = if !white {
                            (i * 73) as u8
                        } else if i % 2 == 0 {
                            0
                        } else {
                            255
                        };
                        [value, value, value, 255]
                    })
                    .collect();
                for position in 0..=width {
                    for value in [0, 1, 127, 255] {
                        let mut row = original.clone();
                        if position < width {
                            row[position * 4 + 3] = value;
                            row[position * 4 + 1] ^= 1;
                        }
                        let mut unaligned = vec![0xa5];
                        unaligned.extend_from_slice(&row);
                        let row = &unaligned[1..];
                        let opaque = row.chunks_exact(4).all(|p| p[3] == 255);
                        let binary = row.chunks_exact(4).all(|p| p[3] == 0 || p[3] == 255);
                        assert_eq!(alpha(&row), u64::from(opaque) | (u64::from(binary) << 1));
                        let mut reference = Analysis::new(None);
                        let expected =
                            super::super::opaque_gray_scalar(&row, &mut reference, white);
                        for avx in [false, true] {
                            if !(if avx {
                                is_x86_feature_detected!("avx2")
                            } else {
                                is_x86_feature_detected!("sse4.1")
                            }) {
                                continue;
                            }
                            let mut state = Analysis::new(None);
                            // SAFETY: The feature was checked above.
                            let consumed = unsafe {
                                if avx {
                                    gray_avx(&row, &mut state, white)
                                } else {
                                    gray_sse(&row, &mut state, white)
                                }
                            };
                            let actual = super::super::opaque_gray_scalar(
                                &row[consumed..],
                                &mut state,
                                white,
                            )
                            .map(|bad| bad + consumed);
                            assert_eq!(actual, expected);
                            assert_eq!(state.bilevel, reference.bilevel);
                            if state.bilevel {
                                assert_eq!(state.white, reference.white);
                            }
                        }
                    }
                }
            }
        }
    }
}
