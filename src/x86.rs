pub(crate) use lastpng_deflate::internals::{Backend, backend};
use std::arch::x86_64::*;

use super::scalar;

// The caller must establish the selected CPU feature before constructing this closure.
pub(crate) unsafe fn simd_paeth<const AVX2: bool>() -> impl Fn(&[u8], &[u8], &[u8], &[u8], &mut [u8])
{
    |data, above, left, upper_left, dst| {
        assert_eq!(dst.len(), data.len());
        assert_eq!(dst.len(), above.len());
        assert_eq!(dst.len(), left.len());
        assert_eq!(dst.len(), upper_left.len());
        unsafe {
            if dst.len() < 256 || (!AVX2 && cfg!(target_feature = "sse4.1")) {
                scalar::filter_paeth(data, above, left, upper_left, dst)
            } else if AVX2 {
                filter_paeth_avx2(data, above, left, upper_left, dst)
            } else {
                filter_paeth_sse41(data, above, left, upper_left, dst)
            }
        }
    }
}

macro_rules! with_paeth {
    (|$filter:ident| $body:block) => {{
        match $crate::row_ops::backend() {
            $crate::row_ops::Backend::Avx2 => {
                let $filter = unsafe { $crate::row_ops::simd_paeth::<true>() };
                $body
            }
            $crate::row_ops::Backend::Sse41 => {
                let $filter = unsafe { $crate::row_ops::simd_paeth::<false>() };
                $body
            }
            $crate::row_ops::Backend::Scalar => {
                let $filter = $crate::row_ops::scalar::filter_paeth;
                $body
            }
        }
    }};
}
pub(crate) use with_paeth;

pub(crate) fn all_bilevel(rows: &[&[u8]]) -> bool {
    match backend() {
        Backend::Avx2 => unsafe { all_bilevel_avx2(rows) },
        Backend::Sse41 => unsafe { all_bilevel_sse41(rows) },
        Backend::Scalar => rows.iter().all(|row| scalar::is_bilevel(row)),
    }
}

#[target_feature(enable = "sse4.1")]
unsafe fn all_bilevel_sse41(rows: &[&[u8]]) -> bool {
    rows.iter().all(|row| unsafe { is_bilevel_sse41(row) })
}

#[target_feature(enable = "avx2")]
unsafe fn all_bilevel_avx2(rows: &[&[u8]]) -> bool {
    rows.iter().all(|row| unsafe { is_bilevel_avx2(row) })
}

#[inline]
#[target_feature(enable = "sse4.1")]
unsafe fn paeth_sse41(a: __m128i, b: __m128i, c: __m128i) -> __m128i {
    let lo = _mm_min_epu8(a, b);
    let hi = _mm_max_epu8(a, b);
    let l = _mm_subs_epu8(c, lo);
    let h = _mm_subs_epu8(hi, c);
    // Mask out bits shifted in from the neighboring byte.
    let mask = _mm_set1_epi8(0x7f);
    let half_l = _mm_and_si128(_mm_srli_epi16::<1>(l), mask);
    let half_h = _mm_and_si128(_mm_srli_epi16::<1>(h), mask);
    let choose_hi = _mm_cmpeq_epi8(_mm_min_epu8(l, half_h), l);
    let choose_lo = _mm_cmpeq_epi8(_mm_min_epu8(h, half_l), h);
    _mm_blendv_epi8(_mm_blendv_epi8(c, lo, choose_lo), hi, choose_hi)
}

#[target_feature(enable = "sse4.1")]
unsafe fn filter_paeth_sse41(
    data: &[u8],
    above: &[u8],
    left: &[u8],
    upper_left: &[u8],
    dst: &mut [u8],
) {
    scalar::filter_paeth(data, above, left, upper_left, dst);
}

#[inline]
#[target_feature(enable = "avx2")]
unsafe fn paeth_avx2(a: __m256i, b: __m256i, c: __m256i) -> __m256i {
    let lo = _mm256_min_epu8(a, b);
    let hi = _mm256_max_epu8(a, b);
    let l = _mm256_subs_epu8(c, lo);
    let h = _mm256_subs_epu8(hi, c);
    let mask = _mm256_set1_epi8(0x7f);
    let half_l = _mm256_and_si256(_mm256_srli_epi16::<1>(l), mask);
    let half_h = _mm256_and_si256(_mm256_srli_epi16::<1>(h), mask);
    let choose_hi = _mm256_cmpeq_epi8(_mm256_min_epu8(l, half_h), l);
    let choose_lo = _mm256_cmpeq_epi8(_mm256_min_epu8(h, half_l), h);
    _mm256_blendv_epi8(_mm256_blendv_epi8(c, lo, choose_lo), hi, choose_hi)
}

#[target_feature(enable = "avx2")]
unsafe fn filter_paeth_avx2(
    data: &[u8],
    above: &[u8],
    left: &[u8],
    upper_left: &[u8],
    dst: &mut [u8],
) {
    let mut i = 0;
    unsafe {
        while i + 32 <= dst.len() {
            let v = _mm256_lddqu_si256(data.as_ptr().add(i).cast());
            let b = _mm256_lddqu_si256(above.as_ptr().add(i).cast());
            let a = _mm256_lddqu_si256(left.as_ptr().add(i).cast());
            let c = _mm256_lddqu_si256(upper_left.as_ptr().add(i).cast());
            let pred = paeth_avx2(a, b, c);
            _mm256_storeu_si256(dst.as_mut_ptr().add(i).cast(), _mm256_sub_epi8(v, pred));
            i += 32;
        }
        if i + 16 <= dst.len() {
            let v = _mm_loadu_si128(data.as_ptr().add(i).cast());
            let b = _mm_loadu_si128(above.as_ptr().add(i).cast());
            let a = _mm_loadu_si128(left.as_ptr().add(i).cast());
            let c = _mm_loadu_si128(upper_left.as_ptr().add(i).cast());
            _mm_storeu_si128(
                dst.as_mut_ptr().add(i).cast(),
                _mm_sub_epi8(v, paeth_sse41(a, b, c)),
            );
            i += 16;
        }
        scalar::filter_paeth(
            &data[i..],
            &above[i..],
            &left[i..],
            &upper_left[i..],
            &mut dst[i..],
        );
    }
}

#[target_feature(enable = "avx2")]
unsafe fn is_bilevel_avx2(data: &[u8]) -> bool {
    if data.len() < 256 {
        return scalar::is_bilevel(data);
    }
    let mut i = 0;
    unsafe {
        let one = _mm256_set1_epi8(1);
        let mask = _mm256_set1_epi8(-2);
        while i + 32 <= data.len() {
            let v = _mm256_add_epi8(_mm256_lddqu_si256(data.as_ptr().add(i).cast()), one);
            if _mm256_testz_si256(v, mask) == 0 {
                return false;
            }
            i += 32;
        }
        if i + 16 <= data.len() {
            let v = _mm_add_epi8(
                _mm_loadu_si128(data.as_ptr().add(i).cast()),
                _mm_set1_epi8(1),
            );
            if _mm_testz_si128(v, _mm_set1_epi8(-2)) == 0 {
                return false;
            }
            i += 16;
        }
        scalar::is_bilevel(&data[i..])
    }
}

#[target_feature(enable = "sse4.1")]
unsafe fn is_bilevel_sse41(data: &[u8]) -> bool {
    if data.len() < 256 {
        return scalar::is_bilevel(data);
    }
    let mut i = 0;
    unsafe {
        let one = _mm_set1_epi8(1);
        let mask = _mm_set1_epi8(-2);
        while i + 16 <= data.len() {
            let v = _mm_add_epi8(_mm_loadu_si128(data.as_ptr().add(i).cast()), one);
            if _mm_testz_si128(v, mask) == 0 {
                return false;
            }
            i += 16;
        }
    }
    scalar::is_bilevel(&data[i..])
}

#[cfg(test)]
mod tests {
    use super::*;

    struct TestBackend {
        paeth: unsafe fn(&[u8], &[u8], &[u8], &[u8], &mut [u8]),
        bilevel: unsafe fn(&[u8]) -> bool,
    }

    fn backends() -> Vec<(&'static str, TestBackend)> {
        let mut result = vec![(
            "scalar",
            TestBackend {
                paeth: scalar::filter_paeth,
                bilevel: scalar::is_bilevel,
            },
        )];
        if is_x86_feature_detected!("sse4.1") {
            result.push((
                "sse4.1",
                TestBackend {
                    paeth: filter_paeth_sse41,
                    bilevel: is_bilevel_sse41,
                },
            ));
        }
        if is_x86_feature_detected!("avx2") {
            result.push((
                "avx2",
                TestBackend {
                    paeth: filter_paeth_avx2,
                    bilevel: is_bilevel_avx2,
                },
            ));
        }
        result
    }

    #[test]
    fn paeth_backends_match_scalar_at_unaligned_vector_and_tail_boundaries() {
        let mut state = 1u32;
        let mut byte = || {
            state = state.wrapping_mul(1664525).wrapping_add(1013904223);
            (state >> 24) as u8
        };
        for (name, backend) in backends() {
            for len in [
                0, 1, 15, 16, 17, 31, 32, 33, 47, 48, 49, 63, 64, 65, 127, 32769,
            ] {
                let data: Vec<_> = (0..len + 1).map(|_| byte()).collect();
                let above: Vec<_> = (0..len + 1).map(|_| byte()).collect();
                let left: Vec<_> = (0..len + 1).map(|_| byte()).collect();
                let corner: Vec<_> = (0..len + 1).map(|_| byte()).collect();
                let mut expected = vec![0; len];
                scalar::filter_paeth(
                    &data[1..],
                    &above[1..],
                    &left[1..],
                    &corner[1..],
                    &mut expected,
                );
                let mut dst = vec![0xa5; len + 2];
                unsafe {
                    (backend.paeth)(
                        &data[1..],
                        &above[1..],
                        &left[1..],
                        &corner[1..],
                        &mut dst[1..len + 1],
                    )
                };
                assert_eq!(&dst[1..len + 1], expected, "backend={name}, len={len}");
                assert_eq!(dst[0], 0xa5);
                assert_eq!(dst[len + 1], 0xa5);
            }
        }
    }

    #[test]
    fn paeth_backends_match_every_predictor_triple() {
        for (name, backend) in backends() {
            let data = [0; 256];
            let corner = std::array::from_fn::<_, 256, _>(|i| i as u8);
            for a in 0..=255u8 {
                for b in 0..=255u8 {
                    let mut dst = [0; 256];
                    unsafe { (backend.paeth)(&data, &[b; 256], &[a; 256], &corner, &mut dst) };
                    for (c, actual) in dst.into_iter().enumerate() {
                        assert_eq!(
                            actual,
                            0u8.wrapping_sub(crate::paeth(a, b, c as u8)),
                            "backend={name}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn bilevel_backends_reject_every_other_value_in_vectors_and_tails() {
        for (name, backend) in backends() {
            for len in [
                0, 1, 15, 16, 17, 31, 32, 33, 47, 48, 49, 63, 64, 65, 255, 256, 257,
            ] {
                let mut data = vec![0; len + 1];
                for i in 1..=len {
                    data[i] = if i % 2 == 0 { 0 } else { 255 };
                }
                assert!(unsafe { (backend.bilevel)(&data[1..]) });
                for i in 1..=len {
                    let saved = data[i];
                    for v in 1..255 {
                        data[i] = v;
                        assert!(
                            !unsafe { (backend.bilevel)(&data[1..]) },
                            "backend={name}, len={len}, position={i}, value={v}"
                        );
                    }
                    data[i] = saved;
                }
            }
        }
    }
}
