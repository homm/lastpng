pub(crate) mod scalar {
    #[cfg_attr(target_arch = "x86_64", inline(always))]
    #[cfg_attr(not(target_arch = "x86_64"), inline)]
    pub(crate) fn filter_paeth(
        data: &[u8],
        above: &[u8],
        left: &[u8],
        upper_left: &[u8],
        dst: &mut [u8],
    ) {
        assert_eq!(dst.len(), data.len());
        assert_eq!(dst.len(), above.len());
        assert_eq!(dst.len(), left.len());
        assert_eq!(dst.len(), upper_left.len());
        for (i, v) in dst.iter_mut().enumerate() {
            #[cfg(target_arch = "x86_64")]
            {
                let lo = left[i].min(above[i]);
                let hi = left[i].max(above[i]);
                let l = upper_left[i].saturating_sub(lo);
                let h = hi.saturating_sub(upper_left[i]);
                let predictor = if l <= h / 2 {
                    hi
                } else if h <= l / 2 {
                    lo
                } else {
                    upper_left[i]
                };
                *v = data[i].wrapping_sub(predictor);
            }
            #[cfg(not(target_arch = "x86_64"))]
            {
                *v = data[i].wrapping_sub(crate::paeth(left[i], above[i], upper_left[i]));
            }
        }
    }

    #[inline]
    pub(crate) fn is_bilevel(data: &[u8]) -> bool {
        #[cfg(target_arch = "x86_64")]
        {
            let (blocks, tail) = data.as_chunks::<32>();
            for block in blocks {
                if block
                    .iter()
                    .fold(0u8, |bad, &v| bad | (v.wrapping_add(1) & 0xfe))
                    != 0
                {
                    return false;
                }
            }
            let (last, tail) = tail.as_chunks::<16>();
            if last.first().is_some_and(|block| {
                block
                    .iter()
                    .fold(0u8, |bad, &v| bad | (v.wrapping_add(1) & 0xfe))
                    != 0
            }) {
                return false;
            }
            tail.iter().all(|&v| v == 0 || v == 255)
        }
        #[cfg(not(target_arch = "x86_64"))]
        data.iter().all(|&v| v == 0 || v == 255)
    }
}

#[cfg(target_arch = "x86_64")]
#[path = "x86.rs"]
mod x86;
#[cfg(target_arch = "x86_64")]
pub(crate) use x86::*;

#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
pub(crate) use neon::{filter_paeth, is_bilevel};
#[cfg(not(any(
    target_arch = "x86_64",
    all(target_arch = "aarch64", target_feature = "neon")
)))]
pub(crate) use scalar::{filter_paeth, is_bilevel};

#[cfg(not(target_arch = "x86_64"))]
macro_rules! with_paeth {
    (|$filter:ident| $body:block) => {{
        let $filter = $crate::row_ops::filter_paeth;
        $body
    }};
}
#[cfg(not(target_arch = "x86_64"))]
pub(crate) use with_paeth;

#[cfg(not(target_arch = "x86_64"))]
pub(crate) fn all_bilevel(rows: &[&[u8]]) -> bool {
    rows.iter().all(|row| is_bilevel(row))
}

#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
mod neon {
    use super::scalar;
    use std::arch::aarch64::*;

    #[inline]
    unsafe fn paeth_neon(a: uint8x16_t, b: uint8x16_t, c: uint8x16_t) -> uint8x16_t {
        unsafe {
            // The outer thirds select the farther endpoint; the middle selects c.
            // Saturating differences also cover c outside [lo, hi], including ties.
            let lo = vminq_u8(a, b);
            let hi = vmaxq_u8(a, b);
            let l = vqsubq_u8(c, lo);
            let h = vqsubq_u8(hi, c);
            vbslq_u8(
                vcleq_u8(l, vshrq_n_u8::<1>(h)),
                hi,
                vbslq_u8(vcleq_u8(h, vshrq_n_u8::<1>(l)), lo, c),
            )
        }
    }

    #[inline]
    pub(crate) fn filter_paeth(
        data: &[u8],
        above: &[u8],
        left: &[u8],
        upper_left: &[u8],
        dst: &mut [u8],
    ) {
        assert_eq!(dst.len(), data.len());
        assert_eq!(dst.len(), above.len());
        assert_eq!(dst.len(), left.len());
        assert_eq!(dst.len(), upper_left.len());
        let mut i = 0;
        unsafe {
            while i + 16 <= dst.len() {
                let v = vld1q_u8(data.as_ptr().add(i));
                let b = vld1q_u8(above.as_ptr().add(i));
                let a = vld1q_u8(left.as_ptr().add(i));
                let c = vld1q_u8(upper_left.as_ptr().add(i));
                vst1q_u8(dst.as_mut_ptr().add(i), vsubq_u8(v, paeth_neon(a, b, c)));
                i += 16;
            }
        }
        scalar::filter_paeth(
            &data[i..],
            &above[i..],
            &left[i..],
            &upper_left[i..],
            &mut dst[i..],
        );
    }

    pub(crate) fn is_bilevel(data: &[u8]) -> bool {
        let mut i = 0;
        unsafe {
            let one = vdupq_n_u8(1);
            while i + 16 <= data.len() {
                let v = vld1q_u8(data.as_ptr().add(i));
                if vmaxvq_u8(vaddq_u8(v, one)) > 1 {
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

        #[test]
        fn paeth_preserves_unaligned_vectors_and_every_tail_length() {
            let data = std::array::from_fn::<_, 67, _>(|i| (i * 67) as u8);
            let above = std::array::from_fn::<_, 67, _>(|i| (i * 37) as u8);
            let left = std::array::from_fn::<_, 67, _>(|i| (i * 113) as u8);
            let corner = std::array::from_fn::<_, 67, _>(|i| (i * 197) as u8);
            for len in 0..=65 {
                let mut dst = [0xa5; 67];
                filter_paeth(
                    &data[1..len + 1],
                    &above[1..len + 1],
                    &left[1..len + 1],
                    &corner[1..len + 1],
                    &mut dst[1..len + 1],
                );
                for i in 1..=len {
                    assert_eq!(
                        dst[i],
                        data[i].wrapping_sub(crate::paeth(left[i], above[i], corner[i])),
                        "len={len}, position={i}"
                    );
                }
                assert_eq!(dst[0], 0xa5);
                assert!(dst[len + 1..].iter().all(|&v| v == 0xa5));
            }
        }

        #[test]
        fn paeth_matches_scalar_for_every_triple() {
            unsafe {
                for a in 0..=255u8 {
                    for b in 0..=255u8 {
                        for start in (0..256).step_by(16) {
                            let c = std::array::from_fn::<_, 16, _>(|i| (start + i) as u8);
                            let pred =
                                paeth_neon(vdupq_n_u8(a), vdupq_n_u8(b), vld1q_u8(c.as_ptr()));
                            let mut actual = [0; 16];
                            vst1q_u8(actual.as_mut_ptr(), pred);
                            assert_eq!(actual, c.map(|c| crate::paeth(a, b, c)));
                        }
                    }
                }
            }
        }

        #[test]
        fn bilevel_rejects_every_other_value_at_vector_and_tail_positions() {
            for len in [0, 1, 15, 16, 17, 31, 32, 33, 127] {
                let mut row: Vec<_> = (0..len).map(|x| if x % 2 == 0 { 0 } else { 255 }).collect();
                assert!(is_bilevel(&row));
                for i in 0..len {
                    let saved = row[i];
                    for v in 1..255 {
                        row[i] = v;
                        assert!(!is_bilevel(&row), "len={len}, position={i}, value={v}");
                    }
                    row[i] = saved;
                }
            }
        }
    }
}
