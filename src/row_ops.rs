fn sample_step(len: usize) -> usize {
    // An odd step helps catch regularly spaced edges such as 32-pixel RGB stripes.
    if len >= 4096 { 127 } else { 63 }
}

pub(crate) mod scalar {
    pub(super) fn ultrafast_scores<const AVERAGE: bool>(
        row: &[u8],
        above: &[u8],
        bpp: usize,
    ) -> [u64; 4] {
        let mut scores = [0u64; 4];
        for start in (bpp..=row.len() - 16).step_by(super::sample_step(row.len())) {
            for i in start..start + 16 {
                let a = row[i - bpp];
                let b = above[i];
                let c = above[i - bpp];
                let avg = ((u16::from(a) + u16::from(b)) / 2) as u8;
                for (k, (score, pred)) in scores
                    .iter_mut()
                    .zip([a, b, avg, crate::paeth(a, b, c)])
                    .enumerate()
                {
                    if !AVERAGE && k == 2 {
                        continue;
                    }
                    let diff = (row[i].wrapping_sub(pred) as i8).unsigned_abs();
                    *score += u64::from(diff.leading_zeros());
                }
            }
        }
        scores
    }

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

#[derive(Clone, Copy)]
pub(crate) enum UltrafastFilters {
    Fast,
    All,
    WithoutAverage,
    Paeth,
}

pub(crate) fn filter_ultrafast(
    dst: &mut [u8],
    row: &[u8],
    above: &[u8],
    bpp: usize,
    fallback: u8,
    zero: &[u8],
    mode: UltrafastFilters,
) {
    if row == above {
        dst[0] = 2;
        dst[1..].fill(0);
        return;
    }
    let filter = ultrafast_filter(row, above, bpp, fallback, mode);
    dst[0] = filter;
    let above = if above.is_empty() { zero } else { above };
    with_paeth!(|paeth| {
        crate::filter_span(row, above, bpp, filter, 0, &mut dst[1..], &paeth);
    });
}

// Inspired by fpnge's per-row predictor selection (https://github.com/veluca93/fpnge).
// Sample 16-byte windows along the row.
// Leading zeros reward small signed residuals.
fn ultrafast_filter(
    row: &[u8],
    above: &[u8],
    bpp: usize,
    fallback: u8,
    mode: UltrafastFilters,
) -> u8 {
    if above.is_empty() || row.len() < bpp + 16 {
        return fallback;
    }
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    use neon::ultrafast_scores;
    #[cfg(not(any(
        target_arch = "x86_64",
        all(target_arch = "aarch64", target_feature = "neon")
    )))]
    use scalar::ultrafast_scores;
    #[cfg(target_arch = "x86_64")]
    use x86::ultrafast_scores;
    let totals = match mode {
        UltrafastFilters::Paeth => return 4,
        UltrafastFilters::WithoutAverage => ultrafast_scores::<false>(row, above, bpp),
        UltrafastFilters::All => ultrafast_scores::<true>(row, above, bpp),
        UltrafastFilters::Fast => {
            let mut scores = ultrafast_scores::<true>(row, above, bpp);
            // Prefer vertical copies when noisy samples on flat regions nearly tie.
            if bpp == 4 {
                scores[1] += scores[1] / 100;
            }
            scores
        }
    };
    let mut best = usize::from(fallback - 1);
    for k in 0..4 {
        if totals[k] > totals[best] {
            best = k;
        }
    }
    best as u8 + 1
}

#[test]
fn fast_and_ultrafast_detect_edges_between_rgb_stripes() {
    let row = std::array::from_fn::<_, 768, _>(|i| 20 + (i / 96) as u8 * 24);
    let above = row.map(|v| v - 1);
    for mode in [
        UltrafastFilters::Fast,
        UltrafastFilters::All,
        UltrafastFilters::WithoutAverage,
    ] {
        assert_eq!(ultrafast_filter(&row, &above, 3, 2, mode), 4);
    }
}

#[test]
fn fast_prefers_up_on_nearly_identical_rgba_rows() {
    let row = [10; 260];
    let mut above = row;
    above[4] = 9;
    assert_eq!(
        ultrafast_filter(&row, &above, 4, 2, UltrafastFilters::All),
        1
    );
    assert_eq!(
        ultrafast_filter(&row, &above, 4, 2, UltrafastFilters::Fast),
        2
    );
}

#[test]
fn ultrafast_selects_predictors_for_mixed_rows() {
    for bpp in [1, 2, 3, 4, 6, 8] {
        // Paeth predicts the flat prefix from the left and the textured suffix from above.
        let above: Vec<_> = (0..257)
            .map(|i| if i < 32 { 0 } else { (i * 73 + 17) as u8 })
            .collect();
        for filter in 1..=4 {
            let mut row = vec![0u8; above.len()];
            for i in 0..row.len() {
                let a = i.checked_sub(bpp).map_or(0, |x| row[x]);
                let b = above[i];
                row[i] = match filter {
                    1 => 91,
                    2 => b,
                    3 => ((u16::from(a) + u16::from(b)) / 2) as u8,
                    _ if i < 32 => 1,
                    _ => b,
                };
            }
            let encode = |mode| {
                let mut encoded = vec![0; row.len() + 1];
                filter_ultrafast(&mut encoded, &row, &above, bpp, 2, &[], mode);
                encoded
            };
            let encoded = encode(UltrafastFilters::All);
            assert_eq!(encoded[0], filter, "bpp={bpp}");
            assert!(encoded[1 + bpp..].iter().all(|&v| v == 0));
            if matches!(bpp, 3 | 4) {
                assert_eq!(encode(UltrafastFilters::Fast), encoded);
            }
            assert_ne!(encode(UltrafastFilters::WithoutAverage)[0], 3);
            // Identical rows still use Up even when the band selects Paeth.
            assert_eq!(
                encode(UltrafastFilters::Paeth)[0],
                if filter == 2 { 2 } else { 4 }
            );
        }
    }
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

    pub(super) fn ultrafast_scores<const AVERAGE: bool>(
        row: &[u8],
        above: &[u8],
        bpp: usize,
    ) -> [u64; 4] {
        assert_eq!(row.len(), above.len());
        assert!(row.len() >= bpp + 16);
        // SAFETY: Each vector fits both rows, including the loads shifted by bpp.
        unsafe {
            let mut scores = [vdupq_n_u32(0); 4];
            let step = super::sample_step(row.len());
            let count = 1 + (row.len() - 16 - bpp) / step;
            // Each lane sums four weights of up to eight per window.
            if count > u32::MAX as usize / 32 {
                return super::scalar::ultrafast_scores::<AVERAGE>(row, above, bpp);
            }
            for j in 0..count {
                let i = bpp + j * step;
                let x = vld1q_u8(row.as_ptr().add(i));
                let a = vld1q_u8(row.as_ptr().add(i - bpp));
                let b = vld1q_u8(above.as_ptr().add(i));
                let c = vld1q_u8(above.as_ptr().add(i - bpp));
                for (k, (score, pred)) in scores
                    .iter_mut()
                    .zip([a, b, vhaddq_u8(a, b), paeth_neon(a, b, c)])
                    .enumerate()
                {
                    if !AVERAGE && k == 2 {
                        continue;
                    }
                    let diff = vabsq_s8(vreinterpretq_s8_u8(vsubq_u8(x, pred)));
                    let weight = vclzq_u8(vreinterpretq_u8_s8(diff));
                    #[cfg(target_feature = "dotprod")]
                    {
                        *score = vdotq_u32(*score, weight, vdupq_n_u8(1));
                    }
                    #[cfg(not(target_feature = "dotprod"))]
                    {
                        *score = vpadalq_u16(*score, vpaddlq_u8(weight));
                    }
                }
            }
            scores.map(|s| vaddlvq_u32(s))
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
        fn ultrafast_scores_match_scalar_across_sample_boundaries() {
            let row = std::array::from_fn::<_, 4120, _>(|i| (i * 71 + 128) as u8);
            let above = std::array::from_fn::<_, 4120, _>(|i| (i * 23) as u8);
            for bpp in [1, 2, 3, 4, 6, 8] {
                for n in (bpp + 16..=273).chain(4095..=row.len()) {
                    assert_eq!(
                        ultrafast_scores::<true>(&row[..n], &above[..n], bpp),
                        scalar::ultrafast_scores::<true>(&row[..n], &above[..n], bpp)
                    );
                    assert_eq!(
                        ultrafast_scores::<false>(&row[..n], &above[..n], bpp),
                        scalar::ultrafast_scores::<false>(&row[..n], &above[..n], bpp)
                    );
                }
            }
        }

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
