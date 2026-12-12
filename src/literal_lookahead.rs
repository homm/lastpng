use super::{super::alpha_zero, residual};
use lastpng_deflate::internals::BandProbe;

const AHEAD: usize = 8;
const STRIPS: usize = 8;
const WIDTH: usize = 12;
const SAMPLE: usize = STRIPS * WIDTH;
const WITH_CONTEXT: usize = WIDTH + 8 + 2;

#[derive(Clone, Copy)]
struct Literals {
    bytes: [u8; SAMPLE],
    len: usize,
    transition_count: u16,
}

impl Literals {
    const EMPTY: Self = Self {
        bytes: [0; SAMPLE],
        len: 0,
        transition_count: 0,
    };
}

pub(super) struct LiteralLookahead {
    previous: [[[u8; WITH_CONTEXT]; STRIPS]; 5],
    rows: Vec<[Literals; 5]>,
    histogram: [[u16; 256]; 5],
    counts: [u16; 5],
    transition_counts: [u16; 5],
    width: usize,
    strips: usize,
}

impl LiteralLookahead {
    pub(super) fn new(row_bytes: usize, ring: usize) -> Self {
        Self {
            previous: [[[0; WITH_CONTEXT]; STRIPS]; 5],
            rows: vec![[Literals::EMPTY; 5]; ring],
            histogram: [[0; 256]; 5],
            counts: [0; 5],
            transition_counts: [0; 5],
            width: row_bytes.min(WIDTH),
            strips: if row_bytes <= WIDTH { 1 } else { STRIPS },
        }
    }

    pub(super) fn sample_row<const BPP: usize, const ALPHA: usize>(
        &mut self,
        slot: usize,
        raw: &[u8],
        above: &[u8],
        before_above: Option<&[u8]>,
        bpp: usize,
    ) {
        let out = &mut self.rows[slot];
        let previous = &mut self.previous;
        let mut fixed = 0;
        for strip in 0..self.strips {
            // Use the same strip positions as the existing residual features.
            let start = (2 * strip + 1) * (raw.len() - self.width) / 16;
            let (lo, hi, take) = strip_bounds(start, self.width, raw.len(), bpp);
            let moved = if strip % 2 == 0 {
                fixed = start;
                None
            } else {
                transition_start::<BPP, ALPHA>(raw, above, bpp, strip / 2, start, fixed)
                    .filter(|&at| at != start)
            };
            for (f, (literals, previous)) in out.iter_mut().zip(previous.iter_mut()).enumerate() {
                if strip == 0 {
                    literals.len = 0;
                    literals.transition_count = 0;
                }
                let mut current = [0; WITH_CONTEXT];
                let current = &mut current[..hi - lo];
                residuals::<BPP, ALPHA>(f, raw, above, bpp, lo, current);
                let uniform = uncovered(
                    current,
                    before_above.map(|_| previous[strip].as_slice()),
                    bpp,
                ) & take;
                let mut remaining = uniform;
                while remaining != 0 {
                    let i = remaining.trailing_zeros() as usize;
                    literals.bytes[literals.len] = current[i];
                    literals.len += 1;
                    remaining &= remaining - 1;
                }
                previous[strip][..current.len()].copy_from_slice(current);
                let transition = if let Some(start) = moved {
                    let (lo, hi, take) = strip_bounds(start, self.width, raw.len(), bpp);
                    let mut current = [0; WITH_CONTEXT];
                    let mut reference = [0; WITH_CONTEXT];
                    let current = &mut current[..hi - lo];
                    // A relocated strip must reference the same coordinate in
                    // the preceding row, not that row's own chosen transition.
                    let previous = if let Some(before) = before_above {
                        let reference = &mut reference[..hi - lo];
                        residuals::<BPP, ALPHA>(f, above, before, bpp, lo, reference);
                        Some(&reference[..])
                    } else {
                        None
                    };
                    residuals::<BPP, ALPHA>(f, raw, above, bpp, lo, current);
                    uncovered(current, previous, bpp) & take
                } else {
                    uniform
                };
                literals.transition_count += transition.count_ones() as u16;
            }
        }
    }

    pub(super) fn features(
        &mut self,
        pos: usize,
        height: usize,
        probe: &BandProbe,
    ) -> [[f32; 3]; 5] {
        if pos == 0 {
            for row in 1..(AHEAD + 1).min(height) {
                self.update(row, true);
            }
        } else {
            self.update(pos, false);
            if pos + AHEAD < height {
                self.update(pos + AHEAD, true);
            }
        }
        let ahead = AHEAD.min(height - pos - 1);
        if ahead == 0 {
            return [[0.; 3]; 5];
        }
        let scale = 1. / (ahead * self.strips * self.width) as f32;
        let prices = probe.literal_prices();
        std::array::from_fn(|f| {
            let bits: f32 = self.histogram[f]
                .iter()
                .zip(&prices)
                .map(|(&count, price)| f32::from(count) * price)
                .sum();
            [
                f32::from(self.counts[f]) * scale,
                bits * scale,
                f32::from(self.transition_counts[f]) * scale,
            ]
        })
    }

    fn update(&mut self, row: usize, add: bool) {
        let row = &self.rows[row % self.rows.len()];
        for (f, literals) in row.iter().enumerate() {
            let histogram = &mut self.histogram[f];
            for &byte in &literals.bytes[..literals.len] {
                if add {
                    histogram[byte as usize] += 1;
                } else {
                    histogram[byte as usize] -= 1;
                }
            }
            if add {
                self.counts[f] += literals.len as u16;
                self.transition_counts[f] += literals.transition_count;
            } else {
                self.counts[f] -= literals.len as u16;
                self.transition_counts[f] -= literals.transition_count;
            }
        }
    }
}

fn strip_bounds(start: usize, width: usize, bytes: usize, bpp: usize) -> (usize, usize, u32) {
    let lo = start.saturating_sub(bpp);
    let hi = (start + width + 2).min(bytes);
    (lo, hi, ((1 << width) - 1) << (start - lo))
}

fn transition_start<const BPP: usize, const ALPHA: usize>(
    raw: &[u8],
    above: &[u8],
    bpp: usize,
    quarter: usize,
    uniform: usize,
    fixed: usize,
) -> Option<usize> {
    let pixels = raw.len() / bpp;
    let first = quarter * pixels / 4;
    let end = (quarter + 1) * pixels / 4;
    if (end - first) * bpp < 2 * WIDTH {
        return None;
    }
    let start = |x: usize| (x.saturating_sub(1) * bpp).clamp(first * bpp, end * bpp - WIDTH);
    let anchor = (uniform / bpp + 1).clamp(first, end - 1);
    let (mut left, mut right) = (anchor + 1, anchor + 1);
    while left > first || right < end {
        let x = if right == end
            || (left > first && start(left - 1).abs_diff(uniform) <= start(right).abs_diff(uniform))
        {
            left -= 1;
            left
        } else {
            let x = right;
            right += 1;
            x
        };
        let at = start(x);
        if at < fixed + WIDTH && fixed < at + WIDTH {
            continue;
        }
        let i = x * bpp;
        let pixel = &raw[i..i + bpp];
        if (x > 0 && !same_pixel::<BPP, ALPHA>(pixel, &raw[i - bpp..i]))
            || !same_pixel::<BPP, ALPHA>(pixel, &above[i..i + bpp])
        {
            return Some(at);
        }
    }
    None
}

fn same_pixel<const BPP: usize, const ALPHA: usize>(a: &[u8], b: &[u8]) -> bool {
    a == b
        || (ALPHA != 0
            && alpha_zero::<BPP, ALPHA>(a.try_into().unwrap())
            && alpha_zero::<BPP, ALPHA>(b.try_into().unwrap()))
}

fn residuals<const BPP: usize, const ALPHA: usize>(
    filter: usize,
    raw: &[u8],
    above: &[u8],
    bpp: usize,
    start: usize,
    out: &mut [u8],
) {
    for (i, value) in (start..).zip(out) {
        *value = match filter {
            0 => residual::<0, BPP, ALPHA>(raw, above, bpp, i),
            1 => residual::<1, BPP, ALPHA>(raw, above, bpp, i),
            2 => residual::<2, BPP, ALPHA>(raw, above, bpp, i),
            3 => residual::<3, BPP, ALPHA>(raw, above, bpp, i),
            _ => residual::<4, BPP, ALPHA>(raw, above, bpp, i),
        };
    }
}

fn uncovered(current: &[u8], previous: Option<&[u8]>, bpp: usize) -> u32 {
    let mut one = 0;
    let mut pixel = 0;
    let mut row = 0;
    for (i, &value) in current.iter().enumerate() {
        one |= u32::from(i > 0 && value == current[i - 1]) << i;
        pixel |= u32::from(i >= bpp && value == current[i - bpp]) << i;
        row |= u32::from(previous.is_some_and(|previous| value == previous[i])) << i;
    }
    // Each distance must independently cover three or more bytes.
    !(match_runs(one) | match_runs(pixel) | match_runs(row))
}

fn match_runs(equal: u32) -> u32 {
    let starts = equal & (equal >> 1) & (equal >> 2);
    starts | (starts << 1) | (starts << 2)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn transition_search_ignores_hidden_colors_and_detects_alpha_edges() {
        let above = [0; 192];
        let mut raw = above;
        raw[6 * 4] = 255;
        assert_eq!(transition_start::<4, 1>(&raw, &above, 4, 0, 28, 0), None);
        raw[6 * 4 + 3] = 255;
        assert_eq!(
            transition_start::<4, 1>(&raw, &above, 4, 0, 28, 0),
            Some(24)
        );
        assert_eq!(
            transition_start::<4, 1>(&raw[..80], &above[..80], 4, 0, 12, 0),
            None
        );
    }

    #[test]
    fn averages_only_the_next_eight_rows() {
        let probe = BandProbe::new();
        let original = [1, 2, 3, 4];
        let changed = [5, 6, 7, 8];
        let mut lookahead = LiteralLookahead::new(4, 13);
        for y in 0..12 {
            let row = if y < 9 { &original } else { &changed };
            let previous = if y <= 9 { &original } else { &changed };
            lookahead.sample_row::<1, 0>(y, row, previous, (y > 0).then_some(previous), 1);
        }
        let price = probe.literal_prices()[0];
        assert_eq!(lookahead.features(0, 12, &probe)[0], [0.; 3]);
        for y in 1..=8 {
            let fraction = 1. / 8.min(11 - y) as f32;
            let [literals, bits, transitions] = lookahead.features(y, 12, &probe)[0];
            assert_eq!(literals, fraction);
            assert_eq!(transitions, fraction);
            assert!((bits - fraction * price).abs() < 1e-6);
        }
        for y in 9..12 {
            assert_eq!(lookahead.features(y, 12, &probe)[0], [0.; 3]);
        }
    }
}
