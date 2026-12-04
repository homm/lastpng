use super::{Histogram, distance_slot, length_slot, match_len};
use crate::bitstream::{DISTANCE_EXTRA, LENGTH_EXTRA};

const BLOCK: usize = 128 * 1024;

#[derive(Clone)]
struct Cursor {
    at: usize,
    hist: Histogram,
    bits: f64,
}

impl Cursor {
    fn cost(&self) -> f64 {
        fn entropy(counts: &[u32]) -> f64 {
            static TERMS: std::sync::LazyLock<Vec<f64>> = std::sync::LazyLock::new(|| {
                (0..=BLOCK)
                    .map(|n| n as f64 * (n.max(1) as f64).log2())
                    .collect()
            });
            let terms = &*TERMS;
            let mut total = 0usize;
            let mut sum = 0.0;
            for &n in counts {
                total += n as usize;
                sum += terms[n as usize];
            }
            terms[total] - sum
        }
        let extra: u32 = self.hist.0[257..]
            .iter()
            .zip(LENGTH_EXTRA)
            .chain(self.hist.1.iter().zip(DISTANCE_EXTRA))
            .map(|(&n, e)| n * u32::from(e))
            .sum();
        self.bits + entropy(&self.hist.0) + entropy(&self.hist.1) + f64::from(extra)
    }
}

/// Greedy row competitor. The caller retains the selected bytes of the band.
pub struct BandProbe {
    heads: Vec<u32>,
    undo: Vec<(u16, u32)>,
    winning: Vec<(u16, u32)>,
    saved: Cursor,
}

impl BandProbe {
    pub fn new() -> Self {
        Self {
            heads: vec![u32::MAX; 65536],
            undo: Vec::new(),
            winning: Vec::new(),
            saved: Cursor {
                at: 0,
                hist: ([0; 286], [0; 30]),
                bits: 0.0,
            },
        }
    }

    fn parse<const TRIAL: bool>(
        &mut self,
        raw: &[u8],
        stop: usize,
        hints: &[usize],
        mut c: Cursor,
    ) -> Cursor {
        while c.at < stop {
            let i = c.at;
            let limit = (raw.len() - i).min(BLOCK - i % BLOCK).min(258);
            let mut len = 1;
            let mut distance = 0;
            if limit >= 3 {
                let nearest = i.wrapping_sub(self.heads[key(raw, i)] as usize);
                for d in [nearest, 1].into_iter().chain(hints.iter().copied()) {
                    if d == 0 || d > i.min(32768) {
                        continue;
                    }
                    let n = match_len(raw, i, d, limit);
                    if n >= 3 && (n > len || n == len && d < distance) {
                        len = n;
                        distance = d;
                    }
                }
            }
            if distance == 0 {
                c.hist.0[raw[i] as usize] += 1;
            } else {
                c.hist.0[257 + length_slot(len as u16)] += 1;
                c.hist.1[distance_slot(distance as u16)] += 1;
            }
            c.at += len;
            for j in i..c.at.min(raw.len().saturating_sub(2)) {
                let k = key(raw, j);
                if TRIAL {
                    self.undo.push((k as u16, self.heads[k]));
                }
                self.heads[k] = j as u32;
            }
            if c.at % BLOCK == 0 {
                c.bits = c.cost();
                c.hist = ([0; 286], [0; 30]);
            }
        }
        c
    }

    fn reset(&mut self) {
        self.heads.fill(u32::MAX);
        self.saved = Cursor {
            at: 0,
            hist: ([0; 286], [0; 30]),
            bits: 0.0,
        };
    }

    /// Estimate a whole band's encoded size in bytes. Resets the row history.
    pub fn band_bytes(&mut self, raw: &[u8], hints: &[usize]) -> usize {
        self.reset();
        (self
            .parse::<false>(raw, raw.len(), hints, self.saved.clone())
            .cost()
            / 8.0)
            .ceil() as usize
    }

    /// Append the cheapest candidate and return its index and estimated total band bytes.
    /// Start with an empty band, then keep it unchanged between calls. Supply one
    /// or more consecutive rows of `stride` bytes and the same distance hints throughout.
    pub fn append_best(
        &mut self,
        band: &mut Vec<u8>,
        planes: &[u8],
        stride: usize,
        hints: &[usize],
    ) -> (usize, usize) {
        let mark = band.len();
        if mark == 0 {
            self.reset();
        }
        // Leave enough lookahead for a full match and the last two hash keys.
        let mut committed = self.saved.clone();
        let mut best = f64::INFINITY;
        let mut winner = 0;
        for (f, row) in planes.chunks_exact(stride).enumerate() {
            band.extend_from_slice(row);
            let stable = self.parse::<true>(
                band,
                band.len().saturating_sub(259),
                hints,
                self.saved.clone(),
            );
            let count = self.undo.len();
            let score = self
                .parse::<true>(band, band.len(), hints, stable.clone())
                .cost();
            for &(k, v) in self.undo.iter().rev() {
                self.heads[k as usize] = v;
            }
            band.truncate(mark);
            if score < best {
                best = score;
                winner = f;
                committed = stable;
                self.undo.truncate(count);
                std::mem::swap(&mut self.winning, &mut self.undo);
            }
            self.undo.clear();
        }
        // Every committed byte inserts one key, in input order.
        for (i, &(k, _)) in self.winning.iter().enumerate() {
            self.heads[k as usize] = (self.saved.at + i) as u32;
        }
        self.saved = committed;
        band.extend_from_slice(&planes[winner * stride..(winner + 1) * stride]);
        (winner, (best / 8.0).ceil() as usize)
    }
}

fn key(data: &[u8], i: usize) -> usize {
    let word = u32::from_le_bytes([data[i], data[i + 1], data[i + 2], 0]);
    (word.wrapping_mul(0x1e35a7bd) >> 16) as usize
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn selected_score_matches_independent_parse_across_rows_and_blocks() {
        let mut probe = BandProbe::new();
        let mut reference = BandProbe::new();
        for (stride, rows) in [(13, 30), (257, 9), (4097, 34), (131081, 2), (1, 3)] {
            let hints = [stride, 4];
            let mut band = Vec::new();
            for y in 0..rows {
                let planes: Vec<u8> = (0..5 * stride)
                    .map(|i| ((i % 73 + y + i / stride) % (3 + i / stride)) as u8)
                    .collect();
                let mark = band.len();
                let (winner, bytes) = probe.append_best(&mut band, &planes, stride, &hints);
                assert_eq!(&band[mark..], &planes[winner * stride..(winner + 1) * stride]);
                assert_eq!(bytes, reference.band_bytes(&band, &hints));
                for candidate in planes.chunks_exact(stride) {
                    let mut other = band[..mark].to_vec();
                    other.extend_from_slice(candidate);
                    assert!(bytes <= reference.band_bytes(&other, &hints));
                }
            }
        }
    }
}
