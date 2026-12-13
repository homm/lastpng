use super::{Histogram, distance_slot, length_slot, match_len};
use crate::bitstream::{DISTANCE_EXTRA, LENGTH_EXTRA};

const BLOCK: usize = 128 * 1024;

#[derive(Clone)]
struct Cursor {
    at: usize,
    hist: Histogram,
    bits: f64,
    stats: [f64; 7],
    paid: [f64; 3],
}

impl Cursor {
    fn cost(&self) -> f64 {
        self.parts().0
    }

    fn parts(&self) -> (f64, [f64; 3]) {
        fn entropy(counts: &[u32]) -> (f64, f64) {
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
            let literal = if counts.len() > 256 && total > 0 {
                let n = counts[..256].iter().sum::<u32>() as f64;
                n * terms[total] / total as f64
                    - counts[..256]
                        .iter()
                        .map(|&v| terms[v as usize])
                        .sum::<f64>()
            } else {
                0.
            };
            (terms[total] - sum, literal)
        }
        let extra: u32 = self.hist.0[257..]
            .iter()
            .zip(LENGTH_EXTRA)
            .chain(self.hist.1.iter().zip(DISTANCE_EXTRA))
            .map(|(&n, e)| n * u32::from(e))
            .sum();
        {
            let (ll, lit) = entropy(&self.hist.0);
            let dist = entropy(&self.hist.1).0;
            let parts = [lit, ll - lit, dist];
            (
                self.bits + ll + dist + f64::from(extra),
                std::array::from_fn(|j| self.paid[j] + parts[j]),
            )
        }
    }
}

/// Cost and match statistics for a candidate continuation.
#[derive(Clone, Copy)]
pub struct Trial {
    pub bits: f64,
    /// Literal, length and distance bits accumulated across blocks.
    pub costs: [f64; 3],
    pub pending_fraction: f64,
    /// Per byte: literals, matches, short, long, distant, first-hint matches and extra bits.
    pub rates: [f64; 7],
}

/// Incremental row trials. The caller retains the selected bytes of the band.
pub struct BandProbe {
    heads: Vec<u32>,
    undo: Vec<(u16, u32)>,
    candidates: Vec<Trial>,
    states: Vec<Cursor>,
    saved: Cursor,
}

impl BandProbe {
    pub fn new() -> Self {
        Self {
            heads: vec![u32::MAX; 65536],
            undo: Vec::new(),
            candidates: Vec::new(),
            states: Vec::new(),
            saved: Cursor {
                at: 0,
                hist: ([0; 286], [0; 30]),
                bits: 0.0,
                stats: [0.; 7],
                paid: [0.; 3],
            },
        }
    }

    /// Smoothed literal prices from the current literal/length histogram.
    pub fn literal_prices(&self) -> [f32; 256] {
        static LOG2: std::sync::LazyLock<Vec<f32>> =
            std::sync::LazyLock::new(|| (1..=BLOCK + 1).map(|n| (n as f32).log2()).collect());
        let counts = &self.saved.hist.0;
        let total = counts.iter().sum::<u32>() + counts.len() as u32;
        let total_bits = (total as f32).log2();
        std::array::from_fn(|byte| total_bits - LOG2[counts[byte] as usize])
    }

    fn parse<const TRIAL: bool>(
        &mut self,
        raw: &[u8],
        stop: usize,
        hints: &[usize],
        mut c: Cursor,
    ) -> Cursor {
        let heads = self.heads.first_chunk_mut::<65536>().unwrap();
        while c.at < stop {
            let i = c.at;
            let limit = (raw.len() - i).min(BLOCK - i % BLOCK).min(258);
            let mut len = 1;
            let mut distance = 0;
            if limit >= 3 {
                let nearest = i.wrapping_sub(heads[key(raw, i)] as usize);
                for j in 0..hints.len() + 2 {
                    let d = match j {
                        0 => nearest,
                        1 => 1,
                        _ => hints[j - 2],
                    };
                    if d == 0 || d == distance || d > i.min(32768) {
                        continue;
                    }
                    if raw[i..i + 3] != raw[i - d..i - d + 3] {
                        continue;
                    }
                    let n = match_len(raw, i, d, limit);
                    if n >= 3 && (n > len || n == len && d < distance) {
                        len = n;
                        distance = d;
                        if len == limit && distance == 1 {
                            break;
                        }
                    }
                }
            }
            if distance == 0 {
                c.hist.0[raw[i] as usize] += 1;
                c.stats[0] += 1.;
            } else {
                let length = length_slot(len as u16);
                let dist = distance_slot(distance as u16);
                c.hist.0[257 + length] += 1;
                c.hist.1[dist] += 1;
                c.stats[1] += 1.;
                c.stats[2] += f64::from(len <= 5);
                c.stats[3] += f64::from(len >= 64);
                c.stats[4] += f64::from(distance > 4096);
                c.stats[5] += f64::from(Some(&distance) == hints.first());
                c.stats[6] += f64::from(DISTANCE_EXTRA[dist] + LENGTH_EXTRA[length]);
            }
            c.at += len;
            // Match bytes repeat every distance. Keep the last occurrence of
            // each three-byte key, including the two crossing the match end.
            let first = i.max(c.at.saturating_sub(distance + 2));
            for j in first..c.at.min(raw.len().saturating_sub(2)) {
                let k = key(raw, j);
                // Only the first write to a key replaces a pre-trial position.
                let old = heads[k];
                if TRIAL && (old == u32::MAX || (old as usize) < self.saved.at) {
                    self.undo.push((k as u16, old));
                }
                heads[k] = j as u32;
            }
            if c.at.is_multiple_of(BLOCK) {
                (c.bits, c.paid) = c.parts();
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
            stats: [0.; 7],
            paid: [0.; 3],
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

    /// Keep the match window and pending bytes. Drop whole blocks so that
    /// token positions retain their alignment within the histogram block.
    pub fn trim_history(&mut self, band: &mut Vec<u8>) {
        let drop = self.saved.at.saturating_sub(32768) / BLOCK * BLOCK;
        if drop == 0 {
            return;
        }
        band.drain(..drop);
        self.saved.at -= drop;
        for pos in &mut self.heads {
            if *pos != u32::MAX {
                *pos = pos.checked_sub(drop as u32).unwrap_or(u32::MAX);
            }
        }
    }

    /// Score candidates and commit the row selected by the caller.
    pub fn select(
        &mut self,
        band: &mut Vec<u8>,
        planes: &[u8],
        stride: usize,
        hints: &[usize],
        pick: impl FnOnce(usize, &[Trial]) -> usize,
    ) -> (usize, usize) {
        let mark = band.len();
        if mark == 0 {
            self.reset();
        }
        // Leave enough lookahead for a full match and the last two hash keys.
        self.states.clear();
        self.candidates.clear();
        for row in planes.chunks_exact(stride) {
            band.extend_from_slice(row);
            let stable = self.parse::<true>(
                band,
                band.len().saturating_sub(259),
                hints,
                self.saved.clone(),
            );
            let end = self.parse::<true>(band, band.len(), hints, stable.clone());
            let n = (end.at - self.saved.at) as f64;
            let (bits, parts) = end.parts();
            self.candidates.push(Trial {
                bits,
                costs: parts,
                pending_fraction: (mark - self.saved.at) as f64 / n,
                rates: std::array::from_fn(|k| (end.stats[k] - self.saved.stats[k]) / n),
            });
            self.states.push(stable);
            for &(k, v) in self.undo.iter().rev() {
                self.heads[k as usize] = v;
            }
            band.truncate(mark);
            self.undo.clear();
        }
        let x = &self.candidates;
        let g = (0..x.len())
            .min_by(|&a, &b| x[a].bits.total_cmp(&x[b].bits))
            .unwrap();
        let winner = pick(g, x);
        let best = x[winner].bits;
        let old = self.saved.at;
        self.saved = self.states.swap_remove(winner);
        band.extend_from_slice(&planes[winner * stride..(winner + 1) * stride]);
        for i in old..self.saved.at {
            self.heads[key(band, i)] = i as u32;
        }
        (winner, (best / 8.0).ceil() as usize)
    }
}

impl Default for BandProbe {
    fn default() -> Self {
        Self::new()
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
    fn trimmed_history_matches_continuous_trials() {
        let mut full = BandProbe::new();
        let mut short = BandProbe::new();
        let (mut a, mut b) = (Vec::new(), Vec::new());
        let stride = 4093;
        for y in 0..150 {
            let planes: Vec<_> = (0..2 * stride)
                .map(|i| (i + y * (i / stride)) as u8)
                .collect();
            short.trim_history(&mut b);
            assert_eq!(
                full.select(&mut a, &planes, stride, &[stride], |g, _| g),
                short.select(&mut b, &planes, stride, &[stride], |g, _| g)
            );
            assert!(a.ends_with(&b));
        }
        assert!(b.len() < 2 * BLOCK);
    }

    #[test]
    fn correction_becomes_the_next_rows_history() {
        let mut probe = BandProbe::new();
        let mut reference = BandProbe::new();
        let mut band = Vec::new();
        let planes: Vec<_> = (0..1024)
            .map(|i| if i < 512 { 0 } else { i as u8 })
            .collect();
        for _ in 0..3 {
            let (winner, bytes) =
                probe.select(&mut band, &planes, 512, &[512], |greedy, _| 1 - greedy);
            assert!(band.ends_with(&planes[winner * 512..][..512]));
            assert_eq!(bytes, reference.band_bytes(&band, &[512]));
        }
    }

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
                let (winner, bytes) = probe.select(&mut band, &planes, stride, &hints, |g, _| g);
                assert_eq!(
                    &band[mark..],
                    &planes[winner * stride..(winner + 1) * stride]
                );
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
