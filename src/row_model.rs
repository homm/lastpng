use crate::{ColorType, RowImage};
use lastpng_deflate::internals::BandProbe;

pub(crate) const WEIGHT_COUNT: usize = 210 * 10 + 480 + 12 + 60 + 5;
static WEIGHTS: std::sync::LazyLock<Result<[f32; WEIGHT_COUNT], String>> =
    std::sync::LazyLock::new(|| {
        let file;
        let bytes = match std::env::var_os("LASTPNG_MAX_EFFORT_MODEL").filter(|p| !p.is_empty()) {
            Some(path) => {
                file = std::fs::read(&path)
                    .map_err(|e| format!("LASTPNG_MAX_EFFORT_MODEL {path:?}: {e}"))?;
                file.as_slice()
            }
            None => include_bytes!("../models/rows.f32le").as_slice(),
        };
        if bytes.len() != WEIGHT_COUNT * 4 {
            return Err(format!(
                "LASTPNG_MAX_EFFORT_MODEL expected {} bytes, got {}",
                WEIGHT_COUNT * 4,
                bytes.len()
            ));
        }
        let weights =
            std::array::from_fn(|i| f32::from_le_bytes(bytes[i * 4..][..4].try_into().unwrap()));
        if weights.iter().any(|w| !w.is_finite()) {
            return Err("LASTPNG_MAX_EFFORT_MODEL contains non-finite weights".into());
        }
        Ok(weights)
    });

#[derive(Clone, Default)]
struct RowFeatures {
    entropy: [[f32; 3]; 5],
    signature: [[u32; 8]; 5],
    sample: [[f32; 2]; 5],
    gap: [[f32; 3]; 5],
    vote: [usize; 3],
}

struct Counts {
    pairs: Box<[u32; 65536]>,
    base: u32,
}

fn count_log(n: u32) -> i64 {
    if n == 0 {
        return 0;
    }
    let k = n.ilog2();
    i64::from(n) * i64::from(k) + 2 * i64::from(n - (1 << k))
}

impl Counts {
    fn new() -> Self {
        Self {
            pairs: vec![0; 65536].into_boxed_slice().try_into().unwrap(),
            base: 0,
        }
    }

    fn describe(&mut self, planes: &[u8], stride: usize) -> RowFeatures {
        let bytes = stride - 1;
        let width = bytes.min(12);
        let mut features = RowFeatures::default();
        let mut scores = [[0i64; 3]; 5];
        for (f, plane) in planes.chunks_exact(stride).enumerate() {
            // Flat residuals are frequent after Up and Sub. Only the filter
            // byte can contribute a second symbol or byte pair.
            if plane[1..].iter().all(|&b| b == 0) {
                let tagged = usize::from(f != 0);
                scores[f] = [
                    count_log((stride - tagged) as u32),
                    -1 - i64::from(f != 0 && bytes > 1),
                    count_log((bytes - tagged) as u32),
                ];
                features.sample[f] = [0.0, 1.0];
                continue;
            }
            let mut counts = [0u32; 256];
            counts[plane[0] as usize] = 1;
            // Each plane owns a disjoint range of counts. Older entries mean zero.
            if self.base > u32::MAX - stride as u32 {
                self.pairs.fill(0);
                self.base = 0;
            }
            for pair in plane.windows(2) {
                counts[pair[1] as usize] += 1;
                let key = u16::from_ne_bytes([pair[0], pair[1]]);
                let entry = &mut self.pairs[usize::from(key)];
                if *entry <= self.base {
                    *entry = self.base + 1;
                    scores[f][1] -= 1;
                } else {
                    // Exact difference count_log(n + 1) - count_log(n) for n > 0.
                    scores[f][2] += i64::from((*entry - self.base).ilog2() + 2);
                    *entry += 1;
                }
            }
            self.base += stride as u32;
            scores[f][0] = counts.iter().copied().map(count_log).sum();
            let (mut magnitude, mut zeros) = (0u32, 0u32);
            // Short rows give the same patch at all eight sample positions.
            let patches = if width == bytes { 1 } else { 8 };
            for a in 0..patches {
                let k = 1 + (2 * a + 1) * (bytes - width) / 16;
                for &v in &plane[k..k + width] {
                    magnitude += u32::from(v.min(v.wrapping_neg()));
                    zeros += u32::from(v == 0);
                }
            }
            features.sample[f] = [
                magnitude as f32 / (patches * width * 128) as f32,
                zeros as f32 / (patches * width) as f32,
            ];
        }
        let any = planes[1..stride].iter().any(|&v| v != 0);
        for (f, plane) in planes.chunks_exact(stride).enumerate() {
            let [one, distinct, two] = scores[f];
            features.entropy[f] = [
                (count_log(stride as u32) - one) as f32 / (stride * 8) as f32,
                (count_log(bytes as u32) - two) as f32 / (bytes * 16) as f32,
                -distinct as f32 / bytes as f32,
            ];
            if bytes < 4 {
                let mut sample = [0; 4];
                sample[..bytes].copy_from_slice(&plane[1..]);
                features.signature[f].fill(u32::from_le_bytes(sample));
            } else {
                for k in 0..8 {
                    let start = 1 + (2 * k + 1) * (bytes - 4) / 16;
                    features.signature[f][k] =
                        u32::from_le_bytes(plane[start..start + 4].try_into().unwrap());
                }
            }
        }
        for j in 0..3 {
            let mut best = 0;
            for f in 1..5 {
                if scores[f][j] > scores[best][j] {
                    best = f;
                }
            }
            features.vote[j] = if any { best } else { 0 };
            for f in 0..5 {
                features.gap[f][j] =
                    ((scores[best][j] - scores[f][j]) as f64 / stride as f64) as f32;
            }
        }
        features
    }
}

// Each filter reconstructs its own RGB values beneath fully transparent pixels.
fn hidden_candidates(raw: &[u8], above: &[u8], planes: &mut [u8], recon: &mut [u8]) {
    for (f, (plane, row)) in planes
        .chunks_exact_mut(raw.len() + 1)
        .zip(recon.chunks_exact_mut(raw.len()))
        .enumerate()
    {
        for x in 0..raw.len() {
            let left = if x >= 4 { row[x - 4] } else { 0 };
            let corner = if x >= 4 { above[x - 4] } else { 0 };
            let pred = match f {
                0 => 0,
                1 => left,
                2 => above[x],
                3 => ((left as u16 + above[x] as u16) / 2) as u8,
                _ => crate::paeth(left, above[x], corner),
            };
            row[x] = if x % 4 != 3 && raw[x | 3] == 0 {
                pred
            } else {
                raw[x]
            };
            plane[x + 1] = row[x].wrapping_sub(pred);
        }
    }
}

pub(crate) fn fixed_filter(image: &RowImage<'_>) -> bool {
    image.color == ColorType::Indexed
        && matches!(image.depth, crate::BitDepth::Two | crate::BitDepth::Four)
}

fn signals(r: &RowFeatures, f: usize) -> [f32; 6] {
    let [one, pairs, two] = r.gap[f];
    [
        one,
        two,
        pairs * 4.,
        r.vote.iter().filter(|&&v| v == f).count() as f32 / 3.,
        r.sample[f][0],
        r.sample[f][1],
    ]
}

// Each row contributes ten signals to eight future intervals. Keep the
// prefix sums in training order.
struct Lookahead {
    counts: Counts,
    previous: RowFeatures,
    repeated: bool,
    next: usize,
    packed: Vec<u8>,
    above: Vec<u8>,
    planes: Vec<Vec<u8>>,
    signals: Vec<[[f32; 10]; 5]>,
    moments: Vec<[[f64; 20]; 5]>,
}

impl Lookahead {
    fn new(bytes: usize, height: usize) -> Self {
        let window = height.min(256) + 1;
        Self {
            counts: Counts::new(),
            previous: RowFeatures::default(),
            repeated: false,
            next: 0,
            packed: Vec::new(),
            above: vec![0; bytes],
            planes: vec![Vec::new(); height.min(256)],
            signals: vec![[[0.; 10]; 5]; window],
            moments: vec![[[0.; 20]; 5]; window],
        }
    }

    fn advance(
        &mut self,
        image: &RowImage<'_>,
        end: usize,
        bpp: usize,
        paeth: &impl Fn(&[u8], &[u8], &[u8], &[u8], &mut [u8]),
    ) {
        let window = self.moments.len();
        while self.next < end {
            let y = self.next;
            let raw = image.layout.pack(image.rows[y], &mut self.packed);
            let above = if y > 0 && image.layout == crate::PixelLayout::Packed {
                image.rows[y - 1]
            } else {
                &self.above
            };
            let repeated = raw == above;
            let slot = y % self.planes.len();
            let planes = &mut self.planes[slot];
            let current = if repeated && self.repeated {
                planes.clear();
                self.previous.clone()
            } else {
                planes.resize(5 * (raw.len() + 1), 0);
                for (f, plane) in planes.chunks_exact_mut(raw.len() + 1).enumerate() {
                    plane[0] = f as u8;
                    crate::filter_span(raw, above, bpp, f as u8, 0, &mut plane[1..], paeth);
                }
                self.counts.describe(planes, raw.len() + 1)
            };
            let slot = y % window;
            let [prev, next] = self
                .moments
                .get_disjoint_mut([slot, (slot + 1) % window])
                .unwrap();
            for f in 0..5 {
                let v = &mut self.signals[slot][f];
                v[..6].copy_from_slice(&signals(&current, f));
                v[6..9].copy_from_slice(&current.entropy[f]);
                v[9] = if y == 0 {
                    1.
                } else {
                    current.signature[f]
                        .iter()
                        .zip(self.previous.signature[f])
                        .filter(|(a, b)| **a == *b)
                        .count() as f32
                        / 8.
                };
                for (j, &value) in v.iter().enumerate() {
                    let value = f64::from(value);
                    next[f][j] = prev[f][j] + value;
                    next[f][10 + j] = prev[f][10 + j] + value * value;
                }
            }
            if image.layout != crate::PixelLayout::Packed {
                std::mem::swap(&mut self.packed, &mut self.above);
            }
            self.previous = current;
            self.repeated = repeated;
            self.next += 1;
        }
    }
}

fn affine(input: &[f32], weights: &[f32], out: &mut [f32]) {
    for (&x, row) in input.iter().zip(weights.chunks_exact(out.len())) {
        if x != 0. {
            for (y, &w) in out.iter_mut().zip(row) {
                *y += x * w;
            }
        }
    }
}

// The checkpoint folds the shared lookahead projection into the first layer.
// All five filter embeddings feed one five-output network.
pub(crate) fn predict(inputs: &Inputs, weights: &[f32; WEIGHT_COUNT]) -> [f32; 5] {
    let (mean, w) = weights.split_at(210);
    let (inv, w) = w.split_at(210);
    let (projection, w) = w.split_at(1680);
    let (hidden, w) = w.split_at(480);
    let (b, w) = w.split_at(12);
    let (output, bias) = w.split_at(60);
    let mut local = [0.; 40];
    for (x, out) in inputs.iter().zip(local.chunks_exact_mut(8)) {
        let mut z = [0.; 210];
        for i in 0..210 {
            z[i] = ((x[i] - mean[i]) * inv[i]).clamp(-5., 5.);
        }
        let mut sums = [0.; 8];
        affine(&z, projection, &mut sums);
        out.copy_from_slice(&sums);
    }
    let mut h: [f32; 12] = b.try_into().unwrap();
    affine(&local.map(|v| v.max(0.)), hidden, &mut h);
    let mut scores: [f32; 5] = bias.try_into().unwrap();
    affine(&h.map(|v| v.max(0.)), output, &mut scores);
    for f in 0..5 {
        scores[f] += (-0.55 * inputs[f][0]).max(-12.);
    }
    scores
}

pub(crate) type Inputs = [[f32; 210]; 5];

pub(crate) fn winner(greedy: usize, scores: [f32; 5]) -> usize {
    (0..5).fold(greedy, |a, b| if scores[b] > scores[a] { b } else { a })
}

pub(super) fn choose(
    level: crate::Level,
) -> Result<impl Fn(usize, usize, &Inputs) -> usize, String> {
    let weights = if matches!(level, crate::Level::MaxEffort) {
        Some(WEIGHTS.as_ref().map_err(Clone::clone)?)
    } else {
        None
    };
    Ok(move |_, greedy, inputs: &Inputs| {
        weights.map_or(greedy, |w| winner(greedy, predict(inputs, w)))
    })
}

pub(super) fn filter(
    image: &RowImage<'_>,
    bytes: usize,
    bpp: usize,
    mut choose: impl FnMut(usize, usize, &Inputs) -> usize,
    mut write: impl FnMut(&[u8]) -> std::io::Result<()>,
) -> std::io::Result<()> {
    crate::row_ops::with_paeth!(|filter_paeth| {
        let mut trials = BandProbe::new();
        let stride = bytes + 1;
        let hints = [stride, bpp];
        let rgba = image.color == ColorType::Rgba && image.depth == crate::BitDepth::Eight;
        let mut planes = vec![0; 5 * stride];
        for (f, plane) in planes.chunks_exact_mut(stride).enumerate() {
            plane[0] = f as u8;
        }
        let mut previous = vec![0; bytes];
        let mut recon = Vec::new();
        let height = image.rows.len();
        let mut trial = Vec::new();
        let mut lookahead = Lookahead::new(bytes, height);
        let window = lookahead.moments.len();
        let mut last = 0;
        let mut freq = [0.; 5];
        let mut drift = [0.; 5];
        let mut run = 0usize;
        let mut prev_cost = 0.;
        let mut history = [0.; 4];
        let mut use_previous = true;
        image
            .layout
            .try_visit_rows(image.rows, &[], |pos, raw, above| {
                trials.trim_history(&mut trial);
                lookahead.advance(image, height.min(pos + 256), bpp, &filter_paeth);
                let cached = &lookahead.planes[pos % lookahead.planes.len()];
                let reconstructed_above = use_previous && pos > 0;
                let above = if use_previous { &previous } else { above };
                use_previous = rgba && raw.chunks_exact(4).any(|p| p[3] == 0);
                let candidates = if use_previous {
                    recon.resize(5 * bytes, 0);
                    hidden_candidates(raw, above, &mut planes, &mut recon);
                    &planes
                } else if !reconstructed_above && !cached.is_empty() {
                    cached
                } else {
                    for (f, plane) in planes.chunks_exact_mut(stride).enumerate() {
                        crate::filter_span(
                            raw,
                            above,
                            bpp,
                            f as u8,
                            0,
                            &mut plane[1..],
                            &filter_paeth,
                        );
                    }
                    &planes
                };

                let (best, _) = trials.select(&mut trial, candidates, stride, &hints, |g, x| {
                    let moments = &lookahead.moments;
                    let mut inputs = [[0f32; 210]; 5];
                    for f in 0..5 {
                        let z = &mut inputs[f];
                        let gap = x[f].bits - x[g].bits;
                        let log_gap = (gap / 8.).ln_1p();
                        z[0] = log_gap as f32;
                        z[1] = (gap / stride as f64) as f32;
                        z[2] = ((x[g].bits - prev_cost) / stride as f64) as f32;
                        z[3] = f32::from(f == g);
                        if f < 4 {
                            z[4 + f] = 1.;
                        }
                        z[8] = ((stride as f64).log2() / 12.) as f32;
                        z[9] = f32::from(f == last && pos > 0);
                        z[10] = x[f].pending_fraction as f32;
                        z[11..18].copy_from_slice(&x[f].rates.map(|v| v as f32));
                        for j in 0..3 {
                            z[18 + j] = ((x[f].costs[j] - history[j]) / stride as f64) as f32;
                            z[21 + j] = ((x[f].costs[j] - x[g].costs[j]) / stride as f64) as f32;
                        }
                        z[24] = f32::from(pos == 0);
                        z[25] = bpp as f32 / 4.;
                        z[26] = image.depth as usize as f32 / 8.;
                        match image.color {
                            ColorType::Grayscale => z[27] = 1.,
                            ColorType::Rgb => z[28] = 1.,
                            ColorType::Indexed => z[29] = 1.,
                            ColorType::GrayscaleAlpha => z[30] = 1.,
                            ColorType::Rgba => {}
                        }
                        z[31] = f32::from(use_previous);
                        z[32] = (pos as f64 / image.height as f64) as f32;
                        z[33] = (((pos + 1) as f64).log2() / 12.) as f32;
                        z[34] = (((image.height as usize - pos) as f64).log2() / 12.) as f32;
                        z[35] = if f == last {
                            run.min(64) as f32 / 64.
                        } else {
                            0.
                        };
                        z[36] = freq[f] as f32;
                        z[37] = drift[f] as f32;
                        drift[f] = drift[f] * 0.875 + 0.125 * log_gap;
                        let current = &lookahead.signals[pos % window][f];
                        z[38..48].copy_from_slice(current);
                        z[48] = f32::from(image.transparency.is_some());
                        z[49] = (image.palette.map_or(0, |p| p.len() / 3) as f32) / 256.;
                    }
                    for k in 0..8 {
                        let first = 1usize << k;
                        let end = first * 2;
                        let lo = (pos + first).min(height - 1);
                        let hi = (pos + end).min(height);
                        let low = &moments[lo % window];
                        let high = &moments[hi % window];
                        let count = (hi - lo) as f64;
                        for f in 0..5 {
                            for j in 0..10 {
                                let mean = (high[f][j] - low[f][j]) / count;
                                let sq = (high[f][10 + j] - low[f][10 + j]) / count;
                                inputs[f][50 + k * 20 + j] = mean as f32;
                                inputs[f][60 + k * 20 + j] =
                                    (sq - mean * mean).max(0.).sqrt() as f32;
                            }
                        }
                    }

                    let f = choose(pos, g, &inputs);
                    for i in 0..5 {
                        freq[i] = freq[i] * 0.875 + 0.125 * f64::from(i == f);
                    }
                    run = if f == last { run + 1 } else { 1 };
                    history = x[f].costs;
                    prev_cost = x[f].bits;
                    f
                });
                last = best;
                if use_previous {
                    previous.copy_from_slice(&recon[best * bytes..(best + 1) * bytes]);
                }
                write(&candidates[best * stride..][..stride])
            })
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pair_entropy_survives_counter_wrap_between_filters() {
        let mut counts = Counts::new();
        counts.base = u32::MAX - 6;
        let mut planes = [1; 30];
        for (f, plane) in planes.chunks_exact_mut(6).enumerate() {
            plane[0] = f as u8;
        }
        let features = counts.describe(&planes, 6);
        // Filter 1 has five identical pairs. The others have counts 1 and 4.
        for (f, entropy) in features.entropy.iter().enumerate() {
            let expected = if f == 1 {
                0
            } else {
                count_log(5) - count_log(4)
            };
            assert_eq!(entropy[1], expected as f32 / 80.);
        }
    }
}
