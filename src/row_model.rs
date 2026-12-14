use crate::{ColorType, FilterImage};
use lastpng_deflate::internals::BandProbe;

#[path = "literal_lookahead.rs"]
mod literal_lookahead;
use literal_lookahead::LiteralLookahead;

pub(crate) const INPUT_COUNT: usize = 50 + 10 + 7 * 20 + 3;
pub(crate) const WEIGHT_COUNT: usize = INPUT_COUNT * 10 + 480 + 12 + 60 + 5;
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

#[inline(always)]
fn residual<const F: u8, const BPP: usize, const ALPHA: usize>(
    raw: &[u8],
    above: &[u8],
    bpp: usize,
    i: usize,
) -> u8 {
    // Future hidden colors are replaced by their predictor; visible neighbours
    // still use the original rows because their reconstruction is unknown.
    if ALPHA != 0
        && i % BPP < BPP - ALPHA
        && super::alpha_zero::<BPP, ALPHA>(&raw.as_chunks::<BPP>().0[i / BPP])
    {
        return 0;
    }
    if F == 0 {
        return raw[i];
    }
    let left = if F != 2 && i >= bpp { raw[i - bpp] } else { 0 };
    let up = if F >= 2 { above[i] } else { 0 };
    let corner = if F == 4 && i >= bpp {
        above[i - bpp]
    } else {
        0
    };
    raw[i].wrapping_sub(super::hidden_predict::<F>(left, up, corner))
}

impl Counts {
    fn new() -> Self {
        Self {
            pairs: vec![0; 65536].into_boxed_slice().try_into().unwrap(),
            base: 0,
        }
    }

    fn describe_row<const BPP: usize, const ALPHA: usize>(
        &mut self,
        raw: &[u8],
        above: &[u8],
        bpp: usize,
    ) -> RowFeatures {
        let mut features = RowFeatures::default();
        let mut scores = [[0i64; 3]; 5];
        let mut any = false;
        macro_rules! describe {
            ($pixel:tt, $alpha:tt) => {
                any |= self.describe_filter::<0, $pixel, $alpha>(
                    raw,
                    above,
                    bpp,
                    &mut features,
                    &mut scores,
                );
                self.describe_filter::<1, $pixel, $alpha>(
                    raw,
                    above,
                    bpp,
                    &mut features,
                    &mut scores,
                );
                self.describe_filter::<2, $pixel, $alpha>(
                    raw,
                    above,
                    bpp,
                    &mut features,
                    &mut scores,
                );
                self.describe_filter::<3, $pixel, $alpha>(
                    raw,
                    above,
                    bpp,
                    &mut features,
                    &mut scores,
                );
                self.describe_filter::<4, $pixel, $alpha>(
                    raw,
                    above,
                    bpp,
                    &mut features,
                    &mut scores,
                );
            };
        }
        if ALPHA != 0
            && raw
                .as_chunks::<BPP>()
                .0
                .iter()
                .any(super::alpha_zero::<BPP, ALPHA>)
        {
            describe!(BPP, ALPHA);
        } else {
            describe!(1, 0);
        }
        let bytes = raw.len();
        let stride = bytes + 1;
        for f in 0..5 {
            let [one, distinct, two] = scores[f];
            features.entropy[f] = [
                (count_log(stride as u32) - one) as f32 / (stride * 8) as f32,
                (count_log(bytes as u32) - two) as f32 / (bytes * 16) as f32,
                -distinct as f32 / bytes as f32,
            ];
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

    fn describe_filter<const F: u8, const BPP: usize, const ALPHA: usize>(
        &mut self,
        raw: &[u8],
        above: &[u8],
        bpp: usize,
        features: &mut RowFeatures,
        scores: &mut [[i64; 3]; 5],
    ) -> bool {
        let bytes = raw.len();
        let stride = bytes + 1;
        let f = F as usize;
        let residual = |i| residual::<F, BPP, ALPHA>(raw, above, bpp, i);
        let any = (0..bytes).any(|i| residual(i) != 0);
        if !any {
            let tagged = usize::from(F != 0);
            scores[f] = [
                count_log((stride - tagged) as u32),
                -1 - i64::from(F != 0 && bytes > 1),
                count_log((bytes - tagged) as u32),
            ];
            features.sample[f] = [0., 1.];
            return false;
        }
        if self.base > u32::MAX - stride as u32 {
            self.pairs.fill(0);
            self.base = 0;
        }
        let mut counts = [0u32; 256];
        counts[f] = 1;
        let mut previous = F;
        let mut distinct = 0i64;
        let mut two = 0i64;
        macro_rules! count {
            ($value:expr) => {{
                let value = $value;
                counts[value as usize] += 1;
                let key = u16::from_ne_bytes([previous, value]);
                let entry = &mut self.pairs[usize::from(key)];
                let old = entry.saturating_sub(self.base);
                let unseen = i64::from(old == 0);
                *entry = self.base + old + 1;
                distinct -= unseen;
                // count_log(old + 1) - count_log(old), including old == 0.
                two += i64::from(33 - old.leading_zeros()) - unseen;
                previous = value;
            }};
        }
        if ALPHA != 0 {
            let mut left = &[0; BPP];
            let mut corner = &[0; BPP];
            for (pixel, up) in raw
                .as_chunks::<BPP>()
                .0
                .iter()
                .zip(above.as_chunks::<BPP>().0)
            {
                let hidden = super::alpha_zero::<BPP, ALPHA>(pixel);
                for c in 0..BPP {
                    count!(if hidden && c < BPP - ALPHA {
                        0
                    } else {
                        pixel[c].wrapping_sub(super::hidden_predict::<F>(left[c], up[c], corner[c]))
                    });
                }
                left = pixel;
                corner = up;
            }
        } else {
            let prefix = bytes.min(bpp);
            for (&value, &up) in raw[..prefix].iter().zip(&above[..prefix]) {
                count!(value.wrapping_sub(super::hidden_predict::<F>(0, up, 0)));
            }
            for ((&value, &up), (&left, &corner)) in raw[prefix..]
                .iter()
                .zip(&above[prefix..])
                .zip(raw.iter().zip(above))
            {
                count!(value.wrapping_sub(super::hidden_predict::<F>(left, up, corner)));
            }
        }
        self.base += stride as u32;
        scores[f] = [counts.iter().copied().map(count_log).sum(), distinct, two];
        let width = bytes.min(12);
        let patches = if width == bytes { 1 } else { 8 };
        let (mut magnitude, mut zeros) = (0u32, 0u32);
        for a in 0..patches {
            let start = (2 * a + 1) * (bytes - width) / 16;
            for i in start..start + width {
                let value = residual(i);
                magnitude += u32::from(value.min(value.wrapping_neg()));
                zeros += u32::from(value == 0);
            }
        }
        features.sample[f] = [
            magnitude as f32 / (patches * width * 128) as f32,
            zeros as f32 / (patches * width) as f32,
        ];
        for k in 0..8 {
            let mut sample = [0; 4];
            let start = (2 * k + 1) * bytes.saturating_sub(4) / 16;
            for (j, value) in sample[..bytes.min(4)].iter_mut().enumerate() {
                *value = residual(start + j);
            }
            features.signature[f][k] = u32::from_le_bytes(sample);
        }
        true
    }
}

pub(crate) fn fixed_filter(image: &FilterImage<'_>) -> bool {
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
    before_above: Vec<u8>,
    signals: Vec<[[f32; 10]; 5]>,
    moments: Vec<[[f64; 20]; 5]>,
    literals: LiteralLookahead,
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
            before_above: vec![0; bytes],
            signals: vec![[[0.; 10]; 5]; window],
            moments: vec![[[0.; 20]; 5]; window],
            literals: LiteralLookahead::new(bytes, window),
        }
    }

    fn advance<const BPP: usize, const ALPHA: usize>(
        &mut self,
        image: &FilterImage<'_>,
        end: usize,
        bpp: usize,
    ) {
        let window = self.moments.len();
        while self.next < end {
            let y = self.next;
            let raw = image.layout.pack(image.rows[y], &mut self.packed);
            let above = if y > 0 && image.layout.is_packed() {
                image.rows[y - 1]
            } else {
                &self.above
            };
            let before_above = if y >= 2 && image.layout.is_packed() {
                image.rows[y - 2]
            } else {
                &self.before_above
            };
            let repeated = raw == above;
            let current = if repeated && self.repeated {
                self.previous.clone()
            } else {
                self.counts.describe_row::<BPP, ALPHA>(raw, above, bpp)
            };
            let slot = y % window;
            self.literals.sample_row::<BPP, ALPHA>(
                slot,
                raw,
                above,
                (y > 0).then_some(before_above),
                bpp,
            );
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
            if !image.layout.is_packed() {
                std::mem::swap(&mut self.above, &mut self.before_above);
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
    let (mean, w) = weights.split_at(INPUT_COUNT);
    let (inv, w) = w.split_at(INPUT_COUNT);
    let (projection, w) = w.split_at(8 * INPUT_COUNT);
    let (hidden, w) = w.split_at(480);
    let (b, w) = w.split_at(12);
    let (output, bias) = w.split_at(60);
    let mut local = [0.; 40];
    for (x, out) in inputs.iter().zip(local.chunks_exact_mut(8)) {
        let mut z = [0.; INPUT_COUNT];
        for i in 0..INPUT_COUNT {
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

pub(crate) type Inputs = [[f32; INPUT_COUNT]; 5];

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

pub(crate) fn filter(
    image: &FilterImage<'_>,
    bytes: usize,
    bpp: usize,
    exact: bool,
    choose: impl FnMut(usize, usize, &Inputs) -> usize,
    write: impl FnMut(&[u8]) -> std::io::Result<()>,
) -> std::io::Result<()> {
    use crate::BitDepth;
    if exact {
        return filter_alpha::<1, 0>(image, bytes, bpp, choose, write);
    }
    match (image.color, image.depth) {
        (ColorType::GrayscaleAlpha, BitDepth::Eight) => {
            filter_alpha::<2, 1>(image, bytes, bpp, choose, write)
        }
        (ColorType::GrayscaleAlpha, BitDepth::Sixteen) => {
            filter_alpha::<4, 2>(image, bytes, bpp, choose, write)
        }
        (ColorType::Rgba, BitDepth::Eight) => {
            filter_alpha::<4, 1>(image, bytes, bpp, choose, write)
        }
        (ColorType::Rgba, BitDepth::Sixteen) => {
            filter_alpha::<8, 2>(image, bytes, bpp, choose, write)
        }
        _ => filter_alpha::<1, 0>(image, bytes, bpp, choose, write),
    }
}

fn filter_alpha<const BPP: usize, const ALPHA: usize>(
    image: &FilterImage<'_>,
    bytes: usize,
    bpp: usize,
    mut choose: impl FnMut(usize, usize, &Inputs) -> usize,
    mut write: impl FnMut(&[u8]) -> std::io::Result<()>,
) -> std::io::Result<()> {
    crate::row_ops::with_paeth!(|filter_paeth| {
        let mut trials = BandProbe::new();
        let stride = bytes + 1;
        let hints = [stride, bpp];
        let mut previous = vec![0; bytes];
        let mut recon = Vec::new();
        let mut hidden = super::HiddenPixels::default();
        let height = image.rows.len();
        let mut trial = Vec::new();
        let mut candidates = vec![0; 5 * stride];
        let mut lookahead = Lookahead::new(bytes, height);
        let window = lookahead.moments.len();
        let mut last = 0;
        let mut freq = [0.; 5];
        let mut drift = [0.; 5];
        let mut run = 0usize;
        let mut prev_cost = 0.;
        let mut history = [0.; 3];
        let mut use_previous = true;
        image
            .layout
            .try_visit_rows(image.rows, &[], |pos, raw, above| {
                trials.trim_history(&mut trial);
                lookahead.advance::<BPP, ALPHA>(image, height.min(pos + 256), bpp);
                let literals = lookahead.literals.features(pos, height, &trials);
                let original_above = above;
                let reconstructed_above = use_previous && pos > 0;
                let above = if use_previous { &previous } else { above };
                {
                    let original_above = if pos == 0 { above } else { original_above };
                    for (f, plane) in candidates.chunks_exact_mut(stride).enumerate() {
                        plane[0] = f as u8;
                        crate::filter_span(
                            raw,
                            original_above,
                            bpp,
                            f as u8,
                            0,
                            &mut plane[1..],
                            &filter_paeth,
                        );
                    }
                }
                if ALPHA != 0
                    && (reconstructed_above
                        || raw
                            .as_chunks::<BPP>()
                            .0
                            .iter()
                            .any(super::alpha_zero::<BPP, ALPHA>))
                {
                    hidden.prepare::<BPP, ALPHA>(
                        raw,
                        reconstructed_above.then_some(original_above),
                        above,
                    );
                    use_previous = hidden.any;
                    if hidden.any || hidden.above_changed {
                        recon.resize(5 * bytes, 0);
                        for (f, (plane, row)) in candidates
                            .chunks_exact_mut(stride)
                            .zip(recon.chunks_exact_mut(bytes))
                            .enumerate()
                        {
                            match f {
                                0 => super::patch_hidden::<0, BPP, ALPHA>(
                                    raw, above, plane, row, &hidden, true,
                                ),
                                1 => super::patch_hidden::<1, BPP, ALPHA>(
                                    raw, above, plane, row, &hidden, true,
                                ),
                                2 => super::patch_hidden::<2, BPP, ALPHA>(
                                    raw, above, plane, row, &hidden, true,
                                ),
                                3 => super::patch_hidden::<3, BPP, ALPHA>(
                                    raw, above, plane, row, &hidden, true,
                                ),
                                4 => super::patch_hidden::<4, BPP, ALPHA>(
                                    raw, above, plane, row, &hidden, true,
                                ),
                                _ => unreachable!(),
                            }
                        }
                    }
                } else {
                    use_previous = false;
                }
                let candidates = &*candidates;
                let moments = &lookahead.moments;
                let signals = &lookahead.signals;

                let (best, _) = trials.select(&mut trial, candidates, stride, &hints, |g, x| {
                    let mut inputs = [[0f32; INPUT_COUNT]; 5];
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
                        let current = &signals[pos % window][f];
                        z[38..48].copy_from_slice(current);
                        z[48] = f32::from(image.transparency.is_some());
                        z[49] = (image.palette.map_or(0, |p| p.len() / 3) as f32) / 256.;
                        // A single row has no spread. At the bottom, repeat the last row.
                        z[50..60].copy_from_slice(&signals[(pos + 1).min(height - 1) % window][f]);
                        z[INPUT_COUNT - literals[f].len()..].copy_from_slice(&literals[f]);
                    }
                    for k in 1..8 {
                        let offset = 60 + (k - 1) * 20;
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
                                inputs[f][offset + j] = mean as f32;
                                inputs[f][offset + 10 + j] =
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
                    let row = &mut recon[best * bytes..(best + 1) * bytes];
                    for (dst, src) in row[..hidden.tail * BPP]
                        .as_chunks_mut::<BPP>()
                        .0
                        .iter_mut()
                        .zip(raw.as_chunks::<BPP>().0)
                    {
                        if !super::alpha_zero::<BPP, ALPHA>(src) {
                            dst[..BPP - ALPHA].copy_from_slice(&src[..BPP - ALPHA]);
                        }
                        dst[BPP - ALPHA..].copy_from_slice(&src[BPP - ALPHA..]);
                    }
                    match best {
                        0 => {
                            super::reconstruct_hidden_tail::<0, BPP, ALPHA>(row, above, hidden.tail)
                        }
                        1 => {
                            super::reconstruct_hidden_tail::<1, BPP, ALPHA>(row, above, hidden.tail)
                        }
                        2 => {
                            super::reconstruct_hidden_tail::<2, BPP, ALPHA>(row, above, hidden.tail)
                        }
                        3 => {
                            super::reconstruct_hidden_tail::<3, BPP, ALPHA>(row, above, hidden.tail)
                        }
                        4 => {
                            super::reconstruct_hidden_tail::<4, BPP, ALPHA>(row, above, hidden.tail)
                        }
                        _ => unreachable!(),
                    }
                    use_previous = row != raw;
                    if use_previous {
                        previous.copy_from_slice(row);
                    }
                }
                write(&candidates[best * stride..][..stride])
            })
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    impl Counts {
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

    #[test]
    fn direct_statistics_match_filtered_bytes_with_hidden_colors_zeroed() {
        for bpp in [1, 2, 3, 4, 6, 8] {
            for pixels in [1, 2, 3, 4, 13, 31, 128] {
                for pattern in 0..5 {
                    let bytes = pixels * bpp;
                    let raw: Vec<u8> = (0..bytes)
                        .map(|i| match pattern {
                            0 => 0,
                            1 => 1,
                            4 if i < bytes / 2 => 0,
                            _ => (i * 73 + i / 7 * 19) as u8,
                        })
                        .collect();
                    let above: Vec<u8> = if pattern == 4 {
                        vec![0; bytes]
                    } else if pattern == 3 {
                        raw.clone()
                    } else {
                        (0..bytes).map(|i| (i * 37 + 11) as u8).collect()
                    };
                    for alpha_bytes in [0, 1, 2] {
                        if alpha_bytes == 1 && ![2, 4].contains(&bpp)
                            || alpha_bytes == 2 && ![4, 8].contains(&bpp)
                        {
                            continue;
                        }
                        let mut raw = raw.clone();
                        if alpha_bytes != 0 {
                            for (i, pixel) in raw.chunks_exact_mut(bpp).enumerate() {
                                let alpha = &mut pixel[bpp - alpha_bytes..];
                                alpha.fill(255);
                                if pattern == 0 {
                                    continue;
                                }
                                match (i + pattern) % 4 {
                                    0 => alpha.fill(0),
                                    1 if alpha_bytes == 2 => alpha[0] = 0,
                                    2 if alpha_bytes == 2 => alpha[1] = 0,
                                    _ => {}
                                }
                            }
                        }
                        let stride = bytes + 1;
                        let mut planes = vec![0; 5 * stride];
                        crate::row_ops::with_paeth!(|filter_paeth| {
                            for (f, plane) in planes.chunks_exact_mut(stride).enumerate() {
                                plane[0] = f as u8;
                                crate::filter_span(
                                    &raw,
                                    &above,
                                    bpp,
                                    f as u8,
                                    0,
                                    &mut plane[1..],
                                    &filter_paeth,
                                );
                                if alpha_bytes != 0 {
                                    for (pixel, residual) in
                                        raw.chunks_exact(bpp).zip(plane[1..].chunks_exact_mut(bpp))
                                    {
                                        if pixel[bpp - alpha_bytes..].iter().all(|&a| a == 0) {
                                            residual[..bpp - alpha_bytes].fill(0);
                                        }
                                    }
                                }
                            }
                        });
                        let mut expected = Counts::new();
                        let mut actual = Counts::new();
                        expected.base = u32::MAX - stride as u32;
                        actual.base = expected.base;
                        let expected = expected.describe(&planes, stride);
                        let actual = match (bpp, alpha_bytes) {
                            (_, 0) => actual.describe_row::<1, 0>(&raw, &above, bpp),
                            (2, 1) => actual.describe_row::<2, 1>(&raw, &above, bpp),
                            (4, 1) => actual.describe_row::<4, 1>(&raw, &above, bpp),
                            (4, 2) => actual.describe_row::<4, 2>(&raw, &above, bpp),
                            (8, 2) => actual.describe_row::<8, 2>(&raw, &above, bpp),
                            _ => unreachable!(),
                        };
                        assert_eq!(actual.entropy, expected.entropy);
                        assert_eq!(actual.signature, expected.signature);
                        assert_eq!(actual.sample, expected.sample);
                        assert_eq!(actual.gap, expected.gap);
                        assert_eq!(actual.vote, expected.vote);
                    }
                }
            }
        }
    }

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
