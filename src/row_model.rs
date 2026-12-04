use crate::{ColorType, RowImage};
use std::{collections::HashSet, ffi::c_void, ptr::NonNull};

// Input-major weights for 64 inputs × 24 ReLU units, followed by 24 biases
// and 24 output weights. Decode at compile time, including on big-endian hosts.
static WEIGHTS: [f32; 1584] = {
    let bytes: &[u8; 6336] = include_bytes!("../models/higher.f32le");
    let mut weights = [0.0; 1584];
    let mut i = 0;
    while i < weights.len() {
        let j = i * 4;
        weights[i] = f32::from_le_bytes([bytes[j], bytes[j + 1], bytes[j + 2], bytes[j + 3]]);
        i += 1;
    }
    weights
};

// Sample the original color values, even if the encoder later replaces RGB
// beneath zero alpha with a transparency key. Pairs never cross a row.
fn pair_margins(source: &RowImage<'_>, channels: usize) -> [f32; 2] {
    let width = source.width as usize;
    let height = source.height as usize;
    let input_channels = if source.layout == crate::PixelLayout::Rgbx {
        4
    } else {
        source.color.samples()
    };
    let patch_w = width.min(48);
    let patch_h = height.min(6).min((32000 / (1 + width * channels)).max(1));
    let pairs = (patch_w * channels - 1) * patch_h;
    let mut margins = [0.0; 12];
    for (j, margin) in margins.iter_mut().enumerate() {
        let x0 = ((2 * ((5 * j) % 12) + 1) as u64 * (width - patch_w) as u64 / 24) as usize;
        let y0 = ((2 * j + 1) as u64 * (height - patch_h) as u64 / 24) as usize;
        let mut seen = [[0u64; 1024]; 5];
        let mut distinct = [0i32; 5];
        for y in y0..y0 + patch_h {
            let row = source.rows[y];
            let above = y.checked_sub(1).map(|i| source.rows[i]);
            let mut prev = [0u8; 5];
            for x in x0..x0 + patch_w {
                for ch in 0..channels {
                    let i = x * input_channels + ch;
                    let (p, a, b, c) = (
                        row[i],
                        if x > 0 { row[i - input_channels] } else { 0 },
                        above.map_or(0, |r| r[i]),
                        if x > 0 {
                            above.map_or(0, |r| r[i - input_channels])
                        } else {
                            0
                        },
                    );
                    for (f, predictor) in [
                        0,
                        a,
                        b,
                        ((u16::from(a) + u16::from(b)) / 2) as u8,
                        crate::paeth(a, b, c),
                    ]
                    .into_iter()
                    .enumerate()
                    {
                        let byte = p.wrapping_sub(predictor);
                        if x != x0 || ch != 0 {
                            let key = usize::from(u16::from_be_bytes([prev[f], byte]));
                            let mask = 1u64 << (key % 64);
                            let word = &mut seen[f][key / 64];
                            distinct[f] += i32::from(*word & mask == 0);
                            *word |= mask;
                        }
                        prev[f] = byte;
                    }
                }
            }
        }
        *margin = f64::from(distinct[1..].iter().min().unwrap() - distinct[0]) / pairs as f64;
    }
    let mean = margins.iter().sum::<f64>() / 12.0;
    margins.sort_unstable_by(f64::total_cmp);
    [
        (10.0 * mean) as f32,
        (10.0 * margins[..3].iter().sum::<f64>() / 3.0) as f32,
    ]
}

#[derive(Default)]
struct Colors {
    nonopaque: usize,
    visible: usize,
    sum: [f64; 3],
    products: [f64; 6],
    distinct: usize,
    small_colors: [u64; 4],
}

impl Colors {
    fn finish(&self, pixels: usize) -> [f32; 5] {
        let n = self.visible.max(1) as f64;
        let var: [f64; 3] =
            std::array::from_fn(|i| (self.products[i] - self.sum[i] * self.sum[i] / n).max(0.0));
        let mut values = [0.0; 5];
        values[0] = self.nonopaque as f32 / pixels as f32;
        let distinct = self.distinct
            + self
                .small_colors
                .iter()
                .map(|v| v.count_ones() as usize)
                .sum::<usize>();
        values[1] = (1.0 + distinct as f64).log2() as f32 / 24.0;
        for (j, (a, b)) in [(0, 1), (0, 2), (1, 2)].into_iter().enumerate() {
            let denom = (var[a] * var[b]).sqrt();
            if denom > 0.0 {
                values[j + 2] = ((self.products[j + 3] - self.sum[a] * self.sum[b] / n) / denom)
                    .clamp(-1.0, 1.0) as f32;
            }
        }
        values
    }
}

fn color_features(image: &RowImage<'_>) -> Option<([f32; 18], Vec<[f32; 5]>)> {
    let width = image.width as usize;
    let depth = image.depth as usize;
    let channels = image.color.samples();
    let maximum = (1u32 << depth) - 1;
    let key = image.transparency.unwrap_or_default();
    let mut color_ids: [u8; 256] = std::array::from_fn(|i| i as u8);
    if image.color == ColorType::Indexed {
        let palette = image.palette?;
        for (i, rgb) in palette.chunks_exact(3).enumerate() {
            if let Some(first) = palette[..3 * i].chunks_exact(3).position(|p| p == rgb) {
                color_ids[i] = first as u8;
            }
        }
    }
    let small = image.color == ColorType::Indexed
        || (depth <= 8
            && matches!(
                image.color,
                ColorType::Grayscale | ColorType::GrayscaleAlpha
            ));
    let mut global = Colors::default();
    let mut rows = Vec::new();
    rows.try_reserve_exact(image.height as usize).ok()?;
    let mut input = image.rows.iter().copied().peekable();
    let mut distinct = HashSet::new();
    let mut all_colors = HashSet::new();
    let mut bitmap = Vec::<u64>::new();
    let mut scratch = Vec::new();
    while let Some(physical) = input.next() {
        let raw = image.layout.pack(physical, &mut scratch);
        let mut row = Colors::default();
        let mut last_color = u64::MAX;
        for x in 0..width {
            let sample = |c: usize| -> u32 {
                let i = x * channels + c;
                match depth {
                    16 => u16::from_be_bytes([raw[i * 2], raw[i * 2 + 1]]) as u32,
                    8 => raw[i] as u32,
                    _ => (u32::from(raw[i * depth / 8]) >> (8 - depth - i * depth % 8)) & maximum,
                }
            };
            let v = sample(0);
            let (rgb, alpha, opaque) = match image.color {
                ColorType::Indexed => {
                    let i = v as usize;
                    let p = image.palette?.get(3 * i..3 * i + 3)?;
                    (
                        [p[0] as u32, p[1] as u32, p[2] as u32],
                        key.get(i).copied().unwrap_or(255) as u32,
                        255,
                    )
                }
                ColorType::Rgb | ColorType::Rgba => {
                    let rgb = [v, sample(1), sample(2)];
                    let alpha = if channels == 4 {
                        sample(3)
                    } else if key.len() == 6
                        && rgb
                            .iter()
                            .zip(key.chunks_exact(2))
                            .all(|(&a, b)| a == u16::from_be_bytes([b[0], b[1]]) as u32)
                    {
                        0
                    } else {
                        maximum
                    };
                    (rgb, alpha, maximum)
                }
                ColorType::Grayscale | ColorType::GrayscaleAlpha => {
                    let alpha = if channels == 2 {
                        sample(1)
                    } else if key.len() == 2 && v == u16::from_be_bytes([key[0], key[1]]) as u32 {
                        0
                    } else {
                        maximum
                    };
                    ([v; 3], alpha, maximum)
                }
            };
            row.nonopaque += usize::from(alpha < opaque);
            if alpha == 0 {
                continue;
            }
            let [r, g, b] = rgb.map(f64::from);
            row.visible += 1;
            for (s, v) in row.sum.iter_mut().zip([r, g, b]) {
                *s += v;
            }
            for (s, v) in row
                .products
                .iter_mut()
                .zip([r * r, g * g, b * b, r * g, r * b, g * b])
            {
                *s += v;
            }
            if small {
                let id = color_ids[v as usize] as usize;
                row.small_colors[id / 64] |= 1 << (id % 64);
            } else {
                let color = (u64::from(rgb[0]) << (2 * depth))
                    | (u64::from(rgb[1]) << depth)
                    | u64::from(rgb[2]);
                if color != last_color {
                    distinct.insert(color);
                    last_color = color;
                }
            }
        }
        row.distinct = distinct.len();
        let features = row.finish(width);
        // Identical scanlines contribute identical features. Accumulate their
        // moments in row order to preserve floating-point rounding.
        loop {
            rows.push(features);
            global.nonopaque += row.nonopaque;
            global.visible += row.visible;
            for (s, v) in global.sum.iter_mut().zip(row.sum) {
                *s += v;
            }
            for (s, v) in global.products.iter_mut().zip(row.products) {
                *s += v;
            }
            if input.next_if_eq(&physical).is_none() {
                break;
            }
        }
        if small {
            for (all, used) in global.small_colors.iter_mut().zip(row.small_colors) {
                *all |= used;
            }
        } else if depth == 8 && (!bitmap.is_empty() || all_colors.len() >= 65_536) {
            // Once the hash table grows large, a 2 MiB RGB bitmap bounds its cost.
            let mark = |bitmap: &mut [u64], color: u64| {
                let id = color as usize;
                bitmap[id / 64] |= 1 << (id % 64);
            };
            if bitmap.is_empty() {
                bitmap.resize(1 << 18, 0);
                for color in std::mem::take(&mut all_colors) {
                    mark(&mut bitmap, color);
                }
            }
            for color in distinct.drain() {
                mark(&mut bitmap, color);
            }
        } else {
            all_colors.extend(distinct.drain());
        }
    }
    global.distinct = all_colors.len()
        + bitmap.iter().map(|v| v.count_ones() as usize).sum::<usize>();
    let mut head = [0.0; 18];
    for (i, c) in [0, 2, 3, 4, 6].into_iter().enumerate() {
        head[i] = u8::from(image.color as u8 == c) as f32;
    }
    head[5 + depth.trailing_zeros() as usize] = 1.0;
    head[10] = u8::from(matches!(
        image.color,
        ColorType::Rgba | ColorType::GrayscaleAlpha
    )) as f32;
    head[11] = u8::from(image.transparency.is_some()) as f32;
    head[12] = image.palette.map_or(0, |p| p.len() / 3) as f32 / 256.0;
    head[13..].copy_from_slice(&global.finish(width.checked_mul(rows.len())?));
    Some((head, rows))
}

unsafe extern "C" {
    fn lastpng_model_dict_new(bytes: usize) -> *mut c_void;
    fn lastpng_model_dict_free(dict: *mut c_void);
    fn lastpng_model_dict_probe(
        dict: *mut c_void,
        prefix: *const u8,
        len: usize,
        planes: *const u8,
        stride: usize,
        matches: *mut [u8; 3],
        occupancy: *mut f32,
    );
}

struct Dictionary(NonNull<c_void>);

impl Drop for Dictionary {
    fn drop(&mut self) {
        unsafe { lastpng_model_dict_free(self.0.as_ptr()) }
    }
}

#[derive(Clone, Default)]
pub(crate) struct RowFeatures {
    sample: [[f32; 4]; 5],
    gap: [[f32; 3]; 5],
    pub(crate) vote: [usize; 3],
}

pub(crate) struct Counts {
    pairs: Vec<u32>,
    touched: Vec<u16>,
}

fn count_log(n: u32) -> i64 {
    if n == 0 {
        return 0;
    }
    let k = n.ilog2();
    i64::from(n) * i64::from(k) + 2 * i64::from(n - (1 << k))
}

impl Counts {
    pub(crate) fn new(bytes: usize) -> Self {
        Self {
            pairs: vec![0; 65536],
            touched: Vec::with_capacity(bytes.min(65536)),
        }
    }

    pub(crate) fn describe(&mut self, planes: &[u8], stride: usize) -> RowFeatures {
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
                features.sample[f] = [0.0, 1.0, 1.0, f32::from(width > 1)];
                continue;
            }
            let mut counts = [0u32; 256];
            counts[plane[0] as usize] = 1;
            for pair in plane.windows(2) {
                counts[pair[1] as usize] += 1;
                let key = u16::from_be_bytes([pair[0], pair[1]]);
                let count = &mut self.pairs[usize::from(key)];
                if *count == 0 {
                    self.touched.push(key);
                }
                *count += 1;
            }
            scores[f][0] = counts.iter().copied().map(count_log).sum();
            scores[f][1] = -(self.touched.len() as i64);
            for key in self.touched.drain(..) {
                scores[f][2] += count_log(std::mem::take(&mut self.pairs[usize::from(key)]));
            }
            let (mut magnitude, mut zeros, mut small, mut equal) = (0u32, 0u32, 0u32, 0u32);
            // Short rows give the same patch at all eight sample positions.
            let patches = if width == bytes { 1 } else { 8 };
            for a in 0..patches {
                let k = 1 + (2 * a + 1) * (bytes - width) / 16;
                let patch = &plane[k..k + width];
                let mut sample = |p: &[u8]| {
                    for &v in p {
                        let m = v.min(v.wrapping_neg());
                        magnitude += u32::from(m);
                        zeros += u32::from(v == 0);
                        small += u32::from(m <= 2);
                    }
                    equal += p.windows(2).filter(|v| v[0] == v[1]).count() as u32;
                };
                if width == 12 {
                    sample(&patch[..12]);
                } else {
                    sample(patch);
                }
            }
            features.sample[f] = [
                magnitude as f32 / (patches * width * 128) as f32,
                zeros as f32 / (patches * width) as f32,
                small as f32 / (patches * width) as f32,
                if width > 1 {
                    equal as f32 / (patches * (width - 1)) as f32
                } else {
                    0.0
                },
            ];
        }
        let any = planes[1..stride].iter().any(|&v| v != 0);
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

fn add_inputs(weights: &[f32; 1584], hidden: &mut [f32; 24], start: usize, values: &[f32]) {
    for (&value, weights) in values.iter().zip(weights[start * 24..].chunks_exact(24)) {
        if value == 0.0 {
            continue;
        }
        for (unit, &weight) in hidden.iter_mut().zip(weights) {
            *unit = accumulate(value, weight, *unit);
        }
    }
}

// Match the native parser build's multiply-add on targets with hardware FMA.
#[inline]
fn accumulate(value: f32, weight: f32, sum: f32) -> f32 {
    if cfg!(any(
        target_feature = "fma",
        all(target_arch = "aarch64", target_feature = "neon")
    )) {
        value.mul_add(weight, sum)
    } else {
        value * weight + sum
    }
}

pub(crate) trait Scorer {
    /// Cache the row's common inputs, then score each of its five candidate filters.
    fn row(&mut self, y: usize, colors: &[f32; 5]) -> impl FnMut(usize, &[f32; 62]) -> f32;
}

pub(crate) struct Network<'a> {
    weights: &'a [f32; 1584],
    header_hidden: [f32; 24],
    pair_margins: [f32; 2],
}

impl<'a> Network<'a> {
    pub(crate) fn new(
        weights: &'a [f32; 1584],
        header: &[f32; 18],
        pair_margins: [f32; 2],
    ) -> Self {
        let mut header_hidden = weights[64 * 24..65 * 24].try_into().unwrap();
        add_inputs(weights, &mut header_hidden, 0, header);
        Self {
            weights,
            header_hidden,
            pair_margins,
        }
    }
}

impl Scorer for Network<'_> {
    fn row(&mut self, _: usize, colors: &[f32; 5]) -> impl FnMut(usize, &[f32; 62]) -> f32 {
        let mut row_hidden = self.header_hidden;
        add_inputs(self.weights, &mut row_hidden, 18, colors);
        move |f, x| {
            let mut hidden = row_hidden;
            add_inputs(self.weights, &mut hidden, 23, &x[23..]);
            if f == 0 {
                add_inputs(self.weights, &mut hidden, 62, &self.pair_margins);
            }
            let mut score = x[23];
            for (unit, &weight) in hidden.into_iter().zip(&self.weights[65 * 24..]) {
                score = accumulate(unit.max(0.0), weight, score);
            }
            score
        }
    }
}

struct RowModel {
    rows: Vec<RowFeatures>,
    votes: [[usize; 3]; 5],
    last: usize,
    run: usize,
}

impl RowModel {
    fn choose(
        &mut self,
        y: usize,
        stride: usize,
        bpp: usize,
        mut score: impl FnMut(usize, &[f32; 62]) -> f32,
        matches: [[u8; 3]; 5],
        occupancy: [f32; 2],
    ) -> usize {
        let height = self.rows.len();
        let next = (y + 1).min(height - 1);
        let future = &self.rows[next..(next + 8).min(height)];
        let nearby = &self.rows[y.saturating_sub(8)..(y + 9).min(height)];
        let mut nearby_votes = [[0u8; 3]; 5];
        for row in nearby {
            for (j, &f) in row.vote.iter().enumerate() {
                nearby_votes[f][j] += 1;
            }
        }
        let mut best = f32::INFINITY;
        let mut winner = 0;
        for f in 0..5 {
            // Feature indices and accumulation order match the training weights.
            let mut x = [0.0; 62];
            x[23..27].copy_from_slice(&self.rows[y].sample[f]);
            x[27..29].copy_from_slice(&self.rows[next].sample[f][..2]);
            x[29..31].copy_from_slice(&self.rows[(y + 4).min(height - 1)].sample[f][..2]);
            x[31 + f] = 1.0;
            x[36] = bpp as f32 / 8.0;
            x[37] = ((stride as f64).log2() / 16.0) as f32;
            x[38] = (y as f64 / height as f64) as f32;
            x[39] = matches[f][0] as f32 / 8.0;
            x[40] = matches[f][1] as f32 / 8.0;
            x[41] = matches[f][2] as f32 / 128.0;
            x[42..44].copy_from_slice(&occupancy);
            x[44] = (y * stride).min(32768) as f32 / 32768.0;
            x[45] = (y != 0 && self.last == f) as u8 as f32;
            x[46] = x[45] * self.run.min(32) as f32 / 32.0;
            for j in 0..3 {
                x[47 + j] = self.rows[y].gap[f][j];
                x[50 + j] = (future.iter().map(|r| f64::from(r.gap[f][j])).sum::<f64>()
                    / future.len() as f64) as f32;
                x[53 + j] = (self.rows[y].vote[j] == f) as u8 as f32;
                x[56 + j] = f32::from(nearby_votes[f][j]) / nearby.len() as f32;
                x[59 + j] = self.votes[f][j] as f32 / height as f32;
            }
            let score = score(f, &x);
            if score < best {
                best = score;
                winner = f;
            }
        }
        self.run = if self.last == winner { self.run + 1 } else { 1 };
        self.last = winner;
        winner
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

pub(super) fn filter(
    image: &RowImage<'_>,
    source: &RowImage<'_>,
    bytes: usize,
    bpp: usize,
) -> Option<Vec<u8>> {
    if fixed_filter(image) {
        return None;
    }
    filter_with(image, source, bytes, bpp, |header, pairs| {
        Network::new(&WEIGHTS, header, pairs)
    })
}

pub(crate) fn fixed_filter(image: &RowImage<'_>) -> bool {
    image.color == ColorType::Indexed
        && matches!(image.depth, crate::BitDepth::Two | crate::BitDepth::Four)
}

pub(crate) fn filter_with<S: Scorer>(
    image: &RowImage<'_>,
    source: &RowImage<'_>,
    bytes: usize,
    bpp: usize,
    scorer: impl FnOnce(&[f32; 18], [f32; 2]) -> S,
) -> Option<Vec<u8>> {
    crate::row_ops::with_paeth!(|filter_paeth| {
        let mut filtered = filter_with_paeth(image, source, bytes, bpp, scorer, &filter_paeth)?;
        refine_bands(image, bytes, bpp, &mut filtered, &filter_paeth);
        Some(filtered)
    })
}

// Compare the model with unfiltered rows and row-by-row compression trials.
// Keep trials local so a change in image content can change the winning strategy.
fn refine_bands(
    image: &RowImage<'_>,
    bytes: usize,
    bpp: usize,
    filtered: &mut [u8],
    filter_paeth: &impl Fn(&[u8], &[u8], &[u8], &[u8], &mut [u8]),
) {
    let Some(mut probe) = crate::row_deflate::FilterProbe::with_effort(5) else {
        return;
    };
    let Some(mut trials) = crate::deflate::DeflateTrials::new() else {
        return;
    };
    let stride = bytes + 1;
    let rows = (512 * 1024 / stride).max(1);
    let history = (7 * stride).min(32_768);
    let rgba = image.color == ColorType::Rgba && image.depth == crate::BitDepth::Eight;
    let mut planes = vec![0; 5 * stride];
    for (f, plane) in planes.chunks_exact_mut(stride).enumerate() {
        plane[0] = f as u8;
    }
    let mut previous = vec![0; bytes];
    let mut recon = Vec::new();
    let mut scratch = Vec::new();
    let capacity = filtered.len().min(rows * stride);
    let mut plain = Vec::with_capacity(capacity);
    let mut trial = Vec::with_capacity(capacity);
    let mut changed = false;
    for (band, current) in filtered.chunks_mut(rows * stride).enumerate() {
        let start = band * rows;
        let input = &image.rows[start..start + current.len() / stride];
        if start > 0 {
            previous.copy_from_slice(image.layout.pack(image.rows[start - 1], &mut scratch));
        }
        plain.clear();
        trial.clear();
        let mut use_previous = true;
        image.layout.visit_rows(input, &[], |_, raw, above| {
            let above = if use_previous { &previous } else { above };
            use_previous = rgba && raw.chunks_exact(4).any(|p| p[3] == 0);
            if use_previous {
                recon.resize(5 * bytes, 0);
                hidden_candidates(raw, above, &mut planes, &mut recon);
            } else {
                for (f, plane) in planes.chunks_exact_mut(stride).enumerate() {
                    crate::filter_span(raw, above, bpp, f as u8, 0, &mut plane[1..], filter_paeth);
                }
            }
            plain.extend_from_slice(&planes[..stride]);
            let prefix = &trial[trial.len().saturating_sub(history)..];
            let mut best = 0;
            if let Some(mut checkpoint) = trials.checkpoint(prefix, stride) {
                let mut size = usize::MAX;
                for (f, plane) in planes.chunks_exact(stride).enumerate() {
                    if let Some(n) = checkpoint.compressed_size(plane) && n < size {
                        best = f;
                        size = n;
                    }
                }
            }
            trial.extend_from_slice(&planes[best * stride..(best + 1) * stride]);
            if use_previous {
                previous.copy_from_slice(&recon[best * bytes..(best + 1) * bytes]);
            }
        });
        let original = probe.compressed_size(current);
        let plain_size = probe.compressed_size(&plain);
        let trial_size = probe.compressed_size(&trial);
        // Require a margin because the probe uses a different parser.
        if plain_size.min(trial_size) + (original / 100).max(12) < original {
            current.copy_from_slice(if plain_size <= trial_size { &plain } else { &trial });
            changed = true;
        }
    }
    // A different filter can change the reconstructed RGB underneath zero
    // alpha. Carry those predictions across band boundaries in the final pass.
    if changed && rgba {
        super::filter_transparent_rgb(image.rows, bytes, filtered);
    }
}

fn filter_with_paeth<S: Scorer>(
    image: &RowImage<'_>,
    source: &RowImage<'_>,
    bytes: usize,
    bpp: usize,
    scorer: impl FnOnce(&[f32; 18], [f32; 2]) -> S,
    filter_paeth: &impl Fn(&[u8], &[u8], &[u8], &[u8], &mut [u8]),
) -> Option<Vec<u8>> {
    let height = image.height as usize;
    let size = (bytes + 1).checked_mul(height)?;
    if size > i32::MAX as usize {
        return None;
    }
    let dict = Dictionary(NonNull::new(unsafe { lastpng_model_dict_new(bytes) })?);
    let (header, colors) = color_features(image)?;
    let pairs = if image.depth == crate::BitDepth::Eight
        && matches!(image.color, ColorType::Rgb | ColorType::Rgba)
    {
        pair_margins(source, bpp)
    } else {
        [0.0; 2]
    };
    let mut scorer = scorer(&header, pairs);
    let mut model = RowModel {
        rows: Vec::new(),
        votes: [[0; 3]; 5],
        last: 0,
        run: 0,
    };
    model.rows.try_reserve_exact(height).ok()?;
    let stride = bytes + 1;
    let mut planes = vec![0; 5 * stride];
    let mut previous = vec![0; bytes];
    let mut counts = Counts::new(bytes);
    let mut previous_repeated = false;
    image
        .layout
        .visit_rows(image.rows, &previous, |_, raw, above| {
            let repeated = raw == above;
            let features = if repeated && previous_repeated {
                model.rows.last().unwrap().clone()
            } else {
                for (f, plane) in planes.chunks_exact_mut(stride).enumerate() {
                    plane[0] = f as u8;
                    crate::filter_span(raw, above, bpp, f as u8, 0, &mut plane[1..], filter_paeth);
                }
                counts.describe(&planes, stride)
            };
            previous_repeated = repeated;
            for (j, &vote) in features.vote.iter().enumerate() {
                model.votes[vote][j] += 1;
            }
            model.rows.push(features);
        });
    let rgba8 = image.depth == crate::BitDepth::Eight && image.color == ColorType::Rgba;
    let mut recon = Vec::new();
    let mut previous_hidden = false;
    let mut filtered = Vec::new();
    filtered.try_reserve_exact(size).ok()?;
    image.layout.visit_rows(image.rows, &[], |y, raw, above| {
        let hidden = rgba8 && raw.chunks_exact(4).any(|p| p[3] == 0);
        let above = if previous_hidden || y == 0 {
            &previous
        } else {
            above
        };
        let sparse = !hidden && !previous_hidden && bytes >= 512;
        if hidden {
            recon.resize(5 * bytes, 0);
            hidden_candidates(raw, above, &mut planes, &mut recon);
        } else {
            for (f, plane) in planes.chunks_exact_mut(stride).enumerate() {
                if sparse {
                    for a in 0..8 {
                        let start = (2 * a + 1) * (stride - 5) / 16;
                        let end = (start + 16).min(bytes);
                        crate::filter_span(
                            raw,
                            above,
                            bpp,
                            f as u8,
                            start,
                            &mut plane[1 + start..1 + end],
                            filter_paeth,
                        );
                    }
                } else {
                    crate::filter_span(raw, above, bpp, f as u8, 0, &mut plane[1..], filter_paeth);
                }
            }
        }
        if hidden || previous_hidden {
            for (j, &vote) in model.rows[y].vote.iter().enumerate() {
                model.votes[vote][j] -= 1;
            }
            model.rows[y] = counts.describe(&planes, stride);
            for (j, &vote) in model.rows[y].vote.iter().enumerate() {
                model.votes[vote][j] += 1;
            }
        }
        let mut matches = [[0; 3]; 5];
        let mut occupancy = [0.0; 2];
        // One synchronous probe per row. The prefix grows by exactly one stride
        // between probes; C retains only positions, never pointers to the slices.
        unsafe {
            lastpng_model_dict_probe(
                dict.0.as_ptr(),
                filtered.as_ptr(),
                filtered.len(),
                planes.as_ptr(),
                stride,
                matches.as_mut_ptr(),
                occupancy.as_mut_ptr(),
            );
        }
        let f = model.choose(
            y,
            stride,
            bpp,
            scorer.row(y, &colors[y]),
            matches,
            occupancy,
        );
        let winner = &mut planes[f * stride..(f + 1) * stride];
        if sparse {
            crate::filter_span(raw, above, bpp, f as u8, 0, &mut winner[1..], filter_paeth);
        }
        filtered.extend_from_slice(winner);
        if hidden {
            previous.copy_from_slice(&recon[f * bytes..(f + 1) * bytes]);
        }
        previous_hidden = hidden;
    });
    drop(dict);
    Some(filtered)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pair_margins_match_training_for_both_color_layouts() {
        let mut pixels = Vec::new();
        for y in 0..11 {
            for x in 0..59 {
                pixels.extend_from_slice(&[
                    (x % 7 * 31) as u8,
                    (y / 2 * 33) as u8,
                    (x * y) as u8,
                    ((x + y) % 3 * 127) as u8,
                ]);
            }
        }
        let source = RowImage {
            width: 59,
            height: 11,
            layout: crate::PixelLayout::Packed,
            rows: &pixels.chunks_exact(4 * 59).collect::<Vec<_>>(),
            color: ColorType::Rgba,
            depth: crate::BitDepth::Eight,
            palette: None,
            transparency: None,
        };
        assert_eq!(pair_margins(&source, 3), [-5.9391997, -6.2742815]);
        assert_eq!(pair_margins(&source, 4), [-4.247382, -4.441536]);
    }

    #[test]
    fn rgb_features_count_distinct_colors_across_the_bitmap_transition() {
        let mut pixels = Vec::new();
        for i in 0..257 * 256u32 {
            pixels.extend_from_slice(&i.to_be_bytes()[1..]);
        }
        let mut rows: Vec<_> = pixels.chunks_exact(256 * 3).collect();
        rows.push(rows[0]);
        let image = RowImage {
            width: 256,
            height: rows.len() as u32,
            color: ColorType::Rgb,
            depth: crate::BitDepth::Eight,
            layout: crate::PixelLayout::Packed,
            rows: &rows,
            palette: None,
            transparency: None,
        };
        let (header, features) = color_features(&image).unwrap();
        assert_eq!(header[14], (257.0_f64 * 256.0 + 1.0).log2() as f32 / 24.0);
        assert_eq!(features.last(), features.first());
    }

    #[test]
    fn palette_features_count_visible_rgb_across_duplicate_entries() {
        let image = RowImage {
            width: 3,
            height: 2,
            color: ColorType::Indexed,
            depth: crate::BitDepth::Eight,
            layout: crate::PixelLayout::Packed,
            rows: &[&[0, 1, 2], &[1, 3, 2]],
            palette: Some(&[10, 20, 30, 10, 20, 30, 1, 2, 3, 4, 5, 6]),
            transparency: Some(&[255, 127, 0]),
        };
        let (header, rows) = color_features(&image).unwrap();
        assert_eq!(rows[0][1], 1.0 / 24.0);
        assert_eq!(rows[1][1], 3f64.log2() as f32 / 24.0);
        assert_eq!(header[14], rows[1][1]);
    }
}
