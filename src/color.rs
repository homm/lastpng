use super::{
    BitDepth, ColorType, OutputInfo, PixelLayout, RowImage, RowLayout, RowWriter, palette,
};

pub(crate) enum Raster {
    Rows(RowLayout),
    Pixels(Vec<u8>),
}

#[cfg(target_arch = "x86_64")]
#[path = "color_x86.rs"]
mod x86;

#[cfg(target_arch = "x86_64")]
fn alpha_flags(row: &[u8]) -> u64 {
    const ALPHA: u64 = 0xff00_0000_ff00_0000;
    let mut opaque = ALPHA;
    let mut partial = 0;
    let (pairs, tail) = row.as_chunks::<8>();
    for &pair in pairs {
        let word = u64::from_le_bytes(pair);
        opaque &= word;
        let alpha = (word >> 24) & 0x0000_00ff_0000_00ff;
        partial |= alpha.wrapping_add(0x0000_0001_0000_0001) & 0x0000_00fe_0000_00fe;
    }
    let mut flags = u64::from(opaque & ALPHA == ALPHA) | (u64::from(partial == 0) << 1);
    for pixel in tail.as_chunks::<4>().0 {
        flags &= u64::from(pixel[3] == 255) | (u64::from(pixel[3] == 0 || pixel[3] == 255) << 1);
    }
    flags
}

#[cfg(target_arch = "x86_64")]
fn scan_blocks(
    image: &RowImage<'_>,
    row: &[u8],
    state: &mut Analysis,
    flags: &Transforms,
) -> usize {
    if state.indexed.is_some()
        || image.color != ColorType::Rgba
        || image.depth != BitDepth::Eight
        || state.gray
        || state.bilevel
    {
        return 0;
    }
    if flags.transparency_key {
        let result = x86::alpha(row);
        state.opaque &= result & 1 != 0;
        state.binary_alpha &= result & 2 != 0;
    } else {
        state.opaque &= row.as_chunks::<4>().0.iter().all(|p| p[3] == 255);
    }
    row.len()
}

// Permissions supplied by the caller, independent of intermediate rasters.
#[derive(Clone, Copy)]
pub(super) struct Transforms {
    pub exact: bool,
    pub grayscale: bool,
    pub index: bool,
    pub gray_index: bool,
    pub gray_background: bool,
    pub sort_index: bool,
    pub sort_new_index: bool,
    pub pack_index: bool,
    pub palette_trials: bool,
    pub white_zero: bool,
    pub transparency_key: bool,
}

impl Transforms {
    pub fn preserve_color_space(&mut self) {
        self.grayscale = false;
        self.gray_index = false;
        self.gray_background = false;
        self.pack_index = false;
        self.palette_trials = false;
        self.white_zero = false;
    }
}

struct Analysis {
    exact8: bool,
    gray: bool,
    opaque: bool,
    binary_alpha: bool,
    bilevel: bool,
    white: usize,
    gray_used: [bool; 256],
    indexed: Option<palette::Indexer>,
}

impl Analysis {
    fn new(indexed: Option<palette::Indexer>) -> Self {
        Self {
            exact8: true,
            gray: true,
            opaque: true,
            binary_alpha: true,
            bilevel: true,
            white: 0,
            gray_used: [false; 256],
            indexed,
        }
    }

    fn needed(&self, image: &RowImage<'_>, flags: &Transforms) -> bool {
        let gray_source = matches!(
            image.color,
            ColorType::Grayscale | ColorType::GrayscaleAlpha
        );
        self.exact8
            && (image.depth == BitDepth::Sixteen
                || self.indexed.is_some()
                || (!gray_source && flags.grayscale && self.gray)
                || (gray_source && self.bilevel)
                || (matches!(image.color, ColorType::Rgba | ColorType::GrayscaleAlpha)
                    && self.opaque)
                || (matches!(image.color, ColorType::Rgba | ColorType::GrayscaleAlpha)
                    && flags.transparency_key
                    && self.binary_alpha)
                || (flags.gray_background && self.gray && self.opaque))
    }
}

// Once indexing is ruled out, inspect independent channel vectors instead of
// continuing the scalar hash/feature loop. The tail uses the same sample reader.
#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
fn scan_blocks(
    image: &RowImage<'_>,
    row: &[u8],
    state: &mut Analysis,
    flags: &Transforms,
) -> usize {
    use std::arch::aarch64::*;
    let flags = &Transforms {
        gray_background: flags.gray_background && state.gray && state.opaque,
        ..*flags
    };
    if state.indexed.is_none()
        && image.color == ColorType::Rgba
        && image.depth == BitDepth::Eight
        && !state.gray
        && !state.bilevel
        && !flags.gray_background
    {
        const ALPHA: u64 = 0xff00_0000_ff00_0000;
        if flags.transparency_key {
            let mut opaque = ALPHA;
            let mut partial = 0;
            let (pairs, tail) = row.as_chunks::<8>();
            for p in pairs {
                let word = u64::from_le_bytes(*p);
                opaque &= word;
                let alpha = (word >> 24) & 0x0000_00ff_0000_00ff;
                // Both 0 and 255 become zero under this mask after adding 1.
                partial |= alpha.wrapping_add(0x0000_0001_0000_0001) & 0x0000_00fe_0000_00fe;
            }
            state.opaque &= opaque & ALPHA == ALPHA;
            state.binary_alpha &= partial == 0;
            for p in tail.as_chunks::<4>().0 {
                state.opaque &= p[3] == 255;
                state.binary_alpha &= p[3] == 0 || p[3] == 255;
            }
            return row.len();
        }
        let (groups, tail) = row.as_chunks::<32>();
        state.opaque &= groups.iter().all(|group| {
            group
                .as_chunks::<8>()
                .0
                .iter()
                .fold(ALPHA, |a, &p| a & u64::from_le_bytes(p))
                == ALPHA
        }) && tail.as_chunks::<4>().0.iter().all(|p| p[3] == 255);
        return row.len();
    }
    unsafe fn scan<const CHANNELS: usize, const GRAY: bool, const ALPHA: bool>(
        row: &[u8],
        state: &mut Analysis,
        flags: &Transforms,
    ) -> usize {
        unsafe {
            let zero = vdupq_n_u8(0);
            let full = vdupq_n_u8(255);
            let mut at = 0;
            while row.len() - at >= 16 * CHANNELS {
                let ptr = row.as_ptr().add(at);
                let (r, g, b, a) = match CHANNELS {
                    1 => {
                        let r = vld1q_u8(ptr);
                        (r, r, r, full)
                    }
                    2 => {
                        let v = vld2q_u8(ptr);
                        (v.0, v.0, v.0, v.1)
                    }
                    3 => {
                        let v = vld3q_u8(ptr);
                        (v.0, v.1, v.2, full)
                    }
                    4 => {
                        let v = vld4q_u8(ptr);
                        (
                            v.0,
                            if GRAY { v.0 } else { v.1 },
                            if GRAY { v.0 } else { v.2 },
                            if ALPHA { v.3 } else { full },
                        )
                    }
                    _ => unreachable!(),
                };
                let gray = vandq_u8(vceqq_u8(r, g), vceqq_u8(g, b));
                let opaque = vceqq_u8(a, full);
                if state.gray {
                    state.gray = vminvq_u8(if flags.exact {
                        gray
                    } else {
                        vorrq_u8(gray, vceqq_u8(a, zero))
                    }) == 255;
                }
                state.opaque &= vminvq_u8(a) == 255;
                if flags.transparency_key {
                    state.binary_alpha &= vminvq_u8(vorrq_u8(vceqq_u8(a, zero), opaque)) == 255;
                }
                if state.bilevel {
                    state.bilevel =
                        vminvq_u8(vorrq_u8(vceqq_u8(r, zero), vceqq_u8(r, full))) == 255;
                }
                if flags.white_zero && state.bilevel {
                    state.white += vaddvq_u8(vandq_u8(vceqq_u8(r, full), vdupq_n_u8(1))) as usize;
                }
                if flags.gray_background {
                    let visible_gray = vandq_u8(gray, opaque);
                    if vminvq_u8(visible_gray) == 255 && vminvq_u8(r) == vmaxvq_u8(r) {
                        state.gray_used[vminvq_u8(r) as usize] = true;
                    } else if vmaxvq_u8(visible_gray) != 0 {
                        for p in row[at..at + 16 * CHANNELS].chunks_exact(CHANNELS) {
                            let a = if ALPHA { p[CHANNELS - 1] } else { 255 };
                            if a == 255 && (GRAY || (p[0] == p[1] && p[1] == p[2])) {
                                state.gray_used[p[0] as usize] = true;
                            }
                        }
                    }
                }
                at += 16 * CHANNELS;
            }
            at
        }
    }
    if state.indexed.is_some() {
        return 0;
    }
    let scan8 = |row: &[u8], layout, state: &mut Analysis| unsafe {
        match (image.color, layout) {
            (ColorType::Grayscale, _) => scan::<1, true, false>(row, state, flags),
            (ColorType::GrayscaleAlpha, PixelLayout::Lxxa) => {
                scan::<4, true, true>(row, state, flags)
            }
            (ColorType::GrayscaleAlpha, _) => scan::<2, true, true>(row, state, flags),
            (ColorType::Rgb, PixelLayout::Rgbx) => scan::<4, false, false>(row, state, flags),
            (ColorType::Rgb, _) => scan::<3, false, false>(row, state, flags),
            (ColorType::Rgba, _) => scan::<4, false, true>(row, state, flags),
            _ => 0,
        }
    };
    if image.depth == BitDepth::Eight {
        return scan8(row, image.layout, state);
    }
    // Narrow exact 16-bit samples in registers. At most 64 bytes of normalized
    // samples are needed for the shared channel-vector analysis.
    let block = image.color.samples() * 32;
    let mut normalized = [0; 64];
    let mut consumed = 0;
    for source in row.chunks_exact(block) {
        for (samples, dst) in source
            .as_chunks::<32>()
            .0
            .iter()
            .zip(normalized.chunks_exact_mut(16))
        {
            unsafe {
                let pair = vld2q_u8(samples.as_ptr());
                if vminvq_u8(vceqq_u8(pair.0, pair.1)) != 255 {
                    state.exact8 = false;
                    return consumed;
                }
                vst1q_u8(dst.as_mut_ptr(), pair.0);
            }
        }
        scan8(&normalized[..block / 2], PixelLayout::Packed, state);
        consumed += block;
    }
    consumed
}

#[cfg(not(any(
    target_arch = "x86_64",
    all(target_arch = "aarch64", target_feature = "neon")
)))]
fn scan_blocks(_: &RowImage<'_>, _: &[u8], _: &mut Analysis, _: &Transforms) -> usize {
    0
}

// Dispatch the source layout once. Both analysis and final emission use the
// same sample reader, so padding and byte order cannot change the decision.
#[inline]
fn rgba8<const CHANNELS: usize, const BYTES: usize, const PADDED: bool>(p: &[u8]) -> [u8; 4] {
    let sample = |c: usize| {
        p[if PADDED && c == 1 && CHANNELS == 2 {
            3
        } else {
            c * BYTES
        }]
    };
    let gray = CHANNELS <= 2;
    [
        sample(0),
        sample(if gray { 0 } else { 1 }),
        sample(if gray { 0 } else { 2 }),
        if CHANNELS == 2 || CHANNELS == 4 {
            sample(CHANNELS - 1)
        } else {
            255
        },
    ]
}

pub(super) fn visit<const RUNS: bool>(
    image: &RowImage<'_>,
    mut pixel: impl FnMut([u8; 4], bool, usize) -> bool,
) {
    fn rows<
        const CHANNELS: usize,
        const BYTES: usize,
        const PADDED: bool,
        const STEP: usize,
        const RUNS: bool,
    >(
        image: &RowImage<'_>,
        mut pixel: impl FnMut([u8; 4], bool, usize) -> bool,
    ) {
        for row in image.rows {
            let mut add = |p: &[u8; STEP], count| {
                let rgba = rgba8::<CHANNELS, BYTES, PADDED>(p);
                let exact = BYTES == 1 || p.chunks_exact(2).all(|s| s[0] == s[1]);
                pixel(rgba, exact, count)
            };
            if RUNS && STEP == 1 {
                let pixels = row.as_chunks::<STEP>().0;
                let mut at = 0;
                while at < pixels.len() {
                    let value = pixels[at][0];
                    let mut end = at + 1;
                    if end < pixels.len() && pixels[end][0] == value {
                        let repeated = u64::from_le_bytes([value; 8]);
                        while end + 8 <= row.len()
                            && u64::from_le_bytes(row[end..end + 8].try_into().unwrap()) == repeated
                        {
                            end += 8;
                        }
                        while end < pixels.len() && pixels[end][0] == value {
                            end += 1;
                        }
                    }
                    if !add(&pixels[at], end - at) {
                        return;
                    }
                    at = end;
                }
            } else if RUNS {
                for run in row.as_chunks::<STEP>().0.chunk_by(|a, b| a == b) {
                    if !add(&run[0], run.len()) {
                        return;
                    }
                }
            } else {
                for p in row.as_chunks::<STEP>().0 {
                    if !add(p, 1) {
                        return;
                    }
                }
            }
        }
    }
    match (image.color, image.depth, image.layout) {
        (ColorType::Grayscale, BitDepth::Sixteen, PixelLayout::Gray16Le) => {
            for row in image.rows {
                for run in row.as_chunks::<2>().0.chunk_by(|a, b| RUNS && a == b) {
                    let [lo, hi] = run[0];
                    if !pixel([hi, hi, hi, 255], lo == hi, run.len()) {
                        return;
                    }
                }
            }
        }
        (ColorType::Grayscale, BitDepth::Eight, _) => rows::<1, 1, false, 1, RUNS>(image, pixel),
        (ColorType::GrayscaleAlpha, BitDepth::Eight, PixelLayout::Lxxa) => {
            rows::<2, 1, true, 4, RUNS>(image, pixel)
        }
        (ColorType::GrayscaleAlpha, BitDepth::Eight, _) => {
            rows::<2, 1, false, 2, RUNS>(image, pixel)
        }
        (ColorType::Rgb, BitDepth::Eight, PixelLayout::Rgbx) => {
            rows::<3, 1, true, 4, RUNS>(image, pixel)
        }
        (ColorType::Rgb, BitDepth::Eight, _) => rows::<3, 1, false, 3, RUNS>(image, pixel),
        (ColorType::Rgba, BitDepth::Eight, _) => rows::<4, 1, false, 4, RUNS>(image, pixel),
        (ColorType::Grayscale, BitDepth::Sixteen, _) => rows::<1, 2, false, 2, RUNS>(image, pixel),
        (ColorType::GrayscaleAlpha, BitDepth::Sixteen, _) => {
            rows::<2, 2, false, 4, RUNS>(image, pixel)
        }
        (ColorType::Rgb, BitDepth::Sixteen, _) => rows::<3, 2, false, 6, RUNS>(image, pixel),
        (ColorType::Rgba, BitDepth::Sixteen, _) => rows::<4, 2, false, 8, RUNS>(image, pixel),
        _ => unreachable!("only direct 8/16-bit images require color analysis"),
    }
}

// Keep only shade order during analysis. Emit indices directly at the chosen
// bit depth, so a rejected palette never creates a full-size index raster.
fn analyze_gray8(
    image: &RowImage<'_>,
    flags: &Transforms,
    analysis: &mut Analysis,
    allow_index: bool,
) -> Option<palette::Indexed> {
    let background = image.rows[0][0];
    let need_background = flags.gray_background
        && image.width as usize * image.height as usize >= 65_536
        && (128..255).contains(&background);
    if !allow_index && !need_background && !flags.white_zero {
        analysis.bilevel = super::row_ops::all_bilevel(image.rows);
        return None;
    }
    let mut lut = [u8::MAX; 256];
    let mut shades = Vec::new();
    for row in image.rows {
        if analysis.bilevel && super::row_ops::all_bilevel(&[row]) {
            if flags.white_zero {
                let (words, tail) = row.as_chunks::<8>();
                analysis.white += words
                    .iter()
                    .map(|&p| u64::from_le_bytes(p).count_ones() as usize / 8)
                    .sum::<usize>()
                    + tail.iter().filter(|&&v| v == 255).count();
            }
            if allow_index && shades.len() < 2 {
                if shades.is_empty() {
                    lut[row[0] as usize] = 0;
                    shades.push(row[0]);
                }
                let other = shades[0] ^ 255;
                if row.contains(&other) {
                    lut[other as usize] = 1;
                    shades.push(other);
                }
            }
            continue;
        }
        analysis.bilevel = false;
        if !allow_index && !need_background {
            return None;
        }
        let rows = [*row];
        visit::<true>(
            &RowImage {
                rows: &rows,
                ..*image
            },
            |p, _, _| {
                let gray = p[0] as usize;
                if need_background {
                    analysis.gray_used[gray] = true;
                }
                if allow_index && shades.len() <= 16 && lut[gray] == u8::MAX {
                    lut[gray] = shades.len() as u8;
                    shades.push(p[0]);
                }
                shades.len() <= 16 || need_background
            },
        );
        if shades.len() > 16 && !need_background {
            return None;
        }
    }
    if analysis.bilevel || !allow_index || shades.len() > 16 {
        return None;
    }
    Some(gray_palette::<1>(image, &lut, &shades))
}

fn gray_palette<const STEP: usize>(
    image: &RowImage<'_>,
    lut: &[u8; 256],
    shades: &[u8],
) -> palette::Indexed {
    let depth = match shades.len() {
        1..=2 => BitDepth::One,
        3..=4 => BitDepth::Two,
        _ => BitDepth::Four,
    };
    let stride = (image.width as usize * depth as usize).div_ceil(8);
    let mut pixels = vec![0; stride * image.height as usize];
    fn emit<const BITS: usize, const STEP: usize>(
        image: &RowImage<'_>,
        lut: &[u8; 256],
        pixels: &mut [u8],
    ) {
        let stride = (image.width as usize * BITS).div_ceil(8);
        for (row, output) in image.rows.iter().zip(pixels.chunks_exact_mut(stride)) {
            for (source, dst) in row.chunks(8 / BITS * STEP).zip(output) {
                *dst = source
                    .chunks_exact(STEP)
                    .enumerate()
                    .fold(0, |byte, (i, pixel)| {
                        byte | (lut[pixel[0] as usize] << (8 - BITS * (i + 1)))
                    });
            }
        }
    }
    match depth {
        BitDepth::One => emit::<1, STEP>(image, lut, &mut pixels),
        BitDepth::Two => emit::<2, STEP>(image, lut, &mut pixels),
        BitDepth::Four => emit::<4, STEP>(image, lut, &mut pixels),
        _ => unreachable!(),
    }
    palette::Indexed {
        pixels,
        depth,
        colors: shades.iter().flat_map(|&g| [g; 3]).collect(),
        alpha: Vec::new(),
    }
}

fn opaque_gray_row(row: &[u8], analysis: &mut Analysis, count_white: bool) -> Option<usize> {
    #[cfg(target_arch = "x86_64")]
    let at = {
        let first = row.len().min(16);
        if let Some(bad) = opaque_gray_scalar(&row[..first], analysis, count_white) {
            return Some(bad);
        }
        first + x86::opaque_gray(&row[first..], analysis, count_white)
    };
    #[cfg(not(any(
        target_arch = "x86_64",
        all(target_arch = "aarch64", target_feature = "neon")
    )))]
    let at = 0;
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    let at = {
        let mut at = 0;
        use std::arch::aarch64::*;
        unsafe {
            let full = vdupq_n_u8(255);
            while at + 64 <= row.len() {
                let p = vld4q_u8(row.as_ptr().add(at));
                let gray = vandq_u8(vceqq_u8(p.0, p.1), vceqq_u8(p.1, p.2));
                if vminvq_u8(vandq_u8(gray, vceqq_u8(p.3, full))) != 255 {
                    break;
                }
                if analysis.bilevel {
                    let white = vceqq_u8(p.0, full);
                    analysis.bilevel =
                        vminvq_u8(vorrq_u8(white, vceqq_u8(p.0, vdupq_n_u8(0)))) == 255;
                    if count_white && analysis.bilevel {
                        analysis.white += vaddvq_u8(vandq_u8(white, vdupq_n_u8(1))) as usize;
                    }
                }
                at += 64;
            }
        }
        at
    };
    opaque_gray_scalar(&row[at..], analysis, count_white).map(|bad| at + bad)
}

fn opaque_gray_scalar(row: &[u8], analysis: &mut Analysis, count_white: bool) -> Option<usize> {
    for (i, p) in row.as_chunks::<4>().0.iter().enumerate() {
        if p[3] != 255 || p[0] != p[1] || p[1] != p[2] {
            return Some(i * 4);
        }
        analysis.bilevel &= p[0] == 0 || p[0] == 255;
        if count_white && analysis.bilevel {
            analysis.white += usize::from(p[0] == 255);
        }
    }
    None
}

// Defer indices and transparent-key occupancy while the raster can still be
// opaque gray. Return the first unverified pixel if this condition fails.
fn analyze_opaque_gray8(
    image: &RowImage<'_>,
    flags: &Transforms,
    analysis: &mut Analysis,
    allow_index: bool,
) -> (usize, usize, Option<palette::Indexed>) {
    let want_palette = allow_index && flags.gray_index;
    let need_background = flags.gray_background
        && image.width as usize * image.height as usize >= 65_536
        && (128..255).contains(&image.rows[0][0]);
    let mut lut = [u8::MAX; 256];
    let mut shades = Vec::new();
    for (y, row) in image.rows.iter().enumerate() {
        if let Some(offset) = opaque_gray_row(row, analysis, flags.white_zero) {
            return (y, offset, None);
        }
        if analysis.bilevel {
            if want_palette && shades.len() < 2 {
                if shades.is_empty() {
                    lut[row[0] as usize] = 0;
                    shades.push(row[0]);
                }
                let other = shades[0] ^ 255;
                if row.as_chunks::<4>().0.iter().any(|p| p[0] == other) {
                    lut[other as usize] = 1;
                    shades.push(other);
                }
            }
        } else if need_background || (want_palette && shades.len() <= 16) {
            let rows = [*row];
            visit::<true>(
                &RowImage {
                    rows: &rows,
                    ..*image
                },
                |p, _, _| {
                    let gray = p[0] as usize;
                    if need_background {
                        analysis.gray_used[gray] = true;
                    }
                    if want_palette && shades.len() <= 16 && lut[gray] == u8::MAX {
                        lut[gray] = shades.len() as u8;
                        shades.push(p[0]);
                    }
                    need_background || shades.len() <= 16
                },
            );
        }
    }
    let indexed = (!analysis.bilevel && want_palette && shades.len() <= 16)
        .then(|| gray_palette::<4>(image, &lut, &shades));
    (image.rows.len(), 0, indexed)
}

fn restore_gray_prefix(
    image: &RowImage<'_>,
    analysis: &mut Analysis,
    row: usize,
    offset: usize,
    allow_index: bool,
) {
    analysis.indexed =
        allow_index.then(|| palette::Indexer::new(image.width as usize * image.height as usize));
    if !allow_index {
        return;
    }
    let mut lut = [u16::MAX; 256];
    for prefix in image.rows[..row]
        .iter()
        .copied()
        .chain(std::iter::once(&image.rows[row][..offset]))
    {
        // The probe already established equal RGB and opaque alpha here.
        for run in prefix.as_chunks::<4>().0.chunk_by(|a, b| a[0] == b[0]) {
            let gray = run[0][0];
            if let Some(indexed) = &mut analysis.indexed {
                indexed.extend_gray(&mut lut, gray, run.len()).unwrap();
                if indexed.len() == 256 {
                    // Any failing pixel needs a new color/alpha combination.
                    // The prefix already fills the palette.
                    analysis.indexed = None;
                    return;
                }
            }
        }
    }
}

// Keep channel extraction separate from the dependent bitmap updates so LLVM
// can vectorize the loads, candidate membership and alpha classification.
fn key_ids<const STEP: usize, const BYTES: usize, const GRAY: bool, const WIDE: bool>(
    source: &[[u8; STEP]],
    ids: &mut [u32],
) {
    for (p, id) in source.iter().zip(ids) {
        let r = u32::from(p[0]);
        let color = if GRAY {
            if WIDE {
                r | ((u32::from(p[1]) ^ r) << 8)
            } else {
                r
            }
        } else {
            r | ((u32::from(p[BYTES]) ^ r) << 8) | ((u32::from(p[BYTES * 2]) ^ r) << 16)
        };
        let alpha = if BYTES == 2 {
            u16::from_be_bytes([p[STEP - 2], p[STEP - 1]])
        } else {
            u16::from(p[STEP - 1])
        };
        let opaque = alpha == if BYTES == 2 { 65535 } else { 255 };
        let hidden = alpha == 0;
        let outside = if BYTES == 2 && !GRAY && WIDE {
            (p[0] ^ p[1]) | (p[2] ^ p[3]) | (p[4] ^ p[5]) != 0
        } else {
            false
        };
        *id = (color & 0u32.wrapping_sub(u32::from(opaque)))
            | (u32::from(hidden) << 24)
            | (u32::from(!(opaque || hidden)) << 25)
            | (u32::from(outside) << 26);
    }
}

// Alpha is binary here. Check the whole image for opaque uses of the key,
// including pixels preceding the first transparent one.
fn exact_key(image: &RowImage<'_>, wide: bool) -> Option<[u16; 3]> {
    let bytes = image.depth as usize / 8;
    let channels = image.color.samples() - 1;
    let step = if image.layout == PixelLayout::Lxxa {
        4
    } else {
        (channels + 1) * bytes
    };
    let mut pixels = image.rows.iter().flat_map(|row| row.chunks_exact(step));
    let hidden = |p: &[u8]| p[step - 1] == 0;
    let first = pixels.clone().find(|p| hidden(p))?;
    let color = &first[..channels * bytes];
    if !pixels.all(|p| hidden(p) == p.starts_with(color)) {
        return None;
    }
    Some([0, 1, 2].map(|c| {
        let i = (c % channels) * bytes;
        if wide {
            u16::from_be_bytes([color[i], color[i + 1]])
        } else {
            color[i] as u16
        }
    }))
}

fn unused_key(image: &RowImage<'_>, gray: bool, wide: bool) -> Option<[u16; 3]> {
    let count = image.width as usize * image.height as usize;
    // With at least one transparent pixel, P candidate colors suffice for P
    // pixels. RGB16 candidates repeat each channel byte; only exact members of
    // that set occupy bits. Gray16 uses the full sample instead.
    let limit = count.min(if gray {
        if wide { 65536 } else { 256 }
    } else {
        1 << 24
    });
    let mut mask = vec![0u64; limit.div_ceil(64)];
    fn scan<const STEP: usize, const BYTES: usize, const GRAY: bool, const WIDE: bool>(
        image: &RowImage<'_>,
        mask: &mut [u64],
        limit: usize,
    ) -> Option<bool> {
        let mut transparent = false;
        let mut ids = [0; 64];
        for row in image.rows {
            for block in row.as_chunks::<STEP>().0.chunks(64) {
                let ids = &mut ids[..block.len()];
                key_ids::<STEP, BYTES, GRAY, WIDE>(block, ids);
                let summary = ids.iter().fold(0, |a, &id| a | id);
                if summary & (1 << 25) != 0 {
                    return None;
                }
                transparent |= summary & (1 << 24) != 0;
                for &id in ids.iter() {
                    if (id as usize) < limit {
                        mask[id as usize / 64] |= 1 << (id % 64);
                    }
                }
            }
        }
        Some(transparent)
    }
    let transparent = match (image.color, image.depth, image.layout, gray, wide) {
        (ColorType::GrayscaleAlpha, BitDepth::Eight, PixelLayout::Lxxa, _, _) => {
            scan::<4, 1, true, false>(image, &mut mask, limit)
        }
        (ColorType::GrayscaleAlpha, BitDepth::Eight, _, _, _) => {
            scan::<2, 1, true, false>(image, &mut mask, limit)
        }
        (ColorType::Rgba, BitDepth::Eight, _, true, _) => {
            scan::<4, 1, true, false>(image, &mut mask, limit)
        }
        (ColorType::Rgba, BitDepth::Eight, _, false, _) => {
            scan::<4, 1, false, false>(image, &mut mask, limit)
        }
        (ColorType::GrayscaleAlpha, BitDepth::Sixteen, _, _, true) => {
            scan::<4, 2, true, true>(image, &mut mask, limit)
        }
        (ColorType::GrayscaleAlpha, BitDepth::Sixteen, _, _, false) => {
            scan::<4, 2, true, false>(image, &mut mask, limit)
        }
        (ColorType::Rgba, BitDepth::Sixteen, _, true, false) => {
            scan::<8, 2, true, false>(image, &mut mask, limit)
        }
        (ColorType::Rgba, BitDepth::Sixteen, _, false, true) => {
            scan::<8, 2, false, true>(image, &mut mask, limit)
        }
        (ColorType::Rgba, BitDepth::Sixteen, _, false, false) => {
            scan::<8, 2, false, false>(image, &mut mask, limit)
        }
        _ => unreachable!(),
    }?;
    if !transparent {
        return None;
    }
    let (word, &bits) = mask
        .iter()
        .enumerate()
        .find(|(_, bits)| **bits != u64::MAX)?;
    let id = word * 64 + (!bits).trailing_zeros() as usize;
    if id >= limit {
        return None;
    }
    let key = if gray {
        let sample = if wide {
            ((id as u16 & 255) << 8) | (((id >> 8) as u16 ^ id as u16) & 255)
        } else {
            id as u16
        };
        [sample; 3]
    } else {
        let r = id as u8;
        let g = (id >> 8) as u8 ^ r;
        let b = (id >> 16) as u8 ^ r;
        [r, g, b].map(|v| u16::from(v) * if wide { 257 } else { 1 })
    };
    Some(key)
}

fn transparent_key(image: &RowImage<'_>, info: &mut OutputInfo, exact: bool) -> Option<RowLayout> {
    let gray = match info.color {
        ColorType::GrayscaleAlpha => true,
        ColorType::Rgba => false,
        _ => return None,
    };
    let wide = info.depth == BitDepth::Sixteen;
    let key = if exact {
        exact_key(image, wide)
    } else {
        unused_key(image, gray, wide)
    }?;
    fn write<const STEP: usize, const SOURCE_BYTES: usize, const BYTES: usize, const OUT: usize>(
        row: &[u8],
        output: &mut Vec<u8>,
        key: [u16; 3],
    ) {
        output.resize(row.len() / STEP * OUT, 0);
        for (p, dst) in row
            .as_chunks::<STEP>()
            .0
            .iter()
            .zip(output.as_chunks_mut::<OUT>().0)
        {
            let hidden = p[STEP - SOURCE_BYTES..].iter().all(|&v| v == 0);
            for c in 0..OUT / BYTES {
                if BYTES == 2 {
                    let value = if hidden {
                        key[c].to_be_bytes()
                    } else {
                        [p[c * SOURCE_BYTES], p[c * SOURCE_BYTES + 1]]
                    };
                    dst[c * 2..c * 2 + 2].copy_from_slice(&value);
                } else {
                    dst[c] = if hidden {
                        key[c] as u8
                    } else {
                        p[c * SOURCE_BYTES]
                    };
                }
            }
        }
    }
    let write = match (image.color, image.depth, image.layout, gray, wide) {
        (ColorType::GrayscaleAlpha, BitDepth::Eight, PixelLayout::Lxxa, _, _) => {
            write::<4, 1, 1, 1>
        }
        (ColorType::GrayscaleAlpha, BitDepth::Eight, _, _, _) => write::<2, 1, 1, 1>,
        (ColorType::Rgba, BitDepth::Eight, _, true, _) => write::<4, 1, 1, 1>,
        (ColorType::Rgba, BitDepth::Eight, _, false, _) => write::<4, 1, 1, 3>,
        (ColorType::GrayscaleAlpha, BitDepth::Sixteen, _, _, true) => write::<4, 2, 2, 2>,
        (ColorType::GrayscaleAlpha, BitDepth::Sixteen, _, _, false) => write::<4, 2, 1, 1>,
        (ColorType::Rgba, BitDepth::Sixteen, _, true, false) => write::<8, 2, 1, 1>,
        (ColorType::Rgba, BitDepth::Sixteen, _, false, true) => write::<8, 2, 2, 6>,
        (ColorType::Rgba, BitDepth::Sixteen, _, false, false) => write::<8, 2, 1, 3>,
        _ => unreachable!(),
    };
    let channels = if gray { 1 } else { 3 };
    info.color = if gray {
        ColorType::Grayscale
    } else {
        ColorType::Rgb
    };
    info.transparency = Some(
        key[..channels]
            .iter()
            .flat_map(|v| v.to_be_bytes())
            .collect(),
    );
    Some(RowLayout::Transparent(write, key))
}

#[inline(never)]
fn analyze_direct<const CACHE_PREVIOUS: bool>(
    image: &RowImage<'_>,
    flags: &Transforms,
    analysis: &mut Analysis,
    start_row: usize,
    start_offset: usize,
) {
    let gray_source = matches!(
        image.color,
        ColorType::Grayscale | ColorType::GrayscaleAlpha
    );
    for (y, row) in image.rows.iter().enumerate().skip(start_row) {
        let row = &row[if y == start_row { start_offset } else { 0 }..];
        let consumed = scan_blocks(image, row, analysis, flags);
        if !analysis.needed(image, flags) {
            break;
        }
        let tail = &row[consumed..];
        let rows = [tail];
        let image = RowImage {
            rows: &rows,
            ..*image
        };
        visit::<true>(&image, |p, exact, count| {
            analysis.exact8 &= exact;
            analysis.gray &= (!flags.exact && p[3] == 0) || (p[0] == p[1] && p[1] == p[2]);
            analysis.opaque &= p[3] == 255;
            if flags.transparency_key {
                analysis.binary_alpha &= p[3] == 0 || p[3] == 255;
            }
            analysis.bilevel &= p[0] == 0 || p[0] == 255;
            if flags.white_zero {
                analysis.white += count * usize::from(p[0] == 255);
            }
            if (flags.gray_background && analysis.gray && analysis.opaque)
                && p[3] == 255
                && p[0] == p[1]
                && p[1] == p[2]
            {
                analysis.gray_used[p[0] as usize] = true;
            }
            if let Some(indexed) = &mut analysis.indexed {
                if !exact
                    || indexed
                        .extend::<CACHE_PREVIOUS>(if !flags.exact && p[3] == 0 { [0; 4] } else { p }, count)
                        .is_none()
                    || (image.color == ColorType::Grayscale && indexed.len() > 16)
                    // All 256 opaque gray shades already fill the palette.
                    // Staying gray exceeds its palette limit; any later
                    // colored/transparent pixel would require color 257.
                    || ((gray_source || flags.grayscale) && analysis.gray && analysis.opaque && indexed.len() == 256)
                {
                    analysis.indexed = None;
                }
            }
            // Stop as soon as every permitted reduction is ruled out. A failed
            // palette must not turn ordinary truecolor input into a full scan.
            analysis.needed(&image, flags)
        });
        if !analysis.needed(&image, flags) {
            break;
        }
    }
}

pub(super) fn prepare(image: &RowImage<'_>, flags: &Transforms) -> (OutputInfo, Raster) {
    let input = RowLayout::Input(image.layout);
    let mut info = OutputInfo {
        width: image.width,
        height: image.height,
        color: image.color,
        depth: image.depth,
        palette: image.palette.map(<[u8]>::to_vec),
        transparency: image.transparency.map(<[u8]>::to_vec),
    };
    if image.color == ColorType::Indexed {
        let mut raster = Raster::Rows(input);
        if flags.sort_index && image.depth == BitDepth::Eight {
            if let Some(sorted) = palette::sort_by_luma(
                image.rows,
                image.palette.unwrap(),
                image.transparency.unwrap_or_default(),
            ) {
                info.palette = Some(sorted.colors);
                info.transparency = (!sorted.alpha.is_empty()).then_some(sorted.alpha);
                raster = Raster::Pixels(sorted.pixels);
            }
        }
        return (info, raster);
    }
    if !matches!(image.depth, BitDepth::Eight | BitDepth::Sixteen) {
        return (info, Raster::Rows(input));
    }
    let key_exact = image.transparency.is_none_or(|key| {
        image.depth == BitDepth::Sixteen && key.as_chunks::<2>().0.iter().all(|s| s[0] == s[1])
    });
    if !key_exact {
        return (info, Raster::Rows(input));
    }
    let count = image.width as usize * image.height as usize;
    let gray_source = matches!(
        image.color,
        ColorType::Grayscale | ColorType::GrayscaleAlpha
    );
    let allow_index = image.transparency.is_none()
        && count >= 256
        && flags.index
        && (!gray_source
            || if image.color == ColorType::Grayscale {
                flags.gray_index
            } else {
                flags.grayscale
            });
    let gray8 = image.color == ColorType::Grayscale && image.depth == BitDepth::Eight;
    let defer_gray =
        image.color == ColorType::Rgba && image.depth == BitDepth::Eight && flags.grayscale;
    let mut analysis =
        Analysis::new((allow_index && !gray8 && !defer_gray).then(|| palette::Indexer::new(count)));
    let (start_row, start_offset, mut gray_indexed) = if defer_gray {
        analyze_opaque_gray8(image, flags, &mut analysis, allow_index)
    } else {
        (0, 0, None)
    };
    let opaque_gray = defer_gray && start_row == image.rows.len();
    if defer_gray && !opaque_gray {
        restore_gray_prefix(image, &mut analysis, start_row, start_offset, allow_index);
    }
    if gray8 {
        gray_indexed = analyze_gray8(image, flags, &mut analysis, allow_index);
    } else if !opaque_gray {
        // Packed RGB runs already merge equal colors. Alpha canonicalization
        // and padding can still give adjacent runs the same palette key.
        if image.color == ColorType::Rgb && image.layout != PixelLayout::Rgbx {
            analyze_direct::<false>(image, flags, &mut analysis, start_row, start_offset);
        } else {
            analyze_direct::<true>(image, flags, &mut analysis, start_row, start_offset);
        }
    }
    if !analysis.exact8 {
        // Exact-depth analysis can stop at the first non-repeated sample.
        // Classify the remaining full-width alpha before allocating a key mask.
        fn binary_transparency<const STEP: usize>(image: &RowImage<'_>) -> bool {
            let mut hidden = false;
            for row in image.rows {
                let mut partial = 0;
                for p in row.as_chunks::<STEP>().0 {
                    let alpha = u16::from_be_bytes([p[STEP - 2], p[STEP - 1]]);
                    hidden |= alpha == 0;
                    partial |= alpha.wrapping_add(1) & 0xfffe;
                }
                if partial != 0 {
                    return false;
                }
            }
            hidden
        }
        let candidate = flags.transparency_key
            && match image.color {
                ColorType::GrayscaleAlpha => binary_transparency::<4>(image),
                ColorType::Rgba => binary_transparency::<8>(image),
                _ => false,
            };
        let layout = candidate
            .then(|| transparent_key(image, &mut info, flags.exact))
            .flatten();
        return (info, Raster::Rows(layout.unwrap_or(input)));
    }
    info.depth = BitDepth::Eight;
    if let Some(key) = &mut info.transparency {
        for sample in key.as_chunks_mut::<2>().0 {
            *sample = [0, sample[0]];
        }
    }
    // Existing tRNS keys prevent channel/depth reductions that would change
    // their meaning. Exact 16-to-8 narrowing above updates the key atomically.
    let reduce_channels = image.transparency.is_none();
    let gray = gray_source || (flags.grayscale && analysis.gray && reduce_channels);
    let alpha =
        matches!(image.color, ColorType::Rgba | ColorType::GrayscaleAlpha) && !analysis.opaque;
    info.color = match (gray, alpha) {
        (true, false) => ColorType::Grayscale,
        (true, true) => ColorType::GrayscaleAlpha,
        (false, false) => ColorType::Rgb,
        (false, true) => ColorType::Rgba,
    };
    if info.color != image.color || info.depth != image.depth {
        info.palette = None;
    }
    let bilevel = gray && !alpha && analysis.bilevel && reduce_channels;
    let white_zero = bilevel
        && flags.white_zero
        && (image.width as usize).div_ceil(8) * image.height as usize >= 8192
        && analysis.white > count / 2
        && analysis.white < count;
    let mut indexed = gray_indexed.or_else(|| {
        analysis.indexed.and_then(|p| {
            // Keep the cheap grayscale palette policy, but do not let an RGBA-to-GA
            // reduction disable the original alpha palette opportunity on L2.
            if bilevel || (gray && !alpha && (!flags.gray_index || p.len() > 16)) {
                None
            } else {
                Some(p.finish(image.width as usize, image.height as usize))
            }
        })
    });
    if indexed.is_none() && gray && !alpha && !bilevel && reduce_channels && flags.gray_background {
        indexed = gray_background(image, &analysis.gray_used);
    }
    if flags.sort_new_index
        && (!gray || alpha)
        && let Some(p) = &indexed
        && p.depth == BitDepth::Eight
    {
        indexed = palette::sort_by_luma(&[&p.pixels], &p.colors, &p.alpha).or(indexed);
    }
    if let Some(p) = indexed {
        info.color = ColorType::Indexed;
        info.depth = p.depth;
        info.palette = Some(p.colors);
        info.transparency = (!p.alpha.is_empty()).then_some(p.alpha);
        return (info, Raster::Pixels(p.pixels));
    }
    if flags.transparency_key
        && alpha
        && analysis.binary_alpha
        && let Some(layout) = transparent_key(image, &mut info, flags.exact)
    {
        return (info, Raster::Rows(layout));
    }
    if bilevel {
        info.depth = BitDepth::One;
        if white_zero {
            info.color = ColorType::Indexed;
            info.palette = Some(vec![255, 255, 255, 0, 0, 0]);
        }
    }
    if info.color == image.color && info.depth == image.depth {
        return (info, Raster::Rows(input));
    }
    if !bilevel {
        fn row_writer<const OUT: usize>(image: &RowImage<'_>) -> RowWriter {
            fn convert<
                const IN: usize,
                const BYTES: usize,
                const PADDED: bool,
                const STEP: usize,
                const OUT: usize,
            >(
                row: &[u8],
                output: &mut Vec<u8>,
            ) {
                let width = row.len() / STEP;
                output.resize(width * OUT, 0);
                #[cfg(target_arch = "x86_64")]
                let consumed = if OUT <= IN && (OUT != 2 || IN != 3) {
                    x86::write::<STEP, BYTES, OUT>(row, output)
                } else {
                    0
                };
                #[cfg(not(any(
                    target_arch = "x86_64",
                    all(target_arch = "aarch64", target_feature = "neon")
                )))]
                let consumed = 0;
                #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
                let consumed = {
                    let mut consumed = 0;
                    if BYTES == 1 {
                        use std::arch::aarch64::*;
                        unsafe {
                            while consumed + 16 <= width {
                                let ptr = row.as_ptr().add(consumed * STEP);
                                let (mut r, g, b, a) = match STEP {
                                    1 => {
                                        let r = vld1q_u8(ptr);
                                        (r, r, r, vdupq_n_u8(255))
                                    }
                                    2 => {
                                        let v = vld2q_u8(ptr);
                                        (v.0, v.0, v.0, v.1)
                                    }
                                    3 => {
                                        let v = vld3q_u8(ptr);
                                        (v.0, v.1, v.2, vdupq_n_u8(255))
                                    }
                                    4 => {
                                        let v = vld4q_u8(ptr);
                                        (
                                            v.0,
                                            if IN == 2 { v.0 } else { v.1 },
                                            if IN == 2 { v.0 } else { v.2 },
                                            if IN == 3 { vdupq_n_u8(255) } else { v.3 },
                                        )
                                    }
                                    _ => unreachable!(),
                                };
                                if OUT == 2 {
                                    r = vbicq_u8(r, vceqq_u8(a, vdupq_n_u8(0)));
                                }
                                let ptr = output.as_mut_ptr().add(consumed * OUT);
                                match OUT {
                                    1 => vst1q_u8(ptr, r),
                                    2 => vst2q_u8(ptr, uint8x16x2_t(r, a)),
                                    3 => vst3q_u8(ptr, uint8x16x3_t(r, g, b)),
                                    4 => vst4q_u8(ptr, uint8x16x4_t(r, g, b, a)),
                                    _ => unreachable!(),
                                }
                                consumed += 16;
                            }
                        }
                    }
                    consumed
                };
                for (source, dst) in row[consumed * STEP..]
                    .as_chunks::<STEP>()
                    .0
                    .iter()
                    .zip(output[consumed * OUT..].as_chunks_mut::<OUT>().0)
                {
                    let mut p = rgba8::<IN, BYTES, PADDED>(source);
                    if p[3] == 0 && OUT == 2 {
                        p[0] = 0;
                    }
                    if OUT <= 2 {
                        dst[0] = p[0];
                        if OUT == 2 {
                            dst[1] = p[3];
                        }
                    } else {
                        dst.copy_from_slice(&p[..OUT]);
                    }
                }
            }
            match (image.color, image.depth, image.layout) {
                (ColorType::Grayscale, BitDepth::Eight, _) => convert::<1, 1, false, 1, OUT>,
                (ColorType::GrayscaleAlpha, BitDepth::Eight, PixelLayout::Lxxa) => {
                    convert::<2, 1, true, 4, OUT>
                }
                (ColorType::GrayscaleAlpha, BitDepth::Eight, _) => convert::<2, 1, false, 2, OUT>,
                (ColorType::Rgb, BitDepth::Eight, PixelLayout::Rgbx) => {
                    convert::<3, 1, true, 4, OUT>
                }
                (ColorType::Rgb, BitDepth::Eight, _) => convert::<3, 1, false, 3, OUT>,
                (ColorType::Rgba, BitDepth::Eight, _) => convert::<4, 1, false, 4, OUT>,
                // Exact narrowing makes the two bytes equal, including Gray16Le.
                (ColorType::Grayscale, BitDepth::Sixteen, _) => convert::<1, 2, false, 2, OUT>,
                (ColorType::GrayscaleAlpha, BitDepth::Sixteen, _) => convert::<2, 2, false, 4, OUT>,
                (ColorType::Rgb, BitDepth::Sixteen, _) => convert::<3, 2, false, 6, OUT>,
                (ColorType::Rgba, BitDepth::Sixteen, _) => convert::<4, 2, false, 8, OUT>,
                _ => unreachable!(),
            }
        }
        // In an exact GA8 projection the first and last bytes are the gray
        // and alpha samples, including when narrowing repeated 16-bit bytes.
        fn exact_ga<const STEP: usize>(row: &[u8], output: &mut Vec<u8>) {
            output.clear();
            output.extend(
                row.as_chunks::<STEP>()
                    .0
                    .iter()
                    .flat_map(|p| [p[0], p[STEP - 1]]),
            );
        }
        let write: RowWriter = match info.color {
            ColorType::Grayscale => row_writer::<1>(image),
            ColorType::GrayscaleAlpha if flags.exact => {
                if image.depth == BitDepth::Sixteen && image.color == ColorType::Rgba {
                    exact_ga::<8>
                } else {
                    exact_ga::<4>
                }
            }
            ColorType::GrayscaleAlpha => row_writer::<2>(image),
            ColorType::Rgb => row_writer::<3>(image),
            ColorType::Rgba => row_writer::<4>(image),
            ColorType::Indexed => unreachable!(),
        };
        return (info, Raster::Rows(RowLayout::Convert(write)));
    }
    fn pack<const STEP: usize, const INVERT: bool>(row: &[u8], output: &mut Vec<u8>) {
        let width = row.len() / STEP;
        output.resize(width.div_ceil(8), 0);
        #[cfg(not(target_arch = "x86_64"))]
        let first = 0;
        #[cfg(target_arch = "x86_64")]
        let first = if STEP == 1
            && width >= 64
            && matches!(crate::row_ops::backend(), crate::row_ops::Backend::Avx2)
        {
            // SAFETY: The AVX2 backend is available and all samples are 0 or 255.
            unsafe { x86::pack_bilevel::<INVERT>(row, output) }
        } else {
            0
        };
        for (source, dst) in row[first * 8 * STEP..]
            .chunks_exact(8 * STEP)
            .zip(output[first..].iter_mut())
        {
            let samples = std::array::from_fn(|i| source[i * STEP]);
            let bits = u64::from_le_bytes(samples) & 0x0101_0101_0101_0101;
            *dst = (bits.wrapping_mul(0x8040_2010_0804_0201) >> 56) as u8
                ^ if INVERT { 255 } else { 0 };
        }
        if width % 8 != 0 {
            let mut byte = 0;
            for (i, source) in row[width / 8 * 8 * STEP..].chunks_exact(STEP).enumerate() {
                byte |= u8::from((source[0] != 0) ^ INVERT) << (7 - i);
            }
            *output.last_mut().unwrap() = byte;
        }
    }
    fn bilevel_writer<const INVERT: bool>(step: usize) -> RowWriter {
        match step {
            1 => pack::<1, INVERT>,
            2 => pack::<2, INVERT>,
            3 => pack::<3, INVERT>,
            4 => pack::<4, INVERT>,
            6 => pack::<6, INVERT>,
            8 => pack::<8, INVERT>,
            _ => unreachable!(),
        }
    }
    let step = match image.layout {
        PixelLayout::Rgbx | PixelLayout::Lxxa => 4,
        _ => image.color.samples() * (image.depth as usize / 8),
    };
    let write = if white_zero {
        bilevel_writer::<true>(step)
    } else {
        bilevel_writer::<false>(step)
    };
    (info, Raster::Rows(RowLayout::Convert(write)))
}

fn gray_background(image: &RowImage<'_>, present: &[bool; 256]) -> Option<palette::Indexed> {
    if image.width as usize * (image.height as usize) < 65_536 {
        return None;
    }
    let step = match image.layout {
        PixelLayout::Rgbx => 4,
        _ => image.color.samples() * (image.depth as usize / 8),
    };
    let gray = |x: usize, y: usize| {
        image.rows[y][x * step + usize::from(image.layout == PixelLayout::Gray16Le)]
    };
    let background = gray(0, 0);
    if background < 128 || background == 255 {
        return None;
    }
    let mut edges = 0;
    let mut same = 0;
    let mut brighter = 0;
    for y in 0..16 {
        let row = ((2 * y + 1) * u64::from(image.height) / 32) as usize;
        edges += usize::from(gray(0, row) == background)
            + usize::from(gray(image.width as usize - 1, row) == background);
        for x in 0..16 {
            let value = gray(((2 * x + 1) * u64::from(image.width) / 32) as usize, row);
            same += usize::from(value == background);
            brighter += usize::from(value > background);
        }
    }
    if edges < 24 || same < 32 || brighter < 4 {
        return None;
    }
    let mut colors = vec![background; 3];
    let mut lut = [0; 256];
    for value in (0..=255u8).rev() {
        if value != background && present[value as usize] {
            lut[value as usize] = (colors.len() / 3) as u8;
            colors.extend_from_slice(&[value; 3]);
        }
    }
    let mut pixels = Vec::with_capacity(image.width as usize * image.height as usize);
    visit::<false>(image, |p, _, _| {
        pixels.push(lut[p[0] as usize]);
        true
    });
    Some(palette::Indexed {
        pixels,
        depth: BitDepth::Eight,
        colors,
        alpha: Vec::new(),
    })
}

#[cfg(test)]
mod tests {
    use super::super::{Level, encode};
    use super::*;

    fn prepared_row(image: &RowImage<'_>, flags: &Transforms) -> (OutputInfo, Vec<u8>) {
        let (info, raster) = prepare(image, flags);
        let Raster::Rows(layout) = raster else {
            panic!("expected a row conversion")
        };
        let mut pixels = Vec::new();
        layout.visit_rows(image.rows, &[], |_, row, _| pixels.extend_from_slice(row));
        (info, pixels)
    }

    #[test]
    fn transparent_key_avoids_opaque_colors_and_preserves_partial_alpha() {
        let image = RowImage {
            width: 3,
            height: 1,
            color: ColorType::Rgba,
            depth: BitDepth::Eight,
            layout: PixelLayout::Packed,
            rows: &[&[0, 0, 0, 255, 1, 1, 1, 0, 2, 3, 2, 255]],
            palette: None,
            transparency: None,
        };
        let flags = encode::color_transforms(Level::Fast.into());
        let (info, pixels) = prepared_row(&image, &flags);
        assert_eq!(pixels, [0, 0, 0, 1, 1, 1, 2, 3, 2]);
        assert_eq!(info.transparency.unwrap(), [0, 1, 0, 1, 0, 1]);
        assert_eq!(
            prepare(
                &RowImage {
                    width: 1,
                    rows: &[&[1, 2, 3, 254]],
                    ..image
                },
                &flags
            )
            .0
            .color,
            ColorType::Rgba
        );
        let mut occupied: Vec<_> = (0..=255).flat_map(|v| [v, v, v, 255]).collect();
        occupied.extend([1, 2, 3, 255]);
        occupied.extend([42, 42, 42, 0]);
        let (info, pixels) = prepared_row(
            &RowImage {
                width: 258,
                rows: &[&occupied],
                ..image
            },
            &flags,
        );
        assert_eq!(info.color, ColorType::Rgb);
        assert_eq!(info.transparency.as_deref(), Some(&[0, 0, 0, 1, 0, 0][..]));
        assert_eq!(&pixels[257 * 3..], &[0, 1, 0]);
    }

    #[test]
    fn transparent_keys_extend_beyond_repeated_bytes_at_both_depths() {
        let mut flags = encode::color_transforms(Level::Fast.into());
        flags.index = false;
        flags.grayscale = false;
        for depth in [BitDepth::Eight, BitDepth::Sixteen] {
            for count in [1usize, 2, 63, 64, 65, 127, 128, 129, 257, 258] {
                let mut pixels = Vec::new();
                for id in 0..count - 1 {
                    let r = id as u8;
                    for v in [r, (id >> 8) as u8 ^ r, (id >> 16) as u8 ^ r, 255] {
                        pixels.push(v);
                        if depth == BitDepth::Sixteen {
                            pixels.push(v);
                        }
                    }
                }
                if depth == BitDepth::Sixteen {
                    // Keep all repeated-byte candidates above, and add an exact
                    // 16-bit color whose projection lies outside the small mask.
                    pixels.extend([1, 0, 2, 0, 3, 0, 255, 255]);
                }
                pixels.extend(vec![0; 4 * depth as usize / 8]);
                let image = RowImage {
                    width: (count + usize::from(depth == BitDepth::Sixteen)) as u32,
                    height: 1,
                    color: ColorType::Rgba,
                    depth,
                    layout: PixelLayout::Packed,
                    rows: &[&pixels],
                    palette: None,
                    transparency: None,
                };
                let (info, output) = prepared_row(&image, &flags);
                let id = count - 1;
                let r = id as u8;
                let samples = [r, (id >> 8) as u8 ^ r, (id >> 16) as u8 ^ r]
                    .map(|v| u16::from(v) * if depth == BitDepth::Sixteen { 257 } else { 1 });
                let key: Vec<_> = samples.into_iter().flat_map(u16::to_be_bytes).collect();
                assert_eq!(
                    info.transparency.as_deref(),
                    Some(key.as_slice()),
                    "{depth:?} count={count}"
                );
                let expected: Vec<_> = if depth == BitDepth::Sixteen {
                    key
                } else {
                    samples.map(|v| v as u8).to_vec()
                };
                assert_eq!(&output[output.len() - expected.len()..], expected);
            }
        }
    }

    #[test]
    fn sixteen_bit_rgb_keys_ignore_colors_outside_repeated_channel_candidates() {
        let mut flags = encode::color_transforms(Level::Fast.into());
        flags.index = false;
        for different_channel in [None, Some(0), Some(1), Some(2)] {
            let mut pixels: Vec<_> = (0..=255u8)
                .flat_map(|v| [v, v, v, v, v, v, 255, 255])
                .collect();
            let mut candidate = [0, 0, 1, 1, 0, 0, 255, 255];
            if let Some(channel) = different_channel {
                candidate[channel * 2 + 1] ^= 7;
            }
            pixels.extend(candidate);
            // Prevent exact narrowing even when the candidate itself is exact.
            pixels.extend([1, 0, 2, 0, 3, 0, 255, 255]);
            pixels.extend([0; 8]);
            let image = RowImage {
                width: 259,
                height: 1,
                color: ColorType::Rgba,
                depth: BitDepth::Sixteen,
                layout: PixelLayout::Packed,
                rows: &[&pixels],
                palette: None,
                transparency: None,
            };
            let (info, output) = prepared_row(&image, &flags);
            let expected = if different_channel.is_some() {
                [0, 0, 1, 1, 0, 0]
            } else {
                [1, 1, 0, 0, 1, 1]
            };
            assert_eq!(info.transparency.as_deref(), Some(expected.as_slice()));
            for (actual, original) in output.chunks_exact(6).take(258).zip(pixels.chunks_exact(8)) {
                assert_eq!(actual, &original[..6]);
            }
            assert_eq!(&output[258 * 6..], expected);
        }
    }

    #[test]
    fn sixteen_bit_transparent_keys_prefer_identical_bytes_even_when_projection_is_used() {
        let mut flags = encode::color_transforms(Level::Fast.into());
        flags.index = false;
        for color in [ColorType::GrayscaleAlpha, ColorType::Rgba] {
            for missing in [0u8, 37, 255] {
                let mut pixels = Vec::new();
                for shade in 0..=255u8 {
                    if shade == missing {
                        continue;
                    }
                    for _ in 0..color.samples() - 1 {
                        pixels.extend([shade, shade]);
                    }
                    pixels.extend([255, 255]);
                }
                // Occupy the preferred key's high-byte projection, but not the
                // exact repeated-byte color. This also prevents 16-to-8 narrowing.
                for _ in 0..color.samples() - 1 {
                    pixels.extend([missing, missing ^ 1]);
                }
                pixels.extend([255, 255]);
                pixels.extend(vec![0; color.samples() * 2]);
                let image = RowImage {
                    width: 257,
                    height: 1,
                    color,
                    depth: BitDepth::Sixteen,
                    layout: PixelLayout::Packed,
                    rows: &[&pixels],
                    palette: None,
                    transparency: None,
                };
                let (info, output) = prepared_row(&image, &flags);
                assert_eq!(info.depth, BitDepth::Sixteen);
                assert_eq!(
                    info.transparency.as_deref(),
                    Some(vec![missing; (color.samples() - 1) * 2].as_slice())
                );
                assert_eq!(
                    &output[256 * (color.samples() - 1) * 2..],
                    vec![missing; (color.samples() - 1) * 2]
                );
            }
        }
    }

    #[test]
    fn transparent_keys_reject_partial_alpha_and_full_gray_spaces() {
        let mut flags = encode::color_transforms(Level::Fast.into());
        flags.index = false;
        for (color, depth) in [
            (ColorType::GrayscaleAlpha, BitDepth::Eight),
            (ColorType::GrayscaleAlpha, BitDepth::Sixteen),
            (ColorType::Rgba, BitDepth::Sixteen),
        ] {
            let bytes = depth as usize / 8;
            let mut pixels: Vec<u8> = (0..130)
                .flat_map(|i| {
                    (0..color.samples()).flat_map(move |c| {
                        let v: u16 = if c == color.samples() - 1 {
                            if i == 129 { 0 } else { 65535 }
                        } else {
                            (i * 79 + c * 33) as u16
                        };
                        if bytes == 2 {
                            v.to_be_bytes().to_vec()
                        } else {
                            vec![v as u8]
                        }
                    })
                })
                .collect();
            for partial in [1u16, 255, 256, 65534] {
                if bytes == 1 && partial >= 255 {
                    continue;
                }
                let at = 127 * color.samples() * bytes + (color.samples() - 1) * bytes;
                if bytes == 2 {
                    pixels[at..at + 2].copy_from_slice(&partial.to_be_bytes());
                } else {
                    pixels[at] = partial as u8;
                }
                let image = RowImage {
                    width: 130,
                    height: 1,
                    color,
                    depth,
                    layout: PixelLayout::Packed,
                    rows: &[&pixels],
                    palette: None,
                    transparency: None,
                };
                assert!(prepare(&image, &flags).0.transparency.is_none());
            }
        }
        for depth in [BitDepth::Eight, BitDepth::Sixteen] {
            let shades = if depth == BitDepth::Eight { 256 } else { 65536 };
            let mut pixels: Vec<u8> = (0..shades)
                .flat_map(|v| {
                    if depth == BitDepth::Eight {
                        vec![v as u8, 255]
                    } else {
                        [v as u16, 65535]
                            .into_iter()
                            .flat_map(u16::to_be_bytes)
                            .collect()
                    }
                })
                .collect();
            pixels.extend(vec![0; 2 * depth as usize / 8]);
            let image = RowImage {
                width: shades + 1,
                height: 1,
                color: ColorType::GrayscaleAlpha,
                depth,
                layout: PixelLayout::Packed,
                rows: &[&pixels],
                palette: None,
                transparency: None,
            };
            assert!(prepare(&image, &flags).0.transparency.is_none());
        }
    }
}
