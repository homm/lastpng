//! Encode deinterlaced PNG samples from contiguous buffers or separately stored rows.
//! Multi-byte samples are big-endian.
//!
//! ```
//! use lastpng::{BitDepth, ColorType, Encoder, Level, PixelFormat, PixelLayout};
//!
//! let format = PixelFormat::new(ColorType::Rgb, BitDepth::Eight, PixelLayout::Rgbx);
//! let encoder = Encoder::from_buffer(1, 1, format, &[15, 42, 63, 0], Level::Fast)?;
//! let mut bytes = Vec::new(); // A File or another Write works here too.
//! encoder.write_png(&mut bytes)?;
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```
use std::error::Error;
pub mod deflate;
mod encode;
#[cfg(feature = "c-api")]
mod ffi;
pub(crate) use color::Raster;
pub use encode::*;
mod color;
mod palette;
pub(crate) mod row_model;
pub(crate) mod row_ops;
mod tiny;

/// PNG color type as encoded in IHDR.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum ColorType {
    Grayscale = 0,
    Rgb = 2,
    Indexed = 3,
    GrayscaleAlpha = 4,
    Rgba = 6,
}

impl ColorType {
    pub const fn from_u8(value: u8) -> Option<Self> {
        match value {
            0 => Some(Self::Grayscale),
            2 => Some(Self::Rgb),
            3 => Some(Self::Indexed),
            4 => Some(Self::GrayscaleAlpha),
            6 => Some(Self::Rgba),
            _ => None,
        }
    }

    pub const fn samples(self) -> usize {
        match self {
            Self::Grayscale | Self::Indexed => 1,
            Self::GrayscaleAlpha => 2,
            Self::Rgb => 3,
            Self::Rgba => 4,
        }
    }
}

/// PNG sample bit depth as encoded in IHDR.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum BitDepth {
    One = 1,
    Two = 2,
    Four = 4,
    Eight = 8,
    Sixteen = 16,
}

impl BitDepth {
    pub const fn from_u8(value: u8) -> Option<Self> {
        match value {
            1 => Some(Self::One),
            2 => Some(Self::Two),
            4 => Some(Self::Four),
            8 => Some(Self::Eight),
            16 => Some(Self::Sixteen),
            _ => None,
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub enum Level {
    Ultrafast,
    Fast,
    Balance,
    High,
    Extra,
    MaxEffort,
}

#[derive(Clone, Copy)]
pub struct PixelFormat<'a> {
    pub color: ColorType,
    pub depth: BitDepth,
    pub layout: PixelLayout,
    /// RGB triples for PLTE, if present.
    pub palette: Option<&'a [u8]>,
    /// PNG tRNS payload, if present.
    pub transparency: Option<&'a [u8]>,
}

impl PixelFormat<'_> {
    pub fn new(color: ColorType, depth: BitDepth, layout: PixelLayout) -> Self {
        Self {
            color,
            depth,
            layout,
            palette: None,
            transparency: None,
        }
    }
}

/// Byte order of the input pixels. Padding bytes have no effect on the PNG.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PixelLayout {
    /// Tightly packed PNG samples, with 16-bit samples in big-endian order.
    Packed,
    /// Pillow RGB: four bytes per pixel, with RGB in bytes 0, 1 and 2.
    Rgbx,
    /// Pillow LA: four bytes per pixel, with luminance in byte 0 and alpha in byte 3.
    Lxxa,
    /// One byte per grayscale pixel, zero for black and nonzero for white.
    Bilevel8,
    /// Unsigned 16-bit grayscale samples in little-endian order.
    Gray16Le,
}

fn pack_bilevel_byte(pixels: &[u8]) -> u8 {
    let mut byte = 0;
    for (i, &pixel) in pixels.iter().enumerate() {
        byte |= u8::from(pixel != 0) << (7 - i);
    }
    byte
}

pub(crate) type RowWriter = fn(&[u8], &mut Vec<u8>);

/// How to obtain a packed output row from a borrowed source row.
#[derive(Clone, Copy)]
pub(crate) enum RowLayout {
    Input(PixelLayout),
    Convert(RowWriter),
    Transparent(fn(&[u8], &mut Vec<u8>, [u16; 3]), [u16; 3]),
}

impl RowLayout {
    fn pack<'a>(self, raw: &'a [u8], buffer: &'a mut Vec<u8>) -> &'a [u8] {
        match self {
            Self::Input(PixelLayout::Packed) => return raw,
            Self::Input(PixelLayout::Bilevel8) => {
                buffer.resize(raw.len().div_ceil(8), 0);
                for (dst, pixels) in buffer.iter_mut().zip(raw.chunks(8)) {
                    *dst = pack_bilevel_byte(pixels);
                }
            }
            Self::Input(PixelLayout::Gray16Le) => {
                buffer.resize(raw.len(), 0);
                for (dst, &[lo, hi]) in buffer
                    .as_chunks_mut::<2>()
                    .0
                    .iter_mut()
                    .zip(raw.as_chunks::<2>().0)
                {
                    *dst = [hi, lo];
                }
            }
            Self::Input(PixelLayout::Rgbx) => {
                buffer.resize(raw.len() / 4 * 3, 0);
                for (dst, &[r, g, b, _]) in buffer
                    .as_chunks_mut::<3>()
                    .0
                    .iter_mut()
                    .zip(raw.as_chunks::<4>().0)
                {
                    *dst = [r, g, b];
                }
            }
            Self::Input(PixelLayout::Lxxa) => {
                buffer.resize(raw.len() / 2, 0);
                for (dst, &[l, _, _, a]) in buffer
                    .as_chunks_mut::<2>()
                    .0
                    .iter_mut()
                    .zip(raw.as_chunks::<4>().0)
                {
                    *dst = [l, a];
                }
            }
            Self::Convert(write) => write(raw, buffer),
            Self::Transparent(write, key) => write(raw, buffer, key),
        }
        buffer
    }

    fn is_packed(self) -> bool {
        matches!(self, Self::Input(PixelLayout::Packed))
    }

    // The initial previous row is already packed.
    fn visit_rows(
        self,
        rows: &[&[u8]],
        first_above: &[u8],
        mut visit: impl FnMut(usize, &[u8], &[u8]),
    ) {
        self.try_visit_rows(rows, first_above, |y, row, prev| {
            visit(y, row, prev);
            Ok(())
        })
        .unwrap();
    }

    fn try_visit_rows(
        self,
        rows: &[&[u8]],
        first_above: &[u8],
        mut visit: impl FnMut(usize, &[u8], &[u8]) -> std::io::Result<()>,
    ) -> std::io::Result<()> {
        if self.is_packed() {
            let mut above = first_above;
            for (y, &row) in rows.iter().enumerate() {
                visit(y, row, above)?;
                above = row;
            }
        } else {
            let mut previous = Vec::new();
            let mut current = Vec::new();
            for (y, &raw) in rows.iter().enumerate() {
                let row = self.pack(raw, &mut current);
                visit(y, row, if y == 0 { first_above } else { &previous })?;
                std::mem::swap(&mut previous, &mut current);
            }
        }
        Ok(())
    }
}

/// Each slice is one input row, in top-to-bottom order.
#[derive(Clone, Copy)]
pub(crate) struct RowImage<'a, L = PixelLayout> {
    pub width: u32,
    pub height: u32,
    pub color: ColorType,
    pub depth: BitDepth,
    pub layout: L,
    pub rows: &'a [&'a [u8]],
    /// RGB triples for PLTE, if present.
    pub palette: Option<&'a [u8]>,
    /// PNG tRNS payload, if present.
    pub transparency: Option<&'a [u8]>,
}

pub(crate) type FilterImage<'a> = RowImage<'a, RowLayout>;

impl FilterImage<'_> {
    fn preceding_row<'a>(&'a self, y: usize, zero: &'a [u8], scratch: &'a mut Vec<u8>) -> &'a [u8] {
        if y == 0 {
            zero
        } else {
            self.layout.pack(self.rows[y - 1], scratch)
        }
    }
}

// Compare exact horizontal and vertical matches in bounded windows. Runs of
// equal predictor bytes become zeros, which Ultrafast encodes as runs.
fn prefer_sub(layout: RowLayout, data: &[&[u8]], stride: usize, height: usize, bpp: usize) -> bool {
    let mut horizontal = 0;
    let mut vertical = 0;
    let rows = height.min(8);
    let mut current_row = Vec::new();
    let mut previous_row = Vec::new();
    for i in 0..rows {
        let y = (2 * i + 1) * height / (2 * rows);
        let (layout, row, prev) = match layout {
            RowLayout::Input(input) => (input, data[y], data[y.saturating_sub(1)]),
            _ => (
                PixelLayout::Packed,
                layout.pack(data[y], &mut current_row),
                if y == 0 {
                    &[][..]
                } else {
                    layout.pack(data[y - 1], &mut previous_row)
                },
            ),
        };
        let start = bpp.min(stride) + (stride.saturating_sub(bpp + 32)) * i / rows;
        for x in start..(start + 32).min(stride) {
            let byte = |r: &[u8], i: usize| match layout {
                PixelLayout::Packed => r[i],
                PixelLayout::Rgbx => r[i / 3 * 4 + i % 3],
                PixelLayout::Lxxa => r[i / 2 * 4 + (i % 2) * 3],
                PixelLayout::Gray16Le => r[i ^ 1],
                PixelLayout::Bilevel8 => pack_bilevel_byte(&r[i * 8..r.len().min(i * 8 + 8)]),
            };
            let current = byte(row, x);
            horizontal += usize::from(current == byte(row, x - bpp));
            let above = if y == 0 { 0 } else { byte(prev, x) };
            vertical += usize::from(current == above);
        }
    }
    horizontal > vertical
}

// Only a repaired row that differs from the source affects the next predictor.
#[derive(Default)]
struct TransparentRows {
    above: Vec<u8>,
    row: Vec<u8>,
}

#[inline(always)]
fn alpha_zero<const BPP: usize, const ALPHA: usize>(pixel: &[u8; BPP]) -> bool {
    match ALPHA {
        1 => pixel[BPP - 1] == 0,
        2 => u16::from_ne_bytes(pixel[BPP - ALPHA..].try_into().unwrap()) == 0,
        _ => false,
    }
}

#[derive(Default)]
struct HiddenPixels {
    tail: usize,
    any: bool,
    above_changed: bool,
}

impl HiddenPixels {
    fn prepare<const BPP: usize, const ALPHA: usize>(
        &mut self,
        raw: &[u8],
        original_above: Option<&[u8]>,
        above: &[u8],
    ) {
        let raw = raw.as_chunks::<BPP>().0;
        self.any = raw.iter().any(alpha_zero::<BPP, ALPHA>);
        self.tail = raw
            .iter()
            .rposition(|p| !alpha_zero::<BPP, ALPHA>(p))
            .map_or(0, |x| x + 1);
        self.above_changed = original_above.is_some_and(|original| original != above);
    }
}

#[inline]
fn hidden_predict<const F: u8>(left: u8, above: u8, corner: u8) -> u8 {
    match F {
        0 => 0,
        1 => left,
        2 => above,
        3 => ((left as u16 + above as u16) / 2) as u8,
        4 => paeth(left, above, corner),
        _ => unreachable!(),
    }
}

// The input residuals already contain the exact alpha bytes. Only colors change.
fn patch_hidden<const F: u8, const BPP: usize, const ALPHA: usize>(
    raw: &[u8],
    above: &[u8],
    out: &mut [u8],
    row: &mut [u8],
    pixels: &HiddenPixels,
    defer_tail: bool,
) {
    let raw = raw.as_chunks::<BPP>().0;
    let above = above.as_chunks::<BPP>().0;
    let row = row.as_chunks_mut::<BPP>().0;
    let out = out[1..].as_chunks_mut::<BPP>().0;
    if defer_tail {
        for pixel in &mut out[pixels.tail..] {
            pixel[..BPP - ALPHA].fill(0);
        }
    }
    let end = if defer_tail { pixels.tail } else { raw.len() };
    for x in 0..end {
        let hidden = alpha_zero::<BPP, ALPHA>(&raw[x]);
        let left_hidden = x > 0 && alpha_zero::<BPP, ALPHA>(&raw[x - 1]);
        if !hidden && !((F == 1 || F >= 3) && left_hidden) && !(F >= 2 && pixels.above_changed) {
            continue;
        }
        let left = if (F == 1 || F >= 3) && x > 0 {
            if left_hidden { row[x - 1] } else { raw[x - 1] }
        } else {
            [0; BPP]
        };
        let up = if F >= 2 { above[x] } else { [0; BPP] };
        let corner = if F == 4 && x > 0 {
            above[x - 1]
        } else {
            [0; BPP]
        };
        for k in 0..BPP - ALPHA {
            let prediction = hidden_predict::<F>(left[k], up[k], corner[k]);
            if hidden {
                row[x][k] = prediction;
                out[x][k] = 0;
            } else {
                out[x][k] = raw[x][k].wrapping_sub(prediction);
            }
        }
    }
}

fn reconstruct_hidden_tail<const F: u8, const BPP: usize, const ALPHA: usize>(
    row: &mut [u8],
    above: &[u8],
    start: usize,
) {
    let row = row.as_chunks_mut::<BPP>().0;
    let above = above.as_chunks::<BPP>().0;
    if F == 0 {
        row[start..].fill([0; BPP]);
    } else if F == 1 {
        let mut left = if start == 0 { [0; BPP] } else { row[start - 1] };
        left[BPP - ALPHA..].fill(0);
        row[start..].fill(left);
    } else if F == 2 {
        for (dst, src) in row[start..].iter_mut().zip(&above[start..]) {
            *dst = *src;
            dst[BPP - ALPHA..].fill(0);
        }
    } else {
        for x in start..row.len() {
            let left = if x == 0 { [0; BPP] } else { row[x - 1] };
            let corner = if x == 0 { [0; BPP] } else { above[x - 1] };
            for k in 0..BPP - ALPHA {
                row[x][k] = hidden_predict::<F>(left[k], above[x][k], corner[k]);
            }
            row[x][BPP - ALPHA..].fill(0);
        }
    }
}

impl TransparentRows {
    fn repair<const BPP: usize, const ALPHA: usize>(
        &mut self,
        raw: &[u8],
        original_above: &[u8],
        out: &mut [u8],
    ) {
        let changed = !self.above.is_empty();
        let above = if changed {
            &self.above[..]
        } else {
            original_above
        };
        let mut hidden = HiddenPixels::default();
        hidden.prepare::<BPP, ALPHA>(raw, changed.then_some(original_above), above);
        if !hidden.any && !changed {
            return;
        }
        self.row.clear();
        self.row.extend_from_slice(raw);
        let row = &mut self.row;
        match out[0] {
            0 => patch_hidden::<0, BPP, ALPHA>(raw, above, out, row, &hidden, false),
            1 => patch_hidden::<1, BPP, ALPHA>(raw, above, out, row, &hidden, false),
            2 => patch_hidden::<2, BPP, ALPHA>(raw, above, out, row, &hidden, false),
            3 => patch_hidden::<3, BPP, ALPHA>(raw, above, out, row, &hidden, false),
            4 => patch_hidden::<4, BPP, ALPHA>(raw, above, out, row, &hidden, false),
            _ => unreachable!(),
        }
        if hidden.any && self.row != raw {
            std::mem::swap(&mut self.row, &mut self.above);
        } else {
            self.above.clear();
        }
    }
}

pub(crate) fn paeth(a: u8, b: u8, c: u8) -> u8 {
    let da = (b as i16 - c as i16).abs();
    let db = (a as i16 - c as i16).abs();
    let dc = (a as i16 + b as i16 - 2 * c as i16).abs();
    if da <= db && da <= dc {
        a
    } else if db <= dc {
        b
    } else {
        c
    }
}

fn fixed_rows(
    layout: RowLayout,
    data: &[&[u8]],
    stride: usize,
    bpp: usize,
    filter: u8,
    above: Option<&[u8]>,
) -> Vec<u8> {
    let mut out = Vec::with_capacity(data.len() * (stride + 1));
    layout.visit_rows(data, above.unwrap_or_default(), |_, row, prev| {
        append_fixed_row(&mut out, row, prev, bpp, filter);
    });
    out
}

fn append_fixed_row(out: &mut Vec<u8>, row: &[u8], prev: &[u8], bpp: usize, filter: u8) {
    out.push(filter);
    match filter {
        0 => out.extend_from_slice(row),
        1 => {
            let first = bpp.min(row.len());
            out.extend_from_slice(&row[..first]);
            out.extend(
                row[first..]
                    .iter()
                    .zip(row)
                    .map(|(v, a)| v.wrapping_sub(*a)),
            );
        }
        2 if prev.is_empty() => out.extend_from_slice(row),
        2 => out.extend(row.iter().zip(prev).map(|(v, b)| v.wrapping_sub(*b))),
        _ => unreachable!(),
    }
}

fn compress_ultrafast(
    image: &FilterImage<'_>,
    stride: usize,
    mut filter_row: impl FnMut(usize, &mut [u8], &[u8], &[u8]),
    mut compressor: deflate::filtered::Compressor<impl std::io::Write>,
) -> std::io::Result<()> {
    use lastpng_deflate::internals::ULTRAFAST_BLOCK_BYTES as BLOCK;

    let row_len = stride + 1;
    // Whole blocks can be borrowed directly by the compressor. Keep only
    // the partial block when a row crosses a boundary.
    let capacity = (BLOCK - 1 + row_len).min(row_len * image.rows.len());
    let mut filtered = vec![0; capacity];
    let mut used = 0;
    image
        .layout
        .try_visit_rows(image.rows, &[], |y, row, prev| {
            filter_row(y, &mut filtered[used..used + row_len], row, prev);
            used += row_len;
            let ready = used / BLOCK * BLOCK;
            if ready != 0 {
                compressor.write(&filtered[..ready])?;
                filtered.copy_within(ready..used, 0);
                used -= ready;
            }
            Ok(())
        })?;
    compressor.write(&filtered[..used])?;
    compressor.finish()?;
    Ok(())
}

// Filter a complete row or just the span sampled by the row model.
pub(crate) fn filter_span(
    raw: &[u8],
    above: &[u8],
    bpp: usize,
    filter: u8,
    start: usize,
    dst: &mut [u8],
    filter_paeth: &impl Fn(&[u8], &[u8], &[u8], &[u8], &mut [u8]),
) {
    let end = start + dst.len();
    let first = bpp.clamp(start, end);
    let prefix = first - start;
    let bytes = &raw[start..end];
    let up = &above[start..end];
    match filter {
        0 => dst.copy_from_slice(bytes),
        1 => {
            dst[..prefix].copy_from_slice(&bytes[..prefix]);
            for (i, v) in dst[prefix..].iter_mut().enumerate() {
                *v = raw[first + i].wrapping_sub(raw[first + i - bpp]);
            }
        }
        2 => {
            for ((v, &x), &b) in dst.iter_mut().zip(bytes).zip(up) {
                *v = x.wrapping_sub(b);
            }
        }
        3 => {
            for i in 0..prefix {
                dst[i] = bytes[i].wrapping_sub(up[i] / 2);
            }
            for (i, v) in dst[prefix..].iter_mut().enumerate() {
                let x = first + i;
                let pred = ((raw[x - bpp] as u16 + above[x] as u16) / 2) as u8;
                *v = raw[x].wrapping_sub(pred);
            }
        }
        4 => {
            for i in 0..prefix {
                dst[i] = bytes[i].wrapping_sub(up[i]);
            }
            if first < end {
                filter_paeth(
                    &raw[first..end],
                    &above[first..end],
                    &raw[first - bpp..end - bpp],
                    &above[first - bpp..end - bpp],
                    &mut dst[prefix..],
                );
            }
        }
        _ => unreachable!(),
    }
}

enum RowFilter {
    Fixed(u8),
    Adaptive,
    Bigrams(Bigrams),
}

struct Bigrams {
    seen: Vec<u16>,
    generation: u16,
    candidate: Vec<u8>,
}

fn entropy_rows(
    layout: RowLayout,
    rows: &[&[u8]],
    stride: usize,
    bpp: usize,
    above: &[u8],
    terms: &[f64],
) -> Vec<u8> {
    let mut output = Vec::with_capacity(rows.len() * (stride + 1));
    let mut candidate = vec![0; stride + 1];
    let mut best = vec![0; stride + 1];
    row_ops::with_paeth!(|paeth| {
        layout.visit_rows(rows, above, |_, row, prev| {
            let mut maximum = f64::NEG_INFINITY;
            for filter in 0..5u8 {
                candidate[0] = filter;
                filter_span(row, prev, bpp, filter, 0, &mut candidate[1..], &paeth);
                let mut counts = [0usize; 256];
                for &byte in &candidate {
                    counts[byte as usize] += 1;
                }
                let score: f64 = counts.iter().map(|&n| terms[n]).sum();
                if score > maximum {
                    maximum = score;
                    std::mem::swap(&mut best, &mut candidate);
                }
            }
            output.extend_from_slice(&best);
        });
    });
    output
}

fn palette_score(image: &FilterImage<'_>) -> Result<f64, Box<dyn Error>> {
    let stride = row_bytes(
        image.width,
        image.height,
        image.color,
        image.depth,
        PixelLayout::Packed,
    )?;
    let bpp = (image.color.samples() * image.depth as usize).div_ceil(8);
    let height = image.height as usize;
    let count = (32768 / (stride + 1)).clamp(1, height);
    let bands = (height / count).clamp(1, 4);
    let zero = vec![0; stride];
    let terms: Vec<_> = (0..=stride + 1)
        .map(|n| {
            if n == 0 {
                0.0
            } else {
                n as f64 * (n as f64).log2()
            }
        })
        .collect();
    let mut scores = [0usize; 2];
    let mut probe = lastpng_deflate::internals::BandProbe::new();
    for band in 0..bands {
        let y = if bands == 1 {
            (height - count) / 2
        } else {
            band * (height - count) / (bands - 1)
        };
        let mut scratch = Vec::new();
        let above = image.preceding_row(y, &zero, &mut scratch);
        let rows = &image.rows[y..y + count];
        scores[0] += probe.band_bytes(
            &fixed_rows(image.layout, rows, stride, bpp, 0, Some(above)),
            &[stride + 1, bpp],
        );
        scores[1] += probe.band_bytes(
            &entropy_rows(image.layout, rows, stride, bpp, above, &terms),
            &[stride + 1, bpp],
        );
    }
    Ok(
        *scores.iter().min().unwrap() as f64 * height as f64 / (bands * count) as f64
            + image.palette.map_or(0, |p| 12 + p.len()) as f64
            + image.transparency.map_or(0, |a| 12 + a.len()) as f64,
    )
}

impl Bigrams {
    fn new(stride: usize) -> Self {
        Self {
            seen: vec![0; 65536],
            generation: 0,
            candidate: vec![0; stride + 1],
        }
    }

    fn filter(
        &mut self,
        best: &mut Vec<u8>,
        row: &[u8],
        prev: &[u8],
        bpp: usize,
        filter_paeth: &impl Fn(&[u8], &[u8], &[u8], &[u8], &mut [u8]),
    ) {
        best.resize(row.len() + 1, 0);
        if row == prev {
            best[0] = 2;
            best[1..].fill(0);
            return;
        }
        // A new generation counts each adjacent byte pair once per filter and row.
        let mut min = usize::MAX;
        for filter in 0..5u8 {
            if self.generation == u16::MAX {
                self.seen.fill(0);
                self.generation = 0;
            }
            self.generation += 1;
            self.candidate[0] = filter;
            let dst = &mut self.candidate[1..];
            filter_span(row, prev, bpp, filter, 0, dst, filter_paeth);
            let mut count = 0;
            for pair in self.candidate.windows(2) {
                let key = usize::from(u16::from_le_bytes([pair[0], pair[1]]));
                if self.seen[key] != self.generation {
                    self.seen[key] = self.generation;
                    count += 1;
                    if count >= min {
                        break;
                    }
                }
            }
            if count < min {
                min = count;
                std::mem::swap(&mut self.candidate, best);
            }
        }
    }
}

fn probe_fixed(image: &FilterImage<'_>, stride: usize, bpp: usize, hints: &[usize]) -> Option<u8> {
    let height = image.height as usize;
    let budget = (stride * height / 24).clamp(2048, 16384);
    let rows = (budget / (stride + 1)).min(height / 4);
    if rows < 2 {
        return None;
    }
    let mut candidates = vec![(0, 0)];
    if image.depth as u8 >= 8 && image.color != ColorType::Indexed {
        candidates.push((
            if prefer_sub(image.layout, image.rows, stride, height, bpp) {
                1
            } else {
                2
            },
            0,
        ));
    }
    let mut probe = lastpng_deflate::internals::BandProbe::new();
    for y in [height / 3, 2 * height / 3] {
        let band = &image.rows[y..y + rows];
        let mut scratch = Vec::new();
        let above = image.layout.pack(image.rows[y - 1], &mut scratch);
        let adaptive = filter_rows::<false>(image.layout, band, stride, bpp, above);
        let base = probe.band_bytes(&adaptive, hints);
        candidates.retain_mut(|(filter, total)| {
            let alt = fixed_rows(image.layout, band, stride, bpp, *filter, Some(above));
            let other = probe.band_bytes(&alt, hints);
            *total += other;
            other + (base * 3 / 100).max(16) < base
        });
        if candidates.is_empty() {
            return None;
        }
    }
    candidates
        .into_iter()
        .min_by_key(|&(_, total)| total)
        .map(|(filter, _)| filter)
}

fn refine_filters(
    image: &FilterImage<'_>,
    stride: usize,
    bpp: usize,
    fixed: Option<u8>,
    level: Level,
    hints: &[usize],
) -> RowFilter {
    let initial = fixed.map_or(RowFilter::Adaptive, RowFilter::Fixed);
    let budget = if matches!(level, Level::High) {
        16_384
    } else {
        65_536
    };
    let row_len = stride + 1;
    let height = image.height as usize;
    let (bands, rows) = if height * row_len <= budget {
        (1, height)
    } else {
        (3, budget / 3 / row_len)
    };
    if rows == 0 || fixed == Some(0) {
        return initial;
    }
    let mut probe = lastpng_deflate::internals::BandProbe::new();
    let mut current = 0;
    let mut none = 0;
    let starts = (0..bands).map(|band| {
        if bands == 1 {
            return 0;
        }
        ((2 * band + 1) as u64 * u64::from(image.height) / 6) as usize - rows / 2
    });
    let zero = vec![0; stride];
    let mut scratch = Vec::new();
    let mut sample = Vec::new();
    for y in starts.clone() {
        let pixels = &image.rows[y..y + rows];
        none += probe.band_bytes(
            &fixed_rows(image.layout, pixels, stride, bpp, 0, None),
            hints,
        );
        let prev = image.preceding_row(y, &zero, &mut scratch);
        sample = match fixed {
            Some(f) => fixed_rows(image.layout, pixels, stride, bpp, f, Some(prev)),
            None => filter_rows::<false>(image.layout, pixels, stride, bpp, prev),
        };
        current += probe.band_bytes(&sample, hints);
    }
    if none + (current / 50).max(16) < current {
        return RowFilter::Fixed(0);
    }
    if fixed.is_some()
        || matches!(level, Level::High)
        || image.depth != BitDepth::Eight
        || !matches!(image.color, ColorType::Rgb | ColorType::Rgba)
    {
        return initial;
    }
    // Try Bigrams on mixed Up/Paeth images with few Average rows.
    let mut counts = [0; 5];
    let mut packed = Vec::new();
    // Exact scoring is independent of the previous filter choice.
    let mut previous = 0;
    for i in 0..32 {
        let y = (u64::from(image.height) * i / 32) as usize;
        let tag = if bands == 1 {
            sample[y * row_len]
        } else {
            let row = image.layout.pack(image.rows[y], &mut packed);
            let prev = image.preceding_row(y, &zero, &mut scratch);
            if row == prev {
                2
            } else {
                scored_filter::<false>(y, row, prev, bpp, &mut previous)
            }
        };
        counts[tag as usize] += 1;
        if counts[3] > 2 {
            return initial;
        }
    }
    if counts[2] < 8 || counts[4] < 8 {
        return initial;
    }
    let mut bigrams = Bigrams::new(stride);
    let mut best = Vec::new();
    let mut cost = 0;
    row_ops::with_paeth!(|filter_paeth| {
        for y in starts {
            let prev = image.preceding_row(y, &zero, &mut scratch);
            sample.clear();
            image
                .layout
                .visit_rows(&image.rows[y..y + rows], prev, |_, row, prev| {
                    bigrams.filter(&mut best, row, prev, bpp, &filter_paeth);
                    sample.extend_from_slice(&best);
                });
            cost += probe.band_bytes(&sample, hints);
        }
    });
    if cost < current {
        RowFilter::Bigrams(bigrams)
    } else {
        initial
    }
}

fn exact_scores(row: &[u8], prev: &[u8], bpp: usize) -> [u64; 5] {
    #[cfg(target_arch = "x86_64")]
    if row.len() >= 32 && matches!(row_ops::backend(), row_ops::Backend::Avx2) {
        assert_eq!(row.len(), prev.len());
        assert!(bpp <= 8);
        // SAFETY: The backend checks AVX2 and the prefix fits in one vector.
        return unsafe { row_ops::exact_scores_avx2(row, prev, bpp) };
    }
    let mut total = [0; 5];
    let first = row.len().min(bpp);
    let zeros = [0; 8];
    for (data, above, left, upper_left) in [
        (
            &row[..first],
            &prev[..first],
            &zeros[..first],
            &zeros[..first],
        ),
        (
            &row[first..],
            &prev[first..],
            &row[..row.len() - first],
            &prev[..row.len() - first],
        ),
    ] {
        // Bounded u32 sums allow vectorization even when a full row needs u64.
        for (((data, above), left), upper_left) in data
            .chunks(32768)
            .zip(above.chunks(32768))
            .zip(left.chunks(32768))
            .zip(upper_left.chunks(32768))
        {
            let mut scores = [0u32; 5];
            for (((&v, &b), &a), &c) in data.iter().zip(above).zip(left).zip(upper_left) {
                let avg = ((a as u16 + b as u16) / 2) as u8;
                for (score, prediction) in scores.iter_mut().zip([0, a, b, paeth(a, b, c), avg]) {
                    *score += (v.wrapping_sub(prediction) as i8).unsigned_abs() as u32;
                }
            }
            for (acc, score) in total.iter_mut().zip(scores) {
                *acc += u64::from(score);
            }
        }
    }
    total
}

fn filter_rows<const SAMPLED: bool>(
    layout: RowLayout,
    data: &[&[u8]],
    stride: usize,
    bpp: usize,
    above: &[u8],
) -> Vec<u8> {
    let mut out = Vec::with_capacity(data.len() * (stride + 1));
    let mut previous = 0;
    row_ops::with_paeth!(|filter_paeth| {
        layout.visit_rows(data, above, |y, row, prev| {
            append_scored_row::<SAMPLED>(&mut out, y, row, prev, bpp, &filter_paeth, &mut previous);
        });
    });
    out
}

fn scored_filter<const SAMPLED: bool>(
    y: usize,
    row: &[u8],
    prev: &[u8],
    bpp: usize,
    previous: &mut usize,
) -> u8 {
    let stride = row.len();
    const WINDOW: usize = 128;
    let scores = if SAMPLED && stride > 2 * WINDOW {
        let mut total = [0; 5];
        // Keep the same two sample positions for eight consecutive rows.
        let span = ((stride - WINDOW) / bpp) as u64;
        for i in 0..2 {
            let window = (8 * i + (y / 8) % 8) as u64;
            let start = (span * window / 15) as usize * bpp;
            let scores = exact_scores(
                &row[start..start + WINDOW],
                &prev[start..start + WINDOW],
                bpp,
            );
            for (sum, score) in total.iter_mut().zip(scores) {
                *sum += score;
            }
        }
        total
    } else {
        exact_scores(row, prev, bpp)
    };
    let mut best = (0..scores.len()).min_by_key(|&k| scores[k]).unwrap();
    // Stable filters help similar rows match. Give the previous choice
    // (initially None) a 10% margin, but always honor a zero score.
    if SAMPLED && scores[best] != 0 && scores[*previous] * 10 <= scores[best] * 11 {
        best = *previous;
    }
    *previous = best;
    [0, 1, 2, 4, 3][best]
}

fn append_scored_row<const SAMPLED: bool>(
    out: &mut Vec<u8>,
    y: usize,
    row: &[u8],
    prev: &[u8],
    bpp: usize,
    filter_paeth: &impl Fn(&[u8], &[u8], &[u8], &[u8], &mut [u8]),
    previous: &mut usize,
) {
    let stride = row.len();
    if row == prev {
        out.push(2);
        out.resize(out.len() + stride, 0);
    } else {
        let filter = scored_filter::<SAMPLED>(y, row, prev, bpp, previous);
        if filter <= 2 {
            append_fixed_row(out, row, prev, bpp, filter);
        } else {
            out.push(filter);
            let start = out.len();
            out.resize(start + stride, 0);
            filter_span(row, prev, bpp, filter, 0, &mut out[start..], filter_paeth);
        }
    }
}

pub(crate) fn row_bytes(
    width: u32,
    height: u32,
    color: ColorType,
    depth: BitDepth,
    layout: PixelLayout,
) -> Result<usize, Box<dyn Error>> {
    if width > i32::MAX as u32 || height > i32::MAX as u32 {
        return Err("PNG dimensions exceed the format limit".into());
    }
    let bits = match (layout, color, depth) {
        (PixelLayout::Packed, _, _) => color.samples() * depth as usize,
        (PixelLayout::Bilevel8, ColorType::Grayscale, BitDepth::One) => 8,
        (PixelLayout::Gray16Le, ColorType::Grayscale, BitDepth::Sixteen) => 16,
        (PixelLayout::Rgbx, ColorType::Rgb, BitDepth::Eight)
        | (PixelLayout::Lxxa, ColorType::GrayscaleAlpha, BitDepth::Eight) => 32,
        _ => {
            return Err("pixel layout is incompatible with the PNG color type or bit depth".into());
        }
    };
    Ok(usize::try_from(
        (u64::from(width) * bits as u64).div_ceil(8),
    )?)
}

pub(crate) fn packed_rows(pixels: &[u8], height: usize) -> Vec<&[u8]> {
    pixels.chunks_exact(pixels.len() / height).collect()
}

fn prepare(
    image: &RowImage<'_>,
    transforms: &color::Transforms,
) -> Result<(OutputInfo, Raster), Box<dyn Error>> {
    match (image.color, image.depth) {
        (ColorType::Indexed, BitDepth::Sixteen)
        | (
            ColorType::Rgb | ColorType::Rgba | ColorType::GrayscaleAlpha,
            BitDepth::One | BitDepth::Two | BitDepth::Four,
        ) => return Err("invalid PNG color type and bit depth".into()),
        _ => (),
    }
    let entries = image.palette.map_or(0, |p| p.len() / 3);
    if let Some(p) = image.palette
        && (entries == 0
            || entries > 256
            || entries * 3 != p.len()
            || matches!(
                image.color,
                ColorType::Grayscale | ColorType::GrayscaleAlpha
            ))
    {
        return Err("invalid PLTE for the pixel format".into());
    }
    if image.color == ColorType::Indexed && (entries == 0 || entries > (1 << image.depth as u8)) {
        return Err("indexed PNG requires a palette that fits its depth".into());
    }
    if let Some(t) = image.transparency {
        let valid = match image.color {
            ColorType::Indexed => !t.is_empty() && t.len() <= entries,
            ColorType::Grayscale => t.len() == 2,
            ColorType::Rgb => t.len() == 6,
            _ => false,
        };
        if !valid {
            return Err("invalid tRNS for the pixel format".into());
        }
    }
    let stride = row_bytes(
        image.width,
        image.height,
        image.color,
        image.depth,
        PixelLayout::Packed,
    )?;
    let height = image.height as usize;
    let input_stride = row_bytes(
        image.width,
        image.height,
        image.color,
        image.depth,
        image.layout,
    )?;
    if stride == 0
        || height == 0
        || stride
            .checked_add(1)
            .and_then(|n| n.checked_mul(height))
            .is_none_or(|len| len > isize::MAX as usize)
        || image.rows.len() != height
        || image.rows.iter().any(|row| row.len() != input_stride)
    {
        return Err("pixel buffer does not match image dimensions".into());
    }
    if image.color == ColorType::Indexed && entries < (1 << image.depth as u8) {
        let bits = image.depth as usize;
        let mask = (1usize << bits) - 1;
        for &row in image.rows {
            let invalid = if bits == 8 {
                row.iter().any(|&index| usize::from(index) >= entries)
            } else {
                let per_byte = 8 / bits;
                (0..image.width as usize).any(|x| {
                    let shift = 8 - bits * (1 + x % per_byte);
                    let index = (usize::from(row[x / per_byte]) >> shift) & mask;
                    index >= entries
                })
            };
            if invalid {
                return Err("pixel index exceeds the palette".into());
            }
        }
    }
    let (mut info, raster) = color::prepare(image, transforms);
    if matches!(info.color, ColorType::Grayscale | ColorType::Rgb)
        && let Some(key) = &mut info.transparency
    {
        let mask = u16::MAX >> (16 - info.depth as u8);
        for sample in key.as_chunks_mut::<2>().0 {
            *sample = (u16::from_be_bytes(*sample) & mask).to_be_bytes();
        }
    }
    Ok((info, raster))
}

fn stream_rows(
    image: &FilterImage<'_>,
    stride: usize,
    bpp: usize,
    level: Level,
    exact: bool,
    mut strategy: RowFilter,
    mut write: impl FnMut(&[u8]) -> std::io::Result<()>,
) -> std::io::Result<()> {
    let fast = matches!(level, Level::Fast);
    let refine = matches!(level, Level::High | Level::Extra);
    let above = if !refine && matches!(strategy, RowFilter::Fixed(_)) {
        Vec::new()
    } else {
        vec![0; stride]
    };

    let mut filtered = Vec::with_capacity(stride + 1);
    let mut previous = 0;
    let distributed = fast
        && matches!(strategy, RowFilter::Adaptive)
        && matches!(image.color, ColorType::Rgb | ColorType::Rgba)
        && stride > 256;
    let mut repair = TransparentRows::default();
    row_ops::with_paeth!(|filter_paeth| {
        image
            .layout
            .try_visit_rows(image.rows, &above, |y, row, prev| {
                if !distributed {
                    filtered.clear();
                }
                match &mut strategy {
                    RowFilter::Fixed(filter) => {
                        append_fixed_row(&mut filtered, row, prev, bpp, *filter)
                    }
                    RowFilter::Adaptive if distributed => {
                        filtered.resize(stride + 1, 0);
                        row_ops::filter_ultrafast(
                            &mut filtered,
                            row,
                            prev,
                            bpp,
                            2,
                            &above,
                            row_ops::UltrafastFilters::Fast,
                        );
                    }
                    RowFilter::Adaptive if fast => append_scored_row::<true>(
                        &mut filtered,
                        y,
                        row,
                        prev,
                        bpp,
                        &filter_paeth,
                        &mut previous,
                    ),
                    RowFilter::Adaptive => append_scored_row::<false>(
                        &mut filtered,
                        y,
                        row,
                        prev,
                        bpp,
                        &filter_paeth,
                        &mut previous,
                    ),
                    RowFilter::Bigrams(bigrams) => {
                        bigrams.filter(&mut filtered, row, prev, bpp, &filter_paeth)
                    }
                }
                if refine && !exact {
                    match (image.color, image.depth) {
                        (ColorType::GrayscaleAlpha, BitDepth::Eight) => {
                            repair.repair::<2, 1>(row, prev, &mut filtered)
                        }
                        (ColorType::GrayscaleAlpha, BitDepth::Sixteen) => {
                            repair.repair::<4, 2>(row, prev, &mut filtered)
                        }
                        (ColorType::Rgba, BitDepth::Eight) => {
                            repair.repair::<4, 1>(row, prev, &mut filtered)
                        }
                        (ColorType::Rgba, BitDepth::Sixteen) => {
                            repair.repair::<8, 2>(row, prev, &mut filtered)
                        }
                        _ => {}
                    }
                }
                write(&filtered)
            })
    })
}

fn compress(
    image: &FilterImage<'_>,
    level: Level,
    exact: bool,
    model: impl FnMut(usize, usize, &row_model::Inputs) -> usize,
    out: &mut impl std::io::Write,
) -> Result<(), Box<dyn Error>> {
    let height = image.height as usize;
    let stride = row_bytes(
        image.width,
        image.height,
        image.color,
        image.depth,
        PixelLayout::Packed,
    )?;
    let bpp = (image.color.samples() * image.depth as usize).div_ceil(8);
    if matches!(level, Level::Ultrafast) {
        let filter = if prefer_sub(image.layout, image.rows, stride, height, bpp) {
            1
        } else {
            2
        };
        let zero = vec![0; stride];
        use row_ops::UltrafastFilters;
        let mut modes = [(0, UltrafastFilters::All); 8];
        let compressor = {
            // Sample evenly spaced rows per band as in fpnge L4 (https://github.com/veluca93/fpnge).
            let raw = height * (stride + 1);
            let bands = if height >= 256 && raw >= 4 << 20 {
                (raw >> 21).min(modes.len())
            } else {
                1
            };
            let mut current = Vec::new();
            let mut previous = Vec::new();
            lastpng_deflate::internals::adaptive(
                out,
                image.depth == BitDepth::Eight,
                (0..bands).map(|i| {
                    let start = height * i / bands;
                    let end = height * (i + 1) / bands;
                    let h = end - start;
                    let rows = h as u64;
                    let count = ((rows * 130 / 256 - rows * 126 / 256) as usize)
                        .max(if h >= 4 { 4 } else { 1 })
                        .min(h);
                    let step = h / count;
                    let mut sample = vec![0; count * (stride + 1)];
                    for (dst, y) in sample
                        .chunks_exact_mut(stride + 1)
                        .zip((start + step / 2..end).step_by(step))
                    {
                        let row = image.layout.pack(image.rows[y], &mut current);
                        let above = image.preceding_row(y, &[], &mut previous);
                        row_ops::filter_ultrafast(
                            dst,
                            row,
                            above,
                            bpp,
                            filter,
                            &zero,
                            UltrafastFilters::All,
                        );
                    }
                    // Reuse the predictors selected for the Huffman sample.
                    let mut filters = sample.chunks_exact(stride + 1).map(|row| row[0]);
                    let mode = if count >= 4 && filters.clone().all(|f| f == 4) {
                        UltrafastFilters::Paeth
                    } else if count >= 8 && filters.all(|f| f != 3) {
                        UltrafastFilters::WithoutAverage
                    } else {
                        UltrafastFilters::All
                    };
                    modes[i] = (end, mode);
                    (end * (stride + 1), sample)
                }),
            )
        };
        let mut band = 0;
        return Ok(compress_ultrafast(
            image,
            stride,
            |y, dst, row, above| {
                if y == modes[band].0 {
                    band += 1;
                }
                row_ops::filter_ultrafast(dst, row, above, bpp, filter, &zero, modes[band].1);
            },
            compressor,
        )?);
    }

    let row_len = stride + 1;
    let fast = matches!(level, Level::Fast);
    if fast && height <= 512 / row_len {
        let filtered = filter_rows::<true>(image.layout, image.rows, stride, bpp, &vec![0; stride]);
        return Ok(out.write_all(&tiny::compress(&filtered, row_len, bpp))?);
    }

    use deflate::filtered::{Compressor, Level as DeflateLevel, Options};
    let deflate_level = match level {
        Level::Ultrafast => unreachable!(),
        Level::Fast => DeflateLevel::Fast,
        Level::Balance => DeflateLevel::Balance,
        Level::High => DeflateLevel::High,
        Level::Extra => DeflateLevel::Extra,
        Level::MaxEffort => DeflateLevel::Insane,
    };
    let options = Options {
        extra_distances: match level {
            Level::Extra | Level::MaxEffort => [row_len, bpp, 0, 0],
            _ => [row_len, 0, 0, 0],
        },
        ..Default::default()
    };
    let mut compressor;
    let choose_fixed = || {
        if row_model::fixed_filter(image) {
            Some(0)
        } else {
            probe_fixed(image, stride, bpp, &options.extra_distances)
        }
    };
    if matches!(level, Level::MaxEffort) && !row_model::fixed_filter(image) {
        compressor = Compressor::new(out, deflate_level, options);
        row_model::filter(image, stride, bpp, exact, model, |row| {
            compressor.write(row)
        })?;
    } else {
        let fixed = if fast { None } else { choose_fixed() };
        let refine = matches!(level, Level::High | Level::Extra);
        let strategy = if refine {
            refine_filters(image, stride, bpp, fixed, level, &options.extra_distances)
        } else {
            fixed.map_or(RowFilter::Adaptive, RowFilter::Fixed)
        };
        compressor = Compressor::new(out, deflate_level, options);
        if matches!(
            level,
            Level::Fast | Level::Balance | Level::High | Level::Extra
        ) && bpp > 1
        {
            let rgb8 = image.depth == BitDepth::Eight
                && matches!(image.color, ColorType::Rgb | ColorType::Rgba);
            compressor.pixel_layout(row_len, bpp, rgb8);
        }
        stream_rows(image, stride, bpp, level, exact, strategy, |row| {
            compressor.write(row)
        })?;
    }
    compressor.finish()?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn png_bytes(encoder: Result<Encoder<'_>, Box<dyn Error>>) -> Result<Vec<u8>, Box<dyn Error>> {
        let mut png = Vec::new();
        encoder?.write_png(&mut png)?;
        Ok(png)
    }

    #[test]
    fn ultrafast_batches_preserve_fixed_filter_stream_at_block_boundaries() {
        let block = lastpng_deflate::internals::ULTRAFAST_BLOCK_BYTES;
        for stride in [127, block - 2, block - 1, block, 2 * block + 3] {
            let height = (3 * block / stride + 2) as u32;
            let pixels: Vec<_> = (0..stride * height as usize)
                .map(|i| if i % 521 < 300 { 0 } else { (i * 7) as u8 })
                .collect();
            let rows = packed_rows(&pixels, height as usize);
            let image = RowImage {
                width: stride as u32,
                height,
                color: ColorType::Grayscale,
                depth: BitDepth::Eight,
                layout: RowLayout::Input(PixelLayout::Packed),
                rows: &rows,
                palette: None,
                transparency: None,
            };
            for filter in [1, 2] {
                let filtered = fixed_rows(image.layout, &rows, stride, 1, filter, None);
                let mut stream = Vec::new();
                compress_ultrafast(
                    &image,
                    stride,
                    |_, dst, row, prev| {
                        let mut encoded = Vec::new();
                        append_fixed_row(&mut encoded, row, prev, 1, filter);
                        dst.copy_from_slice(&encoded);
                    },
                    deflate::filtered::Compressor::new(
                        &mut stream,
                        deflate::filtered::Level::Ultrafast,
                        Default::default(),
                    ),
                )
                .unwrap();
                assert_eq!(
                    stream,
                    deflate::filtered::compress(
                        &filtered,
                        deflate::filtered::Level::Ultrafast,
                        Default::default()
                    )
                );
            }
        }
    }

    #[test]
    fn prepared_format_and_image_chunks_match_the_full_png() {
        let pixels = [[10, 20, 30, 0], [60, 70, 80, 255]].repeat(128);
        let format = PixelFormat::new(ColorType::Rgba, BitDepth::Eight, PixelLayout::Packed);
        let prepare = || Encoder::from_buffer(32, 8, format, pixels.as_flattened(), Level::Fast);
        let encoder = prepare().unwrap();
        let info = encoder.output_info();
        assert_eq!((info.width, info.height), (32, 8));
        assert_eq!(
            (info.color, info.depth),
            (ColorType::Indexed, BitDepth::One)
        );
        assert_eq!(info.palette.as_deref(), Some(&[0, 0, 0, 60, 70, 80][..]));
        assert_eq!(info.transparency.as_deref(), Some(&[0][..]));
        let mut png = Vec::new();
        encoder.write_png(&mut png).unwrap();
        let mut chunks = Vec::new();
        prepare().unwrap().write_image_chunks(&mut chunks).unwrap();
        // Skip the signature, IHDR and trailing IEND.
        assert_eq!(chunks, &png[8 + 25..png.len() - 12]);
        let mut reader = png::Decoder::new(std::io::Cursor::new(&png))
            .read_info()
            .unwrap();
        assert_eq!(reader.info().color_type, png::ColorType::Indexed);
        assert_eq!(reader.info().bit_depth, png::BitDepth::One);
        assert_eq!((reader.info().width, reader.info().height), (32, 8));
        let mut decoded = vec![0; reader.output_buffer_size().unwrap()];
        reader.next_frame(&mut decoded).unwrap();
        assert_eq!(decoded, [0x55; 32]);
        reader.finish().unwrap();
        let mut short = [0; 2];
        assert!(prepare().unwrap().write_png(&mut short[..]).is_err());
        assert!(
            prepare()
                .unwrap()
                .write_image_chunks(&mut short[..])
                .is_err()
        );
    }

    #[test]
    fn transparency_keys_use_only_the_sample_bits() {
        use BitDepth::{Eight, Four, One, Sixteen, Two};
        use ColorType::{Grayscale, Indexed, Rgb};
        let cases: &[(ColorType, BitDepth, &[u8], &[u8])] = &[
            (Grayscale, One, &[0xff, 0xfe], &[0, 0]),
            (Grayscale, Two, &[0xff, 0xfe], &[0, 2]),
            (Grayscale, Four, &[0xff, 0xfe], &[0, 14]),
            (Grayscale, Eight, &[1, 0], &[0, 0]),
            (Rgb, Eight, &[1, 0, 2, 17, 3, 255], &[0, 0, 0, 17, 0, 255]),
            (Grayscale, Sixteen, &[0xab, 0xcd], &[0xab, 0xcd]),
            (Indexed, One, &[0xfe], &[0xfe]),
        ];
        for &(color, depth, key, expected) in cases {
            let mut format = PixelFormat::new(color, depth, PixelLayout::Packed);
            if color == Indexed {
                format.palette = Some(&[0, 0, 0]);
            }
            format.transparency = Some(key);
            let len = (color.samples() * depth as usize).div_ceil(8);
            let enc = Encoder::from_buffer(1, 1, format, &[0; 6][..len], Level::Ultrafast).unwrap();
            assert_eq!(enc.output_info().transparency.as_deref(), Some(expected));
            let mut png = Vec::new();
            enc.write_png(&mut png).unwrap();
            // Inspect the raw chunk because decoders can mask unused bits themselves.
            let offset = png.windows(4).position(|kind| kind == b"tRNS").unwrap() + 4;
            assert_eq!(&png[offset..offset + expected.len()], expected);
        }
    }

    #[test]
    fn exact_sixteen_bit_samples_reduce_without_losing_precision() {
        for color in [
            ColorType::Grayscale,
            ColorType::Rgb,
            ColorType::GrayscaleAlpha,
            ColorType::Rgba,
        ] {
            for width in [3, 33] {
                let expected: Vec<_> = (0..width as usize)
                    .flat_map(|x| (0..color.samples()).map(move |c| (17 + x * 59 + c * 31) as u8))
                    .collect();
                let pixels: Vec<_> = expected.iter().flat_map(|&v| [v, v]).collect();
                let format = PixelFormat::new(color, BitDepth::Sixteen, PixelLayout::Packed);
                for level in [
                    Level::Ultrafast,
                    Level::Fast,
                    Level::Balance,
                    Level::High,
                    Level::Extra,
                    Level::MaxEffort,
                ] {
                    let encoder = Encoder::from_buffer(
                        width,
                        1,
                        format,
                        &pixels,
                        EncoderOptions {
                            preserve_color_space: true,
                            ..EncoderOptions::from(level)
                        },
                    )
                    .unwrap();
                    assert_eq!(encoder.output_info().depth, BitDepth::Eight);
                    let mut png = Vec::new();
                    encoder.write_png(&mut png).unwrap();
                    let mut reader = png::Decoder::new(std::io::Cursor::new(png))
                        .read_info()
                        .unwrap();
                    let mut decoded = vec![0; reader.output_buffer_size().unwrap()];
                    reader.next_frame(&mut decoded).unwrap();
                    assert_eq!(decoded, expected, "{color:?} {level:?}");
                }
                for offset in [1, pixels.len() - 1] {
                    let mut precise = pixels.clone();
                    precise[offset] ^= 1;
                    let encoder =
                        Encoder::from_buffer(width, 1, format, &precise, Level::MaxEffort).unwrap();
                    assert_eq!(encoder.output_info().depth, BitDepth::Sixteen);
                }
            }
        }
    }

    #[test]
    fn sixteen_bit_reduction_preserves_transparency_keys() {
        for color in [ColorType::Grayscale, ColorType::Rgb] {
            let samples = color.samples();
            let pixels: Vec<_> = (0..2 * samples)
                .flat_map(|i| {
                    let v = (17 + 31 * i) as u8;
                    [v, v]
                })
                .collect();
            let key = pixels[..2 * samples].to_vec();
            let expected_key: Vec<_> = key.chunks_exact(2).flat_map(|p| [0, p[0]]).collect();
            let mut format = PixelFormat::new(color, BitDepth::Sixteen, PixelLayout::Packed);
            format.transparency = Some(&key);
            for level in [
                Level::Ultrafast,
                Level::Fast,
                Level::Balance,
                Level::High,
                Level::Extra,
                Level::MaxEffort,
            ] {
                let encoder = Encoder::from_buffer(2, 1, format, &pixels, level).unwrap();
                assert_eq!(encoder.output_info().depth, BitDepth::Eight);
                assert_eq!(
                    encoder.output_info().transparency.as_deref(),
                    Some(expected_key.as_slice())
                );
                let mut png = Vec::new();
                encoder.write_png(&mut png).unwrap();
                let mut decoder = png::Decoder::new(std::io::Cursor::new(png));
                decoder.set_transformations(png::Transformations::EXPAND);
                let mut reader = decoder.read_info().unwrap();
                let mut decoded = vec![0; reader.output_buffer_size().unwrap()];
                reader.next_frame(&mut decoded).unwrap();
                assert_eq!(decoded[samples], 0);
                assert_eq!(decoded[2 * samples + 1], 255);
            }
            let mut inexact_key = key.clone();
            inexact_key[1] ^= 1;
            format.transparency = Some(&inexact_key);
            let encoder = Encoder::from_buffer(2, 1, format, &pixels, Level::MaxEffort).unwrap();
            assert_eq!(encoder.output_info().depth, BitDepth::Sixteen);
        }
    }

    #[test]
    fn gray_alpha_indexing_respects_level_and_color_space() {
        let pixels: Vec<_> = (0..32 * 32)
            .flat_map(|i| {
                let v = ((i * 37 + i / 7 * 19) % 32) as u8;
                [
                    v.wrapping_mul(7),
                    if v == 0 { 0 } else { v.wrapping_mul(5) },
                ]
            })
            .collect();
        let format = PixelFormat::new(
            ColorType::GrayscaleAlpha,
            BitDepth::Eight,
            PixelLayout::Packed,
        );
        let padded: Vec<_> = pixels
            .chunks_exact(2)
            .flat_map(|p| [p[0], 99, 173, p[1]])
            .collect();
        for level in [
            Level::Ultrafast,
            Level::Fast,
            Level::Balance,
            Level::High,
            Level::Extra,
            Level::MaxEffort,
        ] {
            for preserve_color_space in [false, true] {
                let encoder = Encoder::from_buffer(
                    32,
                    32,
                    format,
                    &pixels,
                    EncoderOptions {
                        preserve_color_space,
                        ..EncoderOptions::from(level)
                    },
                )
                .unwrap();
                if preserve_color_space || matches!(level, Level::Ultrafast) {
                    assert_eq!(encoder.output_info().color, ColorType::GrayscaleAlpha);
                } else if !matches!(level, Level::MaxEffort) {
                    assert_eq!(encoder.output_info().color, ColorType::Indexed);
                }
                let mut png = Vec::new();
                encoder.write_png(&mut png).unwrap();
                let mut pillow = Vec::new();
                Encoder::from_buffer(
                    32,
                    32,
                    PixelFormat {
                        layout: PixelLayout::Lxxa,
                        ..format
                    },
                    &padded,
                    EncoderOptions {
                        preserve_color_space,
                        ..EncoderOptions::from(level)
                    },
                )
                .unwrap()
                .write_png(&mut pillow)
                .unwrap();
                assert_eq!(pillow, png);
                let mut decoder = png::Decoder::new(std::io::Cursor::new(png));
                decoder.set_transformations(png::Transformations::EXPAND);
                let mut reader = decoder.read_info().unwrap();
                let mut decoded = vec![0; reader.output_buffer_size().unwrap()];
                let frame = reader.next_frame(&mut decoded).unwrap();
                let channels = frame.color_type.samples();
                for (source, actual) in pixels.chunks_exact(2).zip(decoded.chunks_exact(channels)) {
                    assert_eq!(actual[channels - 1], source[1]);
                    if source[1] != 0 {
                        assert!(actual[..channels - 1].iter().all(|&v| v == source[0]));
                    }
                }
            }
        }
        let too_many: Vec<_> = (0..257)
            .flat_map(|i| [(i % 256) as u8, (i / 256 + 1) as u8])
            .collect();
        let encoder = Encoder::from_buffer(257, 1, format, &too_many, Level::Balance).unwrap();
        assert_eq!(encoder.output_info().color, ColorType::GrayscaleAlpha);
    }

    #[test]
    fn full_gray_ramp_keeps_palette_available_only_when_its_color_family_requires_it() {
        let mut pixels: Vec<u8> = (0..=255).flat_map(|g| [g, g, g]).collect();
        pixels.extend([0, 0, 0]);
        let format = PixelFormat::new(ColorType::Rgb, BitDepth::Eight, PixelLayout::Packed);
        for preserve_color_space in [false, true] {
            let encoder = Encoder::from_buffer(
                257,
                1,
                format,
                &pixels,
                EncoderOptions {
                    preserve_color_space,
                    ..EncoderOptions::from(Level::Balance)
                },
            )
            .unwrap();
            assert_eq!(
                encoder.output_info().color,
                if preserve_color_space {
                    ColorType::Indexed
                } else {
                    ColorType::Grayscale
                }
            );
        }
        pixels[256 * 3 + 1] = 1;
        let encoder = Encoder::from_buffer(257, 1, format, &pixels, Level::Balance).unwrap();
        assert_eq!(encoder.output_info().color, ColorType::Rgb);
        let mut output = Vec::new();
        encoder.write_png(&mut output).unwrap();
        let mut reader = png::Decoder::new(std::io::Cursor::new(output))
            .read_info()
            .unwrap();
        let mut decoded = vec![0; reader.output_buffer_size().unwrap()];
        reader.next_frame(&mut decoded).unwrap();
        assert_eq!(decoded, pixels);
    }

    #[test]
    fn combined_color_reductions_keep_alpha_palette_available_on_fast() {
        let expected: Vec<u8> = (0..17 * 17)
            .flat_map(|i| {
                let g = ((i % 13) * 19) as u8;
                [g, g, g, if i % 13 == 0 { 0 } else { 128 }]
            })
            .collect();
        for depth in [BitDepth::Eight, BitDepth::Sixteen] {
            let pixels = if depth == BitDepth::Sixteen {
                expected.iter().flat_map(|&v| [v, v]).collect()
            } else {
                expected.clone()
            };
            for level in [
                Level::Ultrafast,
                Level::Fast,
                Level::Balance,
                Level::High,
                Level::Extra,
                Level::MaxEffort,
            ] {
                let encoder = Encoder::from_buffer(
                    17,
                    17,
                    PixelFormat::new(ColorType::Rgba, depth, PixelLayout::Packed),
                    &pixels,
                    level,
                )
                .unwrap();
                if matches!(level, Level::Ultrafast) {
                    assert_eq!(encoder.output_info().color, ColorType::GrayscaleAlpha);
                } else {
                    assert_eq!(encoder.output_info().color, ColorType::Indexed);
                    assert_eq!(encoder.output_info().depth, BitDepth::Four);
                }
                let mut output = Vec::new();
                encoder.write_png(&mut output).unwrap();
                let mut decoder = png::Decoder::new(std::io::Cursor::new(output));
                decoder.set_transformations(png::Transformations::EXPAND);
                let mut reader = decoder.read_info().unwrap();
                let mut actual = vec![0; reader.output_buffer_size().unwrap()];
                let frame = reader.next_frame(&mut actual).unwrap();
                for (source, decoded) in expected
                    .chunks_exact(4)
                    .zip(actual.chunks_exact(frame.color_type.samples()))
                {
                    assert_eq!(*decoded.last().unwrap(), source[3]);
                    if source[3] != 0 {
                        assert!(decoded[..decoded.len() - 1].iter().all(|&v| v == source[0]));
                    }
                }
            }
        }
    }

    #[test]
    fn opaque_gray_pixels_pack_after_channel_and_depth_reduction() {
        for color in [ColorType::Rgb, ColorType::Rgba, ColorType::GrayscaleAlpha] {
            let expected: Vec<u8> = (0..27).map(|i| if i % 3 == 0 { 255 } else { 0 }).collect();
            for depth in [BitDepth::Eight, BitDepth::Sixteen] {
                let pixels: Vec<u8> = expected
                    .iter()
                    .flat_map(|&v| {
                        let samples: Vec<u8> = match color {
                            ColorType::Rgb => vec![v, v, v],
                            ColorType::Rgba => vec![v, v, v, 255],
                            _ => vec![v, 255],
                        };
                        samples.into_iter().flat_map(|s| {
                            if depth == BitDepth::Sixteen {
                                vec![s, s]
                            } else {
                                vec![s]
                            }
                        })
                    })
                    .collect();
                for level in [
                    Level::Ultrafast,
                    Level::Fast,
                    Level::Balance,
                    Level::High,
                    Level::Extra,
                    Level::MaxEffort,
                ] {
                    let encoder = Encoder::from_buffer(
                        9,
                        3,
                        PixelFormat::new(color, depth, PixelLayout::Packed),
                        &pixels,
                        level,
                    )
                    .unwrap();
                    assert_eq!(encoder.output_info().color, ColorType::Grayscale);
                    assert_eq!(encoder.output_info().depth, BitDepth::One);
                    let mut output = Vec::new();
                    encoder.write_png(&mut output).unwrap();
                    let mut decoder = png::Decoder::new(std::io::Cursor::new(output));
                    decoder.set_transformations(png::Transformations::EXPAND);
                    let mut reader = decoder.read_info().unwrap();
                    let mut actual = vec![0; reader.output_buffer_size().unwrap()];
                    reader.next_frame(&mut actual).unwrap();
                    assert_eq!(actual, expected);
                }
            }
        }
    }

    #[test]
    fn opaque_gray_rgba_matches_grayscale_preparation_at_every_level() {
        for count in [1, 2, 3, 16, 17] {
            let gray: Vec<u8> = (0..17 * 17)
                .map(|i| (127 + (i % count) * 17) as u8)
                .collect();
            let rgba: Vec<u8> = gray.iter().flat_map(|&g| [g, g, g, 255]).collect();
            for level in [
                Level::Ultrafast,
                Level::Fast,
                Level::Balance,
                Level::High,
                Level::Extra,
                Level::MaxEffort,
            ] {
                let expected = png_bytes(Encoder::from_buffer(
                    17,
                    17,
                    PixelFormat::new(ColorType::Grayscale, BitDepth::Eight, PixelLayout::Packed),
                    &gray,
                    level,
                ))
                .unwrap();
                let actual = png_bytes(Encoder::from_buffer(
                    17,
                    17,
                    PixelFormat::new(ColorType::Rgba, BitDepth::Eight, PixelLayout::Packed),
                    &rgba,
                    level,
                ))
                .unwrap();
                assert_eq!(actual, expected, "{count} shades at {level:?}");
            }
        }
    }

    #[test]
    fn rgba_gray_probe_restores_palette_after_late_color_or_alpha() {
        let format = PixelFormat::new(ColorType::Rgba, BitDepth::Eight, PixelLayout::Packed);
        for last in [[73, 19, 201, 255], [80, 80, 80, 128], [80, 80, 80, 0]] {
            let mut pixels: Vec<u8> = (0..17 * 17)
                .flat_map(|i| {
                    let g = [5, 10, 0][i % 3];
                    [g, g, g, 255]
                })
                .collect();
            pixels[17 * 17 * 4 - 4..].copy_from_slice(&last);
            let mut palette = vec![5, 5, 5, 10, 10, 10, 0, 0, 0];
            palette.extend_from_slice(if last[3] == 0 { &[0, 0, 0] } else { &last[..3] });
            for level in [
                Level::Fast,
                Level::Balance,
                Level::High,
                Level::Extra,
                Level::MaxEffort,
            ] {
                let encoder = Encoder::from_buffer(17, 17, format, &pixels, level).unwrap();
                assert_eq!(encoder.output_info().color, ColorType::Indexed);
                assert_eq!(encoder.output_info().depth, BitDepth::Two);
                assert_eq!(
                    encoder.output_info().palette.as_deref(),
                    Some(palette.as_slice())
                );
                let mut output = Vec::new();
                encoder.write_png(&mut output).unwrap();
                let mut decoder = png::Decoder::new(std::io::Cursor::new(output));
                decoder.set_transformations(png::Transformations::EXPAND);
                let mut reader = decoder.read_info().unwrap();
                let mut decoded = vec![0; reader.output_buffer_size().unwrap()];
                let frame = reader.next_frame(&mut decoded).unwrap();
                for (expected, actual) in pixels
                    .chunks_exact(4)
                    .zip(decoded.chunks_exact(frame.color_type.samples()))
                {
                    assert_eq!(if actual.len() == 4 { actual[3] } else { 255 }, expected[3]);
                    if expected[3] != 0 {
                        assert_eq!(&actual[..3], &expected[..3]);
                    }
                }
            }
        }
    }

    #[test]
    fn rgba_gray_probe_handles_palette_overflow_in_the_last_pixel() {
        let format = PixelFormat::new(ColorType::Rgba, BitDepth::Eight, PixelLayout::Packed);
        for (last, color) in [
            ([73, 19, 201, 255], ColorType::Rgb),
            ([17, 17, 17, 128], ColorType::GrayscaleAlpha),
        ] {
            let mut pixels: Vec<u8> = (0..=255).flat_map(|g| [g, g, g, 255]).collect();
            pixels.extend(last);
            for level in [
                Level::Fast,
                Level::Balance,
                Level::High,
                Level::Extra,
                Level::MaxEffort,
            ] {
                let encoder = Encoder::from_buffer(257, 1, format, &pixels, level).unwrap();
                assert_eq!(encoder.output_info().color, color);
                assert_eq!(encoder.output_info().depth, BitDepth::Eight);
                let mut output = Vec::new();
                encoder.write_png(&mut output).unwrap();
                let mut reader = png::Decoder::new(std::io::Cursor::new(output))
                    .read_info()
                    .unwrap();
                let mut decoded = vec![0; reader.output_buffer_size().unwrap()];
                reader.next_frame(&mut decoded).unwrap();
                let expected: Vec<u8> = pixels
                    .chunks_exact(4)
                    .flat_map(|p| {
                        if color == ColorType::Rgb {
                            p[..3].to_vec()
                        } else {
                            vec![p[0], p[3]]
                        }
                    })
                    .collect();
                assert_eq!(decoded, expected);
            }
        }
    }

    #[test]
    fn rgba_gray_reduction_preserves_partial_alpha_and_color_space() {
        let pixels = [
            9, 70, 200, 0, 17, 17, 17, 1, 80, 80, 80, 128, 255, 255, 255, 255, 31, 31, 31, 254,
            220, 3, 90, 0,
        ];
        let format = PixelFormat::new(ColorType::Rgba, BitDepth::Eight, PixelLayout::Packed);
        for level in [
            Level::Ultrafast,
            Level::Fast,
            Level::Balance,
            Level::High,
            Level::Extra,
            Level::MaxEffort,
        ] {
            for preserve_color_space in [false, true] {
                let encoder = Encoder::from_buffer(
                    3,
                    2,
                    format,
                    &pixels,
                    EncoderOptions {
                        preserve_color_space,
                        ..EncoderOptions::from(level)
                    },
                )
                .unwrap();
                assert_eq!(
                    encoder.output_info().color,
                    if preserve_color_space {
                        ColorType::Rgba
                    } else {
                        ColorType::GrayscaleAlpha
                    }
                );
                let mut png = Vec::new();
                encoder.write_png(&mut png).unwrap();
                let mut reader = png::Decoder::new(std::io::Cursor::new(png))
                    .read_info()
                    .unwrap();
                let mut decoded = vec![0; reader.output_buffer_size().unwrap()];
                reader.next_frame(&mut decoded).unwrap();
                let channels = if preserve_color_space { 4 } else { 2 };
                for (source, actual) in pixels.chunks_exact(4).zip(decoded.chunks_exact(channels)) {
                    assert_eq!(actual[channels - 1], source[3]);
                    if source[3] != 0 {
                        assert_eq!(&actual[..channels - 1], &source[..channels - 1]);
                    }
                }
            }
        }
        let mut colored = pixels;
        colored[5] = 18;
        let encoder = Encoder::from_buffer(3, 2, format, &colored, Level::MaxEffort).unwrap();
        assert_eq!(encoder.output_info().color, ColorType::Rgba);
        for depth in [BitDepth::Eight, BitDepth::Sixteen] {
            for at in 0..33 {
                let mut pixels = [80, 80, 80, 128].repeat(33);
                pixels[at * 4 + 1] = 81;
                let pixels = if depth == BitDepth::Sixteen {
                    pixels.into_iter().flat_map(|v| [v, v]).collect()
                } else {
                    pixels
                };
                for level in [
                    Level::Ultrafast,
                    Level::Fast,
                    Level::Balance,
                    Level::High,
                    Level::Extra,
                    Level::MaxEffort,
                ] {
                    let encoder = Encoder::from_buffer(
                        33,
                        1,
                        PixelFormat { depth, ..format },
                        &pixels,
                        level,
                    )
                    .unwrap();
                    assert_eq!(encoder.output_info().color, ColorType::Rgba);
                }
            }
        }
    }

    #[test]
    fn preserve_color_space_keeps_icc_family_at_every_level() {
        let gray = [63, 127].repeat(128);
        let rgba: Vec<_> = gray.iter().flat_map(|&v| [v, v, v, 255]).collect();
        let bw = [0, 255].repeat(128);
        for level in [
            Level::Ultrafast,
            Level::Fast,
            Level::Balance,
            Level::High,
            Level::Extra,
            Level::MaxEffort,
        ] {
            let options = EncoderOptions {
                preserve_color_space: true,
                ..EncoderOptions::from(level)
            };
            let format = PixelFormat::new(ColorType::Rgba, BitDepth::Eight, PixelLayout::Packed);
            let rgb = Encoder::from_buffer(256, 1, format, &rgba, options).unwrap();
            let expected = if matches!(level, Level::Ultrafast) {
                ColorType::Rgb
            } else {
                ColorType::Indexed
            };
            assert_eq!(rgb.output_info().color, expected);

            let format =
                PixelFormat::new(ColorType::Grayscale, BitDepth::Eight, PixelLayout::Packed);
            for (pixels, depth) in [(&gray, BitDepth::Eight), (&bw, BitDepth::One)] {
                let rows = [pixels.as_slice()];
                let enc = Encoder::from_rows(256, 1, format, &rows, options).unwrap();
                assert_eq!(
                    (enc.output_info().color, enc.output_info().depth),
                    (ColorType::Grayscale, depth)
                );
            }
        }
    }

    #[test]
    fn indexed_rows_require_palette_entries_for_pixels_but_allow_padding_bits() {
        for (depth, width, valid, invalid) in [
            (BitDepth::One, 9, 0x7f, 0xff),
            (BitDepth::Two, 5, 0x3f, 0x7f),
            (BitDepth::Four, 3, 0x0f, 0x1f),
            (BitDepth::Eight, 2, 0x00, 0x01),
        ] {
            let mut format = PixelFormat::new(ColorType::Indexed, depth, PixelLayout::Packed);
            format.palette = Some(&[20, 40, 60]);
            let pixels = [0, valid, 0, valid];
            assert!(Encoder::from_buffer(width, 2, format, &pixels, Level::Ultrafast).is_ok());
            let rows: &[&[u8]] = &[&[0, valid], &[0, invalid]];
            assert!(Encoder::from_rows(width, 2, format, rows, Level::Ultrafast).is_err());
        }
    }

    #[test]
    fn separately_stored_rows_match_contiguous_input_at_every_level() {
        let storage: Vec<Vec<u8>> = (0..19)
            .map(|y| (0..41 * 3).map(|x| (x * 17 + y * 31) as u8).collect())
            .collect();
        let rows: Vec<_> = storage.iter().rev().map(Vec::as_slice).collect();
        let pixels = rows.concat();
        let format = PixelFormat::new(ColorType::Rgb, BitDepth::Eight, PixelLayout::Packed);
        for level in [
            Level::Ultrafast,
            Level::Fast,
            Level::Balance,
            Level::High,
            Level::Extra,
            Level::MaxEffort,
        ] {
            assert_eq!(
                png_bytes(Encoder::from_rows(41, 19, format, &rows, level)).unwrap(),
                png_bytes(Encoder::from_buffer(41, 19, format, &pixels, level)).unwrap()
            );
        }
    }

    #[test]
    fn converted_rgba_rows_match_packed_input_at_every_level() {
        let (width, height) = (37, 263);
        for color in [
            ColorType::Rgb,
            ColorType::Grayscale,
            ColorType::GrayscaleAlpha,
        ] {
            let mut rgba = Vec::new();
            let mut packed = Vec::new();
            for y in 0..height {
                for x in 0..width {
                    let v = ((x * 17 + y * 11) % 193) as u8;
                    let a = (x + y) as u8;
                    let pixel = match color {
                        ColorType::Rgb => [v, x as u8, y as u8, 255],
                        ColorType::Grayscale => [v, v, v, 255],
                        ColorType::GrayscaleAlpha => [v, v, v, a],
                        _ => unreachable!(),
                    };
                    rgba.extend(pixel);
                    if color == ColorType::GrayscaleAlpha {
                        packed.extend([if a == 0 { 0 } else { v }, a]);
                    } else {
                        packed.extend_from_slice(&pixel[..color.samples()]);
                    }
                }
            }
            let rows = packed_rows(&rgba, height as usize);
            let format = |color| PixelFormat::new(color, BitDepth::Eight, PixelLayout::Packed);
            for level in [
                Level::Ultrafast,
                Level::Fast,
                Level::Balance,
                Level::High,
                Level::Extra,
                Level::MaxEffort,
            ] {
                let actual =
                    Encoder::from_rows(width, height, format(ColorType::Rgba), &rows, level);
                let expected = Encoder::from_buffer(width, height, format(color), &packed, level);
                assert_eq!(
                    png_bytes(actual).unwrap(),
                    png_bytes(expected).unwrap(),
                    "{color:?} {level:?}"
                );
            }
        }
    }

    #[test]
    fn pillow_buffers_and_rows_match_packed_samples_at_every_level() {
        let width = 173;
        let height = 21;
        for (layout, color, gray, indexed) in [
            (PixelLayout::Rgbx, ColorType::Rgb, false, false),
            (PixelLayout::Rgbx, ColorType::Rgb, true, false),
            (PixelLayout::Rgbx, ColorType::Rgb, false, true),
            (PixelLayout::Lxxa, ColorType::GrayscaleAlpha, false, false),
        ] {
            let mut physical = Vec::new();
            let mut packed = Vec::new();
            for y in 0..height {
                for x in 0..width {
                    let v = if indexed {
                        (x % 7) as u8
                    } else {
                        (7 * x + y / 2) as u8
                    };
                    let padding = (31 * x + 17 * y) as u8;
                    if layout == PixelLayout::Rgbx {
                        let g = if gray { v } else { v.wrapping_mul(3) };
                        let b = if gray || indexed {
                            v
                        } else {
                            (x * (y / 2)) as u8
                        };
                        physical.extend_from_slice(&[v, g, b, padding]);
                        packed.extend_from_slice(&[v, g, b]);
                    } else {
                        let alpha = (x + y / 2) as u8;
                        physical.extend_from_slice(&[v, padding, !padding, alpha]);
                        packed.extend_from_slice(&[v, alpha]);
                    }
                }
            }
            let format = PixelFormat::new(color, BitDepth::Eight, layout);
            let packed_format = PixelFormat {
                layout: PixelLayout::Packed,
                ..format
            };
            let rows = packed_rows(&physical, height as usize);
            let reference = packed_rows(&packed, height as usize);
            for level in [
                Level::Ultrafast,
                Level::Fast,
                Level::Balance,
                Level::High,
                Level::Extra,
                Level::MaxEffort,
            ] {
                let expected = png_bytes(Encoder::from_rows(
                    width,
                    height,
                    packed_format,
                    &reference,
                    level,
                ))
                .unwrap();
                assert_eq!(
                    png_bytes(Encoder::from_rows(width, height, format, &rows, level)).unwrap(),
                    expected
                );
                assert_eq!(
                    png_bytes(Encoder::from_buffer(
                        width, height, format, &physical, level
                    ))
                    .unwrap(),
                    expected
                );
            }
        }
    }

    #[test]
    fn gray8_palette_preserves_first_seen_order_and_odd_width_rows() {
        let shades = [
            127, 17, 190, 0, 255, 64, 192, 1, 254, 32, 16, 8, 4, 2, 63, 203,
        ];
        for count in [1, 2, 3, 4, 5, 16] {
            let pixels: Vec<u8> = (0..17 * 17).map(|i| shades[i % count]).collect();
            let palette: Vec<u8> = shades[..count].iter().flat_map(|&v| [v; 3]).collect();
            for level in [Level::Balance, Level::High, Level::Extra, Level::MaxEffort] {
                let encoder = Encoder::from_buffer(
                    17,
                    17,
                    PixelFormat::new(ColorType::Grayscale, BitDepth::Eight, PixelLayout::Packed),
                    &pixels,
                    level,
                )
                .unwrap();
                assert_eq!(encoder.output_info().color, ColorType::Indexed);
                assert_eq!(
                    encoder.output_info().depth,
                    match count {
                        1..=2 => BitDepth::One,
                        3..=4 => BitDepth::Two,
                        _ => BitDepth::Four,
                    }
                );
                assert_eq!(
                    encoder.output_info().palette.as_deref(),
                    Some(palette.as_slice())
                );
                let mut output = Vec::new();
                encoder.write_png(&mut output).unwrap();
                let mut decoder = png::Decoder::new(std::io::Cursor::new(output));
                decoder.set_transformations(png::Transformations::EXPAND);
                let mut reader = decoder.read_info().unwrap();
                let mut decoded = vec![0; reader.output_buffer_size().unwrap()];
                reader.next_frame(&mut decoded).unwrap();
                assert_eq!(
                    decoded,
                    pixels.iter().flat_map(|&v| [v; 3]).collect::<Vec<_>>()
                );
            }
        }
    }

    #[test]
    fn gray8_palette_choice_handles_late_third_and_seventeenth_shades() {
        let format = PixelFormat::new(ColorType::Grayscale, BitDepth::Eight, PixelLayout::Packed);
        for first in [0, 255] {
            let mut pixels = vec![first; 17 * 17];
            pixels[17] = first ^ 255;
            *pixels.last_mut().unwrap() = 127;
            let expected = vec![
                first,
                first,
                first,
                first ^ 255,
                first ^ 255,
                first ^ 255,
                127,
                127,
                127,
            ];
            for level in [Level::Balance, Level::High, Level::Extra, Level::MaxEffort] {
                let encoder = Encoder::from_buffer(17, 17, format, &pixels, level).unwrap();
                assert_eq!(encoder.output_info().depth, BitDepth::Two);
                assert_eq!(
                    encoder.output_info().palette.as_deref(),
                    Some(expected.as_slice())
                );
                let mut output = Vec::new();
                encoder.write_png(&mut output).unwrap();
                let mut decoder = png::Decoder::new(std::io::Cursor::new(output));
                decoder.set_transformations(png::Transformations::EXPAND);
                let mut reader = decoder.read_info().unwrap();
                let mut decoded = vec![0; reader.output_buffer_size().unwrap()];
                reader.next_frame(&mut decoded).unwrap();
                assert_eq!(
                    decoded,
                    pixels.iter().flat_map(|&v| [v; 3]).collect::<Vec<_>>()
                );
            }
        }
        let mut pixels: Vec<u8> = (0..17 * 17).map(|i| (i % 16) as u8).collect();
        *pixels.last_mut().unwrap() = 16;
        for level in [Level::Balance, Level::High, Level::Extra] {
            let encoder = Encoder::from_buffer(17, 17, format, &pixels, level).unwrap();
            assert_eq!(encoder.output_info().color, ColorType::Grayscale);
            assert_eq!(encoder.output_info().depth, BitDepth::Eight);
            let mut output = Vec::new();
            encoder.write_png(&mut output).unwrap();
            let mut reader = png::Decoder::new(std::io::Cursor::new(output))
                .read_info()
                .unwrap();
            let mut decoded = vec![0; pixels.len()];
            reader.next_frame(&mut decoded).unwrap();
            assert_eq!(decoded, pixels);
        }
    }

    #[test]
    fn bilevel_reduction_preserves_bit_order_and_partial_bytes() {
        let mut gray = Vec::new();
        let mut packed = Vec::new();
        for bits in 0..=u8::MAX {
            for shift in (0..8).rev() {
                gray.push(255 * ((bits >> shift) & 1));
            }
            gray.extend_from_slice(&[255, 0, 255]);
            packed.extend_from_slice(&[bits, 0xa0]);
        }
        let encode = |depth, pixels: &[u8]| {
            let format = PixelFormat::new(ColorType::Grayscale, depth, PixelLayout::Packed);
            png_bytes(Encoder::from_buffer(
                11,
                256,
                format,
                pixels,
                Level::Ultrafast,
            ))
            .unwrap()
        };
        assert_eq!(
            encode(BitDepth::Eight, &gray),
            encode(BitDepth::One, &packed)
        );
    }

    #[test]
    fn rgba_reduction_checks_every_alpha_including_the_tail() {
        let format = PixelFormat::new(ColorType::Rgba, BitDepth::Eight, PixelLayout::Packed);
        let color = |pixels: &[u8]| {
            Encoder::from_buffer(33, 1, format, pixels, Level::Ultrafast)
                .unwrap()
                .output_info()
                .color
        };
        let mut pixels = [10, 20, 30, 255].repeat(33);
        assert_eq!(color(&pixels), ColorType::Rgb);
        for i in (3..pixels.len()).step_by(4) {
            pixels[i] = 254;
            assert_eq!(color(&pixels), ColorType::Rgba);
            pixels[i] = 255;
        }
    }

    #[test]
    fn pillow_gray_rows_match_packed_at_every_level() {
        for width in [7usize, 8, 9, 173] {
            for (layout, depth) in [
                (PixelLayout::Bilevel8, BitDepth::One),
                (PixelLayout::Gray16Le, BitDepth::Sixteen),
            ] {
                let height = 23;
                let mut physical = Vec::new();
                let mut packed = Vec::new();
                for y in 0..height {
                    let start = packed.len();
                    if depth == BitDepth::One {
                        packed.resize(start + width.div_ceil(8), 0);
                    }
                    for x in 0..width {
                        let value = ((x + 37 * y) * 173) as u16;
                        if depth == BitDepth::One {
                            let white = value % 3 == 0;
                            physical.push(if white { 1 + (x % 255) as u8 } else { 0 });
                            if white {
                                packed[start + x / 8] |= 0x80 >> (x % 8);
                            }
                        } else {
                            physical.extend_from_slice(&value.to_le_bytes());
                            packed.extend_from_slice(&value.to_be_bytes());
                        }
                    }
                }
                let format = PixelFormat::new(ColorType::Grayscale, depth, layout);
                let reference = PixelFormat {
                    layout: PixelLayout::Packed,
                    ..format
                };
                let rows = packed_rows(&physical, height);
                for level in [
                    Level::Ultrafast,
                    Level::Fast,
                    Level::Balance,
                    Level::High,
                    Level::Extra,
                    Level::MaxEffort,
                ] {
                    let expected = png_bytes(Encoder::from_buffer(
                        width as u32,
                        height as u32,
                        reference,
                        &packed,
                        level,
                    ))
                    .unwrap();
                    assert_eq!(
                        png_bytes(Encoder::from_buffer(
                            width as u32,
                            height as u32,
                            format,
                            &physical,
                            level
                        ))
                        .unwrap(),
                        expected
                    );
                    assert_eq!(
                        png_bytes(Encoder::from_rows(
                            width as u32,
                            height as u32,
                            format,
                            &rows,
                            level
                        ))
                        .unwrap(),
                        expected
                    );
                }
            }
        }
    }

    #[test]
    fn padded_layouts_require_matching_format_and_four_bytes_per_pixel() {
        let rgb = PixelFormat::new(ColorType::Rgb, BitDepth::Eight, PixelLayout::Rgbx);
        for (format, pixels) in [
            (rgb, &[1, 2, 3][..]),
            (rgb, &[1, 2, 3, 4, 5]),
            (
                PixelFormat {
                    depth: BitDepth::Sixteen,
                    ..rgb
                },
                &[1, 2, 3, 4],
            ),
            (
                PixelFormat {
                    color: ColorType::Rgba,
                    ..rgb
                },
                &[1, 2, 3, 4],
            ),
            (
                PixelFormat {
                    layout: PixelLayout::Lxxa,
                    ..rgb
                },
                &[1, 2, 3, 4],
            ),
        ] {
            assert!(Encoder::from_rows(1, 1, format, &[pixels], Level::Ultrafast).is_err());
            assert!(Encoder::from_buffer(1, 1, format, pixels, Level::Ultrafast).is_err());
        }
    }

    #[test]
    fn packed_rows_require_the_exact_row_count_and_each_row_length() {
        let format = PixelFormat::new(ColorType::Grayscale, BitDepth::One, PixelLayout::Packed);
        assert!(
            png_bytes(Encoder::from_rows(
                9,
                2,
                format,
                &[&[0, 128], &[128, 0]],
                Level::Ultrafast
            ))
            .is_ok()
        );
        for rows in [
            &[&[0, 0][..]][..],
            &[&[0], &[0, 0, 0]],
            &[&[0, 0], &[0, 0], &[0, 0]],
        ] {
            assert!(Encoder::from_rows(9, 2, format, rows, Level::Ultrafast).is_err());
        }
    }

    #[test]
    fn max_effort_maps_white_pages_to_zero_unless_gray_is_required() {
        let (width, height) = (257, 256);
        let mut pixels = vec![255; width * height];
        for i in 0..height {
            pixels[i * width + i] = 0;
        }
        let format = PixelFormat::new(ColorType::Grayscale, BitDepth::Eight, PixelLayout::Packed);
        for preserve_color_space in [false, true] {
            let options = EncoderOptions {
                preserve_color_space,
                ..EncoderOptions::from(Level::MaxEffort)
            };
            let encoder =
                Encoder::from_buffer(width as u32, height as u32, format, &pixels, options)
                    .unwrap();
            let info = encoder.output_info();
            assert_eq!(info.depth, BitDepth::One);
            if preserve_color_space {
                assert_eq!(info.color, ColorType::Grayscale);
            } else {
                assert_eq!(info.color, ColorType::Indexed);
                assert_eq!(info.palette.as_deref(), Some(&[255, 255, 255, 0, 0, 0][..]));
            }
            let mut png = Vec::new();
            encoder.write_png(&mut png).unwrap();
            let mut decoder = png::Decoder::new(std::io::Cursor::new(png));
            decoder.set_transformations(png::Transformations::EXPAND);
            let mut reader = decoder.read_info().unwrap();
            let mut decoded = vec![0; reader.output_buffer_size().unwrap()];
            reader.next_frame(&mut decoded).unwrap();
            let channels = if preserve_color_space { 1 } else { 3 };
            assert_eq!(decoded.len(), pixels.len() * channels);
            for (pixel, &gray) in decoded.chunks_exact(channels).zip(&pixels) {
                assert!(pixel.iter().all(|&v| v == gray));
            }
        }
    }

    #[test]
    fn large_png_round_trips_across_idat_chunks_and_reports_short_output() {
        let mut state = 1u32;
        let pixels: Vec<u8> = (0..1024 * 640)
            .map(|_| {
                state = state.wrapping_mul(1664525).wrapping_add(1013904223);
                (state >> 24) as u8
            })
            .collect();
        for level in [Level::Ultrafast, Level::Fast, Level::Balance] {
            let encode = || {
                let format =
                    PixelFormat::new(ColorType::Grayscale, BitDepth::Eight, PixelLayout::Packed);
                Encoder::from_buffer(1024, 640, format, &pixels, level).unwrap()
            };
            let mut png = Vec::new();
            encode().write_png(&mut png).unwrap();
            let mut chunks = &png[33..];
            let mut count = 0;
            while &chunks[4..8] == b"IDAT" {
                let len = u32::from_be_bytes(chunks[..4].try_into().unwrap()) as usize;
                assert!((1..=256 * 1024).contains(&len));
                chunks = &chunks[len + 12..];
                count += 1;
            }
            assert!(count >= 3);
            assert_eq!(&chunks[4..8], b"IEND");
            let mut reader = png::Decoder::new(std::io::Cursor::new(&png))
                .read_info()
                .unwrap();
            let mut decoded = vec![0; pixels.len()];
            reader.next_frame(&mut decoded).unwrap();
            assert_eq!(decoded, pixels);

            let mut short = vec![0; 300 * 1024];
            let error = encode().write_png(short.as_mut_slice()).unwrap_err();
            assert_eq!(
                error.downcast_ref::<std::io::Error>().unwrap().kind(),
                std::io::ErrorKind::WriteZero
            );
            assert_eq!(short, png[..short.len()]);
        }
    }

    fn idat_bytes(png: &[u8]) -> Vec<u8> {
        let mut idat = Vec::new();
        let mut chunks = &png[8..];
        while !chunks.is_empty() {
            let size = u32::from_be_bytes(chunks[..4].try_into().unwrap()) as usize;
            if &chunks[4..8] == b"IDAT" {
                idat.extend_from_slice(&chunks[8..8 + size]);
            }
            chunks = &chunks[12 + size..];
        }
        idat
    }

    #[test]
    fn noisy_probe_bands_select_none_for_the_entire_image() {
        let (width, height) = (1024usize, 96usize);
        let mut pixels = Vec::new();
        let mut state = 123456789u32;
        for y in 0..height {
            // The three probes see noise, but most rows favor prediction.
            let noisy = [height / 6, height / 2, 5 * height / 6]
                .iter()
                .any(|&mid| y.abs_diff(mid) <= 2);
            for x in 0..width {
                state ^= state << 13;
                state ^= state >> 17;
                state ^= state << 5;
                pixels.extend(if noisy {
                    state.to_le_bytes().map(|v| 96 + (v & 63))
                } else {
                    [x as u8, y as u8, (x + y) as u8, 128]
                });
            }
        }
        let format = PixelFormat::new(ColorType::Rgba, BitDepth::Eight, PixelLayout::Packed);
        for level in [Level::High, Level::Extra] {
            let png = png_bytes(Encoder::from_buffer(
                width as u32,
                height as u32,
                format,
                &pixels,
                level,
            ))
            .unwrap();
            let rows = miniz_oxide::inflate::decompress_to_vec_zlib(&idat_bytes(&png)).unwrap();
            assert_eq!(rows.len(), pixels.len() + height);
            for (row, source) in rows
                .chunks_exact(1 + width * 4)
                .zip(pixels.chunks_exact(width * 4))
            {
                assert_eq!(row[0], 0);
                assert_eq!(&row[1..], source);
            }
        }
    }

    #[test]
    fn max_effort_uses_insane_deflate_and_selects_filters_on_mixed_rows() {
        let pixels: Vec<u8> = (0..32)
            .flat_map(|y| {
                (0..96).map(move |x| match y {
                    0..8 => (x * x + 7 * x * y + 31 * y) as u8,
                    8..16 => (x / 9 * 47) as u8,
                    16..24 => ((x % 5) * y) as u8,
                    _ => ((x / 3) * (y / 2)) as u8,
                })
            })
            .collect();
        let format = PixelFormat::new(ColorType::Grayscale, BitDepth::Eight, PixelLayout::Packed);
        let png = png_bytes(Encoder::from_buffer(
            96,
            32,
            format,
            &pixels,
            Level::MaxEffort,
        ))
        .unwrap();
        let idat = idat_bytes(&png);
        let rows = miniz_oxide::inflate::decompress_to_vec_zlib(&idat).unwrap();
        let options = deflate::filtered::Options {
            extra_distances: [97, 1, 0, 0],
            ..Default::default()
        };
        let expected =
            deflate::filtered::compress(&rows, deflate::filtered::Level::Insane, options);
        assert_eq!(idat, expected);
        let mut reader = png::Decoder::new(std::io::Cursor::new(&png))
            .read_info()
            .unwrap();
        let mut decoded = vec![0; reader.output_buffer_size().unwrap()];
        reader.next_frame(&mut decoded).unwrap();
        assert_eq!(decoded, pixels);
        let filters: Vec<_> = rows.chunks_exact(97).map(|row| row[0]).collect();
        assert_eq!(
            filters,
            [
                0, 4, 2, 2, 2, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1,
                1, 1, 1, 1
            ]
        );
    }

    #[test]
    fn max_effort_preserves_alpha_and_visible_colors_on_mixed_rgba_rows() {
        // Exercise continuous transparency across the lookahead cache and history window.
        for height in [32usize, 1400, 2800] {
            let mut pixels = Vec::new();
            for y in 0..height {
                for x in 0..96 {
                    pixels.extend_from_slice(&[
                        x as u8,
                        y as u8,
                        (x * y) as u8,
                        if height == 2800 && (1364..1370).contains(&y) {
                            255
                        } else {
                            [0, 127, 255][(x + y) % 3]
                        },
                    ]);
                }
            }
            let format = PixelFormat::new(ColorType::Rgba, BitDepth::Eight, PixelLayout::Packed);
            let png = png_bytes(Encoder::from_buffer(
                96,
                height as u32,
                format,
                &pixels,
                Level::MaxEffort,
            ))
            .unwrap();
            let mut reader = png::Decoder::new(std::io::Cursor::new(&png))
                .read_info()
                .unwrap();
            let mut decoded = vec![0; reader.output_buffer_size().unwrap()];
            let info = reader.next_frame(&mut decoded).unwrap();
            assert_eq!(info.color_type, png::ColorType::Rgba);
            for (src, dst) in pixels.chunks_exact(4).zip(decoded.chunks_exact(4)) {
                assert_eq!(src[3], dst[3]);
                if src[3] != 0 {
                    assert_eq!(src, dst);
                }
            }
        }
    }

    #[test]
    fn transparent_candidates_match_scalar_reference() {
        row_ops::with_paeth!(|filter_paeth| {
            for width in [1, 2, 3, 4, 5, 15, 16, 17, 65] {
                let bytes = width * 4;
                for pattern in 0..7 {
                    let mut raw: Vec<_> = (0..bytes).map(|i| (i * 71 + 19) as u8).collect();
                    let original: Vec<_> = (0..bytes).map(|i| (i * 23 + 7) as u8).collect();
                    let mut above = original.clone();
                    for x in 0..width {
                        raw[4 * x + 3] = match pattern {
                            0 => 255,
                            1 => 0,
                            2 if x % 2 == 0 => 0,
                            3 if x >= width / 2 => 0,
                            4 if x < width / 2 => 0,
                            5 if x % 4 == 0 => 0,
                            _ => {
                                if x % 2 == 0 {
                                    1
                                } else {
                                    254
                                }
                            }
                        };
                        if (x + pattern) % 3 == 0 {
                            above[4 * x..4 * x + 3].fill(0);
                        }
                    }
                    let mut hidden = HiddenPixels::default();
                    hidden.prepare::<4, 1>(&raw, Some(&original), &above);
                    for f in 0..5 {
                        let mut expected = vec![0; bytes + 1];
                        let mut reconstructed = vec![0; bytes];
                        expected[0] = f;
                        for i in 0..bytes {
                            let left = if i >= 4 { reconstructed[i - 4] } else { 0 };
                            let corner = if i >= 4 { above[i - 4] } else { 0 };
                            let pred = match f {
                                0 => 0,
                                1 => left,
                                2 => above[i],
                                3 => ((left as u16 + above[i] as u16) / 2) as u8,
                                _ => paeth(left, above[i], corner),
                            };
                            reconstructed[i] = if i % 4 != 3 && raw[i | 3] == 0 {
                                pred
                            } else {
                                raw[i]
                            };
                            expected[i + 1] = reconstructed[i].wrapping_sub(pred);
                        }
                        for defer in [false, true] {
                            let mut actual = vec![0; bytes + 1];
                            actual[0] = f;
                            filter_span(&raw, &original, 4, f, 0, &mut actual[1..], &filter_paeth);
                            let mut row = raw.clone();
                            match f {
                                0 => patch_hidden::<0, 4, 1>(
                                    &raw,
                                    &above,
                                    &mut actual,
                                    &mut row,
                                    &hidden,
                                    defer,
                                ),
                                1 => patch_hidden::<1, 4, 1>(
                                    &raw,
                                    &above,
                                    &mut actual,
                                    &mut row,
                                    &hidden,
                                    defer,
                                ),
                                2 => patch_hidden::<2, 4, 1>(
                                    &raw,
                                    &above,
                                    &mut actual,
                                    &mut row,
                                    &hidden,
                                    defer,
                                ),
                                3 => patch_hidden::<3, 4, 1>(
                                    &raw,
                                    &above,
                                    &mut actual,
                                    &mut row,
                                    &hidden,
                                    defer,
                                ),
                                4 => patch_hidden::<4, 4, 1>(
                                    &raw,
                                    &above,
                                    &mut actual,
                                    &mut row,
                                    &hidden,
                                    defer,
                                ),
                                _ => unreachable!(),
                            }
                            if defer {
                                match f {
                                    0 => reconstruct_hidden_tail::<0, 4, 1>(
                                        &mut row,
                                        &above,
                                        hidden.tail,
                                    ),
                                    1 => reconstruct_hidden_tail::<1, 4, 1>(
                                        &mut row,
                                        &above,
                                        hidden.tail,
                                    ),
                                    2 => reconstruct_hidden_tail::<2, 4, 1>(
                                        &mut row,
                                        &above,
                                        hidden.tail,
                                    ),
                                    3 => reconstruct_hidden_tail::<3, 4, 1>(
                                        &mut row,
                                        &above,
                                        hidden.tail,
                                    ),
                                    4 => reconstruct_hidden_tail::<4, 4, 1>(
                                        &mut row,
                                        &above,
                                        hidden.tail,
                                    ),
                                    _ => unreachable!(),
                                }
                            }
                            assert_eq!(
                                actual, expected,
                                "filter {f}, width {width}, pattern {pattern}"
                            );
                            assert_eq!(row, reconstructed);
                        }
                    }
                }
            }
        });
    }

    #[test]
    fn transparent_colors_preserve_visible_samples_at_both_channel_depths() {
        const WIDTH: usize = 13;
        const HEIGHT: usize = 7;
        for color in [ColorType::GrayscaleAlpha, ColorType::Rgba] {
            for depth in [BitDepth::Eight, BitDepth::Sixteen] {
                let alpha_bytes = depth as usize / 8;
                let bpp = color.samples() * alpha_bytes;
                let colors = bpp - alpha_bytes;
                let mut raw = Vec::new();
                for y in 0..HEIGHT {
                    for x in 0..WIDTH {
                        raw.extend((0..colors).map(|c| (37 * x + 51 * y + 101 * c) as u8));
                        let alpha: u16 = if y != 0 && (y == 2 || x == 0 || x >= 10) {
                            0
                        } else {
                            [1, 256, 65535][(x + y) % 3]
                        };
                        if alpha_bytes == 1 {
                            raw.push(if alpha == 0 {
                                0
                            } else if alpha == 65535 {
                                255
                            } else {
                                128
                            });
                        } else {
                            raw.extend_from_slice(&alpha.to_be_bytes());
                        }
                    }
                }
                for level in [Level::High, Level::Extra, Level::MaxEffort] {
                    for start_filter in 0..5 {
                        let encoder = Encoder::from_buffer(
                            WIDTH as u32,
                            HEIGHT as u32,
                            PixelFormat {
                                color,
                                depth,
                                layout: PixelLayout::Packed,
                                palette: None,
                                transparency: None,
                            },
                            &raw,
                            EncoderOptions {
                                preserve_color_space: true,
                                ..EncoderOptions::from(level)
                            },
                        )
                        .unwrap();
                        let mut png = Vec::new();
                        encoder
                            .write_png_with_model(&mut png, |y, _, _| (start_filter + y) % 5)
                            .unwrap();
                        let filtered =
                            miniz_oxide::inflate::decompress_to_vec_zlib(&idat_bytes(&png))
                                .unwrap();
                        for (row, plane) in raw
                            .chunks_exact(WIDTH * bpp)
                            .zip(filtered.chunks_exact(WIDTH * bpp + 1))
                        {
                            for (pixel, residual) in
                                row.chunks_exact(bpp).zip(plane[1..].chunks_exact(bpp))
                            {
                                if pixel[colors..].iter().all(|&a| a == 0) {
                                    assert!(
                                        residual[..colors].iter().all(|&v| v == 0),
                                        "{color:?} {depth:?} {level:?}"
                                    );
                                }
                            }
                        }
                        let mut reader = png::Decoder::new(std::io::Cursor::new(png))
                            .read_info()
                            .unwrap();
                        let mut decoded = vec![0; raw.len()];
                        reader.next_frame(&mut decoded).unwrap();
                        for (original, actual) in
                            raw.chunks_exact(bpp).zip(decoded.chunks_exact(bpp))
                        {
                            assert_eq!(&actual[colors..], &original[colors..]);
                            if original[colors..].iter().any(|&a| a != 0) {
                                assert_eq!(actual, original);
                            }
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn transparent_residuals_preserve_visible_neighbors_across_filters() {
        const WIDTH: usize = 6;
        const STRIDE: usize = WIDTH * 4;
        let mut raw = Vec::new();
        let mut filtered = Vec::new();
        for y in 0..6 {
            let filter = (y + 4) % 5;
            filtered.push(filter as u8);
            for x in 0..WIDTH {
                let n = (37 * x + 51 * y) as u8;
                let alpha = if y > 0 && (x + y) % 3 == 0 {
                    0
                } else if x % 2 == 0 {
                    128
                } else {
                    255
                };
                for byte in [n, n.wrapping_add(101), !n, alpha] {
                    let i = raw.len();
                    let left = if x > 0 { raw[i - 4] } else { 0 };
                    let above = if y > 0 { raw[i - STRIDE] } else { 0 };
                    let corner = if x > 0 && y > 0 {
                        raw[i - STRIDE - 4]
                    } else {
                        0
                    };
                    let pred = match filter {
                        0 => 0,
                        1 => left,
                        2 => above,
                        3 => ((left as u16 + above as u16) / 2) as u8,
                        _ => paeth(left, above, corner),
                    };
                    filtered.push(byte.wrapping_sub(pred));
                    raw.push(byte);
                }
            }
        }
        let mut repair = TransparentRows::default();
        let mut above = &[0; STRIDE][..];
        for (row, out) in raw
            .chunks_exact(STRIDE)
            .zip(filtered.as_chunks_mut::<{ STRIDE + 1 }>().0)
        {
            repair.repair::<4, 1>(row, above, out);
            above = row;
        }
        for (y, row) in raw.chunks_exact(STRIDE).enumerate() {
            for (x, p) in row.chunks_exact(4).enumerate() {
                if p[3] == 0 {
                    let i = y * (STRIDE + 1) + 1 + x * 4;
                    assert_eq!(&filtered[i..i + 3], &[0; 3]);
                }
            }
        }
        let mut png = Vec::new();
        let mut enc = png::Encoder::new(&mut png, WIDTH as u32, 6);
        enc.set_color(png::ColorType::Rgba);
        enc.set_depth(png::BitDepth::Eight);
        let mut writer = enc.write_header().unwrap();
        let compressed = deflate::filtered::compress(
            &filtered,
            deflate::filtered::Level::Balance,
            deflate::filtered::Options {
                extra_distances: [STRIDE + 1, 0, 0, 0],
                ..Default::default()
            },
        );
        writer.write_chunk(png::chunk::IDAT, &compressed).unwrap();
        writer.finish().unwrap();
        let mut reader = png::Decoder::new(std::io::Cursor::new(png))
            .read_info()
            .unwrap();
        let mut decoded = vec![0; raw.len()];
        reader.next_frame(&mut decoded).unwrap();
        for (actual, original) in decoded.chunks_exact(4).zip(raw.chunks_exact(4)) {
            assert_eq!(actual[3], original[3]);
            if original[3] != 0 {
                assert_eq!(actual, original);
            }
        }
    }

    #[test]
    fn exact_filter_costs_match_scalar_at_pixel_and_chunk_boundaries() {
        let mut state = 1u32;
        let mut byte = || {
            state = state.wrapping_mul(1664525).wrapping_add(1013904223);
            (state >> 24) as u8
        };
        for bpp in [1usize, 2, 3, 4, 6, 8] {
            for len in [
                bpp,
                bpp * 3,
                31,
                32,
                33,
                63,
                64,
                127,
                128,
                129,
                bpp + 32768,
                bpp + 32769,
            ] {
                let row: Vec<_> = (0..len).map(|_| byte()).collect();
                let prev: Vec<_> = (0..len).map(|_| byte()).collect();
                let mut expected = [0u64; 5];
                for x in 0..len {
                    let a = x.checked_sub(bpp).map_or(0, |i| row[i]);
                    let b = prev[x];
                    let c = x.checked_sub(bpp).map_or(0, |i| prev[i]);
                    let avg = ((a as u16 + b as u16) / 2) as u8;
                    for (score, p) in expected.iter_mut().zip([0, a, b, paeth(a, b, c), avg]) {
                        *score += (row[x].wrapping_sub(p) as i8).unsigned_abs() as u64;
                    }
                }
                assert_eq!(exact_scores(&row, &prev, bpp), expected);
            }
        }
    }

    #[test]
    fn filter_spans_match_scalar_at_pixel_and_vector_boundaries() {
        row_ops::with_paeth!(|filter_paeth| {
            let row: Vec<_> = (0..160).map(|x| (x * 71 + x / 17) as u8).collect();
            let prev: Vec<_> = (0..160).map(|x| (x * 31 + x / 29) as u8).collect();
            for bpp in [1usize, 2, 3, 4, 6, 8] {
                for filter in 0..5 {
                    let expected: Vec<_> = (0..row.len())
                        .map(|x| {
                            let a = x.checked_sub(bpp).map_or(0, |i| row[i]);
                            let b = prev[x];
                            let c = x.checked_sub(bpp).map_or(0, |i| prev[i]);
                            let prediction = match filter {
                                0 => 0,
                                1 => a,
                                2 => b,
                                3 => ((a as u16 + b as u16) / 2) as u8,
                                _ => paeth(a, b, c),
                            };
                            row[x].wrapping_sub(prediction)
                        })
                        .collect();
                    for start in [0, 1, bpp - 1, bpp, 17] {
                        for len in [0, 1, 15, 16, 17, 31, 32, 33, 63, 64, 65, 127] {
                            let mut dst = vec![0xaa; len];
                            filter_span(&row, &prev, bpp, filter, start, &mut dst, &filter_paeth);
                            assert_eq!(
                                dst,
                                expected[start..start + len],
                                "bpp={bpp}, filter={filter}, start={start}, len={len}"
                            );
                        }
                    }
                }
            }
        });
    }

    #[test]
    fn transparent_keys_round_trip_channel_depths_layouts_and_bitmap_boundaries() {
        for color in [ColorType::GrayscaleAlpha, ColorType::Rgba] {
            for depth in [BitDepth::Eight, BitDepth::Sixteen] {
                for narrow in [false, true] {
                    if narrow && depth == BitDepth::Eight {
                        continue;
                    }
                    for width in [1, 2, 3, 31, 32, 33, 63, 64, 65, 127] {
                        for padded in [false, true] {
                            if padded
                                && (color != ColorType::GrayscaleAlpha || depth != BitDepth::Eight)
                            {
                                continue;
                            }
                            let mut pixels = Vec::new();
                            let mut expected = Vec::new();
                            for i in 0..width * 2 {
                                let hidden = i % 5 == 0 || i == width * 2 - 1;
                                for c in 0..color.samples() {
                                    let v = if c == color.samples() - 1 {
                                        if hidden { 0 } else { 65535 }
                                    } else if depth == BitDepth::Sixteen && !narrow {
                                        ((i * 149 + c * 311) % 65536) as u16
                                    } else {
                                        ((i * 149 + c * 31) as u8 as u16) * 257
                                    };
                                    if depth == BitDepth::Sixteen {
                                        pixels.extend(v.to_be_bytes());
                                    } else {
                                        pixels.push((v >> 8) as u8);
                                        if padded && c == 0 {
                                            pixels.extend([91, 173]);
                                        }
                                    }
                                    if depth == BitDepth::Sixteen && !narrow {
                                        expected.extend(v.to_be_bytes());
                                    } else {
                                        expected.push((v >> 8) as u8);
                                    }
                                }
                            }
                            let layout = if padded {
                                PixelLayout::Lxxa
                            } else {
                                PixelLayout::Packed
                            };
                            let format = PixelFormat::new(color, depth, layout);
                            for level in [
                                Level::Ultrafast,
                                Level::Fast,
                                Level::Balance,
                                Level::High,
                                Level::Extra,
                                Level::MaxEffort,
                            ] {
                                let encoder = Encoder::from_buffer(
                                    width as u32,
                                    2,
                                    format,
                                    &pixels,
                                    EncoderOptions {
                                        preserve_color_space: true,
                                        ..EncoderOptions::from(level)
                                    },
                                )
                                .unwrap();
                                if !matches!(level, Level::Ultrafast) {
                                    assert_eq!(
                                        encoder.output_info().color,
                                        if color == ColorType::Rgba {
                                            ColorType::Rgb
                                        } else {
                                            ColorType::Grayscale
                                        }
                                    );
                                    assert!(encoder.output_info().transparency.is_some());
                                }
                                let bytes = png_bytes(Ok(encoder)).unwrap();
                                let mut decoder = png::Decoder::new(std::io::Cursor::new(bytes));
                                decoder.set_transformations(png::Transformations::EXPAND);
                                let mut reader = decoder.read_info().unwrap();
                                let mut decoded = vec![0; reader.output_buffer_size().unwrap()];
                                let frame = reader.next_frame(&mut decoded).unwrap();
                                let bytes = if frame.bit_depth == png::BitDepth::Sixteen {
                                    2
                                } else {
                                    1
                                };
                                let step = color.samples() * bytes;
                                for (actual, expected) in
                                    decoded.chunks_exact(step).zip(expected.chunks_exact(step))
                                {
                                    let alpha = step - bytes;
                                    assert_eq!(&actual[alpha..], &expected[alpha..]);
                                    if expected[alpha..].iter().any(|&v| v != 0) {
                                        assert_eq!(
                                            actual, expected,
                                            "{color:?} {depth:?} {level:?} width={width}"
                                        );
                                    }
                                }
                                assert_eq!(decoded.len(), expected.len());
                            }
                        }
                    }
                }
            }
        }
    }
}
