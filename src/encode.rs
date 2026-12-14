use super::{
    BitDepth, ColorType, FilterImage, Level, PixelFormat, PixelLayout, Raster, RowImage, RowLayout,
    color, compress, packed_rows, palette, palette_score, prepare, row_bytes, row_model,
};
use std::borrow::Cow;
use std::error::Error;
use std::io::Write;

// Choose permissions from the requested level, never an intermediate raster.
pub(super) fn color_transforms(options: EncoderOptions) -> color::Transforms {
    // Exact depth reduction, opaque-alpha removal and bilevel packing are
    // allowed at every level; only the policies below depend on effort.
    let (index, gray_index, sort_index, sort_new_index, palette_trials) = match options.level {
        Level::Ultrafast => (false, false, false, false, false),
        Level::Fast => (true, false, false, false, false),
        Level::Balance => (true, true, false, false, false),
        Level::High => (true, true, true, false, false),
        Level::Extra => (true, true, true, true, false),
        Level::MaxEffort => (true, true, true, true, true),
    };
    let mut transforms = color::Transforms {
        exact: options.exact,
        grayscale: true,
        index,
        gray_index,
        gray_background: sort_new_index,
        sort_index,
        sort_new_index,
        pack_index: index,
        palette_trials,
        white_zero: palette_trials,
        transparency_key: index,
    };
    if options.preserve_color_space {
        transforms.preserve_color_space();
    }
    transforms
}

fn write_chunk(out: &mut impl Write, kind: &[u8; 4], data: &[u8]) -> std::io::Result<()> {
    let mut crc = crc32fast::Hasher::new();
    crc.update(kind);
    crc.update(data);
    out.write_all(&(data.len() as u32).to_be_bytes())?;
    out.write_all(kind)?;
    out.write_all(data)?;
    out.write_all(&crc.finalize().to_be_bytes())
}

pub(crate) const IDAT_SIZE: usize = 256 * 1024;

struct IdatWriter<'a, W> {
    out: &'a mut W,
    pending: Vec<u8>,
}

impl<W: Write> IdatWriter<'_, W> {
    fn emit(&mut self) -> std::io::Result<()> {
        if !self.pending.is_empty() {
            write_chunk(self.out, b"IDAT", &self.pending)?;
            self.pending.clear();
        }
        Ok(())
    }
}

impl<W: Write> Write for IdatWriter<'_, W> {
    fn write(&mut self, data: &[u8]) -> std::io::Result<usize> {
        if self.pending.is_empty() && data.len() >= IDAT_SIZE {
            write_chunk(self.out, b"IDAT", &data[..IDAT_SIZE])?;
            return Ok(IDAT_SIZE);
        }
        let n = data.len().min(IDAT_SIZE - self.pending.len());
        if self.pending.len() + n > self.pending.capacity() {
            let capacity = (self.pending.capacity() * 2)
                .max(self.pending.len() + n)
                .min(IDAT_SIZE);
            self.pending.reserve_exact(capacity - self.pending.len());
        }
        self.pending.extend_from_slice(&data[..n]);
        if self.pending.len() == IDAT_SIZE {
            self.emit()?;
        }
        Ok(n)
    }

    fn flush(&mut self) -> std::io::Result<()> {
        self.emit()?;
        self.out.flush()
    }
}

struct Input<'a> {
    width: u32,
    height: u32,
    format: PixelFormat<'a>,
    rows: Cow<'a, [&'a [u8]]>,
}

impl Input<'_> {
    fn view(&self) -> RowImage<'_> {
        RowImage {
            width: self.width,
            height: self.height,
            color: self.format.color,
            depth: self.format.depth,
            layout: self.format.layout,
            palette: self.format.palette,
            transparency: self.format.transparency,
            rows: &self.rows,
        }
    }
}

/// Final PNG representation selected during analysis.
pub struct OutputInfo {
    pub width: u32,
    pub height: u32,
    pub color: ColorType,
    pub depth: BitDepth,
    /// Final PLTE payload in palette order.
    pub palette: Option<Vec<u8>>,
    /// Final tRNS payload.
    pub transparency: Option<Vec<u8>>,
}

impl Raster {
    fn rows<'a>(&'a self, source: &'a [&'a [u8]]) -> (RowLayout, Cow<'a, [&'a [u8]]>) {
        match self {
            Self::Rows(layout) => (*layout, Cow::Borrowed(source)),
            Self::Pixels(pixels) => (
                RowLayout::Input(PixelLayout::Packed),
                Cow::Owned(packed_rows(pixels, source.len())),
            ),
        }
    }
}

impl OutputInfo {
    pub(crate) fn view<'a>(&'a self, layout: RowLayout, rows: &'a [&'a [u8]]) -> FilterImage<'a> {
        RowImage {
            width: self.width,
            height: self.height,
            color: self.color,
            depth: self.depth,
            layout,
            rows,
            palette: self.palette.as_deref(),
            transparency: self.transparency.as_deref(),
        }
    }
}

/// A prepared single-image encoder. Each output method consumes the encoder.
pub struct Encoder<'a> {
    source: Input<'a>,
    pub(crate) raster: Raster,
    pub(crate) info: OutputInfo,
    level: Level,
    exact: bool,
}

/// Options applied before the encoder selects its output representation.
#[derive(Clone, Copy)]
pub struct EncoderOptions {
    pub level: Level,
    /// Keep grayscale inputs grayscale and RGB-family inputs RGB or indexed.
    /// Use this when embedding an ICC profile for the input color space.
    pub preserve_color_space: bool,
    /// Preserve color samples even when alpha is zero.
    pub exact: bool,
}

impl From<Level> for EncoderOptions {
    fn from(level: Level) -> Self {
        Self {
            level,
            preserve_color_space: false,
            exact: false,
        }
    }
}

impl<'a> Encoder<'a> {
    /// Prepare a contiguous buffer of top-to-bottom scanlines. Compression starts on write.
    pub fn from_buffer(
        width: u32,
        height: u32,
        format: PixelFormat<'a>,
        pixels: &'a [u8],
        options: impl Into<EncoderOptions>,
    ) -> Result<Self, Box<dyn Error>> {
        let stride = row_bytes(width, height, format.color, format.depth, format.layout)?;
        if stride == 0 || height == 0 || stride.checked_mul(height as usize) != Some(pixels.len()) {
            return Err("pixel buffer does not match image dimensions".into());
        }
        Self::from_owned_rows(
            width,
            height,
            format,
            pixels.chunks_exact(stride).collect(),
            options.into(),
        )
    }

    /// Prepare separately stored scanlines in top-to-bottom order. Compression starts on write.
    pub fn from_rows(
        width: u32,
        height: u32,
        format: PixelFormat<'a>,
        rows: &'a [&'a [u8]],
        options: impl Into<EncoderOptions>,
    ) -> Result<Self, Box<dyn Error>> {
        Self::prepare(
            Input {
                width,
                height,
                format,
                rows: Cow::Borrowed(rows),
            },
            options.into(),
        )
    }

    pub(super) fn from_owned_rows(
        width: u32,
        height: u32,
        format: PixelFormat<'a>,
        rows: Vec<&'a [u8]>,
        options: EncoderOptions,
    ) -> Result<Self, Box<dyn Error>> {
        Self::prepare(
            Input {
                width,
                height,
                format,
                rows: Cow::Owned(rows),
            },
            options,
        )
    }

    fn prepare(source: Input<'a>, options: EncoderOptions) -> Result<Self, Box<dyn Error>> {
        let transforms = color_transforms(options);
        let (mut info, mut raster) = prepare(&source.view(), &transforms)?;
        if transforms.pack_index
            && info.color == ColorType::Indexed
            && info.depth == BitDepth::Eight
            && info.palette.as_ref().is_some_and(|p| p.len() <= 48)
        {
            let depth = match info.palette.as_ref().unwrap().len() / 3 {
                1..=2 => BitDepth::One,
                3..=4 => BitDepth::Two,
                _ => BitDepth::Four,
            };
            let (_, rows) = raster.rows(&source.rows);
            raster = Raster::Pixels(palette::pack_indices(&rows, depth));
            info.depth = depth;
        }
        if transforms.palette_trials
            && info.depth == BitDepth::Eight
            && (info.color == ColorType::Indexed
                || (info.color == ColorType::Grayscale && info.transparency.is_none()))
        {
            let mut accepted_score = None;
            for direct in [false, true] {
                if direct && info.color != ColorType::Indexed {
                    break;
                }
                let (layout, rows) = raster.rows(&source.rows);
                let image = info.view(layout, &rows);
                let mut baseline = accepted_score;
                let mut best_score = baseline.unwrap_or(f64::INFINITY);
                let mut best = None;
                {
                    let mut consider =
                        |candidate: palette::Candidate| -> Result<(), Box<dyn Error>> {
                            if baseline.is_none() {
                                let score = palette_score(&image)?;
                                baseline = Some(score);
                                best_score = score;
                            }
                            let rows = packed_rows(&candidate.pixels, info.height as usize);
                            let view = RowImage {
                                rows: &rows,
                                layout: RowLayout::Input(PixelLayout::Packed),
                                color: candidate.color,
                                palette: (!candidate.colors.is_empty())
                                    .then_some(candidate.colors.as_slice()),
                                transparency: (!candidate.alpha.is_empty())
                                    .then_some(candidate.alpha.as_slice()),
                                ..image
                            };
                            let score = palette_score(&view)?;
                            if score < best_score {
                                best_score = score;
                                best = Some(candidate);
                            }
                            Ok(())
                        };
                    if direct {
                        if let Some(candidate) = palette::expanded(&image) {
                            consider(candidate)?;
                        }
                    } else {
                        palette::candidates(&image, &mut consider)?;
                    }
                }
                accepted_score = baseline;
                if baseline.is_some_and(|score| best_score < score * 0.99)
                    && let Some(candidate) = best
                {
                    accepted_score = Some(best_score);
                    info.color = candidate.color;
                    info.palette = (!candidate.colors.is_empty()).then_some(candidate.colors);
                    info.transparency = (!candidate.alpha.is_empty()).then_some(candidate.alpha);
                    raster = Raster::Pixels(candidate.pixels);
                }
            }
        }
        Ok(Self {
            source,
            raster,
            info,
            level: options.level,
            exact: options.exact,
        })
    }

    /// Inspect the final format before writing the PNG or its image data.
    pub fn output_info(&self) -> &OutputInfo {
        &self.info
    }

    /// Write a complete PNG to a sequential destination.
    pub fn write_png(self, out: impl Write) -> Result<(), Box<dyn Error>> {
        let model = row_model::choose(self.level)?;
        self.write_png_with_model(out, model)
    }

    pub(crate) fn write_png_with_model(
        self,
        mut out: impl Write,
        model: impl FnMut(usize, usize, &row_model::Inputs) -> usize,
    ) -> Result<(), Box<dyn Error>> {
        out.write_all(b"\x89PNG\r\n\x1a\n")?;
        let mut header = [0u8; 13];
        header[..4].copy_from_slice(&self.info.width.to_be_bytes());
        header[4..8].copy_from_slice(&self.info.height.to_be_bytes());
        header[8] = self.info.depth as u8;
        header[9] = self.info.color as u8;
        // Compression, filtering and interlace methods are all zero.
        write_chunk(&mut out, b"IHDR", &header)?;
        self.write_image_chunks_with_model(&mut out, model)?;
        write_chunk(&mut out, b"IEND", &[])?;
        out.flush()?;
        Ok(())
    }

    /// Write optional PLTE and tRNS followed by consecutive IDAT chunks, with framing and CRCs.
    /// The caller writes the signature, IHDR, ancillary metadata and IEND.
    pub fn write_image_chunks(self, mut out: impl Write) -> Result<(), Box<dyn Error>> {
        let model = row_model::choose(self.level)?;
        self.write_image_chunks_with_model(&mut out, model)
    }

    fn write_image_chunks_with_model(
        self,
        out: &mut impl Write,
        model: impl FnMut(usize, usize, &row_model::Inputs) -> usize,
    ) -> Result<(), Box<dyn Error>> {
        if let Some(palette) = &self.info.palette {
            write_chunk(out, b"PLTE", palette)?;
        }
        if let Some(transparency) = &self.info.transparency {
            write_chunk(out, b"tRNS", transparency)?;
        }
        self.write_idat_with_model(out, model)
    }

    /// Write only framed IDAT chunks when the caller supplies PLTE and tRNS.
    pub fn write_idat(self, mut out: impl Write) -> Result<(), Box<dyn Error>> {
        let model = row_model::choose(self.level)?;
        self.write_idat_with_model(&mut out, model)
    }

    fn write_idat_with_model(
        self,
        out: &mut impl Write,
        model: impl FnMut(usize, usize, &row_model::Inputs) -> usize,
    ) -> Result<(), Box<dyn Error>> {
        let (layout, rows) = self.raster.rows(&self.source.rows);
        let image = self.info.view(layout, &rows);
        let mut idat = IdatWriter {
            out,
            pending: Vec::new(),
        };
        compress(&image, self.level, self.exact, model, &mut idat)?;
        idat.emit()?;
        Ok(())
    }
}

#[test]
fn exact_idat_boundary_has_no_empty_trailing_chunk() {
    let data = vec![42; IDAT_SIZE];
    let mut expected = Vec::new();
    write_chunk(&mut expected, b"IDAT", &data).unwrap();
    for split in [0, 17] {
        let mut bytes = Vec::new();
        let mut writer = IdatWriter {
            out: &mut bytes,
            pending: Vec::new(),
        };
        writer.write_all(&data[..split]).unwrap();
        writer.write_all(&data[split..]).unwrap();
        writer.emit().unwrap();
        assert_eq!(bytes, expected);
    }
}

#[test]
fn max_effort_palette_selection_preserves_pixels_and_output_contracts() {
    let colors: Vec<u8> = (0..17)
        .flat_map(|i| [i * 13, 31 + i * 7, 255 - i * 11])
        .collect();
    let alpha: Vec<_> = (0..17)
        .map(|i| if i == 0 { 0 } else { 31 + i * 13 })
        .collect();
    for (width, height) in [(17usize, 9usize), (257, 33)] {
        let pixels: Vec<_> = (0..height)
            .flat_map(|y| (0..width).map(move |x| ((x + y * 3) % 17) as u8))
            .collect();
        let mut format = PixelFormat::new(ColorType::Indexed, BitDepth::Eight, PixelLayout::Packed);
        format.palette = Some(&colors);
        format.transparency = Some(&alpha);
        let make = || {
            Encoder::from_buffer(
                width as u32,
                height as u32,
                format,
                &pixels,
                Level::MaxEffort,
            )
            .unwrap()
        };
        let encoder = make();
        let info = (encoder.output_info().color, encoder.output_info().depth);
        if width == 257 {
            assert_eq!(info, (ColorType::Indexed, BitDepth::Eight));
        }
        let mut png = Vec::new();
        encoder.write_png(&mut png).unwrap();
        assert_eq!((png[25], png[24]), (info.0 as u8, info.1 as u8));
        let mut chunks = Vec::new();
        make().write_image_chunks(&mut chunks).unwrap();
        assert_eq!(chunks, png[33..png.len() - 12]);
        let mut decoder = png::Decoder::new(std::io::Cursor::new(&png));
        decoder.set_transformations(png::Transformations::EXPAND);
        let mut reader = decoder.read_info().unwrap();
        let mut decoded = vec![0; reader.output_buffer_size().unwrap()];
        let frame = reader.next_frame(&mut decoded).unwrap();
        assert_eq!(frame.color_type, png::ColorType::Rgba);
        for (&index, rgba) in pixels
            .iter()
            .zip(decoded[..frame.buffer_size()].as_chunks::<4>().0)
        {
            let index = index as usize;
            assert_eq!(rgba[3], alpha[index]);
            if alpha[index] != 0 {
                assert_eq!(&rgba[..3], &colors[index * 3..index * 3 + 3]);
            }
        }
        let mut calls = 0;
        let mut custom = Vec::new();
        make()
            .write_png_with_model(&mut custom, |_, greedy, _| {
                calls += 1;
                greedy
            })
            .unwrap();
        assert_eq!(calls, height);
    }
}

#[test]
fn max_effort_packs_small_indexed_palettes_and_preserves_pixels() {
    for (count, depth) in [
        (1, BitDepth::One),
        (2, BitDepth::One),
        (4, BitDepth::Two),
        (7, BitDepth::Four),
        (16, BitDepth::Four),
    ] {
        let colors: Vec<u8> = (0..count)
            .flat_map(|i| [i * 13, 31 + i * 7, 255 - i * 11])
            .collect();
        let alpha = &([0, 128][..usize::from(count).min(2)]);
        for width in [1usize, 7, 8, 9, 17] {
            let height = usize::from(count);
            let pixels: Vec<_> = (0..width * height)
                .map(|i| (i % usize::from(count)) as u8)
                .collect();
            let mut format =
                PixelFormat::new(ColorType::Indexed, BitDepth::Eight, PixelLayout::Packed);
            format.palette = Some(&colors);
            format.transparency = Some(alpha);
            let encoder = Encoder::from_buffer(
                width as u32,
                height as u32,
                format,
                &pixels,
                Level::MaxEffort,
            )
            .unwrap();
            assert_eq!(encoder.output_info().color, ColorType::Indexed);
            assert_eq!(encoder.output_info().depth, depth);
            let mut png = Vec::new();
            encoder.write_png(&mut png).unwrap();
            let mut decoder = png::Decoder::new(std::io::Cursor::new(png));
            decoder.set_transformations(png::Transformations::EXPAND);
            let mut reader = decoder.read_info().unwrap();
            let mut decoded = vec![0; reader.output_buffer_size().unwrap()];
            let frame = reader.next_frame(&mut decoded).unwrap();
            assert_eq!(frame.color_type, png::ColorType::Rgba);
            for (&index, rgba) in pixels
                .iter()
                .zip(decoded[..frame.buffer_size()].as_chunks::<4>().0)
            {
                let index = index as usize;
                let opacity = alpha.get(index).copied().unwrap_or(255);
                assert_eq!(rgba[3], opacity);
                if opacity != 0 {
                    assert_eq!(&rgba[..3], &colors[index * 3..index * 3 + 3]);
                }
            }
        }
    }
}

#[test]
fn small_indexed_packing_respects_effort_and_preserve_color_space() {
    let colors = [255, 255, 255, 0, 0, 0];
    let pixels = [0, 1, 0, 0, 1, 0, 1, 0, 1];
    let mut format = PixelFormat::new(ColorType::Indexed, BitDepth::Eight, PixelLayout::Packed);
    format.palette = Some(&colors);
    for level in [
        Level::Ultrafast,
        Level::Fast,
        Level::Balance,
        Level::High,
        Level::Extra,
        Level::MaxEffort,
    ] {
        for preserve_color_space in [false, true] {
            let options = EncoderOptions {
                preserve_color_space,
                ..EncoderOptions::from(level)
            };
            let encoder = Encoder::from_buffer(9, 1, format, &pixels, options).unwrap();
            assert_eq!(encoder.output_info().color, ColorType::Indexed);
            assert_eq!(
                encoder.output_info().depth,
                if preserve_color_space || matches!(level, Level::Ultrafast) {
                    BitDepth::Eight
                } else {
                    BitDepth::One
                }
            );
        }
    }
}

#[test]
fn lower_levels_keep_the_existing_palette_preparation() {
    let width = 33;
    let height = 19;
    let pixels: Vec<_> = (0..width * height)
        .flat_map(|i| {
            let color = (i % 17) as u8;
            [
                color * 13,
                31 + color * 7,
                255 - color * 11,
                31 + color * 13,
            ]
        })
        .collect();
    let format = PixelFormat::new(ColorType::Rgba, BitDepth::Eight, PixelLayout::Packed);
    for level in [
        Level::Ultrafast,
        Level::Fast,
        Level::Balance,
        Level::High,
        Level::Extra,
    ] {
        let source = Input {
            width,
            height,
            format,
            rows: Cow::Owned(packed_rows(&pixels, height as usize)),
        };
        let (info, reduced) = prepare(&source.view(), &color_transforms(level.into())).unwrap();
        let mut expected = Vec::new();
        Encoder {
            source,
            raster: reduced,
            info,
            level,
            exact: false,
        }
        .write_png(&mut expected)
        .unwrap();
        let mut actual = Vec::new();
        Encoder::from_buffer(width, height, format, &pixels, level)
            .unwrap()
            .write_png(&mut actual)
            .unwrap();
        assert_eq!(actual, expected);
    }
}
