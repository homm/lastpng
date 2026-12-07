//! Run the production encoder with sampled, forced or deterministic row choices.
#[allow(dead_code, unused_imports)]
#[path = "../src/lib.rs"]
mod encoder;
use encoder::*;
use std::error::Error;
use std::io::Write;
use std::sync::OnceLock;

fn trial_filtered(
    image: &Image,
    prepared: &Prepared,
    model: impl FnMut(usize, usize, &row_model::Inputs) -> usize,
) -> Result<Option<Vec<u8>>, Box<dyn Error>> {
    let info = &prepared.info;
    let converted = prepared.pixels.is_some();
    let pixels = prepared.pixels.as_deref().unwrap_or(&image.pixels[..image.frame.buffer_size()]);
    let rows = encoder::packed_rows(pixels, info.height as usize);
    let image = RowImage {
        width: info.width,
        height: info.height,
        rows: &rows,
        layout: PixelLayout::Packed,
        color: if converted { info.color } else { ColorType::from_u8(image.frame.color_type as u8).unwrap() },
        depth: if converted { info.depth } else { BitDepth::from_u8(image.frame.bit_depth as u8).unwrap() },
        palette: if converted { info.palette.as_deref() } else { chunk(&image.input, b"PLTE") },
        transparency: info.transparency.as_deref(),
    };
    if row_model::fixed_filter(&image) {
        return Ok(None);
    }
    let bytes = encoder::row_bytes(
        image.width, image.height, image.color, image.depth, PixelLayout::Packed,
    )?;
    let bpp = (image.color.samples() * image.depth as usize).div_ceil(8);
    let mut filtered = Vec::with_capacity((bytes + 1) * image.height as usize);
    row_model::filter(&image, bytes, bpp, model, |row| {
        filtered.extend_from_slice(row);
        Ok(())
    })?;
    Ok(Some(filtered))
}

fn trial_size(info: &OutputInfo, filtered: &[u8]) -> Result<usize, Box<dyn Error>> {
    struct Count(usize);
    impl Write for Count {
        fn write(&mut self, data: &[u8]) -> std::io::Result<usize> {
            self.0 += data.len();
            Ok(data.len())
        }
        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }
    use encoder::deflate::filtered::{Compressor, Level as DeflateLevel, Options};
    let stride = encoder::row_bytes(
        info.width, info.height, info.color, info.depth, PixelLayout::Packed,
    )? + 1;
    let bpp = (info.color.samples() * info.depth as usize).div_ceil(8);
    let mut compressor = Compressor::new(
        Count(0),
        DeflateLevel::MaxEffort,
        Options { extra_distances: [stride, bpp, 0, 0], ..Default::default() },
    );
    for row in filtered.chunks_exact(stride) {
        compressor.write(row)?;
    }
    let zlib = compressor.finish()?.0;
    Ok(45 + info.palette.as_ref().map_or(0, |p| 12 + p.len())
        + info.transparency.as_ref().map_or(0, |p| 12 + p.len())
        + zlib + zlib.div_ceil(encoder::IDAT_SIZE) * 12)
}

fn chunk<'a>(png: &'a [u8], name: &[u8; 4]) -> Option<&'a [u8]> {
    let mut chunks = png.get(8..)?;
    while chunks.len() >= 12 {
        let size = u32::from_be_bytes(chunks[..4].try_into().ok()?) as usize;
        if &chunks[4..8] == name {
            return chunks.get(8..8 + size);
        }
        chunks = chunks.get(12 + size..)?;
    }
    None
}

fn visible_pixels(png: &[u8]) -> Result<(u32, u32, Vec<[u16; 4]>), Box<dyn Error>> {
    use png::ColorType;

    let mut decoder = png::Decoder::new(std::io::Cursor::new(png));
    decoder.set_transformations(png::Transformations::EXPAND);
    decoder.set_limits(png::Limits { bytes: 512 << 20 });
    let mut reader = decoder.read_info()?;
    let mut data = vec![0; reader.output_buffer_size().ok_or("invalid dimensions")?];
    let frame = reader.next_frame(&mut data)?;
    let channels = frame.color_type.samples();
    let bytes = frame.bit_depth as usize / 8;
    let pixels = data[..frame.buffer_size()]
        .chunks_exact(channels * bytes)
        .map(|pixel| {
            let sample = |i: usize| {
                if bytes == 1 {
                    u16::from(pixel[i]) * 257
                } else {
                    u16::from_be_bytes([pixel[2 * i], pixel[2 * i + 1]])
                }
            };
            let rgba = match frame.color_type {
                ColorType::Grayscale => [sample(0), sample(0), sample(0), 65535],
                ColorType::GrayscaleAlpha => [sample(0), sample(0), sample(0), sample(1)],
                ColorType::Rgb => [sample(0), sample(1), sample(2), 65535],
                ColorType::Rgba => [sample(0), sample(1), sample(2), sample(3)],
                ColorType::Indexed => unreachable!("EXPAND resolves the palette"),
            };
            if rgba[3] == 0 { [0; 4] } else { rgba }
        })
        .collect();
    Ok((frame.width, frame.height, pixels))
}

fn sample(scores: [f32; 5], seed: u64, pos: usize, temperature: f32) -> (usize, [f32; 5]) {
    let logits = scores.map(|v| v / temperature);
    let max = logits.into_iter().fold(f32::NEG_INFINITY, f32::max);
    let weights = logits.map(|v| (v - max).exp());
    let total = weights.iter().sum::<f32>();
    let probabilities = weights.map(|v| v / total);
    // SplitMix64 with a fresh trajectory seed and the absolute row index.
    let mut bits = (seed as u64).wrapping_add((pos as u64).wrapping_mul(0x9e3779b97f4a7c15));
    bits = (bits ^ (bits >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
    bits = (bits ^ (bits >> 27)).wrapping_mul(0x94d049bb133111eb);
    bits ^= bits >> 31;
    let mut draw = (bits >> 40) as f32 / 16777216.;
    let chosen = (0..5)
        .find(|&i| {
            draw -= probabilities[i];
            draw < 0.
        })
        .unwrap_or(4);
    (
        chosen,
        std::array::from_fn(|i| (f32::from(i == chosen) - probabilities[i]) / temperature),
    )
}

struct Image {
    input: Vec<u8>,
    pixels: Vec<u8>,
    frame: png::OutputInfo,
    prepared: OnceLock<Result<Prepared, String>>,
}

struct Prepared {
    info: OutputInfo,
    pixels: Option<Vec<u8>>,
}

type CacheLookup = unsafe extern "C" fn(*const u8, usize) -> usize;

fn decode(input: Vec<u8>) -> Result<Image, Box<dyn Error>> {
    let mut decoder = png::Decoder::new(std::io::Cursor::new(&input));
    decoder.set_limits(png::Limits { bytes: 512 << 20 });
    let mut reader = decoder.read_info()?;
    let mut pixels = vec![0; reader.output_buffer_size().ok_or("invalid dimensions")?];
    let frame = reader.next_frame(&mut pixels)?;

    Ok(Image {
        input,
        pixels,
        frame,
        prepared: OnceLock::new(),
    })
}

// The Python owner keeps this immutable handle alive until all workers finish.
#[unsafe(no_mangle)]
unsafe extern "C" fn row_open(data: *const u8, len: usize, height: &mut usize) -> *mut Image {
    match decode(unsafe { std::slice::from_raw_parts(data, len) }.to_vec()) {
        Ok(image) => {
            *height = image.frame.height as usize;
            Box::into_raw(Box::new(image))
        }
        Err(e) => {
            eprintln!("{e}");
            std::ptr::null_mut()
        }
    }
}
#[unsafe(no_mangle)]
unsafe extern "C" fn row_close(image: *mut Image) {
    drop(unsafe { Box::from_raw(image) });
}

// Mode 4 returns five scores per row. Other modes return features and
// gradients for first..end. Modes 2 and 5 read forced tags before writing.
#[unsafe(no_mangle)]
unsafe extern "C" fn row_encode_trial(
    image: &Image,
    model: *const u8,
    mode: u8,
    seed: u64,
    temperature: f32,
    first: usize,
    end: usize,
    tags: *mut u8,
    trace: *mut f32,
    count: &mut usize,
    cache: Option<CacheLookup>,
) -> usize {
    let data = unsafe { std::slice::from_raw_parts(model, row_model::WEIGHT_COUNT * 4) };
    let weights =
        std::array::from_fn(|i| f32::from_le_bytes(data[i * 4..i * 4 + 4].try_into().unwrap()));
    let height = image.frame.height as usize;
    let tags = unsafe { std::slice::from_raw_parts_mut(tags, height) };
    assert!(first <= end && end <= height);
    let width = if mode == 4 { 5 } else { 1055 };
    let trace = unsafe { std::slice::from_raw_parts_mut(trace, (end - first) * width) };
    match encode(
        image,
        &weights,
        mode,
        seed,
        temperature,
        first..end,
        tags,
        trace,
        count,
        cache,
    ) {
        Ok(size) => size,
        Err(e) => {
            eprintln!("{e}");
            0
        }
    }
}

fn encode(
    image: &Image,
    weights: &[f32; row_model::WEIGHT_COUNT],
    mode: u8,
    seed: u64,
    temperature: f32,
    window: std::ops::Range<usize>,
    tags: &mut [u8],
    trace: &mut [f32],
    count: &mut usize,
    cache: Option<CacheLookup>,
) -> Result<usize, Box<dyn Error>> {
    let Image {
        input,
        pixels,
        frame,
        prepared,
    } = image;
    let format = PixelFormat {
        color: ColorType::from_u8(frame.color_type as u8).unwrap(),
        depth: BitDepth::from_u8(frame.bit_depth as u8).unwrap(),
        layout: PixelLayout::Packed,
        palette: chunk(input, b"PLTE"),
        transparency: chunk(input, b"tRNS"),
    };

    let mut png = Vec::new();
    let make_encoder = || Encoder::from_buffer(
        frame.width,
        frame.height,
        format,
        &pixels[..frame.buffer_size()],
        Level::MaxEffort,
    );
    let choose = |pos: usize, greedy, x: &row_model::Inputs| {
        let (chosen, grad) = match mode {
            2 => (tags[pos] as usize, [0.; 5]),
            5 if window.contains(&pos) => (tags[pos] as usize, [0.; 5]),
            0 | 1 | 3 | 4 | 5 => {
                let scores = row_model::predict(x, weights);
                if mode == 4 {
                    trace[pos * 5..][..5].copy_from_slice(&scores);
                }
                if mode == 1 && window.contains(&pos) {
                    sample(scores, seed, pos, temperature)
                } else {
                    (row_model::winner(greedy, scores), [0.; 5])
                }
            }
            _ => panic!("unknown mode"),
        };
        tags[pos] = chosen as u8;
        *count = pos + 1;
        if mode != 4 && window.contains(&pos) {
            let row = &mut trace[(pos - window.start) * 1055..][..1055];
            row[..1050].copy_from_slice(x.as_flattened());
            row[1050..].copy_from_slice(&grad);
        }
        chosen
    };
    if let Some(lookup) = cache.filter(|_| mode != 3) {
        let prepared = prepared.get_or_init(|| make_encoder()
            .map(|encoder| Prepared { info: encoder.info, pixels: encoder.pixels })
            .map_err(|error| error.to_string())).as_ref().map_err(|error| error.clone())?;
        let filtered = trial_filtered(image, prepared, choose)?;
        let cached = unsafe { lookup(tags.as_ptr(), *count) };
        if cached != 0 {
            return Ok(cached);
        }
        if let Some(filtered) = filtered {
            return trial_size(&prepared.info, &filtered);
        }
        make_encoder()?.write_png_with_model(&mut png, |_, _, _| unreachable!("fixed image has no learned rows"))?;
    } else {
        make_encoder()?.write_png_with_model(&mut png, choose)?;
    }
    if mode == 3 && visible_pixels(input)? != visible_pixels(&png)? {
        return Err("visible pixels changed".into());
    }

    Ok(png.len())
}
