//! Encode one corpus PNG through the production level 6 entry point.
// Use the library's internal scorer with a checkpoint selected at runtime.
mod capture;
#[allow(dead_code, unused_imports)]
#[path = "../src/lib.rs"]
mod encoder;
use encoder::*;
use row_model::Network;
use std::{
    error::Error,
    fs,
    io::{BufWriter, Write},
};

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

fn main() -> Result<(), Box<dyn Error>> {
    let mut args = std::env::args().skip(1);
    let mode = args.next().ok_or("expected train, replay or validate")?;
    let bytes = fs::read(args.next().ok_or("expected a checkpoint")?)?;
    let mut weights: Vec<_> = bytes
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
        .collect();
    if bytes.len() != weights.len() * 4 || !weights.iter().all(|v| v.is_finite()) {
        return Err("invalid checkpoint".into());
    }
    let collecting = match mode.as_str() {
        "train" | "replay" => true,
        "validate" => false,
        _ => return Err("unknown mode".into()),
    };
    if collecting && weights.len() == 64 * 24 {
        weights.splice(62 * 24..62 * 24, [0.; 48]);
    }
    let weights: &[f32; 1584] = weights.as_slice().try_into()?;
    let path = args.next().ok_or("expected an input PNG")?;
    let input = fs::read(path)?;
    let mut decoder = png::Decoder::new(std::io::Cursor::new(&input));
    decoder.set_limits(png::Limits { bytes: 512 << 20 });
    let mut reader = decoder.read_info()?;
    let mut pixels = vec![0; reader.output_buffer_size().ok_or("invalid dimensions")?];
    let frame = reader.next_frame(&mut pixels)?;
    let format = PixelFormat {
        color: ColorType::from_u8(frame.color_type as u8).unwrap(),
        depth: BitDepth::from_u8(frame.bit_depth as u8).unwrap(),
        layout: PixelLayout::Packed,
        palette: chunk(&input, b"PLTE"),
        transparency: chunk(&input, b"tRNS"),
    };
    let mut features = if collecting {
        Some(BufWriter::new(fs::File::create("features.bin")?))
    } else {
        None
    };
    let mut png = Vec::new();
    // The teacher saw bilevel Gray8 pages as packed grayscale. Preserve
    // that representation for replay, while validating the production path.
    let preserve_color_space = collecting
        && format.color == ColorType::Grayscale
        && format.depth == BitDepth::Eight
        && row_ops::all_bilevel(&[&pixels[..frame.buffer_size()]]);
    Encoder::from_buffer(
        frame.width,
        frame.height,
        format,
        &pixels[..frame.buffer_size()],
        EncoderOptions { level: Level::MaxEffort, preserve_color_space },
    )?
    .write_png_with_model(&mut png, |image, source, bytes, bpp| {
        if let Some(output) = features.as_mut() {
            // Four-bit indexed rows were eligible when collecting the teacher's samples.
            if image.color == ColorType::Indexed && image.depth == BitDepth::Two {
                return None;
            }
            let train = mode == "train";
            if train {
                row_ops::with_paeth!(|filter_paeth| {
                    capture::label_bands(image, bytes, bpp, &filter_paeth).unwrap();
                });
            }
            let h = image.height as usize;
            let n = h.min(if train { 192 } else { 96 });
            row_model::filter_with(image, source, bytes, bpp, |header, pairs| {
                capture::Capture {
                    network: Network::new(weights, header, pairs),
                    header: *header,
                    pairs,
                    samples: (0..n).map(|i| (2 * i + 1) * h / (2 * n)).collect(),
                    output,
                }
            })
        } else if row_model::fixed_filter(image) {
            None
        } else {
            row_model::filter_with(image, source, bytes, bpp, |header, pairs| {
                Network::new(weights, header, pairs)
            })
        }
    })?;
    if let Some(mut file) = features {
        file.flush()?;
    } else {
        if visible_pixels(&input)? != visible_pixels(&png)? {
            return Err("level 6 changed dimensions, alpha or visible samples".into());
        }
        std::io::stdout().lock().write_all(&png)?;
    }
    Ok(())
}
