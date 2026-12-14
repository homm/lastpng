//! Optimize a static PNG or convert a binary Netpbm image to PNG.
mod metadata;
mod pnm;

pub use lastpng::Level;
use lastpng::{BitDepth, ColorType, Encoder, EncoderOptions, PixelFormat, PixelLayout};
use std::io::{Cursor, Write};
use std::time::{Duration, Instant};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
const SIGNATURE: &[u8; 8] = b"\x89PNG\r\n\x1a\n";

#[derive(Clone, Copy)]
pub struct Options {
    pub level: Level,
    /// Keep the new encoding even if the original is smaller.
    pub force: bool,
    pub exact: bool,
    pub strip: bool,
}

impl Default for Options {
    fn default() -> Self {
        Self {
            level: Level::Balance,
            force: false,
            exact: false,
            strip: false,
        }
    }
}

/// Return a complete PNG, preferring the original compression on ties.
pub fn optimize(input: &[u8], options: Options) -> Result<Vec<u8>> {
    let mut output = Vec::new();
    optimize_to(input, options, &mut output)?;
    Ok(output)
}

/// Forced output streams directly to the destination and can be partial on error.
pub fn optimize_to(input: &[u8], options: Options, out: impl Write) -> Result<()> {
    optimize_to_with_stats(input, options, out).map(|_| ())
}

pub struct Stats {
    pub width: u32,
    pub height: u32,
    pub input: (ColorType, BitDepth),
    pub output: (ColorType, BitDepth),
    pub decode: Duration,
    pub encode: Duration,
}

/// Report the format actually written, including when the original compression wins.
pub fn optimize_to_with_stats(
    input: &[u8],
    options: Options,
    mut out: impl Write,
) -> Result<Stats> {
    let start = Instant::now();
    let mut settings = EncoderOptions {
        exact: options.exact,
        ..options.level.into()
    };
    let chunks;
    let (width, height, format, pixels) = if input.starts_with(SIGNATURE) {
        chunks = metadata::read(input, options.strip)?;
        let mut decoder = png::Decoder::new(Cursor::new(input));
        decoder.set_ignore_text_chunk(true);
        decoder.set_ignore_iccp_chunk(true);
        let mut reader = decoder.read_info()?;
        let size = reader
            .output_buffer_size()
            .filter(|&n| n <= 512 << 20)
            .ok_or("decoded image exceeds 512 MiB")?;
        let mut pixels = vec![0; size];
        let frame = reader.next_frame(&mut pixels)?;
        reader.finish()?;
        let mut format = PixelFormat::new(
            ColorType::from_u8(frame.color_type as u8).unwrap(),
            BitDepth::from_u8(frame.bit_depth as u8).unwrap(),
            PixelLayout::Packed,
        );
        for chunk in &chunks {
            match &chunk.kind {
                b"PLTE" => format.palette = Some(chunk.data()),
                b"tRNS" => format.transparency = Some(chunk.data()),
                b"iCCP" => settings.preserve_color_space = true,
                _ => {}
            }
        }
        (
            frame.width,
            frame.height,
            format,
            std::borrow::Cow::Owned(pixels),
        )
    } else {
        let image = pnm::read(input)?;
        chunks = Vec::new();
        (image.width, image.height, image.format, image.data)
    };
    let decode = start.elapsed();
    let encoder = Encoder::from_buffer(width, height, format, &pixels, settings)?;
    let info = encoder.output_info();
    let mut output = (info.color, info.depth);
    if chunks.is_empty() {
        encoder.write_png(out)?;
    } else if options.force {
        if !metadata::write(encoder, format, &chunks, &mut out)? {
            return Err("output format cannot represent the PNG background color".into());
        }
    } else {
        let mut encoded = Vec::new();
        if metadata::write(encoder, format, &chunks, &mut encoded)?
            && encoded.len() < SIGNATURE.len() + chunks.iter().map(|c| c.bytes.len()).sum::<usize>()
        {
            out.write_all(&encoded)?;
        } else {
            output = (format.color, format.depth);
            out.write_all(SIGNATURE)?;
            for chunk in &chunks {
                out.write_all(&chunk.bytes)?;
            }
        }
    }
    Ok(Stats {
        width,
        height,
        input: (format.color, format.depth),
        output,
        decode,
        encode: start.elapsed() - decode,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    pub(crate) fn decode(data: &[u8]) -> Vec<u8> {
        let mut decoder = png::Decoder::new(Cursor::new(data));
        decoder.set_transformations(png::Transformations::EXPAND);
        let mut reader = decoder.read_info().unwrap();
        let mut pixels = vec![0; reader.output_buffer_size().unwrap()];
        let info = reader.next_frame(&mut pixels).unwrap();
        reader.finish().unwrap();
        pixels.truncate(info.buffer_size());
        pixels
    }

    #[test]
    fn exact_allows_palette_gray_depth_and_transparency_key_reductions() {
        let opts = Options {
            exact: true,
            force: true,
            ..Options::default()
        };
        let mut pam = b"P7\nWIDTH 256\nHEIGHT 1\nDEPTH 4\nMAXVAL 255\nENDHDR\n".to_vec();
        let pixels = [12, 34, 56, 0, 23, 45, 67, 0, 99, 99, 99, 255, 5, 6, 7, 123].repeat(64);
        pam.extend(&pixels);
        let mut png = Vec::new();
        let stats = optimize_to_with_stats(&pam, opts, &mut png).unwrap();
        assert_eq!((stats.width, stats.height), (256, 1));
        assert_eq!(stats.input, (ColorType::Rgba, BitDepth::Eight));
        assert_eq!(stats.output, (ColorType::Indexed, BitDepth::Two));
        assert_eq!(&png[24..26], &[2, 3]);
        assert_eq!(decode(&png), pixels);

        let mut src = b"P7\nWIDTH 32\nHEIGHT 1\nDEPTH 4\nMAXVAL 65535\nENDHDR\n".to_vec();
        src.extend(
            [
                47, 47, 47, 47, 47, 47, 0, 0, 21, 21, 21, 21, 21, 21, 128, 128,
            ]
            .repeat(16),
        );
        let gray = optimize(&src, opts).unwrap();
        assert_eq!(&gray[24..26], &[8, 4]);
        assert_eq!(decode(&gray), [47, 0, 21, 128].repeat(16));

        let mut src = b"P7\nWIDTH 2\nHEIGHT 1\nDEPTH 4\nMAXVAL 255\nENDHDR\n".to_vec();
        src.extend([1, 2, 3, 0, 9, 9, 9, 255]);
        let rgb = optimize(&src, opts).unwrap();
        assert_eq!(&rgb[24..26], &[8, 2]);
        assert_eq!(decode(&rgb), [1, 2, 3, 0, 9, 9, 9, 255]);
        let n = src.len();
        src[n - 4..].copy_from_slice(&[1, 2, 3, 255]);
        assert_eq!(
            decode(&optimize(&src, opts).unwrap()),
            [1, 2, 3, 0, 1, 2, 3, 255]
        );
    }

    #[test]
    fn exact_preserves_hidden_samples_on_all_levels() {
        for channels in [2, 4] {
            for max in [255, 65535] {
                let mut src =
                    format!("P7\nWIDTH 32\nHEIGHT 12\nDEPTH {channels}\nMAXVAL {max}\nENDHDR\n")
                        .into_bytes();
                let mut pixels = Vec::new();
                for i in 0..384 {
                    for c in 0..channels {
                        let value = if c == channels - 1 {
                            if i % 3 == 0 { 0 } else { max }
                        } else {
                            (i * 71 + c * 11) % max
                        };
                        if max == 255 {
                            pixels.push(value as u8);
                        } else {
                            pixels.extend((value as u16).to_be_bytes());
                        }
                    }
                }
                src.extend(&pixels);
                for level in [
                    Level::Ultrafast,
                    Level::Fast,
                    Level::Balance,
                    Level::High,
                    Level::Extra,
                    Level::MaxEffort,
                ] {
                    let opts = Options {
                        level,
                        exact: true,
                        force: true,
                        strip: false,
                    };
                    let png = optimize(&src, opts).unwrap();
                    let output = optimize(&png, opts).unwrap();
                    // Indexed grayscale expands to RGBA. Compare every channel,
                    // including all three copies of each hidden gray sample.
                    if channels == 2 && output[25] == png::ColorType::Indexed as u8 {
                        assert_eq!(max, 255);
                        let expected: Vec<_> = pixels
                            .as_chunks::<2>()
                            .0
                            .iter()
                            .flat_map(|&[g, a]| [g, g, g, a])
                            .collect();
                        assert_eq!(decode(&output), expected);
                    } else {
                        assert_eq!(decode(&output), pixels);
                    }
                }
            }
        }
    }
}
