use super::{Result, SIGNATURE};
use lastpng::{ColorType::*, Encoder, OutputInfo, PixelFormat};
use std::borrow::Cow;
use std::io::{Cursor, Write};

pub struct Chunk<'a> {
    pub kind: [u8; 4],
    pub bytes: Cow<'a, [u8]>,
}

impl Chunk<'_> {
    pub fn data(&self) -> &[u8] {
        &self.bytes[8..self.bytes.len() - 4]
    }
}

fn emit(out: &mut impl Write, kind: &[u8; 4], data: &[u8]) -> std::io::Result<()> {
    let mut crc = crc32fast::Hasher::new();
    crc.update(kind);
    crc.update(data);
    out.write_all(&(data.len() as u32).to_be_bytes())?;
    out.write_all(kind)?;
    out.write_all(data)?;
    out.write_all(&crc.finalize().to_be_bytes())
}

fn strip_exif(data: &[u8]) -> Result<Vec<u8>> {
    use exif::{In, Tag, Value};
    let parsed = exif::Reader::new().read_raw(data.to_vec())?;
    let mut writer = exif::experimental::Writer::new();
    let mut found = false;
    for tag in [
        Tag::Orientation,
        Tag::XResolution,
        Tag::YResolution,
        Tag::ResolutionUnit,
    ] {
        if let Some(field) = parsed.get_field(tag, In::PRIMARY) {
            match (&field.value, tag) {
                (Value::Short(v), Tag::Orientation | Tag::ResolutionUnit) if v.len() == 1 => {}
                (Value::Rational(v), Tag::XResolution | Tag::YResolution) if v.len() == 1 => {}
                _ => return Err("invalid EXIF orientation or resolution".into()),
            }
            writer.push_field(field);
            found = true;
        }
    }
    let mut bytes = Vec::new();
    if found {
        let mut out = Cursor::new(Vec::new());
        writer.write(&mut out, parsed.little_endian())?;
        emit(&mut bytes, b"eXIf", out.get_ref())?;
    }
    Ok(bytes)
}

pub fn read(input: &[u8], strip: bool) -> Result<Vec<Chunk<'_>>> {
    let mut rest = &input[8..];
    let mut chunks = Vec::new();
    while !rest.is_empty() {
        let header = rest.get(..8).ok_or("truncated PNG header")?;
        let n = u32::from_be_bytes(header[..4].try_into()?) as usize;
        let kind: [u8; 4] = header[4..].try_into()?;
        let (raw, tail) = rest
            .split_at_checked(n.checked_add(12).ok_or("invalid chunk size")?)
            .ok_or("truncated PNG chunk")?;
        rest = tail;
        if crc32fast::hash(&raw[4..8 + n]) != u32::from_be_bytes(raw[8 + n..].try_into()?) {
            return Err("invalid PNG chunk CRC".into());
        }
        let mut bytes = Cow::Borrowed(raw);
        match &kind {
            b"acTL" | b"fcTL" | b"fdAT" => return Err("animated PNG is not supported".into()),
            b"IHDR" | b"PLTE" | b"tRNS" | b"IDAT" | b"IEND" | b"iCCP" | b"sRGB" | b"cHRM"
            | b"gAMA" | b"cICP" | b"mDCV" | b"cLLI" | b"pHYs" | b"bKGD" | b"sBIT" => {}
            b"eXIf" if strip => {
                bytes = Cow::Owned(strip_exif(&raw[8..8 + n])?);
                if bytes.is_empty() {
                    continue;
                }
            }
            _ if kind[0].is_ascii_uppercase() => return Err("unknown critical PNG chunk".into()),
            _ if strip => continue,
            _ => {}
        }
        chunks.push(Chunk { kind, bytes });
        if &kind == b"IEND" {
            if !rest.is_empty() {
                return Err("trailing data after IEND".into());
            }
            return Ok(chunks);
        }
    }
    Err("missing IEND".into())
}

fn significant_bits(data: &[u8], src: PixelFormat<'_>, dst: &OutputInfo) -> Result<Vec<u8>> {
    let (rgb, alpha) = match (src.color, data) {
        (Grayscale, &[g]) => ([g; 3], 8),
        (GrayscaleAlpha, &[g, a]) => ([g; 3], a),
        (Rgb | Indexed, &[r, g, b]) => ([r, g, b], 8),
        (Rgba, &[r, g, b, a]) => ([r, g, b], a),
        _ => return Err("invalid sBIT".into()),
    };
    let depth = if dst.color == Indexed {
        8
    } else {
        dst.depth as u8
    };
    let mut bits = if matches!(dst.color, Grayscale | GrayscaleAlpha) {
        vec![*rgb.iter().max().unwrap()]
    } else {
        rgb.to_vec()
    };
    if matches!(dst.color, GrayscaleAlpha | Rgba) {
        bits.push(alpha);
    }
    for n in &mut bits {
        if *n == 0 {
            return Err("invalid sBIT".into());
        }
        *n = (*n).min(depth);
    }
    Ok(bits)
}

fn histogram(data: &[u8], src: PixelFormat<'_>, dst: &OutputInfo) -> Result<Vec<u8>> {
    let old = src.palette.ok_or("hIST without PLTE")?;
    if data.len() != old.len() / 3 * 2 {
        return Err("invalid hIST length".into());
    }
    let mut result = Vec::new();
    let mut used = [false; 256];
    let palette = dst.palette.as_deref().unwrap_or_default();
    let old_alpha = src.transparency.unwrap_or_default();
    let new_alpha = dst.transparency.as_deref().unwrap_or_default();
    for (i, color) in palette.as_chunks::<3>().0.iter().enumerate() {
        let alpha = new_alpha.get(i).copied().unwrap_or(255);
        let j = old
            .as_chunks::<3>()
            .0
            .iter()
            .enumerate()
            .position(|(j, rgb)| {
                !used[j]
                    && color == rgb
                    && (src.color != Indexed || old_alpha.get(j).copied().unwrap_or(255) == alpha)
            });
        // A new palette unrelated to the suggested input palette has no corresponding histogram.
        let Some(j) = j else {
            return Ok(Vec::new());
        };
        used[j] = true;
        result.extend_from_slice(&data[j * 2..j * 2 + 2]);
    }
    Ok(result)
}

fn background(
    data: &[u8],
    src: PixelFormat<'_>,
    dst: &OutputInfo,
    palette: &mut Cow<'_, [u8]>,
) -> Result<Option<Vec<u8>>> {
    let rgb = match (src.color, data) {
        (Indexed, &[i]) => {
            let start = usize::from(i) * 3;
            let palette = src.palette.ok_or("bKGD without PLTE")?;
            let color: [u8; 3] = palette
                .get(start..start + 3)
                .ok_or("invalid bKGD index")?
                .try_into()?;
            color.map(u16::from)
        }
        (Grayscale | GrayscaleAlpha, &[hi, lo]) => [u16::from_be_bytes([hi, lo]); 3],
        (Rgb | Rgba, &[rh, rl, gh, gl, bh, bl]) => [
            u16::from_be_bytes([rh, rl]),
            u16::from_be_bytes([gh, gl]),
            u16::from_be_bytes([bh, bl]),
        ],
        _ => return Err("invalid bKGD".into()),
    };
    let max = |color, depth: lastpng::BitDepth| {
        if color == Indexed {
            255
        } else {
            (1u32 << depth as u8) - 1
        }
    };
    let from = max(src.color, src.depth);
    let to = max(dst.color, dst.depth);
    let mut scaled = [0u16; 3];
    for (out, sample) in scaled.iter_mut().zip(rgb) {
        if u32::from(sample) > from {
            return Err("invalid bKGD sample".into());
        }
        let n = u32::from(sample) * to;
        if n % from != 0 {
            return Ok(None);
        }
        *out = (n / from) as u16;
    }
    Ok(match dst.color {
        Indexed => {
            let rgb = scaled.map(|s| s as u8);
            let colors = palette.as_chunks::<3>().0;
            let index = colors
                .iter()
                .position(|&c| c == rgb)
                .unwrap_or(colors.len());
            if index == colors.len() {
                if index >= 1 << dst.depth as u8 {
                    return Ok(None);
                }
                // The encoder can discard an entry used only by bKGD.
                palette.to_mut().extend(rgb);
            }
            Some(vec![index as u8])
        }
        Grayscale | GrayscaleAlpha => {
            (scaled == [scaled[0]; 3]).then(|| scaled[0].to_be_bytes().to_vec())
        }
        Rgb | Rgba => Some(scaled.into_iter().flat_map(u16::to_be_bytes).collect()),
    })
}

pub fn write(
    encoder: Encoder<'_>,
    src: PixelFormat<'_>,
    chunks: &[Chunk<'_>],
    out: &mut impl Write,
) -> Result<bool> {
    let info = encoder.output_info();
    let mut palette = Cow::Borrowed(info.palette.as_deref().unwrap_or_default());
    let mut bg = None;
    let mut hist = Vec::new();
    let mut bits = None;
    for c in chunks {
        match &c.kind {
            b"bKGD" => {
                bg = background(c.data(), src, info, &mut palette)?;
                if bg.is_none() {
                    return Ok(false);
                }
            }
            b"hIST" => hist = histogram(c.data(), src, info)?,
            b"sBIT" => bits = Some(significant_bits(c.data(), src, info)?),
            _ => {}
        }
    }
    out.write_all(SIGNATURE)?;
    let mut header = [0; 13];
    header[..4].copy_from_slice(&info.width.to_be_bytes());
    header[4..8].copy_from_slice(&info.height.to_be_bytes());
    header[8] = info.depth as u8;
    header[9] = info.color as u8;
    emit(out, b"IHDR", &header)?;
    let mut after = Vec::new();
    let mut seen_idat = false;
    for c in chunks {
        match &c.kind {
            b"IHDR" | b"PLTE" | b"tRNS" | b"IEND" => {}
            b"IDAT" => seen_idat = true,
            b"bKGD" | b"hIST" | b"sBIT" => {}
            b"iCCP" | b"sRGB" | b"cHRM" | b"gAMA" | b"cICP" | b"mDCV" | b"cLLI" | b"pHYs"
            | b"sPLT" => out.write_all(&c.bytes)?,
            _ if c.kind == *b"tIME" || c.kind[3].is_ascii_lowercase() => {
                if seen_idat {
                    after.push(c);
                } else {
                    out.write_all(&c.bytes)?;
                }
            }
            _ => {}
        }
    }
    if let Some(data) = bits {
        emit(out, b"sBIT", &data)?;
    }
    if !palette.is_empty() {
        emit(out, b"PLTE", &palette)?;
    }
    if let Some(data) = &info.transparency {
        emit(out, b"tRNS", data)?;
    }
    if let Some(data) = bg {
        emit(out, b"bKGD", &data)?;
    }
    if !hist.is_empty() {
        hist.resize(palette.len() / 3 * 2, 0);
        emit(out, b"hIST", &hist)?;
    }
    encoder.write_idat(&mut *out)?;
    for c in after {
        out.write_all(&c.bytes)?;
    }
    emit(out, b"IEND", &[])?;
    Ok(true)
}

#[cfg(test)]
mod tests {
    use crate::{Level, Options, optimize, tests::decode};
    use std::io::Cursor;

    fn chunk(kind: &[u8; 4], data: &[u8]) -> Vec<u8> {
        let mut bytes = Vec::new();
        super::emit(&mut bytes, kind, data).unwrap();
        bytes
    }

    #[test]
    fn strip_compares_against_original_idat_and_preserves_display_metadata() {
        let mut pixels = b"P5\n128 64\n255\n".to_vec();
        pixels.extend((0..8192).map(|i| ((i % 128) * 3 + i / 128) as u8));
        let mut original = optimize(
            &pixels,
            Options {
                level: Level::High,
                ..Options::default()
            },
        )
        .unwrap();
        let phys = chunk(b"pHYs", &[0, 0, 11, 19, 0, 0, 11, 19, 1]);
        original.splice(33..33, phys.clone());
        let mut src = original.clone();
        src.splice(33..33, chunk(b"tEXt", b"Comment\0private"));
        let opts = Options {
            level: Level::Ultrafast,
            strip: true,
            ..Options::default()
        };
        let forced = optimize(
            &src,
            Options {
                force: true,
                ..opts
            },
        )
        .unwrap();
        assert!(forced.len() > original.len());
        assert!(forced.windows(phys.len()).any(|w| w == phys));
        assert_eq!(optimize(&src, opts).unwrap(), original);
        assert_eq!(
            optimize(
                &src,
                Options {
                    strip: false,
                    ..opts
                }
            )
            .unwrap(),
            src
        );
    }

    #[test]
    fn strip_rebuilds_exif_without_private_fields() {
        use exif::{Field, In, Tag, Value};
        let fields = [
            Field {
                tag: Tag::Orientation,
                ifd_num: In::PRIMARY,
                value: Value::Short(vec![6]),
            },
            Field {
                tag: Tag::Artist,
                ifd_num: In::PRIMARY,
                value: Value::Ascii(vec![b"private".to_vec()]),
            },
            Field {
                tag: Tag::XResolution,
                ifd_num: In::PRIMARY,
                value: Value::Rational(vec![(300, 1).into()]),
            },
        ];
        let mut w = exif::experimental::Writer::new();
        for f in &fields {
            w.push_field(f);
        }
        let mut exif = Cursor::new(Vec::new());
        w.write(&mut exif, true).unwrap();
        let mut png = optimize(b"P5\n1 1\n255\n\x80", Options::default()).unwrap();
        png.splice(33..33, chunk(b"eXIf", exif.get_ref()));
        let out = optimize(
            &png,
            Options {
                strip: true,
                force: true,
                ..Options::default()
            },
        )
        .unwrap();
        assert!(!out.windows(7).any(|w| w == b"private"));
        let parsed = exif::Reader::new()
            .read_from_container(&mut Cursor::new(out))
            .unwrap();
        assert_eq!(
            parsed
                .get_field(Tag::Orientation, In::PRIMARY)
                .unwrap()
                .value
                .get_uint(0),
            Some(6)
        );
        assert!(parsed.get_field(Tag::XResolution, In::PRIMARY).is_some());
    }

    #[test]
    fn indexed_background_and_transparency_survive_recompression() {
        let mut input = Vec::new();
        let mut encoder = png::Encoder::new(&mut input, 3, 1);
        encoder.set_color(png::ColorType::Indexed);
        encoder.set_palette(vec![255, 0, 0, 0, 0, 255, 0, 255, 0]);
        encoder.set_trns(vec![128, 255, 0]);
        encoder
            .write_header()
            .unwrap()
            .write_image_data(&[0, 1, 2])
            .unwrap();
        let offset = input.windows(4).position(|w| w == b"IDAT").unwrap() - 4;
        input.splice(
            offset..offset,
            chunk(b"bKGD", &[2])
                .into_iter()
                .chain(chunk(b"hIST", &[0, 1, 0, 2, 0, 3])),
        );
        let output = optimize(
            &input,
            Options {
                force: true,
                strip: true,
                level: Level::MaxEffort,
                ..Options::default()
            },
        )
        .unwrap();
        assert_eq!(decode(&output), decode(&input));
        assert_eq!(output[24], 2);
        let background = chunk(b"bKGD", &[0]);
        assert!(output.windows(background.len()).any(|w| w == background));
        assert!(!output.windows(4).any(|w| w == b"hIST"));
        let kept = optimize(
            &input,
            Options {
                force: true,
                level: Level::MaxEffort,
                ..Options::default()
            },
        )
        .unwrap();
        let histogram = chunk(b"hIST", &[0, 3, 0, 1, 0, 2]);
        assert!(kept.windows(histogram.len()).any(|w| w == histogram));
    }

    #[test]
    fn background_only_color_is_restored_in_a_free_palette_slot() {
        let mut input = Vec::new();
        let mut encoder = png::Encoder::new(&mut input, 3, 1);
        encoder.set_color(png::ColorType::Indexed);
        encoder.set_palette(vec![255, 0, 0, 0, 255, 0, 0, 0, 255, 11, 22, 33]);
        encoder
            .write_header()
            .unwrap()
            .write_image_data(&[0, 1, 2])
            .unwrap();
        let offset = input.windows(4).position(|w| w == b"IDAT").unwrap() - 4;
        input.splice(
            offset..offset,
            chunk(b"bKGD", &[3])
                .into_iter()
                .chain(chunk(b"hIST", &[0, 1, 0, 2, 0, 3, 0, 0])),
        );
        let output = optimize(
            &input,
            Options {
                force: true,
                level: Level::High,
                ..Options::default()
            },
        )
        .unwrap();
        assert_eq!(decode(&output), decode(&input));
        for expected in [
            chunk(b"PLTE", &[0, 255, 0, 255, 0, 0, 0, 0, 255, 11, 22, 33]),
            chunk(b"bKGD", &[3]),
            chunk(b"hIST", &[0, 2, 0, 1, 0, 3, 0, 0]),
        ] {
            assert!(output.windows(expected.len()).any(|w| w == expected));
        }
    }

    #[test]
    fn unrepresentable_background_keeps_original_idat_unless_forced() {
        let mut png = Vec::new();
        let mut encoder = png::Encoder::new(&mut png, 2, 1);
        encoder.set_color(png::ColorType::Rgb);
        encoder
            .write_header()
            .unwrap()
            .write_image_data(&[0, 0, 0, 255, 255, 255])
            .unwrap();
        png.splice(33..33, chunk(b"bKGD", &[0, 255, 0, 0, 0, 0]));
        let mut input = png.clone();
        input.splice(33..33, chunk(b"tEXt", b"Comment\0private"));
        let opts = Options {
            strip: true,
            ..Options::default()
        };
        let mut kept = Vec::new();
        let stats = crate::optimize_to_with_stats(&input, opts, &mut kept).unwrap();
        assert_eq!(kept, png);
        assert_eq!(stats.output, stats.input);
        let mut out = Vec::new();
        let error = crate::optimize_to(
            &input,
            Options {
                force: true,
                ..opts
            },
            &mut out,
        )
        .unwrap_err();
        assert!(error.to_string().contains("background"));
        assert!(out.is_empty());
    }

    #[test]
    fn background_and_significant_bits_follow_depth_and_channel_reduction() {
        let mut input = Vec::new();
        let mut encoder = png::Encoder::new(&mut input, 2, 1);
        encoder.set_color(png::ColorType::Rgba);
        encoder.set_depth(png::BitDepth::Sixteen);
        encoder
            .write_header()
            .unwrap()
            .write_image_data(&[
                0, 0, 0, 0, 0, 0, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255,
            ])
            .unwrap();
        input.splice(
            33..33,
            chunk(b"sBIT", &[12, 12, 12, 8])
                .into_iter()
                .chain(chunk(b"bKGD", &[255; 6])),
        );
        let out = optimize(
            &input,
            Options {
                force: true,
                strip: true,
                ..Options::default()
            },
        )
        .unwrap();
        assert_eq!(&out[24..26], &[1, 0]);
        for expected in [chunk(b"sBIT", &[1]), chunk(b"bKGD", &[0, 1])] {
            assert!(out.windows(expected.len()).any(|w| w == expected));
        }
        assert_eq!(decode(&out), [0, 255]);
    }
}
