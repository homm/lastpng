use super::{BitDepth, ColorType, PixelFormat, PixelLayout, Result};
use std::borrow::Cow;

pub struct Image<'a> {
    pub width: u32,
    pub height: u32,
    pub format: PixelFormat<'static>,
    pub data: Cow<'a, [u8]>,
}

// Consume exactly one delimiter before the raster: whitespace and '#' are valid pixels.
fn token<'a>(data: &mut &'a [u8]) -> Result<&'a str> {
    loop {
        *data = data.trim_ascii_start();
        if data.first() != Some(&b'#') {
            break;
        }
        let end = data
            .iter()
            .position(|&b| b == b'\n')
            .ok_or("unterminated PNM comment")?;
        *data = &data[end + 1..];
    }
    let end = data
        .iter()
        .position(u8::is_ascii_whitespace)
        .ok_or("incomplete PNM header")?;
    let word = &data[..end];
    let sep = if data[end..].starts_with(b"\r\n") {
        2
    } else {
        1
    };
    *data = &data[end + sep..];
    Ok(std::str::from_utf8(word)?)
}

pub fn read(mut data: &[u8]) -> Result<Image<'_>> {
    let magic = token(&mut data)?;
    let (width, height, channels, max) = match magic {
        "P4" | "P5" | "P6" => {
            let w = token(&mut data)?.parse::<u32>()?;
            let h = token(&mut data)?.parse::<u32>()?;
            let max = if magic == "P4" {
                1
            } else {
                token(&mut data)?.parse::<u16>()?
            };
            (w, h, if magic == "P6" { 3 } else { 1 }, max)
        }
        "P7" => {
            let (mut w, mut h, mut depth, mut max) = (0, 0, 0, 0);
            let mut tuple = None;
            loop {
                match token(&mut data)? {
                    "WIDTH" => w = token(&mut data)?.parse()?,
                    "HEIGHT" => h = token(&mut data)?.parse()?,
                    "DEPTH" => depth = token(&mut data)?.parse()?,
                    "MAXVAL" => max = token(&mut data)?.parse()?,
                    "TUPLTYPE" => {
                        tuple = Some(match token(&mut data)? {
                            "BLACKANDWHITE" | "GRAYSCALE" => 1,
                            "BLACKANDWHITE_ALPHA" | "GRAYSCALE_ALPHA" => 2,
                            "RGB" => 3,
                            "RGB_ALPHA" => 4,
                            _ => return Err("unsupported PAM tuple type".into()),
                        })
                    }
                    "ENDHDR" => break,
                    _ => return Err("invalid PAM header".into()),
                }
            }
            if tuple.is_some_and(|n| n != depth) {
                return Err("PAM tuple type disagrees with depth".into());
            }
            (w, h, depth, max)
        }
        _ => return Err("expected PNG or binary PBM, PGM, PPM or PAM".into()),
    };
    if width == 0 || height == 0 || max == 0 {
        return Err("invalid Netpbm dimensions or maximum".into());
    }
    let color = match channels {
        1 => ColorType::Grayscale,
        2 => ColorType::GrayscaleAlpha,
        3 => ColorType::Rgb,
        4 => ColorType::Rgba,
        _ => return Err("unsupported PAM depth".into()),
    };
    let depth = if magic == "P4" {
        BitDepth::One
    } else if max < 256 {
        BitDepth::Eight
    } else {
        BitDepth::Sixteen
    };
    let stride = (u64::from(width) * color.samples() as u64 * depth as u64).div_ceil(8);
    if stride.checked_mul(u64::from(height)) != Some(data.len() as u64) {
        return Err("Netpbm raster length does not match header".into());
    }
    let mut data = Cow::Borrowed(data);
    if magic == "P4" {
        for b in data.to_mut() {
            *b = !*b;
        }
    } else if max != 255 && max != 65535 {
        let max = u32::from(max);
        let scale = |v: u32, limit: u32| -> Result<u32> {
            if v > max {
                return Err("sample exceeds MAXVAL".into());
            }
            Ok((v * limit + max / 2) / max)
        };
        if max < 256 {
            for b in data.to_mut() {
                *b = scale(u32::from(*b), 255)? as u8;
            }
        } else {
            for b in data.to_mut().as_chunks_mut::<2>().0 {
                *b = (scale(u16::from_be_bytes(*b) as u32, 65535)? as u16).to_be_bytes();
            }
        }
    }
    Ok(Image {
        width,
        height,
        format: PixelFormat::new(color, depth, PixelLayout::Packed),
        data,
    })
}

#[cfg(test)]
mod tests {
    use crate::{Options, optimize, tests::decode};

    #[test]
    fn netpbm_samples_and_binary_delimiters() {
        for (source,expected) in [
        (&b"P4\n# comment\n3 2\n\x80\x60"[..], &[0,255,255,255,0,0][..]),
        (b"P5\n2 1\n255\n\n#", &[10,35]),
        (b"P6\n1 1\n15\n\x00\x03\x0f", &[0,51,255]),
        (b"P5\n1 1\n65535\n\x12\x34", &[18,52]),
        (b"P7\nWIDTH 1\nHEIGHT 1\nDEPTH 4\nMAXVAL 255\nTUPLTYPE RGB_ALPHA\nENDHDR\n\x01\x02\x03\x04", &[1,2,3,4]),
    ] {
        assert_eq!(decode(&optimize(source,Options::default()).unwrap()),expected);
    }
        for bad in [
            &b"P5\n1 1\n255\n"[..],
            b"P5\n1 1\n7\n\x08",
            b"P6\n0 1\n255\n",
            b"P7\nDEPTH 4\n",
        ] {
            assert!(optimize(bad, Options::default()).is_err());
        }
    }
}
