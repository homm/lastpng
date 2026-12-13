use std::{ffi::c_char, slice, time::Instant};

use crate::Result;

pub struct Rgba {
    pub(crate) width: u32,
    pub(crate) height: u32,
    pub(crate) depth: usize,
    pub(crate) pixels: Vec<u8>,
}

pub(super) fn decode(bytes: &[u8]) -> Result<Rgba> {
    let image = crate::decode(bytes, png::Transformations::EXPAND)?;
    rgba(&image.frame, image.raw)
}

pub(crate) fn rgba(frame: &png::OutputInfo, raw: Vec<u8>) -> Result<Rgba> {
    let sample = if frame.bit_depth == png::BitDepth::Sixteen {
        2
    } else {
        1
    };
    let pixels = if frame.color_type == png::ColorType::Rgba {
        raw
    } else {
        let mut rgba = vec![0; frame.width as usize * frame.height as usize * 4 * sample];
        match (frame.color_type, sample) {
            (png::ColorType::Rgb, 1) => {
                for (p, q) in raw.chunks_exact(3).zip(rgba.chunks_exact_mut(4)) {
                    q.copy_from_slice(&[p[0], p[1], p[2], 255]);
                }
            }
            (png::ColorType::Grayscale, 1) => {
                for (&p, q) in raw.iter().zip(rgba.chunks_exact_mut(4)) {
                    q.copy_from_slice(&[p, p, p, 255]);
                }
            }
            (png::ColorType::GrayscaleAlpha, 1) => {
                for (p, q) in raw.chunks_exact(2).zip(rgba.chunks_exact_mut(4)) {
                    q.copy_from_slice(&[p[0], p[0], p[0], p[1]]);
                }
            }
            (png::ColorType::Rgb, 2) => {
                for (p, q) in raw.chunks_exact(6).zip(rgba.chunks_exact_mut(8)) {
                    q[..6].copy_from_slice(p);
                    q[6..].fill(255);
                }
            }
            (png::ColorType::Grayscale, 2) => {
                for (p, q) in raw.chunks_exact(2).zip(rgba.chunks_exact_mut(8)) {
                    q.copy_from_slice(&[p[0], p[1], p[0], p[1], p[0], p[1], 255, 255]);
                }
            }
            (png::ColorType::GrayscaleAlpha, 2) => {
                for (p, q) in raw.chunks_exact(4).zip(rgba.chunks_exact_mut(8)) {
                    q.copy_from_slice(&[p[0], p[1], p[0], p[1], p[0], p[1], p[2], p[3]]);
                }
            }
            _ => return Err("unexpected decoded color type".into()),
        }
        rgba
    };
    Ok(Rgba {
        width: frame.width,
        height: frame.height,
        depth: sample,
        pixels,
    })
}

pub(super) fn compare(expected: &Rgba, bytes: &[u8]) -> Result<i64> {
    let start = Instant::now();
    let actual = decode(bytes)?;
    let ns = start.elapsed().as_nanos().try_into()?;
    if (actual.width, actual.height) != (expected.width, expected.height) {
        return Err("image dimensions differ".into());
    }
    if actual.depth == expected.depth {
        if actual.pixels == expected.pixels {
            return Ok(ns);
        }
        let alpha = 3 * actual.depth;
        for (a, e) in actual
            .pixels
            .chunks_exact(4 * actual.depth)
            .zip(expected.pixels.chunks_exact(4 * expected.depth))
        {
            if a[alpha..] != e[alpha..]
                || (e[alpha..].iter().any(|&v| v != 0) && a[..alpha] != e[..alpha])
            {
                return Err("image pixels differ".into());
            }
        }
    } else {
        let (wide, narrow) = if actual.depth == 2 {
            (&actual, expected)
        } else {
            (expected, &actual)
        };
        for (a, b) in wide
            .pixels
            .chunks_exact(8)
            .zip(narrow.pixels.chunks_exact(4))
        {
            if a[6] != b[3]
                || a[7] != b[3]
                || (b[3] != 0 && (0..3).any(|c| a[2 * c] != b[c] || a[2 * c + 1] != b[c]))
            {
                return Err("image pixels differ".into());
            }
        }
    }
    Ok(ns)
}

unsafe fn read_reference(source: *const c_char) -> Result<Rgba> {
    use std::os::unix::ffi::OsStrExt;
    let path = unsafe { std::ffi::CStr::from_ptr(source) };
    decode(&std::fs::read(std::ffi::OsStr::from_bytes(
        path.to_bytes(),
    ))?)
}

// The source is a NUL-terminated path. References belong to one worker.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn prepare_reference(source: *const c_char) -> *mut Rgba {
    let result = std::panic::catch_unwind(|| unsafe { read_reference(source) });
    match result {
        Ok(Ok(image)) => Box::into_raw(Box::new(image)),
        _ => std::ptr::null_mut(),
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn free_reference(reference: *mut Rgba) {
    unsafe { drop(Box::from_raw(reference)) };
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn verify_reference(
    reference: *const Rgba,
    data: *const u8,
    size: usize,
) -> i64 {
    std::panic::catch_unwind(|| unsafe { compare(&*reference, slice::from_raw_parts(data, size)) })
        .ok()
        .and_then(|result| result.ok())
        .unwrap_or(-1)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn verify_png_bytes(
    source: *const c_char,
    data: *const u8,
    size: usize,
) -> i64 {
    std::panic::catch_unwind(|| unsafe {
        compare(&read_reference(source)?, slice::from_raw_parts(data, size))
    })
    .ok()
    .and_then(|result| result.ok())
    .unwrap_or(-1)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn image(depth: png::BitDepth, color: png::ColorType, samples: &[u8]) -> Vec<u8> {
        let mut data = Vec::new();
        let mut encoder = png::Encoder::new(&mut data, 1, 1);
        encoder.set_color(color);
        encoder.set_depth(depth);
        let mut writer = encoder.write_header().unwrap();
        writer.write_image_data(samples).unwrap();
        writer.finish().unwrap();
        data
    }

    #[test]
    fn oxipng_zopfli_preserves_pixels_at_every_preset() {
        for (depth, color, samples) in [
            (png::BitDepth::Eight, png::ColorType::Rgb, &[17, 34, 51][..]),
            (
                png::BitDepth::Eight,
                png::ColorType::Rgba,
                &[17, 34, 51, 128][..],
            ),
            (
                png::BitDepth::Sixteen,
                png::ColorType::Rgba,
                &[17, 18, 34, 35, 51, 52, 128, 129][..],
            ),
            (png::BitDepth::One, png::ColorType::Grayscale, &[128][..]),
        ] {
            let input = image(depth, color, samples);
            let reference = decode(&input).unwrap();
            for preset in 0..=6 {
                let mut prepared = crate::decode(&input, png::Transformations::IDENTITY).unwrap();
                let (_, output) =
                    crate::encode("oxipng-zopfli", &preset.to_string(), &mut prepared).unwrap();
                compare(&reference, &output).unwrap();
            }
        }
    }

    #[test]
    fn mixed_depth_preserves_low_bytes_and_alpha() {
        let eight = image(
            png::BitDepth::Eight,
            png::ColorType::Rgba,
            &[17, 34, 51, 255],
        );
        let samples = [17, 17, 34, 34, 51, 51, 255, 255];
        let sixteen = image(png::BitDepth::Sixteen, png::ColorType::Rgba, &samples);
        assert!(compare(&decode(&eight).unwrap(), &sixteen).is_ok());
        assert!(compare(&decode(&sixteen).unwrap(), &eight).is_ok());
        for channel in [1, 3, 5, 7] {
            let mut changed = samples;
            changed[channel] -= 1;
            let png = image(png::BitDepth::Sixteen, png::ColorType::Rgba, &changed);
            assert!(compare(&decode(&eight).unwrap(), &png).is_err());
            assert!(compare(&decode(&png).unwrap(), &eight).is_err());
            assert!(compare(&decode(&sixteen).unwrap(), &png).is_err());
        }
    }

    #[test]
    fn hidden_rgb_can_change_but_visible_rgb_cannot() {
        for alpha in [0, 1, 128, 255] {
            let source = image(
                png::BitDepth::Eight,
                png::ColorType::Rgba,
                &[1, 2, 3, alpha],
            );
            let changed = image(
                png::BitDepth::Eight,
                png::ColorType::Rgba,
                &[3, 2, 1, alpha],
            );
            assert_eq!(
                compare(&decode(&source).unwrap(), &changed).is_ok(),
                alpha == 0
            );
        }
        let source = image(
            png::BitDepth::Sixteen,
            png::ColorType::Rgba,
            &[0, 1, 0, 2, 0, 3, 0, 0],
        );
        let changed = image(png::BitDepth::Eight, png::ColorType::Rgba, &[9, 8, 7, 0]);
        assert!(compare(&decode(&source).unwrap(), &changed).is_ok());
        assert!(compare(&decode(&changed).unwrap(), &source).is_ok());
    }

    #[test]
    fn grayscale_expansion_is_exact_and_truncation_fails() {
        let gray = image(
            png::BitDepth::Sixteen,
            png::ColorType::Grayscale,
            &[0x12, 0x34],
        );
        let rgba = image(
            png::BitDepth::Sixteen,
            png::ColorType::Rgba,
            &[0x12, 0x34, 0x12, 0x34, 0x12, 0x34, 255, 255],
        );
        assert!(compare(&decode(&gray).unwrap(), &rgba).is_ok());
        assert!(compare(&decode(&gray).unwrap(), &rgba[..rgba.len() - 12]).is_err());
    }
}
