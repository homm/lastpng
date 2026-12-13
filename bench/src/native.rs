use std::{
    ffi::{CStr, c_char},
    fs,
    os::unix::ffi::OsStrExt,
    path::Path,
};

use crate::{Prepared, ffi_result};

#[repr(C)]
pub struct BufferView {
    data: *const u8,
    size: usize,
}

impl BufferView {
    fn new(bytes: &[u8]) -> Self {
        Self {
            data: bytes.as_ptr(),
            size: bytes.len(),
        }
    }
}

#[repr(C)]
pub struct ImageView {
    width: u32,
    height: u32,
    depth: u32,
    color: u32,
    pixels: BufferView,
    palette: BufferView,
    transparency: BufferView,
    encoded: BufferView,
}

pub struct NativeSource {
    image: Prepared,
    encoded: Vec<u8>,
}

fn normalize(image: &mut Prepared, encoder: &str) -> bool {
    use png::{BitDepth, ColorType};
    if matches!(
        encoder,
        "png-zlib" | "png-ng" | "spng-miniz" | "spng-ng" | "zopflipng"
    ) {
        return true;
    }
    if encoder == "imagezero" && !matches!(image.source_color, ColorType::Rgb | ColorType::Rgba) {
        return false;
    }
    if !matches!(encoder, "jxl" | "jixel" | "fpnge") && image.frame.bit_depth == BitDepth::Sixteen {
        return false;
    }
    let sample = if image.frame.bit_depth == BitDepth::Sixteen {
        2
    } else {
        1
    };
    let channels = image.frame.color_type.samples();
    if matches!(
        image.frame.color_type,
        ColorType::Rgba | ColorType::GrayscaleAlpha
    ) && image
        .raw
        .chunks_exact(channels * sample)
        .all(|p| p[(channels - 1) * sample..].iter().all(|&v| v == 255))
    {
        let mut pixels = Vec::with_capacity(image.raw.len() / channels * (channels - 1));
        for pixel in image.raw.chunks_exact(channels * sample) {
            pixels.extend_from_slice(&pixel[..(channels - 1) * sample]);
        }
        image.raw = pixels;
        image.frame.color_type = match image.frame.color_type {
            ColorType::Rgba => ColorType::Rgb,
            ColorType::GrayscaleAlpha => ColorType::Grayscale,
            _ => unreachable!(),
        };
    }
    if matches!(encoder, "webp" | "qoi" | "fpng")
        && matches!(
            image.frame.color_type,
            ColorType::Grayscale | ColorType::GrayscaleAlpha
        )
    {
        let alpha = image.frame.color_type == ColorType::GrayscaleAlpha;
        let mut pixels = Vec::with_capacity(
            image.frame.width as usize * image.frame.height as usize * if alpha { 4 } else { 3 },
        );
        for pixel in image.raw.chunks_exact(if alpha { 2 } else { 1 }) {
            pixels.extend_from_slice(&[pixel[0], pixel[0], pixel[0]]);
            if alpha {
                pixels.push(pixel[1]);
            }
        }
        image.raw = pixels;
        image.frame.color_type = if alpha {
            ColorType::Rgba
        } else {
            ColorType::Rgb
        };
    }
    if encoder == "imagezero" && image.frame.color_type != ColorType::Rgb {
        return false;
    }
    if encoder == "fnbli"
        && !matches!(
            image.frame.color_type,
            ColorType::Rgb | ColorType::Grayscale
        )
    {
        return false;
    }
    if encoder == "jxl"
        && image.source_color == ColorType::Grayscale
        && (image.source_depth as u8) < 8
    {
        let max = (1u16 << image.source_depth as u8) - 1;
        for value in &mut image.raw {
            *value = (u16::from(*value) * max / 255) as u8;
        }
        image.frame.bit_depth = image.source_depth;
    }
    image.palette = None;
    image.trns = None;
    true
}

// The handle owns every buffer referenced by the view until free_native_source.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn prepare_native_source(
    encoder: *const c_char,
    path: *const c_char,
    owner: *mut *mut NativeSource,
    view: *mut ImageView,
    error: *mut u8,
    error_len: usize,
) -> i64 {
    unsafe {
        ffi_result(error, error_len, || {
            let encoder = CStr::from_ptr(encoder).to_str()?;
            let path = Path::new(std::ffi::OsStr::from_bytes(CStr::from_ptr(path).to_bytes()));
            let encoded = fs::read(path)?;
            let transformations = if matches!(
                encoder,
                "png-zlib" | "png-ng" | "spng-miniz" | "spng-ng" | "zopflipng"
            ) {
                png::Transformations::IDENTITY
            } else {
                png::Transformations::EXPAND
            };
            let mut image = crate::decode(&encoded, transformations)?;
            if encoder == "wll" {
                if image.frame.bit_depth != png::BitDepth::Eight {
                    return Ok(-2);
                }
                image.raw = crate::verify::rgba(&image.frame, image.raw)?.pixels;
                image.frame.color_type = png::ColorType::Rgba;
            } else if !normalize(&mut image, encoder) {
                return Ok(-2);
            }
            let source = Box::new(NativeSource {
                image,
                encoded: if encoder == "zopflipng" {
                    encoded
                } else {
                    Vec::new()
                },
            });
            *view = ImageView {
                width: source.image.frame.width,
                height: source.image.frame.height,
                depth: source.image.frame.bit_depth as u32,
                color: source.image.frame.color_type as u32,
                pixels: BufferView::new(&source.image.raw),
                palette: BufferView::new(source.image.palette.as_deref().unwrap_or_default()),
                transparency: BufferView::new(source.image.trns.as_deref().unwrap_or_default()),
                encoded: BufferView::new(&source.encoded),
            };
            *owner = Box::into_raw(source);
            Ok(0)
        })
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn free_native_source(source: *mut NativeSource) {
    unsafe {
        drop(Box::from_raw(source));
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn encode_jixel(
    preset: *const c_char,
    source: *const NativeSource,
    data: *mut *mut u8,
    size: *mut usize,
    error: *mut u8,
    error_len: usize,
) -> i64 {
    unsafe {
        ffi_result(error, error_len, || {
            let speed = match CStr::from_ptr(preset).to_str()? {
                "fast" => jixel::Speed::Fast,
                "medium" => jixel::Speed::Medium,
                "medium-slow" => jixel::Speed::MediumSlow,
                "slow" => jixel::Speed::Slow,
                "extra-slow" => jixel::Speed::ExtraSlow,
                _ => return Err("unknown jixel preset".into()),
            };
            let image = &(*source).image;
            let (w, h) = (image.frame.width as usize, image.frame.height as usize);
            let start = std::time::Instant::now();
            let config = jixel::EncodeConfig::default()
                .with_lossless(true)
                .with_num_threads(1)
                .with_speed(speed);
            let bytes = if image.frame.bit_depth == png::BitDepth::Sixteen {
                let samples: Vec<_> = image
                    .raw
                    .chunks_exact(2)
                    .map(|p| u16::from_be_bytes([p[0], p[1]]))
                    .collect();
                match image.frame.color_type {
                    png::ColorType::Grayscale => {
                        jixel::encode_image_gray_16bit(&samples, w, h, &config)
                    }
                    png::ColorType::GrayscaleAlpha => {
                        jixel::encode_image_gray_alpha_16bit(&samples, w, h, &config)
                    }
                    png::ColorType::Rgb => jixel::encode_image_16bit(&samples, w, h, &config),
                    png::ColorType::Rgba => {
                        jixel::encode_image_with_alpha_16bit(&samples, w, h, &config)
                    }
                    _ => unreachable!(),
                }
            } else {
                match image.frame.color_type {
                    png::ColorType::Grayscale => {
                        jixel::encode_image_gray(&image.raw, w, h, &config)
                    }
                    png::ColorType::GrayscaleAlpha => {
                        jixel::encode_image_gray_alpha(&image.raw, w, h, &config)
                    }
                    png::ColorType::Rgb => jixel::encode_image(&image.raw, w, h, &config),
                    png::ColorType::Rgba => {
                        jixel::encode_image_with_alpha(&image.raw, w, h, &config)
                    }
                    _ => unreachable!(),
                }
            }?;
            let ns = start.elapsed().as_nanos().try_into()?;
            let bytes = bytes.into_boxed_slice();
            *size = bytes.len();
            *data = Box::into_raw(bytes) as *mut u8;
            Ok(ns)
        })
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn reference_image(
    reference: *const crate::verify::Rgba,
    view: *mut ImageView,
) {
    let image = unsafe { &*reference };
    unsafe {
        *view = ImageView {
            width: image.width,
            height: image.height,
            depth: (image.depth * 8) as u32,
            color: 6,
            pixels: BufferView::new(&image.pixels),
            palette: BufferView::new(&[]),
            transparency: BufferView::new(&[]),
            encoded: BufferView::new(&[]),
        };
    }
}
