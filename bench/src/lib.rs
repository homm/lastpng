use std::{
    error::Error,
    ffi::{CStr, OsStr, c_char, c_int, c_uint, c_ulong, c_void},
    fs,
    io::Cursor,
    os::unix::ffi::OsStrExt,
    path::Path,
    time::Instant,
};

type Result<T> = std::result::Result<T, Box<dyn Error>>;

mod native;
mod queue;
mod verify;

#[repr(C)]
pub struct CpuSample {
    iterations: u64,
    elapsed_ns: u64,
}

// Keep this workload independent of the encoders. Change its version in
// benchmark.py if the input or the work per iteration changes.
#[unsafe(no_mangle)]
pub extern "C" fn measure_cpu(seconds: f64) -> CpuSample {
    let mut data = vec![0u8; 128 * 1024];
    let mut seed = 1u32;
    for i in 0..data.len() {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        data[i] = match (i / 4096) % 4 {
            0 => (seed >> 24) as u8,
            1 if i % 37 != 0 => data[i - 4096],
            2 => (i / 32) as u8,
            _ => (seed >> 29) as u8,
        };
    }
    let mut heads = vec![u32::MAX; 32768];
    let mut iterations = 0;
    let start = Instant::now();
    loop {
        heads.fill(u32::MAX);
        let mut counts = [0u32; 512];
        let mut i = 0;
        while i + 2 < data.len() {
            let word = u32::from_le_bytes([data[i], data[i + 1], data[i + 2], 0]);
            let key = (word.wrapping_mul(0x1e35a7bd) >> 17) as usize;
            let prev = heads[key] as usize;
            heads[key] = i as u32;
            let mut len = 0;
            if i.wrapping_sub(prev) <= 32768 {
                let limit = (data.len() - i).min(258);
                while len < limit && data[prev + len] == data[i + len] {
                    len += 1;
                }
            }
            if len >= 3 {
                counts[256 + len - 3] += 1;
                i += len;
            } else {
                counts[data[i] as usize] += 1;
                i += 1;
            }
        }
        std::hint::black_box(&counts);
        iterations += 1;
        let elapsed = start.elapsed();
        if elapsed.as_secs_f64() >= seconds {
            return CpuSample {
                iterations,
                elapsed_ns: elapsed.as_nanos() as u64,
            };
        }
    }
}

fn chunks<'a>(png: &'a [u8], name: &'static [u8; 4]) -> impl Iterator<Item = &'a [u8]> {
    let mut png = png.get(8..).unwrap_or_default();
    std::iter::from_fn(move || {
        loop {
            let n = u32::from_be_bytes(*png.first_chunk()?) as usize;
            let chunk = png.get(..n + 12)?;
            png = &png[chunk.len()..];
            if &chunk[4..8] == name {
                return Some(&chunk[8..8 + n]);
            }
        }
    })
}

pub struct Prepared {
    frame: png::OutputInfo,
    raw: Vec<u8>,
    palette: Option<Vec<u8>>,
    trns: Option<Vec<u8>>,
    source_color: png::ColorType,
    source_depth: png::BitDepth,
}

fn prepare(source: &Path) -> Result<Prepared> {
    let input = fs::read(source)?;
    decode(&input, png::Transformations::IDENTITY)
}

fn decode(input: &[u8], transformations: png::Transformations) -> Result<Prepared> {
    let mut decoder = png::Decoder::new(Cursor::new(&input));
    decoder.set_limits(png::Limits { bytes: 512 << 20 });
    decoder.set_transformations(transformations);
    let mut reader = decoder.read_info()?;
    let source_color = reader.info().color_type;
    let source_depth = reader.info().bit_depth;
    let mut raw = vec![0; reader.output_buffer_size().ok_or("invalid dimensions")?];
    let frame = reader.next_frame(&mut raw)?;
    reader.finish()?;
    raw.truncate(frame.buffer_size());
    Ok(Prepared {
        frame,
        raw,
        palette: chunks(input, b"PLTE").next().map(<[u8]>::to_vec),
        // Preserve the wire representation of tRNS, including 16-bit keys for low-depth inputs.
        trns: chunks(input, b"tRNS").next().map(<[u8]>::to_vec),
        source_color,
        source_depth,
    })
}

thread_local! {
    static ENCODE_CPU_NS: std::cell::Cell<i64> = const { std::cell::Cell::new(-1) };
}

#[unsafe(no_mangle)]
pub extern "C" fn last_encode_cpu_ns() -> i64 {
    ENCODE_CPU_NS.get()
}

fn thread_cpu_ns() -> Result<i64> {
    let mut time = libc::timespec {
        tv_sec: 0,
        tv_nsec: 0,
    };
    // SAFETY: time is a writable timespec for the duration of the call.
    if unsafe { libc::clock_gettime(libc::CLOCK_THREAD_CPUTIME_ID, &mut time) } != 0 {
        return Err(std::io::Error::last_os_error().into());
    }
    Ok(time.tv_sec * 1_000_000_000 + time.tv_nsec)
}

fn finish_encode(start: Instant, cpu_start: i64) -> Result<i64> {
    let elapsed = start.elapsed();
    ENCODE_CPU_NS.set(thread_cpu_ns()? - cpu_start);
    Ok(elapsed.as_nanos().try_into()?)
}

fn encode(encoder: &str, preset: &str, image: &mut Prepared) -> Result<(i64, Vec<u8>)> {
    let frame = &image.frame;
    let raw = &image.raw;
    let (w, h) = (frame.width, frame.height);
    let palette = image.palette.as_deref();
    let trns = image.trns.as_deref();
    let output;
    let elapsed;
    let cpu_start;
    match encoder {
        "lastpng" => {
            let level = match preset {
                "1" => lastpng::Level::Ultrafast,
                "2" => lastpng::Level::Fast,
                "3" => lastpng::Level::Balance,
                "4" => lastpng::Level::High,
                "5" => lastpng::Level::Extra,
                "6" => lastpng::Level::MaxEffort,
                _ => return Err("unknown LastPNG level".into()),
            };
            cpu_start = thread_cpu_ns()?;
            let start = Instant::now();
            let mut png = Vec::new();
            lastpng::Encoder::from_buffer(
                w,
                h,
                lastpng::PixelFormat {
                    color: lastpng::ColorType::from_u8(frame.color_type as u8).unwrap(),
                    depth: lastpng::BitDepth::from_u8(frame.bit_depth as u8).unwrap(),
                    layout: lastpng::PixelLayout::Packed,
                    palette,
                    transparency: trns,
                },
                raw,
                level,
            )?
            .write_png(&mut png)?;
            output = png;
            elapsed = finish_encode(start, cpu_start)?;
        }
        "rust-png" => {
            cpu_start = thread_cpu_ns()?;
            let start = Instant::now();
            let mut buf = Vec::new();
            let mut enc = png::Encoder::new(&mut buf, w, h);
            enc.set_color(frame.color_type);
            enc.set_depth(frame.bit_depth);
            match preset {
                "fastest" => enc.set_compression(png::Compression::Fastest),
                "fast" => enc.set_compression(png::Compression::Fast),
                "balanced" => enc.set_compression(png::Compression::Balanced),
                "high" => enc.set_compression(png::Compression::High),
                "1" | "2" | "3" | "4" | "5" | "7" | "8" => {
                    enc.set_deflate_compression(png::DeflateCompression::Level(preset.parse()?));
                }
                _ => return Err("unknown png preset".into()),
            }
            if let Some(p) = palette {
                enc.set_palette(p);
            }
            if let Some(t) = trns {
                enc.set_trns(t);
            }
            let mut writer = enc.write_header()?;
            writer.write_image_data(raw)?;
            writer.finish()?;
            elapsed = finish_encode(start, cpu_start)?;
            output = buf;
        }
        "oxipng" | "oxipng-zopfli" => {
            let mut opts = oxipng::Options::from_preset(preset.parse()?);
            opts.optimize_alpha = true;
            if encoder == "oxipng-zopfli" {
                opts.deflater = oxipng::Deflater::Zopfli(oxipng::ZopfliOptions::default());
            }
            let depth = oxipng::BitDepth::try_from(frame.bit_depth as u8)?;
            cpu_start = thread_cpu_ns()?;
            let start = Instant::now();
            let key = |bytes: &[u8], at| u16::from_be_bytes([bytes[at], bytes[at + 1]]);
            let color = match frame.color_type {
                png::ColorType::Grayscale => oxipng::ColorType::Grayscale {
                    transparent_shade: trns.map(|t| key(t, 0)),
                },
                png::ColorType::Rgb => oxipng::ColorType::RGB {
                    transparent_color: trns
                        .map(|t| oxipng::RGB16::new(key(t, 0), key(t, 2), key(t, 4))),
                },
                png::ColorType::Indexed => oxipng::ColorType::Indexed {
                    palette: palette
                        .ok_or("missing palette")?
                        .chunks_exact(3)
                        .enumerate()
                        .map(|(i, p)| {
                            oxipng::RGBA8::new(
                                p[0],
                                p[1],
                                p[2],
                                trns.and_then(|t| t.get(i)).copied().unwrap_or(255),
                            )
                        })
                        .collect(),
                },
                png::ColorType::GrayscaleAlpha => oxipng::ColorType::GrayscaleAlpha,
                png::ColorType::Rgba => oxipng::ColorType::RGBA,
            };
            output = oxipng::RawImage::new(w, h, color, depth, std::mem::take(&mut image.raw))?
                .create_optimized_png(&opts)?;
            elapsed = finish_encode(start, cpu_start)?;
        }
        _ => return Err("unknown encoder".into()),
    }
    Ok((elapsed, output))
}

// All public C calls that can fail use the same error convention.
unsafe fn ffi_result(
    error: *mut u8,
    error_len: usize,
    operation: impl FnOnce() -> Result<i64>,
) -> i64 {
    let message = match std::panic::catch_unwind(std::panic::AssertUnwindSafe(operation)) {
        Ok(Ok(value)) => return value,
        Ok(Err(err)) => err.to_string(),
        Err(_) => String::from("Rust PNG adapter panicked"),
    };
    let buffer = unsafe { std::slice::from_raw_parts_mut(error, error_len) };
    let n = message.len().min(buffer.len() - 1);
    buffer[..n].copy_from_slice(&message.as_bytes()[..n]);
    buffer[n] = 0;
    -1
}

unsafe fn read_source(source: *const c_char) -> Result<Prepared> {
    prepare(Path::new(OsStr::from_bytes(
        unsafe { CStr::from_ptr(source) }.to_bytes(),
    )))
}

// Safety for the exports below: C strings must be terminated, output slots
// writable, and the error buffer nonempty. Handles belong to one worker.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn encoder_version(encoder: *const c_char) -> *const c_char {
    match unsafe { CStr::from_ptr(encoder) }.to_bytes() {
        b"rust-png" => concat!(env!("BENCH_PNG_VERSION"), "\0").as_ptr().cast(),
        b"oxipng" | b"oxipng-zopfli" => concat!(env!("BENCH_OXIPNG_VERSION"), "\0").as_ptr().cast(),
        b"lastpng" => concat!(env!("BENCH_LASTPNG_VERSION"), "\0").as_ptr().cast(),
        b"jixel" => concat!(env!("BENCH_JIXEL_VERSION"), "\0").as_ptr().cast(),
        _ => std::ptr::null(),
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn encode_png(
    encoder: *const c_char,
    preset: *const c_char,
    source: *const c_char,
    dest: *const c_char,
    error: *mut u8,
    error_len: usize,
) -> i64 {
    unsafe {
        ffi_result(error, error_len, || {
            let (ns, bytes) = encode(
                CStr::from_ptr(encoder).to_str()?,
                CStr::from_ptr(preset).to_str()?,
                &mut read_source(source)?,
            )?;
            fs::write(
                Path::new(OsStr::from_bytes(CStr::from_ptr(dest).to_bytes())),
                bytes,
            )?;
            Ok(ns)
        })
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn prepare_png(
    source: *const c_char,
    result: *mut *mut Prepared,
    error: *mut u8,
    error_len: usize,
) -> i64 {
    unsafe {
        ffi_result(error, error_len, || {
            *result = Box::into_raw(Box::new(read_source(source)?));
            Ok(0)
        })
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn free_source(source: *mut Prepared) {
    unsafe { drop(Box::from_raw(source)) }
}

unsafe fn encode_buffer(
    encoder: *const c_char,
    preset: *const c_char,
    source: &mut Prepared,
    data: *mut *mut u8,
    size: *mut usize,
) -> Result<i64> {
    let (ns, bytes) = unsafe {
        encode(
            CStr::from_ptr(encoder).to_str()?,
            CStr::from_ptr(preset).to_str()?,
            source,
        )?
    };
    let bytes = bytes.into_boxed_slice();
    unsafe {
        *size = bytes.len();
        *data = Box::into_raw(bytes) as *mut u8;
    }
    Ok(ns)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn encode_prepared_png(
    encoder: *const c_char,
    preset: *const c_char,
    source: *mut Prepared,
    data: *mut *mut u8,
    size: *mut usize,
    error: *mut u8,
    error_len: usize,
) -> i64 {
    unsafe {
        ffi_result(error, error_len, || {
            if matches!(
                CStr::from_ptr(encoder).to_bytes(),
                b"oxipng" | b"oxipng-zopfli"
            ) {
                return Err("OxiPNG requires an owned pixel buffer".into());
            }
            encode_buffer(encoder, preset, &mut *source, data, size)
        })
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn encode_png_bytes(
    encoder: *const c_char,
    preset: *const c_char,
    source: *const c_char,
    data: *mut *mut u8,
    size: *mut usize,
    error: *mut u8,
    error_len: usize,
) -> i64 {
    unsafe {
        ffi_result(error, error_len, || {
            encode_buffer(encoder, preset, &mut read_source(source)?, data, size)
        })
    }
}

/// # Safety
/// Pass the pointer and size from a successful memory encode exactly once.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn free_png(data: *mut u8, size: usize) {
    unsafe {
        drop(Box::from_raw(std::ptr::slice_from_raw_parts_mut(
            data, size,
        )))
    }
}

// z_stream from zlib-ng's public zlib.h with ZLIB_COMPAT enabled.
#[repr(C)]
#[derive(Default)]
struct ZStream {
    next_in: *const u8,
    avail_in: u32,
    total_in: c_ulong,
    next_out: *mut u8,
    avail_out: u32,
    total_out: c_ulong,
    msg: *const c_char,
    state: *mut c_void,
    zalloc: Option<unsafe extern "C" fn(*mut c_void, c_uint, c_uint) -> *mut c_void>,
    zfree: Option<unsafe extern "C" fn(*mut c_void, *mut c_void)>,
    opaque: *mut c_void,
    data_type: c_int,
    adler: c_ulong,
    reserved: c_ulong,
}

unsafe extern "C" {
    #[link_name = "bench_zlibVersion"]
    fn zlibVersion() -> *const c_char;
    #[link_name = "bench_inflateInit_"]
    fn inflateInit_(stream: *mut ZStream, version: *const c_char, size: c_int) -> c_int;
    #[link_name = "bench_inflate"]
    fn inflate(stream: *mut ZStream, flush: c_int) -> c_int;
    #[link_name = "bench_inflateEnd"]
    fn inflateEnd(stream: *mut ZStream) -> c_int;
    #[link_name = "bench_compressBound"]
    fn compressBound(len: libc::c_ulong) -> libc::c_ulong;
    #[link_name = "bench_compress2"]
    fn compress2(
        dst: *mut u8,
        size: *mut libc::c_ulong,
        src: *const u8,
        len: libc::c_ulong,
        level: libc::c_int,
    ) -> libc::c_int;
}

fn inflate_parts<'a>(parts: impl IntoIterator<Item = &'a [u8]>, output: &mut [u8]) -> bool {
    const Z_OK: c_int = 0;
    const Z_STREAM_END: c_int = 1;
    const Z_NO_FLUSH: c_int = 0;

    let Ok(available) = u32::try_from(output.len()) else {
        return false;
    };
    let mut stream = ZStream::default();
    // SAFETY: The default stream requests zlib's allocators. Its address stays
    // fixed until inflateEnd, and inflateInit_ checks the stream size.
    if unsafe { inflateInit_(&mut stream, zlibVersion(), size_of::<ZStream>() as c_int) } != Z_OK {
        return false;
    }
    stream.next_out = output.as_mut_ptr();
    stream.avail_out = available;
    let mut overflow = 0u8;
    let mut status = Z_OK;
    for part in parts {
        if part.is_empty() || status == Z_STREAM_END {
            continue;
        }
        let Ok(size) = u32::try_from(part.len()) else {
            break;
        };
        stream.next_in = part.as_ptr();
        stream.avail_in = size;
        // The checksum may start in a new IDAT after the last output byte.
        if stream.avail_out == 0 {
            stream.next_out = &raw mut overflow;
            stream.avail_out = 1;
        }
        // SAFETY: Input and output pointers cover the advertised byte counts.
        // Both buffers and the overflow byte remain live throughout inflation.
        status = unsafe { inflate(&mut stream, Z_NO_FLUSH) };
        if status == Z_STREAM_END {
            continue;
        }
        if status != Z_OK || stream.avail_in != 0 || stream.total_out > available.into() {
            break;
        }
    }
    // SAFETY: Every successfully initialized stream is released once.
    unsafe { inflateEnd(&mut stream) };
    status == Z_STREAM_END && stream.total_out == available.into()
}

fn compress_filters(filters: &[u8]) -> Result<Vec<u8>> {
    let len = filters.len() as libc::c_ulong;
    // SAFETY: compressBound takes only the input length. Both slices remain valid
    // for compress2, which writes at most the supplied destination size.
    unsafe {
        let mut size = compressBound(len);
        let mut compressed = vec![0; size as usize];
        if compress2(compressed.as_mut_ptr(), &mut size, filters.as_ptr(), len, 5) != 0 {
            return Err("zlib-ng filter compression failed".into());
        }
        compressed.truncate(size as usize);
        Ok(compressed)
    }
}

// The destination has the exact filtered byte count implied by IHDR and Adam7.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn inflate_idat(
    src: *const u8,
    size: usize,
    dst: *mut u8,
    len: usize,
) -> bool {
    unsafe {
        let part = std::slice::from_raw_parts(src, size);
        inflate_parts([part], std::slice::from_raw_parts_mut(dst, len))
    }
}

#[cfg(test)]
mod tests {
    use super::inflate_idat;

    #[test]
    fn idat_inflate_checks_checksum_and_exact_output_length() {
        let mut input = [
            120, 156, 243, 72, 205, 201, 201, 215, 81, 168, 202, 201, 76, 82, 4, 0, 27, 101, 4, 19,
        ];
        let mut output = [0; 13];
        unsafe {
            assert!(inflate_idat(
                input.as_ptr(),
                input.len(),
                output.as_mut_ptr(),
                12
            ));
            assert_eq!(&output[..12], b"Hello, zlib!");
            for split in 0..=input.len() {
                let parts = [&input[..split], &[], &input[split..]];
                output.fill(0);
                assert!(
                    super::inflate_parts(parts, &mut output[..12]),
                    "IDAT split at {split}"
                );
                assert_eq!(&output[..12], b"Hello, zlib!");
            }
            for len in [11, 13] {
                assert!(!inflate_idat(
                    input.as_ptr(),
                    input.len(),
                    output.as_mut_ptr(),
                    len
                ));
            }
            assert!(!inflate_idat(
                input.as_ptr(),
                input.len() - 1,
                output.as_mut_ptr(),
                12
            ));
            input[19] ^= 1;
            assert!(!inflate_idat(
                input.as_ptr(),
                input.len(),
                output.as_mut_ptr(),
                12
            ));
        }
    }
}
