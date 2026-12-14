//! The pointer and lifetime contracts for these exports are in include/lastpng.h.
use super::{
    BitDepth, ColorType, Encoder, EncoderOptions, Level, PixelFormat, PixelLayout, row_bytes,
};
use std::error::Error;
use std::ffi::{c_char, c_int, c_void};
use std::io::{self, Write};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::{ptr, slice};

type Result<T> = std::result::Result<T, Box<dyn Error>>;

#[unsafe(no_mangle)]
extern "C" fn lastpng_version() -> *const c_char {
    concat!(env!("CARGO_PKG_VERSION"), "\0").as_ptr().cast()
}

#[repr(C)]
struct Config {
    width: u32,
    height: u32,
    color: u8,
    depth: u8,
    layout: u8,
    level: u8,
    preserve_color_space: u8,
    palette: *const u8,
    palette_len: usize,
    transparency: *const u8,
    transparency_len: usize,
}

#[repr(C)]
struct Info {
    width: u32,
    height: u32,
    color: u8,
    depth: u8,
}

#[repr(C)]
struct Diagnostic {
    message: [u8; 256],
}

// C keeps the backing bytes alive for the handle's lifetime. The encoder
// owns the Rust row descriptors, so it never borrows the caller's pointer array.
struct Handle(Encoder<'static>);

unsafe fn input_slice<'a, T>(data: *const T, len: usize) -> Result<&'a [T]> {
    if len == 0 {
        return Ok(&[]);
    }
    if data.is_null() || len > isize::MAX as usize / size_of::<T>() {
        return Err("invalid input pointer or length".into());
    }
    Ok(unsafe { slice::from_raw_parts(data, len) })
}

impl Config {
    unsafe fn parse(&self, exact: bool) -> Result<(PixelFormat<'static>, EncoderOptions)> {
        let color = ColorType::from_u8(self.color).ok_or("invalid PNG color type")?;
        let depth = BitDepth::from_u8(self.depth).ok_or("invalid PNG bit depth")?;
        let layout = match self.layout {
            0 => PixelLayout::Packed,
            1 => PixelLayout::Rgbx,
            2 => PixelLayout::Lxxa,
            3 => PixelLayout::Bilevel8,
            4 => PixelLayout::Gray16Le,
            _ => return Err("invalid pixel layout".into()),
        };
        let level = match self.level {
            1 => Level::Ultrafast,
            2 => Level::Fast,
            3 => Level::Balance,
            4 => Level::High,
            5 => Level::Extra,
            6 => Level::MaxEffort,
            _ => return Err("invalid compression level".into()),
        };
        let preserve_color_space = match self.preserve_color_space {
            0 => false,
            1 => true,
            _ => return Err("preserve_color_space must be 0 or 1".into()),
        };
        let mut format = PixelFormat::new(color, depth, layout);
        if self.palette_len != 0 {
            format.palette = Some(unsafe { input_slice(self.palette, self.palette_len)? });
        }
        if self.transparency_len != 0 {
            format.transparency =
                Some(unsafe { input_slice(self.transparency, self.transparency_len)? });
        }
        Ok((
            format,
            EncoderOptions {
                preserve_color_space,
                exact,
                ..EncoderOptions::from(level)
            },
        ))
    }
}

unsafe fn ffi_call<T>(error: *mut Diagnostic, failure: T, run: impl FnOnce() -> Result<T>) -> T {
    let message = match catch_unwind(AssertUnwindSafe(run)) {
        Ok(Ok(value)) => return value,
        Ok(Err(err)) => err.to_string(),
        Err(_) => "internal encoder panic".into(),
    };
    if let Some(error) = unsafe { error.as_mut() } {
        let n = message.len().min(error.message.len() - 1);
        error.message[..n].copy_from_slice(&message.as_bytes()[..n]);
        error.message[n] = 0;
    }
    failure
}

#[unsafe(no_mangle)]
unsafe extern "C" fn lastpng_encoder_from_buffer(
    config: *const Config,
    pixels: *const u8,
    len: usize,
    exact: bool,
    error: *mut Diagnostic,
) -> *mut Handle {
    unsafe {
        ffi_call(error, ptr::null_mut(), || {
            let config = config.as_ref().ok_or("missing config")?;
            let (format, options) = config.parse(exact)?;
            let encoder = Encoder::from_buffer(
                config.width,
                config.height,
                format,
                input_slice(pixels, len)?,
                options,
            )?;
            Ok(Box::into_raw(Box::new(Handle(encoder))))
        })
    }
}

#[unsafe(no_mangle)]
unsafe extern "C" fn lastpng_encoder_from_rows(
    config: *const Config,
    rows: *const *const u8,
    exact: bool,
    error: *mut Diagnostic,
) -> *mut Handle {
    unsafe {
        ffi_call(error, ptr::null_mut(), || {
            let config = config.as_ref().ok_or("missing config")?;
            let (format, options) = config.parse(exact)?;
            let stride = row_bytes(
                config.width,
                config.height,
                format.color,
                format.depth,
                format.layout,
            )?;
            let rows = input_slice(rows, config.height as usize)?
                .iter()
                .map(|&row| input_slice(row, stride))
                .collect::<Result<Vec<_>>>()?;
            let encoder =
                Encoder::from_owned_rows(config.width, config.height, format, rows, options)?;
            Ok(Box::into_raw(Box::new(Handle(encoder))))
        })
    }
}

#[unsafe(no_mangle)]
unsafe extern "C" fn lastpng_encoder_output_info(encoder: *const Handle) -> Info {
    let info = unsafe { &*encoder }.0.output_info();
    Info {
        width: info.width,
        height: info.height,
        color: info.color as u8,
        depth: info.depth as u8,
    }
}

type Callback = unsafe extern "C" fn(*mut c_void, *const u8, usize) -> c_int;

struct Sink {
    callback: Callback,
    context: *mut c_void,
    failed: bool,
}

impl Write for Sink {
    fn write(&mut self, data: &[u8]) -> io::Result<usize> {
        if self.failed || unsafe { (self.callback)(self.context, data.as_ptr(), data.len()) } != 0 {
            self.failed = true;
            return Err(io::Error::other("output callback failed"));
        }
        Ok(data.len())
    }
    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

unsafe fn write_output(
    encoder: *mut *mut Handle,
    callback: Option<Callback>,
    context: *mut c_void,
    error: *mut Diagnostic,
    write: impl FnOnce(Encoder<'static>, Sink) -> Result<()>,
) -> c_int {
    unsafe {
        ffi_call(error, -1, || {
            let slot = encoder.as_mut().ok_or("missing encoder")?;
            let handle = std::mem::replace(slot, ptr::null_mut());
            if handle.is_null() {
                return Err("missing encoder".into());
            }
            let Handle(encoder) = *Box::from_raw(handle);
            let callback = callback.ok_or("missing write callback")?;
            write(
                encoder,
                Sink {
                    callback,
                    context,
                    failed: false,
                },
            )?;
            Ok(0)
        })
    }
}

#[unsafe(no_mangle)]
unsafe extern "C" fn lastpng_encoder_write_png(
    encoder: *mut *mut Handle,
    callback: Option<Callback>,
    context: *mut c_void,
    error: *mut Diagnostic,
) -> c_int {
    unsafe { write_output(encoder, callback, context, error, Encoder::write_png) }
}

#[unsafe(no_mangle)]
unsafe extern "C" fn lastpng_encoder_write_image_chunks(
    encoder: *mut *mut Handle,
    callback: Option<Callback>,
    context: *mut c_void,
    error: *mut Diagnostic,
) -> c_int {
    unsafe {
        write_output(
            encoder,
            callback,
            context,
            error,
            Encoder::write_image_chunks,
        )
    }
}

#[unsafe(no_mangle)]
unsafe extern "C" fn lastpng_encoder_free(encoder: *mut Handle) {
    if !encoder.is_null() {
        drop(unsafe { Box::from_raw(encoder) });
    }
}
