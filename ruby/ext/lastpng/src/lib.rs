//! Ruby binding for the LastPNG encoder. The Ruby API lives in lib/lastpng.rb.
use lastpng::{BitDepth, ColorType, Encoder, EncoderOptions, Level, PixelFormat, PixelLayout};
use magnus::{
    Error, ExceptionClass, Module, RString, Ruby, function, prelude::*, rb_sys::AsRawValue,
    value::Lazy,
};
use std::ffi::c_void;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::ptr;

const PRESERVE_COLOR_SPACE: u8 = 1;
const IMAGE_CHUNKS_ONLY: u8 = 2;
const LITTLE_ENDIAN_16: u8 = 4;

static ENCODE_ERROR: Lazy<ExceptionClass> = Lazy::new(|ruby| {
    let module = ruby.define_module("LastPNG").unwrap();
    module.const_get("Error").unwrap()
});

/// Keeps a string's bytes stable while native code reads them without the GVL.
/// Frozen strings are read in place. Mutable strings are locked against
/// modification (rb_str_locktmp). A string another reader already holds locked,
/// such as a concurrent encode or IO#read, is copied instead, under the GVL.
struct Held {
    string: RString,
    locked: bool,
    copy: Option<Vec<u8>>,
}

impl Held {
    fn new(string: RString) -> Self {
        let mut held = Self {
            string,
            locked: false,
            copy: None,
        };
        if !string.is_frozen() {
            let raw = string.as_raw();
            match magnus::rb_sys::protect(|| unsafe { rb_sys::rb_str_locktmp(raw) }) {
                Ok(_) => held.locked = true,
                // SAFETY: we hold the GVL, so the bytes cannot change during the copy.
                Err(_) => held.copy = Some(unsafe { string.as_slice() }.to_vec()),
            }
        }
        held
    }

    /// SAFETY: the string is frozen, locked or copied, so the bytes cannot change,
    /// and `self` keeps it referenced from the caller's frame, pinning it in GC.
    unsafe fn bytes(&self) -> &[u8] {
        match &self.copy {
            Some(copy) => copy,
            None => unsafe { self.string.as_slice() },
        }
    }
}

impl Drop for Held {
    fn drop(&mut self) {
        if self.locked {
            unsafe { rb_sys::rb_str_unlocktmp(self.string.as_raw()) };
        }
    }
}

/// Run `work` without the GVL so other Ruby threads keep running.
/// `work` must not touch Ruby objects.
fn without_gvl<F: FnOnce() -> R, R>(work: F) -> std::thread::Result<R> {
    struct Call<F, R> {
        work: Option<F>,
        result: Option<std::thread::Result<R>>,
    }

    unsafe extern "C" fn run<F: FnOnce() -> R, R>(data: *mut c_void) -> *mut c_void {
        let call = unsafe { &mut *data.cast::<Call<F, R>>() };
        let work = call.work.take().unwrap();
        call.result = Some(catch_unwind(AssertUnwindSafe(work)));
        ptr::null_mut()
    }

    let mut call = Call {
        work: Some(work),
        result: None,
    };
    unsafe {
        rb_sys::rb_thread_call_without_gvl(
            Some(run::<F, R>),
            (&raw mut call).cast(),
            None,
            ptr::null_mut(),
        );
    }
    call.result.unwrap()
}

struct Output {
    width: u32,
    height: u32,
    color: u8,
    depth: u8,
    bytes: Vec<u8>,
}

#[allow(clippy::too_many_arguments)]
fn encode_bytes(
    pixels: &[u8],
    width: u32,
    height: u32,
    color: u8,
    depth: u8,
    layout: u8,
    level: u8,
    flags: u8,
    palette: Option<&[u8]>,
    transparency: Option<&[u8]>,
) -> Result<Output, String> {
    let color = ColorType::from_u8(color).ok_or("invalid PNG color type")?;
    let depth = BitDepth::from_u8(depth).ok_or("invalid PNG bit depth")?;
    let mut layout = match layout {
        0 => PixelLayout::Packed,
        1 => PixelLayout::Rgbx,
        2 => PixelLayout::Lxxa,
        3 => PixelLayout::Bilevel8,
        4 => PixelLayout::Gray16Le,
        _ => return Err("invalid pixel layout".into()),
    };
    let level = match level {
        1 => Level::Fastest,
        2 => Level::Fast,
        3 => Level::Balanced,
        4 => Level::High,
        5 => Level::Higher,
        6 => Level::MaxEffort,
        _ => return Err("level must be an integer from 1 to 6".into()),
    };

    // Native little-endian 16-bit samples (for example from libvips) become
    // big-endian PNG samples. Grayscale has a dedicated layout that needs no copy.
    let swapped;
    let mut pixels = pixels;
    if flags & LITTLE_ENDIAN_16 != 0 && depth == BitDepth::Sixteen {
        if layout != PixelLayout::Packed {
            return Err("byte_order applies only to the packed layout".into());
        }
        if color == ColorType::Grayscale {
            layout = PixelLayout::Gray16Le;
        } else {
            swapped = pixels
                .chunks_exact(2)
                .flat_map(|pair| [pair[1], pair[0]])
                .collect::<Vec<u8>>();
            pixels = &swapped;
        }
    }

    let mut format = PixelFormat::new(color, depth, layout);
    format.palette = palette.filter(|p| !p.is_empty());
    format.transparency = transparency.filter(|t| !t.is_empty());
    let options = EncoderOptions {
        level,
        preserve_color_space: flags & PRESERVE_COLOR_SPACE != 0,
    };
    let encoder =
        Encoder::from_buffer(width, height, format, pixels, options).map_err(|e| e.to_string())?;
    let info = encoder.output_info();
    let (width, height, color, depth) = (info.width, info.height, info.color as u8, info.depth as u8);
    let mut bytes = Vec::new();
    if flags & IMAGE_CHUNKS_ONLY != 0 {
        encoder.write_image_chunks(&mut bytes)
    } else {
        encoder.write_png(&mut bytes)
    }
    .map_err(|e| e.to_string())?;
    Ok(Output {
        width,
        height,
        color,
        depth,
        bytes,
    })
}

/// Returns `[width, height, color, depth, bytes]`. `bytes` is a complete PNG, or
/// only PLTE, tRNS and IDAT chunks when IMAGE_CHUNKS_ONLY is set.
#[allow(clippy::too_many_arguments)]
fn encode(
    ruby: &Ruby,
    pixels: RString,
    width: u32,
    height: u32,
    color: u8,
    depth: u8,
    layout: u8,
    level: u8,
    flags: u8,
    palette: Option<RString>,
    transparency: Option<RString>,
) -> Result<(u32, u32, u8, u8, RString), Error> {
    let pixels = Held::new(pixels);
    let palette = palette.map(Held::new);
    let transparency = transparency.map(Held::new);

    // SAFETY: see Held::bytes. The Held values live until the end of this function.
    let result = unsafe {
        let pixels = pixels.bytes();
        let palette = palette.as_ref().map(|h| h.bytes());
        let transparency = transparency.as_ref().map(|h| h.bytes());
        without_gvl(|| {
            encode_bytes(
                pixels,
                width,
                height,
                color,
                depth,
                layout,
                level,
                flags,
                palette,
                transparency,
            )
        })
    };
    std::hint::black_box((&pixels, &palette, &transparency));

    let output = match result {
        Ok(Ok(output)) => output,
        Ok(Err(message)) => return Err(Error::new(ruby.get_inner(&ENCODE_ERROR), message)),
        Err(_) => {
            return Err(Error::new(
                ruby.get_inner(&ENCODE_ERROR),
                "internal encoder panic",
            ));
        }
    };
    Ok((
        output.width,
        output.height,
        output.color,
        output.depth,
        ruby.str_from_slice(&output.bytes),
    ))
}

#[magnus::init]
fn init(ruby: &Ruby) -> Result<(), Error> {
    // lib/lastpng.rb defines LastPNG::Error before loading this extension.
    let module = ruby.define_module("LastPNG")?;
    let native = module.define_module("Native")?;
    native.define_singleton_method("encode", function!(encode, 10))?;
    native.const_set("PRESERVE_COLOR_SPACE", PRESERVE_COLOR_SPACE)?;
    native.const_set("IMAGE_CHUNKS_ONLY", IMAGE_CHUNKS_ONLY)?;
    native.const_set("LITTLE_ENDIAN_16", LITTLE_ENDIAN_16)?;
    Ok(())
}
