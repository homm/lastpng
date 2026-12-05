//! Run the production encoder with sampled, forced or deterministic row choices.
#[allow(dead_code, unused_imports)]
#[path = "../src/lib.rs"]
mod encoder;
use encoder::*;
use std::error::Error;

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
}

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
    model_count: usize,
    mode: u8,
    seed: u64,
    temperature: f32,
    first: usize,
    end: usize,
    tags: *mut u8,
    trace: *mut f32,
    count: &mut usize,
) -> usize {
    assert!(model_count == row_model::WEIGHT_COUNT || model_count == row_model::WEIGHT_COUNT + 156);
    let data = unsafe { std::slice::from_raw_parts(model, model_count * 4) };
    let weights: Vec<f32> = data
        .chunks_exact(4)
        .map(|v| f32::from_le_bytes(v.try_into().unwrap()))
        .collect();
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
    ) {
        Ok(size) => size,
        Err(e) => {
            eprintln!("{e}");
            0
        }
    }
}

fn predict(inputs: &row_model::Inputs, weights: &[f32]) -> [f32; 5] {
    if weights.len() == row_model::WEIGHT_COUNT {
        return row_model::predict(inputs, weights.try_into().unwrap());
    }
    fn affine(x: &[f32], w: &[f32], out: &mut [f32]) {
        for (&v, row) in x.iter().zip(w.chunks_exact(out.len())) {
            if v != 0. {
                for (y, &weight) in out.iter_mut().zip(row) {
                    *y += v * weight;
                }
            }
        }
    }
    let mut local = [0.; 40];
    for (x, out) in inputs.iter().zip(local.chunks_exact_mut(8)) {
        let z: [f32; 210] =
            std::array::from_fn(|i| ((x[i] - weights[i]) * weights[210 + i]).clamp(-5., 5.));
        affine(&z, &weights[420..2100], out);
    }
    let mut h: [f32; 12] = weights[2580..2592].try_into().unwrap();
    affine(&local.map(|v| v.max(0.)), &weights[2100..2580], &mut h);
    let mut extra: [f32; 12] = weights[2736..2748].try_into().unwrap();
    affine(&h.map(|v| v.max(0.)), &weights[2592..2736], &mut extra);
    let mut scores: [f32; 5] = weights[2808..2813].try_into().unwrap();
    affine(&extra.map(|v| v.max(0.)), &weights[2748..2808], &mut scores);
    for f in 0..5 {
        scores[f] += (-0.55 * inputs[f][0]).max(-12.);
    }
    scores
}

fn encode(
    image: &Image,
    weights: &[f32],
    mode: u8,
    seed: u64,
    temperature: f32,
    window: std::ops::Range<usize>,
    tags: &mut [u8],
    trace: &mut [f32],
    count: &mut usize,
) -> Result<usize, Box<dyn Error>> {
    let Image {
        input,
        pixels,
        frame,
    } = image;
    let format = PixelFormat {
        color: ColorType::from_u8(frame.color_type as u8).unwrap(),
        depth: BitDepth::from_u8(frame.bit_depth as u8).unwrap(),
        layout: PixelLayout::Packed,
        palette: chunk(input, b"PLTE"),
        transparency: chunk(input, b"tRNS"),
    };

    let mut png = Vec::new();
    Encoder::from_buffer(
        frame.width,
        frame.height,
        format,
        &pixels[..frame.buffer_size()],
        Level::MaxEffort,
    )?
    .write_png_with_model(&mut png, |pos, greedy, x| {
        let scores = predict(x, weights);
        let (chosen, grad) = match mode {
            1 if window.contains(&pos) => sample(scores, seed, pos, temperature),
            2 => (tags[pos] as usize, [0.; 5]),
            5 if window.contains(&pos) => (tags[pos] as usize, [0.; 5]),
            0 | 1 | 3 | 4 | 5 => (row_model::winner(greedy, scores), [0.; 5]),
            _ => panic!("unknown mode"),
        };
        tags[pos] = chosen as u8;
        *count = pos + 1;
        if mode == 4 {
            trace[pos * 5..][..5].copy_from_slice(&scores);
        } else if window.contains(&pos) {
            let row = &mut trace[(pos - window.start) * 1055..][..1055];
            row[..1050].copy_from_slice(x.as_flattened());
            row[1050..].copy_from_slice(&grad);
        }
        chosen
    })?;
    if mode == 3 && visible_pixels(input)? != visible_pixels(&png)? {
        return Err("visible pixels changed".into());
    }

    Ok(png.len())
}
