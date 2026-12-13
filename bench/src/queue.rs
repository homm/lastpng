use super::{CpuSample, Prepared, Result, decode, encode, last_encode_cpu_ns, measure_cpu, verify};
use std::{
    ffi::{CStr, OsStr, c_char},
    os::unix::ffi::OsStrExt,
    path::PathBuf,
    sync::{
        Arc, Barrier,
        atomic::{AtomicBool, AtomicUsize, Ordering},
        mpsc::{self, Receiver, RecvTimeoutError, Sender},
    },
    thread::{self, JoinHandle},
    time::Duration,
};

#[repr(C)]
pub struct Job {
    source: *const c_char,
    encoder: *const c_char,
    preset: *const c_char,
    first: bool,
}

struct Batch {
    path: PathBuf,
    first: usize,
    presets: Vec<(String, String)>,
}

struct Output {
    metadata: Metadata,
    encode_ns: i64,
    cpu_ns: i64,
    decode_ns: i64,
}

struct Metadata {
    png_bytes: usize,
    idat_bytes: usize,
    color: u8,
    depth: u8,
    adam7: u8,
    filters: Vec<u8>,
}

// Pixel verification has already decoded this PNG. Use the output header because
// the encoder may have changed the color type, bit depth or interlacing.
fn metadata(png: &[u8], raw: &mut Vec<u8>) -> Result<Metadata> {
    let width = u32::from_be_bytes(png[16..20].try_into()?) as usize;
    let height = u32::from_be_bytes(png[20..24].try_into()?) as usize;
    let (depth, color, adam7) = (png[24], png[25], png[28]);
    let bits = png::ColorType::from_u8(color)
        .ok_or("invalid PNG color type")?
        .samples()
        * usize::from(depth);
    let passes: &[(usize, usize, usize, usize)] = if adam7 == 0 {
        &[(0, 0, 1, 1)]
    } else {
        &[
            (0, 0, 8, 8),
            (4, 0, 8, 8),
            (0, 4, 4, 8),
            (2, 0, 4, 4),
            (0, 2, 2, 4),
            (1, 0, 2, 2),
            (0, 1, 1, 2),
        ]
    };
    let rows = passes.iter().filter_map(|&(x, y, dx, dy)| {
        let w = width.saturating_sub(x).div_ceil(dx);
        let h = height.saturating_sub(y).div_ceil(dy);
        (w > 0 && h > 0).then_some((1 + (w * bits).div_ceil(8), h))
    });
    let len = rows.clone().map(|(stride, h)| stride * h).sum();
    if raw.len() < len {
        raw.resize(len, 0);
    }
    let mut idat_bytes = 0;
    let idat = super::chunks(png, b"IDAT").inspect(|part| idat_bytes += part.len());
    if !super::inflate_parts(idat, &mut raw[..len]) {
        return Err("invalid IDAT stream or inflated length".into());
    }
    // Compact the filter bytes in place after inflation.
    let mut at = 0;
    let mut count = 0;
    for (stride, h) in rows {
        for _ in 0..h {
            if raw[at] > 4 {
                return Err("invalid scanline filter".into());
            }
            raw[count] = raw[at];
            count += 1;
            at += stride;
        }
    }
    let filters = super::compress_filters(&raw[..count])?;
    Ok(Metadata {
        png_bytes: png.len(),
        idat_bytes,
        color,
        depth,
        adam7,
        filters,
    })
}

enum Event {
    Control(bool, u64, CpuSample),
    Image(usize, std::result::Result<Output, String>),
}

struct Queue {
    batches: Vec<Batch>,
    next: AtomicUsize,
    stopped: AtomicBool,
    barrier: Barrier,
}

pub struct Run {
    queue: Arc<Queue>,
    results: Receiver<Event>,
    threads: Vec<JoinHandle<()>>,
}

fn worker(queue: Arc<Queue>, results: Sender<Event>) {
    #[cfg(target_os = "macos")]
    let id = {
        let mut id = 0;
        unsafe { libc::pthread_threadid_np(0, &mut id) };
        id
    };
    #[cfg(target_os = "linux")]
    let id = unsafe { libc::gettid() as u64 };
    queue.barrier.wait();
    measure_cpu(0.5);
    queue.barrier.wait();
    let start = measure_cpu(1.0);
    queue.barrier.wait();
    if results.send(Event::Control(true, id, start)).is_err() {
        return;
    }
    let mut raw = Vec::new();
    while let Some(batch) = queue
        .batches
        .get(queue.next.fetch_add(1, Ordering::Relaxed))
    {
        let mut input = Vec::new();
        let mut image: Option<Prepared> = None;
        let mut reference = None;
        for (i, (encoder, preset)) in batch.presets.iter().enumerate() {
            if queue.stopped.load(Ordering::Relaxed) {
                return;
            }
            let result =
                std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| -> Result<Output> {
                    if image.is_none() {
                        input = std::fs::read(&batch.path)?;
                        image = Some(decode(&input, png::Transformations::IDENTITY)?);
                    }
                    let (encode_ns, png) = encode(encoder, preset, image.as_mut().unwrap())?;
                    if reference.is_none() {
                        reference = Some(verify::decode(&input)?);
                        input = Vec::new();
                    }
                    let decode_ns = verify::compare(reference.as_ref().unwrap(), &png)?;
                    Ok(Output {
                        metadata: metadata(&png, &mut raw)?,
                        encode_ns,
                        cpu_ns: last_encode_cpu_ns(),
                        decode_ns,
                    })
                }))
                .map_err(|_| "Rust PNG adapter panicked".to_string())
                .and_then(|result| result.map_err(|err| err.to_string()));
            if raw.capacity() > 2_000_000 {
                raw = Vec::new();
            }
            if results.send(Event::Image(batch.first + i, result)).is_err() {
                return;
            }
        }
    }
    if !queue.stopped.load(Ordering::Relaxed) {
        let _ = results.send(Event::Control(false, id, measure_cpu(1.0)));
    }
}

// Copy all input strings before returning to Python. Only read-only presets share a batch.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn start_queue(jobs: *const Job, count: usize, workers: usize) -> *mut Run {
    let mut batches = Vec::new();
    for (index, job) in unsafe { std::slice::from_raw_parts(jobs, count) }
        .iter()
        .enumerate()
    {
        if job.first {
            let source = unsafe { CStr::from_ptr(job.source) };
            batches.push(Batch {
                path: PathBuf::from(OsStr::from_bytes(source.to_bytes())),
                first: index,
                presets: Vec::new(),
            });
        }
        let encoder = unsafe { CStr::from_ptr(job.encoder) }
            .to_string_lossy()
            .into_owned();
        let preset = unsafe { CStr::from_ptr(job.preset) }
            .to_string_lossy()
            .into_owned();
        batches.last_mut().unwrap().presets.push((encoder, preset));
    }
    let queue = Arc::new(Queue {
        batches,
        next: AtomicUsize::new(0),
        stopped: AtomicBool::new(false),
        barrier: Barrier::new(workers),
    });
    // Only metadata crosses the channel, so a slow consumer need not stall the encoders.
    let (sender, results) = mpsc::channel();
    let threads = (0..workers)
        .map(|_| {
            let queue = queue.clone();
            let sender = sender.clone();
            thread::spawn(move || worker(queue, sender))
        })
        .collect();
    Box::into_raw(Box::new(Run {
        queue,
        results,
        threads,
    }))
}

#[repr(C)]
pub struct Message {
    index: usize,
    encode_ns: i64,
    cpu_ns: i64,
    decode_ns: i64,
    png_bytes: usize,
    idat_bytes: usize,
    color: u8,
    depth: u8,
    adam7: u8,
    data: *mut u8,
    size: usize,
    worker: u64,
    sample: CpuSample,
}

// The consumer frees the compressed filters or error message with free_png.
#[unsafe(no_mangle)]
pub extern "C" fn next_measurement(run: &Run, stop: bool, out: &mut Message) -> i32 {
    if stop {
        run.queue.stopped.store(true, Ordering::Relaxed);
    }
    match run.results.recv_timeout(Duration::from_millis(100)) {
        Err(RecvTimeoutError::Disconnected) => 0,
        Err(RecvTimeoutError::Timeout) => 1,
        Ok(Event::Control(start, worker, sample)) => {
            out.worker = worker;
            out.sample = sample;
            if start { 2 } else { 3 }
        }
        Ok(Event::Image(index, result)) => {
            out.index = index;
            let (status, bytes) = match result {
                Ok(output) => {
                    out.encode_ns = output.encode_ns;
                    out.cpu_ns = output.cpu_ns;
                    out.decode_ns = output.decode_ns;
                    out.png_bytes = output.metadata.png_bytes;
                    out.idat_bytes = output.metadata.idat_bytes;
                    out.color = output.metadata.color;
                    out.depth = output.metadata.depth;
                    out.adam7 = output.metadata.adam7;
                    (4, output.metadata.filters)
                }
                Err(error) => (-1, error.into_bytes()),
            };
            out.size = bytes.len();
            out.data = Box::into_raw(bytes.into_boxed_slice()) as *mut u8;
            status
        }
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn free_queue(run: *mut Run) {
    let run = unsafe { Box::from_raw(run) };
    run.queue.stopped.store(true, Ordering::Relaxed);
    drop(run.results);
    for thread in run.threads {
        let _ = thread.join();
    }
}
