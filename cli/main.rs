use clap::{Arg, ArgAction, Command, arg, error::ErrorKind, value_parser};
use lastpng::{BitDepth, ColorType, Level};
use lastpng_cli::{Options, optimize_to_with_stats};
use rayon::prelude::*;
use std::{
    collections::HashSet,
    fs,
    io::{self, IsTerminal, Read, Write},
    num::NonZeroUsize,
    path::{Path, PathBuf},
    process::ExitCode,
    time::{Duration, Instant},
};
use walkdir::WalkDir;

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

const LEVELS: [(&str, Level); 6] = [
    ("1", Level::Ultrafast),
    ("2", Level::Fast),
    ("3", Level::Balance),
    ("4", Level::High),
    ("5", Level::Extra),
    ("6", Level::MaxEffort),
];

fn command() -> Command {
    let mut cmd = Command::new("lastpng").version(env!("CARGO_PKG_VERSION"))
        .about("Optimize static PNG files in place or convert binary Netpbm images to PNG")
        .after_help("With no files or with FILE set to -, read stdin and default to stdout.\nStdout always uses the new encoding. Hidden colors may change unless --exact is used.")
        .arg(arg!([FILE]... "Input files or directories").value_parser(value_parser!(PathBuf)))
        .arg(arg!(-o --output <FILE> "Write one file (- for stdout)").value_parser(value_parser!(PathBuf)).group("destination"))
        .arg(arg!(-d --outdir <DIR> "Write files under DIR, preserving relative paths").value_parser(value_parser!(PathBuf)).group("destination"))
        .arg(arg!(-c --stdout "Write one encoded PNG to stdout").group("destination"))
        .arg(arg!(-f --force "Keep the new encoding even if larger"))
        .arg(arg!(--exact "Preserve colors of fully transparent pixels"))
        .arg(arg!(-s --strip "Remove nonessential metadata"))
        .arg(arg!(-n --"dry-run" "Report results without writing files"))
        .arg(arg!(-r --recursive "Process directories recursively"))
        .arg(arg!(-j --jobs <N> "Maximum number of files to process concurrently").value_parser(value_parser!(NonZeroUsize)))
        .arg(arg!(-q --quiet "Show errors only").conflicts_with("verbose"))
        .arg(arg!(-v --verbose "Report dimensions, formats, sizes and timings"));
    for (id, _) in LEVELS {
        cmd = cmd.arg(
            Arg::new(id)
                .short(id.chars().next().unwrap())
                .action(ArgAction::SetTrue)
                .group("level")
                .hide(id != "1")
                .help("Compression level: -1 (fastest) through -6 (smallest), default -3"),
        );
    }
    cmd
}

fn parse(
    cmd: &mut Command,
    args: &[std::ffi::OsString],
) -> std::result::Result<clap::ArgMatches, clap::Error> {
    // clap accepts -dry-run as -d ry-run and loses the original spelling.
    for arg in args.iter().skip(1).take_while(|arg| *arg != "--") {
        let bytes = arg.as_encoded_bytes();
        if !bytes.starts_with(b"-") || bytes.starts_with(b"--") {
            continue;
        }
        if let Some(pair) = bytes.windows(2).find(|p| matches!(p[0], b'd' | b'o'))
            && pair[1] != b'='
        {
            let message = if arg == "-dry-run" {
                "use --dry-run or -n instead of -dry-run".into()
            } else {
                format!("separate -{} from its path with a space", pair[0] as char)
            };
            return Err(cmd.error(ErrorKind::InvalidValue, message));
        }
    }
    cmd.try_get_matches_from_mut(args)
}

struct Job {
    input: PathBuf,
    output: PathBuf,
}

fn is_pnm(path: &Path) -> bool {
    path.extension().and_then(|x| x.to_str()).is_some_and(|s| {
        ["pbm", "pgm", "ppm", "pam", "pnm"]
            .iter()
            .any(|ext| s.eq_ignore_ascii_case(ext))
    })
}

struct CountingWriter<'a> {
    out: &'a mut dyn Write,
    bytes: usize,
}

impl Write for CountingWriter<'_> {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        let n = self.out.write(buf)?;
        self.bytes += n;
        Ok(n)
    }

    fn flush(&mut self) -> io::Result<()> {
        self.out.flush()
    }
}

fn format_name((color, depth): (ColorType, BitDepth)) -> String {
    let name = match color {
        ColorType::Grayscale => "Gray",
        ColorType::GrayscaleAlpha => "GrayAlpha",
        ColorType::Rgb => "RGB",
        ColorType::Rgba => "RGBA",
        ColorType::Indexed => return "indexed".into(),
    };
    format!("{name}{}", depth as u8)
}

fn byte_count(bytes: usize) -> String {
    let mut digits = bytes.to_string();
    for i in (1..=digits.len()).rev().step_by(3).skip(1) {
        digits.insert(i, ',');
    }
    digits
}

fn human_size(bytes: u64) -> String {
    if bytes < 1000 {
        return format!("{bytes} B");
    }
    let mut size = bytes as f64 / 1000.0;
    for unit in ["KB", "MB", "GB", "TB", "PB", "EB"] {
        if size < 1000.0 {
            return if size < 10.0 {
                format!("{size:.2} {unit}")
            } else {
                format!("{size:.1} {unit}")
            };
        }
        size /= 1000.0;
    }
    unreachable!()
}

fn time(duration: Duration) -> String {
    if duration.as_secs() == 0 {
        format!("{:.2} ms", duration.as_secs_f64() * 1000.0)
    } else {
        format!("{:.2} s", duration.as_secs_f64())
    }
}

fn timings(decode: Duration, encode: Duration) -> String {
    format!("decode {}, encode {}", time(decode), time(encode))
}

#[derive(Default)]
struct Totals {
    input: u64,
    output: u64,
    decode: Duration,
    encode: Duration,
    optimized: usize,
    unchanged: usize,
    reencoded: usize,
    failed: usize,
}

impl Totals {
    fn merge(self, other: Self) -> Self {
        Self {
            input: self.input + other.input,
            output: self.output + other.output,
            decode: self.decode + other.decode,
            encode: self.encode + other.encode,
            optimized: self.optimized + other.optimized,
            unchanged: self.unchanged + other.unchanged,
            reencoded: self.reencoded + other.reencoded,
            failed: self.failed + other.failed,
        }
    }

    fn summary(&self, elapsed: Duration) -> String {
        let count = self.optimized + self.unchanged + self.reencoded + self.failed;
        let mut text = format!(
            "{count} files, {} optimized, {} unchanged",
            self.optimized, self.unchanged
        );
        if self.reencoded != 0 {
            text.push_str(&format!(", {} re-encoded", self.reencoded));
        }
        if self.failed != 0 {
            text.push_str(&format!(", {} failed", self.failed));
        }
        if self.input != 0 {
            let change = if self.output > self.input {
                "increased by"
            } else {
                "saved"
            };
            let percent = 100.0 * self.output.abs_diff(self.input) as f64 / self.input as f64;
            text.push_str(&format!(
                "\n{} → {}, {change} {percent:.1}%\nTotal {}, real {}",
                human_size(self.input),
                human_size(self.output),
                timings(self.decode, self.encode),
                time(elapsed)
            ));
        }
        text
    }
}

fn process(
    job: &Job,
    options: Options,
    args: &clap::ArgMatches,
    stdin: &mut dyn Read,
    out: &mut dyn Write,
) -> Result<Totals> {
    let dry = args.get_flag("dry-run");
    let verbose = args.get_flag("verbose");
    let mut input = Vec::new();
    if job.input == Path::new("-") {
        stdin.read_to_end(&mut input)?;
    } else {
        input = fs::read(&job.input)?;
    }
    if job.output == job.input
        && job.input != Path::new("-")
        && !input.starts_with(b"\x89PNG\r\n\x1a\n")
    {
        return Err("only PNG can be replaced in place; use -o for other formats".into());
    }
    let stream = job.output == Path::new("-") && !dry;
    let mut output = Vec::new();
    let mut stdout = CountingWriter { out, bytes: 0 };
    let dest: &mut dyn Write = if stream { &mut stdout } else { &mut output };
    let stats = optimize_to_with_stats(&input, options, dest)?;
    let unchanged = !stream && output == input;
    if stream {
        stdout.flush()?;
    } else if !(dry || unchanged && job.input == job.output) {
        let dir = job.output.parent().ok_or("invalid output path")?;
        fs::create_dir_all(dir)?;
        let mut builder = tempfile::Builder::new();
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            builder.permissions(fs::Permissions::from_mode(0o666));
        }
        let mut file = builder.tempfile_in(if dir.as_os_str().is_empty() {
            Path::new(".")
        } else {
            dir
        })?;
        file.write_all(&output)?;
        if let Ok(meta) = job.output.symlink_metadata() {
            if !meta.is_file() {
                return Err("destination must be a regular file".into());
            }
            file.as_file().set_permissions(meta.permissions())?;
        }
        if is_pnm(&job.input) && !args.contains_id("destination") {
            file.persist_noclobber(&job.output)?;
        } else {
            file.persist(&job.output)?;
        }
    }
    let size = if stream { stdout.bytes } else { output.len() };
    if verbose || (!stream && !args.get_flag("quiet")) {
        let change = 100.0 * (size as f64 / input.len() as f64 - 1.0);
        if verbose {
            let mut path = job.input.display().to_string();
            if job.input != job.output {
                path.push_str(&format!(" → {}", job.output.display()));
            }
            let mut format = format_name(stats.input);
            let output_format = format_name(stats.output);
            if format != output_format {
                format.push_str(" → ");
                format.push_str(&output_format);
            }
            let status = if unchanged {
                "unchanged"
            } else {
                &format!("{change:+.1}%")
            };
            eprintln!(
                "{path}
  Image       {} × {} {format}
  Size        {} → {} bytes ({status})
  Time        {}",
                stats.width,
                stats.height,
                byte_count(input.len()),
                byte_count(size),
                timings(stats.decode, stats.encode)
            );
        } else if unchanged {
            eprintln!("{}: unchanged", job.input.display());
        } else {
            eprintln!(
                "{}: {} -> {} bytes ({change:+.1}%)",
                job.input.display(),
                input.len(),
                size
            );
        }
    }
    Ok(Totals {
        input: input.len() as u64,
        output: size as u64,
        decode: stats.decode,
        encode: stats.encode,
        optimized: usize::from(size < input.len()),
        unchanged: usize::from(unchanged),
        reencoded: usize::from(!unchanged && size >= input.len()),
        failed: 0,
    })
}

fn main() -> ExitCode {
    let mut cmd = command();
    let args =
        parse(&mut cmd, &std::env::args_os().collect::<Vec<_>>()).unwrap_or_else(|e| e.exit());
    if !args.contains_id("FILE") && io::stdin().is_terminal() {
        cmd.print_help().unwrap();
        return ExitCode::SUCCESS;
    }
    run(args, &mut io::stdin().lock(), &mut io::stdout().lock()).unwrap_or_else(|e| e.exit())
}

fn run(
    args: clap::ArgMatches,
    reader: &mut dyn Read,
    writer: &mut dyn Write,
) -> std::result::Result<ExitCode, clap::Error> {
    let start = Instant::now();
    let mut inputs: Vec<_> = args
        .get_many::<PathBuf>("FILE")
        .into_iter()
        .flatten()
        .cloned()
        .collect();
    if inputs.is_empty() {
        inputs.push("-".into());
    }
    let stdin = inputs.iter().any(|p| p == Path::new("-"));
    let output = args.get_one::<PathBuf>("output");
    let dir = args.get_one::<PathBuf>("outdir");
    let stdout = args.get_flag("stdout")
        || output.is_some_and(|p| p == Path::new("-"))
        || (stdin && output.is_none());
    if (stdin || stdout || output.is_some())
        && (inputs.len() != 1 || inputs[0].is_dir() || (stdin && dir.is_some()))
    {
        return Err(command().error(
            ErrorKind::ArgumentConflict,
            "stdin, stdout and --output require a single input file and cannot use --outdir",
        ));
    }
    let options = Options {
        level: LEVELS
            .iter()
            .find(|(id, _)| args.get_flag(id))
            .map_or(Level::Balance, |&(_, level)| level),
        exact: args.get_flag("exact"),
        strip: args.get_flag("strip"),
        force: stdout || args.get_flag("force"),
    };
    let mut jobs = Vec::new();
    let mut failed = false;
    let out_root = dir.and_then(|d| d.canonicalize().ok());
    for input in inputs {
        if input.is_dir() && !args.get_flag("recursive") {
            return Err(command().error(
                ErrorKind::MissingRequiredArgument,
                "directories require --recursive",
            ));
        }
        if input.is_dir() {
            for entry in WalkDir::new(&input)
                .min_depth(1)
                .into_iter()
                .filter_entry(|e| {
                    !e.file_type().is_dir()
                        || out_root
                            .as_ref()
                            .is_none_or(|d| e.path().canonicalize().as_ref().ok() != Some(d))
                })
            {
                let entry = match entry {
                    Ok(e) => e,
                    Err(e) => {
                        eprintln!("lastpng: {e}");
                        failed = true;
                        continue;
                    }
                };
                let path = entry.path();
                if entry.file_type().is_file()
                    && (is_pnm(path)
                        || path
                            .extension()
                            .is_some_and(|s| s.eq_ignore_ascii_case("png")))
                {
                    let mut dest = dir.map_or_else(
                        || path.to_owned(),
                        |d| d.join(path.strip_prefix(&input).unwrap()),
                    );
                    if is_pnm(path) {
                        dest.set_extension("png");
                    }
                    jobs.push(Job {
                        input: path.to_owned(),
                        output: dest,
                    });
                }
            }
        } else {
            let dest = if stdout {
                PathBuf::from("-")
            } else if let Some(o) = output {
                o.clone()
            } else {
                let mut dest = dir.map_or_else(
                    || input.clone(),
                    |d| d.join(input.file_name().unwrap_or_default()),
                );
                if is_pnm(&input) {
                    dest.set_extension("png");
                }
                dest
            };
            jobs.push(Job {
                input,
                output: dest,
            });
        }
    }
    let mut destinations = HashSet::new();
    for job in &jobs {
        if !destinations.insert(&job.output) {
            return Err(command().error(
                ErrorKind::ArgumentConflict,
                format!("multiple inputs target {}", job.output.display()),
            ));
        }
    }
    let execute = |job: &Job, input: &mut dyn Read, output: &mut dyn Write| {
        process(job, options, &args, input, output).unwrap_or_else(|e| {
            eprintln!("lastpng: {}: {e}", job.input.display());
            Totals {
                failed: 1,
                ..Totals::default()
            }
        })
    };
    if jobs.len() == 1 {
        failed |= execute(&jobs[0], reader, writer).failed != 0;
    } else if !jobs.is_empty() {
        let threads = args
            .get_one::<NonZeroUsize>("jobs")
            .map_or(0, |n| n.get().min(jobs.len()));
        match rayon::ThreadPoolBuilder::new().num_threads(threads).build() {
            Ok(pool) => {
                let totals = pool.install(|| {
                    jobs.par_iter()
                        .map(|job| execute(job, &mut io::empty(), &mut io::sink()))
                        .reduce(Totals::default, Totals::merge)
                });
                failed |= totals.failed != 0;
                if !args.get_flag("quiet") {
                    eprintln!("\n{}", totals.summary(start.elapsed()));
                }
            }
            Err(e) => {
                eprintln!("lastpng: {e}");
                failed = true;
            }
        }
    }
    Ok(ExitCode::from(u8::from(failed)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use lastpng_cli::optimize;

    fn chunk(kind: &[u8; 4], data: &[u8]) -> Vec<u8> {
        let mut buf = (data.len() as u32).to_be_bytes().to_vec();
        buf.extend(kind);
        buf.extend(data);
        buf.extend(crc32fast::hash(&buf[4..]).to_be_bytes());
        buf
    }

    fn pgm() -> Vec<u8> {
        let mut src = b"P5\n128 64\n255\n".to_vec();
        src.extend((0..8192).map(|i| ((i % 128) * 3 + i / 128) as u8));
        src
    }

    fn decode(data: &[u8]) -> Vec<u8> {
        let mut decoder = png::Decoder::new(io::Cursor::new(data));
        decoder.set_transformations(png::Transformations::EXPAND);
        let mut reader = decoder.read_info().unwrap();
        let mut pixels = vec![0; reader.output_buffer_size().unwrap()];
        let info = reader.next_frame(&mut pixels).unwrap();
        reader.finish().unwrap();
        pixels.truncate(info.buffer_size());
        pixels
    }

    fn files(args: &[&str]) -> std::result::Result<ExitCode, clap::Error> {
        let argv = std::iter::once("lastpng")
            .chain(args.iter().copied())
            .map(Into::into)
            .collect::<Vec<_>>();
        let args = parse(&mut command(), &argv)?;
        run(args, &mut io::empty(), &mut io::sink())
    }

    #[test]
    fn destination_paths_need_a_separator() {
        for flag in ["-dry-run", "-dout", "-oout.png", "-vdo", "-fofile"] {
            assert_eq!(
                files(&[flag, "input.png"]).unwrap_err().kind(),
                ErrorKind::InvalidValue
            );
        }
        let args = parse(
            &mut command(),
            &["lastpng".into(), "--".into(), "-dry-run".into()],
        )
        .unwrap();
        assert_eq!(
            args.get_one::<PathBuf>("FILE").unwrap(),
            Path::new("-dry-run")
        );
    }

    #[test]
    fn stdin_defaults_to_forced_stdout() {
        let original = optimize(
            &pgm(),
            Options {
                level: Level::High,
                ..Options::default()
            },
        )
        .unwrap();
        let mut src = original.clone();
        src.splice(33..33, chunk(b"tEXt", b"Comment\0private"));
        let forced = optimize(
            &src,
            Options {
                level: Level::Ultrafast,
                strip: true,
                force: true,
                ..Options::default()
            },
        )
        .unwrap();
        assert!(forced.len() > original.len());
        let args = command().get_matches_from(["lastpng", "-1s"]);
        let mut output = Vec::new();
        assert_eq!(
            run(args, &mut src.as_slice(), &mut output).unwrap(),
            ExitCode::SUCCESS
        );
        assert_eq!(output, forced);
    }

    #[test]
    fn batch_summary_sums_sizes_and_times_for_successful_files() {
        let totals = Totals {
            input: 1_007_900,
            output: 898_700,
            decode: Duration::from_millis(12),
            encode: Duration::from_millis(1250),
            optimized: 3,
            ..Totals::default()
        }
        .merge(Totals {
            input: 2100,
            output: 2100,
            decode: Duration::from_micros(2730),
            encode: Duration::from_millis(60),
            unchanged: 1,
            ..Totals::default()
        });
        assert_eq!(
            totals.summary(Duration::from_millis(720)),
            "4 files, 3 optimized, 1 unchanged\n1.01 MB → 900.8 KB, saved 10.8%\nTotal decode 14.73 ms, encode 1.31 s, real 720.00 ms"
        );
        let failed = Totals {
            failed: 2,
            ..Totals::default()
        };
        assert_eq!(
            failed.summary(Duration::ZERO),
            "2 files, 0 optimized, 0 unchanged, 2 failed"
        );
    }

    #[test]
    fn batch_keeps_paths_continues_after_errors_and_honors_dry_run() {
        let tmp = tempfile::tempdir().unwrap();
        let root = tmp.path();
        fs::create_dir_all(root.join("src/sub")).unwrap();
        fs::write(root.join("src/sub/a.pgm"), pgm()).unwrap();
        fs::write(root.join("src/b.png"), b"bad").unwrap();
        let src = root.join("src");
        let out = root.join("out");
        let batch = |flags: &str| {
            files(&[
                flags,
                "-j2",
                src.to_str().unwrap(),
                "-d",
                out.to_str().unwrap(),
            ])
            .unwrap()
        };
        assert_eq!(batch("-rn"), ExitCode::FAILURE);
        assert!(!out.exists());
        assert_eq!(batch("-r"), ExitCode::FAILURE);
        assert_eq!(
            decode(&fs::read(out.join("sub/a.png")).unwrap()),
            &pgm()[b"P5\n128 64\n255\n".len()..]
        );
        assert_eq!(fs::read(src.join("b.png")).unwrap(), b"bad");
        assert_eq!(
            files(&["-o", "x", "a", "b"]).unwrap_err().kind(),
            ErrorKind::ArgumentConflict
        );
    }

    #[test]
    fn file_destinations_choose_the_smaller_candidate_unless_forced() {
        let tmp = tempfile::tempdir().unwrap();
        let root = tmp.path();
        fs::write(root.join("a.pgm"), pgm()).unwrap();
        let pgm = root.join("a.pgm");
        let png = root.join("a.png");
        let copy = root.join("b.png");
        let pgm = pgm.to_str().unwrap();
        let png = png.to_str().unwrap();
        let copy = copy.to_str().unwrap();
        assert_eq!(files(&["-4", pgm]).unwrap(), ExitCode::SUCCESS);
        let original = fs::read(png).unwrap();
        assert_eq!(files(&["-1", pgm]).unwrap(), ExitCode::FAILURE);
        assert_eq!(files(&["-1", png, "-o", copy]).unwrap(), ExitCode::SUCCESS);
        assert_eq!(fs::read(copy).unwrap(), original);
        assert_eq!(files(&["-1f", png]).unwrap(), ExitCode::SUCCESS);
        let forced = fs::read(png).unwrap();
        assert!(forced.len() > original.len());
        assert_eq!(decode(&forced), decode(&original));
        let out = root.join("out");
        assert_eq!(
            files(&["-r", root.to_str().unwrap(), "-d", out.to_str().unwrap()])
                .unwrap_err()
                .kind(),
            ErrorKind::ArgumentConflict
        );
        assert!(!out.exists());
    }

    #[test]
    fn apng_and_corrupt_crc_leave_source_untouched() {
        let tmp = tempfile::tempdir().unwrap();
        let path = tmp.path().join("in.png");
        let png = optimize(&pgm(), Options::default()).unwrap();
        for mut extra in [
            chunk(b"acTL", &[0, 0, 0, 1, 0, 0, 0, 0]),
            chunk(b"tEXt", b"Note\0test"),
        ] {
            if &extra[4..8] == b"tEXt" {
                extra[8] ^= 1;
            }
            let mut src = png.clone();
            src.splice(33..33, extra);
            fs::write(&path, &src).unwrap();
            assert_eq!(
                files(&["-sf", path.to_str().unwrap()]).unwrap(),
                ExitCode::FAILURE
            );
            assert_eq!(fs::read(&path).unwrap(), src);
        }
    }
}
