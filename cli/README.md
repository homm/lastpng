# LastPNG CLI

Optimize static PNG files and convert binary PBM, PGM, PPM and PAM images to PNG.

```sh
cargo install lastpng-cli
lastpng image.png
lastpng -6 -r assets/ --outdir dist/
lastpng -n -j 4 -r assets/
lastpng -2 -o output.png input.ppm
lastpng --exact -s input.png -o output.png
lastpng -3 < input.png > output.png
```

Choose one level from `-1` (fastest) through `-6` (highest effort). The default is `-3`.
Visible colors and alpha are preserved. Use `--exact` to preserve color samples at zero alpha too.

PNG files are replaced in place only if smaller. With `-o FILE` or `-d DIR`, the smaller
candidate is written even when it is the original. Explicit destinations can be overwritten.
Use `-f` to always use the new encoding. Netpbm files produce sibling `.png` files by default
and will not overwrite an existing sibling without an explicit destination.
Samples with nonstandard MAXVAL are scaled to the nearest 8- or 16-bit PNG value.

`-s` removes descriptive metadata from both candidates, keeping display information,
pixel density and EXIF orientation and resolution. The original candidate keeps its IDAT
bytes. Without `-s`, the encoder copies compatible metadata, including unknown chunks
marked safe to copy. APNG is rejected. The decoded PNG raster is limited to 512 MiB.

Use `-r` to walk directories, `-j N` to limit concurrent files, and `-n` to preview
without writing. Directory inputs retain their relative layout under `--outdir`.
Separate `-d` and `-o` from their paths with a space. Use `-q` for errors only or
`-v` for dimensions, input and output formats, file sizes and
decode and encode times. The batch summary totals sizes and times across
successful files, including in dry runs. The `real` time covers the whole
batch, including directory traversal and file I/O. With parallel jobs,
the summed decode and encode times can exceed `real`.
Exit codes are 0 for success (including
unchanged files), 1 for processing errors and 2 for invalid arguments.

With no file and piped input, or with `-`, the CLI reads stdin. Standard output
(`-c`, `-o -`, or the default for stdin) always streams the new encoding.
Diagnostics go to stderr.

## Rust

The package also exposes `lastpng_cli::optimize(input, options)` and
`lastpng_cli::optimize_to(input, options, writer)`. Set `Options::force` to stream
the encoded PNG to a writer without comparing sizes.
