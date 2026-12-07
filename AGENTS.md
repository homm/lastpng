# Benchmarking

Use `bench/benchmark.py` for corpus benchmarks; it accepts a subset path via `--manifest corpus/subset.jsonl` (without it, the full corpus is used). Before running benchmarks, check `bench/full-arm64.sqlite` or `bench/full-amd64.sqlite` for applicable, up-to-date baseline results and reuse them. Run your own benchmarks in a separate temporary database outside the repository (for example, in `/tmp`); do not write to existing result databases. Measure only the necessary presets and avoid unnecessary repeated runs. See `bench/README.md` for commands.

# Code style

Run `cargo fmt` after any changes.
