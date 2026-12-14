# Benchmarking

Use `bench/benchmark.py` for corpus benchmarks. It accepts a subset path via `--manifest corpus/subset.jsonl` (without it, the full corpus is used). Full benchmark databases follow the naming convention `bench/<machine>-<corpus>.sqlite`. Before running benchmarks, check the matching database and reuse applicable, up-to-date baseline results.

Run your own benchmarks in a separate temporary database outside the repository (for example, in `/tmp`). Do not write to existing result databases. Measure only the necessary presets and avoid unnecessary repeated runs. See `bench/README.md` for commands.

# Code style

Run `cargo fmt` after any changes.

# Editing LastPNG's root `README.md` only

Treat existing prose as deliberate. Read the surrounding text to understand what the author wants the reader to take away. Preserve the author's voice, emphasis, and choice of comparisons. When updating facts or figures, keep the wording unless the new evidence changes the conclusion.

Review the diff from the reader's perspective. For each edit, ask what it improves. If you can't give a specific answer, keep the original wording.
