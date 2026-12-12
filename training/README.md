# MaxEffort row selection

The encoder scores five filters with an incremental DEFLATE probe. One network corrects their scores using the probe statistics, recent choices and eight ranges up to 255 rows ahead. The selected row becomes the history for the next decision. Training, replay and validation compress with DEFLATE Insane, matching the production MaxEffort PNG level. Their size cache is `work/split-320-48/results-insane.sqlite`; the previous `results.sqlite` cache was invalidated when switching compression levels.

## Run

Initialize the corpus with `git submodule update --init corpus`. Install Rust, a C compiler, Make and Python 3.12 with the packages in `training/requirements.txt`. Run these commands from the repository root.

```sh
make -C training validate
make -C training train RUN=work/strip-supervised-round2 ARGS=""
make -C training validate WEIGHTS=work/strip-supervised-round2/model.f32le
```

From `training/`, use `make train RUN=work/strip-supervised-round2 ARGS=""` to resume. Omit `TEACHER` to start a new run from BandProbe, or specify `TEACHER=path/to/stateNN.npz` to initialize from a checkpoint. The trainer loads the run's frozen teacher, collects missing labels and resumes from the latest completed epoch. Set `WORKERS=4` to reduce the default of eight workers.

## Iterative training

From `training/`, start a clean run with the best Weighted Huber checkpoint:

```sh
make train RUN=work/strip-iterative TEACHER=work/strip-supervised-round2-weighted/state91.npz WORKERS=14 ARGS="--iterative"
```

Resume with `make train RUN=work/strip-iterative WORKERS=14`. The initial model becomes epoch zero with fresh Adam, Weighted Huber and LR 0.0008192. The first round labels up to 16 rows per strip. After 24 epochs without a cumulative Train improvement of at least 512 bytes, the current Train leader selects and measures up to 16 additional distinct rows on every eligible strip. The leader supplies both the prefix and continuations for the new labels. Training keeps the latest weights and Adam state. The first expansion preserves LR. Further consecutive plateaus also halve LR. A cumulative improvement of 512 bytes restarts the plateau clock. Training stops after 128 epochs without such an improvement.

Pass `ARGS="--last-label-rounds 3"` on each invocation to train on the latest three rounds. Round boundaries follow the 16-row increments even when the leader stays the same. Earlier labels stay on disk and still participate in row selection. Omit the option to train on all rounds. The CSV column `label_rows` counts selected rows before filtering ties.

Alternatively, pass `ARGS="--mix-previous"` to replace a quarter of the latest round's non-tied samples with random non-tied samples from the preceding round. Sampling is without replacement and fixed by the run seed and round number. The first round uses all its rows.

The same command resumes interrupted rounds. Each strip saves its rows atomically, with the producing epoch in `label_epochs`. The training log includes label progress. In `metrics.csv`, `label_round` starts at one, `label_epoch` identifies the last round's labeler, and `label_rows` counts all accumulated labels before filtering ties. Only Train strips are labelled. Both splits are evaluated as whole PNGs.

## Train on measured strip costs

```sh
make -C training label-strips RUN=work/strip-supervised
make -C training train RUN=work/strip-supervised
```

The encoder chooses the output pixel format, palette and transparency once for the full Train image. Images taller than 768 rows are then split in memory into 512-row strips at the original width with 64 rows of overlap. The last strip is aligned to the image end and may have a larger overlap. Smaller images are labelled whole. For every four new rows on a strip, reserve one random disagreement between the frozen teacher and BandProbe, sample two other rows uniformly, and select one for coverage. Unfilled disagreement slots and any remainder go to uniform sampling. Coverage selection maximizes the nearest Euclidean distance in normalized, clipped model inputs to rows already selected on this strip. Expansions also compare against previously labelled rows across Train. The per-strip counts in `selection.json` freeze this reference set for resuming the same target after an interruption. No Valid rows or additional models are used. Each label contains the input features and five measured PNG sizes. After forcing one filter, the frozen teacher selects the remaining rows. Strip pixels are never written to disk.

For a BandProbe start, one pass over whole Train images calibrates the inputs. The seed initializes the hidden layers. Zero output weights and biases preserve the BandProbe choice until training starts. Resuming uses the saved snapshot without recalibration.

The first invocation saves teacher weights and normalization in `$(RUN)/state0.npz` and records the initial row target (default 32) in `strip-labels_h512_overlap64/manifest.json`. The first full evaluation adds scores and fresh Adam state to epoch zero. A different teacher, strip geometry, label version, encoder build or Train list requires a new run directory.

Run `make label-strips RUN=work/strip-supervised ARGS="--rows-per-strip 48"` to add missing rows. Each request sets a target for that invocation. After a partial expansion from 32 to 48, requesting 40 keeps completed strips at 48 and expands the others to 40. Workers process strips independently, including strips from the same PNG. Each completed strip atomically replaces its own label file. Ctrl-C cancels queued work and lets active workers finish their current strips. Repeat the command to finish expansion. Plain `make train RUN=work/strip-supervised` uses the initial target and all additional saved rows. Each epoch shuffles individual labelled rows across strips. Evaluation and records use whole PNGs.

Both `make train` and `make label-strips` append to `$(RUN).log`. Intermediate file, strip and row counters are printed at most once every five seconds. Start and completion messages are immediate. The row counter shows completed rows across all PNGs divided by the requested total, including saved rows from the start. Short strips contribute their height and fixed-filter strips contribute zero. Saved rows beyond the target remain available for training. Watch progress with `tail -f work/strip-iterative.log`.

Each epoch updates the model on cached labels using a Huber loss on centered log byte costs. It then evaluates uncut Train and Valid PNGs. The smallest Train total selects the leader exported as `model.f32le` inside the run. The initial evaluation and each epoch update shared records for whole Train and Valid PNGs. The `Records improved` count and total refer to Train. Records are used only for reporting and tracking whole-image compression.

Use `--loss weighted-huber` to weight each row by `1 + min(15, (regret / 100)^1.2)`. Regret is the current model's selected size minus the smallest measured size for that row, in bytes. Weights are normalized to mean one within each batch. The default is `huber`. The run saves its objective and restores it on resume. Compare PNG sizes across objectives since their loss values use different weights.

Use `--loss weighted-huber-8` to apply an 8-byte tolerance to both the log targets and the dynamic weights. The effective regret is `max(0, extra_bytes - 8)`. Rows where all five choices are within 8 bytes of the minimum are skipped. Saved measurements and whole-image evaluation remain unchanged.

Use `--loss ranking` for a cost-sensitive pairwise hinge loss. For each row, the highest-scoring cheapest filter should lead every more expensive filter by at least one score point. Each shortfall is weighted by `log1p(extra_bytes / 8)`. Sum the penalties and divide by four per row. Tied cheapest filters incur no penalty against each other. This objective uses no dynamic row weights.

Use `--loss expected-regret` to minimize the mean expected extra bytes per labelled row. The five scores are converted to probabilities with softmax at temperature 1. Each filter's cost is its measured size minus the row minimum, without logarithms, clipping or extra row weights. The encoder still chooses the highest score deterministically.

New runs save the teacher as epoch 0 and start training at epoch 1 with LR 0.0016384. The teacher's original epoch still determines the shuffle sequence. Older runs retain their original numbering. An optional `--epochs N` caps the round at N training epochs. Resume without `--lr` to preserve the schedule. An explicit `--lr` starts a new plateau window and preserves Adam.

`make train` appends to `$(RUN).log`. Each Epoch line compares the current Train total with the previous leader. The following Train and Valid lines describe the resulting leader. In `metrics.csv`, each row reports the current epoch's sizes and comparisons after record updates. For each split, `*_greedy` and `*_records` show signed byte differences and `*_max_pct` shows the percentage of Max savings achieved. The `leader` column identifies the best Train epoch so far.

## Export any epoch

Run `make -C training export EPOCH=99` to replace `models/rows.f32le` with the selected epoch from `work/run`. Specify `RUN` for another directory. Any completed epoch can be exported. Paths are relative to `training/`.

To inspect a candidate without replacing the library weights, run `make -C training export RUN=work/run2 EPOCH=99 WEIGHTS=/tmp/epoch99.f32le`, then `make -C training validate WEIGHTS=/tmp/epoch99.f32le`.

## Training

The 320 training paths and 48 validation paths are in `split.csv`. Greedy and the previous MaxEffort sizes are fixed reporting references. Initial records are the smallest results from replaying saved benchmark, candidate and training-history filter sequences with DEFLATE Insane. The filters are zlib-compressed bytes encoded as Base64. Empty sequences identify fixed-filter images. Training needs no benchmark database.

Each run starts with the frozen teacher weights and input normalization. Each epoch shuffles the labelled rows and evaluates the resulting model on complete Train and Valid images.

Every smaller training total becomes the leader for reporting and export. A cumulative saving of at least 512 bytes resets the plateau counter and sets a new reference learning rate. Every 24 stale epochs the trainer halves the current rate while keeping the current weights, Adam moments and step count. Training stops after 128 stale epochs. Checkpoints from older schedules start a fresh plateau window at their saved rate.

Keep the run directory together. It contains optimizer state, the shuffle seed, full evaluations and exported leader weights. Back up the shared record database separately. Resume from the latest completed state. To publish a selected leader, copy its exported file to `models/rows.f32le` and rerun validation.
