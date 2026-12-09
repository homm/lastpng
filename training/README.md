# MaxEffort row selection

The encoder scores five filters with an incremental DEFLATE probe. One network corrects their scores using the probe statistics, recent choices and eight ranges up to 255 rows ahead. The selected row becomes the history for the next decision. Training, replay and validation compress with DEFLATE Insane, matching the production MaxEffort PNG level. Their size cache is `work/split-320-48/results-insane.sqlite`; the previous `results.sqlite` cache was invalidated when switching compression levels.

## Run

Initialize the corpus with `git submodule update --init corpus`. Install Rust, a C compiler, Make and Python 3.12 with the packages in `training/requirements.txt`. Run these commands from the repository root.

```sh
make -C training validate
make -C training train
make -C training validate WEIGHTS=work/run/epoch12.f32le
```

Run the same training command again after an interruption. A missing or empty output directory starts a new run. Otherwise the trainer loads the latest completed epoch, including the optimizer and random generators. Checkpoints become visible only after writing finishes. Use a different `RUN` directory to start over. Set `WORKERS=4` to reduce the default of eight workers. The optional `--epochs` limit is absolute. Substitute an existing leader number in the validation example.

Pass `ARGS="--lr 0.000375"` to set the current and reference learning rate, clear Adam and gradient scales, and reset stale epochs to zero at the last completed epoch. Every start with `--lr` performs this reset, even when the same value was supplied before. Omit `--lr` to resume the saved optimizer and learning-rate schedule. Weights and epoch numbering are preserved. On every resume, the trainer rechecks the existing leader on Train and Valid and updates its saved sizes and the current checkpoint without adding an epoch or moving the run history.

`make train` uses `tee -a` to show progress and append it to a log beside the run directory. For example, `RUN=work/run2` writes to `work/run2.log`. Running `train.py` directly only prints progress.

Validation checks decoded visible pixels and reports total PNG bytes on 48 images. The shipped model was selected on this split at epoch 99 and produced 5,390,257 bytes on ARM64. This split is a development set. Reserve unseen images for an independent final evaluation.

All runs share `work/filter-records.sqlite`. Each smaller result immediately replaces the record for that image, including its filter sequence. Only training images supply examples for learning. Start with fresh weights and the accumulated records using `make -C training train RUN=work/fresh`.

On resume, a changed training membership resets Adam and stale epochs, retains weights and normalization, and rechecks the existing leader without adding an epoch. The selected paths are saved in checkpoints so ordinary subsequent resumes preserve the optimizer.

Architecture experiments live in separate worktrees on the `experiment/deep` and `experiment/projection6` branches. This checkout trains the production architecture. Run `make -C training build` and `cd training && python3 -m unittest test_model` to check gradients and the exported Rust scorer against Python.

Set `ARGS="--record-weight 0.25"` to change the record gradient multiplier. New runs default to 0.4; resumed runs use their saved value unless the argument overrides it. The value is printed at startup and saved in each checkpoint. Changing it alone preserves Adam, the learning rate and stale epochs. At a positive weight, each epoch starts with one separate Adam update from recorded filter sequences. PNG trials then produce one update per batch from whole-file size differences. A weight of 0 skips record-input preparation, gradients and the record Adam update, leaving one PNG update per batch. Combine both controls with `ARGS="--record-weight 0.25 --lr 0.000375"` when a reset is also needed.

Record inputs use forced recorded filters, so they do not depend on the network weights; a changed record invalidates the prepared inputs. Record gradients start individually as their inputs become ready. Baseline and sampled PNGs for an image run as separate tasks with the same network weights. Gradient sums retain input order. The record update finishes before PNG trials begin. On resume, leader Train, leader Valid and current-generation Train evaluations are queued together. The final Train evaluation starts before writing diagnostics; a promoted leader starts Valid evaluation before exporting weights. All work shares the configured worker pool.

Within a process, each decoded image shares one lazy prepared color representation between workers. Converted pixel buffers are retained instead of recomputed for each encode. Replaying recorded filters skips network inference; the cached lessons retain normalized inputs, Greedy priors and target filters instead of raw traces, so only weight-dependent gradients are recomputed. Record changes invalidate those lessons. Images with no learned filter choices reuse their size without another Rust encode or sampled trial; explicit pixel validation still encodes them. Successful size-cache lookups stay in memory and do not repeat SQLite reads or writes; misses are not cached, so results from other processes remain visible. Leader weights and validation sizes also remain in memory between epochs. None of these caches survive a process restart except the shared SQLite sizes.

Training always limits large updates while preserving weak signals. Compression and record gradients use separate moving scales. Each gradient is divided by the larger of its previous scale and current norm. The scale is then updated as `0.9 × previous + 0.1 × gradient norm`. The first nonzero norm initializes its scale. Both scales are saved in the checkpoint and restored automatically. Checkpoints without scales initialize them during subsequent updates.

Each epoch reports the number of PNG trial pairs with different sizes and the number of batches. Per-batch gradient norms and the largest individual sample contribution are appended to `gradient-diagnostics.csv` inside the run directory. The existing single-row diagnostic fields remain zero because training no longer makes single-row counterfactual proposals.

## Export any epoch

Run `make -C training export EPOCH=99` to replace `models/rows.f32le` with the selected epoch from `work/run`. Specify `RUN` for another directory. Any completed epoch can be exported. Paths are relative to `training/`.

To inspect a candidate without replacing the library weights, run `make -C training export RUN=work/run2 EPOCH=99 WEIGHTS=/tmp/epoch99.f32le`, then `make -C training validate WEIGHTS=/tmp/epoch99.f32le`.

## Training

The 320 training paths and 48 validation paths are in `split.csv`. Greedy and the previous MaxEffort sizes are fixed reporting references. Initial records are the smallest results from replaying saved benchmark, candidate and training-history filter sequences with DEFLATE Insane. The filters are zlib-compressed bytes encoded as Base64. Empty sequences identify fixed-filter images. Training needs no benchmark database.

A new run initializes 1,293 trainable parameters randomly and computes input normalization by replaying the best known filters on training images with recorded sequences. Checkpoints retain these statistics when training resumes. The eight future ranges share a linear projection from 20 inputs to four. Each filter gets eight hidden activations. A joint layer of 12 units predicts five corrections. Weights, network arithmetic, gradients and Adam moments use float32. The probe retains float64 cost estimates. Export folds the linear projection into the first layer.

The baseline encodes each image with the production policy after the record update. Fixed-filter images need no trial. Other images explore joint changes by sampling filters in a random contiguous window. Subsequent decisions use the changed history. The baseline size minus the trial size weights the sum of log-probability gradients inside the window. Recorded filters do not supply trial replacements for individual rows.

Window sampling uses temperature 0.54 if the last pair for that image tied and 0.18 otherwise. Checkpoints retain this choice. Both record and PNG gradients have independent moving scales. The record gradient is multiplied by 0.4 by default before its Adam update. Record lessons can update the model even if all PNG trial pairs tie. Smaller results replace records in SQLite, including during unsuccessful epochs. Validation records never supply lessons.

An epoch contains 20 batches of 20 images. Sixteen slots in each batch cover all 320 Train files exactly once in random order. The other four are sampled without replacement within the batch from the 40 worst files, excluding its 16 mandatory files. These 40 have the largest remaining fraction `(previous generation size - record size) / (Greedy size - record size)`, clipped to [0, 1]. The record scores 0; Greedy and worse results score 1. Files where Greedy equals the record score 0 regardless of the network result. Additional files may recur in later batches. The previous generation is the latest completed candidate, even if it did not become the leader. Every epoch evaluates its final network on all 320 Train files. Only a smaller total promotes a leader and triggers validation. The record count reports distinct training images improved during the epoch. The total sums the best sizes across all training images.

Every smaller training total becomes the leader. Only a cumulative saving of at least 512 bytes resets stale epochs to zero and sets a new reference learning rate. `STALE_EPOCH_STEP` in `train.py` controls the interval between rollbacks, currently 8 epochs. After 8, 16, 24 and 32 stale epochs, training restores the leader weights and clears Adam. The respective rates are 0.5, 2, 0.25 and 0.125 times the reference rate. The applied rollback stage is saved in checkpoints; resuming after a crossed threshold applies the current stage once. The random stream and records continue across rollbacks. Training stops after 60 stale epochs.

Keep the run directory together. It contains optimizer and random states, full evaluations and exported leader weights. Back up the shared record database separately. Resume from the latest completed state. To publish a selected leader, copy its exported file to `models/rows.f32le` and rerun validation.
