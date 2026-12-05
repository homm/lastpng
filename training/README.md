# MaxEffort row selection

The encoder scores five filters with an incremental DEFLATE probe. One network corrects their scores using the probe statistics, recent choices and eight ranges up to 255 rows ahead. The selected row becomes the history for the next decision.

## Run

Initialize the corpus with `git submodule update --init corpus`. Install Rust, a C compiler, Make and Python 3.12 with the packages in `training/requirements.txt`. Run these commands from the repository root.

```sh
make -C training validate
make -C training train
make -C training validate WEIGHTS=work/run/epoch12.f32le
```

Run the same training command again after an interruption. A missing or empty output directory starts a new run. Otherwise the trainer loads the latest completed epoch, including the optimizer and random generators. Checkpoints become visible only after writing finishes. Use a different `RUN` directory to start over. Set `WORKERS=4` to reduce the default of eight workers. The optional `--epochs` limit is absolute. Substitute an existing leader number in the validation example.

`make train` uses `tee -a` to show progress and append it to a log beside the run directory. For example, `RUN=work/run2` writes to `work/run2.log`. Running `train.py` directly only prints progress.

Validation checks decoded visible pixels and reports total PNG bytes on 48 images. The shipped model was selected on this split at epoch 99 and produced 5,390,257 bytes on ARM64. This split is a development set. Reserve unseen images for an independent final evaluation.

All runs share `work/filter-records.sqlite`. Each smaller result immediately replaces the record for that image, including its filter sequence. Only training images supply examples for learning. Start with fresh weights and the accumulated records using `make -C training train RUN=work/fresh`.

To start the architecture experiments from random weights, run the following commands in separate terminals. Each uses eight workers.

```sh
make -C training train RUN=work/run5-deep ARGS="--architecture deep"
make -C training train RUN=work/run6-projection6 ARGS="--architecture projection6"
```

`deep` adds a 12-unit ReLU layer immediately before the five outputs and has 1,449 trainable parameters. `projection6` widens the shared future-statistics projection from four to six and has 1,461 parameters. Checkpoints save the architecture, so subsequent resumes need no architecture argument. A conflicting argument is rejected. Both experiments retain the same training algorithm and shared records.

Export detects the checkpoint architecture. The six-unit projection folds into the existing production model format. The extra hidden layer exports 2,813 float32 values and currently runs only in the training encoder. The production library accepts the existing 2,657-value format. To validate a deep export, pass `ARGS="--architecture deep"` to `make -C training validate`.

Run `make -C training build` and `cd training && python3 -m unittest test_architecture` to check gradients and the exported Rust scorer against Python.

Workers share decoded images in memory and write row features directly into NumPy arrays. This trades memory for less decoding and interprocess traffic. Within each batch the longest jobs start first. Results are applied in the original order so scheduling does not change the optimizer trajectory.

## Export any epoch

Run `make -C training export EPOCH=99` to replace `models/rows.f32le` with the selected epoch from `work/run`. Specify `RUN` for another directory. Any completed epoch can be exported. Paths are relative to `training/`.

To inspect a candidate without replacing the library weights, run `make -C training export RUN=work/run2 EPOCH=99 WEIGHTS=/tmp/epoch99.f32le`, then `make -C training validate WEIGHTS=/tmp/epoch99.f32le`.

## Training

The 320 training paths and 48 validation paths are in `split.csv`. Greedy and the previous MaxEffort sizes are fixed reporting references. Each initial record is the smallest result from re-encoding up to three distinct archived filter sequences with MaxEffort. The filters are zlib-compressed bytes encoded as Base64. Empty sequences identify fixed-filter images. Training needs no benchmark database.

A new run initializes 1,293 trainable parameters randomly and computes input normalization by replaying the best known filters on training images with recorded sequences. Checkpoints retain these statistics when training resumes. The eight future ranges share a linear projection from 20 inputs to four. Each filter gets eight hidden activations. A joint layer of 12 units predicts five corrections. Weights, network arithmetic, gradients and Adam moments use float32. The probe retains float64 cost estimates. Export folds the linear projection into the first layer.

The baseline encodes each image with the production policy and retains the five scores per row. Fixed-filter images need no trial. For other images, three quarters of trials change one decision. If a smaller recorded sequence exists, the trainer picks a random disagreement and tries the recorded filter. Otherwise it tries the runner-up on a row sampled with probability proportional to `(0.18 + score gap)^-2`. Subsequent decisions follow the production policy using the changed history. The smaller complete PNG wins a pairwise logistic ranking update at the changed row, weighted by the absolute byte difference.

The remaining quarter of trials explore joint changes by sampling filters in a random contiguous window. The baseline size minus the trial size weights the sum of log-probability gradients inside the window.

Window sampling uses temperature 0.54 if the last pair for that image tied and 0.18 otherwise. Checkpoints retain this choice. The log reports how many pairs differed in size. The trainer normalizes the summed batch gradient and adds 0.25 times the independently normalized gradient from replaying training records, sampled in proportion to the remaining byte gap. Replay can therefore update the model even if all pairs tie. Smaller results replace records in SQLite, including during unsuccessful epochs. Validation records never supply lessons.

An epoch contains six batches of 16. Each run saves its own random image schedule. Four epochs cover all 320 images through 80 mandatory slots per epoch. Eight additional slots target the largest gaps and eight use weighted sampling. Each epoch reports its local result against the leader on the same 96 images. Every fourth epoch the trainer evaluates that epoch on the remaining 224 images. The signed epoch delta compares the full candidate to the previous leader. Only a smaller total across all 320 promotes a leader and triggers validation. The record count reports distinct training images improved during the epoch. The total sums the best sizes across all training images.

Every smaller training total becomes the leader. Only a cumulative saving of at least 512 bytes resets the plateau clock and sets a new reference learning rate. After 12, 24, 36 and 48 epochs without that saving, training restores the leader weights and clears Adam. The respective rates are 0.5, 2, 0.25 and 0.125 times the reference rate, capped at 0.006. During the second phase, half of single-row trials ignore the record and explore uncertain decisions. The random streams, image schedule and records continue across rollbacks. Training stops after 60 epochs without a qualifying improvement. Older checkpoints already stalled for 24 epochs enter the search phase at the next block boundary.

Keep the run directory together. It contains optimizer and random states, full evaluations and exported leader weights. Back up the shared record database separately. Resume from the latest completed state. To publish a selected leader, copy its exported file to `models/rows.f32le` and rerun validation.
