import csv
import hashlib
import io
import json
import struct
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import redirect_stdout
from pathlib import Path
from threading import Barrier, Event
from types import SimpleNamespace
from unittest.mock import patch
import zlib

import numpy as np

import train


class StripTrainingTests(unittest.TestCase):
    def test_strip_lr_decay_preserves_adam_and_weights_while_csv_tracks_current_epoch(self):
        teacher = dict(theta=np.zeros(train.PARAM_COUNT), mean=np.zeros(train.INPUT_COUNT),
                       inv=np.ones(train.INPUT_COUNT))
        rows = [dict(path="a", split="train", greedy=2100, max=1600, record=1850, filters=""),
                dict(path="b", split="valid", greedy=1000, max=800, record=750, filters="")]
        raw = np.zeros((1, train.TRACE_INPUTS))
        costs = np.array([[1, 2, 3, 4, 5]])
        sizes = [(2000, 900), (1800, 850)] + [(1900, 990)] * 23 + [(1488, 700)] + [(1900, 990)] * 128
        evaluations = [[(size, b"tags", None) for size in pair] for pair in sizes]
        log = io.StringIO()
        with tempfile.TemporaryDirectory() as directory, redirect_stdout(log), \
             patch.object(train, "HERE", Path(directory)), patch.object(train, "scheduled", side_effect=evaluations), \
             patch.object(train, "backward", return_value=(np.ones(train.PARAM_COUNT), 1.)):
            out = Path(directory) / "work/run"
            dataset = out / "labels"
            dataset.mkdir(parents=True)
            (dataset / "manifest.json").write_text('{"dataset_id":"test","teacher_checkpoint":"run/state98.npz","rows_per_strip":32}')
            args = SimpleNamespace(out=out, teacher=Path("state98.npz"), seed=17, rows_per_strip=32,
                                   epochs=24, lr=.001, loss=None)
            model = train.pack(**teacher)
            train.save_arrays(out / "state0.npz", **teacher)
            train.fit(args, None, rows, teacher, model, dataset, raw, costs)
            self.assertIn("Train 0 | Greedy -100 B | Max 20.00% | Records +150 B\n"
                          "Valid 0 | Greedy -100 B | Max 50.00% | Records +150 B\nEpoch 1 ", log.getvalue())
            self.assertIn("Epoch 2 +100 B\nTrain 1 | Greedy -300 B | Max 60.00% | Records +0 B\n"
                          "Valid 1 | Greedy -150 B | Max 75.00% | Records +100 B", log.getvalue())
            self.assertIn("Records improved 1, total 1,800", log.getvalue())
            args.lr, args.epochs = None, 50
            args.rows_per_strip = 48
            train.fit(args, None, rows, teacher, model, dataset, raw, costs)
            with np.load(out / "state25.npz") as saved:
                self.assertEqual(int(saved["step"]), 25)
                np.testing.assert_allclose(saved["theta"], .0245)
                self.assertEqual(int(saved["restart_epoch"]), 25)
                self.assertEqual(float(saved["base_lr"]), .0005)
            args.epochs = None
            train.fit(args, None, rows, teacher, model, dataset, raw, costs)
            self.assertEqual(train.latest_epoch(out), 153)
            db = train.connect(out.parent / "filter-records.sqlite")
            try:
                self.assertEqual(db.execute("SELECT path,size,tags FROM records ORDER BY path").fetchall(),
                                 [("a", 1488, b"tags"), ("b", 700, b"tags")])
            finally:
                db.close()
            self.assertIn("Stopped. Best training epoch 25", log.getvalue())
            for epoch, rate in [(50, .00025), (74, .000125), (98, .0000625), (122, .00003125), (146, .000015625)]:
                with np.load(out / f"state{epoch}.npz") as saved:
                    self.assertEqual(int(saved["step"]), epoch)
                    self.assertAlmostEqual(float(saved["lr"]), rate)
            with np.load(out / "state51.npz") as saved:
                self.assertEqual(int(saved["step"]), 51)
                self.assertEqual(float(saved["lr"]), .00025)
            with (out / "metrics.csv").open() as file:
                history = list(csv.DictReader(file))
            self.assertEqual(len(history), 153)
            self.assertNotIn("train_diff", history[0])
            self.assertNotIn("valid_diff", history[0])
            self.assertEqual([history[1][key] for key in ("train_greedy", "train_max_pct", "train_records")],
                             ["-200", "40.00", "100"])
            self.assertEqual([history[1][key] for key in ("valid_greedy", "valid_max_pct", "valid_records")],
                             ["-10", "5.00", "240"])
            self.assertEqual(history[-1]["valid_records"], "290")
            self.assertEqual(history[-1]["valid_max_pct"], "5.00")
            self.assertIn("Valid 25 | Greedy -300 B | Max 150.00% | Records +0 B", log.getvalue())
            self.assertEqual(history[-1]["leader"], "25")
            self.assertEqual(history[-1]["valid_png"], "990")
            self.assertEqual(float(history[-1]["lr"]), .000015625)
            args.lr, args.epochs = .0003, 153
            train.fit(args, None, rows, teacher, model, dataset, raw, costs)
            with np.load(out / "state153.npz") as saved:
                self.assertEqual(int(saved["step"]), 153)
                self.assertEqual(int(saved["restart_epoch"]), 153)
                self.assertEqual(float(saved["base_lr"]), .0003)

    def test_mix_previous_preserves_pairs_and_sample_count(self):
        old = np.arange(20, 29)[:, None]
        costs = old + np.arange(5)
        costs[0] = 0
        samples = []
        for _ in range(2):
            features = np.arange(10)[:, None]
            sizes = features + np.arange(5)
            train.mix_previous(features, sizes, old, costs, [17, 4])
            self.assertEqual(np.count_nonzero(features >= 21), 3)
            self.assertEqual(len(np.unique(features)), 10)
            np.testing.assert_array_equal(sizes, features + np.arange(5))
            samples.append(features)
        np.testing.assert_array_equal(*samples)

    def test_iterative_run_resumes_partial_expansion_and_restores_leader_adam(self):
        library = train.library()
        with tempfile.TemporaryDirectory() as directory, patch.object(train, "library", return_value=library), \
                redirect_stdout(io.StringIO()):
            root = Path(directory)
            here = root / "training"
            here.mkdir()
            (root / "corpus").mkdir()
            (here / "split.csv").write_text(
                "path,split,greedy,max,record,filters\na,train,2100,1600,1850,\nb,valid,1000,800,750,\n")
            (root / "corpus/a").write_bytes(bytes(20) + (810).to_bytes(4, "big"))
            out = here / "work/run"
            source = root / "state91.npz"
            train.save_arrays(source, theta=np.zeros(train.PARAM_COUNT), mean=np.zeros(train.INPUT_COUNT),
                              inv=np.ones(train.INPUT_COUNT))
            args = SimpleNamespace(out=out, teacher=source, seed=17, epochs=50, lr=None, loss=None,
                                   workers=1, labels_only=False, iterative=True, rows_per_strip=None, last_label_rounds=None,
                                   mix_previous=False)
            sizes = [2000, 1400] + [1600] * 49
            evaluations = [[(size, b"tags", None), (900, b"tags", None)] for size in sizes]
            proposals = []

            def encode(path, weights, mode, *, image, tags=None, window=None):
                self.assertEqual(path, "a")
                if mode == "score":
                    proposals.append(weights)
                    if len(proposals) == 4:
                        raise KeyboardInterrupt
                    return 100, bytes(512), np.zeros((512, train.TRACE_WIDTH), np.float32)
                self.assertEqual(mode, "force")
                self.assertEqual(weights, proposals[-1])
                return 100 + tags[0], bytes(window[0]) + tags, np.zeros((1, train.TRACE_WIDTH), np.float32)

            with patch.object(train, "HERE", here), patch.object(train.StripJob, "image",
                    return_value=SimpleNamespace(height=512)), patch.object(train, "encode", side_effect=encode), \
                    patch.object(train, "scheduled", side_effect=evaluations), \
                    patch.object(train, "backward", return_value=(np.ones(train.PARAM_COUNT), 1.)) as backward:
                with self.assertRaises(KeyboardInterrupt):
                    train.main(args)
                self.assertEqual(train.latest_epoch(out), 25)
                dataset = next(out.glob("strip-labels*"))
                shards = sorted(dataset.glob("*.npz"))
                self.assertEqual(len(shards), 2)
                with np.load(shards[0]) as first, np.load(shards[1]) as second:
                    self.assertEqual([len(first["rows"]), len(second["rows"])], [24, 16])
                    original = first["rows"].copy()
                args.teacher, args.iterative, args.rows_per_strip = None, False, None
                source.unlink()
                args.labels_only = True
                with redirect_stdout(io.StringIO()) as progress:
                    train.main(args)
                self.assertIn("32/48 rows labelled", progress.getvalue())
                self.assertIn("48/48 rows labelled", progress.getvalue())
                self.assertEqual(train.latest_epoch(out), 25)
                args.labels_only = False
                train.main(args)
                self.assertEqual(backward.call_args.kwargs["objective"], "weighted-huber")
                args.epochs, args.last_label_rounds = 51, 1
                with patch.object(train, "scheduled", return_value=evaluations[-1]):
                    train.main(args)
                self.assertEqual(len(backward.call_args.kwargs["targets"]), 32)
                with np.load(out / "state51.npz") as state:
                    self.assertEqual(int(state["label_rows"]), 32)
            leader = train.pack(**train.teacher_weights(out / "state1.npz"))
            self.assertNotEqual(proposals[0], leader)
            self.assertEqual(proposals[2:], [leader] * 5)
            with np.load(shards[0]) as first:
                np.testing.assert_array_equal(first["rows"][:24], original)
                self.assertEqual(np.bincount(first["label_epochs"]).tolist(), [0, 32])
                self.assertEqual(np.bincount(first["rounds"]).tolist(), [0, 0, 16, 16])
                self.assertEqual(len(set(first["rows"])), 32)
            for epoch, rate in [(14, .0004096), (26, .0008192), (38, .0004096), (50, .0008192)]:
                with np.load(out / f"state{epoch}.npz") as state:
                    self.assertEqual(int(state["step"]), 2)
                    np.testing.assert_allclose(state["m"], 1 - .9**2)
                    np.testing.assert_allclose(state["v"], 1 - .999**2)
                    np.testing.assert_allclose(state["theta"], .0008192 + rate, atol=1e-8)
            with (out / "metrics.csv").open() as file:
                history = list(csv.DictReader(file))
            self.assertEqual(len(history), 51)
            self.assertEqual([history[-1][k] for k in ("regret_bytes", "expensive_errors", "at_risk")],
                             ["0", "0", "0"])
            for epoch, count, rate in [(13, 1, .0008192), (14, 1, .0004096), (25, 1, .0004096),
                                       (26, 2, .0008192), (38, 2, .0004096), (50, 3, .0008192)]:
                row = history[epoch-1]
                self.assertEqual(int(row["label_round"]), count)
                self.assertEqual(int(row["label_epoch"]), int(count > 1))
                self.assertEqual(int(row["label_rows"]), 16 + count * 16)
                self.assertEqual(float(row["lr"]), rate)

    def test_iterative_improvement_keeps_lower_rate_until_another_24_stale_epochs(self):
        with tempfile.TemporaryDirectory() as directory, redirect_stdout(io.StringIO()):
            root = Path(directory)
            out = root / "work/run"
            dataset = out / "labels"
            dataset.mkdir(parents=True)
            (dataset / "manifest.json").write_text(json.dumps(dict(
                iterative=True, dataset_id="test", teacher_checkpoint="BandProbe", rows_per_strip=16)))
            args = SimpleNamespace(out=out, seed=17, epochs=39, lr=None, loss=None,
                                   labels_only=False, last_label_rounds=None, mix_previous=False)
            teacher = dict(theta=np.zeros(train.PARAM_COUNT), mean=np.zeros(train.INPUT_COUNT),
                           inv=np.ones(train.INPUT_COUNT))
            train.save_arrays(out / "state0.npz", **teacher)
            rows = [dict(path="a", split="train", greedy=2100, max=1600, record=1850, filters=""),
                    dict(path="b", split="valid", greedy=1000, max=800, record=750, filters="")]
            evaluations = [[(size, b"tags", None), (900, b"tags", None)]
                           for size in [2000] * 14 + [1400] * 129]
            labels = np.zeros((1, train.TRACE_INPUTS)), np.array([[1, 2, 3, 4, 5]])
            with patch.object(train, "HERE", root), patch.object(train, "collect", return_value=labels), \
                    patch.object(train, "scheduled", side_effect=evaluations):
                train.fit(args, None, rows, teacher, train.pack(**teacher), dataset, None, None)
                args.epochs = 150
                with redirect_stdout(io.StringIO()) as log:
                    train.fit(args, None, rows, teacher, train.pack(**teacher), dataset, None, None)
                self.assertIn("Stale epochs: 12 in this cycle, 36 since significant Train improvement", log.getvalue())
                self.assertEqual(train.latest_epoch(out), 142)
            with (out / "metrics.csv").open() as file:
                history = list(csv.DictReader(file))
            for epoch, rate in [(13, .0004096), (14, .0004096), (26, .0004096),
                                (27, .0002048), (38, .0002048), (39, .0008192),
                                (50, .0008192), (51, .0004096), (63, .0008192)]:
                self.assertEqual(float(history[epoch-1]["lr"]), rate)
            self.assertEqual(int(history[-1]["label_epoch"]), 14)
            for epoch in (27, 39):
                with np.load(out / f"state{epoch}.npz") as state:
                    self.assertEqual(int(state["step"]), 3)
                    self.assertEqual(int(state["restart_epoch"]), 14)
                    self.assertEqual(int(state["plateau_epoch"]), 14 if epoch == 27 else 38)

    def test_band_probe_start_matches_greedy_and_resumes_without_calibration(self):
        def chunk(kind, data):
            return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "input.png"
            pixels = np.random.default_rng(2).integers(0, 256, (32, 96), dtype=np.uint8)
            png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", 96, 32, 8, 0, 0, 0, 0))
            png += chunk(b"IDAT", zlib.compress(b"".join(b"\0" + row.tobytes() for row in pixels)))
            source.write_bytes(png + chunk(b"IEND", b""))
            rows = [dict(path=str(source), greedy=2000)]
            out = root / "run"
            dataset, teacher, model, limit = train.prepare_labels(out, None, rows, None, iterative=True)
            self.assertEqual(limit, 16)
            self.assertEqual(json.loads((dataset / "manifest.json").read_text())["teacher_checkpoint"], "BandProbe")
            _, tags, trace = train.encode(str(source), model, window=(0, 32))
            raw = trace[:, :train.TRACE_INPUTS].reshape(-1, train.INPUT_COUNT)
            np.testing.assert_array_equal(np.frombuffer(tags, np.uint8), raw[:, 3].reshape(32, 5).argmax(1))
            np.testing.assert_allclose(teacher["mean"], raw.astype(np.float64).mean(0), rtol=1e-6)
            x = np.clip((raw - teacher["mean"]) * teacher["inv"], -5, 5)
            prior = np.maximum(-.55 * raw[:, 0].reshape(-1, 5), -12)
            costs = np.tile(np.arange(5) * 100, (32, 1))
            _, costs, targets = train.strip_targets(costs, "weighted-huber")
            grad, _ = train.backward(teacher["theta"], x, prior=prior, targets=targets, costs=costs)
            self.assertTrue(np.any(train.parameters(grad)[4]))
            with patch.object(train, "normalization", side_effect=AssertionError):
                self.assertEqual(train.prepare_labels(out, None, rows, None)[2], model)

    def test_label_directory_freezes_teacher_and_geometry_but_allows_new_row_targets(self):
        rows = [{"path": "test.png"}]
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory) / "run"
            teacher = Path(directory) / "run4/state39.npz"
            teacher.parent.mkdir()
            np.savez(teacher, theta=np.zeros(train.PARAM_COUNT), mean=np.zeros(train.INPUT_COUNT),
                     inv=np.ones(train.INPUT_COUNT))
            named, _, model, limit = train.prepare_labels(out, teacher, rows, 16)
            self.assertEqual(limit, 16)
            self.assertFalse((out / "teacher.npz").exists())
            self.assertEqual(train.pack(**train.teacher_weights(out / "state0.npz")), model)
            self.assertEqual(named, out / "strip-labels_h512_overlap64")
            manifest = json.loads((named / "manifest.json").read_text())
            self.assertEqual(manifest["strips"], dict(height=512, overlap=64, tail="align_end", split_above=768))
            self.assertEqual(manifest["teacher_checkpoint"], "run4/state39.npz")
            self.assertEqual(manifest["rows_per_strip"], 16)
            self.assertEqual(train.prepare_labels(out, teacher, rows, 16)[0], named)
            np.savez(teacher, theta=np.ones(train.PARAM_COUNT), mean=np.zeros(train.INPUT_COUNT),
                     inv=np.ones(train.INPUT_COUNT))
            with self.assertRaisesRegex(ValueError, "different teacher"):
                train.prepare_labels(out, teacher, rows, 16)
            teacher.unlink()
            self.assertEqual(train.prepare_labels(out, None, rows, None)[2:], (model, 16))
            for target in (32, 48, 40, 64):
                self.assertEqual(train.prepare_labels(out, None, rows, target)[3], target)
            self.assertEqual(json.loads((named / "manifest.json").read_text()), manifest)
            with self.assertRaisesRegex(ValueError, "different label settings"):
                train.prepare_labels(out, None, [{"path": "other.png"}], None)
            manifest["rows_per_strip"] = 32
            (named / "manifest.json").write_text(json.dumps(manifest))
            with self.assertRaisesRegex(ValueError, "different label settings"):
                train.prepare_labels(out, None, rows, None)
        self.assertEqual(train.strips(1200), [(0, 512), (448, 960), (688, 1200)])

    def test_selection_adds_random_disputed_and_globally_distant_rows(self):
        model = train.pack(np.zeros(train.PARAM_COUNT), np.zeros(train.INPUT_COUNT), np.ones(train.INPUT_COUNT))
        x = np.zeros((80, train.TRACE_INPUTS), dtype=np.float32)
        x[:, 3] = 1
        x[:, 0] = np.linspace(0, 4, 80)
        saved = np.arange(48)
        tags = bytes([0] * 48 + [1] * 4 + [0] * 28)
        known = x[np.r_[0:48, 75:80]]
        reference = known, (known ** 2).sum(1)
        added = train.select_rows(tags, x, model, 17, saved, 64, reference)
        self.assertEqual(len(set(added)), 16)
        self.assertFalse(set(saved).intersection(added))
        self.assertEqual(set(added[8:12]), set(range(48, 52)))
        for index in range(12, 16):
            existing = np.vstack([known, x[added[:index]]])
            distance = ((x[:, None] - existing) ** 2).sum(2).min(1)
            self.assertAlmostEqual(distance[added[index]], distance.max(), places=5)

    def test_refresh_selects_two_largest_probe_gaps_and_two_random_disagreements(self):
        model = train.pack(np.zeros(train.PARAM_COUNT), np.zeros(train.INPUT_COUNT), np.ones(train.INPUT_COUNT))
        x = np.zeros((20, train.TRACE_INPUTS), np.float32)
        x[:, 3] = 1
        tags = bytes([1, 2, 4] + [1] * 9 + [0] * 8)
        x[0, train.INPUT_COUNT] = 10
        x[1, 2 * train.INPUT_COUNT] = 9
        x[2, 4 * train.INPUT_COUNT] = 8
        x[3, 3 * train.INPUT_COUNT] = 11

        def select(seed, tags=tags):
            return train.select_rows(tags, x, model, seed, [0], 9, None, refresh=True)

        chosen = select(17)
        self.assertEqual(chosen, select(17))
        self.assertEqual(len(set(chosen)), 8)
        self.assertNotIn(0, chosen)
        self.assertEqual(set(chosen[:2]), {1, 2})
        self.assertTrue(set(chosen[2:4]) <= set(range(3, 12)))
        self.assertNotEqual(set(chosen[2:4]), set(select(18)[2:4]))
        scarce = select(17, tags[:3] + bytes(17))
        self.assertEqual(set(scarce[:2]), {1, 2})
        self.assertEqual(len(set(scarce)), 8)

    def test_refresh_prioritizes_repeat_overrides_in_disjoint_pairs(self):
        model = train.pack(np.zeros(train.PARAM_COUNT), np.zeros(train.INPUT_COUNT), np.ones(train.INPUT_COUNT))
        x = np.zeros((16, train.TRACE_INPUTS), dtype=np.float32)
        x[:, 3] = 1
        tags = bytes([1, 2, 1, 1, 4, 4, 3, 0, 0, 0, 0, 0, 2, 0, 0, 0])
        for row, gap in [(0, 100), (1, 40), (2, 50), (3, 45), (4, 16), (5, 15), (6, 200), (12, 40)]:
            x[row, tags[row] * train.INPUT_COUNT] = np.log1p(gap)

        # Saved row 0 anchors 0->2. The overlapping 2->3 and distant 1->12 lose to 4->5.
        chosen = train.select_rows(tags, x, model, 17, [0], 9, None, refresh=True)
        self.assertEqual(chosen[:2], [2, 5])
        self.assertEqual(len(set(chosen)), 8)
        self.assertNotIn(0, chosen)
        # With one eligible pair, the other priority slot goes to the largest single gap.
        chosen = train.select_rows(tags, x, model, 17, [0, 3, 5, 12], 12, None, refresh=True)
        self.assertEqual(chosen[:2], [2, 6])

    def test_refresh_prioritizes_cost_then_drift_and_excludes_current_teacher(self):
        model = train.pack(np.zeros(train.PARAM_COUNT), np.zeros(train.INPUT_COUNT), np.ones(train.INPUT_COUNT))
        old = np.zeros((12, train.TRACE_INPUTS), np.float32)
        current = old.copy()
        current[:, 1] = np.arange(12) / 3
        sizes = np.zeros((12, 5), np.int64)
        sizes[:5, 0] = [99, 9, 8, 7, 6]
        epochs = np.zeros(12, dtype=int)
        epochs[0] = 79
        slots = train.refresh_slots(model, old, current, sizes, epochs, 79, 8)
        np.testing.assert_array_equal(slots, [1, 2, 3, 4, 11, 10, 9, 8])
        tags = bytes([0] * 4 + [1] * 4 + [0] * 4)
        chosen = train.select_rows(tags, current, model, 17, [0, 1], 10, None, refresh=True)
        self.assertEqual(set(chosen[:4]), {4, 5, 6, 7})
        self.assertEqual(chosen[4], 11)
        self.assertEqual(len(set(chosen)), 8)

    def test_refresh_shares_sixteen_slots_between_new_and_older_rows(self):
        model = train.pack(np.zeros(train.PARAM_COUNT), np.zeros(train.INPUT_COUNT), np.ones(train.INPUT_COUNT))
        with tempfile.TemporaryDirectory() as directory, ThreadPoolExecutor(1) as pool:
            root = Path(directory)
            # Height, saved rows, already measured this round, new rows, remeasurements.
            for height, saved, measured, new, refreshed in [
                (16, 16, 0, 0, 0), (19, 19, 0, 0, 3), (21, 21, 0, 0, 5), (32, 32, 0, 0, 16),
                (35, 32, 0, 3, 13), (48, 32, 0, 8, 8), (48, 20, 0, 12, 4), (48, 16, 0, 16, 0),
                (27, 20, 0, 7, 4), (48, 24, 8, 8, 0), (27, 24, 8, 3, 0),
            ]:
                expected = new + refreshed
                target = saved + new
                source = root / f"{height}.png"
                source.write_bytes(bytes(20) + height.to_bytes(4, "big"))
                path = str(source)
                key = hashlib.sha256(path.encode()).hexdigest()
                file = root / f"{key}-0-{height}.npz"
                train.save_arrays(file, source=hashlib.sha256(source.read_bytes()).hexdigest(),
                                  rows=np.arange(saved), features=np.zeros((saved, train.TRACE_INPUTS), np.float32),
                                  sizes=np.zeros((saved, 5), np.int64),
                                  rounds=np.r_[np.ones(saved-measured, int), np.full(measured, 2)],
                                  label_epochs=np.r_[np.full(16+measured, 79), np.zeros(saved-16-measured, int)],
                                  completed_round=2 if measured else 1)
                def encode(path, model, mode, *, image, tags=None, window=None):
                    if mode == "score":
                        return 100, bytes(height), np.zeros((height, train.TRACE_WIDTH), np.float32)
                    return 101, bytes(window[0]) + tags, np.zeros((1, train.TRACE_WIDTH), np.float32)
                with patch.object(train.StripJob, "image", return_value=SimpleNamespace(height=height)), \
                        patch.object(train, "encode", side_effect=encode) as calls, redirect_stdout(io.StringIO()) as log:
                    for _ in range(2):
                        train.collect(model, root, [dict(path=path, greedy=1)], 16, pool,
                                      label_epoch=79, label_round=2)
                    self.assertEqual(calls.call_count, 1 + 4 * expected if expected else 0)
                    self.assertIn(f"{target-expected}/{target} rows labelled", log.getvalue())
                with np.load(file) as result:
                    self.assertEqual(len(set(result["rows"])), target)
                    self.assertEqual(np.count_nonzero(result["rounds"][:saved] == 2), measured + refreshed)
                    self.assertEqual(np.count_nonzero(result["rounds"] == 2), measured + expected)
                    if measured:
                        self.assertTrue(np.all(result["sizes"][:saved] == 0))
                    self.assertTrue(np.all(result["rounds"][:16] == 1))

    def test_selection_fills_missing_disagreements_without_repeating_rows(self):
        model = train.pack(np.zeros(train.PARAM_COUNT), np.zeros(train.INPUT_COUNT), np.ones(train.INPUT_COUNT))
        x = np.zeros((9, train.TRACE_INPUTS), dtype=np.float32)
        x[:, 3] = 1
        added = train.select_rows(bytes(9), x, model, 17, [2], 9, None)
        self.assertEqual(len(added), 8)
        self.assertEqual(set(added), set(range(9)) - {2})

    def test_crop_preserves_encoder_input_and_expansion_reuses_labels(self):
        def chunk(kind, data):
            return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))

        def write_png(path, raw):
            png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", 12, len(raw), 8, 2, 0, 0, 0))
            png += chunk(b"IDAT", zlib.compress(b"".join(b"\0" + row.tobytes() for row in raw)))
            path.write_bytes(png + chunk(b"IEND", b""))

        raw = np.random.default_rng(7).integers(0, 256, (810, 12 * 3), dtype=np.uint8)
        model = train.pack(np.zeros(train.PARAM_COUNT), np.zeros(train.INPUT_COUNT), np.ones(train.INPUT_COUNT))
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source, crop = root / "source.png", root / "crop.png"
            # A locally four-color strip must keep the full image's RGB representation.
            mixed = raw.copy()
            mixed[:512] = np.tile(np.arange(4, dtype=np.uint8).repeat(3), 3)
            write_png(source, mixed)
            write_png(crop, mixed[:512])
            full = train.Image(source)
            local = train.encode(crop, model, "proposals", image=train.Image(crop))
            self.assertEqual(local[1], b"")
            prepared = train.encode(source, model, "proposals", image=full.strip(0, 512))
            self.assertEqual(len(prepared[1]), 512)
            self.assertEqual(train.encode(source, model, image=full)[:2],
                             train.encode(source, model, image=full.strip(0, 810))[:2])
            write_png(source, raw)
            write_png(crop, raw[123:635])
            image = train.Image(source).strip(123, 635)
            direct = train.encode(crop, model, "proposals", image=train.Image(crop))
            in_memory = train.encode(source, model, "proposals", image=image)
            self.assertEqual(in_memory[:2], direct[:2])
            self.assertEqual(len(in_memory[1]), 512)
            np.testing.assert_array_equal(in_memory[2], direct[2])

            def collect(directory, limit, workers=1):
                with ThreadPoolExecutor(workers) as pool:
                    return train.collect(model, directory, [{"path": str(source), "greedy": 1}], limit, pool)

            original_encode = train.encode
            barrier = Barrier(2, timeout=5)

            def concurrent_strips(*args, **kwargs):
                if args[2] == "score":
                    barrier.wait()
                return original_encode(*args, **kwargs)

            with patch.object(train, "encode", side_effect=concurrent_strips):
                features, costs = collect(root, 4, 2)
            seeded = root / "seeded"
            seeded.mkdir()
            shard = next(root.glob("*-0-512.npz"))
            (seeded / shard.name).write_bytes(shard.read_bytes())
            self.assertEqual((features.shape, costs.shape), ((8, train.TRACE_INPUTS), (8, 5)))
            with patch.object(train, "encode", wraps=original_encode) as encode:
                log = io.StringIO()
                with ThreadPoolExecutor(1) as pool, redirect_stdout(log):
                    expanded, expanded_costs = train.collect(model, root, [{"path": str(source), "greedy": 1}], 6, pool)
                self.assertIn("8/12 rows labelled", log.getvalue())
                self.assertIn("12/12 rows labelled", log.getvalue())
                self.assertEqual(sum(call.args[2] == "force" for call in encode.call_args_list), 16)
                encode.reset_mock()
                reused, reused_costs = collect(root, 4)
                encode.assert_not_called()
            np.testing.assert_array_equal(reused, expanded)
            np.testing.assert_array_equal(reused_costs, expanded_costs)
            original = np.r_[0:4, 6:10]
            np.testing.assert_array_equal(reused[original], features)
            np.testing.assert_array_equal(reused_costs[original], costs)

            with patch.object(train, "encode", wraps=original_encode) as encode:
                seeded_features, seeded_sizes = collect(seeded, 4)
                self.assertEqual(sum(call.args[2] == "force" for call in encode.call_args_list), 16)
            np.testing.assert_array_equal(seeded_features, features)
            np.testing.assert_array_equal(seeded_sizes, costs)
            self.assertEqual(len(list(seeded.glob("*.npz"))), 2)

            started = Event()
            stop = Event()

            def interrupt(*args, **kwargs):
                self.assertTrue(started.wait(timeout=5))
                stop.set()
                raise KeyboardInterrupt

            def interrupt_first_strip(*args, **kwargs):
                if args[2] == "force":
                    started.set()
                    self.assertTrue(stop.wait(timeout=5))
                return original_encode(*args, **kwargs)

            with patch.object(train, "encode", side_effect=interrupt_first_strip):
                with ThreadPoolExecutor(1) as pool, patch.object(train, "wait", side_effect=interrupt), \
                        patch.object(train, "Event", return_value=stop):
                    with self.assertRaises(KeyboardInterrupt):
                        train.collect(model, seeded, [{"path": str(source), "greedy": 1}], 6, pool)
            partial, partial_sizes = collect(seeded, 4)
            np.testing.assert_array_equal(partial, expanded[:10])
            np.testing.assert_array_equal(partial_sizes, expanded_costs[:10])
            with patch.object(train, "encode", wraps=original_encode) as encode:
                resumed, resumed_sizes = collect(seeded, 6)
                self.assertEqual(sum(call.args[2] == "force" for call in encode.call_args_list), 8)
            np.testing.assert_array_equal(resumed, expanded)
            np.testing.assert_array_equal(resumed_sizes, expanded_costs)

            # Expansion with coverage sampling must retain the same reference after Ctrl-C.
            expected_x, expected_y = collect(root, 10)
            started.clear()
            stop.clear()
            with patch.object(train, "encode", side_effect=interrupt_first_strip), \
                    patch.object(train, "wait", side_effect=interrupt), \
                    patch.object(train, "Event", return_value=stop):
                with self.assertRaises(KeyboardInterrupt):
                    collect(seeded, 10)
            with patch.object(train, "encode", wraps=original_encode) as encode:
                actual_x, actual_y = collect(seeded, 10)
                self.assertEqual(sum(call.args[2] == "force" for call in encode.call_args_list), 16)
            np.testing.assert_array_equal(actual_x, expected_x)
            np.testing.assert_array_equal(actual_y, expected_y)

    def test_weighted_huber_tolerance_applies_to_targets_and_dynamic_weights(self):
        sizes = np.array([[103, 100, 108, 109, 208], [24, 27, 30, 32, 29]])
        useful, costs, targets = train.strip_targets(sizes, "weighted-huber-8")
        np.testing.assert_array_equal(useful, [True, False])
        np.testing.assert_array_equal(costs, [[0, 0, 0, 1, 100]])
        expected = -np.log1p(np.array([[0, 0, 0, 1, 100]]) / 8.)
        np.testing.assert_allclose(targets, expected - expected.mean(), atol=1e-6)
        original, costs, _ = train.strip_targets(sizes, "weighted-huber")
        np.testing.assert_array_equal(original, [True, True])
        np.testing.assert_array_equal(costs, [[103, 100, 108, 109, 208], [24, 27, 30, 32, 29]])

    def test_weighted_huber_uses_current_regret_and_normalizes_within_batch(self):
        theta = np.zeros(train.PARAM_COUNT)
        x = np.zeros((15, train.INPUT_COUNT))
        prior = np.array([[.5, 0, 0, 0, 0], [0, .5, 0, 0, 0], [0, 0, .5, 0, 0]])
        costs = np.tile([50, 150, 50050, 100, 200], (3, 1))
        targets = -np.log1p((costs - 50) / 8.)
        targets -= targets.mean(1, keepdims=True)
        parts = [train.backward(theta, x[:5], prior=p[None], targets=y[None])
                 for p, y in zip(prior, targets)]
        grad, loss = train.backward(theta, x, prior=prior, targets=targets, costs=costs)
        gradients, losses = zip(*parts)
        weights = [1, 2, 16]
        np.testing.assert_allclose(grad, np.average(gradients, axis=0, weights=weights), atol=1e-12)
        self.assertAlmostEqual(loss, np.average(losses, weights=weights))

    def test_weighted_huber_discounts_only_confident_correct_choices(self):
        theta = np.zeros(train.PARAM_COUNT)
        x = np.zeros((25, train.INPUT_COUNT))
        prior = np.zeros((5, 5))
        prior[:, 0] = [0, .5, 1, 3, 0]
        prior[4, 1] = 3
        costs = np.tile([50, 150, 70, 80, 90], (5, 1))
        _, _, targets = train.strip_targets(costs, "weighted-huber")
        parts = [train.backward(theta, x[:5], prior=p[None], targets=y[None])
                 for p, y in zip(prior, targets)]
        grad, loss = train.backward(theta, x, prior=prior, targets=targets, costs=costs,
                                    objective="weighted-huber")
        gradients, losses = zip(*parts)
        weights = [1, .625, .25, .25, 2]
        expected = np.average(gradients, axis=0, weights=weights)
        # Only the first two rows have a dangerous rival, at deficits 1 and .5.
        expected[-5:] += np.array([1, -1, 0, 0, 0]) * 2 * .125 * 1.5 / 4
        np.testing.assert_allclose(grad, expected, atol=1e-12)
        self.assertAlmostEqual(loss, np.average(losses, weights=weights) + .125 * 1.25 / 4)

    def test_protection_uses_most_dangerous_rival_and_only_correct_rows(self):
        logits = np.array([[1., .98, .5, .3, -2.], [1., 0., 0., 0., 0.], [0., 1., 0., 0., 0.]])
        costs = np.tile([0, 1, 400, 100, 5000], (3, 1))
        loss, update = train.protection_loss(logits, costs)
        self.assertAlmostEqual(loss, .125 * 2 * .5**2 / 4)
        expected = np.zeros_like(logits)
        expected[0, [0, 2]] = [.0625, -.0625]
        np.testing.assert_allclose(update, expected)
        loss, _ = train.protection_loss(np.repeat(logits[:1], 5, axis=0), np.repeat(costs[:1], 5, axis=0))
        self.assertAlmostEqual(loss, .125 * 2 * .5**2)

    def test_label_metrics_use_byte_costs_and_all_rivals(self):
        logits = np.array([[1., .98, .5, .3, -2.], [1., 0., 0., 0., 0.],
                           [0., 1., 0., 0., 0.], [0., 0., 0., 1., 0.]])
        costs = np.tile([50, 51, 450, 150, 5050], (4, 1))
        metrics = train.label_metrics(np.zeros(train.PARAM_COUNT), np.zeros((20, train.INPUT_COUNT)), logits, costs)
        self.assertEqual(metrics, dict(regret_bytes=101, expensive_errors=1, at_risk=1))

    def test_expected_regret_averages_bytes_and_matches_negative_gradient(self):
        theta = np.zeros(train.PARAM_COUNT)
        x = np.zeros((10, train.INPUT_COUNT))
        prior = np.log([[1., 2., 3., 2., 2.], [4., 1., 1., 2., 2.]]) + 1000
        targets = np.array([[0., 0., 20., 30., 50.], [100., 0., 0., 50., 0.]])

        def evaluate(weights):
            return train.backward(weights, x, prior=prior, targets=targets, objective="expected-regret")

        grad, loss = evaluate(theta)
        self.assertAlmostEqual(loss, (22. + 50.) / 2)
        for i in range(-5, 0):
            change = np.zeros_like(theta)
            change[i] = 1e-5
            difference = evaluate(theta - change)[1] - evaluate(theta + change)[1]
            self.assertAlmostEqual(grad[i], difference / 2e-5)
        self.assertLess(evaluate(theta + .01 * grad)[1], loss)

    def test_ranking_accepts_any_cheapest_filter_with_a_full_margin(self):
        theta = np.zeros(train.PARAM_COUNT)
        x = np.zeros((5, train.INPUT_COUNT))
        targets = np.array([[1., 0., 1., -2., -3.]])
        prior = np.array([[-5., 0., 1., -1., -2.]])
        grad, loss = train.backward(theta, x, targets=targets, prior=prior, objective="ranking")
        self.assertEqual(loss, 0.)
        np.testing.assert_array_equal(grad, np.zeros_like(theta))

    def test_ranking_weights_violations_and_ignores_distant_losers(self):
        theta = np.zeros(train.PARAM_COUNT)
        x = np.zeros((5, train.INPUT_COUNT))
        targets = np.array([[1., 0., 1., -2., -3.]])
        prior = np.array([[-5., .5, 1., 1.5, -2.]])
        grad, loss = train.backward(theta, x, targets=targets, prior=prior, objective="ranking")
        self.assertAlmostEqual(loss, (.5 + 3 * 1.5) / 4)
        np.testing.assert_allclose(grad[-5:], [0., -.25, 1., -.75, 0.])
        _, improved = train.backward(theta + .1 * grad, x, targets=targets, prior=prior, objective="ranking")
        self.assertLess(improved, loss)

    def test_cost_gradient_increases_preference_for_cheapest_filter(self):
        theta = np.zeros(train.PARAM_COUNT, dtype=np.float64)
        x = np.zeros((5, train.INPUT_COUNT))
        prior = np.zeros((1, 5))
        targets = np.array([[.5, .4, .1, -.3, -.7]])
        grad, initial = train.backward(theta, x, targets=targets, prior=prior)
        direction = np.array([1., -1., 1., -1., 1.])
        change = np.r_[np.zeros(train.PARAM_COUNT - 5), direction]
        _, plus = train.backward(theta + 1e-6 * change, x, targets=targets, prior=prior)
        _, minus = train.backward(theta - 1e-6 * change, x, targets=targets, prior=prior)
        self.assertAlmostEqual(float(grad @ change), (minus - plus) / 2e-6)
        updated = theta + .1 * grad
        _, loss = train.backward(updated, x, targets=targets, prior=prior)
        self.assertLess(loss, initial)
        self.assertEqual(int(np.argmax(updated[-5:])), 0)


if __name__ == "__main__":
    unittest.main()
