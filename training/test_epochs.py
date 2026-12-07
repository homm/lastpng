import base64
import csv
import json
import tempfile
import unittest
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from threading import Event
from unittest.mock import patch

import numpy as np

import train


class EpochTests(unittest.TestCase):
    def test_worst_files_balance_byte_gap_and_fraction_of_record_size(self):
        records = np.array([10000, 100, 10000, 100])
        previous = records + [1000, 20, 100, 1]
        # Scores are 10, 2, 1, and .1, unlike either bytes or fractions alone.
        np.testing.assert_array_equal(train.worst_files(previous, records), [0, 1, 2, 3])

    def test_worst_files_keep_large_scores_and_stable_ties_and_ignore_improvements(self):
        records = np.array([100, 400, 100, 100, 100, 100])
        previous = np.array([110, 420, 100, 99, 150, 200])
        np.testing.assert_array_equal(train.worst_files(previous, records), [5, 4, 0, 1, 2, 3])

    def test_worst_files_select_only_the_highest_forty_scores(self):
        records = np.full(45, 100)
        previous = records + np.arange(45)
        np.testing.assert_array_equal(train.worst_files(previous, records), np.arange(44, 4, -1))

    def test_each_epoch_covers_train_once_plus_four_distinct_worst_files_per_batch(self):
        hardest = np.arange(40)
        batches = train.epoch_batches(320, hardest, np.random.default_rng())
        self.assertEqual(batches.shape, (20, 20))
        np.testing.assert_array_equal(np.sort(batches[:, :16].ravel()), np.arange(320))
        for batch in batches:
            self.assertEqual(len(set(batch)), 20)
            self.assertTrue(set(batch[16:]).issubset(set(hardest)))

    def test_record_update_precedes_png_trials_and_full_epoch_uses_previous_candidate(self):
        with tempfile.TemporaryDirectory() as directory, ThreadPoolExecutor(8) as pool:
            here = Path(directory)
            out = here / "work/run"
            out.mkdir(parents=True)
            paths = [str(i) for i in range(320)]
            labels = base64.b64encode(zlib.compress(b"\1")).decode()
            with (here / "split.csv").open("w") as file:
                writer = csv.writer(file)
                writer.writerow(["path", "split", "greedy", "max", "record", "filters"])
                for i in range(368):
                    writer.writerow([str(i), "train" if i < 320 else "valid", 100, 90, 80, labels])
            state = dict(theta=np.full(1293, .01, dtype=np.float32), mean=np.zeros(210), inv=np.ones(210),
                         m=np.zeros(1293), v=np.zeros(1293), step=0, leader=0, restart_epoch=1,
                         lr=.00075, base_lr=.00075, anchor_bytes=28800, previous=np.full(320, 90),
                         train_paths=np.array(paths), record_weight=.9,
                         rng=json.dumps(np.random.default_rng().bit_generator.state))
            np.savez(out / "state0.npz", **state)
            state["theta"] = np.full(1293, .02, dtype=np.float32)
            np.savez(out / "state1.npz", **state)
            original_checkpoint = (out / "state1.npz").read_bytes()
            args = SimpleNamespace(out=out, validate=False, lr=None, record_weight=.15, epochs=2)
            events, ranks, sampled, evaluations, replayed = [], [], [], [], []
            batches = []
            trial_started = {p: Event() for p in paths}
            prefetched = Event()
            overlap = {}
            check_overlap = True
            original_batches = train.epoch_batches

            def planned(count, hardest, rng):
                np.testing.assert_array_equal(hardest, np.arange(40))
                result = original_batches(count, hardest, rng)
                batches.extend(result)
                overlap["blocked"] = str(result[0][0])
                overlap["next"] = str(next(i for i in result[1] if i not in result[0]))
                return result

            def encoded(path, model, mode="score", tags=b"", **kwargs):
                if mode == "replay":
                    replayed.append(path)
                    if path == overlap.get("next"):
                        prefetched.set()
                    return 80, tags, np.zeros((1, 1055), dtype=np.float32)
                is_leader = np.isclose(np.frombuffer(model, dtype="<f4")[420], .01)
                size = 90 if is_leader else 99 if int(path) < 40 else 95
                if mode == "score" and events and len(ranks) < 400:
                    ranks.append((path, model))
                    if check_overlap and path == overlap["blocked"]:
                        self.assertTrue(trial_started[path].wait(5), "Trial must run while its baseline is pending")
                        self.assertTrue(prefetched.wait(5), "Next batch inputs must start before current trials finish")
                    return size, b"\0", None
                if mode == "sample":
                    sampled.append(path)
                    trial_started[path].set()
                    return 99, b"\2", np.zeros((1, 1055), dtype=np.float32)
                self.assertEqual(mode, "score")
                evaluations.append(path)
                return size, b"\0", None

            def gradient(rows, theta, mean, inv, tags=None):
                events.append("record" if tags is not None else "png")
                return np.ones_like(theta)

            def record_gradient(prepared, theta):
                events.append("record")
                return np.ones_like(theta)

            with patch.object(train, "HERE", here), patch.object(train, "encode", side_effect=encoded), \
                 patch.object(train, "gradient", side_effect=gradient), \
                 patch.object(train, "record_gradient", side_effect=record_gradient), \
                 patch.object(train, "image_for", return_value=SimpleNamespace(height=1, fixed_size=None)), \
                 patch.object(train, "epoch_batches", side_effect=planned):
                train.train(args, pool)
            cursor = 0
            for _ in range(20):
                self.assertEqual(events[cursor:cursor + 20], ["record"] * 20)
                cursor += 20
                count = 0
                while cursor < len(events) and events[cursor] == "png":
                    cursor += 1
                    count += 1
                self.assertLessEqual(count, 20)
            self.assertEqual(cursor, len(events))
            for i, batch in enumerate(batches):
                self.assertEqual({p for p, _ in ranks[i * 20:(i + 1) * 20]}, {str(p) for p in batch})
            self.assertEqual(len(sampled), 400)
            self.assertTrue(set(replayed).issubset(set(paths)))
            self.assertEqual(len(replayed), 320)
            self.assertNotEqual(ranks[0][1], train.pack(state["theta"], state["mean"], state["inv"]))
            self.assertEqual(len(evaluations), 320 + 48 + 320 + 320)
            self.assertEqual(set(evaluations[-320:]), set(paths))
            with np.load(out / "state2.npz") as saved:
                parallel_state = dict(saved)
                self.assertEqual(int(saved["step"]), 40)
                self.assertEqual(int(saved["leader"]), 0)
                self.assertEqual(float(saved["record_weight"]), .15)
                np.testing.assert_array_equal(saved["latest_sizes"], [99] * 40 + [95] * 280)
            (out / "state2.npz").unlink()
            (out / "state1.npz").write_bytes(original_checkpoint)
            check_overlap = False
            events.clear()
            ranks.clear()
            with ThreadPoolExecutor(1) as serial, patch.object(train, "HERE", here), \
                 patch.object(train, "encode", side_effect=encoded), \
                 patch.object(train, "gradient", side_effect=gradient), \
                 patch.object(train, "record_gradient", side_effect=record_gradient), \
                 patch.object(train, "image_for", return_value=SimpleNamespace(height=1, fixed_size=None)):
                train.train(args, serial)
            with np.load(out / "state2.npz") as saved:
                for key in parallel_state:
                    np.testing.assert_array_equal(saved[key], parallel_state[key], err_msg=key)
            args.epochs = 3
            args.record_weight = 0.
            def png_only(path, model, mode="score", seed=0, **kwargs):
                if mode == "replay":
                    raise AssertionError("Disabled record lessons must not prepare inputs")
                return encoded(path, model, mode, **kwargs)
            with patch.object(train, "HERE", here), patch.object(train, "encode", side_effect=png_only), \
                 patch.object(train, "gradient", side_effect=gradient), \
                 patch.object(train, "record_gradient", side_effect=AssertionError("Disabled record gradient")), \
                 patch.object(train, "prepare_record", side_effect=AssertionError("Disabled record preprocessing")), \
                 patch.object(train, "image_for", return_value=SimpleNamespace(height=1, fixed_size=None)):
                train.train(args, pool)
            with np.load(out / "state3.npz") as saved:
                self.assertEqual(float(saved["record_weight"]), 0.)
                self.assertEqual(int(saved["step"]), 60)
                self.assertEqual(float(saved["guide_scale"]), float(parallel_state["guide_scale"]))

            args.epochs = 4
            args.record_weight = .15
            replayed.clear()
            sampled.clear()

            def fixed_encoded(path, model, mode="score", seed=0, **kwargs):
                if path == "319":
                    self.assertEqual(mode, "score", "Fixed images must not replay stale record filters or sample")
                    return 95, b"", None
                return encoded(path, model, mode, **kwargs)

            with patch.object(train, "HERE", here), patch.object(train, "encode", side_effect=fixed_encoded), \
                 patch.object(train, "gradient", side_effect=gradient), \
                 patch.object(train, "record_gradient", side_effect=record_gradient), \
                 patch.object(train, "image_for", side_effect=lambda path: SimpleNamespace(
                     height=1, fixed_size=95 if path == "319" else None)):
                train.train(args, pool)
            self.assertNotIn("319", replayed)
            self.assertNotIn("319", sampled)
            self.assertIn("318", replayed)


if __name__ == "__main__":
    unittest.main()
