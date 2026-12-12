import csv
import json
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

import train


class ResumeTests(unittest.TestCase):
    def test_twenty_four_epoch_rollbacks_catch_crossed_threshold_once_and_preserve_resume(self):
        with tempfile.TemporaryDirectory() as directory, ThreadPoolExecutor(1) as pool:
            here = Path(directory)
            run = here / "work/run"
            run.mkdir(parents=True)
            paths = [str(i) for i in range(320)]
            with (here / "split.csv").open("w") as file:
                writer = csv.writer(file)
                writer.writerow(["path", "split", "greedy", "max", "record", "filters"])
                for i in range(368):
                    writer.writerow([str(i), "train" if i < 320 else "valid", 100, 90, 80, ""])
            state = dict(theta=np.zeros(train.PARAM_COUNT, dtype=np.float32),
                         mean=np.zeros(train.INPUT_COUNT), inv=np.ones(train.INPUT_COUNT),
                         m=np.ones(train.PARAM_COUNT), v=np.ones(train.PARAM_COUNT), step=280, leader=0, restart_epoch=0,
                         lr=.006, base_lr=.006, anchor_bytes=30400, previous=np.full(320, 95),
                         train_paths=np.array(paths), rng=json.dumps(np.random.default_rng().bit_generator.state))
            np.savez(run / "state0.npz", **state)
            state["theta"] = np.ones(train.PARAM_COUNT, dtype=np.float32)
            np.savez(run / "state23.npz", **state)
            args = SimpleNamespace(out=run, validate=False, lr=None, record_weight=None, epochs=97)
            def encoded(path, model, mode="score", seed=0, **kwargs):
                return 95, b"", np.empty((0, train.TRACE_WIDTH), dtype=np.float32)
            with patch.object(train, "HERE", here), patch.object(train, "encode", side_effect=encoded), \
                 patch.object(train, "image_for", return_value=SimpleNamespace(height=1, fixed_size=None)):
                train.train(args, pool)
                with np.load(run / "state24.npz") as saved:
                    self.assertEqual(int(saved["rollback_stage"]), 0)
                    self.assertEqual(int(saved["step"]), 300)
                    self.assertAlmostEqual(float(saved["lr"]), .006)
                for epoch, stage, rate in ((25, 1, .003), (49, 2, .012), (73, 3, .0015), (97, 4, .00075)):
                    with np.load(run / f"state{epoch}.npz") as saved:
                        self.assertEqual(int(saved["rollback_stage"]), stage)
                        self.assertEqual(int(saved["step"]), 20)
                        self.assertEqual(float(saved["record_weight"]), .4)
                        self.assertAlmostEqual(float(saved["lr"]), rate)
                        np.testing.assert_array_equal(saved["theta"], 0)
                args.epochs = 98
                train.train(args, pool)
                with np.load(run / "state98.npz") as saved:
                    self.assertEqual(int(saved["step"]), 40)
                    self.assertEqual(int(saved["rollback_stage"]), 4)

    def test_resume_rechecks_sizes_and_resets_adam_only_for_explicit_lr_or_changed_membership(self):
        with tempfile.TemporaryDirectory() as directory:
            here = Path(directory) / "training"
            run = here / "work/run2"
            run.mkdir(parents=True)
            with (here / "split.csv").open("w") as f:
                writer = csv.DictWriter(f, fieldnames=["path", "split", "greedy", "max", "record", "filters"])
                writer.writeheader()
                for i in range(368):
                    writer.writerow(dict(path=f"image{i}.png", split="train" if i < 320 else "valid",
                                         greedy=100, max=90, record=80, filters=""))
            state = dict(
                theta=np.full(train.PARAM_COUNT, .01, dtype=np.float32),
                m=np.ones(train.PARAM_COUNT, dtype=np.float32), v=np.ones(train.PARAM_COUNT, dtype=np.float32),
                previous=np.full(320, 100), mean=np.zeros(train.INPUT_COUNT, dtype=np.float32),
                inv=np.ones(train.INPUT_COUNT, dtype=np.float32), step=12, leader=4,
                restart_epoch=4, lr=.00001, base_lr=.00001, anchor_bytes=32000,
                rng=json.dumps(np.random.default_rng().bit_generator.state),
                lesson_rng=json.dumps(np.random.default_rng().bit_generator.state),
            )
            np.savez(run / "state4.npz", **state)
            state["theta"] = np.full(train.PARAM_COUNT, .02, dtype=np.float32)
            np.savez(run / "state7.npz", **state)
            np.save(run / "sizes4.npy", np.full(368, 100))
            args = SimpleNamespace(out=run, validate=False, lr=.000375, record_weight=.25, epochs=7)
            with patch.object(train, "HERE", here), \
                 patch.object(train, "encode", return_value=(95, b"", [])) as encode, \
                 ThreadPoolExecutor(1) as pool:
                train.train(args, pool)
                self.assertEqual(encode.call_count, 688)
                self.assertEqual(sorted(p.name for p in run.glob("state*.npz")), ["state4.npz", "state7.npz"])
                with np.load(run / "state7.npz") as saved:
                    current = {key: saved[key] for key in saved.files}
                np.testing.assert_array_equal(current["theta"], state["theta"])
                np.testing.assert_array_equal(current["previous"], np.full(320, 95))
                np.testing.assert_array_equal(current["latest_sizes"], np.full(320, 95))
                self.assertEqual(int(current["leader"]), 4)
                self.assertEqual(int(current["restart_epoch"]), 7)
                self.assertEqual(int(current["step"]), 0)
                self.assertEqual(float(current["lr"]), .000375)
                self.assertEqual(float(current["record_weight"]), .25)
                self.assertFalse(current["m"].any())
                self.assertFalse(current["v"].any())
                np.testing.assert_array_equal(np.load(run / "sizes4.npy"), np.full(368, 95))
                current.update(m=np.full(train.PARAM_COUNT, 3, dtype=np.float32), step=6, lr=.0001875)
                np.savez(run / "state7.npz", **current)
                args.lr = None
                args.record_weight = None
                encode.reset_mock()
                encode.return_value = (96, b"", [])
                train.train(args, pool)
                self.assertEqual(encode.call_count, 688)
                with np.load(run / "state7.npz") as saved:
                    self.assertEqual(int(saved["step"]), 6)
                    self.assertEqual(float(saved["lr"]), .0001875)
                    np.testing.assert_array_equal(saved["m"], current["m"])
                    np.testing.assert_array_equal(saved["previous"], np.full(320, 96))
                    self.assertEqual(int(saved["restart_epoch"]), 7)
                    self.assertEqual(int(saved["anchor_bytes"]), int(current["anchor_bytes"]) + 320)
                    self.assertEqual(float(saved["record_weight"]), .25)
                args.lr = .000375
                encode.reset_mock()
                train.train(args, pool)
                with np.load(run / "state7.npz") as saved:
                    self.assertEqual(int(saved["step"]), 0)
                    self.assertFalse(saved["m"].any())
                    self.assertFalse(saved["v"].any())
                    self.assertEqual(int(saved["restart_epoch"]), 7)
                    self.assertEqual(int(saved["rollback_stage"]), 0)
                    self.assertEqual(float(saved["lr"]), .000375)
                    self.assertEqual(float(saved["base_lr"]), .000375)
                    np.testing.assert_array_equal(saved["theta"], state["theta"])
                    self.assertNotIn("applied_learning_rate", saved.files)
                split = here / "split.csv"
                split.write_text(split.read_text().replace("image0.png,train", "replacement.png,train"))
                args.lr = None
                encode.reset_mock()
                train.train(args, pool)
                self.assertEqual(encode.call_count, 688)
                with np.load(run / "state7.npz") as saved:
                    self.assertEqual(saved["train_paths"][0], "replacement.png")
                    self.assertEqual(int(saved["step"]), 0)
                    self.assertFalse(saved["m"].any())
                    self.assertFalse(saved["v"].any())
                    np.testing.assert_array_equal(saved["theta"], state["theta"])


if __name__ == "__main__":
    unittest.main()
