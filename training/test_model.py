import struct
import tempfile
import unittest
import zlib
import functools
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Event, Barrier
from unittest.mock import patch

import numpy as np

import train


def scores(theta, x):
    a, w, u, b, *tail = train.parameters(theta)
    z = np.concatenate(
        [x[:, :train.ROW_INPUTS], x[:, -train.LITERAL_INPUTS:],
         x[:, 50:60] @ a[:10], (x[:, 60:-train.LITERAL_INPUTS].reshape(-1, 20) @ a).reshape(-1, 28)], 1
    )
    h = np.maximum(
        np.maximum(z @ w, 0).reshape(-1, 40) @ u + b, 0
    )
    return h @ tail[-2] + tail[-1]


class ModelTests(unittest.TestCase):
    def tearDown(self):
        train.image_for.cache_clear()

    def test_parallel_requests_open_an_image_only_once(self):
        entered, release = Event(), Event()
        callers = Barrier(8)
        opened = []
        def open_image(path):
            opened.append(path)
            entered.set()
            if not release.wait(5):
                raise TimeoutError("Image construction was not released")
            return object()
        def request():
            callers.wait(timeout=5)
            return train.image_for("shared-image.png")
        with patch.object(train, "_image_cache", functools.cache(open_image)), ThreadPoolExecutor(8) as pool:
            pending = [pool.submit(request) for _ in range(8)]
            try:
                self.assertTrue(entered.wait(5))
            finally:
                release.set()
            images = [job.result() for job in pending]
        self.assertEqual(opened, ["shared-image.png"])
        self.assertTrue(all(image is images[0] for image in images))

    def test_exported_rust_scores_match_training_on_selected_history(self):
        rng = np.random.default_rng()
        def chunk(kind, data):
            return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))

        raw = rng.integers(0, 256, (17, 16 * 3), dtype=np.uint8)
        png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", 16, 17, 8, 2, 0, 0, 0))
        png += chunk(b"IDAT", zlib.compress(b"".join(b"\0" + row.tobytes() for row in raw)))
        png += chunk(b"IEND", b"")
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "input.png"
            path.write_bytes(png)
            count = train.PARAM_COUNT
            theta = rng.normal(0, .08, count).astype(np.float32)
            mean = rng.normal(0, .1, train.INPUT_COUNT).astype(np.float32)
            inv = rng.uniform(.5, 2, train.INPUT_COUNT).astype(np.float32)
            model = train.pack(theta, mean, inv)
            self.assertEqual(len(model), train.MODEL_COUNT * 4)
            size, tags, rust = train.encode(str(path), model, "rank")
            actual, chosen, trace = train.encode(str(path), model, "replay", tags=tags)
            self.assertEqual((actual, chosen), (size, tags))
            self.assertEqual(train.encode(str(path), model, "validate")[:2], (size, tags))
            self.assertGreater(len(trace), 0)
            replay_size, replay_tags, replay_trace = train.encode(str(path), bytes(train.MODEL_COUNT * 4), "replay", tags=tags)
            self.assertEqual((replay_size, replay_tags), (actual, chosen))
            np.testing.assert_array_equal(replay_trace, trace)
            raw_inputs = trace.reshape(-1, train.INPUT_COUNT)
            by_row = raw_inputs.reshape(-1, 5, train.INPUT_COUNT)
            np.testing.assert_array_equal(by_row[:-1, :, 50:60], by_row[1:, :, 38:48])
            np.testing.assert_array_equal(by_row[-1, :, 50:60], by_row[-1, :, 38:48])
            self.assertTrue(np.any(raw_inputs[:, -train.LITERAL_INPUTS:] > 0))
            x = np.clip((raw_inputs - mean) * inv, -5, 5)
            expected = scores(theta, x)
            expected += np.maximum(-.55 * raw_inputs[:, 0].reshape(-1, 5), -12)
            np.testing.assert_allclose(rust, expected, atol=2e-6, rtol=2e-5)
            trial_args = dict(tags=bytes([(tags[1] + 1) % 5]), window=(1, 10))
            expected_trial = train.encode(str(path), model, "force", **trial_args)
            with ThreadPoolExecutor(2) as pool:
                baseline = pool.submit(train.encode, str(path), model, "rank")
                trial = pool.submit(train.encode, str(path), model, "force", **trial_args)
                actual_baseline, actual_trial = baseline.result(), trial.result()
            self.assertEqual(actual_baseline[:2], (size, tags))
            np.testing.assert_array_equal(actual_baseline[2], rust)
            self.assertEqual(actual_trial[:2], expected_trial[:2])
            np.testing.assert_array_equal(actual_trial[2], expected_trial[2])


if __name__ == "__main__":
    unittest.main()
