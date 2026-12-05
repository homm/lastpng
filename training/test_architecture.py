import struct
import tempfile
import unittest
import zlib
from pathlib import Path

import numpy as np

import train


def scores(theta, x):
    a, w, u, b, *tail = train.parameters(theta)
    z = np.concatenate(
        [x[:, :50], (x[:, 50:].reshape(-1, 20) @ a).reshape(-1, 8 * train.PROJECTION)], 1
    )
    h = np.maximum(
        np.maximum(z @ w, 0).reshape(-1, 40) @ u + b, 0
    )
    if train.ARCHITECTURE == "deep":
        h = np.maximum(h @ tail[0] + tail[1], 0)
    return h @ tail[-2] + tail[-1]


class ArchitectureTests(unittest.TestCase):
    def tearDown(self):
        train.architecture("base")
        train.image_for.cache_clear()

    def test_gradient_matches_loss_for_both_training_signals(self):
        rng = np.random.default_rng()
        x = rng.normal(size=(15, 210))
        ds = rng.normal(size=(3, 5))
        tags = np.array([0, 2, 4])
        for name, count in [("base", 1293), ("deep", 1449), ("projection6", 1461)]:
            train.architecture(name)
            theta = rng.normal(0, .08, count)
            for replay in [False, True]:
                def loss(v):
                    y = scores(v, x)
                    if not replay:
                        return (y * ds).sum()
                    y -= y.max(1, keepdims=True)
                    return (y[np.arange(3), [0, 2, 4]] - np.log(np.exp(y).sum(1))).sum()

                grad = train.backward(theta, x, ds.copy(), tags=tags if replay else None, prior=0)
                numeric = np.empty(count)
                for k in range(count):
                    saved = theta[k]
                    theta[k] = saved + 1e-6
                    plus = loss(theta)
                    theta[k] = saved - 1e-6
                    numeric[k] = (plus - loss(theta)) / 2e-6
                    theta[k] = saved
                np.testing.assert_allclose(grad, numeric, atol=1e-7, rtol=1e-4)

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
            for name, count in [("base", 1293), ("deep", 1449), ("projection6", 1461)]:
                train.architecture(name)
                theta = rng.normal(0, .08, count).astype(np.float32)
                mean = rng.normal(0, .1, 210).astype(np.float32)
                inv = rng.uniform(.5, 2, 210).astype(np.float32)
                model = train.pack(theta, mean, inv)
                self.assertEqual(len(model), train.MODEL_COUNT * 4)
                size, tags, rust = train.encode(str(path), model, "rank")
                actual, chosen, trace = train.encode(str(path), model, "replay", tags=tags)
                self.assertEqual((actual, chosen), (size, tags))
                self.assertGreater(len(trace), 0)
                raw_inputs = trace[:, :1050].reshape(-1, 210)
                x = np.clip((raw_inputs - mean) * inv, -5, 5)
                expected = scores(theta, x)
                expected += np.maximum(-.55 * raw_inputs[:, 0].reshape(-1, 5), -12)
                np.testing.assert_allclose(rust, expected, atol=2e-6, rtol=2e-5)


if __name__ == "__main__":
    unittest.main()
