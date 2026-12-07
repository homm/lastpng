import tempfile
import unittest
from pathlib import Path

import numpy as np

import train


class UpdateLimitTests(unittest.TestCase):
    def test_weak_updates_stay_weak_and_large_updates_are_bounded(self):
        weak = np.array([.03, .04], dtype=np.float32)
        before = weak.copy()
        limited, scale = train.limit_gradient(weak, 1.)
        np.testing.assert_array_equal(limited, weak)
        np.testing.assert_array_equal(weak, before)
        self.assertAlmostEqual(scale, .905)
        large, scale = train.limit_gradient(np.array([3., 4.], dtype=np.float32), 1.)
        self.assertAlmostEqual(float(np.linalg.norm(large)), 1.)
        self.assertAlmostEqual(scale, 1.4)

    def test_zero_updates_are_finite_and_first_nonzero_initializes_scale(self):
        zero, scale = train.limit_gradient(np.zeros(3, dtype=np.float32), 0.)
        self.assertTrue(np.isfinite(zero).all())
        self.assertFalse(zero.any())
        self.assertEqual(scale, 0.)
        limited, scale = train.limit_gradient(np.array([3., 4.], dtype=np.float32), scale)
        self.assertEqual(scale, 5.)
        self.assertAlmostEqual(float(np.linalg.norm(limited)), 1.)

    def test_saved_scale_preserves_subsequent_updates(self):
        gradient = np.array([.1, -.3, .2], dtype=np.float32)
        _, scale = train.limit_gradient(gradient, 1.)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "state.npz"
            np.savez(path, batch_scale=scale)
            with np.load(path) as state:
                restored = float(state["batch_scale"])
        expected, expected_scale = train.limit_gradient(gradient, scale)
        actual, actual_scale = train.limit_gradient(gradient, restored)
        np.testing.assert_array_equal(actual, expected)
        self.assertEqual(actual_scale, expected_scale)


if __name__ == "__main__":
    unittest.main()
