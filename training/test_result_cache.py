import hashlib
import struct
import tempfile
import unittest
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

import numpy as np
import train
from result_cache import ResultCache


class ResultCacheTests(unittest.TestCase):
    def test_memory_hits_skip_sql_and_misses_can_see_other_writers(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "results.sqlite"
            cache, writer = ResultCache(path), ResultCache(path)
            self.addCleanup(cache.close)
            self.addCleanup(writer.close)
            self.assertIsNone(cache.get("x.png", b"s" * 32, b"\1"))
            writer.put("x.png", b"s" * 32, b"\1", 123)
            self.assertEqual(cache.get("x.png", b"s" * 32, b"\1"), 123)
            queries = []
            cache.db.set_trace_callback(queries.append)
            self.assertEqual(cache.get("x.png", b"s" * 32, b"\1"), 123)
            cache.put("x.png", b"s" * 32, b"\1", 999)
            self.assertEqual(cache.get("x.png", b"s" * 32, b"\1"), 123)
            self.assertEqual(queries, [])

    def test_binary_keys_persist_without_encoder_metadata_invalidation(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "results.sqlite"
            cache = ResultCache(path)
            cache.put("x.png", b"s" * 32, b"\0\1", 123)
            self.assertEqual(cache.get("x.png", b"s" * 32, b"\0\1"), 123)
            self.assertIsNone(cache.get("x.png", b"s" * 32, b"\0\2"))
            self.assertIsNone(cache.get("x.png", b"t" * 32, b"\0\1"))
            row = cache.db.execute("SELECT typeof(filters_sha),length(filters_sha),filters_sha FROM results").fetchone()
            self.assertEqual(row, ("blob", 32, hashlib.sha256(b"\0\1").digest()))
            cache.db.execute("INSERT INTO metadata VALUES ('encoder_sha', ?)", (b"old" * 10,))
            cache.close()
            cache = ResultCache(path)
            self.assertEqual(cache.get("x.png", b"s" * 32, b"\0\1"), 123)
            self.assertEqual(cache.db.execute("SELECT value FROM metadata WHERE key='encoder_sha'").fetchone()[0], b"old" * 10)
            cache.close()

    def test_eight_workers_share_one_file_id(self):
        with tempfile.TemporaryDirectory() as directory:
            cache = ResultCache(Path(directory) / "results.sqlite")
            def work(i):
                cache.put("x.png", b"s" * 32, bytes([i]), 100 + i)
                return cache.get("x.png", b"s" * 32, bytes([i]))
            with ThreadPoolExecutor(8) as pool:
                self.assertEqual(list(pool.map(work, range(8))), list(range(100, 108)))
            self.assertEqual(cache.db.execute("SELECT count(*) FROM files").fetchone()[0], 1)
            cache.close()

    def test_cached_sizes_filters_and_traces_match_full_png_encoding(self):
        previous = train.RESULT_CACHE
        train.RESULT_CACHE = None
        rng = np.random.default_rng()
        def chunk(kind, data):
            return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            cache = ResultCache(root / "results.sqlite")
            rgba = rng.integers(0, 256, (19, 37 * 4), dtype=np.uint8)
            rgba[:, 3::4] = 255
            rgba[::2, 3::8] = 0
            wide = rng.integers(0, 256, (192, 512 * 3), dtype=np.uint8)
            deep = rng.integers(0, 256, (24, 64 * 8), dtype=np.uint8)
            deep[:, 6::8] = deep[:, 7::8] = 255
            pattern_rng = np.random.default_rng(0)
            tile = pattern_rng.integers(0, 256, (8, 16, 3), dtype=np.uint8)
            patterned = np.tile(tile, (12, 8, 1))
            mask = pattern_rng.random((96, 128)) < 0.03
            patterned[mask] = pattern_rng.integers(0, 256, (mask.sum(), 3), dtype=np.uint8)
            fixtures = [(37, 19, 8, 6, rgba), (512, 192, 8, 2, wide),
                        (32, 32, 8, 0, np.zeros((32, 32), dtype=np.uint8)), (64, 24, 16, 6, deep),
                        (128, 96, 8, 2, patterned)]
            try:
                theta = np.zeros(train.PARAM_COUNT, dtype=np.float32)
                model = train.pack(theta, np.zeros(train.INPUT_COUNT), np.ones(train.INPUT_COUNT))
                for i, (width, height, depth, color, pixels) in enumerate(fixtures):
                    path = root / f"{i}.png"
                    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, depth, color, 0, 0, 0))
                    png += chunk(b"IDAT", zlib.compress(b"".join(b"\0" + row.tobytes() for row in pixels)))
                    path.write_bytes(png + chunk(b"IEND", b""))
                    train.RESULT_CACHE = None
                    baseline = train.encode(str(path), model, "rank")
                    if i == 1:
                        self.assertGreater(baseline[0], 256 * 1024)
                    train.RESULT_CACHE = cache
                    for _ in range(2):
                        actual = train.encode(str(path), model, "rank")
                        self.assertEqual(actual[:2], baseline[:2])
                        np.testing.assert_array_equal(actual[2], baseline[2])
                    with patch.object(cache, "get", return_value=baseline[0] + 7), patch.object(cache, "put") as put:
                        hit = train.encode(str(path), model, "rank")
                    put.assert_not_called()
                    self.assertEqual(hit[0], baseline[0] + 7)
                    self.assertEqual(hit[1], baseline[1])
                    if not baseline[1]:
                        with patch.object(train, "library", side_effect=AssertionError("Fixed result must not call Rust again")):
                            fixed = train.encode(str(path), model)
                        self.assertEqual(fixed[:2], baseline[:2])
                    if baseline[1]:
                        train.RESULT_CACHE = None
                        replay = train.encode(str(path), model, "replay", tags=baseline[1])
                        forced = train.encode(str(path), model, "force", tags=b"\3", window=(1, 2))
                        train.RESULT_CACHE = cache
                        for mode, options, expected in (("replay", dict(tags=baseline[1]), replay),
                                                        ("force", dict(tags=b"\3", window=(1, 2)), forced)):
                            for _ in range(2):
                                actual = train.encode(str(path), model, mode, **options)
                                self.assertEqual(actual[:2], expected[:2])
                                np.testing.assert_array_equal(actual[2], expected[2])
            finally:
                train.RESULT_CACHE = previous
                train.image_for.cache_clear()
                cache.close()


if __name__ == "__main__":
    unittest.main()
