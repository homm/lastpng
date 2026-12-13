from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import random
import struct
import tempfile
import unittest
import zlib

from cffi import FFI
import benchmark


ADAPTER = benchmark.BIN / f"imagezero.{benchmark.LIB_EXT}"


@unittest.skipUnless(ADAPTER.exists(), 'build the ImageZero adapter first')
class ImageZeroTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ffi = FFI()
        cls.rust = benchmark.load_rust(cls.ffi)
        cls.ffi.cdef('const char* encoder_version(const char*);')
        cls.library = cls.ffi.dlopen(str(ADAPTER))
        cls.codec = benchmark.NativeAdapter(cls.ffi, cls.rust, cls.library, 'imagezero')

    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.directory = Path(directory.name)
        self.serial = 0

    def png(self, color, depth, samples, width=1, height=1, palette=None, transparency=None):
        channels = {0: 1, 2: 3, 3: 1, 4: 2, 6: 4}[color]
        stride = (width * channels * depth + 7) // 8
        self.assertEqual(len(samples), stride * height)
        rows = b''.join(b'\0' + samples[y * stride:(y + 1) * stride] for y in range(height))
        chunks = [(b'IHDR', struct.pack('>IIBBBBB', width, height, depth, color, 0, 0, 0))]
        if palette is not None:
            chunks.append((b'PLTE', palette))
        if transparency is not None:
            chunks.append((b'tRNS', transparency))
        chunks.extend([(b'IDAT', zlib.compress(rows)), (b'IEND', b'')])
        data = b'\x89PNG\r\n\x1a\n' + b''.join(
            struct.pack('>I4s', len(payload), tag) + payload + struct.pack('>I', zlib.crc32(tag + payload))
            for tag, payload in chunks)
        self.serial += 1
        path = self.directory / f'{self.serial}.png'
        path.write_bytes(data)
        return path

    def encode(self, path):
        try:
            return self.codec.encode('default', os.fsencode(path))
        except benchmark.UnsupportedInput:
            return -2, None

    def test_native_rgb8_matches_independent_references(self):
        cases = [
            (2, 8, b'\0' * 3, b'\0' * 3),
            (2, 8, b'\xff' * 3, b'\xff' * 3),
            (2, 8, bytes([17, 34, 51]), bytes([17, 34, 51])),
        ]
        for color, depth, samples, rgb in cases:
            with self.subTest(color=color, depth=depth):
                source = self.png(color, depth, samples)
                reference = self.png(2, 8, rgb)
                ns, data = self.encode(source)
                self.assertGreaterEqual(ns, 0)
                self.assertGreaterEqual(self.codec.verify(os.fsencode(reference), data), 0)

    def test_grayscale_and_palette_inputs_are_unsupported(self):
        for color, depth, samples in [
            (0, 1, b'\x80'),
            (0, 8, b'\x12'),
            (0, 16, b'\x12\x12'),
            (4, 8, bytes([17, 255])),
            (4, 16, bytes([17, 17, 255, 255])),
        ]:
            with self.subTest(color=color, depth=depth):
                self.assertEqual(self.encode(self.png(color, depth, samples)), (-2, None))
        for transparency in (None, b'\0\xff'):
            with self.subTest(transparency=transparency):
                source = self.png(3, 1, b'\x80', palette=bytes([255, 0, 0, 0, 0, 255]),
                                  transparency=transparency)
                self.assertEqual(self.encode(source), (-2, None))

    def test_transparency_and_16bit_inputs_are_unsupported(self):
        for color, depth, samples in [
            (2, 16, bytes([17, 17, 34, 34, 51, 51])),
            (6, 16, bytes([17, 17, 34, 34, 51, 51, 255, 255])),
            (6, 8, bytes([17, 34, 51, 254])),
            (0, 16, bytes([0x12, 0x34])),
            (2, 16, bytes([17, 18, 34, 34, 51, 51])),
            (4, 16, bytes([17, 17, 255, 254])),
        ]:
            with self.subTest(color=color, depth=depth):
                self.assertEqual(self.encode(self.png(color, depth, samples)), (-2, None))
        palette = self.png(3, 1, b'\0', palette=bytes([255, 0, 0, 0, 0, 255]), transparency=b'\0\xff')
        self.assertEqual(self.encode(palette), (-2, None))
        keyed = self.png(2, 8, bytes([17, 34, 51]), transparency=struct.pack('>HHH', 17, 34, 51))
        self.assertEqual(self.encode(keyed), (-2, None))
        self.assertGreaterEqual(self.encode(self.png(6, 8, bytes([17, 34, 51, 255])))[0], 0)

    def test_dimensions_beyond_upstream_limit_are_unsupported(self):
        self.assertEqual(self.encode(self.png(2, 8, b'\0' * (16385 * 3), width=16385)), (-2, None))

    def test_verification_rejects_different_pixels_and_dimensions(self):
        source = self.png(2, 8, bytes([17, 34, 51]))
        _, data = self.encode(source)
        for reference in [self.png(2, 8, bytes([17, 34, 52])),
                          self.png(2, 8, bytes([17, 34, 51]) * 2, width=2)]:
            self.assertLess(self.codec.verify(os.fsencode(reference), data), 0)

    def test_parallel_calls_preserve_pixels_with_shared_tables(self):
        rng = random.Random(71)
        shapes = [(1, 1), (1, 19), (17, 1), (2, 2), (17, 19), (31, 7), (64, 64), (257, 3)]
        paths = [self.png(2, 8, rng.randbytes(width * height * 3), width=width, height=height)
                 for width, height in shapes]
        def check(path):
            ns, data = self.encode(path)
            self.assertGreaterEqual(ns, 0)
            return self.codec.verify(os.fsencode(path), data)
        with ThreadPoolExecutor(4) as pool:
            times = list(pool.map(check, paths))
            self.assertGreaterEqual(min(times), 0)
            self.assertGreater(max(times), 0)


if __name__ == '__main__':
    unittest.main()
