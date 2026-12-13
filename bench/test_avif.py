import os
from pathlib import Path
import struct
import tempfile
import unittest
import zlib

from cffi import FFI
import benchmark


ADAPTER = benchmark.BIN / f"avif-aom.{benchmark.LIB_EXT}"


@unittest.skipUnless(ADAPTER.exists(), "build the AVIF AOM adapter first")
class AvifTests(unittest.TestCase):
    def test_lossless_presets_and_unsupported_samples(self):
        ffi = FFI()
        rust = benchmark.load_rust(ffi)
        library = ffi.dlopen(str(ADAPTER))
        codec = benchmark.NativeAdapter(ffi, rust, library, 'avif-aom')
        with tempfile.TemporaryDirectory() as directory:
            def png(name, pixels, depth=8, width=2):
                chunks = [(b'IHDR', struct.pack('>IIBBBBB', width, 1, depth, 6, 0, 0, 0)),
                          (b'IDAT', zlib.compress(b'\0' + pixels)), (b'IEND', b'')]
                path = Path(directory) / name
                path.write_bytes(b'\x89PNG\r\n\x1a\n' + b''.join(
                    struct.pack('>I4s', len(payload), tag) + payload +
                    struct.pack('>I', zlib.crc32(tag + payload)) for tag, payload in chunks))
                return os.fsencode(path)

            pixels = bytes([11, 22, 33, 0, 254, 127, 1, 123])
            source = png('source.png', pixels)
            exact16 = png('exact16.png', b''.join(bytes([x, x]) for x in pixels), depth=16)
            changed = png('changed.png', bytes([12]) + pixels[1:])
            different_shape = png('shape.png', pixels + pixels[:4], width=3)
            for preset in range(10):
                for path in (source,):
                    with self.subTest(preset=preset, path=path):
                        ns, data = codec.encode(str(preset), path)
                        self.assertGreaterEqual(ns, 0)
                        encoded = bytes(data)
                        color_offset = encoded.index(b'colrnclx')
                        matrix = struct.unpack_from('>H', encoded, color_offset + 12)[0]
                        self.assertEqual(matrix, 0)  # RGB/GBR identity
                        av1_offset = encoded.index(b'av1C')
                        self.assertEqual(encoded[av1_offset + 6] & 0x40, 0)  # 8-bit samples
                        self.assertGreater(codec.verify(source, data), 0)
                        self.assertLess(codec.verify(changed, data), 0)
                        self.assertLess(codec.verify(different_shape, data), 0)
            unsupported = png('unsupported.png', bytes([0, 1]) + bytes(14), depth=16)
            for path in (unsupported, exact16):
                with self.assertRaises(benchmark.UnsupportedInput):
                    codec.encode('6', path)


if __name__ == '__main__':
    unittest.main()
