import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import random
import struct
import tempfile
import unittest
import zlib

from cffi import FFI
import benchmark


class OptipngTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.directory = Path(directory.name)
        self.ffi = FFI()
        self.rust = benchmark.load_rust(self.ffi)
        self.ffi.cdef('''const char *encoder_version(const char *);
                         long long verify_png_bytes(const char *, const unsigned char *, size_t);''')
        self.libraries = [self.ffi.dlopen(str(benchmark.BIN / f'optipng-{i + 1}.{benchmark.LIB_EXT}'))
                          for i in range(8)]

    def png(self, slot, color):
        width, height = 19 + slot * 3, 11 + slot
        channels = {0: 1, 2: 3, 6: 4}[color]
        raw = b''.join(b'\0' + bytes((x * 7 + y * 13 + c * 31) % 256
                                    for x in range(width) for c in range(channels))
                       for y in range(height))
        chunks = [(b'IHDR', struct.pack('>IIBBBBB', width, height, 8, color, 0, 0, 0)),
                  (b'IDAT', zlib.compress(raw)), (b'IEND', b'')]
        path = self.directory / f'source-{slot}.png'
        path.write_bytes(b'\x89PNG\r\n\x1a\n' + b''.join(
            struct.pack('>I4s', len(payload), tag) + payload +
            struct.pack('>I', zlib.crc32(tag + payload)) for tag, payload in chunks))
        return path

    def test_isolated_instances_preserve_pixels_when_encoding_concurrently(self):
        sources = [self.png(i, color) for i, color in enumerate([0, 2, 6, 0, 2, 6, 0, 2])]

        def encode(slot):
            library = self.libraries[slot]
            self.assertEqual(self.ffi.string(library.encoder_version(b'optipng')), b'7.9.1')
            for preset in [str(level).encode() for level in range(1, 8)]:
                dest = self.directory / f'output-{slot}-{preset.decode()}.png'
                ns = library.encode_optipng(preset, os.fsencode(sources[slot]), os.fsencode(dest))
                self.assertGreater(ns, 0)
                data = dest.read_bytes()
                self.assertGreaterEqual(self.rust.verify_png_bytes(
                    os.fsencode(sources[slot]), self.ffi.from_buffer(data), len(data)), 0)

        with ThreadPoolExecutor(8) as pool:
            list(pool.map(encode, range(8)))

    def test_failed_input_does_not_poison_the_next_encode(self):
        library = self.libraries[0]
        dest = self.directory / 'output.png'
        self.assertLess(library.encode_optipng(b'2', os.fsencode(self.directory / 'missing.png'),
                                            os.fsencode(dest)), 0)
        self.assertFalse(dest.exists())
        source = self.png(0, 2)
        self.assertGreater(library.encode_optipng(b'2', os.fsencode(source), os.fsencode(dest)), 0)
        data = dest.read_bytes()
        self.assertGreaterEqual(self.rust.verify_png_bytes(
            os.fsencode(source), self.ffi.from_buffer(data), len(data)), 0)

    def test_repacking_idat_preserves_pixels_when_advertised_window_is_too_small(self):
        row = b'\0' + random.Random(42).randbytes(512 * 3)
        compressed = zlib.compress(row * 4)
        header = 0x2800 | (compressed[1] & 0xe0)
        header += -header % 31
        compressed = header.to_bytes(2, 'big') + compressed[2:]
        chunks = [(b'IHDR', struct.pack('>IIBBBBB', 512, 4, 8, 2, 0, 0, 0)),
                  (b'tEXt', b'Comment\0Preserve this chunk'),
                  (b'IDAT', compressed[:100]), (b'IDAT', compressed[100:]), (b'IEND', b'')]
        original = b'\x89PNG\r\n\x1a\n' + b''.join(
            struct.pack('>I4s', len(payload), tag) + payload +
            struct.pack('>I', zlib.crc32(tag + payload)) for tag, payload in chunks)
        source = self.directory / 'small-window.png'
        source.write_bytes(original)
        dest = self.directory / 'output.png'
        library = self.libraries[0]
        self.assertEqual(library.encode_optipng(b'1', os.fsencode(source), os.fsencode(dest)), -3)
        ect = self.ffi.dlopen(str(benchmark.BIN / f'ect.{benchmark.LIB_EXT}'))
        self.assertEqual(ect.encode_ect(b'1', os.fsencode(source)), -3)
        repaired = benchmark.repack_idat(original)
        self.assertIn(b'Comment\0Preserve this chunk', repaired)
        self.assertGreaterEqual(self.rust.verify_png_bytes(
            os.fsencode(source), self.ffi.from_buffer(repaired), len(repaired)), 0)
        fixed = self.directory / 'repacked.png'
        fixed.write_bytes(repaired)
        for preset in (b'1', b'2'):
            self.assertGreater(library.encode_optipng(preset, os.fsencode(fixed), os.fsencode(dest)), 0)
            data = dest.read_bytes()
            self.assertGreaterEqual(self.rust.verify_png_bytes(
                os.fsencode(source), self.ffi.from_buffer(data), len(data)), 0)

    def test_repacking_idat_preserves_pixels_when_adler_checksum_is_invalid(self):
        source = self.png(0, 6)
        original = bytearray(source.read_bytes())
        offset = 8
        while True:
            length, tag = struct.unpack_from('>I4s', original, offset)
            if tag == b'IDAT':
                original[offset + 8 + length - 1] ^= 1
                struct.pack_into('>I', original, offset + 8 + length,
                                 zlib.crc32(original[offset + 4:offset + 8 + length]))
                break
            offset += 12 + length
        source.write_bytes(original)
        dest = self.directory / 'output.png'
        library = self.libraries[0]
        self.assertEqual(library.encode_optipng(b'1', os.fsencode(source), os.fsencode(dest)), -3)
        ect = self.ffi.dlopen(str(benchmark.BIN / f'ect.{benchmark.LIB_EXT}'))
        self.assertEqual(ect.encode_ect(b'1', os.fsencode(source)), -3)
        repaired = benchmark.repack_idat(original)
        self.assertGreaterEqual(self.rust.verify_png_bytes(
            os.fsencode(source), self.ffi.from_buffer(repaired), len(repaired)), 0)
        fixed = self.directory / 'repacked.png'
        fixed.write_bytes(repaired)
        for preset in (b'1', b'2'):
            self.assertGreater(library.encode_optipng(preset, os.fsencode(fixed), os.fsencode(dest)), 0)
            data = dest.read_bytes()
            self.assertGreaterEqual(self.rust.verify_png_bytes(
                os.fsencode(source), self.ffi.from_buffer(data), len(data)), 0)


if __name__ == '__main__':
    unittest.main()
