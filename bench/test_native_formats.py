import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import unittest
import zlib

from cffi import FFI
import benchmark


class NativeFormatTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.directory = Path(directory.name)
        self.serial = 0
        self.ffi = FFI()
        self.rust = benchmark.load_rust(self.ffi)

    def png(self, color, depth, pixels, width=1, palette=None, transparency=None, height=1, interlace=0):
        chunks = [(b'IHDR', struct.pack('>IIBBBBB', width, height, depth, color, 0, 0, interlace))]
        if palette is not None:
            chunks.append((b'PLTE', palette))
        if transparency is not None:
            chunks.append((b'tRNS', transparency))
        stride = len(pixels) // height
        rows = b''.join(b'\0' + pixels[y * stride:(y + 1) * stride] for y in range(height))
        if interlace:
            assert depth == 8
            channels = {0: 1, 2: 3, 3: 1, 4: 2, 6: 4}[color]
            rows = b''
            for x0, y0, dx, dy in ((0, 0, 8, 8), (4, 0, 8, 8), (0, 4, 4, 8),
                                   (2, 0, 4, 4), (0, 2, 2, 4), (1, 0, 2, 2), (0, 1, 1, 2)):
                if x0 < width:
                    for y in range(y0, height, dy):
                        rows += b'\0' + b''.join(pixels[(y * width + x) * channels:
                                                       (y * width + x + 1) * channels]
                                                 for x in range(x0, width, dx))
        chunks.extend([(b'IDAT', zlib.compress(rows)), (b'IEND', b'')])
        self.serial += 1
        path = self.directory / f'{self.serial}.png'
        path.write_bytes(b'\x89PNG\r\n\x1a\n' + b''.join(
            struct.pack('>I4s', len(payload), tag) + payload +
            struct.pack('>I', zlib.crc32(tag + payload)) for tag, payload in chunks))
        return os.fsencode(path)

    def test_manifest_resolves_images_relative_to_its_directory_unless_overridden(self):
        image = Path(os.fsdecode(self.png(2, 8, bytes([1, 2, 3]))))
        manifest = self.directory / 'subset.jsonl'
        manifest.write_text(json.dumps(dict(path=image.name, group='test', size=image.stat().st_size,
                                            width=1, height=1, color_type=2, depth=8, adam7=0)))
        external = self.directory / 'external'
        external.mkdir()
        for options in ([], ['--corpus', str(external), '--corpus-id', 'external']):
            if options:
                image.rename(external / image.name)
            with self.subTest(options=options):
                result = subprocess.run([sys.executable, benchmark.__file__, str(self.directory / 'test.sqlite'),
                                         '--manifest', str(manifest), '--encoder', 'lastpng:1', '--workers', '6',
                                         *options], capture_output=True, text=True)
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                self.assertIn('1 measurements written, 0 errors', result.stdout)

    def test_ect_input_removes_only_the_palette_histogram(self):
        source = self.png(3, 8, b'\0\1', width=2, palette=b'\0\0\0\xff\xff\xff')
        original = Path(os.fsdecode(source)).read_bytes()
        offset = original.index(b'IDAT') - 4
        histogram = b'hIST\0\1\0\1'
        chunk = struct.pack('>I', 4) + histogram + struct.pack('>I', zlib.crc32(histogram))
        data = original[:offset] + chunk + original[offset:]
        ect = self.ffi.dlopen(str(benchmark.BIN / f'ect.{benchmark.LIB_EXT}'))
        path = self.directory / 'histogram.png'
        path.write_bytes(data)
        self.assertEqual(ect.encode_ect(b'3', os.fsencode(path)), -4)
        self.assertEqual(benchmark.remove_hist(data), original)
        self.assertEqual(benchmark.remove_hist(original), original)

    def test_ect_can_encode_with_a_read_only_working_directory(self):
        source = self.png(0, 8, bytes(range(64)), width=64)
        ect = self.ffi.dlopen(str(benchmark.BIN / f'ect.{benchmark.LIB_EXT}'))
        work = self.directory / 'read-only'
        work.mkdir(mode=0o555)
        cwd = Path.cwd()
        try:
            os.chdir(work)
            self.assertGreater(ect.encode_ect(b'1', source), 0)
        finally:
            os.chdir(cwd)

    def test_ect_writes_its_own_encoding_even_when_larger(self):
        # Four identical grayscale ramps with Sub filtering compress to a 15-byte IDAT.
        original = bytes.fromhex(
            '89504e470d0a1a0a0000000d49484452000000400000000408000000001bcb6678'
            '0000000f4944415478da6364a710300e7d030091bb070525bdf67e0000000049454e44ae426082')
        source = self.directory / 'original.png'
        source.write_bytes(original)
        ect = self.ffi.dlopen(str(benchmark.BIN / f'ect.{benchmark.LIB_EXT}'))
        self.ffi.cdef('long long verify_png_bytes(const char *, const unsigned char *, size_t);')

        def encode(preset):
            path = self.directory / f'ect-{preset}.png'
            path.write_bytes(original)
            self.assertGreater(ect.encode_ect(preset.encode(), os.fsencode(path)), 0)
            data = path.read_bytes()
            self.assertGreater(len(data), len(original))
            self.assertGreater(self.rust.verify_png_bytes(os.fsencode(source), data, len(data)), 0)

        with ThreadPoolExecutor(4) as pool:
            list(pool.map(encode, benchmark.PRESETS['ect']))

    def test_rust_queue_reports_every_job_once_with_timings_and_png_metadata(self):
        path = os.fsdecode(self.png(2, 8, bytes([1, 2, 3])))
        jobs = [(path, 'lastpng', '1'), (path, 'lastpng', '2'), (path, 'lastpng', '4'),
                (path, 'rust-png', 'fast'), (path, 'oxipng', '0'),
                (path + '.missing', 'lastpng', '4')]
        controls = {}
        results = benchmark.rust_measurements(self.ffi, self.rust, benchmark.measurement_batches(jobs),
                                              2, lambda: False, controls.__setitem__)
        rows = [row for row in results if row is not None]
        self.assertCountEqual([row[:3] for row in rows], jobs)
        self.ffi.cdef("""long long encode_png_bytes(const char *, const char *, const char *,
                          unsigned char **, size_t *, char *, size_t);""")
        for row in rows:
            if row[:3] == jobs[-1]:
                self.assertEqual(row[3:5], (1, 'error'))
                self.assertTrue(row[5])
                self.assertEqual(row[6:], (None,) * 9)
            else:
                self.assertEqual(row[3:6], (1, 'ok', None))
                self.assertTrue(all(t > 0 for t in row[6:9]))
                # Compare against the independent parser used by the external adapters.
                out = self.ffi.new("unsigned char **")
                size = self.ffi.new("size_t *")
                error = self.ffi.new("char[1501]")
                ns = self.rust.encode_png_bytes(row[1].encode(), row[2].encode(), os.fsencode(row[0]),
                                                out, size, error, self.ffi.sizeof(error))
                self.assertGreaterEqual(ns, 0, self.ffi.string(error))
                try:
                    expected = benchmark.structure(bytes(self.ffi.buffer(out[0], size[0])))
                finally:
                    self.rust.free_png(out[0], size[0])
                self.assertEqual((*row[9:14], zlib.decompress(row[14])), expected)
        self.assertEqual(set(controls), {'start', 'end'})
        for samples in controls.values():
            self.assertEqual(len({worker for worker, _, _ in samples}), 2)

    def check_encoder(self, name, presets):
        adapter = benchmark.BIN / f'{"jxl" if name == "jixel" else name}.{benchmark.LIB_EXT}'
        if not adapter.exists():
            self.skipTest(f'build the {name} adapter first')
        library = self.ffi.dlopen(str(adapter))
        codec = benchmark.NativeAdapter(self.ffi, self.rust, library, name)
        verify = codec.verify
        if name in ('fpng', 'fpnge'):
            self.ffi.cdef('long long verify_png_bytes(const char*,const unsigned char*,size_t);')
            verify = lambda source, data: self.rust.verify_png_bytes(source, self.ffi.from_buffer(data), len(data))
        rgba = bytes([11, 22, 33, 0, 254, 127, 1, 123])
        source = self.png(6, 8, rgba, width=2)
        exact16 = self.png(6, 16, b''.join(bytes([x, x]) for x in rgba), width=2)
        cases = [(source, source)]
        unsupported = []
        if name == 'wll':
            unsupported.append(self.png(0, 8, bytes(16385), width=16385))
        for depth, pixels, values in [
                (1, b'\xa0', [255, 0, 255]),
                (2, b'\x18', [0, 85, 170]),
                (4, b'\x1a\xf0', [17, 170, 255]),
        ]:
            reference = bytes(channel for value in values for channel in (value, value, value, 255))
            cases.append((self.png(0, depth, pixels, width=3),
                          self.png(6, 8, reference, width=3)))
        cases.append((self.png(0, 1, b'\x80', transparency=b'\0\x01'),
                      self.png(6, 8, bytes([255, 255, 255, 0]))))
        if name in ('jxl', 'jixel', 'fpnge'):
            cases.append((exact16, source))
        else:
            unsupported.append(exact16)
        for color, depth, pixels, expected in [
            (0, 8, b'\x12', bytes([18, 18, 18, 255])),
            (2, 8, bytes([11, 22, 33]), bytes([11, 22, 33, 255])),
            (4, 8, bytes([18, 123]), bytes([18, 18, 18, 123])),
        ]:
            path = self.png(color, depth, pixels)
            cases.append((path, self.png(6, 8, expected)))
        cases.append((self.png(3, 1, b'\x80', palette=bytes([255, 0, 0, 0, 0, 255]),
                               transparency=bytes([255, 123])),
                      self.png(6, 8, bytes([0, 0, 255, 123]))))
        cases.append((self.png(2, 8, bytes([11, 22, 33]),
                               transparency=struct.pack('>HHH', 11, 22, 33)),
                      self.png(6, 8, bytes([11, 22, 33, 0]))))
        opaque = self.png(6, 8, bytes([11, 22, 33, 255]))
        cases.append((opaque, opaque))
        inexact16 = self.png(6, 16, bytes([0, 1, 18, 52, 171, 205, 0, 0]))
        if name in ('jxl', 'jixel', 'fpnge'):
            cases.append((inexact16, inexact16))
            for color, pixels in ((0, b'\x12\x34'), (2, b'\x12\x34\xab\xcd\x00\x01'),
                                   (4, b'\x12\x34\x56\x78')):
                path = self.png(color, 16, pixels)
                cases.append((path, path))
        else:
            unsupported.append(inexact16)
        changed = self.png(6, 8, rgba[:4] + bytes([253]) + rgba[5:], width=2)
        different_shape = self.png(6, 8, rgba + rgba[:4], width=3)
        for preset in presets:
            decode_times = []
            for path, reference in cases:
                with self.subTest(encoder=name, preset=preset, path=path):
                    ns, data = codec.encode(preset, path)
                    self.assertGreaterEqual(ns, 0)
                    if name == 'qoi' and path in (source, opaque):
                        self.assertEqual(bytes(data)[12], 4 if path == source else 3)
                    decode_times.append(verify(reference, data))
                    self.assertGreaterEqual(decode_times[-1], 0)
                    if path == source:
                        if name == 'wll':
                            self.assertEqual(bytes(data)[8:16], b'WEBPVP8L')
                        if name == 'heic-x265':
                            self.assertEqual(bytes(data)[4:12], b'ftypheix')
                            hidden = self.png(6, 8, bytes([99, 88, 77]) + rgba[3:], width=2)
                            self.assertGreaterEqual(verify(hidden, data), 0)
                            alpha = self.png(6, 8, rgba[:3] + bytes([1]) + rgba[4:], width=2)
                            self.assertLess(verify(alpha, data), 0)
                        self.assertLess(verify(changed, data), 0)
                        self.assertLess(verify(different_shape, data), 0)
                        self.assertLess(verify(source, data[:1]), 0)
            self.assertGreater(max(decode_times), 0)
        for path in unsupported:
            with self.assertRaises(benchmark.UnsupportedInput):
                codec.encode(presets[0], path)

    def test_jxl_lossless_at_every_effort(self):
        self.check_encoder('jxl', tuple(map(str, range(1, 12))))

    def test_jixel_lossless_at_every_speed(self):
        self.check_encoder('jixel', benchmark.PRESETS['jixel'])

    def test_qoi_lossless_and_unsupported_samples(self):
        self.check_encoder('qoi', ('default',))

    def test_wll_lossless_at_both_levels(self):
        self.check_encoder('wll', ('fast', 'default'))

    def test_fpng_lossless_formats_and_unsupported_16bit_at_both_presets(self):
        self.check_encoder('fpng', ('default', 'slower'))

    def test_fpnge_lossless_at_every_level(self):
        self.check_encoder('fpnge', ('1', '2', '3', '4', '5'))

    def test_fpng_packed_palette_and_adam7_inputs(self):
        library = self.ffi.dlopen(str(benchmark.BIN / f'fpng.{benchmark.LIB_EXT}'))
        codec = benchmark.NativeAdapter(self.ffi, self.rust, library, 'fpng')
        self.ffi.cdef('long long verify_png_bytes(const char*,const unsigned char*,size_t);')
        cases = []
        for depth in (1, 2, 4, 8):
            width, height = 17, 5
            stride = (width * depth + 7) // 8
            pixels = bytes((i * 71 + i // 13) % 256 for i in range(stride * height))
            palette = bytes(channel for i in range(1 << depth) for channel in (i, 255 - i, i))
            cases.append(self.png(3, depth, pixels, width=width, height=height,
                                  palette=palette, transparency=bytes(range(1 << depth))))
        for color, channels in ((0, 1), (2, 3), (3, 1), (4, 2), (6, 4)):
            pixels = bytes((i * 71 + i // 13) % 256 for i in range(17 * 19 * channels))
            palette = bytes(channel for i in range(256) for channel in (i, 255 - i, i)) if color == 3 else None
            cases.append(self.png(color, 8, pixels, width=17, height=19, palette=palette, interlace=1))
        for preset in ('default', 'slower'):
            for source in cases:
                with self.subTest(preset=preset, source=source):
                    ns, data = codec.encode(preset, source)
                    self.assertGreaterEqual(ns, 0)
                    self.assertGreaterEqual(self.rust.verify_png_bytes(source, self.ffi.from_buffer(data), len(data)), 0)
                    color, depth, interlace = benchmark.structure(bytes(data))[2:5]
                    self.assertIn(color, (2, 6))
                    self.assertEqual((depth, interlace), (8, 0))
        for color, channels in ((0, 1), (2, 3), (4, 2), (6, 4)):
            source = self.png(color, 16, b'\x12\x34' * channels)
            with self.subTest(color=color), self.assertRaises(benchmark.UnsupportedInput):
                codec.encode('default', source)
        for width, height in (((1 << 24) + 1, 1), (1, (1 << 24) + 1), (65536, 65536)):
            image = self.ffi.new('ImageView*', dict(width=width, height=height, depth=8, color=2))
            data, size, owner = self.ffi.new('const unsigned char**'), self.ffi.new('size_t*'), self.ffi.new('void**')
            with self.subTest(width=width, height=height):
                self.assertEqual(library.encode_native(b'default', image, data, size, owner), -2)
                self.assertEqual(owner[0], self.ffi.NULL)

    def test_fnbli_lossless_scalar_and_avx2_images_and_unsupported_inputs(self):
        adapter = benchmark.BIN / f'fnbli.{benchmark.LIB_EXT}'
        if not adapter.exists():
            self.skipTest('build the fNBLI adapter first')
        library = self.ffi.dlopen(str(adapter))
        self.ffi.cdef('const char* encoder_version(const char*);')
        self.assertRegex(self.ffi.string(library.encoder_version(b'fnbli')).decode(), r'^0\.4 git [0-9a-f]{8}$')
        codec = benchmark.NativeAdapter(self.ffi, self.rust, library, 'fnbli')
        cases = []
        for color, channels in ((0, 1), (2, 3)):
            for width, height in ((1, 1), (17, 19), (64, 64), (65, 67)):
                pixels = bytes((i * 71 + i // 13) % 256 for i in range(width * height * channels))
                path = self.png(color, 8, pixels, width=width, height=height)
                cases.append((path, path, width * height >= 4096))
        cases.extend([
            (self.png(0, 1, b'\xa0', width=3), self.png(0, 8, b'\xff\0\xff', width=3), False),
            (self.png(3, 1, b'\x80', palette=bytes([255, 0, 0, 0, 0, 255])),
             self.png(2, 8, b'\0\0\xff'), False),
            (self.png(6, 8, bytes([11, 22, 33, 255])), self.png(2, 8, bytes([11, 22, 33])), False),
            (self.png(4, 8, bytes([18, 255])), self.png(0, 8, bytes([18])), False),
        ])
        def check(case):
            path, reference, avx2 = case
            ns, data = codec.encode('default', path)
            self.assertGreaterEqual(ns, 0)
            # The format records whether the codec used the AVX2 body path.
            self.assertEqual(struct.unpack_from('<H', data, 12)[0], int(avx2))
            self.assertGreaterEqual(codec.verify(reference, data), 0)
            self.assertLess(codec.verify(reference, data[:1]), 0)
        with ThreadPoolExecutor(4) as pool:
            list(pool.map(check, cases))
        source = self.png(2, 8, bytes([11, 22, 33]))
        _, data = codec.encode('default', source)
        for reference in (self.png(2, 8, bytes([11, 22, 34])),
                          self.png(2, 8, bytes([11, 22, 33]) * 2, width=2),
                          self.png(6, 8, bytes([11, 22, 33, 0]))):
            self.assertLess(codec.verify(reference, data), 0)
        for path in (
            self.png(0, 16, b'\x12\x12'),
            self.png(2, 16, b'\x12\x12' * 3),
            self.png(6, 8, bytes([11, 22, 33, 254])),
            self.png(4, 8, bytes([18, 123])),
            self.png(3, 1, b'\0', palette=bytes([11, 22, 33]), transparency=b'\0'),
            self.png(0, 8, b'\x12', transparency=b'\0\x12'),
            self.png(0, 8, b'\0' * 32001, width=32001),
        ):
            with self.subTest(path=path), self.assertRaises(benchmark.UnsupportedInput):
                codec.encode('default', path)

    def test_webp_native_channels_and_unsupported_samples(self):
        self.check_encoder('webp', ('0', '9'))

    def test_webp_allows_hidden_rgb_changes_but_rejects_visible_rgb_and_alpha_changes(self):
        library = self.ffi.dlopen(str(benchmark.BIN / f'webp.{benchmark.LIB_EXT}'))
        codec = benchmark.NativeAdapter(self.ffi, self.rust, library, 'webp')
        pixels = bytes([11, 22, 33, 0, 254, 127, 1, 123])
        source = self.png(6, 8, pixels, width=2)
        hidden = self.png(6, 8, bytes([99, 88, 77, 0]) + pixels[4:], width=2)
        changed = [self.png(6, 8, pixels[:4] + bytes([253]) + pixels[5:], width=2),
                   self.png(6, 8, pixels[:3] + bytes([1]) + pixels[4:], width=2),
                   self.png(6, 8, pixels[:7] + bytes([124]), width=2)]
        for preset in map(str, range(10)):
            with self.subTest(preset=preset):
                _, data = codec.encode(preset, source)
                self.assertGreaterEqual(codec.verify(source, data), 0)
                self.assertGreaterEqual(codec.verify(hidden, data), 0)
                for reference in changed:
                    self.assertLess(codec.verify(reference, data), 0)

    def test_avif_native_grayscale_and_rgb(self):
        self.check_encoder('avif-aom', tuple(map(str, range(10))))

    def test_heic_native_grayscale_and_rgb(self):
        self.check_encoder('heic-x265', ('0', '1', '9'))

    def test_heic_placebo_uses_veryslow_for_small_alpha_images(self):
        library = self.ffi.dlopen(str(benchmark.BIN / f'heic-x265.{benchmark.LIB_EXT}'))
        codec = benchmark.NativeAdapter(self.ffi, self.rust, library, 'heic-x265')
        for width, height in ((31, 32), (32, 31), (32, 32)):
            with self.subTest(width=width, height=height):
                pixels = bytes(i % 256 for i in range(width * height * 4))
                source = self.png(6, 8, pixels, width=width, height=height)
                _, data = codec.encode('9', source)
                self.assertGreaterEqual(codec.verify(source, data), 0)
                if min(width, height) < 32:
                    self.assertEqual(bytes(data), bytes(codec.encode('8', source)[1]))

    def test_avif_concurrent_lossless_encodes_preserve_every_alpha_value(self):
        library = self.ffi.dlopen(str(benchmark.BIN / f'avif-aom.{benchmark.LIB_EXT}'))
        codec = benchmark.NativeAdapter(self.ffi, self.rust, library, 'avif-aom')
        pixels = bytes(channel for alpha in range(256) for channel in (alpha, 255 - alpha, alpha ^ 85, alpha))
        source = self.png(6, 8, pixels, width=256)

        def encode(index):
            _, data = codec.encode(str(7 + index % 2), source)
            self.assertGreaterEqual(codec.verify(source, data), 0)

        with ThreadPoolExecutor(max_workers=14) as pool:
            list(pool.map(encode, range(28)))

    def test_native_png_adapters_preserve_packed_rows_palette_keys_and_16bit(self):
        self.ffi.cdef('long long verify_png_bytes(const char*,const unsigned char*,size_t);')
        cases = [
            (self.png(0, 1, b'\x80', transparency=b'\0\x01'), 0, 1),
            (self.png(3, 1, b'\x40', width=2, palette=bytes([255, 0, 0, 0, 0, 255]),
                      transparency=bytes([0, 123])), 3, 1),
            (self.png(6, 16, bytes([0, 1, 18, 52, 171, 205, 255, 255])), 6, 16),
            (self.png(2, 8, bytes([11, 22, 33]), transparency=struct.pack('>HHH', 11, 22, 33)), 2, 8),
            (self.png(0, 16, b'\x12\x34', transparency=b'\x12\x34'), 0, 16),
        ]
        for color, channels, depths in ((0, 1, (1, 2, 4, 8, 16)), (2, 3, (8, 16)),
                                         (3, 1, (1, 2, 4, 8)), (4, 2, (8, 16)), (6, 4, (8, 16))):
            for depth in depths:
                width, height = 17, 5
                stride = (width * channels * depth + 7) // 8
                pixels = bytes((i * 71 + i // 13) % 256 for i in range(stride * height))
                palette = bytes(channel for i in range(1 << depth) for channel in (i, 255 - i, i)) if color == 3 else None
                transparency = bytes(range(1 << depth)) if color == 3 else None
                cases.append((self.png(color, depth, pixels, width=width, height=height,
                                       palette=palette, transparency=transparency), color, depth))
        for name in ('png-zlib', 'png-ng', 'spng-miniz', 'spng-ng'):
            library = self.ffi.dlopen(str(benchmark.BIN / f'{name}.{benchmark.LIB_EXT}'))
            codec = benchmark.NativeAdapter(self.ffi, self.rust, library, name)
            presets = benchmark.PRESETS[name] if name.startswith('spng-') else ('1',)
            for preset in presets:
                for source, color, depth in cases:
                    with self.subTest(encoder=name, preset=preset, color=color, depth=depth):
                        ns, data = codec.encode(preset, source)
                        self.assertGreaterEqual(ns, 0)
                        self.assertGreaterEqual(self.rust.verify_png_bytes(source, self.ffi.from_buffer(data), len(data)), 0)
                        self.assertEqual(benchmark.structure(bytes(data))[2:4], (color, depth))

    def test_preparation_preserves_sample_depth_and_removes_opaque_alpha(self):
        source = self.png(6, 16, bytes([17, 17, 34, 34, 51, 51, 255, 255]))
        for name in ('jxl', 'jixel', 'webp', 'avif-aom', 'qoi', 'imagezero', 'fnbli', 'fpng'):
            owner, view, error = self.ffi.new('void**'), self.ffi.new('ImageView*'), self.ffi.new('char[1501]')
            result = self.rust.prepare_native_source(name.encode(), source, owner, view, error, len(error))
            if name in ('jxl', 'jixel'):
                try:
                    self.assertEqual(result, 0)
                    self.assertEqual((view.depth, view.color), (16, 2))
                    self.assertEqual(bytes(self.ffi.buffer(view.pixels.data, view.pixels.size)),
                                     bytes([17, 17, 34, 34, 51, 51]))
                finally:
                    self.rust.free_native_source(owner[0])
            else:
                self.assertEqual(result, -2)
                self.assertEqual(owner[0], self.ffi.NULL)
        source = self.png(0, 1, b'\xa0', width=3)
        owner, view, error = self.ffi.new('void**'), self.ffi.new('ImageView*'), self.ffi.new('char[1501]')
        self.assertEqual(self.rust.prepare_native_source(b'jxl', source, owner, view, error, len(error)), 0)
        try:
            self.assertEqual((view.depth, view.color), (1, 0))
            self.assertEqual(bytes(self.ffi.buffer(view.pixels.data, view.pixels.size)), bytes([1, 0, 1]))
        finally:
            self.rust.free_native_source(owner[0])


if __name__ == '__main__':
    unittest.main()
