import gc
import gzip
import importlib.util
import io
import random
import struct
import sys
import weakref
import zlib
from unittest.mock import Mock, call, patch

import PIL
import pytest
from PIL import Image, ImageFile, PngImagePlugin

import LastPNGImagePlugin


@pytest.fixture
def rust_decoder():
    if LastPNGImagePlugin._PILLOW_LAYOUT is None:
        pytest.skip("requires an audited Pillow ABI")
    with patch.dict(Image.OPEN), patch.dict(Image.DECODERS):
        LastPNGImagePlugin.register_as_default(encoder=False)
        yield


def test_register_as_default_optionally_enables_png_saves(tmp_path):
    source = Image.new("RGB", (3, 2), (12, 34, 56))
    with patch.dict(Image.OPEN), patch.dict(Image.DECODERS), patch.dict(Image.SAVE):
        with patch.object(LastPNGImagePlugin, "_library", wraps=LastPNGImagePlugin._library) as library:
            path = tmp_path / "image.png"
            source.save(path)
            with Image.open(path) as decoded:
                decoded.load()
            library.assert_not_called()
            LastPNGImagePlugin.register_as_default(encoder=False)
            source.save(path)
            library.assert_not_called()
            LastPNGImagePlugin.register_as_default()
            source.save(path)
            library.assert_called_once_with()
            with Image.open(path) as decoded:
                assert decoded.tobytes() == source.tobytes()


def test_lastpng_rejects_animation_saves():
    frames = [Image.new("RGB", (3, 2), color) for color in ("red", "blue")]
    with pytest.raises(NotImplementedError, match="LastPNG animation encoding is not implemented yet"):
        frames[0].save(io.BytesIO(), format="LASTPNG", save_all=True, append_images=frames[1:])


def test_default_png_animation_saves_use_pillow():
    frames = [Image.new("RGB", (3, 2), color) for color in ("red", "blue")]
    with patch.dict(Image.OPEN), patch.dict(Image.DECODERS), patch.dict(Image.SAVE):
        LastPNGImagePlugin.register_as_default()
        fp = io.BytesIO()
        with patch.object(LastPNGImagePlugin, "_library", side_effect=AssertionError("unexpected native encoding")):
            frames[0].save(fp, format="PNG", save_all=True, append_images=frames[1:])
        fp.seek(0)
        with PngImagePlugin.PngImageFile(fp) as decoded:
            assert decoded.n_frames == len(frames)
            for index, frame in enumerate(frames):
                decoded.seek(index)
                assert decoded.tobytes() == frame.tobytes()


@pytest.mark.parametrize("allow_truncated", [False, True])
def test_static_png_uses_rust_with_either_truncated_loading_setting(rust_decoder, monkeypatch, allow_truncated):
    source = Image.new("RGB", (3, 2), (12, 34, 56))
    fp = io.BytesIO()
    source.save(fp, format="PNG")
    fp.seek(0)
    monkeypatch.setattr(ImageFile, "LOAD_TRUNCATED_IMAGES", allow_truncated)
    with patch.object(LastPNGImagePlugin, "_library", wraps=LastPNGImagePlugin._library) as library:
        with Image.open(fp) as decoded:
            assert decoded.tobytes() == source.tobytes()
    library.assert_called_once_with("lastpng_decoder")


@pytest.mark.parametrize("allow_truncated", [False, True])
def test_static_png_streams_compressed_data(rust_decoder, monkeypatch, allow_truncated):
    import tracemalloc

    monkeypatch.setattr(ImageFile, "LOAD_TRUNCATED_IMAGES", allow_truncated)
    source = Image.frombytes("RGB", (512, 512), random.Random(371).randbytes(512 * 512 * 3))
    fp = io.BytesIO()
    source.save(fp, format="PNG", compress_level=0)
    file_size = fp.tell()
    with Image.open(fp) as decoded:
        tracemalloc.start()
        try:
            decoded.load()
            _, peak = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
        assert peak < file_size // 2
        assert decoded.tobytes() == source.tobytes()


@pytest.mark.parametrize(("depth", "color"), [
    (1, 0), (2, 0), (4, 0), (8, 0), (16, 0),
    (1, 3), (2, 3), (4, 3), (8, 3),
    (8, 2), (16, 2), (8, 4), (16, 4), (8, 6), (16, 6),
])
@pytest.mark.parametrize("damage", ["short_rows", "cut_idat", "missing_iend", "bad_crc"])
@pytest.mark.parametrize("animated", [False, True])
def test_truncated_png_and_apng_match_pillow(rust_decoder, monkeypatch, depth, color, damage, animated):
    monkeypatch.setattr(ImageFile, "LOAD_TRUNCATED_IMAGES", True)
    channels = {0: 1, 2: 3, 3: 1, 4: 2, 6: 4}[color]
    line_bytes = (9 * channels * depth + 7) // 8
    raw = b"".join(b"\0" + bytes([17 + y]) * line_bytes for y in range(5))
    if damage == "short_rows":
        raw = raw[:2 * (line_bytes + 1)]
    fp = io.BytesIO()
    fp.write(b"\x89PNG\r\n\x1a\n")
    PngImagePlugin.putchunk(fp, b"IHDR", struct.pack(">IIBBBBB", 9, 5, depth, color, 0, 0, 0))
    if color == 3:
        PngImagePlugin.putchunk(fp, b"PLTE", bytes(range(1 << depth)) * 3)
    if animated:
        PngImagePlugin.putchunk(fp, b"acTL", struct.pack(">II", 2, 0))
        PngImagePlugin.putchunk(fp, b"fcTL", struct.pack(">IIIIIHHBB", 0, 9, 5, 0, 0, 1, 10, 0, 0))
        PngImagePlugin.putchunk(fp, b"IDAT", zlib.compress(bytes((line_bytes + 1) * 5)))
        PngImagePlugin.putchunk(fp, b"fcTL", struct.pack(">IIIIIHHBB", 1, 9, 5, 0, 0, 1, 10, 0, 0))
    idat = fp.tell()
    payload = zlib.compress(raw, level=0)
    PngImagePlugin.putchunk(fp, b"fdAT" if animated else b"IDAT",
                           struct.pack(">I", 2) + payload if animated else payload)
    end = fp.tell()
    PngImagePlugin.putchunk(fp, b"IEND", b"")
    data = bytearray(fp.getvalue())
    if damage == "cut_idat":
        data = data[:idat + 8 + (4 if animated else 0) + 7 + 2 * (line_bytes + 1)]
    elif damage == "missing_iend":
        data = data[:end]
    elif damage == "bad_crc":
        data[end - 4:end] = bytes(4)
    with PngImagePlugin.PngImageFile(io.BytesIO(data)) as reference:
        if animated:
            reference.seek(1)
        expected = reference.tobytes()
    with Image.open(io.BytesIO(data)) as decoded:
        if animated:
            decoded.seek(1)
        assert decoded.tobytes() == expected


@pytest.mark.parametrize("rows", [0, 1, 2, 3, 4, 5])
def test_truncated_adam7_keeps_completed_pass_pixels(rust_decoder, monkeypatch, rows):
    monkeypatch.setattr(ImageFile, "LOAD_TRUNCATED_IMAGES", True)
    # Complete pass rows for a 4x2 grayscale image, including empty passes.
    passes = [bytes([0, 1]), bytes([0, 3]), bytes([0, 2, 4]), bytes([0, 5, 6, 7, 8])]
    fp = io.BytesIO()
    fp.write(b"\x89PNG\r\n\x1a\n")
    PngImagePlugin.putchunk(fp, b"IHDR", struct.pack(">IIBBBBB", 4, 2, 8, 0, 0, 0, 1))
    PngImagePlugin.putchunk(fp, b"IDAT", zlib.compress(b"".join(passes[:rows])))
    PngImagePlugin.putchunk(fp, b"IEND", b"")
    data = fp.getvalue()
    with PngImagePlugin.PngImageFile(io.BytesIO(data)) as reference:
        expected = reference.tobytes()
    with Image.open(io.BytesIO(data)) as decoded:
        assert decoded.tobytes() == expected


@pytest.mark.parametrize(("depth", "color"), [
    (1, 0), (2, 0), (4, 0), (8, 0), (16, 0),
    (1, 3), (2, 3), (4, 3), (8, 3),
    (8, 2), (16, 2), (8, 4), (16, 4), (8, 6), (16, 6),
])
@pytest.mark.parametrize("complete_rows", [0, 1, 3, 7, 12, 19])
def test_truncated_adam7_formats_match_pillow(rust_decoder, monkeypatch, depth, color, complete_rows):
    monkeypatch.setattr(ImageFile, "LOAD_TRUNCATED_IMAGES", True)
    channels = {0: 1, 2: 3, 3: 1, 4: 2, 6: 4}[color]
    raw_rows = []
    for x0, y0, dx, dy in [
        (0, 0, 8, 8), (4, 0, 8, 8), (0, 4, 4, 8), (2, 0, 4, 4),
        (0, 2, 2, 4), (1, 0, 2, 2), (0, 1, 1, 2),
    ]:
        count = len(range(x0, 9, dx))
        for y in range(y0, 9, dy):
            raw_rows.append(b"\0" + bytes([17 + y]) * ((count * channels * depth + 7) // 8))
    fp = io.BytesIO()
    fp.write(b"\x89PNG\r\n\x1a\n")
    PngImagePlugin.putchunk(fp, b"IHDR", struct.pack(">IIBBBBB", 9, 9, depth, color, 0, 0, 1))
    if color == 3:
        PngImagePlugin.putchunk(fp, b"PLTE", bytes(range(1 << depth)) * 3)
    PngImagePlugin.putchunk(fp, b"IDAT", zlib.compress(b"".join(raw_rows[:complete_rows])))
    PngImagePlugin.putchunk(fp, b"IEND", b"")
    data = fp.getvalue()
    with PngImagePlugin.PngImageFile(io.BytesIO(data)) as reference:
        expected = reference.tobytes()
    with Image.open(io.BytesIO(data)) as decoded:
        assert decoded.tobytes() == expected


@pytest.mark.parametrize("adam7", [False, True])
def test_open_decodes_split_idat_and_reads_trailing_metadata(rust_decoder, adam7):
    # Four grayscale pixels per row. Passes 2, 3 and 5 are empty at this size.
    raw = bytes([0, 1, 0, 3, 0, 2, 4, 0, 5, 6, 7, 8]) if adam7 else bytes(
        [0, 1, 2, 3, 4, 0, 5, 6, 7, 8]
    )
    compressed = zlib.compress(raw)
    fp = io.BytesIO()
    fp.write(b"\x89PNG\r\n\x1a\n")
    for kind, data in [
        (b"IHDR", struct.pack(">IIBBBBB", 4, 2, 8, 0, 0, 0, adam7)),
        (b"IDAT", compressed[:3]), (b"IDAT", compressed[3:]),
        (b"tEXt", b"author\0Ada"), (b"IEND", b""),
    ]:
        PngImagePlugin.putchunk(fp, kind, data)
    fp.seek(0)
    with Image.open(fp) as decoded:
        assert decoded.format == "PNG"
        assert decoded.tobytes() == bytes(range(1, 9))
        assert decoded.info["author"] == "Ada"


def test_open_reports_corrupt_idat_on_load(rust_decoder):
    fp = io.BytesIO()
    Image.new("RGB", (3, 2)).save(fp, format="PNG")
    data = bytearray(fp.getvalue())
    data[data.index(b"IDAT") + 4] = 0
    with Image.open(io.BytesIO(data)) as decoded, pytest.raises(OSError):
        decoded.load()


def test_animated_png_uses_rust_and_keeps_pillow_frame_seeking(rust_decoder):
    frames = [Image.new("RGBA", (3, 2), color) for color in ("red", "blue")]
    fp = io.BytesIO()
    frames[0].save(fp, format="PNG", save_all=True, append_images=frames[1:])
    fp.seek(0)
    library = Mock(wraps=LastPNGImagePlugin._library("lastpng_decoder"))
    # Do not retain Reader handles in mock call arguments: that delays destruction.
    library.lastpng_apng_pillow_rows = LastPNGImagePlugin._library("lastpng_decoder").lastpng_apng_pillow_rows
    with patch.object(LastPNGImagePlugin, "_library", return_value=library):
        with Image.open(fp) as decoded:
            assert decoded.n_frames == 2
            for i, created in ((0, 1), (1, 1), (0, 2)):
                decoded.seek(i)
                assert decoded.tobytes() == frames[i].tobytes()
                assert library.lastpng_apng_new.call_count == created
            assert library.lastpng_apng_free.call_count == 1
            decoded.close()
        assert library.lastpng_apng_free.call_count == 2


@pytest.mark.parametrize("mode", ["RGB", "RGBA", "L", "P", "LA", "I;16"])
@pytest.mark.parametrize("default_image", [False, True])
@pytest.mark.parametrize("disposal", [0, 1, 2])
@pytest.mark.parametrize("blend", [0, 1])
def test_apng_subframes_blending_disposal_and_metadata_match_pillow(
    rust_decoder, mode, default_image, disposal, blend,
):
    frames = [Image.new(mode, (9, 7)) for _ in range(3)]
    for i, frame in enumerate(frames):
        if mode == "P":
            frame.putpalette(bytes(range(256)) * 3)
        pixel = {"RGB": (40 + i, 80, 120), "RGBA": (40 + i, 80, 120, 128),
                 "L": 40 + i, "P": 40 + i, "LA": (40 + i, 128), "I;16": 4000 + i}[mode]
        frame.paste(pixel, (2 + i, 2, 5 + i, 5))
    info = PngImagePlugin.PngInfo()
    info.add_text("author", "Ada")
    # Assemble APNG frames directly so fixture creation also works for L/P disposal.
    first = io.BytesIO()
    frames[0].save(first, format="PNG", pnginfo=info)
    original = first.getvalue()
    idat = original.index(b"IDAT") - 4
    fp = io.BytesIO(original[:idat])
    fp.seek(0, 2)
    PngImagePlugin.putchunk(fp, b"acTL", struct.pack(">II", 2 if default_image else 3, 3))
    if default_image:
        fp.write(original[idat:-12])
    sequence = 0
    for index in range(1 if default_image else 0, 3):
        x, y = (0, 0) if index == 0 else (2 + index, 2)
        frame = frames[index] if index == 0 else frames[index].crop((x, y, x + 3, y + 3))
        PngImagePlugin.putchunk(fp, b"fcTL", struct.pack(
            ">IIIIIHHBB", sequence, *frame.size, x, y, 75, 1000, disposal, blend))
        sequence += 1
        encoded = io.BytesIO()
        frame.save(encoded, format="PNG")
        encoded = encoded.getvalue()
        start = encoded.index(b"IDAT")
        length = int.from_bytes(encoded[start - 4:start], "big")
        payload = encoded[start + 4:start + 4 + length]
        for part in (payload[:3], payload[3:]):
            if index == 0:
                PngImagePlugin.putchunk(fp, b"IDAT", part)
            else:
                PngImagePlugin.putchunk(fp, b"fdAT", struct.pack(">I", sequence) + part)
                sequence += 1
    PngImagePlugin.putchunk(fp, b"IEND", b"")
    data = fp.getvalue()
    with PngImagePlugin.PngImageFile(io.BytesIO(data)) as reference, Image.open(io.BytesIO(data)) as decoded:
        assert decoded.n_frames == reference.n_frames
        for index in [0, 1, 2, 0, 2, 1]:
            reference.seek(index)
            decoded.seek(index)
            if reference.mode == "I;16" and blend == 1 and index > 0:
                # Pillow's shared compositor cannot convert I;16 to an RGBA mask.
                for image in (reference, decoded):
                    with pytest.raises(ValueError, match="conversion from I;16 to RGBA"):
                        image.load()
                break
            assert decoded.tobytes() == reference.tobytes()
            assert decoded.info == reference.info
            assert decoded.getpalette() == reference.getpalette()


@pytest.mark.parametrize("allow_truncated", [False, True])
@pytest.mark.parametrize("cropped", [False, True])
def test_apng_adam7_frames_and_rewinding(rust_decoder, monkeypatch, allow_truncated, cropped):
    monkeypatch.setattr(ImageFile, "LOAD_TRUNCATED_IMAGES", allow_truncated)
    height = 3 if cropped else 2
    pixels = bytes(range(1, 4 * height + 1))

    def compressed(width, height, pixels):
        rows = []
        for x0, y0, dx, dy in [(0, 0, 8, 8), (4, 0, 8, 8), (0, 4, 4, 8),
                               (2, 0, 4, 4), (0, 2, 2, 4), (1, 0, 2, 2), (0, 1, 1, 2)]:
            if x0 < width:
                for y in range(y0, height, dy):
                    rows.append(b"\0" + bytes(pixels[y * width + x] for x in range(x0, width, dx)))
        return zlib.compress(b"".join(rows))

    fp = io.BytesIO()
    fp.write(b"\x89PNG\r\n\x1a\n")
    for kind, payload in [
        (b"IHDR", struct.pack(">IIBBBBB", 4, height, 8, 0, 0, 0, 1)),
        (b"acTL", struct.pack(">II", 2, 0)),
        (b"fcTL", struct.pack(">IIIIIHHBB", 0, 4, height, 0, 0, 1, 10, 0, 0)),
        (b"IDAT", compressed(4, height, pixels)),
        (b"fcTL", struct.pack(">IIIIIHHBB", 1, 2 if cropped else 4, 2,
                              int(cropped), int(cropped), 1, 10, 0, 0)),
        (b"fdAT", struct.pack(">I", 2) + (compressed(2, 2, bytes(range(1, 5))) if cropped
                                         else compressed(4, height, pixels))),
        (b"IEND", b""),
    ]:
        PngImagePlugin.putchunk(fp, kind, payload)
    data = fp.getvalue()
    with Image.open(io.BytesIO(data)) as decoded:
        for index in (0, 1, 0):
            decoded.seek(index)
            expected = bytes([1, 2, 3, 4, 5, 1, 2, 8, 9, 3, 4, 12]) if cropped and index == 1 else pixels
            assert decoded.tobytes() == expected


@pytest.mark.parametrize("loaded", [False, True])
def test_apng_context_exit_matches_pillow_for_pending_and_loaded_frames(rust_decoder, tmp_path, loaded):
    path = tmp_path / "animation.png"
    frames = [Image.new("RGB", (2, 2), color) for color in ("red", "blue")]
    frames[0].save(path, save_all=True, append_images=frames[1:])
    with Image.open(path) as decoded:
        decoded.seek(1)
        if loaded:
            decoded.load()
    with PngImagePlugin.PngImageFile(path) as reference:
        reference.seek(1)
        if loaded:
            reference.load()
    if loaded:
        assert decoded.getpixel((0, 0)) == reference.getpixel((0, 0)) == (0, 0, 255)
    else:
        with pytest.raises((AttributeError, AssertionError)) as error:
            reference.getpixel((0, 0))
        with pytest.raises(type(error.value)):
            decoded.getpixel((0, 0))


def test_apng_long_animation_exceeds_cumulative_row_budget(rust_decoder):
    width, count = 16384, 1026
    fp = io.BytesIO()
    fp.write(b"\x89PNG\r\n\x1a\n")
    PngImagePlugin.putchunk(fp, b"IHDR", struct.pack(">IIBBBBB", width, 1, 8, 6, 0, 0, 0))
    PngImagePlugin.putchunk(fp, b"acTL", struct.pack(">II", count, 0))
    payloads = [zlib.compress(b"\0" + bytes([n, 0, 0, 255]) * width) for n in (3, 5)]
    sequence = 0
    for index in range(count):
        PngImagePlugin.putchunk(fp, b"fcTL", struct.pack(">IIIIIHHBB", sequence, width, 1, 0, 0, 1, 10, 0, 0))
        sequence += 1
        if index == 0:
            PngImagePlugin.putchunk(fp, b"IDAT", payloads[0])
        else:
            PngImagePlugin.putchunk(fp, b"fdAT", struct.pack(">I", sequence) + payloads[index % 2])
            sequence += 1
    PngImagePlugin.putchunk(fp, b"IEND", b"")
    with Image.open(io.BytesIO(fp.getvalue())) as decoded:
        for index in range(count):
            decoded.seek(index)
            assert decoded.getpixel((width - 1, 0)) == ((3, 5)[index % 2], 0, 0, 255)


def test_apng_retries_damaged_split_frame_with_truncated_loading(rust_decoder, monkeypatch):
    fp = io.BytesIO()
    fp.write(b"\x89PNG\r\n\x1a\n")
    PngImagePlugin.putchunk(fp, b"IHDR", struct.pack(">IIBBBBB", 2, 2, 8, 0, 0, 0, 0))
    PngImagePlugin.putchunk(fp, b"acTL", struct.pack(">II", 3, 0))
    sequence = 0
    for index, raw in enumerate([b"\0\x09\x09\0\x09\x09", b"\0\x01\x02\x05\x03\x04", b"\0\x07\x08\0\x09\x0a"]):
        PngImagePlugin.putchunk(fp, b"fcTL", struct.pack(">IIIIIHHBB", sequence, 2, 2, 0, 0, 1, 10, 0, 0))
        sequence += 1
        payload = zlib.compress(raw)
        for part in (payload[:3], payload[3:]):
            if index == 0:
                PngImagePlugin.putchunk(fp, b"IDAT", part)
            else:
                PngImagePlugin.putchunk(fp, b"fdAT", struct.pack(">I", sequence) + part)
                sequence += 1
    PngImagePlugin.putchunk(fp, b"IEND", b"")
    with Image.open(io.BytesIO(fp.getvalue())) as decoded:
        decoded.seek(1)
        with pytest.raises(OSError):
            decoded.load()
        monkeypatch.setattr(ImageFile, "LOAD_TRUNCATED_IMAGES", True)
        assert decoded.tobytes()[:2] == bytes([1, 2])
        decoded.seek(2)
        assert decoded.tobytes() == bytes([7, 8, 9, 10])


@pytest.mark.parametrize("allow_truncated", [False, True])
@pytest.mark.parametrize("compressed", [False, True])
def test_apng_reads_bounded_blocks_and_rewinds(rust_decoder, monkeypatch, allow_truncated, compressed):
    monkeypatch.setattr(ImageFile, "LOAD_TRUNCATED_IMAGES", allow_truncated)

    class RecordingBytesIO(io.BytesIO):
        read_end = 0

        def read(self, size=-1):
            data = super().read(size)
            self.read_end = max(self.read_end, self.tell())
            return data

    frames = [Image.new("RGB", (2, 2), color) for color in ("red", "blue")]
    fp = io.BytesIO()
    frames[0].save(fp, format="PNG", save_all=True, append_images=frames[1:])
    data = fp.getvalue()
    contents = data + random.Random(0).randbytes(1024 * 1024)
    if compressed:
        contents = gzip.compress(contents)
    raw = RecordingBytesIO(contents)
    source = gzip.GzipFile(fileobj=raw) if compressed else raw
    reads = []
    read = source.read

    def record(size=-1):
        reads.append((source.tell(), size))
        return read(size)

    with source, Image.open(source) as decoded, patch.object(source, "read", side_effect=record):
        for index in (0, 1, 0):
            decoded.seek(index)
            assert decoded.tobytes() == frames[index].tobytes()
        assert all(0 <= size <= ImageFile.SAFEBLOCK for _, size in reads)
        assert raw.read_end < len(contents) if compressed else raw.read_end <= len(data) + 8192


@pytest.mark.parametrize("allow_truncated", [False, True])
def test_apng_first_frame_does_not_read_whole_animation(rust_decoder, monkeypatch, allow_truncated):
    monkeypatch.setattr(ImageFile, "LOAD_TRUNCATED_IMAGES", allow_truncated)
    rng = random.Random(0)
    frames = [Image.frombytes("RGB", (256, 256), rng.randbytes(256 * 256 * 3)) for _ in range(4)]
    fp = io.BytesIO()
    frames[0].save(fp, format="PNG", save_all=True, append_images=frames[1:])
    data = fp.getvalue()
    source = io.BytesIO(data)
    read = source.read
    read_end = 0

    def record(size=-1):
        nonlocal read_end
        result = read(size)
        read_end = max(read_end, source.tell())
        return result

    with Image.open(source) as decoded, patch.object(source, "read", side_effect=record):
        assert decoded.tobytes() == frames[0].tobytes()
        assert read_end < len(data) // 2
        decoded.seek(3)
        assert decoded.tobytes() == frames[3].tobytes()


@pytest.mark.parametrize("allow_truncated", [False, True])
@pytest.mark.parametrize("count", [4, 8, 16])
@pytest.mark.parametrize("metadata", [False, True])
def test_apng_gzip_forward_playback_reads_underlying_file_once(rust_decoder, monkeypatch, allow_truncated, count, metadata):
    monkeypatch.setattr(ImageFile, "LOAD_TRUNCATED_IMAGES", allow_truncated)

    class RecordingBytesIO(io.BytesIO):
        bytes_read = 0

        def read(self, size=-1):
            data = super().read(size)
            self.bytes_read += len(data)
            return data

    rng = random.Random(371)
    frames = [Image.frombytes("RGB", (256, 256), rng.randbytes(256 * 256 * 3)) for _ in range(count)]
    fp = io.BytesIO()
    frames[0].save(fp, format="PNG", save_all=True, append_images=frames[1:])
    data = fp.getvalue()
    if metadata:
        offset = data.index(b"fcTL", data.index(b"IDAT")) - 4
        chunk = io.BytesIO()
        PngImagePlugin.putchunk(chunk, b"tEXt", b"author\0" + b"Ada" * 65536)
        data = data[:offset] + chunk.getvalue() + data[offset:]
    contents = gzip.compress(data)
    raw = RecordingBytesIO(contents)
    with gzip.GzipFile(fileobj=raw) as source, Image.open(source) as decoded:
        for index, frame in enumerate(frames):
            decoded.seek(index)
            assert decoded.tobytes() == frame.tobytes()
        if metadata:
            assert decoded.info["author"] == "Ada" * 65536
        assert raw.bytes_read == len(contents)


@pytest.mark.parametrize("allow_truncated", [False, True])
def test_apng_retries_transient_read_error_without_changing_loading_mode(rust_decoder, monkeypatch, allow_truncated):
    monkeypatch.setattr(ImageFile, "LOAD_TRUNCATED_IMAGES", allow_truncated)

    class TimeoutOnce(io.BytesIO):
        failed = False

        def read(self, size=-1):
            if not self.failed and size >= 8192 and self.tell() >= 65536:
                self.failed = True
                raise TimeoutError("PNG read timed out")
            return super().read(size)

    rng = random.Random(371)
    frames = [Image.frombytes("RGB", (384, 384), rng.randbytes(384 * 384 * 3)) for _ in range(3)]
    fp = io.BytesIO()
    frames[0].save(fp, format="PNG", save_all=True, append_images=frames[1:])
    with Image.open(TimeoutOnce(fp.getvalue())) as decoded:
        with pytest.raises(TimeoutError, match="PNG read timed out"):
            decoded.load()
        for index, frame in enumerate(frames):
            decoded.seek(index)
            assert decoded.tobytes() == frame.tobytes()


@pytest.mark.parametrize("allow_truncated", [False, True])
@pytest.mark.parametrize("fail_on_read", [1, 2, 8])
@pytest.mark.parametrize("failed_frame", [0, 1])
def test_apng_propagates_stream_callback_errors(rust_decoder, monkeypatch, allow_truncated, fail_on_read, failed_frame):
    monkeypatch.setattr(ImageFile, "LOAD_TRUNCATED_IMAGES", allow_truncated)
    read = LastPNGImagePlugin._SharedInput.read_at
    callbacks = 0
    active = False

    def fail_once(source, position, size):
        nonlocal callbacks
        if active and size == 8192:
            callbacks += 1
            if callbacks == fail_on_read:
                raise ValueError("PNG stream failed")
        return read(source, position, size)

    monkeypatch.setattr(LastPNGImagePlugin._SharedInput, "read_at", fail_once)

    rng = random.Random(0)
    frames = [Image.frombytes("RGB", (384, 384), rng.randbytes(384 * 384 * 3)) for _ in range(2)]
    fp = io.BytesIO()
    frames[0].save(fp, format="PNG", save_all=True, append_images=frames[1:])
    with Image.open(io.BytesIO(fp.getvalue())) as decoded:
        decoded.seek(failed_frame)
        active = True
        with pytest.raises(ValueError, match="PNG stream failed"):
            decoded.load()
        assert decoded.tobytes() == frames[failed_frame].tobytes()
        for index, frame in enumerate(frames[failed_frame + 1:], failed_frame + 1):
            decoded.seek(index)
            assert decoded.tobytes() == frame.tobytes()


def test_apng_restores_positions_without_underlying_backward_seek(rust_decoder):
    class ForwardPlayback(io.BytesIO):
        playing = False

        def seek(self, offset, whence=0):
            if self.playing and whence == 0 and offset < self.tell():
                raise ValueError("unexpected backward seek")
            return super().seek(offset, whence)

    frames = [Image.new("RGB", (2, 2), color) for color in ("red", "blue")]
    fp = io.BytesIO()
    frames[0].save(fp, format="PNG", save_all=True, append_images=frames[1:])
    source = ForwardPlayback(fp.getvalue())
    library = Mock(wraps=LastPNGImagePlugin._library("lastpng_decoder"))
    library.lastpng_apng_pillow_rows = LastPNGImagePlugin._library("lastpng_decoder").lastpng_apng_pillow_rows
    with Image.open(source) as decoded, patch.object(LastPNGImagePlugin, "_library", return_value=library):
        source.playing = True
        for index, frame in enumerate(frames):
            decoded.seek(index)
            assert decoded.tobytes() == frame.tobytes()
        decoded.close()
        assert library.lastpng_apng_new.call_count == 1
        assert library.lastpng_apng_free.call_count == 1


@pytest.mark.parametrize("operation", ["load", "verify", "reload"])
def test_apng_shared_buffer_memory_stays_bounded(rust_decoder, monkeypatch, operation):
    import tracemalloc

    rng = random.Random(371)
    frames = [Image.frombytes("RGB", (256, 256), rng.randbytes(256 * 256 * 3)) for _ in range(16)]
    fp = io.BytesIO()
    frames[0].save(fp, format="PNG", save_all=True, append_images=frames[1:])
    data = fp.getvalue()
    with Image.open(io.BytesIO(data)) as decoded:
        tracemalloc.start()
        try:
            if operation == "verify":
                decoded.verify()
            else:
                for index in range(16):
                    decoded.seek(index)
                    if operation == "reload" and index == 15:
                        monkeypatch.setattr(ImageFile, "LOAD_TRUNCATED_IMAGES", True)
                    decoded.load()
            _, peak = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
        assert peak < len(data) // 2


@pytest.mark.parametrize("kind", ["static_header", "apng_header", "apng_tail"])
def test_png_metadata_does_not_accumulate_in_replay_buffer(rust_decoder, kind):
    import tracemalloc

    frames = [Image.new("RGB", (1, 1), color) for color in ("red", "blue")]
    fp = io.BytesIO()
    frames[0].save(fp, format="PNG", save_all=kind != "static_header", append_images=frames[1:])
    data = fp.getvalue()
    metadata = io.BytesIO()
    for _ in range(64):
        PngImagePlugin.putchunk(metadata, b"tEXt", b"author\0" + b"x" * 65536)
    offset = data.index(b"IEND" if kind == "apng_tail" else b"IDAT") - 4
    source = io.BytesIO(data[:offset] + metadata.getvalue() + data[offset:])
    tracemalloc.start()
    try:
        with Image.open(source) as decoded:
            if kind != "static_header":
                for index, frame in enumerate(frames):
                    decoded.seek(index)
                    assert decoded.tobytes() == frame.tobytes()
            assert decoded.info["author"] == "x" * 65536
            retained, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert retained < 512 * 1024
    assert peak < 1024 * 1024


@pytest.mark.parametrize("default_image", [False, True])
def test_apng_rewinds_from_loaded_middle_frame(rust_decoder, default_image):
    frames = [Image.new("RGB", (2, 2), color) for color in ("red", "blue", "green", "yellow")]
    fp = io.BytesIO()
    frames[0].save(fp, format="PNG", save_all=True, append_images=frames[1:], default_image=default_image)
    with Image.open(io.BytesIO(fp.getvalue())) as decoded:
        for index in (0, 1, 0, 1, 3, 2, 0, 2, 3):
            decoded.seek(index)
            assert decoded.tobytes() == frames[index].tobytes()


@pytest.mark.parametrize("allow_truncated", [False, True])
def test_apng_requires_reopening_after_metadata_read_error(rust_decoder, monkeypatch, allow_truncated):
    monkeypatch.setattr(ImageFile, "LOAD_TRUNCATED_IMAGES", allow_truncated)
    frames = [Image.new("RGBA", (2, 1), color) for color in ((255, 0, 0, 255), (0, 0, 255, 128), (0, 255, 0, 255))]
    fp = io.BytesIO()
    frames[0].save(fp, format="PNG", save_all=True, append_images=frames[1:], blend=[0, 1, 0])
    data = fp.getvalue()
    metadata = io.BytesIO()
    PngImagePlugin.putchunk(metadata, b"tEXt", b"author\0" + b"x" * 65536)
    offset = data.index(b"fcTL", data.index(b"fdAT")) - 4
    data = data[:offset] + metadata.getvalue() + data[offset:]
    with Image.open(io.BytesIO(data)) as decoded:
        decoded.seek(1)
        read = decoded.fp.read
        failed = False

        def fail_once(size=-1):
            nonlocal failed
            if size == 65543 and not failed:
                failed = True
                raise TimeoutError("metadata read timed out")
            return read(size)

        with patch.object(decoded.fp, "read", side_effect=fail_once):
            with pytest.raises(TimeoutError, match="metadata read timed out"):
                decoded.load()
        with pytest.raises(OSError, match="reopen"):
            decoded.load()
        with pytest.raises(OSError, match="reopen"):
            decoded.getpixel((0, 0))
    with Image.open(io.BytesIO(data)) as reopened:
        reopened.seek(1)
        assert reopened.getpixel((0, 0)) == (127, 0, 128, 191)
        assert reopened.info["author"] == "x" * 65536


@pytest.mark.parametrize("allow_truncated", [False, True])
def test_apng_requires_reopening_after_metadata_error_during_seek(rust_decoder, monkeypatch, allow_truncated):
    monkeypatch.setattr(ImageFile, "LOAD_TRUNCATED_IMAGES", allow_truncated)
    frames = [Image.new("RGBA", (2, 1), color) for color in ("red", "blue", "green")]
    fp = io.BytesIO()
    frames[0].save(fp, format="PNG", save_all=True, append_images=frames[1:], disposal=[1, 0, 0])
    data = fp.getvalue()
    metadata = io.BytesIO()
    PngImagePlugin.putchunk(metadata, b"tEXt", b"author\0" + b"x" * 65536)
    offset = data.index(b"fdAT") - 4
    data = data[:offset] + metadata.getvalue() + data[offset:]
    with Image.open(io.BytesIO(data)) as decoded:
        assert decoded.tobytes() == frames[0].tobytes()
        read = decoded._fp.read
        failed = False
        failure = TimeoutError("seek metadata timed out")

        def fail_once(size=-1):
            nonlocal failed
            if size == 65543 and not failed:
                failed = True
                raise failure
            return read(size)

        with patch.object(decoded._fp, "read", side_effect=fail_once):
            with pytest.raises(TimeoutError, match="seek metadata timed out") as error:
                decoded.seek(1)
        assert error.value is failure
        with pytest.raises(OSError, match="reopen"):
            decoded.load()
        with pytest.raises(OSError, match="reopen"):
            decoded.getpixel((0, 0))
        with pytest.raises(OSError, match="reopen"):
            decoded.seek(1)
    with Image.open(io.BytesIO(data)) as reopened:
        reopened.seek(1)
        assert reopened.tobytes() == frames[1].tobytes()
        assert reopened.info["author"] == "x" * 65536


@pytest.mark.parametrize("allow_truncated", [False, True])
def test_apng_seek_retries_previous_frame_decode_error(rust_decoder, monkeypatch, allow_truncated):
    monkeypatch.setattr(ImageFile, "LOAD_TRUNCATED_IMAGES", allow_truncated)
    read = LastPNGImagePlugin._SharedInput.read_at
    calls = 0

    def fail_once(source, position, size):
        nonlocal calls
        if size == 8192:
            calls += 1
            if calls == 8:
                raise TimeoutError("previous frame timed out")
        return read(source, position, size)

    monkeypatch.setattr(LastPNGImagePlugin._SharedInput, "read_at", fail_once)
    rng = random.Random(371)
    frames = [Image.frombytes("RGB", (384, 384), rng.randbytes(384 * 384 * 3)) for _ in range(3)]
    fp = io.BytesIO()
    frames[0].save(fp, format="PNG", save_all=True, append_images=frames[1:])
    with Image.open(io.BytesIO(fp.getvalue())) as decoded:
        with pytest.raises(TimeoutError, match="previous frame timed out"):
            decoded.seek(1)
        assert decoded.tell() == 0
        decoded.seek(1)
        assert decoded.tobytes() == frames[1].tobytes()
        decoded.seek(2)
        assert decoded.tobytes() == frames[2].tobytes()
        with pytest.raises(EOFError):
            decoded.seek(3)
        assert decoded.tobytes() == frames[2].tobytes()


@pytest.mark.parametrize("allow_truncated", [False, True])
def test_apng_validates_every_fdat_sequence(rust_decoder, monkeypatch, allow_truncated):
    monkeypatch.setattr(ImageFile, "LOAD_TRUNCATED_IMAGES", allow_truncated)
    frames = [Image.new("RGBA", (3, 2), color) for color in ("red", "blue")]
    fp = io.BytesIO()
    frames[0].save(fp, format="PNG", save_all=True, append_images=frames[1:])
    data = fp.getvalue()
    offset = data.index(b"fdAT") - 4
    length = int.from_bytes(data[offset:offset + 4], "big")
    sequence = data[offset + 8:offset + 12]
    payload = data[offset + 12:offset + 8 + length]
    fp = io.BytesIO(data[:offset])
    fp.seek(0, 2)
    PngImagePlugin.putchunk(fp, b"fdAT", sequence + payload[:3])
    PngImagePlugin.putchunk(fp, b"fdAT", struct.pack(">I", 99) + payload[3:])
    fp.write(data[offset + length + 12:])
    with Image.open(io.BytesIO(fp.getvalue())) as decoded:
        decoded.seek(1)
        with pytest.raises(SyntaxError, match="sequence"):
            decoded.load()


def encode(image, **options):
    buffer = io.BytesIO()
    image.save(buffer, format="LASTPNG", **options)
    return Image.open(io.BytesIO(buffer.getvalue()))


@pytest.mark.skipif(LastPNGImagePlugin._PILLOW_LAYOUT is None, reason="requires an audited Pillow ABI")
@pytest.mark.parametrize("mode", ["L", "P", "RGB", "RGBA", "LA"])
def test_native_rows_encoding_does_not_copy_pixels(mode):
    previous = Image.core.get_block_size()
    try:
        Image.core.set_block_size(4096)
        source = Image.new(mode, (71, 145))
    finally:
        Image.core.set_block_size(previous)
    if mode == "P":
        source.putpalette(bytes(range(240)))
    for y in range(source.height):
        for x in range(source.width):
            value = 1 + (x * 7 + y * 11) % 79
            pixel = tuple(value + i * 31 for i in range(len(mode)))
            source.putpixel((x, y), pixel if len(mode) > 1 else value)
    with patch.object(Image.Image, "tobytes", side_effect=AssertionError), \
            patch.object(LastPNGImagePlugin, "_raster", wraps=LastPNGImagePlugin._raster) as raster:
        actual = encode(source, level=2)
    raster.assert_called_once()
    assert actual.convert("RGBA").tobytes() == source.convert("RGBA").tobytes()


@pytest.mark.parametrize("level", range(1, 7))
@pytest.mark.parametrize("mode", ["1", "I;16"])
def test_grayscale_sample_depth(mode, level):
    source = Image.new(mode, (9, 12))
    samples = (0, 255) if mode == "1" else (0, 0x1200, 0x1201, 0xff, 0xffff)
    for y in range(source.height):
        for x in range(source.width):
            source.putpixel((x, y), samples[(x + y) % len(samples)])
    key = 255 if mode == "1" else 0x1201
    wire_key = 1 if mode == "1" else key
    buffer = io.BytesIO()
    source.save(buffer, format="LASTPNG", level=level, transparency=key)
    assert b"\x00\x00\x00\x02tRNS" + wire_key.to_bytes(2, "big") in buffer.getvalue()
    buffer.seek(0)
    result = Image.open(buffer)
    reference = io.BytesIO()
    source.save(reference, format="PNG")
    reference.seek(0)
    assert result.mode == Image.open(reference).mode
    assert result.convert(mode).tobytes() == source.tobytes()


@pytest.fixture
def plugin_at_version(monkeypatch):
    def load(version):
        monkeypatch.setattr(PIL, "__version__", version)
        spec = importlib.util.spec_from_file_location("lastpng_version_test", LastPNGImagePlugin.__file__)
        plugin = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(plugin)
        return plugin

    with patch.dict(Image.OPEN), patch.dict(Image.DECODERS), patch.dict(Image.SAVE), patch.dict(Image.SAVE_ALL):
        yield load


@pytest.mark.skipif(LastPNGImagePlugin._PILLOW_LAYOUT is None,
                    reason="requires an audited Pillow decoder ABI")
@pytest.mark.parametrize("suffix", [".post0", ".post3", ".dev0", "rc1", "+custom"])
def test_version_suffixes_use_native_encoding_and_decoding(plugin_at_version, suffix):
    plugin = plugin_at_version(PIL.__version__ + suffix)
    plugin.register_as_default(encoder=False)
    source = Image.new("RGB", (3, 2), (12, 34, 56))
    fp = io.BytesIO()
    with patch.object(plugin, "_library", wraps=plugin._library) as library:
        source.save(fp, format="LASTPNG")
        fp.seek(0)
        with Image.open(fp) as decoded:
            assert decoded.tobytes() == source.tobytes()
        assert library.call_args_list == [call(), call("lastpng_decoder")]


@pytest.mark.parametrize(("version", "layout"), [
    ("10.3.0", "Imaging11 *"),
    ("10.4.0", "Imaging11 *"),
    ("11.99.7", "Imaging11 *"),
    ("12.99.7.post0", "Imaging12 *"),
    ("13.0.1", "Imaging12 *"),
])
def test_supported_pillow_versions_import(plugin_at_version, version, layout):
    expected = layout if sys.implementation.name == "cpython" else None
    assert plugin_at_version(version)._PILLOW_LAYOUT == expected


@pytest.mark.parametrize("version", ["9.5.0", "10.2.0", "14.0.0", "14.0.0.post0", "14.0.0rc1"])
@pytest.mark.parametrize("animated", [False, True])
def test_unknown_pillow_abi_decodes_through_pillow_public_api(plugin_at_version, version, animated):
    frames = [Image.new("RGBA", (3, 2), color) for color in ((10, 20, 30, 128), (40, 50, 60, 255))]
    stream = io.BytesIO()
    frames[0].save(stream, format="PNG", save_all=animated, append_images=frames[1:] if animated else [])
    opener = Image.OPEN["PNG"]
    plugin = plugin_at_version(version)
    plugin.register_as_default()
    assert plugin._PILLOW_LAYOUT is None
    assert Image.OPEN["PNG"] == opener
    assert Image.SAVE["PNG"] == plugin.save
    with patch.object(plugin, "_library", side_effect=AssertionError("unexpected native decoding")), \
            patch.object(plugin, "_raster", side_effect=AssertionError("unexpected internal API")):
        with Image.open(io.BytesIO(stream.getvalue())) as decoded:
            for index, frame in enumerate(frames if animated else frames[:1]):
                decoded.seek(index)
                assert decoded.tobytes() == frame.tobytes()


@pytest.mark.parametrize("mode", ["1", "L", "P", "RGB", "RGBA", "LA", "I;16"])
@pytest.mark.parametrize("level", range(1, 7))
@pytest.mark.parametrize("version", ["9.5.0", "10.2.0", "14.0.0"])
def test_public_api_encoding_round_trips_without_native_raster(plugin_at_version, mode, level, version):
    plugin = plugin_at_version(version)
    source = Image.new(mode, (9, 5))
    if mode == "P":
        source.putpalette(bytes(range(240)))
    for y in range(source.height):
        for x in range(source.width):
            value = 1 + (x * 7 + y * 11) % 79
            if mode == "1":
                pixel = 255 if (x + y) % 2 else 0
            elif mode == "I;16":
                pixel = value * 257 + 1
            else:
                pixel = tuple(value + i * 31 for i in range(len(mode))) if len(mode) > 1 else value
            source.putpixel((x, y), pixel)
    with patch.object(source, "getim", side_effect=AssertionError("unexpected internal API")), \
            patch.object(plugin, "_raster", side_effect=AssertionError("unexpected internal API")), \
            patch.object(source, "tobytes", wraps=source.tobytes) as tobytes:
        actual = encode(source, level=level)
    tobytes.assert_called_once_with()
    if mode == "I;16":
        assert actual.convert(mode).tobytes() == source.tobytes()
    else:
        assert actual.convert("RGBA").tobytes() == source.convert("RGBA").tobytes()


def test_metadata_and_icc_family():
    source = Image.new("RGB", (2, 2), (9, 9, 9))
    source.info["icc_profile"] = b"profile-payload"
    info = PngImagePlugin.PngInfo()
    info.add_itxt("author", "Ада")
    info.add(b"vpAg", b"before")
    info.add(b"vpBg", b"after", after_idat=True)
    exif = Image.Exif()
    exif[315] = "Ada"
    fp = io.BytesIO()
    source.save(fp, format="LASTPNG", level=1, pnginfo=info, dpi=(96, 72), exif=exif)
    data = fp.getvalue()
    assert data.index(b"vpAg") < data.index(b"IDAT") < data.index(b"vpBg") < data.index(b"IEND")
    fp.seek(0)
    result = Image.open(fp)
    result.load()
    assert result.mode == "RGB"
    assert result.info["icc_profile"] == source.info["icc_profile"]
    assert result.info["author"] == "Ада"
    assert result.info["dpi"] == pytest.approx((96, 72), abs=0.02)
    assert result.getexif()[315] == "Ada"


@pytest.mark.parametrize(("chunk", "payload"), [(b"mDCV", bytes(24)), (b"cLLI", bytes(8))])
def test_pnginfo_hdr_preserves_payload_before_palette_and_idat(chunk, payload):
    source = Image.new("P", (1, 1))
    source.putpalette([10, 20, 30])
    info = PngImagePlugin.PngInfo()
    if chunk == b"mDCV":
        info.add(b"cICP", bytes([9, 16, 0, 1]))
    info.add(chunk, payload, after_idat=True)
    fp = io.BytesIO()
    source.save(fp, format="LASTPNG", pnginfo=info)
    data = fp.getvalue()
    assert data.index(b"IHDR") < data.index(chunk + payload) < data.index(b"PLTE") < data.index(b"IDAT")
    assert data.count(chunk) == 1


@pytest.mark.parametrize(("chunk", "size"), [(b"mDCV", 24), (b"cLLI", 8)])
@pytest.mark.parametrize("damage", ["short", "long", "duplicate"])
def test_pnginfo_rejects_invalid_hdr_before_output(chunk, size, damage):
    info = PngImagePlugin.PngInfo()
    if chunk == b"mDCV":
        info.add(b"cICP", bytes([9, 16, 0, 1]))
    info.add(chunk, bytes(size - 1 if damage == "short" else size + 1 if damage == "long" else size))
    if damage == "duplicate":
        info.add(chunk, bytes(size))
    fp = io.BytesIO()
    with pytest.raises(ValueError, match=chunk.decode()):
        Image.new("RGB", (1, 1)).save(fp, format="LASTPNG", pnginfo=info)
    assert fp.getvalue() == b""


@pytest.mark.parametrize("cicp_first", [False, True])
def test_pnginfo_accepts_mdcv_with_cicp_in_either_order(cicp_first):
    chunks = [(b"cICP", bytes([9, 16, 0, 1])), (b"mDCV", bytes(24))]
    info = PngImagePlugin.PngInfo()
    for name, payload in chunks if cicp_first else reversed(chunks):
        info.add(name, payload)
    fp = io.BytesIO()
    Image.new("RGB", (1, 1)).save(fp, format="LASTPNG", pnginfo=info)
    for name, payload in chunks:
        assert fp.getvalue().index(name + payload) < fp.getvalue().index(b"IDAT")


def test_pnginfo_rejects_mdcv_without_cicp_before_output():
    info = PngImagePlugin.PngInfo()
    info.add(b"mDCV", bytes(24))
    fp = io.BytesIO()
    with pytest.raises(ValueError, match="mDCV.*cICP"):
        Image.new("RGB", (1, 1)).save(fp, format="LASTPNG", pnginfo=info)
    assert fp.getvalue() == b""


@pytest.mark.parametrize("level", range(1, 7))
def test_exact_hidden_colors(level):
    image = Image.frombytes("RGBA", (32, 16), bytes([1, 2, 3, 0, 8, 9, 10, 255]) * 256)
    output = io.BytesIO()
    image.save(output, format="LASTPNG", level=level, exact=True)
    assert Image.open(output).convert("RGBA").tobytes() == image.tobytes()


def test_transparency():
    source = Image.new("P", (2, 1))
    source.putpalette([10, 20, 30, 55, 70, 90, 100, 110], rawmode="RGBA")
    source.putpixel((1, 0), 1)
    assert encode(source).convert("RGBA").tobytes() == source.convert("RGBA").tobytes()
    assert encode(source, transparency=1).info["transparency"] == 1
    rgb = Image.new("RGB", (1, 1), (1, 2, 3))
    assert encode(rgb, transparency=(1, 2, 3)).convert("RGBA").getpixel((0, 0))[3] == 0
    assert encode(Image.new("L", (1, 1), 4), transparency=4).info["transparency"] == 4


@pytest.mark.parametrize("index", [-1, 0, 255, 256])
def test_palette_transparency_index_matches_pillow(index):
    source = Image.frombytes("P", (2, 1), bytes([0, 255]))
    source.putpalette(bytes(range(256)) * 3)
    reference = io.BytesIO()
    source.save(reference, format="PNG", transparency=index)
    reference.seek(0)
    assert encode(source, transparency=index).convert("RGBA").tobytes() == (
        Image.open(reference).convert("RGBA").tobytes()
    )


@pytest.mark.parametrize("unit", [0, 1])
def test_pnginfo_phys_preserves_payload_before_idat(unit):
    info = PngImagePlugin.PngInfo()
    payload = struct.pack(">IIB", 2, 3, unit)
    info.add(b"pHYs", payload, after_idat=True)
    fp = io.BytesIO()
    Image.new("L", (1, 1)).save(fp, format="LASTPNG", pnginfo=info)
    data = fp.getvalue()
    assert data.index(b"IHDR") < data.index(b"pHYs" + payload) < data.index(b"IDAT")
    assert data.count(b"pHYs") == 1


@pytest.mark.parametrize(("payloads", "options"), [
    ([bytes(8)], {}),
    ([bytes(8) + b"\x02"], {}),
    ([struct.pack(">IIB", 2**31, 1, 0)], {}),
    ([bytes(9), bytes(9)], {}),
    ([bytes(9)], {"dpi": (96, 96)}),
])
def test_reject_invalid_or_conflicting_phys_before_output(payloads, options):
    info = PngImagePlugin.PngInfo()
    for payload in payloads:
        info.add(b"pHYs", payload)
    fp = io.BytesIO()
    with pytest.raises(ValueError, match="pHYs"):
        Image.new("L", (1, 1)).save(fp, format="LASTPNG", pnginfo=info, **options)
    assert fp.getvalue() == b""


@pytest.mark.parametrize(("chunk", "option"), [(b"eXIf", "exif"), (b"iCCP", "icc_profile")])
def test_pnginfo_requires_dedicated_metadata_option(chunk, option):
    fp = io.BytesIO()
    info = PngImagePlugin.PngInfo()
    info.add(chunk, b"payload")
    with pytest.raises(ValueError, match=f"{chunk.decode()}.*{option}"):
        Image.new("RGB", (1, 1)).save(fp, format="LASTPNG", pnginfo=info)
    assert fp.getvalue() == b""


def test_reject_representation_chunk_before_output():
    fp = io.BytesIO()
    info = PngImagePlugin.PngInfo()
    info.add(b"hIST", b"\0\0")
    with pytest.raises(ValueError, match="hIST"):
        Image.new("L", (1, 1)).save(fp, format="LASTPNG", pnginfo=info)
    assert fp.getvalue() == b""


def test_output_callback_error_propagates_and_releases_image():
    class Broken(io.BytesIO):
        def write(self, data):
            if data == b"IDAT":
                raise BrokenPipeError("from sink")
            return super().write(data)

    image = Image.new("RGB", (1, 1))
    reference = weakref.ref(image)
    gc_enabled = gc.isenabled()
    gc.disable()
    try:
        with pytest.raises(BrokenPipeError, match="from sink"):
            image.save(Broken(), format="LASTPNG")
        del image
        if sys.implementation.name != "cpython":
            gc.collect()
        assert reference() is None
    finally:
        if gc_enabled:
            gc.enable()
