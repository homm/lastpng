"""Import for LASTPNG saves. Call register_as_default() to use the Rust PNG decoder."""

import ctypes
import struct
import sys
import zlib
from functools import lru_cache
from pathlib import Path

import PIL
from PIL import Image, ImageFile, PngImagePlugin

from _lastpng import _abi
from _lastpng._abi import ffi


# Audited prefixes from src/libImaging/Imaging.h up to and including image.
_LAYOUTS = {
    10: "Imaging11 *",
    11: "Imaging11 *",
    12: "Imaging12 *",
    13: "Imaging12 *",
}
_PILLOW_VERSION = tuple(map(int, PIL.__version__.split(".")[:2]))
_PILLOW_MAJOR = _PILLOW_VERSION[0]
_PILLOW_LAYOUT = (_LAYOUTS.get(_PILLOW_MAJOR)
                  if sys.implementation.name == "cpython" and _PILLOW_VERSION >= (10, 3) else None)


@lru_cache(maxsize=2)
def _library(stem="lastpng"):
    name = {"darwin": f"lib{stem}.dylib", "win32": f"{stem}.dll"}.get(sys.platform, f"lib{stem}.so")
    flags = 0 if sys.platform == "win32" else ffi.RTLD_NOW | ffi.RTLD_LOCAL
    return ffi.dlopen(str(Path(_abi.__file__).with_name(name)), flags)


def _raster(capsule, layout, size):
    get_pointer = ctypes.pythonapi.PyCapsule_GetPointer
    get_pointer.argtypes = (ctypes.py_object, ctypes.c_char_p)
    get_pointer.restype = ctypes.c_void_p
    name = b"PIL Imaging" if _PILLOW_MAJOR == 10 else b"Pillow Imaging"
    raster = ffi.cast(layout, get_pointer(capsule, name))
    if (raster.xsize, raster.ysize) != size or raster.image == ffi.NULL:
        raise OSError("unexpected Pillow raster layout")
    return raster


class _SharedInput:
    """Keep bytes until both Pillow and Rust have passed them."""

    def __init__(self, fp):
        self.fp = fp
        self.position = self.start = fp.tell()
        self.data = bytearray()
        self.rust_position = None

    def tell(self):
        return self.position

    def seek(self, offset, whence=0):
        if whence == 0:
            position = offset
        elif whence == 1:
            position = self.position + offset
        elif whence == 2:
            position = self.fp.seek(offset, whence)
        else:
            raise ValueError("invalid whence")
        if position < 0:
            raise ValueError("negative seek position")
        self.position = position
        return position

    def read(self, size=-1):
        data = self.read_at(self.position, size)
        self.position += len(data)
        # Retain a small header for animation detection, not all raw metadata.
        if self.rust_position is None and len(self.data) > 8192:
            self.discard()
        return data

    def read_at(self, position, size):
        if position < self.start:
            self.fp.seek(position)
            self.start = position
            self.data.clear()
        end = self.start + len(self.data)
        target = position + size
        while size < 0 or end < target:
            if self.fp.tell() != end:
                self.fp.seek(end)
            chunk = self.fp.read(ImageFile.SAFEBLOCK if size < 0 else min(target - end, ImageFile.SAFEBLOCK))
            if not chunk:
                break
            self.data.extend(chunk)
            end += len(chunk)
        begin = position - self.start
        return bytes(self.data[begin:] if size < 0 else self.data[begin:begin + size])

    def discard(self):
        position = (self.position if self.rust_position is None else
                    min(self.position, self.rust_position))
        # Reclaim in batches so copying the remaining bytes stays linear.
        if position - self.start >= len(self.data) // 2:
            del self.data[:position - self.start]
            self.start = position

    def close(self):
        self.data.clear()
        self.fp.close()


class _PngDecoder(ImageFile.PyDecoder):
    _pulls_fd = True

    def _decode_static(self, library, rows, stride, allow_truncated, error):
        # Bound the input at the next chunk header after the IDAT sequence.
        fp = self.fd
        fp.seek(-8, 1)
        length, name = struct.unpack(">I4s", ImageFile._safe_read(fp, 8))
        if name != b"IDAT":
            raise OSError("missing PNG image data")
        while name == b"IDAT":
            fp.seek(length + 4, 1)
            header = fp.read(8)
            if len(header) < 8:
                if not allow_truncated:
                    raise OSError("Truncated File Read")
                break
            length, name = struct.unpack(">I4s", header)
        end = fp.tell()
        if allow_truncated:
            fp.seek(0, 2)
            end = min(end, fp.tell())
        errors = []

        @ffi.callback("LastPngStreamIo", error=-1)
        def stream_io(offset, whence, buffer, length):
            try:
                if buffer == ffi.NULL:
                    return end + offset  # SeekFrom::End within the bounded stream
                if offset >= end:
                    return 0
                if fp.tell() != offset:
                    fp.seek(offset)
                data = fp.read(min(length, end - offset))
                ffi.buffer(buffer, length)[:len(data)] = data
                return len(data)
            except BaseException as exc:
                errors.append(exc)
                return -1

        result = library.lastpng_decode_pillow_rows(
            stream_io, rows, self.state.xsize, self.state.ysize, stride, allow_truncated, error,
        )
        if errors:
            raise errors.pop()
        # Pillow's load_end starts at the final IDAT CRC and reads trailing metadata.
        fp.seek(end - 12 if len(header) == 8 else end)
        return result

    def _skip_apng_frame(self, length, allow_truncated):
        fp = self.fd
        png = self.args[0]
        while True:
            if allow_truncated:
                remaining = length + 4
                while remaining:
                    chunk = fp.read(min(remaining, ImageFile.SAFEBLOCK))
                    if not chunk:
                        return
                    remaining -= len(chunk)
            else:
                fp.seek(length + 4, 1)
            next_header = fp.read(8)
            if len(next_header) < 8:
                if not allow_truncated:
                    raise OSError("Truncated File Read")
                break
            length, name = struct.unpack(">I4s", next_header)
            if name not in (b"IDAT", b"fdAT"):
                fp.seek(-12, 1)
                break
            if name == b"fdAT":
                # Keep Pillow's APNG sequence validation in sync across chunks.
                try:
                    png.call(name, fp.tell(), length)
                except EOFError:
                    pass
                length -= 4

    def decode(self, buffer):
        allow_truncated = ImageFile.LOAD_TRUNCATED_IMAGES
        capsule = self.im.ptr
        raster = _raster(capsule, _PILLOW_LAYOUT, self.im.size)
        pixel_bytes = {"1": 1, "P": 1, "L": 1, "I;16": 2, "RGB": 4, "RGBA": 4, "LA": 4}[self.im.mode]
        rows = ffi.cast("uint8_t *const *", raster.image) + self.state.yoff
        if self.state.xoff:
            rows = ffi.new("uint8_t *[]", [
                rows[y] + self.state.xoff * pixel_bytes for y in range(self.state.ysize)
            ])
        error = ffi.new("char[256]")
        library = _library("lastpng_decoder")
        png = self.args[0]
        sequence = png._seq_num if png is not None else None
        try:
            if png is not None:
                self._skip_apng_frame(self.args[3], allow_truncated)
                result = library.lastpng_apng_pillow_rows(
                    self.args[1][0], self.args[2], rows, self.state.xsize, self.state.ysize,
                    self.state.xsize * pixel_bytes, error,
                )
                if self.args[1][2]:
                    raise self.args[1][2].pop()
            else:
                result = self._decode_static(
                    library, rows, self.state.xsize * pixel_bytes, allow_truncated, error,
                )
            if result:
                raise OSError(ffi.string(error).decode(errors="replace"))
            return -1, 0
        except BaseException:
            if png is not None:
                png._seq_num = sequence
                self.args[1][0] = None
            raise


class _PngImageFile(PngImagePlugin.PngImageFile):
    def load(self):
        if getattr(self, "_lastpng_metadata_failed", False):
            raise OSError("PNG metadata loading failed; reopen the image")
        result = super().load()
        if getattr(self, "_lastpng_seek_loaded", None) is False:
            self._lastpng_seek_loaded = True
        return result

    def _open(self):
        self.fp = _SharedInput(self.fp)
        super()._open()
        if self.png.im_n_frames is None:
            self._unbuffer()

    def _unbuffer(self):
        if isinstance(self.fp, _SharedInput):
            shared = self.fp
            if shared.fp.tell() != shared.tell():
                shared.fp.seek(shared.tell())
            self.fp = self._fp = self.png.fp = shared.fp

    def verify(self):
        # Verification has only one reader and does not need replay storage.
        self._unbuffer()
        super().verify()

    def load_end(self):
        if isinstance(self.fp, _SharedInput) and self.tell() == self.n_frames - 1:
            self._release_reader()
            self.fp.rust_position = None
        try:
            super().load_end()
        except BaseException:
            self._fail_metadata()
            raise
        if isinstance(self.fp, _SharedInput):
            self.fp.discard()

    def _seek(self, frame, rewind=False):
        if rewind:
            self._release_reader()
        # Pillow loads the previous frame before modifying it for the transition.
        self._lastpng_seek_loaded = False
        try:
            super()._seek(frame, rewind)
        except BaseException:
            if self._lastpng_seek_loaded:
                self._fail_metadata()
            raise
        finally:
            del self._lastpng_seek_loaded
        if rewind:
            self.png.queue.clear()

    def _fail_metadata(self):
        self._lastpng_metadata_failed = True
        self._release_reader()
        if isinstance(self._fp, _SharedInput):
            self._fp.data.clear()

    def _release_reader(self):
        state = getattr(self, "_lastpng_reader", None)
        if state is not None:
            state[0] = None
        self._lastpng_reader = None

    def _close_fp(self):
        self._release_reader()
        # Release handles while preserving the pending tile of an unloaded frame.
        if _PILLOW_MAJOR == 10:
            self.tile = [(tile[0], tile[1], tile[2], (None,)) if tile[0] == "lastpng_png" else tile
                         for tile in self.tile]
        else:
            self.tile = [tile._replace(args=(None,)) if tile.codec_name == "lastpng_png" else tile
                         for tile in self.tile]
        super()._close_fp()

    def load_prepare(self):
        super().load_prepare()
        args = (None,)
        if self.png.im_n_frames is not None:
            allow_truncated = ImageFile.LOAD_TRUNCATED_IMAGES
            state = getattr(self, "_lastpng_reader", None)
            if state is None or state[0] is None or state[1] != allow_truncated:
                fp = self.fp
                fp.seek(self.tile[0][2])
                fp.rust_position = 0
                errors = []

                @ffi.callback("int64_t(int64_t, int, uint8_t *, size_t)", error=-1)
                def stream_io(offset, whence, buffer, length):
                    try:
                        if buffer == ffi.NULL:
                            fp.fp.seek(offset, whence)
                            return fp.fp.tell()
                        data = fp.read_at(offset, length)
                        fp.rust_position = offset + len(data)
                        ffi.buffer(buffer, length)[:len(data)] = data
                        fp.discard()
                        return len(data)
                    except BaseException as error:
                        errors.append(error)
                        return -1

                library = _library("lastpng_decoder")
                error = ffi.new("char[256]")
                reader = library.lastpng_apng_new(stream_io, self.tell(), allow_truncated, error)
                if reader != ffi.NULL:
                    # Keep the callback and its file alive until the Reader is destroyed.
                    reader = ffi.gc(reader, lambda ptr, stream_io=stream_io: library.lastpng_apng_free(ptr))
                if errors:
                    raise errors.pop()
                if reader == ffi.NULL:
                    raise OSError(ffi.string(error).decode(errors="replace"))
                state = self._lastpng_reader = [reader, allow_truncated, errors]
            # Pillow has already read the chunk header and any fdAT sequence number.
            args = (self.png, state, self.tell(), self._PngImageFile__idat)
        tile = self.tile[0]
        self.tile = [("lastpng_png", tile[1], tile[2], args)] if _PILLOW_MAJOR == 10 else [tile._replace(
            codec_name="lastpng_png", args=args,
        )]
        self._PngImageFile__idat = 0


def _metadata(im, icc):
    before, after = [], []
    single = {b"cHRM", b"cICP", b"gAMA", b"tIME", b"sRGB", b"pHYs", b"mDCV", b"cLLI"}
    dpi = im.encoderinfo.get("dpi")
    if icc:
        before.append((b"iCCP", b"ICC Profile\0\0" + zlib.compress(icc)))
        single.remove(b"sRGB")
    info = im.encoderinfo.get("pnginfo")
    for chunk in info.chunks if info is not None else ():
        name, data = chunk[:2]
        if name == b"eXIf":
            raise ValueError("eXIf in pnginfo: pass EXIF data with exif=")
        if name == b"iCCP":
            raise ValueError("iCCP in pnginfo: pass the uncompressed ICC profile with icc_profile=")
        if name in {b"IHDR", b"PLTE", b"tRNS", b"IDAT", b"IEND", b"bKGD", b"hIST", b"sBIT"}:
            raise ValueError(f"LASTPNG cannot accept {name!r} in pnginfo")
        if name in {b"mDCV", b"cLLI"}:
            size = 24 if name == b"mDCV" else 8
            if name not in single or len(data) != size:
                raise ValueError(f"supply one {name.decode()} chunk containing {size} bytes")
        if name == b"pHYs":
            if dpi or name not in single:
                raise ValueError("supply only one pHYs chunk or dpi")
            if len(data) != 9:
                raise ValueError("pHYs must contain 9 bytes")
            x, y, unit = struct.unpack(">IIB", data)
            if max(x, y) > 0x7fffffff or unit not in (0, 1):
                raise ValueError("invalid pHYs dimensions or unit")
        if name in single:
            single.remove(name)
        elif name not in {b"tEXt", b"iTXt", b"zTXt", b"sPLT"} and not name[1:2].islower():
            continue
        dest = after if name[1:2].islower() and len(chunk) == 3 and chunk[2] else before
        dest.append((name, data))
    if b"mDCV" not in single and b"cICP" in single:
        raise ValueError("mDCV requires a cICP chunk")
    if dpi:
        before.append((b"pHYs", struct.pack(">IIB", *(int(v / 0.0254 + 0.5) for v in dpi), 1)))
    if exif := im.encoderinfo.get("exif"):
        if isinstance(exif, Image.Exif):
            exif = exif.tobytes(8)
        before.append((b"eXIf", exif.removeprefix(b"Exif\0\0")))
    return before, after


def _palette_and_transparency(im):
    trns = im.encoderinfo.get("transparency", im.info.get("transparency"))
    if im.mode == "P":
        palette = bytes(im.getpalette() or [0, 0, 0])
        # Pillow also allows pixels beyond the defined palette (opaque black).
        if len(palette) < 768:
            palette = palette.ljust((im.getextrema()[1] + 1) * 3, b"\0")
        entries = len(palette) // 3
        if trns is None:
            if im.palette and im.palette.mode == "RGBA":
                trns = bytes(im.getpalette("RGBA")[3::4])
        elif isinstance(trns, int):
            trns = b"\xff" * max(0, min(255, trns)) + b"\0"
        elif not isinstance(trns, bytes):
            raise ValueError("palette transparency must be an index or bytes")
        return palette, (trns or b"")[:entries]
    if trns is not None:
        if im.mode == "1":
            # Pillow exposes white as either 1 or 255 depending on the release.
            return b"", struct.pack(">H", int(trns != 0))
        if im.mode in ("L", "I;16"):
            return b"", struct.pack(">H", max(0, min(65535, trns)))
        if im.mode == "RGB":
            return b"", struct.pack(">3H", *trns)
        if im.encoderinfo.get("transparency") is not None:
            raise ValueError(f"cannot set transparency for {im.mode}")
    return b"", b""


def save(im, fp, filename):
    layout = _PILLOW_LAYOUT
    lib = _library()
    formats = {
        "RGB": (lib.LASTPNG_RGB, 8, lib.LASTPNG_RGBX),
        "LA": (lib.LASTPNG_GRAY_ALPHA, 8, lib.LASTPNG_LXXA),
        "RGBA": (lib.LASTPNG_RGBA, 8, lib.LASTPNG_PACKED),
        "L": (lib.LASTPNG_GRAY, 8, lib.LASTPNG_PACKED),
        "P": (lib.LASTPNG_INDEXED, 8, lib.LASTPNG_PACKED),
        "1": (lib.LASTPNG_GRAY, 1, lib.LASTPNG_BILEVEL8),
        "I;16": (lib.LASTPNG_GRAY, 16, lib.LASTPNG_GRAY16_LE),
    }
    if im.mode not in formats:
        raise OSError(f"cannot write mode {im.mode} as LASTPNG")
    color, depth, packing = formats[im.mode]
    if layout is None and im.mode != "I;16":
        packing = lib.LASTPNG_PACKED
    if im.encoderinfo.get("bits", depth) != depth:
        raise ValueError("LASTPNG selects the output bit depth automatically")
    level = im.encoderinfo.get("level", 3)
    if not isinstance(level, int) or not 1 <= level <= 6:
        raise ValueError("LASTPNG level must be an integer from 1 to 6")
    icc = im.encoderinfo.get("icc_profile", im.info.get("icc_profile"))
    before, after = _metadata(im, icc)
    palette, trns = _palette_and_transparency(im)
    config = ffi.new("lastpng_config *", dict(width=im.width, height=im.height, depth=depth,
                     color=color, layout=packing, level=level, preserve_color_space=bool(icc),
                     palette=ffi.from_buffer(palette), palette_len=len(palette),
                     transparency=ffi.from_buffer(trns), transparency_len=len(trns)))
    error = ffi.new("lastpng_error *")
    handle = ffi.new("lastpng_encoder **")
    exact = bool(im.encoderinfo.get("exact", False))
    if layout is None:
        pixels = im.tobytes()
        handle[0] = lib.lastpng_encoder_from_buffer(config, ffi.from_buffer(pixels), len(pixels), exact, error)
    else:
        capsule = im.getim()
        raster = _raster(capsule, layout, im.size)
        handle[0] = lib.lastpng_encoder_from_rows(config, raster.image, exact, error)
    if handle[0] == ffi.NULL:
        raise ValueError(ffi.string(error.message).decode())
    try:
        result = lib.lastpng_encoder_output_info(handle[0])
        callback_errors = []

        @ffi.callback("lastpng_write_fn", error=-1)
        def write(context, data, size):
            try:
                buf = ffi.buffer(data, size)
                # The sink may retain bytes after the native buffer expires.
                # Slice in 64 KiB chunks to avoid copying a whole IDAT at once.
                for start in range(0, size, 65536):
                    # Like Pillow's PNG writer, assume write() accepts all bytes or raises.
                    fp.write(buf[start:start + 65536])
                return 0
            except BaseException as exc:
                callback_errors.append(exc)
                return -1

        fp.write(b"\x89PNG\r\n\x1a\n")
        header = struct.pack(">IIBBBBB", result.width, result.height, result.depth, result.color, 0, 0, 0)
        PngImagePlugin.putchunk(fp, b"IHDR", header)
        for name, payload in before:
            PngImagePlugin.putchunk(fp, name, payload)
        if lib.lastpng_encoder_write_image_chunks(handle, write, ffi.NULL, error):
            if callback_errors:
                raise callback_errors.pop()
            raise OSError(ffi.string(error.message).decode())
        for name, payload in after:
            PngImagePlugin.putchunk(fp, name, payload)
        PngImagePlugin.putchunk(fp, b"IEND", b"")
        if hasattr(fp, "flush"):
            fp.flush()
    finally:
        lib.lastpng_encoder_free(handle[0])


def save_all(im, fp, filename):
    raise NotImplementedError("LastPNG animation encoding is not implemented yet; use format='PNG' to save with Pillow")


Image.register_save("LASTPNG", save)
Image.register_save_all("LASTPNG", save_all)


def register_as_default(encoder=True):
    """Enable Rust decoding on audited Pillow ABIs and, by default, LastPNG saves."""
    if _PILLOW_LAYOUT is not None:
        Image.register_decoder("lastpng_png", _PngDecoder)
        Image.register_open("PNG", _PngImageFile, PngImagePlugin._accept)
    if encoder:
        Image.register_save("PNG", save)
