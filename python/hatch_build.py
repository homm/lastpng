import json
import os
import platform
import shutil
import subprocess
import sys
import sysconfig
from pathlib import Path
from tempfile import TemporaryDirectory

from cffi import FFI
from hatchling.builders.hooks.plugin.interface import BuildHookInterface


class LastPngBuild(BuildHookInterface):
    def initialize(self, version, build_data):
        root = Path(self.root)
        # The sdist carries the Rust crate inside the package.
        rust = root / "rust" if (root / "rust/Cargo.toml").is_file() else root.parent
        header = (rust / "include/lastpng.h").read_text()
        ffi = FFI()
        ffi.cdef(header[header.index("typedef struct"):header.rindex("#ifdef __cplusplus")])
        ffi.cdef("""
            typedef int64_t (*LastPngStreamIo)(int64_t offset, int whence,
                uint8_t *buffer, size_t len);
            int lastpng_decode_pillow_rows(LastPngStreamIo stream_io,
                uint8_t *const *rows, uint32_t width, uint32_t height, size_t stride,
                uint8_t allow_truncated,
                char error[256]);

            typedef struct APngDecoder APngDecoder;
            APngDecoder *lastpng_apng_new(LastPngStreamIo stream_io, uint32_t frame,
                uint8_t allow_truncated, char error[256]);
            void lastpng_apng_free(APngDecoder *decoder);
            int lastpng_apng_pillow_rows(APngDecoder *decoder, uint32_t frame,
                uint8_t *const *rows, uint32_t width, uint32_t height, size_t stride,
                char error[256]);

            typedef struct {
                char mode[7];
                int type, depth, bands, xsize, ysize;
                void *palette, *image8, *image32;
                const uint8_t *const *image;
            } Imaging11;

            typedef struct {
                int mode;
                int type, depth, bands, xsize, ysize;
                void *palette, *image8, *image32;
                const uint8_t *const *image;
            } Imaging12;
        """)
        self.generated = TemporaryDirectory()
        bindings = Path(self.generated.name) / "_abi.py"
        ffi.set_source("_lastpng._abi", None)
        ffi.emit_python_code(str(bindings))

        universal2 = sys.platform == "darwin" and {"arm64", "x86_64"}.issubset(
            os.environ.get("ARCHFLAGS", "").split())
        targets = ["aarch64-apple-darwin", "x86_64-apple-darwin"] if universal2 else [None]
        for crate, name in [(rust, "lastpng"), (root / "decoder", "lastpng_decoder")]:
            libraries = []
            for target in targets:
                command = ["cargo", "build", "--lib", "--release", "--locked", "--message-format=json-render-diagnostics"]
                if name == "lastpng":
                    command += ["--features", "c-api"]
                if target:
                    command += ["--target", target]
                artifacts = subprocess.check_output(command, cwd=crate, text=True)
                libraries.append(next(
                    Path(path) for item in map(json.loads, artifacts.splitlines())
                    if item["reason"] == "compiler-artifact" and item["target"]["name"] == name
                    for path in item["filenames"] if Path(path).suffix in {".dylib", ".so", ".dll"}
                ))
            library = libraries[0]
            if sys.platform == "darwin":
                library = Path(self.generated.name) / library.name
                if universal2:
                    subprocess.run(["lipo", "-create", *map(str, libraries), "-output", str(library)], check=True)
                else:
                    shutil.copyfile(libraries[0], library)
                subprocess.run(["install_name_tool", "-id", f"@rpath/{library.name}", str(library)], check=True)
                subprocess.run(["codesign", "--force", "--sign", "-", str(library)], check=True)
            build_data["force_include"][str(library)] = f"_lastpng/{library.name}"
        plat = sysconfig.get_platform().replace("-", "_").replace(".", "_")
        if sys.platform == "darwin":
            target = subprocess.check_output(["rustc", "--print", "deployment-target"], cwd=rust, text=True)
            major, minor, *_ = target.strip().split("=")[1].split(".") + ["0"]
            plat = f"macosx_{major}_{minor}_{'universal2' if universal2 else platform.machine()}"
        build_data["pure_python"] = False
        build_data["tag"] = f"py3-none-{plat}"
        build_data["force_include"][str(bindings)] = "_lastpng/_abi.py"

    def finalize(self, version, build_data, artifact_path):
        self.generated.cleanup()
