import subprocess
import sys
import tempfile
from pathlib import Path
from zipfile import ZipFile

from packaging.utils import parse_wheel_filename


wheel = Path(sys.argv[1])
platform = sys.argv[2]
_, _, _, tags = parse_wheel_filename(wheel.name)
assert tags
assert all(tag.interpreter == "py3" and tag.abi == "none" and tag.platform == platform for tag in tags), tags

with ZipFile(wheel) as archive, tempfile.TemporaryDirectory() as directory:
    names = archive.namelist()
    metadata, = [name for name in names if name.endswith(".dist-info/WHEEL")]
    metadata_tags = {line.removeprefix("Tag: ") for line in archive.read(metadata).decode().splitlines()
                     if line.startswith("Tag: ")}
    assert metadata_tags == {str(tag) for tag in tags}
    assert "_lastpng/_abi.py" in names and "LastPNGImagePlugin.py" in names
    suffix = "dll" if platform.startswith("win") else "dylib" if platform.startswith("macosx") else "so"
    prefix = "" if suffix == "dll" else "lib"
    libraries = [f"_lastpng/{prefix}{name}.{suffix}" for name in ("lastpng", "lastpng_decoder")]
    assert all(name in names for name in libraries), names
    archive.extractall(directory)
    bundled = {Path(name).name for name in names}
    for name in libraries:
        path = str(Path(directory) / name)
        if suffix == "dll":
            import pefile

            with pefile.PE(path) as binary:
                assert platform == "win_amd64" and binary.FILE_HEADER.Machine == 0x8664
                system = {"kernel32.dll", "ntdll.dll", "advapi32.dll", "bcrypt.dll", "bcryptprimitives.dll",
                          "userenv.dll", "ws2_32.dll"}
                for entry in (getattr(binary, "DIRECTORY_ENTRY_IMPORT", []) +
                              getattr(binary, "DIRECTORY_ENTRY_DELAY_IMPORT", [])):
                    dependency = entry.dll.decode().lower()
                    assert dependency in system or dependency.startswith("api-ms-win-core-"), dependency
                exports = [symbol.name.decode() if symbol.name else "" for symbol in binary.DIRECTORY_ENTRY_EXPORT.symbols]
        elif suffix == "dylib":
            architectures = subprocess.check_output(["lipo", "-archs", path], text=True).split()
            assert set(architectures) == {"arm64", "x86_64"}, architectures
            subprocess.run(["codesign", "--verify", "--strict", path], check=True)
            dependencies = subprocess.check_output(["otool", "-L", path], text=True)
            for line in dependencies.splitlines()[1:]:
                if line.endswith(":"):
                    continue
                dependency = line.strip().split()[0]
                assert dependency.startswith(("/usr/lib/", "/System/Library/")) or (
                    dependency.startswith("@") and Path(dependency).name in bundled), dependency
            symbols = subprocess.check_output(["nm", "-gU", path], text=True)
            exports = [line.split()[-1].removeprefix("_") for line in symbols.splitlines() if len(line.split()) == 3]
        else:
            header = subprocess.check_output(["readelf", "-h", path], text=True)
            assert ("AArch64" if platform.endswith("aarch64") else "Advanced Micro Devices X86-64") in header
            dynamic = subprocess.check_output(["readelf", "-d", path], text=True)
            system = {"libc.so.6", "libm.so.6", "libdl.so.2", "libpthread.so.0", "librt.so.1", "libgcc_s.so.1",
                      "libc.musl-x86_64.so.1", "libc.musl-aarch64.so.1", "ld-linux-x86-64.so.2"}
            for line in dynamic.splitlines():
                if "(NEEDED)" in line:
                    dependency = line.split("[", 1)[1].split("]", 1)[0]
                    assert dependency in bundled or dependency in system, dependency
                if "(RPATH)" in line or "(RUNPATH)" in line:
                    assert all(value.startswith("$ORIGIN") for value in line.split("[", 1)[1].split("]", 1)[0].split(":"))
            symbols = subprocess.check_output(["nm", "-D", "--defined-only", path], text=True)
            exports = [line.split()[-1] for line in symbols.splitlines()]
        assert exports and all(symbol.startswith("lastpng_") for symbol in exports), exports
        # Load extracted binaries without importing Pillow, CFFI, or the plugin.
        # Windows keeps loaded DLLs open, so exit before deleting the directory.
        subprocess.run([sys.executable, "-c", "import ctypes, sys; ctypes.CDLL(sys.argv[1])", path], check=True)
