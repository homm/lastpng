"""Benchmark image encoders on the PNG corpus manifest."""
import argparse
from contextlib import closing, nullcontext
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
import fcntl
import json
import math
import os
from pathlib import Path
import platform
import random
import shlex
import signal
import sqlite3
import struct
import subprocess
import sys
import threading
from tempfile import TemporaryDirectory
from time import monotonic, time_ns
import zlib
from cffi import FFI
from tqdm import tqdm
from zlib_ng import zlib_ng
from encoder_selection import DEFAULT_ENCODERS, DEFAULT_PRESETS, ENCODER_METAVAR, ENCODER_NAMES, NON_PNG, PRESET_HELP, PRESETS, EncoderHelpFormatter, parse_selectors

HERE = Path(__file__).resolve().parent
CORPUS = HERE.parent / "corpus"
BIN = Path(os.environ.get("LASTPNG_BENCH_BIN", HERE / ".build/bin"))
LINUX = platform.system() == "Linux"
LIB_EXT = "so" if LINUX else "dylib"

SERIES_KEY = ("corpus", "os", "arch", "encoder", "preset")
SERIES_SETTINGS = ("cpu", "workers", "version", "boundary")
SERIES_COLUMNS = (*SERIES_KEY, "cpu", "workers", "repeats", "repeat_max_mb", "version", "boundary", "rustc")
SERIES_SCHEMA = """CREATE TABLE benchmark_series(
    id INTEGER PRIMARY KEY, corpus TEXT NOT NULL, os TEXT NOT NULL, arch TEXT NOT NULL,
    encoder TEXT NOT NULL, preset TEXT NOT NULL, cpu TEXT, workers INTEGER, repeats INTEGER,
    repeat_max_mb INTEGER, version TEXT, boundary TEXT, rustc TEXT,
    UNIQUE(corpus,os,arch,encoder,preset))"""
MEASUREMENTS_SCHEMA = """CREATE TABLE measurements(
    path TEXT NOT NULL, series_id INTEGER NOT NULL REFERENCES benchmark_series(id),
    attempts INTEGER, status TEXT, error TEXT, encode_ns INTEGER, decode_ns INTEGER,
    png_bytes INTEGER, idat_bytes INTEGER, color INTEGER, depth INTEGER, adam7 INTEGER,
    filters_zcompressed BLOB, encode_cpu_ns INTEGER, PRIMARY KEY(path,series_id))"""


class UnsupportedInput(ValueError):
    pass


def select_encoders(values):
    selected = parse_selectors(values or DEFAULT_ENCODERS)
    encoders = {}
    for encoder, presets in selected.items():
        if encoder not in PRESETS:
            raise ValueError(f"unknown encoder: {encoder}; choose from {', '.join(PRESETS)}")
        available = PRESETS[encoder]
        if presets is None:
            if DEFAULT_PRESETS[encoder]:
                encoders[encoder] = DEFAULT_PRESETS[encoder]
        else:
            missing = presets.difference(available)
            if missing:
                raise ValueError(f"unknown presets for {encoder}: {', '.join(sorted(missing))}")
            encoders[encoder] = tuple(p for p in available if p in presets)
    return encoders


NATIVE_CDEF = """
    typedef struct { uint64_t iterations, elapsed_ns; } CpuSample;
    CpuSample measure_cpu(double seconds);
    typedef struct { const unsigned char *data; size_t size; } BufferView;
    typedef struct {
        uint32_t width, height, depth, color;
        BufferView pixels, palette, transparency, encoded;
    } ImageView;
    long long prepare_native_source(const char *, const char *, void **, ImageView *, char *, size_t);
    void free_native_source(void *);
    long long encode_jixel(const char *, const void *, unsigned char **, size_t *, char *, size_t);
    void free_png(unsigned char *, size_t);
    void *prepare_reference(const char *);
    void free_reference(void *);
    void reference_image(const void *, ImageView *);
    long long encode_native(const char *, const ImageView *, const unsigned char **, size_t *, void **);
    long long verify_native(const ImageView *, const unsigned char *, size_t);
    void free_native(void *);
    long long encode_optipng(const char *, const char *, const char *);
    long long encode_ect(const char *, const char *);
"""


def load_rust(ffi):
    ffi.cdef(NATIVE_CDEF)
    path = Path(os.environ.get("CARGO_TARGET_DIR", HERE / "target")) / f"release/liblastpng_bench.{LIB_EXT}"
    return ffi.dlopen(str(path))


class NativeAdapter:
    def __init__(self, ffi, rust, library, name):
        self.ffi = ffi
        self.rust = rust
        self.library = library
        self.decoder = ffi.dlopen(str(BIN / f"webp.{LIB_EXT}")) if name == "wll" else library
        self.name = name

    def encode(self, preset, source):
        ffi = self.ffi
        error = ffi.new("char[1501]")
        source_owner = ffi.new("void **")
        image = ffi.new("ImageView *")
        result = self.rust.prepare_native_source(self.name.encode(), source, source_owner, image, error, ffi.sizeof(error))
        if result == -2:
            raise UnsupportedInput(f"{self.name} does not support this source representation")
        if result < 0:
            raise ValueError(ffi.string(error).decode(errors="replace"))
        prepared = ffi.gc(source_owner[0], self.rust.free_native_source)
        if self.name == "jixel":
            output = ffi.new("unsigned char **")
            size = ffi.new("size_t *")
            ns = self.rust.encode_jixel(preset.encode(), prepared, output, size, error, ffi.sizeof(error))
            ffi.release(prepared)
            if ns < 0:
                raise ValueError(ffi.string(error).decode(errors="replace"))
            length = size[0]
            owned = ffi.gc(output[0], lambda data: self.rust.free_png(data, length))
            return ns, ffi.buffer(owned, length)
        output = ffi.new("const unsigned char **")
        size = ffi.new("size_t *")
        owner = ffi.new("void **")
        ns = self.library.encode_native(preset.encode(), image, output, size, owner)
        # Keep the borrowed pixel buffers alive throughout the native call.
        ffi.release(prepared)
        if ns == -2:
            raise UnsupportedInput(f"{self.name} does not support these image dimensions")
        if ns < 0:
            raise ValueError(f"{self.name} encoding failed")
        handle = owner[0]
        owned = ffi.gc(output[0], lambda data: self.library.free_native(handle))
        return ns, ffi.buffer(owned, size[0])

    def verify(self, source, data):
        ffi = self.ffi
        reference = self.rust.prepare_reference(source)
        if reference == ffi.NULL:
            raise ValueError("cannot decode reference PNG")
        reference = ffi.gc(reference, self.rust.free_reference)
        image = ffi.new("ImageView *")
        self.rust.reference_image(reference, image)
        result = self.decoder.verify_native(image, ffi.from_buffer(data), len(data))
        ffi.release(reference)
        return result


def read_series(db):
    tables = {r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    if "benchmark_series" in tables:
        cursor = db.execute("SELECT id," + ",".join(SERIES_COLUMNS) + " FROM benchmark_series")
    elif "run" in tables:
        overrides = "repeat_overrides" in tables
        repeats = "coalesce(o.repeats,r.repeats)" if overrides else "r.repeats"
        join = "LEFT JOIN repeat_overrides o USING(path,encoder,preset)" if overrides else ""
        cursor = db.execute(f"""SELECT DISTINCT r.corpus,
            CASE WHEN r.os LIKE 'Linux %' THEN 'linux' ELSE 'darwin' END AS os,
            r.arch,m.encoder,m.preset,
            r.cpu,m.workers,{repeats} AS repeats,r.repeat_max_mb,
            p.version,p.boundary,r.rustc FROM measurements m {join}
            CROSS JOIN run r JOIN profiles p ON p.encoder=m.encoder""")
    elif tables:
        raise ValueError("existing database does not contain benchmark series or a legacy run")
    else:
        return {}
    names = [c[0] for c in cursor.description]
    grouped = {}
    for values in cursor:
        row = dict(zip(names, values))
        key = tuple(row[k] for k in SERIES_KEY)
        grouped.setdefault(key, []).append(row)
    conflicts = []
    for key, rows in grouped.items():
        differences = [f"{field}={sorted({r[field] for r in rows}, key=repr)!r}"
                       for field in SERIES_SETTINGS if len({r[field] for r in rows}) > 1]
        if differences:
            conflicts.append(f"{key}: " + ", ".join(differences))
    if conflicts:
        raise ValueError("cannot migrate conflicting historical series:\n" + "\n".join(conflicts))
    return {key: rows[0] for key, rows in grouped.items()}


def check_series(saved, selected):
    conflicts = []
    warnings = []
    for row in selected:
        key = tuple(row[k] for k in SERIES_KEY)
        if key not in saved:
            continue
        differences = []
        flags = []
        for field in SERIES_SETTINGS:
            previous = saved[key][field]
            if previous != row[field]:
                if field == "version":
                    warnings.append(f"warning: Series: {key}:\n"
                                    f"    version: saved {previous!r}, loaded {row[field]!r}")
                    continue
                differences.append(f"{field}: saved {previous!r}, requested {row[field]!r}")
                if field == "workers" and previous is not None:
                    flags.append(f"--{field.replace('_', '-')} {previous}")
        if differences:
            remedy = f"resume with {' '.join(flags)} if the other conditions match or use --overwrite" if flags else "use --overwrite"
            conflicts.append(f"Series: {key}:\n    " + "\n    ".join([*differences, remedy]))
    if conflicts:
        raise ValueError("incompatible benchmark series:\n" + "\n\n".join(conflicts))
    return warnings


def queue_cpu(pool, native, workers, *, startup):
    barrier = threading.Barrier(workers) if startup else None

    def sample():
        if barrier is not None:
            barrier.wait()
            try:
                native.measure_cpu(0.5)
            except Exception:
                barrier.abort()
                raise
            barrier.wait()
        result = native.measure_cpu(1.0)
        return threading.get_native_id(), result.iterations, result.elapsed_ns

    return [pool.submit(sample) for _ in range(workers)]


def record_cpu(db, samples, series_ids, run_ns, phase):
    with db:
        # Earlier databases allowed only one sample per thread and phase.
        migrate = any(col[1] == "worker" and col[5] for col in db.execute("PRAGMA table_info(cpu_samples)"))
        if migrate:
            db.execute("BEGIN")
            db.execute("ALTER TABLE cpu_samples RENAME TO old_cpu_samples")
        db.execute("""CREATE TABLE IF NOT EXISTS cpu_samples(
            series_id INTEGER NOT NULL REFERENCES benchmark_series(id) ON DELETE CASCADE,
            run_ns INTEGER NOT NULL, workload TEXT NOT NULL, phase TEXT NOT NULL,
            worker INTEGER NOT NULL, iterations INTEGER NOT NULL, elapsed_ns INTEGER NOT NULL)""")
        if migrate:
            db.execute("INSERT INTO cpu_samples SELECT * FROM old_cpu_samples")
            db.execute("DROP TABLE old_cpu_samples")
        db.executemany("INSERT INTO cpu_samples VALUES (?,?,?,?,?,?,?)",
                       ((sid, run_ns, "lz-v1", phase, *s) for sid in series_ids for s in samples))
    rates = [n * 1e9 / ns for _, n, ns in samples]
    mean = sum(rates) / len(rates)
    tqdm.write(f"CPU {phase}: {mean:.1f} iterations/s per sample "
               f"(min {min(rates):.1f}, max {max(rates):.1f})")
    return mean


def list_series(db, database, external_corpus=None, manifest=None):
    saved = read_series(db)
    if not saved:
        print("No benchmark series.")
        return
    groups = {}
    incomplete = []
    for key in sorted(saved):
        series = saved[key]
        if "id" in series:
            condition, parameters = "m.series_id=?", (series["id"], series["corpus"])
            corpus = "i.corpus=?"
        else:
            condition = "m.encoder=? AND m.preset=?"
            parameters = (series["encoder"], series["preset"])
            corpus = "1"
        total, ok, unsupported, errors, missing = db.execute(f"""SELECT count(*),
            coalesce(sum(m.status='ok'),0), coalesce(sum(m.status='unsupported'),0),
            coalesce(sum(m.path IS NOT NULL AND (m.status IS NULL OR m.status NOT IN ('ok','unsupported'))),0),
            coalesce(sum(m.path IS NULL),0)
            FROM images i LEFT JOIN measurements m ON m.path=i.path AND {condition}
            WHERE {corpus}""", parameters).fetchone()
        environment = (series['corpus'], series['os'], series['arch'], series['cpu'])
        groups.setdefault(environment, []).append([
            f"{series['encoder']}:{series['preset']}", f"{ok} {ok + unsupported} {total}",
            '+' if series['preset'] in DEFAULT_PRESETS.get(series['encoder'], ()) else '',
            series['workers'], series['version'],
        ])
        if errors or missing:
            incomplete.append((environment, series))
    if db.execute("SELECT 1 FROM sqlite_master WHERE name='cpu_samples'").fetchone():
        print("CPU control (iterations/s per sample)")
        for name, run, workload, workers, start, end in db.execute("""
                SELECT s.encoder || ':' || s.preset, run_ns, workload, sum(phase='start'),
                       avg(CASE WHEN phase='start' THEN iterations*1e9/elapsed_ns END),
                       avg(CASE WHEN phase='end' THEN iterations*1e9/elapsed_ns END)
                FROM cpu_samples JOIN benchmark_series s ON s.id=series_id
                GROUP BY series_id,run_ns,workload ORDER BY run_ns,series_id"""):
            delta = f"{end:.1f} ({end/start-1:+.2%})" if end else "incomplete"
            print(f"{name} {run} {workload} {workers} workers: {start:.1f} -> {delta}")
    for (corpus, operating_system, arch, cpu), rows in groups.items():
        print(f"\n{corpus} | {operating_system}/{arch} | {cpu}")
        table = [["Encoder:preset", "OK Done total", "Default", "Workers", "Version"],
                 *[[str(value) if value is not None else "?" for value in row] for row in rows]]
        widths = [max(map(len, column)) for column in zip(*table)]
        for row in table:
            print("  ".join(value.rjust(width) if i == 1 else value.ljust(width)
                            for i, (value, width) in enumerate(zip(row, widths))).rstrip())
    if not incomplete:
        print("\nAll series are complete.")
        return
    print("\nResume incomplete series on their saved OS/architecture and CPU:")
    for (corpus, operating_system, arch, cpu), series in incomplete:
        selector = f"{series['encoder']}:{series['preset']}"
        print(f"# {corpus} | {operating_system}/{arch} | {cpu}")
        if series['preset'] not in PRESETS.get(series['encoder'], ()):
            print(f"# {selector}: unavailable in the current benchmark; cannot generate a resume command.")
            continue
        if series['workers'] is None:
            print(f"# {selector}: saved timing settings are unknown; cannot generate a resume command.")
            continue
        corpus_args = ['--corpus', str(external_corpus), '--corpus-id', series['corpus']] if external_corpus is not None else []
        corpus_args += ['--manifest', str(manifest)] if manifest is not None else []
        print(shlex.join(['python', sys.argv[0], str(database), *corpus_args, '--encoder', selector,
                          '--workers', str(series['workers'])]))


def print_table(database, selectors):
    from plot import load_comparison

    comparison = load_comparison(database, selectors or [])
    points = sorted(comparison.points, key=lambda point: point.megabytes, reverse=True)
    with sqlite3.connect(database.resolve().as_uri() + '?mode=ro', uri=True) as db:
        counts = {(encoder, preset): count for encoder, preset, count in db.execute('''
            SELECT s.encoder,s.preset,count(*) FROM measurements m
            JOIN benchmark_series s ON s.id=m.series_id WHERE m.status='ok'
            GROUP BY s.encoder,s.preset''')}
    show_ok = len({counts[point.encoder, point.preset] for point in points}) > 1
    table = [['Encoder', 'Preset', 'time, s', 'size, MB'] + (['ok'] if show_ok else [])]
    for point in points:
        row = [ENCODER_NAMES.get(point.encoder, point.encoder), point.preset]
        values = [(point.seconds, 3), (point.megabytes, 4)]
        for value, digits in values:
            decimals = max(0, digits - 1 - math.floor(math.log10(value)))
            row.append(f'{value:.{decimals}f}')
        if show_ok:
            row.append(str(counts[point.encoder, point.preset]))
        table.append(row)
    widths = [max(3, *map(len, column)) for column in zip(*table)]
    for index, row in enumerate(table):
        print('| ' + ' | '.join(value.rjust(width) if i >= 2 else value.ljust(width)
                               for i, (value, width) in enumerate(zip(row, widths))) + ' |')
        if index == 0:
            print('| ' + ' | '.join('-' * (width - 1) + ':' if i >= 2 else '-' * width
                                   for i, width in enumerate(widths)) + ' |')


def measurement_batches(jobs):
    paths = list(dict.fromkeys(job[0] for job in jobs))
    random.Random(71).shuffle(paths)
    path_order = {path: index for index, path in enumerate(paths)}
    # Only short, read-only encodes share input buffers.
    by_path = {}
    batches = []
    for job in jobs:
        if ((job[1] == "lastpng" and job[2] in ("1", "2")) or
                (job[1] == "rust-png" and job[2] in ("fastest", "fast"))):
            by_path.setdefault(job[0], []).append(job)
        else:
            batches.append([job])
    for group in by_path.values():
        batches.extend(group[i:i+4] for i in range(0, len(group), 4))
    batches.sort(key=lambda batch: path_order[batch[0][0]])
    return batches


def print_startup_series(encoders, paths, complete_keys, db, corpus):
    table = [["Encoder:preset", "OK Done total", "Default"]]
    for encoder, presets in encoders.items():
        for preset in presets:
            done = sum((path, encoder, preset) in complete_keys for path in paths)
            ok = sum(path in paths for path, in db.execute('''SELECT m.path FROM measurements m
                JOIN benchmark_series s ON s.id=m.series_id
                WHERE s.corpus=? AND s.encoder=? AND s.preset=? AND m.status='ok' ''',
                (corpus, encoder, preset)))
            table.append([f"{encoder}:{preset}", f"{ok} {done} {len(paths)}",
                          '+' if preset in DEFAULT_PRESETS.get(encoder, ()) else ''])
    widths = [max(map(len, column)) for column in zip(*table)]
    for row in table:
        print("  ".join(value.rjust(width) if i == 1 else value.ljust(width)
                        for i, (value, width) in enumerate(zip(row, widths))).rstrip(), flush=True)


def migrate_series(db):
    current = db.execute("SELECT 1 FROM sqlite_master WHERE name='benchmark_series'").fetchone()
    if not current:
        saved = read_series(db)
    for column in ("decode_ns", "encode_cpu_ns"):
        if not db.execute("SELECT 1 FROM pragma_table_info('measurements') WHERE name=?", (column,)).fetchone():
            db.execute(f"ALTER TABLE measurements ADD COLUMN {column} INTEGER")
    if current:
        return
    migrate_filters(db)
    migrate_attempts(db)
    with db:
        db.execute("BEGIN IMMEDIATE")
        db.execute(SERIES_SCHEMA)
        db.executemany("INSERT INTO benchmark_series (" + ",".join(SERIES_COLUMNS) + ") VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
                       (tuple(row[k] for k in SERIES_COLUMNS) for row in saved.values()))
        db.execute("ALTER TABLE measurements RENAME TO old_measurements")
        db.execute(MEASUREMENTS_SCHEMA)
        db.execute("""INSERT INTO measurements
            SELECT m.path,s.id,m.attempts,m.status,m.error,m.encode_ns,m.decode_ns,
                m.png_bytes,m.idat_bytes,m.color,m.depth,m.adam7,m.filters_zcompressed,m.encode_cpu_ns
            FROM old_measurements m CROSS JOIN run r
            JOIN benchmark_series s ON s.corpus=r.corpus
                AND s.os=CASE WHEN r.os LIKE 'Linux %' THEN 'linux' ELSE 'darwin' END AND s.arch=r.arch
                AND s.encoder=m.encoder AND s.preset=m.preset""")
        if db.execute("SELECT count(*) FROM measurements").fetchone() != db.execute(
                "SELECT count(*) FROM old_measurements").fetchone():
            raise ValueError("migration could not assign every measurement to a series")
        db.execute("DROP TABLE old_measurements")
        db.execute("ALTER TABLE images RENAME TO old_images")
        db.execute("""CREATE TABLE images(corpus TEXT, path TEXT, category TEXT, bytes INTEGER,
            width INTEGER, height INTEGER, color INTEGER, depth INTEGER, adam7 INTEGER,
            PRIMARY KEY(corpus,path))""")
        db.execute("INSERT INTO images SELECT r.corpus,i.* FROM old_images i CROSS JOIN run r")
        db.execute("DROP TABLE old_images")
        db.execute("DROP TABLE IF EXISTS repeat_overrides")
        db.execute("DROP TABLE run")
        db.execute("DROP TABLE profiles")


def pending_series(db, saved, selected, paths):
    pending = []
    complete_keys = set()
    for row in selected:
        existing = saved.get(tuple(row[k] for k in SERIES_KEY))
        complete = set()
        if existing:
            if "id" in existing:
                condition, parameters = "series_id=?", (existing["id"],)
            else:
                condition, parameters = "encoder=? AND preset=?", (row["encoder"], row["preset"])
            complete = {path for path, in db.execute(
                f"SELECT path FROM measurements WHERE {condition} AND status IN ('ok','unsupported')", parameters)}
        complete_keys.update((path, row["encoder"], row["preset"]) for path in complete)
        if not paths.issubset(complete):
            pending.append(row)
    return pending, complete_keys


def prepare_series(db, selected, overwrite):
    saved = read_series(db)
    if not overwrite:
        for warning in check_series(saved, selected):
            print(warning, file=sys.stderr)
    ids = {}
    with db:
        for row in selected:
            key = tuple(row[k] for k in SERIES_KEY)
            existing = saved.get(key)
            if existing:
                series_id = existing["id"]
                if overwrite:
                    db.execute("DELETE FROM measurements WHERE series_id=?", (series_id,))
                    if db.execute("SELECT 1 FROM sqlite_master WHERE name='cpu_samples'").fetchone():
                        db.execute("DELETE FROM cpu_samples WHERE series_id=?", (series_id,))
                    db.execute("UPDATE benchmark_series SET " + ",".join(f"{k}=?" for k in SERIES_COLUMNS)
                               + " WHERE id=?", (*[row[k] for k in SERIES_COLUMNS], series_id))
            else:
                series_id = db.execute("INSERT INTO benchmark_series (" + ",".join(SERIES_COLUMNS) + ") VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
                                       tuple(row[k] for k in SERIES_COLUMNS)).lastrowid
            ids[row["encoder"], row["preset"]] = series_id
    return ids


def migrate_filters(db):
    columns = {row[1] for row in db.execute("PRAGMA table_info(measurements)")}
    if "filters" not in columns:
        return
    db.create_function("compress_filters", 1, lambda data: zlib_ng.compress(data, 5))
    try:
        with db:
            db.execute("UPDATE measurements SET filters=compress_filters(filters) WHERE filters IS NOT NULL")
            db.execute("ALTER TABLE measurements RENAME COLUMN filters TO filters_zcompressed")
    finally:
        db.create_function("compress_filters", 1, None)


def migrate_attempts(db):
    columns = {row[1] for row in db.execute("PRAGMA table_info(measurements)")}
    if "repeat" not in columns:
        return
    with db:
        if db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='attempts'").fetchone():
            db.execute("""UPDATE measurements SET repeat=NULLIF((
                SELECT count(*) FROM attempts a WHERE a.path=measurements.path
                AND a.encoder=measurements.encoder AND a.preset=measurements.preset),0)""")
            db.execute("DROP TABLE attempts")
        else:
            db.execute("UPDATE measurements SET repeat=NULL")
        db.execute("ALTER TABLE measurements RENAME COLUMN repeat TO attempts")


def structure(data, inflate=None):
    width, height, depth, color, _, _, adam7 = struct.unpack(">IIBBBBB", data[16:29])
    offset = 8
    chunks = []
    view = memoryview(data)
    while offset < len(data):
        size, tag = struct.unpack_from(">I4s", data, offset)
        if tag == b"IDAT":
            chunks.append(view[offset+8:offset+8+size])
        offset += 12 + size
    idat = chunks[0] if len(chunks) == 1 else b"".join(chunks)
    passes = [(0,0,8,8),(4,0,8,8),(0,4,4,8),(2,0,4,4),(0,2,2,4),(1,0,2,2),(0,1,1,2)] if adam7 else [(0,0,1,1)]
    offset = 0
    spans = []
    for x, y, dx, dy in passes:
        w, h = len(range(x, width, dx)), len(range(y, height, dy))
        if w and h:
            stride = 1 + (w * {0:1, 2:3, 3:1, 4:2, 6:4}[color] * depth + 7) // 8
            end = offset + stride * h
            spans.append(slice(offset, end, stride))
            offset = end
    raw = inflate(idat, offset) if inflate else zlib.decompress(idat, bufsize=max(1, offset))
    filters = b"".join(bytes(raw[span]) for span in spans)
    if offset != len(raw) or max(filters) > 4:
        raise ValueError("invalid scanline structure")
    return len(data), len(idat), color, depth, adam7, filters


def remove_hist(data):
    # ECT's libpng 1.6.58 rejects hIST after PLTE even though -strip discards it.
    offset = 8
    while offset + 12 <= len(data):
        size, tag = struct.unpack_from(">I4s", data, offset)
        if tag == b"IDAT":
            break
        if tag == b"hIST":
            return data[:offset] + data[offset + size + 12:]
        offset += size + 12
    return data


def repack_idat(data):
    chunks = []
    idat = []
    offset = 8
    while offset < len(data):
        size, tag = struct.unpack_from(">I4s", data, offset)
        chunk = data[offset:offset + size + 12]
        chunks.append((tag, chunk))
        if tag == b"IDAT":
            idat.append(chunk[8:-4])
        offset += size + 12
    # Repair the zlib wrapper without changing the decoded PNG scanlines.
    compressed = zlib.compress(zlib.decompress(b"".join(idat)[2:], -zlib.MAX_WBITS))
    replacement = struct.pack(">I", len(compressed)) + b"IDAT" + compressed
    replacement += struct.pack(">I", zlib.crc32(replacement[4:]))
    output = [data[:8]]
    for tag, chunk in chunks:
        if tag == b"IDAT":
            if replacement:
                output.append(replacement)
                replacement = b""
        else:
            output.append(chunk)
    return b"".join(output)


def run_one(job, verify_output, encode_image, corpus=CORPUS):
    path, encoder, preset = job
    source = os.fsencode(corpus / path)
    try:
        encode_ns, cpu_ns, data = encode_image(encoder, preset, source)
        decode_ns = verify_output(encoder, source, data)
        if decode_ns < 0:
            raise ValueError("image decode or pixel verification failed")
        return (*job, 1, "ok", None, encode_ns, decode_ns or None, cpu_ns, data)
    except UnsupportedInput as exc:
        return (*job, 0, "unsupported", str(exc), *([None] * 9))
    except (ValueError, OSError, zlib.error, struct.error) as exc:
        return (*job, 1, "error", str(exc), *([None] * 9))


def record_linkage(db, ffi, encoders):
    build = BIN.parent
    backends = {"png-zlib": build / f"zlib/lib/libz-stock.{LIB_EXT}",
                "png-ng": build / f"ng/lib/libz-bench.{LIB_EXT}"}
    db.execute("""CREATE TABLE IF NOT EXISTS linkage(
        encoder TEXT PRIMARY KEY, libpng TEXT, backend TEXT, load_commands TEXT, dyld_trace TEXT)""")
    if LINUX:
        loaded = {line.split()[-1] for line in Path("/proc/self/maps").read_text().splitlines()}
        for name, backend in backends.items():
            if name not in encoders:
                continue
            png = build / name / "lib/libpng16.a"
            adapter = BIN / f"{name}.so"
            link_map = (BIN / f"{name}.map").read_text().splitlines()
            members = [line for line in link_map if line.startswith(f"{png}(")]
            links = [line for line in link_map if line == f"LOAD {backend}"]
            backend = backend.resolve()
            if str(backend) not in loaded:
                raise RuntimeError(f"Missing loaded dependency: {backend}")
            if str(adapter) not in loaded or not members or not links:
                raise RuntimeError(f"Missing loaded adapter or link map entries for {adapter}")
            db.execute("INSERT OR REPLACE INTO linkage VALUES (?,?,?,?,?)",
                       (name, str(png), str(backend), "\n".join(members + links), str(adapter)))
        db.commit()
        return
    ffi.cdef("uint32_t _dyld_image_count(void); const char *_dyld_get_image_name(uint32_t);")
    dyld = ffi.dlopen(None)
    loaded = {Path(ffi.string(dyld._dyld_get_image_name(i)).decode()).resolve()
              for i in range(dyld._dyld_image_count())}
    for name, backend in backends.items():
        if name not in encoders:
            continue
        adapter = build / "bin" / f"{name}.dylib"
        png = (build / name / "lib/libpng16.dylib").resolve()
        backend = backend.resolve()
        commands = []
        for library, dependency in ((adapter, png), (png, backend)):
            listing = subprocess.check_output(["otool", "-L", library], text=True)
            deps = {Path(line.strip().split(" (compatibility version")[0]).resolve()
                    for line in listing.splitlines()[2:]}
            if dependency not in deps or dependency not in loaded or library not in loaded:
                raise RuntimeError(f"Missing loaded dependency: {library} -> {dependency}")
            commands.append(listing)
        db.execute("INSERT OR REPLACE INTO linkage VALUES (?,?,?,?,?)",
                   (name, str(png), str(backend), "".join(commands), "\n".join(map(str, sorted(loaded)))))
    db.commit()


def rust_measurements(ffi, rust, batches, workers, stopped, control, corpus=CORPUS):
    ffi.cdef("""
        typedef struct { const char *source, *encoder, *preset; _Bool first; } Job;
        typedef struct {
            size_t index;
            int64_t encode_ns, cpu_ns, decode_ns;
            size_t png_bytes, idat_bytes;
            uint8_t color, depth, adam7;
            unsigned char *data;
            size_t size;
            uint64_t worker;
            CpuSample sample;
        } Message;
        void *start_queue(const Job *, size_t, size_t);
        int next_measurement(void *, _Bool, Message *);
        void free_queue(void *);
    """)
    jobs = [job for batch in batches for job in batch]
    strings = {}
    def cstring(value):
        if value not in strings:
            strings[value] = ffi.new("char[]", os.fsencode(value))
        return strings[value]
    inputs = ffi.new("Job[]", [(cstring(corpus / path), cstring(encoder), cstring(preset), i == 0)
                               for batch in batches for i, (path, encoder, preset) in enumerate(batch)])
    message = ffi.new("Message *")
    samples = {2: [], 3: []}
    run = rust.start_queue(inputs, len(jobs), workers)
    try:
        received = 0
        while True:
            status = rust.next_measurement(run, bool(stopped()), message)
            if status == 0:
                break
            if status == 1:
                yield None
                continue
            if status in samples:
                samples[status].append((message.worker, message.sample.iterations, message.sample.elapsed_ns))
                if len(samples[status]) == workers and not stopped():
                    control("start" if status == 2 else "end", samples[status])
                continue
            job = jobs[message.index]
            received += 1
            try:
                data = bytes(ffi.buffer(message.data, message.size))
            finally:
                rust.free_png(message.data, message.size)
            if status < 0:
                yield (*job, 1, "error", data.decode(errors="replace"), *([None] * 9))
            else:
                yield (*job, 1, "ok", None, message.encode_ns, message.decode_ns, message.cpu_ns,
                       message.png_bytes, message.idat_bytes, message.color, message.depth, message.adam7, data)
        if not stopped() and received != len(jobs):
            raise RuntimeError(f"Rust workers returned {received} of {len(jobs)} results")
    finally:
        rust.free_queue(run)


def adapter_measurements(rust, batches, workers, stopped, control, run_batch):
    with ThreadPoolExecutor(workers) as pool:
        samples = queue_cpu(pool, rust, workers, startup=True)
        control("start", [future.result() for future in samples])
        pending = iter(batches)
        futures = set()
        job = next(pending, None)
        while job is not None or futures:
            while not stopped() and job is not None and len(futures) < workers:
                futures.add(pool.submit(run_batch, job))
                job = next(pending, None)
                if job is None:
                    tail = queue_cpu(pool, rust, workers, startup=False)
            if not futures:
                break
            done, futures = wait(futures, timeout=0.25, return_when=FIRST_COMPLETED)
            if not done:
                yield None
            for future in done:
                yield from future.result()
        if not stopped():
            control("end", [future.result() for future in tail])


def resolve_manifest(manifest, corpus):
    path = manifest or (corpus or CORPUS) / "main.jsonl"
    if corpus or path.exists() or path.parent.resolve() != CORPUS:
        return path
    root = CORPUS.parent
    if (root / ".git").is_file() and not (CORPUS / "main.jsonl").exists():
        trees = subprocess.check_output(["git", "worktree", "list", "--porcelain", "-z"], cwd=root, text=True)
        main = Path(trees.split("\0", 1)[0].removeprefix("worktree "))
        shared = main / "corpus" / path.name
        if shared.is_file():
            return shared
    return path


def main():
    parser = argparse.ArgumentParser(formatter_class=EncoderHelpFormatter)
    arch = platform.machine()
    arch = {"x86_64": "amd64", "aarch64": "arm64"}.get(arch, arch)
    default_database = HERE / f"iteration-{arch}.sqlite"
    parser.add_argument("database", type=Path, nargs="?", default=default_database,
                        help=f"result database (default: {default_database.name})")
    parser.add_argument("--corpus", type=Path, help="external corpus directory (requires --corpus-id)")
    parser.add_argument("--manifest", type=Path, help="image manifest (default: corpus/main.jsonl). Image paths are relative to its directory unless --corpus is set")
    parser.add_argument("--corpus-id", help="immutable external corpus identifier (requires --corpus)")
    reports = parser.add_mutually_exclusive_group()
    reports.add_argument("--list", action="store_true", help="list saved series and commands to resume incomplete measurements without modifying the database")
    reports.add_argument("--table", action="store_true", help="show selected series on shared successful files, sorted by decreasing output size, without modifying the database")
    parser.add_argument("--linkage-only", action="store_true", help="record libpng adapter dependencies without measuring images")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--min-pixels", type=int, default=0, help="minimum width times height (inclusive)")
    parser.add_argument("--max-pixels", type=int, help="maximum width times height (inclusive)")
    parser.add_argument("--encoder", nargs="+", action="extend",
                        metavar=ENCODER_METAVAR,
                        help="select encoders and optional presets (repeatable; default: PNG encoders)\n" + PRESET_HELP)
    parser.add_argument("--overwrite", action="store_true", help="clear entire selected encoder/preset series before measuring")
    parser.add_argument("--resume", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("use a positive worker count")
    if args.min_pixels < 0 or (args.max_pixels is not None and args.max_pixels < 0):
        parser.error("pixel limits must be nonnegative")
    if (args.corpus is None) != (args.corpus_id is None):
        parser.error("use --corpus and --corpus-id together")
    if args.table:
        try:
            print_table(args.database, args.encoder)
        except (sqlite3.Error, ValueError) as exc:
            parser.error(str(exc))
        return
    if args.list:
        try:
            with sqlite3.connect(args.database.resolve().as_uri() + '?mode=ro', uri=True) as db:
                db.execute('BEGIN')
                list_series(db, args.database, args.corpus, args.manifest)
        except (sqlite3.Error, ValueError) as exc:
            parser.error(str(exc))
        return
    try:
        encoders = select_encoders(args.encoder)
    except ValueError as exc:
        parser.error(str(exc))
    if "optipng" in encoders and args.workers > 8:
        parser.error("OptiPNG has eight isolated native instances; use at most eight workers when selecting optipng")
    ffi = FFI()
    if args.linkage_only:
        adapters = {name: ffi.dlopen(str(BIN / f"{name}.{LIB_EXT}")) for name in ("png-zlib", "png-ng")}
        with sqlite3.connect(args.database) as db:
            record_linkage(db, ffi, adapters)
        return
    ffi.cdef("""long long verify_png_bytes(const char *source, const unsigned char *output, size_t size);
                long long verify_reference(const void *, const unsigned char *, size_t);""")
    rust = load_rust(ffi)
    def verify_output(encoder, source, data):
        if encoder in NON_PNG:
            return adapters[encoder].verify(source, data)
        if worker.shared:
            if worker.reference == ffi.NULL:
                worker.reference = rust.prepare_reference(source)
                if worker.reference == ffi.NULL:
                    raise ValueError("cannot decode reference PNG")
            return rust.verify_reference(worker.reference, ffi.from_buffer(data), len(data))
        return rust.verify_png_bytes(source, ffi.from_buffer(data), len(data))
    manifest = resolve_manifest(args.manifest, args.corpus)
    corpus = (args.corpus or manifest.parent).resolve()
    rows = [json.loads(line) for line in manifest.read_text().splitlines()]
    native = {e: ffi.dlopen(str(BIN / f"{'jxl' if e == 'jixel' else e}.{LIB_EXT}"))
              for e in encoders if e in ("png-zlib", "png-ng", "spng-miniz", "spng-ng", "zopflipng", "fpng", "fpnge", *NON_PNG)}
    adapters = {e: NativeAdapter(ffi, rust, library, e) for e, library in native.items()}
    if "ect" in encoders:
        native["ect"] = ffi.dlopen(str(BIN / f"ect.{LIB_EXT}"))
    if "optipng" in encoders:
        instances = [ffi.dlopen(str(BIN / f"optipng-{i + 1}.{LIB_EXT}")) for i in range(args.workers)]
        native["optipng"] = instances[0]
        opt_instances = iter(instances)
        opt_lock = threading.Lock()
    ffi.cdef("const char *encoder_version(const char *);")
    worker = threading.local()
    rust_encoders = ("rust-png", "oxipng", "oxipng-zopfli", "lastpng")
    ffi.cdef("""long long last_encode_cpu_ns(void);
                long long encode_png_bytes(const char *, const char *, const char *,
                unsigned char **, size_t *, char *, size_t);
                long long prepare_png(const char *, void **, char *, size_t);
                void free_source(void *);
                long long encode_prepared_png(const char *, const char *, void *, unsigned char **, size_t *, char *, size_t);
                _Bool inflate_idat(const unsigned char *, size_t, unsigned char *, size_t);""")
    def inflate(idat, length):
        if not hasattr(worker, "scratch") or len(worker.scratch) < length:
            worker.scratch = bytearray(length)
        raw = memoryview(worker.scratch)[:length]
        if not rust.inflate_idat(ffi.from_buffer(idat), len(idat), ffi.from_buffer(raw), length):
            raise ValueError("invalid IDAT stream or inflated length")
        return raw
    def encode_image(encoder, preset, source):
        if encoder == "ect":
            dest = Path(tmp) / f"ect-{threading.get_ident()}.png"
            dest.write_bytes(Path(os.fsdecode(source)).read_bytes())
            ns = native["ect"].encode_ect(preset.encode(), os.fsencode(dest))
            if ns in (-3, -4):
                repair = repack_idat if ns == -3 else remove_hist
                dest.write_bytes(repair(Path(os.fsdecode(source)).read_bytes()))
                ns = native["ect"].encode_ect(preset.encode(), os.fsencode(dest))
            if ns < 0:
                raise ValueError("ect encoding failed")
            return ns, None, dest.read_bytes()
        if encoder == "optipng":
            if not hasattr(worker, "optipng"):
                with opt_lock:
                    worker.optipng = next(opt_instances)
            dest = Path(tmp) / f"{threading.get_ident()}.png"
            ns = worker.optipng.encode_optipng(preset.encode(), source, os.fsencode(dest))
            if ns == -3:
                repaired = Path(tmp) / f"{threading.get_ident()}-input.png"
                repaired.write_bytes(repack_idat(Path(os.fsdecode(source)).read_bytes()))
                ns = worker.optipng.encode_optipng(preset.encode(), os.fsencode(repaired), os.fsencode(dest))
            if ns < 0:
                raise ValueError("optipng encoding failed")
            return ns, None, dest.read_bytes()
        if encoder in rust_encoders:
            error = ffi.new("char[1501]")
            output = ffi.new("unsigned char **")
            size = ffi.new("size_t *")
            if worker.shared:
                if worker.source == ffi.NULL:
                    handle = ffi.new("void **")
                    if rust.prepare_png(source, handle, error, ffi.sizeof(error)) < 0:
                        raise ValueError(ffi.string(error).decode(errors="replace"))
                    worker.source = handle[0]
                ns = rust.encode_prepared_png(encoder.encode(), preset.encode(), worker.source, output, size, error, ffi.sizeof(error))
            else:
                ns = rust.encode_png_bytes(encoder.encode(), preset.encode(), source, output, size, error, ffi.sizeof(error))
            if ns < 0:
                raise ValueError(ffi.string(error).decode(errors="replace"))
            length = size[0]
            owned = ffi.gc(output[0], lambda data: rust.free_png(data, length))
            return ns, rust.last_encode_cpu_ns(), ffi.buffer(owned, length)
        ns, data = adapters[encoder].encode(preset, source)
        return ns, None, data
    if LINUX:
        cpu = next((line.partition(":")[2].strip() for line in Path("/proc/cpuinfo").read_text().splitlines()
                    if line.startswith("model name")), platform.machine())
    else:
        cpu = subprocess.check_output(["sysctl","-n","machdep.cpu.brand_string"], text=True).strip()
    environment = dict(corpus=args.corpus_id or "corpus-v1", os=platform.system().lower(), arch=platform.machine(), cpu=cpu,
                       workers=args.workers, repeats=1, repeat_max_mb=None,
                       rustc=subprocess.check_output(["rustc","-V"], text=True).strip())
    profiles = [(e, ffi.string((native[e] if e in native and e != 'jixel' else rust).encoder_version(e.encode())).decode(),
                 {"optipng": "file-to-file", "ect": "file-to-file", "zopflipng": "png-memory-to-png", "imagezero": "pixels-to-iz", "fnbli": "pixels-to-fnbli",
                  "webp": "pixels-to-webp", "wll": "pixels-to-webp", "avif-aom": "pixels-to-avif",
                  "heic-x265": "pixels-to-heic", "jxl": "pixels-to-jxl", "jixel": "pixels-to-jxl", "qoi": "pixels-to-qoi"}.get(e, "pixels-to-png"))
                for e in encoders]
    selected = [dict(environment, encoder=e, preset=p, version=v, boundary=b)
                for e,v,b in profiles for p in encoders[e]]
    images = [(environment["corpus"],r["path"],r["group"],r["size"],r["width"],r["height"],r["color_type"],r["depth"],r["adam7"]) for r in rows]
    try:
        lockfile = Path(str(args.database) + ".lock").open("a+b")
        fcntl.flock(lockfile, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except (FileNotFoundError, BlockingIOError) as exc:
        parser.error(f"cannot lock {args.database}: {exc}")
    db = sqlite3.connect(args.database)
    db.execute("PRAGMA foreign_keys=ON")
    selected_rows = [r for r in rows if r["width"] * r["height"] >= args.min_pixels
                     and (args.max_pixels is None or r["width"] * r["height"] <= args.max_pixels)]
    complete_keys = set()
    try:
        saved = read_series(db)
        if not args.overwrite:
            selected, complete_keys = pending_series(db, saved, selected, {r["path"] for r in selected_rows})
            check_series(saved, selected)
        if db.execute("SELECT count(*) FROM sqlite_master WHERE type='table'").fetchone()[0]:
            migrate_series(db)
        else:
            with db:
                db.execute("""CREATE TABLE images(corpus TEXT, path TEXT, category TEXT, bytes INTEGER,
                    width INTEGER, height INTEGER, color INTEGER, depth INTEGER, adam7 INTEGER,
                    PRIMARY KEY(corpus,path))""")
                db.execute(SERIES_SCHEMA)
                db.execute(MEASUREMENTS_SCHEMA)
        series_ids = prepare_series(db, selected, args.overwrite)
    except ValueError as exc:
        parser.error(str(exc))
    with db:
        db.executemany("INSERT OR IGNORE INTO images VALUES (?,?,?,?,?,?,?,?,?)", images)
    record_linkage(db, ffi, encoders)
    complete = 0
    jobs = []
    for row in selected_rows:
        for encoder, presets in encoders.items():
            for preset in presets:
                key = (row["path"], encoder, preset)
                if key in complete_keys:
                    complete += 1
                else:
                    jobs.append(key)
    print_startup_series(encoders, {r["path"] for r in selected_rows}, complete_keys, db, environment['corpus'])
    print(f"{len(jobs)} pending measurements", flush=True)
    stopped = 0
    def request_stop(signum, frame):
        nonlocal stopped
        stopped = signum
    signal.signal(signal.SIGTERM, request_stop)
    signal.signal(signal.SIGINT, request_stop)
    errors = 0
    unsupported = 0
    written = 0
    batches = measurement_batches(jobs)
    def run_batch(batch):
        worker.shared = len(batch) > 1
        worker.source = worker.reference = ffi.NULL
        results = []
        try:
            for job in batch:
                if stopped:
                    break
                result = run_one(job, verify_output, encode_image, corpus)
                if result[4] == "ok":
                    try:
                        if result[1] in NON_PNG:
                            result = (*result[:9], len(result[9]), *([None] * 5))
                        else:
                            metadata = structure(result[9], inflate)
                            result = (*result[:9], *metadata[:-1], zlib_ng.compress(metadata[-1], 5))
                    except (ValueError, OSError, zlib.error, struct.error) as exc:
                        result = (*result[:4], "error", str(exc), *([None] * 9))
                    finally:
                        if hasattr(worker, "scratch") and len(worker.scratch) > 2_000_000:
                            worker.scratch = bytearray()
                results.append(result)
            return results
        finally:
            if worker.source != ffi.NULL:
                rust.free_source(worker.source)
            if worker.reference != ffi.NULL:
                rust.free_reference(worker.reference)
    run_ns = time_ns()
    start_rate = None
    def control(phase, samples):
        nonlocal start_rate
        rate = record_cpu(db, samples, series_ids.values(), run_ns, phase)
        if phase == "start":
            start_rate = rate
        else:
            tqdm.write(f"CPU throughput change: {rate/start_rate-1:+.2%}")

    if not jobs:
        results = nullcontext(())
    elif all(encoder in rust_encoders for encoder in encoders):
        results = closing(rust_measurements(ffi, rust, batches, args.workers, lambda: stopped, control, corpus))
    else:
        results = closing(adapter_measurements(rust, batches, args.workers, lambda: stopped, control, run_batch))
    with ((TemporaryDirectory(prefix="lastpng-") if "ect" in encoders or "optipng" in encoders else nullcontext()) as tmp,
          results as stream,
          tqdm(total=complete + len(jobs), initial=complete, unit="obs",
               desc="Measurements", smoothing=0.03) as progress):
        buffered = []
        deadline = 0
        def flush():
            nonlocal written
            with db:
                db.executemany("""INSERT OR REPLACE INTO measurements(
                    path,series_id,attempts,status,error,encode_ns,decode_ns,encode_cpu_ns,png_bytes,idat_bytes,
                    color,depth,adam7,filters_zcompressed) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                               ((r[0], series_ids[r[1:3]], *r[3:]) for r in buffered))
            written += len(buffered)
            progress.update(len(buffered))
            buffered.clear()

        for result in stream:
            if result is not None:
                if not buffered:
                    deadline = monotonic() + 0.25
                buffered.append(result)
                if result[4] == "unsupported":
                    unsupported += 1
                elif result[4] != "ok":
                    errors += 1
                    progress.write(str(result[:6]))
            if buffered and (len(buffered) >= 32 or monotonic() >= deadline):
                flush()
        if buffered:
            flush()
    db.close()
    lockfile.close()
    summary = f"{len(rows)} images, {written} measurements written, {errors} errors"
    print(summary + (f", {unsupported} unsupported" if unsupported else ""))
    return 128 + stopped if stopped else bool(errors)


if __name__ == "__main__":
    raise SystemExit(main())
