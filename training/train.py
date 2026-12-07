"""Train the five-output MaxEffort correction policy on complete images."""

import argparse
import base64
import csv
import ctypes as ct
import functools
import hashlib
import json
import os
import sqlite3
import sys
import weakref
import zipfile
import zlib
from result_cache import ResultCache
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from threading import Lock
from time import perf_counter

for name in (
    "OPENBLAS_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
):
    os.environ[name] = "1"
import numpy as np  # noqa: E402  Set BLAS thread limits before importing NumPy.

HERE = Path(__file__).resolve().parent
MODEL = HERE.parent / "models/rows.f32le"
MODEL_COUNT = 2657
RESULT_CACHE = None
CACHE_LOOKUP = ct.CFUNCTYPE(ct.c_size_t, ct.c_void_p, ct.c_size_t)


def parameters(theta):
    if theta.size != 1293:
        raise ValueError("Expected 1,293 parameters for the production architecture")
    parts = np.split(theta, [80, 736, 1216, 1228, 1288])
    parts[0] = parts[0].reshape(20, 4)
    parts[1] = parts[1].reshape(82, 8)
    parts[2] = parts[2].reshape(40, 12)
    parts[-2] = parts[-2].reshape(12, 5)
    return parts


def limit_gradient(grad, scale):
    norm = float(np.linalg.norm(grad))
    divisor = max(scale, norm)
    limited = grad / divisor if divisor else grad.copy()
    scale = 0.9 * scale + 0.1 * norm if scale else norm
    return limited, scale


def backward(theta, x, ds=None, *, tags=None, prior=None):
    a, w, u, b, o, t = parameters(theta)
    future = x[:, 50:].reshape(-1, 20)
    z = np.concatenate([x[:, :50], (future @ a).reshape(-1, 32)], 1)
    local = np.maximum(z @ w, 0)
    flat = local.reshape(-1, 40)
    h = np.maximum(flat @ u + b, 0)
    if tags is not None:
        logits = h @ o + t + prior
        prob = np.exp(logits - logits.max(1, keepdims=True))
        ds = -prob / prob.sum(1, keepdims=True)
        ds[np.arange(len(tags)), tags] += 1
    dh = (ds @ o.T) * (h > 0)
    dl = (dh @ u.T).reshape(-1, 8) * (local > 0)
    da = future.T @ (dl @ w[50:].T).reshape(-1, 4)
    return np.concatenate(
        [v.ravel() for v in (da, z.T @ dl, flat.T @ dh, dh.sum(0), h.T @ ds, ds.sum(0))]
    )


def pack(theta, mean, inv):
    # Fold the shared linear projection into the existing inference matrix.
    a, w, u, b, o, t = parameters(theta)
    matrix = np.zeros((210, 8), dtype=np.float32)
    matrix[:50] = w[:50]
    for k in range(8):
        matrix[50 + 20 * k : 70 + 20 * k] = (
            a @ w[50 + 4 * k : 54 + 4 * k]
        )

    return (
        np.concatenate([mean, inv, matrix.ravel(), u.ravel(), b, o.ravel(), t]).astype("<f4").tobytes()
    )


def export_epoch(run, epoch, output):
    run = run or HERE / "work/run"
    with np.load(run / f"state{epoch}.npz") as state:
        data = pack(state["theta"], state["mean"], state["inv"])
    if len(data) != MODEL_COUNT * 4 or not np.isfinite(np.frombuffer(data, dtype="<f4")).all():
        raise SystemExit("Invalid model weights")
    output.write_bytes(data)
    print(f"Exported {run.name} epoch {epoch} to {output} ({len(data):,} bytes)")


def worst_files(greedy, sizes, records):
    span = greedy - records
    remaining = np.divide(sizes - records, span, out=np.zeros(len(sizes), dtype=np.float64), where=span != 0)
    remaining = np.clip(remaining, 0., 1.)
    return np.argsort(-remaining, kind="stable")[:40]


def epoch_batches(count, hardest, rng):
    batches = []
    for regular in rng.permutation(count).reshape(-1, 16):
        pool = np.setdiff1d(hardest, regular)
        extra = rng.choice(pool, 4, replace=False)
        batches.append(np.r_[regular, extra])
    return np.array(batches)


def connect(path):
    db = sqlite3.connect(path, isolation_level=None)
    db.executescript("""

    CREATE TABLE IF NOT EXISTS records(path TEXT PRIMARY KEY, tags BLOB,
      size INTEGER, source TEXT, fixed INTEGER);
    CREATE TABLE IF NOT EXISTS record_history(
      id INTEGER PRIMARY KEY, recorded_utc TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
      path TEXT NOT NULL, old_size INTEGER NOT NULL, size INTEGER NOT NULL,
      old_source TEXT NOT NULL, source TEXT NOT NULL, old_tags BLOB NOT NULL, tags BLOB NOT NULL);
    CREATE TRIGGER IF NOT EXISTS log_record AFTER UPDATE ON records
    WHEN NEW.size < OLD.size BEGIN
      INSERT INTO record_history(path,old_size,size,old_source,source,old_tags,tags)
      VALUES(NEW.path,OLD.size,NEW.size,OLD.source,NEW.source,OLD.tags,NEW.tags);
    END;
    """)
    return db


def improve(db, path, tags, size, source, fixed):
    return db.execute(
        """INSERT INTO records VALUES (?,?,?,?,?)
        ON CONFLICT(path) DO UPDATE SET tags=excluded.tags,size=excluded.size,
        source=excluded.source,fixed=excluded.fixed WHERE excluded.size<records.size""",
        (path, tags, size, source, fixed),
    ).rowcount


@functools.cache
def library():
    name = {"darwin": "librow_model.dylib", "win32": "row_model.dll"}.get(
        sys.platform, "librow_model.so"
    )
    lib = ct.CDLL(str(HERE / "target/release" / name))
    ptr, size = ct.c_void_p, ct.c_size_t
    lib.row_open.argtypes = [ct.c_char_p, size, ct.POINTER(size)]
    lib.row_open.restype = ptr
    lib.row_close.argtypes = [ptr]
    lib.row_close.restype = None
    lib.row_encode_trial.argtypes = [
        ptr,
        ct.c_char_p,
        ct.c_uint8,
        ct.c_uint64,
        ct.c_float,
        size,
        size,
        ptr,
        ptr,
        ct.POINTER(size),
        ptr,
    ]
    lib.row_encode_trial.restype = size
    return lib


class Image:
    def __init__(self, path):
        data = (HERE.parent / "corpus" / path).read_bytes()
        self.sha = hashlib.sha256(data).digest()
        height = ct.c_size_t()
        self.ptr = library().row_open(data, len(data), ct.byref(height))
        if not self.ptr:
            raise ValueError(f"Cannot decode {path}")
        self.height = height.value
        self.fixed_size = None
        weakref.finalize(self, library().row_close, self.ptr)


_image_cache = functools.cache(Image)
_image_locks = {}


def image_for(path):
    lock = _image_locks.get(path)
    if lock is None:
        lock = _image_locks.setdefault(path, Lock())
    with lock:
        return _image_cache(path)


image_for.cache_clear = _image_cache.cache_clear


def encode(path, model, mode="score", seed=0, tags=b"", temperature=0.18, window=(0, 0)):
    image = image_for(path)
    if len(model) != MODEL_COUNT * 4 or (
        mode == "replay" and (len(tags) != image.height or max(tags) > 4)
    ):
        raise ValueError(f"Invalid model or filter sequence for {path}")
    action = {
        "score": 0, "sample": 1, "replay": 2, "validate": 3, "rank": 4, "force": 5
    }[mode]
    first, end = (0, image.height) if mode in ("replay", "rank") else window
    if mode in ("sample", "force") and not 0 <= first < end <= image.height:
        raise ValueError("Sampling requires a non-empty row window")
    if mode == "force":
        if len(tags) != 1 or tags[0] > 4:
            raise ValueError("Expected one forced filter for the row window")
    if image.fixed_size is not None and mode != "validate":
        cached = RESULT_CACHE.get(path, image.sha, b"") if RESULT_CACHE is not None else None
        size = cached or image.fixed_size
        if RESULT_CACHE is not None and not cached:
            RESULT_CACHE.put(path, image.sha, b"", size)
        return size, b"", np.empty((0, 5 if mode == "rank" else 1055), dtype=np.float32)
    chosen = ct.create_string_buffer(tags if mode == "replay" else b"", image.height)
    if mode == "force":
        chosen[first:end] = tags * (end - first)
    trace = np.empty((end - first, 5 if mode == "rank" else 1055), dtype=np.float32)
    count = ct.c_size_t()
    failure = []
    cached_size = 0
    def lookup(pointer, length):
        nonlocal cached_size
        try:
            cached_size = RESULT_CACHE.get(path, image.sha, ct.string_at(pointer, length)) or 0
            return cached_size
        except BaseException as error:
            failure.append(error)
            return 0
    callback = CACHE_LOOKUP(lookup) if RESULT_CACHE is not None and mode != "validate" else None
    size = library().row_encode_trial(
        image.ptr, model, action, int(seed), temperature, first, end,
        chosen, trace.ctypes.data, ct.byref(count),
        callback,
    )
    if failure:
        raise failure[0]
    if not size:
        raise ValueError(f"Cannot encode {path}")
    selected = chosen[: count.value]
    if not selected:
        image.fixed_size = size
    if RESULT_CACHE is not None and not cached_size:
        RESULT_CACHE.put(path, image.sha, selected, size)
    return size, selected, trace[: max(0, count.value - first)]


def gradient(rows, theta, mean, inv, tags=None):
    grad = np.zeros_like(theta)
    for start in range(0, len(rows), 256):
        part = rows[start : start + 256]
        raw = part[:, :1050].reshape(-1, 210)
        x = np.clip((raw - mean) * inv, -5, 5)
        if tags is None:
            grad += backward(theta, x, part[:, 1050:])
        else:
            prior = np.maximum(-0.55 * raw[:, 0].reshape(-1, 5), -12)
            grad += backward(
                theta,
                x,
                tags=np.frombuffer(tags, dtype=np.uint8)[start : start + len(part)],
                prior=prior,
            )
    return grad if tags is None else grad / len(rows)


def prepare_record(rows, mean, inv, tags):
    x = np.empty((len(rows), 5, 210), dtype=np.float32)
    prior = np.empty((len(rows), 5), dtype=np.float32)
    for start in range(0, len(rows), 256):
        raw = rows[start:start + 256, :1050].reshape(-1, 210)
        x[start:start + 256] = np.clip((raw - mean) * inv, -5, 5).reshape(-1, 5, 210)
        prior[start:start + 256] = np.maximum(-0.55 * raw[:, 0].reshape(-1, 5), -12)
    return x, prior, np.frombuffer(tags, dtype=np.uint8)


def record_gradient(prepared, theta):
    x, prior, tags = prepared
    grad = np.zeros_like(theta)
    for start in range(0, len(tags), 256):
        grad += backward(theta, x[start:start + 256].reshape(-1, 210),
                         tags=tags[start:start + 256], prior=prior[start:start + 256])
    return grad / len(tags)


def scheduled(pool, work, jobs, cost):
    # Start long jobs first, but preserve the order of records and gradient sums.
    order = sorted(range(len(jobs)), key=lambda i: cost(jobs[i]), reverse=True)
    pending = {i: pool.submit(work, jobs[i]) for i in order}
    return [pending[i].result() for i in range(len(jobs))]


def normalization(pool, train, records, cost):
    # Replay forces the recorded filters, so model scores are ignored.
    unused_weights = bytes(MODEL_COUNT * 4)

    def moments(path):
        _, _, trace = encode(path, unused_weights, "replay", tags=records[path][1])
        x = trace[:, :1050].reshape(-1, 210).astype(np.float64)
        return len(x), x.sum(axis=0), np.einsum("ij,ij->j", x, x)

    paths = [p for p in train if records[p][1]]
    stats = scheduled(pool, moments, paths, cost.get)
    counts, sums, squares = zip(*stats)
    count = sum(counts)
    mean = sum(sums) / count
    std = np.sqrt(np.maximum(sum(squares) / count - mean * mean, 0))
    inv = np.divide(1, std, out=np.zeros_like(std), where=std > 1e-6)
    return mean.astype(np.float32), inv.astype(np.float32)


def load_records(db, rows):
    records = {
        p: (size, b"" if fixed else tags)
        for p, size, tags, fixed in db.execute("SELECT path,size,tags,fixed FROM records")
    }
    for r in rows:
        path, size = r["path"], int(r["record"])
        if path not in records or size < records[path][0]:
            tags = zlib.decompress(base64.b64decode(r["filters"])) if r["filters"] else b""
            improve(db, path, tags, size, "archive", not tags)
            records[path] = (size, tags)
    return records


def latest_epoch(out):
    epochs = sorted(
        (int(p.stem[5:]) for p in out.glob("state*.npz") if p.stem[5:].isdigit()),
        reverse=True,
    )
    for epoch in epochs:
        # Older trainers wrote directly to the final path.
        if zipfile.is_zipfile(out / f"state{epoch}.npz"):
            return epoch
        print(f"Skipping incomplete state{epoch}.npz", file=sys.stderr)
    if epochs:
        raise ValueError(f"No complete checkpoint in {out}")
    return None


def train(args, pool):
    global RESULT_CACHE
    with (HERE / "split.csv").open() as f:
        rows = list(csv.DictReader(f))
    paths = [r["path"] for r in rows]
    train = paths[:320]
    assert [r["split"] for r in rows] == ["train"] * 320 + ["valid"] * 48 and len(
        set(paths)
    ) == 368
    base = np.array([int(r["greedy"]) for r in rows])
    maximum = np.array([int(r["max"]) for r in rows])
    # The first evaluation calibrates the estimate for subsequent batches.
    cost = dict(zip(paths, base / 1e6))

    def measure(path, model, mode):
        start = perf_counter()
        size, tags, _ = encode(path, model, mode)
        cost[path] = perf_counter() - start
        return size, tags

    out = args.out or HERE / "work/run"
    latest = None if args.validate else latest_epoch(out)
    if args.validate:
        model = args.model.read_bytes()
        if len(model) != MODEL_COUNT * 4:
            raise ValueError("Invalid model size")
        sizes = scheduled(
            pool, lambda p: measure(p, model, "validate")[0], paths[320:], cost.get
        )
        print(f"Validation: {len(sizes)} images, {sum(sizes):,} bytes")
        return
    saved_train = None
    out.mkdir(parents=True, exist_ok=True)
    shared = HERE / "work/split-320-48"
    shared.mkdir(parents=True, exist_ok=True)
    RESULT_CACHE = ResultCache(shared / "results.sqlite")
    work = HERE / "work"
    work.mkdir(exist_ok=True)
    db = connect(work / "filter-records.sqlite")
    records = load_records(db, rows)
    cache = {}
    replay_model = bytes(MODEL_COUNT * 4)
    rng = np.random.default_rng()
    tied = np.zeros(len(train), dtype=bool)
    record_weight = 0.15
    batch_scale = guide_scale = 0.0
    if latest is None:
        print("New model, 1293 parameters, computing training normalization")
        mean, inv = normalization(pool, train, records, cost)
        theta = rng.normal(0, 0.08, 1293).astype(np.float32)
        parts = parameters(theta)
        parts[3].fill(0)
        parts[-1].fill(0)
        m = np.zeros_like(theta)
        v = m.copy()
        step = first = leader = restart_epoch = 0
        rollback_stage = 0
        lr = args.lr if args.lr is not None else 0.006
        base_lr = lr
        previous = base[:320].copy()
    else:
        first = latest + 1
        with np.load(out / f"state{latest}.npz") as checkpoint:
            s = {key: checkpoint[key] for key in checkpoint.files}
            loaded_state = s.copy()
            loaded_state.pop("encoder_fingerprint", None)
            loaded_state.pop("applied_learning_rate", None)
            saved_train = s["train_paths"].tolist() if "train_paths" in s else None
            record_weight = float(s.get("record_weight", .15))
            theta, m, v, previous, mean, inv = (
                s[k] if k == "previous" else s[k].astype(np.float32, copy=False)
                for k in ("theta", "m", "v", "previous", "mean", "inv")
            )
            step, leader, restart_epoch = (
                int(s[k]) for k in ("step", "leader", "restart_epoch")
            )
            rollback_stage = int(s.get("rollback_stage", 0))
            lr = float(s["lr"])
            batch_scale = float(s.get("batch_scale", 0.0))
            guide_scale = float(s.get("guide_scale", 0.0))
            anchor_bytes = int(s["anchor_bytes"])
            base_lr = float(s["base_lr"])
            if "tied" in s:
                tied = s["tied"]
            rng.bit_generator.state = json.loads(s["rng"].item())

        print(f"Loaded epoch {latest} from {out}")
        parameters(theta)
    if args.record_weight is not None:
        record_weight = args.record_weight
    changed_rate = latest is not None and args.lr is not None
    changed_train = latest is not None and saved_train != train
    if changed_rate or changed_train:
        m.fill(0)
        v.fill(0)
        step = 0
        batch_scale = guide_scale = 0.
        restart_epoch = latest
        rollback_stage = 0
        if changed_train:
            tied.fill(False)
            lr = base_lr
            print("Training membership changed; reset Adam and stale epochs")
        if changed_rate:
            lr = base_lr = args.lr
            print(f"Set lr={lr:g}; reset Adam and stale epochs")
    print(f"Record replay weight {record_weight:g}, lr={lr:g}")
    print("Batch scaling limit large updates")

    def accept(path, size, tags):
        if size < records[path][0]:
            if not improve(db, path, tags, size, f"{out.name} epoch {epoch}", not tags):
                return
            records[path] = (size, tags)
            cache.pop(path, None)
            if path in train:
                updated.add(path)

    def start_evaluation(ids, weights):
        model = pack(weights, mean, inv)
        files = [paths[i] for i in ids]
        pending = {p: pool.submit(measure, p, model, "score")
                   for p in sorted(files, key=cost.get, reverse=True)}
        return files, pending

    def finish_evaluation(request):
        files, pending = request
        sizes = []
        for path in files:
            size, tags = pending[path].result()
            accept(path, size, tags)
            sizes.append(size)
        return np.array(sizes)

    def evaluate(ids, weights):
        return finish_evaluation(start_evaluation(ids, weights))

    def report(label, ids, sizes):
        # Other runs can improve the shared records while this epoch is running.
        for path, size, tags, fixed in db.execute("SELECT path,size,tags,fixed FROM records"):
            if path in records and size < records[path][0]:
                records[path] = (size, b"" if fixed else tags)
                cache.pop(path, None)
        saved = int(base[ids].sum() - sizes.sum())
        gap = int((base[ids] - maximum[ids]).sum())
        left = int(sizes.sum()) - sum(records[paths[i]][0] for i in ids)
        print(
            f"{label} | Greedy {-saved:+,} B | Max {100 * saved / gap:.2f}% | Records {left:+,} B"
        )

    def baseline_trial(i, model):
        start = perf_counter()
        size, tags, _ = encode(train[i], model, "score")
        return size, tags, perf_counter() - start

    def sample(job, model, temperature, baseline):
        i, seed = job
        path = train[i]
        start = perf_counter()
        draw = np.random.default_rng(seed)
        height = image_for(path).height
        length = int(draw.integers(1, height)) if height > 1 else 1
        first_row = int(draw.integers(height - length + 1))
        size, tags, trace = encode(
            path, model, "sample", draw.bit_generator.random_raw(),
            temperature=temperature,
            window=(first_row, first_row + length),
        )
        unchanged = False
        if baseline.done():
            original_size, original, _ = baseline.result()
            unchanged = not original or original_size == size
        grad = np.zeros_like(theta) if unchanged else gradient(trace, theta, mean, inv)
        return size, tags, grad, perf_counter() - start

    def record_inputs(path, record):
        size, tags = record
        actual, chosen, trace = encode(path, replay_model, "replay", tags=tags)
        if actual != size or chosen != tags:
            raise ValueError(f"Cannot reproduce record for {path}")
        return prepare_record(trace, mean, inv, tags)

    def prepare_records(batch):
        for i in sorted(batch, key=lambda i: cost[train[i]], reverse=True):
            path = train[i]
            record = records[path]
            if record[1] and (path not in cache or cache[path][0] != record):
                cache[path] = record, pool.submit(record_inputs, path, record)

    def record_gradients(batch):
        prepare_records(batch)
        examples = [i for i in batch if records[train[i]][1]]
        pending = {cache[train[i]][1]: i for i in examples}
        gradients = {}
        for ready in as_completed(pending):
            i = pending[ready]
            gradients[i] = pool.submit(record_gradient, ready.result(), theta)
        return [gradients[i].result() for i in examples]

    def update(grad):
        nonlocal step, m, v
        if not np.isfinite(grad).all():
            raise ValueError("Non-finite gradient")
        step += 1
        m = 0.9 * m + 0.1 * grad
        v = 0.999 * v + 0.001 * grad**2
        theta[:] += lr * (m / (1 - 0.9**step)) / (np.sqrt(v / (1 - 0.999**step)) + 1e-8)

    epoch = first
    if latest is not None:
        updated = set()
        old_total = int(previous.sum())
        with np.load(out / f"state{leader}.npz") as saved:
            best = saved["theta"].astype(np.float32, copy=False)
        previous_request = start_evaluation(np.arange(320), best)
        checked_request = start_evaluation(np.arange(320, 368), best)
        latest_request = None if np.array_equal(theta, best) else start_evaluation(np.arange(320), theta)
        previous = finish_evaluation(previous_request)
        checked = finish_evaluation(checked_request)
        np.save(out / f"sizes{leader}.npy", np.r_[previous, checked])
        print(f"Rechecked leader {leader} on the current encoder")
        report(f"Train {leader}", np.arange(320), previous)
        report(f"Valid {leader}", np.arange(320, 368), checked)
        if updated:
            print(f"Records improved {len(updated)}, total {sum(records[p][0] for p in train):,}")
        anchor_bytes = int(previous.sum()) if changed_rate or changed_train else anchor_bytes + int(previous.sum()) - old_total
        loaded_state.update(
            previous=previous, m=m, v=v, step=step, lr=lr, base_lr=base_lr,
            restart_epoch=restart_epoch, anchor_bytes=anchor_bytes, rollback_stage=rollback_stage,
            batch_scale=batch_scale, guide_scale=guide_scale,
            train_paths=np.array(train),
            record_weight=record_weight,
        )
        latest_sizes = previous.copy() if latest_request is None else finish_evaluation(latest_request)
        loaded_state["latest_sizes"] = latest_sizes
        loaded_state.pop("schedule_seed", None)
        loaded_state.pop("lesson_rng", None)
        pending = out / ".pending.npz"
        np.savez(pending, **loaded_state)
        pending.replace(out / f"state{latest}.npz")
    while args.epochs is None or epoch <= args.epochs:
        updated = set()
        stale_epochs = epoch - 1 - restart_epoch
        if stale_epochs >= 60:
            print(f"Stopped. Best training epoch {leader}")
            break
        stage = min(4, max(0, stale_epochs // 4))
        if stage > rollback_stage:
            rates = {1: 0.5, 2: 2, 3: 0.25, 4: 0.125}
            theta = best.copy()
            m.fill(0)
            v.fill(0)
            step = 0
            lr = base_lr * rates[stage]
            rollback_stage = stage
            print(f"After {stale_epochs} stale epochs restored epoch {leader}, reset Adam, lr={lr:g}")
        if epoch:
            record_sizes = np.array([records[p][0] for p in train])
            hardest = worst_files(base[:320], latest_sizes, record_sizes)
            batches = epoch_batches(len(train), hardest, rng)
            diagnostics = []
            for batch_number, batch in enumerate(batches, 1):
                lessons = record_gradients(batch) if record_weight else []
                if lessons:
                    guide = np.sum(lessons, axis=0)
                    guide, guide_scale = limit_gradient(guide, guide_scale)
                    update(guide * record_weight)
                packed = pack(theta, mean, inv)
                jobs = [(i, rng.bit_generator.random_raw()) for i in batch]
                pending = {}
                for i, seed in sorted(jobs, key=lambda job: cost[train[job[0]]], reverse=True):
                    fixed = image_for(train[i]).fixed_size is not None
                    original = pool.submit(baseline_trial, i, packed)
                    pending[i] = (original, None if fixed else pool.submit(
                        sample, (i, seed), packed, .54 if tied[i] else .18, original))
                if record_weight and batch_number < len(batches):
                    prepare_records(batches[batch_number])
                results = []
                for i, _ in jobs:
                    original_size, original, original_seconds = pending[i][0].result()
                    if pending[i][1] is None or (not original and pending[i][1].cancel()):
                        cost[train[i]] = original_seconds
                        results.append((original_size, original, original_size, original, np.zeros_like(theta)))
                        continue
                    size, tags, grad, seconds = pending[i][1].result()
                    cost[train[i]] = (original_seconds + seconds) / 2
                    if not original:
                        size, tags = original_size, original
                    grad = (original_size - size) * grad if original_size != size else np.zeros_like(theta)
                    results.append((original_size, original, size, tags, grad))
                for i, (baseline, original, size, tags, _) in zip(batch, results):
                    accept(train[i], baseline, original)
                    accept(train[i], size, tags)
                    tied[i] = baseline == size
                grad = np.sum([result[4] for result in results], axis=0)
                sample_norms = [float(np.linalg.norm(result[4])) for result in results]
                largest = int(np.argmax(sample_norms))
                diagnostics.append({
                    "epoch": epoch,
                    "batch": batch_number,
                    "single_count": 0,
                    "window_count": len(batch),
                    "single_norm": 0.,
                    "window_norm": float(np.linalg.norm(grad)),
                    "cosine": "",
                    "largest_sample_share": sample_norms[largest] / sum(sample_norms)
                    if sum(sample_norms) else 0,
                    "largest_sample_path": train[batch[largest]],
                })
                # Preserve weak signals while bounding large batch updates.
                grad, batch_scale = limit_gradient(grad, batch_scale)
                update(grad)
            full_request = start_evaluation(np.arange(320), theta)
            diagnostic_path = out / "gradient-diagnostics.csv"
            header = not diagnostic_path.exists()
            with diagnostic_path.open("a", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=diagnostics[0])
                if header:
                    writer.writeheader()
                writer.writerows(diagnostics)
        full = finish_evaluation(full_request) if epoch else evaluate(np.arange(320), theta)
        latest_sizes = full.copy()
        delta = int(full.sum() - previous.sum())
        if not epoch or delta < 0:
            leader, previous = epoch, full
            best = theta.copy()
            if not epoch or anchor_bytes - int(full.sum()) >= 512:
                anchor_bytes = int(full.sum())
                restart_epoch = epoch
                rollback_stage = 0
                base_lr = lr
            checked_request = start_evaluation(np.arange(320, 368), theta)
            (out / f"epoch{leader}.f32le").write_bytes(pack(theta, mean, inv))
            checked = finish_evaluation(checked_request)
            np.save(out / f"sizes{leader}", np.r_[full, checked])
        if epoch:
            print(f"Epoch {epoch} {delta:+,} B")
        report(f"Train {leader}", np.arange(320), previous)
        report(f"Valid {leader}", np.arange(320, 368), checked)
        if updated:
            total = sum(records[path][0] for path in train)
            print(f"Records improved {len(updated)}, total {total:,}")
        pending = out / ".pending.npz"
        np.savez(
            pending,
            theta=theta,
            record_weight=record_weight,
            batch_scale=batch_scale,
            guide_scale=guide_scale,
            m=m,
            v=v,
            step=step,
            lr=lr,
            leader=leader,
            restart_epoch=restart_epoch,
            rollback_stage=rollback_stage,
            anchor_bytes=anchor_bytes,
            base_lr=base_lr,
            previous=previous,
            latest_sizes=latest_sizes,
            mean=mean,
            inv=inv,
            tied=tied,
            rng=json.dumps(rng.bit_generator.state),
            train_paths=np.array(train),
        )
        pending.replace(out / f"state{epoch}.npz")
        epoch += 1
    db.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path)
    parser.add_argument("--model", type=Path, default=MODEL)
    parser.add_argument("--workers", type=int, choices=range(1, 9), default=8)
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--lr", type=float, help="set the learning rate and reset Adam and stale epochs on every start")
    parser.add_argument("--record-weight", type=float, help="record gradient weight; 0 disables record lessons; new runs default to 0.15")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--validate", action="store_true")
    mode.add_argument("--export", type=int)
    args = parser.parse_args()
    if args.lr is not None and (not np.isfinite(args.lr) or args.lr <= 0):
        parser.error("--lr must be finite and positive")
    if args.record_weight is not None and (not np.isfinite(args.record_weight) or args.record_weight < 0):
        parser.error("--record-weight must be finite and nonnegative")
    if args.export is not None:
        export_epoch(args.out, args.export, args.model)
        sys.exit(0)
    with ThreadPoolExecutor(args.workers) as pool:
        train(args, pool)
