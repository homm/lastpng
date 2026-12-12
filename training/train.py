"""Train the five-output MaxEffort correction policy on measured strip costs."""

import argparse
import base64
import csv
import ctypes as ct
import fcntl
import functools
import hashlib
import json
import os
import re
import sqlite3
import sys
import weakref
import zlib
from concurrent.futures import FIRST_EXCEPTION, ThreadPoolExecutor, wait
from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile
from threading import Event, Lock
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
ROW_INPUTS = 50
LITERAL_INPUTS = 3
NEXT_END = ROW_INPUTS + 10
INPUT_COUNT = NEXT_END + 7 * 20 + LITERAL_INPUTS
TRACE_INPUTS = 5 * INPUT_COUNT
LOCAL_INPUTS = ROW_INPUTS + LITERAL_INPUTS
PARAM_COUNT = 80 + (LOCAL_INPUTS + 32) * 8 + 480 + 12 + 60 + 5
MODEL_COUNT = INPUT_COUNT * 10 + 480 + 12 + 60 + 5
STRIP_HEIGHT = 512
STRIP_OVERLAP = 64
SPLIT_ABOVE = 768
# Bump when the filter costs, trace layout or label storage changes.
LABEL_VERSION = 4
BATCH_SIZE = 64
DEFAULT_LR = .0016384
STALE_EPOCH_STEP = 24
ITERATIVE_STALE_EPOCH_STEP = 12
STALE_EPOCH_LIMIT = 128
RESTART_SAVINGS = 512


def parameters(theta):
    if theta.size != PARAM_COUNT:
        raise ValueError(f"Expected {PARAM_COUNT:,} model parameters")
    local_end = 80 + (LOCAL_INPUTS + 32) * 8
    parts = np.split(theta, [80, local_end, local_end + 480, local_end + 492, local_end + 552])
    parts[0] = parts[0].reshape(20, 4)
    parts[1] = parts[1].reshape(LOCAL_INPUTS + 32, 8)
    parts[2] = parts[2].reshape(40, 12)
    parts[-2] = parts[-2].reshape(12, 5)
    return parts


def forward(params, x):
    a, w, u, b, o, t = params
    next_row = x[:, ROW_INPUTS:NEXT_END]
    future = x[:, NEXT_END:-LITERAL_INPUTS].reshape(-1, 20)
    z = np.concatenate([x[:, :ROW_INPUTS], x[:, -LITERAL_INPUTS:],
                        next_row @ a[:10], (future @ a).reshape(-1, 28)], 1)
    local = np.maximum(z @ w, 0)
    flat = local.reshape(-1, 40)
    h = np.maximum(flat @ u + b, 0)
    return h @ o + t, future, z, local, flat, h


def protection_loss(logits, costs):
    rows = np.arange(len(costs))
    selected = logits.argmax(1)
    extra = costs - costs.min(1, keepdims=True)
    correct = extra[rows, selected] == 0
    required = np.minimum(1., np.log1p(extra / 8.) / np.log1p(100 / 8.))
    deficit = np.maximum(0., required - (logits.max(1, keepdims=True) - logits))
    importance = np.minimum(4., np.sqrt(extra / 100.))
    penalties = importance * deficit**2
    rival = penalties.argmax(1)
    active = rows[correct & (penalties[rows, rival] > 0)]
    pair = active, rival[active]
    scale = .125 / max(4, len(active))
    # Adam adds this update. Increase the winner's lead over the riskiest rival.
    update = np.zeros_like(logits)
    update[pair] = -2 * scale * importance[pair] * deficit[pair]
    update[active, selected[active]] = -update[pair]
    return scale * penalties[pair].sum(), update


def label_metrics(theta, x, prior, costs):
    scores = forward(parameters(theta), x.reshape(-1, INPUT_COUNT))[0] + prior
    extra = costs - costs.min(1, keepdims=True)
    regret = extra[np.arange(len(costs)), scores.argmax(1)]
    close = scores.max(1, keepdims=True) - scores < 1.
    risk = (regret == 0) & np.any(close & (extra >= 100), axis=1)
    return dict(regret_bytes=int(regret.sum()), expensive_errors=int((regret >= 100).sum()),
                at_risk=int(risk.sum()))


def backward(theta, x, *, prior, targets, costs=None):
    params = parameters(theta)
    _, w, u, _, o, _ = params
    logits, future, z, local, flat, h = forward(params, x)
    logits += prior
    error = logits - logits.mean(1, keepdims=True) - targets
    # Huber loss limits the influence of rare, very large measured byte gaps.
    ds = -np.clip(error, -1., 1.)
    ds = (ds - ds.mean(1, keepdims=True)) / error.size
    absolute = np.abs(error)
    penalty = np.where(absolute <= 1., .5 * error**2, absolute - .5)
    if costs is not None:
        # Treat the current decision as fixed when differentiating the batch.
        selected = logits.argmax(axis=1)
        regret = costs[np.arange(len(costs)), selected] - costs.min(axis=1)
        weights = 1 + np.minimum(15., (regret / 100.) ** 1.2)
        # Hold the confidence weight fixed for this update, like regret.
        top = np.sort(logits, axis=1)[:, -2:]
        margin = top[:, 1] - top[:, 0]
        correct = regret == 0
        weights[correct] = 1 - .75 * np.minimum(margin[correct], 1.)
        weights = (weights / weights.mean()).astype(error.dtype)[:, None]
        ds *= weights
        penalty *= weights
    loss = float(np.mean(penalty))
    if costs is not None:
        protection, update = protection_loss(logits, costs)
        loss += float(protection)
        ds += update
    dh = (ds @ o.T) * (h > 0)
    dl = (dh @ u.T).reshape(-1, 8) * (local > 0)
    projected = dl @ w[LOCAL_INPUTS:].T
    da = future.T @ projected[:, 4:].reshape(-1, 4)
    da[:10] += x[:, ROW_INPUTS:NEXT_END].T @ projected[:, :4]
    grad = np.concatenate(
        [v.ravel() for v in (da, z.T @ dl, flat.T @ dh, dh.sum(0), h.T @ ds, ds.sum(0))]
    )
    return grad, loss


def pack(theta, mean, inv):
    # Fold the shared linear projection into the existing inference matrix.
    a, w, u, b, o, t = parameters(theta)
    matrix = np.zeros((INPUT_COUNT, 8), dtype=np.float32)
    matrix[:ROW_INPUTS] = w[:ROW_INPUTS]
    matrix[-LITERAL_INPUTS:] = w[ROW_INPUTS:LOCAL_INPUTS]
    projection = w[LOCAL_INPUTS:].reshape(8, 4, 8)
    matrix[ROW_INPUTS:NEXT_END] = a[:10] @ projection[0]
    matrix[NEXT_END:-LITERAL_INPUTS] = (a @ projection[1:]).reshape(-1, 8)

    return (
        np.concatenate([mean, inv, matrix.ravel(), u.ravel(), b, o.ravel(), t]).astype("<f4").tobytes()
    )


def export_epoch(run, epoch, output):
    with np.load(run / f"state{epoch}.npz") as state:
        data = pack(state["theta"], state["mean"], state["inv"])
    if len(data) != MODEL_COUNT * 4 or not np.isfinite(np.frombuffer(data, dtype="<f4")).all():
        raise SystemExit("Invalid model weights")
    output.write_bytes(data)
    print(f"Exported {run.name} epoch {epoch} to {output} ({len(data):,} bytes)")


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
    lib.row_slice.argtypes = [ptr, size, size]
    lib.row_slice.restype = ptr
    lib.row_close.argtypes = [ptr]
    lib.row_close.restype = None
    lib.row_encode_trial.argtypes = [
        ptr,
        ct.c_char_p,
        ct.c_uint8,
        size,
        size,
        ptr,
        ptr,
        ct.POINTER(size),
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

    def strip(self, start, end):
        ptr = library().row_slice(self.ptr, start, end)
        if not ptr:
            raise ValueError(f"Invalid strip {start}:{end} for height {self.height}")
        image = Image.__new__(Image)
        image.ptr = ptr
        image.height = end - start
        image.fixed_size = None
        weakref.finalize(image, library().row_close, ptr)
        return image


_image_cache = functools.cache(Image)
_image_locks = {}


def image_for(path):
    lock = _image_locks.get(path)
    if lock is None:
        lock = _image_locks.setdefault(path, Lock())
    with lock:
        return _image_cache(path)


image_for.cache_clear = _image_cache.cache_clear


def encode(path, model, mode="score", tags=b"", window=(0, 0), *, image=None):
    image = image_for(path) if image is None else image
    if len(model) != MODEL_COUNT * 4 or (
        mode == "replay" and (len(tags) != image.height or max(tags) > 4)
    ):
        raise ValueError(f"Invalid model or filter sequence for {path}")
    action = {
        "score": 0, "replay": 2, "validate": 3, "rank": 4, "force": 5, "proposals": 6
    }[mode]
    first, end = (0, image.height) if mode in ("replay", "rank", "proposals") else window
    trace_width = {"rank": 5, "proposals": 6}.get(mode, TRACE_INPUTS)
    if mode == "force" and not 0 <= first < end <= image.height:
        raise ValueError("Forcing a filter requires a non-empty row window")
    if mode == "force":
        if len(tags) != 1 or tags[0] > 4:
            raise ValueError("Expected one forced filter for the row window")
    if image.fixed_size is not None and mode != "validate":
        return image.fixed_size, b"", np.empty((0, trace_width), dtype=np.float32)
    chosen = ct.create_string_buffer(tags if mode == "replay" else b"", image.height)
    if mode == "force":
        chosen[first:end] = tags * (end - first)
    trace = np.empty((end - first, trace_width), dtype=np.float32)
    count = ct.c_size_t()
    size = library().row_encode_trial(
        image.ptr, model, action, first, end, chosen, trace.ctypes.data, ct.byref(count),
    )
    if not size:
        raise ValueError(f"Cannot encode {path}")
    selected = chosen[: count.value]
    if not selected:
        image.fixed_size = size
    return size, selected, trace[: max(0, count.value - first)]


def scheduled(pool, work, jobs, cost):
    # Start long jobs first, but preserve the order of results.
    order = sorted(range(len(jobs)), key=lambda i: cost(jobs[i]), reverse=True)
    pending = {i: pool.submit(work, jobs[i]) for i in order}
    return [pending[i].result() for i in range(len(jobs))]


def normalization(pool, train, cost):
    # With zero corrections the filter scores reduce to the BandProbe prior.
    unused_weights = bytes(MODEL_COUNT * 4)

    def moments(path):
        _, _, trace = encode(path, unused_weights, window=(0, image_for(path).height))
        x = trace.reshape(-1, INPUT_COUNT).astype(np.float64)
        return len(x), x.sum(axis=0), np.einsum("ij,ij->j", x, x)

    stats = scheduled(pool, moments, train, cost.get)
    counts, sums, squares = zip(*stats)
    count = sum(counts)
    if not count:
        raise ValueError("No training rows require filter selection")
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
    return max((int(p.stem[5:]) for p in out.glob("state*.npz") if p.stem[5:].isdigit()), default=None)


def size_metrics(total, greedy, maximum, records):
    saved = greedy - total
    gap = greedy - maximum
    percent = f"{100 * saved / gap:.2f}" if gap else ""
    return dict(greedy=-saved, max_pct=percent, records=total-records)


def report_sizes(label, total, greedy, maximum, records):
    values = size_metrics(total, greedy, maximum, records)
    display = f"{values['max_pct']}%" if values["max_pct"] else "n/a"
    print(f"{label} | Greedy {values['greedy']:+,} B | Max {display} | Records {values['records']:+,} B")


def validate(args, pool):
    model = args.model.read_bytes()
    with (HERE / "split.csv").open() as f:
        cost = {r["path"]: int(r["greedy"]) for r in csv.DictReader(f) if r["split"] == "valid"}
    sizes = scheduled(pool, lambda p: encode(p, model, "validate")[0], list(cost), cost.get)
    print(f"Validation: {len(sizes)} images, {sum(sizes):,} bytes")


def format_lr(lr):
    return np.format_float_positional(lr, trim="-")


def save_arrays(destination, **arrays):
    # Independent runs can publish identical labels concurrently.
    with NamedTemporaryFile(dir=destination.parent, delete=False) as file:
        temporary = Path(file.name)
        try:
            np.savez(file, **arrays)
            file.close()
            temporary.replace(destination)
        finally:
            temporary.unlink(missing_ok=True)


def strips(height):
    if height <= SPLIT_ABOVE:
        return [(0, height)]
    stride = STRIP_HEIGHT - STRIP_OVERLAP
    return [(start, start + STRIP_HEIGHT) for start in range(0, height-STRIP_HEIGHT, stride)] + [
        (height-STRIP_HEIGHT, height)
    ]


def normalized_rows(features, model):
    mean, inv = np.frombuffer(model, dtype="<f4", count=2*INPUT_COUNT).reshape(2, -1)
    x = (features.reshape(-1, INPUT_COUNT) - mean) * inv
    return np.clip(x, -5, 5).reshape(-1, TRACE_INPUTS)


def priority_disagreements(selected, greedy, features, disputed, available, count):
    if not count:
        return []
    # Recover byte gaps from log1p inputs before multiplying them.
    gaps = np.expm1(features[np.arange(len(selected)), selected.astype(np.intp) * INPUT_COUNT])
    previous = {}
    pairs = []
    for row in np.flatnonzero(selected != greedy):
        tag = selected[row]
        start = previous.get(tag)
        previous[tag] = row
        if start is not None and available[row] and gaps[start] > 0 and gaps[row] > 0:
            pairs.append((gaps[start] * gaps[row] / (row - start), start, row))

    chosen = []
    used = set()
    for _, start, row in sorted(pairs, reverse=True):
        if start in used or row in used:
            continue
        used.update((start, row))
        chosen.append(row)
        if len(chosen) == count:
            return chosen
    for row in disputed[np.argsort(-gaps[disputed], kind="stable")]:
        if row not in chosen:
            chosen.append(row)
            if len(chosen) == count:
                break
    return chosen


def select_rows(tags, features, model, seed, saved, target, reference, *, refresh=False):
    # Reserve disagreements before sampling so rare disagreements are not lost.
    available = np.ones(len(tags), dtype=bool)
    available[saved] = False
    order = np.random.default_rng(seed).permutation(np.flatnonzero(available))
    count = target - len(saved)
    greedy = features[:, 3::INPUT_COUNT].argmax(axis=1)
    selected = np.frombuffer(tags, dtype=np.uint8)
    disputed = order[greedy[order] != selected[order]]
    if refresh:
        quota = min(4, count // 2)
        priority = priority_disagreements(selected, greedy, features, disputed, available, quota // 2)
        available[priority] = False
        disputed = np.asarray([*priority, *disputed[available[disputed]][:quota - len(priority)]], dtype=np.intp)
    else:
        disputed = disputed[:count // 4]
    available[disputed] = False
    far_count = count - len(disputed) if refresh else count // 4
    random = order[available[order]][:count - len(disputed) - far_count]
    chosen = [*random, *disputed]
    if not far_count:
        return chosen

    states = normalized_rows(features, model)
    available[random] = False
    candidates = order[available[order]]
    x = states[candidates]
    nearest = np.full(len(x), np.inf, dtype=np.float32)
    if reference is not None:
        known, squared = reference
        # Bound temporary memory per worker while searching all labelled Train rows.
        for i in range(0, len(known), 2048):
            dist = x @ known[i:i+2048].T
            dist *= -2
            dist += squared[i:i+2048]
            np.minimum(nearest, dist.min(axis=1), out=nearest)
        nearest += np.einsum("ij,ij->i", x, x)
    for row in chosen:
        delta = x - states[row]
        np.minimum(nearest, np.einsum("ij,ij->i", delta, delta), out=nearest)
    for _ in range(far_count):
        index = nearest.argmax()
        chosen.append(candidates[index])
        nearest[index] = -np.inf
        delta = x - x[index]
        np.minimum(nearest, np.einsum("ij,ij->i", delta, delta), out=nearest)
    return chosen


def refresh_slots(model, old, current, sizes, epochs, leader, count):
    # Price the new policy on the original inputs, where the saved costs apply.
    x = normalized_rows(old, model)
    w = np.frombuffer(model, dtype="<f4")[2 * INPUT_COUNT:]
    projection, hidden, bias, output, offset = np.split(
        w, np.array([0, 480, 492, 552]) + INPUT_COUNT * 8)
    local = np.maximum(x.reshape(-1, INPUT_COUNT) @ projection.reshape(-1, 8), 0)
    h = np.maximum(local.reshape(-1, 40) @ hidden.reshape(40, 12) + bias, 0)
    scores = h @ output.reshape(12, 5) + offset + np.maximum(-.55 * old[:, ::INPUT_COUNT], -12)
    greedy = old[:, 3::INPUT_COUNT].argmax(1)
    best = np.where(scores[np.arange(len(old)), greedy] == scores.max(1), greedy, scores.argmax(1))
    regret = sizes[np.arange(len(old)), best] - sizes.min(1)
    eligible = epochs != leader
    expensive = np.flatnonzero(eligible & (regret > 0))
    expensive = expensive[np.argsort(-regret[expensive], kind="stable")[:count // 2]]
    eligible[expensive] = False
    drift = np.linalg.norm(normalized_rows(current, model) - x, axis=1)
    others = np.flatnonzero(eligible)
    changed = others[np.argsort(-drift[others], kind="stable")[:count - len(expensive)]]
    return np.concatenate((expensive, changed))


@dataclass
class StripJob:
    path: str
    start: int
    end: int
    digest: str
    file: Path
    target: int
    done: int = 0
    labels: tuple | None = None
    proposal: tuple | None = None
    label_epochs: np.ndarray | None = None
    rounds: np.ndarray | None = None
    completed_round: int = 0
    work: int = 0

    def image(self):
        source = image_for(self.path)
        if source.sha.hex() != self.digest:
            raise ValueError(f"Source changed during labelling: {self.path}")
        if self.start == 0 and self.end == source.height:
            return source
        return source.strip(self.start, self.end)

    def load(self, stop):
        if stop.is_set():
            return
        if self.file.exists():
            with np.load(self.file) as saved:
                if str(saved["source"]) == self.digest:
                    self.labels = saved["rows"], saved["features"], saved["sizes"]
                    if "label_epochs" in saved:
                        self.label_epochs = saved["label_epochs"]
                        self.rounds = saved["rounds"]
                        self.completed_round = int(saved["completed_round"])
                    self.done = len(self.labels[0])
                    if not self.done:
                        self.target = 0

    def propose(self, model, reference, image, leader=None):
        size, tags, inputs = encode(self.path, model, "score", window=(0, image.height), image=image)
        if not tags:
            self.target = 0
            return size, tags, [], []
        seed = int(hashlib.sha256(self.path.encode()).hexdigest()[:16], 16) ^ self.start
        saved = self.labels[0] if self.labels is not None else []
        refresh = leader is not None and self.done > 0
        chosen = select_rows(tags, inputs, model, seed, saved, self.target,
                             reference if self.done else None, refresh=refresh)
        slots = []
        if refresh and self.work > len(chosen):
            slots = refresh_slots(model, self.labels[1], inputs[saved], self.labels[2],
                                  self.label_epochs, leader, self.work - len(chosen))
        return size, tags, chosen, slots

    def label(self, model, reference, stop, label_epoch, label_round=None):
        if stop.is_set():
            return
        rows = np.empty(self.target, dtype=np.int32)
        features = np.empty((self.target, TRACE_INPUTS), dtype=np.float32)
        sizes = np.empty((self.target, 5), dtype=np.int64)
        if self.labels is not None:
            rows[:self.done], features[:self.done], sizes[:self.done] = self.labels
        slots = []
        if self.target:
            image = self.image()
            size, tags, chosen, refresh = self.proposal or self.propose(model, reference, image, label_epoch)
            rows[self.done:] = chosen
            slots = [*refresh, *range(self.done, self.target)]
            for slot in slots:
                row = int(rows[slot])
                sizes[slot, tags[row]] = size
                for tag in range(5):
                    if tag == tags[row]:
                        continue
                    sizes[slot, tag], selected, trace = encode(
                        self.path, model, "force", tags=bytes([tag]), window=(row, row+1), image=image,
                    )
                    if selected[:row] != tags[:row] or selected[row] != tag:
                        raise ValueError(f"Incorrect forced filter for {self.path}, source row {self.start+row}")
                features[slot] = trace[0]
        metadata = {}
        if label_epoch is not None:
            epochs = np.full(self.target, label_epoch, dtype=np.int32)
            rounds = np.full(self.target, label_round, dtype=np.int32)
            if self.done:
                epochs[:self.done] = self.label_epochs
                rounds[:self.done] = self.rounds
                epochs[slots] = label_epoch
                rounds[slots] = label_round
            metadata.update(label_epochs=epochs, rounds=rounds, completed_round=label_round)
        save_arrays(self.file, path=self.path, source=self.digest, start=self.start, end=self.end,
                    rows=rows, features=features, sizes=sizes, **metadata)
        self.labels = rows, features, sizes
        if label_epoch is not None:
            self.rounds = rounds
            self.label_epochs = epochs
            self.completed_round = label_round
        self.done = self.target
        self.work = 0
        self.proposal = None


def teacher_weights(source):
    with np.load(source) as state:
        weights = {k: state[k] for k in ("theta", "mean", "inv")}
    if weights["mean"].size != INPUT_COUNT:
        raise ValueError("Use a teacher checkpoint trained with the current input features")
    return weights


def prepare_labels(out, teacher_path, rows, limit, *, iterative=False, seed=17, workers=1):
    out.mkdir(parents=True, exist_ok=True)
    dataset = out / f"strip-labels_h{STRIP_HEIGHT}_overlap{STRIP_OVERLAP}"
    manifest = dataset / "manifest.json"
    snapshot = out / "state0.npz"
    with (out / ".labels.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        for existing in out.glob("strip-labels_h*/manifest.json"):
            if existing != manifest:
                raise ValueError(f"The run already has different label settings: {existing}")
        saved = json.loads(manifest.read_text()) if manifest.exists() else {}
        origin = saved.get("teacher_checkpoint")
        if iterative and saved and not saved.get("iterative"):
            raise ValueError("Start iterative training in a new run directory")
        iterative = iterative or saved.get("iterative", False)
        if iterative and limit not in (None, 16):
            raise ValueError("Iterative training manages the row target in increments of 16")
        initial_limit = saved["rows_per_strip"] if saved else limit or (16 if iterative else 32)
        if saved:
            teacher = teacher_weights(snapshot)
            if teacher_path is not None and teacher_path.resolve() != snapshot.resolve():
                supplied = teacher_weights(teacher_path)
                if teacher_path.name != Path(origin).name or any(
                    not np.array_equal(teacher[k], supplied[k]) for k in teacher
                ):
                    raise ValueError("The run already has a different teacher checkpoint")
        elif teacher_path is None:
            origin = "BandProbe"
            print("Computing input normalization with BandProbe on Train", flush=True)
            cost = {r["path"]: int(r["greedy"]) for r in rows}
            with ThreadPoolExecutor(workers) as pool:
                mean, inv = normalization(pool, list(cost), cost)
            theta = np.random.default_rng(seed).normal(0, 0.08, PARAM_COUNT).astype(np.float32)
            _, _, _, bias, output, output_bias = parameters(theta)
            bias.fill(0)
            output.fill(0)
            output_bias.fill(0)
            teacher = dict(theta=theta, mean=mean, inv=inv)
        else:
            if not re.fullmatch(r"state[0-9]+\.npz", teacher_path.name):
                raise ValueError("Use a stateNN.npz teacher checkpoint")
            origin = f"{teacher_path.resolve().parent.name}/{teacher_path.name}"
            teacher = teacher_weights(teacher_path)
        model = pack(**teacher)
        encoder = Path(library()._name)
        metadata = dict(version=LABEL_VERSION, teacher_sha256=hashlib.sha256(model).hexdigest(),
                        encoder_sha256=hashlib.sha256(encoder.read_bytes()).hexdigest(),
                        train_paths=[r["path"] for r in rows],
                        strips=dict(height=STRIP_HEIGHT, overlap=STRIP_OVERLAP, tail="align_end", split_above=SPLIT_ABOVE))
        identity = hashlib.sha256(json.dumps(metadata, sort_keys=True).encode()).hexdigest()
        metadata.update(dataset_id=identity, teacher_checkpoint=origin)
        metadata["rows_per_strip"] = initial_limit
        if iterative:
            metadata["iterative"] = True
        settings = json.dumps(metadata, sort_keys=True).encode()
        # Epoch zero gains evaluation and optimizer fields after the first full pass.
        weights = b"".join(teacher[k].tobytes() for k in ("theta", "mean", "inv"))
        metadata["state0_sha256"] = hashlib.sha256(weights + settings).hexdigest()
        if saved:
            if saved != metadata:
                raise ValueError(f"The run already has different label settings: {manifest}")
        else:
            if snapshot.exists():
                existing = teacher_weights(snapshot)
                if any(not np.array_equal(teacher[k], existing[k]) for k in teacher):
                    raise ValueError("Epoch zero differs from the teacher checkpoint")
            else:
                save_arrays(snapshot, **teacher)
            dataset.mkdir(exist_ok=True)
            pending = dataset / ".manifest.pending"
            pending.write_text(json.dumps(metadata, indent=2) + "\n")
            pending.replace(manifest)
        return dataset, teacher, model, limit or initial_limit


def collect(model, dataset, rows, limit, pool, *, label_epoch=None, label_round=None, last_rounds=None):
    stop = Event()
    try:
        return collect_labels(model, dataset, rows, limit, pool, stop, label_epoch, label_round, last_rounds)
    finally:
        stop.set()


def collect_labels(model, dataset, rows, limit, pool, stop, label_epoch, label_round, last_rounds):
    order = {r["path"]: int(r["greedy"]) for r in rows}
    started = perf_counter()
    if label_epoch is None:
        print(f"Target: {limit} rows per strip on {len(rows)} Train PNGs in {dataset}, keeping all saved labels", flush=True)
    jobs = []
    for path in sorted(order, key=order.get, reverse=True):
        data = (HERE.parent / "corpus" / path).read_bytes()
        height = int.from_bytes(data[20:24], "big")
        digest = hashlib.sha256(data).hexdigest()
        key = hashlib.sha256(path.encode()).hexdigest()
        for start, end in strips(height):
            jobs.append(StripJob(path, start, end, digest, dataset / f"{key}-{start}-{end}.npz",
                                 min(limit, end-start)))

    for _ in pool.map(lambda job: job.load(stop), jobs):
        pass
    reference = None
    if label_round is not None:
        for job in jobs:
            if job.done:
                if job.completed_round > label_round or label_round == 1:
                    job.target = job.done
                    continue
                remaining = max(0, 16 - int(np.count_nonzero(job.rounds == label_round)))
                older = int(np.count_nonzero(job.label_epochs != label_epoch))
                available = job.end - job.start - job.done
                new_rows = min(available, remaining, max(8, remaining - older))
                job.target = job.done + new_rows
                job.work = min(remaining, new_rows + older)
        if any(job.done and job.target > job.done for job in jobs):
            # Keep distances independent of worker order and interrupted refreshes.
            snapshot = dataset / f"reference-{label_round}.npy"
            if not snapshot.exists():
                saved = np.concatenate([job.labels[1] for job in jobs if job.done])
                pending = snapshot.with_suffix(".pending.npy")
                np.save(pending, normalized_rows(saved, model))
                pending.replace(snapshot)
            known = np.load(snapshot, mmap_mode="r")
            reference = known, np.einsum("ij,ij->i", known, known)
    elif any(job.done and job.target - job.done >= 4 for job in jobs):
        # Freeze the reference prefixes across interruptions, including uneven expansions.
        snapshot = dataset / "selection.json"
        selection = json.loads(snapshot.read_text()) if snapshot.exists() else {}
        if selection.get("target") != limit:
            selection = dict(target=limit, counts={job.file.name: job.done for job in jobs})
            pending = dataset / ".selection.pending"
            pending.write_text(json.dumps(selection) + "\n")
            pending.replace(snapshot)
        saved = [job.labels[1][:selection["counts"][job.file.name]] for job in jobs if job.done]
        known = normalized_rows(np.concatenate(saved), model)
        reference = known, np.einsum("ij,ij->i", known, known)

    def plan(job):
        if not stop.is_set():
            # Identify fixed strips and keep only the selected indices from the trace.
            job.proposal = job.propose(model, reference, job.image())

    for _ in pool.map(plan, (job for job in jobs if job.labels is None)):
        pass
    if label_round is not None:
        for job in jobs:
            if not job.done:
                job.work = job.target
    target = sum(job.target for job in jobs)

    def report():
        if label_round is not None:
            incomplete = [job for job in jobs if job.labels is None or job.work]
            row_count = target - sum(job.work for job in incomplete)
        else:
            incomplete = [job for job in jobs if job.labels is None or job.done < job.target]
            row_count = sum(min(job.done, job.target) for job in jobs)
        completed = len(rows) - len({job.path for job in incomplete})
        print(f"Labels: {completed}/{len(rows)} PNGs, "
              f"{len(jobs)-len(incomplete):,}/{len(jobs):,} strips processed, "
              f"{row_count}/{target} rows labelled", flush=True)
        return incomplete

    pending = set()
    try:
        for job in report():
            pending.add(pool.submit(job.label, model, reference, stop, label_epoch, label_round))
        while pending:
            done, pending = wait(pending, timeout=5, return_when=FIRST_EXCEPTION)
            for future in done:
                future.result()
            if pending:
                report()
    finally:
        stop.set()
        for future in pending:
            future.cancel()
    if label_round is not None:
        (dataset / f"reference-{label_round}.npy").unlink(missing_ok=True)
    raw = np.concatenate([job.labels[1] for job in jobs])
    sizes = np.concatenate([job.labels[2] for job in jobs])
    if last_rounds:
        rounds = np.concatenate([job.rounds for job in jobs])
        selected = rounds > label_round - last_rounds
        raw, sizes = raw[selected], sizes[selected]
    print(f"Ready: {len(rows)} PNGs, {len(jobs):,} strips processed, "
          f"{target}/{target} rows labelled, {len(sizes):,} rows available in {perf_counter()-started:.1f}s", flush=True)
    return raw, sizes


def write_model(out, model):
    pending = out / ".model.pending"
    pending.write_bytes(model)
    pending.replace(out / "model.f32le")


def strip_targets(costs):
    useful = costs.max(1) != costs.min(1)
    if not useful.any():
        raise ValueError("No labelled row distinguishes between filters")
    costs = costs[useful]
    targets = (costs - costs.min(1, keepdims=True)).astype(np.float32)
    targets = -np.log1p(targets / 8.)
    targets -= targets.mean(1, keepdims=True)
    return useful, costs, targets


def fit(args, pool, rows, teacher, model, dataset, raw, costs):
    out = args.out
    labels = json.loads((dataset / "manifest.json").read_text())
    iterative = labels.get("iterative", False)
    origin = labels["teacher_checkpoint"]
    teacher_epoch = 0 if origin == "BandProbe" else int(Path(origin).stem.removeprefix("state"))
    mean, inv = teacher["mean"], teacher["inv"]
    paths = [r["path"] for r in rows]
    count = sum(r["split"] == "train" for r in rows)
    order = {r["path"]: int(r["greedy"]) for r in rows}

    def evaluate(weights):
        return scheduled(pool, lambda path: encode(path, weights), paths, order.get)

    latest = latest_epoch(out)
    if latest == 0:
        with np.load(out / "state0.npz") as state:
            if "initial_train" not in state:
                latest = None
    settings = dict(dataset=labels["dataset_id"], teacher_epoch=teacher_epoch, seed=args.seed,
                    rows_per_strip=labels["rows_per_strip"])
    manifest = out / "run.json"
    if manifest.exists():
        saved = json.loads(manifest.read_text())
        initial_lr = saved.pop("lr")
        objective = saved.pop("loss")
        if args.loss is not None and args.loss != objective:
            raise ValueError("Loss changed; use a new output directory")
        if saved != settings:
            raise ValueError("Training settings changed; use a new output directory")
    else:
        initial_lr = args.lr if args.lr is not None else (0.0008192 if iterative else DEFAULT_LR)
        objective = args.loss or ("weighted-huber" if iterative else "huber")
        settings.update(lr=initial_lr, loss=objective)
        manifest.write_text(json.dumps(settings, indent=2) + "\n")
    label_state = {}
    if iterative:
        if latest is None:
            label_state = dict(label_round=1, label_epoch=0, label_rows=0)
        else:
            with np.load(out / f"state{latest}.npz") as state:
                label_state = {key: int(state[key]) for key in ("label_round", "label_epoch", "label_rows")}

    def training_data(features, sizes):
        if iterative:
            label_epoch = label_state["label_epoch"]
            label_round = label_state["label_round"]
            print(f"Label round {label_round}, leader epoch {label_epoch}, {count} Train PNGs", flush=True)
            labeler = pack(**teacher_weights(out / f"state{label_epoch}.npz"))
            features, sizes = collect(labeler, dataset, rows[:count], labels["rows_per_strip"], pool,
                                      label_epoch=label_epoch, label_round=label_round,
                                      last_rounds=args.last_label_rounds)
            label_state["label_rows"] = len(sizes)
        useful, costs, targets = strip_targets(sizes)
        inputs = features[useful].reshape(-1, INPUT_COUNT)
        x = np.clip((inputs-mean)*inv, -5, 5).reshape(-1, 5, INPUT_COUNT)
        prior = np.maximum(-.55 * inputs[:, 0].reshape(-1, 5), -12)
        return x, prior, costs, targets

    if iterative and args.labels_only:
        if latest is not None:
            with np.load(out / f"state{latest}.npz") as state:
                stale = latest - int(state["restart_epoch"])
                cycle_start_epoch = int(state["cycle_start_epoch"])
                if stale < STALE_EPOCH_LIMIT and latest - cycle_start_epoch >= 2 * ITERATIVE_STALE_EPOCH_STEP:
                    label_state["label_round"] += 1
                    label_state["label_epoch"] = int(state["leader"])
        training_data(None, None)
        return

    if latest is None or not iterative:
        x, prior, costs, targets = training_data(raw, costs)
    else:
        x = None
    metrics = out / "metrics.csv"
    history = []
    if metrics.exists() and latest is not None:
        with metrics.open(newline="") as file:
            history = [row for row in csv.DictReader(file) if int(row["epoch"]) <= latest]

    def save_checkpoint(epoch, sizes):
        save_arrays(out / f"state{epoch}.npz", theta=theta, mean=mean, inv=inv, m=m, v=v, step=step,
                    leader=leader, best=best, initial_train=initial_train, initial_valid=initial_valid,
                    lr=lr, base_lr=base_lr, anchor_bytes=anchor_bytes, restart_epoch=restart_epoch,
                    cycle_start_epoch=cycle_start_epoch, lr_stage=lr_stage, train_paths=np.array(paths[:count]),
                    latest_sizes=sizes[:count], held_out=sizes[count:], **label_state)

    def update_records(epoch, measured):
        db = connect(HERE / "work/filter-records.sqlite")
        try:
            records = load_records(db, rows)
            updated = 0
            for i, (size, tags, _) in enumerate(measured):
                path = paths[i]
                if size < records[path][0]:
                    improved = improve(db, path, tags, size, f"strips/{out.name} epoch {epoch}", not tags)
                    if i < count:
                        updated += improved
            return dict(db.execute("SELECT path, size FROM records")), updated
        finally:
            db.close()

    def report_epoch(records, updated, current=None):
        summary = {}
        for label, group, total in (("Train", rows[:count], best), ("Valid", rows[count:], best_valid)):
            greedy = sum(int(r["greedy"]) for r in group)
            maximum = sum(int(r["max"]) for r in group)
            record = sum(records[r["path"]] for r in group)
            report_sizes(f"{label} {leader}", total, greedy, maximum, record)
            if current is not None:
                values = size_metrics(current[label], greedy, maximum, record)
                summary.update({f"{label.lower()}_{key}": value for key, value in values.items()})
        if updated:
            train_records = sum(records[path] for path in paths[:count])
            print(f"Records improved {updated}, total {train_records:,}")
        return summary

    if latest is None:
        theta = teacher["theta"].copy()
        m = np.zeros_like(theta)
        v = m.copy()
        step = latest = leader = 0
        baseline = evaluate(model)
        initial = np.array([result[0] for result in baseline])
        initial_train, initial_valid = int(initial[:count].sum()), int(initial[count:].sum())
        best, best_valid = initial_train, initial_valid
        lr = base_lr = initial_lr if args.lr is None else args.lr
        anchor_bytes, restart_epoch, lr_stage = best, 0, 0
        cycle_start_epoch = 0
        records, updated = update_records(0, baseline)
        save_checkpoint(0, initial)
        write_model(out, model)
    else:
        print(f"Loaded epoch {latest} from {out}")
        records, updated = update_records(latest, ())
        with np.load(out / f"state{latest}.npz") as state:
            theta, m, v = (state[k] for k in ("theta", "m", "v"))
            step, leader, best = (int(state[k]) for k in ("step", "leader", "best"))
            initial_train, initial_valid = (int(state[k]) for k in ("initial_train", "initial_valid"))
            lr, base_lr = float(state["lr"]), float(state["base_lr"])
            anchor_bytes = int(state["anchor_bytes"])
            restart_epoch = int(state["restart_epoch"])
            cycle_start_epoch = int(state["cycle_start_epoch"])
            lr_stage = int(state["lr_stage"])
            if args.lr is not None:
                lr = base_lr = args.lr
                cycle_start_epoch, lr_stage = latest, 0
                if not iterative:
                    anchor_bytes, restart_epoch = best, latest
                save_checkpoint(latest, np.r_[state["latest_sizes"], state["held_out"]])
                print(f"Set lr={format_lr(lr)}, reset stale epochs in this cycle with saved Adam state")
        with np.load(out / f"state{leader}.npz") as state:
            best_valid = int(state["held_out"].sum())
            write_model(out, pack(state["theta"], mean, inv))

    print(f"Supervised strip training, lr={format_lr(lr)}, loss={objective}")
    if objective == "weighted-huber":
        print("Correct filter weight: 1.0 at a tie, 0.25 at a score margin of 1 or more")
        print("Correct filter protection enabled, coefficient 0.125")
    report_epoch(records, updated)
    epoch = latest + 1
    while args.epochs is None or epoch <= args.epochs:
        stale_epochs = epoch - 1 - restart_epoch
        if stale_epochs >= STALE_EPOCH_LIMIT:
            print(f"Stopped. Best training epoch {leader}")
            break
        cycle_stale_epochs = epoch - 1 - cycle_start_epoch
        stage = cycle_stale_epochs // (ITERATIVE_STALE_EPOCH_STEP if iterative else STALE_EPOCH_STEP)
        if stage > lr_stage:
            if iterative:
                print(f"Stale epochs: {cycle_stale_epochs} in this cycle, {stale_epochs} since significant Train improvement")
                with np.load(out / f"state{leader}.npz") as state:
                    theta, m, v = (state[k] for k in ("theta", "m", "v"))
                    step = int(state["step"])
                print(f"Epoch {epoch}: restored weights and Adam from leader {leader}, step {step}")
            if iterative and stage >= 2:
                label_state["label_round"] += 1
                label_state["label_epoch"] = leader
                x = None
                lr = base_lr
                cycle_start_epoch, stage = epoch - 1, 0
                print(f"Restored lr={format_lr(lr)} for new labels")
            else:
                lr = lr * .5 if iterative else base_lr * .5**stage
                print(f"After {cycle_stale_epochs} stale epochs reduced lr to {format_lr(lr)}")
            lr_stage = stage
        if x is None:
            x, prior, costs, targets = training_data(None, None)
        start = perf_counter()
        rng = np.random.default_rng([args.seed, teacher_epoch + epoch])
        order_rows = rng.permutation(len(targets))
        loss = 0.
        for i in range(0, len(targets), BATCH_SIZE):
            batch = order_rows[i:i+BATCH_SIZE]
            g, value = backward(theta, x[batch].reshape(-1, INPUT_COUNT), prior=prior[batch],
                                targets=targets[batch],
                                costs=costs[batch] if objective == "weighted-huber" else None)
            if not np.isfinite(g).all():
                raise ValueError("Non-finite supervised gradient")
            loss += len(batch) * value
            step += 1
            m = .9*m+.1*g
            v = .999*v+.001*g**2
            theta += lr * (m/(1-.9**step)) / (np.sqrt(v/(1-.999**step))+1e-8)
        fit_seconds = perf_counter()-start
        diagnostics = label_metrics(theta, x, prior, costs)
        model = pack(theta, mean, inv)
        measured = evaluate(model)
        sizes = np.array([r[0] for r in measured])
        train_size, valid_size = int(sizes[:count].sum()), int(sizes[count:].sum())
        delta = train_size - best
        improved = delta < 0
        if improved:
            leader, best, best_valid = epoch, train_size, valid_size
            if anchor_bytes - best >= RESTART_SAVINGS:
                anchor_bytes, restart_epoch, lr_stage = best, epoch, 0
                cycle_start_epoch = epoch
                if not iterative:
                    base_lr = lr
        elapsed = perf_counter()-start
        records, updated = update_records(epoch, measured)
        print(f"Epoch {epoch} {delta:+,} B")
        summary = report_epoch(records, updated, {"Train": train_size, "Valid": valid_size})
        history.append(dict(epoch=epoch, loss=loss/len(targets), train_png=train_size, valid_png=valid_size,
                            leader=leader, **summary, fit_seconds=round(fit_seconds, 3),
                            elapsed_s=round(elapsed, 3), lr=format_lr(lr), **label_state, **diagnostics))
        pending = out / ".metrics.pending"
        with pending.open("w", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=history[-1])
            writer.writeheader()
            writer.writerows(history)
        pending.replace(metrics)
        save_checkpoint(epoch, sizes)
        if improved:
            write_model(out, model)
        epoch += 1


def main(args):
    with (HERE / "split.csv").open(newline="") as file:
        rows = list(csv.DictReader(file))
    training = [r for r in rows if r["split"] == "train"]
    validation = [r for r in rows if r["split"] == "valid"]
    if not training or not validation or len(training)+len(validation) != len({r["path"] for r in rows}):
        raise ValueError("The split must contain unique Train and Valid images")
    dataset, teacher, model, args.rows_per_strip = prepare_labels(
        args.out, args.teacher, training, args.rows_per_strip, iterative=args.iterative,
        seed=args.seed, workers=args.workers)
    iterative = json.loads((dataset / "manifest.json").read_text()).get("iterative", False)
    if not iterative and args.last_label_rounds is not None:
        raise ValueError("Label round selection requires iterative training")
    with (args.out / ".labels.lock").open("a") as lock, ThreadPoolExecutor(args.workers) as pool:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        x = y = None
        if not iterative:
            x, y = collect(model, dataset, training, args.rows_per_strip, pool)
            fcntl.flock(lock, fcntl.LOCK_UN)
        if iterative or not args.labels_only:
            with (args.out / ".train.lock").open("a") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                fit(args, pool, training+validation, teacher, model, dataset, x, y)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--teacher", type=Path, help="stateNN.npz to freeze on the first run (default: BandProbe)")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--model", type=Path, default=MODEL)
    parser.add_argument("--rows-per-strip", type=int, help="target rows per strip, keeping all saved labels (initial default 32)")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--epochs", type=int, help="target number of training epochs in this run")
    parser.add_argument("--iterative", action="store_true", help="start with 16 rows per strip and refresh labels after 24 stale epochs")
    parser.add_argument("--last-label-rounds", type=int, help="train on the latest N iterative label rounds (default: all)")
    parser.add_argument("--loss", choices=("huber", "weighted-huber"),
                        help="training objective, fixed on first use")
    parser.add_argument("--lr", type=float, help="set the learning rate and reset stale epochs in this cycle, keeping Adam")
    parser.add_argument("--seed", type=int, default=17)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--labels-only", action="store_true")
    mode.add_argument("--validate", action="store_true")
    mode.add_argument("--export", type=int)
    args = parser.parse_args()
    if not args.validate and args.out is None:
        parser.error("--out is required")
    if args.last_label_rounds is not None and args.last_label_rounds < 1:
        parser.error("--last-label-rounds must be positive")
    if args.workers < 1:
        parser.error("--workers must be positive")
    if (args.rows_per_strip is not None and args.rows_per_strip < 1) or (args.epochs is not None and args.epochs < 1) or args.seed < 0:
        parser.error("Rows and epochs must be positive, and the seed nonnegative")
    if args.lr is not None and (not np.isfinite(args.lr) or args.lr <= 0):
        parser.error("--lr must be finite and positive")
    if args.export is not None:
        export_epoch(args.out, args.export, args.model)
    elif args.validate:
        with ThreadPoolExecutor(args.workers) as pool:
            validate(args, pool)
    else:
        main(args)
