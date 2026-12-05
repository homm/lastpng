"""Train the five-output MaxEffort correction policy on complete images."""

import argparse
import base64
import csv
import ctypes as ct
import functools
import json
import os
import sqlite3
import sys
import weakref
import zipfile
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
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
ARCHITECTURE = "base"
PROJECTION = 4
MODEL_COUNT = 2657


def architecture(name):
    global ARCHITECTURE, PROJECTION, MODEL_COUNT
    ARCHITECTURE = name
    PROJECTION = 6 if name == "projection6" else 4
    MODEL_COUNT = 2813 if name == "deep" else 2657


def parameters(theta):
    sizes = [20 * PROJECTION, (50 + 8 * PROJECTION) * 8, 480, 12]
    if ARCHITECTURE == "deep":
        sizes += [144, 12]
    sizes += [60, 5]
    parts = np.split(theta, np.cumsum(sizes)[:-1])
    parts[0] = parts[0].reshape(20, PROJECTION)
    parts[1] = parts[1].reshape(50 + 8 * PROJECTION, 8)
    parts[2] = parts[2].reshape(40, 12)
    if ARCHITECTURE == "deep":
        parts[4] = parts[4].reshape(12, 12)
    parts[-2] = parts[-2].reshape(12, 5)
    return parts


def backward(theta, x, ds=None, *, tags=None, prior=None):
    a, w, u, b, *tail = parameters(theta)
    o, t = tail[-2:]
    future = x[:, 50:].reshape(-1, 20)
    z = np.concatenate([x[:, :50], (future @ a).reshape(-1, 8 * PROJECTION)], 1)
    local = np.maximum(z @ w, 0)
    flat = local.reshape(-1, 40)
    h = np.maximum(flat @ u + b, 0)
    out = h
    if ARCHITECTURE == "deep":
        q, c = tail[:2]
        out = np.maximum(h @ q + c, 0)
    if tags is not None:
        logits = out @ o + t + prior
        prob = np.exp(logits - logits.max(1, keepdims=True))
        ds = -prob / prob.sum(1, keepdims=True)
        ds[np.arange(len(tags)), tags] += 1
    dh = ds @ o.T
    extra = []
    if ARCHITECTURE == "deep":
        dh *= out > 0
        extra = [h.T @ dh, dh.sum(0)]
        dh = dh @ q.T
    dh *= h > 0
    dl = (dh @ u.T).reshape(-1, 8) * (local > 0)
    da = future.T @ (dl @ w[50:].T).reshape(-1, PROJECTION)
    return np.concatenate(
        [v.ravel() for v in (da, z.T @ dl, flat.T @ dh, dh.sum(0), *extra, out.T @ ds, ds.sum(0))]
    )


def pack(theta, mean, inv):
    # Fold the shared linear projection into the existing inference matrix.
    a, w, u, b, *tail = parameters(theta)
    matrix = np.zeros((210, 8), dtype=np.float32)
    matrix[:50] = w[:50]
    for k in range(8):
        matrix[50 + 20 * k : 70 + 20 * k] = (
            a @ w[50 + PROJECTION * k : 50 + PROJECTION * (k + 1)]
        )

    return (
        np.concatenate([mean, inv, matrix.ravel(), u.ravel(), b, *[v.ravel() for v in tail]]).astype("<f4").tobytes()
    )


def export_epoch(run, epoch, output):
    run = run or HERE / "work/run"
    with np.load(run / f"state{epoch}.npz") as state:
        architecture(str(state["architecture"]) if "architecture" in state else "base")
        data = pack(state["theta"], state["mean"], state["inv"])
    if len(data) != MODEL_COUNT * 4 or not np.isfinite(np.frombuffer(data, dtype="<f4")).all():
        raise SystemExit("Invalid model weights")
    output.write_bytes(data)
    print(f"Exported {run.name} epoch {epoch} to {output} ({len(data):,} bytes)")


def block_files(train, epoch, previous, records, rng, schedule_seed):
    block, slot = divmod(epoch - 1, 4)
    groups = {}
    for i, path in enumerate(train):
        groups.setdefault(Path(path).parent.name, []).append(i)
    shuffle = np.random.default_rng([schedule_seed, block // 5, 0])
    ordered = np.concatenate([shuffle.permutation(group) for group in groups.values()])
    repeated = ordered[block % 5 :: 5]
    remaining = ordered[np.arange(320) % 5 != block % 5]
    shuffle = np.random.default_rng([schedule_seed, block, 1])
    # Shuffle within categories again so the same files do not always compete.
    by_category = {}
    for i in remaining:
        by_category.setdefault(Path(train[i]).parent.name, []).append(i)
    remaining = np.concatenate([shuffle.permutation(g) for g in by_category.values()])
    regular = rng.permutation(np.r_[remaining[slot::4], repeated[slot::4]])
    gaps = np.array(
        [
            max(0, int(previous[i]) - records[p][0]) if records[p][1] else 0
            for i, p in enumerate(train)
        ]
    )
    gaps[regular] = -1
    hardest = np.argsort(-gaps)[:8]
    gaps[hardest] = -1
    pool = np.flatnonzero(gaps > 0)
    if len(pool) >= 8:
        extra = rng.choice(pool, 8, replace=False, p=gaps[pool] / gaps[pool].sum())
    else:
        extra = np.argsort(-gaps)[:8]
    batches = []
    start = 0
    for hard in np.array_split(rng.permutation(np.r_[hardest, extra]), 6):
        end = start + 16 - len(hard)
        batches.append(rng.permutation(np.r_[regular[start:end], hard]))
        start = end
    return np.concatenate(batches)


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
        size,
        ct.c_uint8,
        ct.c_uint64,
        ct.c_float,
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
        height = ct.c_size_t()
        self.ptr = library().row_open(data, len(data), ct.byref(height))
        if not self.ptr:
            raise ValueError(f"Cannot decode {path}")
        self.height = height.value
        weakref.finalize(self, library().row_close, self.ptr)


image_for = functools.cache(Image)


def encode(path, model, mode="score", seed=0, tags=b"", temperature=0.18, window=(0, 0)):
    image = image_for(path)
    if len(model) != MODEL_COUNT * 4 or (
        mode == "replay" and (len(tags) != image.height or max(tags) > 4)
    ):
        raise ValueError(f"Invalid model or filter sequence for {path}")
    action = {
        "score": 0, "sample": 1, "replay": 2, "validate": 3, "rank": 4, "force": 5
    }[mode]
    chosen = ct.create_string_buffer(tags if mode == "replay" else b"", image.height)
    first, end = (0, image.height) if mode in ("replay", "rank") else window
    if mode in ("sample", "force") and not 0 <= first < end <= image.height:
        raise ValueError("Sampling requires a non-empty row window")
    if mode == "force":
        if end != first + 1 or len(tags) != 1 or tags[0] > 4:
            raise ValueError("Expected one forced filter")
        chosen[first] = tags
    trace = np.empty((end - first, 5 if mode == "rank" else 1055), dtype=np.float32)
    count = ct.c_size_t()
    size = library().row_encode_trial(
        image.ptr, model, len(model) // 4, action, int(seed), temperature, first, end,
        chosen, trace.ctypes.data, ct.byref(count),
    )
    if not size:
        raise ValueError(f"Cannot encode {path}")
    return size, chosen[: count.value], trace[: max(0, count.value - first)]


def alternative(draw, tags, scores, record):
    chosen = np.frombuffer(tags, dtype=np.uint8)
    if record:
        different = np.flatnonzero(chosen != np.frombuffer(record, dtype=np.uint8))
        if different.size:
            row = int(draw.choice(different))
            return row, record[row]
    other = scores.copy()
    rows = np.arange(len(tags))
    other[rows, chosen] = -np.inf
    margin = scores[rows, chosen] - other.max(axis=1)
    weights = (0.18 + margin) ** -2
    row = int(draw.choice(len(tags), p=weights / weights.sum()))
    return row, int(other[row].argmax())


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
    if latest is not None:
        with np.load(out / f"state{latest}.npz") as state:
            saved = str(state["architecture"]) if "architecture" in state else "base"
        if args.architecture is not None and args.architecture != saved:
            raise ValueError("Architecture does not match the checkpoint")
        architecture(saved)
    else:
        architecture(args.architecture or "base")
    if args.validate:
        model = args.model.read_bytes()
        if len(model) != MODEL_COUNT * 4:
            raise ValueError("Invalid model size")
        sizes = scheduled(
            pool, lambda p: measure(p, model, "validate")[0], paths[320:], cost.get
        )
        print(f"Validation: {len(sizes)} images, {sum(sizes):,} bytes")
        return
    out.mkdir(parents=True, exist_ok=True)
    work = HERE / "work"
    work.mkdir(exist_ok=True)
    db = connect(work / "filter-records.sqlite")
    records = load_records(db, rows)
    cache = {}
    rng = np.random.default_rng()
    lessons = np.random.default_rng()
    schedule_seed = rng.bit_generator.random_raw()
    tied = np.zeros(len(train), dtype=bool)
    if latest is None:
        count = 20 * PROJECTION + (50 + 8 * PROJECTION) * 8 + 480 + 12 + 60 + 5
        if ARCHITECTURE == "deep":
            count += 156
        print(f"New {ARCHITECTURE} model, {count} parameters, computing training normalization")
        mean, inv = normalization(pool, train, records, cost)
        theta = rng.normal(0, 0.08, count).astype(np.float32)
        parts = parameters(theta)
        parts[3].fill(0)
        parts[-1].fill(0)
        if ARCHITECTURE == "deep":
            parts[5].fill(0)
        m = np.zeros_like(theta)
        v = m.copy()
        step = first = leader = restart_epoch = 0
        lr = 0.006
        base_lr = lr
        previous = base[:320].copy()
    else:
        first = latest + 1
        with np.load(out / f"state{latest}.npz") as s:
            theta, m, v, previous, mean, inv = (
                s[k] if k == "previous" else s[k].astype(np.float32, copy=False)
                for k in ("theta", "m", "v", "previous", "mean", "inv")
            )
            step, leader, restart_epoch = (
                int(s[k]) for k in ("step", "leader", "restart_epoch")
            )
            lr = float(s["lr"])
            if "anchor_bytes" in s:
                anchor_bytes = int(s["anchor_bytes"])
                base_lr = float(s["base_lr"])
            else:
                anchor_bytes = int(previous.sum())
                with np.load(out / f"state{leader}.npz") as best:
                    base_lr = float(best["lr"])
                # Older runs never had a search phase. Give stalled runs one
                # at the next full block instead of skipping straight to stop.
                if latest - restart_epoch >= 24:
                    restart_epoch = (latest + 3) // 4 * 4 - 24
            if "tied" in s:
                tied = s["tied"]
            if "schedule_seed" in s:
                schedule_seed = int(s["schedule_seed"])
            rng.bit_generator.state = json.loads(s["rng"].item())
            lessons.bit_generator.state = json.loads(s["lesson_rng"].item())

        print(f"Loaded epoch {latest} from {out}")

    def accept(path, size, tags):
        if size < records[path][0]:
            if not improve(db, path, tags, size, f"{out.name} epoch {epoch}", not tags):
                return
            records[path] = (size, tags)
            cache.pop(path, None)
            if path in train:
                updated.add(path)

    def evaluate(ids, weights):
        model = pack(weights, mean, inv)
        files = [paths[i] for i in ids]
        sizes = []
        for path, (size, tags) in zip(
            files,
            scheduled(pool, lambda p: measure(p, model, "score"), files, cost.get),
        ):
            accept(path, size, tags)
            sizes.append(size)
        return np.array(sizes)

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

    def sample(job):
        i, seed = job
        path = train[i]
        start = perf_counter()
        draw = np.random.default_rng(seed)
        baseline, original, scores = encode(path, packed, "rank")
        if not original:
            return baseline, original, baseline, original, np.zeros_like(theta)
        if draw.random() < 0.25:
            height = len(original)
            length = int(draw.integers(1, height)) if height > 1 else 1
            first_row = int(draw.integers(height - length + 1))
            size, tags, trace = encode(
                path, packed, "sample", draw.bit_generator.random_raw(),
                temperature=0.54 if tied[i] else 0.18,
                window=(first_row, first_row + length),
            )
        else:
            best, record = records[path]
            if exploring and draw.random() < 0.5:
                record = b""
            row, alt = alternative(draw, original, scores, record if best < baseline else b"")
            old = original[row]
            size, tags, trace = encode(
                path, packed, "force", tags=bytes([alt]), window=(row, row + 1)
            )
            # Pairwise logistic ranking at the only forced decision. The sign
            # of the byte difference below sets the direction of the update.
            margin = scores[row, old] - scores[row, alt]
            p = np.exp(-margin)
            scale = (1 if size < baseline else p) / (1 + p)
            trace[0, 1050 + alt] = scale
            trace[0, 1050 + old] = -scale
        grad = np.zeros_like(theta)
        if baseline != size:
            grad = (baseline - size) * gradient(trace, theta, mean, inv)
        cost[path] = (perf_counter() - start) / 2
        return baseline, original, size, tags, grad

    def lesson(i):
        path = train[i]
        size, tags = records[path]
        if path not in cache:
            actual, chosen, trace = encode(path, packed, "replay", tags=tags)
            if actual != size or chosen != tags:
                raise ValueError(f"Cannot reproduce record for {path}")
            cache[path] = trace
        return int(counts[i]) * gradient(cache[path], theta, mean, inv, tags)

    epoch = first
    while args.epochs is None or epoch <= args.epochs:
        updated = set()
        stale = epoch - 1 - restart_epoch
        exploring = 24 <= stale < 36
        if stale >= 60:
            print(f"Stopped. Best training epoch {leader}")
            break
        rates = {12: 0.5, 24: 2, 36: 0.25, 48: 0.125}
        if stale in rates:
            with np.load(out / f"state{leader}.npz") as s:
                theta = s["theta"].astype(np.float32, copy=False)
            m.fill(0)
            v.fill(0)
            step = 0
            lr = min(0.006, base_lr * rates[stale])
            phase = "search" if exploring else "refine"
            print(f"Restored epoch {leader}, reset Adam, {phase}, lr={lr:g}")
        if epoch:
            ids = block_files(train, epoch, previous, records, rng, schedule_seed)
            informative = 0
            for batch in ids.reshape(6, 16):
                packed = pack(theta, mean, inv)
                jobs = [(i, rng.bit_generator.random_raw()) for i in batch]
                results = scheduled(pool, sample, jobs, lambda job: cost[train[job[0]]])
                for i, (baseline, original, size, tags, _) in zip(batch, results):
                    accept(train[i], baseline, original)
                    accept(train[i], size, tags)
                    tied[i] = baseline == size
                informative += np.count_nonzero(~tied[batch])
                grad = np.sum([result[-1] for result in results], axis=0)
                # Keep byte differences within the batch, but give each batch
                # comparable weight and let replay work even when all pairs tie.
                norm = np.linalg.norm(grad)
                if norm:
                    grad /= norm
                gaps = np.array(
                    [
                        max(0, previous[i] - records[p][0]) if records[p][1] else 0
                        for i, p in enumerate(train)
                    ]
                )
                if gaps.sum():
                    counts = np.bincount(lessons.choice(320, 16, p=gaps / gaps.sum()))
                    guide = np.sum(
                        scheduled(
                            pool,
                            lesson,
                            np.flatnonzero(counts),
                            lambda i: (train[i] not in cache, cost[train[i]]),
                        ),
                        axis=0,
                    )
                    norm = np.linalg.norm(guide)
                    if norm:
                        grad += guide * (0.25 / norm)
                if not np.isfinite(grad).all():
                    raise ValueError("Non-finite gradient")
                step += 1
                m = 0.9 * m + 0.1 * grad
                v = 0.999 * v + 0.001 * grad**2
                theta += (
                    lr * (m / (1 - 0.9**step)) / (np.sqrt(v / (1 - 0.999**step)) + 1e-8)
                )
            sizes = evaluate(ids, theta)
            report(f"{epoch} | Pairs {informative}/{len(ids)}", ids, sizes)
        if epoch % 4 == 0:
            if epoch:
                full = np.empty(320, dtype=np.int64)
                full[ids] = sizes
                other = np.setdiff1d(np.arange(320), ids)
                full[other] = evaluate(other, theta)
            else:
                full = evaluate(np.arange(320), theta)
            delta = int(full.sum() - previous.sum())
            if not epoch or delta < 0:
                leader, previous = epoch, full
                if not epoch or anchor_bytes - int(full.sum()) >= 512:
                    anchor_bytes = int(full.sum())
                    restart_epoch = epoch
                    base_lr = lr
                checked = evaluate(np.arange(320, 368), theta)
                np.save(out / f"sizes{leader}", np.r_[full, checked])
                (out / f"epoch{leader}.f32le").write_bytes(pack(theta, mean, inv))
            if epoch:
                print(f"Epoch {epoch} {delta:+,} B")
            report(f"Train {leader}", np.arange(320), previous)
            report(
                f"Valid {leader}",
                np.arange(320, 368),
                np.load(out / f"sizes{leader}.npy")[320:],
            )
        if updated:
            total = sum(records[path][0] for path in train)
            print(f"Records improved {len(updated)}, total {total:,}")
        pending = out / ".pending.npz"
        np.savez(
            pending,
            theta=theta,
            architecture=ARCHITECTURE,
            m=m,
            v=v,
            step=step,
            lr=lr,
            leader=leader,
            restart_epoch=restart_epoch,
            anchor_bytes=anchor_bytes,
            base_lr=base_lr,
            previous=previous,
            mean=mean,
            inv=inv,
            schedule_seed=schedule_seed,
            tied=tied,
            rng=json.dumps(rng.bit_generator.state),
            lesson_rng=json.dumps(lessons.bit_generator.state),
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
    parser.add_argument("--architecture", choices=("base", "deep", "projection6"))
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--validate", action="store_true")
    mode.add_argument("--export", type=int)
    args = parser.parse_args()
    if args.export is not None:
        export_epoch(args.out, args.export, args.model)
        sys.exit(0)
    with ThreadPoolExecutor(args.workers) as pool:
        train(args, pool)
