"""Extend 020 to local and additional temporal graphs."""
import argparse
import importlib
import json
from pathlib import Path
import tempfile
import traceback
import zipfile

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix

screen = importlib.import_module("020_dynamic_screen")
DATA = screen.ROOT / "data"
EXTRA = DATA / "021"
UPDATES = {"central-america", "australia-oceania", "south-america", "wikipedia"}
SIGNALS = {"linux", "soc-youtube-growth", "rec-amazon-ratings"}
DATASETS = ["CollegeMsg", "reddit", "sx-askubuntu", "linux", "sx-superuser",
            "tgbl-review", "central-america", "australia-oceania", "south-america",
            "rec-amazon-ratings", "soc-youtube-growth", "wiki-talk-temporal",
            "movielens", "tgbl-flight", "tgbl-coin", "tgbl-comment",
            "sx-stackoverflow", "wikipedia"]


def events(name):
    if name in SIGNALS:
        a = np.memmap(DATA / "graphtide/raw/signal_graphs" / (name + ".bin"),
                      dtype="<u4,<u4,<u4", offset=32, mode="r")
        return a["f0"], a["f1"], a["f2"], None
    if name == "reddit":
        frames = [pd.read_csv(EXTRA / f"{part}.tsv", sep="\t", usecols=[0, 1, 3],
                              keep_default_na=False) for part in ("title", "body")]
        df = pd.concat(frames, ignore_index=True)
        return (df.iloc[:, 0], df.iloc[:, 1],
                pd.to_datetime(df.iloc[:, 2], utc=True).to_numpy(dtype="datetime64[s]").astype("int64"), None)
    if name in {"movielens", "tgbl-flight"}:
        file, member = (("ml.zip", "ml-25m/ratings.csv") if name == "movielens" else
                        ("flight.zip", "tgbl-flight_edgelist_v2.csv"))
        with zipfile.ZipFile(EXTRA / file) as z, z.open(member) as f:
            df = pd.read_csv(f, usecols=range(4 if name == "movielens" else 3), keep_default_na=False)
        if name == "movielens":
            return df.userId, df.movieId, df.timestamp, df.rating
    elif name.startswith("tgbl-"):
        path = next((DATA / "tgb/raw" / name.replace("-", "_")).glob("*edgelist*.csv"))
        df = pd.read_csv(path, usecols=range(4 if name == "tgbl-review" else 3), keep_default_na=False)
        if name == "tgbl-review":
            return df.source, df.target, df.ts, df.weight
    else:
        path = (EXTRA if name == "CollegeMsg" else DATA / "snap/raw") / (name + ".txt.gz")
        df = pd.read_csv(path, sep=r"\s+", header=None, dtype=np.int64)
        return df[0], df[1], df[2], None
    return df.iloc[:, 1], df.iloc[:, 2], df.iloc[:, 0], None


def select_rows(n, limit):
    if n <= limit:
        return np.arange(n)
    return np.sort(np.random.default_rng(21).choice(n, limit, replace=False))


def updates(name, percentages=(50, 75, 100)):
    path = DATA / "graphtide/raw/update_graphs" / (name + ".bin")
    n, _, count = map(int, np.fromfile(path, dtype="<u8", count=3))
    a = np.memmap(path, dtype="<u4,<u4,<u4,u1", offset=32, mode="r")
    assert len(a) == count
    rows = select_rows(n, 200_000)
    mapping = np.full(n, -1, dtype=np.int32)
    mapping[rows] = np.arange(len(rows))
    pieces = []
    ends = []
    start = 0
    for pct in percentages:
        end = int(count * pct // 100)
        for pos in range(start, end, 4_000_000):
            batch = a[pos:min(end, pos + 4_000_000)]
            if batch["f3"].max() > 1:
                raise ValueError("Unexpected update operation")
            source = mapping[batch["f0"]]
            keep = source >= 0
            pieces.append((source[keep], batch["f1"][keep], batch["f3"][keep]))
        ends.append((end, sum(len(x[0]) for x in pieces)))
        start = end
    src, dst, op = (np.concatenate(v) for v in zip(*pieces))
    cols, col = np.unique(dst, return_inverse=True)
    keys = src.astype(np.int64) * len(cols) + col
    for end, selected in ends:
        unique, rev = np.unique(keys[:selected][::-1], return_index=True)
        live = unique[op[selected - 1 - rev] == 0]
        matrix = csr_matrix((np.ones(len(live)), divmod(live, len(cols))),
                            shape=(len(rows), len(cols)))
        yield matrix, end, selected, n, "native_stream", int(a[end-1]["f2"])


def snapshots(name, percentages=(50, 75, 100)):
    if name in UPDATES:
        yield from updates(name, percentages)
        return
    u, v, ts, weights = events(name)
    ts = np.asarray(ts, dtype=np.int64)
    times = np.sort(ts)
    ends = sorted({int(times.searchsorted(times[int(len(times)*pct//100)-1], side="right"))
                   for pct in percentages})
    uid, users = pd.factorize(u, sort=True)
    n = len(users)
    # Bound the work of the Gram product using the complete structural pattern.
    rows = select_rows(n, 200_000)
    while True:
        lookup = np.full(n, -1, dtype=np.int32)
        lookup[rows] = np.arange(len(rows))
        selected = np.flatnonzero(lookup[uid] >= 0)
        src = lookup[uid[selected]]
        dst, items = pd.factorize(np.asarray(v)[selected], sort=True)
        shape = len(rows), len(items)
        pattern = csr_matrix((np.ones(len(src)), (src, dst)), shape=shape)
        work = int(np.sum(np.bincount(pattern.indices) ** 2))
        if work <= 100_000_000 and pattern.nnz <= 4_000_000:
            break
        rows = select_rows(n, max(1, int(len(rows) * min(0.8, (80_000_000/work)**0.5,
                                                       3_800_000/pattern.nnz))))
    order = np.argsort(ts[selected], kind="stable")
    keys = src[order].astype(np.int64) * shape[1] + dst[order]
    selected_ts = ts[selected][order]
    if weights is not None:
        values = np.asarray(weights, dtype=float)[selected][order]
    for end in ends:
        cutoff = times[end-1]
        size = int(selected_ts.searchsorted(cutoff, side="right"))
        if weights is None:
            unique, counts = np.unique(keys[:size], return_counts=True)
            values_at_end = counts.astype(float)
        else:
            unique, rev = np.unique(keys[:size][::-1], return_index=True)
            values_at_end = values[size-1-rev]
        matrix = csr_matrix((values_at_end, divmod(unique, shape[1])), shape=shape)
        yield matrix, end, size, n, "count" if weights is None else "rating", int(cutoff)


def test(name, out, binary):
    results = []
    for pct, (matrix, end, size, n, mode, timestamp) in zip((50, 75, 100), snapshots(name)):
        folder = out / name / str(pct)
        folder.mkdir(parents=True, exist_ok=True)
        coo = matrix.tocoo()
        records = np.empty(matrix.nnz, dtype=[("r", "=u4"), ("c", "=u4"), ("w", "=f8")])
        records["r"], records["c"], records["w"] = coo.row, coo.col, coo.data
        with (folder / "matrix.f64").open("wb") as stream:
            np.array((*matrix.shape, matrix.nnz), dtype=np.uint32).tofile(stream)
            records.tofile(stream)
        costs = screen.make_orders(matrix, folder)
        samples = screen.measure(binary, folder, out / name / "50")
        med = samples.median()
        for method in screen.METHODS:
            fresh = med[method + "_ms"]
            stale = med.get("old_" + method + "_ms", np.nan)
            setup = costs[method] + med[method + "_apply_ms"]
            results.append(dict(dataset=name, pct=pct, events=end, timestamp=timestamp,
                                users=matrix.shape[0], targets=matrix.shape[1], nnz=matrix.nnz,
                                nnz_C=int(med.nnz_C), method=method, reps=len(samples),
                                original_ms=med.original_ms, fresh_ms=fresh, stale_ms=stale,
                                speedup=med.original_ms/fresh, stale_over_fresh=stale/fresh,
                                setup_ms=setup, speedup_4=4*med.original_ms/(setup+4*fresh),
                                wins=int((samples[method+"_ms"] < samples.original_ms).sum()),
                                source_population=n, selected_events=size, mode=mode))
        print(name, pct, matrix.shape, matrix.nnz, "PASS", flush=True)
    pd.DataFrame(results).to_csv(out / name / "results.csv", index=False)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--resume", type=Path)
    args = parser.parse_args()
    logs = screen.ROOT / "logs"
    out = args.resume or Path(tempfile.mkdtemp(prefix="021_dynamic_", dir=logs))
    print(out, flush=True)
    binary = screen.suite.periodic.build(out, screen.ENV)
    prior = pd.read_csv(logs / "020_dynamic_m7pahjxu/summary.csv")
    prior["source_population"] = prior.users
    prior["selected_events"] = prior.events
    prior["mode"] = "count"
    frames = [prior]
    failed = {}
    for name in DATASETS:
        path = out / name / "results.csv"
        try:
            if not path.exists():
                test(name, out, binary)
            frames.append(pd.read_csv(path))
            pd.concat(frames).to_csv(out / "summary.csv", index=False)
        except Exception:
            failed[name] = traceback.format_exc()
            print(name, failed[name], flush=True)
        (out / "failures.json").write_text(json.dumps(failed, indent=2))
    if failed:
        raise RuntimeError(list(failed))
    (out / "status.txt").write_text("complete\n")


if __name__ == "__main__":
    main()
