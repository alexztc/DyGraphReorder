"""Compare frozen and fresh row orders on cumulative SNAP event streams."""
import csv
import importlib
import os
from pathlib import Path
import tempfile
import time

import numpy as np
import pandas as pd
from scipy.sparse import bmat, csr_matrix
from scipy.sparse.csgraph import reverse_cuthill_mckee

suite = importlib.import_module("018_review_all_reorders")
ROOT = suite.ROOT
NATIVE = ROOT / "logs/019_screen_mthi4547/review_reorders"
ENV = dict(os.environ, OMP_NUM_THREADS="8", OMP_DYNAMIC="FALSE",
           OMP_PROC_BIND="close", OMP_PLACES="cores")
METHODS = ("gp", "rcm", "degree", "random")


def load(name):
    raw = ROOT / "data/snap/raw"
    if name == "mathoverflow":
        events = pd.read_csv(raw / "sx-mathoverflow.txt.gz", sep=r"\s+", header=None)
        _, ids = np.unique(events.to_numpy()[:, :2], return_inverse=True)
        users, targets = ids.reshape(-1, 2).T
        shape = (int(ids.max()) + 1,) * 2
        timestamps = events[2].to_numpy()
    else:
        events = pd.read_csv(raw / f"loc-{name}_totalCheckins.txt.gz", sep="\t",
                             header=None, usecols=[0, 1, 4], keep_default_na=False)
        users, rows = pd.factorize(events[0], sort=True)
        targets, cols = pd.factorize(events[4], sort=True)
        shape = len(rows), len(cols)
        timestamps = pd.to_datetime(events[1], utc=True).to_numpy(dtype="datetime64[s]").astype("int64")
    order = np.argsort(timestamps, kind="stable")
    return users[order], targets[order], timestamps[order], shape


def make_orders(matrix, folder):
    costs = {}
    for method in METHODS:
        start = time.perf_counter()
        if method == "random":
            order = np.random.default_rng(1).permutation(matrix.shape[0])
        elif method == "degree":
            order = np.argsort(-np.diff(matrix.indptr), kind="stable")
        else:
            users = np.flatnonzero(matrix.getnnz(axis=1))
            items = np.flatnonzero(matrix.getnnz(axis=0))
            idle = np.flatnonzero(matrix.getnnz(axis=1) == 0)
            active = matrix[users][:, items]
            graph = bmat([[None, active], [active.T, None]], format="csr")
            graph.sort_indices()
            if method == "rcm":
                perm = reverse_cuthill_mckee(graph, symmetric_mode=True)
            else:
                suite.write_csr(graph, folder / "graph.csr")
                suite.periodic.run([NATIVE, "gp", folder / "graph.csr", folder / "gp.bin"],
                                   folder / "gp.log", dict(ENV, OMP_NUM_THREADS="1"))
                perm = np.fromfile(folder / "gp.bin", dtype=np.int32)
            order = np.concatenate((users[perm[perm < len(users)]], idle))
        costs[method] = 1000 * (time.perf_counter() - start)
        if not np.array_equal(np.sort(order), np.arange(matrix.shape[0])):
            raise ValueError(f"Bad permutation {folder}/{method}")
        np.savetxt(folder / f"{method}.txt", order, fmt="%d")
    return costs


def measure(binary, folder, initial):
    orders = {}
    for method in METHODS:
        orders[method] = folder / f"{method}.txt"
        if initial != folder:
            orders["old_" + method] = initial / f"{method}.txt"
    args = [arg for pair in orders.items() for arg in pair]
    samples = []
    count = len(orders) + 1
    for rep in range(count + 1):
        log = folder / f"run_{rep}.log"
        suite.periodic.run([binary, "--compare", folder / "matrix.f64", "8", str(rep), *args],
                           log, ENV)
        lines = log.read_text().splitlines()
        if lines[-1] != "VALIDATION,PASS":
            raise RuntimeError(log)
        if rep:
            samples.append({k: float(v) for _, k, v in
                            (line.split(",") for line in lines if line.startswith("METRIC,"))})
    return pd.DataFrame(samples)


def main():
    out = Path(tempfile.mkdtemp(prefix="020_dynamic_", dir=ROOT / "logs"))
    print(out, flush=True)
    binary = suite.periodic.build(out, ENV)
    with (out / "summary.csv").open("w") as stream:
        writer = None
        for name in ("mathoverflow", "brightkite", "gowalla"):
            users, targets, timestamps, shape = load(name)
            initial = out / name / "50"
            for pct in (50, 75, 100):
                folder = out / name / str(pct)
                folder.mkdir(parents=True)
                cutoff = timestamps[len(users) * pct // 100 - 1]
                end = int(np.searchsorted(timestamps, cutoff, side="right"))
                matrix = csr_matrix((np.ones(end), (users[:end], targets[:end])), shape=shape)
                assert matrix.sum() == end
                coo = matrix.tocoo()
                data = np.empty(matrix.nnz, dtype=[("row", "=u4"), ("col", "=u4"), ("value", "=f8")])
                data["row"], data["col"], data["value"] = coo.row, coo.col, coo.data
                with (folder / "matrix.f64").open("wb") as f:
                    np.array((*shape, matrix.nnz), dtype=np.uint32).tofile(f)
                    data.tofile(f)
                costs = make_orders(matrix, folder)
                samples = measure(binary, folder, initial)
                med = samples.median()
                for method in METHODS:
                    fresh = med[method + "_ms"]
                    stale = med.get("old_" + method + "_ms", np.nan)
                    setup = costs[method] + med[method + "_apply_ms"]
                    row = dict(dataset=name, pct=pct, events=end, timestamp=cutoff,
                               users=shape[0], targets=shape[1], nnz=matrix.nnz,
                               nnz_C=int(med.nnz_C), method=method, reps=len(samples),
                               original_ms=med.original_ms, fresh_ms=fresh, stale_ms=stale,
                               speedup=med.original_ms / fresh, stale_over_fresh=stale / fresh,
                               setup_ms=setup, speedup_4=4 * med.original_ms / (setup + 4 * fresh),
                               wins=int((samples[method + "_ms"] < samples.original_ms).sum()))
                    if writer is None:
                        writer = csv.DictWriter(stream, fieldnames=list(row))
                        writer.writeheader()
                    writer.writerow(row)
                stream.flush()
                print(name, pct, end, matrix.nnz, "PASS", flush=True)
    (out / "status.txt").write_text("complete\n")


if __name__ == "__main__":
    main()
