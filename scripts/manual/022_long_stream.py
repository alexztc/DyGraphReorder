"""Replay native AS snapshots or cumulative event prefixes with persistent row orders."""
import argparse
import csv
import importlib
import json
from pathlib import Path
import re
import shutil
import subprocess
import tarfile
import tempfile
import time

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, bmat

suite = importlib.import_module("021_dynamic_suite")
screen = suite.screen
ROOT = screen.ROOT


def as_graphs(name):
    graphs = {}
    with tarfile.open(suite.DATA / "022" / (name + ".tar.gz"), "r|gz") as archive:
        for member in archive:
            if not member.isfile():
                continue
            date = re.search(r"(\d{8})\.txt$", member.name).group(1)
            if date in graphs:
                raise ValueError("duplicate AS date")
            graphs[date] = np.loadtxt(archive.extractfile(member), dtype=np.int32, usecols=(0, 1))
    assert len(graphs) == {"as-733": 733, "as-caida": 122}[name]
    ids = np.unique(np.concatenate(list(graphs.values())))
    for date, edges in sorted(graphs.items()):
        row, col = np.searchsorted(ids, edges).T
        matrix = csr_matrix((np.ones(len(row)), (row, col)), shape=(len(ids), len(ids)))
        matrix.data.fill(1)
        if name == "as-733":
            matrix = matrix.maximum(matrix.T)
        yield date, matrix


def prefixes(name, steps, start_pct, event_delta=False, window_pct=0, raw_delta=False):
    weights = None
    if name in {"mathoverflow", "brightkite", "gowalla"}:
        row, col, ts, shape = screen.load(name)
    else:
        if name in {"bitcoinalpha", "bitcoinotc"}:
            df = pd.read_csv(suite.DATA / f"022/soc-sign-{name}.csv.gz", header=None)
            row, col, weights, ts = (df[i].to_numpy() for i in range(4))
        elif name == "email":
            df = pd.read_csv(suite.DATA / "022/email-Eu-core-temporal.txt.gz", sep=r"\s+", header=None)
            row, col, ts = df[0], df[1], df[2]
        else:
            row, col, ts, weights = suite.events(name)
            assert weights is None
        row, ids = pd.factorize(row, sort=True)
        n = len(ids)
        rows = suite.select_rows(n, 123882 if name == "wiki-talk-temporal" else n)
        index = np.full(n, -1, dtype=np.int32)
        index[rows] = np.arange(len(rows))
        ts = np.asarray(ts)
        selected = np.flatnonzero(index[row] >= 0)
        selected = selected[np.argsort(ts[selected], kind="stable")]
        if weights is not None:
            weights = weights[selected]
        row = index[row[selected]]
        col, items = pd.factorize(np.asarray(col)[selected], sort=True)
        shape = len(rows), len(items)
        ts = ts[selected]
    cutoffs = np.linspace(max(1, len(ts)*start_pct//100), len(ts), steps, dtype=int)
    previous = left = 0
    for end in np.unique(np.searchsorted(ts, ts[cutoffs-1], side="right")):
        begin = 0
        if window_pct:
            begin = np.searchsorted(ts, ts[max(0, end-len(ts)*window_pct//100)])
        values = np.ones(end-begin) if weights is None else weights[begin:end]
        matrix = csr_matrix((values, (row[begin:end], col[begin:end])), shape=shape)
        if event_delta:
            start = time.perf_counter()
            if not previous:
                changed = np.arange(shape[0])
            elif raw_delta:
                changed = (np.concatenate((row[left:begin], row[previous:end]))
                           if window_pct else row[previous:end])
            elif window_pct:
                changed = np.unique(np.concatenate((row[left:begin], row[previous:end])))
            else:
                changed = np.unique(row[previous:end])
            yield str(end), matrix, changed, 1000*(time.perf_counter()-start)
        else:
            yield str(end), matrix
        previous, left = end, begin


def make_gp(matrix, folder):
    start = time.perf_counter()
    users = np.flatnonzero(matrix.getnnz(axis=1))
    items = np.flatnonzero(matrix.getnnz(axis=0))
    idle = np.flatnonzero(matrix.getnnz(axis=1) == 0)
    active = matrix[users][:, items]
    graph = bmat([[None, active], [active.T, None]], format="csr")
    graph.sort_indices()
    screen.suite.write_csr(graph, folder / "graph.csr")
    screen.suite.periodic.run([screen.NATIVE, "gp", folder / "graph.csr", folder / "gp.bin"],
                              folder / "gp.log", dict(screen.ENV, OMP_NUM_THREADS="1"))
    p = np.fromfile(folder / "gp.bin", dtype=np.int32)
    order = np.concatenate((users[p[p < len(users)]], idle))
    cost = (time.perf_counter() - start)*1000
    np.savetxt(folder / "gp.txt", order, fmt="%d")
    return cost


def build(folder):
    periodic = screen.suite.periodic
    periodic.build(folder, screen.ENV)
    records = map(json.loads, (periodic.REFERENCE / "commands.jsonl").read_text().splitlines())
    cmd = next(r["argv"] for r in records if r["label"] == "build_ablation" and "argv" in r)
    src = folder / "stream_orders.cpp"
    shutil.copyfile(Path(__file__).with_name(src.name), src)
    cmd[cmd.index(str(periodic.REFERENCE / "ablation.cpp"))] = str(src)
    cmd[cmd.index("-o")+1] = str(folder / "stream_orders")
    periodic.run(cmd, folder / "build_stream.log", screen.ENV)
    return folder / "stream_orders"


def replay(binary, name, folder, args):
    folder.mkdir()
    if name.startswith("as-"):
        snapshots = as_graphs(name)
    elif name in suite.UPDATES or name in {"tgbl-review", "tgbl-flight", "movielens",
                                          "tgbl-comment", "tgbl-coin", "sx-stackoverflow",
                                          "soc-youtube-growth", "rec-amazon-ratings"}:
        percentages = np.linspace(args.start_pct, 100, args.steps)
        snapshots = ((str(end), matrix) for matrix, end, *_ in suite.snapshots(name, percentages))
    else:
        snapshots = prefixes(name, args.steps, args.start_pct, args.event_delta,
                             getattr(args, "window_pct", 0), getattr(args, "raw_delta", False))
    env = dict(screen.ENV, OMP_NUM_THREADS=str(args.threads))
    cmd = [binary, str(args.threads), str(args.repeats), str(args.seed)]
    fast = getattr(args, "fast", False)
    online = getattr(args, "online", False)
    if online:
        cmd.append("online")
    elif fast:
        cmd.append("fast")
    prev = None
    with (folder / "samples.csv").open("w") as output, (folder / "errors.log").open("w") as err, \
            subprocess.Popen(cmd, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                             stderr=err, text=True) as proc:
        writer = csv.writer(output)
        incremental = getattr(args, "incremental", False)
        drift = getattr(args, "drift", False)
        if drift:
            writer.writerow("step cutoff policy setup_ms kernel_ms changed detect_ms refresh moves".split())
        elif incremental:
            writer.writerow("step cutoff policy swaps setup_ms kernel_ms changed detect_ms".split())
        elif online:
            writer.writerow("step cutoff policy used total_ms nnz_C".split())
        else:
            writer.writerow("step cutoff rows cols nnz changed detect_ms rep method setup_ms apply_ms kernel_ms nnz_C".split())
        for step, snapshot in enumerate(snapshots, 1):
            if time.time() >= getattr(args, "until", float("inf")):
                raise TimeoutError("Experiment deadline reached")
            cutoff, matrix = snapshot[:2]
            matrix.sort_indices()
            if len(snapshot) == 4:
                changed, detect = snapshot[2:]
            else:
                start = time.perf_counter()
                pattern = matrix.astype(bool)
                changed = (np.arange(matrix.shape[0]) if prev is None else
                           np.flatnonzero((pattern != prev).getnnz(axis=1)))
                detect = 1000 * (time.perf_counter() - start)
                prev = pattern
            changed.astype(np.int64).tofile(folder / "changed.bin")
            coo = matrix.tocoo()
            records = np.empty(matrix.nnz, dtype=[("r", "=u4"), ("c", "=u4"), ("w", "=f8")])
            records["r"], records["c"], records["w"] = coo.row, coo.col, coo.data
            with (folder / "matrix.f64").open("wb") as stream:
                np.array((*matrix.shape, matrix.nnz), dtype=np.uint32).tofile(stream)
                records.tofile(stream)
            cost = 0 if fast or online else make_gp(matrix, folder)
            print(folder, file=proc.stdin, flush=True)
            batch = []
            for line in proc.stdout:
                if line.strip() == f"PASS,{step}":
                    break
                if drift and line.startswith("DRIFT,"):
                    _, policy, setup, kernel, count, scan, refresh, moves = line.strip().split(",")
                    batch.append([step, cutoff, policy, setup, kernel, count,
                                  float(scan)+(detect if step>1 else 0), refresh, moves])
                elif online and line.startswith("ONLINE,"):
                    _, policy, used, total, nnz = line.strip().split(",")
                    batch.append([step, cutoff, policy, used, total, nnz] +
                                 ([len(changed), detect] if incremental else []))
                elif line.startswith("SAMPLE,"):
                    _, rep, method, setup, apply, kernel, nnz = line.strip().split(",")
                    if method == "gp" or (step == 1 and method == "frozen_gp"):
                        setup = cost
                    batch.append([step, cutoff, *matrix.shape, matrix.nnz, len(changed),
                                  detect, rep, method, setup, apply, kernel, nnz])
            else:
                raise RuntimeError(f"{name} step {step} failed, see {err.name}")
            assert len(batch) == (8 if drift else 5 if incremental else 4 if online else (3 if fast else 8) * (args.repeats + 1))
            writer.writerows(batch)
            output.flush()
            if step == 1 or step % 10 == 0:
                print(name, step, cutoff, matrix.nnz, flush=True)
        proc.stdin.close()
        if proc.wait() != 0:
            raise RuntimeError(f"stream failed: {name}")
    (folder / "complete").write_text(str(step) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("names", nargs="+")
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--steps", type=int, default=51)
    parser.add_argument("--start-pct", type=int, default=50)
    parser.add_argument("--seed", type=int, default=21)
    parser.add_argument("--event-delta", action="store_true")
    args = parser.parse_args()
    folder = Path(tempfile.mkdtemp(prefix="022_stream_", dir=ROOT / "logs"))
    print(folder, flush=True)
    (folder / "config.json").write_text(json.dumps(vars(args), indent=2))
    binary = build(folder)
    for name in args.names:
        replay(binary, name, folder / name, args)
    (folder / "status.txt").write_text("complete\n")


if __name__ == "__main__":
    main()
