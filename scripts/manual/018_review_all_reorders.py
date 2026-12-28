#!/usr/bin/env python3
"""Replay weighted reviews and benchmark all row reorderings on independent cadences."""
import argparse
import csv
import importlib
import json
import os
from pathlib import Path
import tempfile
import time

import numpy as np
from scipy.sparse import bmat, csr_matrix
from scipy.sparse.csgraph import reverse_cuthill_mckee

periodic = importlib.import_module("017_review_periodic")
ROOT = periodic.ROOT
REORDER = 352_636
MULTIPLY = 100_000
METHODS = ("sc", "random", "rcm", "amd", "nd", "gp", "hp", "gray", "rabbit", "degree", "slashburn")
GRAPH_METHODS = {"rcm", "amd", "nd", "gp", "rabbit", "slashburn"}


def write_csr(matrix, path):
    with path.open("wb") as stream:
        np.array((*matrix.shape, matrix.nnz), dtype=np.int32).tofile(stream)
        matrix.indptr.astype(np.int32, copy=False).tofile(stream)
        matrix.indices.astype(np.int32, copy=False).tofile(stream)


def generate_orders(matrix, entries, event_dir, weighted, native, benchmark, env):
    users, items = matrix.shape
    done = event_dir / "reorder.json"
    if done.exists():
        return
    active_users = np.flatnonzero(matrix.getnnz(axis=1))
    active_items = np.flatnonzero(matrix.getnnz(axis=0))
    idle_users = np.setdiff1d(np.arange(users), active_users)
    active = matrix[active_users][:, active_items]
    graph = bmat([[None, active], [active.T, None]], format="csr")
    graph.sort_indices()
    for name, csr in [("graph", graph), ("transpose", active.T.tocsr()), ("matrix", matrix)]:
        write_csr(csr, event_dir / f"{name}.csr")
    costs = {}
    for method in METHODS:
        path = event_dir / f"{method}.txt"
        if method == "sc":
            pattern = event_dir / "structure.mtx"
            periodic.write_matrix_market(pattern, matrix.shape, entries[:, :2])
            pattern_dir = event_dir / "pairs"
            pattern_dir.mkdir(exist_ok=True)
            candidates = pattern_dir / pattern.name
            candidates.unlink(missing_ok=True)
            candidate_ms = periodic.run(
                [periodic.REFERENCE / "candidates", "text", pattern, pattern, "7", "-s"],
                event_dir / "candidates.log",
                dict(env, OMP_NUM_THREADS="64", CLOSE_PAIR_DATA_PATH=str(pattern_dir)))
            cluster_ms = periodic.run([benchmark, "--make-order", weighted, candidates, path],
                                      event_dir / "sc.log", dict(env, OMP_NUM_THREADS="1"))
            costs[method] = candidate_ms + cluster_ms
            order = np.loadtxt(path, dtype=np.int32)
        elif method in {"random", "rcm", "degree"}:
            start = time.monotonic()
            if method == "random":
                order = np.random.default_rng(1).permutation(users)
            elif method == "degree":
                order = np.argsort(-matrix.getnnz(axis=1), kind="stable")
            else:
                order = reverse_cuthill_mckee(graph, symmetric_mode=True)
                order = np.concatenate((active_users[order[order < len(active_users)]], idle_users))
            costs[method] = (time.monotonic() - start) * 1000
        else:
            source = {"hp": "transpose", "gray": "matrix"}.get(method, "graph")
            raw = event_dir / "native_order.bin"
            costs[method] = periodic.run(
                [native, method, event_dir / f"{source}.csr", raw],
                event_dir / f"{method}.log", dict(env, OMP_NUM_THREADS="1" if method != "rabbit" else env["OMP_NUM_THREADS"]))
            order = np.fromfile(raw, dtype=np.int32)
            size = graph.shape[0] if method in GRAPH_METHODS else len(active_users) if method == "hp" else users
            if len(order) != size or np.any(np.sort(order) != np.arange(size)):
                raise ValueError(f"Invalid native permutation for {method} at {event_dir.name}")
            if method in GRAPH_METHODS:
                order = order[order < len(active_users)]
            if method in GRAPH_METHODS or method == "hp":
                order = np.concatenate((active_users[order], idle_users))
        if len(order) != users or np.any(np.sort(order) != np.arange(users)):
            raise ValueError(f"Invalid row permutation for {method} at {event_dir.name}")
        if method != "sc":
            np.savetxt(path, order, fmt="%d")
    for name in ("graph.csr", "transpose.csr", "matrix.csr", "native_order.bin"):
        (event_dir / name).unlink()
    save_json(done, costs)


def save_json(path, data):
    pending = path.with_suffix(".tmp")
    pending.write_text(json.dumps(data, indent=2) + "\n")
    pending.replace(path)


def build_native(out, header_dir, env):
    reorder = ROOT / "reordering-spgemm"
    patoh = reorder / "Matrix-Partitioning-Utility/PaToH"
    (out / "sparsebase").mkdir(exist_ok=True)
    (out / "sparsebase/config.h").write_text("#define _HEADER_ONLY\n")
    target = out / "review_reorders"
    source = Path(__file__).with_name("review_reorders.cpp")
    include = [out, header_dir, "/usr/include/suitesparse", reorder / "SparseBase/src",
               patoh, reorder / "rabbit_order"]
    periodic.run(["g++", "-std=c++17", "-O3", "-fopenmp", "-mcx16", "-DNDEBUG",
                  *(f"-I{path}" for path in include), source, patoh / "libpatoh_linux.a",
                  "-l:libmetis.so.5", "-lamd", "-lnuma", "-o", target],
                 out / "native_build.log", env)
    return target


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--metis-include", default="/usr/include")
    parser.add_argument("--resume", type=Path)
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("--threads must be positive")
    out = (args.resume.resolve() if args.resume else
           Path(tempfile.mkdtemp(prefix="018_review_all_reorders_", dir=ROOT / "logs")))
    print(f"Logs: {out}", flush=True)
    config = dict(threads=args.threads, reorder=REORDER, multiply=MULTIPLY,
                  weighting="latest_rating_in_csv_order", methods=list(METHODS))
    if args.resume and json.loads((out / "config.json").read_text()) != config:
        raise ValueError("Resume configuration differs")
    save_json(out / "config.json", config)
    env = dict(os.environ, OMP_NUM_THREADS=str(args.threads), OMP_DYNAMIC="FALSE",
               OMP_PROC_BIND="close", OMP_PLACES="cores")
    native = build_native(out, args.metis_include, env)
    benchmark = periodic.build(out, env)
    data = np.loadtxt(periodic.DATA, delimiter=",", skiprows=1, dtype=np.int64, converters={3: float})
    if np.any(np.diff(data[:, 0]) < 0) or np.any((data[:, 3] < 1) | (data[:, 3] > 5)):
        raise ValueError("Expected time-ordered events with ratings from 1 to 5")
    users, uid = np.unique(data[:, 1], return_inverse=True)
    items, iid = np.unique(data[:, 2], return_inverse=True)
    shape = len(users), len(items)
    keys, edge_ids = np.unique((uid.astype(np.uint64) << 32) | iid.astype(np.uint64), return_inverse=True)
    coordinates = np.column_stack((keys >> 32, keys & 0xffffffff)).astype(np.uint32)
    weights = np.zeros(len(keys), dtype=np.uint32)
    weighted = out / "weighted.bin"
    checkpoints = {*range(MULTIPLY, len(data), MULTIPLY), len(data)}
    boundaries = set(range(REORDER, len(data) + 1, REORDER))
    previous = last_reorder = index = 0
    fields = ["events", "timestamp", "nnz_A", "nnz_C", "last_reorder", "method",
              "multiply_ms", "apply_ms", "speedup"]
    with (out / "summary.csv").open("w") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for event in sorted(boundaries | checkpoints):
            changed, reverse_indices = np.unique(edge_ids[previous:event][::-1], return_index=True)
            weights[changed] = data[event - 1 - reverse_indices, 3]
            previous = event
            if event in boundaries:
                last_reorder = event
            event_dir = out / str(event)
            event_dir.mkdir(exist_ok=True)
            result = event_dir / "multiply.json"
            if not ((event in boundaries and (event_dir / "reorder.json").exists()) or result.exists()):
                selected = weights != 0
                entries = np.column_stack((coordinates[selected], weights[selected]))
                nnz = len(entries)
                with weighted.open("wb") as stream_bin:
                    np.array((*shape, nnz), dtype=np.uint32).tofile(stream_bin)
                    entries.tofile(stream_bin)
                if event in boundaries:
                    matrix = csr_matrix((np.ones(nnz, dtype=np.uint8), entries[:, :2].T), shape=shape)
                    generate_orders(matrix, entries, event_dir, weighted, native, benchmark, env)
                    print(f"Reordered at {event:,} events", flush=True)
                if event in checkpoints:
                    methods = METHODS if last_reorder else ()
                    order_dir = out / str(last_reorder)
                    orders = [arg for name in methods for arg in (name, order_dir / f"{name}.txt")]
                    log = event_dir / "multiply.log"
                    periodic.run([benchmark, "--compare", weighted, str(args.threads), str(index), *orders], log, env)
                    lines = log.read_text().splitlines()
                    if "VALIDATION,PASS" not in lines:
                        raise RuntimeError(f"Missing validation in {log}")
                    metrics = {key: float(value) for _, key, value in
                               (line.split(",") for line in lines if line.startswith("METRIC,"))}
                    common = dict(events=event, timestamp=int(data[event - 1, 0]), nnz_A=nnz,
                                  nnz_C=int(metrics["nnz_C"]), last_reorder=last_reorder)
                    save_json(result, [
                        dict(common, method=name, multiply_ms=metrics[f"{name}_ms"],
                             apply_ms=metrics.get(f"{name}_apply_ms", 0.0),
                             speedup=metrics["original_ms"] / metrics[f"{name}_ms"])
                        for name in ("original", *methods)
                    ])
            if event in checkpoints:
                index += 1
                writer.writerows(json.loads(result.read_text()))
                stream.flush()
                print(f"Measured {event:,} events using order from {last_reorder:,}", flush=True)
    (out / "status.txt").write_text("complete\n")


if __name__ == "__main__":
    main()
