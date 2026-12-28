"""Screen static A A^T row orders with the 018 implementations."""
import argparse
import csv
import importlib
import json
import math
import os
from pathlib import Path
import statistics
import tempfile

import numpy as np
from scipy.io import mmread

suite = importlib.import_module("018_review_all_reorders")
periodic = suite.periodic
ROOT = suite.ROOT
DATASETS = ("sx-askubuntu", "sx-superuser", "linux", "scircuit",
            "mac_econ_fwd500", "cage12", "cop20k_A")
METHODS = ("original", *suite.METHODS)


def prepare(folder, path, native, benchmark, env):
    matrix = mmread(path, spmatrix=True).tocsr()
    matrix.sort_indices()
    coo = matrix.tocoo()
    weighted = folder / "matrix.f64"
    records = np.empty(matrix.nnz, dtype=[("row", "=u4"), ("col", "=u4"), ("value", "=f8")])
    records["row"], records["col"], records["value"] = coo.row, coo.col, coo.data
    with weighted.open("wb") as out:
        np.array((*matrix.shape, matrix.nnz), dtype=np.uint32).tofile(out)
        records.tofile(out)
    suite.generate_orders(matrix, np.column_stack((coo.row, coo.col)), folder,
                          weighted, native, benchmark, env)


def measure(folder, benchmark, env, threads):
    costs = json.loads((folder / "reorder.json").read_text())
    orders = [arg for method in suite.METHODS for arg in (method, folder / f"{method}.txt")]
    samples = []
    for rep in range(13):
        log = folder / f"run_{threads}_{rep}.log"
        if not log.exists() or not log.read_text().rstrip().endswith("VALIDATION,PASS"):
            periodic.run([benchmark, "--compare", folder / "matrix.f64", str(threads),
                          str(rep), *orders], log, env)
        lines = log.read_text().splitlines()
        if lines[-1] != "VALIDATION,PASS":
            raise RuntimeError(f"Invalid result in {log}")
        if rep:
            samples.append({k: float(v) for _, k, v in
                            (line.split(",") for line in lines if line.startswith("METRIC,"))})
    base = statistics.median(s["original_ms"] for s in samples)
    for method in METHODS:
        times = [s[method + "_ms"] for s in samples]
        median = statistics.median(times)
        apply = statistics.median(s.get(method + "_apply_ms", 0) for s in samples)
        setup = costs.get(method, 0) + apply
        yield dict(dataset=folder.name, threads=threads, method=method, base_ms=base,
                   median_ms=median, speedup=base / median, setup_ms=setup,
                   wins=sum(t < s["original_ms"] for t, s in zip(times, samples)),
                   break_even=math.ceil(setup / (base - median)) if median < base else None,
                   speedup_4=4 * base / (setup + 4 * median),
                   speedup_100=100 * base / (setup + 100 * median))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--metis-include", default="/usr/include")
    args = parser.parse_args()
    out = (args.resume or Path(tempfile.mkdtemp(prefix="019_screen_", dir=ROOT / "logs"))).resolve()
    print(out, flush=True)
    env = dict(os.environ, OMP_NUM_THREADS="8", OMP_DYNAMIC="FALSE",
               OMP_PROC_BIND="close", OMP_PLACES="cores")
    # Cover the final partial bitmap bucket in the local SparseBase build.
    gray = Path("sparsebase/reorder/gray_reorder.cc")
    source = (ROOT / "reordering-spgemm/SparseBase/src" / gray).read_text()
    (out / gray).parent.mkdir(parents=True, exist_ok=True)
    (out / gray).write_text(source.replace("int row_split = n_rows / bit_resolution;",
        "int row_split = (csr->get_dimensions()[1] + bit_resolution - 1) / bit_resolution;"))
    native = suite.build_native(out, args.metis_include, env)
    benchmark = periodic.build(out, env)
    with (ROOT / "data/dataset_manifest.csv").open() as manifest:
        paths = {row["dataset"]: ROOT / row["processed_path"] for row in csv.DictReader(manifest)}
    with (out / "summary.csv").open("w") as stream:
        writer = None
        for name in DATASETS:
            folder = out / name
            folder.mkdir(exist_ok=True)
            prepare(folder, paths[name], native, benchmark, env)
            print(name, "orders ready", flush=True)
            for threads in (8, 1):
                rows = list(measure(folder, benchmark, dict(env, OMP_NUM_THREADS=str(threads)), threads))
                if writer is None:
                    writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
                    writer.writeheader()
                writer.writerows(rows)
                stream.flush()
                print(name, threads, max(rows, key=lambda r: r["speedup"]), flush=True)


if __name__ == "__main__":
    main()
