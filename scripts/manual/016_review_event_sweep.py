#!/usr/bin/env python3
"""Measure SC row reordering on cumulative tgbl-review-v2 snapshots."""
import argparse
import csv
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import statistics
import subprocess
import tempfile
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
REFERENCE = ROOT / "logs/015_review_validated_20261110T185140Z_q1LGUc"
EVENTS_PER_SNAPSHOT = 10_000


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--step", type=int, default=EVENTS_PER_SNAPSHOT)
    parser.add_argument("--reuse", type=Path, help="Directory with validated results from the same benchmark")
    args = parser.parse_args()
    if args.step <= 0:
        parser.error("--step must be positive")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out = args.out or Path(tempfile.mkdtemp(prefix=f"016_review_{args.step}_{stamp}_", dir=ROOT / "logs"))
    out = out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    print(f"Logs: {out}", flush=True)

    env = dict(os.environ, OMP_NUM_THREADS="1", OMP_DYNAMIC="FALSE",
               OMP_PROC_BIND="spread", OMP_PLACES="cores")
    pairs = out / "pairs"
    pairs.mkdir(exist_ok=True)

    def run(command, label, **overrides):
        start = time.monotonic()
        log = out / f"{label}.log"
        with log.open("w") as stream:
            subprocess.run(command, env=dict(env, **overrides), check=True,
                           stdout=stream, stderr=subprocess.STDOUT)
        return log, time.monotonic() - start

    binary = out / "ablation"
    if not binary.exists():
        records = map(json.loads, (REFERENCE / "commands.jsonl").read_text().splitlines())
        build = next(r["argv"] for r in records if r["label"] == "build_ablation" and "argv" in r)
        source = (Path(__file__).with_name("review_ablation.cpp")).read_text()
        source = source.replace('"dynamic_point.cpp"', f'"{REFERENCE / "corrected_dynamic_point.cpp"}"')
        local_source = out / "ablation.cpp"
        local_source.write_text(source)
        build[build.index(str(REFERENCE / "ablation.cpp"))] = str(local_source)
        build[build.index("-o") + 1] = str(binary)
        run(build, "build")
        run([binary, "--selftest"], "selftest")

    data = np.loadtxt(ROOT / "data/tgb/raw/tgbl_review/tgbl-review_edgelist_v2.csv",
                      delimiter=",", skiprows=1, usecols=(0, 1, 2), dtype=np.int64)
    if np.any(np.diff(data[:, 0]) < 0):
        raise ValueError("Input must be ordered by timestamp")
    rows, source_ids = np.unique(data[:, 1], return_inverse=True)
    cols, target_ids = np.unique(data[:, 2], return_inverse=True)
    keys = (source_ids.astype(np.uint64) << 32) | target_ids.astype(np.uint64)
    ends = [*range(args.step, len(data), args.step), len(data)]
    reused = {}
    if args.reuse:
        for path in args.reuse.glob("s[0-9][0-9][0-9][0-9].json"):
            prior = json.loads(path.read_text())
            reused[prior["events"]] = (prior, path.resolve())
    print(f"{len(ends)} snapshots, {len(data)} events", flush=True)
    a, b = out / "current.mtx", out / "currentT.mtx"
    candidates = pairs / "current.mtx"
    fields = ["snapshot", "events", "timestamp", "nnz_A", "new_edges",
              "row_ms", "reordered_row_ms", "speedup", "candidate_seconds", "reorder_ms", "reused_from"]
    previous_nnz = 0
    summary = out / "summary.csv"
    with summary.open("w") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for index, end in enumerate(ends, 1):
            tag = f"s{index:04d}"
            checkpoint = out / f"{tag}.json"
            if checkpoint.exists():
                result = json.loads(checkpoint.read_text())
                if result["events"] != end:
                    raise ValueError(f"Snapshot cadence differs from {checkpoint}. Use another --out.")
            elif end in reused:
                prior, path = reused[end]
                result = dict(prior, snapshot=index, new_edges=prior["nnz_A"]-previous_nnz,
                              reused_from=str(path))
            else:
                edges = np.unique(keys[:end])
                r, c = edges >> 32, edges & ((1 << 32) - 1)
                for path, x, y, n, m in [(a, r, c, len(rows), len(cols)),
                                         (b, c, r, len(cols), len(rows))]:
                    order = np.lexsort((y, x))
                    with path.open("w") as matrix:
                        matrix.write(f"%%MatrixMarket matrix coordinate pattern general\n{n} {m} {len(edges)}\n")
                        np.savetxt(matrix, np.column_stack((x[order] + 1, y[order] + 1)), fmt="%d")
                candidates.unlink(missing_ok=True)
                _, candidate_seconds = run(
                    [REFERENCE / "candidates", "text", a, a, "7", "-s"],
                    f"{tag}_candidates", OMP_NUM_THREADS="64", CLOSE_PAIR_DATA_PATH=str(pairs))
                samples = {"row": [], "reordered_row": []}
                reorder_times = []
                for rep in range(3):
                    log, _ = run([binary, a, b, candidates, str(rep), "--row-only"], f"{tag}_r{rep}")
                    lines = log.read_text().splitlines()
                    if "VALIDATION,PASS,exact_row_reordered" not in lines:
                        raise ValueError(f"Missing validation in {log}")
                    metrics = {}
                    batch = {method: [] for method in samples}
                    for line in lines:
                        parts = line.split(",")
                        if parts[0] == "SAMPLE":
                            batch[parts[1]].append(float(parts[3]))
                        elif parts[0] == "METRIC":
                            metrics[parts[1]] = float(parts[2])
                    for method in batch:
                        if len(batch[method]) != 10:
                            raise ValueError(f"Unexpected sample count in {log}")
                        samples[method].extend(batch[method])
                    reorder_times.append(metrics["fresh_clustering_ms"] + metrics["permute_ms"])
                row_ms = statistics.mean(samples["row"])
                reordered_ms = statistics.mean(samples["reordered_row"])
                result = dict(snapshot=index, events=end, timestamp=int(data[end-1, 0]),
                              nnz_A=len(edges), new_edges=len(edges)-previous_nnz,
                              row_ms=row_ms, reordered_row_ms=reordered_ms,
                              speedup=row_ms/reordered_ms, candidate_seconds=candidate_seconds,
                              reorder_ms=statistics.mean(reorder_times))
            if not checkpoint.exists():
                pending = checkpoint.with_suffix(".tmp")
                pending.write_text(json.dumps(result) + "\n")
                pending.replace(checkpoint)
            writer.writerow(result)
            stream.flush()
            previous_nnz = result["nnz_A"]
            print(f"{tag} {end} events: {result['speedup']:.4f}x", flush=True)
    (out / "status.txt").write_text("complete\n")


if __name__ == "__main__":
    main()
