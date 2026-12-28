#!/usr/bin/env python3
"""Multiply weighted review snapshots with original and periodically reordered rows."""
import argparse
import csv
import json
import os
from pathlib import Path
import subprocess
import tempfile
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
REFERENCE = ROOT / "logs/015_review_validated_20261110T185140Z_q1LGUc"
DATA = ROOT / "data/tgb/raw/tgbl_review/tgbl-review_edgelist_v2.csv"
MULTIPLY_INTERVAL = 10_000
REORDER_INTERVAL = 200_000


def run(command, log, env):
    start = time.monotonic()
    with log.open("w") as output:
        subprocess.run(command, env=env, stdout=output, stderr=subprocess.STDOUT, check=True)
    return (time.monotonic() - start) * 1000


def build(out, env):
    records = map(json.loads, (REFERENCE / "commands.jsonl").read_text().splitlines())
    command = next(record["argv"] for record in records
                   if record["label"] == "build_ablation" and "argv" in record)
    # Use the previously verified clustering source and existing build settings.
    ablation = Path(__file__).with_name("review_ablation.cpp").read_text()
    (out / "review_ablation.cpp").write_text(ablation.replace(
        '"dynamic_point.cpp"', f'"{REFERENCE / "corrected_dynamic_point.cpp"}"'))
    source = out / "review_periodic.cpp"
    source.write_text(Path(__file__).with_name(source.name).read_text())
    binary = out / "review_periodic"
    command[command.index(str(REFERENCE / "ablation.cpp"))] = str(source)
    command[command.index("-o") + 1] = str(binary)
    run(command, out / "build.log", env)
    return binary


def write_matrix_market(path, shape, coordinates):
    with path.open("w") as stream:
        stream.write("%%MatrixMarket matrix coordinate pattern general\n")
        stream.write(f"{shape[0]} {shape[1]} {len(coordinates)}\n")
        np.savetxt(stream, coordinates + 1, fmt="%d")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--resume", type=Path)
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("--threads must be positive")
    out = (args.resume.resolve() if args.resume else
           Path(tempfile.mkdtemp(prefix="017_review_periodic_", dir=ROOT / "logs")))
    print(f"Logs: {out}", flush=True)
    env = dict(os.environ, OMP_NUM_THREADS=str(args.threads), OMP_DYNAMIC="FALSE",
               OMP_PROC_BIND="close", OMP_PLACES="cores")
    config = dict(data=str(DATA), weighting="latest_rating_in_csv_order", threads=args.threads,
                  multiply_interval=MULTIPLY_INTERVAL, reorder_interval=REORDER_INTERVAL,
                  tail="include_final_snapshot")
    config_path = out / "config.json"
    if args.resume:
        if json.loads(config_path.read_text()) != config:
            raise ValueError("Resume configuration differs")
    else:
        config_path.write_text(json.dumps(config, indent=2) + "\n")
    binary = build(out, env)
    data = np.loadtxt(DATA, delimiter=",", skiprows=1, dtype=np.int64, converters={3: float})
    if np.any(np.diff(data[:, 0]) < 0) or np.any((data[:, 3] < 1) | (data[:, 3] > 5)):
        raise ValueError("Expected time-ordered events with ratings from 1 to 5")
    users, user_ids = np.unique(data[:, 1], return_inverse=True)
    items, item_ids = np.unique(data[:, 2], return_inverse=True)
    shape = len(users), len(items)
    keys = (user_ids.astype(np.uint64) << 32) | item_ids.astype(np.uint64)
    keys, edge_ids = np.unique(keys, return_inverse=True)
    coordinates = np.column_stack((keys >> 32, keys & 0xffffffff)).astype(np.uint32)
    weights = np.zeros(len(keys), dtype=np.uint32)
    snapshot = out / "weighted.bin"
    pattern = out / "structure.mtx"
    pairs_dir = out / "pairs"
    pairs_dir.mkdir(exist_ok=True)
    fields = ["events", "timestamp", "nnz_A", "nnz_C", "last_reorder",
              "original_ms", "reordered_ms", "speedup", "apply_order_ms",
              "candidate_ms", "clustering_ms"]
    ends = [*range(MULTIPLY_INTERVAL, len(data), MULTIPLY_INTERVAL), len(data)]
    last_reorder = 0
    previous = 0
    with (out / "summary.csv").open("w") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for index, end in enumerate(ends, 1):
            # Within each batch retain the last event for each pair.
            changed, reverse_indices = np.unique(edge_ids[previous:end][::-1], return_index=True)
            weights[changed] = data[end - 1 - reverse_indices, 3]
            previous = end
            refresh = end % REORDER_INTERVAL == 0
            if refresh:
                last_reorder = end
            order = out / f"order_{last_reorder}.txt" if last_reorder else "-"
            checkpoint = out / f"{end}.json"
            if checkpoint.exists() and (not last_reorder or order.exists()):
                result = json.loads(checkpoint.read_text())
            else:
                selected = weights != 0
                entries = np.column_stack((coordinates[selected], weights[selected]))
                with snapshot.open("wb") as matrix:
                    np.array((*shape, len(entries)), dtype=np.uint32).tofile(matrix)
                    entries.tofile(matrix)
                candidates = "-"
                candidate_ms = 0.0
                if refresh or (last_reorder and not order.exists()):
                    if not refresh:
                        raise RuntimeError("Missing preceding permutation")
                    candidates = pairs_dir / pattern.name
                    candidates.unlink(missing_ok=True)
                    write_matrix_market(pattern, shape, entries[:, :2])
                    candidate_ms = run([REFERENCE / "candidates", "text", pattern, pattern, "7", "-s"],
                                       out / f"{end}_candidates.log",
                                       dict(env, OMP_NUM_THREADS="64", CLOSE_PAIR_DATA_PATH=str(pairs_dir)))
                log = out / f"{end}.log"
                run([binary, snapshot, order, candidates, str(index), str(args.threads)], log, env)
                lines = log.read_text().splitlines()
                if "VALIDATION,PASS" not in lines:
                    raise RuntimeError(f"Missing validation in {log}")
                metrics = {}
                for line in lines:
                    if line.startswith("METRIC,"):
                        _, key, value = line.split(",")
                        metrics[key] = float(value)
                original = metrics["original_ms"]
                reordered = metrics.get("reordered_ms")
                result = dict(events=end, timestamp=int(data[end-1, 0]), nnz_A=len(entries),
                              nnz_C=int(metrics["nnz_C"]), last_reorder=last_reorder,
                              original_ms=original, reordered_ms=reordered,
                              speedup=original/reordered if reordered else None,
                              apply_order_ms=metrics.get("apply_order_ms", 0.0),
                              candidate_ms=candidate_ms,
                              clustering_ms=metrics.get("fresh_clustering_ms", 0.0))
                pending = checkpoint.with_suffix(".tmp")
                pending.write_text(json.dumps(result) + "\n")
                pending.replace(checkpoint)
            writer.writerow(result)
            stream.flush()
            print(f"{index}/{len(ends)} {end} events, order {last_reorder}, "
                  f"original {result['original_ms']:.1f} ms, "
                  f"reordered {result['reordered_ms'] or 0:.1f} ms", flush=True)
    (out / "status.txt").write_text("complete\n")


if __name__ == "__main__":
    main()
