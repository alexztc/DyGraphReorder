#!/usr/bin/env python3
"""Stage-0 cross-dataset static RowSpGEMM baseline.

Runs the existing SC'25 RowSpGEMM binary on already prepared static matrices:
    C = A * A

This script intentionally does not modify matrix semantics and does not run
hierarchical clustering or any dynamic-graph logic.
"""
import argparse
import csv
import glob
import json
import math
import os
import re
import resource
import statistics
import subprocess
import sys
import time
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
ROW_BIN = ROOT / "clusterwise-spgemm" / "bin" / "RowSpGEMM_hw"
TBB_LIB = ROOT / "clusterwise-spgemm" / "third_party" / "oneapi-tbb-2021.11.0" / "lib" / "intel64" / "gcc4.8"
RESULTS = ROOT / "results" / "cross_dataset_baseline"
RAW = RESULTS / "raw"
LOGS = RESULTS / "logs"
BASELINE_CSV = RESULTS / "baseline.csv"
ENV_TXT = RESULTS / "environment.txt"
README = RESULTS / "README.md"

DEFAULT_DATASETS = [
    "linux",
    "sx-askubuntu",
    "sx-superuser",
    "wiki-talk-temporal",
    "tgbl-coin-v2",
    "central-america",
    "tgbl-review-v2",
    "australia-oceania",
]
HELD_OUT_LARGEST = ["tgbl-comment", "sx-stackoverflow"]

MS_RE = re.compile(r"RowSpGEMM with\s+(\d+) threads computes C = A \* B in ([0-9.]+) \[milli seconds\]")
OUT_NNZ_RE = re.compile(r"RowSpGEMM returned with ([0-9]+) nonzeros")


def sh(cmd, cwd=ROOT, env=None, timeout=30):
    try:
        return subprocess.run(
            cmd,
            cwd=str(cwd),
            env=env,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            timeout=timeout,
            check=False,
        ).stdout
    except Exception as exc:
        return f"{type(exc).__name__}: {exc}\n"


def write_environment(env):
    parts = []
    parts.append(f"timestamp_unix={int(time.time())}\n")
    parts.append(f"root={ROOT}\n")
    parts.append(f"row_binary={ROW_BIN}\n")
    parts.append(f"OMP_NUM_THREADS={env.get('OMP_NUM_THREADS', '')}\n")
    parts.append(f"OMP_PROC_BIND={env.get('OMP_PROC_BIND', '')}\n")
    parts.append(f"OMP_PLACES={env.get('OMP_PLACES', '')}\n")
    parts.append("\n## hostname\n")
    parts.append(sh(["hostname"]))
    parts.append("\n## lscpu\n")
    parts.append(sh(["lscpu"], timeout=10))
    parts.append("\n## numactl --hardware\n")
    parts.append(sh(["numactl", "--hardware"], timeout=10))
    parts.append("\n## total RAM\n")
    parts.append(sh(["free", "-h"], timeout=10))
    parts.append("\n## compiler\n")
    parts.append(sh(["g++", "--version"], timeout=10))
    parts.append("\n## RowSpGEMM linked libraries\n")
    parts.append(sh(["ldd", str(ROW_BIN)], env=env, timeout=10))
    for repo in ["clusterwise-spgemm", "reordering-spgemm"]:
        path = ROOT / repo
        parts.append(f"\n## git {repo}\n")
        parts.append("branch: " + sh(["git", "rev-parse", "--abbrev-ref", "HEAD"], cwd=path, timeout=10).strip() + "\n")
        parts.append("commit: " + sh(["git", "rev-parse", "HEAD"], cwd=path, timeout=10).strip() + "\n")
        parts.append("status:\n" + sh(["git", "status", "--short"], cwd=path, timeout=10))
    ENV_TXT.write_text("".join(parts))


def read_mtx_header(path):
    header = None
    rows = cols = nnz = None
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            if header is None:
                header = line
                continue
            if line.startswith("%"):
                continue
            fields = line.split()
            if len(fields) < 3:
                raise ValueError(f"bad MatrixMarket size line: {line}")
            rows, cols, nnz = map(int, fields[:3])
            break
    if header is None or rows is None:
        raise ValueError("missing MatrixMarket header or size line")
    return header, rows, cols, nnz


def discover():
    datasets = []
    for stats_path in glob.glob(str(ROOT / "data" / "*" / "static" / "*" / "stats.json")):
        stats = json.loads(Path(stats_path).read_text())
        mtx = ROOT / stats["mtx"]
        if not mtx.exists():
            continue
        header, rows, cols, nnz = read_mtx_header(mtx)
        datasets.append({
            "source": stats["source"],
            "dataset": stats["dataset"],
            "mtx": mtx,
            "stats_path": Path(stats_path),
            "num_rows": rows,
            "num_cols": cols,
            "nnz_A": nnz,
            "header": header,
            "directed": stats.get("directed"),
            "self_loops": stats.get("num_self_loops"),
            "duplicates_remaining": "no" if stats.get("native_updates") is not None else "unknown",
            "input_size_bytes": mtx.stat().st_size,
        })
    datasets.sort(key=lambda d: d["nnz_A"])
    return datasets


def limit_address_space(gb):
    if gb <= 0:
        return
    cap = gb * 1024 ** 3
    resource.setrlimit(resource.RLIMIT_AS, (cap, cap))


def run_once(dataset, run_id, env, timeout_s, mem_cap_gb):
    raw_path = RAW / f"{dataset['dataset']}__row__t{env['OMP_NUM_THREADS']}__run{run_id:02d}.out"
    cmd = [str(ROW_BIN), "text", str(dataset["mtx"]), str(dataset["mtx"])]
    status = "SUCCESS"
    try:
        with open(raw_path, "w") as out:
            proc = subprocess.run(
                cmd,
                cwd=str(ROOT),
                env=env,
                stdout=out,
                stderr=subprocess.STDOUT,
                timeout=timeout_s,
                preexec_fn=(lambda: limit_address_space(mem_cap_gb)) if mem_cap_gb > 0 else None,
                check=False,
            )
        text = raw_path.read_text(errors="replace")
    except subprocess.TimeoutExpired:
        return None, "TIMEOUT", raw_path, "process timeout"

    if proc.returncode != 0:
        note = f"returncode={proc.returncode}"
        if proc.returncode in (-9, 137):
            return None, "OOM", raw_path, note
        return None, "LOAD_FAILED", raw_path, note

    matches = MS_RE.findall(text)
    if not matches:
        return None, "LOAD_FAILED", raw_path, "no RowSpGEMM timing line found"
    threads, ms = matches[-1]
    out_match = OUT_NNZ_RE.findall(text)
    out_nnz = out_match[-1] if out_match else "NA"
    return float(ms), status, raw_path, f"threads_reported={threads}; nnz_C={out_nnz}"


def summarize(samples):
    mean = statistics.mean(samples)
    median = statistics.median(samples)
    std = statistics.stdev(samples) if len(samples) > 1 else 0.0
    min_v = min(samples)
    max_v = max(samples)
    cv = std / mean if mean else math.nan
    return mean, median, std, min_v, max_v, cv


def fmt(value):
    if value == "" or value is None:
        return ""
    if isinstance(value, float):
        return f"{value:.6f}"
    return value


def write_readme(args, rows):
    lines = [
        "# Cross-Dataset Static RowSpGEMM Baseline\n",
        "\n",
        "Stage-0 static baseline for `C = A * A` using the existing SC'25 `RowSpGEMM_hw` binary.\n",
        "No hierarchical clustering, dynamic snapshots, or incremental algorithms are run here.\n",
        "\n",
        "Timing scope: kernel-only RowSpGEMM time printed by `RowSpGEMM_hw`. Each process performs the binary's internal warmup and reports the average over `ITERS=10` timed kernel calls.\n",
        "\n",
        f"Measured runs per dataset: {args.runs}; external warmup processes: {0 if args.no_warmup else 1}.\n",
        f"Timeout per process: {args.timeout_s} seconds; address-space cap: {args.mem_cap_gb} GiB.\n",
        f"Default dataset list excludes the two largest static inputs for now: {', '.join(HELD_OUT_LARGEST)}. They can still be run explicitly with `--datasets`.\n",
        "\n",
        "Outputs:\n",
        "- `baseline.csv`: aggregate table.\n",
        "- `environment.txt`: machine, compiler, OpenMP, and git metadata.\n",
        "- `raw/`: stdout/stderr for every RowSpGEMM invocation.\n",
        "- `logs/`: per-dataset run notes.\n",
        "\n",
        "Dataset transformations were performed before this run by `scripts/datasets/convert_static.py`: temporal events were collapsed into directed structural matrices for SNAP/TGB/GraphTide signal graphs; GraphTide update graphs were replayed into their final active directed-edge snapshot. Raw event/update streams are preserved under `data/*/raw/`.\n",
        "\n",
        "Status values follow the task definition: `SUCCESS`, `OOM`, `TIMEOUT`, `LOAD_FAILED`, `INVALID_MATRIX`, `NOT_RUN`.\n",
    ]
    README.write_text("".join(lines))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", nargs="*", default=DEFAULT_DATASETS)
    parser.add_argument("--runs", type=int, default=5)
    parser.add_argument("--threads", type=int, default=64)
    parser.add_argument("--timeout-s", type=int, default=1200)
    parser.add_argument("--mem-cap-gb", type=int, default=900)
    parser.add_argument("--no-warmup", action="store_true")
    args = parser.parse_args()

    RESULTS.mkdir(parents=True, exist_ok=True)
    RAW.mkdir(parents=True, exist_ok=True)
    LOGS.mkdir(parents=True, exist_ok=True)

    env = dict(os.environ)
    env["LD_LIBRARY_PATH"] = str(TBB_LIB) + ":" + env.get("LD_LIBRARY_PATH", "")
    env["OMP_NUM_THREADS"] = str(args.threads)
    env["OMP_PROC_BIND"] = "spread"
    env["OMP_PLACES"] = "cores"

    if not ROW_BIN.exists():
        raise SystemExit(f"missing RowSpGEMM binary: {ROW_BIN}")

    write_environment(env)

    discovered = {d["dataset"]: d for d in discover()}
    ordered = []
    for name in args.datasets:
        if name not in discovered:
            ordered.append({"dataset": name, "status": "NOT_RUN", "notes": "processed matrix not found"})
        else:
            ordered.append(discovered[name])
    ordered = sorted([d for d in ordered if "mtx" in d], key=lambda d: d["nnz_A"]) + [d for d in ordered if "mtx" not in d]

    fields = [
        "source", "dataset", "num_rows", "num_cols", "nnz_A", "input_size_bytes",
        "threads", "run_count", "row_spgemm_mean_ms", "row_spgemm_median_ms",
        "row_spgemm_std_ms", "row_spgemm_min_ms", "row_spgemm_max_ms",
        "row_spgemm_cv", "status", "notes",
    ]
    rows = []
    for d in ordered:
        if "mtx" not in d:
            rows.append({k: "" for k in fields} | {"dataset": d["dataset"], "threads": args.threads, "run_count": 0, "status": "NOT_RUN", "notes": d["notes"]})
            continue

        note_lines = [
            f"source={d['source']}",
            f"dataset={d['dataset']}",
            f"matrix={d['mtx']}",
            f"header={d['header']}",
            f"rows={d['num_rows']} cols={d['num_cols']} nnz={d['nnz_A']}",
            f"directed={d['directed']} self_loops={d['self_loops']} duplicates_remaining={d['duplicates_remaining']}",
            f"input_size_bytes={d['input_size_bytes']}",
        ]
        status = "SUCCESS"
        samples = []
        run_notes = []

        if d["num_rows"] != d["num_cols"]:
            status = "INVALID_MATRIX"
            run_notes.append("matrix is not square")
        else:
            if not args.no_warmup:
                _, wstatus, raw_path, wnote = run_once(d, 0, env, args.timeout_s, args.mem_cap_gb)
                note_lines.append(f"warmup status={wstatus} raw={raw_path.name} {wnote}")
                if wstatus != "SUCCESS":
                    status = wstatus
                    run_notes.append(f"warmup failed: {wnote}")

            if status == "SUCCESS":
                for run_id in range(1, args.runs + 1):
                    ms, rstatus, raw_path, rnote = run_once(d, run_id, env, args.timeout_s, args.mem_cap_gb)
                    note_lines.append(f"run{run_id:02d} status={rstatus} raw={raw_path.name} ms={ms} {rnote}")
                    if rstatus != "SUCCESS":
                        status = rstatus
                        run_notes.append(f"run{run_id:02d} failed: {rnote}")
                        break
                    samples.append(ms)

        if samples:
            mean, median, std, min_v, max_v, cv = summarize(samples)
            metric_values = [mean, median, std, min_v, max_v, cv]
        else:
            metric_values = ["", "", "", "", "", ""]

        notes = [
            f"format={d['header']}",
            f"directed={d['directed']}",
            f"self_loops={d['self_loops']}",
            "duplicates_remaining=no; structural duplicates collapsed during static conversion",
        ]
        notes.extend(run_notes)
        if status == "SUCCESS" and len(samples) != args.runs:
            status = "NOT_RUN"
            notes.append(f"only {len(samples)}/{args.runs} measured runs completed")

        row = dict(zip(fields, [""] * len(fields)))
        row.update({
            "source": d["source"],
            "dataset": d["dataset"],
            "num_rows": d["num_rows"],
            "num_cols": d["num_cols"],
            "nnz_A": d["nnz_A"],
            "input_size_bytes": d["input_size_bytes"],
            "threads": args.threads,
            "run_count": len(samples),
            "row_spgemm_mean_ms": metric_values[0],
            "row_spgemm_median_ms": metric_values[1],
            "row_spgemm_std_ms": metric_values[2],
            "row_spgemm_min_ms": metric_values[3],
            "row_spgemm_max_ms": metric_values[4],
            "row_spgemm_cv": metric_values[5],
            "status": status,
            "notes": "; ".join(notes),
        })
        rows.append(row)
        (LOGS / f"{d['dataset']}__row__t{args.threads}.log").write_text("\n".join(note_lines) + "\n")

        print(f"{d['source']}/{d['dataset']}: {status}, runs={len(samples)}, nnz_A={d['nnz_A']}")
        sys.stdout.flush()

        if status in {"OOM", "TIMEOUT"}:
            print(f"stopping after {status} on {d['dataset']} per resource-safety protocol")
            break

    with open(BASELINE_CSV, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: fmt(row.get(k, "")) for k in fields})

    write_readme(args, rows)
    print(f"wrote {BASELINE_CSV}")
    print(f"wrote {ENV_TXT}")
    print(f"wrote {README}")


if __name__ == "__main__":
    main()
