#!/usr/bin/env python3
"""Parse SC'25 reproduction raw outputs into results.csv.

Reads results/sc25_reproduction/raw/<matrix>.{candpairs,row,hier}.out and emits
the reproduction CSV with the fields requested in the task.

Timing semantics (verified in the SC'25 sources):
  * RowSpGEMM.cpp / HierarchicalClusterSpGEMM.cpp report the MEAN over ITERS=10
    multiply iterations, at 64 threads (HW build runs {32,64}; we take 64).
  * GenerateCandidatePairs prints "done C = A * A_T in <sec>"  -> candidate_generation_ms.
  * The hierarchical CLUSTER BUILD (hierachical_clustering_v0) runs BEFORE the timed
    loop and is NOT printed  -> other_preprocessing_ms is left as 'NA (not instrumented)'.
    See NEXT-STEPS: instrument sample/HierarchicalClusterSpGEMM.cpp around line 179.
"""
import re, os, sys, csv

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
RAW  = os.path.join(ROOT, "results", "sc25_reproduction", "raw")
OUT  = os.path.join(ROOT, "results", "sc25_reproduction", "results.csv")

MATRICES = sys.argv[1:] or ["cage12", "cop20k_A", "scircuit", "mac_econ_fwd500", "webbase-1M"]

def read(path):
    try:
        with open(path) as f: return f.read()
    except FileNotFoundError:
        return ""

def last_spgemm_ms(text):
    # "... computes C = A * B in 14.033622 [milli seconds]"  -> take last (64-thread) line
    ms = re.findall(r"computes C = A \* B in ([0-9.]+) \[milli seconds\]", text)
    return float(ms[-1]) if ms else None

def input_dims(text):
    m = re.search(r"Input Matrix: Rows = (\d+), Columns= (\d+), nnz = (\d+)", text)
    return (int(m.group(1)), int(m.group(2)), int(m.group(3))) if m else (None, None, None)

def candgen_ms(text):
    m = re.search(r"done C = A \* A_T in ([0-9.]+) \[seconds\]", text)
    return float(m.group(1)) * 1000.0 if m else None

rows = []
for name in MATRICES:
    row_txt  = read(os.path.join(RAW, f"{name}.row.out"))
    hier_txt = read(os.path.join(RAW, f"{name}.hier.out"))
    cand_txt = read(os.path.join(RAW, f"{name}.candpairs.out"))

    nr, nc, nnz = input_dims(row_txt)
    row_ms  = last_spgemm_ms(row_txt)
    hier_ms = last_spgemm_ms(hier_txt)
    cg_ms   = candgen_ms(cand_txt)

    speedup = round(row_ms / hier_ms, 4) if (row_ms and hier_ms) else "NA"
    # total preprocessing that we actually measured = candidate generation only.
    total_pre = cg_ms
    pre_over  = round(total_pre / hier_ms, 4) if (total_pre and hier_ms) else "NA"

    rows.append({
        "dataset": name,
        "num_rows": nr, "num_cols": nc, "nnz": nnz,
        "row_spgemm_ms": round(row_ms, 4) if row_ms else "NA",
        "hierarchical_spgemm_ms": round(hier_ms, 4) if hier_ms else "NA",
        "speedup": speedup,
        "candidate_generation_ms": round(cg_ms, 4) if cg_ms else "NA",
        "other_preprocessing_ms": "NA (cluster-build not instrumented)",
        "total_preprocessing_ms": round(total_pre, 4) if total_pre else "NA",
        "preprocessing_over_spgemm": pre_over,
    })

fields = ["dataset","num_rows","num_cols","nnz","row_spgemm_ms","hierarchical_spgemm_ms",
          "speedup","candidate_generation_ms","other_preprocessing_ms",
          "total_preprocessing_ms","preprocessing_over_spgemm"]
with open(OUT, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows(rows)

print(f"wrote {OUT}\n")
# pretty print
widths = {k: max(len(k), *(len(str(r[k])) for r in rows)) for k in fields}
print("  ".join(k.ljust(widths[k]) for k in fields))
for r in rows:
    print("  ".join(str(r[k]).ljust(widths[k]) for k in fields))
