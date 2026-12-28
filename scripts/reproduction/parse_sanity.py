#!/usr/bin/env python3
"""Parse baseline_sanity raw outputs -> baseline.csv + thread_scaling.csv.

baseline.csv     : per (matrix, kernel) stats over the 10 timed outer runs
                   (each raw run is itself the binary's internal mean over ITERS=10,
                    with its own discarded warm-up; plus we discard an outer warm-up run00).
thread_scaling.csv: per (matrix, threads) mean runtime for Row and Hier over 3 timed runs.
"""
import os, re, glob, csv, statistics as st

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
BASE = os.path.join(ROOT, "results", "baseline_sanity")
RAWB = os.path.join(BASE, "raw", "baseline")
RAWS = os.path.join(BASE, "raw", "scaling")

MS_RE   = re.compile(r"computes C = A \* B in ([0-9.]+) \[milli seconds\]")
DIM_RE  = re.compile(r"Input Matrix: Rows = (\d+), Columns= (\d+), nnz = (\d+)")

def ms_of(path):
    try:
        t = open(path).read()
    except FileNotFoundError:
        return None
    m = MS_RE.findall(t)
    return float(m[-1]) if m else None

def dims_of(path):
    try:
        m = DIM_RE.search(open(path).read())
    except FileNotFoundError:
        return (None, None, None)
    return (int(m.group(1)), int(m.group(2)), int(m.group(3))) if m else (None, None, None)

def samples(rawdir, matrix, kernel, thr, runs):
    out = []
    for r in runs:
        v = ms_of(os.path.join(rawdir, f"{matrix}__{kernel}__t{thr}__run{r:02d}.out"))
        if v is not None:
            out.append(v)
    return out

MATRICES = ["cage12", "cop20k_A", "scircuit", "mac_econ_fwd500", "webbase-1M"]

# ---------------- baseline.csv ----------------
brows = []
for m in MATRICES:
    dims = None
    stat = {}
    for k in ("row", "hier"):
        s = samples(RAWB, m, k, 64, range(1, 11))   # runs 01..10 (00 = warm-up, excluded)
        if not s:
            stat[k] = None; continue
        mean = st.mean(s); med = st.median(s)
        sd = st.stdev(s) if len(s) > 1 else 0.0
        cv = (sd / mean * 100.0) if mean else 0.0
        stat[k] = dict(n=len(s), mean=mean, median=med, std=sd, cv=cv)
        if dims is None:
            dims = dims_of(os.path.join(RAWB, f"{m}__{k}__t64__run01.out"))
    r_, c_, nnz_ = dims or (None, None, None)
    row, hier = stat.get("row"), stat.get("hier")
    speedup = (row["mean"] / hier["mean"]) if (row and hier) else None
    def f(x, p=4): return round(x, p) if x is not None else "NA"
    brows.append(dict(
        dataset=m, num_rows=r_, num_cols=c_, nnz=nnz_,
        row_n=row["n"] if row else "NA",
        row_mean_ms=f(row["mean"]) if row else "NA",
        row_median_ms=f(row["median"]) if row else "NA",
        row_std_ms=f(row["std"]) if row else "NA",
        row_cv_pct=f(row["cv"], 3) if row else "NA",
        hier_mean_ms=f(hier["mean"]) if hier else "NA",
        hier_median_ms=f(hier["median"]) if hier else "NA",
        hier_std_ms=f(hier["std"]) if hier else "NA",
        hier_cv_pct=f(hier["cv"], 3) if hier else "NA",
        speedup_row_over_hier=f(speedup) if speedup else "NA",
    ))

bfields = ["dataset","num_rows","num_cols","nnz","row_n","row_mean_ms","row_median_ms",
           "row_std_ms","row_cv_pct","hier_mean_ms","hier_median_ms","hier_std_ms",
           "hier_cv_pct","speedup_row_over_hier"]
with open(os.path.join(BASE, "baseline.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=bfields); w.writeheader(); w.writerows(brows)

# ---------------- thread_scaling.csv ----------------
SCAL_MATRICES = ["cop20k_A", "webbase-1M"]
THREADS = [1, 4, 8, 16, 32, 64]
srows = []
base1 = {}  # (matrix,kernel) -> 1-thread mean, for parallel speedup
for m in SCAL_MATRICES:
    for T in THREADS:
        rec = dict(dataset=m, threads=T)
        for k in ("row", "hier"):
            s = samples(RAWS, m, k, T, range(1, 4))  # 3 timed runs
            mean = st.mean(s) if s else None
            sd = st.stdev(s) if len(s) > 1 else 0.0
            rec[f"{k}_mean_ms"] = round(mean, 4) if mean else "NA"
            rec[f"{k}_std_ms"]  = round(sd, 4) if s else "NA"
            if T == 1 and mean:
                base1[(m, k)] = mean
        # parallel speedup vs 1 thread, and row/hier
        for k in ("row", "hier"):
            b = base1.get((m, k)); cur = rec.get(f"{k}_mean_ms")
            rec[f"{k}_speedup_vs_1t"] = round(b / cur, 3) if (b and isinstance(cur,(int,float))) else "NA"
        rr, hh = rec.get("row_mean_ms"), rec.get("hier_mean_ms")
        rec["row_over_hier"] = round(rr / hh, 3) if isinstance(rr,(int,float)) and isinstance(hh,(int,float)) else "NA"
        srows.append(rec)

sfields = ["dataset","threads","row_mean_ms","row_std_ms","hier_mean_ms","hier_std_ms",
           "row_speedup_vs_1t","hier_speedup_vs_1t","row_over_hier"]
with open(os.path.join(BASE, "thread_scaling.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=sfields); w.writeheader(); w.writerows(srows)

# ---------------- pretty print ----------------
def show(title, rows, fields):
    print(f"\n=== {title} ===")
    wd = {k: max(len(k), *(len(str(r[k])) for r in rows)) for k in fields}
    print("  ".join(k.ljust(wd[k]) for k in fields))
    for r in rows: print("  ".join(str(r[k]).ljust(wd[k]) for k in fields))

show("baseline.csv", brows, bfields)
show("thread_scaling.csv", srows, sfields)
print(f"\nwrote {os.path.join(BASE,'baseline.csv')} and {os.path.join(BASE,'thread_scaling.csv')}")
