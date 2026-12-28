#!/usr/bin/env python3
"""Cross-dataset static baseline: RowSpGEMM(A, A) only, smallest -> largest.

- Discovers converted matrices via data/*/static/*/stats.json, orders by num_static_edges.
- Per dataset: 1 discarded warm-up + 5 measured trials (default SC'25 invocation, 64 threads,
  OMP_PROC_BIND=spread / OMP_PLACES=cores). Records mean/median/std of RowSpGEMM time.
- Resource safety: each invocation has a wall-clock TIMEOUT and an address-space cap (runaway
  guard). On warm-up failure (nonzero exit / timeout / OOM / no result line) the dataset is
  marked and its trials are skipped -> we never hammer a dataset that OOMs.
- Saves every raw stdout+stderr under results/cross_dataset/raw/.
Does NOT run hierarchical clustering.
"""
import os, re, sys, json, glob, subprocess, statistics as st, resource, csv

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
BIN  = os.path.join(ROOT, "clusterwise-spgemm", "bin", "RowSpGEMM_hw")
TBBLIB = os.path.join(ROOT, "clusterwise-spgemm", "third_party", "oneapi-tbb-2021.11.0", "lib", "intel64", "gcc4.8")
RAW  = os.path.join(ROOT, "results", "cross_dataset", "raw"); os.makedirs(RAW, exist_ok=True)
OUTCSV = os.path.join(ROOT, "results", "cross_dataset_static_baseline.csv")

TIMEOUT_S   = 300                      # per-invocation wall clock
AS_CAP_GB   = 400                      # address-space runaway guard (box has ~1 TiB)
TRIALS      = 3                        # measured trials (3-5); each binary call also self-averages ITERS=10
MS_RE  = re.compile(r"computes C = A \* B in ([0-9.]+) \[milli seconds\]")
NNZ_RE = re.compile(r"Input Matrix: Rows = (\d+), Columns= (\d+), nnz = (\d+)")
OUTNNZ_RE = re.compile(r"RowSpGEMM returned with (\d+) nonzeros")

ENV = dict(os.environ)
ENV["LD_LIBRARY_PATH"] = TBBLIB + ":" + ENV.get("LD_LIBRARY_PATH", "")
ENV["OMP_PROC_BIND"] = "spread"; ENV["OMP_PLACES"] = "cores"; ENV["OMP_NUM_THREADS"] = "64"

def _limit():
    cap = AS_CAP_GB * (1024**3)
    resource.setrlimit(resource.RLIMIT_AS, (cap, cap))

def run_once(mtx, logpath):
    try:
        with open(logpath, "w") as lf:
            p = subprocess.run([BIN, "text", mtx, mtx], stdout=lf, stderr=subprocess.STDOUT,
                               env=ENV, timeout=TIMEOUT_S, preexec_fn=_limit)
        txt = open(logpath).read()
        ms = MS_RE.findall(txt)
        if p.returncode != 0 or not ms:
            status = "OOM_OR_CRASH" if p.returncode not in (0,) else "NO_RESULT"
            return None, status, txt
        return float(ms[-1]), "OK", txt
    except subprocess.TimeoutExpired:
        return None, "TIMEOUT", ""

def discover():
    rows = []
    for sj in glob.glob(os.path.join(ROOT, "data", "*", "static", "*", "stats.json")):
        s = json.load(open(sj))
        mtx = os.path.join(ROOT, s["mtx"])
        if os.path.exists(mtx):
            rows.append((s["num_static_edges"], s, mtx))
    rows.sort(key=lambda r: r[0])   # smallest first
    return rows

def main():
    want = set(sys.argv[1:])
    results = []
    for nnz, s, mtx in discover():
        name = s["dataset"]
        if want and name not in want: continue
        print(f"\n### {s['source']}/{name}  (nnz_A={nnz:,})")
        # warm-up (discarded)
        _, wstat, wtxt = run_once(mtx, os.path.join(RAW, f"{name}__row__run00.out"))
        nrows = ncols = out_nnz = None
        m = NNZ_RE.search(wtxt or "");
        if m: nrows, ncols, _ = int(m.group(1)), int(m.group(2)), int(m.group(3))
        mo = OUTNNZ_RE.search(wtxt or "")
        if mo: out_nnz = int(mo.group(1))
        if wstat != "OK":
            print(f"  warm-up {wstat} -> skipping trials")
            results.append(dict(source=s["source"], dataset=name, num_vertices=s["num_vertices"],
                nnz_A=nnz, row_spgemm_mean_ms="NA", row_spgemm_median_ms="NA", row_spgemm_std_ms="NA",
                status=wstat, notes=f"warmup {wstat}; timeout={TIMEOUT_S}s cap={AS_CAP_GB}GB"))
            continue
        samples = []
        for t in range(1, TRIALS+1):
            ms, stt, _ = run_once(mtx, os.path.join(RAW, f"{name}__row__run{t:02d}.out"))
            if stt == "OK": samples.append(ms)
            else:
                print(f"  trial {t} {stt}"); break
        if samples:
            mean = st.mean(samples); med = st.median(samples)
            sd = st.stdev(samples) if len(samples) > 1 else 0.0
            status = "READY" if len(samples) == TRIALS else "PARTIAL"
            note = f"{len(samples)}/{TRIALS} trials; A*A out_nnz={out_nnz:,}" if out_nnz else f"{len(samples)}/{TRIALS} trials"
            print(f"  mean={mean:.3f} median={med:.3f} std={sd:.3f} ms  out_nnz={out_nnz:,}")
        else:
            mean = med = sd = "NA"; status = "FAILED"; note = "no successful trial"
        results.append(dict(source=s["source"], dataset=name, num_vertices=s["num_vertices"],
            nnz_A=nnz,
            row_spgemm_mean_ms=round(mean,4) if isinstance(mean,float) else mean,
            row_spgemm_median_ms=round(med,4) if isinstance(med,float) else med,
            row_spgemm_std_ms=round(sd,4) if isinstance(sd,float) else sd,
            status=status, notes=note))

    fields = ["source","dataset","num_vertices","nnz_A","row_spgemm_mean_ms",
              "row_spgemm_median_ms","row_spgemm_std_ms","status","notes"]
    with open(OUTCSV, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows(results)
    print(f"\nwrote {OUTCSV}")
    wd = {k: max(len(k), *(len(str(r[k])) for r in results)) for k in fields} if results else {}
    if results:
        print("  ".join(k.ljust(wd[k]) for k in fields))
        for r in results: print("  ".join(str(r[k]).ljust(wd[k]) for k in fields))

if __name__ == "__main__":
    main()
