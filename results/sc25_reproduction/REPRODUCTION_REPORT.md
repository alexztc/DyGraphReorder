# SC'25 Static Baseline — Reproduction Report

**Paper:** *Improving SpGEMM Performance Through Matrix Reordering and Cluster-wise Computation* (SC'25, arXiv:2507.21253)
**Repos:** [clusterwise-spgemm](https://github.com/PASSIONLab/clusterwise-spgemm) (main impl), [reordering-spgemm](https://github.com/PASSIONLab/reordering-spgemm) (datasets/reorderings)
**Date:** 2026-09-15  ·  **Host:** folklore.cc.gatech.edu (AMD EPYC 9555, 64 cores / 128 threads, 1 socket, 1 TiB RAM), Ubuntu 24.04, g++ 13.3

---

## 1. What was reproduced

Static `C = A · A` SpGEMM, **RowSpGEMM vs HierarchicalClusterSpGEMM**, on 5 representative matrices
from the official SC'25 `initial_datasets` list. Candidate similar-row pairs generated with the
repo's `GenerateCandidatePairs` (top-k = 7, exactly as `scripts/h_clusterwise/1_generate_close_pairs.sh`).

### Results (`results.csv`) — ms are mean over ITERS=10, 64 threads

| dataset | rows | nnz(loaded) | row ms | hier ms | **speedup** | candgen ms | preproc/spgemm |
|---|---|---|---|---|---|---|---|
| cage12 | 130,228 | 2,032,536 | 14.03 | 12.55 | **1.12** | 21.0 | 1.67 |
| cop20k_A | 121,192 | 2,624,331 | 15.33 | 26.99 | 0.57 | 14.5 | 0.54 |
| scircuit | 170,998 | 958,936 | 2.56 | 3.94 | 0.65 | 3.9 | 0.99 |
| mac_econ_fwd500 | 206,500 | 1,273,389 | 2.59 | 3.70 | 0.70 | 4.7 | 1.27 |
| webbase-1M | 1,000,005 | 3,105,536 | 24.56 | 24.92 | 0.99 | 289.3 | 11.6 |

`speedup = row_ms / hier_ms`.  Only **cage12** shows hier > row in this configuration.

### Interpretation (consistent with the paper's thesis)
The paper's headline **1.39× average** is achieved with the **reordering pipeline** (9 schemes) applied
**together with** clustering. **We ran hierarchical clustering on the ORIGINAL row order only** — no
rabbit/amd/rcm/nd/gp/hp/gray/degree/slashburn reordering. The paper explicitly decouples reordering
from clustering and shows clustering's benefit largely comes from reordering-driven B-matrix reuse.
So "clustering alone rarely beats row-wise" is the *expected* baseline, not a contradiction. The small
matrices (2–27 ms at 64 threads) are also partly parallel-overhead-bound.

---

## 2. Exact commands

```bash
# datasets (subset of official reordering-spgemm/data/download_datasets.sh)
bash scripts/datasets/download_sc25.sh          # cage12 cop20k_A scircuit mac_econ_fwd500 webbase-1M

# full pipeline: candidate pairs (top-k=7) + RowSpGEMM + HierarchicalClusterSpGEMM, A×A
bash scripts/reproduction/run_baseline.sh       # writes results/sc25_reproduction/raw/*.out
python3 scripts/reproduction/parse_results.py   # -> results/sc25_reproduction/results.csv
```
OMP: `OMP_PROC_BIND=spread OMP_PLACES=cores OMP_NUM_THREADS=64` (from the official scripts).
Per-matrix binary calls (what the script runs):
```
bin/GenerateCandidatePairs_hw text <A>.mtx <A>.mtx 7 -s      # CLOSE_PAIR_DATA_PATH env set
bin/RowSpGEMM_hw               text <A>.mtx <A>.mtx
bin/HierarchicalClusterSpGEMM_hw text <A>.mtx <A>.mtx <pairs>.mtx
```

---

## 3. Deviations from the paper environment

- **Hardware:** 1× AMD EPYC 9555 (Zen5, 64c/128t) vs paper's 2× EPYC 7763 (Milan, 128c). Same 64-thread setting.
- **Toolchain:** g++ 13.3 + vendored oneTBB 2021.11 (`scalable_malloc`) vs Intel `icpc` 2024.1 + Intel TBB 2019.9. `-mkl` dropped (verified unused in code). AVX2 intrinsics compile natively on Zen5.
- **No Slurm** — binaries invoked directly instead of `srun`.
- **No reordering** applied (row-order only) — the biggest reason absolute speedups differ from the paper.

## 4. Local source changes (core kernels UNCHANGED)
- `makefile`, `GTgraph/Makefile.var`: portability only (compiler/flags/TBB paths, abs rpath).
- `sample/GenerateCandidatePairs.cpp`, `sample/ShuffleRowIDs.cpp`: fixed a real **pointer-arithmetic bug** —
  `const char* output_path + '/'` advanced the pointer 47 bytes instead of concatenating, producing a
  garbage output path; changed to `string(output_path) + '/' + ...`.

## 5. Failures / gaps
- **Clustering-build time is not instrumented.** `HierarchicalClusterSpGEMM.cpp` builds clusters
  (`hierachical_clustering_v0`, ~line 179) *before* the timed loop and never prints it. So
  `other_preprocessing_ms` = `NA`; `total_preprocessing_ms` currently = candidate-generation only.
  **To close:** wrap line ~179 with `omp_get_wtime()` and print, then extend `parse_results.py`.
- GraphTide vertex/edge counts are `NA` in the manifest (packed `.bin` not parsed yet — intentionally deferred).

## 6. Datasets staged for later (raw only; NO temporal→graph conversion done)
- **SNAP** (downloaded, validated `SRC DST UNIX_TS`): sx-superuser, sx-askubuntu, wiki-talk-temporal.
  sx-stackoverflow documented (63.5M events, not downloaded).
- **TGB** (documented; `pip install py-tgb`, auto-download): tgbl-review, tgbl-coin, tgbl-comment.
- **GraphTide** (downloaded, native-update `.bin`): update_graphs/{central-america, australia-oceania},
  signal_graphs/linux. Update graphs carry a leading add/delete flag — semantics preserved.
- All tracked in `data/dataset_manifest.csv`.

## 7. Suggested next steps
1. Instrument clustering-build time (above) for a complete preprocessing breakdown.
2. Add ≥1 reordering (start with in-repo random via `ShuffleRowIDs`, then a `reordering-spgemm` scheme)
   to test the paper's central "reorder + cluster" claim on the same 5 matrices.
3. Add outer repetitions + min/median reporting to damp noise on the small matrices.
4. Expand to ~6 matrices; pick a couple of larger power-law graphs (e.g. from group-2) where the paper shows the biggest gains.
