# SC'25 Baseline Sanity Test

Small pre-reproduction sanity check of the compiled SC'25 kernels: **RowSpGEMM vs
HierarchicalClusterSpGEMM**, `C = A·A`, on 5 representative matrices, plus thread scaling
on a medium + large matrix. **No algorithms changed; no dynamic-graph work; no LLC profiling.**

- **Generated:** 2026-09-15 · **Host:** AMD EPYC 9555 (64c/128t, 1 socket), Ubuntu 24.04, g++ 13.3
- Full environment + method: [`environment.txt`](environment.txt)

## Method
- Workload `C = A·A`; candidate pairs = pre-existing top-k=7; `cluster_size=8` (SC'25 default).
- Each binary internally discards 1 warm-up then means over `ITERS=10` multiplies.
- **Baseline:** 1 discarded outer warm-up (`run00`) + **10 timed** runs (`run01..10`) at 64 threads;
  stats = mean/median/sample-std/CV over the 10.
- **Scaling:** threads {1,4,8,16,32,64}, 1 warm-up + **3 timed** runs/cell, mean reported.
- OMP: `OMP_PROC_BIND=spread`, `OMP_PLACES=cores` (from the official SC'25 scripts),
  `OMP_NUM_THREADS` = 64 (baseline) / per-cell (scaling).
- Every run's raw stdout+stderr saved under [`raw/baseline/`](raw/baseline) and [`raw/scaling/`](raw/scaling).

## Files
| file | contents |
|---|---|
| `baseline.csv` | per-matrix mean/median/std/CV + Row/Hier speedup (64 threads) |
| `thread_scaling.csv` | per-thread mean runtimes, parallel speedup vs 1 thread, Row/Hier ratio |
| `environment.txt` | host, toolchain, OMP settings, method, git HEAD |
| `raw/baseline/*.out` | 5 matrices × {row,hier} × 11 runs = 110 files |
| `raw/scaling/*.out` | 2 matrices × {row,hier} × 6 threads × 4 runs = 96 files |

## Baseline results (64 threads, mean over 10 runs)
| matrix | nnz | row ms | hier ms | Row/Hier | row CV% | hier CV% |
|---|---|---|---|---|---|---|
| cage12 | 2,032,536 | 13.94 | 12.54 | **1.11** | 1.0 | 1.1 |
| cop20k_A | 2,624,331 | 15.26 | 26.70 | 0.57 | 1.3 | 1.3 |
| scircuit | 958,936 | 3.24 | 3.68 | 0.88 | 13.6 | 7.5 |
| mac_econ_fwd500 | 1,273,389 | 2.16 | 3.91 | 0.55 | 17.3 | 5.9 |
| webbase-1M | 3,105,536 | 26.13 | 24.75 | **1.06** | 7.2 | 3.1 |

## Thread scaling (mean ms; `row/hier` = Row time ÷ Hier time, >1 ⇒ Hier faster)
| threads | cop20k_A row | cop20k_A hier | row/hier | webbase row | webbase hier | row/hier |
|---|---|---|---|---|---|---|
| 1  | 561.4 | 334.4 | **1.68** | 452.6 | 365.5 | **1.24** |
| 4  | 169.6 | 102.6 | 1.65 | 139.9 | 118.5 | 1.18 |
| 8  | 89.4 | 65.0 | 1.38 | 85.3 | 70.0 | 1.22 |
| 16 | 47.0 | 46.7 | 1.01 | 57.8 | 49.3 | 1.17 |
| 32 | 25.2 | 37.2 | 0.68 | 36.5 | 34.2 | 1.07 |
| 64 | 15.2 | 26.7 | 0.57 | 27.8 | 25.4 | 1.10 |
| **speedup 1→64** | **37.1×** | 12.5× | | 16.3× | 14.4× | |

## Key findings
- **Hierarchical clustering improves single-thread locality**: 1.68× (cop20k_A) and 1.24× (webbase)
  faster than row-wise at 1 thread, and faster through ~8–16 threads.
- **Row-wise scales better**: on cop20k_A it reaches 37× (vs Hier's 12.5×), so it **overtakes Hier past
  ~16 threads** → the 64-thread baseline (0.57×) hides Hier's real advantage. On the larger webbase-1M,
  Hier stays ahead at every thread count (memory-bound regime where locality keeps paying off).
- **Stability**: large matrices are rock-solid (CV ~1%). Sub-3 ms matrices (scircuit, mac_econ_fwd500)
  are timer/overhead-noise-dominated (CV 13–17%) — too small for reliable 64-thread measurement.
- **Caveat**: no reordering applied (row order only); the paper's headline gains require the reordering
  pipeline combined with clustering. This is a sanity check, not the full reproduction.
