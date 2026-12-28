# Cross-Dataset Static Baseline (SNAP · TGB · GraphTide → RowSpGEMM)

Prepares heterogeneous graph datasets into a **unified static structural sparse matrix** and runs
the SC'25 `RowSpGEMM(A, A)` on each, as a pre-reproduction baseline. **No core code changed; no
dynamic/clustering work.** Original raw streams are immutable (preserved for later dynamic snapshots).

- **Host/toolchain:** see `../baseline_sanity/environment.txt` (AMD EPYC 9555, 64c/128t; g++13 + vendored oneTBB).
- **Matrix table:** `../../data/dataset_manifest.csv` · **runtimes:** `../cross_dataset_static_baseline.csv`.

## Unified static representation
- `A[i,j]=1` iff a directed structural edge `(i,j)` exists; duplicate temporal interactions collapse to one nonzero.
- **Directed preserved** (MatrixMarket `pattern general`, **no symmetrization**).
- **Self-loops kept** (verified `ReadASCII` does not drop them) but counted.
- Vertex IDs remapped to `0..N-1` deterministically (sorted original id) when not already contiguous;
  `vertex_mapping.csv` (`original_id,new_id`) written per remapped dataset.
- Output `.mtx`: `%%MatrixMarket matrix coordinate pattern general`, **1-based**, `N N NNZ`, sorted unique `i j` lines.

## Dataset formats (reverse-engineered from bytes, not filenames)
| source | raw format | how parsed |
|---|---|---|
| SNAP | gz text `SRC DST UNIX_TS` | split whitespace; edges = unique `(src,dst)` |
| TGB review/comment | CSV `ts,source,target,…` / `ts,src,dst,…` (int ids) | skip header; unique `(src,dst)` |
| TGB coin | CSV `day,src,dst,…` (**hex-string** ids) | remap hex→`0..N-1` |
| GraphTide **signal** (linux) | binary: 32B header + **12B** records `src,dst,ts` (u32 LE) | aggregate unique `(src,dst)` |
| GraphTide **update** (central-america, australia-oceania) | binary: 32B header + **13B** records `src,dst,ts`(u32 LE)+`op`(u8) | replay in stream order |

GraphTide header = 4×u64 LE; field[2] = record count (validated against file size for all 3).
Update op encoding **op=0 INSERT, op=1 DELETE** (validated: replay invalid-deletion rate ≈ 0.003–0.04%).

## GraphTide update replay (final active-edge snapshot)
| dataset | records | insertions | deletions | invalid deletions | final active edges (=nnz) | vertices |
|---|---|---|---|---|---|---|
| central-america | 10,661,854 | 7,656,056 | 3,005,798 | 1,136 (0.038%) | 4,573,367 | 3,708,369 |
| australia-oceania | 20,619,707 | 15,071,461 | 5,548,246 | 518 (0.003%) | 9,416,153 | 7,162,300 |

Snapshot = active directed edges after replaying every record in original stream order. The few
invalid deletions (deleting an absent edge) are recorded, not silently dropped.

## Validation (independent, streaming — `scripts/datasets/validate_mtx.py`)
All 10 matrices: **square**, indices in `[1,N]`, **sorted**, **no duplicate coords**, line-count == header nnz → **ALL VALID**.
Cross-check: SNAP static-edge counts match SuiteSparse/SNAP published values exactly (askubuntu 596,933;
superuser 924,886; wiki-talk 3,309,592; stackoverflow 36,233,450); node counts match TGB/SNAP docs.

## Scripts (reusable — will drive dynamic snapshots later)
| script | purpose |
|---|---|
| `scripts/datasets/convert_static.py` | parse raw → unified static `.mtx` + mapping + `stats.json` |
| `scripts/datasets/validate_mtx.py` | independent structural validation |
| `scripts/datasets/build_manifest.py` | (re)generate `data/dataset_manifest.csv` from stats |
| `scripts/reproduction/run_cross_dataset_baseline.py` | RowSpGEMM(A,A) smallest→largest, guarded |

## Commands
```bash
python3 scripts/datasets/convert_static.py            # all datasets, smallest-first
python3 scripts/datasets/validate_mtx.py              # validate every generated .mtx
python3 scripts/datasets/build_manifest.py            # regenerate manifest
python3 scripts/reproduction/run_cross_dataset_baseline.py   # RowSpGEMM(A,A) baseline
```
RowSpGEMM invocation (default SC'25, 64 threads, OMP spread/cores): `RowSpGEMM_hw text A.mtx A.mtx`.
Resource guards: per-invocation 300 s wall-clock timeout + 400 GB address-space cap; warm-up + 3 trials;
datasets that OOM/timeout are recorded and skipped (never re-hammered).

## Runtime results
See `../cross_dataset_static_baseline.csv` (mean/median/std, status per dataset).

RowSpGEMM(A,A), 64 threads, 3 trials each (all datasets **READY**, no OOM/timeout):

| source | dataset | N | nnz_A | mean ms | median ms | std ms | A×A out_nnz | fan-out |
|---|---|---|---|---|---|---|---|---|
| GraphTide | linux | 193,269 | 1,078,218 | 0.55 | 0.54 | 0.02 | ~1.1M | ~1× |
| GraphTide | central-america | 3,708,369 | 4,573,367 | 11.79 | 11.94 | 0.30 | 5,557,714 | 1.2× |
| GraphTide | australia-oceania | 7,162,300 | 9,416,153 | 32.74 | 32.88 | 0.35 | 12,367,107 | 1.3× |
| SNAP | sx-askubuntu | 159,316 | 596,933 | 49.10 | 49.03 | 0.65 | 84,058,585 | 141× |
| SNAP | sx-superuser | 194,085 | 924,886 | 89.75 | 89.39 | 0.96 | 150,013,804 | 162× |
| TGB | tgbl-review-v2 | 352,637 | 4,730,223 | 143.00 | 142.69 | 0.84 | 256,770,700 | 54× |
| SNAP | wiki-talk-temporal | 1,140,149 | 3,309,592 | 772.00 | 771.24 | 3.28 | 628,133,664 | 190× |
| TGB | tgbl-coin-v2 | 638,486 | 3,862,031 | **9376.79** | 9408.44 | 68.33 | **16,933,760,006** | **4384×** |
| SNAP | sx-stackoverflow | 2,601,977 | 36,233,450 | 10865.61 | 10819.40 | 403.40 | 14,957,704,195 | 413× |
| TGB | tgbl-comment | 994,790 | 35,531,704 | 15542.92 | 16180.72 | 1622.04 | 10,185,358,704 | 287× |

**Key observations:** runtime tracks A×A **output** nnz, not input nnz. GraphTide (geographic/mesh, low
degree) has ~1× fan-out → sub-30 ms even at 9.4M edges. Social/Q&A graphs (SNAP, TGB) have heavy-tailed
degrees → 50–400× fan-out. **tgbl-coin is the outlier**: only 3.86M input edges but **16.9 billion** output
nonzeros (4384× fan-out, 9.4 s) — a few hub addresses transact with huge numbers of counterparties. The two
~36M-edge datasets (comment, stackoverflow) produce 10–15 B output nnz and show higher variance (memory-bound).
No dataset OOM'd or timed out (peak ~62 GB RSS, well under the 400 GB guard).

