# Cross-Dataset Static RowSpGEMM Baseline

Stage-0 static baseline for `C = A * A` using the existing SC'25 `RowSpGEMM_hw` binary.
No hierarchical clustering, dynamic snapshots, or incremental algorithms are run here.

Timing scope: kernel-only RowSpGEMM time printed by `RowSpGEMM_hw`. Each process performs the binary's internal warmup and reports the average over `ITERS=10` timed kernel calls.

Measured runs per dataset: 5; external warmup processes: 1.
Timeout per process: 1200 seconds; address-space cap: 900 GiB.

Outputs:
- `baseline.csv`: aggregate table.
- `environment.txt`: machine, compiler, OpenMP, and git metadata.
- `raw/`: stdout/stderr for every RowSpGEMM invocation.
- `logs/`: per-dataset run notes.

Dataset transformations were performed before this run by `scripts/datasets/convert_static.py`: temporal events were collapsed into directed structural matrices for SNAP/TGB/GraphTide signal graphs; GraphTide update graphs were replayed into their final active directed-edge snapshot. Raw event/update streams are preserved under `data/*/raw/`.

Status values follow the task definition: `SUCCESS`, `OOM`, `TIMEOUT`, `LOAD_FAILED`, `INVALID_MATRIX`, `NOT_RUN`.
