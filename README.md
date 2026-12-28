# DyGraphReorder

CPU experiments on vertex ordering, work partitioning and permutation reuse
for evolving graphs. Start with [the study notes](SC27_CPU.md) for the
protocol, results, limitations and literature.

## Recompute the main tables

From the repository root with Python 3, NumPy and pandas, run

```sh
python3 scripts/manual/044_report.py logs/043_perf_3fiieaeu logs/044_online_d2480is_
python3 scripts/manual/045_summary.py logs/045_layout_e0073gks
```

These commands use archived measurements and overwrite derived tables.
No source graph downloads are needed for these two commands.

| Study | Measurements |
|---|---|
| 043 | [CPU counters](logs/044_online_d2480is_/report/counters.csv) |
| 044 | [Online policies by graph](logs/044_online_d2480is_/report/graphs.csv) |
| 045 | [Mixed query and layout time ratios](logs/045_layout_e0073gks/total.csv) |

The latest pilot compares 12 graphs and 4 or 8 threads. Degree order plus
weighted partitioning reached 1.414x relative to original IDs with
edge-balanced partitioning. Keeping original IDs and changing just the
partition gave 1.226x. These results describe a single AMD EPYC host.

## New experiments

The CPU drivers in scripts/manual require Linux, g++ with C++17 and
OpenMP, NumPy, pandas and SciPy. Predictors also use scikit-learn.
Experiment 043 needs user access to Linux performance counters.
Use the settings and execution instructions in SC27_CPU.md.

Original graph inputs, vendor checkouts and build artifacts are excluded.
See scripts/datasets for the available download helpers and the loaders in
020_dynamic_screen.py, 021_dynamic_suite.py, 022_long_stream.py and
030_suite.py for expected paths under data/. These include SNAP, GraphTide,
Reddit hyperlink data and the Network Repository high-school contact graph.
The earlier SpGEMM scripts are historical records. Some require external
source trees and generated binaries from the original workspace.
The logs directory includes selected measurements and summaries, not
complete build directories. Superseded controls are discussed in the notes.
