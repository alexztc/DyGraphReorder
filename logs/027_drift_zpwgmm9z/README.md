# Experiment 027

The combined.csv table is keyed by batch, run and policy. Batch 1 is
027_drift_8sd8ly9t and batch 2 is 027_drift_zpwgmm9z. Both retain compiled
sources and per-step samples. The 51 completed runs contain 21,625 update
steps plus 51 initial states across 11 datasets. The 573,776 measured
products exclude reference products. Every product was compared by row
against the original order. Two partial sequences were excluded at the
batch transition and deadline. Raw timestamps and experimental steps differ.

The drift policy tracks the longest adjacent RHS row of each touched LHS
row. It counts changes of that key since the last refresh, with repeated
changes counted again. At the threshold times the number of rows it uses
the current full grouping and resets the count. The threshold is not a
fraction of distinct rows. Refresh counts include initialization.

Cost is kernel_ms plus setup_ms plus detect_ms. Ratios are baseline cost
divided by policy cost. Orders use indirection. The harness shares full
rebuild timings across policies and charges only triggered rebuilds.
Snapshot construction, I/O, correctness checks, output restoration and
the harness copy of a rebuilt order are excluded. AS runs use snapshot
differences, other runs use update row IDs. In batch 1 the shared_cache
control inherited drift key resets without their cost. Exclude it from
independent cache comparisons. Batch 2 uses separate key storage.

## Results

Batch 1 runs 000 to 021 use four calls, two seeds and a 5% threshold.
Geometric mean drift speedups are 1.0667 over original, 0.9972 over full,
1.0058 over period16 and 1.0510 over swap. Runs 022 to 031 vary the
threshold. Runs 032 to 036 use one call per state and 5%. Their 4,994
states triggered 71 rebuilds including initialization. Total setup and
detection fell from 5,210 ms to 272 ms, while kernel time rose from
406,027 ms to 409,796 ms. Total time fell by approximately 0.28%.
Linux has 989 updates due to tied timestamps. Four other runs have 1,000.

Batch 2 completed eight 8-thread and six 16-thread sequences. Geometric
mean speedups over original are 1.0830 for drift and 1.0842 for cached.
Seeds and dataset coverage differ by thread count. The measurements do
not establish a consistent advantage over a fixed 16-step interval.
