# Dynamic row ordering for weighted A times A transpose

The 2026-12-14 run contains 26 datasets, 103 complete sequences, 12,985 snapshot
visits and 197,141 measured calls plus 55,924 warmups. Visits include reruns.
The unfinished Reddit transfer sequence is excluded. Seeds 107 and 131 were
not started before the cutoff. Every timed product was checked against a
reference product in its repetition after mapping rows back to original IDs.

## Files

- manifest.csv records complete sequences, dimensions and counts.
- primary.csv takes one 8-thread sequence per dataset from long, variety and
  signed. Empty period8 cells mean the method was added later.
- all_methods.csv covers the first two batches including alternate seeds and
  thread counts. Cost at K uses is the sum of K times the median kernel time
  and one setup and CSR application per step. Local also pays for detecting
  changes after initialization. GP setup includes graph preparation and a
  subprocess. Common input construction, I/O and inverse output permutation
  are excluded. This is a cost model, not application wall time.
- selector.csv covers 53 sequences on 11 datasets. Four measured kernel
  times are summed and application uses the median. Every 32 steps, probe
  for three steps with two original, one random and one full call per step.
  Use the first observed time per method times four plus maintenance to rank,
  preferring original within 3% of the minimum. Charge all probe calls.
  This offline replay does not measure the runtime controller or cache
  effects of switching. Geometric means weight each sequence equally.

## Inputs and orders

AS graphs use all native snapshots with a common vertex universe. AS-733 is
symmetric. CAIDA retains edge direction and drops relationship labels.
Other series start at half the events and advance to the end, with ties
retained for timestamp prefixes. Window 0 means cumulative. Positive values
retain that percentage of total event count, including boundary ties.
Some large datasets use fixed source samples (see 021_dynamic_suite.py).
Wiki-Talk uses selected event ranks. Counts accumulate on repeated contacts.
Ratings use the last value and Bitcoin retains signed weights.

Full groups rows by their longest adjacent RHS row, with fixed random tie
order within groups. Local updates keys of affected rows and rebuilds the
permutation. Period8 refreshes at steps 1, 9, 17 and so on. Frozen reuses
the initial order. Results favor full on both AS datasets, AskUbuntu and
SuperUser across two seeds. Across the 53 selector sequences the geometric
mean speedups are 1.0612 for replay, 1.0432 for random and 0.9929 for full.
The replay beats original on 40 sequences, with little gain at 5-10% windows.

## Regenerate tables from repository root

```sh
python3 scripts/manual/024_compare.py logs/022_stream_v_wr0hn8 logs/023_explore_c1lwmw9q logs/024_windows_g272tn1t
```

The original C++ snapshots are in each batch root. The current source
includes the later period8 and three-method modes. Configurations are
recorded in config.json under each cohort. Historical deadlines have expired.
