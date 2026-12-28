# Experiment 030

Run from the repository root to regenerate the tables.

```sh
python3 scripts/manual/030_report.py logs/030_suite_t1th4065 logs/030_suite_4uraevod
```

58 completed runs cover 47 configurations, 15,152 states and 15,086 transitions
including repeats. Gnutella contributes nine independent graphs excluded from
the 14-dataset means. The first batch was interrupted during Linux and the
second reached its deadline during SuperUser. Partial sequences are excluded.
The two raw directories distinguish repeated runs of the same configuration.

Inputs are undirected, simple, unweighted projections. Cumulative or trailing
event windows progress from 50% to 100%, preserving timestamp ties. Native AS
dates are used directly. Physical relabeling applies the same permutation to
both axes, rebuilding sorted CSR every time including for frozen orders.
Repair compares all degrees and exchanges disjoint neighboring pairs of
vertices based on changed degrees. It does not patch CSR in place.

Serial C++ kernels implement seven BYO problems plus triangle counting.
PR uses 20 iterations. BFS and single-source BC use a maximum-degree source.
Greedy decisions use original IDs. Each result was compared across layouts
after mapping IDs back. One warmup precedes three timed samples. The CSVs
retain medians. No independent oracle or parallel BYO execution was used.

For each snapshot the model charges one permutation and CSR conversion,
then sums measured median kernel times at specified frequencies. Common
input graph construction, degree extraction, validation and result mapping
are excluded. Mixed sequences were not timed directly. Repeats are modeled
rounds per snapshot. Balanced uses one call each, rank uses six PR, one BFS
and one CC, traversal uses four BFS, one BC and three CC, greedy uses four
MIS and four coloring. Ratios are original time divided by layout time.
Geometric means aggregate repeats, configurations and datasets in order.

Degree ordering reaches 0.942x, 1.104x and 1.155x on balanced workloads
with 1, 4 and 16 rounds. At four rounds rank reaches 1.387x while traversal
and greedy reach 0.829x and 0.464x. Repair reaches 0.994x on balanced at
four rounds. This motivates measuring a skip-reorder decision and physical
update costs under parallel execution.
