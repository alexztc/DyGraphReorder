# SC27 | Workload-aware incremental graph reordering on CPUs

## Scope

We target single-node, shared-memory CPU graph analytics. The initial host
is an AMD EPYC 9555. GPU and distributed execution are outside this study.
The unit of evaluation is one graph evolving through update batches with
multiple graph algorithms sharing one physical layout at each step.
SpGEMM remains a possible workload. It is no longer the sole target.
BYO (https://github.com/wheatman/BYO) informs the graph problems. The
current C++ implementations are local prototypes.

## Three candidate contributions

1. Shared layout generation. Test whether a single vertex order improves
   BFS, single-source BC, CC, PageRank, k-core, triangle counting, MIS
   and coloring. Report each kernel, equal-weight geometric means and
   summed CPU elapsed time. Expose regressions and compare with a free
   per-kernel layout choice as an optimistic bound.
2. Workload-aware layout selection. Determine when future query savings
   can pay for moving data. Include original order as a valid decision.
   Compare against staying in original order, rebuilding by degree,
   freezing an initial order and periodic refresh. Charge probes, switches
   and maintenance. Evaluate on unseen time intervals and graphs.
3. Incremental physical maintenance. Preserve storage across updates,
   minimize rewritten adjacency entries and maintain useful locality.
   Count references affected by vertex renumbering. Require both lower
   maintenance cost and competitive total time against full rebuilds.

These are hypotheses. A smaller number of writes alone does not establish
a speedup. Test the three components independently before combining them.

## Evaluation

Minimize the sum over steps of detection, decision, layout maintenance
and actual query elapsed times. Report shared detection separately.
Account for physical mapping of vertex IDs, preserve logical sources and
greedy priorities, and verify the graph and outputs across layouts.
Separate costs of ingestion, input snapshot generation and verification.
Report both per-graph outcomes and graph-weighted aggregates.

Experiments 030 and 032 cover eight serial kernels on CSR. Experiments
033 and 034 replay frequencies from timings. Experiment 035 directly
measures five kernels on persistent adjacency lists. These measurements
use different storage and timing protocols and should be compared within
each protocol.

## Experiment 036

Use the five-kernel CPU prototype for direct measurements on dynamic
undirected unweighted projections. Vary graph, history window, PageRank
thread count and phase length. Each step runs BFS, CC, PageRank, MIS and
coloring. Alternate six PageRank calls or six BFS calls with one call to
each other algorithm. PageRank uses 20 iterations. The other four
kernels run serially. Vary the starting phase across trials.

Compare a simple rule that selects degree order at the start of a
PageRank phase and original order at the start of a BFS phase with fixed
policies. During a phase, apply only dirty-row updates. The rule knows
the active workload. It has no future timing information. A frozen order
reuses IDs and rewrites changed lists. A periodic order rebuilds every
eight steps. These controls measure the opportunity for future adaptive
policies. Input snapshots are still prepared offline.

## Pilot results, 2026-12-18

The CPU experiment ran from 20:36:30 to 22:36:30 UTC. The 336 runs of
24 states and 99 completed runs of 120 states cover eight graphs and
19,944 state visits including repeats. One final AskUbuntu run reached
the deadline and was excluded. All retained states passed adjacency and
cross-policy output checks. The short grid includes six seeds and seven
(phase length, PR threads) pairs. Phase lengths are 2, 6 and 12 at four
and eight threads plus length 6 at one thread. Seeds change trial order
and phase parity. OpenMP uses core places, close binding and static teams.

Short-grid geometric means relative to original order include layout
maintenance and the median of three mixed query measurements after warmup.

| Policy | Speedup | Including shared detection |
|---|---:|---:|
| Full degree | 0.915 | 0.939 |
| Frozen | 0.861 | 0.886 |
| Refresh every 8 steps | 0.843 | 0.870 |
| Workload rule | 0.913 | 0.935 |

1. Full degree query-only ratios for BFS, CC, PR, MIS and coloring were
   1.013, 1.011, 0.998, 0.982 and 0.992. No broad gain was established.
   Mixed full degree benefited Linux (1.547), SuperUser (1.322) and
   AskUbuntu (1.064). Five graphs regressed.
2. The workload rule did not improve the average over full degree. There
   is no evidence that phase identity alone pays for layout switches.
3. In the 56 seed-42 matched pairs, periodic refresh used 59.3% of full
   adjacency writes on short runs and 39.1% on long runs. Maintenance
   ratios were 40.5% and 27.5%. Long-run speedup was 0.914 versus original
   and 0.897 for full degree. Writes count adjacency entries, not bytes.
   Longer runs change both batch size and the number of phase transitions.

These are vector-of-vectors results. Reordering IDs and rewriting adjacency
entries does not guarantee contiguous neighbor storage. Timing excludes
snapshot creation, audit and external output mapping. The next control
should separate storage contiguity from vertex numbering on matched inputs.

Run the driver with the OpenMP settings above. The long run takes an
absolute Unix deadline. The final command reproduces the summary.

```bash
export OMP_PLACES=cores OMP_PROC_BIND=close OMP_DYNAMIC=false
python3 scripts/manual/035_hypotheses.py --cpu
python3 scripts/manual/035_hypotheses.py --cpu --long --until "$DEADLINE"
python3 scripts/manual/036_summary.py logs/036_cpu_9fehexyk logs/036_cpu_diidtns2
```

## Motivation tests 037 and 038

The main question is whether a shared CPU layout still improves several
kernels once work distribution is controlled, and whether that improvement
lasts long enough to repay physical updates.

Experiment 037 reanalyzes 036. On 336 short runs, full degree gives a
geometric mean of 0.915x but pooled elapsed time gives 1.257x. The latter
weights expensive runs more. At phase length six, changing only PageRank
thread count from 1 to 4 to 8 yields mixed speedups of 1.497, 0.921 and
0.773. These numbers include maintenance.

Selecting original or full degree once per run with hindsight gives 1.1365x.
Free selection per phase adds a factor of only 1.0038. Only 9 of 336 runs
gain over 5%. Training on even seeds and testing the reverse starting
phase gives 1.1340x fixed and 1.1373x workload-specific. These are offline
comparisons on the same graphs, excluding training and switching costs.
Both mixes share four serial kernels and one parallel kernel. This narrow
experiment cannot exclude larger effects on other workloads.

Across 56 matched long runs, periodic refresh wins 38 times against full
degree. It saves 9.186 s of maintenance but costs 10.391 s of additional
query time in aggregate. On AskUbuntu it saves 3.467 s for 1.183 s extra
query time. Linux saves 2.115 s for 4.853 s extra. These are timing
differences, not direct measurements of locality.

Experiment 038 measures PageRank only on eight graphs, five snapshots each,
eight OpenMP threads, one warmup and seven samples per condition. It changes
only the neighbor summation loop schedule. Layout construction is excluded.

| Vertex order | Schedule | Mean max/mean edge load | Geomean speedup |
|---|---|---:|---:|
| Original | contiguous | 2.56 | 1.000 |
| Degree | contiguous | 5.98 | 0.762 |
| Original | cyclic blocks of 64 | 1.24 | 1.593 |
| Degree | cyclic blocks of 64 | 2.27 | 1.364 |

Edge load is derived from degrees and assigned iterations, not measured
thread utilization. All PageRank vectors agreed after inverse mapping.
No cache counters were measured. Compare future layouts against scheduling
alone, including edge-balanced partitions, before attributing improvements
to reordering. Repeat on parallel traversal and intersection kernels.

Run scripts/manual/037_motivation.py and scripts/manual/038_schedule.py with
the same OpenMP environment as above. Results are in logs/037_motivation_0sa0gc8v
and logs/038_schedule_e5fpelln.

## Experiment 039 | Motivation checks on multicore CPUs

The following checks precede measurement. The target is evidence for a
mechanism, including counterexamples, rather than a universal speedup.

1. M1. Cross original IDs and descending degree IDs with contiguous vertex
   ranges and contiguous ranges of comparable edge count. Measure maximum
   assigned edges divided by mean edges, plus parallel query time. A drop
   in skew alone cannot establish cache reuse.
2. M2. Compare PageRank, synchronous connected components and SpMV with
   the same topology and schedule. Compare a single layout with separate
   per-kernel choices on later snapshots. Include original IDs. Distinguish
   a free-switching upper bound from a deployable selection rule.
3. M3. Compare a degree permutation held for eight states against rebuilding
   on each identical snapshot. Compare early and late query times relative
   to fresh order. Report setup savings separately from query penalties.
   Retaining a permutation still requires applying it to the new CSR.

### Results of two execution orders

Eight graphs, 24 states each, seeds 39 and 71 randomizing execution order.
Each run has 6,912 timing cells, with one warmup and three measured calls
per cell. The final output per cell passed a SciPy reference comparison.
Graph projections follow 036. One query round uses 20 PageRank iterations,
synchronous minimum-label propagation to convergence, and one unweighted
SpMV. OpenMP thread teams cover all three kernels.

| Threads and partition | Degree max/mean edges | Degree query speedup | Including CSR and sort | Periodic vs fresh total |
|---|---:|---:|---:|---:|
| 4 vertex | 3.51 | 1.080 / 1.088 | 0.303 / 0.301 | 0.953 / 0.954 |
| 4 edge | 1.00 | 1.043 / 1.048 | 0.254 / 0.255 | 0.972 / 0.969 |
| 8 vertex | 5.97 | 0.839 / 0.842 | 0.203 / 0.201 | 1.006 / 1.005 |
| 8 edge | 1.01 | 0.791 / 0.809 | 0.167 / 0.168 | 1.067 / 1.066 |

M1. The imbalance is reproducible. Edge partitioning removes most of the
skew. Speedups compare with the original IDs under the same partition,
so changing ratios alone cannot rank absolute schedule performance.
Edge counts do not measure cache locality, barrier costs or actual utilization.

M2. All 32 graph and execution configurations per seed selected original IDs
on the first 12 states when charged for one physical reorder per round.
At eight threads with edge partitioning the kernel-only geometric mean for
SpMV was 1.028 / 1.121, versus 0.771 / 0.784 for PageRank. Free per-kernel
selection saved less than 1% on average over the best shared order.
An always-skip rule sufficed for the selection test. These data do not
validate a learned selector.

M3. With edge partitioning at four threads, old/fresh query times at ages
1-2 were 1.108 / 1.114, rising to 1.299 / 1.303 at ages 6-7. Five of eight
graphs showed an increase in each run. At eight threads only one did.
Avoid assuming universal monotone degradation. The periodic control
rebuilds CSR every state and only avoids sorting. Python/SciPy conversion
is compared with native C++ execution, so these totals describe this
prototype. Partition setup, graph acquisition, verification, scratch
allocation and external output restoration are excluded.

Use the OpenMP variables above, then run scripts/manual/039_cpu.py with
seed 39 or 71 and scripts/manual/039_summary.py with the resulting folder.
The archived runs are logs/039_cpu_2wyxi3ux and logs/039_cpu_5rdqi2k_.

## Experiment 040 | Layout choice and refresh age

Eight graphs, 32 states, two execution orders and four or eight threads.
Use the same three kernels as 039 with edge-balanced partitions. Stable
counting sort generates descending degree IDs. Native C++ remaps both axes
into reusable CSR buffers in parallel, retaining logical neighbor order.
This differs from 039 which sorted remapped neighbors. Adjacency and output
equivalence were checked. Buffer allocation, partitioning, validation and
external output conversion are excluded. Order generation is timed once
and charged on refresh. Only original order avoids CSR relocation.

One round sums three medians. Reuse and decisions are modeled from measured
costs. The first half selects among original, full, period 4 and period 16
for the second half. Separately, the paid probe uses original, full, full,
original during the first four states and retains full when it saves over
3% on those trials. It charges all four states over the complete sequence.

| Rounds | Full on test half | Selected on test half | Paid probe | Paid excluding AskUbuntu |
|---|---:|---:|---:|---:|
| 1 | 0.780 | 1.113 | 1.068 | 0.991 |
| 4 | 0.863 | 1.129 | 1.091 | 1.004 |
| 16 | 0.886 | 1.140 | 1.093 | 1.003 |
| 64 | 0.892 | 1.141 | 1.095 | 1.005 |

M2. At four rounds 26 of 32 configurations chose original order. Paid
selection is sensitive to one graph. Evidence favors cheap rejection of
unprofitable layouts. No broad gain from probing has been established.

M3. At four rounds the period-16 total speedup versus full is 0.914x.
The old/fresh query-time ratio rises from 1.054 at ages 1-3 to 1.118 at
ages 13-15. AskUbuntu rises from 1.028 to 2.061 while SuperUser falls
from 0.982 to 0.911. Age alone is insufficient. Across configurations
the geometric mean relocation share of full maintenance is 53%.
This tests permutation reuse, not incremental physical edge migration.

Run scripts/manual/040_refresh.py under the same OpenMP settings and
scripts/manual/040_summary.py with logs/040_cpu_su2921h3 as argument.

## Experiment 041 | Predicting layout benefit and degradation

### Design

Twelve CPU graph streams include AS topology, contact networks, trust
networks, messaging and online communities. The 176 main sequences cover
40,984 state visits with 1, 4 and 8 threads. Two seeds randomize order.
States include repeated graphs at different resolutions. Cumulative
prefixes and trailing windows of 10% of total events start halfway through
each stream. AS dates are subsampled. Tied event times are merged.
Each graph has one vote after averaging within graph. All snapshots of
the test graph are withheld from model fitting, including other windows.
The 12 graphs are the independent evaluation units.

The same native implementation as 040 times original IDs, fresh degree
order and degree order reused for 32 steps. Every layout is checked against
the source adjacency. A warmup and five measured calls per kernel give
the timed median. Final vectors are checked across layouts. Modeled totals
use four rounds of the three kernels unless stated otherwise. Each reordered
state pays for physical CSR application, plus sorting when refreshed.
Common ingestion, CSR acquisition, buffer allocation, partition setup,
validation and restoring output IDs are excluded. All graph projections
are simple, undirected and unweighted. Only one CPU host is measured.

### M2

Predict log original time divided by full reorder time with 32 extra trees
of maximum depth nine. Use first-state features for one sequence decision.
The small model uses vertex count, edge count and threads. Additional
features are mean degree, degree coefficient of variation, isolated fraction,
maximum degree share, adjacent degree roughness and two sampled endpoint ID
distance features. Samples cover up to 4,096 evenly spaced CSR entries.

On a second batch of 132 graph, window, seed and thread combinations
(4 and 8 threads), charge one warm inference and initial feature extraction.
No labeled examples of the evaluated graph enter its predictor. Training
is offline. The model does not learn switches during a sequence.

| Policy | All 12 graphs | Excluding AskUbuntu |
|---|---:|---:|
| Always degree | 0.859 | 0.846 |
| Size and threads | 1.070 | 1.056 |
| Additional structural features | 1.083 | 1.057 |
| Best fixed choice in hindsight | 1.108 | 1.083 |

The structure model beats original on four graphs. Resampling graphs
10,000 times with predictions fixed gives a 2.5 to 97.5 percentile interval
of 0.991 to 1.196 for this ratio and 0.980 to 1.049 versus the small model.
This is a sensitivity check, not an independent validation cohort.
The evidence supports screening out harmful orders. The benefit of complex
features over a size baseline is uncertain. At eight threads kernel-only
degree speedups were 0.797 for PR, 0.854 for CC and 1.107 for SpMV.

### M3

Target is the log ratio of query time under retained and fresh order at
the same state. A positive value means slower queries under retained IDs.
Partition each 32-step cycle into four-state bins, omitting age zero. Use
median current-bin features to predict the next bin without crossing a
refresh. This gives 26,910 paired observations. The errors below are
graph-weighted mean absolute log errors. Precision and recall pool samples
for predicting a slowdown above 10%, with 14.1% positive observations.

| Features | Error | Precision | Recall |
|---|---:|---:|---:|
| Age and threads | 0.0988 | 26.7% | 40.7% |
| Plus graph context | 0.0767 | 47.3% | 75.3% |
| Plus degree change and disorder | 0.0533 | 60.4% | 81.8% |
| Plus sampled endpoint span under retained IDs | 0.0528 | 61.8% | 82.0% |

Degree change measures L1 distance from the refresh degree vector divided
by current adjacency length, and the fraction of vertices whose degree
changed. Disorder sums positive degree jumps along the retained order and
normalizes by adjacency length. This captures local reversals of descending
order. Comparing complete edge sets was unnecessary for this predictor.
Within-cycle centering for diagnostic purposes reduces error from 0.0367
for a constant to 0.0279 for the last model. No future averages are fed to
the predictor. The same-bin ablation in ablation.csv is a separate task.

An independent threshold experiment triggers on normalized net degree
change from the last refresh, including the timed scan. Matched seed 113,
22 sequences and two thread counts give the following results. Values
above 1 favor the trigger. Refresh fraction includes initialization.

| Threshold | Refresh fraction | vs full | vs every 4 | vs every 16 |
|---|---:|---:|---:|---:|
| 1% | 71.2% | 0.986 | 0.985 | 0.997 |
| 5% | 47.8% | 0.980 | 0.979 | 0.992 |
| 20% | 11.7% | 0.927 | 0.926 | 0.938 |

Accurate degradation forecasts do not by themselves pay for a refresh.
The learned predictor is evaluated offline. Only the threshold rules have
been used to choose physical layouts during measurements.

### Reproduction

Use the OpenMP environment from 036. Execute 041_features.py with a future
Unix deadline and repeat with --trigger and --sweep, serially. Regenerate
the archived tables with the following commands from the repository root.

```bash
main=logs/041_cpu_xyalsj52
aux=logs/041_cpu_0kpcweci
python3 scripts/manual/041_analysis.py "$main"
python3 scripts/manual/041_checks.py "$main" "$aux"
python3 scripts/manual/041_sensitivity.py "$main" "$aux" logs/041_cpu_z8_2rwty
python3 scripts/manual/041_forward.py "$main"
python3 scripts/manual/041_transfer.py "$main" "$aux"
python3 scripts/manual/041_kernels.py "$main"
python3 scripts/manual/041_confirm.py logs/041_confirm_jhpnxymf
```

Final check with seed 191, no sliding windows, 12 graphs, 4 and 8 threads,
128 requested states (122 available for AS-CAIDA) and 5% threshold:
0.976x against period 4 and 0.975x against full. This run uses the same
bench function with trigger=True. Across main, trigger, sweep and final
check, 298 sequences contain 56,564 state visits. The 8,337,240 measured
kernel calls exclude one warmup per timing cell. These repeated observations
do not increase the number of independent source graphs beyond 12.

## Experiment 042 | Family transfer and timing controls

Reanalyze 041 under five manually grouped holdouts (AS, trust, contact,
Q&A and discussion). The grouping is a sensitivity test on the same 12
graphs. Fit each model without any graph belonging to the target group.
Use scripts/manual/042_generalize.py with the main and auxiliary paths
from 041. Tables are in logs/042_generalize_li2oi7mt.

M2 across 132 configurations with four modeled rounds gives 1.067x for
size and threads and 1.049x for the larger feature set, compared with
1.070x and 1.083x for single-graph holdouts. Only three graph means exceed
one for the family-held-out structure model. The small baseline is essential.

M3 uses 26,910 next-bin predictions. The timing signal is the log change
in retained-layout elapsed time from the start of the same refresh cycle.
It requires no fresh-layout query. Errors are graph-weighted absolute log
errors. Precision and recall pool all bins at a 10% slowdown threshold.

| Input | Error | Precision | Recall |
|---|---:|---:|---:|
| Context and structural drift | 0.0654 | 56.5% | 83.6% |
| Timing signal directly | 0.0455 | 77.3% | 81.5% |
| Context and timing | 0.0399 | 71.4% | 76.3% |
| Context, drift and timing | 0.0390 | 72.2% | 81.1% |
| Last observed old/fresh ratio | 0.0239 | 97.5% | 76.7% |

The last row requires fresh execution and is a diagnostic reference.
Timing is a strong low-cost baseline. Adding drift to a timing model
reduces average error slightly. It remains unclear whether this repays
feature extraction. Forecasts do not measure online refresh savings.

## Experiments 043 and 044 | CPU counters and live decisions

### 043

Twelve graphs, 16 cumulative or native snapshots each, two execution
orders, three thread counts and two partition rules. Compare degree order
with original under the same rule. Generic Linux hardware events are
collected separately from timing, across OpenMP workers for three queries.
Counters include team boundaries and synchronization. The host did not
support the specific LLC load miss event. Neither LLC attribution nor
memory bandwidth can be inferred from generic misses.

| Threads | Partition | Degree/original edge skew | Miss ratio | Query speedup |
|---|---|---:|---:|---:|
| 1 | vertex | 1.000 | 0.841 | 1.640 |
| 4 | vertex | 1.626 | 0.753 | 0.896 |
| 4 | edge | 0.999 | 0.859 | 1.310 |
| 8 | vertex | 2.059 | 0.716 | 0.706 |
| 8 | edge | 0.996 | 0.833 | 1.100 |

Ratios are geometric means over graph and kernel pairs. Fewer misses
coexist with slower execution under vertex partitioning. This supports
jointly evaluating order and thread assignment. The table does not rank
absolute performance between rules.

### 044

Direct wall time covers decision, permutation generation, CSR application,
edge cuts and four successive rounds of PR, CC and SpMV at each state.
Model fitting, common snapshot construction, persistent buffer allocation,
external output mapping and verification are outside the timer. Check
each reordered graph and final vectors against the other policies.
The model uses 041 training examples outside the held-out graph family.
Probe alternates original and degree in two ABBA blocks and requires
3% lower elapsed time for degree. Feedback refreshes after two consecutive
query times above 110% of the first two after refresh, or at age 32.
Combined uses the probe followed by feedback if degree was selected.
All degree policies physically relocate CSR even if the order is reused.

The balanced grid includes 198 sequences with 29,130 state visits,
requested lengths 64, 128 and 256, and seeds 44, 92 and 139. Both 4 and
8 threads are measured per sequence. Ratios are graph-weighted geometric
means relative to original. Native dates and timestamp ties limit lengths.

| Policy | 4 threads | 8 threads | Combined |
|---|---:|---:|---:|
| Full degree | 1.361 | 1.307 | 1.334 |
| Period 4 | 1.317 | 1.274 | 1.295 |
| Period 16 | 1.212 | 1.194 | 1.203 |
| Timing feedback | 1.297 | 1.252 | 1.274 |
| Size and threads | 1.191 | 1.079 | 1.134 |
| Paid probe | 1.361 | 1.297 | 1.329 |
| Probe and feedback | 1.306 | 1.251 | 1.278 |

Full and probe are close. Removing AskUbuntu gives 1.295 and 1.293.
Feedback sorts on 8.77% of states averaged over runs but beats full on
only one graph. This tests a timing rule, not the trained 042 predictor.
The 512-state supplement has 43 completed sequences. The final Linux
window run was incomplete. Overall there are 241 sequences, 50,186 visits
and 9,635,712 timed calls. Overall full and probe are 1.333 and 1.331.
The prior offline protocol measured medians of repeated single kernels.
Do not pool them with direct mixed execution.

Run scripts/manual/043_counters.py and scripts/manual/044_online.py
with the OpenMP settings of 036 and a future --until Unix timestamp for
044. Regenerate archived tables using the following command.

```bash
python3 scripts/manual/044_report.py logs/043_perf_3fiieaeu logs/044_online_d2480is_
```

## Experiment 045 | Baselines and joint partitioning

| Question | Comparisons and status |
|---|---|
| C1 lightweight ordering | Original, degree and local implementations of HubSort, HubCluster and DBG in 045. Random and RCM still need matching parallel runs. |
| C1 stronger locality | [Rabbit Order](https://github.com/araij/rabbit_order), Gorder and Corder via [GraphBrew](https://github.com/UVA-LavaLab/GraphBrew) are pending. Include [FrontOrder](https://github.com/RecoderChris/FrontOrder) for parallel traversal. |
| C2 selection | Always original, always degree, paid trial, size model, family holdout and hindsight bounds across 041 to 045. |
| C3 maintenance | Compare frozen, full, periodic, drift and feedback on one container. Use [BYO](https://github.com/wheatman/BYO) and [Terrace](https://github.com/PASSIONLab/terrace) as container controls. Check [GoGraph](https://doi.org/10.1109/TKDE.2025.3623928) for asynchronous convergence differences. |

The [DBG paper](https://www.pure.ed.ac.uk/ws/portalfiles/portal/114009562/A_Closer_Look_FALDU_DoA150819_AFV.pdf)
motivates eight stable bins with lower boundaries 32, 16, 8, 4, 2, 1,
0.5 and 0 times mean degree. Hub variants group or sort vertices at or
above the mean. These are local adaptations awaiting author-code checks.

12 graphs, 16 states each, two execution orders, 4 and 8 threads. Each
state runs four rounds of PR, CC and SpMV. The denominator includes
ordering, CSR application, partition cuts and queries. Common input
construction, validation, output restoration and buffer preparation are
excluded. The reference keeps original IDs and balances edge counts.
Weighted cuts balance the prefix sum of degree plus four per vertex.
The probe runs original, degree, degree, original with weighted cuts and
retains degree if it saves more than 3% in the trial.

| Policy | Geometric mean speedup | Graphs above 1 |
|---|---:|---:|
| DBG | 0.817 | 2 |
| HubCluster | 0.768 | 1 |
| HubSort | 0.775 | 1 |
| Degree | 1.207 | 7 |
| Original, weighted | 1.226 | 11 |
| Degree, weighted | 1.414 | 9 |
| Probe, weighted | 1.431 | 10 |

The probe adds only about 1.2% over weighted degree. Its advantage needs
replication. Test every order under both schedules before ranking ordering
algorithms. Weight four is a pilot choice. Compare additional weights and
larger dynamic workloads. No incremental physical maintenance is tested here.

Run scripts/manual/045_layout.py with the 036 OpenMP settings, then run
python3 scripts/manual/045_summary.py logs/045_layout_e0073gks for the
archived data.
