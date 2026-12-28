#!/bin/bash
# Thread scaling: one medium (cop20k_A) + one large (webbase-1M), A x A,
# threads {1,4,8,16,32,64}, both kernels. 1 warm-up + 3 timed runs per cell.
# Explicit-thread invocations preserve the default clustering param (cluster_size=8):
#   RowSpGEMM_hw               text A A 0 <T> 0        (argv5=T threads; argv4/argv6 = ignored placeholders)
#   HierarchicalClusterSpGEMM_hw text A A <pairs> 8 <T> (argv5=8 cluster_size, argv6=T threads)
set -uo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
BIN="$ROOT/clusterwise-spgemm/bin"
export LD_LIBRARY_PATH="$ROOT/clusterwise-spgemm/third_party/oneapi-tbb-2021.11.0/lib/intel64/gcc4.8:${LD_LIBRARY_PATH:-}"
DATA="$ROOT/data/sc25/processed"
PAIRS="$DATA/close_pairs"
OUT="$ROOT/results/baseline_sanity/raw/scaling"
mkdir -p "$OUT"

# Preserve SC'25 affinity; OMP_NUM_THREADS is set per-cell (binary also self-sets).
export OMP_PROC_BIND=spread
export OMP_PLACES=cores

REPS=3
THREADS=(1 4 8 16 32 64)
MATRICES=(cop20k_A webbase-1M)

for m in "${MATRICES[@]}"; do
  A="$DATA/$m/$m.mtx"; P="$PAIRS/$m.mtx"
  [ -f "$A" ] && [ -f "$P" ] || { echo "!! missing inputs for $m"; continue; }
  echo "===== $m ====="
  for T in "${THREADS[@]}"; do
    export OMP_NUM_THREADS=$T
    for r in $(seq 0 $REPS); do
      tag=$(printf "%02d" "$r")
      "$BIN/RowSpGEMM_hw" text "$A" "$A" 0 "$T" 0 \
          > "$OUT/${m}__row__t${T}__run${tag}.out" 2>&1
      "$BIN/HierarchicalClusterSpGEMM_hw" text "$A" "$A" "$P" 8 "$T" \
          > "$OUT/${m}__hier__t${T}__run${tag}.out" 2>&1
    done
    rr=$(grep -h 'computes C = A \* B' $OUT/${m}__row__t${T}__run{01..03}.out  | grep -oE 'in [0-9.]+' | grep -oE '[0-9.]+' | tr '\n' ' ')
    hh=$(grep -h 'computes C = A \* B' $OUT/${m}__hier__t${T}__run{01..03}.out | grep -oE 'in [0-9.]+' | grep -oE '[0-9.]+' | tr '\n' ' ')
    printf "  t=%-2d  row: %-28s hier: %s\n" "$T" "$rr" "$hh"
  done
done
echo "raw scaling outputs -> $OUT"
