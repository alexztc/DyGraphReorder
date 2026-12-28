#!/bin/bash
# Baseline sanity: RowSpGEMM vs HierarchicalClusterSpGEMM, A x A, 64 threads.
# 1 discarded warm-up run + 10 timed runs per (matrix, kernel). Every run's full
# stdout+stderr is saved. Uses the DEFAULT SC'25 invocation (no changed params):
#   RowSpGEMM_hw               text A A            -> tnums={64}
#   HierarchicalClusterSpGEMM_hw text A A <pairs>  -> cluster_size=8, tnums={64}
# Candidate pairs are the pre-existing ones under data/sc25/processed/close_pairs/
# (top-k=7), i.e. the clustering pipeline/params are unchanged.
set -uo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
BIN="$ROOT/clusterwise-spgemm/bin"
export LD_LIBRARY_PATH="$ROOT/clusterwise-spgemm/third_party/oneapi-tbb-2021.11.0/lib/intel64/gcc4.8:${LD_LIBRARY_PATH:-}"
DATA="$ROOT/data/sc25/processed"
PAIRS="$DATA/close_pairs"
OUT="$ROOT/results/baseline_sanity/raw/baseline"
mkdir -p "$OUT"

# OMP affinity from the official SC'25 scripts.
export OMP_PROC_BIND=spread
export OMP_PLACES=cores
export OMP_NUM_THREADS=64

REPS=10
MATRICES=(cage12 cop20k_A scircuit mac_econ_fwd500 webbase-1M)

for m in "${MATRICES[@]}"; do
  A="$DATA/$m/$m.mtx"; P="$PAIRS/$m.mtx"
  [ -f "$A" ] || { echo "!! missing $A"; continue; }
  [ -f "$P" ] || { echo "!! missing pairs $P"; continue; }
  echo "===== $m ====="
  # ---- RowSpGEMM: warmup (run00) + REPS ----
  for r in $(seq 0 $REPS); do
    tag=$(printf "%02d" "$r")
    "$BIN/RowSpGEMM_hw" text "$A" "$A" > "$OUT/${m}__row__t64__run${tag}.out" 2>&1
  done
  # ---- HierarchicalClusterSpGEMM: warmup (run00) + REPS ----
  for r in $(seq 0 $REPS); do
    tag=$(printf "%02d" "$r")
    "$BIN/HierarchicalClusterSpGEMM_hw" text "$A" "$A" "$P" > "$OUT/${m}__hier__t64__run${tag}.out" 2>&1
  done
  echo "  row: $(grep -h 'computes C = A \* B' $OUT/${m}__row__t64__run{01..10}.out | grep -oE 'in [0-9.]+ ' | grep -oE '[0-9.]+' | tr '\n' ' ')"
  echo "  hier:$(grep -h 'computes C = A \* B' $OUT/${m}__hier__t64__run{01..10}.out | grep -oE 'in [0-9.]+ ' | grep -oE '[0-9.]+' | tr '\n' ' ')"
done
echo "raw baseline outputs -> $OUT"
