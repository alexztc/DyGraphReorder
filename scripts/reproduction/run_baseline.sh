#!/bin/bash
# SC'25 static baseline reproduction: RowSpGEMM vs HierarchicalClusterSpGEMM (A x A).
#
# Mirrors the official SC'25 scripts:
#   - OMP_PROC_BIND=spread, OMP_PLACES=cores      (from scripts/rowwise/*.sh)
#   - candidate top-k = 7                          (from scripts/h_clusterwise/1_generate_close_pairs.sh)
#   - HierarchicalClusterSpGEMM args: text A A <pairs>   (from 2_hierarchical_spgemm.sh)
#   - binaries self-run thread counts {32,64} (HW build); we report the 64-thread line.
# Each kernel internally averages over ITERS=10 iterations.
#
# Saves ALL raw stdout+stderr under results/sc25_reproduction/raw/.
set -uo pipefail

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
BIN="$ROOT/clusterwise-spgemm/bin"
# Fallback so the vendored oneTBB libs resolve even if the rpath is relative.
export LD_LIBRARY_PATH="$ROOT/clusterwise-spgemm/third_party/oneapi-tbb-2021.11.0/lib/intel64/gcc4.8:${LD_LIBRARY_PATH:-}"
export DATA_PATH="$ROOT/data/sc25/processed"
export CLOSE_PAIR_DATA_PATH="$ROOT/data/sc25/processed/close_pairs"
RAW="$ROOT/results/sc25_reproduction/raw"
mkdir -p "$CLOSE_PAIR_DATA_PATH" "$RAW"

# OMP settings copied from the official SC'25 scripts.
export OMP_PROC_BIND=spread
export OMP_PLACES=cores
export OMP_NUM_THREADS=64      # paper used 64 threads; binaries also set this internally

TOPK=7
MATRICES=("${@:-}")
if [ -z "${MATRICES[0]:-}" ]; then MATRICES=(cage12 cop20k_A scircuit mac_econ_fwd500 webbase-1M); fi

for m in "${MATRICES[@]}"; do
  A="$DATA_PATH/$m/$m.mtx"
  P="$CLOSE_PAIR_DATA_PATH/$m.mtx"
  if [ ! -f "$A" ]; then echo "!! missing matrix $A; skipping"; continue; fi
  echo "############################## $m ##############################"

  echo ">> [1/3] GenerateCandidatePairs (top-k=$TOPK, save)"
  "$BIN/GenerateCandidatePairs_hw" text "$A" "$A" "$TOPK" -s \
      > "$RAW/${m}.candpairs.out" 2>&1
  grep -E "done C = A \* A_T|topk_outfile" "$RAW/${m}.candpairs.out" || true

  echo ">> [2/3] RowSpGEMM (A x A)"
  "$BIN/RowSpGEMM_hw" text "$A" "$A" \
      > "$RAW/${m}.row.out" 2>&1
  grep -E "computes C = A \* B" "$RAW/${m}.row.out" | tail -1 || true

  echo ">> [3/3] HierarchicalClusterSpGEMM (A x A, pairs=$P)"
  "$BIN/HierarchicalClusterSpGEMM_hw" text "$A" "$A" "$P" \
      > "$RAW/${m}.hier.out" 2>&1
  grep -E "computes C = A \* B" "$RAW/${m}.hier.out" | tail -1 || true
  echo ""
done
echo "RAW outputs in: $RAW"
