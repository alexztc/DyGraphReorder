#!/usr/bin/env bash
set -Eeuo pipefail
ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)
SRC="$ROOT/logs/007_update_ratio_20261026T001656Z_D8qFmw"
OUT=$(mktemp -d "$ROOT/logs/009_snap_sc_square_$(date -u +%Y%m%dT%H%M%SZ)_XXXXXX")
cp "$ROOT/scripts/manual/009_snap_sc_square.sh" "$OUT/"
exec > >(tee "$OUT/console.log") 2>&1
trap 'rc=$?; echo "exit_code=$rc" > "$OUT/status.txt"; echo "Logs: $OUT"' EXIT
export OMP_NUM_THREADS=64 OMP_PROC_BIND=spread OMP_PLACES=cores OMP_DYNAMIC=FALSE
export LD_LIBRARY_PATH="$ROOT/clusterwise-spgemm/third_party/oneapi-tbb-2021.11.0/lib/intel64/gcc4.8${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
cp "$SRC/dynamic_point" "$OUT/dynamic_point"
cp "$SRC/candidates" "$OUT/candidates"
A0="$SRC/full/A0.mtx"; AF="$SRC/full/At.mtx"; P0="$SRC/pairs/A0.pairs"; PF="$SRC/pairs/full.pairs"
sha256sum "$A0" "$AF" "$P0" "$PF" "$OUT/dynamic_point" "$OUT/candidates" > "$OUT/hashes.txt"
for rep in 0 1 2; do
  OMP_NUM_THREADS=64 "$OUT/dynamic_point" "$A0" "$A0" "$P0" "$P0" "$rep" 64 > "$OUT/A0_r${rep}.log" 2>&1
  OMP_NUM_THREADS=64 "$OUT/dynamic_point" "$A0" "$AF" "$P0" "$PF" "$rep" 64 > "$OUT/Af_r${rep}.log" 2>&1
done
python3 "$ROOT/scripts/manual/009_check_square.py" "$OUT"
