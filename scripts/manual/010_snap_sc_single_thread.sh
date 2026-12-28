#!/usr/bin/env bash
set -Eeuo pipefail
ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)
SRC="$ROOT/logs/007_update_ratio_20261026T001656Z_D8qFmw"
OUT=$(mktemp -d "$ROOT/logs/010_snap_sc_single_thread_$(date -u +%Y%m%dT%H%M%SZ)_XXXXXX")
cp "$ROOT/scripts/manual/010_snap_sc_single_thread.sh" "$OUT/"
exec > >(tee "$OUT/console.log") 2>&1
trap 'rc=$?; echo "exit_code=$rc" > "$OUT/status.txt"; echo "Logs: $OUT"' EXIT
export OMP_NUM_THREADS=1 OMP_PROC_BIND=TRUE OMP_PLACES=cores OMP_DYNAMIC=FALSE
cp "$SRC/dynamic_point" "$OUT/dynamic_point"
A0="$SRC/full/A0.mtx"; AF="$SRC/full/At.mtx"; P0="$SRC/pairs/A0.pairs"; PF="$SRC/pairs/full.pairs"
sha256sum "$A0" "$AF" "$P0" "$PF" "$OUT/dynamic_point" > "$OUT/hashes.txt"
for rep in 0 1 2; do
  "$OUT/dynamic_point" "$A0" "$A0" "$P0" "$P0" "$rep" 1 > "$OUT/A0_r${rep}.log" 2>&1
  "$OUT/dynamic_point" "$A0" "$AF" "$P0" "$PF" "$rep" 1 > "$OUT/Af_r${rep}.log" 2>&1
done
python3 "$ROOT/scripts/manual/010_check_single_thread.py" "$OUT"
