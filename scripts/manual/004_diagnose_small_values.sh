#!/usr/bin/env bash
set -Eeuo pipefail
ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)
SOURCE_RUN=${1:?Usage: bash scripts/manual/004_diagnose_small_values.sh /absolute/path/to/003_run}
OUT=$(mktemp -d "$ROOT/logs/004_small_values_$(date -u +%Y%m%dT%H%M%SZ)_XXXXXX")
cp "$ROOT/scripts/manual/004_diagnose_small_values.sh" "$OUT/"
exec > >(tee "$OUT/console.log") 2>&1
trap 'rc=$?; printf "exit_code=%s\n" "$rc" > "$OUT/status.txt"; echo "Logs: $OUT"' EXIT
export OMP_NUM_THREADS=64 OMP_PROC_BIND=spread OMP_PLACES=cores OMP_DYNAMIC=FALSE
export LD_LIBRARY_PATH="$ROOT/clusterwise-spgemm/third_party/oneapi-tbb-2021.11.0/lib/intel64/gcc4.8${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
python3 "$ROOT/scripts/manual/diagnose_small_values.py" "$OUT" "$SOURCE_RUN"
