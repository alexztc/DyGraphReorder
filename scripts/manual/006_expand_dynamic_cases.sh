#!/usr/bin/env bash
set -Eeuo pipefail
ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)
mkdir -p "$ROOT/logs"
OUT=$(mktemp -d "$ROOT/logs/006_dynamic_cases_$(date -u +%Y%m%dT%H%M%SZ)_XXXXXX")
cp "$ROOT/scripts/manual/006_expand_dynamic_cases.sh" "$OUT/"
exec > >(tee "$OUT/console.log") 2>&1
trap 'rc=$?; printf "exit_code=%s\n" "$rc" > "$OUT/status.txt"; echo "Logs: $OUT"' EXIT
export OMP_NUM_THREADS=64 OMP_PROC_BIND=spread OMP_PLACES=cores OMP_DYNAMIC=FALSE
export LD_LIBRARY_PATH="$ROOT/clusterwise-spgemm/third_party/oneapi-tbb-2021.11.0/lib/intel64/gcc4.8${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
echo "Logs: $OUT"
python3 "$ROOT/scripts/manual/expand_dynamic_cases.py" "$OUT"
