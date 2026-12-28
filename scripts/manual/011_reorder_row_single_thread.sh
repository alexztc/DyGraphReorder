#!/usr/bin/env bash
set -Eeuo pipefail
ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd); SRC="$ROOT/logs/007_update_ratio_20261026T001656Z_D8qFmw"; OUT=$(mktemp -d "$ROOT/logs/011_reorder_row_single_thread_$(date -u +%Y%m%dT%H%M%SZ)_XXXXXX"); cp "$ROOT/scripts/manual/011_reorder_row_single_thread.sh" "$OUT/"; exec > >(tee "$OUT/console.log") 2>&1; trap 'rc=$?; echo "exit_code=$rc" > "$OUT/status.txt"; echo "Logs: $OUT"' EXIT
export OMP_NUM_THREADS=1 OMP_PROC_BIND=TRUE OMP_PLACES=cores OMP_DYNAMIC=FALSE
TBB="$ROOT/clusterwise-spgemm/third_party/oneapi-tbb-2021.11.0"; OBJ="$ROOT/clusterwise-spgemm/GTgraph/R-MAT"; cp "$ROOT/scripts/manual/dump_cluster_order.cpp" "$OUT/"
g++ -O3 -std=gnu++17 -fopenmp -mavx2 -Wno-deprecated-declarations -DTBB -DHW_EXE -I"$ROOT/scripts/manual" -I"$TBB/include" -I"$ROOT/clusterwise-spgemm/GTgraph/sprng2.0-lite/include" "$OUT/dump_cluster_order.cpp" -o "$OUT/dump_cluster_order" "$OBJ/graph.o" "$OBJ/utils.o" "$OBJ/init.o" "$OBJ/globals.o" -L"$ROOT/clusterwise-spgemm/GTgraph/sprng2.0-lite/lib" -lsprng -lm -L"$TBB/lib/intel64/gcc4.8" -Wl,-rpath,"$TBB/lib/intel64/gcc4.8" -ltbb -ltbbmalloc
A0="$SRC/full/A0.mtx"; AF="$SRC/full/At.mtx"; "$OUT/dump_cluster_order" "$A0" "$SRC/pairs/A0.pairs" "$OUT/order_A0.txt"; "$OUT/dump_cluster_order" "$AF" "$SRC/pairs/full.pairs" "$OUT/order_Af.txt"
for state in A0 Af; do [[ $state == A0 ]] && M="$A0" O="$OUT/order_A0.txt" || M="$AF" O="$OUT/order_Af.txt"; "$ROOT/clusterwise-spgemm/bin/ReorderedRowSpGEMM_hw" text "$M" "$O" dummy 1 > "$OUT/${state}_reordered_row.log" 2>&1; done
python3 - "$OUT" <<'PY'
import json,re,sys
from pathlib import Path
o=Path(sys.argv[1]); z=[]
for s in ('A0','Af'):
 t=(o/f'{s}_reordered_row.log').read_text(); m=re.search(r'RowSpGEMM with\s+1 threads computes C = A \* B in ([0-9.]+)',t); assert m; z.append({'state':s,'row_reordered_ms':float(m.group(1))})
(o/'summary.json').write_text(json.dumps(z,indent=2)+'\n'); print(json.dumps(z,indent=2))
PY
