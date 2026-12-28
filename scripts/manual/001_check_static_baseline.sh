#!/usr/bin/env bash
  set -Eeuo pipefail

  ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
  cd "$ROOT"
  mkdir -p logs
  OUT=$(mktemp -d "$ROOT/logs/001_static_$(date -u +%Y%m%dT%H%M%SZ)_XXXXXX")
  cp "${BASH_SOURCE[0]}" "$OUT/script.sh"

  finish() {
      rc=$?
      printf 'exit_code=%s\n' "$rc" > "$OUT/status.txt"
      printf '\n日志目录：%s\n' "$OUT"
  }
  trap finish EXIT
  exec > >(tee "$OUT/console.log") 2>&1
  echo "日志目录：$OUT"

  export OMP_NUM_THREADS=64
  export OMP_PROC_BIND=spread
  export OMP_PLACES=cores
  export OMP_DYNAMIC=FALSE
  export LD_LIBRARY_PATH="$ROOT/clusterwise-spgemm/third_party/oneapi-tbb-2021.11.0/lib/intel64/
  gcc4.8${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

  A="$ROOT/data/snap/static/sx-askubuntu/sx-askubuntu.mtx"
  BIN="$ROOT/clusterwise-spgemm/bin/RowSpGEMM_hw"

  test -s "$A" || { echo "找不到矩阵：$A"; exit 1; }
  test -x "$BIN" || { echo "找不到可执行程序：$BIN"; exit 1; }
  command -v timeout >/dev/null

  {
      date -u
      hostname
      uname -a
      echo "OMP_NUM_THREADS=$OMP_NUM_THREADS"
      echo "OMP_PROC_BIND=$OMP_PROC_BIND"
      echo "OMP_PLACES=$OMP_PLACES"
      echo "OMP_DYNAMIC=$OMP_DYNAMIC"
      echo "timeout=300s; address-space limit=64GiB"
      lscpu || true
      git -C clusterwise-spgemm rev-parse HEAD || true
      git -C clusterwise-spgemm status --short || true
  } > "$OUT/environment.txt" 2>&1
  sha256sum "$A" "$BIN" "$OUT/script.sh" > "$OUT/inputs.sha256"

  for RUN in 0 1 2 3 4 5; do
      echo "运行 run$RUN（run0 为预热）"
      printf 'run=%s ' "$RUN" >> "$OUT/commands.txt"
      printf '%q ' timeout 300 "$BIN" text "$A" "$A" >> "$OUT/commands.txt"
      printf '\n' >> "$OUT/commands.txt"

      if (
          ulimit -v 67108864
          timeout 300 "$BIN" text "$A" "$A"
      ) > "$OUT/run${RUN}.log" 2>&1; then
          echo "run=$RUN exit_code=0" >> "$OUT/commands.txt"
      else
          rc=$?
          echo "run=$RUN exit_code=$rc" >> "$OUT/commands.txt"
          tail -n 30 "$OUT/run${RUN}.log"
          exit "$rc"
      fi
  done

  grep -H 'computes C = A \* B' "$OUT"/run[1-5].log \
      | tee "$OUT/timings.txt"
  echo "静态执行检查结束；这不是动态实验或数值正确性验证。"
