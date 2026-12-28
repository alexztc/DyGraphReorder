#!/bin/bash
# Download SNAP temporal interaction datasets (raw only; NO temporal->graph conversion).
# Format (validated): "SRC DST UNIX_TIMESTAMP", whitespace-separated, one interaction/line.
# Directed interaction events; duplicates (repeated SRC,DST at different times) DO exist.
#
# Usage: bash scripts/datasets/download_snap.sh [name ...]
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
RAW="$ROOT/data/snap/raw"; mkdir -p "$RAW"

# name : approx events (static edges) — see data/dataset_manifest.csv for full metadata
DEFAULT=(sx-superuser sx-askubuntu wiki-talk-temporal)   # small/medium; validated
# sx-stackoverflow (~63.5M events, large) is intentionally NOT in the default set.

NAMES=("${@:-}"); [ -z "${NAMES[0]:-}" ] && NAMES=("${DEFAULT[@]}")
for n in "${NAMES[@]}"; do
  out="$RAW/$n.txt.gz"
  if [ -f "$out" ]; then echo "== $n: present ($(du -h "$out"|cut -f1))"; continue; fi
  echo "== $n: downloading"
  curl -fsSL "https://snap.stanford.edu/data/$n.txt.gz" -o "$out"
  echo "   $(du -h "$out"|cut -f1), $(zcat "$out"|wc -l) events"
done
echo "DONE. Raw SNAP files in $RAW (kept gzipped; format: SRC DST UNIX_TS)."
