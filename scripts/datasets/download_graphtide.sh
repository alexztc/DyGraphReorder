#!/bin/bash
# GraphTide dynamic-graph datasets from HuggingFace (repo is 278 GB total -> fetch
# ONLY specific files via direct resolve URLs; never clone the whole repo).
#
# Formats (from GraphTide docs):
#   signal_graphs/*.bin  : stream of (src, dst, timestamp), each field packed as 5 bytes.
#                          Signal semantics: edges are connection signals, NO explicit removals.
#   update_graphs/*.bin  : native update stream; each edge record carries a LEADING field
#                          marking ADD vs DELETE, then (src, dst, timestamp) 5-byte-packed.
#                          => insertions AND deletions are explicit; DO NOT collapse to static.
#   (Validator in github.com/wheatman/GraphTide supports --check-update-sequence.)
#
# Targets (all reasonably sized): update_graphs/{central-america,australia-oceania}
# are NATIVE update graphs (real evolution); signal_graphs/linux is a signal graph.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
RAW="$ROOT/data/graphtide/raw"; mkdir -p "$RAW/update_graphs" "$RAW/signal_graphs"
BASE="https://huggingface.co/datasets/DynamicGraphsProvider/GraphTide/resolve/main"

# relative-path : approx bytes
FILES=(
  "update_graphs/central-america.bin"
  "update_graphs/australia-oceania.bin"
  "signal_graphs/linux.bin"
)
TARGETS=("${@:-}"); [ -z "${TARGETS[0]:-}" ] && TARGETS=("${FILES[@]}")
for rel in "${TARGETS[@]}"; do
  out="$RAW/$rel"
  if [ -f "$out" ]; then echo "== $rel: present ($(du -h "$out"|cut -f1))"; continue; fi
  echo "== $rel: downloading"
  curl -fsSL "$BASE/$rel" -o "$out"
  echo "   $(du -h "$out"|cut -f1)"
done
echo "DONE. GraphTide raw .bin files under $RAW (native update semantics preserved)."
