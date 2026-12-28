#!/usr/bin/env bash
# TGB (Temporal Graph Benchmark) dynamic link-property datasets.
#
# Official, reproducible method = the `tgb` pip package; datasets auto-download on
# first instantiation. We do NOT construct unofficial URLs (per task instructions).
#
# Targets: tgbl-review (a.k.a. -v2), tgbl-coin (-v2), tgbl-comment.
# NOTE: tgbl-coin / tgbl-comment are CC BY-NC (non-commercial). tgbl-review = Amazon license.
#
# This script only sets up the downloader; it does NOT convert to SC'25 .mtx.
# Run:  bash scripts/datasets/download_tgb.sh
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
DEST="$ROOT/data/tgb/raw"; mkdir -p "$DEST"

if ! python3 -c "import tgb" 2>/dev/null; then
  echo "The 'tgb' package is not installed. Install it (user-level, no sudo) with:"
  echo "    python3 -m pip install --user py-tgb"
  echo "Then re-run this script. (Not auto-installed to keep the step explicit.)"
  exit 0
fi

python3 - "$DEST" <<'PY'
import sys, builtins
# tgb prompts "Will you download the dataset(s) now? (y/N)" via input(); auto-confirm.
builtins.input = lambda *a, **k: "y"
from tgb.linkproppred.dataset import LinkPropPredDataset
root = sys.argv[1]
for name in ["tgbl-review", "tgbl-coin", "tgbl-comment"]:
    print(f"== {name}: downloading into {root} ...", flush=True)
    ds = LinkPropPredDataset(name=name, root=root, preprocess=True)
    d = ds.full_data
    print(f"   events={len(d['sources'])}  src_max={int(d['sources'].max())}  dst_max={int(d['destinations'].max())}", flush=True)
PY
echo "DONE. TGB raw data under $DEST"

# --- Relocate: tgb resolves `root` RELATIVE TO ITS PACKAGE DIR, so data actually
# lands under <site-packages>/tgb/<abs-root>. Move it to $DEST and clean the stray tree.
STRAY="$(python3 -c 'import tgb,os;print(os.path.dirname(tgb.__file__))')$DEST"
if [ -d "$STRAY" ]; then
  echo "relocating from tgb package dir -> $DEST"
  for d in tgbl_review tgbl_coin tgbl_comment; do
    [ -d "$STRAY/$d" ] && mv -f "$STRAY/$d" "$DEST/"
  done
  # remove the stray nested "<pkg>/Users/..." tree
  pkgdir="$(python3 -c 'import tgb,os;print(os.path.dirname(tgb.__file__))')"
  first="$(echo "$DEST" | cut -d/ -f2)"      # e.g. "Users"
  rm -rf "${pkgdir:?}/${first:?}"
fi
# Optional: drop redundant source .zip archives (edgelists are already extracted).
find "$DEST" -name "*.zip" -delete
echo "Final TGB layout under $DEST:"; du -sh "$DEST"/* 2>/dev/null
