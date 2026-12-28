#!/bin/bash
# Download + extract a SUBSET of the official SC'25 SuiteSparse matrices.
#
# Matrix name -> SuiteSparse collection group taken VERBATIM from the official
# reordering-spgemm/data/download_datasets.sh (group 1 / initial_datasets).
# We only select a representative subset for the initial static reproduction.
#
# Output layout matches the SC'25 script convention:
#   $DATA_PATH/<name>/<name>.mtx     (set DATA_PATH=<root>/data/sc25/processed)
#
# Usage: bash scripts/datasets/download_sc25.sh [name1 name2 ...]
#        (no args => downloads the default representative subset)
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
RAW="$ROOT/data/sc25/raw"
PROC="$ROOT/data/sc25/processed"
mkdir -p "$RAW" "$PROC"

# name -> group (SuiteSparse). Mirror of the official download_datasets.sh.
declare -A GROUP=(
  [2cubes_sphere]=Um [cage12]=vanHeukelum [cop20k_A]=Williams [m133-b3]=JGD_Homology
  [mac_econ_fwd500]=Williams [mario002]=GHS_indef [mc2depi]=Williams [poisson3Da]=FEMLAB
  [pwtk]=Boeing [webbase-1M]=Williams [cage15]=vanHeukelum [cant]=Williams
  [conf5_4-8x8-05]=QCD [consph]=Williams [delaunay_n24]=DIMACS10 [filter3D]=Oberwolfach
  [hood]=GHS_psdef [majorbasis]=QLi [mono_500Hz]=FreeFieldTechnologies [offshore]=Um
  [patents_main]=Pajek [pdb1HYS]=Williams [rma10]=Bova [scircuit]=Hamm
  [shipsec1]=DNVS [wb-edu]=Gleich
)

# Default representative subset for the initial reproduction.
DEFAULT=(cage12 cop20k_A scircuit mac_econ_fwd500 webbase-1M)
NAMES=("${@:-}")
if [ -z "${NAMES[0]:-}" ]; then NAMES=("${DEFAULT[@]}"); fi

BASE="https://sparse.tamu.edu/MM"

for name in "${NAMES[@]}"; do
  grp="${GROUP[$name]:-}"
  if [ -z "$grp" ]; then echo "!! unknown group for '$name' (not in official group-1 list); skipping"; continue; fi
  tgz="$RAW/$name.tar.gz"
  mtx="$PROC/$name/$name.mtx"
  if [ -f "$mtx" ]; then echo "== $name: already extracted -> $mtx"; continue; fi
  echo "== $name: downloading $BASE/$grp/$name.tar.gz"
  curl -fsSL "$BASE/$grp/$name.tar.gz" -o "$tgz"
  echo "   extracting -> $PROC/$name/"
  tar -xzf "$tgz" -C "$PROC"      # extracts as <name>/<name>.mtx
  ls -la "$mtx"
done
echo "DONE. Set: export DATA_PATH=$PROC"
