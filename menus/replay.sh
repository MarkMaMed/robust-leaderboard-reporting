#!/usr/bin/env bash
set -euo pipefail
if [[ $# -lt 1 || $# -gt 3 ]]; then echo 'bash menus/replay.sh INPUTS [NEW_OUTPUT] [WORKERS]' >&2; exit 2; fi
cd "$(dirname "$0")/.."
inputs=$(cd "$1" && pwd)
out=${2:-replay-menus}
mkdir "$out"
out=$(cd "$out" && pwd)
mkdir "$out/tmp"
export TMPDIR="$out/tmp" XDG_CACHE_HOME="$out/tmp" PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
g++ -O3 -std=c++17 blocks/graph.cpp -o "$out/graph"
g++ -O3 -std=c++17 templates/independent.cpp -o "$out/independent"
python3 menus/two_readers.py
python3 menus/bridge.py
python3 menus/replay.py "$inputs" "$out" --workers "${3:-3}"
cmp "$out/views.csv" menus/views.csv
cmp "$out/restore.csv" menus/restore.csv
python3 menus/independent.py --inputs "$inputs" --tables menus --certificates "$out" --workdir "$out/tmp" --verify-all-exceptions
echo menus_verified
