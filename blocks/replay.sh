#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 2 || $# -gt 3 ]]; then
    echo "usage: bash replay.sh ARTIFACT_ROOT RAW_INPUT_DIRECTORY [OUTPUT_DIRECTORY]" >&2
    exit 2
fi

here="$(cd "$(dirname "$0")" && pwd)"
bundle="$(cd "$1" && pwd)"
inputs="$(cd "$2" && pwd)"
output="${3:-$here/replayed}"
mkdir -p "$output"/{tmp,cache}
output="$(cd "$output" && pwd)"

export TMPDIR="$output/tmp"
export XDG_CACHE_HOME="$output/cache"
export MPLCONFIGDIR="$output/cache/mpl"
export PIP_CACHE_DIR="$output/cache/pip"
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1

cxx="${CXX:-g++}"
"$cxx" -O3 -std=c++17 "$here/graph.cpp" -o "$output/graph"
"$cxx" -O3 -std=c++17 "$bundle/templates/independent.cpp" -o "$output/independent"
"$cxx" -O3 -std=c++17 "$here/bound.cpp" -o "$output/bound"
python3 "$here/run.py" --inputs "$inputs" --bundle "$bundle" --graph "$output/graph" \
    --solver "$output/independent" --output "$output" --verify
python3 "$here/check_bounds.py" --graph-output "$output" --bundle "$bundle" --bound "$output/bound"

