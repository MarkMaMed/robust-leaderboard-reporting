#!/usr/bin/env bash
set -euo pipefail

audit_dir=$(cd -- "$(dirname -- "$0")" && pwd)
bundle=$(cd -- "${1:-$audit_dir/..}" && pwd)
inputs=$(cd -- "${2:-$audit_dir/../replay-full/inputs}" && pwd)
output=${3:-$audit_dir/replayed}
mkdir -p "$output"/{tmp,cache}
output=$(cd -- "$output" && pwd)
export TMPDIR="$output/tmp" XDG_CACHE_HOME="$output/cache"
export MPLCONFIGDIR="$XDG_CACHE_HOME/mpl" PIP_CACHE_DIR="$XDG_CACHE_HOME/pip"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$bundle/src${PYTHONPATH:+:$PYTHONPATH}"

c++ -std=c++17 -O3 -Wall -Wextra "$bundle/list_verifier/boundaries.cpp" -o "$TMPDIR/boundaries"
python3 -u "$audit_dir/optimize.py" --results "$bundle/results" --output "$output" | tee "$output/optimize.log"
python3 -u "$audit_dir/verify.py" --inputs "$inputs" --results "$bundle/results" \
    --solutions "$output/solutions.json" --binary "$TMPDIR/boundaries" --proof "$output/proof.json" \
    | tee "$output/verify.log"

