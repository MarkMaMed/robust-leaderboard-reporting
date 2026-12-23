#!/usr/bin/env bash
set -euo pipefail
audit_dir=$(cd -- "$(dirname -- "$0")" && pwd)
bundle=$(cd -- "${1:-$audit_dir/..}" && pwd)
mkdir -p "$audit_dir"/{tmp,cache}
export TMPDIR="$audit_dir/tmp"
export XDG_CACHE_HOME="$audit_dir/cache"
export MPLCONFIGDIR="$XDG_CACHE_HOME/mpl"
export PIP_CACHE_DIR="$XDG_CACHE_HOME/pip"
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
c++ -std=c++17 -O3 -Wall -Wextra -I "$bundle/list_verifier" \
    "$audit_dir/strict_boundaries.cpp" -o "$TMPDIR/strict_boundaries"
args=(--bundle "$bundle" --output "$audit_dir" --binary "$TMPDIR/strict_boundaries")
if [[ $# -ge 2 ]]; then
    args+=(--inputs "$2")
fi
python3 -u "$audit_dir/run.py" "${args[@]}"

