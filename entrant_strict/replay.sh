#!/usr/bin/env bash
set -euo pipefail

audit_dir=$(cd -- "$(dirname -- "$0")" && pwd)
bundle=$(cd -- "${1:-$audit_dir/..}" && pwd)
inputs=$(cd -- "${2:-$bundle/replay-full/inputs}" && pwd)
shift "$(($# >= 2 ? 2 : $#))"

mkdir -p "$audit_dir"/{tmp,cache,results}
stage=$(mktemp -d "$audit_dir/tmp/replay.XXXXXX")
ln -s "$bundle" "$stage/bundle"
ln -s "$inputs" "$stage/inputs"
export TMPDIR="$audit_dir/tmp" XDG_CACHE_HOME="$audit_dir/cache"
export MPLCONFIGDIR="$XDG_CACHE_HOME/mpl" PIP_CACHE_DIR="$XDG_CACHE_HOME/pip"
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export PYTHONPATH="$bundle/src${PYTHONPATH:+:$PYTHONPATH}"
export ENTRANT_STRICT_OUTPUT="$audit_dir/results"
cd -- "$stage"
python3 -u "$audit_dir/run.py" "$@"
python3 -u "$audit_dir/verify.py" "$@"
python3 -u "$audit_dir/relax.py" "$@"
if (( $# == 0 )); then
    python3 -u "$audit_dir/compare.py" "$bundle/entrant" "$ENTRANT_STRICT_OUTPUT"
fi
