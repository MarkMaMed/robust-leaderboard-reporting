#!/usr/bin/env bash
set -euo pipefail

audit=$(cd -- "$(dirname -- "$0")" && pwd)
bundle=$(cd -- "${1:?usage: replay.sh BUNDLE INPUTS [--tags TAG ...]}" && pwd)
inputs=$(cd -- "${2:?pass the pinned input directory}" && pwd)
shift 2

mkdir -p "$audit"/{tmp,cache,logs,results}
export TMPDIR="$audit/tmp" XDG_CACHE_HOME="$audit/cache"
export MPLCONFIGDIR="$XDG_CACHE_HOME/mpl" PIP_CACHE_DIR="$XDG_CACHE_HOME/pip"
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export PYTHONPATH="$bundle/src:$bundle/entrant:${PYTHONPATH:-}"
stage=$(mktemp -d "$TMPDIR/stage.XXXXXX")
ln -s "$inputs" "$stage/inputs"
cd -- "$stage"
python3 -u "$audit/sweep.py" --bundle "$bundle" --output "$audit/results" "$@"

