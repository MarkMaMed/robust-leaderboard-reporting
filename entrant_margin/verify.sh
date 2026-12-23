#!/usr/bin/env bash
set -euo pipefail

audit=$(cd -- "$(dirname -- "$0")" && pwd)
bundle=$(cd -- "${1:?usage: verify.sh BUNDLE INPUTS [--tags TAG ...]}" && pwd)
inputs=$(cd -- "${2:?pass the pinned input directory}" && pwd)
shift 2

mkdir -p "$audit"/{tmp,cache,logs,results}
export TMPDIR="$audit/tmp" XDG_CACHE_HOME="$audit/cache"
export MPLCONFIGDIR="$XDG_CACHE_HOME/mpl" PIP_CACHE_DIR="$XDG_CACHE_HOME/pip"
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export PYTHONPATH="$bundle/src:$bundle/entrant:${PYTHONPATH:-}"
python3 -u "$audit/verify_graph.py" --bundle "$bundle" --inputs "$inputs" --output "$audit/results" "$@"
if (( $# == 0 )); then
    python3 -u "$audit/verify_fractional.py" --inputs "$inputs" --output "$audit/results"
    python3 -u "$audit/report.py" "$audit/results"
fi

