#!/usr/bin/env bash
# Verify the archived selection results using existing public inputs and replayed graphs.
set -euo pipefail

if (( $# > 4 )); then
    echo "Usage: bash selection/replay.sh [inputs [graphs [work [workers]]]]" >&2
    exit 2
fi
here=$(cd -- "$(dirname -- "$0")" && pwd)
bundle=$(dirname -- "$here")
inputs=${1:-"$bundle/replay-full/inputs"}
graphs=${2:-"$bundle/replay-correlated"}
work=${3:-"$bundle/replay-selection"}
workers=${4:-4}
if [[ ! -d "$inputs" || ! -f "$graphs/all.csv" || ! -f "$graphs/held.csv" ]]; then
    echo "The raw performance CSVs and the correlated graph replay are required. See selection/README.md." >&2
    exit 2
fi
if [[ ! "$workers" =~ ^[1-9][0-9]*$ ]]; then
    echo "workers must be a positive integer." >&2
    exit 2
fi
if [[ -e "$work" ]]; then
    echo "Use a new output directory: $work" >&2
    exit 2
fi
mkdir -p -- "$work/independent"

export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
unset PYTHONOPTIMIZE

python3 -B "$here/toy/verify.py" --output "$work/toy-certificate.json"
cmp "$here/toy/certificate.json" "$work/toy-certificate.json"

python3 -B "$here/selection.py" --bundle "$bundle" --inputs "$inputs" \
    --graphs "$graphs" --output "$work/secondary.csv" --workers "$workers"
cmp "$here/secondary.csv" "$work/secondary.csv"

python3 -B "$here/independent/equal_weight.py" --bundle "$bundle" --inputs "$inputs" \
    --graphs "$graphs" --work "$work/independent" --workers "$workers"
cmp "$here/independent/trials.csv" "$work/independent/trials.csv"
cmp "$here/independent/summary.csv" "$work/independent/summary.csv"

python3 -B "$here/coverage_counts.py" --bundle "$bundle" --inputs "$inputs" \
    --graphs "$graphs" --output "$work/coverage_counts.csv"
cmp "$here/coverage_counts.csv" "$work/coverage_counts.csv"

python3 -B "$here/full/coverage.py" --bundle "$bundle" --inputs "$inputs" \
    --graphs "$graphs" --work "$here/full" --verify --workers "$workers"
python3 -B "$here/compare.py" "$work"
echo "Verified the toy certificate, held-out selection counts, and all 48 full-table coverage results."
