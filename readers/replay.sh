#!/usr/bin/env bash
set -euo pipefail
bundle=$(cd "$1" && pwd)
inputs=$(cd "$2" && pwd)
mkdir -p "$3"
out=$(cd "$3" && pwd)
mkdir -p "$out"/{tmp,cache}
export TMPDIR="$out/tmp" XDG_CACHE_HOME="$out/cache" MPLCONFIGDIR="$out/cache/mpl"
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
for x in templates/independent blocks/bound
do
    "${CXX:-g++}" -O3 -std=c++17 "$bundle/$x.cpp" -o "$out/${x#*/}"
done
flags=(--bundle "$bundle" --inputs "$inputs" --output "$out" --workers "${4:-4}")
python3 "$bundle/readers/readers.py" "${flags[@]}"
python3 "$bundle/readers/verify.py" "${flags[@]}"
for x in totals views
do
    cmp "$bundle/readers/$x.csv" "$out/$x.csv"
done

