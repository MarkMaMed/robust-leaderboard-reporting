#!/usr/bin/env bash
set -eu -o pipefail
cd "$(dirname "$0")"
inputs=$(cd "$1" && pwd)
mkdir "$2"
out=$(cd "$2" && pwd)
workers=${3:-3}
mkdir "$out/tmp" "$out/sensitivity"
export TMPDIR="$out/tmp" XDG_CACHE_HOME="$out/tmp" PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python3 menus/star/verify.py
python3 menus/star/test_verify.py
python3 menus/star/alternate/verify.py --verify menus/star/alternate/certificate.json
python3 menus/star/limits/verify.py --verify menus/star/limits/certificate.json
python3 screen/cut_grid.py
python3 screen/cut_grid.py --generate --out "$out/ordinal"
python3 overlap/test_overlap.py
python3 overlap/check.py --bundle . --output "$out/overlap" --workers "$workers"
for f in totals.csv views.csv; do cmp overlap/results/$f "$out/overlap/$f"; done
g++ -O3 -std=c++17 blocks/bound.cpp -o "$out/sensitivity/bound"
g++ -O3 -std=c++17 templates/independent.cpp -o "$out/sensitivity/independent"
python3 sensitivity/test_level.py
python3 sensitivity/compute.py --bundle . --inputs "$inputs" --output "$out/sensitivity" --workers "$workers"
for f in totals.csv views.csv; do cmp sensitivity/results/$f "$out/sensitivity/$f"; done
for certificates in sensitivity/results "$out/sensitivity"; do
    python3 sensitivity/check.py --bundle . --inputs "$inputs" --certificates "$certificates" --workers "$workers"
done
echo followup_passed
