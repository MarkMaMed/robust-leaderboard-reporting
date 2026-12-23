#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
inputs=$(cd "$1" && pwd)
mkdir "$2"
out=$(cd "$2" && pwd)
mkdir "$out/tmp"
export TMPDIR="$out/tmp" XDG_CACHE_HOME="$out/tmp" OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
python3 menus/one_score/tight.py --max-r 64 --write "$out/tight.json"
cmp menus/one_score/tight.json "$out/tight.json"
python3 menus/one_score/tight.py --max-r 6 --csv "$out/scores.csv"
cmp menus/one_score/score_table_r6.csv "$out/scores.csv"
python3 menus/one_score/check_tight.py "$out/scores.csv"
python3 menus/three/verify.py --exhaustive
python3 menus/three/test_verify.py
python3 deficit/pairwise.py "$inputs" |cmp - deficit/pairwise.csv
python3 deficit/per/run.py --bundle . --inputs "$inputs" --work deficit/per/results --verify
python3 deficit/check_upper.py "$inputs" deficit/extended.json |cmp - deficit/extended.csv
python3 deficit/check_upper.py "$inputs" deficit/bounds.json |cmp - deficit/summary.csv
python3 deficit/check_upper.py "$inputs" deficit/fixed.json fixed |cmp - deficit/fixed.csv
python3 deficit/check_across.py --bundle . --inputs "$inputs" --certificates deficit/fixed --supplemental deficit/split.json
python3 deficit/check_per.py --bundle . --inputs "$inputs" --lists deficit/fixed --work "$out/part" --optimal
python3 deficit/totals.py --verified "$out/part/summary.csv"
echo expanded_passed
