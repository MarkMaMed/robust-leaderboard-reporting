#!/usr/bin/env bash
# From the artifact root. Use a fresh output directory.
set -euo pipefail
inputs=$(cd "$1" && pwd)
work=${2:-replay-extensions}
mkdir "$work"
work=$(cd "$work" && pwd)
mkdir "$work/tmp"
export TMPDIR="$work/tmp" XDG_CACHE_HOME="$work/tmp" OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
python3 menus/coupling/verify.py --verify menus/coupling/certificate.json
python3 menus/check_budget.py "$inputs" | cmp - menus/budget_summary.csv
python3 screen/cut_only/cuts.py --bundle . --verify screen/cut_only/certificate.json
python3 screen/drift/verify.py --bundle . --output "$work/drift"
for f in cuts.csv audit.json;do cmp screen/drift/"$f" "$work/drift/$f";done
python3 screen/bounds/test_check.py
python3 screen/bounds/check.py --bundle . --results screen/bounds/certificates
python3 screen/bounds/solve.py "$work/bounds"
python3 screen/bounds/check.py --bundle . --results "$work/bounds"
python3 menus/near/replay.py --bundle . --inputs "$inputs" --output "$work/near" --workers 2
for f in totals.csv views.csv;do cmp menus/near/results/"$f" "$work/near/$f";done
python3 menus/near/replay.py --bundle . --inputs "$inputs" --output "$work/near" --workers 2 --verify
echo extensions_passed
