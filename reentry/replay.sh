#!/usr/bin/env bash
set -e -o pipefail
package=$(cd "$(dirname "$0")/.." && pwd)
tables=$(cd "$1" && pwd)
mkdir "$2"
out=$(cd "$2" && pwd)
cp "$package"/reentry/{run.py,verify.py,active_support.cpp} "$out/"
cd "$tables"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
mkdir -p "$out/tmp" "$out/cache" "$out/logs"
export TMPDIR="$out/tmp" XDG_CACHE_HOME="$out/cache"
export MPLCONFIGDIR="$out/cache/mpl" PIP_CACHE_DIR="$out/cache/pip"
export PYTHONPATH="$package/src:$PYTHONPATH"
python3 -u "$out/run.py" >"$out/logs/run.log" 2>&1
export REENTRY_USE_NATIVE=0
if command -v g++ >/dev/null; then
    g++ -O3 -Wall -Wextra -shared -fPIC "$out/active_support.cpp" -o "$out/tmp/active_support.so" >"$out/logs/compile.log" 2>&1
    export REENTRY_USE_NATIVE=1
fi
python3 -u "$out/verify.py" >"$out/logs/verify.log" 2>&1
cat "$out/logs/verify.log"

for f in rosters.csv totals.csv updates.csv views.csv verification.json witnesses.json; do
    cmp "$out/$f" "$package/reentry/$f"
done
