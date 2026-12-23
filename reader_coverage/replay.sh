#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
mkdir -p "${1:?Usage: bash replay.sh OUTPUT_DIRECTORY [PUBLIC_CSV_DIRECTORY]}"
out=$(cd "$1" && pwd)
input_source=${2:-}
workers=${WORKERS:-4}
mkdir -p "$out"/{inputs,tmp,cache,results}
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export TMPDIR="$out/tmp" XDG_CACHE_HOME="$out/cache"
python3 - "$here/sources.json" "$out/inputs" "$input_source" <<'PY'
from hashlib import sha256
import json
from pathlib import Path
import sys
from urllib.request import urlopen

manifest, destination = map(Path, sys.argv[1:3])
existing = Path(sys.argv[3]).resolve() if sys.argv[3] else None
for name, spec in json.loads(manifest.read_text()).items():
    local = destination / Path(name).name
    if local.is_file() and sha256(local.read_bytes()).hexdigest() == spec["sha256"]:
        continue
    if existing is not None:
        body = (existing / local.name).read_bytes()
    else:
        with urlopen(spec["url"], timeout=120) as response:
            body = response.read()
    if sha256(body).hexdigest() != spec["sha256"]:
        raise ValueError(f"SHA-256 differs for {local.name}")
    local.write_bytes(body)
PY
bundle="$(cd "$here/.." && pwd)"
graphs="$here/reader-graphs"
python3 "$here/solve.py" --bundle "$bundle" --reader-graphs "$graphs" \
    --output "$out/results" | tee "$out/solve.log"
for filename in totals.csv views.csv; do
    cmp "$here/results/$filename" "$out/results/$filename"
done
mkdir -p "$out/published"
cp "$here/results/"{solutions.json,totals.csv,views.csv} "$out/published/"
python3 "$here/verify.py" --bundle "$bundle" --inputs "$out/inputs" --reader-graphs "$graphs" \
    --results "$out/results" --results "$out/published" --workers "$workers" | tee "$out/verify.log"
