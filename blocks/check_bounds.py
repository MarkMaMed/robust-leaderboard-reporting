"""Independently certify the reported independent-set size on all four graphs."""

import argparse
from pathlib import Path
import subprocess

from run import VIEWS, load_gzip, pair_keys, references, save_csv


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--graph-output", type=Path, required=True)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--bound", type=Path, required=True)
    args = parser.parse_args()
    relax = load_gzip(args.bundle / "entrant/relaxed_only_edges.json.gz")
    rows = []
    for tag in VIEWS:
        current = load_gzip(args.graph_output / f"{tag}.json.gz")
        n = len(current["pairs"])
        selected, edges = references(args.bundle, tag, current["names"], current["pairs"], relax)
        selected.insert(1, current["result"])
        edges.insert(1, pair_keys(current["witnesses"]))
        for mode, result, conflicts in zip(("fixed", "exception", "unrestricted", "separate"),
                                           selected, edges):
            chosen = result["chosen"]
            lines = [f"{n} {len(conflicts)} {len(chosen)}"]
            lines += [f"{a} {b}" for a, b in sorted(conflicts)]
            lines += [" ".join(map(str, chosen))]
            process = subprocess.run([str(args.bound.resolve())], input="\n".join(lines),
                                     text=True, check=True, capture_output=True)
            upper, visits = map(int, process.stdout.split())
            row = dict(view=tag, mode=mode, selected=len(chosen), upper=upper, visits=visits)
            if len(chosen) != upper:
                raise ValueError(f"Open independent bound: {row}")
            rows.append(row)
            print(row, flush=True)
    save_csv(args.graph_output / "independent_bounds.csv", rows)


if __name__ == "__main__":
    main()

