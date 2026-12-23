import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

ROOT = Path("vertices")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("dimensions", nargs="+", type=int)
    parser.add_argument("--partial", action="store_true")
    options = parser.parse_args()
    rows = json.loads((ROOT / "scenarios.json").read_text())
    combined = {}
    complete = True
    for g in options.dimensions:
        expected = {i for i, row in enumerate(rows) if len(row["expected"]["weights"]) == g}
        observed = set()
        groups = Counter()
        maximum = defaultdict(lambda: [0, 0])
        corrections = defaultdict(lambda: [0, 0])
        mismatches = []
        total_tuples = 0
        total_feasible = 0
        for line in (ROOT / f"g{g}.tsv").read_text().splitlines():
            ident, individual, joint, boundaries, tuples, feasible, *indices = map(int, line.split())
            assert ident in expected and ident not in observed
            observed.add(ident)
            row = rows[ident]
            ex = row["expected"]
            groups[(row["kind"], ex["d"], row["space"])] += 1
            if row["kind"] == "primary":
                for cap in range(ex["d"], 3):
                    key = (row["tag"], cap, row["space"])
                    maximum[key] = list(map(max, zip(maximum[key], (individual, joint))))
            else:
                key = row["space"]
                corrections[key] = [corrections[key][0] + individual, corrections[key][1] + joint]
            reconstructed = {tuple(row["directions"][i]) for i in indices}
            if (individual, joint, reconstructed) != (
                ex["individual"], ex["joint"], set(map(tuple, ex["directions"]))
            ):
                mismatches.append(dict(ident=ident, row=row, individual=individual, joint=joint,
                                       reconstructed=sorted(reconstructed)))
            total_tuples += tuples
            total_feasible += feasible
        unanchored_by_space = defaultdict(lambda: [0, 0])
        for (tag, cap, space), (individual, joint) in maximum.items():
            unanchored_by_space[f"{cap}/{space}"][0] += individual
            unanchored_by_space[f"{cap}/{space}"][1] += joint
        missing = len(expected - observed)
        output = dict(dimensions=g, checked=len(observed), missing=missing,
                      mismatches=mismatches, boundary_tuples=total_tuples,
                      feasible_boundary_points=total_feasible,
                      scenario_counts={"/".join(map(str, key)): count for key, count in groups.items()},
                      unanchored_sums=dict(unanchored_by_space), correction_sums=dict(corrections))
        combined[g] = output
        complete &= (not missing or options.partial) and not mismatches
    count_name = "".join(map(str, options.dimensions))
    (ROOT / f"summary_g{count_name}.json").write_text(json.dumps(combined, indent=2) + "\n")
    for output in combined.values():
        print(json.dumps({**output, "mismatches": len(output["mismatches"])}))
    if not complete:
        raise SystemExit(1)


if __name__ == "__main__":
    main()

