"""Check the sample, exact discrepancy ledger, and the two worked examples."""

from argparse import ArgumentParser
from collections import Counter
from csv import DictReader
from fractions import Fraction
from functools import lru_cache
from gzip import open as gzopen
from itertools import product
from json import load
from pathlib import Path
import sys

import pandas as pd

from run import VIEWS, axes, dot, require, transform


def derived_frontier(rank):
    """Enumerate strict inserts between each pair of consecutive rank levels."""
    result = []
    for ordered in zip(*rank):
        distinct = sorted(set(ordered))
        thresholds = [2 * distinct[0] - 1] + [2 * level + 1 for level in distinct]
        effects = set()
        for cut in thresholds:
            a, b, c, d = [int(cut < 2 * endpoint) for endpoint in ordered]
            effects.add((b - a, d - c))
        result.append(sorted(pair for pair in effects if not any(
            alternate[0] <= pair[0] and alternate[1] <= pair[1]
            for alternate in effects - {pair}
        )))
    return result


def witness(row):
    a, b, c, d = row["ranks"]
    first = tuple(y - x for x, y in zip(a, b))
    second = tuple(y - x for x, y in zip(c, d))
    require([list(first), list(second)] == row["old_gaps"], "Incorrect original gap")
    frontier = derived_frontier(row["ranks"])
    require([[list(v) for v in points] for points in frontier] == row["minimal_cut_effects"],
            "Incorrect legal cut frontier")
    w = row["homogeneous_weights"]
    g = len(first)
    require(len(w) == g and min(w) >= 0 and sum(w) > 0, "Invalid weight vector")
    require(row["space"] == "simplex" or 4 * g * min(w) >= 3 * sum(w),
            "Weight vector does not meet the near-equal floor")
    w = [Fraction(x, sum(w)) for x in w]
    old = [dot(w, first), dot(w, second)]
    require(min(old) >= Fraction(1, 4) and list(map(str, old)) == row["original_leads"],
            "Original direction does not qualify")
    mix = [Fraction(value) for value in row["mass_on_second_cut"]]
    require(len(mix) == g and all(0 <= theta <= 1 and (len(points) == 2 or theta == 0)
                for theta, points in zip(mix, frontier)), "Invalid shared fractional cut")
    new = [
        before + dot(w, [points[0][i] + theta * (points[-1][i] - points[0][i])
                         for theta, points in zip(mix, frontier)])
        for i, before in enumerate(old)
    ]
    require(max(new) <= 0 and list(map(str, new)) == row["post_leads"], "Fractional claim is not lost")
    return first, second, frontier


def four_rows(p, q, frontier_pick, space):
    return [
        transform(tuple(4*x - 1 for x in p), space),
        transform(tuple(4*y - 1 for y in q), space),
        transform(tuple(-x - change[0] for x, change in zip(p, frontier_pick)), space),
        transform(tuple(-y - change[1] for y, change in zip(q, frontier_pick)), space),
    ]


def verify_examples(examples):
    for row in examples:
        p, q, frontier = witness(row)
        choices = {tuple(x) for x in product(*frontier)}
        for proof in row["integral_exclusions"]:
            key = tuple(tuple(x) for x in proof["assignment"])
            require(key in choices, "Duplicate or invalid integral pattern in example")
            choices.remove(key)
            inequalities = four_rows(p, q, key, row["space"])
            require([list(x) for x in inequalities] == proof["rows"], "Wrong exclusion inequalities")
            y = proof["multipliers"]
            require(len(y) == 4 and all(type(i) is int and i >= 0 for i in y), "Bad multipliers")
            certificate = [dot(y, column) for column in zip(*inequalities)]
            require(max(certificate) < 0 and certificate == proof["combined"],
                    "Example separation is invalid")
        require(not choices, "Some integral patterns lack examples")
    print(f"Verified {len(examples)} worked examples by exact separating combinations", flush=True)


def source_selection(inputs):
    selected = {}
    for family, expected in VIEWS:
        for size in (100, 5000):
            keys = ["DataSet", "op"]
            table = pd.read_csv(inputs / f"{family}_performance_top{size}.csv")
            require(not table.duplicated([*keys, "method"]).any(), "Unclean duplicate method row")
            complete = table[table.groupby(keys).method.transform("size") == table.method.nunique()]
            complete = complete.sort_values([*keys, "method"])
            first = complete[keys].drop_duplicates("DataSet")
            require(len(first) == expected, "Unexpected number of complete datasets")
            if family.startswith("genetic"):
                complete = complete[complete.method != "CPA"]
            criteria = list(complete.filter(regex=r"^Rank_"))
            for dataset, operation in first.itertuples(index=False, name=None):
                rows = complete[(complete.DataSet == dataset) & (complete.op == operation)]
                ranks = rows[criteria].rank(axis=0, method="min").astype("int64").to_numpy()
                selected[f"{family}_{size}", dataset, operation] = dict(zip(rows.method, ranks.tolist()))
    return selected


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--bundle", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--inputs", type=Path, required=True)
    args = parser.parse_args()
    sys.path.insert(0, str(args.bundle / "src"))
    from joint import clip

    with (args.data / "examples.json").open(encoding="utf-8") as source:
        verify_examples(load(source))
    selected = source_selection(args.inputs)
    case_keys = ("tag", "dataset", "operation")
    with (args.data / "cases.csv").open(encoding="utf-8") as stream:
        observed = [tuple(r[k] for k in case_keys) for r in DictReader(stream)]
    require(len(selected) == 82 and observed == list(selected), "Sample selection differs from source")
    with (args.data / "views.csv").open(encoding="utf-8") as stream:
        observed = {tuple(r[k] for k in (*case_keys, "space")): r for r in DictReader(stream)}
    require(len(observed) == 164, "Expected 164 view and domain rows")

    @lru_cache(16384)
    def qualification(p, q, space):
        g = len(p)
        a = transform(tuple(4*x - 1 for x in p), space)
        b = transform(tuple(4*x - 1 for x in q), space)
        return clip(clip(axes(g), a, 1 << g), b, 1 << (g + 1))

    # Independently test the alleged fractional-only edges with only the
    # four active lead inequalities. This uses no fractional pruning rows.
    count = Counter()
    seen = set()
    patterns = 0
    with gzopen(args.data / "fractional_only.json.gz", "rt", encoding="utf-8") as stream:
        for row in load(stream):
            key = tuple(row[k] for k in (*case_keys, "space"))
            require(key in observed, "Unplanned board in witness ledger")
            identity = (*key, row["p"], row["q"])
            require(identity not in seen, "Duplicate discrepancy witness")
            seen.add(identity)
            ranks = selected[key[:3]]
            require([ranks[name] for name in row["endpoints"]] == row["ranks"],
                    "Wrong endpoint rank in witness ledger")
            p, q, frontier = witness(row)
            space = row["space"]
            g = len(p)
            region = qualification(p, q, space)
            for choice in product(*frontier):
                patterns += 1
                _, _, x, y = four_rows(p, q, choice, space)
                possible = clip(clip(region, x, 1 << (g + 2)), y, 1 << (g + 3))
                require(not possible, f"Integral entrant also feasible for {identity}")
            count[key] += 1
    for key, table in observed.items():
        integral, fractional, extras = [int(table[k]) for k in
                                        ("integral_edges", "fractional_edges", "fractional_only_edges")]
        require(extras == count[key] == fractional - integral, "Graph counts disagree with ledger")
        for kind in ("integral", "fractional"):
            require(table[f"{kind}_list"] == table[f"{kind}_upper"], "Unexpected open list bound")
    print(f"Verified 82 source cases, 164 graph comparisons, {len(seen):,} discrepant edges "
          f"and {patterns:,} integral cut assignments", flush=True)


if __name__ == "__main__":
    main()
