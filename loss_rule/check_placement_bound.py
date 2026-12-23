#!/usr/bin/env python3
"""Exact checks for the shared-entrant placement bound and four examples."""

import argparse
import csv
from fractions import Fraction as Q
from itertools import product
from pathlib import Path
from random import Random


TAU = Q(1, 4)
CRITERIA = ("Rank_pcc", "Rank_edistance", "Rank_mse", "Rank_sym")
OLD_RANKS = ((7, 6, 7, 3), (6, 7, 9, 4), (11, 3, 2, 5), (9, 5, 5, 7))
NEW_RANKS = ((3, 5, 3, 5), (13, 13, 13, 3), (7, 1, 7, 9), (11, 10, 9, 8))


def dot(weights, values):
    return sum(w * value for w, value in zip(weights, values))


def weighted_pair(weights, columns):
    return tuple(dot(weights, values) for values in zip(*columns))


def gaps(ranks):
    a, b, c, d = ranks
    return b - a, d - c


def cuts(ranks):
    effects = set()
    for cut in {0, *ranks}:
        effects.add(gaps(tuple(int(cut < rank) for rank in ranks)))
    return effects


def check_case(ranks, weights, split, original, post):
    columns = tuple(zip(*ranks))
    gap_columns = tuple(map(gaps, columns))
    choices = tuple(map(cuts, columns))
    assert choices[split] == {(-1, 0), (0, -1), (0, 0)}
    assert weighted_pair(weights, gap_columns) == original
    assert min(original) >= TAU
    fractional = [(0, 0)] * len(columns)
    fractional[split] = (Q(-1, 2), Q(-1, 2))
    assert tuple(a + b for a, b in zip(original, weighted_pair(weights, fractional))) == post

    # Each actual placement leaves one direction undiminished in every criterion.
    # This is a uniform exclusion over all jointly qualifying nonnegative weights.
    for assignment in product(*choices):
        assert any(all(effect[direction] >= 0 for effect in assignment) for direction in (0, 1))
    return gap_columns, choices


def rerank(path, case, endpoints, exclude=()):
    with path.open(encoding="utf-8-sig", newline="") as source:
        rows = {
            row["method"]: tuple(Q(row[name]) for name in CRITERIA)
            for row in csv.DictReader(source)
            if (row["DataSet"], row["op"]) == case and row["method"] not in exclude
        }
    assert len(rows) == 14, (path, case, len(rows))
    return tuple(
        tuple(1 + sum(other[j] < rows[method][j] for other in rows.values()) for j in range(len(CRITERIA)))
        for method in endpoints
    )


def check_empirical(inputs):
    if inputs is not None:
        assert OLD_RANKS == rerank(
            inputs / "genetic_single_performance_top5000.csv",
            ("Replogle_K562essential", "AARS2_3"),
            ("linearModel", "trainMean", "scELMo", "GEARS"),
            exclude=("CPA",),
        )
        assert NEW_RANKS == rerank(
            inputs / "cellular_iid_performance_top5000.csv",
            ("Afriat", "Infected_Pericentral"),
            ("CellOT", "scDisInFact", "trainMean", "baseReg"),
        )
        print("Both stored rank arrays match competition reranking of the source CSV rows.")

    gap_columns, choices = check_case(
        OLD_RANKS, (Q(1, 2), TAU, TAU, 0), 0, (TAU, TAU), (0, 0)
    )
    for (first, second), effects in zip(gap_columns, choices):
        # By a coefficient identity, total post lead is at least
        # (F1 + 3*F2 - 1)/2, which is nonnegative at joint qualification.
        assert first + second + min(map(sum, effects)) == Q(first + 3 * second - 1, 2)
    print("V10 case: whole simplex has no joint strict fractional reversal; tie attained.")

    original = (Q(1, 3), Q(7, 24))
    post = (Q(-1, 16), Q(-5, 48))
    check_case(NEW_RANKS, tuple(Q(w, 24) for w in (1, 2, 2, 19)), 3, original, post)
    assert min(original) > TAU and max(post) < Q(-1, 20)
    print("Strict case: original (1/3, 7/24), fractional post (-1/16, -5/48).")
    print("Neither case has an integral conflict at any jointly qualifying weight.")


def synthetic_values(n, rho):
    columns = tuple(tuple(order.index(method) + 1 for method in "abcd") for order in ("badc", "acbd"))
    assert tuple(map(gaps, columns)) == ((-1, -1), (2, 2))
    assert cuts(columns[0]) == {(-1, 0), (0, -1), (0, 0)}
    assert all(min(effect) >= 0 for effect in cuts(columns[1]))

    # Joint qualification restricts t to be at most 7/12. For every fixed
    # choice of cut counts, both post leads decrease with t, so use its maximum.
    t = min((1 + rho) / 2, Q(7, 12))
    assert (1 - rho) / 2 <= t
    old = weighted_pair((t, 1 - t), tuple(map(gaps, columns)))[0]
    assert old >= TAU
    # Half the total is a lower bound on the maximum and equal splitting attains it.
    fractional = old - t / 2
    integer = min(max(old - t * Q(k, n), old - t * Q(n - k, n)) for k in range(n + 1))
    assert integer - fractional <= (1 + rho) / (4 * n)
    return fractional, integer


def check_synthetic():
    for n in range(1, 102, 2):
        assert synthetic_values(n, Q(1, 7)) == (0, Q(2, 7 * n))
        if n >= 5:
            t = 4 / (7 - Q(1, 2 * n))
            assert synthetic_values(n, 2 * t - 1) == (-t / (4 * n), t / (4 * n))
        if n >= 7:
            t = 4 / (7 - Q(1, n))
            assert synthetic_values(n, 2 * t - 1) == (-t / (2 * n), 0)
    print("Synthetic families: exact bound, corrected strict discrepancy and original tie checked.")


def check_rounding():
    rng = Random(14)
    for _ in range(250):
        n, g = rng.randint(1, 6), rng.randint(1, 6)
        rho = Q(rng.randint(0, 8), 8)
        baseline = (1 - rho) / g
        free = [rng.randint(0, 9) for _ in range(g - 1)] + [1]
        weights = tuple(baseline + rho * Q(item, sum(free)) for item in free)
        capacities = [rng.randint(0, n) for _ in weights]
        point = [capacity * Q(rng.randint(0, 9), 9) for capacity in capacities]
        target = dot(weights, point)

        walk = [Q(0)]
        for weight, capacity in zip(weights, capacities):
            for _ in range(capacity):
                walk.append(walk[-1] + weight)
        rounded = min(walk, key=lambda value: abs(value - target))
        error = abs(rounded - target) / n
        assert error <= max(weights) / (2 * n) <= (rho + baseline) / (2 * n)
    print("250 exact rational rounding checks passed.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, help="Directory with the two released ranking CSVs")
    args = parser.parse_args()
    check_empirical(args.inputs)
    check_synthetic()
    check_rounding()


if __name__ == "__main__":
    main()

