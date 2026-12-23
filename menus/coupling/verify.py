"""Exhaustive integer check of the identical-order construction with coupled cuts."""

import argparse
from collections import Counter
from fractions import Fraction
from functools import cache
from itertools import combinations, permutations
import json
from pathlib import Path


def make_board(d, r):
    assert d >= 2 and r % d == 0
    ascending = tuple(range(r))
    descending = ascending[::-1]
    rows = []
    for order in (ascending, descending):
        for b_first in (True, False):
            offsets = (r, 0) if b_first else (0, r)
            row = tuple(i + offset for i in order for offset in offsets)
            rows.extend([row] * (2*d - 1))
        grouped = []
        for start in range(0, r, d):
            batch = order[start:start+d]
            grouped.extend(batch)
            grouped.extend(r+i for i in batch)
        rows.append(tuple(grouped))
    assert len(rows) == 8*d - 2
    return rows


def positions(row):
    return {method: index for index, method in enumerate(row)}


def ranks_after(row, cut):
    roster = row[:cut] + (-1,) + row[cut:]
    return positions(roster)


def verify_report(rows, eligible, r, d):
    diagonals = [(i, i+r) for i in range(r)]
    # At each case and criterion, bound the combined decrease of two
    # diagonals directly over all cuts. A common reader mixes both columns.
    for a, b in combinations(diagonals, 2):
        maximum = sum(max(x+y for x, y in zip(effects(row, a), effects(row, b))) for row in rows)
        assert maximum < 4*d
    # Independently rerank a common-cut entry just before each A method.
    # All comparisons from that winner must strictly reverse.
    for i in range(r):
        old = [positions(row) for row in rows]
        new = [ranks_after(row, place[i]) for row, place in zip(rows, old)]
        for a, b in eligible:
            if a == i:
                assert sum(rank[b] - rank[a] for rank in new) < 0


@cache
def effects(row, direction):
    a, b = direction
    old = positions(row)
    lead = old[b] - old[a]
    updated = (ranks_after(row, cut) for cut in range(len(row) + 1))
    return tuple(lead - (new[b] - new[a]) for new in updated)


def local_choices(row, a, b, p, q, opposite):
    first, second = effects(row, a), effects(row, b)
    bp, bq = (q, p) if opposite else (p, q)
    # Keep the cheapest realization of each pair of integer decreases.
    choices = {}
    for left in range(len(row) + 1):
        for right in range(len(row) + 1):
            scores = (p*first[left] + q*first[right], bp*second[left] + bq*second[right])
            cost = int(left != right)
            choices[scores] = min(choices.get(scores, 1), cost)
    return tuple(sorted((x, y, cost) for (x, y), cost in choices.items()))


def pareto(states, budget):
    # Earlier states have first decrease at least as large as the current
    # state. The prefix array also imposes no greater number of changed cuts.
    best_at_budget = [float("-inf")] * (budget + 1)
    result = {}
    for (x, y), cost in sorted(states.items(), key=lambda item: (-item[0][0], -item[0][1], item[1])):
        if y <= best_at_budget[cost]:
            continue
        result[x, y] = cost
        for limit in range(cost, budget+1):
            best_at_budget[limit] = max(best_at_budget[limit], y)
    return result


@cache
def solve(signature, budget, limit):
    """Compute the least cut differences to reach both weak or strict losses."""
    states = {(0, 0): 0}
    for outcomes, repetitions in signature:
        for _ in range(repetitions):
            candidates = {}
            for (a, b), previous in states.items():
                for x, y, cost in outcomes:
                    used = previous + cost
                    if used > budget:
                        continue
                    key = (a+x, b+y)
                    candidates[key] = min(candidates.get(key, budget + 1), used)
            states = pareto(candidates, budget)
    return {
        label: min((cost for (a, b), cost in states.items() if min(a, b) >= target), default=None)
        for label, target in (("weak", limit), ("strict", limit+1))
    }


def minimum_mismatches(rows, a, b, rho, lead):
    p, q = (1+rho)/2, (1-rho)/2
    denominator = p.denominator
    high, low = int(denominator*p), int(denominator*q)
    minima = {"weak": [], "strict": []}
    unique = Counter(rows)
    # Interchanging the two columns leaves cut mismatches and feasible
    # profiles invariant, so only same-side and opposite-side need checking.
    for opposite in (False, True):
        signatures = Counter()
        for row, repeats in unique.items():
            signatures[local_choices(row, a, b, high, low, opposite)] += repeats
        result = solve(tuple(sorted(signatures.items())), len(rows), lead*denominator)
        for label, value in result.items():
            if value is not None:
                minima[label].append(value)
    return {label: min(values, default=None) for label, values in minima.items()}


def classify(d, r, rho, cut_counts):
    rows = make_board(d, r)
    means = {i: sum(positions(row)[i] for row in rows) for i in range(2*r)}
    eligible = [(a,b) for a,b in permutations(range(2*r),2)
                if 4*(means[b]-means[a]) >= len(rows)]
    assert eligible == [(i,j+r) for i in range(r) for j in range(r)]
    assert all(means[b]-means[a] == 2*d for a,b in eligible)
    verify_report(rows, eligible, r, d)
    pairs = {}
    for a, b in combinations(eligible, 2):
        key = [[a[0]+1,a[1]+1-r],[b[0]+1,b[1]+1-r]]
        minima = minimum_mismatches(rows, a, b, rho, 2*d)
        pairs[tuple(map(tuple,key))] = minima

    summary = []
    total = len(pairs)
    for cuts in cut_counts:
        budget = min(cuts, len(rows))
        h = min(budget//2, 2*d-1)
        condition = {"weak": rho*h >= 1, "strict": rho*h > 1}
        metrics = {}
        for label, complete in condition.items():
            conflicts = sum(cost[label] is not None and cost[label] <= budget for cost in pairs.values())
            diagonals_lost = sum(cost[label] is not None and cost[label] <= budget
                                 for ((i,j),(k,l)), cost in pairs.items() if i==j and k==l)
            assert complete == (conflicts == total)
            if not complete:
                assert diagonals_lost == 0
            metrics[label] = dict(conflicts=conflicts, diagonal_conflicts=diagonals_lost,
                                  across_max=1 if complete else r)
        summary.append(dict(cuts=cuts, per_reader_max=r, **metrics))
    return dict(d=d, r=r, cases=len(rows), rho=str(rho), eligible=len(eligible), pairs=total,
                summary=summary,
                minimum_cut_mismatches=[dict(pairs=key, **value) for key,value in pairs.items()])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    target = parser.add_mutually_exclusive_group()
    target.add_argument("--output", type=Path)
    target.add_argument("--verify", type=Path)
    args = parser.parse_args()
    cases = (
        (2, 4, Fraction(1,3), range(15)),
        (3, 3, Fraction(1,4), range(23)),
        (3, 6, Fraction(1,4), range(23)),
        (3, 3, Fraction(1,5), range(23)),
    )
    result = {"instances": [classify(*case) for case in cases]}
    serial = json.dumps(result, separators=(",", ":")) + "\n"
    if args.output:
        with args.output.open("x", encoding="utf-8", newline="\n") as stream:
            stream.write(serial)
    if args.verify:
        assert json.loads(serial) == json.loads(args.verify.read_text(encoding="utf-8"))
    for case in result["instances"]:
        print(f"d={case['d']} r={case['r']} rho={case['rho']}: {case['pairs']} direction pairs")
        for row in case["summary"]:
            if row["cuts"] in (0,6,7,8,9,10,case["cases"]):
                print(row)


if __name__ == "__main__":
    main()
