"""Count all longest template lists with a high-degree inclusion/exclusion recurrence."""

import csv
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from fractions import Fraction
from functools import lru_cache
from itertools import combinations
from pathlib import Path


def bits(mask):
    while mask:
        bit = mask & -mask
        yield bit, bit.bit_length() - 1
        mask ^= bit


def independent_sets(n, edges):
    neighbours = [0] * n
    for first, second in edges:
        assert 0 <= first < n and 0 <= second < n and first != second
        neighbours[first] |= 1 << second
        neighbours[second] |= 1 << first

    @lru_cache(maxsize=100_000)
    def solve(active):
        if not active:
            return 0, 1
        isolated = 0
        pivot_degree = 0
        for bit, vertex in bits(active):
            degree = (neighbours[vertex] & active).bit_count()
            if degree == 0:
                isolated |= bit
            if degree > pivot_degree:
                pivot = bit
                pivot_neighbours = neighbours[vertex] & active
                pivot_degree = degree
        if isolated:
            size, count = solve(active ^ isolated)
            return isolated.bit_count() + size, count
        component = pending = pivot
        while pending:
            next_bit = pending & -pending
            seen = neighbours[next_bit.bit_length() - 1] & active & ~component
            component |= seen
            pending ^= next_bit
            pending |= seen
        if component != active:
            a, x = solve(component)
            b, y = solve(active ^ component)
            return a + b, x * y

        # False twins are selected together in a maximum set. True twins allow
        # one member to be selected, with one distinct set for each choice.
        false_twins = 0
        true_twins = 0
        closed = pivot_neighbours | pivot
        for bit, vertex in bits(active ^ pivot):
            adjacent = neighbours[vertex] & active
            if adjacent == pivot_neighbours:
                false_twins |= bit
            if adjacent | bit == closed:
                true_twins |= bit
        assert not (false_twins and true_twins)
        group = pivot | false_twins | true_twins
        included_size, included_count = solve(active & ~(group | pivot_neighbours))
        included_size += 1 + false_twins.bit_count()
        included_count *= 1 + true_twins.bit_count()
        excluded_size, excluded_count = solve(active ^ group)
        best = max(included_size, excluded_size)
        return best, (
            (included_count if included_size == best else 0)
            + (excluded_count if excluded_size == best else 0)
        )

    answer = solve((1 << n) - 1)
    solve.cache_clear()
    return answer


def exhaustive_self_check():
    n = 5
    possible_edges = tuple(combinations(range(n), 2))
    for graph in range(1 << len(possible_edges)):
        edges = [possible_edges[j] for _, j in bits(graph)]
        maximum, maximizers = -1, 0
        for chosen in range(1 << n):
            if any(chosen >> i & chosen >> j & 1 for i, j in edges):
                continue
            size = chosen.bit_count()
            if size > maximum:
                maximum, maximizers = size, 0
            if size == maximum:
                maximizers += 1
        assert independent_sets(n, edges) == (maximum, maximizers)


def analyze_trial(case):
    base, index, trial = case
    view = trial["view"]
    n = int(trial["eligible"])
    doc = json.loads((base / f"{view}_{index}.json").read_text())
    actual = {tuple(sorted(pair)) for pair in doc["actual"]}
    fixed = {tuple(sorted(pair)) for pair in doc["fixed"]["edges"]}
    exception = {tuple(sorted(pair)) for pair in doc["exception"]["edges"]}
    assert len(actual) == int(trial["observed"]) and fixed <= exception
    results = {}
    for policy, edges in (("fixed", fixed), ("exception", exception)):
        assert len(edges) == int(trial[f"{policy}_edges"])
        length, count = independent_sets(n, edges)
        assert length == int(trial[f"{policy}_length"])
        selected = set(doc[policy]["selected"])
        assert len(selected) == length
        assert not any(i in selected and j in selected for i, j in edges)
        actual_losses = sum(i in selected and j in selected for i, j in actual)
        assert actual_losses == int(trial[f"{policy}_exposed"])
        assert bool(actual_losses) == bool(int(trial[f"{policy}_violations"]))
        augmented = edges | actual
        safe_length, safe_count = (
            independent_sets(n, augmented) if augmented != edges else (length, count)
        )
        safe = safe_count if safe_length == length else 0
        assert safe_length <= length and 0 <= safe <= count
        results[view, trial["entrant"], policy] = (length, count, count - safe)
    return results


def main():
    exhaustive_self_check()
    from argparse import ArgumentParser
    parser=ArgumentParser()
    parser.add_argument("--graphs",type=Path,required=True)
    base=parser.parse_args().graphs
    counts = Counter()
    cases = []
    with (base / "held.csv").open() as fh:
        for row in csv.DictReader(fh):
            view = row["view"]
            cases.append((base, counts[view], row))
            counts[view] += 1
    assert len(cases) == 142 and len(counts) == 12
    independently = {}
    with ProcessPoolExecutor(max_workers=4) as pool:
        for i, outcome in enumerate(pool.map(analyze_trial, cases), 1):
            assert not independently.keys() & outcome.keys()
            independently.update(outcome)
            if i % 25 == 0:
                print("checked trials", i, flush=True)
    reference = {}
    with (Path(__file__).resolve().parent / "frequencies.csv").open() as fh:
        for row in csv.DictReader(fh):
            key = row["view"], row["entrant"], row["policy"]
            assert key not in reference
            reference[key] = tuple(int(row[k]) for k in ("length", "optimal", "exposed"))
    assert len(reference) == len(independently) == 284
    assert reference == independently
    print("All 284 individual length, optimum-count, and exposed-count records match.")
    for policy in ("fixed", "exception"):
        records = [row for key, row in independently.items() if key[-1] == policy]
        shares = [Fraction(exposed, count) for _, count, exposed in records]
        positive = [x for x in shares if x]
        expected = sum(shares)
        print(policy, "some", len(positive), "all", shares.count(1),
              "expected", str(expected), f"{float(expected):.12f}",
              "maximum", max(shares), "maximal count", max(row[1] for row in records),
              flush=True)


if __name__ == "__main__":
    main()
