"""Exact two-reader separation using explicit original and entrant-augmented orders."""

from argparse import ArgumentParser
from dataclasses import dataclass
from itertools import combinations, product
from math import comb


@dataclass(frozen=True)
class Case:
    kind: str
    descending: bool
    original: tuple
    inserted: tuple


def positions(order):
    inverse = [0] * len(order)
    for rank, method in enumerate(order):
        inverse[method] = rank
    return tuple(inverse)


def make_cases(r, d):
    if d < 3 or r < d or r % d:
        raise ValueError("The number of indices must be a positive multiple of d >= 3")
    entrant = 2 * r
    cases = []
    for descending in (False, True):
        indices = list(range(r))
        if descending:
            indices.reverse()
        paired_orders = (
            ("BA", tuple(method for i in indices for method in (r + i, i))),
            ("AB", tuple(method for i in indices for method in (i, r + i))),
        )
        grouped = tuple(
            add + i
            for lo in range(0, r, d)
            for add in (0, r)
            for i in indices[lo:lo + d]
        )
        for kind, order in (*paired_orders, ("grouped", grouped)):
            assert set(order) == set(range(2 * r))
            rank = positions(order)
            post = tuple(
                positions(order[:cut] + (entrant,) + order[cut:])
                for cut in range(2 * r + 1)
            )
            copies = 1 if kind == "grouped" else 2 * d - 1
            cases.extend([Case(kind, descending, rank, post)] * copies)
    return cases


def gap_span(direction):
    return set(range(min(direction), max(direction)))


def favors(case, direction):
    a, b = direction
    return case.kind != "grouped" and case.descending == (a < b)


def cut_in_gap(case, gap, r):
    # Cut after all methods in the earlier of the two blocks bordering the gap.
    return 2 * (r - gap - 1 if case.descending else gap + 1)


def criterion_cuts(cases, own, other, r):
    """A placement in this criterion, independently in each original row."""
    end = 2 * r
    if own[0] == own[1]:
        return [case.original[r + own[1]] + 1 if case.kind == "BA" else end for case in cases]

    own_span = gap_span(own)
    if other[0] == other[1] or (own[0] < own[1]) == (other[0] < other[1]):
        return [cut_in_gap(case, min(own_span), r) if favors(case, own) else end for case in cases]

    other_span = gap_span(other)
    own_only = own_span - other_span
    other_only = other_span - own_span
    if own_only and other_only:
        return [cut_in_gap(case, min(own_only), r) if favors(case, own) else end for case in cases]

    if own_only or other_only:
        outer, inner = (own, other) if own_only else (other, own)
        outer_gap = min(own_only or other_only)
        inner_gap = min(gap_span(inner))
        cuts = []
        for case in cases:
            if favors(case, outer):
                cut = cut_in_gap(case, outer_gap, r)
            elif own == inner and favors(case, inner):
                cut = cut_in_gap(case, inner_gap, r)
            else:
                cut = end
            cuts.append(cut)
        return cuts

    assert own == other[::-1]
    cuts = []
    for case in cases:
        if case.kind == "BA":
            favored = own if favors(case, own) else other
            cut = case.original[r + favored[1]] + 1
        elif favors(case, own):
            cut = cut_in_gap(case, min(own_span), r)
        else:
            cut = end
        cuts.append(cut)
    return cuts


def lead(ranks, direction, r):
    return ranks[r + direction[1]] - ranks[direction[0]]


def decrease(case, cut, direction, r):
    return lead(case.original, direction, r) - lead(case.inserted[cut], direction, r)


def verify(r, d):
    cases = make_cases(r, d)
    count = 8 * d - 2
    pair_rows = 4 * d - 2
    old_gap = 2 * d
    assert len(cases) == count
    assert 4 * old_gap > count
    assert 5 * pair_rows > 8 * old_gap
    rank_sums = tuple(sum(case.original[i] for case in cases) for i in range(2 * r))
    qualified = set()
    for first, second in product(range(2 * r), repeat=2):
        gap = rank_sums[second] - rank_sums[first]
        expected = old_gap if first < r <= second else -old_gap if second < r <= first else 0
        assert gap == expected
        if first != second and 4 * gap >= count:
            qualified.add((first, second))
    assert qualified == set(product(range(r), range(r, 2 * r)))

    # Every cut is considered in every row. Thus a common weight cannot make
    # both old leads nonpositive, regardless of the entrant's two placements.
    diagonal_bound = 0
    for i, j in combinations(range(r), 2):
        bound = sum(
            max(decrease(case, cut, (i, i), r) + decrease(case, cut, (j, j), r)
                for cut in range(2 * r + 1))
            for case in cases
        )
        assert bound <= pair_rows < 2 * old_gap
        diagonal_bound = max(diagonal_bound, bound)

    minimum_owned = count
    minimum_other = count
    minimum_scaled = 8 * count
    pair_count = 0
    for first, second in combinations(product(range(r), repeat=2), 2):
        for own, other in ((first, second), (second, first)):
            cuts = criterion_cuts(cases, own, other, r)
            own_decrease = sum(decrease(case, cut, own, r) for case, cut in zip(cases, cuts))
            other_decrease = sum(decrease(case, cut, other, r) for case, cut in zip(cases, cuts))
            assert own_decrease >= pair_rows and other_decrease >= 0, (
                r, d, own, other, own_decrease, other_decrease
            )
            minimum_owned = min(minimum_owned, own_decrease)
            minimum_other = min(minimum_other, other_decrease)
            if own == first:
                first_owned = own_decrease
                second_other = other_decrease
            else:
                first_other = other_decrease
                second_owned = own_decrease
        first_scaled = 5 * first_owned + 3 * first_other
        second_scaled = 3 * second_other + 5 * second_owned
        assert min(first_scaled, second_scaled) > 8 * old_gap
        minimum_scaled = min(minimum_scaled, first_scaled, second_scaled)
        pair_count += 1
    assert pair_count == comb(r * r, 2)
    return {
        "rows": count, "qualified": len(qualified), "joint_witnesses": pair_count,
        "diagonal_sum_bound": diagonal_bound, "minimum_own": minimum_owned,
        "minimum_other": minimum_other, "minimum_endpoint_scaled": minimum_scaled,
    }


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--case", nargs=2, metavar=("R", "D"), type=int, action="append")
    args = parser.parse_args()
    if not __debug__:
        parser.error("Enable Python assertions")
    for r, d in args.case or [(3, 3), (6, 3), (12, 3), (8, 4)]:
        print(f"r={r} d={d}: {verify(r, d)}", flush=True)


if __name__ == "__main__":
    main()

