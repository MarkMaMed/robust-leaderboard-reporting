"""Exact rank and insertion checks for a compressed two-criterion star construction."""

from argparse import ArgumentParser
from bisect import bisect_right
from collections import Counter
from fractions import Fraction
from itertools import accumulate, groupby, permutations

BLOCKS = ("BCA", "ABC", "ACB", "CAB")
LOW, HIGH = Fraction(3, 8), Fraction(5, 8)


def positions(order):
    inverse = [0] * len(order)
    for rank, method in enumerate(order):
        inverse[method] = rank
    return tuple(inverse)


def reference_counts(r):
    return (
        (20 * r + 1, 30 * r - 9, 10 * r + 4, 20 * r + 4),
        (20 * r + 1, 30 * r - 9, 10 * r - 1, 20 * r + 9),
    )


def compressed_orders(r):
    """Pair the two marginals by case index and compress before materializing orders."""
    if type(r) is not int or r < 2:
        raise ValueError("r must be an integer at least two")
    size, n = 3 * r + 1, 80 * r
    ends = tuple(tuple(accumulate(counts)) for counts in reference_counts(r))
    a_up, c_up = 40 * r + 1, 40 * r
    changes = sorted({0, a_up, c_up, *ends[0], *ends[1]})
    assert changes[0] == 0 and changes[-1] == n
    compressed = []
    for start, stop in zip(changes, changes[1:]):
        a = tuple(range(r))
        c = tuple(range(r, 3 * r))
        if start >= a_up:
            a = a[::-1]
        if start >= c_up:
            c = c[::-1]
        groups = {"A": a, "B": (size - 1,), "C": c}
        paired = tuple(
            tuple(method for name in BLOCKS[bisect_right(cuts, start)] for method in groups[name])
            for cuts in ends
        )
        compressed.append((stop - start, paired))
    return compressed


def original_group(method, r):
    if method < r:
        return "A"
    if method < 3 * r:
        return "C"
    return "B"


def inspect_orders(r, compressed):
    size = 3 * r + 1
    counts = [Counter(), Counter()]
    reversed_a, reversed_c, changed = 0, 0, 0
    old_sums = [[0] * size for _ in range(2)]
    rank_rows = []
    for times, orders in compressed:
        assert times > 0 and len(orders) == 2
        reference_a = None
        reference_c = None
        for criterion, order in enumerate(orders):
            assert sorted(order) == list(range(size))
            blocks = "".join(name for name, _ in groupby(original_group(i, r) for i in order))
            counts[criterion][blocks] += times
            a = tuple(i for i in order if i < r)
            c = tuple(i for i in order if r <= i < 3 * r)
            assert a in (tuple(range(r)), tuple(reversed(range(r))))
            assert c in (tuple(range(r, 3 * r)), tuple(reversed(range(r, 3 * r))))
            if criterion == 0:
                reference_a, reference_c = a, c
                reversed_a += times * int(a[0] > a[-1])
                reversed_c += times * int(c[0] > c[-1])
            else:
                assert (a, c) == (reference_a, reference_c)
            for index, rank in enumerate(positions(order)):
                old_sums[criterion][index] += times * rank
        ranks = tuple(map(positions, orders))
        if orders[0] != orders[1]:
            changed += times
        assert ranks[0][-1] == ranks[1][-1]
        rank_rows.append((times, orders, ranks))
    assert sum(times for times, _ in compressed) == 80 * r
    assert tuple(tuple(counter[key] for key in BLOCKS) for counter in counts) == reference_counts(r)
    assert reversed_a == 40 * r - 1 and reversed_c == 40 * r
    assert changed == 5
    return rank_rows, old_sums


def inspect_insertions(rank_rows, r):
    size, target = 3 * r + 1, 3 * r
    copied = [[0] * r for _ in range(2)]
    max_drop = [[0] * r for _ in range(2)]
    for times, orders, old_rows in rank_rows:
        for criterion, (order, old) in enumerate(zip(orders, old_rows)):
            max_this_order = [0] * r
            for cut in range(size + 1):
                # The new strictly ranked method takes zero-based rank cut.
                ranks = positions(order[:cut] + (size,) + order[cut:])
                after_b = cut == old[target] + 1
                for a in range(r):
                    old_lead = old[target] - old[a]
                    decrease = old_lead - (ranks[target] - ranks[a])
                    max_this_order[a] = max(max_this_order[a], decrease)
                    if after_b:
                        copied[criterion][a] += times * decrease
            for a, biggest in enumerate(max_this_order):
                assert biggest == int(old[target] < old[a])
                max_drop[criterion][a] += times * biggest
    expected = [[20 * r + 1] * r for _ in range(2)]
    assert max_drop == copied == expected
    return copied


def verify(r):
    compressed = compressed_orders(r)
    rows, sums = inspect_orders(r, compressed)
    n, b = 80 * r, 3 * r
    qualified = set()
    for first, second in permutations(range(3 * r + 1), 2):
        lead = [criterion[second] - criterion[first] for criterion in sums]
        if 4 * max(lead) >= n:
            qualified.add((first, second))
    assert qualified == {(a, b) for a in range(r)}
    assert all((sums[0][b] - sums[0][c], sums[1][b] - sums[1][c]) == (10 * r + 8, 15 * r + 8)
               for c in range(r, 3 * r))

    copied = inspect_insertions(rows, r)
    windows = []
    for i in range(1, r + 1):
        # Lead is measured in summed rank units before division by n.
        old_first = sums[0][b] - sums[0][i - 1]
        old_second = sums[1][b] - sums[1][i - 1]
        assert (old_first, old_second) == (26 * r - 2 * i, 16 * r - 2 * i)
        slope = old_first - old_second
        left = Fraction(n // 4 - old_second, slope)
        right = Fraction(copied[0][i - 1] - old_second, slope)
        assert left == Fraction(2, 5) + Fraction(i, 5 * r)
        assert right - left == Fraction(1, 10 * r)
        witness = (left + right) / 2
        assert LOW <= witness <= HIGH
        old_lead = witness * old_first + (1 - witness) * old_second
        updated_lead = old_lead - (
            witness * copied[0][i - 1] + (1 - witness) * copied[1][i - 1]
        )
        assert old_lead > n // 4 and updated_lead < 0
        windows.append((left, right, witness))
    for (left, right, _), (next_left, _, _) in zip(windows, windows[1:]):
        assert next_left - left == Fraction(1, 5 * r) and right < next_left
    # B can be beaten by one new predecessor per case only; each comparison's
    # own largest decrease is copied above. Disjoint closed windows therefore
    # bound losses under any single entrant, including ties in its final lead.
    return dict(rows=n, compressed_case_pairs=len(compressed), changed_rows=5,
                qualified=len(qualified), per_reader_maximum_losses=1,
                maximum_list_under_across_reader_budget=f"min(k,{r})",
                last_window=tuple(str(value) for value in windows[-1]))


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--r", type=int, action="append")
    args = parser.parse_args()
    if not __debug__:
        parser.error("Enable Python assertions")
    for r in args.r or (2, 3, 4, 9, 32):
        print(f"r={r}: {verify(r)}", flush=True)


if __name__ == "__main__":
    main()

