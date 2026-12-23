"""Exact prefix sums for the several-loss construction."""

from fractions import Fraction as Q
from itertools import combinations, permutations
from math import comb, floor, log


def prefix_peak(signs):
    totals = [0]
    for sign in signs:
        totals.append(totals[-1] + sign)
    maximum = max(totals)
    return maximum, totals.index(maximum)


def read_bridges(size):
    peaks = []
    for plus_places in combinations(range(2 * size), size):
        positive = set(plus_places)
        signs = tuple(1 if position in positive else -1 for position in range(2 * size))
        peaks.append(prefix_peak(signs)[0])
    assert len(peaks) == comb(2 * size, size)
    for height in range(1, size + 1):
        assert sum(peak >= height for peak in peaks) == comb(2 * size, size + height)
    return Q(sum(peaks), size * len(peaks))


def check_paired_cuts(size):
    totals = [0] * size
    cases = 0
    for order in permutations(range(2 * size)):
        cuts = []
        for case_order in (order, order[::-1]):
            signs = tuple(2 * (endpoint % 2) - 1 for endpoint in case_order)
            peak, position = prefix_peak(signs)
            before = {endpoint: rank for rank, endpoint in enumerate(case_order)}
            post_order = case_order[:position] + (-1,) + case_order[position:]
            after = {endpoint: rank for rank, endpoint in enumerate(post_order)}
            decreases = [
                before[2 * j + 1] - before[2 * j] - after[2 * j + 1] + after[2 * j]
                for j in range(size)
            ]
            assert sum(decreases) == peak
            cuts.append(decreases)
        for j, (first, second) in enumerate(zip(*cuts)):
            assert -1 <= first + second <= 1
            totals[j] += first + second
        cases += 2
    assert {Q(total, cases) for total in totals} == {read_bridges(size)}
    return cases // 2


def main():
    means = {size: read_bridges(size) for size in range(2, 10)}
    assert all(means[size] > means[size + 1] for size in range(2, 9))
    assert means[8] == Q(26333, 102960)
    assert means[9] == Q(53381, 218790) < Q(1, 4)
    u, v, w = Q(2, 501), Q(1, 200), Q(1, 1000)
    p = u + v + w
    tau, old, decrease = Q(1, 4), Q(2504, 10000), Q(2514, 10000)
    assert min(Q(251, 1002), Q(252, 1002), Q(4001, 8000)) > old > tau
    assert (1 - p) / 2 > decrease
    assert 2000 * u * (w / 2) / (u + v / 2) > (1 + p) / 2 - tau
    assert (1 - p) * means[8] > decrease
    gamma = 2 * (means[8] - decrease / (1 - p))
    granularity = 495994
    block_bound = 2 * 17 * log(4001) / float(gamma) ** 2
    blocks = granularity * (floor(block_bound / granularity) + 1)
    case_count = 1002000 * (blocks // granularity)
    print("Bridge means for s=2..9", means)
    print("Exhaustive labeled blocks for s=2..4", [check_paired_cuts(s) for s in range(2, 5)])
    print("Matching slack", (1 - p) * means[8] - decrease)
    print("Neutral-case s=9 obstruction", 9 * means[9], "<", 9 * tau)
    print("Hoeffding bound at r=2, s=8", blocks, "blocks,", case_count, "cases")


if __name__ == "__main__":
    main()
