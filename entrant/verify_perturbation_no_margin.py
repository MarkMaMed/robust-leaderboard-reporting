"""Exact direct-cut replay of the four-incumbent, one-case perturbation reduction."""
from fractions import Fraction
from itertools import combinations, combinations_with_replacement

CLAIMS = ('ab', 'cd')
RHO = Fraction(1, 4)
ORDER_TYPES = ('badc', 'bdac', 'acbd')


def rank_gaps(order):
    return tuple(order.index(b) - order.index(a) for a, b in CLAIMS)


def insert_at_all_cuts(order):
    return {rank_gaps(order[:cut] + 'x' + order[cut:]) for cut in range(len(order) + 1)}


def pareto(effects):
    """Keep the attainable pairs that are not dominated for both losses."""
    frontier = []
    for x, y in sorted(set(effects)):
        if not frontier or y < frontier[-1][1]:
            frontier.append((x, y))
    return frontier


def partition_reference(values):
    total = sum(values)
    return any(2 * sum(subset) == total
               for size in range(len(values) + 1)
               for subset in combinations(values, size))


def audit(values, old, raw_post):
    k = len(values)
    g = 12 * k
    total = sum(values)
    shift = (total + 1) * (1 << (g + 4))
    items = tuple(shift + v for v in values) + (shift,) * k
    item_sum = sum(items)
    e = Fraction(1, 128 * item_sum)

    criteria = (
        [('badc', Fraction(v, 8 * item_sum)) for v in items]
        + [('bdac', (Fraction(1, 16) + e) / k)] * k
        + [('acbd', (Fraction(9, 16) - e) / (9 * k))] * (9 * k)
    )
    assert len(criteria) == g and all(floor > 0 for _, floor in criteria)
    assert sum(floor for _, floor in criteria) == 1 - RHO
    probability_denominator = 864 * k * item_sum
    for _, floor in criteria:
        q = floor / (1 - RHO)
        assert (q * probability_denominator).denominator == 1
        assert abs(g * q - 1) <= Fraction(1, 1 << g)

    old_floor = tuple(sum(floor * old[order][i] for order, floor in criteria) for i in range(2))
    old_at_vertices = {
        tuple(v + RHO * b for v, b in zip(old_floor, old[order]))
        for order, _ in criteria
    }
    # Each old lead is affine, so checking the translated simplex's vertices suffices.
    assert min(min(gaps) for gaps in old_at_vertices) == Fraction(3, 8) - 4 * e
    assert all(min(gaps) > Fraction(1, 4) for gaps in old_at_vertices)

    # Every coordinate of every residual contribution is at least this value.
    all_post = set().union(*(raw_post[order] for order, _ in criteria))
    residual_best = tuple(min(gaps[i] for gaps in all_post) for i in range(2))
    # The bound is jointly attainable by a criterion whose cut is already optimal
    # in the baseline. Thus moving all residual mass there is exact in both tests.
    assert any(pareto(raw_post[order]) == [residual_best] for order, _ in criteria)

    # Enumerate the attainable Pareto frontier of the lower-bound contribution
    # from direct cut effects. Work in a common integer scale for the sums.
    scale = 1152 * k * item_sum
    frontier = [(0, 0)]
    for order, floor in criteria:
        units = scale * floor
        assert units.denominator == 1
        weight = units.numerator
        frontier = pareto((x + weight * a, y + weight * b)
                          for x, y in frontier for a, b in raw_post[order])
    free_units = int(RHO * scale)
    assert free_units == RHO * scale
    best_max_gap = Fraction(
        min(max(x + free_units * residual_best[0], y + free_units * residual_best[1])
            for x, y in frontier),
        scale,
    )
    weak = best_max_gap <= 0
    strict = best_max_gap < 0
    reference = partition_reference(values)
    assert weak == strict == reference, (values, best_max_gap)
    if reference:
        assert best_max_gap == -5 * e
    else:
        assert best_max_gap >= 3 * e
    return weak, strict


def main():
    old = {order: rank_gaps(order) for order in ORDER_TYPES}
    raw_post = {order: insert_at_all_cuts(order) for order in ORDER_TYPES}
    for order in ORDER_TYPES:
        print(f'{order}: old {old[order]}, all cut effects {sorted(raw_post[order])}, '
              f'Pareto {pareto(raw_post[order])}')

    tested = weak_count = strict_count = 0
    for k in range(1, 7):
        for values in combinations_with_replacement(range(1, 6), k):
            weak, strict = audit(values, old, raw_post)
            tested += 1
            weak_count += weak
            strict_count += strict
    assert tested == 461
    print(f'{tested} multisets: {weak_count} weak losses, {strict_count} strict losses, '
          f'{tested - weak_count} neither. All original leads exceed 1/4 at every vertex.')


if __name__ == '__main__':
    if not __debug__:
        raise SystemExit('Assertions required')
    main()

