"""Exact check of the full-list construction under rho = 1/4.

The two neutral orders per block cancel old leads. Choose the same entrant
cuts on both criteria, last place on signal cases. The block witnesses and
matching concentration argument in README.md then apply with this script's
neutral fraction and positive slack. Every matching or star receives its
own common entrant, and its directions may use separate weights.
"""

from fractions import Fraction
from math import comb, lcm

U = Fraction(2, 501)
V = Fraction(1, 200)
W = Fraction(1, 1000)
NEUTRAL = 1 - U - V - W
TAU = Fraction(1, 4)
OLD = Fraction(313, 1250)
NEW = -Fraction(1, 1000)
LOW_WEIGHT = Fraction(3, 8)
HIGH_WEIGHT = Fraction(5, 8)
SPACING = 2000


def check_case_counts():
    cases = 2 * lcm(U.denominator, V.denominator, W.denominator)
    counts = [cases * part for part in (U, V, W, NEUTRAL)]
    assert all(count.denominator == 1 for count in counts)
    assert all(count % 2 == 0 for count in counts[1:])
    assert counts[-1] // 2 == 495994
    assert all(
        any(part * size % 2 for part in (V, W, NEUTRAL))
        for size in range(cases // 2, cases, cases // 2)
    )
    print(f"Case granularity {cases}, neutral block granularity {counts[-1] // 2}")


def check_decrease():
    size = 8
    matching_case_drop = Fraction(
        sum(comb(2 * size, size + height) for height in range(1, size + 1)),
        size * comb(2 * size, size),
    )
    matching_slack = NEUTRAL * matching_case_drop - (OLD - NEW)
    assert matching_slack > 0
    assert NEUTRAL / 2 > OLD - NEW

    gap_floor = SPACING * U * (W / 2) / (U + V / 2)
    drop_ceiling = NEUTRAL / 2 + U + V + W
    assert gap_floor > Fraction(3, 5)
    assert drop_ceiling < Fraction(101, 200)
    assert gap_floor > drop_ceiling - TAU
    print(f"Expected matching slack {matching_slack}")
    print(f"Lower bound on qualifying adjacent gap {gap_floor}")
    print(f"Upper bound on any old-to-new drop {drop_ceiling}")


def ranks(order):
    return {endpoint: rank for rank, endpoint in enumerate(order, 1)}


def signal_criteria(length):
    a_order = tuple(range(1, length + 1))
    b = 0
    u_forward = a_order + (b,)
    v_orders = (u_forward, a_order[::-1] + (b,))
    w_orders = ((b,) + a_order, (b,) + a_order[::-1])
    return (
        ((U, u_forward),)
        + tuple((V / 2, order) for order in v_orders)
        + tuple((W / 2, order) for order in w_orders),
        ((U, u_forward[::-1]),)
        + tuple((V / 2, order[::-1]) for order in v_orders)
        + tuple((W / 2, order) for order in w_orders),
    )


def signal_ranks(orders, length):
    average = [Fraction() for _ in range(length + 1)]
    for probability, order in orders:
        for endpoint, rank in ranks(order).items():
            average[endpoint] += probability * rank
    return average


def check_qualifying_weight(criterion_two, criterion_one, lo=LOW_WEIGHT, hi=HIGH_WEIGHT):
    old_at_low = lo * criterion_one + (1 - lo) * criterion_two
    old_at_high = hi * criterion_one + (1 - hi) * criterion_two
    if max(old_at_low, old_at_high) < TAU:
        return False
    assert min(old_at_low, old_at_high) < 0
    assert max(old_at_low, old_at_high) > OLD
    weight = (OLD - criterion_two) / (criterion_one - criterion_two)
    assert lo <= weight <= hi
    assert weight * criterion_one + (1 - weight) * criterion_two == OLD
    return True


def check_signal(report_size):
    length = SPACING * report_size
    signal_one, signal_two = signal_criteria(length)
    mean_one = signal_ranks(signal_one, length)
    mean_two = signal_ranks(signal_two, length)
    # These adjacent increments give every A-to-A gap by summation.
    for endpoint in range(1, length):
        assert mean_one[endpoint + 1] - mean_one[endpoint] == U
        assert mean_two[endpoint + 1] - mean_two[endpoint] == -U
    a_gap_classes = 0
    for distance in range(1, length):
        qualified = check_qualifying_weight(-U * distance, U * distance)
        assert qualified == (distance >= 251)
        assert check_qualifying_weight(-U * distance, U * distance, 0, 1) == (distance >= 63)
        a_gap_classes += qualified

    for endpoint in range(1, length + 1):
        d = U * (length + 1 - endpoint) + V * Fraction(length + 1, 2)
        bias = W * Fraction(length + 1, 2)
        lead_one = mean_one[0] - mean_one[endpoint]
        lead_two = mean_two[0] - mean_two[endpoint]
        assert (lead_one, lead_two) == (d - bias, -d - bias)
        assert d / 4 - bias > Fraction(1, 2)
        assert check_qualifying_weight(lead_two, lead_one)
        assert check_qualifying_weight(-lead_two, -lead_one)

    drop_ceiling = NEUTRAL / 2 + U + V + W
    previous_upper = Fraction(1, 2)
    for endpoint in range(1, length + 1, SPACING):
        at_one = mean_one[0] - mean_one[endpoint]
        at_zero = mean_two[0] - mean_two[endpoint]
        slope = at_one - at_zero
        lower = (TAU - at_zero) / slope
        upper = (drop_ceiling - at_zero) / slope
        assert previous_upper < lower <= upper < HIGH_WEIGHT
        previous_upper = upper
    print(
        f"r={report_size} checked {a_gap_classes} qualifying A gap classes "
        f"and all {2 * length} directions involving b"
    )


def main():
    check_case_counts()
    check_decrease()
    full_min = U * 63
    restricted_min = (2 * HIGH_WEIGHT - 1) * U * 251
    assert full_min == Fraction(252, 1002) > OLD > TAU > U * 62
    assert restricted_min == Fraction(251, 1002) > OLD > TAU > (2 * HIGH_WEIGHT - 1) * U * 250
    print(f"Minimum eligible A gap endpoints: full={full_min}, restricted={restricted_min}")
    for report_size in (2, 3, 10):
        check_signal(report_size)
    print("All exact restricted-simplex checks passed.")


if __name__ == "__main__":
    main()
