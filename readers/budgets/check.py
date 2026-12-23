from fractions import Fraction
from itertools import combinations, permutations
from math import comb

TAU = Fraction(1, 4)
SIGNAL = Fraction(1, 101)
OLD = Fraction(251, 1000)
POST = Fraction(-1, 1000)


def first_maximum(signs):
    score = best_score = best_cut = 0
    for cut, sign in enumerate(signs, 1):
        score += sign
        if score > best_score:
            best_score = score
            best_cut = cut
    return best_score, best_cut


def expected_case_drop(size):
    return Fraction(
        sum(comb(2 * size, size + height) for height in range(1, size + 1)),
        size * comb(2 * size, size),
    )


def enumerate_bridges(size):
    blocks = 0
    total_score = 0
    hits = [0] * (size + 1)
    for positive in combinations(range(2 * size), size):
        positive = set(positive)
        signs = tuple(1 if pos in positive else -1 for pos in range(2 * size))
        score, _ = first_maximum(signs)
        reverse_score, _ = first_maximum(signs[::-1])
        blocks += 1
        total_score += score + reverse_score
        for height in range(score + 1):
            hits[height] += 1
    assert blocks == comb(2 * size, size)
    for height in range(size + 1):
        assert hits[height] == comb(2 * size, size + height)
    return Fraction(total_score, 2 * size * blocks)


def pair_drop(order, cut, winner, loser):
    # Recompute original and post-entry leads from ranks.
    old_ranks = {endpoint: rank for rank, endpoint in enumerate(order)}
    post_order = order[:cut] + (-1,) + order[cut:]
    new_ranks = {endpoint: rank for rank, endpoint in enumerate(post_order)}
    return old_ranks[loser] - old_ranks[winner] - (
        new_ranks[loser] - new_ranks[winner]
    )


def enumerate_labeled_pairs(size):
    totals = [0] * size
    for order in permutations(range(2 * size)):
        reverse = order[::-1]
        signs = tuple(1 if endpoint % 2 else -1 for endpoint in order)
        best, cut = first_maximum(signs)
        best_reverse, cut_reverse = first_maximum(signs[::-1])
        drops = []
        for pair in range(size):
            winner, loser = 2 * pair, 2 * pair + 1
            drop = pair_drop(order, cut, winner, loser) + pair_drop(
                reverse, cut_reverse, winner, loser
            )
            assert -1 <= drop <= 1
            drops.append(drop)
            totals[pair] += drop
        assert sum(drops) == best + best_reverse
    count = comb(2 * size, size)
    for value in range(2, size + 1):
        count *= value * value
    assert {Fraction(total, 2 * count) for total in totals} == {
        expected_case_drop(size)
    }
    return count


def check_stars():
    checks = 0
    for size in range(3, 9):
        # Fix leaf order by exchangeability and move the center past every leaf.
        leaves = tuple(range(1, size + 1))
        for center_index in range(size + 1):
            order = leaves[:center_index] + (0,) + leaves[center_index:]
            reverse = order[::-1]
            for direction in (-1, 1):
                cut = center_index + (direction == -1)
                cut_reverse = size - center_index + (direction == -1)
                for leaf in leaves:
                    winner, loser = (0, leaf) if direction == 1 else (leaf, 0)
                    assert pair_drop(order, cut, winner, loser) + pair_drop(
                        reverse, cut_reverse, winner, loser
                    ) == 1
                    checks += 1
    return checks


def check_signal(report_size):
    length = 101 * report_size
    b = length
    forward = tuple(range(length))
    first_criterion = {endpoint: rank for rank, endpoint in enumerate(forward + (b,))}
    second_forward = {endpoint: rank for rank, endpoint in enumerate((b,) + forward)}
    second_reverse = {
        endpoint: rank for rank, endpoint in enumerate((b,) + forward[::-1])
    }
    qualified = 0
    for winner in range(length + 1):
        for loser in range(length + 1):
            if winner == loser:
                continue
            at_one = SIGNAL * (first_criterion[loser] - first_criterion[winner])
            at_zero = SIGNAL * Fraction(
                second_forward[loser] - second_forward[winner]
                + second_reverse[loser] - second_reverse[winner],
                2,
            )
            if max(at_zero, at_one) < TAU:
                continue
            assert min(at_zero, at_one) <= 0
            assert max(at_zero, at_one) >= Fraction(51, 202) > OLD
            weight = (OLD - at_zero) / (at_one - at_zero)
            assert 0 <= weight <= 1
            assert weight * at_one + (1 - weight) * at_zero == OLD
            qualified += 1

    previous_upper = Fraction(1, 3)
    offset = -SIGNAL * Fraction(length + 1, 2)
    for index in range(1, length + 1, 101):
        slope = SIGNAL * Fraction(3 * length + 3 - 2 * index, 2)
        assert offset + slope >= TAU
        lower = (TAU - offset) / slope
        upper = ((1 + SIGNAL) / 2 - offset) / (slope + SIGNAL)
        assert previous_upper < lower <= upper < 1
        previous_upper = upper
    return qualified


def main():
    for size in range(1, 10):
        mean = enumerate_bridges(size)
        assert mean == expected_case_drop(size)
        print(f"s={size} exact mean decrease per edge and case {mean}")
    neutral_decrease = (1 - SIGNAL) * expected_case_drop(8)
    assert (1 - SIGNAL) / 2 >= OLD - POST
    assert neutral_decrease - (OLD - POST) == Fraction(79763, 64993500)
    assert expected_case_drop(9) < TAU
    assert 1 - TAU / expected_case_drop(8) == Fraction(593, 26333)
    assert (1 - Fraction(1, 45)) * expected_case_drop(8) > TAU
    assert (1 - Fraction(1, 41)) * expected_case_drop(8) < TAU

    print(f"Checked labeled order and reverse blocks {enumerate_labeled_pairs(4)}")
    print(f"Checked individual losses in star blocks {check_stars()}")
    for report_size in (2, 3):
        qualified = check_signal(report_size)
        print(f"Checked all {qualified} eligible directions at report size {report_size}")
    print("All exact checks passed.")


if __name__ == "__main__":
    main()
