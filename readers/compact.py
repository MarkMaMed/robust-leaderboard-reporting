#!/usr/bin/env python3
"""Exhaustively certify a finite instance of the full-list reader separation."""

import argparse
from fractions import Fraction
from hashlib import sha256
from itertools import combinations, permutations
import json
from math import comb, log

import numpy as np


PAIRINGS = (((0, 1), (2, 3)), ((0, 2), (1, 3)), ((0, 3), (1, 2)))


def cuts_isolate_intervals():
    """Enumerate cut pairs for each of the 24 relative orders of four endpoints."""
    success_counts = [0, 0, 0]
    for order in permutations(range(4)):
        reproduced = set()
        for forward in range(5):
            for reverse in range(5):
                # Calculate increments directly in the forward and reversed lists.
                a = set(order[forward:])
                b = set(order[::-1][reverse:])
                increments = {j: int(j in a) + int(j in b) for j in order}
                smallest = min(increments.values())
                reproduced.add(frozenset(j for j in order if increments[j] > smallest))

        # Taking out a common minimum identifies the full and empty intervals.
        intervals = {frozenset()}
        intervals.update(
            frozenset((order + order)[start:start + size])
            for start in range(4) for size in range(1, 4)
        )
        assert reproduced == intervals
        positions = {endpoint: index for index, endpoint in enumerate(order)}
        for i, (win, lose) in enumerate(PAIRINGS):
            exists = frozenset(win) in reproduced
            assert exists == (frozenset(lose) in reproduced)
            low, high = sorted(positions[a] for a in win)
            between = sum(low < positions[b] < high for b in lose)
            assert exists == (between != 1)
            success_counts[i] += int(exists)

    assert success_counts == [16, 16, 16]
    # For either singleton, membership in every order's interval family is proved above.
    # The one-sided Bernoulli tail uses 2/3 - 11/17 and 17q/2 trials.
    deviation = Fraction(2, 3) - Fraction(11, 17)
    assert deviation == Fraction(1, 51)
    assert 2 * Fraction(17, 2) * deviation**2 == Fraction(1, 153)
    return success_counts


def sample_comparison_bits(methods, blocks, seed, batch_size):
    """Sample independent strict orders and pack each pairwise orientation in a bitset."""
    rng = np.random.Generator(np.random.PCG64(seed))
    vertices = np.arange(methods, dtype=np.uint16)
    a, b = np.triu_indices(methods, k=1)
    storage = np.empty((len(a), (blocks + 7) // 8), dtype=np.uint8)
    digest = sha256()
    for start in range(0, blocks, batch_size):
        stop = min(start + batch_size, blocks)
        base = np.broadcast_to(vertices, (stop - start, methods))
        orders = rng.permuted(base, axis=1)
        assert np.array_equal(np.sort(orders, axis=1), base)
        digest.update(orders.astype("<u2", copy=False).tobytes())
        positions = np.empty_like(orders)
        positions[np.arange(stop - start)[:, None], orders] = vertices
        before = positions[:, a] < positions[:, b]
        storage[:, start // 8:(stop + 7) // 8] = np.packbits(before, axis=0, bitorder="little").T

    return (
        {(int(i), int(j)): int.from_bytes(row.tobytes(), "little")
         for i, j, row in zip(a, b, storage)},
        digest.hexdigest(),
    )


def count_adjacency(bits, methods, blocks, target):
    """Check each unordered four-set and both winner choices per direction pairing."""
    full = (1 << blocks) - 1
    minimum = [blocks, blocks, blocks]
    maximum = [0, 0, 0]
    weakest = [None, None, None]
    checked = 0

    def before(a, b):
        return bits[a, b] if a < b else full ^ bits[b, a]

    for endpoints in combinations(range(methods), 4):
        a, b, c, d = endpoints
        partitions = (((a, b), (c, d)), ((a, c), (b, d)), ((a, d), (b, c)))
        adjacency = []
        for i, ((first, second), (third, fourth)) in enumerate(partitions):
            # Two endpoints separate the winners on the circle exactly when
            # one of them, but not both, is between the winners on the line.
            between_third = before(first, third) ^ before(second, third)
            between_fourth = before(first, fourth) ^ before(second, fourth)
            count = blocks - (between_third ^ between_fourth).bit_count()
            adjacency.append(count)
            if weakest[i] is None or count < minimum[i]:
                minimum[i], weakest[i] = count, endpoints
            maximum[i] = max(maximum[i], count)
        assert sum(adjacency) == 2 * blocks
        for i, _ in enumerate(partitions):
            # A direction pairing cannot pick both winners from the same direction.
            # The two other partitions encode the two possible winner sets up to
            # simultaneously reversing the two directions.
            for j, count in enumerate(adjacency):
                if i != j:
                    assert count >= target, (endpoints, i, j, count, target)
        checked += 1
    assert checked == comb(methods, 4)
    return dict(
        four_endpoint_sets=checked,
        complementary_winner_partitions=3 * checked,
        winner_choices_by_direction_pairing=6 * checked,
        directed_pairs_checked=12 * checked,
        minimum_adjacent_blocks=min(minimum),
        maximum_adjacent_blocks=max(maximum),
        minimum_by_partition=minimum,
        weakest_endpoints_zero_based=weakest,
    )


def direct_counts_for_weakest(methods, blocks, seed, batch_size, weakest):
    """Recheck the three extremal witnesses by sorting the relative positions."""
    rng = np.random.Generator(np.random.PCG64(seed))
    vertices = np.arange(methods, dtype=np.uint16)
    counts = [0, 0, 0]
    for start in range(0, blocks, batch_size):
        stop = min(start + batch_size, blocks)
        base = np.broadcast_to(vertices, (stop - start, methods))
        # The independent path recovers positions by sorting permutation rows.
        where = np.argsort(rng.permuted(base, axis=1), axis=1)
        for i, endpoints in enumerate(weakest):
            relative_orders = np.argsort(where[:, endpoints], axis=1)
            relative_positions = np.argsort(relative_orders, axis=1)
            first, second = PAIRINGS[i][0]
            distance = abs(relative_positions[:, first] - relative_positions[:, second])
            # On a four-cycle only a linear distance of two is nonadjacent.
            counts[i] += int(np.count_nonzero(distance != 2))
    return counts


def verify_leads(r, q, target):
    """Reconstruct old leads, certify failure windows, and check fixed margins."""
    length = 6 * r
    b = length
    a_block = tuple(range(length))
    first = a_block + (b,)
    second_forward = (b,) + a_block
    second_reverse = (b,) + a_block[::-1]
    ranks1 = tuple(first.index(k) for k in range(length + 1))
    ranks2 = tuple(second_forward.index(k) + second_reverse.index(k) for k in range(length + 1))
    signal = Fraction(3, 20)
    tau, old_target, post_target = Fraction(1, 4), Fraction(3, 10), -Fraction(1, 20)
    neutral_per_criterion = Fraction(17, 40)

    def endpoints(i, j):
        return signal * (ranks2[j] - ranks2[i]) / 2, signal * (ranks1[j] - ranks1[i])

    eligible = 0
    for i, j in permutations(range(length + 1), 2):
        at_zero, at_one = endpoints(i, j)
        if max(at_zero, at_one) >= tau:
            eligible += 1
            assert min(at_zero, at_one) <= old_target <= max(at_zero, at_one)

    assert target == 11 * q // 2
    isolated_each = 3 * q // 2
    assert target + 2 * isolated_each == 17 * q // 2
    guaranteed_decrease = Fraction(target + isolated_each, 20 * q)
    assert guaranteed_decrease == Fraction(7, 20)
    assert old_target - guaranteed_decrease == post_target
    assert old_target - neutral_per_criterion <= post_target

    windows, separation = [], []
    previous_end = None
    for i in range(0, length, 6):
        at_zero, at_one = endpoints(i, b)
        assert at_zero == -Fraction(3 * (length + 1), 40)
        assert at_one == Fraction(3 * (length - i), 20)
        slope = at_one - at_zero
        low = (tau - at_zero) / slope
        high = min(Fraction(1), (neutral_per_criterion + signal - at_zero) / (slope + signal))
        assert Fraction(1, 3) < low <= high
        if previous_end is not None:
            assert previous_end < low
            separation.append(low - previous_end)
        previous_end = high

        weight = (old_target - at_zero) / slope
        assert low <= weight <= high
        # Inserting immediately after b drops the gap by one in every neutral
        # reversal block and on the criterion-two signal rows only.
        after = old_target - neutral_per_criterion - signal * (1 - weight)
        assert after <= post_target
        windows.append(dict(winner=i + 1, start=str(low), end=str(high),
                            witness_weight=str(weight), fixed_entrant_new_lead=str(after)))
    assert len(windows) == r
    return dict(
        eligible_directions=eligible,
        failure_windows=windows,
        minimum_gap_between_windows=str(min(separation)),
        old_lead=str(old_target),
        new_lead_upper_bound=str(post_target),
        decrease_floor=str(guaranteed_decrease),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--r", type=int, default=8)
    parser.add_argument("--q", type=int, default=3000)
    parser.add_argument("--seed", type=int, default=14)
    parser.add_argument("--batch-size", type=int, default=1024)
    args = parser.parse_args()
    if not __debug__:
        parser.error("Enable Python assertions.")
    if args.r < 2 or args.q < 2 or args.q % 2 or args.seed < 0:
        parser.error("Use r ≥ 2, a positive even q, and a nonnegative seed.")
    if args.batch_size < 8 or args.batch_size % 8:
        parser.error("Use a positive batch size divisible by eight.")
    methods = 6 * args.r + 1
    if methods > np.iinfo(np.uint16).max:
        parser.error("This finite checker stores methods as unsigned 16-bit integers.")
    blocks = 17 * args.q // 2
    target = 11 * args.q // 2
    exact_permutation_successes = cuts_isolate_intervals()
    bits, orders_digest = sample_comparison_bits(methods, blocks, args.seed, args.batch_size)
    counts = count_adjacency(bits, methods, blocks, target)
    weakest = counts["weakest_endpoints_zero_based"]
    direct = direct_counts_for_weakest(methods, blocks, args.seed, args.batch_size, weakest)
    assert direct == counts["minimum_by_partition"]
    leads = verify_leads(args.r, args.q, target)
    log_bound = 4 * log(methods) - args.q / 153
    evidence = dict(
        r=args.r, methods=methods, q=args.q, seed=args.seed, cases=20 * args.q,
        reversal_blocks=blocks, adjacency_threshold=target, order_sha256=orders_digest,
        numpy=np.__version__, successes_in_24_relative_orders=exact_permutation_successes,
        log_union_bound=log_bound, weakest_direct_counts=direct,
        **counts, **leads,
    )
    print(json.dumps(evidence, indent=2))


if __name__ == "__main__":
    main()
