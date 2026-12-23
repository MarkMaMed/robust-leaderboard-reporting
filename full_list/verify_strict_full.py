"""Replay the 24-order strict-reversal full-list reduction on K4."""
from collections import defaultdict
from functools import partial
from itertools import combinations
from math import comb
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import verify_full_eligible as packed


def check_strict(orientation, orders, slots, spacer_blocks, rank_sum, spacer_score):
    methods = [item for block in orders[0] for item in block]
    vertices = [item[1] for item in methods if item[0] == 'a']
    original_count = len(methods)
    spacers = [('s', j, i) for j in range(spacer_blocks) for i in range(9)]
    methods.extend(spacers)
    ids = {item: i for i, item in enumerate(methods)}
    total = len(methods)

    internal_positions = [(i, (i + 4) % 9, 12 - i - (i + 4) % 9) for i in range(9)]
    permutations = [sorted(range(9), key=lambda i: internal_positions[i][t]) for t in range(3)]
    base = []
    for order, slot_row, permutation in zip(orders, slots, permutations):
        at_slot = dict(zip(slot_row, order))
        row = []
        for j in range(spacer_blocks):
            row.extend(ids[item] for item in at_slot.get(j, ()))
            row.extend(original_count + 9 * j + i for i in permutation)
        base.append(row)
    assert all(len(row) == total and len(set(row)) == total for row in base)

    def inverse(row):
        positions = [0] * total
        for pos, item in enumerate(row, 1):
            positions[item] = pos
        return positions

    old_ranks = [inverse(row) for row in base]
    old_scores = list(map(sum, zip(*old_ranks)))
    for i, item in enumerate(methods):
        expected = spacer_score(item[1]) if item[0] == 's' else rank_sum(item)
        assert old_scores[i] == expected

    # Pair each a,b, and keep each spacer block intact. Sort the blocks by old rank sum.
    intended = [(ids['a', v], ids['b', v]) for v in vertices]
    grouped = {i for pair in intended for i in pair}
    classes = [(a, b) for a, b in intended]
    classes += [(i,) for i in range(original_count) if i not in grouped]
    classes += [tuple(range(i, i + 9)) for i in range(original_count, total, 9)]
    classes.sort(key=lambda group: old_scores[group[0]])
    assert all(
        old_scores[right[0]] - old_scores[left[-1]] >= 4
        for left, right in zip(classes, classes[1:])
    )
    assert all(old_scores[b] - old_scores[a] == 1 for a, b in intended)

    extras = []
    for t, permutation in enumerate(permutations):
        row = []
        for group in classes:
            if len(group) == 9:
                row.extend(group[i] for i in permutation)
            elif len(group) == 2 and t < 2:
                row.extend(reversed(group))
            else:
                row.extend(group)
        assert len(row) == total and len(set(row)) == total
        extras.append(row)
    extra_ranks = [inverse(row) for row in extras]
    # Seven copies of every old order give the same rank sums as a factor of seven.
    new_scores = [7 * old + sum(extra) for old, *extra in zip(old_scores, *extra_ranks)]
    for group in classes:
        for pos in extra_ranks:
            assert max(pos[i] for i in group) - min(pos[i] for i in group) == len(group) - 1
        if len(group) == 9:
            assert len({new_scores[i] for i in group}) == 1
    assert all(new_scores[b] - new_scores[a] == 6 for a, b in intended)
    assert all(
        min(new_scores[i] for i in right) - max(new_scores[i] for i in left) > 24
        for left, right in zip(classes, classes[1:])
    )

    # Exhaust all distinct drop methods for the only vulnerable eligible directions.
    losses = defaultdict(list)
    for v, (a, b) in zip(vertices, intended):
        for dropped in range(total):
            if dropped in (a, b):
                continue
            old_loss = sum((pos[dropped] < pos[b]) - (pos[dropped] < pos[a]) for pos in old_ranks)
            extra_loss = sum((pos[dropped] < pos[b]) - (pos[dropped] < pos[a]) for pos in extra_ranks)
            assert extra_loss == 0
            if 6 - 7 * old_loss - extra_loss < 0:
                losses[dropped].append(v)
    for dropped in range(total):
        item = methods[dropped]
        expected = sorted(orientation[item[1] - 1]) if item[0] == 'e' else []
        assert sorted(losses.get(dropped, [])) == expected
    conflicts = {tuple(sorted(edge)) for lost in losses.values() for edge in combinations(lost, 2)}
    assert conflicts == {tuple(sorted(edge)) for edge in orientation}
    stable = comb(total, 2) - spacer_blocks * comb(9, 2) - len(intended)
    print(f'{total:,} methods, {len(conflicts)} intended conflicts, {stable:,} isolated directions.')


if __name__ == '__main__':
    if not __debug__:
        raise SystemExit('Assertions required')
    edges = list(combinations(range(1, 5), 2))
    for orientation in (edges, [edge[::-1] if i % 2 else edge for i, edge in enumerate(edges)]):
        packed.verify_expanded_ranks = partial(check_strict, orientation)
        packed.verify(4, orientation, expanded=True)

