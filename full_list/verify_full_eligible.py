"""Verify the three-order construction with exact integer rank sums."""

from bisect import bisect_left, bisect_right
from collections import Counter
from itertools import combinations
from math import comb
from random import Random


def original_orders(vertex_count, oriented_edges):
    vertices = range(1, vertex_count + 1)
    dummies = [(v, h) for v in vertices for h in range(1, 4)]
    edge_numbers = range(1, len(oriented_edges) + 1)
    orders = []
    for coordinate in (0, 1):
        orders.append([
            [
                ("a", v),
                *[("e", e) for e, ends in enumerate(oriented_edges, 1)
                  if ends[coordinate] == v],
                ("b", v),
            ]
            for v in vertices
        ] + [[("d", v, h)] for v, h in dummies])
    orders.append([
        [("b", v), *[("d", v, h) for h in range(1, 4)], ("a", v)]
        for v in vertices
    ] + [[("e", e)] for e in edge_numbers])
    return orders


def verify_expanded_ranks(orders, slots, spacer_blocks, rank_sum, spacer_score):
    """Stream the three full orders and count ranks directly."""
    original_scores = Counter()
    spacer_scores = [0] * (9 * spacer_blocks)
    internal_positions = [
        (i, (i + 4) % 9, 12 - i - (i + 4) % 9) for i in range(9)
    ]
    for case, (order, row) in enumerate(zip(orders, slots)):
        core_at_slot = dict(zip(row, order))
        spacer_order = sorted(range(9), key=lambda i: internal_positions[i][case])
        rank = 0
        for j in range(spacer_blocks):
            for i in core_at_slot.get(j, ()):
                rank += 1
                original_scores[i] += rank
            for i in spacer_order:
                rank += 1
                spacer_scores[9 * j + i] += rank
    assert all(score == rank_sum(i) for i, score in original_scores.items())
    assert all(score == spacer_score(i // 9)
               for i, score in enumerate(spacer_scores))


def verify(vertex_count, oriented_edges, expanded=False):
    p = vertex_count
    r = len(oriented_edges)
    orders = original_orders(p, oriented_edges)
    ranks = [
        {i: rank for rank, i in enumerate(
            (i for block in order for i in block), 1
        )}
        for order in orders
    ]
    methods = list(ranks[0])
    m_0 = len(methods)
    assert m_0 == 5 * p + r
    block_index = [
        {i: index for index, block in enumerate(order) for i in block}
        for order in orders
    ]
    scale = m_0 + 10
    dummy_start = 5 * p + (2 * p + 1) * r + 1
    vertex_slots = [scale * v for v in range(1, p + 1)]
    dummy_slots = [
        scale * (dummy_start + (p + 1) * dummy)
        for dummy in range(1, 3 * p + 1)
    ]
    edge_slots = [
        scale * (3 * p + (2 * p + 1) * e) for e in range(1, r + 1)
    ]
    slots = [vertex_slots + dummy_slots, vertex_slots + dummy_slots,
             vertex_slots + edge_slots]
    band = max(max(row) for row in slots) + 3
    spacer_blocks = 7 * band
    slots[2] = [x + 6 * band for x in slots[2]]
    spacer_residue = 15 + 2 * m_0

    def rank_sum(i):
        return sum(rank[i] + 9 * row[index[i]]
                   for rank, row, index in zip(ranks, slots, block_index))

    to_shift = [
        (0, ("a", v)) for v in range(1, p + 1)
    ] + [(2, ("e", e)) for e in range(1, r + 1)] + [
        (0, ("d", v, h))
        for v in range(1, p + 1) for h in range(1, 4)
    ]
    for order, i in to_shift:
        valid = [s for s in range(3)
                 if 9 <= (rank_sum(i) + 9 * s - spacer_residue) % 27 <= 17]
        assert len(valid) == 1
        slots[order][block_index[order][i]] += valid[0]

    for row in slots:
        assert all(x < y for x, y in zip(row, row[1:]))
    assert all(0 <= x < band for row in slots[:2] for x in row)
    assert all(6 * band <= x < spacer_blocks for x in slots[2])
    appearance_slots = sorted(
        x for order_slots, order in zip(slots, orders)
        for x, block in zip(order_slots, order) for _ in block
    )

    def spacer_score(j):
        return 27 * j + 15 + bisect_right(appearance_slots, j)

    for i in methods:
        score = rank_sum(i)
        after = bisect_left(range(spacer_blocks), score, key=spacer_score)
        assert 0 < after < spacer_blocks
        assert score - spacer_score(after - 1) >= 9
        assert spacer_score(after) - score >= 9
    assert spacer_score(band) == 27 * band + spacer_residue
    assert spacer_score(6 * band - 1) == 27 * (6 * band - 1) + spacer_residue

    if expanded:
        verify_expanded_ranks(orders, slots, spacer_blocks, rank_sum, spacer_score)

    intended = {frozenset((("a", v), ("b", v))) for v in range(1, p + 1)}
    for i, j in combinations(methods, 2):
        difference = abs(rank_sum(i) - rank_sum(j))
        if frozenset((i, j)) in intended:
            assert difference == 1
        else:
            assert difference >= 4

    conflicts = set()
    for deleted in methods:
        lost = []
        for v in range(1, p + 1):
            a, b = ("a", v), ("b", v)
            if deleted in (a, b):
                continue
            lead = rank_sum(b) - rank_sum(a)
            contributions = [
                int(rank[deleted] < rank[b]) - int(rank[deleted] < rank[a])
                for rank in ranks
            ]
            assert lead == 1
            if lead - sum(contributions) <= 0:
                lost.append(v)
        expected = sorted(oriented_edges[deleted[1] - 1]) if deleted[0] == "e" else []
        assert lost == expected
        conflicts.update(combinations(lost, 2))
    assert conflicts == {tuple(sorted(edge)) for edge in oriented_edges}

    stable_directions = (
        81 * comb(spacer_blocks, 2) + 9 * spacer_blocks * m_0 + comb(m_0, 2) - p
    )
    return spacer_blocks, stable_directions


def main():
    internal = [(i, (i + 4) % 9, 12 - i - (i + 4) % 9) for i in range(9)]
    assert all(sum(row) == 12 for row in internal)
    assert all(sorted(column) == list(range(9)) for column in zip(*internal))

    graphs = [
        ("Complete graph", 4, list(combinations(range(1, 5), 2)), 64),
        ("Complete bipartite graph", 6,
         [(u, v) for u in range(1, 4) for v in range(4, 7)], 16),
        ("Cube", 8, [(u + 1, v + 1) for u, v in combinations(range(8), 2)
                     if (u ^ v).bit_count() == 1], 16),
        ("Petersen graph", 10,
         [(u + 1, (u + 1) % 5 + 1) for u in range(5)] +
         [(u + 1, 6 + u) for u in range(5)] +
         [(u + 6, 6 + (u + 2) % 5) for u in range(5)], 16),
    ]
    rng = Random(0)
    for name, vertex_count, edges, orientation_count in graphs:
        assert len({frozenset(edge) for edge in edges}) == len(edges)
        assert all(sum(v in edge for edge in edges) == 3
                   for v in range(1, vertex_count + 1))
        orientation_codes = rng.sample(range(1 << len(edges)), orientation_count)
        profiles = set()
        for orientation_index, code in enumerate(orientation_codes):
            oriented = [
                edge[::-1] if code & (1 << edge_index) else edge
                for edge_index, edge in enumerate(edges)
            ]
            expand = vertex_count == 4 and orientation_index == 0
            profiles.add(verify(vertex_count, oriented, expanded=expand))
        assert len(profiles) == 1
        blocks, stable = profiles.pop()
        print(f"{name} on {vertex_count} vertices. Checked {orientation_count} orientations. "
              f"{blocks:,} spacer blocks and {stable:,} stable directions.")
        if vertex_count == 4:
            print("Directly reranked one expanded orientation in all three orders.")


if __name__ == "__main__":
    main()
