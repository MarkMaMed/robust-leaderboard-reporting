"""Exact replay of the finite-reader star with path-constrained entrants."""

from argparse import ArgumentParser
from dataclasses import dataclass
from itertools import combinations, permutations
from math import comb


@dataclass(frozen=True)
class Block:
    order: tuple
    count: int
    role: str = "default"
    candidate: int = -1


def inverse(order):
    positions = [0] * len(order)
    for rank, method in enumerate(order):
        positions[method] = rank
    return tuple(positions)


def make_blocks(h, r):
    if type(h) is not int or type(r) is not int or h < 2 or r < h:
        raise ValueError("Require integers r >= h >= 2.")
    H = 2 * h + 1
    M, C = 6 * H * H, 3 * H * H
    T = M * (r + 1)
    A, B = tuple(range(r)), r
    ahead = (B, *A)
    p = T - 2
    blocks = [Block(ahead, p, "baseline"), Block(ahead[::-1], p)]
    for i in A:
        private = tuple(j for j in A if j != i) + (B, i)
        blocks.extend((Block(private, M, "private", i), Block(private[::-1], M)))
    blocks.extend((Block((*A, B), M), Block((*A[::-1], B), M)))
    return H, M, T, C, blocks


def rank_drop(order):
    """Attach the labelled entrant immediately after B using an integer score."""
    B = len(order) - 1
    newcomer = B + 1
    old = inverse(order)
    scores = tuple(2 * rank for rank in old)
    score = scores[B] + 1
    total_scores = (*scores, score)
    expanded = tuple(sorted(range(len(total_scores)), key=total_scores.__getitem__))
    assert len(set(total_scores)) == len(total_scores)
    new = inverse(expanded)
    assert new[newcomer] == old[B] + 1
    return tuple((old[B] - old[a]) - (new[B] - new[a]) for a in range(B))


def weights_reader(H, b):
    return b * H, b * b, H * H - b * H - b * b


def label_shift(H, a):
    return 1 - 2 * a * a + 4 * a * H, 1 - 2 * a * a - 2 * H * H, 1 - 2 * a * a


def build_dag(h, r):
    """State (i,t) considers the first i candidates and has used labels 1..t."""
    edges = {}
    for i in range(r + 1):
        for t in range(min(i, h) + 1):
            if i == r:
                edges[i, t] = ()
                continue
            outgoing = [((i + 1, t), None)]
            if t < h:
                outgoing.append(((i + 1, t + 1), (i, t + 1)))
            edges[i, t] = tuple(outgoing)
    return edges


def path_subsets(edges, r):
    pending = [((0, 0), ())]
    while pending:
        state, labels = pending.pop()
        if state[0] == r:
            yield labels
            continue
        for target, label in edges[state]:
            pending.append((target, labels if label is None else (*labels, label)))


def bounded_losses(edges, r, reported, fail):
    # Dynamic program over the literal DAG, counting each failed report once.
    depth = {(0, 0): 0}
    for state, transitions in edges.items():
        if state not in depth:
            continue
        for target, label in transitions:
            delta = int(label is not None and label[0] in reported and fail(label))
            depth[target] = max(depth.get(target, -1), depth[state] + delta)
    return max(v for (i, _), v in depth.items() if i == r)


def verify(h, r, exhaustive=False):
    H, M, T, C, blocks = make_blocks(h, r)
    n = sum(block.count for block in blocks)
    assert n == 4 * (T - 1)
    sums = [0] * (r + 1)
    for block in blocks:
        assert block.count > 0
        assert sorted(block.order) == list(range(r + 1))
        for method, rank in enumerate(inverse(block.order)):
            sums[method] += block.count * rank
    domain = [weights_reader(H, b) for b in range(1, h + 1)]
    assert all(min(w) > 0 and sum(w) == H * H for w in domain)
    assert len(set(domain)) == h
    eligible = set()
    for a, b in permutations(range(r + 1), 2):
        total = sums[b] - sums[a]
        if any(4 * sum(total * coordinate for coordinate in w) >= n * H * H for w in domain):
            eligible.add((a, b))
    assert eligible == {(i, r) for i in range(r)}
    assert [sums[r] - sums[i] for i in range(r)] == [T] * r

    actual_basis = [0] * r
    private_effects = {}
    for block in blocks:
        if block.role == "baseline":
            repeats = T - C
            assert 0 <= repeats <= block.count
            actual_basis = [repeats * k for k in rank_drop(block.order)]
        elif block.role == "private":
            i = block.candidate
            decline = rank_drop(block.order)
            assert decline == tuple(int(j == i) for j in range(r))
            for a in range(1, h + 1):
                u = label_shift(H, a)
                counts = tuple(C + value for value in u)
                assert all(0 <= count <= block.count for count in counts)
                for b, w in enumerate(domain, 1):
                    weighted = sum(x * y for x, y in zip(counts, w))
                    assert weighted - C * H * H == (1 - 2 * (a - b)**2) * H * H
                    private_effects[i, a, b] = weighted
    assert actual_basis == [T - C] * r
    for i in range(r):
        assert (T - actual_basis[i]) * H * H == C * H * H > 0
        for a in range(1, h + 1):
            for b in range(1, h + 1):
                post = (T - actual_basis[i]) * H * H - private_effects[i, a, b]
                assert post == (2 * (a - b)**2 - 1) * H * H
                assert (post < 0) == (post <= 0) == (a == b)

    dag = build_dag(h, r)
    assert len(dag) <= (r + 1) * (h + 1)
    reported = set(range(r))
    for b in range(1, h + 1):
        assert bounded_losses(dag, r, reported, lambda label: label[1] == b) == 1
    assert bounded_losses(dag, r, reported, lambda label: True) == h
    if exhaustive:
        expected_paths = {
            tuple((candidate, label) for label, candidate in enumerate(chosen, 1))
            for count in range(h + 1) for chosen in combinations(range(r), count)
        }
        visited_paths = list(path_subsets(dag, r))
        assert len(visited_paths) == len(expected_paths) and set(visited_paths) == expected_paths
        across_by_size = [set() for _ in range(r + 1)]
        per_by_size = [set() for _ in range(r + 1)]
        for count in range(r + 1):
            for chosen in combinations(range(r), count):
                listed = set(chosen)
                across = bounded_losses(dag, r, listed, lambda label: True)
                per = max(bounded_losses(dag, r, listed, lambda label: label[1] == b)
                          for b in range(1, h + 1))
                across_by_size[count].add(across)
                per_by_size[count].add(per)
            assert across_by_size[count] == {min(count, h)} and per_by_size[count] == {int(count > 0)}
        for budget in range(h + 2):
            per = max(i for i, losses in enumerate(per_by_size) if max(losses) <= budget)
            across = max(i for i, losses in enumerate(across_by_size) if max(losses) <= budget)
            assert per == (r if budget else 0)
            assert across == (r if budget >= h else budget)
    return {
        "h": h, "r": r, "cases": n, "old_order_blocks": len(blocks), "states": len(dag),
        "arcs": sum(map(len, dag.values())), "eligible": len(eligible),
        "all_paths": sum(comb(r, t) for t in range(h + 1)),
        "exhaustive_subsets": (1 << r) if exhaustive else 0,
    }


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--case", type=int, nargs=2, metavar=("H", "R"), action="append")
    parser.add_argument("--exhaustive", action="store_true")
    args = parser.parse_args()
    if not __debug__:
        parser.error("Enable Python assertions.")
    for h, r in args.case or ((2, 2), (2, 5), (3, 4), (4, 6), (6, 9), (8, 12)):
        print(verify(h, r, exhaustive=args.exhaustive), flush=True)


if __name__ == "__main__":
    main()

