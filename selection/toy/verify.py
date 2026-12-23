"""Exact direct-reranking verification for the synthetic two-metric examples."""
from fractions import Fraction as F
from itertools import combinations, permutations, product
import json
from pathlib import Path

EXAMPLES = {
    "three_incumbents_two_cases": (
        (((1, 2, 0), (0, 2, 1)), ((0, 1, 2), (1, 0, 2))),
        ((1, 2), (2, 1)), (2, 4, 1, 1, 1),
    ),
    "four_incumbents_one_case": (
        (((0, 3, 1, 2),), ((1, 0, 2, 3),)),
        ((3,), (1,)), (7, 4, 1, 1, 1),
    ),
    "three_incumbents_three_cases": (
        (((0, 2, 1), (1, 0, 2), (2, 1, 0)),
         ((1, 0, 2), (2, 0, 1), (1, 0, 2))),
        ((1, 0, 1), (0, 0, 0)), (2, 2, 1, 1, 1),
    ),
    "three_incumbents_four_cases_active_penalty": (
        (((0, 2, 1), (0, 1, 2), (1, 2, 0), (0, 1, 2)),
         ((1, 2, 0), (1, 2, 0), (2, 0, 1), (2, 0, 1))),
        ((0, 0, 0, 3), (1, 0, 2, 2)), (3, 4, 2, 2, 2),
    ),
    "four_incumbents_three_cases": (
        (((3, 0, 1, 2), (1, 0, 2, 3), (2, 0, 1, 3)),
         ((2, 1, 3, 0), (0, 2, 1, 3), (0, 2, 3, 1))),
        ((4, 4, 4), (1, 1, 1)), (6, 16, 4, 2, 2),
    ),
}


def sums(board, *, clone=None, actual=None):
    """Competition ranks count all strictly better entrants."""
    def scores(metric, case, row):
        if clone is not None:
            return row + (row[clone],)
        if actual is not None:
            return tuple(2 * value for value in row) + (2 * actual[metric][case] - 1,)
        return row

    out = []
    for m, rows in enumerate(board):
        totals = [0] * len(rows[0])
        for k, row in enumerate(rows):
            assert sorted(row) == list(range(len(row)))
            values = scores(m, k, row)
            for a in range(len(row)):
                totals[a] += sum(value < values[a] for value in values)
        out.append(totals)
    return out


def mix(vec, t):
    return t * vec[0] + (1 - t) * vec[1]


def witnesses(q, b):
    """All sign changes occur at rational roots of the two affine forms."""
    cuts = sorted(
        {F(0), F(1)}
        | {F(-y, x - y) for x, y in (q, b) if x != y and 0 < F(-y, x - y) < 1}
    )
    mids = [(a + z) / 2 for a, z in zip(cuts, cuts[1:])]
    weak = next((t for t in cuts + mids if mix(q, t) >= 0 and mix(b, t) <= 0), None)
    strict = next((t for t in mids if mix(q, t) > 0 and mix(b, t) < 0), None)
    if strict is not None:
        assert weak is not None
    return weak, strict


def directions(board):
    old = sums(board)
    case_count = len(board[0])
    qs = {}
    for a, b in permutations(range(len(board[0][0])), 2):
        q = tuple(4 * (metric[b] - metric[a]) - case_count for metric in old)
        if max(q) >= 0:
            qs[chr(65 + a) + chr(65 + b)] = (a, b, q)
    return qs


def failures(board, dirs, *, clone=None, actual=None):
    new = sums(board, clone=clone, actual=actual)
    profiles = {}
    for name, (a, b, q) in dirs.items():
        post = tuple(metric[b] - metric[a] for metric in new)
        weak, strict = witnesses(q, post)
        profiles[name] = {
            "post": post, "weak": weak, "strict": strict,
            "strict_q": None if strict is None else mix(q, strict),
            "strict_post": None if strict is None else mix(post, strict),
        }
    return profiles


def edges(profiles, mode):
    return set(combinations(sorted(d for d, r in profiles.items() if r[mode] is not None), 2))


def training(board):
    dirs = directions(board)
    clone_records = {
        chr(65 + i): failures(board, dirs, clone=i) for i in range(len(board[0][0]))
    }
    weak_edges = set().union(*(edges(row, "weak") for row in clone_records.values()))
    strict_edges = set().union(*(edges(row, "strict") for row in clone_records.values()))
    equal = {d for d, (_, _, q) in dirs.items() if mix(q, F(1, 2)) >= 0}
    fragile = {
        d for d in equal
        if any(mix(row[d]["post"], F(1, 2)) <= 0 for row in clone_records.values())
    }

    def value(selected):
        coverage = len(set(selected) & equal) - bool(set(selected) & fragile)
        exact = min(
            sum(mix(row[d]["post"], F(1, 2)) > 0 for d in set(selected) & equal)
            for row in clone_records.values()
        )
        assert coverage == exact
        return coverage

    subsets = [
        row for k in range(len(dirs) + 1) for row in combinations(sorted(dirs), k)
        if not (set(combinations(row, 2)) & weak_edges)
    ]
    length = max(map(len, subsets))
    longest = [row for row in subsets if len(row) == length]
    scores = {row: value(row) for row in longest}
    best = [row for row in longest if scores[row] == max(scores.values())]
    return dirs, clone_records, weak_edges, strict_edges, equal, fragile, scores, best


def flags(selected, graph):
    return bool(set(combinations(selected, 2)) & graph)


def placements(board):
    stops = range(len(board[0][0]) + 1)
    cases = len(board[0])
    return ((at[:cases], at[cases:]) for at in product(stops, repeat=2 * cases))


def certify(board, actual, expected):
    dirs, clone_records, graph, strict_graph, equal, fragile, scores, best = training(board)
    held = failures(board, dirs, actual=actual)
    held_graph = edges(held, "weak")

    assert graph == strict_graph
    assert held_graph == edges(held, "strict")
    assert all(sum(q) != 0 for _, _, q in dirs.values())
    assert all(sum(row[d]["post"]) != 0 for row in clone_records.values() for d in equal)
    assert all(max(q) > 0 for _, _, q in dirs.values())
    assert (len(best[0]), len(scores), sum(flags(s, held_graph) for s in scores),
            len(best), sum(flags(s, held_graph) for s in best)) == expected
    raw_counts = {s: len(set(s) & equal) for s in scores}
    raw_best = [s for s in scores if raw_counts[s] == max(raw_counts.values())]
    if len(board[0]) == 4:
        assert fragile and len(raw_best) == 4
        assert sum(flags(s, held_graph) for s in raw_best) == 2
        assert {scores[s] for s in raw_best} == {0, 1}
    placement_distribution = {}
    for at in placements(board) if len(board[0]) < 4 else ():
        records = failures(board, dirs, actual=at)
        actual_conflicts = edges(records, "weak")
        counts = f"{sum(flags(s, actual_conflicts) for s in scores)}/{len(scores)} -> {sum(flags(s, actual_conflicts) for s in best)}/{len(best)}"
        placement_distribution[counts] = placement_distribution.get(counts, 0) + 1

    return {
        "incumbent_ranks_by_metric_case_then_incumbent": board,
        "strict_held_out_insertion_positions_by_metric_case": actual,
        "qualification_vectors": {d: q for d, (_, _, q) in dirs.items()},
        "all_clone_proofs_by_incumbent": clone_records,
        "held_out_proof": held,
        "training_edges": sorted(graph),
        "held_out_edges": sorted(held_graph),
        "equal_qualified": sorted(equal),
        "equal_fragile": sorted(fragile),
        "all_longest_lists": [
            {"list": s, "secondary_score": scores[s],
             "equal_qualified_count": raw_counts[s], "raw_coverage_optimal": s in raw_best,
             "lex_optimal": s in best, "held_out_violation": flags(s, held_graph)}
            for s in scores
        ],
        "all_strict_held_out_placement_counts_by_risk_change": placement_distribution or None,
    }


def exhaust_three_incumbents_one_case():
    """Exhaust every metric rank pair and every actual placement, including weak ties."""
    count = raises = forces = boards_with_changed_optima = 0
    orders = tuple(permutations(range(3)))
    for first, second in product(orders, repeat=2):
        board = ((first,), (second,))
        dirs, _, _, _, _, _, scores, best = training(board)
        boards_with_changed_optima += len(scores) != len(best)
        for at in placements(board):
            actual = edges(failures(board, dirs, actual=at), "weak")
            primary = F(sum(flags(s, actual) for s in scores), len(scores))
            secondary = F(sum(flags(s, actual) for s in best), len(best))
            count += 1
            raises += secondary > primary
            forces += secondary == 1 and primary < 1
    assert count == 576 and raises == 0 and forces == 0
    return dict(boards=len(orders)**2, evaluated_releases=count,
                boards_with_changed_optima=boards_with_changed_optima,
                raises=raises, forces=forces)


if __name__ == "__main__":
    doc = {
        "examples": {name: certify(*spec) for name, spec in EXAMPLES.items()},
        "exhaustive_smaller_dimension": exhaust_three_incumbents_one_case(),
    }
    from argparse import ArgumentParser

    parser = ArgumentParser(description="Verify exact counterexamples and regenerate their certificate.")
    parser.add_argument("--output", type=Path, default=Path("certificate.json"))
    args = parser.parse_args()
    args.output.write_text(json.dumps(doc, indent=2, default=str) + "\n")
    for name, (_, _, result) in EXAMPLES.items():
        length, longest, exposed, secondary, exposed_secondary = result
        print(f"{name}: length {length}, risk {exposed}/{longest} -> {exposed_secondary}/{secondary}")
    print(doc["exhaustive_smaller_dimension"])
