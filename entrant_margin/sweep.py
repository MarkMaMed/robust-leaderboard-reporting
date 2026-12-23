"""Exact weak-loss conflict graphs for several rational qualification margins."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from fractions import Fraction
from gzip import GzipFile, open as gzip_open
from itertools import combinations, permutations
import json
import os
from pathlib import Path
from time import monotonic

import numpy as np

from core import matrix
from data import wei
from joint import clip
from one_correction import maxind
from run import certified, form, frontier, generating_simplex, profile, two_halfspaces
from verify import verify_optimum


MARGINS = tuple(Fraction(x) for x in ("1/10", "1/5", "1/4", "13/50", "3/10", "1/2"))
MODES = ("integer", "fractional", "independent")


def read_json(path):
    with gzip_open(path, "rt") as stream:
        return json.load(stream)


def write_json(path, data):
    temp = path.with_suffix(path.suffix + ".tmp")
    with temp.open("wb") as raw, GzipFile(fileobj=raw, filename="", mode="wb", mtime=0) as stream:
        stream.write(json.dumps(data, separators=(",", ":")).encode())
    os.replace(temp, path)


def qualifications(gaps, margin, cases):
    return margin.denominator * gaps - margin.numerator * cases


def fit_graph(eligible, edges):
    local = {vertex: i for i, vertex in enumerate(eligible)}
    compact_edges = {(local[p], local[q]) for p, q in edges}
    chosen, greedy, nodes = maxind(len(eligible), sorted(compact_edges))
    upper = verify_optimum(len(eligible), compact_edges, chosen)
    return dict(chosen=[eligible[i] for i in chosen], greedy=greedy, nodes=nodes, upper_nodes=upper)


def build(tag, ranks, names, criteria, bundle):
    started = monotonic()
    n, g, m = ranks.shape
    counts = matrix(ranks)
    with np.load(bundle / "results" / f"{tag}.npz") as archived:
        assert np.array_equal(counts, archived["C"]), (tag, "frozen count tensor")
    pairs = np.array(list(permutations(range(m), 2)))
    a, b = pairs.T
    contribution = (counts[:, b] - counts[:, a]).transpose(1, 2, 0)
    original = contribution.sum(axis=1)
    adverse = -(ranks[:, :, a] > ranks[:, :, b]).sum(axis=0).T
    survivors = [original, *(original - contribution[:, drop] for drop in range(m))]
    best = [surv + adverse for surv in survivors]
    simplex = generating_simplex(g)
    slacks = [list(map(tuple, qualifications(original, margin, n).tolist())) for margin in MARGINS]
    bases = [[clip(simplex, row, 1 << g) for row in level] for level in slacks]
    eligible = [[p for p, region in enumerate(level) if region] for level in bases]
    risky = [dict() for _ in MARGINS]
    candidate_contexts = defaultdict(list)
    drops = (list(range(-1, m)))
    for drop, gap in zip(drops, best):
        risk_at_drop = {}
        for p in np.flatnonzero(np.all(pairs != drop, axis=1) & (gap.min(axis=1) <= 0)):
            p = int(p)
            for level in reversed(range(len(MARGINS))):
                region = clip(bases[level][p], form(-gap[p], "simplex"), 1 << (g + 2))
                if region:
                    risk_at_drop[p] = level
                    for low in range(level + 1):
                        risky[low].setdefault(p, (drop, region[0][0]))
                    break
        for p, q in combinations(sorted(risk_at_drop), 2):
            candidate_contexts[p, q].append(min(risk_at_drop[p], risk_at_drop[q]) * (m + 1) + drop + 1)

    stats = Counter(candidate_pairs=len(candidate_contexts))
    # One record per edge and policy at the strongest checked margin. Its
    # observed witness also proves every weaker margin.
    highest = {mode: {} for mode in MODES}
    for (p, q), options in candidate_contexts.items():
        options.sort(reverse=True)
        fronts, sum_effect = None, None
        for level in range(options[0] // (m + 1), -1, -1):
            region = clip(bases[level][p], slacks[level][q], 1 << (g + 1))
            if not region:
                continue
            for packed in options:
                ceiling, row = divmod(packed, m + 1)
                if ceiling < level:
                    break
                drop = row - 1
                stats["separate_contexts"] += 1
                distinct = two_halfspaces(region, best[row][p], best[row][q], g, "simplex")
                if not distinct:
                    continue
                highest["independent"].setdefault((p, q), (level, drop, distinct[0][0], None))
                if fronts is None:
                    codes = profile(ranks, pairs[p], pairs[q])
                    fronts = [frontier(codes[:, j]) for j in range(g)]
                    assert all(
                        f[0][0] == x and f[-1][1] == y
                        for f, x, y in zip(fronts, adverse[p], adverse[q])
                    )
                    sum_effect = np.array([sum(f[0]) for f in fronts])
                    stats["profiles"] += 1
                x, y = survivors[row][p], survivors[row][q]
                fractional = clip(distinct, form(-x - y - sum_effect, "simplex"), 1 << (g + 4))
                if not fractional:
                    continue
                highest["fractional"].setdefault((p, q), (level, drop, fractional[0][0], None))
                stats["integer_contexts"] += 1
                answer = certified(region, x, y, fronts, "simplex", stats, (slacks[level][p], slacks[level][q]))
                if answer is not None:
                    weight, effects = answer
                    highest["integer"][p, q] = (level, drop, weight, effects)
                    break
            if (p, q) in highest["integer"]:
                break
            # All contexts at this or stronger margins were exhausted here.

    layers = []
    for level, (margin, vertices, risks) in enumerate(zip(MARGINS, eligible, risky)):
        layer = dict(margin=str(margin), eligible=vertices, risky=[[p, *w] for p, w in sorted(risks.items())])
        graphs = {
            mode: {pq for pq, w in edges.items() if w[0] >= level}
            for mode, edges in highest.items()
        }
        assert graphs["integer"] <= graphs["fractional"] <= graphs["independent"]
        for mode, edges in graphs.items():
            assert all(p in risks and q in risks for p, q in edges)
            if mode == "fractional" and edges == graphs["integer"]:
                solution = layer["integer"].copy()
            else:
                solution = fit_graph(vertices, edges)
            layer[mode] = {**solution, "edges": len(edges)}
        layers.append(layer)
        print(
            tag, margin, "eligible", len(vertices), "safe", len(vertices) - len(risks),
            "optima", *(len(layer[mode]["chosen"]) for mode in MODES),
            "edges", *(layer[mode]["edges"] for mode in MODES), flush=True,
        )
    print(tag, dict(stats), f"{monotonic() - started:.1f}s", flush=True)
    return dict(
        tag=tag, names=names, cases=n, criteria=criteria, pairs=pairs.tolist(), layers=layers,
        witnesses={mode: [[*pq, *w] for pq, w in sorted(edges.items())] for mode, edges in highest.items()},
        stats=dict(stats),
    )


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--bundle", required=True, type=Path)
    cli.add_argument("--output", required=True, type=Path)
    cli.add_argument("--tags", nargs="+")
    args = cli.parse_args()
    for tag, ranks, names, criteria, *_ in wei():
        if args.tags is not None and tag not in args.tags:
            continue
        data = build(tag, ranks, names, criteria, args.bundle)
        write_json(args.output / f"{tag}.json.gz", data)


if __name__ == "__main__":
    main()

